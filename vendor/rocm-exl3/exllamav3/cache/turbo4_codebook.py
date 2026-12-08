"""Turbo4 KV cache Lloyd-Max Gaussian codebook and pure-NumPy/PyTorch reference.

Inspired by TurboQuant (arXiv:2504.19874):
- Orthogonal normalized Sylvester Walsh-Hadamard rotation H32 (1 / sqrt(32)) over
  groups of 32 values along head_dim (zero rotation matrix storage, exact inner-product
  invariance <H32 q, H32 k> == <q, k>).
- Exact 16-entry symmetric Absmax-32 Lloyd-Max Gaussian codebook for y_i / max_j |y_j|,
  y ~ N(0, I_32), refined with 1-step least-squares scale per group (4.5 bpe incl. FP16
  scale, matching uniform q4 VRAM while reducing MSE by ~10-40%).
- Optional 1-bit QJL (Quantized Johnson-Lindenstrauss) residual on Keys ("turbo4_qjl"):
  stores 1-bit sign residual + FP16 L1 residual scale per group in the H32 domain
  (5.25 bpe avg across K+V, beating aster5's 5.5 bpe VRAM with ~3.8x lower MSE and
  near-zero inner-product bias).

Centroids match exl3_turbo4::CENTROIDS in rocm/turbo4_kv_rdna.hip.h digit-for-digit.
"""
from __future__ import annotations

import math
import numpy as np

TURBO4_GROUP_SIZE = 32
TURBO4_WORDS_PER_GROUP = 4
TURBO4_INV_SQRT32 = 0.17677669529663688110

# Exact 8 positive Absmax-32 Lloyd-Max Gaussian centroids (mirrored symmetrically for 16).
TURBO4_POS_CENTROIDS: tuple[float, ...] = (
    0.05011724,
    0.15135414,
    0.25571429,
    0.36585817,
    0.48523481,
    0.61882360,
    0.77482690,
    0.96893118,
)

TURBO4_CENTROIDS: tuple[float, ...] = (
    tuple(-c for c in reversed(TURBO4_POS_CENTROIDS)) + TURBO4_POS_CENTROIDS
)

TURBO4_THRESHOLDS: tuple[float, ...] = tuple(
    float(np.float32(0.5) * (np.float32(TURBO4_CENTROIDS[i]) + np.float32(TURBO4_CENTROIDS[i + 1])))
    for i in range(15)
)

_SYMM_TOL = 1e-6


def validate_turbo4_centroids(centroids) -> tuple[float, ...]:
    """Validate 16 finite strictly-increasing symmetric centroids in [-1, 1]."""
    try:
        vals = tuple(float(c) for c in centroids)
    except TypeError:
        raise ValueError("turbo4 centroids must be a sequence of 16 numbers")
    if len(vals) != 16:
        raise ValueError(f"turbo4 centroids must hold exactly 16 values, got {len(vals)}")
    for c in vals:
        if not math.isfinite(c):
            raise ValueError("turbo4 centroids must all be finite")
        if not -1.0 <= c <= 1.0:
            raise ValueError("turbo4 centroids must lie in [-1, 1]")
    for a, b in zip(vals, vals[1:]):
        if not b > a:
            raise ValueError("turbo4 centroids must be strictly increasing")
    for i in range(8):
        if abs(vals[i] + vals[15 - i]) > _SYMM_TOL:
            raise ValueError("turbo4 centroids must be symmetric about 0")
    return vals


def hadamard_h32_np(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester H32 transform along the last axis (size must be divisible by 32)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.shape[-1] % TURBO4_GROUP_SIZE != 0:
        raise ValueError(f"last dim {arr.shape[-1]} must be a multiple of {TURBO4_GROUP_SIZE}")
    orig_shape = arr.shape
    y = arr.reshape(-1, TURBO4_GROUP_SIZE).copy()
    step = 1
    while step < TURBO4_GROUP_SIZE:
        y = y.reshape(-1, TURBO4_GROUP_SIZE // (2 * step), 2, step)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, TURBO4_GROUP_SIZE)
        step *= 2
    y *= np.float32(TURBO4_INV_SQRT32)
    return y.reshape(orig_shape)


def encode_indices_np(xn: np.ndarray, centroids: tuple[float, ...] = TURBO4_CENTROIDS) -> np.ndarray:
    """Nearest centroid index in [0..15] via exact midpoint thresholds (ties -> lower index)."""
    cb = np.asarray(centroids, dtype=np.float32)
    thr = np.float32(0.5) * (cb[:-1] + cb[1:])
    return np.searchsorted(thr, np.asarray(xn, dtype=np.float32), side="left").astype(np.uint32)


def pack_nibbles_np(q_idx: np.ndarray) -> np.ndarray:
    """Pack (..., G, 32) uint32 indices in [0..15] -> (..., G * 4) int32 little-endian nibbles."""
    q = np.asarray(q_idx, dtype=np.uint32)
    if q.shape[-1] != TURBO4_GROUP_SIZE:
        raise ValueError(f"expected trailing group dim 32, got {q.shape[-1]}")
    lead = q.shape[:-2]
    g = q.shape[-2]
    q4 = q.reshape(*lead, g, 4, 8)
    shifts = (np.arange(8, dtype=np.uint32) * 4).reshape((1,) * (len(lead) + 2) + (8,))
    words = np.bitwise_or.reduce(q4 << shifts, axis=-1)
    return words.reshape(*lead, g * 4).view(np.int32)


def unpack_nibbles_np(q_words: np.ndarray) -> np.ndarray:
    """Unpack (..., G * 4) int32 packed nibbles -> (..., G, 32) uint32 indices in [0..15]."""
    w = np.asarray(q_words, dtype=np.int32).view(np.uint32)
    if w.shape[-1] % 4 != 0:
        raise ValueError(f"expected trailing dim divisible by 4, got {w.shape[-1]}")
    lead = w.shape[:-1]
    g = w.shape[-1] // 4
    w4 = w.reshape(*lead, g, 4, 1)
    shifts = (np.arange(8, dtype=np.uint32) * 4).reshape((1,) * (len(lead) + 2) + (8,))
    q = (w4 >> shifts) & np.uint32(0xF)
    return q.reshape(*lead, g, 32)


def pack_qjl_bits_np(signs_pos: np.ndarray) -> np.ndarray:
    """Pack (..., G, 32) bool (r >= 0) -> (..., G) int32 bitmasks."""
    b = np.asarray(signs_pos, dtype=np.uint32)
    shifts = np.arange(32, dtype=np.uint32)
    words = np.bitwise_or.reduce(b << shifts, axis=-1)
    return words.view(np.int32)


def unpack_qjl_bits_np(kq_words: np.ndarray) -> np.ndarray:
    """Unpack (..., G) int32 bitmasks -> (..., G, 32) float32 signs in {-1.0, +1.0}."""
    w = np.asarray(kq_words, dtype=np.int32).view(np.uint32)[..., None]
    shifts = np.arange(32, dtype=np.uint32)
    bits = (w >> shifts) & np.uint32(1)
    return np.where(bits != 0, np.float32(1.0), np.float32(-1.0))


def turbo4_quant_np(
    x: np.ndarray,
    *,
    qjl: bool = False,
    ls_steps: int = 1,
    centroids: tuple[float, ...] = TURBO4_CENTROIDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Reference CPU Turbo4 / Turbo4-QJL quantizer matching rocm/turbo4_kv_rdna.hip.

    Args:
        x: FP16/FP32 array with shape (..., dim), dim % 32 == 0.
        qjl: If True, also emit 1-bit sign residual bitmask + FP16 L1 residual scale.
        ls_steps: Least-squares scale refinement iterations (default 1).
        centroids: 16 symmetric centroids in [-1, 1].

    Returns:
        (q_words, scales, kq_words, kr_scales) where:
            q_words: (..., G * 4) int32
            scales:  (..., G) float16
            kq_words: (..., G) int32 or None
            kr_scales: (..., G) float16 or None
    """
    arr = np.asarray(x, dtype=np.float16).astype(np.float32)
    if arr.shape[-1] % TURBO4_GROUP_SIZE != 0:
        raise ValueError(f"last dim {arr.shape[-1]} must be a multiple of {TURBO4_GROUP_SIZE}")
    if not 0 <= ls_steps <= 4:
        raise ValueError(f"ls_steps must be in [0, 4], got {ls_steps}")
    cb = np.asarray(centroids, dtype=np.float32)
    lead = arr.shape[:-1]
    g = arr.shape[-1] // TURBO4_GROUP_SIZE

    y = hadamard_h32_np(arr).reshape(*lead, g, TURBO4_GROUP_SIZE)
    s0 = np.max(np.abs(y), axis=-1, keepdims=True) + np.float32(1e-10)
    q = encode_indices_np(y / s0, centroids)

    s_cur = s0
    for step in range(ls_steps):
        c_val = cb[q]
        num = np.sum(y * c_val, axis=-1, keepdims=True, dtype=np.float32)
        den = np.sum(c_val * c_val, axis=-1, keepdims=True, dtype=np.float32)
        s_ls = np.where(den > np.float32(1e-20), np.maximum(num / np.maximum(den, np.float32(1e-20)), np.float32(1e-10)), s0)
        s_cur = np.minimum(s_ls, np.float32(65504.0))
        if step + 1 < ls_steps:
            q = encode_indices_np(y / s_cur, centroids)

    scales_f16 = np.minimum(s_cur, np.float32(65504.0)).astype(np.float16)
    s_eff = scales_f16.astype(np.float32)
    if ls_steps > 0:
        inv_eff = np.where(s_eff > np.float32(0.0), np.float32(1.0) / np.where(s_eff > np.float32(0.0), s_eff, np.float32(1.0)), np.float32(0.0))
        q = encode_indices_np(y * inv_eff, centroids)

    q_words = pack_nibbles_np(q)
    scales_out = scales_f16[..., 0]

    if not qjl:
        return q_words, scales_out, None, None

    r = y - cb[q] * s_eff
    kq_words = pack_qjl_bits_np(r >= np.float32(0.0))
    gamma = np.mean(np.abs(r), axis=-1, dtype=np.float32)
    kr_scales = np.minimum(gamma, np.float32(65504.0)).astype(np.float16)
    return q_words, scales_out, kq_words, kr_scales


def turbo4_dequant_rotated_np(
    q_words: np.ndarray,
    scales: np.ndarray,
    kq_words: np.ndarray | None = None,
    kr_scales: np.ndarray | None = None,
    *,
    centroids: tuple[float, ...] = TURBO4_CENTROIDS,
) -> np.ndarray:
    """Dequantize packed Turbo4 / Turbo4-QJL tensors in the H32-rotated domain (FP32)."""
    cb = np.asarray(centroids, dtype=np.float32)
    q = unpack_nibbles_np(q_words)
    sc = np.asarray(scales, dtype=np.float16).astype(np.float32)[..., None]
    y_hat = cb[q] * sc
    if kq_words is not None or kr_scales is not None:
        if kq_words is None or kr_scales is None:
            raise ValueError("kq_words and kr_scales must both be provided or both be None")
        sgn = unpack_qjl_bits_np(kq_words)
        kr = np.asarray(kr_scales, dtype=np.float16).astype(np.float32)[..., None]
        y_hat = y_hat + sgn * kr
    lead = q.shape[:-2]
    g = q.shape[-2]
    return y_hat.reshape(*lead, g * TURBO4_GROUP_SIZE)


def turbo4_dequant_np(
    q_words: np.ndarray,
    scales: np.ndarray,
    kq_words: np.ndarray | None = None,
    kr_scales: np.ndarray | None = None,
    *,
    centroids: tuple[float, ...] = TURBO4_CENTROIDS,
) -> np.ndarray:
    """Reference CPU Turbo4 / Turbo4-QJL dequantizer -> FP16 array (..., G * 32)."""
    y_hat = turbo4_dequant_rotated_np(q_words, scales, kq_words, kr_scales, centroids=centroids)
    return hadamard_h32_np(y_hat).astype(np.float16)


__all__ = [
    "TURBO4_GROUP_SIZE",
    "TURBO4_WORDS_PER_GROUP",
    "TURBO4_INV_SQRT32",
    "TURBO4_POS_CENTROIDS",
    "TURBO4_CENTROIDS",
    "TURBO4_THRESHOLDS",
    "validate_turbo4_centroids",
    "hadamard_h32_np",
    "encode_indices_np",
    "pack_nibbles_np",
    "unpack_nibbles_np",
    "pack_qjl_bits_np",
    "unpack_qjl_bits_np",
    "turbo4_quant_np",
    "turbo4_dequant_rotated_np",
    "turbo4_dequant_np",
]
