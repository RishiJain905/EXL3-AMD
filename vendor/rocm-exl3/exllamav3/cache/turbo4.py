"""Turbo4 / Turbo4-QJL 4-bit KV cache layer (inspired by TurboQuant arXiv:2504.19874).

Packed page layout per 32-value group (PAGE_SIZE = 256, G = token_dim // 32):
- qk, qv : [num_pages, 256, G * 4] int32 (uint32 bits).
           Words w = 0..3 hold values j = 8*w..8*w+7 as 4-bit nibbles at shift (j % 8) * 4
           (identical bit packing to ExLlamaV3 uniform q4).
- sk, sv : [num_pages, 256, G] float16 (1-step LS-refined scale per 32-value group).
- Optional 1-bit QJL Key residual (qjl=True, cache_format="turbo4_qjl", 5.25 bpe avg K+V):
  - kq   : [num_pages, 256, G] int32 (uint32 bitmask: bit j == 1 iff H32 residual r[j] >= 0).
  - kr   : [num_pages, 256, G] float16 (L1 residual scale mean(|r|) per group).
  - Values remain pure 4-bit turbo4 (no v_qjl tensors).

Primary GPU fast path uses native RDNA3 wave32 HIP kernels (rocm/turbo4_kv_rdna.hip)
with 0 LDS and 0 cooperative launches. Falls back to Triton (when custom centroids are
supplied, native ABI is absent, or EXL3_ROCM_TURBO4_KV=0) or NumPy CPU reference on CPU.
"""
from __future__ import annotations

import os
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    _has_triton = True
except ImportError:
    _has_triton = False

    class _DummyTriton:
        @staticmethod
        def jit(fn):
            return fn

    class _DummyTL:
        constexpr = object

    triton = _DummyTriton()
    tl = _DummyTL()

from ..constants import PAGE_SIZE
from .quant import CacheLayer_quant
from .turbo4_codebook import (
    TURBO4_CENTROIDS,
    TURBO4_GROUP_SIZE,
    TURBO4_INV_SQRT32,
    turbo4_dequant_np,
    turbo4_quant_np,
    validate_turbo4_centroids,
)

_GROUP = TURBO4_GROUP_SIZE
_GROUPS_PER_PROGRAM = 4
_CODEBOOK_BYTES = 64  # 16 float32 centroids


def _native_hip_enabled() -> bool:
    flag = os.environ.get("EXL3_ROCM_TURBO4_KV", "1").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _get_native_ext():
    try:
        from exllamav3.ext import exllamav3_ext as ext
        return ext
    except Exception:
        return None


@triton.jit
def turbo4_quant_paged_triton(
    k_in, k_out, k_sc, v_in, v_out, v_sc,
    cb, seqlens, block_table,
    blocks_per_seq, groups_per_token, length, page_size, chunks_per_token,
    IN_CONTIGUOUS: tl.constexpr,
    LS_STEPS: tl.constexpr,
    GROUPS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    side = tl.program_id(1)
    tok_lin = pid0 // chunks_per_token
    chunk = pid0 % chunks_per_token
    b = tok_lin // length
    t = tok_lin % length
    seq = tl.load(seqlens + b)
    logic = seq + t
    page_idx = logic // page_size
    slot = logic % page_size
    phys_page = tl.load(block_table + b * blocks_per_seq + page_idx)
    phys_tok = phys_page * page_size + slot
    if IN_CONTIGUOUS:
        in_tok = b * length + t
    else:
        in_tok = phys_tok

    tok_vals = groups_per_token * 32
    in_ptr = tl.where(side == 0, k_in, v_in)
    out_ptr = tl.where(side == 0, k_out, v_out)
    sc_ptr = tl.where(side == 0, k_sc, v_sc)

    g1 = tl.arange(0, GROUPS)[:, None]
    d1 = tl.arange(0, 32)[None, :]
    gid1 = chunk * GROUPS + g1
    gact_full = (gid1 + d1 * 0) < groups_per_token
    cols_full = d1 + g1 * 0

    base_in = in_tok * tok_vals + gid1 * 32
    v = tl.load(in_ptr + base_in + d1, mask=gact_full, other=0.0).to(tl.float32)

    # Normalized Sylvester H32 butterfly (identical to aster5 / q4).
    for bit in tl.static_range(0, 5):
        peer_idx = cols_full ^ (1 << bit)
        peer = tl.gather(v, peer_idx, axis=1)
        cond = (cols_full & (1 << bit)) == 0
        v = tl.where(cond, v + peer, peer - v)
    v = v * 0.17677669529663688110

    s0 = tl.max(tl.abs(v), axis=1) + 1e-10
    xn = v / s0[:, None]
    low = tl.zeros((GROUPS, 32), tl.int32)
    high = tl.full((GROUPS, 32), 15, tl.int32)
    for _ in tl.static_range(0, 4):
        mid = (low + high) // 2
        thr = (tl.load(cb + mid) + tl.load(cb + mid + 1)) * 0.5
        gt = xn > thr
        low = tl.where(gt, mid + 1, low)
        high = tl.where(gt, high, mid)
    idx = low

    s_cur = s0
    if LS_STEPS > 0:
        for step in tl.static_range(0, LS_STEPS):
            c_val = tl.load(cb + idx)
            num = tl.sum(v * c_val, axis=1)
            den = tl.sum(c_val * c_val, axis=1)
            den_safe = tl.where(den > 1e-20, den, 1.0)
            ratio = num / den_safe
            ratio = tl.where(ratio > 1e-10, ratio, 1e-10)
            s_ls = tl.where(den > 1e-20, ratio, s0)
            s_cur = tl.where(s_ls < 65504.0, s_ls, 65504.0)
            if step + 1 < LS_STEPS:
                xn_s = v / s_cur[:, None]
                low_s = tl.zeros((GROUPS, 32), tl.int32)
                high_s = tl.full((GROUPS, 32), 15, tl.int32)
                for _ in tl.static_range(0, 4):
                    mid = (low_s + high_s) // 2
                    thr = (tl.load(cb + mid) + tl.load(cb + mid + 1)) * 0.5
                    gt = xn_s > thr
                    low_s = tl.where(gt, mid + 1, low_s)
                    high_s = tl.where(gt, high_s, mid)
                idx = low_s

    s_h = tl.where(s_cur < 65504.0, s_cur, 65504.0).to(tl.float16)
    if LS_STEPS > 0:
        s_eff = s_h.to(tl.float32)
        s_pos = tl.where(s_eff > 0.0, s_eff, 1.0)
        inv_eff = tl.where(s_eff > 0.0, 1.0 / s_pos, 0.0)
        xn2 = v * inv_eff[:, None]
        low2 = tl.zeros((GROUPS, 32), tl.int32)
        high2 = tl.full((GROUPS, 32), 15, tl.int32)
        for _ in tl.static_range(0, 4):
            mid = (low2 + high2) // 2
            thr = (tl.load(cb + mid) + tl.load(cb + mid + 1)) * 0.5
            gt = xn2 > thr
            low2 = tl.where(gt, mid + 1, low2)
            high2 = tl.where(gt, high2, mid)
        idx = low2

    idx_r = tl.reshape(idx, (GROUPS, 4, 8))
    sh = tl.arange(0, 8)[None, None, :] * 4
    w_packed = tl.sum(idx_r << sh, axis=2)

    base_out = phys_tok * groups_per_token * 4 + gid1 * 4
    base_sc = phys_tok * groups_per_token + gid1
    w1 = tl.arange(0, 4)[None, :]
    mask4 = (gid1 + w1 * 0) < groups_per_token
    mask1 = gid1 < groups_per_token
    tl.store(out_ptr + base_out + w1, w_packed, mask=mask4)
    tl.store(sc_ptr + base_sc, s_h[:, None], mask=mask1)


@triton.jit
def turbo4_qjl_quant_paged_triton(
    k_in, k_out, k_sc, v_in, v_out, v_sc,
    k_qjl_out, k_qjl_sc,
    cb, seqlens, block_table,
    blocks_per_seq, groups_per_token, length, page_size, chunks_per_token,
    IN_CONTIGUOUS: tl.constexpr,
    LS_STEPS: tl.constexpr,
    GROUPS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    side = tl.program_id(1)
    tok_lin = pid0 // chunks_per_token
    chunk = pid0 % chunks_per_token
    b = tok_lin // length
    t = tok_lin % length
    seq = tl.load(seqlens + b)
    logic = seq + t
    page_idx = logic // page_size
    slot = logic % page_size
    phys_page = tl.load(block_table + b * blocks_per_seq + page_idx)
    phys_tok = phys_page * page_size + slot
    if IN_CONTIGUOUS:
        in_tok = b * length + t
    else:
        in_tok = phys_tok

    tok_vals = groups_per_token * 32
    in_ptr = tl.where(side == 0, k_in, v_in)
    out_ptr = tl.where(side == 0, k_out, v_out)
    sc_ptr = tl.where(side == 0, k_sc, v_sc)

    g1 = tl.arange(0, GROUPS)[:, None]
    d1 = tl.arange(0, 32)[None, :]
    gid1 = chunk * GROUPS + g1
    gact_full = (gid1 + d1 * 0) < groups_per_token
    cols_full = d1 + g1 * 0

    base_in = in_tok * tok_vals + gid1 * 32
    v = tl.load(in_ptr + base_in + d1, mask=gact_full, other=0.0).to(tl.float32)

    for bit in tl.static_range(0, 5):
        peer_idx = cols_full ^ (1 << bit)
        peer = tl.gather(v, peer_idx, axis=1)
        cond = (cols_full & (1 << bit)) == 0
        v = tl.where(cond, v + peer, peer - v)
    v = v * 0.17677669529663688110

    s0 = tl.max(tl.abs(v), axis=1) + 1e-10
    xn = v / s0[:, None]
    low = tl.zeros((GROUPS, 32), tl.int32)
    high = tl.full((GROUPS, 32), 15, tl.int32)
    for _ in tl.static_range(0, 4):
        mid = (low + high) // 2
        thr = (tl.load(cb + mid) + tl.load(cb + mid + 1)) * 0.5
        gt = xn > thr
        low = tl.where(gt, mid + 1, low)
        high = tl.where(gt, high, mid)
    idx = low

    s_cur = s0
    if LS_STEPS > 0:
        for step in tl.static_range(0, LS_STEPS):
            c_val = tl.load(cb + idx)
            num = tl.sum(v * c_val, axis=1)
            den = tl.sum(c_val * c_val, axis=1)
            den_safe = tl.where(den > 1e-20, den, 1.0)
            ratio = num / den_safe
            ratio = tl.where(ratio > 1e-10, ratio, 1e-10)
            s_ls = tl.where(den > 1e-20, ratio, s0)
            s_cur = tl.where(s_ls < 65504.0, s_ls, 65504.0)
            if step + 1 < LS_STEPS:
                xn_s = v / s_cur[:, None]
                low_s = tl.zeros((GROUPS, 32), tl.int32)
                high_s = tl.full((GROUPS, 32), 15, tl.int32)
                for _ in tl.static_range(0, 4):
                    mid = (low_s + high_s) // 2
                    thr = (tl.load(cb + mid) + tl.load(cb + mid + 1)) * 0.5
                    gt = xn_s > thr
                    low_s = tl.where(gt, mid + 1, low_s)
                    high_s = tl.where(gt, high_s, mid)
                idx = low_s

    s_h = tl.where(s_cur < 65504.0, s_cur, 65504.0).to(tl.float16)
    s_eff = s_h.to(tl.float32)
    if LS_STEPS > 0:
        s_pos = tl.where(s_eff > 0.0, s_eff, 1.0)
        inv_eff = tl.where(s_eff > 0.0, 1.0 / s_pos, 0.0)
        xn2 = v * inv_eff[:, None]
        low2 = tl.zeros((GROUPS, 32), tl.int32)
        high2 = tl.full((GROUPS, 32), 15, tl.int32)
        for _ in tl.static_range(0, 4):
            mid = (low2 + high2) // 2
            thr = (tl.load(cb + mid) + tl.load(cb + mid + 1)) * 0.5
            gt = xn2 > thr
            low2 = tl.where(gt, mid + 1, low2)
            high2 = tl.where(gt, high2, mid)
        idx = low2

    idx_r = tl.reshape(idx, (GROUPS, 4, 8))
    sh = tl.arange(0, 8)[None, None, :] * 4
    w_packed = tl.sum(idx_r << sh, axis=2)

    base_out = phys_tok * groups_per_token * 4 + gid1 * 4
    base_sc = phys_tok * groups_per_token + gid1
    w1 = tl.arange(0, 4)[None, :]
    mask4 = (gid1 + w1 * 0) < groups_per_token
    mask1 = gid1 < groups_per_token
    tl.store(out_ptr + base_out + w1, w_packed, mask=mask4)
    tl.store(sc_ptr + base_sc, s_h[:, None], mask=mask1)

    r = v - tl.load(cb + idx) * s_eff[:, None]
    sgn_bits = tl.where(r >= 0.0, 1, 0).to(tl.int32)
    kq_word = tl.sum(sgn_bits << cols_full, axis=1)
    gamma_raw = tl.sum(tl.abs(r), axis=1) * (1.0 / 32.0)
    gamma = tl.where(gamma_raw < 65504.0, gamma_raw, 65504.0).to(tl.float16)
    mask_k = mask1 & (side == 0)
    tl.store(k_qjl_out + base_sc, kq_word[:, None], mask=mask_k)
    tl.store(k_qjl_sc + base_sc, gamma[:, None], mask=mask_k)


@triton.jit
def turbo4_dequant_paged_triton(
    k_in, k_sc, k_out, v_in, v_sc, v_out,
    cb, seqlens, block_table,
    blocks_per_seq, groups_per_token, toks_per_seq, page_size, chunks_per_token,
    window,
    GROUPS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    side = tl.program_id(1)
    tok_lin = pid0 // chunks_per_token
    chunk = pid0 % chunks_per_token
    b = tok_lin // toks_per_seq
    t = tok_lin % toks_per_seq
    seq = tl.load(seqlens + b)
    valid = t < seq
    valid = valid & ((window <= 0) | (t >= seq - window))
    page_idx = t // page_size
    slot = t % page_size
    phys_page = tl.load(block_table + b * blocks_per_seq + page_idx, mask=valid, other=0)
    phys_tok = phys_page * page_size + slot

    q_ptr = tl.where(side == 0, k_in, v_in)
    sc_ptr = tl.where(side == 0, k_sc, v_sc)
    out_ptr = tl.where(side == 0, k_out, v_out)

    g1 = tl.arange(0, GROUPS)[:, None]
    d1 = tl.arange(0, 32)[None, :]
    gid1 = chunk * GROUPS + g1
    gact1 = (gid1 < groups_per_token) & valid
    gact_full = ((gid1 + d1 * 0) < groups_per_token) & valid
    cols_full = d1 + g1 * 0

    base_q = phys_tok * groups_per_token * 4 + gid1 * 4
    base_sc = phys_tok * groups_per_token + gid1
    wq = tl.load(q_ptr + base_q + d1 // 8, mask=gact_full, other=0)
    sc = tl.load(sc_ptr + base_sc, mask=gact1, other=0.0).to(tl.float32)
    sh_full = ((d1 % 8) * 4) + g1 * 0
    q = (wq >> sh_full) & 15
    vv = tl.load(cb + q) * sc

    vv = vv * 0.17677669529663688110
    for bit in tl.static_range(0, 5):
        peer_idx = cols_full ^ (1 << bit)
        peer = tl.gather(vv, peer_idx, axis=1)
        cond = (cols_full & (1 << bit)) == 0
        vv = tl.where(cond, vv + peer, peer - vv)
    out = vv.to(tl.float16)
    base_out = phys_tok * groups_per_token * 32 + gid1 * 32
    tl.store(out_ptr + base_out + d1, out, mask=gact_full)


@triton.jit
def turbo4_qjl_dequant_paged_triton(
    k_in, k_sc, k_out, v_in, v_sc, v_out,
    k_qjl_in, k_qjl_sc,
    cb, seqlens, block_table,
    blocks_per_seq, groups_per_token, toks_per_seq, page_size, chunks_per_token,
    window,
    GROUPS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    side = tl.program_id(1)
    tok_lin = pid0 // chunks_per_token
    chunk = pid0 % chunks_per_token
    b = tok_lin // toks_per_seq
    t = tok_lin % toks_per_seq
    seq = tl.load(seqlens + b)
    valid = t < seq
    valid = valid & ((window <= 0) | (t >= seq - window))
    page_idx = t // page_size
    slot = t % page_size
    phys_page = tl.load(block_table + b * blocks_per_seq + page_idx, mask=valid, other=0)
    phys_tok = phys_page * page_size + slot

    q_ptr = tl.where(side == 0, k_in, v_in)
    sc_ptr = tl.where(side == 0, k_sc, v_sc)
    out_ptr = tl.where(side == 0, k_out, v_out)

    g1 = tl.arange(0, GROUPS)[:, None]
    d1 = tl.arange(0, 32)[None, :]
    gid1 = chunk * GROUPS + g1
    gact1 = (gid1 < groups_per_token) & valid
    gact_full = ((gid1 + d1 * 0) < groups_per_token) & valid
    cols_full = d1 + g1 * 0

    base_q = phys_tok * groups_per_token * 4 + gid1 * 4
    base_sc = phys_tok * groups_per_token + gid1
    wq = tl.load(q_ptr + base_q + d1 // 8, mask=gact_full, other=0)
    sc = tl.load(sc_ptr + base_sc, mask=gact1, other=0.0).to(tl.float32)
    sh_full = ((d1 % 8) * 4) + g1 * 0
    q = (wq >> sh_full) & 15
    vv = tl.load(cb + q) * sc

    mask_k = gact1 & (side == 0)
    kq = tl.load(k_qjl_in + base_sc, mask=mask_k, other=0)
    kr = tl.load(k_qjl_sc + base_sc, mask=mask_k, other=0.0).to(tl.float32)
    bit = ((kq + d1 * 0) >> cols_full) & 1
    corr = tl.where(bit != 0, kr, -kr)
    vv = vv + tl.where(side == 0, corr, 0.0)

    vv = vv * 0.17677669529663688110
    for bit in tl.static_range(0, 5):
        peer_idx = cols_full ^ (1 << bit)
        peer = tl.gather(vv, peer_idx, axis=1)
        cond = (cols_full & (1 << bit)) == 0
        vv = tl.where(cond, vv + peer, peer - vv)
    out = vv.to(tl.float16)
    base_out = phys_tok * groups_per_token * 32 + gid1 * 32
    tl.store(out_ptr + base_out + d1, out, mask=gact_full)


class CacheLayer_turbo4(CacheLayer_quant):
    """True 4-bit TurboQuant-style KV cache with optional 1-bit QJL Key residual.

    Supports k_bits == v_bits == 4, compand_a == 0, head_dim % 32 == 0, PAGE_SIZE == 256.
    - qjl=False -> cache_format="turbo4"     (4.5 bpe K & V, same VRAM as q4)
    - qjl=True  -> cache_format="turbo4_qjl" (6.0 bpe K, 4.5 bpe V -> 5.25 bpe avg)
    """

    cache_format = "turbo4"

    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int = 4,
        v_bits: int = 4,
        compand_a: float = 0.0,
        centroids=None,
        qjl: bool = False,
        ls_steps: int = 1,
    ):
        if k_bits != 4 or v_bits != 4:
            raise ValueError(f"CacheLayer_turbo4 supports only k_bits == v_bits == 4, got {k_bits}/{v_bits}")
        if float(compand_a) != 0.0:
            raise ValueError(f"CacheLayer_turbo4 supports only compand_a == 0, got {compand_a}")
        if PAGE_SIZE != 256:
            raise ValueError(f"CacheLayer_turbo4 requires PAGE_SIZE 256, got {PAGE_SIZE}")
        if attention is not None and attention.head_dim % _GROUP != 0:
            raise ValueError(f"CacheLayer_turbo4 requires head_dim a multiple of 32, got {attention.head_dim}")
        if not isinstance(ls_steps, int) or not 0 <= ls_steps <= 4:
            raise ValueError(f"CacheLayer_turbo4 ls_steps must be an int in [0, 4], got {ls_steps}")

        if centroids is None:
            centroids = TURBO4_CENTROIDS
            self._is_default_centroids = True
        else:
            self._is_default_centroids = tuple(float(c) for c in centroids) == TURBO4_CENTROIDS
        self.centroids = validate_turbo4_centroids(centroids)
        self.qjl = bool(qjl)
        self.ls_steps = int(ls_steps)
        self.cache_format = "turbo4_qjl" if self.qjl else "turbo4"

        super().__init__(config, attention, cache_id, max_num_tokens, 4, 4, 0.0)
        self.codebook_tensor: torch.Tensor | None = None
        self.kq: torch.Tensor | None = None
        self.kr: torch.Tensor | None = None

    def alloc(self, device: torch.device):
        super().alloc(device)
        self.device = self.qk.device if self.qk is not None else torch.device(device)
        self.codebook_tensor = torch.tensor(self.centroids, dtype=torch.float32, device=self.device)
        if self.qjl and self.qshape_s is not None:
            self.kq = torch.zeros(self.qshape_s, dtype=torch.int32, device=self.device)
            self.kr = torch.zeros(self.qshape_s, dtype=torch.half, device=self.device)
        else:
            self.kq = None
            self.kr = None

    def free(self):
        super().free()
        self.codebook_tensor = None
        self.kq = None
        self.kr = None

    def get_qkv(self):
        self._require_alloc()
        base = (*super().get_qkv(), self.codebook_tensor, None)
        if self.qjl:
            return (*base, self.kq, self.kr)
        return base

    def _require_alloc(self):
        if (
            self.qk is None or self.qv is None or self.sk is None
            or self.sv is None or self.codebook_tensor is None
        ):
            raise RuntimeError("CacheLayer_turbo4.alloc(device) must run before cache use")
        if self.qjl and (self.kq is None or self.kr is None):
            raise RuntimeError("CacheLayer_turbo4(qjl=True).alloc(device) must allocate kq/kr before use")

    def _use_native_hip(self) -> bool:
        if not self._is_default_centroids or not _native_hip_enabled():
            return False
        if self.device is None or getattr(self.device, "type", None) != "cuda":
            return False
        ext = _get_native_ext()
        return ext is not None and hasattr(ext, "turbo4_quant_paged") and hasattr(ext, "turbo4_dequant_paged")

    def _check_paging(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor) -> tuple[int, int]:
        if not isinstance(cache_seqlens, torch.Tensor) or cache_seqlens.dtype != torch.int32:
            raise ValueError(f"{self.cache_format} cache_seqlens must be an int32 tensor")
        if not isinstance(block_table, torch.Tensor) or block_table.dtype != torch.int32:
            raise ValueError(f"{self.cache_format} block_table must be an int32 tensor")
        if not cache_seqlens.is_contiguous() or not block_table.is_contiguous():
            raise ValueError(f"{self.cache_format} cache_seqlens/block_table must be contiguous")
        if cache_seqlens.device != self.device or block_table.device != self.device:
            raise ValueError(f"{self.cache_format} cache_seqlens/block_table must live on the cache device")
        if cache_seqlens.dim() != 1 or block_table.dim() != 2:
            raise ValueError(f"{self.cache_format} cache_seqlens must be 1D and block_table 2D")
        if block_table.shape[0] != cache_seqlens.shape[0]:
            raise ValueError(f"{self.cache_format} block_table batch must match cache_seqlens batch")
        if cache_seqlens.shape[0] == 0 or block_table.shape[1] == 0:
            raise ValueError(f"{self.cache_format} cache_seqlens/block_table must be non-empty")
        return int(cache_seqlens.shape[0]), int(block_table.shape[1])

    def _check_new_rows(self, x: torch.Tensor, name: str, bsz: int, length: int):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.half:
            raise ValueError(f"{self.cache_format} {name} must be an fp16 tensor")
        if x.device != self.device:
            raise ValueError(f"{self.cache_format} {name} must live on the cache device")
        if x.dim() != 4:
            raise ValueError(f"{self.cache_format} {name} must be [batch, length, kv_heads, head_dim], got {x.dim()}D")
        if x.shape[0] != bsz or x.shape[1] < length:
            raise ValueError(f"{self.cache_format} {name} shape {tuple(x.shape)} cannot supply batch {bsz} length {length}")
        if x.shape[2] != self.attention.num_kv_heads or x.shape[3] != self.attention.head_dim:
            raise ValueError(f"{self.cache_format} {name} trailing dims {tuple(x.shape[2:])} mismatch attention geometry")

    def _check_paged_input(self, x: torch.Tensor, name: str):
        if not isinstance(x, torch.Tensor) or x.dtype != torch.half:
            raise ValueError(f"{self.cache_format} {name} must be an fp16 tensor")
        if x.device != self.device:
            raise ValueError(f"{self.cache_format} {name} must live on the cache device")
        num_pages = self.max_num_tokens // PAGE_SIZE
        ok_4d = x.dim() == 4 and tuple(x.shape) == (num_pages, PAGE_SIZE, self.attention.num_kv_heads, self.attention.head_dim)
        ok_3d = x.dim() == 3 and tuple(x.shape) == (num_pages, PAGE_SIZE, self.token_dim)
        if not (ok_4d or ok_3d):
            raise ValueError(
                f"{self.cache_format} {name} needs full physical paged fp16 geometry "
                f"({num_pages}, 256, heads, dim) or ({num_pages}, 256, {self.token_dim}), "
                f"got {tuple(x.shape)}"
            )

    def _chunks_per_token(self) -> int:
        return (self.token_dim // _GROUP + _GROUPS_PER_PROGRAM - 1) // _GROUPS_PER_PROGRAM

    def _quant_cpu_ref(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
        in_contiguous: bool,
    ):
        bsz, blocks_per_seq = int(block_table.shape[0]), int(block_table.shape[1])
        k_np = k.detach().numpy()
        v_np = v.detach().numpy()
        seqlens_np = cache_seqlens.detach().numpy()
        bt_np = block_table.detach().numpy()
        for b in range(bsz):
            base_pos = int(seqlens_np[b])
            for t in range(length):
                logic = base_pos + t
                page_idx = logic // PAGE_SIZE
                if page_idx < 0 or page_idx >= blocks_per_seq:
                    continue
                slot = logic % PAGE_SIZE
                phys = int(bt_np[b, page_idx])
                if in_contiguous:
                    k_row = k_np[b, t].reshape(self.token_dim)
                    v_row = v_np[b, t].reshape(self.token_dim)
                else:
                    k_row = k_np[phys, slot].reshape(self.token_dim)
                    v_row = v_np[phys, slot].reshape(self.token_dim)
                qk_w, sk_h, kq_w, kr_h = turbo4_quant_np(
                    k_row, qjl=self.qjl, ls_steps=self.ls_steps, centroids=self.centroids
                )
                qv_w, sv_h, _, _ = turbo4_quant_np(
                    v_row, qjl=False, ls_steps=self.ls_steps, centroids=self.centroids
                )
                self.qk[phys, slot].copy_(torch.from_numpy(qk_w))
                self.sk[phys, slot].copy_(torch.from_numpy(sk_h))
                self.qv[phys, slot].copy_(torch.from_numpy(qv_w))
                self.sv[phys, slot].copy_(torch.from_numpy(sv_h))
                if self.qjl:
                    self.kq[phys, slot].copy_(torch.from_numpy(kq_w))
                    self.kr[phys, slot].copy_(torch.from_numpy(kr_h))

    def _dequant_cpu_ref(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        sliding_window: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k_out = torch.empty(self.shape, dtype=torch.half, device=self.device)
        v_out = torch.empty(self.shape, dtype=torch.half, device=self.device)
        bsz, pages_per_seq = int(block_table.shape[0]), int(block_table.shape[1])
        seqlens_np = cache_seqlens.detach().numpy()
        bt_np = block_table.detach().numpy()
        for b in range(bsz):
            seq = int(seqlens_np[b])
            lo = max(0, seq - sliding_window) if sliding_window > 0 else 0
            hi = min(seq, pages_per_seq * PAGE_SIZE)
            for t in range(lo, hi):
                phys = int(bt_np[b, t // PAGE_SIZE])
                slot = t % PAGE_SIZE
                k_rec = turbo4_dequant_np(
                    self.qk[phys, slot].numpy(),
                    self.sk[phys, slot].numpy(),
                    self.kq[phys, slot].numpy() if self.qjl else None,
                    self.kr[phys, slot].numpy() if self.qjl else None,
                    centroids=self.centroids,
                )
                v_rec = turbo4_dequant_np(
                    self.qv[phys, slot].numpy(),
                    self.sv[phys, slot].numpy(),
                    centroids=self.centroids,
                )
                k_out[phys, slot].copy_(torch.from_numpy(k_rec.reshape(self.shape[2:])))
                v_out[phys, slot].copy_(torch.from_numpy(v_rec.reshape(self.shape[2:])))
        return k_out, v_out

    def _dispatch_quant(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
        in_contiguous: bool,
    ):
        bsz, blocks_per_seq = int(block_table.shape[0]), int(block_table.shape[1])
        if self.device.type == "cpu":
            self._quant_cpu_ref(cache_seqlens, block_table, k, v, length, in_contiguous)
            return
        if self._use_native_hip():
            ext = _get_native_ext()
            ext.turbo4_quant_paged(
                k, self.qk, self.sk,
                v, self.qv, self.sv,
                cache_seqlens, block_table,
                PAGE_SIZE, length, in_contiguous,
                self.kq if self.qjl else None,
                self.kr if self.qjl else None,
                self.ls_steps,
            )
            return
        if not _has_triton:
            raise RuntimeError(
                f"CacheLayer_turbo4 on GPU requires either native HIP ext.turbo4_quant_paged or Triton"
            )
        chunks = self._chunks_per_token()
        grid = (bsz * length * chunks, 2)
        if self.qjl:
            turbo4_qjl_quant_paged_triton[grid](
                k, self.qk, self.sk, v, self.qv, self.sv,
                self.kq, self.kr,
                self.codebook_tensor, cache_seqlens, block_table,
                blocks_per_seq, self.token_dim // _GROUP, length, PAGE_SIZE, chunks,
                1 if in_contiguous else 0,
                self.ls_steps,
                _GROUPS_PER_PROGRAM,
                num_warps=4,
            )
        else:
            turbo4_quant_paged_triton[grid](
                k, self.qk, self.sk, v, self.qv, self.sv,
                self.codebook_tensor, cache_seqlens, block_table,
                blocks_per_seq, self.token_dim // _GROUP, length, PAGE_SIZE, chunks,
                1 if in_contiguous else 0,
                self.ls_steps,
                _GROUPS_PER_PROGRAM,
                num_warps=4,
            )

    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
    ):
        self._require_alloc()
        bsz, _ = self._check_paging(cache_seqlens, block_table)
        self._check_new_rows(k, "k", bsz, length)
        self._check_new_rows(v, "v", bsz, length)
        if tuple(k.shape) != tuple(v.shape):
            raise ValueError(f"{self.cache_format} k/v shapes differ: {tuple(k.shape)} vs {tuple(v.shape)}")
        if length < 0:
            raise ValueError(f"{self.cache_format} length must be >= 0, got {length}")
        if length == 0:
            return
        k = k[:, :length].contiguous()
        v = v[:, :length].contiguous()
        self._dispatch_quant(cache_seqlens, block_table, k, v, length, True)

    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int,
    ):
        self._require_alloc()
        self._check_paging(cache_seqlens, block_table)
        self._check_paged_input(k, "k")
        self._check_paged_input(v, "v")
        if tuple(k.shape) != tuple(v.shape):
            raise ValueError(f"{self.cache_format} k/v shapes differ: {tuple(k.shape)} vs {tuple(v.shape)}")
        if length < 0:
            raise ValueError(f"{self.cache_format} length must be >= 0, got {length}")
        if length == 0:
            return
        k = k.contiguous()
        v = v.contiguous()
        self._dispatch_quant(cache_seqlens, block_table, k, v, length, False)

    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1):
        self._require_alloc()
        bsz, pages_per_seq = self._check_paging(cache_seqlens, block_table)
        if self.device.type == "cpu":
            return self._dequant_cpu_ref(cache_seqlens, block_table, sliding_window)
        k = torch.empty(self.shape, dtype=torch.half, device=self.device)
        v = torch.empty(self.shape, dtype=torch.half, device=self.device)
        if self._use_native_hip():
            ext = _get_native_ext()
            ext.turbo4_dequant_paged(
                self.qk, self.sk, k,
                self.qv, self.sv, v,
                cache_seqlens, block_table,
                PAGE_SIZE, sliding_window,
                self.kq if self.qjl else None,
                self.kr if self.qjl else None,
            )
            return k, v
        if not _has_triton:
            raise RuntimeError(
                f"CacheLayer_turbo4 on GPU requires either native HIP ext.turbo4_dequant_paged or Triton"
            )
        chunks = self._chunks_per_token()
        toks_per_seq = pages_per_seq * PAGE_SIZE
        grid = (bsz * toks_per_seq * chunks, 2)
        if self.qjl:
            turbo4_qjl_dequant_paged_triton[grid](
                self.qk, self.sk, k, self.qv, self.sv, v,
                self.kq, self.kr,
                self.codebook_tensor, cache_seqlens, block_table,
                pages_per_seq, self.token_dim // _GROUP, toks_per_seq, PAGE_SIZE, chunks,
                sliding_window,
                _GROUPS_PER_PROGRAM,
                num_warps=4,
            )
        else:
            turbo4_dequant_paged_triton[grid](
                self.qk, self.sk, k, self.qv, self.sv, v,
                self.codebook_tensor, cache_seqlens, block_table,
                pages_per_seq, self.token_dim // _GROUP, toks_per_seq, PAGE_SIZE, chunks,
                sliding_window,
                _GROUPS_PER_PROGRAM,
                num_warps=4,
            )
        return k, v

    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        if not isinstance(source, CacheLayer_turbo4) or getattr(source, "cache_format", None) != self.cache_format:
            raise ValueError(
                f"{self.cache_format} copy_page requires a matching {self.cache_format} source "
                "(no cross-format reinterpretation)"
            )
        if bool(getattr(source, "qjl", False)) != self.qjl:
            raise ValueError(f"{self.cache_format} copy_page requires matching qjl mode")
        if self.qshape_k != source.qshape_k or self.qshape_v != source.qshape_v:
            raise ValueError(f"{self.cache_format} copy_page requires identical packed bit geometry")
        if self.centroids != getattr(source, "centroids", None):
            raise ValueError(f"{self.cache_format} copy_page requires the same codebook")
        if not 0 < num_tokens <= PAGE_SIZE:
            raise ValueError(f"{self.cache_format} copy_page needs 1..{PAGE_SIZE} tokens, got {num_tokens}")
        num_pages = self.max_num_tokens // PAGE_SIZE
        if not (0 <= from_page < num_pages and 0 <= to_page < num_pages):
            raise ValueError(f"{self.cache_format} copy_page page index out of range")
        if self.qk is None or source.qk is None:
            raise RuntimeError(f"{self.cache_format} copy_page requires allocated source and destination caches")
        super().copy_page(source, from_page, to_page, num_tokens)
        if self.qjl:
            if self.kq is None or self.kr is None or source.kq is None or source.kr is None:
                raise RuntimeError("turbo4_qjl copy_page requires allocated kq/kr tensors")
            self.kq[to_page, :num_tokens, :].copy_(source.kq[from_page, :num_tokens, :], non_blocking=True)
            self.kr[to_page, :num_tokens, :].copy_(source.kr[from_page, :num_tokens, :], non_blocking=True)

    def get_tensors(self):
        # Page-indexed tensors moved/defragmented by PageTable and CPUPageCache.
        base = super().get_tensors()
        if self.qjl:
            return [*base, self.kq, self.kr]
        return base

    def get_metadata_tensors(self):
        # Immutable layer-wide state must never be moved as a cache page.
        return [self.codebook_tensor]

    def storage_size(self):
        total = super().storage_size() + _CODEBOOK_BYTES
        if self.qjl and self.qshape_s is not None:
            n_groups = int(np.prod(self.qshape_s))
            total += n_groups * (torch.int32.itemsize + torch.half.itemsize)
        return total

    def tp_export(self, plan):
        raise RuntimeError("CacheLayer_turbo4 tp_export is explicitly unsupported until validated")


__all__ = ["CacheLayer_turbo4"]
