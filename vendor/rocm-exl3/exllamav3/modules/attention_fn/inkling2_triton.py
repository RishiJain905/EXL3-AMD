"""Triton FlashAttention kernels for Inkling-2-Mini (data-dependent relative position bias + per-token sinks).

Supports:
  1. Uncached causal / sliding-window attention (conversion & parity checks).
  2. Power-of-two ring-buffer sliding-window attention (40 logical local layers, window=1024),
     with split-KV FlashDecoding for q_len <= 16 and 3-zone tiled FlashAttention for prefill.
  3. Paged FP16 and quantized (Q8/Q6/Q5/Q4/Aster5) global attention (8 logical full layers,
     up to 256K+ ctx), with log2-softmax split-KV FlashDecoding (two-loop interior/tail),
     two-loop split-KV tiled prefill, and constant-VRAM chunked Hadamard-space FP16 staging
     for quantized prefill.

Diagnostic override:
  - EXL3_INKLING2_ATTN_OPT=0 restores the legacy single-loop natural-exp kernels for A/B checks.
  - EXL3_INKLING2_FUSED_REL=0 reverts to materialized rel_logits = r @ rel_proj_h.
  - EXL3_QC_STAGING=0 disables chunked FP16 staging for quantized prefill (uses direct in-loop dequant).
"""

from __future__ import annotations

import math
import os
import torch

from ...cache import CacheLayer_quant
from ...ext import exllamav3_ext as ext
from .triton_paged import (
    has_triton,
    triton,
    tl,
    _is_rocm,
    _get_h32,
    _rot_h32,
    _qc_load_kt,
    _qc_load_v,
    _paged_kv_update_kernel,
)


_LOG2E = 1.4426950408889634
_sm_count_cache: dict[int, int] = {}
_decode_partial_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_swa_decode_plan_cache: dict[tuple[int, int, int, int, int, int, int], tuple[int, int, int, int, int, int, int, int, int, int]] = {}
_STAGE_CHUNK_MAX_TOKENS = 8192
_MAX_PREFILL_PARTIAL_BYTES = 32 * 1024 * 1024
_MAX_DECODE_CACHED_PARTIAL_BYTES = 8 * 1024 * 1024


def _attn_opt_enabled() -> bool:
    return os.environ.get("EXL3_INKLING2_ATTN_OPT", "1") != "0"


def _qc_staging_enabled() -> bool:
    return os.environ.get("EXL3_QC_STAGING", "1") != "0"


def _hip_attn_enabled() -> bool:
    # Measured on gfx1101 (#84): Triton staged prefill (1x dequant, 42.5 TFLOPS) beats
    # dense direct-dequant HIP WMMA; keep dense HIP WMMA opt-in via EXL3_INKLING2_HIP_ATTN=1,
    # while B.3a sparse prefill (2.44x-5.00x) and turbo4_qjl (exact 1-bit QJL residual)
    # automatically engage native HIP WMMA.
    return os.environ.get("EXL3_INKLING2_HIP_ATTN", "0").strip() == "1"


def _hip_fused_rel_mode() -> str:
    return os.environ.get("EXL3_INKLING2_HIP_FUSED_REL", "auto").strip().lower()


def _sparse_prefill_enabled() -> bool:
    return os.environ.get("EXL3_INKLING2_SPARSE_PREFILL", "0").strip() == "1"


def _sparse_prefill_params() -> tuple[int, int, int, int]:
    min_occ = int(os.environ.get("EXL3_INKLING2_SPARSE_MIN_OCC", "16384"))
    sink_p = int(os.environ.get("EXL3_INKLING2_SPARSE_SINK_PAGES", "4"))
    recent_p = int(os.environ.get("EXL3_INKLING2_SPARSE_RECENT_PAGES", "8"))
    topk_p = int(os.environ.get("EXL3_INKLING2_SPARSE_TOPK_PAGES", "32"))
    return min_occ, sink_p, recent_p, topk_p


def _get_or_alloc_page_k_summary(
    cache_layer,
    num_pages: int,
    n_kv_heads: int,
    head_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_min = getattr(cache_layer, "_ink2_k_min_i8", None)
    k_max = getattr(cache_layer, "_ink2_k_max_i8", None)
    k_sc = getattr(cache_layer, "_ink2_k_sum_scale", None)
    need_alloc = (
        k_min is None
        or k_max is None
        or k_sc is None
        or k_min.device != device
        or k_min.shape != (num_pages, n_kv_heads, head_dim)
    )
    if need_alloc:
        k_min = torch.zeros((num_pages, n_kv_heads, head_dim), dtype=torch.int8, device=device)
        k_max = torch.zeros((num_pages, n_kv_heads, head_dim), dtype=torch.int8, device=device)
        k_sc = torch.ones((num_pages, n_kv_heads), dtype=torch.half, device=device)
        cache_layer._ink2_k_min_i8 = k_min
        cache_layer._ink2_k_max_i8 = k_max
        cache_layer._ink2_k_sum_scale = k_sc
    return k_min, k_max, k_sc


def _resolve_hip_kv_mode(
    cache_layer,
    is_qc_direct: bool,
    qck: int,
    qcv: int,
    codebook: torch.Tensor | None,
    polynomial,
    k_qjl: torch.Tensor | None,
    k_qjl_scales: torch.Tensor | None,
) -> tuple[int, float, float]:
    """Map cache layer format to inkling2_paged_global_prefill_wmma kv_mode (or -1 if unsupported)."""
    if not is_qc_direct:
        return 0, 0.0, 0.0
    fmt = getattr(cache_layer, "cache_format", None)
    if fmt in ("turbo4", "turbo4_qjl") or (
        qck == 4 and qcv == 4 and codebook is not None and codebook.numel() == 16
    ):
        if k_qjl is not None and k_qjl_scales is not None:
            return 5, 0.0, 0.0
        return 4, 0.0, 0.0
    if qck == 4 and qcv == 4 and codebook is None:
        return 1, 0.0, 0.0
    if qck == 5 and qcv == 5 and codebook is not None and codebook.numel() == 32:
        if polynomial is not None:
            return 2, float(polynomial[0]), float(polynomial[1])
        return 3, 0.0, 0.0
    return -1, 0.0, 0.0


def _parse_tile_override(env_name: str) -> tuple[int, int, int] | None:
    raw = os.environ.get(env_name)
    if not raw or not raw.strip():
        return None
    parts = raw.strip().lower().split("x")
    if len(parts) != 3:
        return None
    return int(parts[0]), int(parts[1]), int(parts[2])


def _get_stage_chunk_max_tokens() -> int:
    raw = os.environ.get("EXL3_QC_STAGE_CHUNK")
    if raw and raw.strip():
        val = int(raw.strip())
        if val >= 256:
            return val
    return _STAGE_CHUNK_MAX_TOKENS


def _pick_staged_prefill_splits(
    programs: int,
    max_k_len: int,
    block_m: int,
    head_dim: int,
    device: torch.device,
) -> int:
    raw = os.environ.get("EXL3_QC_STAGE_SPLITS")
    if raw and raw.strip():
        val = int(raw.strip())
        if val > 0:
            return val
    return _pick_prefill_splits(programs, max_k_len, block_m, head_dim, device)


def _get_stage_num_stages(*, fused_rel: bool, head_dim: int) -> int:
    raw = os.environ.get("EXL3_QC_STAGE_STAGES")
    if raw and raw.strip():
        val = int(raw.strip())
        if val >= 1:
            return val
    # Measured on gfx1101: num_stages=2 pipelines K/V stage loads behind WMMA dots
    # (-26.5 ms/chunk at 256K with 0 extra VRAM); guard on head_dim <= 128 & materialized rel.
    return 2 if (not fused_rel and head_dim <= 128) else 1


# ==============================================================================
# On-the-fly relative position bias helpers: r @ rel_proj_h without HBM materialization
# ==============================================================================


@triton.jit
def _eval_rel_1d(
    r_tile,
    rel_proj,
    dist_1d,
    valid_n,
    offs_dr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
):
    """Compute (BLOCK_ROWS, BLOCK_N) FP32 relative logits directly via 1 tl.dot when q_len == 1."""
    in_rel_n = valid_n & (dist_1d >= 0) & (dist_1d < rel_extent)
    dist_safe_1d = tl.where(in_rel_n, dist_1d, 0)
    if d_rel == D_REL_PAD:
        mask_rp = in_rel_n[None, :]
    else:
        mask_rp = (offs_dr[:, None] < d_rel) & in_rel_n[None, :]
    rp = tl.load(
        rel_proj + offs_dr[:, None] * rel_extent + dist_safe_1d[None, :],
        mask=mask_rp,
        other=0.0,
    )
    return tl.dot(r_tile, rp)


@triton.jit
def _eval_rel_band_gathered(
    r_tile,
    rel_proj,
    d_base,
    col_mod,
    offs_dr,
    offs_n_base,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute one Toeplitz band [d_base, d_base + BLOCK_N) of r_tile @ rel_proj, permuted
    via col_mod = (m_local + BLOCK_N - 1 - n) & (BLOCK_N - 1) into FP16 output tile layout.
    """
    out = tl.zeros((BLOCK_M, BLOCK_N), tl.float16)
    if (d_base + BLOCK_N > 0) & (d_base < rel_extent):
        d_col = d_base + offs_n_base
        valid_d = (d_col >= 0) & (d_col < rel_extent)
        d_safe = tl.where(valid_d, d_col, 0)
        if d_rel == D_REL_PAD:
            mask_rp = valid_d[None, :]
        else:
            mask_rp = (offs_dr[:, None] < d_rel) & valid_d[None, :]
        rp = tl.load(
            rel_proj + offs_dr[:, None] * rel_extent + d_safe[None, :],
            mask=mask_rp,
            other=0.0,
        )
        prod = tl.dot(r_tile, rp).to(tl.float16)
        out = tl.gather(prod, col_mod, axis=1)
    return out


@triton.jit
def _eval_rel_tile_multi(
    r_tile,
    rel_proj,
    q_abs_0,
    n0,
    idx_rel,
    col_mod,
    offs_dr,
    offs_n_base,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_BANDS: tl.constexpr,
):
    """Stateless on-the-fly relative logits for arbitrary BLOCK_M / BLOCK_N ratio."""
    d_base_0 = q_abs_0 - n0 - (BLOCK_N - 1)
    rel_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float16)
    for b in tl.static_range(0, NUM_BANDS):
        d_base = d_base_0 + b * BLOCK_N
        band_g = _eval_rel_band_gathered(
            r_tile, rel_proj, d_base, col_mod, offs_dr, offs_n_base,
            rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N,
        )
        in_band = (idx_rel >= b * BLOCK_N) & (idx_rel < (b + 1) * BLOCK_N)
        rel_acc = tl.where(in_band, band_g, rel_acc)
    return rel_acc.to(tl.float32)


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _sm_count_cache.get(idx)
    if sm is None:
        sm = torch.cuda.get_device_properties(device).multi_processor_count
        _sm_count_cache[idx] = sm
    return sm


def _ensure_half_contig(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.half:
        x = x.half()
    if not x.is_contiguous():
        x = x.contiguous()
    return x


def _ensure_float_contig(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.float32:
        x = x.float()
    if not x.is_contiguous():
        x = x.contiguous()
    return x


def _ensure_sinks_contig(x: torch.Tensor) -> torch.Tensor:
    if x.dtype not in (torch.float32, torch.float16):
        x = x.float()
    if not x.is_contiguous():
        x = x.contiguous()
    return x


def _decode_tile_geometry(q_len: int, group_size: int, *, opt: bool) -> tuple[int, int, int, int]:
    block_m = triton.next_power_of_2(q_len)
    if opt:
        # Pack all GQA sibling heads into one workgroup (up to 64 rows) so K/V tiles
        # are read once per KV head during multi-token speculative verification (e.g. q_len=6).
        min_h = max(16 // block_m, 1)
        want_h = min(triton.next_power_of_2(group_size), max(64 // block_m, 1))
        block_h = max(min_h, want_h)
    else:
        block_h = max(16 // block_m, 1)
    block_rows = block_m * block_h
    h_blocks = triton.cdiv(group_size, block_h)
    return block_m, block_h, block_rows, h_blocks


def _get_decode_partials(device: torch.device, o_numel: int, ml_numel: int) -> tuple[torch.Tensor, torch.Tensor]:
    if o_numel * 4 <= _MAX_DECODE_CACHED_PARTIAL_BYTES:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        entry = _decode_partial_cache.get(idx)
        if entry is None or entry[0].numel() < o_numel or entry[1].numel() < ml_numel:
            o_cap = max(o_numel, entry[0].numel() if entry is not None else 0)
            ml_cap = max(ml_numel, entry[1].numel() if entry is not None else 0)
            o_buf = torch.empty(o_cap, dtype=torch.float32, device=device)
            ml_buf = torch.empty(ml_cap, dtype=torch.float32, device=device)
            _decode_partial_cache[idx] = (o_buf, ml_buf)
        else:
            o_buf, ml_buf = entry
        return o_buf[:o_numel], ml_buf[:ml_numel]
    return (
        torch.empty(o_numel, dtype=torch.float32, device=device),
        torch.empty(ml_numel, dtype=torch.float32, device=device),
    )


def _pick_prefill_splits(
    programs: int,
    bound_kv: int,
    block_m: int,
    head_dim: int,
    device: torch.device,
) -> int:
    if bound_kv < 8192 or programs <= 0:
        return 1
    sms = _get_sm_count(device)
    # RDNA3 reports WGP count (half CU count); target CU-level wave balance.
    eff_sms = 2 * sms if _is_rocm else sms
    best = None
    for cand in (1, 2, 3, 4, 5, 6, 8):
        cost = math.ceil(programs * cand / eff_sms) / cand + 0.03 * (cand - 1)
        if best is None or cost < best[0]:
            best = (cost, cand)
    num_splits = best[1]
    per_split_bytes = programs * block_m * head_dim * 4
    max_splits = max(1, _MAX_PREFILL_PARTIAL_BYTES // max(per_split_bytes, 1))
    return min(num_splits, max_splits)


# ==============================================================================
# Ring-buffer KV update
# ==============================================================================


@triton.jit
def _inkling2_ring_kv_update_kernel(
    k_new,
    v_new,
    k_ring,
    v_ring,
    slots,
    cache_seqlens,
    kv_len,
    n_kv_heads: tl.constexpr,
    ring_mask: tl.constexpr,
    ring_size: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)

    batch = pid_bt // kv_len
    t = pid_bt - batch * kv_len
    slot = tl.load(slots + batch)
    pos = (tl.load(cache_seqlens + batch) + t) & ring_mask

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    src = (((batch * kv_len + t) * n_kv_heads + pid_h) * head_dim + offs_d)
    dst = (((slot * ring_size + pos) * n_kv_heads + pid_h) * head_dim + offs_d)
    mask = offs_d < head_dim
    tl.store(k_ring + dst, tl.load(k_new + src, mask=mask, other=0.0), mask=mask)
    tl.store(v_ring + dst, tl.load(v_new + src, mask=mask, other=0.0), mask=mask)


# ==============================================================================
# Optimized log2-softmax SWA ring kernels (prefill & split-KV decode)
# ==============================================================================


@triton.jit
def _swa_ring_zone_loop(
    q_tile,
    r_tile,
    acc,
    m,
    l,
    g_prev,
    k_ring,
    v_ring,
    rel_logits,
    rel_proj,
    slot,
    kv_head,
    rel_base,
    q_abs_0,
    q_abs,
    valid_m,
    offs_d,
    offs_n_base,
    offs_dr,
    col_mod,
    use_cur,
    n_lo,
    n_hi,
    n_end,
    qk_scale_log2e,
    n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr,
    ring_mask: tl.constexpr,
    head_dim: tl.constexpr,
    window_left: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    for n0 in range(n_lo, n_hi, BLOCK_N):
        offs_n = n0 + offs_n_base
        pos_n = offs_n & ring_mask
        k_ptrs = k_ring + (((slot * ring_size + pos_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        if MASKED:
            valid_n = offs_n < n_end
            k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
        else:
            k_tile = tl.load(k_ptrs)
        scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

        if FUSED_REL:
            g_cur = _eval_rel_band_gathered(
                r_tile, rel_proj, q_abs_0 - n0 - (BLOCK_N - 1), col_mod, offs_dr, offs_n_base,
                rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N,
            )
            rel_val = tl.where(use_cur, g_cur, g_prev).to(tl.float32)
            g_prev = g_cur

        if MASKED:
            dist = q_abs[:, None] - offs_n[None, :]
            valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0) & (dist <= window_left)
            if not FUSED_REL:
                if window_left < rel_extent:
                    in_rel = valid
                else:
                    in_rel = valid & (dist < rel_extent)
                dist_safe = tl.where(in_rel, dist, 0)
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        else:
            if not FUSED_REL:
                dist = q_abs[:, None] - offs_n[None, :]
                if window_left < rel_extent:
                    in_rel = valid_m[:, None]
                    dist_safe = dist
                else:
                    in_rel = valid_m[:, None] & (dist < rel_extent)
                    dist_safe = tl.where(in_rel, dist, 0)
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.exp2(scores - m_new[:, None])
            alpha = tl.exp2(m - m_new)

        l = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v_ring + (((slot * ring_size + pos_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        if MASKED:
            v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        else:
            v_tile = tl.load(v_ptrs)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new
    return acc, m, l, g_prev


@triton.jit
def _inkling2_swa_ring_attn_kernel(
    q,
    k_ring,
    v_ring,
    rel_logits,
    rel_q,
    rel_proj,
    sinks,
    slots,
    cache_seqlens,
    out,
    q_len,
    kv_append_len,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr,
    ring_mask: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    window_left: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """3-zone log2-softmax causal sliding-window prefill reading from a power-of-2 ring buffer.
    Requires BLOCK_M == BLOCK_N when FUSED_REL is True (1-dot-per-tile Toeplitz carry-over).
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size
    slot = tl.load(slots + batch)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    valid_m = offs_m < q_len

    q_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_m[:, None], other=0.0)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    q_abs = total_k_len - q_len + offs_m
    qk_scale_log2e = scale * 1.4426950408889634

    n_start = tl.maximum(0, q_abs_0 - window_left)
    n_end = tl.maximum(0, tl.minimum(total_k_len, q_abs_0 + BLOCK_M))
    rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent
    offs_n_base = tl.arange(0, BLOCK_N)

    # 3-zone boundaries (aligned to steps of BLOCK_N from n_start so g_prev carries across zones):
    #   Zone 1 [n_start, int_lo): left sliding-window boundary (masked)
    #   Zone 2 [int_lo,  int_hi): fully valid interior (0 <= dist <= window_left, unmasked)
    #   Zone 3 [int_hi,  n_end):  right causal boundary (masked)
    left_tiles = tl.cdiv(tl.maximum(0, (q_abs_0 + BLOCK_M - 1 - window_left) - n_start), BLOCK_N)
    int_lo = tl.minimum(n_end, n_start + left_tiles * BLOCK_N)
    int_span = tl.maximum(0, tl.minimum(n_end, q_abs_0 + 1) - int_lo)
    int_hi = int_lo + (int_span // BLOCK_N) * BLOCK_N

    if FUSED_REL:
        offs_dr = tl.arange(0, D_REL_PAD)
        r_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * d_rel
        if d_rel == D_REL_PAD:
            r_mask = valid_m[:, None]
        else:
            r_mask = valid_m[:, None] & (offs_dr[None, :] < d_rel)
        r_tile = tl.load(rel_q + r_base[:, None] + offs_dr[None, :], mask=r_mask, other=0.0)
        offs_m_local = tl.arange(0, BLOCK_M)
        idx_rel = offs_m_local[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
        col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)
        use_cur = idx_rel < BLOCK_N
        if n_start < n_end:
            g_prev = _eval_rel_band_gathered(
                r_tile, rel_proj, q_abs_0 - n_start + 1, col_mod, offs_dr, offs_n_base,
                rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N,
            )
        else:
            g_prev = tl.zeros((BLOCK_M, BLOCK_N), tl.float16)
    else:
        offs_dr = 0
        r_tile = 0
        col_mod = 0
        use_cur = 0
        g_prev = 0

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)

    acc, m, l, g_prev = _swa_ring_zone_loop(
        q_tile, r_tile, acc, m, l, g_prev, k_ring, v_ring, rel_logits, rel_proj,
        slot, kv_head, rel_base, q_abs_0, q_abs, valid_m, offs_d, offs_n_base, offs_dr,
        col_mod, use_cur, n_start, int_lo, n_end, qk_scale_log2e,
        n_kv_heads, ring_size, ring_mask, head_dim, window_left, rel_extent,
        d_rel, D_REL_PAD, FUSED_REL, True, BLOCK_M, BLOCK_N,
    )
    acc, m, l, g_prev = _swa_ring_zone_loop(
        q_tile, r_tile, acc, m, l, g_prev, k_ring, v_ring, rel_logits, rel_proj,
        slot, kv_head, rel_base, q_abs_0, q_abs, valid_m, offs_d, offs_n_base, offs_dr,
        col_mod, use_cur, int_lo, int_hi, n_end, qk_scale_log2e,
        n_kv_heads, ring_size, ring_mask, head_dim, window_left, rel_extent,
        d_rel, D_REL_PAD, FUSED_REL, False, BLOCK_M, BLOCK_N,
    )
    acc, m, l, g_prev = _swa_ring_zone_loop(
        q_tile, r_tile, acc, m, l, g_prev, k_ring, v_ring, rel_logits, rel_proj,
        slot, kv_head, rel_base, q_abs_0, q_abs, valid_m, offs_d, offs_n_base, offs_dr,
        col_mod, use_cur, int_hi, n_end, n_end, qk_scale_log2e,
        n_kv_heads, ring_size, ring_mask, head_dim, window_left, rel_extent,
        d_rel, D_REL_PAD, FUSED_REL, True, BLOCK_M, BLOCK_N,
    )

    sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32) * 1.4426950408889634
    m_top = tl.maximum(m, sink)
    alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
    acc = acc * alpha_s[:, None]
    l = l * alpha_s + tl.exp2(sink - m_top)

    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_m[:, None])


@triton.jit
def _inkling2_swa_ring_decode_split_kernel(
    q,
    k_ring,
    v_ring,
    rel_logits,
    rel_q,
    rel_proj,
    sinks,
    slots,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    num_splits,
    q_len: tl.constexpr,
    kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr,
    ring_mask: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    window_left: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    FINAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-KV log2-softmax FlashDecoding over power-of-2 sliding-window ring cache (q_len <= 16)."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads
    slot = tl.load(slots + batch)

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h_local = h_block * BLOCK_H + (rows // BLOCK_M)
    q_head = kv_head * group_size + row_h_local
    valid_row = (row_q < q_len) & (row_h_local < group_size)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    n_lo = tl.maximum(0, total_k_len - q_len - window_left)
    n_hi = total_k_len
    if FINAL:
        s_start = n_lo
        s_end = n_hi
    else:
        span = tl.maximum(0, n_hi - n_lo)
        split_len = tl.cdiv(tl.cdiv(span, num_splits), BLOCK_N) * BLOCK_N
        s_start = n_lo + split * split_len
        s_end = tl.minimum(s_start + split_len, n_hi)
        if s_start >= s_end:
            if split < num_splits:
                ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
                tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_ROWS,), -float("inf"), tl.float32))
                tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_ROWS,), tl.float32))
            return

    offs_d = tl.arange(0, head_dim)
    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None], other=0.0)

    q_abs_0 = total_k_len - q_len
    q_abs = q_abs_0 + row_q
    qk_scale_log2e = scale * 1.4426950408889634
    rel_base = ((batch * q_len + row_q) * n_q_heads + q_head) * rel_extent

    offs_n_base = tl.arange(0, BLOCK_N)
    if FUSED_REL:
        offs_dr = tl.arange(0, D_REL_PAD)
        r_base = ((batch * q_len + row_q) * n_q_heads + q_head) * d_rel
        if d_rel == D_REL_PAD:
            r_mask = valid_row[:, None]
        else:
            r_mask = valid_row[:, None] & (offs_dr[None, :] < d_rel)
        r_tile = tl.load(rel_q + r_base[:, None] + offs_dr[None, :], mask=r_mask, other=0.0)

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, head_dim), tl.float32)

    if q_len == 1:
        q_abs_scalar = total_k_len - 1
        for n0 in range(s_start, s_end, BLOCK_N):
            offs_n = n0 + offs_n_base
            pos_n = offs_n & ring_mask
            valid_n = offs_n < s_end

            k_ptrs = k_ring + (((slot * ring_size + pos_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            dist_1d = q_abs_scalar - offs_n
            if FUSED_REL:
                rel_val = _eval_rel_1d(
                    r_tile, rel_proj, dist_1d, valid_n, offs_dr, rel_extent, d_rel, D_REL_PAD,
                )
            else:
                if window_left < rel_extent:
                    in_rel_n = valid_n
                else:
                    in_rel_n = valid_n & (dist_1d < rel_extent)
                dist_safe_1d = tl.where(in_rel_n, dist_1d, 0)
                in_rel = valid_row[:, None] & in_rel_n[None, :]
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe_1d[None, :], mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634
            valid = valid_row[:, None] & valid_n[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis=1)

            v_ptrs = v_ring + (((slot * ring_size + pos_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m = m_new
    else:
        if FUSED_REL:
            idx_rel = row_q[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
            col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)
            use_cur = idx_rel < BLOCK_N
            if s_start < s_end:
                g_prev = _eval_rel_band_gathered(
                    r_tile, rel_proj, q_abs_0 - s_start + 1, col_mod, offs_dr, offs_n_base,
                    rel_extent, d_rel, D_REL_PAD, BLOCK_ROWS, BLOCK_N,
                )
            else:
                g_prev = tl.zeros((BLOCK_ROWS, BLOCK_N), tl.float16)
        for n0 in range(s_start, s_end, BLOCK_N):
            offs_n = n0 + offs_n_base
            pos_n = offs_n & ring_mask
            valid_n = offs_n < s_end

            k_ptrs = k_ring + (((slot * ring_size + pos_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            dist = q_abs[:, None] - offs_n[None, :]
            valid = valid_row[:, None] & valid_n[None, :] & (dist >= 0) & (dist <= window_left)
            if FUSED_REL:
                g_cur = _eval_rel_band_gathered(
                    r_tile, rel_proj, q_abs_0 - n0 - (BLOCK_N - 1), col_mod, offs_dr, offs_n_base,
                    rel_extent, d_rel, D_REL_PAD, BLOCK_ROWS, BLOCK_N,
                )
                rel_val = tl.where(use_cur, g_cur, g_prev).to(tl.float32)
                g_prev = g_cur
            else:
                if window_left < rel_extent:
                    in_rel = valid
                else:
                    in_rel = valid & (dist < rel_extent)
                dist_safe = tl.where(in_rel, dist, 0)
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis=1)

            v_ptrs = v_ring + (((slot * ring_size + pos_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m = m_new

    if FINAL:
        sink_ptrs = sinks + (batch * q_len + row_q) * n_q_heads + q_head
        sink = tl.load(sink_ptrs, mask=valid_row, other=0.0).to(tl.float32) * 1.4426950408889634
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp2(sink - m_top)
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
        tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * head_dim
            tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


# ==============================================================================
# Optimized log2-softmax paged global decode kernels (two-loop interior/tail)
# ==============================================================================


@triton.jit
def _inkling2_paged_decode_split_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    rel_logits,
    rel_q,
    rel_proj,
    sinks,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    num_pages_per_seq,
    num_splits,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    FINAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    codebook=None,
    NONUNIFORM: tl.constexpr = False,
    POLYNOMIAL: tl.constexpr = None,
):
    """Split-KV log2-softmax FlashDecoding over paged FP16 or quantized (Q8/Q6/Q5/Q4/Aster5) global cache.

    Splits KV traversal into:
      Loop 1 [n_start, n_int_hi): pure unmasked interior (no causal mask, no rel_logits branch/load).
      Loop 2 [n_int_hi, n_end): rel_logits + causal tail.
    """
    pid = tl.program_id(0)
    split = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h_local = h_block * BLOCK_H + (rows // BLOCK_M)
    q_head = kv_head * group_size + row_h_local
    valid_row = (row_q < q_len) & (row_h_local < group_size)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    if FINAL:
        n_start = 0
        n_end = total_k_len
    else:
        split_len = tl.cdiv(tl.cdiv(tl.maximum(0, total_k_len), num_splits), BLOCK_N) * BLOCK_N
        n_start = split * split_len
        n_end = tl.minimum(n_start + split_len, total_k_len)
        if n_start >= n_end:
            if split < num_splits:
                ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
                tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_ROWS,), -float("inf"), tl.float32))
                tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_ROWS,), tl.float32))
            return

    offs_d = tl.arange(0, head_dim)
    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None], other=0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_ROWS, head_dim)

    q_abs_0 = total_k_len - q_len
    q_abs = q_abs_0 + row_q
    rel_min_n = q_abs_0 - rel_extent + 1
    rel_base = ((batch * q_len + row_q) * n_q_heads + q_head) * rel_extent
    qk_scale_log2e = scale * 1.4426950408889634

    n_interior_end = (tl.maximum(0, rel_min_n) // BLOCK_N) * BLOCK_N
    n_int_raw = tl.minimum(n_end, n_interior_end)
    n_int_hi = n_start + (tl.maximum(0, n_int_raw - n_start) // BLOCK_N) * BLOCK_N

    block_table_b = block_table + batch * num_pages_per_seq
    offs_n_base = tl.arange(0, BLOCK_N)

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, head_dim), tl.float32)

    # Loop 1: unmasked interior (strictly before rel_min_n and strictly causal)
    for n0 in range(n_start, n_int_hi, BLOCK_N):
        offs_n = n0 + offs_n_base
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        phys = tl.load(block_table_b + page)

        if QCK > 0:
            tok_rows = phys * page_size + page_off
            k_tile = _qc_load_kt(
                k_cache, k_scales, tok_rows, kv_head, offs_d, offs_n >= 0,
                QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
            )
        else:
            k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs)

        scores = tl.dot(q_tile, k_tile) * qk_scale_log2e
        m_new = tl.maximum(m, tl.max(scores, axis=1))
        p = tl.exp2(scores - m_new[:, None])
        alpha = tl.exp2(m - m_new)
        l = l * alpha + tl.sum(p, axis=1)

        if QCV > 0:
            tok_rows_v = phys * page_size + page_off
            v_tile = _qc_load_v(
                v_cache, v_scales, tok_rows_v, kv_head, offs_d, offs_n >= 0,
                QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
            )
        else:
            v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    # Loop 2: rel_logits + causal boundary tail
    if n_int_hi < n_end:
        if FUSED_REL:
            offs_dr = tl.arange(0, D_REL_PAD)
            r_base = ((batch * q_len + row_q) * n_q_heads + q_head) * d_rel
            if d_rel == D_REL_PAD:
                r_mask = valid_row[:, None]
            else:
                r_mask = valid_row[:, None] & (offs_dr[None, :] < d_rel)
            r_tile = tl.load(rel_q + r_base[:, None] + offs_dr[None, :], mask=r_mask, other=0.0)
            if q_len > 1:
                idx_rel = row_q[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
                col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)
                use_cur = idx_rel < BLOCK_N
                g_prev = _eval_rel_band_gathered(
                    r_tile, rel_proj, q_abs_0 - n_int_hi + 1, col_mod, offs_dr, offs_n_base,
                    rel_extent, d_rel, D_REL_PAD, BLOCK_ROWS, BLOCK_N,
                )

        for n0 in range(n_int_hi, n_end, BLOCK_N):
            offs_n = n0 + offs_n_base
            valid_n = offs_n < n_end
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(block_table_b + page, mask=valid_n, other=0)

            if QCK > 0:
                tok_rows = phys * page_size + page_off
                k_tile = _qc_load_kt(
                    k_cache, k_scales, tok_rows, kv_head, offs_d, valid_n,
                    QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
                )
            else:
                k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
                k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)

            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e
            dist = q_abs[:, None] - offs_n[None, :]
            valid = valid_row[:, None] & valid_n[None, :] & (dist >= 0)
            if FUSED_REL:
                if q_len == 1:
                    rel_val = _eval_rel_1d(
                        r_tile, rel_proj, (total_k_len - 1) - offs_n, valid_n, offs_dr,
                        rel_extent, d_rel, D_REL_PAD,
                    )
                else:
                    g_cur = _eval_rel_band_gathered(
                        r_tile, rel_proj, q_abs_0 - n0 - (BLOCK_N - 1), col_mod, offs_dr, offs_n_base,
                        rel_extent, d_rel, D_REL_PAD, BLOCK_ROWS, BLOCK_N,
                    )
                    rel_val = tl.where(use_cur, g_cur, g_prev).to(tl.float32)
                    g_prev = g_cur
            else:
                in_rel = valid & (dist < rel_extent)
                dist_safe = tl.where(in_rel, dist, 0)
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis=1)

            if QCV > 0:
                tok_rows_v = phys * page_size + page_off
                v_tile = _qc_load_v(
                    v_cache, v_scales, tok_rows_v, kv_head, offs_d, valid_n,
                    QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
                )
            else:
                v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m = m_new

    if FINAL:
        sink_ptrs = sinks + (batch * q_len + row_q) * n_q_heads + q_head
        sink = tl.load(sink_ptrs, mask=valid_row, other=0.0).to(tl.float32) * 1.4426950408889634
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp2(sink - m_top)
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QCV > 0:
            out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, head_dim)
        out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
        tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * head_dim
            tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


@triton.jit
def _inkling2_paged_decode_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    sinks,
    num_splits: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    USE_LOG2: tl.constexpr = True,
):
    """Parallel split-KV reduction with per-token, per-head sinks (shared by SWA & paged global decode)."""
    task = tl.program_id(0)
    q_head = task % n_q_heads
    row_q = (task // n_q_heads) % q_len
    batch = task // (n_q_heads * q_len)
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size
    sibling = q_head % group_size
    pid = (batch * n_kv_heads + kv_head) * tl.cdiv(group_size, BLOCK_H) + sibling // BLOCK_H
    row = (sibling % BLOCK_H) * BLOCK_M + row_q

    split = tl.arange(0, BLOCK_SPLITS)
    live = split < num_splits
    ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2 + row * 2
    m = tl.load(partial_ml + ml_base, mask=live, other=-float("inf"))
    l = tl.load(partial_ml + ml_base + 1, mask=live, other=0.0)

    sink = tl.load(sinks + task).to(tl.float32)
    if USE_LOG2:
        sink = sink * 1.4426950408889634
    maximum = tl.maximum(tl.max(m, axis=0), sink)
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    active = live & (m != -float("inf"))
    if USE_LOG2:
        weight = tl.where(active, tl.exp2(m - safe_maximum), 0.0)
        denominator = tl.sum(l * weight, axis=0) + tl.exp2(sink - safe_maximum)
    else:
        weight = tl.where(active, tl.exp(m - safe_maximum), 0.0)
        denominator = tl.sum(l * weight, axis=0) + tl.exp(sink - safe_maximum)

    d = tl.arange(0, head_dim)
    po_base = ((pid * num_splits + split) * BLOCK_ROWS + row) * head_dim
    partial = tl.load(partial_o + po_base[:, None] + d[None, :], mask=active[:, None], other=0.0)
    value = tl.sum(partial * weight[:, None], axis=0) / tl.where(denominator == 0.0, 1.0, denominator)
    if QCV > 0:
        value = value.to(tl.float16).to(tl.float32)
        for bit in tl.static_range(0, 5):
            peer = tl.gather(value, d ^ (1 << bit), axis=0)
            value = tl.where((d & (1 << bit)) == 0, value + peer, peer - value)
        value *= tl.load(h32).to(tl.float32)
    tl.store(out + task * head_dim + d, value.to(tl.float16))


# ==============================================================================
# Optimized log2-softmax paged global prefill kernels (two-loop + split-KV + chunked QC staging)
# ==============================================================================


@triton.jit
def _inkling2_qc_stage_chunk_kernel(
    k_cache,
    k_scales,
    v_cache,
    v_scales,
    block_table,
    cache_seqlens,
    k_stage,
    v_stage,
    chunk_start,
    chunk_len,
    stage_stride,
    kv_append_len,
    num_pages_per_seq,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_T: tl.constexpr,
    codebook=None,
    NONUNIFORM: tl.constexpr = False,
    POLYNOMIAL: tl.constexpr = None,
):
    """Dequantize one KV chunk [chunk_start, chunk_start + chunk_len) into contiguous Hadamard-space FP16.

    Output layout is (bsz, n_kv_heads, stage_stride, head_dim) for contiguous coalesced writes and
    contiguous FP16 FlashAttention reads. Works uniformly for Q4/Q5/Q6/Q8 and Aster5 caches.
    """
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // n_kv_heads
    kv_head = pid_bh - batch * n_kv_heads

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    t0 = pid_t * BLOCK_T
    if chunk_start + t0 >= total_k_len:
        return

    offs_t = t0 + tl.arange(0, BLOCK_T)
    offs_n = chunk_start + offs_t
    valid_t = (offs_t < chunk_len) & (offs_n < total_k_len)

    page = offs_n // page_size
    page_off = offs_n - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page, mask=valid_t, other=0)
    tok_rows = phys * page_size + page_off
    offs_d = tl.arange(0, head_dim)

    dst_base = pid_bh * stage_stride * head_dim
    dst_ptrs = dst_base + offs_t[:, None] * head_dim + offs_d[None, :]

    k_tile = _qc_load_v(
        k_cache, k_scales, tok_rows, kv_head, offs_d, valid_t,
        QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
    )
    tl.store(k_stage + dst_ptrs, k_tile, mask=valid_t[:, None])

    v_tile = _qc_load_v(
        v_cache, v_scales, tok_rows, kv_head, offs_d, valid_t,
        QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
    )
    tl.store(v_stage + dst_ptrs, v_tile, mask=valid_t[:, None])


@triton.jit
def _inkling2_staged_prefill_chunk_kernel(
    q_rot,
    k_stage,
    v_stage,
    cache_seqlens,
    rel_logits,
    rel_q,
    rel_proj,
    sinks,
    out,
    partial_o,
    partial_ml,
    h32,
    chunk_start,
    chunk_end,
    stage_stride,
    q_len,
    kv_append_len,
    num_splits,
    IS_FIRST_CHUNK: tl.constexpr,
    FINALIZE: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    APPLY_H32_OUT: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NUM_BANDS: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Contiguous FP16 FlashAttention over one staged Hadamard-space KV chunk with two-loop interior/tail."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    split = tl.program_id(2)

    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    rows = tl.arange(0, BLOCK_M)
    valid_m = offs_m < q_len

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    n_hi = tl.maximum(0, tl.minimum(total_k_len, q_abs_0 + BLOCK_M))

    c_lo = chunk_start
    c_hi = tl.minimum(chunk_end, n_hi)
    if IS_SPLIT:
        span = tl.cdiv(tl.cdiv(tl.maximum(0, c_hi - c_lo), num_splits), BLOCK_N) * BLOCK_N
        s_lo = c_lo + split * span
        s_hi = tl.minimum(s_lo + span, c_hi)
    else:
        s_lo = c_lo
        s_hi = c_hi

    if not IS_FIRST_CHUNK and not FINALIZE and s_lo >= s_hi:
        return

    if WIDE_INDEX:
        pid_lin = ((pid_m * tl.num_programs(1) + pid_bh) * num_splits + split).to(tl.int64)
        row64 = (batch * q_len + offs_m[:, None]).to(tl.int64)
    else:
        pid_lin = (pid_m * tl.num_programs(1) + pid_bh) * num_splits + split
        row64 = batch * q_len + offs_m[:, None]
    po_base = pid_lin * BLOCK_M * head_dim
    ml_base = pid_lin * BLOCK_M * 2

    if IS_FIRST_CHUNK:
        m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l = tl.full((BLOCK_M,), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_M, head_dim), tl.float32)
    else:
        m = tl.load(partial_ml + ml_base + rows * 2)
        l = tl.load(partial_ml + ml_base + rows * 2 + 1)
        acc = tl.load(
            partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :],
            mask=(m != -float("inf"))[:, None],
            other=0.0,
        )

    if s_lo < s_hi:
        q_ptrs = q_rot + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
        q_tile = tl.load(q_ptrs, mask=valid_m[:, None], other=0.0)

        q_abs = total_k_len - q_len + offs_m
        rel_min_n = q_abs_0 - rel_extent + 1
        rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent
        qk_scale_log2e = scale * 1.4426950408889634

        n_interior_end = (tl.maximum(0, rel_min_n) // BLOCK_N) * BLOCK_N
        n_int_raw = tl.minimum(s_hi, n_interior_end)
        n_int_hi = s_lo + (tl.maximum(0, n_int_raw - s_lo) // BLOCK_N) * BLOCK_N

        kv_bh = batch * n_kv_heads + kv_head
        k_stage_bh = k_stage + kv_bh * stage_stride * head_dim
        v_stage_bh = v_stage + kv_bh * stage_stride * head_dim
        offs_n_base = tl.arange(0, BLOCK_N)

        # Loop 1: unmasked interior (contiguous FP16, zero masks, zero rel_logits)
        for n0 in range(s_lo, n_int_hi, BLOCK_N):
            local_n = (n0 - chunk_start) + offs_n_base
            k_tile = tl.load(k_stage_bh + local_n[None, :] * head_dim + offs_d[:, None])
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.exp2(scores - m_new[:, None])
            alpha = tl.exp2(m - m_new)
            l = l * alpha + tl.sum(p, axis=1)

            v_tile = tl.load(v_stage_bh + local_n[:, None] * head_dim + offs_d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m = m_new

        # Loop 2: rel_logits + causal tail
        if n_int_hi < s_hi:
            if FUSED_REL:
                offs_dr = tl.arange(0, D_REL_PAD)
                r_ptrs = rel_q + ((row64 * n_q_heads + q_head) * d_rel + offs_dr[None, :])
                if d_rel == D_REL_PAD:
                    r_mask = valid_m[:, None]
                else:
                    r_mask = valid_m[:, None] & (offs_dr[None, :] < d_rel)
                r_tile = tl.load(r_ptrs, mask=r_mask, other=0.0)
                idx_rel = rows[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
                col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)

            for n0 in range(n_int_hi, s_hi, BLOCK_N):
                offs_n = n0 + offs_n_base
                valid_n = offs_n < s_hi
                local_n = offs_n - chunk_start
                k_tile = tl.load(
                    k_stage_bh + local_n[None, :] * head_dim + offs_d[:, None],
                    mask=valid_n[None, :],
                    other=0.0,
                )
                scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

                dist = q_abs[:, None] - offs_n[None, :]
                valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0)
                if FUSED_REL:
                    rel_val = _eval_rel_tile_multi(
                        r_tile, rel_proj, q_abs_0, n0, idx_rel, col_mod, offs_dr, offs_n_base,
                        rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N, NUM_BANDS,
                    )
                else:
                    in_rel = valid & (dist < rel_extent)
                    dist_safe = tl.where(in_rel, dist, 0)
                    rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
                scores = scores + rel_val * 1.4426950408889634
                scores = tl.where(valid, scores, -float("inf"))

                m_new = tl.maximum(m, tl.max(scores, axis=1))
                m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
                p = tl.exp2(scores - m_exp[:, None])
                p = tl.where(valid, p, 0.0)
                alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
                l = l * alpha + tl.sum(p, axis=1)

                v_tile = tl.load(
                    v_stage_bh + local_n[:, None] * head_dim + offs_d[None, :],
                    mask=valid_n[:, None],
                    other=0.0,
                )
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
                m = m_new

    if FINALIZE:
        sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
        sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32) * 1.4426950408889634
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp2(sink - m_top)
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if APPLY_H32_OUT:
            out_tile = _rot_h32(out_tile, h32, BLOCK_M, head_dim)
        out_ptrs = out + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
        tl.store(out_ptrs, out_tile.to(tl.float16), mask=valid_m[:, None])
    else:
        tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
        tl.store(partial_ml + ml_base + rows * 2, m)
        tl.store(partial_ml + ml_base + rows * 2 + 1, l)


@triton.jit
def _inkling2_paged_prefill_inner(
    q_tile,
    r_tile,
    acc,
    m,
    l,
    k_cache,
    v_cache,
    block_table_b,
    k_scales,
    v_scales,
    rel_logits,
    rel_proj,
    kv_head,
    rel_base,
    q_abs_0,
    q_abs,
    valid_m,
    offs_n_base,
    offs_dr,
    idx_rel,
    col_mod,
    n_lo,
    n_hi,
    qk_scale_log2e,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NUM_BANDS: tl.constexpr,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    codebook=None,
    NONUNIFORM: tl.constexpr = False,
    POLYNOMIAL: tl.constexpr = None,
):
    offs_d = tl.arange(0, head_dim)
    for n0 in range(n_lo, n_hi, BLOCK_N):
        offs_n = n0 + offs_n_base
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        if MASKED:
            valid_n = offs_n < n_hi
            phys = tl.load(block_table_b + page, mask=valid_n, other=0)
        else:
            phys = tl.load(block_table_b + page)

        if QCK > 0:
            tok_rows = phys * page_size + page_off
            if MASKED:
                k_tile = _qc_load_kt(
                    k_cache, k_scales, tok_rows, kv_head, offs_d, valid_n,
                    QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
                )
            else:
                k_tile = _qc_load_kt(
                    k_cache, k_scales, tok_rows, kv_head, offs_d, offs_n >= 0,
                    QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
                )
        else:
            k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            if MASKED:
                k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
            else:
                k_tile = tl.load(k_ptrs)

        scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

        if MASKED:
            dist = q_abs[:, None] - offs_n[None, :]
            valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0)
            if FUSED_REL:
                rel_val = _eval_rel_tile_multi(
                    r_tile, rel_proj, q_abs_0, n0, idx_rel, col_mod, offs_dr, offs_n_base,
                    rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N, NUM_BANDS,
                )
            else:
                in_rel = valid & (dist < rel_extent)
                dist_safe = tl.where(in_rel, dist, 0)
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        else:
            m_new = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.exp2(scores - m_new[:, None])
            alpha = tl.exp2(m - m_new)

        l = l * alpha + tl.sum(p, axis=1)

        if QCV > 0:
            tok_rows_v = phys * page_size + page_off
            if MASKED:
                v_tile = _qc_load_v(
                    v_cache, v_scales, tok_rows_v, kv_head, offs_d, valid_n,
                    QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
                )
            else:
                v_tile = _qc_load_v(
                    v_cache, v_scales, tok_rows_v, kv_head, offs_d, offs_n >= 0,
                    QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL,
                )
        else:
            v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            if MASKED:
                v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            else:
                v_tile = tl.load(v_ptrs)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new
    return acc, m, l


@triton.jit
def _inkling2_paged_prefill_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    rel_logits,
    rel_q,
    rel_proj,
    sinks,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    q_len,
    kv_append_len,
    num_pages_per_seq,
    num_splits,
    IS_SPLIT: tl.constexpr,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NUM_BANDS: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    codebook=None,
    NONUNIFORM: tl.constexpr = False,
    POLYNOMIAL: tl.constexpr = None,
):
    """Two-loop log2-softmax split-KV causal prefill over paged FP16 or quantized global KV cache."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    split = tl.program_id(2)

    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    n_hi = tl.maximum(0, tl.minimum(total_k_len, q_abs_0 + BLOCK_M))

    if IS_SPLIT:
        span = tl.cdiv(tl.cdiv(n_hi, num_splits), BLOCK_N) * BLOCK_N
        s_lo = split * span
        s_hi = tl.minimum(s_lo + span, n_hi)
        if s_lo >= s_hi:
            if WIDE_INDEX:
                pid_lin = ((pid_m * tl.num_programs(1) + pid_bh) * num_splits + split).to(tl.int64)
            else:
                pid_lin = (pid_m * tl.num_programs(1) + pid_bh) * num_splits + split
            rows = tl.arange(0, BLOCK_M)
            ml_base = pid_lin * BLOCK_M * 2
            tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_M,), -float("inf"), tl.float32))
            tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_M,), tl.float32))
            return
    else:
        s_lo = 0
        s_hi = n_hi

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    valid_m = offs_m < q_len

    if WIDE_INDEX:
        row64 = (batch * q_len + offs_m[:, None]).to(tl.int64)
    else:
        row64 = batch * q_len + offs_m[:, None]
    q_ptrs = q + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
    q_tile = tl.load(q_ptrs, mask=valid_m[:, None], other=0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_M, head_dim)

    q_abs = total_k_len - q_len + offs_m
    rel_min_n = q_abs_0 - rel_extent + 1
    qk_scale_log2e = scale * 1.4426950408889634

    n_interior_end = (tl.maximum(0, rel_min_n) // BLOCK_N) * BLOCK_N
    n_int_raw = tl.minimum(s_hi, n_interior_end)
    n_int_hi = s_lo + (tl.maximum(0, n_int_raw - s_lo) // BLOCK_N) * BLOCK_N

    rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent
    block_table_b = block_table + batch * num_pages_per_seq
    offs_n_base = tl.arange(0, BLOCK_N)

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)

    # Loop 1: unmasked interior (zero causal mask, zero rel_logits)
    acc, m, l = _inkling2_paged_prefill_inner(
        q_tile, 0, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales,
        rel_logits, rel_proj, kv_head, rel_base, q_abs_0, q_abs, valid_m, offs_n_base,
        0, 0, 0, s_lo, n_int_hi, qk_scale_log2e,
        n_kv_heads, page_size, head_dim, rel_extent, d_rel, D_REL_PAD, False, NUM_BANDS,
        QCK, QCV, False, BLOCK_M, BLOCK_N,
        codebook, NONUNIFORM, POLYNOMIAL,
    )
    # Loop 2: rel_logits + causal tail
    if n_int_hi < s_hi:
        if FUSED_REL:
            offs_dr = tl.arange(0, D_REL_PAD)
            r_ptrs = rel_q + ((row64 * n_q_heads + q_head) * d_rel + offs_dr[None, :])
            if d_rel == D_REL_PAD:
                r_mask = valid_m[:, None]
            else:
                r_mask = valid_m[:, None] & (offs_dr[None, :] < d_rel)
            r_tile = tl.load(r_ptrs, mask=r_mask, other=0.0)
            idx_rel = tl.arange(0, BLOCK_M)[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
            col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)
        else:
            offs_dr = 0
            r_tile = 0
            idx_rel = 0
            col_mod = 0
        acc, m, l = _inkling2_paged_prefill_inner(
            q_tile, r_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales,
            rel_logits, rel_proj, kv_head, rel_base, q_abs_0, q_abs, valid_m, offs_n_base,
            offs_dr, idx_rel, col_mod, n_int_hi, s_hi, qk_scale_log2e,
            n_kv_heads, page_size, head_dim, rel_extent, d_rel, D_REL_PAD, FUSED_REL, NUM_BANDS,
            QCK, QCV, True, BLOCK_M, BLOCK_N,
            codebook, NONUNIFORM, POLYNOMIAL,
        )

    if IS_SPLIT:
        if WIDE_INDEX:
            pid_lin = ((pid_m * tl.num_programs(1) + pid_bh) * num_splits + split).to(tl.int64)
        else:
            pid_lin = (pid_m * tl.num_programs(1) + pid_bh) * num_splits + split
        rows = tl.arange(0, BLOCK_M)
        po_base = pid_lin * BLOCK_M * head_dim
        tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
        ml_base = pid_lin * BLOCK_M * 2
        tl.store(partial_ml + ml_base + rows * 2, m)
        tl.store(partial_ml + ml_base + rows * 2 + 1, l)
    else:
        sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
        sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32) * 1.4426950408889634
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp2(sink - m_top)

        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QCV > 0:
            out_tile = _rot_h32(out_tile, h32, BLOCK_M, head_dim)
        out_ptrs = out + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
        tl.store(out_ptrs, out_tile.to(tl.float16), mask=valid_m[:, None])


@triton.jit
def _inkling2_paged_prefill_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    sinks,
    num_splits,
    QCV: tl.constexpr,
    q_len,
    n_q_heads: tl.constexpr,
    head_dim: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Combine split-KV prefill log2 partials with per-token, per-head sinks and optional H32 rotation."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    rows = tl.arange(0, BLOCK_M)
    valid_m = offs_m < q_len

    if WIDE_INDEX:
        pid_lin = ((pid_m * tl.num_programs(1) + pid_bh) * num_splits).to(tl.int64)
        row64 = (batch * q_len + offs_m[:, None]).to(tl.int64)
    else:
        pid_lin = (pid_m * tl.num_programs(1) + pid_bh) * num_splits
        row64 = batch * q_len + offs_m[:, None]

    m_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    for sp in range(num_splits):
        m_s = tl.load(partial_ml + (pid_lin + sp) * BLOCK_M * 2 + rows * 2)
        m_max = tl.maximum(m_max, m_s)

    sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32) * 1.4426950408889634
    m_max = tl.maximum(m_max, sink)
    m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)

    l_sum = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)
    for sp in range(num_splits):
        ml_base = (pid_lin + sp) * BLOCK_M * 2
        m_s = tl.load(partial_ml + ml_base + rows * 2)
        l_s = tl.load(partial_ml + ml_base + rows * 2 + 1)
        active = m_s != -float("inf")
        w = tl.where(active, tl.exp2(m_s - m_safe), 0.0)
        o_s = tl.load(
            partial_o + (pid_lin + sp) * BLOCK_M * head_dim + rows[:, None] * head_dim + offs_d[None, :],
            mask=active[:, None],
            other=0.0,
        )
        acc += o_s * w[:, None]
        l_sum += l_s * w

    l_sum += tl.exp2(sink - m_safe)
    out_tile = acc / tl.where(l_sum[:, None] == 0.0, 1.0, l_sum[:, None])
    if QCV > 0:
        out_tile = _rot_h32(out_tile, h32, BLOCK_M, head_dim)
    out_ptrs = out + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
    tl.store(out_ptrs, out_tile.to(tl.float16), mask=valid_m[:, None])


# ==============================================================================
# Optimized log2-softmax uncached attention kernel
# ==============================================================================


@triton.jit
def _inkling2_nocache_attn_kernel(
    q,
    k,
    v,
    rel_logits,
    rel_q,
    rel_proj,
    sinks,
    out,
    q_len,
    kv_len,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    window_left: tl.constexpr,
    rel_extent: tl.constexpr,
    d_rel: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    FUSED_REL: tl.constexpr,
    NUM_BANDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Uncached log2-softmax causal / sliding-window attention with relative position bias and sinks."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    valid_m = offs_m < q_len

    q_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_m[:, None], other=0.0)

    q_abs_0 = kv_len - q_len + pid_m * BLOCK_M
    q_abs = kv_len - q_len + offs_m
    n_start = tl.maximum(0, q_abs_0 - window_left) if window_left >= 0 else 0
    n_end = tl.maximum(0, tl.minimum(kv_len, q_abs_0 + BLOCK_M))
    rel_min_n = q_abs_0 - rel_extent + 1
    qk_scale_log2e = scale * 1.4426950408889634

    rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent
    offs_n_base = tl.arange(0, BLOCK_N)

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)

    if window_left < 0:
        n_interior_end = (tl.maximum(0, rel_min_n) // BLOCK_N) * BLOCK_N
        n_int_hi = (tl.minimum(n_end, n_interior_end) // BLOCK_N) * BLOCK_N
        # Loop 1: unmasked interior (no rel_logits, no causal mask)
        for n0 in range(0, n_int_hi, BLOCK_N):
            offs_n = n0 + offs_n_base
            k_ptrs = k + (((batch * kv_len + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.exp2(scores - m_new[:, None])
            alpha = tl.exp2(m - m_new)
            l = l * alpha + tl.sum(p, axis=1)

            v_ptrs = v + (((batch * kv_len + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m = m_new

        # Loop 2: rel_logits + causal tail
        if n_int_hi < n_end:
            if FUSED_REL:
                offs_dr = tl.arange(0, D_REL_PAD)
                r_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * d_rel
                if d_rel == D_REL_PAD:
                    r_mask = valid_m[:, None]
                else:
                    r_mask = valid_m[:, None] & (offs_dr[None, :] < d_rel)
                r_tile = tl.load(rel_q + r_base[:, None] + offs_dr[None, :], mask=r_mask, other=0.0)
                idx_rel = tl.arange(0, BLOCK_M)[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
                col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)

            for n0 in range(n_int_hi, n_end, BLOCK_N):
                offs_n = n0 + offs_n_base
                valid_n = offs_n < n_end
                k_ptrs = k + (((batch * kv_len + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
                k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
                scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

                dist = q_abs[:, None] - offs_n[None, :]
                valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0)
                if FUSED_REL:
                    rel_val = _eval_rel_tile_multi(
                        r_tile, rel_proj, q_abs_0, n0, idx_rel, col_mod, offs_dr, offs_n_base,
                        rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N, NUM_BANDS,
                    )
                else:
                    in_rel = valid & (dist < rel_extent)
                    dist_safe = tl.where(in_rel, dist, 0)
                    rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
                scores = scores + rel_val * 1.4426950408889634
                scores = tl.where(valid, scores, -float("inf"))

                m_new = tl.maximum(m, tl.max(scores, axis=1))
                m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
                p = tl.exp2(scores - m_exp[:, None])
                p = tl.where(valid, p, 0.0)
                alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
                l = l * alpha + tl.sum(p, axis=1)

                v_ptrs = v + (((batch * kv_len + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
                m = m_new
    else:
        if FUSED_REL:
            offs_dr = tl.arange(0, D_REL_PAD)
            r_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * d_rel
            if d_rel == D_REL_PAD:
                r_mask = valid_m[:, None]
            else:
                r_mask = valid_m[:, None] & (offs_dr[None, :] < d_rel)
            r_tile = tl.load(rel_q + r_base[:, None] + offs_dr[None, :], mask=r_mask, other=0.0)
            idx_rel = tl.arange(0, BLOCK_M)[:, None] + (BLOCK_N - 1) - offs_n_base[None, :]
            col_mod = (idx_rel & (BLOCK_N - 1)).to(tl.int32)

        for n0 in range(n_start, n_end, BLOCK_N):
            offs_n = n0 + offs_n_base
            valid_n = offs_n < n_end
            k_ptrs = k + (((batch * kv_len + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            dist = q_abs[:, None] - offs_n[None, :]
            valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0) & (dist <= window_left)
            if FUSED_REL:
                rel_val = _eval_rel_tile_multi(
                    r_tile, rel_proj, q_abs_0, n0, idx_rel, col_mod, offs_dr, offs_n_base,
                    rel_extent, d_rel, D_REL_PAD, BLOCK_M, BLOCK_N, NUM_BANDS,
                )
            else:
                if window_left < rel_extent:
                    in_rel = valid
                else:
                    in_rel = valid & (dist < rel_extent)
                dist_safe = tl.where(in_rel, dist, 0)
                rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val * 1.4426950408889634
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis=1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            p = tl.where(valid, p, 0.0)
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis=1)

            v_ptrs = v + (((batch * kv_len + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
            m = m_new

    sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32) * 1.4426950408889634
    m_top = tl.maximum(m, sink)
    alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
    acc = acc * alpha_s[:, None]
    l = l * alpha_s + tl.exp2(sink - m_top)

    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_m[:, None])


# ==============================================================================
# Legacy baseline kernels (diagnostic A/B fallback via EXL3_INKLING2_ATTN_OPT=0)
# ==============================================================================


@triton.jit
def _inkling2_swa_ring_attn_legacy_kernel(
    q, k_ring, v_ring, rel_logits, sinks, slots, cache_seqlens, out,
    q_len, kv_append_len,
    n_q_heads: tl.constexpr, n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr, ring_mask: tl.constexpr, head_dim: tl.constexpr,
    scale: tl.constexpr, window_left: tl.constexpr, rel_extent: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    kv_head = q_head // (n_q_heads // n_kv_heads)
    slot = tl.load(slots + batch)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    valid_m = offs_m < q_len

    q_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_m[:, None], other=0.0)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    q_abs = total_k_len - q_len + offs_m
    n_start = tl.maximum(0, q_abs_0 - window_left)
    n_end = tl.maximum(0, tl.minimum(total_k_len, q_abs_0 + BLOCK_M))
    rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        pos_n = offs_n & ring_mask
        valid_n = offs_n < n_end
        k_ptrs = k_ring + (((slot * ring_size + pos_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
        scores = tl.dot(q_tile, k_tile) * scale

        dist = q_abs[:, None] - offs_n[None, :]
        valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0) & (dist <= window_left)
        in_rel = valid & (dist < rel_extent)
        dist_safe = tl.where(in_rel, dist, 0)
        rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rel_val, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.where(valid, tl.exp(scores - m_exp[:, None]), 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v_ring + (((slot * ring_size + pos_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32)
    m_top = tl.maximum(m, sink)
    alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
    acc = acc * alpha_s[:, None]
    l = l * alpha_s + tl.exp(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_m[:, None])


@triton.jit
def _inkling2_swa_ring_decode_legacy_kernel(
    q, k_ring, v_ring, rel_logits, sinks, slots, cache_seqlens, out,
    q_len: tl.constexpr, kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr, n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr, ring_mask: tl.constexpr, head_dim: tl.constexpr,
    scale: tl.constexpr, window_left: tl.constexpr, rel_extent: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads
    slot = tl.load(slots + batch)

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h_local = h_block * BLOCK_H + (rows // BLOCK_M)
    q_head = kv_head * group_size + row_h_local
    valid_row = (row_q < q_len) & (row_h_local < group_size)

    offs_d = tl.arange(0, head_dim)
    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None], other=0.0)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs = total_k_len - q_len + row_q
    n_start = tl.maximum(0, total_k_len - q_len - window_left)
    n_end = total_k_len
    rel_base = ((batch * q_len + row_q) * n_q_heads + q_head) * rel_extent

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        pos_n = offs_n & ring_mask
        valid_n = offs_n < n_end
        k_ptrs = k_ring + (((slot * ring_size + pos_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
        scores = tl.dot(q_tile, k_tile) * scale

        dist = q_abs[:, None] - offs_n[None, :]
        valid = valid_row[:, None] & valid_n[None, :] & (dist >= 0) & (dist <= window_left)
        in_rel = valid & (dist < rel_extent)
        dist_safe = tl.where(in_rel, dist, 0)
        rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rel_val, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.where(valid, tl.exp(scores - m_exp[:, None]), 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v_ring + (((slot * ring_size + pos_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    sink_ptrs = sinks + (batch * q_len + row_q) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_row, other=0.0).to(tl.float32)
    m_top = tl.maximum(m, sink)
    alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
    acc = acc * alpha_s[:, None]
    l = l * alpha_s + tl.exp(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_row[:, None])


@triton.jit
def _inkling2_paged_decode_split_legacy_kernel(
    q, k_cache, v_cache, block_table, cache_seqlens, rel_logits, sinks,
    out, partial_o, partial_ml, k_scales, v_scales, h32,
    split_len, num_pages_per_seq, num_splits,
    QCK: tl.constexpr, QCV: tl.constexpr, q_len: tl.constexpr, kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr, n_kv_heads: tl.constexpr, page_size: tl.constexpr, head_dim: tl.constexpr,
    scale: tl.constexpr, rel_extent: tl.constexpr, FINAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_N: tl.constexpr,
    codebook=None, NONUNIFORM: tl.constexpr = False, POLYNOMIAL: tl.constexpr = None,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h_local = h_block * BLOCK_H + (rows // BLOCK_M)
    q_head = kv_head * group_size + row_h_local
    valid_row = (row_q < q_len) & (row_h_local < group_size)

    offs_d = tl.arange(0, head_dim)
    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None], other=0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_ROWS, head_dim)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs = total_k_len - q_len + row_q
    rel_min_n = total_k_len - q_len - rel_extent + 1
    rel_base = ((batch * q_len + row_q) * n_q_heads + q_head) * rel_extent

    n_start = split * split_len
    n_end = tl.minimum(n_start + split_len, total_k_len)

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < n_end
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        phys = tl.load(block_table + batch * num_pages_per_seq + page, mask=valid_n, other=0)

        if QCK > 0:
            tok_rows = phys * page_size + page_off
            k_tile = _qc_load_kt(k_cache, k_scales, tok_rows, kv_head, offs_d, valid_n, QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL)
        else:
            k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)

        scores = tl.dot(q_tile, k_tile) * scale
        valid = valid_row[:, None] & valid_n[None, :] & (offs_n[None, :] <= q_abs[:, None])
        if n0 + BLOCK_N > rel_min_n:
            dist = q_abs[:, None] - offs_n[None, :]
            in_rel = valid & (dist >= 0) & (dist < rel_extent)
            dist_safe = tl.where(in_rel, dist, 0)
            rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.where(valid, tl.exp(scores - m_exp[:, None]), 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l = l * alpha + tl.sum(p, axis=1)

        if QCV > 0:
            tok_rows_v = phys * page_size + page_off
            v_tile = _qc_load_v(v_cache, v_scales, tok_rows_v, kv_head, offs_d, valid_n, QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL)
        else:
            v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    if FINAL:
        sink_ptrs = sinks + (batch * q_len + row_q) * n_q_heads + q_head
        sink = tl.load(sink_ptrs, mask=valid_row, other=0.0).to(tl.float32)
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp(sink - m_top)
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QCV > 0:
            out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, head_dim)
        out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
        tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * head_dim
            tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


@triton.jit
def _inkling2_paged_prefill_legacy_kernel(
    q, k_cache, v_cache, block_table, cache_seqlens, rel_logits, sinks, out,
    k_scales, v_scales, h32, q_len, kv_append_len, num_pages_per_seq,
    QCK: tl.constexpr, QCV: tl.constexpr, n_q_heads: tl.constexpr, n_kv_heads: tl.constexpr,
    page_size: tl.constexpr, head_dim: tl.constexpr, scale: tl.constexpr, rel_extent: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    codebook=None, NONUNIFORM: tl.constexpr = False, POLYNOMIAL: tl.constexpr = None,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    kv_head = q_head // (n_q_heads // n_kv_heads)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    valid_m = offs_m < q_len

    q_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_m[:, None], other=0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_M, head_dim)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    q_abs = total_k_len - q_len + offs_m
    n_end = tl.minimum(total_k_len, q_abs_0 + BLOCK_M)
    rel_min_n = q_abs_0 - rel_extent + 1
    rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)

    for n0 in range(0, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < n_end
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        phys = tl.load(block_table + batch * num_pages_per_seq + page, mask=valid_n, other=0)

        if QCK > 0:
            tok_rows = phys * page_size + page_off
            k_tile = _qc_load_kt(k_cache, k_scales, tok_rows, kv_head, offs_d, valid_n, QCK, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL)
        else:
            k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)

        scores = tl.dot(q_tile, k_tile) * scale
        valid = valid_m[:, None] & valid_n[None, :] & (offs_n[None, :] <= q_abs[:, None])
        if n0 + BLOCK_N > rel_min_n:
            dist = q_abs[:, None] - offs_n[None, :]
            in_rel = valid & (dist >= 0) & (dist < rel_extent)
            dist_safe = tl.where(in_rel, dist, 0)
            rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.where(valid, tl.exp(scores - m_exp[:, None]), 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l = l * alpha + tl.sum(p, axis=1)

        if QCV > 0:
            tok_rows_v = phys * page_size + page_off
            v_tile = _qc_load_v(v_cache, v_scales, tok_rows_v, kv_head, offs_d, valid_n, QCV, n_kv_heads, head_dim, codebook, NONUNIFORM, POLYNOMIAL)
        else:
            v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32)
    m_top = tl.maximum(m, sink)
    alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
    acc = acc * alpha_s[:, None]
    l = l * alpha_s + tl.exp(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    if QCV > 0:
        out_tile = _rot_h32(out_tile, h32, BLOCK_M, head_dim)
    out_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_m[:, None])


@triton.jit
def _inkling2_nocache_attn_legacy_kernel(
    q, k, v, rel_logits, sinks, out, q_len, kv_len,
    n_q_heads: tl.constexpr, n_kv_heads: tl.constexpr, head_dim: tl.constexpr,
    scale: tl.constexpr, window_left: tl.constexpr, rel_extent: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // n_q_heads
    q_head = pid_bh - batch * n_q_heads
    kv_head = q_head // (n_q_heads // n_kv_heads)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    valid_m = offs_m < q_len

    q_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_m[:, None], other=0.0)

    q_abs_0 = kv_len - q_len + pid_m * BLOCK_M
    q_abs = kv_len - q_len + offs_m
    n_start = tl.maximum(0, q_abs_0 - window_left) if window_left >= 0 else 0
    n_end = tl.maximum(0, tl.minimum(kv_len, q_abs_0 + BLOCK_M))
    rel_min_n = q_abs_0 - rel_extent + 1
    rel_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * rel_extent

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < n_end
        k_ptrs = k + (((batch * kv_len + offs_n[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
        scores = tl.dot(q_tile, k_tile) * scale

        dist = q_abs[:, None] - offs_n[None, :]
        valid = valid_m[:, None] & valid_n[None, :] & (dist >= 0)
        if window_left >= 0:
            valid = valid & (dist <= window_left)
        if n0 + BLOCK_N > rel_min_n:
            in_rel = valid & (dist < rel_extent)
            dist_safe = tl.where(in_rel, dist, 0)
            rel_val = tl.load(rel_logits + rel_base[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_val
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.where(valid, tl.exp(scores - m_exp[:, None]), 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v + (((batch * kv_len + offs_n[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    sink_ptrs = sinks + (batch * q_len + offs_m) * n_q_heads + q_head
    sink = tl.load(sink_ptrs, mask=valid_m, other=0.0).to(tl.float32)
    m_top = tl.maximum(m, sink)
    alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
    acc = acc * alpha_s[:, None]
    l = l * alpha_s + tl.exp(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = ((batch * q_len + offs_m) * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile.to(tl.float16), mask=valid_m[:, None])


# ==============================================================================
# Public Python dispatch entrypoints
# ==============================================================================


def _prepare_rel_args(
    rel_logits: torch.Tensor | None,
    rel_q: torch.Tensor | None,
    rel_proj: torch.Tensor | None,
    dummy: torch.Tensor,
    *,
    opt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, bool]:
    """Resolve relative position bias arguments into (rel_logits, rel_q, rel_proj, rel_extent, d_rel, d_rel_pad, fused_rel)."""
    if rel_logits is not None:
        rl = _ensure_half_contig(rel_logits)
        return rl, dummy, dummy, int(rl.shape[-1]), 16, 16, False
    assert rel_q is not None and rel_proj is not None, (
        "Either rel_logits or (rel_q, rel_proj) must be provided"
    )
    rq = _ensure_half_contig(rel_q)
    rp = _ensure_half_contig(rel_proj)
    if not opt:
        rl = _ensure_half_contig(torch.matmul(rq, rp))
        return rl, dummy, dummy, int(rl.shape[-1]), 16, 16, False
    d_rel = int(rq.shape[-1])
    rel_extent = int(rp.shape[-1])
    assert int(rp.shape[0]) == d_rel, f"rel_proj shape {tuple(rp.shape)} mismatches d_rel={d_rel}"
    d_rel_pad = max(16, triton.next_power_of_2(d_rel))
    return dummy, rq, rp, rel_extent, d_rel, d_rel_pad, True


def inkling2_attn_nocache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    *,
    scale: float,
    window_left: int = -1,
    rel_q: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
) -> torch.Tensor:
    q = _ensure_half_contig(q)
    k = _ensure_half_contig(k)
    v = _ensure_half_contig(v)
    sinks = _ensure_sinks_contig(sinks)
    opt = _attn_opt_enabled()
    rl_arg, rq_arg, rp_arg, rel_extent, d_rel, d_rel_pad, fused_rel = _prepare_rel_args(
        rel_logits, rel_q, rel_proj, q, opt=opt,
    )

    bsz, q_len, n_q_heads, head_dim = q.shape
    _, kv_len, n_kv_heads, _ = k.shape
    out = torch.empty_like(q)
    if q_len == 0:
        return out

    if not opt:
        block_m = 32 if q_len > 16 else 16
        block_n = 32
        grid = (triton.cdiv(q_len, block_m), bsz * n_q_heads)
        _inkling2_nocache_attn_legacy_kernel[grid](
            q, k, v, rl_arg, sinks, out,
            q_len, kv_len,
            n_q_heads, n_kv_heads, head_dim,
            float(scale), int(window_left), int(rel_extent),
            block_m, block_n,
            num_warps=4, num_stages=1,
        )
        return out

    if q_len <= 16:
        block_m, block_n, num_warps = 16, 32, 4
    elif window_left >= 0:
        if fused_rel and q_len > 128:
            block_m, block_n, num_warps = 64, 64, 4
        else:
            block_m, block_n, num_warps = 32, 32, 4
    elif q_len <= 256:
        block_m, block_n, num_warps = 64, 64, 4
    else:
        block_m, block_n, num_warps = 128, 64, 8
    num_bands = (block_m + block_n - 2) // block_n + 1
    grid = (triton.cdiv(q_len, block_m), bsz * n_q_heads)
    _inkling2_nocache_attn_kernel[grid](
        q, k, v, rl_arg, rq_arg, rp_arg, sinks, out,
        q_len, kv_len,
        n_q_heads, n_kv_heads, head_dim,
        float(scale), int(window_left), int(rel_extent),
        d_rel, d_rel_pad, fused_rel, num_bands,
        block_m, block_n,
        num_warps=num_warps, num_stages=1,
    )
    return out


def inkling2_attn_swa_ring(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    slots: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    scale: float,
    window_left: int,
    rel_q: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    rel_proj_t: torch.Tensor | None = None,
) -> torch.Tensor:
    q = _ensure_half_contig(q)
    k = _ensure_half_contig(k)
    v = _ensure_half_contig(v)
    sinks = _ensure_sinks_contig(sinks)

    bsz, q_len, n_q_heads, head_dim = q.shape
    _, kv_len, n_kv_heads, _ = k.shape
    ring_size = k_ring.shape[1]
    assert ring_size > 0 and (ring_size & (ring_size - 1)) == 0, "ring_size must be power of 2"
    ring_mask = ring_size - 1

    opt = _attn_opt_enabled()
    use_hip_wmma = (
        opt
        and _hip_attn_enabled()
        and q.is_cuda
        and head_dim == 128
        and hasattr(ext, "inkling2_swa_ring_prefill_wmma")
    )

    # Track B.2c: Ring-safe + VRAM-bounded sub-chunking when q_len > 1024 (e.g. chunk=2048/4096).
    # Writing > (ring_size - window_left) tokens into the ring before attending would overwrite
    # live sliding-window history [pos - window_left, pos - 1] needed by the first tokens in the
    # chunk; sub-chunking in <= 1024-token slices guarantees exact ring causality AND caps
    # transient rel_logits at <= 48 MiB.
    max_ring_step = min(1024, max(1, ring_size - window_left))
    if q_len > max_ring_step and q_len == kv_len:
        out = torch.empty_like(q)
        hip_frel = _hip_fused_rel_mode() in ("1", "true", "on", "yes", "all", "force")
        rp_t_cached = None
        if hip_frel and rel_proj_t is not None:
            rp_t_cached = _ensure_half_contig(rel_proj_t)
        elif hip_frel and rel_proj is not None:
            rp_t_cached = _ensure_half_contig(rel_proj.t())

        for off in range(0, q_len, max_ring_step):
            sub = min(max_ring_step, q_len - off)
            q_sub = q[:, off : off + sub]
            k_sub = k[:, off : off + sub]
            v_sub = v[:, off : off + sub]
            sinks_sub = sinks[:, off : off + sub]
            rl_sub = rel_logits[:, off : off + sub] if rel_logits is not None else None
            rq_sub = rel_q[:, off : off + sub] if rel_q is not None else None

            if use_hip_wmma and sub > 16:
                if rl_sub is None and hip_frel and rq_sub is not None and rq_sub.shape[-1] == 16 and rp_t_cached is not None:
                    out[:, off : off + sub] = ext.inkling2_swa_ring_prefill_wmma(
                        q_sub, k_sub, v_sub, k_ring, v_ring,
                        None, _ensure_half_contig(rq_sub), rp_t_cached,
                        sinks_sub, slots, cache_seqlens,
                        float(scale), int(window_left), int(rp_t_cached.shape[0]), int(off),
                    )
                else:
                    if rl_sub is None:
                        assert rq_sub is not None and rel_proj is not None
                        rl_tmp = _ensure_half_contig(torch.matmul(_ensure_half_contig(rq_sub), _ensure_half_contig(rel_proj)))
                    else:
                        rl_tmp = _ensure_half_contig(rl_sub)
                    out[:, off : off + sub] = ext.inkling2_swa_ring_prefill_wmma(
                        q_sub, k_sub, v_sub, k_ring, v_ring,
                        rl_tmp, None, None,
                        sinks_sub, slots, cache_seqlens,
                        float(scale), int(window_left), int(rl_tmp.shape[-1]), int(off),
                    )
                    del rl_tmp
            else:
                out[:, off : off + sub] = inkling2_attn_swa_ring(
                    q_sub, k_sub, v_sub, k_ring, v_ring,
                    rl_sub, sinks_sub, slots, cache_seqlens + off,
                    scale=scale,
                    window_left=window_left,
                    rel_q=rq_sub,
                    rel_proj=rel_proj,
                    rel_proj_t=rel_proj_t,
                )
        return out

    # Track B.2b: Native RDNA3 Wave32 WMMA SWA ring prefill (fused ring update + 3-zone GQA=3 WMMA)
    if use_hip_wmma and q_len > 16:
        hip_frel = _hip_fused_rel_mode() in ("1", "true", "on", "yes", "all", "force")
        can_frel = (
            rel_q is not None
            and rel_q.shape[-1] == 16
            and (rel_proj_t is not None or rel_proj is not None)
        )
        k_arg = k if kv_len > 0 else None
        v_arg = v if kv_len > 0 else None
        if can_frel and hip_frel:
            rp_t = _ensure_half_contig(rel_proj_t) if rel_proj_t is not None else _ensure_half_contig(rel_proj.t())
            return ext.inkling2_swa_ring_prefill_wmma(
                q, k_arg, v_arg, k_ring, v_ring,
                None, _ensure_half_contig(rel_q), rp_t,
                sinks, slots, cache_seqlens,
                float(scale), int(window_left), int(rp_t.shape[0]), 0,
            )
        if rel_logits is not None:
            rl_c = _ensure_half_contig(rel_logits)
        else:
            assert rel_q is not None and rel_proj is not None
            rl_c = _ensure_half_contig(torch.matmul(_ensure_half_contig(rel_q), _ensure_half_contig(rel_proj)))
        return ext.inkling2_swa_ring_prefill_wmma(
            q, k_arg, v_arg, k_ring, v_ring,
            rl_c, None, None,
            sinks, slots, cache_seqlens,
            float(scale), int(window_left), int(rl_c.shape[-1]), 0,
        )

    rl_arg, rq_arg, rp_arg, rel_extent, d_rel, d_rel_pad, fused_rel = _prepare_rel_args(
        rel_logits, rel_q, rel_proj, q, opt=opt,
    )

    # Append new K/V into ring buffer
    if kv_len > 0:
        block_d = min(128, head_dim)
        _inkling2_ring_kv_update_kernel[(bsz * kv_len, n_kv_heads, triton.cdiv(head_dim, block_d))](
            k, v, k_ring, v_ring, slots, cache_seqlens, kv_len,
            n_kv_heads, ring_mask, ring_size, head_dim, block_d,
            num_warps=2 if opt else 4,
        )

    out = torch.empty_like(q)
    if q_len == 0:
        return out

    if not opt:
        if q_len <= 16:
            group_size = n_q_heads // n_kv_heads
            block_m, block_h, block_rows, h_blocks = _decode_tile_geometry(q_len, group_size, opt=False)
            grid = (bsz * n_kv_heads * h_blocks,)
            _inkling2_swa_ring_decode_legacy_kernel[grid](
                q, k_ring, v_ring, rl_arg, sinks, slots, cache_seqlens, out,
                q_len, kv_len,
                n_q_heads, n_kv_heads, ring_size, ring_mask, head_dim,
                float(scale), int(window_left), int(rel_extent),
                block_m, block_h, block_rows, 32,
                num_warps=4, num_stages=1,
            )
        else:
            block_m, block_n = 32, 32
            grid = (triton.cdiv(q_len, block_m), bsz * n_q_heads)
            _inkling2_swa_ring_attn_legacy_kernel[grid](
                q, k_ring, v_ring, rl_arg, sinks, slots, cache_seqlens, out,
                q_len, kv_len,
                n_q_heads, n_kv_heads, ring_size, ring_mask, head_dim,
                float(scale), int(window_left), int(rel_extent),
                block_m, block_n,
                num_warps=4, num_stages=1,
            )
        return out

    if q_len <= 16:
        dev = q.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        plan_key = (dev_idx, bsz, q_len, n_q_heads, n_kv_heads, head_dim, window_left)
        plan = _swa_decode_plan_cache.get(plan_key)
        if plan is None:
            group_size = n_q_heads // n_kv_heads
            block_m, block_h, block_rows, h_blocks = _decode_tile_geometry(q_len, group_size, opt=True)
            programs = bsz * n_kv_heads * h_blocks
            block_n = 32
            max_span = window_left + q_len
            sm_count = _get_sm_count(dev)
            cu_count = 2 * sm_count if _is_rocm else sm_count
            num_splits = 1
            if max_span >= 128 and programs < cu_count:
                max_useful = max(1, max_span // (4 * block_n))
                want = triton.cdiv(cu_count, max(programs, 1))
                num_splits = min(triton.next_power_of_2(want), max_useful, 16)
                if num_splits > 1:
                    num_splits = 1 << (num_splits.bit_length() - 1)
            block_splits = triton.next_power_of_2(num_splits) if num_splits > 1 else 1
            o_numel = programs * num_splits * block_rows * head_dim
            ml_numel = programs * num_splits * block_rows * 2
            plan = (block_m, block_h, block_rows, programs, block_n, num_splits, block_splits, o_numel, ml_numel, 8 if num_splits >= 32 else 4)
            _swa_decode_plan_cache[plan_key] = plan
        block_m, block_h, block_rows, programs, block_n, num_splits, block_splits, o_numel, ml_numel, combine_warps = plan

        if num_splits == 1:
            _inkling2_swa_ring_decode_split_kernel[(programs, 1)](
                q, k_ring, v_ring, rl_arg, rq_arg, rp_arg, sinks, slots, cache_seqlens, out, q, q,
                1, q_len, kv_len,
                n_q_heads, n_kv_heads, ring_size, ring_mask, head_dim,
                float(scale), int(window_left), int(rel_extent),
                d_rel, d_rel_pad, fused_rel, True,
                block_m, block_h, block_rows, block_n,
                num_warps=4, num_stages=1,
            )
        else:
            partial_o, partial_ml = _get_decode_partials(dev, o_numel, ml_numel)
            _inkling2_swa_ring_decode_split_kernel[(programs, num_splits)](
                q, k_ring, v_ring, rl_arg, rq_arg, rp_arg, sinks, slots, cache_seqlens, out, partial_o, partial_ml,
                num_splits, q_len, kv_len,
                n_q_heads, n_kv_heads, ring_size, ring_mask, head_dim,
                float(scale), int(window_left), int(rel_extent),
                d_rel, d_rel_pad, fused_rel, False,
                block_m, block_h, block_rows, block_n,
                num_warps=4, num_stages=1,
            )
            _inkling2_paged_decode_combine_kernel[(bsz * q_len * n_q_heads,)](
                partial_o, partial_ml, out, q, sinks,
                num_splits, 0, q_len, n_q_heads, n_kv_heads, head_dim,
                block_m, block_h, block_rows, block_splits, True,
                num_warps=combine_warps,
                num_stages=1,
            )
    else:
        tile_ovr = _parse_tile_override("EXL3_INKLING2_SWA_TILE")
        if tile_ovr is not None:
            block_m, block_n, num_warps = tile_ovr
        elif fused_rel and q_len > 128:
            # With on-the-fly r @ rel_proj_h (zero 48 MiB rel_logits HBM reads) and
            # 1-dot/tile Toeplitz carry-over, 64x64 halves K/V and rel_proj traffic.
            block_m, block_n, num_warps = 64, 64, 4
        else:
            block_m, block_n, num_warps = 32, 32, 4
        if fused_rel:
            assert block_m == block_n, f"Fused SWA ring prefill requires BLOCK_M == BLOCK_N, got {block_m}x{block_n}"
        grid = (triton.cdiv(q_len, block_m), bsz * n_q_heads)
        _inkling2_swa_ring_attn_kernel[grid](
            q, k_ring, v_ring, rl_arg, rq_arg, rp_arg, sinks, slots, cache_seqlens, out,
            q_len, kv_len,
            n_q_heads, n_kv_heads, ring_size, ring_mask, head_dim,
            float(scale), int(window_left), int(rel_extent),
            d_rel, d_rel_pad, fused_rel,
            block_m, block_n,
            num_warps=num_warps, num_stages=1,
        )
    return out


def _inkling2_paged_prefill_staged_qc(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    rel_logits: torch.Tensor,
    rel_q: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    h32: torch.Tensor,
    *,
    kv_len: int,
    qck: int,
    qcv: int,
    n_kv_heads: int,
    page_size: int,
    scale: float,
    rel_extent: int,
    d_rel: int,
    d_rel_pad: int,
    fused_rel: bool,
    codebook,
    nonuniform: bool,
    polynomial,
) -> None:
    """Two-pass chunked Hadamard-space FP16 staging for quantized global prefill.

    Dequantizes up to 8192 KV tokens at a time (~32 MiB constant peak scratch VRAM even at 256K ctx),
    eliminating 24-96x redundant per-(M-block x GQA-head) quantized cache dequantization.
    """
    bsz, q_len, n_q_heads, head_dim = q.shape
    num_pages_per_seq = block_table.shape[1]
    max_k_len = num_pages_per_seq * page_size
    if max_k_len == 0:
        out.zero_()
        return

    tile_ovr = _parse_tile_override("EXL3_QC_STAGE_TILE")
    if tile_ovr is not None:
        block_m, block_n, num_warps = tile_ovr
    elif q_len > 256 or (q_len >= 256 and max_k_len >= 8192):
        block_m, block_n, num_warps = 128, 64, 8
    else:
        block_m, block_n, num_warps = 64, 64, 4

    # Constant <=32 MiB staging budget (16 MiB K + 16 MiB V for bsz=1, 8 kv_heads, dim=128).
    stage_max_tokens = _get_stage_chunk_max_tokens()
    per_batch_budget = max(256, (stage_max_tokens // max(bsz, 1) // page_size) * page_size)
    if per_batch_budget == 0:
        per_batch_budget = max(page_size, block_n)
    stage_chunk = min(max_k_len, per_batch_budget)
    stage_chunk = triton.cdiv(stage_chunk, block_n) * block_n
    num_chunks = triton.cdiv(max_k_len, stage_chunk)

    q_blocks = triton.cdiv(q_len, block_m)
    programs = q_blocks * bsz * n_q_heads
    num_splits = _pick_staged_prefill_splits(programs, max_k_len, block_m, head_dim, q.device)
    stage_num_stages = _get_stage_num_stages(fused_rel=fused_rel, head_dim=head_dim)

    # Pre-rotate Q once into Hadamard space for all chunks.
    q_rot = torch.matmul(q.reshape(-1, 32), h32).reshape_as(q)

    k_stage = torch.empty((bsz, n_kv_heads, stage_chunk, head_dim), dtype=torch.half, device=q.device)
    v_stage = torch.empty((bsz, n_kv_heads, stage_chunk, head_dim), dtype=torch.half, device=q.device)

    need_partials = (num_splits > 1) or (num_chunks > 1)
    if need_partials:
        partial_o = torch.empty(programs * num_splits * block_m * head_dim, dtype=torch.float32, device=q.device)
        partial_ml = torch.empty(programs * num_splits * block_m * 2, dtype=torch.float32, device=q.device)
    else:
        partial_o = q
        partial_ml = q

    wide_index = max(
        bsz * q_len * n_q_heads * head_dim,
        programs * num_splits * block_m * head_dim,
    ) >= (1 << 31)

    num_bands = (block_m + block_n - 2) // block_n + 1
    stage_block_t = 32 if head_dim <= 128 else 16
    attn_grid = (q_blocks, bsz * n_q_heads, num_splits)

    for chunk_idx in range(num_chunks):
        chunk_start = chunk_idx * stage_chunk
        chunk_len = min(stage_chunk, max_k_len - chunk_start)
        chunk_end = chunk_start + chunk_len

        _inkling2_qc_stage_chunk_kernel[(triton.cdiv(chunk_len, stage_block_t), bsz * n_kv_heads)](
            k_cache, k_scales, v_cache, v_scales,
            block_table, cache_seqlens,
            k_stage, v_stage,
            chunk_start, chunk_len, stage_chunk, kv_len, num_pages_per_seq,
            qck, qcv, n_kv_heads, page_size, head_dim, stage_block_t,
            codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
            num_warps=4, num_stages=1,
        )

        is_first = chunk_idx == 0
        finalize = (num_splits == 1) and (chunk_idx == num_chunks - 1)
        _inkling2_staged_prefill_chunk_kernel[attn_grid](
            q_rot, k_stage, v_stage,
            cache_seqlens, rel_logits, rel_q, rel_proj, sinks,
            out, partial_o, partial_ml, h32,
            chunk_start, chunk_end, stage_chunk, q_len, kv_len, num_splits,
            is_first, finalize, num_splits > 1, qcv > 0,
            n_q_heads, n_kv_heads, head_dim,
            float(scale), int(rel_extent),
            d_rel, d_rel_pad, fused_rel, num_bands, wide_index,
            block_m, block_n,
            num_warps=num_warps, num_stages=stage_num_stages,
        )

    if num_splits > 1:
        _inkling2_paged_prefill_combine_kernel[(q_blocks, bsz * n_q_heads)](
            partial_o, partial_ml, out, h32, sinks,
            num_splits, qcv, q_len, n_q_heads, head_dim, wide_index, block_m,
            num_warps=8 if block_m >= 128 else 4,
            num_stages=1,
        )


def inkling2_attn_paged_global(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache_layer,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    rel_logits: torch.Tensor | None,
    sinks: torch.Tensor,
    *,
    scale: float,
    rel_q: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
    rel_proj_t: torch.Tensor | None = None,
) -> torch.Tensor:
    q = _ensure_half_contig(q)
    k = _ensure_half_contig(k)
    v = _ensure_half_contig(v)
    sinks = _ensure_sinks_contig(sinks)

    bsz, q_len, n_q_heads, head_dim = q.shape
    _, kv_len, n_kv_heads, _ = k.shape
    num_pages_per_seq = block_table.shape[1]
    opt = _attn_opt_enabled()

    codebook = None
    nonuniform = False
    polynomial = None
    k_qjl = None
    k_qjl_scales = None
    is_qc_direct = isinstance(cache_layer, CacheLayer_quant) and cache_layer.compand_a == 0.0
    if is_qc_direct:
        if kv_len > 0:
            cache_layer.update_kv_direct(cache_seqlens, block_table, k, v, kv_len)
        qkv = cache_layer.get_qkv()
        k_cache, k_scales, v_cache, v_scales, qck, qcv = qkv[:6]
        if len(qkv) >= 7:
            codebook = qkv[6]
            nonuniform = codebook is not None
        if len(qkv) >= 8:
            polynomial = qkv[7]
        if len(qkv) >= 10:
            k_qjl = qkv[8]
            k_qjl_scales = qkv[9]
        page_size = k_cache.shape[1]
        h32 = _get_h32(q.device)
    else:
        k_cache, v_cache = cache_layer.get_kv(cache_seqlens, block_table, -1)
        page_size = k_cache.shape[1]
        if kv_len > 0:
            block_d = min(128, head_dim)
            _paged_kv_update_kernel[(bsz * kv_len, n_kv_heads, triton.cdiv(head_dim, block_d))](
                k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, kv_len,
                n_kv_heads, page_size, head_dim, block_d,
                num_warps=2 if opt else 4,
            )
        k_scales, v_scales, qck, qcv = q, q, 0, 0
        h32 = q

    # Track B.3a (opt-in): keep conservative INT8 [k_min, k_max] page bounding boxes updated
    # across both prefill and decode appends whenever EXL3_INKLING2_SPARSE_PREFILL=1.
    sparse_on = _sparse_prefill_enabled()
    if (
        sparse_on
        and kv_len > 0
        and q.is_cuda
        and head_dim == 128
        and hasattr(ext, "inkling2_update_page_k_summary")
    ):
        k_min, k_max, k_sc = _get_or_alloc_page_k_summary(
            cache_layer, int(k_cache.shape[0]), n_kv_heads, head_dim, q.device,
        )
        ext.inkling2_update_page_k_summary(
            k, block_table, cache_seqlens, k_min, k_max, k_sc, int(page_size),
        )

    if q_len == 0:
        out = torch.empty_like(q)
        if not is_qc_direct and kv_len > 0:
            cache_layer.update_kv(cache_seqlens, block_table, k_cache, v_cache, kv_len)
        return out

    # Track B.2b/B.3a: Native direct-dequant RDNA3 Wave32 WMMA paged global prefill.
    # Engaged automatically for B.3a opt-in sparse prefill (2.44x-5.00x) and turbo4_qjl
    # (exact 1-bit QJL key residual not supported by Triton _qc_load_kt), or explicitly
    # for dense prefill via EXL3_INKLING2_HIP_ATTN=1.
    if (
        opt
        and q_len > 16
        and head_dim == 128
        and (page_size % 64 == 0)
        and q.is_cuda
        and hasattr(ext, "inkling2_paged_global_prefill_wmma")
    ):
        kv_mode, poly_c0, poly_c1 = _resolve_hip_kv_mode(
            cache_layer, is_qc_direct, qck, qcv, codebook, polynomial, k_qjl, k_qjl_scales,
        )
        want_hip_global = _hip_attn_enabled() or sparse_on or (kv_mode == 5)
        if kv_mode >= 0 and want_hip_global:
            frel_mode = _hip_fused_rel_mode()
            can_frel = (
                rel_q is not None
                and rel_q.shape[-1] == 16
                and (rel_proj_t is not None or rel_proj is not None)
            )
            use_frel = can_frel and (
                rel_logits is None
                or frel_mode in ("1", "true", "on", "yes", "all", "force")
            )
            if use_frel:
                rl_hip = None
                rq_hip = _ensure_half_contig(rel_q)
                rp_hip = _ensure_half_contig(rel_proj_t) if rel_proj_t is not None else _ensure_half_contig(rel_proj.t())
                rel_extent_hip = int(rp_hip.shape[0])
            else:
                if rel_logits is not None:
                    rl_hip = _ensure_half_contig(rel_logits)
                else:
                    assert rel_q is not None and rel_proj is not None
                    rl_hip = _ensure_half_contig(torch.matmul(_ensure_half_contig(rel_q), _ensure_half_contig(rel_proj)))
                rq_hip = None
                rp_hip = None
                rel_extent_hip = int(rl_hip.shape[-1])

            page_indices = None
            if (
                sparse_on
                and hasattr(ext, "inkling2_select_sparse_pages")
                and (n_q_heads // n_kv_heads) <= 8
            ):
                min_occ, sink_p, recent_p, topk_p = _sparse_prefill_params()
                if num_pages_per_seq * page_size >= min_occ:
                    block_m = 64 if (n_q_heads // n_kv_heads) == 3 else 128
                    k_min, k_max, k_sc = _get_or_alloc_page_k_summary(
                        cache_layer, int(k_cache.shape[0]), n_kv_heads, head_dim, q.device,
                    )
                    page_indices = ext.inkling2_select_sparse_pages(
                        q, k_min, k_max, k_sc, block_table, cache_seqlens,
                        int(kv_len), int(page_size), int(block_m),
                        int(sink_p), int(recent_p), int(topk_p),
                    )

            sp_ovr_raw = os.environ.get("EXL3_INKLING2_HIP_SPLITS", "").strip()
            sp_ovr = int(sp_ovr_raw) if sp_ovr_raw else 0
            out = ext.inkling2_paged_global_prefill_wmma(
                q,
                k_cache,
                v_cache,
                block_table,
                cache_seqlens,
                int(kv_len),
                rl_hip,
                rq_hip,
                rp_hip,
                sinks,
                k_scales if kv_mode >= 1 else None,
                v_scales if kv_mode >= 1 else None,
                codebook if kv_mode == 3 else None,
                k_qjl if kv_mode == 5 else None,
                k_qjl_scales if kv_mode == 5 else None,
                page_indices,
                int(kv_mode),
                int(page_size),
                float(scale),
                rel_extent_hip,
                float(poly_c0),
                float(poly_c1),
                sp_ovr,
                0,
                int(q_len),
            )
            if not is_qc_direct and kv_len > 0:
                cache_layer.update_kv(cache_seqlens, block_table, k_cache, v_cache, kv_len)
            return out

    rl_arg, rq_arg, rp_arg, rel_extent, d_rel, d_rel_pad, fused_rel = _prepare_rel_args(
        rel_logits, rel_q, rel_proj, q, opt=opt,
    )
    out = torch.empty_like(q)

    if not opt:
        if q_len <= 16:
            group_size = n_q_heads // n_kv_heads
            block_m, block_h, block_rows, h_blocks = _decode_tile_geometry(q_len, group_size, opt=False)
            programs = bsz * n_kv_heads * h_blocks
            block_n = 32

            max_k_len = min(num_pages_per_seq, k_cache.shape[0]) * page_size + kv_len
            sm_count = _get_sm_count(q.device)
            target = 2 * sm_count
            num_splits = max(1, min(target // max(programs, 1), triton.cdiv(max_k_len, 4 * block_n), 64))
            split_len = triton.cdiv(triton.cdiv(max_k_len, num_splits), block_n) * block_n

            if num_splits == 1:
                _inkling2_paged_decode_split_legacy_kernel[(programs, 1)](
                    q, k_cache, v_cache, block_table, cache_seqlens, rl_arg, sinks,
                    out, q, q, k_scales, v_scales, h32,
                    split_len, num_pages_per_seq, num_splits,
                    qck, qcv, q_len, kv_len,
                    n_q_heads, n_kv_heads, page_size, head_dim,
                    float(scale), int(rel_extent), True,
                    block_m, block_h, block_rows, block_n,
                    codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
                    num_warps=4, num_stages=1,
                )
            else:
                partial_o = torch.empty(programs * num_splits * block_rows * head_dim, dtype=torch.float32, device=q.device)
                partial_ml = torch.empty(programs * num_splits * block_rows * 2, dtype=torch.float32, device=q.device)
                _inkling2_paged_decode_split_legacy_kernel[(programs, num_splits)](
                    q, k_cache, v_cache, block_table, cache_seqlens, rl_arg, sinks,
                    out, partial_o, partial_ml, k_scales, v_scales, h32,
                    split_len, num_pages_per_seq, num_splits,
                    qck, qcv, q_len, kv_len,
                    n_q_heads, n_kv_heads, page_size, head_dim,
                    float(scale), int(rel_extent), False,
                    block_m, block_h, block_rows, block_n,
                    codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
                    num_warps=4, num_stages=1,
                )
                block_splits = triton.next_power_of_2(num_splits)
                _inkling2_paged_decode_combine_kernel[(bsz * q_len * n_q_heads,)](
                    partial_o, partial_ml, out, h32, sinks,
                    num_splits, qcv, q_len, n_q_heads, n_kv_heads, head_dim,
                    block_m, block_h, block_rows, block_splits,
                    USE_LOG2=False,
                    num_warps=4,
                )
        else:
            block_m, block_n = 32, 32
            grid = (triton.cdiv(q_len, block_m), bsz * n_q_heads)
            _inkling2_paged_prefill_legacy_kernel[grid](
                q, k_cache, v_cache, block_table, cache_seqlens, rl_arg, sinks,
                out, k_scales, v_scales, h32,
                q_len, kv_len, num_pages_per_seq,
                qck, qcv, n_q_heads, n_kv_heads, page_size, head_dim,
                float(scale), int(rel_extent),
                block_m, block_n,
                codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
                num_warps=4, num_stages=1,
            )
        if not is_qc_direct and kv_len > 0:
            cache_layer.update_kv(cache_seqlens, block_table, k_cache, v_cache, kv_len)
        return out

    # Optimized path (EXL3_INKLING2_ATTN_OPT=1, default)
    max_k_len = num_pages_per_seq * page_size
    if q_len <= 16:
        group_size = n_q_heads // n_kv_heads
        block_m, block_h, block_rows, h_blocks = _decode_tile_geometry(q_len, group_size, opt=True)
        programs = bsz * n_kv_heads * h_blocks

        if qck == 0 and qcv == 0:
            block_n = 64 if (max_k_len >= 2048 and head_dim <= 128) else 32
        else:
            block_n = 32 if head_dim <= 128 else 16

        sm_count = _get_sm_count(q.device)
        cu_count = 2 * sm_count if _is_rocm else sm_count
        target_blocks = (4 * cu_count) if max_k_len >= 16384 else (2 * cu_count)
        max_useful = max(1, max_k_len // (4 * block_n))
        want = triton.cdiv(target_blocks, max(programs, 1))
        num_splits = max(1, min(triton.next_power_of_2(want), max_useful, 64))
        if num_splits > 1:
            num_splits = 1 << (num_splits.bit_length() - 1)

        if num_splits == 1:
            _inkling2_paged_decode_split_kernel[(programs, 1)](
                q, k_cache, v_cache, block_table, cache_seqlens, rl_arg, rq_arg, rp_arg, sinks,
                out, q, q, k_scales, v_scales, h32,
                num_pages_per_seq, 1,
                qck, qcv, q_len, kv_len,
                n_q_heads, n_kv_heads, page_size, head_dim,
                float(scale), int(rel_extent),
                d_rel, d_rel_pad, fused_rel, True,
                block_m, block_h, block_rows, block_n,
                codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
                num_warps=4, num_stages=1,
            )
        else:
            o_numel = programs * num_splits * block_rows * head_dim
            ml_numel = programs * num_splits * block_rows * 2
            partial_o, partial_ml = _get_decode_partials(q.device, o_numel, ml_numel)
            _inkling2_paged_decode_split_kernel[(programs, num_splits)](
                q, k_cache, v_cache, block_table, cache_seqlens, rl_arg, rq_arg, rp_arg, sinks,
                out, partial_o, partial_ml, k_scales, v_scales, h32,
                num_pages_per_seq, num_splits,
                qck, qcv, q_len, kv_len,
                n_q_heads, n_kv_heads, page_size, head_dim,
                float(scale), int(rel_extent),
                d_rel, d_rel_pad, fused_rel, False,
                block_m, block_h, block_rows, block_n,
                codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
                num_warps=4, num_stages=1,
            )
            block_splits = triton.next_power_of_2(num_splits)
            _inkling2_paged_decode_combine_kernel[(bsz * q_len * n_q_heads,)](
                partial_o, partial_ml, out, h32, sinks,
                num_splits, qcv, q_len, n_q_heads, n_kv_heads, head_dim,
                block_m, block_h, block_rows, block_splits, True,
                num_warps=8 if num_splits >= 32 else 4,
                num_stages=1,
            )
    elif qck > 0 and qcv > 0 and q_len >= 64 and (head_dim % 32 == 0) and _qc_staging_enabled():
        _inkling2_paged_prefill_staged_qc(
            q, k_cache, k_scales, v_cache, v_scales,
            block_table, cache_seqlens, rl_arg, rq_arg, rp_arg, sinks, out, h32,
            kv_len=kv_len, qck=qck, qcv=qcv, n_kv_heads=n_kv_heads,
            page_size=page_size, scale=scale,
            rel_extent=rel_extent, d_rel=d_rel, d_rel_pad=d_rel_pad, fused_rel=fused_rel,
            codebook=codebook, nonuniform=nonuniform, polynomial=polynomial,
        )
    else:
        if qck > 0 or qcv > 0:
            block_m, block_n, num_warps = 64, (32 if head_dim <= 128 else 16), 4
        elif q_len > 256 or (q_len >= 256 and max_k_len >= 8192):
            block_m, block_n, num_warps = 128, 64, 8
        else:
            block_m, block_n, num_warps = 64, 64, 4

        q_blocks = triton.cdiv(q_len, block_m)
        programs = q_blocks * bsz * n_q_heads
        num_splits = _pick_prefill_splits(programs, max_k_len, block_m, head_dim, q.device)

        if num_splits > 1:
            partial_o = torch.empty(programs * num_splits * block_m * head_dim, dtype=torch.float32, device=q.device)
            partial_ml = torch.empty(programs * num_splits * block_m * 2, dtype=torch.float32, device=q.device)
        else:
            partial_o = q
            partial_ml = q

        wide_index = max(
            bsz * q_len * n_q_heads * head_dim,
            programs * num_splits * block_m * head_dim,
        ) >= (1 << 31)
        num_bands = (block_m + block_n - 2) // block_n + 1

        _inkling2_paged_prefill_kernel[(q_blocks, bsz * n_q_heads, num_splits)](
            q, k_cache, v_cache, block_table, cache_seqlens, rl_arg, rq_arg, rp_arg, sinks,
            out, partial_o, partial_ml, k_scales, v_scales, h32,
            q_len, kv_len, num_pages_per_seq, num_splits, num_splits > 1,
            qck, qcv, n_q_heads, n_kv_heads, page_size, head_dim,
            float(scale), int(rel_extent),
            d_rel, d_rel_pad, fused_rel, num_bands, wide_index,
            block_m, block_n,
            codebook=codebook, NONUNIFORM=nonuniform, POLYNOMIAL=polynomial,
            num_warps=num_warps, num_stages=1,
        )
        if num_splits > 1:
            _inkling2_paged_prefill_combine_kernel[(q_blocks, bsz * n_q_heads)](
                partial_o, partial_ml, out, h32, sinks,
                num_splits, qcv, q_len, n_q_heads, head_dim, wide_index, block_m,
                num_warps=8 if block_m >= 128 else 4,
                num_stages=1,
            )

    if not is_qc_direct and kv_len > 0:
        cache_layer.update_kv(cache_seqlens, block_table, k_cache, v_cache, kv_len)
    return out
