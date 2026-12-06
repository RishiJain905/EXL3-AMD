"""Standalone parity and microbenchmark harness for Inkling-2-Mini attention & message-gate ops.

Verifies:
  1. ABI export (`quantlab_exl3_inkling2_ops_abi`, `quantlab_exl3_inkling2_msg_gate_fast_abi`).
  2. Exact parity vs FP32 PyTorch reference for:
     - `inkling2_message_gate_mix` (decode N=1..6 and prefill N=49..1024; stacked & separate weights;
       strided unbind views; with and without trailing RMSNorm; non-vec4 fallback).
     - Fused on-the-fly `r @ rel_proj_h` in `inkling2_attn_nocache` (global & SWA).
     - Fused on-the-fly `r @ rel_proj_h` + 3-zone SWA in `inkling2_attn_swa_ring`
       (decode q=1, verify q=4/6, prefill q=49/256/1024 across ring wrap-around).
     - Fused on-the-fly `r @ rel_proj_h` + staged/direct prefill & decode in
       `inkling2_attn_paged_global` (FP16 and Aster5 quantized KV).
  3. Microbenchmarks (with `--bench`) for:
     - Prefill `inkling2_message_gate_mix` (baseline vs separate fast vs stacked fast).
     - SWA ring prefill & decode (baseline matmul+32x32 vs fused 32x32x4 / 64x64x4 / 64x64x8).
     - Global Aster5 staged prefill at short/16K/120K/256K across splits/chunk/tile configs.
     - Optional `--bench-proj`: M=1024 K=8 mul1 attention EXL3 packed_prefill vs reconstruct_hgemm.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import torch.nn.functional as F

os.environ.setdefault("EXL3_BC_ATTN", "0")
os.environ.setdefault("EXL3_HGEMM_IMPL", "wmma")


def load_ext(so_path: Path, source_dir: Path):
    ext_dir = str(so_path.parent)
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = ext
    spec.loader.exec_module(ext)
    return ext


def _bench_us(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


def _rms_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _ref_msg_gate(
    h: torch.Tensor,
    m: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    eps: float = 1e-6,
    norm_w: torch.Tensor | None = None,
) -> torch.Tensor:
    hf = h.float()
    mf = m.float()
    cat = torch.cat((_rms_f32(hf, eps), _rms_f32(mf, eps)), dim=-1)
    g = F.linear(cat.to(down_w.dtype), down_w).float()
    fg = torch.tanh(F.linear(g, forget_w.float()))
    gg = torch.tanh(F.linear(g, gain_w.float()))
    out = (1.0 - fg) * hf + gg * mf
    if norm_w is not None:
        out = (_rms_f32(out, eps) * norm_w.float()).to(torch.half)
    return out


def _ref_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    rel_proj_h: torch.Tensor,
    sinks: torch.Tensor,
    *,
    scale: float,
    window_left: int = -1,
    q_offset: int | None = None,
) -> torch.Tensor:
    """Exact FP32 attention reference matching Inkling-2 equations."""
    bsz, q_len, n_q, head_dim = q.shape
    _, kv_len, n_kv, _ = k.shape
    rel_extent = rel_proj_h.shape[-1]
    rep = n_q // n_kv

    if q_offset is None:
        q_offset = kv_len - q_len
    q_pos = q_offset + torch.arange(q_len, device=q.device)
    k_pos = torch.arange(kv_len, device=q.device)
    dist = q_pos[:, None] - k_pos[None, :]  # (q_len, kv_len)

    valid = dist >= 0
    if window_left >= 0:
        valid = valid & (dist <= window_left)
    in_rel = valid & (dist < rel_extent)

    # Match materialized FP16 rel_logits precision as well as exact FP32
    rel_logits = torch.matmul(r.half(), rel_proj_h.half()).float().transpose(1, 2)  # (B, H, Q, E)
    gidx = dist.clamp(0, rel_extent - 1)[None, None].expand(bsz, n_q, -1, -1)
    bias = rel_logits.gather(-1, gidx).masked_fill(~in_rel[None, None], 0.0)

    qf = q.float().transpose(1, 2)
    kf = k.float().repeat_interleave(rep, dim=2).transpose(1, 2)
    vf = v.float().repeat_interleave(rep, dim=2).transpose(1, 2)
    scores = (torch.matmul(qf, kf.transpose(-1, -2)) * scale + bias).masked_fill(~valid[None, None], float("-inf"))
    comb = torch.cat([scores, sinks.float().transpose(1, 2).unsqueeze(-1)], dim=-1)
    probs = torch.softmax(comb, dim=-1)[..., :-1]
    out = torch.matmul(probs, vf).transpose(1, 2)
    return out.to(torch.half)


def _check_close(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    max_abs_tol: float,
    cos_tol: float = 0.9999,
    mean_abs_tol: float | None = None,
):
    gf = got.float().flatten()
    rf = ref.float().flatten()
    assert torch.isfinite(gf).all(), f"{name}: non-finite values detected!"
    diff = (gf - rf).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    cos = float(F.cosine_similarity(gf.double().unsqueeze(0), rf.double().unsqueeze(0)).item()) if gf.numel() else 1.0
    ok = (max_abs <= max_abs_tol) and (cos >= cos_tol) and (mean_abs_tol is None or mean_abs <= mean_abs_tol)
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}: max_abs={max_abs:.6f} (tol={max_abs_tol}) mean_abs={mean_abs:.6f} cos={cos:.7f}")
    if not ok:
        raise AssertionError(
            f"{name} failed parity: max_abs={max_abs} (tol={max_abs_tol}), "
            f"mean_abs={mean_abs} (tol={mean_abs_tol}), cos={cos} (tol={cos_tol})"
        )


class _MockFP16CacheLayer:
    """Minimal FP16 paged cache layer matching inkling2_attn_paged_global interface."""

    compand_a = 0.0

    def __init__(self, num_pages: int, page_size: int, n_kv: int, head_dim: int, device: torch.device):
        self.k_cache = torch.zeros((num_pages, page_size, n_kv, head_dim), dtype=torch.half, device=device)
        self.v_cache = torch.zeros((num_pages, page_size, n_kv, head_dim), dtype=torch.half, device=device)

    def get_kv(self, cache_seqlens, block_table, _idx):
        return self.k_cache, self.v_cache

    def update_kv(self, cache_seqlens, block_table, k_cache, v_cache, kv_len):
        pass


def check_abi(so_path: Path):
    print("[1/9] Checking native ABI exports...")
    lib = ctypes.CDLL(str(so_path))
    ops_abi = lib.quantlab_exl3_inkling2_ops_abi()
    fast_abi = lib.quantlab_exl3_inkling2_msg_gate_fast_abi()
    macro_abi = lib.quantlab_exl3_inkling2_macro_fusions_abi()
    qkv_v3_abi = lib.quantlab_exl3_inkling2_qkv_v3_abi()
    attn_wmma_abi = lib.quantlab_exl3_inkling2_attn_wmma_abi()
    print(
        f"  quantlab_exl3_inkling2_ops_abi={ops_abi}, "
        f"msg_gate_fast_abi={fast_abi}, "
        f"macro_fusions_abi={macro_abi}, "
        f"qkv_v3_abi={qkv_v3_abi}, "
        f"attn_wmma_abi={attn_wmma_abi}"
    )
    assert ops_abi >= 1, f"Unexpected inkling2_ops_abi: {ops_abi}"
    assert fast_abi >= 1, f"Unexpected inkling2_msg_gate_fast_abi: {fast_abi}"
    assert macro_abi >= 1, f"Unexpected inkling2_macro_fusions_abi: {macro_abi}"
    assert qkv_v3_abi >= 1, f"Unexpected inkling2_qkv_v3_abi: {qkv_v3_abi}"
    assert attn_wmma_abi >= 1, f"Unexpected inkling2_attn_wmma_abi: {attn_wmma_abi}"


@torch.no_grad()
def test_msg_gate_parity(ext, dev: torch.device):
    print("[2/9] Testing inkling2_message_gate_mix parity (decode + prefill, stacked/separate, norm/nonorm, strided)...")
    torch.manual_seed(42)
    eps = 1e-6

    cases = [
        ("decode_N1_bf16_norm", 1, 1, 2304, 64, torch.bfloat16, True, True, False),
        ("decode_N6_bf16_norm_strided", 1, 6, 2304, 64, torch.bfloat16, True, True, True),
        ("prefill_N49_bf16_norm_stacked", 1, 49, 2304, 64, torch.bfloat16, True, True, True),
        ("prefill_N256_bf16_norm_sep", 1, 256, 2304, 64, torch.bfloat16, True, False, True),
        ("prefill_N1024_bf16_norm_stacked", 1, 1024, 2304, 64, torch.bfloat16, True, True, True),
        ("prefill_N1024_bf16_nonorm_stacked", 1, 1024, 2304, 64, torch.bfloat16, False, True, False),
        ("prefill_N1024_fp16_norm_stacked", 1, 1024, 2304, 64, torch.float16, True, True, True),
        ("prefill_N37_unaligned_scalar_fb", 1, 37, 250, 32, torch.bfloat16, True, True, False),
    ]

    for name, bsz, seqlen, H, R, w_dtype, has_norm, stacked, strided_m in cases:
        h = torch.randn((bsz, seqlen, H), dtype=torch.float32, device=dev) * 0.5
        if strided_m:
            msgs = torch.randn((bsz, seqlen, 4, H), dtype=torch.float32, device=dev) * 0.5
            m = msgs.unbind(dim=-2)[1]
            assert not m.is_contiguous()
        else:
            m = torch.randn((bsz, seqlen, H), dtype=torch.float32, device=dev) * 0.5

        down_w = (torch.randn((R, 2 * H), dtype=torch.float32, device=dev) * 0.05).to(w_dtype).contiguous()
        fw_raw = (torch.randn((H, R), dtype=torch.float32, device=dev) * 0.1).to(w_dtype).contiguous()
        gw_raw = (torch.randn((H, R), dtype=torch.float32, device=dev) * 0.1).to(w_dtype).contiguous()
        if stacked:
            fg_w = torch.cat((fw_raw, gw_raw), dim=0).contiguous()
            fw = fg_w[:H]
            gw = fg_w[H:]
        else:
            fw, gw = fw_raw, gw_raw

        norm_w = (torch.randn((H,), dtype=torch.float32, device=dev).abs() * 0.5 + 0.5).to(torch.half) if has_norm else None
        ref = _ref_msg_gate(h, m, down_w, fw, gw, eps, norm_w)

        os.environ["EXL3_INKLING2_MSG_GATE_FAST"] = "1"
        got_fast = ext.inkling2_message_gate_mix(h, m, down_w, fw, gw, eps, norm_w)
        tol = 0.06 if w_dtype == torch.bfloat16 else 0.008
        mean_tol = 0.003 if w_dtype == torch.bfloat16 else 0.001
        _check_close(f"{name}[fast=1]", got_fast, ref, max_abs_tol=tol, mean_abs_tol=mean_tol, cos_tol=0.99995)

        if seqlen > 16 and stacked:
            # Verify stacked and separate fast paths match closely
            got_sep = ext.inkling2_message_gate_mix(h, m, down_w, fw_raw, gw_raw, eps, norm_w)
            _check_close(f"{name}[stacked_vs_sep]", got_fast, got_sep, max_abs_tol=0.02, mean_abs_tol=0.001, cos_tol=0.99999)

        if seqlen in (49, 1024) and w_dtype == torch.bfloat16 and has_norm:
            os.environ["EXL3_INKLING2_MSG_GATE_FAST"] = "0"
            got_slow = ext.inkling2_message_gate_mix(h, m, down_w, fw, gw, eps, norm_w)
            _check_close(f"{name}[fast=0_killswitch]", got_slow, ref, max_abs_tol=0.02, mean_abs_tol=0.001, cos_tol=0.99999)
            os.environ["EXL3_INKLING2_MSG_GATE_FAST"] = "1"


@torch.no_grad()
def test_nocache_parity(dev: torch.device):
    print("[3/9] Testing fused rel_logits in inkling2_attn_nocache...")
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_nocache

    torch.manual_seed(101)
    n_q, n_kv, head_dim, d_rel, rel_ext = 24, 8, 128, 16, 1024
    scale = head_dim ** -0.5
    rel_proj_h = (torch.randn((d_rel, rel_ext), device=dev, dtype=torch.float32) * 0.25).half().contiguous()

    for q_len, window_left in [(1, -1), (6, 1023), (49, 1023), (49, -1), (73, 1023), (256, 1023), (256, -1), (1024, 1023), (1200, -1)]:
        bsz = 1
        q = (torch.randn((bsz, q_len, n_q, head_dim), device=dev) * 0.5).half()
        k = (torch.randn((bsz, q_len, n_kv, head_dim), device=dev) * 0.5).half()
        v = (torch.randn((bsz, q_len, n_kv, head_dim), device=dev) * 0.5).half()
        r = (torch.randn((bsz, q_len, n_q, d_rel), device=dev) * 0.5).half()
        sinks = torch.randn((bsz, q_len, n_q), device=dev, dtype=torch.float32) * 0.5
        rel_logits = torch.matmul(r, rel_proj_h)

        out_mat = inkling2_attn_nocache(q, k, v, rel_logits, sinks, scale=scale, window_left=window_left)
        out_fus = inkling2_attn_nocache(q, k, v, None, sinks, scale=scale, window_left=window_left, rel_q=r, rel_proj=rel_proj_h)
        _check_close(f"nocache_q{q_len}_w{window_left}[fus_vs_mat]", out_fus, out_mat, max_abs_tol=0.005, cos_tol=0.99999)

        if q_len <= 256:
            ref = _ref_attn(q, k, v, r, rel_proj_h, sinks, scale=scale, window_left=window_left)
            _check_close(f"nocache_q{q_len}_w{window_left}[fus_vs_fp32ref]", out_fus, ref, max_abs_tol=0.005, cos_tol=0.99998)


@torch.no_grad()
def test_swa_ring_parity(dev: torch.device):
    print("[4/9] Testing fused rel_logits + 3-zone SWA in inkling2_attn_swa_ring...")
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_swa_ring

    torch.manual_seed(202)
    n_q, n_kv, head_dim, d_rel, rel_ext = 24, 8, 128, 16, 1024
    ring_size = 2048
    window_left = 1023
    scale = head_dim ** -0.5
    rel_proj_h = (torch.randn((d_rel, rel_ext), device=dev, dtype=torch.float32) * 0.25).half().contiguous()
    slots = torch.tensor([0], dtype=torch.long, device=dev)

    # Test decode (q=1), verify (q=4, 6), and prefill (q=49, 256, 1024) at various occupied lengths (including ring wrap)
    cases = [
        (1, 0),
        (1, 50),
        (1, 1023),
        (1, 2048),
        (1, 3500),
        (4, 100),
        (6, 1020),
        (6, 2045),
        (49, 0),
        (49, 1024),
        (256, 0),
        (256, 1024),
        (1024, 0),
        (1024, 512),
        (1024, 2000),
    ]

    for q_len, occupied in cases:
        total_k = occupied + q_len
        k_full = (torch.randn((1, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        v_full = (torch.randn((1, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        q = (torch.randn((1, q_len, n_q, head_dim), device=dev) * 0.5).half()
        r = (torch.randn((1, q_len, n_q, d_rel), device=dev) * 0.5).half()
        sinks = torch.randn((1, q_len, n_q), device=dev, dtype=torch.float32) * 0.5
        rel_logits = torch.matmul(r, rel_proj_h)

        # Populate ring buffer with last min(occupied, ring_size) history tokens
        k_ring_mat = torch.zeros((1, ring_size, n_kv, head_dim), dtype=torch.half, device=dev)
        v_ring_mat = torch.zeros((1, ring_size, n_kv, head_dim), dtype=torch.half, device=dev)
        if occupied > 0:
            hist_start = max(0, occupied - ring_size)
            hist_pos = torch.arange(hist_start, occupied, device=dev)
            ring_idx = hist_pos & (ring_size - 1)
            k_ring_mat[0, ring_idx] = k_full[0, hist_start:occupied]
            v_ring_mat[0, ring_idx] = v_full[0, hist_start:occupied]
        k_ring_fus = k_ring_mat.clone()
        v_ring_fus = v_ring_mat.clone()

        k_new = k_full[:, occupied:]
        v_new = v_full[:, occupied:]
        seqlens = torch.tensor([occupied], dtype=torch.int32, device=dev)

        out_mat = inkling2_attn_swa_ring(
            q, k_new, v_new, k_ring_mat, v_ring_mat, rel_logits, sinks, slots, seqlens,
            scale=scale, window_left=window_left,
        )
        out_fus = inkling2_attn_swa_ring(
            q, k_new, v_new, k_ring_fus, v_ring_fus, None, sinks, slots, seqlens,
            scale=scale, window_left=window_left, rel_q=r, rel_proj=rel_proj_h,
        )
        _check_close(f"swa_q{q_len}_occ{occupied}[fus_vs_mat]", out_fus, out_mat, max_abs_tol=0.005, cos_tol=0.99999)

        if total_k <= 2048:
            ref = _ref_attn(q, k_full, v_full, r, rel_proj_h, sinks, scale=scale, window_left=window_left, q_offset=occupied)
            _check_close(f"swa_q{q_len}_occ{occupied}[fus_vs_fp32ref]", out_fus, ref, max_abs_tol=0.005, cos_tol=0.99998)


@torch.no_grad()
def test_paged_global_parity(dev: torch.device):
    print("[5/9] Testing fused rel_logits + staged/direct prefill & decode in inkling2_attn_paged_global...")
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_paged_global
    from exllamav3.cache.aster import CacheLayer_aster

    torch.manual_seed(303)
    n_q, n_kv, head_dim, d_rel, rel_ext = 24, 8, 128, 16, 1024
    page_size = 256
    scale = head_dim ** -0.5
    rel_proj_h = (torch.randn((d_rel, rel_ext), device=dev, dtype=torch.float32) * 0.25).half().contiguous()

    # Part A: FP16 paged global (decode q=1, verify q=6, prefill q=64, 256, 1024)
    for q_len, occupied in [(1, 1500), (6, 2048), (64, 1024), (256, 2048), (1024, 4096)]:
        total_k = occupied + q_len
        num_pages = (total_k + page_size - 1) // page_size
        k_full = (torch.randn((1, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        v_full = (torch.randn((1, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        q = (torch.randn((1, q_len, n_q, head_dim), device=dev) * 0.5).half()
        r = (torch.randn((1, q_len, n_q, d_rel), device=dev) * 0.5).half()
        sinks = torch.randn((1, q_len, n_q), device=dev, dtype=torch.float32) * 0.5
        rel_logits = torch.matmul(r, rel_proj_h)

        # Permuted page table to verify non-identity paging
        perm = torch.randperm(num_pages, dtype=torch.int32, device=dev)
        block_table = perm.unsqueeze(0)
        layer_mat = _MockFP16CacheLayer(num_pages, page_size, n_kv, head_dim, dev)
        layer_fus = _MockFP16CacheLayer(num_pages, page_size, n_kv, head_dim, dev)

        # Fill occupied prefix
        if occupied > 0:
            for p_idx in range((occupied + page_size - 1) // page_size):
                lo = p_idx * page_size
                hi = min(occupied, lo + page_size)
                phys = int(perm[p_idx].item())
                layer_mat.k_cache[phys, : hi - lo] = k_full[0, lo:hi]
                layer_mat.v_cache[phys, : hi - lo] = v_full[0, lo:hi]
            layer_fus.k_cache.copy_(layer_mat.k_cache)
            layer_fus.v_cache.copy_(layer_mat.v_cache)

        seqlens = torch.tensor([occupied], dtype=torch.int32, device=dev)
        out_mat = inkling2_attn_paged_global(
            q, k_full[:, occupied:], v_full[:, occupied:], layer_mat, block_table, seqlens, rel_logits, sinks, scale=scale,
        )
        out_fus = inkling2_attn_paged_global(
            q, k_full[:, occupied:], v_full[:, occupied:], layer_fus, block_table, seqlens, None, sinks,
            scale=scale, rel_q=r, rel_proj=rel_proj_h,
        )
        _check_close(f"paged_fp16_q{q_len}_occ{occupied}[fus_vs_mat]", out_fus, out_mat, max_abs_tol=0.005, cos_tol=0.99999)
        if total_k <= 2048:
            ref = _ref_attn(q, k_full, v_full, r, rel_proj_h, sinks, scale=scale, window_left=-1, q_offset=occupied)
            _check_close(f"paged_fp16_q{q_len}_occ{occupied}[fus_vs_fp32ref]", out_fus, ref, max_abs_tol=0.005, cos_tol=0.99998)

    # Part B: Aster5 quantized paged global (staged multi-chunk prefill + decode)
    mock_attn = SimpleNamespace(num_kv_heads=n_kv, head_dim=head_dim)
    for q_len, occupied in [(1, 16384), (6, 16384), (256, 8192), (1024, 16384)]:
        total_k = occupied + q_len
        num_pages = (total_k + page_size - 1) // page_size
        cl = CacheLayer_aster(
            config=None,
            attention=mock_attn,
            cache_id=0,
            max_num_tokens=num_pages * page_size,
            k_bits=5,
            v_bits=5,
            compand_a=0.0,
        )
        cl.alloc(dev)
        block_table = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)

        # Populate occupied prefix in 4096-token slices
        pos = 0
        while pos < occupied:
            step = min(4096, occupied - pos)
            kp = (torch.randn((1, step, n_kv, head_dim), device=dev) * 0.5).half()
            vp = (torch.randn((1, step, n_kv, head_dim), device=dev) * 0.5).half()
            cl.update_kv_direct(torch.tensor([pos], dtype=torch.int32, device=dev), block_table, kp, vp, step)
            pos += step

        q = (torch.randn((1, q_len, n_q, head_dim), device=dev) * 0.5).half()
        k_new = (torch.randn((1, q_len, n_kv, head_dim), device=dev) * 0.5).half()
        v_new = (torch.randn((1, q_len, n_kv, head_dim), device=dev) * 0.5).half()
        r = (torch.randn((1, q_len, n_q, d_rel), device=dev) * 0.5).half()
        sinks = torch.randn((1, q_len, n_q), device=dev, dtype=torch.float32) * 0.5
        rel_logits = torch.matmul(r, rel_proj_h)
        seqlens = torch.tensor([occupied], dtype=torch.int32, device=dev)

        # Compare materialized (with legacy splits=2) vs fused (auto splits=1)
        os.environ["EXL3_QC_STAGE_SPLITS"] = "2"
        out_mat = inkling2_attn_paged_global(q, k_new, v_new, cl, block_table, seqlens, rel_logits, sinks, scale=scale)
        os.environ.pop("EXL3_QC_STAGE_SPLITS", None)
        out_fus = inkling2_attn_paged_global(
            q, k_new, v_new, cl, block_table, seqlens, None, sinks, scale=scale, rel_q=r, rel_proj=rel_proj_h,
        )
        _check_close(f"paged_aster5_q{q_len}_occ{occupied}[fus_vs_mat]", out_fus, out_mat, max_abs_tol=0.005, cos_tol=0.99999)
        # Also verify FP16 sinks parity on prefill (used by fast attn_sink_proj path)
        if q_len == 1024:
            out_s16 = inkling2_attn_paged_global(
                q, k_new, v_new, cl, block_table, seqlens, rel_logits, sinks.half(), scale=scale,
            )
            _check_close(f"paged_aster5_q{q_len}_occ{occupied}[sinks_f16]", out_s16, out_mat, max_abs_tol=0.005, cos_tol=0.99999)
        cl.free()


@torch.no_grad()
def test_macro_fusions_parity(ext, dev: torch.device):
    print("[6/9] Testing Step 3b macro-fusions parity (sconv+res, local_kv_sconv_norm, qr_l2_clip, msg_gate_qkv)...")
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_swa_ring

    torch.manual_seed(404)
    eps = 1e-6

    # 6a. inkling2_static_sconv(..., residual_add=...)
    inv_scale = 1.0 / math.sqrt(5.0)
    for bsz, seqlen, out_fp16, res_dt in [
        (1, 1, False, torch.half),
        (1, 1, True, torch.float32),
        (1, 6, False, torch.half),
        (2, 6, True, torch.float32),
        (1, 49, False, torch.float32),
        (1, 1024, True, torch.float32),
        (1, 1024, False, torch.half),
    ]:
        C, K, hist_w = 2304, 4, 19
        x = torch.randn((bsz, seqlen, C), dtype=torch.float32, device=dev) * 0.5
        w = torch.randn((C, K), dtype=torch.float32, device=dev) * 0.25
        res = (torch.randn((bsz, seqlen, C), dtype=torch.float32, device=dev) * 0.5).to(res_dt)
        buf_ref = torch.randn((4, C, hist_w), dtype=torch.float32, device=dev) * 0.3
        buf_fus = buf_ref.clone()
        slots = torch.arange(bsz, dtype=torch.long, device=dev)

        y_ref = ext.inkling2_static_sconv(x, w, buf_ref, slots, True, inv_scale, False)
        y_ref = (y_ref + res.float()).to(torch.half if out_fp16 else torch.float32)
        y_fus = ext.inkling2_static_sconv(x, w, buf_fus, slots, True, inv_scale, out_fp16, res)
        tol = 0.002 if out_fp16 else 1e-5
        _check_close(f"sconv_res_B{bsz}_T{seqlen}_f16={int(out_fp16)}", y_fus, y_ref, max_abs_tol=tol, cos_tol=0.999999)
        _check_close(f"sconv_res_buf_B{bsz}_T{seqlen}", buf_fus, buf_ref, max_abs_tol=1e-6, cos_tol=0.9999999)

    # 6b. inkling2_local_kv_sconv_norm (D=128 K=4 fast path + D=96 K=5 general path + unbuffered)
    for bsz, seqlen, n_kv, head_dim, K, buffered, slot_dt in [
        (1, 1, 8, 128, 4, True, torch.long),
        (1, 6, 8, 128, 4, True, torch.long),
        (2, 6, 8, 128, 4, True, torch.int32),
        (1, 49, 8, 128, 4, True, torch.long),
        (1, 1024, 8, 128, 4, True, torch.long),
        (1, 6, 8, 128, 4, False, torch.long),
        (1, 1024, 4, 96, 5, True, torch.long),
    ]:
        C = n_kv * head_dim
        hist_w = (K - 1) + 16
        k = (torch.randn((bsz, seqlen, C), dtype=torch.float32, device=dev) * 0.5).half()
        v = (torch.randn((bsz, seqlen, C), dtype=torch.float32, device=dev) * 0.5).half()
        kw = torch.randn((C, K), dtype=torch.float32, device=dev) * 0.25
        vw = torch.randn((C, K), dtype=torch.float32, device=dev) * 0.25
        if buffered:
            ck_ref = torch.randn((4, C, hist_w), dtype=torch.float32, device=dev) * 0.3
            cv_ref = torch.randn((4, C, hist_w), dtype=torch.float32, device=dev) * 0.3
            ck_fus = ck_ref.clone()
            cv_fus = cv_ref.clone()
            slots = torch.arange(bsz, dtype=slot_dt, device=dev)
        else:
            ck_ref = cv_ref = ck_fus = cv_fus = slots = None

        ks_ref = ext.inkling2_static_sconv(k, kw, ck_ref, slots, True, inv_scale, False)
        vs_ref = ext.inkling2_static_sconv(v, vw, cv_ref, slots, True, inv_scale, False)
        k_ref = ext.inkling2_l2_clip(ks_ref.view(bsz, seqlen, n_kv, head_dim), 1.0, None, None)
        v_ref = _rms_f32(vs_ref.view(bsz, seqlen, n_kv, head_dim), eps).to(torch.half)

        k_fus, v_fus = ext.inkling2_local_kv_sconv_norm(
            k, v, kw, vw, ck_fus, cv_fus, slots, True, inv_scale, n_kv, head_dim, 1.0, eps,
        )
        tag = f"local_kv_B{bsz}_T{seqlen}_D{head_dim}_K{K}_buf={int(buffered)}"
        _check_close(f"{tag}[K]", k_fus, k_ref, max_abs_tol=0.002, cos_tol=0.99999)
        _check_close(f"{tag}[V]", v_fus, v_ref, max_abs_tol=0.002, cos_tol=0.99999)
        if buffered:
            _check_close(f"{tag}[conv_k]", ck_fus, ck_ref, max_abs_tol=1e-6, cos_tol=0.9999999)
            _check_close(f"{tag}[conv_v]", cv_fus, cv_ref, max_abs_tol=1e-6, cos_tol=0.9999999)

    # 6c. inkling2_qr_l2_clip
    for bsz, seqlen, use_tau, scale_kind in [
        (1, 1, False, "hd"),
        (1, 6, True, "hd"),
        (2, 6, True, "d"),
        (1, 1024, False, "hd"),
        (1, 1024, True, "none"),
    ]:
        H, Dq, Dr = 24, 128, 16
        q = (torch.randn((bsz, seqlen, H, Dq), device=dev) * 0.7).half()
        r = (torch.randn((bsz, seqlen, H, Dr), device=dev) * 0.7).half()
        if scale_kind == "hd":
            qs = torch.randn((H, Dq), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
            rs = torch.randn((H, Dr), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
        elif scale_kind == "d":
            qs = torch.randn((Dq,), dtype=torch.float32, device=dev) * 0.5 + 1.0
            rs = torch.randn((Dr,), dtype=torch.float32, device=dev) * 0.5 + 1.0
        else:
            qs = rs = None
        tau = (torch.rand((bsz, seqlen, 1, 1), dtype=torch.float32, device=dev) * 0.4 + 1.0) if use_tau else None

        q_ref = ext.inkling2_l2_clip(q, 1.0, qs, tau)
        r_ref = ext.inkling2_l2_clip(r, 1.0, rs, tau)
        q_fus, r_fus = ext.inkling2_qr_l2_clip(q, r, 1.0, 1.0, qs, rs, tau)
        _check_close(f"qr_l2_B{bsz}_T{seqlen}_tau={int(use_tau)}_{scale_kind}[Q]", q_fus, q_ref, max_abs_tol=1e-5, cos_tol=0.9999999)
        _check_close(f"qr_l2_B{bsz}_T{seqlen}_tau={int(use_tau)}_{scale_kind}[R]", r_fus, r_ref, max_abs_tol=1e-5, cos_tol=0.9999999)

    # 6d. inkling2_message_gate_mix_qkv (local shared h/nw + global strided 3-head h/nw + nonorm)
    for name, bsz, seqlen, shared_h, nw_mode in [
        ("qkv_local_T1", 1, 1, True, "shared"),
        ("qkv_local_T6", 1, 6, True, "shared"),
        ("qkv_global_T1", 1, 1, False, "per_branch"),
        ("qkv_global_T6_B2", 2, 6, False, "per_branch"),
        ("qkv_nonorm_T6", 1, 6, False, "none"),
        ("qkv_prefill_T49", 1, 49, True, "shared"),
        ("qkv_prefill_T1024", 1, 1024, False, "per_branch"),
    ]:
        H, R = 2304, 64
        if shared_h:
            h_q = h_k = h_v = torch.randn((bsz, seqlen, H), dtype=torch.float32, device=dev) * 0.5
        else:
            h3 = torch.randn((bsz, seqlen, 3, H), dtype=torch.float32, device=dev) * 0.5
            h_q, h_k, h_v = h3.unbind(dim=-2)
        msgs = torch.randn((bsz, seqlen, 4, H), dtype=torch.float32, device=dev) * 0.5
        m_q, m_k, m_v, _ = msgs.unbind(dim=-2)

        ws = []
        for _ in range(3):
            dw = (torch.randn((R, 2 * H), device=dev) * 0.05).to(torch.bfloat16).contiguous()
            fg = (torch.randn((2 * H, R), device=dev) * 0.1).to(torch.bfloat16).contiguous()
            ws.append((dw, fg[:H], fg[H:]))

        if nw_mode == "shared":
            nw = (torch.randn((H,), device=dev).abs() * 0.5 + 0.5).to(torch.half)
            nws = (nw, nw, nw)
        elif nw_mode == "per_branch":
            nw = (torch.randn((3, H), device=dev).abs() * 0.5 + 0.5).to(torch.half).contiguous()
            nws = (nw[0], nw[1], nw[2])
        else:
            nw = None
            nws = (None, None, None)

        q_ref = ext.inkling2_message_gate_mix(h_q, m_q, *ws[0], eps, nws[0])
        k_ref = ext.inkling2_message_gate_mix(h_k, m_k, *ws[1], eps, nws[1])
        v_ref = ext.inkling2_message_gate_mix(h_v, m_v, *ws[2], eps, nws[2])

        q_fus, k_fus, v_fus = ext.inkling2_message_gate_mix_qkv(
            h_q, h_k, h_v, m_q, m_k, m_v,
            *ws[0], *ws[1], *ws[2],
            eps, nw,
        )
        _check_close(f"{name}[Q]", q_fus, q_ref, max_abs_tol=1e-4, cos_tol=0.9999999)
        _check_close(f"{name}[K]", k_fus, k_ref, max_abs_tol=1e-4, cos_tol=0.9999999)
        _check_close(f"{name}[V]", v_fus, v_ref, max_abs_tol=1e-4, cos_tol=0.9999999)

    # 6e. FP16 sinks parity in SWA ring prefill (q=1024)
    n_q, n_kv, head_dim, d_rel, rel_ext = 24, 8, 128, 16, 1024
    q = (torch.randn((1, 1024, n_q, head_dim), device=dev) * 0.5).half()
    k = (torch.randn((1, 1024, n_kv, head_dim), device=dev) * 0.5).half()
    v = (torch.randn((1, 1024, n_kv, head_dim), device=dev) * 0.5).half()
    r = (torch.randn((1, 1024, n_q, d_rel), device=dev) * 0.5).half()
    rel_proj_h = (torch.randn((d_rel, rel_ext), device=dev) * 0.25).half().contiguous()
    rel_logits = torch.matmul(r, rel_proj_h)
    sinks_f32 = torch.randn((1, 1024, n_q), dtype=torch.float32, device=dev) * 0.5
    k_ring = torch.randn((1, 2048, n_kv, head_dim), dtype=torch.half, device=dev) * 0.5
    v_ring = torch.randn((1, 2048, n_kv, head_dim), dtype=torch.half, device=dev) * 0.5
    slots = torch.tensor([0], dtype=torch.long, device=dev)
    seqlens = torch.tensor([1024], dtype=torch.int32, device=dev)
    out_f32 = inkling2_attn_swa_ring(
        q, k, v, k_ring.clone(), v_ring.clone(), rel_logits, sinks_f32, slots, seqlens,
        scale=head_dim ** -0.5, window_left=1023,
    )
    out_f16 = inkling2_attn_swa_ring(
        q, k, v, k_ring.clone(), v_ring.clone(), rel_logits, sinks_f32.half(), slots, seqlens,
        scale=head_dim ** -0.5, window_left=1023,
    )
    _check_close("swa_q1024[sinks_f16_vs_f32]", out_f16, out_f32, max_abs_tol=0.002, cos_tol=0.999999)


@torch.no_grad()
def test_track_b2a_qkv_wo_parity(ext, dev: torch.device):
    print("[7/9] Testing Track B.2a parity (reconstruct_had_multi, hgemm_f32_wmma, strided ops)...")
    torch.manual_seed(505)

    # 7a. inkling2_reconstruct_had_multi vs ext.reconstruct_had_slice (1, 3, and 5 matrices)
    for tag, k_dim, n_list, bits, mcg, mul1 in [
        ("1mat_wo_K8_mul1", 3072, [2304], 8, False, True),
        ("3mat_qgr_K8_mul1", 2304, [3072, 3072, 384], 8, False, True),
        ("5mat_qgrkv_K8_mul1", 2304, [3072, 3072, 384, 1024, 1024], 8, False, True),
        ("3mat_qgr_K4_mcg", 2304, [3072, 3072, 384], 4, True, False),
        ("2mat_kv_K4_std", 2304, [1024, 1024], 4, False, False),
    ]:
        trellises, suhs, svhs, refs = [], [], [], []
        for n_dim in n_list:
            tr = torch.randint(-32768, 32767, (k_dim // 16, n_dim // 16, 16 * bits), dtype=torch.int16, device=dev)
            su = torch.where(torch.rand((k_dim,), device=dev) > 0.5, 1.0, -1.0).half().contiguous()
            sv = (torch.randn((n_dim,), device=dev) * 0.25).half().contiguous()
            w_ref = torch.empty((k_dim, n_dim), dtype=torch.half, device=dev)
            ext.reconstruct_had_slice(w_ref, tr, su, sv, bits, mcg, mul1, 0)
            trellises.append(tr)
            suhs.append(su)
            svhs.append(sv)
            refs.append(w_ref)
        w_cat_ref = torch.cat(refs, dim=1)
        w_cat_got = ext.inkling2_reconstruct_had_multi(trellises, suhs, svhs, bits, mcg, mul1)
        _check_close(f"recon_multi_{tag}", w_cat_got, w_cat_ref, max_abs_tol=0.002, cos_tol=0.999999)

    # 7b. inkling2_hgemm_f32_wmma vs FP32 matmul & ext.hgemm (wo_ud 3072->2304)
    for m_rows in (64, 100, 256, 1024, 2048):
        a = (torch.randn((m_rows, 3072), device=dev) * 0.25).half().contiguous()
        b = (torch.randn((3072, 2304), device=dev) * 0.25).half().contiguous()
        c_got = torch.empty((m_rows, 2304), dtype=torch.float32, device=dev)
        c_ext = torch.empty((m_rows, 2304), dtype=torch.float32, device=dev)
        ext.inkling2_hgemm_f32_wmma(a, b, c_got)
        ext.hgemm(a, b, c_ext)
        c_ref = torch.matmul(a.float(), b.float())
        _check_close(f"hgemm_f32_wmma_M{m_rows}[vs_f32ref]", c_got, c_ref, max_abs_tol=0.05, cos_tol=0.999999)
        _check_close(f"hgemm_f32_wmma_M{m_rows}[vs_hgemm]", c_got, c_ext, max_abs_tol=0.02, cos_tol=0.999999)

    # 7c. Zero-copy strided consumers from batched Y_cat (8576 cols)
    for bsz, seqlen in ((1, 49), (1, 1024), (2, 256)):
        q_dim, r_dim, kv_dim = 3072, 384, 1024
        y_cat = (torch.randn((bsz, seqlen, 2 * q_dim + r_dim + 2 * kv_dim), device=dev) * 0.5).half().contiguous()
        q_s = y_cat[..., 0:q_dim].view(bsz, seqlen, 24, 128)
        g_s = y_cat[..., q_dim : 2 * q_dim]
        r_s = y_cat[..., 2 * q_dim : 2 * q_dim + r_dim].view(bsz, seqlen, 24, 16)
        k_s = y_cat[..., 2 * q_dim + r_dim : 2 * q_dim + r_dim + kv_dim]
        v_s = y_cat[..., 2 * q_dim + r_dim + kv_dim :]
        assert not g_s.is_contiguous() and not k_s.is_contiguous() and not v_s.is_contiguous()

        qs = (torch.randn((24, 128), device=dev) * 0.3 + 1.0).to(torch.bfloat16)
        rs = (torch.randn((24, 16), device=dev) * 0.3 + 1.0).to(torch.bfloat16)
        q_got, r_got = ext.inkling2_qr_l2_clip(q_s, r_s, 1.0, 1.0, qs, rs, None)
        q_ref, r_ref = ext.inkling2_qr_l2_clip(q_s.contiguous(), r_s.contiguous(), 1.0, 1.0, qs, rs, None)
        _check_close(f"strided_qr_B{bsz}_T{seqlen}[Q]", q_got, q_ref, max_abs_tol=1e-5, cos_tol=0.9999999)
        _check_close(f"strided_qr_B{bsz}_T{seqlen}[R]", r_got, r_ref, max_abs_tol=1e-5, cos_tol=0.9999999)

        kw = torch.randn((kv_dim, 4), dtype=torch.float32, device=dev) * 0.25
        vw = torch.randn((kv_dim, 4), dtype=torch.float32, device=dev) * 0.25
        ck1 = torch.randn((4, kv_dim, 19), dtype=torch.float32, device=dev) * 0.2
        cv1 = torch.randn((4, kv_dim, 19), dtype=torch.float32, device=dev) * 0.2
        ck2, cv2 = ck1.clone(), cv1.clone()
        slots = torch.arange(bsz, dtype=torch.long, device=dev)
        inv_s = 1.0 / math.sqrt(5.0)
        ko1, vo1 = ext.inkling2_local_kv_sconv_norm(k_s, v_s, kw, vw, ck1, cv1, slots, True, inv_s, 8, 128, 1.0, 1e-6)
        ko2, vo2 = ext.inkling2_local_kv_sconv_norm(
            k_s.contiguous(), v_s.contiguous(), kw, vw, ck2, cv2, slots, True, inv_s, 8, 128, 1.0, 1e-6
        )
        _check_close(f"strided_local_kv_B{bsz}_T{seqlen}[K]", ko1, ko2, max_abs_tol=1e-5, cos_tol=0.9999999)
        _check_close(f"strided_local_kv_B{bsz}_T{seqlen}[V]", vo1, vo2, max_abs_tol=1e-5, cos_tol=0.9999999)
        _check_close(f"strided_local_kv_B{bsz}_T{seqlen}[ck]", ck1, ck2, max_abs_tol=1e-6, cos_tol=0.9999999)

        x_ms = (torch.randn((bsz, seqlen, q_dim), device=dev) * 0.5).half().contiguous()
        x_ref = (x_ms.float() * torch.sigmoid(g_s.float())).to(torch.half)
        ext.inkling2_mul_sigmoid_strided_(x_ms, g_s)
        _check_close(f"strided_mul_sigmoid_B{bsz}_T{seqlen}", x_ms, x_ref, max_abs_tol=0.002, cos_tol=0.999999)


@torch.no_grad()
def test_track_b2b_b2c_hip_attn_parity(ext, dev: torch.device):
    print("[8/9] Testing Track B.2b/B.2c native HIP WMMA attention parity (SWA + Global FP16/Q4/Aster5/Turbo4/QJL + T=2048)...")
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_swa_ring, inkling2_attn_paged_global
    from exllamav3.cache.quant import CacheLayer_quant
    from exllamav3.cache.aster import CacheLayer_aster

    try:
        from exllamav3.cache.turbo4 import CacheLayer_turbo4
    except Exception:
        CacheLayer_turbo4 = None

    torch.manual_seed(606)
    head_dim, d_rel, rel_ext = 128, 16, 1024
    scale = head_dim ** -0.5
    rel_proj_h = (torch.randn((d_rel, rel_ext), device=dev, dtype=torch.float32) * 0.25).half().contiguous()
    rel_proj_t = rel_proj_h.t().contiguous()

    # 8a. SWA Ring WMMA (GQA=3 + GQA=2 fallback, T=49..2048 including ring-safe T=2048 @ occ=2048!)
    ring_size = 2048
    window_left = 1023
    swa_cases = [
        ("gqa3_q49_occ0", 1, 49, 0, 24, 8, torch.float32),
        ("gqa3_q256_occ1500_f16sink", 1, 256, 1500, 24, 8, torch.half),
        ("gqa3_q1024_occ0", 1, 1024, 0, 24, 8, torch.half),
        ("gqa3_q1024_occ2000_B2", 2, 1024, 2000, 24, 8, torch.half),
        ("gqa3_q2048_occ2048_ring_safe", 1, 2048, 2048, 24, 8, torch.half),
        ("gqa2_fb_q140_occ512", 1, 140, 512, 16, 8, torch.float32),
    ]
    for label, bsz, q_len, occupied, n_q, n_kv, sink_dt in swa_cases:
        total_k = occupied + q_len
        k_full = (torch.randn((bsz, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        v_full = (torch.randn((bsz, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        q = (torch.randn((bsz, q_len, n_q, head_dim), device=dev) * 0.5).half()
        r = (torch.randn((bsz, q_len, n_q, d_rel), device=dev) * 0.5).half()
        sinks = (torch.randn((bsz, q_len, n_q), device=dev, dtype=torch.float32) * 0.5).to(sink_dt)
        slots = torch.arange(bsz, dtype=torch.int32, device=dev)
        seqlens = torch.full((bsz,), occupied, dtype=torch.int32, device=dev)

        k_ring0 = torch.zeros((bsz, ring_size, n_kv, head_dim), dtype=torch.half, device=dev)
        v_ring0 = torch.zeros((bsz, ring_size, n_kv, head_dim), dtype=torch.half, device=dev)
        if occupied > 0:
            hist_start = max(0, occupied - ring_size)
            hist_pos = torch.arange(hist_start, occupied, device=dev)
            ring_idx = hist_pos & (ring_size - 1)
            k_ring0[:, ring_idx] = k_full[:, hist_start:occupied]
            v_ring0[:, ring_idx] = v_full[:, hist_start:occupied]

        k_new = k_full[:, occupied:].contiguous()
        v_new = v_full[:, occupied:].contiguous()

        # Reference via Triton (with ring-safe sub-chunking) or exact FP32 ref
        os.environ["EXL3_INKLING2_HIP_ATTN"] = "0"
        k_rt, v_rt = k_ring0.clone(), v_ring0.clone()
        out_tri = inkling2_attn_swa_ring(
            q, k_new, v_new, k_rt, v_rt, None, sinks, slots, seqlens,
            scale=scale, window_left=window_left, rel_q=r, rel_proj=rel_proj_h,
        )

        # HIP WMMA materialized rel
        os.environ["EXL3_INKLING2_HIP_ATTN"] = "1"
        os.environ["EXL3_INKLING2_HIP_FUSED_REL"] = "0"
        k_hm, v_hm = k_ring0.clone(), v_ring0.clone()
        out_hip_mat = inkling2_attn_swa_ring(
            q, k_new, v_new, k_hm, v_hm, None, sinks, slots, seqlens,
            scale=scale, window_left=window_left, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
        )
        _check_close(f"hip_swa_{label}[mat_vs_triton]", out_hip_mat, out_tri, max_abs_tol=0.005, cos_tol=0.99998)
        _check_close(f"hip_swa_{label}[k_ring_exact]", k_hm, k_rt, max_abs_tol=1e-5, cos_tol=0.9999999)

        # HIP WMMA fused on-the-fly rel
        os.environ["EXL3_INKLING2_HIP_FUSED_REL"] = "1"
        k_hf, v_hf = k_ring0.clone(), v_ring0.clone()
        out_hip_fus = inkling2_attn_swa_ring(
            q, k_new, v_new, k_hf, v_hf, None, sinks, slots, seqlens,
            scale=scale, window_left=window_left, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
        )
        _check_close(f"hip_swa_{label}[frel_vs_triton]", out_hip_fus, out_tri, max_abs_tol=0.006, cos_tol=0.99998)

        if bsz == 1 and total_k <= 4096:
            ref = _ref_attn(q, k_full, v_full, r, rel_proj_h, sinks.float(), scale=scale, window_left=window_left, q_offset=occupied)
            _check_close(f"hip_swa_{label}[mat_vs_fp32ref]", out_hip_mat, ref, max_abs_tol=0.005, cos_tol=0.99998)

    os.environ["EXL3_INKLING2_HIP_FUSED_REL"] = "auto"

    # 8b. Paged Global WMMA across FP16 (0), Q4 (1), Aster5 cubic (2), Aster5 custom cb (3), Turbo4 (4), Turbo4+QJL (5)
    n_q, n_kv, page_size = 24, 8, 256
    mock_attn = SimpleNamespace(num_kv_heads=n_kv, head_dim=head_dim)

    # Mode 0: FP16 paged global (incl. T=2048 & split=2)
    for q_len, occupied, sp_ovr in [(64, 1024, "1"), (256, 2048, "2"), (1024, 4096, "1"), (2048, 4096, "1")]:
        total_k = occupied + q_len
        num_pages = (total_k + page_size - 1) // page_size
        k_full = (torch.randn((1, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        v_full = (torch.randn((1, total_k, n_kv, head_dim), device=dev) * 0.5).half()
        q = (torch.randn((1, q_len, n_q, head_dim), device=dev) * 0.5).half()
        r = (torch.randn((1, q_len, n_q, d_rel), device=dev) * 0.5).half()
        sinks = (torch.randn((1, q_len, n_q), device=dev, dtype=torch.float32) * 0.5).half()
        perm = torch.randperm(num_pages, dtype=torch.int32, device=dev)
        bt = perm.unsqueeze(0)
        sl = torch.tensor([occupied], dtype=torch.int32, device=dev)

        l_tri = _MockFP16CacheLayer(num_pages, page_size, n_kv, head_dim, dev)
        l_hip = _MockFP16CacheLayer(num_pages, page_size, n_kv, head_dim, dev)
        for p_idx in range((occupied + page_size - 1) // page_size):
            lo, hi = p_idx * page_size, min(occupied, (p_idx + 1) * page_size)
            phys = int(perm[p_idx].item())
            l_tri.k_cache[phys, : hi - lo] = k_full[0, lo:hi]
            l_tri.v_cache[phys, : hi - lo] = v_full[0, lo:hi]
        l_hip.k_cache.copy_(l_tri.k_cache)
        l_hip.v_cache.copy_(l_tri.v_cache)

        os.environ["EXL3_INKLING2_HIP_ATTN"] = "0"
        out_tri = inkling2_attn_paged_global(
            q, k_full[:, occupied:], v_full[:, occupied:], l_tri, bt, sl, None, sinks,
            scale=scale, rel_q=r, rel_proj=rel_proj_h,
        )
        os.environ["EXL3_INKLING2_HIP_ATTN"] = "1"
        os.environ["EXL3_INKLING2_HIP_SPLITS"] = sp_ovr
        out_hip = inkling2_attn_paged_global(
            q, k_full[:, occupied:], v_full[:, occupied:], l_hip, bt, sl, None, sinks,
            scale=scale, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
        )
        os.environ.pop("EXL3_INKLING2_HIP_SPLITS", None)
        _check_close(f"hip_global_fp16_q{q_len}_occ{occupied}_sp{sp_ovr}", out_hip, out_tri, max_abs_tol=0.005, cos_tol=0.99998)

    # Modes 1..5: Quantized caches
    quant_specs = [
        ("q4", lambda max_tok: CacheLayer_quant(None, mock_attn, 0, max_tok, k_bits=4, v_bits=4, compand_a=0.0), [(256, 2048, "2"), (1024, 4096, "1")]),
        ("aster5_cubic", lambda max_tok: CacheLayer_aster(None, mock_attn, 0, max_tok, k_bits=5, v_bits=5, compand_a=0.0), [(64, 2048, "2"), (1024, 8192, "1"), (2048, 8192, "1")]),
        (
            "aster5_cb",
            lambda max_tok: CacheLayer_aster(
                None, mock_attn, 0, max_tok, k_bits=5, v_bits=5, compand_a=0.0,
                centroids=[((i * 2.0 / 31.0) - 1.0) * (0.7 + 0.3 * (((i * 2.0 / 31.0) - 1.0) ** 2)) for i in range(32)],
            ),
            [(256, 2048, "1")],
        ),
    ]
    if CacheLayer_turbo4 is not None:
        quant_specs.append(("turbo4", lambda max_tok: CacheLayer_turbo4(None, mock_attn, 0, max_tok, qjl=False), [(256, 2048, "2"), (1024, 4096, "1")]))
        quant_specs.append(("turbo4_qjl", lambda max_tok: CacheLayer_turbo4(None, mock_attn, 0, max_tok, qjl=True), [(256, 2048, "1"), (256, 2048, "2"), (1024, 4096, "1")]))
    else:
        print("  [SKIP] CacheLayer_turbo4 not importable; skipping kv_mode=4/5 parity")

    for fmt_name, mk_layer, cfg_list in quant_specs:
        for q_len, occupied, sp_ovr in cfg_list:
            total_k = occupied + q_len
            num_pages = (total_k + page_size - 1) // page_size
            cl = mk_layer(num_pages * page_size)
            cl.alloc(dev)
            perm = torch.randperm(num_pages, dtype=torch.int32, device=dev)
            bt = perm.unsqueeze(0)
            pos = 0
            while pos < occupied:
                step = min(4096, occupied - pos)
                kp = (torch.randn((1, step, n_kv, head_dim), device=dev) * 0.5).half()
                vp = (torch.randn((1, step, n_kv, head_dim), device=dev) * 0.5).half()
                cl.update_kv_direct(torch.tensor([pos], dtype=torch.int32, device=dev), bt, kp, vp, step)
                pos += step

            q = (torch.randn((1, q_len, n_q, head_dim), device=dev) * 0.5).half()
            k_new = (torch.randn((1, q_len, n_kv, head_dim), device=dev) * 0.5).half()
            v_new = (torch.randn((1, q_len, n_kv, head_dim), device=dev) * 0.5).half()
            r = (torch.randn((1, q_len, n_q, d_rel), device=dev) * 0.5).half()
            sinks = (torch.randn((1, q_len, n_q), device=dev, dtype=torch.float32) * 0.5).half()
            sl = torch.tensor([occupied], dtype=torch.int32, device=dev)

            os.environ["EXL3_INKLING2_HIP_ATTN"] = "1"
            os.environ["EXL3_INKLING2_HIP_SPLITS"] = sp_ovr
            out_hip = inkling2_attn_paged_global(
                q, k_new, v_new, cl, bt, sl, None, sinks,
                scale=scale, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
            )
            os.environ.pop("EXL3_INKLING2_HIP_SPLITS", None)

            if fmt_name == "turbo4_qjl":
                # Dequantize full logical K/V (with QJL key correction) to FP16 and compare against FP16 HIP ref
                k_deq, v_deq = cl.get_kv(torch.tensor([total_k], dtype=torch.int32, device=dev), bt, -1)
                l_ref = _MockFP16CacheLayer(num_pages, page_size, n_kv, head_dim, dev)
                l_ref.k_cache.copy_(k_deq)
                l_ref.v_cache.copy_(v_deq)
                k_empty = torch.empty((1, 0, n_kv, head_dim), dtype=torch.half, device=dev)
                out_ref = inkling2_attn_paged_global(
                    q, k_empty, k_empty, l_ref, bt, torch.tensor([total_k], dtype=torch.int32, device=dev),
                    None, sinks, scale=scale, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
                )
                _check_close(f"hip_global_{fmt_name}_q{q_len}_occ{occupied}_sp{sp_ovr}", out_hip, out_ref, max_abs_tol=0.008, cos_tol=0.99995)
            else:
                os.environ["EXL3_INKLING2_HIP_ATTN"] = "0"
                out_tri = inkling2_attn_paged_global(
                    q, k_new, v_new, cl, bt, sl, None, sinks,
                    scale=scale, rel_q=r, rel_proj=rel_proj_h,
                )
                _check_close(f"hip_global_{fmt_name}_q{q_len}_occ{occupied}_sp{sp_ovr}", out_hip, out_tri, max_abs_tol=0.006, cos_tol=0.99997)
            cl.free()

    os.environ["EXL3_INKLING2_HIP_ATTN"] = "0"


@torch.no_grad()
def test_track_b3a_sparse_prefill_parity(ext, dev: torch.device):
    print("[9/9] Testing Track B.3a page-summary bounding boxes + synthetic needle-in-a-haystack sparse global prefill...")
    torch.manual_seed(707)
    n_q, n_kv, head_dim, d_rel, rel_ext = 24, 8, 128, 16, 1024
    page_size = 256
    scale = head_dim ** -0.5

    # 9a. Conservative outer-bound verification across partial-page & multi-page appends
    num_pages = 16
    bt = torch.randperm(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    k_all = (torch.randn((1, num_pages * page_size, n_kv, head_dim), device=dev) * 1.5).half()
    k_min = torch.zeros((num_pages, n_kv, head_dim), dtype=torch.int8, device=dev)
    k_max = torch.zeros((num_pages, n_kv, head_dim), dtype=torch.int8, device=dev)
    k_sc = torch.ones((num_pages, n_kv), dtype=torch.half, device=dev)

    # Append in deliberately non-page-aligned chunks: 100, 300, 1024, remainder
    pos = 0
    for step in (100, 300, 1024, num_pages * page_size - 1424):
        sl = torch.tensor([pos], dtype=torch.int32, device=dev)
        ext.inkling2_update_page_k_summary(k_all[:, pos : pos + step].contiguous(), bt, sl, k_min, k_max, k_sc, page_size)
        pos += step

    for log_p in range(num_pages):
        phys_p = int(bt[0, log_p].item())
        actual = k_all[0, log_p * page_size : (log_p + 1) * page_size].float()
        act_min = actual.amin(dim=0)
        act_max = actual.amax(dim=0)
        sc = k_sc[phys_p].float().unsqueeze(-1)
        box_min = k_min[phys_p].float() * sc
        box_max = k_max[phys_p].float() * sc
        assert (box_min <= act_min + 1e-3).all(), f"Page {log_p}: box_min violated outer bound!"
        assert (box_max >= act_max - 1e-3).all(), f"Page {log_p}: box_max violated outer bound!"
    print("  [PASS] page_k_summary conservative outer bound across unaligned partial-page appends")

    # 9b. Needle-in-a-haystack retrieval at occ=32768 (128 pages), needle planted in middle page 57
    occ = 32768
    q_len = 256
    total_k = occ + q_len
    n_pages = (total_k + page_size - 1) // page_size
    needle_page = 57
    needle_slot = 113
    bt = torch.randperm(n_pages, dtype=torch.int32, device=dev).unsqueeze(0)

    k_cache = (torch.randn((n_pages, page_size, n_kv, head_dim), device=dev) * 0.15).half()
    v_cache = (torch.randn((n_pages, page_size, n_kv, head_dim), device=dev) * 0.15).half()
    # Plant a sharp needle key/query (norm=13 -> <q,k>/sqrt(128)=14.94 -> >99% softmax mass over 32K background)
    needle_dir = F.normalize(torch.randn((n_kv, head_dim), device=dev), dim=-1) * 13.0
    needle_val = torch.randn((n_kv, head_dim), device=dev) * 2.0
    phys_needle = int(bt[0, needle_page].item())
    k_cache[phys_needle, needle_slot] = needle_dir.half()
    v_cache[phys_needle, needle_slot] = needle_val.half()

    k_min = torch.zeros((n_pages, n_kv, head_dim), dtype=torch.int8, device=dev)
    k_max = torch.zeros((n_pages, n_kv, head_dim), dtype=torch.int8, device=dev)
    k_sc = torch.ones((n_pages, n_kv), dtype=torch.half, device=dev)
    for p_idx in range(n_pages):
        phys = int(bt[0, p_idx].item())
        sl = torch.tensor([p_idx * page_size], dtype=torch.int32, device=dev)
        ext.inkling2_update_page_k_summary(k_cache[phys : phys + 1].contiguous(), bt, sl, k_min, k_max, k_sc, page_size)

    q = (torch.randn((1, q_len, n_q, head_dim), device=dev) * 0.15).half()
    # Plant needle query at token 5 across all sibling Q heads
    for kv_h in range(n_kv):
        for g in range(3):
            q[0, 5, kv_h * 3 + g] = needle_dir[kv_h].half()
    r = (torch.randn((1, q_len, n_q, d_rel), device=dev) * 0.1).half()
    rel_proj_t = (torch.randn((rel_ext, d_rel), device=dev) * 0.1).half().contiguous()
    sinks = torch.full((1, q_len, n_q), -2.0, dtype=torch.half, device=dev)
    sl_occ = torch.tensor([occ], dtype=torch.int32, device=dev)

    page_indices = ext.inkling2_select_sparse_pages(
        q, k_min, k_max, k_sc, bt, sl_occ, q_len, page_size, 64, 4, 8, 16,
    )
    # Verify needle page 57 is selected for block 0 across ALL 8 KV heads and strictly ascending!
    for kv_h in range(n_kv):
        sel = page_indices[0, kv_h, 0].tolist()
        assert needle_page in sel, f"Needle page {needle_page} missed for kv_head={kv_h}: {sel}"
        valid_sel = [x for x in sel if x >= 0]
        assert valid_sel == sorted(valid_sel), f"page_indices not sorted ascending: {valid_sel}"
    print(f"  [PASS] needle-in-a-haystack page {needle_page}/128 selected across 8/8 KV heads (ascending)")

    out_dense = ext.inkling2_paged_global_prefill_wmma(
        q, k_cache, v_cache, bt, sl_occ, q_len,
        None, r, rel_proj_t, sinks,
        None, None, None, None, None, None,
        0, page_size, scale, rel_ext, 0.0, 0.0, 0, 0, q_len,
    )
    out_sparse = ext.inkling2_paged_global_prefill_wmma(
        q, k_cache, v_cache, bt, sl_occ, q_len,
        None, r, rel_proj_t, sinks,
        None, None, None, None, None, page_indices,
        0, page_size, scale, rel_ext, 0.0, 0.0, 0, 0, q_len,
    )
    _check_close("sparse_vs_dense_needle_query_tok5", out_sparse[:, 5], out_dense[:, 5], max_abs_tol=0.08, cos_tol=0.999)


@torch.no_grad()
def run_benchmarks(ext, dev: torch.device, *, bench_long: bool = True, bench_proj: bool = False):
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_swa_ring, inkling2_attn_paged_global
    from exllamav3.cache.aster import CacheLayer_aster

    print("\n================ MICROBENCHMARKS (gfx1101) ================")

    # 1. Message Gate Prefill (N=1024, H=2304, R=64, BF16, strided m, norm_w)
    H, R, N = 2304, 64, 1024
    h = torch.randn((1, N, H), dtype=torch.float32, device=dev)
    msgs = torch.randn((1, N, 4, H), dtype=torch.float32, device=dev)
    m = msgs.unbind(dim=-2)[0]
    down_w = torch.randn((R, 2 * H), dtype=torch.bfloat16, device=dev).contiguous()
    fw_sep = torch.randn((H, R), dtype=torch.bfloat16, device=dev).contiguous()
    gw_sep = torch.randn((H, R), dtype=torch.bfloat16, device=dev).contiguous()
    fg_w = torch.cat((fw_sep, gw_sep), dim=0).contiguous()
    fw_stk, gw_stk = fg_w[:H], fg_w[H:]
    norm_w = torch.ones((H,), dtype=torch.half, device=dev)

    os.environ["EXL3_INKLING2_MSG_GATE_FAST"] = "0"
    us_mg_base = _bench_us(lambda: ext.inkling2_message_gate_mix(h, m, down_w, fw_sep, gw_sep, 1e-6, norm_w))
    os.environ["EXL3_INKLING2_MSG_GATE_FAST"] = "1"
    us_mg_sep = _bench_us(lambda: ext.inkling2_message_gate_mix(h, m, down_w, fw_sep, gw_sep, 1e-6, norm_w))
    us_mg_stk = _bench_us(lambda: ext.inkling2_message_gate_mix(h, m, down_w, fw_stk, gw_stk, 1e-6, norm_w))
    print(f"\n[Bench 1] Message Gate Mix Prefill (N=1024, H=2304, R=64, x96 calls/chunk):")
    print(f"  baseline (FAST=0)     : {us_mg_base:7.1f} us/call  ({us_mg_base * 96 / 1000:6.2f} ms / 96 calls)")
    print(f"  fast separate (FAST=1): {us_mg_sep:7.1f} us/call  ({us_mg_sep * 96 / 1000:6.2f} ms / 96 calls)  {us_mg_base/us_mg_sep:.2f}x")
    print(f"  fast stacked  (FAST=1): {us_mg_stk:7.1f} us/call  ({us_mg_stk * 96 / 1000:6.2f} ms / 96 calls)  {us_mg_base/us_mg_stk:.2f}x")

    # 2. SWA Ring Prefill (q=1024, occ=1024) and Decode (q=1, q=6, occ=1024)
    n_q, n_kv, head_dim, d_rel, rel_ext = 24, 8, 128, 16, 1024
    ring_size = 2048
    scale = head_dim ** -0.5
    rel_proj_h = (torch.randn((d_rel, rel_ext), device=dev) * 0.25).half().contiguous()
    k_ring = torch.randn((1, ring_size, n_kv, head_dim), dtype=torch.half, device=dev)
    v_ring = torch.randn((1, ring_size, n_kv, head_dim), dtype=torch.half, device=dev)
    slots = torch.tensor([0], dtype=torch.long, device=dev)
    seqlens = torch.tensor([1024], dtype=torch.int32, device=dev)

    print(f"\n[Bench 2] SWA Ring Attention (x40 visits/forward, occ=1024):")
    for q_len in (1024, 6, 1):
        q = torch.randn((1, q_len, n_q, head_dim), dtype=torch.half, device=dev)
        k = torch.randn((1, q_len, n_kv, head_dim), dtype=torch.half, device=dev)
        v = torch.randn((1, q_len, n_kv, head_dim), dtype=torch.half, device=dev)
        r = torch.randn((1, q_len, n_q, d_rel), dtype=torch.half, device=dev)
        sinks = torch.randn((1, q_len, n_q), dtype=torch.float32, device=dev)

        os.environ.pop("EXL3_INKLING2_SWA_TILE", None)
        def _run_mat():
            rl = torch.matmul(r, rel_proj_h)
            return inkling2_attn_swa_ring(q, k, v, k_ring, v_ring, rl, sinks, slots, seqlens, scale=scale, window_left=1023)
        us_base = _bench_us(_run_mat, warmup=5, iters=20 if q_len == 1024 else 40)

        if q_len == 1024:
            print(f"  q={q_len:4d} baseline (matmul+32x32x4): {us_base:7.1f} us/visit ({us_base * 40 / 1000:6.2f} ms / 40)")
            for tile in ("32x32x4", "64x64x4", "64x64x8"):
                os.environ["EXL3_INKLING2_SWA_TILE"] = tile
                us_t = _bench_us(
                    lambda: inkling2_attn_swa_ring(
                        q, k, v, k_ring, v_ring, None, sinks, slots, seqlens,
                        scale=scale, window_left=1023, rel_q=r, rel_proj=rel_proj_h,
                    ),
                    warmup=5, iters=20,
                )
                print(f"  q={q_len:4d} fused ({tile:7s})       : {us_t:7.1f} us/visit ({us_t * 40 / 1000:6.2f} ms / 40)  {us_base/us_t:.2f}x")
            os.environ.pop("EXL3_INKLING2_SWA_TILE", None)
        else:
            us_fus = _bench_us(
                lambda: inkling2_attn_swa_ring(
                    q, k, v, k_ring, v_ring, None, sinks, slots, seqlens,
                    scale=scale, window_left=1023, rel_q=r, rel_proj=rel_proj_h,
                ),
                warmup=5, iters=40,
            )
            print(f"  q={q_len:4d} baseline (matmul+split) : {us_base:7.1f} us/visit ({us_base * 40 / 1000:6.2f} ms / 40)")
            print(f"  q={q_len:4d} fused    (on-the-fly)   : {us_fus:7.1f} us/visit ({us_fus * 40 / 1000:6.2f} ms / 40)  {us_base/us_fus:.2f}x")

    # 3. Global Paged Aster5 Staged Prefill sweep
    if bench_long:
        print(f"\n[Bench 3] Global Paged Aster5 Prefill (q=1024, x8 visits/chunk):")
        page_size = 256
        occ_list = [16384, 122880, 253952]
        max_total = max(occ_list) + 1024
        max_pages = (max_total + page_size - 1) // page_size
        mock_attn = SimpleNamespace(num_kv_heads=n_kv, head_dim=head_dim)
        cl = CacheLayer_aster(
            config=None, attention=mock_attn, cache_id=0,
            max_num_tokens=max_pages * page_size, k_bits=5, v_bits=5, compand_a=0.0,
        )
        cl.alloc(dev)
        q = torch.randn((1, 1024, n_q, head_dim), dtype=torch.half, device=dev)
        k_new = torch.randn((1, 1024, n_kv, head_dim), dtype=torch.half, device=dev)
        v_new = torch.randn((1, 1024, n_kv, head_dim), dtype=torch.half, device=dev)
        r = torch.randn((1, 1024, n_q, d_rel), dtype=torch.half, device=dev)
        sinks = torch.randn((1, 1024, n_q), dtype=torch.float32, device=dev)

        for occ in occ_list:
            npages = (occ + 1024 + page_size - 1) // page_size
            bt = torch.arange(npages, dtype=torch.int32, device=dev).unsqueeze(0)
            sl = torch.tensor([occ], dtype=torch.int32, device=dev)
            iters = 10 if occ <= 16384 else 5

            def _run_cfg(
                label: str,
                fused: bool,
                splits: str | None,
                chunk: str | None,
                tile: str | None,
                stages: str | None = None,
            ):
                for k_env, v_env in (
                    ("EXL3_QC_STAGE_SPLITS", splits),
                    ("EXL3_QC_STAGE_CHUNK", chunk),
                    ("EXL3_QC_STAGE_TILE", tile),
                    ("EXL3_QC_STAGE_STAGES", stages),
                ):
                    if v_env is None:
                        os.environ.pop(k_env, None)
                    else:
                        os.environ[k_env] = v_env
                torch.cuda.reset_peak_memory_stats(dev)
                base_mem = torch.cuda.memory_allocated(dev)
                sinks_use = sinks.half() if not fused else sinks
                if fused:
                    fn = lambda: inkling2_attn_paged_global(
                        q, k_new, v_new, cl, bt, sl, None, sinks_use, scale=scale, rel_q=r, rel_proj=rel_proj_h,
                    )
                else:
                    def fn():
                        rl = torch.matmul(r, rel_proj_h)
                        return inkling2_attn_paged_global(q, k_new, v_new, cl, bt, sl, rl, sinks_use, scale=scale)
                us = _bench_us(fn, warmup=2, iters=iters)
                peak_mb = (torch.cuda.max_memory_allocated(dev) - base_mem) / (1024 * 1024)
                print(f"  occ={occ:6d} {label:32s}: {us/1000:6.2f} ms/visit ({us*8/1000:6.2f} ms / 8)  scratch={peak_mb:5.1f} MiB")
                return us

            _run_cfg("base(mat,sp=2,ch=8K,st=1)", False, "2", "8192", "128x64x8", "1")
            _run_cfg("mat(sp=1,ch=8K,st=1)", False, "1", "8192", "128x64x8", "1")
            _run_cfg("mat(sp=2,ch=16K,st=1)", False, "2", "16384", "128x64x8", "1")
            _run_cfg("mat(sp=1,ch=16K,st=1)", False, "1", "16384", "128x64x8", "1")
            _run_cfg("mat(sp=2,ch=8K,st=2)", False, "2", "8192", "128x64x8", "2")
            for k_env in ("EXL3_QC_STAGE_SPLITS", "EXL3_QC_STAGE_CHUNK", "EXL3_QC_STAGE_TILE", "EXL3_QC_STAGE_STAGES"):
                os.environ.pop(k_env, None)
        cl.free()

    # 4. Optional M=1024 EXL3 attention projection benchmark (K=8 mul1 packed_prefill vs reconstruct_hgemm)
    if bench_proj:
        from exllamav3.modules.quant.exl3 import LinearEXL3
        print(f"\n[Bench 4] M=1024 K=8 mul1 EXL3 Attention Projections (EXL3_HGEMM_IMPL={os.environ.get('EXL3_HGEMM_IMPL')}):")
        os.environ["EXL3_PACKED_PREFILL"] = "1"
        shapes = [
            ("wq_du / gate (2304->3072, f16)", 2304, 3072, torch.half),
            ("wk_dv / wv_dv (2304->1024, f16)", 2304, 1024, torch.half),
            ("wr_du         (2304->384,  f16)", 2304, 384, torch.half),
            ("wo_ud         (3072->2304, f32)", 3072, 2304, torch.float32),
        ]
        for label, k_in, n_out, out_dt in shapes:
            x = torch.randn((1, 1024, k_in), dtype=torch.half, device=dev)
            trellis = torch.randint(-32768, 32767, (k_in // 16, n_out // 16, 16 * 8), dtype=torch.int16, device=dev)
            suh = torch.ones((k_in,), dtype=torch.half, device=dev)
            svh = torch.ones((n_out,), dtype=torch.half, device=dev)
            mul1 = torch.ones((1,), dtype=torch.uint32, device=dev)
            lin = LinearEXL3(
                None, k_in, n_out, suh=suh, svh=svh, trellis=trellis, mul1=mul1, out_dtype=out_dt, key=label,
            )
            us_rec = _bench_us(lambda: lin.reconstruct_hgemm(x, out_dt), warmup=5, iters=20)
            us_pp = _bench_us(lambda: lin.bc.run_alloc(x, n_out, out_dt == torch.float32), warmup=5, iters=20)
            y_rec = lin.reconstruct_hgemm(x, out_dt)
            y_pp = lin.bc.run_alloc(x, n_out, out_dt == torch.float32)
            diff = (y_rec.float() - y_pp.float()).abs().max().item()
            print(f"  {label}: recon={us_rec:7.1f} us  packed_prefill={us_pp:7.1f} us  ratio={us_rec/us_pp:.2f}x  max_diff={diff:.4f}")

        # Also benchmark attn_sink_proj (1024x2304 @ 2304x24): ext.hgemm(f32) vs torch.matmul(f16)->float
        print("\n[Bench 5] attn_sink_proj Prefill (M=1024, 2304->24, x48 calls/chunk):")
        xq = torch.randn((1024, 2304), dtype=torch.half, device=dev)
        ws = torch.randn((2304, 24), dtype=torch.half, device=dev)
        y_f32 = torch.empty((1024, 24), dtype=torch.float32, device=dev)
        us_hgemm_f32 = _bench_us(lambda: ext.hgemm(xq, ws, y_f32), warmup=5, iters=30)
        us_mm_f16 = _bench_us(lambda: torch.matmul(xq, ws).float(), warmup=5, iters=30)
        us_mm_f16_raw = _bench_us(lambda: torch.matmul(xq, ws), warmup=5, iters=30)
        print(f"  ext.hgemm (f32)       : {us_hgemm_f32:7.1f} us/call ({us_hgemm_f32 * 48 / 1000:5.2f} ms / 48)")
        print(f"  torch.matmul(f16)->f32: {us_mm_f16:7.1f} us/call ({us_mm_f16 * 48 / 1000:5.2f} ms / 48)  {us_hgemm_f32/us_mm_f16:.2f}x")
        print(f"  torch.matmul(f16) raw : {us_mm_f16_raw:7.1f} us/call ({us_mm_f16_raw * 48 / 1000:5.2f} ms / 48)  {us_hgemm_f32/us_mm_f16_raw:.2f}x")

    # 6. Step 3b Macro-Fusions microbenchmark (Decode T=1, Verify T=6, Prefill T=1024)
    print("\n[Bench 6] Step 3b Macro-Fusions (Inkling-2-Mini forward totals: 40x local_kv, 48x qr, 88x sconv+res, 24x qkv_mg):")
    inv_scale = 1.0 / math.sqrt(5.0)
    for seqlen in (1, 6, 1024):
        iters = 60 if seqlen <= 6 else 20
        # 6a. local_kv_sconv_norm (40 visits)
        kb = torch.randn((1, seqlen, 1024), dtype=torch.half, device=dev)
        vb = torch.randn((1, seqlen, 1024), dtype=torch.half, device=dev)
        kw = torch.randn((1024, 4), dtype=torch.float32, device=dev)
        vw = torch.randn((1024, 4), dtype=torch.float32, device=dev)
        ck = torch.zeros((1, 1024, 19), dtype=torch.float32, device=dev)
        cv = torch.zeros((1, 1024, 19), dtype=torch.float32, device=dev)
        sl = torch.tensor([0], dtype=torch.long, device=dev)

        def _kv_base():
            ks = ext.inkling2_static_sconv(kb, kw, ck, sl, seqlen > 1, inv_scale, False)
            vs = ext.inkling2_static_sconv(vb, vw, cv, sl, seqlen > 1, inv_scale, False)
            ko = ext.inkling2_l2_clip(ks.view(1, seqlen, 8, 128), 1.0, None, None)
            vv = vs.view(1, seqlen, 8, 128)
            vo = torch.empty_like(vv, dtype=torch.half)
            ext.rms_norm(vv, None, vo, 1e-6, 0.0, 1.0, False, False)
            return ko, vo

        us_kv_b = _bench_us(_kv_base, warmup=5, iters=iters)
        us_kv_f = _bench_us(
            lambda: ext.inkling2_local_kv_sconv_norm(kb, vb, kw, vw, ck, cv, sl, seqlen > 1, inv_scale, 8, 128, 1.0, 1e-6),
            warmup=5, iters=iters,
        )

        # 6b. qr_l2_clip (48 visits)
        qb = torch.randn((1, seqlen, 24, 128), dtype=torch.half, device=dev)
        rb = torch.randn((1, seqlen, 24, 16), dtype=torch.half, device=dev)
        qs = torch.ones((24, 128), dtype=torch.bfloat16, device=dev)
        rs = torch.ones((24, 16), dtype=torch.bfloat16, device=dev)
        us_qr_b = _bench_us(
            lambda: (ext.inkling2_l2_clip(qb, 1.0, qs, None), ext.inkling2_l2_clip(rb, 1.0, rs, None)),
            warmup=5, iters=iters,
        )
        us_qr_f = _bench_us(
            lambda: ext.inkling2_qr_l2_clip(qb, rb, 1.0, 1.0, qs, rs, None),
            warmup=5, iters=iters,
        )

        # 6c. static_sconv + residual_add (88 visits: 40 attn + 48 mlp)
        xb = torch.randn((1, seqlen, 2304), dtype=torch.float32, device=dev)
        resb = torch.randn((1, seqlen, 2304), dtype=torch.float32, device=dev)
        sw = torch.randn((2304, 4), dtype=torch.float32, device=dev)
        cb = torch.zeros((1, 2304, 19), dtype=torch.float32, device=dev)
        def _sc_base():
            y = ext.inkling2_static_sconv(xb, sw, cb, sl, seqlen > 1, inv_scale, False)
            out = torch.empty_like(y, dtype=torch.half)
            ext.add(resb, y, out)
            return out
        us_sc_b = _bench_us(_sc_base, warmup=5, iters=iters)
        us_sc_f = _bench_us(
            lambda: ext.inkling2_static_sconv(xb, sw, cb, sl, seqlen > 1, inv_scale, True, resb),
            warmup=5, iters=iters,
        )

        # 6d. message_gate_mix_qkv (24 looped visits)
        hb = torch.randn((1, seqlen, 2304), dtype=torch.float32, device=dev)
        ms = torch.randn((1, seqlen, 4, 2304), dtype=torch.float32, device=dev)
        mq, mk, mv, _ = ms.unbind(dim=-2)
        dws = [torch.randn((64, 4608), dtype=torch.bfloat16, device=dev).contiguous() for _ in range(3)]
        fgs = [torch.randn((4608, 64), dtype=torch.bfloat16, device=dev).contiguous() for _ in range(3)]
        nwb = torch.ones((2304,), dtype=torch.half, device=dev)
        def _mg_base():
            return (
                ext.inkling2_message_gate_mix(hb, mq, dws[0], fgs[0][:2304], fgs[0][2304:], 1e-6, nwb),
                ext.inkling2_message_gate_mix(hb, mk, dws[1], fgs[1][:2304], fgs[1][2304:], 1e-6, nwb),
                ext.inkling2_message_gate_mix(hb, mv, dws[2], fgs[2][:2304], fgs[2][2304:], 1e-6, nwb),
            )
        us_mg_b = _bench_us(_mg_base, warmup=5, iters=iters)
        us_mg_f = _bench_us(
            lambda: ext.inkling2_message_gate_mix_qkv(
                hb, hb, hb, mq, mk, mv,
                dws[0], fgs[0][:2304], fgs[0][2304:],
                dws[1], fgs[1][:2304], fgs[1][2304:],
                dws[2], fgs[2][:2304], fgs[2][2304:],
                1e-6, nwb,
            ),
            warmup=5, iters=iters,
        )

        tot_b = (us_kv_b * 40 + us_qr_b * 48 + us_sc_b * 88 + us_mg_b * 24) / 1000.0
        tot_f = (us_kv_f * 40 + us_qr_f * 48 + us_sc_f * 88 + us_mg_f * 24) / 1000.0
        print(f"  T={seqlen:4d}:")
        print(f"    local_kv_sconv_norm (x40): {us_kv_b:6.1f} -> {us_kv_f:6.1f} us  ({us_kv_b*40/1000:5.2f} -> {us_kv_f*40/1000:5.2f} ms, {us_kv_b/us_kv_f:.2f}x)")
        print(f"    qr_l2_clip          (x48): {us_qr_b:6.1f} -> {us_qr_f:6.1f} us  ({us_qr_b*48/1000:5.2f} -> {us_qr_f*48/1000:5.2f} ms, {us_qr_b/us_qr_f:.2f}x)")
        print(f"    sconv+residual_add  (x88): {us_sc_b:6.1f} -> {us_sc_f:6.1f} us  ({us_sc_b*88/1000:5.2f} -> {us_sc_f*88/1000:5.2f} ms, {us_sc_b/us_sc_f:.2f}x)")
        print(f"    msg_gate_mix_qkv    (x24): {us_mg_b:6.1f} -> {us_mg_f:6.1f} us  ({us_mg_b*24/1000:5.2f} -> {us_mg_f*24/1000:5.2f} ms, {us_mg_b/us_mg_f:.2f}x)")
        print(f"    SUBTOTAL (step 3b ops)   : {tot_b:5.2f} -> {tot_f:5.2f} ms/fwd  ({tot_b/tot_f:.2f}x, -{tot_b - tot_f:.2f} ms)")

    # 7. Track B.2b/B.2c SWA Ring HIP WMMA vs Triton (q=1024 & q=2048, x40 visits)
    print("\n[Bench 7] Track B.2b/B.2c SWA Ring Prefill HIP WMMA vs Triton (x40 visits/chunk, occ=1024):")
    rel_proj_t = rel_proj_h.t().contiguous()
    for q_len in (1024, 2048):
        q = torch.randn((1, q_len, n_q, head_dim), dtype=torch.half, device=dev)
        k = torch.randn((1, q_len, n_kv, head_dim), dtype=torch.half, device=dev)
        v = torch.randn((1, q_len, n_kv, head_dim), dtype=torch.half, device=dev)
        r = torch.randn((1, q_len, n_q, d_rel), dtype=torch.half, device=dev)
        sinks_h = torch.randn((1, q_len, n_q), dtype=torch.half, device=dev)

        os.environ["EXL3_INKLING2_HIP_ATTN"] = "0"
        os.environ.pop("EXL3_INKLING2_SWA_TILE", None)
        def _run_tri_swa():
            rl = torch.matmul(r, rel_proj_h) if q_len <= 1024 else None
            return inkling2_attn_swa_ring(
                q, k, v, k_ring, v_ring, rl, sinks_h, slots, seqlens,
                scale=scale, window_left=1023,
                rel_q=r if rl is None else None, rel_proj=rel_proj_h if rl is None else None,
            )
        us_tri = _bench_us(_run_tri_swa, warmup=3, iters=15)

        os.environ["EXL3_INKLING2_HIP_ATTN"] = "1"
        os.environ["EXL3_INKLING2_HIP_FUSED_REL"] = "0"
        torch.cuda.reset_peak_memory_stats(dev)
        base_m = torch.cuda.memory_allocated(dev)
        def _run_hip_swa_mat():
            rl = torch.matmul(r, rel_proj_h) if q_len <= 1024 else None
            return inkling2_attn_swa_ring(
                q, k, v, k_ring, v_ring, rl, sinks_h, slots, seqlens,
                scale=scale, window_left=1023,
                rel_q=r if rl is None else None, rel_proj=rel_proj_h if rl is None else None, rel_proj_t=rel_proj_t,
            )
        us_hm = _bench_us(_run_hip_swa_mat, warmup=3, iters=15)
        mb_hm = (torch.cuda.max_memory_allocated(dev) - base_m) / (1024 * 1024)

        os.environ["EXL3_INKLING2_HIP_FUSED_REL"] = "1"
        torch.cuda.reset_peak_memory_stats(dev)
        base_m = torch.cuda.memory_allocated(dev)
        us_hf = _bench_us(
            lambda: inkling2_attn_swa_ring(
                q, k, v, k_ring, v_ring, None, sinks_h, slots, seqlens,
                scale=scale, window_left=1023, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
            ),
            warmup=3, iters=15,
        )
        mb_hf = (torch.cuda.max_memory_allocated(dev) - base_m) / (1024 * 1024)
        print(f"  q={q_len:4d} Triton baseline : {us_tri:7.1f} us/visit ({us_tri * 40 / 1000:6.2f} ms / 40)")
        print(f"  q={q_len:4d} HIP WMMA (mat)  : {us_hm:7.1f} us/visit ({us_hm * 40 / 1000:6.2f} ms / 40)  {us_tri/us_hm:.2f}x  scratch={mb_hm:5.1f} MiB")
        print(f"  q={q_len:4d} HIP WMMA (frel) : {us_hf:7.1f} us/visit ({us_hf * 40 / 1000:6.2f} ms / 40)  {us_tri/us_hf:.2f}x  scratch={mb_hf:5.1f} MiB")
    os.environ["EXL3_INKLING2_HIP_FUSED_REL"] = "auto"

    # 8. Track B.2b/B.3a Global Paged HIP WMMA Direct-Dequant vs Triton Staged (q=1024 & 2048)
    if bench_long:
        try:
            from exllamav3.cache.turbo4 import CacheLayer_turbo4
        except Exception:
            CacheLayer_turbo4 = None

        print("\n[Bench 8] Track B.2b/B.3a Global Paged Direct-Dequant HIP WMMA vs Triton Staged (x8 visits/chunk):")
        page_size = 256
        occ_list = [16384, 122880, 253952]
        max_pages = (max(occ_list) + 2048 + page_size - 1) // page_size
        mock_attn = SimpleNamespace(num_kv_heads=n_kv, head_dim=head_dim)

        cl_a5 = CacheLayer_aster(None, mock_attn, 0, max_pages * page_size, k_bits=5, v_bits=5, compand_a=0.0)
        cl_a5.alloc(dev)
        cl_t4 = CacheLayer_turbo4(None, mock_attn, 0, max_pages * page_size, qjl=False) if CacheLayer_turbo4 else None
        if cl_t4 is not None:
            cl_t4.alloc(dev)
        cl_t4q = CacheLayer_turbo4(None, mock_attn, 0, max_pages * page_size, qjl=True) if CacheLayer_turbo4 else None
        if cl_t4q is not None:
            cl_t4q.alloc(dev)

        for q_len in (1024, 2048):
            q = torch.randn((1, q_len, n_q, head_dim), dtype=torch.half, device=dev)
            k_new = torch.randn((1, q_len, n_kv, head_dim), dtype=torch.half, device=dev)
            v_new = torch.randn((1, q_len, n_kv, head_dim), dtype=torch.half, device=dev)
            r = torch.randn((1, q_len, n_q, d_rel), dtype=torch.half, device=dev)
            sinks_h = torch.randn((1, q_len, n_q), dtype=torch.half, device=dev)

            for occ in occ_list:
                npages = (occ + q_len + page_size - 1) // page_size
                bt = torch.arange(npages, dtype=torch.int32, device=dev).unsqueeze(0)
                sl = torch.tensor([occ], dtype=torch.int32, device=dev)
                iters = 8 if occ <= 16384 else 4

                def _bench_global(label: str, layer, hip_on: str, sparse_on: str = "0"):
                    os.environ["EXL3_INKLING2_HIP_ATTN"] = hip_on
                    os.environ["EXL3_INKLING2_SPARSE_PREFILL"] = sparse_on
                    torch.cuda.reset_peak_memory_stats(dev)
                    base_m = torch.cuda.memory_allocated(dev)
                    if hip_on == "0":
                        def fn():
                            rl = torch.matmul(r, rel_proj_h)
                            return inkling2_attn_paged_global(q, k_new, v_new, layer, bt, sl, rl, sinks_h, scale=scale)
                    else:
                        fn = lambda: inkling2_attn_paged_global(
                            q, k_new, v_new, layer, bt, sl, None, sinks_h,
                            scale=scale, rel_q=r, rel_proj=rel_proj_h, rel_proj_t=rel_proj_t,
                        )
                    us = _bench_us(fn, warmup=2, iters=iters)
                    mb = (torch.cuda.max_memory_allocated(dev) - base_m) / (1024 * 1024)
                    print(f"  q={q_len:4d} occ={occ:6d} {label:26s}: {us/1000:6.2f} ms/v ({us*8/1000:6.2f} ms/8v) scratch={mb:5.1f} MiB")
                    return us

                u_tri = _bench_global("Triton staged Aster5", cl_a5, "0")
                u_a5 = _bench_global("HIP WMMA direct Aster5", cl_a5, "1")
                print(f"    -> Aster5 speedup: {u_tri/u_a5:.2f}x")
                if cl_t4 is not None:
                    u_tri_t4 = _bench_global("Triton staged Turbo4", cl_t4, "0")
                    u_t4 = _bench_global("HIP WMMA direct Turbo4", cl_t4, "1")
                    print(f"    -> Turbo4 Triton vs Triton A5: {u_tri/u_tri_t4:.2f}x | HIP vs Triton A5: {u_tri/u_t4:.2f}x")
                if cl_t4q is not None:
                    u_t4q = _bench_global("HIP WMMA direct Turbo4+QJL", cl_t4q, "1")
                    print(f"    -> Turbo4+QJL vs Triton A5: {u_tri/u_t4q:.2f}x")
                if occ >= 122880:
                    u_sp = _bench_global("HIP WMMA Sparse B.3a A5", cl_a5, "1", "1")
                    print(f"    -> Sparse B.3a vs Dense HIP: {u_a5/u_sp:.2f}x (vs Triton: {u_tri/u_sp:.2f}x)")

        os.environ["EXL3_INKLING2_HIP_ATTN"] = "0"
        os.environ["EXL3_INKLING2_SPARSE_PREFILL"] = "0"
        cl_a5.free()
        if cl_t4 is not None:
            cl_t4.free()
        if cl_t4q is not None:
            cl_t4q.free()

    # 9. Track B.2a QKV+R+Gate Batched Reconstruct+HGEMM & wo_ud FP32 WMMA (M=1024 & 2048)
    if bench_proj:
        from exllamav3.modules.quant.exl3 import LinearEXL3
        print("\n[Bench 9] Track B.2a Batched QKV+R+Gate + Fast wo_ud FP32 WMMA (Inkling-2-Mini 48 visits):")
        for m_rows in (1024, 2048):
            xq = torch.randn((1, m_rows, 2304), dtype=torch.half, device=dev)
            xg = torch.randn((1, m_rows, 3072), dtype=torch.half, device=dev)
            mul1 = torch.ones((1,), dtype=torch.uint32, device=dev)
            def _mk(k_in, n_out, dt):
                tr = torch.randint(-32768, 32767, (k_in // 16, n_out // 16, 16 * 8), dtype=torch.int16, device=dev)
                su = torch.ones((k_in,), dtype=torch.half, device=dev)
                sv = torch.ones((n_out,), dtype=torch.half, device=dev)
                return LinearEXL3(None, k_in, n_out, suh=su, svh=sv, trellis=tr, mul1=mul1, out_dtype=dt)

            l_q = _mk(2304, 3072, torch.half)
            l_g = _mk(2304, 3072, torch.half)
            l_r = _mk(2304, 384, torch.half)
            l_k = _mk(2304, 1024, torch.half)
            l_v = _mk(2304, 1024, torch.half)
            l_o = _mk(3072, 2304, torch.float32)

            def _base_5():
                return (
                    l_q.reconstruct_hgemm(xq, torch.half),
                    l_g.reconstruct_hgemm(xq, torch.half),
                    l_r.reconstruct_hgemm(xq, torch.half),
                    l_k.reconstruct_hgemm(xq, torch.half),
                    l_v.reconstruct_hgemm(xq, torch.half),
                )

            def _batched_5():
                w = ext.inkling2_reconstruct_had_multi(
                    [l_q.trellis, l_g.trellis, l_r.trellis, l_k.trellis, l_v.trellis],
                    [l_q.suh, l_g.suh, l_r.suh, l_k.suh, l_v.suh],
                    [l_q.svh, l_g.svh, l_r.svh, l_k.svh, l_v.svh],
                    8, False, True,
                )
                y = torch.empty((m_rows, 8576), dtype=torch.half, device=dev)
                ext.hgemm(xq.view(m_rows, 2304), w, y)
                return y

            def _batched_3_plus_2():
                w3 = ext.inkling2_reconstruct_had_multi(
                    [l_q.trellis, l_g.trellis, l_r.trellis],
                    [l_q.suh, l_g.suh, l_r.suh],
                    [l_q.svh, l_g.svh, l_r.svh],
                    8, False, True,
                )
                y3 = torch.empty((m_rows, 6528), dtype=torch.half, device=dev)
                ext.hgemm(xq.view(m_rows, 2304), w3, y3)
                wk = ext.inkling2_reconstruct_had_multi([l_k.trellis], [l_k.suh], [l_k.svh], 8, False, True)
                yk = torch.empty((m_rows, 1024), dtype=torch.half, device=dev)
                ext.hgemm(xq.view(m_rows, 2304), wk, yk)
                wv = ext.inkling2_reconstruct_had_multi([l_v.trellis], [l_v.suh], [l_v.svh], 8, False, True)
                yv = torch.empty((m_rows, 1024), dtype=torch.half, device=dev)
                ext.hgemm(xq.view(m_rows, 2304), wv, yv)
                return y3, yk, yv

            def _wo_fast():
                wo = ext.inkling2_reconstruct_had_multi([l_o.trellis], [l_o.suh], [l_o.svh], 8, False, True)
                yo = torch.empty((m_rows, 2304), dtype=torch.float32, device=dev)
                ext.inkling2_hgemm_f32_wmma(xg.view(m_rows, 3072), wo, yo)
                return yo

            u_b5 = _bench_us(_base_5, warmup=4, iters=15)
            u_f5 = _bench_us(_batched_5, warmup=4, iters=15)
            u_f32 = _bench_us(_batched_3_plus_2, warmup=4, iters=15)
            u_ob = _bench_us(lambda: l_o.reconstruct_hgemm(xg, torch.float32), warmup=4, iters=15)
            u_of = _bench_us(_wo_fast, warmup=4, iters=15)

            tot_base_ms = (u_b5 * 48 + u_ob * 48) / 1000.0
            tot_v3_ms = (u_f5 * 20 + u_f32 * 28 + u_of * 48) / 1000.0
            print(f"  M={m_rows:4d}:")
            print(f"    QKV+R+Gate base (5 sep)   : {u_b5:7.1f} us/v")
            print(f"    QKV+R+Gate 5-mat (x20v)   : {u_f5:7.1f} us/v  ({u_b5/u_f5:.2f}x)")
            print(f"    QKV+R+Gate 3+1+1 (x28v)   : {u_f32:7.1f} us/v  ({u_b5/u_f32:.2f}x)")
            print(f"    wo_ud base vs f32_wmma    : {u_ob:7.1f} -> {u_of:7.1f} us/v  ({u_ob/u_of:.2f}x, -{ (u_ob-u_of)*48/1000:.2f} ms/48v)")
            print(f"    TOTAL attn proj (48v)     : {tot_base_ms:6.2f} -> {tot_v3_ms:6.2f} ms  ({tot_base_ms/tot_v3_ms:.2f}x, -{tot_base_ms - tot_v3_ms:.2f} ms)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-dir", type=Path, default=Path("vendor/rocm-exl3"))
    p.add_argument("--ext-so", type=Path, required=True)
    p.add_argument("--bench", action="store_true", help="Run microbenchmarks after parity checks")
    p.add_argument("--bench-only", action="store_true", help="Skip parity checks and run microbenchmarks directly")
    p.add_argument("--no-long-bench", action="store_true", help="Skip 120K/256K Aster5 staged prefill bench")
    p.add_argument("--bench-proj", action="store_true", help="Also benchmark M=1024 K=8 mul1 packed_prefill vs reconstruct")
    args = p.parse_args()

    check_abi(args.ext_so)
    ext = load_ext(args.ext_so, args.source_dir)
    dev = torch.device("cuda")

    if not args.bench_only:
        test_msg_gate_parity(ext, dev)
        test_nocache_parity(dev)
        test_swa_ring_parity(dev)
        test_paged_global_parity(dev)
        test_macro_fusions_parity(ext, dev)
        test_track_b2a_qkv_wo_parity(ext, dev)
        test_track_b2b_b2c_hip_attn_parity(ext, dev)
        test_track_b3a_sparse_prefill_parity(ext, dev)
        print("\nALL INKLING-2 ATTN, MESSAGE-GATE, MACRO-FUSION & TRACK B (v3) PARITY CHECKS PASSED!")

    if args.bench or args.bench_only:
        run_benchmarks(ext, dev, bench_long=not args.no_long_bench, bench_proj=args.bench_proj)


if __name__ == "__main__":
    main()
