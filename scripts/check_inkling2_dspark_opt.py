"""Standalone GPU parity, speed, VRAM, acceptance-rate, and 256K pure-GPU verification
for Inkling-2-Mini DSpark compaction (Step 4).

Usage examples (inside WSL EXL3-Runtime):
  # 1. Fast kernel-only parity + microbenchmarks (~5s, no model load):
  python scripts/check_inkling2_dspark_opt.py --ext-so ... --source-dir vendor/rocm-exl3 --kernels-only

  # 2. Profile B VRAM + acceptance-rate + speed A/B (baseline FP16 vs Compact Q4 g32 & g64):
  python scripts/check_inkling2_dspark_opt.py --ext-so ... --source-dir vendor/rocm-exl3 \
      --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K --model-check

  # 3. Profile B 256K Q4 pure-GPU (-ncmoe 0) unlock check:
  python scripts/check_inkling2_dspark_opt.py --ext-so ... --source-dir vendor/rocm-exl3 \
      --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K --check-256k
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F

os.environ.setdefault("EXL3_BC_ATTN", "0")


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


def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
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


def run_kernel_checks(ext, so_path: Path | None = None) -> dict:
    import ctypes
    from exllamav3.architecture.inkling2_mtp import (
        DSPARK_RING_SIZE,
        quantize_q4_ref,
        dequantize_q4_ref,
        quantize_i8_rowwise,
        _mix_rmsnorm,
        _dspark_ring_kv_update_kernel,
        _dspark_swa_block_attn,
    )

    device = torch.device("cuda:0")
    results: dict = {"device": torch.cuda.get_device_name(0), "tests": {}, "benchmarks": {}}
    torch.manual_seed(1234)

    if so_path is not None:
        lib = ctypes.CDLL(str(so_path))
        abi_v2 = int(lib.quantlab_exl3_inkling2_dspark_ops_abi()) if hasattr(lib, "quantlab_exl3_inkling2_dspark_ops_abi") else 0
        abi_v3 = int(lib.quantlab_exl3_inkling2_dspark_v3_abi()) if hasattr(lib, "quantlab_exl3_inkling2_dspark_v3_abi") else 0
        assert abi_v2 == 1, f"Expected quantlab_exl3_inkling2_dspark_ops_abi==1, got {abi_v2}"
        assert abi_v3 == 1, f"Expected quantlab_exl3_inkling2_dspark_v3_abi==1, got {abi_v3}"
        results["tests"]["abi_symbols"] = {"pass": True, "dspark_ops_abi": abi_v2, "dspark_v3_abi": abi_v3}

    # 1. Q4 quantize + dequant bit-exact parity vs Python ref (g=32 and g=64, clip True/False)
    for g in (32, 64):
        for clip in (False, True):
            w = (torch.randn(128, 256, device=device, dtype=torch.half) * 0.02).contiguous()
            w[0].zero_()
            w[1].fill_(0.05)
            q_gpu, sz_gpu = ext.inkling2_dspark_q4_quantize(w, g, clip)
            q_ref, sz_ref = quantize_q4_ref(w.cpu(), group_size=g, clip=clip)
            w_deq_gpu = ext.inkling2_dspark_q4_dequant(q_gpu, sz_gpu, g)
            w_deq_ref = dequantize_q4_ref(q_gpu.cpu(), sz_gpu.cpu(), group_size=g).to(device)

            deq_max_diff = float((w_deq_gpu.float() - w_deq_ref.float()).abs().max().item())
            # Allow tiny tie-break differences in MSE clip selection between GPU/CPU rintf
            ref_deq = dequantize_q4_ref(q_ref, sz_ref, group_size=g)
            gpu_rms = float((w_deq_gpu.cpu().float() - w.cpu().float()).pow(2).mean().sqrt().item())
            ref_rms = float((ref_deq.float() - w.cpu().float()).pow(2).mean().sqrt().item())
            assert deq_max_diff <= 1e-4, f"q4_dequant mismatch g={g} clip={clip}: {deq_max_diff}"
            assert abs(gpu_rms - ref_rms) < 1e-4, f"q4_quantize RMS mismatch g={g} clip={clip}: {gpu_rms} vs {ref_rms}"
            assert float(w_deq_gpu[0].abs().max().item()) == 0.0
            results["tests"][f"q4_quant_dequant_g{g}_clip{int(clip)}"] = {
                "pass": True,
                "deq_max_diff": deq_max_diff,
                "gpu_rms": round(gpu_rms, 6),
                "ref_rms": round(ref_rms, 6),
            }

    # 2. Q4 linear parity across small-M (1..16) and prefill M (64, 1024), with/without residual
    for g in (32, 64):
        N, K = 2304, 2304
        w = (torch.randn(N, K, device=device, dtype=torch.half) * 0.02).contiguous()
        qw, sz = ext.inkling2_dspark_q4_quantize(w, g, True)
        w_deq = ext.inkling2_dspark_q4_dequant(qw, sz, g)
        for M in (1, 2, 3, 4, 5, 8, 12, 16, 64):
            x = torch.randn(1, M, K, device=device, dtype=torch.half)
            res = torch.randn(1, M, N, device=device, dtype=torch.half)
            y0 = ext.inkling2_dspark_q4_linear(x, qw, sz, g, None)
            r0 = F.linear(x, w_deq)
            diff0 = float((y0.float() - r0.float()).abs().max().item())
            rms0 = float((y0.float() - r0.float()).pow(2).mean().sqrt().item())
            assert rms0 < 2e-3 and diff0 < 2e-2, f"q4_linear M={M} g={g}: max={diff0}, rms={rms0}"

            y1 = ext.inkling2_dspark_q4_linear(x, qw, sz, g, res)
            r1 = r0 + res
            diff1 = float((y1.float() - r1.float()).abs().max().item())
            assert diff1 < 2e-2, f"q4_linear+res M={M} g={g}: max={diff1}"
        results["tests"][f"q4_linear_g{g}"] = {"pass": True, "max_diff": round(diff0, 6), "rms_diff": round(rms0, 6)}

    # 3. Fused Q4 gate_up_silu parity
    for g in (32, 64):
        N, K = 9216, 2304
        wg = (torch.randn(N, K, device=device, dtype=torch.half) * 0.02).contiguous()
        wu = (torch.randn(N, K, device=device, dtype=torch.half) * 0.02).contiguous()
        qg, szg = ext.inkling2_dspark_q4_quantize(wg, g, True)
        qu, szu = ext.inkling2_dspark_q4_quantize(wu, g, True)
        wg_deq = ext.inkling2_dspark_q4_dequant(qg, szg, g)
        wu_deq = ext.inkling2_dspark_q4_dequant(qu, szu, g)
        for M in (1, 4, 8, 32):
            x = torch.randn(1, M, K, device=device, dtype=torch.half)
            y = ext.inkling2_dspark_q4_gate_up_silu(x, qg, szg, qu, szu, g)
            ref = (F.silu(F.linear(x, wg_deq).float()) * F.linear(x, wu_deq).float()).to(torch.half)
            rms = float((y.float() - ref.float()).pow(2).mean().sqrt().item())
            mx = float((y.float() - ref.float()).abs().max().item())
            assert rms < 2e-3 and mx < 3e-2, f"q4_gate_up_silu M={M} g={g}: rms={rms}, max={mx}"
        results["tests"][f"q4_gate_up_silu_g{g}"] = {"pass": True, "max_diff": round(mx, 6), "rms_diff": round(rms, 6)}

    # 4. Zero-stack mix_rmsnorm parity + transient VRAM check
    H = 2304
    taps = [torch.randn(1, 1024, H, device=device, dtype=torch.half) for _ in range(4)]
    alpha = torch.softmax(torch.randn(4, device=device, dtype=torch.float32), dim=-1)
    nw = torch.randn(H, device=device, dtype=torch.half)
    y_mix = ext.inkling2_dspark_mix_rmsnorm(taps, alpha, nw, 1e-6)
    y_mix_ref = _mix_rmsnorm(torch.stack(taps, dim=-2), alpha, nw, 1e-6)
    mix_diff = float((y_mix.float() - y_mix_ref.float()).abs().max().item())
    assert mix_diff < 5e-3, f"mix_rmsnorm max_diff={mix_diff}"
    results["tests"]["mix_rmsnorm"] = {"pass": True, "max_diff": round(mix_diff, 6)}

    # 5. pinned_cuda_view zero-copy probe + fused markov_rnn_step_i8
    R = 256
    V_small = 4096
    w1_cpu = torch.empty((V_small, R), dtype=torch.half, device="cpu", pin_memory=True)
    w1_cpu.copy_(torch.randn((V_small, R), dtype=torch.half))
    pinned_ok = False
    try:
        w1_view = ext.pinned_cuda_view(w1_cpu, 0)
        idx_t = torch.tensor([0, 17, V_small - 1], dtype=torch.long, device=device)
        got = F.embedding(idx_t, w1_view).cpu()
        pinned_ok = bool(torch.equal(got, w1_cpu[idx_t.cpu()]))
    except Exception as exc:
        results["tests"]["pinned_cuda_view"] = {"pass": False, "error": str(exc)}
    else:
        results["tests"]["pinned_cuda_view"] = {"pass": pinned_ok}

    rnn_w = torch.randn(3 * R, 2 * R + 2 * H, device=device, dtype=torch.half) * 0.02
    rnn_b = torch.randn(3 * R, device=device, dtype=torch.half) * 0.02
    rnn_w_i8, rnn_s = quantize_i8_rowwise(rnn_w)
    rnn_w_deq = (rnn_w_i8.float() * rnn_s.float().unsqueeze(-1)).to(torch.half)
    for B in (1, 2):
        rs = torch.randn(B, R, device=device, dtype=torch.half) * 0.2
        sh = torch.randn(B, H, device=device, dtype=torch.half) * 0.2
        fr = torch.randn(B, H, device=device, dtype=torch.half) * 0.2
        toks = torch.randint(0, V_small, (B,), device=device, dtype=torch.long)
        w1_test = w1_view if pinned_ok else w1_cpu.to(device)

        ns_gpu, lat_gpu = ext.inkling2_dspark_markov_rnn_step_i8(
            w1_test, toks, rs, sh, fr, rnn_w_i8, rnn_s, rnn_b
        )
        pe = F.embedding(toks.cpu(), w1_cpu).to(device)
        ns_emb, lat_emb = ext.inkling2_dspark_markov_rnn_step_i8(
            pe, None, rs, sh, fr, rnn_w_i8, rnn_s, rnn_b
        )
        proj = F.linear(torch.cat((rs, pe, sh, fr), dim=-1), rnn_w_deq, rnn_b).float()
        g_r, c_r, o_r = proj.chunk(3, dim=-1)
        gate = torch.sigmoid(g_r)
        ns_ref = (gate * rs.float() + (1.0 - gate) * torch.tanh(c_r)).to(torch.half)
        lat_ref = torch.tanh(o_r).to(torch.half)

        d_ns = float((ns_gpu.float() - ns_ref.float()).abs().max().item())
        d_lat = float((lat_gpu.float() - lat_ref.float()).abs().max().item())
        assert d_ns < 5e-3 and d_lat < 5e-3, f"markov_rnn_step_i8 B={B}: ns={d_ns}, lat={d_lat}"
        assert torch.equal(ns_gpu, ns_emb) and torch.equal(lat_gpu, lat_emb)
    results["tests"]["markov_rnn_step_i8"] = {"pass": True, "max_diff_state": round(d_ns, 6), "max_diff_latent": round(d_lat, 6)}

    # 6. Per-row INT8 markov_bias_argmax_i8 parity (B=1 fast path, B=2 generic, odd V, exact tie-break)
    for B, V_test, R_test in ((1, 200058, 256), (1, 1001, 256), (2, 4097, 256), (1, 1024, 128)):
        bl = torch.randn(B, V_test, device=device, dtype=torch.half) * 3.0
        lat = torch.randn(B, R_test, device=device, dtype=torch.half) * 0.5
        fw = torch.randn(V_test, R_test, device=device, dtype=torch.half) * 0.2
        fb = torch.randn(V_test, device=device, dtype=torch.half) * 0.2
        fw_i8, fw_s = quantize_i8_rowwise(fw)

        idx_gpu = ext.inkling2_markov_bias_argmax_i8(bl, lat, fw_i8, fw_s, fb)
        fw_deq = fw_i8.float() * fw_s.float().unsqueeze(-1)
        scores_ref = bl.float() + fb.float().unsqueeze(0) + (lat.float() @ fw_deq.T)
        idx_ref = torch.argmax(scores_ref, dim=-1)
        assert torch.equal(idx_gpu, idx_ref), f"markov_bias_argmax_i8 mismatch B={B},V={V_test},R={R_test}"

    # Tie-breaking test: identical max values at indices 5 and 99 -> must return 5
    bl_tie = torch.zeros((1, 1024), device=device, dtype=torch.float32)
    bl_tie[0, 5] = 10.0
    bl_tie[0, 99] = 10.0
    lat_z = torch.zeros((1, 256), device=device, dtype=torch.half)
    fw_z = torch.zeros((1024, 256), device=device, dtype=torch.int8)
    fs_z = torch.ones((1024,), device=device, dtype=torch.half)
    fb_z = torch.zeros((1024,), device=device, dtype=torch.half)
    assert int(ext.inkling2_markov_bias_argmax_i8(bl_tie, lat_z, fw_z, fs_z, fb_z).item()) == 5
    results["tests"]["markov_bias_argmax_i8"] = {"pass": True}

    # 7. Microbenchmarks (actual DSpark shapes: M=8 forward_block & V=200058 Markov step)
    x8 = torch.randn(1, 8, 2304, device=device, dtype=torch.half)
    x8_i = torch.randn(1, 8, 9216, device=device, dtype=torch.half)
    w_qkv = torch.randn(5120, 2304, device=device, dtype=torch.half) * 0.02
    w_g = torch.randn(9216, 2304, device=device, dtype=torch.half) * 0.02
    w_u = torch.randn(9216, 2304, device=device, dtype=torch.half) * 0.02
    w_d = torch.randn(2304, 9216, device=device, dtype=torch.half) * 0.02
    res8 = torch.randn(1, 8, 2304, device=device, dtype=torch.half)

    t_qkv_fp16 = bench_us(lambda: (F.linear(x8, w_qkv[:3072]), F.linear(x8, w_qkv[3072:4096]), F.linear(x8, w_qkv[4096:])))
    def _fp16_gu():
        g = F.linear(x8, w_g)
        u = F.linear(x8, w_u)
        ext.silu_mul(g, u, g, 0.0)
        return g
    t_gu_fp16 = bench_us(_fp16_gu)
    t_down_fp16 = bench_us(lambda: res8 + F.linear(x8_i, w_d))

    for g in (32, 64):
        qkv_q, qkv_sz = ext.inkling2_dspark_q4_quantize(w_qkv, g, True)
        g_q, g_sz = ext.inkling2_dspark_q4_quantize(w_g, g, True)
        u_q, u_sz = ext.inkling2_dspark_q4_quantize(w_u, g, True)
        d_q, d_sz = ext.inkling2_dspark_q4_quantize(w_d, g, True)

        t_qkv_q4 = bench_us(lambda: ext.inkling2_dspark_q4_linear(x8, qkv_q, qkv_sz, g, None))
        t_gu_q4 = bench_us(lambda: ext.inkling2_dspark_q4_gate_up_silu(x8, g_q, g_sz, u_q, u_sz, g))
        t_down_q4 = bench_us(lambda: ext.inkling2_dspark_q4_linear(x8_i, d_q, d_sz, g, res8))
        results["benchmarks"][f"m8_g{g}"] = {
            "qkv_fp16_us": round(t_qkv_fp16, 1),
            "qkv_q4_us": round(t_qkv_q4, 1),
            "qkv_speedup": round(t_qkv_fp16 / t_qkv_q4, 2),
            "gate_up_silu_fp16_us": round(t_gu_fp16, 1),
            "gate_up_silu_q4_us": round(t_gu_q4, 1),
            "gate_up_silu_speedup": round(t_gu_fp16 / t_gu_q4, 2),
            "down_res_fp16_us": round(t_down_fp16, 1),
            "down_res_q4_us": round(t_down_q4, 1),
            "down_res_speedup": round(t_down_fp16 / t_down_q4, 2),
        }

    # DRAM-resident 3-layer DSpark forward_block linear sweep (472.5 MiB FP16 vs 132-148 MiB Q4)
    x8_o = torch.randn(1, 8, 3072, device=device, dtype=torch.half)
    layers_fp16 = [
        (
            torch.randn(5120, 2304, device=device, dtype=torch.half) * 0.02,
            torch.randn(2304, 3072, device=device, dtype=torch.half) * 0.02,
            torch.randn(9216, 2304, device=device, dtype=torch.half) * 0.02,
            torch.randn(9216, 2304, device=device, dtype=torch.half) * 0.02,
            torch.randn(2304, 9216, device=device, dtype=torch.half) * 0.02,
        )
        for _ in range(3)
    ]
    def _run_3l_fp16():
        y = res8
        for qkv, wo, wg, wu, wd in layers_fp16:
            _ = F.linear(x8, qkv[:3072])
            _ = F.linear(x8, qkv[3072:4096])
            _ = F.linear(x8, qkv[4096:])
            y = y + F.linear(x8_o, wo)
            g = F.linear(y, wg)
            u = F.linear(y, wu)
            ext.silu_mul(g, u, g, 0.0)
            y = y + F.linear(g, wd)
        return y
    t_3l_fp16_ms = bench_us(_run_3l_fp16, warmup=5, iters=20) / 1000.0
    for g in (32, 64):
        layers_q4 = [
            (
                ext.inkling2_dspark_q4_quantize(qkv, g, True),
                ext.inkling2_dspark_q4_quantize(wo, g, True),
                ext.inkling2_dspark_q4_quantize(wg, g, True),
                ext.inkling2_dspark_q4_quantize(wu, g, True),
                ext.inkling2_dspark_q4_quantize(wd, g, True),
            )
            for qkv, wo, wg, wu, wd in layers_fp16
        ]
        def _run_3l_q4():
            y = res8
            for (qkv_q, qkv_sz), (o_q, o_sz), (g_q, g_sz), (u_q, u_sz), (d_q, d_sz) in layers_q4:
                _ = ext.inkling2_dspark_q4_linear(x8, qkv_q, qkv_sz, g, None)
                y = ext.inkling2_dspark_q4_linear(x8_o, o_q, o_sz, g, y)
                act = ext.inkling2_dspark_q4_gate_up_silu(y, g_q, g_sz, u_q, u_sz, g)
                y = ext.inkling2_dspark_q4_linear(act, d_q, d_sz, g, y)
            return y
        t_3l_q4_ms = bench_us(_run_3l_q4, warmup=5, iters=20) / 1000.0
        results["benchmarks"][f"dram_3layer_m8_g{g}"] = {
            "fp16_ms": round(t_3l_fp16_ms, 3),
            "q4_ms": round(t_3l_q4_ms, 3),
            "speedup": round(t_3l_fp16_ms / t_3l_q4_ms, 2),
        }
        del layers_q4
    del layers_fp16, x8_o

    # Markov argmax benchmark (V=200058, R=256, B=1)
    V = 200058
    bl_b = torch.randn(1, V, device=device, dtype=torch.half)
    lat_b = torch.randn(1, 256, device=device, dtype=torch.half)
    fw_fp16 = torch.randn(V, 256, device=device, dtype=torch.half)
    fb_b = torch.randn(V, device=device, dtype=torch.half)
    fw_i8_b, fw_s_b = quantize_i8_rowwise(fw_fp16)

    t_mk_fp16 = bench_us(lambda: ext.inkling2_markov_bias_argmax(bl_b, lat_b, fw_fp16, fb_b))
    t_mk_i8 = bench_us(lambda: ext.inkling2_markov_bias_argmax_i8(bl_b, lat_b, fw_i8_b, fw_s_b, fb_b))
    results["benchmarks"]["markov_argmax_v200k"] = {
        "fp16_us": round(t_mk_fp16, 1),
        "int8_us": round(t_mk_i8, 1),
        "speedup": round(t_mk_fp16 / t_mk_i8, 2),
        "int8_effective_gbs": round((V * 256 + V * 6) / (t_mk_i8 * 1e-6) / 1e9, 1),
    }

    # =========================================================================
    # Track A.3 (v3) Kernel Parity + Microbenchmarks
    # =========================================================================
    # 8. Fused Q4A QKV-split & KV-split parity + M=8 microbench
    for g in (32, 64):
        q_dim, kv_dim, K_dim = 3072, 1024, 2304
        w_qkv_t = (torch.randn(q_dim + 2 * kv_dim, K_dim, device=device, dtype=torch.half) * 0.02).contiguous()
        qkv_q, qkv_sz = ext.inkling2_dspark_q4_quantize(w_qkv_t, g, True)
        w_kv_t = (torch.randn(2 * kv_dim, K_dim, device=device, dtype=torch.half) * 0.02).contiguous()
        kv_q, kv_sz = ext.inkling2_dspark_q4_quantize(w_kv_t, g, True)
        max_d_qkv = 0.0
        max_d_kv = 0.0
        for M in (1, 2, 4, 8, 12, 32):
            xm = torch.randn(1, M, K_dim, device=device, dtype=torch.half)
            q_s, k_s, v_s = ext.inkling2_dspark_q4_qkv_split(xm, qkv_q, qkv_sz, q_dim, kv_dim, g)
            qkv_ref = ext.inkling2_dspark_q4_linear(xm, qkv_q, qkv_sz, g, None)
            d_qkv = max(
                float((q_s.float() - qkv_ref[..., :q_dim].float()).abs().max().item()),
                float((k_s.float() - qkv_ref[..., q_dim : q_dim + kv_dim].float()).abs().max().item()),
                float((v_s.float() - qkv_ref[..., q_dim + kv_dim :].float()).abs().max().item()),
            )
            max_d_qkv = max(max_d_qkv, d_qkv)
            assert q_s.is_contiguous() and k_s.is_contiguous() and v_s.is_contiguous()
            assert d_qkv <= 1e-3, f"q4_qkv_split mismatch M={M} g={g}: {d_qkv}"

            k2, v2 = ext.inkling2_dspark_q4_kv_split(xm, kv_q, kv_sz, kv_dim, g)
            kv_ref = ext.inkling2_dspark_q4_linear(xm, kv_q, kv_sz, g, None)
            d_kv = max(
                float((k2.float() - kv_ref[..., :kv_dim].float()).abs().max().item()),
                float((v2.float() - kv_ref[..., kv_dim:].float()).abs().max().item()),
            )
            max_d_kv = max(max_d_kv, d_kv)
            assert k2.is_contiguous() and v2.is_contiguous()
            assert d_kv <= 1e-3, f"q4_kv_split mismatch M={M} g={g}: {d_kv}"
        results["tests"][f"v3_q4_split_g{g}"] = {
            "pass": True,
            "qkv_max_diff": round(max_d_qkv, 6),
            "kv_max_diff": round(max_d_kv, 6),
        }
        if g == 64:
            def _old_qkv():
                y = ext.inkling2_dspark_q4_linear(x8, qkv_q, qkv_sz, 64, None)
                return (
                    y[..., :q_dim].contiguous(),
                    y[..., q_dim : q_dim + kv_dim].contiguous(),
                    y[..., q_dim + kv_dim :].contiguous(),
                )
            t_qkv_old = bench_us(_old_qkv)
            t_qkv_split = bench_us(lambda: ext.inkling2_dspark_q4_qkv_split(x8, qkv_q, qkv_sz, q_dim, kv_dim, 64))
            results["benchmarks"]["v3_q4_qkv_split_m8_g64"] = {
                "v2_linear_plus_copies_us": round(t_qkv_old, 1),
                "v3_qkv_split_us": round(t_qkv_split, 1),
                "speedup": round(t_qkv_old / t_qkv_split, 2),
            }
        del w_qkv_t, qkv_q, qkv_sz, w_kv_t, kv_q, kv_sz

    # 9. Native HIP ring_kv_update parity (including T > ring_size tail-slice & wrap-around)
    Hkv, D_hd = 8, 128
    for B_r, T_r, sl_vals in ((1, 6, [0]), (1, 6, [1021]), (2, 17, [10, 1018]), (1, 1500, [500])):
        kr_hip = torch.zeros((B_r, DSPARK_RING_SIZE, Hkv, D_hd), device=device, dtype=torch.half)
        vr_hip = torch.zeros_like(kr_hip)
        kr_ref = torch.zeros_like(kr_hip)
        vr_ref = torch.zeros_like(vr_hip)
        kn = torch.randn((B_r, T_r, Hkv, D_hd), device=device, dtype=torch.half)
        vn = torch.randn((B_r, T_r, Hkv, D_hd), device=device, dtype=torch.half)
        sl_t = torch.tensor(sl_vals, device=device, dtype=torch.int32)
        ext.inkling2_dspark_ring_kv_update(kn, vn, kr_hip, vr_hip, sl_t)
        drop = max(0, T_r - DSPARK_RING_SIZE)
        for bi in range(B_r):
            p0 = sl_vals[bi] + drop
            idx = torch.arange(p0, p0 + (T_r - drop), device=device) & (DSPARK_RING_SIZE - 1)
            kr_ref[bi].index_copy_(0, idx, kn[bi, drop:])
            vr_ref[bi].index_copy_(0, idx, vn[bi, drop:])
        assert torch.equal(kr_hip, kr_ref) and torch.equal(vr_hip, vr_ref), f"ring_kv_update mismatch B={B_r} T={T_r}"
    kr_b = torch.zeros((1, DSPARK_RING_SIZE, Hkv, D_hd), device=device, dtype=torch.half)
    vr_b = torch.zeros_like(kr_b)
    kn6 = torch.randn((1, 6, Hkv, D_hd), device=device, dtype=torch.half)
    vn6 = torch.randn((1, 6, Hkv, D_hd), device=device, dtype=torch.half)
    sl_b = torch.tensor([2048], device=device, dtype=torch.int32)
    t_ring_triton = bench_us(
        lambda: _dspark_ring_kv_update_kernel[(6, Hkv, 1)](
            kn6, vn6, kr_b, vr_b, sl_b, 6,
            n_kv_heads=Hkv, ring_size=DSPARK_RING_SIZE, ring_mask=DSPARK_RING_SIZE - 1,
            head_dim=D_hd, BLOCK_D=128, num_warps=4,
        )
    )
    t_ring_hip = bench_us(lambda: ext.inkling2_dspark_ring_kv_update(kn6, vn6, kr_b, vr_b, sl_b))
    results["tests"]["v3_ring_kv_update"] = {"pass": True}
    results["benchmarks"]["v3_ring_kv_update_t6"] = {
        "triton_us": round(t_ring_triton, 1),
        "hip_us": round(t_ring_hip, 1),
        "speedup": round(t_ring_triton / t_ring_hip, 2),
    }

    # 10. Native single-launch HIP swa_block_attn parity vs FP32 SDPA & speedup vs Triton
    Hq = 24
    sm_scale = D_hd ** -0.5
    max_swa_diff = 0.0
    for B_s, blk_l, sl_vals in (
        (1, 1, [0]),
        (1, 8, [0]),
        (1, 8, [1]),
        (1, 8, [7]),
        (1, 8, [512]),
        (1, 8, [1500]),
        (2, 8, [3, 4099]),
    ):
        q_s = torch.randn((B_s, blk_l, Hq, D_hd), device=device, dtype=torch.half) * 0.5
        kr_s = torch.randn((B_s, DSPARK_RING_SIZE, Hkv, D_hd), device=device, dtype=torch.half) * 0.5
        vr_s = torch.randn((B_s, DSPARK_RING_SIZE, Hkv, D_hd), device=device, dtype=torch.half) * 0.5
        kb_s = torch.randn((B_s, blk_l, Hkv, D_hd), device=device, dtype=torch.half) * 0.5
        vb_s = torch.randn((B_s, blk_l, Hkv, D_hd), device=device, dtype=torch.half) * 0.5
        sl_s = torch.tensor(sl_vals, device=device, dtype=torch.int32)
        out_hip = ext.inkling2_dspark_swa_block_attn(q_s, kr_s, vr_s, kb_s, vb_s, sl_s, 1024, sm_scale)

        outs_ref = []
        rep = Hq // Hkv
        for bi in range(B_s):
            p0 = sl_vals[bi]
            hist = min(1023, p0)
            if hist > 0:
                idx = torch.arange(p0 - hist, p0, device=device) & (DSPARK_RING_SIZE - 1)
                kc = torch.cat((kr_s[bi].index_select(0, idx), kb_s[bi]), dim=0)
                vc = torch.cat((vr_s[bi].index_select(0, idx), vb_s[bi]), dim=0)
            else:
                kc, vc = kb_s[bi], vb_s[bi]
            qb = q_s[bi].float().transpose(0, 1).unsqueeze(0)
            kb = kc.float().transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
            vb = vc.float().transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
            ob = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False, scale=sm_scale)
            outs_ref.append(ob.squeeze(0).transpose(0, 1))
        out_ref = torch.stack(outs_ref, dim=0)
        diff = float((out_hip.float() - out_ref).abs().max().item())
        max_swa_diff = max(max_swa_diff, diff)
        assert diff < 3e-3, f"swa_block_attn mismatch B={B_s} blk={blk_l} sl={sl_vals}: {diff}"

    q_b = torch.randn((1, 8, Hq, D_hd), device=device, dtype=torch.half) * 0.5
    kb_b = torch.randn((1, 8, Hkv, D_hd), device=device, dtype=torch.half) * 0.5
    vb_b = torch.randn((1, 8, Hkv, D_hd), device=device, dtype=torch.half) * 0.5
    t_swa_triton = bench_us(lambda: _dspark_swa_block_attn(q_b, kr_b, vr_b, kb_b, vb_b, sl_b, 1024, sm_scale))
    t_swa_hip = bench_us(lambda: ext.inkling2_dspark_swa_block_attn(q_b, kr_b, vr_b, kb_b, vb_b, sl_b, 1024, sm_scale))
    results["tests"]["v3_swa_block_attn"] = {"pass": True, "max_diff": round(max_swa_diff, 6)}
    results["benchmarks"]["v3_swa_block_attn_hist1023"] = {
        "triton_us": round(t_swa_triton, 1),
        "hip_us": round(t_swa_hip, 1),
        "speedup": round(t_swa_triton / t_swa_hip, 2),
    }

    # 11. Fused multi-step markov_sample_i8 (exact argmax + top2 + calibrated p1/p2 + saved states)
    for B_m, V_m, R_m, gamma_m, sc_m in (
        (1, V, 256, 5, 30.0),
        (1, V, 256, 7, 0.0),
        (2, 4097, 256, 5, 30.0),
        (1, 1024, 128, 4, 30.0),
    ):
        bl_m = torch.randn((B_m, gamma_m, V_m), device=device, dtype=torch.half) * 3.0
        sh_m = torch.randn((B_m, gamma_m, H), device=device, dtype=torch.half) * 0.2
        fr_m = torch.randn((B_m, H), device=device, dtype=torch.half) * 0.2
        anc_m = torch.randint(0, V_m, (B_m,), device=device, dtype=torch.long)
        w1_m = w1_view if (pinned_ok and R_m == 256 and V_m <= V_small) else (
            torch.randn((V_m, R_m), device=device, dtype=torch.half) * 0.1
        )
        rw_m = torch.randn((3 * R_m, 2 * R_m + 2 * H), device=device, dtype=torch.half) * 0.02
        rb_m = torch.randn((3 * R_m,), device=device, dtype=torch.half) * 0.02
        rw_i8_m, rw_s_m = quantize_i8_rowwise(rw_m)
        if V_m == V and R_m == 256:
            fw_i8_m, fw_s_m, fb_m = fw_i8_b, fw_s_b, fb_b
        else:
            fw_tmp = torch.randn((V_m, R_m), device=device, dtype=torch.half) * 0.2
            fw_i8_m, fw_s_m = quantize_i8_rowwise(fw_tmp)
            fb_m = torch.randn((V_m,), device=device, dtype=torch.half) * 0.2
            del fw_tmp

        out_g, top2_g, p1_g, p2_g, marg_g, st_g = ext.inkling2_dspark_markov_sample_i8(
            anc_m, sh_m, bl_m, fr_m, w1_m, rw_i8_m, rw_s_m, rb_m,
            fw_i8_m, fw_s_m, fb_m, gamma_m + 1, sc_m,
        )

        # Reference step-by-step using v2 RNN + exact FP32 logits/topk/softmax
        fw_deq = fw_i8_m.float() * fw_s_m.float().unsqueeze(-1)
        rs_r = torch.zeros((B_m, R_m), device=device, dtype=torch.half)
        pt_r = anc_m
        for step in range(gamma_m):
            rs_r, lat_r = ext.inkling2_dspark_markov_rnn_step_i8(
                w1_m, pt_r, rs_r, sh_m[:, step], fr_m, rw_i8_m, rw_s_m, rb_m
            )
            st_diff = float((st_g[:, step].float() - rs_r.float()).abs().max().item())
            assert st_diff < 2e-3, f"markov_sample saved_state mismatch step={step}: {st_diff}"

            scores = bl_m[:, step].float() + fb_m.float().unsqueeze(0) + (lat_r.float() @ fw_deq.T)
            topv, topi = torch.topk(scores, k=2, dim=-1, largest=True, sorted=True)
            assert torch.equal(out_g[:, step + 1], topi[:, 0]), f"markov_sample top1 mismatch B={B_m} V={V_m} step={step}"
            assert torch.equal(top2_g[:, step], topi[:, 1]), f"markov_sample top2 mismatch B={B_m} V={V_m} step={step}"
            scaled = (sc_m * torch.tanh(scores / sc_m)) if sc_m > 0.0 else scores
            probs = torch.softmax(scaled, dim=-1)
            p1_r = probs.gather(-1, topi[:, 0:1]).squeeze(-1)
            p2_r = probs.gather(-1, topi[:, 1:2]).squeeze(-1)
            marg_r = topv[:, 0] - topv[:, 1]
            dp1 = float((p1_g[:, step] - p1_r).abs().max().item())
            dp2 = float((p2_g[:, step] - p2_r).abs().max().item())
            dm = float((marg_g[:, step] - marg_r).abs().max().item())
            assert dp1 < 5e-4 and dp2 < 5e-4 and dm < 5e-3, (
                f"markov_sample stats mismatch B={B_m} V={V_m} sc={sc_m}: dp1={dp1} dp2={dp2} dm={dm}"
            )
            pt_r = topi[:, 0]
        del fw_deq
    results["tests"]["v3_markov_sample_i8"] = {"pass": True}

    # 12. Batched multi-branch tree rollout parity + microbenches (V=200058, R=256)
    gamma_t = 7
    bl_t = torch.randn((1, gamma_t, V), device=device, dtype=torch.half) * 3.0
    sh_t = torch.randn((1, gamma_t, H), device=device, dtype=torch.half) * 0.2
    fr_t = torch.randn((1, H), device=device, dtype=torch.half) * 0.2
    anc_t = torch.tensor([42], device=device, dtype=torch.long)
    w1_full = torch.randn((V, 256), device=device, dtype=torch.half) * 0.1
    rw_256 = torch.randn((3 * 256, 2 * 256 + 2 * H), device=device, dtype=torch.half) * 0.02
    rb_256 = torch.randn((3 * 256,), device=device, dtype=torch.half) * 0.02
    rw_i8_256, rw_s_256 = quantize_i8_rowwise(rw_256)

    out_p, top2_p, _, _, _, saved_p = ext.inkling2_dspark_markov_sample_i8(
        anc_t, sh_t, bl_t, fr_t, w1_full, rw_i8_256, rw_s_256, rb_256,
        fw_i8_b, fw_s_b, fb_b, gamma_t + 1, 30.0,
    )
    fw_deq_v = fw_i8_b.float() * fw_s_b.float().unsqueeze(-1)
    for start_steps, ext_lens in (([0], [3]), ([0, 2], [2, 2]), ([0, 1, 3], [2, 2, 1]), ([0, 1, 2, 4], [2, 2, 2, 1])):
        b_br = len(start_steps)
        init_toks = torch.tensor([int(top2_p[0, s].item()) for s in start_steps], device=device, dtype=torch.long)
        init_states = saved_p[0, start_steps, :].contiguous()
        br_toks, br_p1 = ext.inkling2_dspark_markov_branch_rollout_i8(
            init_toks, init_states, start_steps, ext_lens,
            sh_t, bl_t, fr_t, w1_full, rw_i8_256, rw_s_256, rb_256,
            fw_i8_b, fw_s_b, fb_b, 30.0,
        )
        max_e = max(ext_lens)
        for bi in range(b_br):
            rs_ref = init_states[bi : bi + 1]
            pt_ref = init_toks[bi : bi + 1]
            for t in range(max_e):
                step_i = min(gamma_t - 1, start_steps[bi] + 1 + t)
                rs_ref, lat_ref = ext.inkling2_dspark_markov_rnn_step_i8(
                    w1_full, pt_ref, rs_ref, sh_t[:, step_i], fr_t, rw_i8_256, rw_s_256, rb_256
                )
                sc = bl_t[0, step_i].float() + fb_b.float() + (lat_ref[0].float() @ fw_deq_v.T)
                nxt_ref = int(torch.argmax(sc).item())
                probs = torch.softmax(30.0 * torch.tanh(sc / 30.0), dim=-1)
                p1_ref = float(probs[nxt_ref].item())
                assert int(br_toks[bi, t].item()) == nxt_ref, f"branch_rollout tok mismatch B_br={b_br} bi={bi} t={t}"
                assert abs(float(br_p1[bi, t].item()) - p1_ref) < 5e-4, f"branch_rollout p1 mismatch"
                pt_ref = torch.tensor([nxt_ref], device=device, dtype=torch.long)
    del fw_deq_v
    results["tests"]["v3_markov_branch_rollout_i8"] = {"pass": True}

    # Microbench: v2 5-step Markov Python loop vs v3 single-call markov_sample_i8 + 3-branch tree rollout
    bl_5 = bl_t[:, :5, :].contiguous()
    sh_5 = sh_t[:, :5, :].contiguous()
    def _v2_markov_5step():
        rs = torch.zeros((1, 256), device=device, dtype=torch.half)
        pt = anc_t
        out5 = torch.zeros((1, 6), device=device, dtype=torch.long)
        out5[:, 0] = anc_t
        for s in range(5):
            rs, lat = ext.inkling2_dspark_markov_rnn_step_i8(
                w1_full, pt, rs, sh_5[:, s], fr_t, rw_i8_256, rw_s_256, rb_256
            )
            pt = ext.inkling2_markov_bias_argmax_i8(bl_5[:, s], lat, fw_i8_b, fw_s_b, fb_b)
            out5[:, s + 1] = pt
        return out5
    t_mk5_v2 = bench_us(_v2_markov_5step, warmup=5, iters=30)
    t_mk5_v3 = bench_us(
        lambda: ext.inkling2_dspark_markov_sample_i8(
            anc_t, sh_5, bl_5, fr_t, w1_full, rw_i8_256, rw_s_256, rb_256,
            fw_i8_b, fw_s_b, fb_b, 6, 30.0,
        ),
        warmup=5, iters=30,
    )
    init_t3 = top2_p[0, [0, 1, 2]].contiguous()
    init_s3 = saved_p[0, [0, 1, 2], :].contiguous()
    t_br3_2 = bench_us(
        lambda: ext.inkling2_dspark_markov_branch_rollout_i8(
            init_t3, init_s3, [0, 1, 2], [2, 2, 2],
            sh_t, bl_t, fr_t, w1_full, rw_i8_256, rw_s_256, rb_256,
            fw_i8_b, fw_s_b, fb_b, 30.0,
        ),
        warmup=5, iters=30,
    )
    results["benchmarks"]["v3_markov_5step_and_tree"] = {
        "v2_5step_loop_us": round(t_mk5_v2, 1),
        "v3_5step_fused_us": round(t_mk5_v3, 1),
        "v3_5step_speedup": round(t_mk5_v2 / t_mk5_v3, 2),
        "v3_3branch_2ext_us": round(t_br3_2, 1),
    }

    del bl_b, lat_b, fw_fp16, fb_b, fw_i8_b, fw_s_b, w1_full, bl_t, sh_t, bl_5, sh_5
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_model_ab(model_dir: Path, configs: list[dict], check_256k: bool = False, native_options: dict | None = None) -> dict:
    from scripts.benchmark_inkling2 import (
        load_models,
        unload_models,
        run_generation,
        format_inkling_prompt,
        build_needle_prompt,
    )

    prompts = {
        "short_bench": format_inkling_prompt(
            "Explain how a sliding window attention cache works in a transformer, in 3 concise bullet points.",
            effort="0.2",
        ),
        "capital": format_inkling_prompt("What is the capital of France? Answer in one short sentence.", effort="0.2"),
        "math": format_inkling_prompt("Compute 17 * 24 + 89. Show steps briefly and give the final integer.", effort="0.2"),
        "coding": format_inkling_prompt(
            "Write a clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals.",
            effort="0.2",
        ),
    }

    out: dict = {"ab_runs": {}}
    for cfg_spec in configs:
        name = cfg_spec["name"]
        env_overrides = cfg_spec["env"]
        saved_env = {k: os.environ.get(k) for k in env_overrides}
        for k, v in env_overrides.items():
            os.environ[k] = str(v)

        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            _, model, cache, draft, draft_cache, tokenizer, load_s = load_models(
                model_dir, ctx_size=8192, cache_type="q6", use_dspark=True, max_draft_tokens=7,
                native_options=native_options,
            )
            # Trigger attach & fold via a tiny warmup draft attach
            draft.attach_to(model)
            torch.cuda.synchronize()
            vram_info = draft.vram_summary()
            alloc_after_attach_mib = round(torch.cuda.memory_allocated() / 1048576.0, 2)
            peak_after_attach_mib = round(torch.cuda.max_memory_allocated() / 1048576.0, 2)

            run_res = {
                "env": env_overrides,
                "load_s": round(load_s, 2),
                "dspark_vram": vram_info,
                "total_alloc_after_attach_mib": alloc_after_attach_mib,
                "total_peak_after_attach_mib": peak_after_attach_mib,
                "prompts": {},
            }

            for pname, ptxt in prompts.items():
                pids = tokenizer.encode(ptxt, add_bos=False, add_eos=False, encode_special_tokens=True)
                max_new = 256 if pname == "coding" else (192 if pname == "short_bench" else 160)
                for n_draft in (3, 5) if pname == "short_bench" else (5,):
                    r = run_generation(
                        model, cache, tokenizer, pids,
                        max_new_tokens=max_new,
                        draft_model=draft,
                        draft_cache=draft_cache,
                        num_draft_tokens=n_draft,
                    )
                    run_res["prompts"][f"{pname}_n{n_draft}"] = {
                        "generated_tokens": r["generated_tokens"],
                        "decode_tok_s": r["decode_tok_s"],
                        "tokens_per_iter": r["tokens_per_iter"],
                        "draft_accepted": r["draft_accepted"],
                        "draft_total": r["draft_total"],
                        "draft_accept_rate": r["draft_accept_rate"],
                        "peak_vram_gib": r["peak_vram_gib"],
                        "text_prefix": r["text"][:160],
                    }

            out["ab_runs"][name] = run_res
            print(f"[AB DONE] {name}: {json.dumps(run_res, indent=2)}", flush=True)
            unload_models(model, draft, cache, draft_cache)
        finally:
            for k, old_v in saved_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

    if check_256k:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        os.environ["EXL3_DSPARK_COMPACT"] = "1"
        t0 = time.perf_counter()
        model = draft = cache = draft_cache = None
        try:
            _, model, cache, draft, draft_cache, tokenizer, load_s = load_models(
                model_dir,
                ctx_size=262144,
                cache_type="q4",
                use_dspark=True,
                max_draft_tokens=5,
                moe_cpu_offload=0,
                moe_cpu_split=0,
                native_options=native_options,
            )
            needle_code = "OBSIDIAN-9183-AURORA"
            prompt_ids = build_needle_prompt(tokenizer, 250000, needle_code=needle_code)
            r256 = run_generation(
                model, cache, tokenizer, prompt_ids,
                max_new_tokens=128,
                draft_model=draft,
                draft_cache=draft_cache,
                num_draft_tokens=5,
                chunk_size=1024,
            )
            r256["needle_found"] = needle_code in r256["text"]
            r256["load_seconds"] = round(load_s, 2)
            r256["dspark_vram"] = draft.vram_summary()
            r256["moe_cpu_offload"] = 0
            r256["moe_cpu_split"] = 0
            r256["total_wall_s"] = round(time.perf_counter() - t0, 2)
            out["ctx_256k_q4_dspark_pure_gpu"] = r256
            print(f"[256K DONE] {json.dumps(r256, indent=2)}", flush=True)
        except Exception as exc:
            out["ctx_256k_q4_dspark_pure_gpu"] = {
                "error": repr(exc),
                "allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                "reserved_gib": round(torch.cuda.memory_reserved() / 1024**3, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            }
            print(f"[256K ERROR] {json.dumps(out['ctx_256k_q4_dspark_pure_gpu'], indent=2)}", flush=True)
        finally:
            unload_models(model, draft, cache, draft_cache)

    return out


def _run_gen_with_ids(
    model,
    cache,
    tokenizer,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    draft_model=None,
    draft_cache=None,
    num_draft_tokens: int = 5,
    chunk_size: int = 1024,
) -> dict:
    from exllamav3 import Generator, Job
    from exllamav3.generator.sampler import ArgmaxSampler

    torch.cuda.reset_peak_memory_stats()
    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=chunk_size,
        max_q_size=3,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens if draft_model is not None else None,
        enable_defrag=False,
        cpu_cache_size=0,
        recurrent_cache_size=1024**3,
        record_draft_stats=True,
    )
    stop_conds = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    job = Job(
        input_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        sampler=ArgmaxSampler(),
        stop_conditions=stop_conds,
    )
    gen.enqueue(job)

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    t_first_emit = None
    first_emit_tokens = 0
    total_tokens = 0
    text_parts: list[str] = []
    iters = 0

    while gen.num_remaining_jobs():
        results = gen.iterate()
        iter_tokens = 0
        for r in results:
            if r["stage"] == "streaming":
                if r.get("text"):
                    text_parts.append(r["text"])
                tids = r.get("token_ids")
                n_tok = len(tids) if tids is not None else (1 if r.get("text") else 0)
                if r.get("eos") and n_tok == 0 and not r.get("text"):
                    continue
                iter_tokens += n_tok
        if iter_tokens > 0:
            torch.cuda.synchronize()
            now = time.perf_counter()
            if t_first_emit is None:
                t_first_emit = now
                first_emit_tokens = iter_tokens
            total_tokens += iter_tokens
            iters += 1

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    seq_all = job.sequences[0].sequence_ids.torch().view(-1).tolist()
    gen_ids = [int(t) for t in seq_all[int(prompt_ids.shape[-1]) :]]

    decode_s = (t_end - t_first_emit) if t_first_emit is not None else 0.0
    decode_tokens = max(0, total_tokens - first_emit_tokens)
    acc = int(getattr(job, "accepted_draft_tokens", 0))
    rej = int(getattr(job, "rejected_draft_tokens", 0))
    tot = acc + rej
    draft_stats = list(getattr(job, "draft_stats", []))
    gen.clear_queue()
    del gen

    return {
        "generated_tokens": total_tokens,
        "decode_tokens": decode_tokens,
        "iterations": iters,
        "decode_seconds": round(decode_s, 4),
        "decode_tok_s": round(decode_tokens / max(decode_s, 1e-6), 2) if decode_s > 0 and decode_tokens > 0 else 0.0,
        "tokens_per_iter": round(total_tokens / max(iters, 1), 3),
        "draft_accepted": acc,
        "draft_total": tot,
        "draft_accept_rate": round(acc / tot, 4) if tot > 0 else None,
        "draft_rounds": len(draft_stats),
        "avg_draft_window": round(sum(s[1] for s in draft_stats) / max(len(draft_stats), 1), 2) if draft_stats else 0.0,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "text": "".join(text_parts),
        "gen_ids": gen_ids,
    }


def run_v3_model_check(model_dir: Path, native_options: dict | None = None, tree_only: bool = False) -> dict:
    """Profile B Track A.3 end-to-end check (single model load):
      A. Isolated DSpark forward + sample_from_state + sample_tree_from_state ms (v2 vs v3).
      B. Adaptive Draft Depth calibration & tok/s A/B with bit-exact greedy parity.
      C. Lossless DSpark Tree Speculation (M<=12) acceptance lift & bit-exact greedy parity.
    """
    from scripts.benchmark_inkling2 import load_models, unload_models, format_inkling_prompt
    from exllamav3.architecture.inkling2_mtp import verify_tree_greedy

    prompts = {
        "short_bench": (
            format_inkling_prompt(
                "Explain how a sliding window attention cache works in a transformer, in 3 concise bullet points.",
                effort="0.2",
            ),
            192,
        ),
        "capital": (
            format_inkling_prompt("What is the capital of France? Answer in one short sentence.", effort="0.2"),
            128,
        ),
        "math": (
            format_inkling_prompt("Compute 17 * 24 + 89. Show steps briefly and give the final integer.", effort="0.2"),
            160,
        ),
        "coding": (
            format_inkling_prompt(
                "Write a clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals.",
                effort="0.2",
            ),
            256,
        ),
    }

    saved_env = {
        k: os.environ.get(k)
        for k in (
            "EXL3_DSPARK_COMPACT",
            "EXL3_DSPARK_Q4_GROUP",
            "EXL3_DSPARK_V3_OPS",
            "EXL3_DSPARK_ADAPTIVE_DEPTH",
            "EXL3_DSPARK_CONF_SKIP",
            "EXL3_DSPARK_CONF_REACH",
            "EXL3_DSPARK_TREE",
        )
    }

    out: dict = {}
    model = draft = cache = draft_cache = None
    try:
        os.environ["EXL3_DSPARK_COMPACT"] = "1"
        os.environ["EXL3_DSPARK_Q4_GROUP"] = "64"
        os.environ["EXL3_DSPARK_V3_OPS"] = "1"
        os.environ["EXL3_DSPARK_ADAPTIVE_DEPTH"] = "0"
        os.environ["EXL3_DSPARK_TREE"] = "1"

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        _, model, cache, draft, draft_cache, tokenizer, load_s = load_models(
            model_dir, ctx_size=8192, cache_type="q6", use_dspark=True, max_draft_tokens=7,
            native_options=native_options,
        )
        draft.attach_to(model)
        torch.cuda.synchronize()
        out["load_s"] = round(load_s, 2)
        out["dspark_vram"] = draft.vram_summary()

        # 1. Ground-truth target-only greedy runs (exact reference IDs & text)
        ref_runs: dict[str, dict] = {}
        encoded_prompts: dict[str, torch.Tensor] = {}
        active_prompts = (
            {k: prompts[k] for k in ("short_bench", "coding")}
            if tree_only
            else prompts
        )
        for pname, (ptxt, max_new) in active_prompts.items():
            pids = tokenizer.encode(ptxt, add_bos=False, add_eos=False, encode_special_tokens=True)
            encoded_prompts[pname] = pids
            r = _run_gen_with_ids(model, cache, tokenizer, pids, max_new_tokens=max_new, draft_model=None)
            ref_runs[pname] = r
        out["target_only_greedy"] = {
            k: {
                "generated_tokens": v["generated_tokens"],
                "decode_tok_s": v["decode_tok_s"],
                "text_prefix": v["text"][:120],
            }
            for k, v in ref_runs.items()
        }

        def _first_diff(a: list[int], b: list[int]) -> int:
            n = min(len(a), len(b))
            for i in range(n):
                if a[i] != b[i]:
                    return i
            return -1 if len(a) == len(b) else n

        if not tree_only:
            # 2. Isolated DSpark round latency (v2 vs v3 vs v3_tree) after realistic state setup
            _ = _run_gen_with_ids(
                model, cache, tokenizer, encoded_prompts["short_bench"], max_new_tokens=16,
                draft_model=draft, draft_cache=draft_cache, num_draft_tokens=5,
            )
            # Ensure draft has valid _f_rnn and populated rings/cache at realistic seqlen
            if draft._f_rnn is None:
                draft._f_rnn = torch.randn((1, draft.hidden_size), dtype=torch.half, device=draft._device) * 0.1
            anchor_t = encoded_prompts["short_bench"][:, -1:].to(draft._device)
            bt_iso = torch.arange(32, dtype=torch.int32).unsqueeze(0)
            sl_iso = torch.tensor([512], dtype=torch.int32)
            iso_params = {
                "attn_mode": "flash_attn",
                "block_table": bt_iso,
                "cache": draft_cache,
                "cache_seqlens": sl_iso,
                "num_draft_tokens": 5,
                "disable_adaptive_depth": True,
            }
            iso_lat: dict = {}
            for label, v3_flag in (("v2_ops", "0"), ("v3_ops", "1")):
                os.environ["EXL3_DSPARK_V3_OPS"] = v3_flag
                for gamma_b in (5, 7):
                    iso_params["num_draft_tokens"] = gamma_b
                    t_fwd = bench_us(lambda: draft.forward(anchor_t, iso_params), warmup=5, iters=30) / 1000.0
                    st_b = draft.forward(anchor_t, iso_params)
                    t_samp = bench_us(lambda: draft.sample_from_state(st_b, iso_params), warmup=5, iters=30) / 1000.0
                    t_full = bench_us(lambda: draft.sample_from_state(draft.forward(anchor_t, iso_params), iso_params), warmup=5, iters=30) / 1000.0
                    sh_b = st_b[:, 1 : 1 + gamma_b, :].contiguous()
                    t_lm = bench_us(lambda: draft._lm_head_raw(model, sh_b), warmup=5, iters=30) / 1000.0
                    iso_lat[f"{label}_g{gamma_b}"] = {
                        "forward_ms": round(t_fwd, 3),
                        "lm_head_ms": round(t_lm, 3),
                        "sample_total_ms": round(t_samp, 3),
                        "markov_only_ms": round(max(0.0, t_samp - t_lm), 3),
                        "full_round_ms": round(t_full, 3),
                    }
            os.environ["EXL3_DSPARK_V3_OPS"] = "1"
            iso_params["num_draft_tokens"] = 7
            st_tree = draft.forward(anchor_t, iso_params)
            t_tree_samp = bench_us(
                lambda: draft.sample_tree_from_state(
                    st_tree, iso_params, max_nodes=12, max_branches=3, branch_reach_thr=0.06, max_branch_depth=3
                ),
                warmup=5, iters=30,
            ) / 1000.0
            iso_lat["v3_tree_m12_sample_ms"] = round(t_tree_samp, 3)
            out["isolated_dspark_latency"] = iso_lat
            print(f"[ISO LATENCY] {json.dumps(iso_lat, indent=2)}", flush=True)

            # 3. Fixed vs Adaptive Draft Depth A/B across all 4 prompts
            ab_specs = [
                ("v2_fixed_n5", "0", "0", "0.20", "0.06", 5),
                ("v3_fixed_n5", "1", "0", "0.20", "0.06", 5),
                ("v3_fixed_n7", "1", "0", "0.20", "0.06", 7),
                ("v3_adapt_012_004_n5", "1", "1", "0.12", "0.04", 5),
                ("v3_adapt_012_004_n7", "1", "1", "0.12", "0.04", 7),
                ("v3_adapt_020_006_n7", "1", "1", "0.20", "0.06", 7),
                ("v3_adapt_028_008_n7", "1", "1", "0.28", "0.08", 7),
            ]
            ab_results: dict = {}
            for name, v3_f, ad_f, sk_s, rc_s, n_dr in ab_specs:
                os.environ["EXL3_DSPARK_V3_OPS"] = v3_f
                os.environ["EXL3_DSPARK_ADAPTIVE_DEPTH"] = ad_f
                os.environ["EXL3_DSPARK_CONF_SKIP"] = sk_s
                os.environ["EXL3_DSPARK_CONF_REACH"] = rc_s
                per_p = {}
                tot_dec_toks = 0
                tot_dec_s = 0.0
                tot_gen = 0
                tot_iters = 0
                all_exact = True
                for pname, (_, max_new) in prompts.items():
                    r = _run_gen_with_ids(
                        model, cache, tokenizer, encoded_prompts[pname], max_new_tokens=max_new,
                        draft_model=draft, draft_cache=draft_cache, num_draft_tokens=n_dr,
                    )
                    ref_ids = ref_runs[pname]["gen_ids"]
                    fdiff = _first_diff(r["gen_ids"], ref_ids)
                    exact = (fdiff == -1)
                    all_exact = all_exact and exact
                    prefix_ok = len(ref_ids) if exact else fdiff
                    assert prefix_ok >= min(8, len(ref_ids)), (
                        f"Early greedy divergence on {name}/{pname} at tok {prefix_ok}: "
                        f"{r['gen_ids'][:12]} vs {ref_ids[:12]}"
                    )
                    tot_dec_toks += r["decode_tokens"]
                    tot_dec_s += r["decode_seconds"]
                    tot_gen += r["generated_tokens"]
                    tot_iters += r["iterations"]
                    per_p[pname] = {
                        "generated_tokens": r["generated_tokens"],
                        "decode_tok_s": r["decode_tok_s"],
                        "tokens_per_iter": r["tokens_per_iter"],
                        "avg_draft_window": r["avg_draft_window"],
                        "draft_accept_rate": r["draft_accept_rate"],
                        "exact_greedy": exact,
                        "prefix_match_toks": prefix_ok,
                    }
                ab_results[name] = {
                    "agg_decode_tok_s": round(tot_dec_toks / max(tot_dec_s, 1e-6), 2),
                    "agg_tokens_per_iter": round(tot_gen / max(tot_iters, 1), 3),
                    "all_exact_greedy": all_exact,
                    "prompts": per_p,
                }
                print(f"[ADAPTIVE AB] {name}: agg_tok_s={ab_results[name]['agg_decode_tok_s']}, tok/iter={ab_results[name]['agg_tokens_per_iter']}, exact={all_exact}", flush=True)
            out["adaptive_depth_ab"] = ab_results

        # 4. Lossless DSpark Tree Speculation (M<=12) acceptance lift & bit-exact verification
        os.environ["EXL3_DSPARK_V3_OPS"] = "1"
        os.environ["EXL3_DSPARK_ADAPTIVE_DEPTH"] = "0"
        os.environ["EXL3_DSPARK_TREE"] = "1"
        tree_results: dict = {}
        orig_sample = draft.sample_from_state
        for pname in ("short_bench", "coding"):
            ref_ids = ref_runs[pname]["gen_ids"]
            max_new = prompts[pname][1]
            pids = encoded_prompts[pname]
            prompt_last_id = int(pids[0, -1].item())
            stats = {
                "rounds": 0,
                "total_nodes": 0,
                "total_emitted": 0,
                "primary_accepted": 0,
                "tree_accepted": 0,
                "secondary_rescues": 0,
                "secondary_extra_tokens": 0,
                "cursor": 0,  # Prefill processes prompt[:-1]; iter 1 anchor is prompt[-1] predicting ref_ids[0..]
                "diverged": False,
                "tree_ms_sum": 0.0,
            }

            def _tree_hook(state_t, params_d):
                k = stats["cursor"]
                bsz_h, blk_h, _ = state_t.shape
                if stats["diverged"] or k >= len(ref_ids):
                    return orig_sample(state_t, params_d)
                anchor_got = int(params_d["dspark_anchor_ids"][0, -1].item())
                expected_anchor = prompt_last_id if k == 0 else ref_ids[k - 1]
                if anchor_got != expected_anchor:
                    # Rare M=1 vs M=d+1 FP16 tie flipped bonus token; stop tree counting cleanly
                    stats["diverged"] = True
                    return orig_sample(state_t, params_d)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                tree = draft.sample_tree_from_state(
                    state_t, params_d,
                    max_nodes=12, max_branches=3, branch_reach_thr=0.06, max_branch_depth=3,
                )
                torch.cuda.synchronize()
                stats["tree_ms_sum"] += (time.perf_counter() - t0) * 1000.0

                # Build exact target greedy predictions along on-path tree nodes
                M = tree.num_nodes
                node_preds = [-1] * M
                on_path = [False] * M
                on_path[0] = True
                for u in range(M):
                    if u > 0:
                        p = tree.tree_parent_idx[u]
                        d_u = tree.tree_depths[u]
                        if on_path[p] and (k + d_u - 1) < len(ref_ids) and tree.token_ids[u] == ref_ids[k + d_u - 1]:
                            on_path[u] = True
                    if on_path[u]:
                        d_u = tree.tree_depths[u]
                        node_preds[u] = ref_ids[k + d_u] if (k + d_u) < len(ref_ids) else -1

                emitted, acc_nodes = verify_tree_greedy(tree, node_preds)
                # Compare against primary-only chain inside the same tree
                prim_acc = 0
                prim_chain = tree.branch_token_ids[0][1:]
                for s_i, ptok in enumerate(prim_chain):
                    if (k + s_i) < len(ref_ids) and ptok == ref_ids[k + s_i]:
                        prim_acc += 1
                    else:
                        break
                tree_acc = len(acc_nodes) - 1
                stats["rounds"] += 1
                stats["total_nodes"] += M
                stats["total_emitted"] += len(emitted)
                stats["primary_accepted"] += prim_acc
                stats["tree_accepted"] += tree_acc
                if tree_acc > prim_acc:
                    stats["secondary_rescues"] += 1
                    stats["secondary_extra_tokens"] += (tree_acc - prim_acc)

                # Feed ONLY the verified tree-accepted chain to real target Generator so target verifies every node
                out_t = torch.zeros((bsz_h, blk_h), dtype=torch.long, device=draft._device)
                out_t[0, 0] = tree.token_ids[0]
                if tree_acc > 0:
                    acc_toks = [tree.token_ids[n] for n in acc_nodes[1:]]
                    out_t[0, 1 : 1 + tree_acc] = torch.tensor(acc_toks, dtype=torch.long, device=draft._device)
                    params_d["draft_confidence_len"] = tree_acc
                else:
                    # Feed 1 mismatching token so target emits G[k] and advances by 1
                    out_t[0, 1] = prim_chain[0] if prim_chain else 0
                    params_d["draft_confidence_len"] = 1
                stats["cursor"] += (tree_acc + 1)
                return out_t

            draft.sample_from_state = _tree_hook
            try:
                r_tree = _run_gen_with_ids(
                    model, cache, tokenizer, pids, max_new_tokens=max_new,
                    draft_model=draft, draft_cache=draft_cache, num_draft_tokens=7,
                )
            finally:
                draft.sample_from_state = orig_sample

            fdiff_t = _first_diff(r_tree["gen_ids"], ref_ids)
            exact_t = (fdiff_t == -1)
            prefix_t = len(ref_ids) if exact_t else fdiff_t
            rds = max(stats["rounds"], 1)
            prim_tpr = round(1.0 + stats["primary_accepted"] / rds, 3)
            tree_tpr = round(1.0 + stats["tree_accepted"] / rds, 3)
            tree_results[pname] = {
                "exact_greedy": exact_t,
                "prefix_match_toks": prefix_t,
                "ref_total_toks": len(ref_ids),
                "rounds_measured": stats["rounds"],
                "primary_same_rounds_tok_per_iter": prim_tpr,
                "tree_m12_same_rounds_tok_per_iter": tree_tpr,
                "tree_lift_pct": round((tree_tpr / max(prim_tpr, 1e-6) - 1.0) * 100.0, 2),
                "avg_tree_nodes": round(stats["total_nodes"] / rds, 2),
                "secondary_branch_rescues": stats["secondary_rescues"],
                "secondary_extra_tokens": stats["secondary_extra_tokens"],
                "avg_tree_sample_ms": round(stats["tree_ms_sum"] / rds, 3),
            }
            print(f"[TREE SPEC] {pname}: {json.dumps(tree_results[pname])}", flush=True)
        out["tree_speculation_m12"] = tree_results
    finally:
        unload_models(model, draft, cache, draft_cache)
        for k, old_v in saved_env.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v

    return out


def run_native_tree_ab(model_dir: Path, native_options: dict | None = None) -> dict:
    """End-to-end Profile B Generator A/B with Track A.1 C++ Decode Runner + HIP Graph ON:
    compares target-only M=1, linear v3 n=5/7, adaptive depth n=7, and native single-forward
    DSparkDraftTree M=8 / M=10 / M=12 (commit_dspark_tree_path) across 4 prompts.
    """
    from scripts.benchmark_inkling2 import load_models, unload_models, format_inkling_prompt

    prompts = {
        "short_bench": (
            format_inkling_prompt(
                "Explain how a sliding window attention cache works in a transformer, in 3 concise bullet points.",
                effort="0.2",
            ),
            192,
        ),
        "capital": (
            format_inkling_prompt("What is the capital of France? Answer in one short sentence.", effort="0.2"),
            128,
        ),
        "math": (
            format_inkling_prompt("Compute 17 * 24 + 89. Show steps briefly and give the final integer.", effort="0.2"),
            160,
        ),
        "coding": (
            format_inkling_prompt(
                "Write a clean Python function merge_intervals(intervals) that merges overlapping [start, end] intervals.",
                effort="0.2",
            ),
            256,
        ),
    }

    env_keys = (
        "EXL3_INKLING2_DECODE_RUNNER",
        "EXL3_INKLING2_DECODE_GRAPH",
        "EXL3_DSPARK_COMPACT",
        "EXL3_DSPARK_Q4_GROUP",
        "EXL3_DSPARK_V3_OPS",
        "EXL3_DSPARK_ADAPTIVE_DEPTH",
        "EXL3_DSPARK_CONF_SKIP",
        "EXL3_DSPARK_CONF_REACH",
        "EXL3_DSPARK_TREE",
        "EXL3_DSPARK_TREE_NODES",
        "EXL3_DSPARK_TREE_THR",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    out: dict = {}
    model = draft = cache = draft_cache = None

    def _first_diff(a: list[int], b: list[int]) -> int:
        n = min(len(a), len(b))
        for i in range(n):
            if a[i] != b[i]:
                return i
        return -1 if len(a) == len(b) else n

    try:
        os.environ["EXL3_INKLING2_DECODE_RUNNER"] = "1"
        os.environ["EXL3_INKLING2_DECODE_GRAPH"] = "1"
        os.environ["EXL3_DSPARK_COMPACT"] = "1"
        os.environ["EXL3_DSPARK_Q4_GROUP"] = "64"
        os.environ["EXL3_DSPARK_V3_OPS"] = "1"
        os.environ["EXL3_DSPARK_ADAPTIVE_DEPTH"] = "0"
        os.environ["EXL3_DSPARK_TREE"] = "0"

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        _, model, cache, draft, draft_cache, tokenizer, load_s = load_models(
            model_dir, ctx_size=8192, cache_type="aster5", use_dspark=True, max_draft_tokens=7,
            native_options=native_options,
        )
        draft.attach_to(model)
        torch.cuda.synchronize()
        out["load_s"] = round(load_s, 2)
        out["dspark_vram"] = draft.vram_summary()

        # 1. Target-only M=1 baseline (Runner + HIP Graph ON)
        ref_runs: dict[str, dict] = {}
        encoded: dict[str, torch.Tensor] = {}
        tot_t_tok = 0
        tot_t_s = 0.0
        for pname, (ptxt, max_new) in prompts.items():
            pids = tokenizer.encode(ptxt, add_bos=False, add_eos=False, encode_special_tokens=True)
            encoded[pname] = pids
            r = _run_gen_with_ids(model, cache, tokenizer, pids, max_new_tokens=max_new, draft_model=None)
            ref_runs[pname] = r
            tot_t_tok += r["decode_tokens"]
            tot_t_s += r["decode_seconds"]
        out["target_only_runner_m1"] = {
            "agg_decode_tok_s": round(tot_t_tok / max(tot_t_s, 1e-6), 2),
            "prompts": {
                k: {"generated_tokens": v["generated_tokens"], "decode_tok_s": v["decode_tok_s"]}
                for k, v in ref_runs.items()
            },
        }
        print(f"[NATIVE TREE AB] target_only_runner_m1: agg_tok_s={out['target_only_runner_m1']['agg_decode_tok_s']}", flush=True)

        # 2. Speculative modes with C++ Decode Runner + Static HIP Graph ON
        specs = [
            ("linear_v3_n5", {"EXL3_DSPARK_TREE": "0", "EXL3_DSPARK_ADAPTIVE_DEPTH": "0"}, 5),
            ("linear_v3_n7", {"EXL3_DSPARK_TREE": "0", "EXL3_DSPARK_ADAPTIVE_DEPTH": "0"}, 7),
            ("adaptive_v3_n7", {"EXL3_DSPARK_TREE": "0", "EXL3_DSPARK_ADAPTIVE_DEPTH": "1", "EXL3_DSPARK_CONF_SKIP": "0.20", "EXL3_DSPARK_CONF_REACH": "0.06"}, 7),
            ("native_tree_m8", {"EXL3_DSPARK_TREE": "1", "EXL3_DSPARK_TREE_NODES": "8", "EXL3_DSPARK_TREE_THR": "0.06", "EXL3_DSPARK_ADAPTIVE_DEPTH": "0"}, 5),
            ("native_tree_m10", {"EXL3_DSPARK_TREE": "1", "EXL3_DSPARK_TREE_NODES": "10", "EXL3_DSPARK_TREE_THR": "0.06", "EXL3_DSPARK_ADAPTIVE_DEPTH": "0"}, 5),
            ("native_tree_m12", {"EXL3_DSPARK_TREE": "1", "EXL3_DSPARK_TREE_NODES": "12", "EXL3_DSPARK_TREE_THR": "0.06", "EXL3_DSPARK_ADAPTIVE_DEPTH": "0"}, 5),
        ]

        modes_out: dict = {}
        for name, overrides, n_dr in specs:
            for k, v in overrides.items():
                os.environ[k] = v
            per_p = {}
            tot_dec_toks = 0
            tot_dec_s = 0.0
            tot_gen = 0
            tot_iters = 0
            all_exact = True
            for pname, (_, max_new) in prompts.items():
                # 1 short warmup on first prompt so HIP graph capture is amortized cleanly
                if pname == "short_bench":
                    _ = _run_gen_with_ids(
                        model, cache, tokenizer, encoded[pname], max_new_tokens=16,
                        draft_model=draft, draft_cache=draft_cache, num_draft_tokens=n_dr,
                    )
                r = _run_gen_with_ids(
                    model, cache, tokenizer, encoded[pname], max_new_tokens=max_new,
                    draft_model=draft, draft_cache=draft_cache, num_draft_tokens=n_dr,
                )
                ref_ids = ref_runs[pname]["gen_ids"]
                fdiff = _first_diff(r["gen_ids"], ref_ids)
                exact = (fdiff == -1)
                all_exact = all_exact and exact
                prefix_ok = len(ref_ids) if exact else fdiff
                assert prefix_ok >= min(8, len(ref_ids)), (
                    f"Early greedy divergence on {name}/{pname} at tok {prefix_ok}: "
                    f"{r['gen_ids'][:12]} vs {ref_ids[:12]}"
                )
                tot_dec_toks += r["decode_tokens"]
                tot_dec_s += r["decode_seconds"]
                tot_gen += r["generated_tokens"]
                tot_iters += r["iterations"]
                per_p[pname] = {
                    "generated_tokens": r["generated_tokens"],
                    "decode_tok_s": r["decode_tok_s"],
                    "tokens_per_iter": r["tokens_per_iter"],
                    "avg_draft_window": r["avg_draft_window"],
                    "draft_accept_rate": r["draft_accept_rate"],
                    "exact_greedy": exact,
                    "prefix_match_toks": prefix_ok,
                    "peak_vram_gib": r["peak_vram_gib"],
                }
            modes_out[name] = {
                "agg_decode_tok_s": round(tot_dec_toks / max(tot_dec_s, 1e-6), 2),
                "agg_tokens_per_iter": round(tot_gen / max(tot_iters, 1), 3),
                "all_exact_greedy": all_exact,
                "prompts": per_p,
            }
            print(
                f"[NATIVE TREE AB] {name}: agg_tok_s={modes_out[name]['agg_decode_tok_s']}, "
                f"tok/iter={modes_out[name]['agg_tokens_per_iter']}, exact={all_exact}",
                flush=True,
            )
        out["modes"] = modes_out
    finally:
        unload_models(model, draft, cache, draft_cache)
        for k, old_v in saved_env.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ext-so", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--kernels-only", action="store_true")
    p.add_argument("--model-check", action="store_true")
    p.add_argument("--v3-check", action="store_true")
    p.add_argument("--tree-only", action="store_true")
    p.add_argument("--native-tree-ab", action="store_true")
    p.add_argument("--check-256k", action="store_true")
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    if str(repo_root / "src") not in sys.path:
        sys.path.insert(0, str(repo_root / "src"))

    ext = load_ext(args.ext_so, args.source_dir)
    report: dict = {}

    if args.kernels_only or (
        not args.model_check and not args.check_256k and not args.v3_check
        and not args.tree_only and not args.native_tree_ab
    ):
        report["kernels"] = run_kernel_checks(ext, so_path=args.ext_so)
        print(json.dumps(report["kernels"], indent=2))

    if args.model_check or args.check_256k or args.v3_check or args.tree_only or args.native_tree_ab:
        if args.model_dir is None:
            raise SystemExit("--model-dir is required for model checks")
        from quantlab.methods.exl3.optimizations import configure_native
        native_options = configure_native(args.ext_so, native_smallm=True, prefill_gemm="auto", narrow_gemm=None)
        if args.model_check or args.check_256k:
            configs = []
            if args.model_check:
                configs = [
                    {"name": "baseline_fp16", "env": {"EXL3_DSPARK_COMPACT": "0"}},
                    {"name": "compact_q4_g32", "env": {"EXL3_DSPARK_COMPACT": "1", "EXL3_DSPARK_Q4_GROUP": "32"}},
                    {"name": "compact_q4_g64", "env": {"EXL3_DSPARK_COMPACT": "1", "EXL3_DSPARK_Q4_GROUP": "64"}},
                ]
            report["model"] = run_model_ab(
                args.model_dir, configs, check_256k=args.check_256k, native_options=native_options
            )
            print(json.dumps(report["model"], indent=2))
        if args.v3_check or args.tree_only:
            report["v3"] = run_v3_model_check(
                args.model_dir, native_options=native_options, tree_only=args.tree_only
            )
            print(json.dumps(report["v3"], indent=2))
        if args.native_tree_ab:
            report["native_tree_ab"] = run_native_tree_ab(
                args.model_dir, native_options=native_options
            )
            print(json.dumps(report["native_tree_ab"], indent=2))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
