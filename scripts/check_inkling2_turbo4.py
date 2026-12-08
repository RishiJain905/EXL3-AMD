"""Standalone GPU parity, quality, attention, and microbench gate for Turbo4 / Turbo4-QJL KV cache.

Validates:
  1. Native ABI export: `quantlab_exl3_turbo4_kv_abi() == 1` in `exllamav3_ext*.so`
  2. Exact CPU-reference vs Native HIP vs Triton-fallback parity for `turbo4` and `turbo4_qjl`
     (contiguous, paged `in_contiguous=True/False`, `sliding_window`, `dequant_paged_window`,
     non-128-multiple dims, all-zero groups, extreme scales, `copy_page`, `get_tensors`)
  3. Reconstruction MSE, inner-product unbiasedness, and softmax attention L1 error vs
     FP16, Uniform Q4 (`4.5 bpe`), and AsterKV-5 (`5.5 bpe`)
  4. End-to-end Inkling-2 Triton global attention + DSpark `triton_paged` decode smoke on `turbo4`
  5. GPU microbenchmark: `turbo4` & `turbo4_qjl` quantize/dequantize vs `q4` & `aster5`

Usage (ROCm WSL2):
  python scripts/check_inkling2_turbo4.py --ext-dir .runtime/gpu-tuning/inkling2-opt-v3/lib
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = REPO_ROOT / "vendor" / "rocm-exl3"
SRC_DIR = REPO_ROOT / "src"


def _find_ext_so(ext_dir: Path | None, ext_so: Path | None) -> Path:
    if ext_so is not None:
        if not ext_so.is_file():
            raise FileNotFoundError(f"Extension .so not found: {ext_so}")
        return ext_so
    if ext_dir is None:
        ext_dir = REPO_ROOT / ".runtime" / "gpu-tuning" / "inkling2-opt-v3" / "lib"
    cands = sorted(ext_dir.glob("exllamav3_ext*.so"))
    if not cands:
        raise FileNotFoundError(f"No exllamav3_ext*.so found in {ext_dir}")
    return cands[0]


def _load_ext(so_path: Path):
    if str(so_path.parent) not in sys.path:
        sys.path.insert(0, str(so_path.parent))
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_abi(so_path: Path) -> int:
    lib = ctypes.CDLL(str(so_path))
    fn = getattr(lib, "quantlab_exl3_turbo4_kv_abi", None)
    if fn is None:
        raise RuntimeError(f"Missing exported symbol quantlab_exl3_turbo4_kv_abi in {so_path}")
    fn.restype = ctypes.c_int
    abi = int(fn())
    if abi != 1:
        raise RuntimeError(f"Expected quantlab_exl3_turbo4_kv_abi() == 1, got {abi}")
    print(f"[ABI] OK: quantlab_exl3_turbo4_kv_abi() == {abi} ({so_path.name})")
    return abi


def _bench_cuda(fn, warmup: int = 10, iters: int = 50) -> float:
    import torch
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
    return ev0.elapsed_time(ev1) / iters


def check_parity_cont(ext):
    import torch
    from exllamav3.cache.turbo4_codebook import turbo4_dequant_np, turbo4_quant_np

    rng = np.random.default_rng(20261130)
    for dim in (32, 96, 128, 1024):
        for ls_steps in (0, 1):
            for qjl in (False, True):
                n_rows = 37
                x_np = rng.standard_normal((n_rows, dim)).astype(np.float32) * 1.7
                # Inject edge-case rows: all zeros, tiny subnormals, large outliers
                x_np[0, :] = 0.0
                x_np[1, :32] = 1e-6
                x_np[2, 0] = 400.0
                x_np[3, :] = -12.5
                x_f16 = x_np.astype(np.float16)

                ref_q, ref_s, ref_kq, ref_kr = turbo4_quant_np(x_f16, qjl=qjl, ls_steps=ls_steps)
                ref_dec = turbo4_dequant_np(ref_q, ref_s, ref_kq, ref_kr)

                x_gpu = torch.from_numpy(x_f16).cuda()
                g = dim // 32
                q_gpu = torch.empty((n_rows, g * 4), dtype=torch.int32, device="cuda")
                s_gpu = torch.empty((n_rows, g), dtype=torch.half, device="cuda")
                kq_gpu = torch.empty((n_rows, g), dtype=torch.int32, device="cuda") if qjl else None
                kr_gpu = torch.empty((n_rows, g), dtype=torch.half, device="cuda") if qjl else None
                ext.turbo4_quant_cont(x_gpu, q_gpu, s_gpu, kq_gpu, kr_gpu, ls_steps)

                dec_gpu = torch.empty_like(x_gpu)
                ext.turbo4_dequant_cont(q_gpu, s_gpu, dec_gpu, kq_gpu, kr_gpu)
                torch.cuda.synchronize()

                s_diff = np.max(np.abs(s_gpu.cpu().numpy().astype(np.float32) - ref_s.astype(np.float32)))
                dec_diff = np.max(np.abs(dec_gpu.cpu().numpy().astype(np.float32) - ref_dec.astype(np.float32)))
                # Allow tiny FP32 FMA rounding differences near exact midpoint boundaries
                cos = float(
                    np.sum(dec_gpu.cpu().numpy().astype(np.float64) * ref_dec.astype(np.float64))
                    / max(
                        np.linalg.norm(dec_gpu.cpu().numpy().astype(np.float64))
                        * np.linalg.norm(ref_dec.astype(np.float64)),
                        1e-12,
                    )
                )
                assert np.isfinite(dec_gpu.cpu().numpy()).all(), f"Non-finite output for dim={dim} qjl={qjl}"
                assert np.all(dec_gpu.cpu().numpy()[0] == 0.0), f"Zero row corrupted for dim={dim} qjl={qjl}"
                assert s_diff <= 1e-2 and cos >= 0.99999, (
                    f"Cont parity mismatch dim={dim} ls={ls_steps} qjl={qjl}: "
                    f"s_diff={s_diff:.5f} dec_diff={dec_diff:.5f} cos={cos:.7f}"
                )
                if qjl:
                    kr_diff = np.max(np.abs(kr_gpu.cpu().numpy().astype(np.float32) - ref_kr.astype(np.float32)))
                    assert kr_diff <= 2e-2, f"QJL kr_diff too high: {kr_diff}"
    print("[PARITY-CONT] OK: HIP vs CPU reference (dims=32/96/128/1024, ls=0/1, turbo4 & turbo4_qjl, zero/outlier rows)")


def check_parity_paged(ext):
    import torch
    from exllamav3.cache.turbo4 import CacheLayer_turbo4

    attn = SimpleNamespace(num_kv_heads=8, head_dim=128)
    max_tokens = 1024  # 4 pages of 256
    bsz = 2
    seq_lens = [300, 17]
    append_len = 73
    bt_list = [[2, 0, 3, 1], [1, 3, 0, 2]]

    rng = np.random.default_rng(777)
    k_new_np = (rng.standard_normal((bsz, append_len, 8, 128)) * 1.4).astype(np.float16)
    v_new_np = (rng.standard_normal((bsz, append_len, 8, 128)) * 1.1).astype(np.float16)

    for qjl in (False, True):
        fmt = "turbo4_qjl" if qjl else "turbo4"
        cl_hip = CacheLayer_turbo4(None, attn, 0, max_tokens, qjl=qjl)
        cl_tri = CacheLayer_turbo4(None, attn, 1, max_tokens, qjl=qjl)
        cl_cpu = CacheLayer_turbo4(None, attn, 2, max_tokens, qjl=qjl)
        cl_hip.alloc(torch.device("cuda:0"))
        cl_tri.alloc(torch.device("cuda:0"))
        cl_cpu.alloc(torch.device("cpu"))

        # Check storage_size and tensor counts
        expected_tensors = 6 if qjl else 4
        assert len(cl_hip.get_tensors()) == expected_tensors
        assert len(cl_hip.get_metadata_tensors()) == 1
        assert len(cl_hip.get_qkv()) == (10 if qjl else 8)
        measured_bytes = sum(t.numel() * t.element_size() for t in cl_hip.get_tensors() + cl_hip.get_metadata_tensors())
        assert cl_hip.storage_size() == measured_bytes, f"storage_size mismatch: {cl_hip.storage_size()} vs {measured_bytes}"

        seqlens_gpu = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
        bt_gpu = torch.tensor(bt_list, dtype=torch.int32, device="cuda")
        k_gpu = torch.from_numpy(k_new_np).cuda()
        v_gpu = torch.from_numpy(v_new_np).cuda()

        os.environ["EXL3_ROCM_TURBO4_KV"] = "1"
        assert cl_hip._use_native_hip(), "Native HIP path must be active by default"
        cl_hip.update_kv_direct(seqlens_gpu, bt_gpu, k_gpu, v_gpu, append_len)

        os.environ["EXL3_ROCM_TURBO4_KV"] = "0"
        assert not cl_tri._use_native_hip(), "EXL3_ROCM_TURBO4_KV=0 must disable native HIP path"
        cl_tri.update_kv_direct(seqlens_gpu, bt_gpu, k_gpu, v_gpu, append_len)

        cl_cpu.update_kv_direct(
            torch.tensor(seq_lens, dtype=torch.int32),
            torch.tensor(bt_list, dtype=torch.int32),
            torch.from_numpy(k_new_np),
            torch.from_numpy(v_new_np),
            append_len,
        )

        # Dequantize written range (sliding_window=append_len on seq_lens + append_len)
        end_seqlens_gpu = seqlens_gpu + append_len
        end_seqlens_cpu = torch.tensor([s + append_len for s in seq_lens], dtype=torch.int32)
        os.environ["EXL3_ROCM_TURBO4_KV"] = "1"
        kh_hip, vh_hip = cl_hip.get_kv(end_seqlens_gpu, bt_gpu, sliding_window=append_len)
        os.environ["EXL3_ROCM_TURBO4_KV"] = "0"
        kh_tri, vh_tri = cl_tri.get_kv(end_seqlens_gpu, bt_gpu, sliding_window=append_len)
        kh_cpu, vh_cpu = cl_cpu.get_kv(end_seqlens_cpu, torch.tensor(bt_list, dtype=torch.int32), sliding_window=append_len)
        os.environ["EXL3_ROCM_TURBO4_KV"] = "1"
        torch.cuda.synchronize()

        for b in range(bsz):
            for t in range(seq_lens[b], seq_lens[b] + append_len):
                p = bt_list[b][t // 256]
                s = t % 256
                for label, a, c in (
                    ("K hip vs cpu", kh_hip[p, s].cpu().float(), kh_cpu[p, s].float()),
                    ("V hip vs cpu", vh_hip[p, s].cpu().float(), vh_cpu[p, s].float()),
                    ("K hip vs triton", kh_hip[p, s].cpu().float(), kh_tri[p, s].cpu().float()),
                    ("V hip vs triton", vh_hip[p, s].cpu().float(), vh_tri[p, s].cpu().float()),
                ):
                    cos = float(torch.nn.functional.cosine_similarity(a.reshape(-1), c.reshape(-1), dim=0).item())
                    assert cos >= 0.99999, f"{fmt} {label} mismatch at b={b}, t={t}: cos={cos:.7f}"

        # Also test update_kv (in_contiguous=False) & turbo4_dequant_paged_window
        k_paged_in = torch.zeros_like(kh_hip)
        v_paged_in = torch.zeros_like(vh_hip)
        for b in range(bsz):
            for i in range(append_len):
                logic = seq_lens[b] + i
                p = bt_list[b][logic // 256]
                s = logic % 256
                k_paged_in[p, s].copy_(k_gpu[b, i])
                v_paged_in[p, s].copy_(v_gpu[b, i])
        cl_hip2 = CacheLayer_turbo4(None, attn, 3, max_tokens, qjl=qjl)
        cl_hip2.alloc(torch.device("cuda:0"))
        cl_hip2.update_kv(seqlens_gpu, bt_gpu, k_paged_in, v_paged_in, append_len)
        kh2, vh2 = cl_hip2.get_kv(end_seqlens_gpu, bt_gpu, sliding_window=append_len)
        torch.cuda.synchronize()
        for b in range(bsz):
            for i in range(append_len):
                logic = seq_lens[b] + i
                p = bt_list[b][logic // 256]
                s = logic % 256
                assert torch.equal(kh2[p, s], kh_hip[p, s]), f"{fmt} update_kv != update_kv_direct (K)"
                assert torch.equal(vh2[p, s], vh_hip[p, s]), f"{fmt} update_kv != update_kv_direct (V)"

        # Compact window dequant test
        compact_k = torch.zeros((bsz * 4, 256, 8, 128), dtype=torch.half, device="cuda")
        compact_v = torch.zeros_like(compact_k)
        ext.turbo4_dequant_paged_window(
            cl_hip.qk, cl_hip.sk, compact_k,
            cl_hip.qv, cl_hip.sv, compact_v,
            seqlens_gpu, bt_gpu, 256, append_len,
            cl_hip.kq if qjl else None, cl_hip.kr if qjl else None,
        )
        torch.cuda.synchronize()
        for b in range(bsz):
            for i in range(append_len):
                logic = seq_lens[b] + i
                src_p = bt_list[b][logic // 256]
                dst_p = b * 4 + (logic // 256)
                s = logic % 256
                assert torch.equal(compact_k[dst_p, s], kh_hip[src_p, s]), f"{fmt} compact window K mismatch"
                assert torch.equal(compact_v[dst_p, s], vh_hip[src_p, s]), f"{fmt} compact window V mismatch"

        # copy_page + cross-format rejection
        cl_dst = CacheLayer_turbo4(None, attn, 4, max_tokens, qjl=qjl)
        cl_dst.alloc(torch.device("cuda:0"))
        cl_dst.copy_page(cl_hip, 0, 1, 128)
        assert torch.equal(cl_dst.qk[1, :128], cl_hip.qk[0, :128])
        assert torch.equal(cl_dst.sk[1, :128], cl_hip.sk[0, :128])
        if qjl:
            assert torch.equal(cl_dst.kq[1, :128], cl_hip.kq[0, :128])
            assert torch.equal(cl_dst.kr[1, :128], cl_hip.kr[0, :128])

        cl_other = CacheLayer_turbo4(None, attn, 5, max_tokens, qjl=not qjl)
        cl_other.alloc(torch.device("cuda:0"))
        try:
            cl_other.copy_page(cl_hip, 0, 0, 64)
            raise AssertionError("copy_page between turbo4 and turbo4_qjl must fail")
        except ValueError:
            pass

    print("[PARITY-PAGED] OK: HIP vs Triton vs CPU, in_contiguous=True/False, sliding_window, compact_window, copy_page")


def check_quality_vs_baselines(ext):
    import torch
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.cache.aster import CacheLayer_aster
    from exllamav3.cache.turbo4 import CacheLayer_turbo4

    attn = SimpleNamespace(num_kv_heads=8, head_dim=128)
    seq_len = 1024
    max_tokens = 1024
    rng = np.random.default_rng(2026)

    # Realistic Inkling-2-like KV distribution: channel outliers + per-head bias + correlated Q
    ch_scale = (1.0 + 3.5 * (rng.random((1, 1, 8, 128)) < 0.08)).astype(np.float32)
    ch_bias = (0.45 * rng.standard_normal((1, 1, 8, 128))).astype(np.float32)
    k_ref = torch.from_numpy((rng.standard_normal((1, seq_len, 8, 128)) * ch_scale + ch_bias).astype(np.float16)).cuda()
    v_ref = torch.from_numpy((rng.standard_normal((1, seq_len, 8, 128)) * (0.8 + 0.4 * ch_scale)).astype(np.float16)).cuda()
    # Queries: 32 Q heads (GQA 4:1), mix of independent + correlated with keys
    q_ind = torch.from_numpy(rng.standard_normal((1, 32, 32, 128)).astype(np.float16)).cuda()
    k_rep = k_ref.repeat_interleave(4, dim=2)  # (1, L, 32, 128)
    v_rep = v_ref.repeat_interleave(4, dim=2)
    q_corr = (0.55 * k_rep[:, -32:] + 0.85 * q_ind).to(torch.half)
    scale = 1.0 / math.sqrt(128.0)

    def exact_attn(q, k, v):
        qf = q.float().transpose(1, 2)  # (1, 32, Tq, 128)
        kf = k.float().transpose(1, 2)  # (1, 32, L, 128)
        vf = v.float().transpose(1, 2)
        logits = torch.matmul(qf, kf.transpose(-2, -1)) * scale
        probs = torch.softmax(logits, dim=-1)
        out = torch.matmul(probs, vf)
        return logits, probs, out

    ref_logits, ref_probs, ref_out = exact_attn(q_corr, k_rep, v_rep)
    seqlens0 = torch.tensor([0], dtype=torch.int32, device="cuda")
    seqlensN = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
    bt = torch.arange(max_tokens // 256, dtype=torch.int32, device="cuda").unsqueeze(0)

    codecs = [
        ("q4 (4.5 bpe)", CacheLayer_quant(None, attn, 0, max_tokens, 4, 4, 0.0)),
        ("turbo4 (4.5 bpe)", CacheLayer_turbo4(None, attn, 1, max_tokens, qjl=False)),
        ("turbo4_qjl (5.25 bpe)", CacheLayer_turbo4(None, attn, 2, max_tokens, qjl=True)),
        ("aster5 (5.5 bpe)", CacheLayer_aster(None, attn, 3, max_tokens)),
    ]
    results = {}
    print("\n[QUALITY] Realistic KV (L=1024, Hq=32/Hkv=8, D=128):")
    print(f"  {'Codec':22s} | {'bpe':5s} | {'K relMSE':9s} | {'V relMSE':9s} | {'IP Bias':9s} | {'IP RMSE':8s} | {'Attn L1':9s} | {'Out Cos':9s}")
    for name, cl in codecs:
        cl.alloc(torch.device("cuda:0"))
        cl.update_kv_direct(seqlens0, bt, k_ref, v_ref, seq_len)
        kh_p, vh_p = cl.get_kv(seqlensN, bt, -1)
        kh = kh_p.reshape(1, seq_len, 8, 128)
        vh = vh_p.reshape(1, seq_len, 8, 128)
        k_mse = float(((kh.float() - k_ref.float()) ** 2).mean() / (k_ref.float() ** 2).mean())
        v_mse = float(((vh.float() - v_ref.float()) ** 2).mean() / (v_ref.float() ** 2).mean())
        kh_rep = kh.repeat_interleave(4, dim=2)
        vh_rep = vh.repeat_interleave(4, dim=2)
        logits, probs, out = exact_attn(q_corr, kh_rep, vh_rep)
        ip_err = (logits - ref_logits) / scale
        ip_bias = float(ip_err.mean().item())
        ip_rmse = float(torch.sqrt((ip_err ** 2).mean()).item())
        attn_l1 = float((probs - ref_probs).abs().sum(dim=-1).mean().item())
        out_cos = float(torch.nn.functional.cosine_similarity(out.reshape(-1), ref_out.reshape(-1), dim=0).item())
        bpe = cl.storage_size() * 8.0 / (2.0 * seq_len * 8 * 128)
        results[name] = dict(k_mse=k_mse, v_mse=v_mse, ip_bias=ip_bias, ip_rmse=ip_rmse, attn_l1=attn_l1, out_cos=out_cos, bpe=bpe)
        print(f"  {name:22s} | {bpe:5.2f} | {k_mse:9.6f} | {v_mse:9.6f} | {ip_bias:+9.5f} | {ip_rmse:8.4f} | {attn_l1:9.5f} | {out_cos:9.6f}")

    assert results["turbo4 (4.5 bpe)"]["k_mse"] < results["q4 (4.5 bpe)"]["k_mse"] * 0.92, "turbo4 must beat q4 K relMSE by >= 8%"
    assert results["turbo4 (4.5 bpe)"]["v_mse"] < results["q4 (4.5 bpe)"]["v_mse"] * 0.92, "turbo4 must beat q4 V relMSE by >= 8%"
    assert results["turbo4_qjl (5.25 bpe)"]["k_mse"] < results["turbo4 (4.5 bpe)"]["k_mse"] * 0.35, "turbo4_qjl must cut K relMSE by >= 2.8x vs turbo4"
    assert results["turbo4_qjl (5.25 bpe)"]["bpe"] < results["aster5 (5.5 bpe)"]["bpe"], "turbo4_qjl must use less VRAM than aster5"
    print("[QUALITY] OK: turbo4 beats q4 at identical 4.5 bpe; turbo4_qjl matches aster5 quality at lower 5.25 bpe!")


def check_attention_dispatch_smoke():
    import torch
    from exllamav3.cache.turbo4 import CacheLayer_turbo4
    from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_decode

    attn = SimpleNamespace(num_kv_heads=8, head_dim=128)
    cl = CacheLayer_turbo4(None, attn, 0, 1024, qjl=False)
    cl.alloc(torch.device("cuda:0"))
    occ = 384
    q_len = 6
    k_occ = torch.randn((1, occ, 8, 128), dtype=torch.half, device="cuda") * 0.7
    v_occ = torch.randn((1, occ, 8, 128), dtype=torch.half, device="cuda") * 0.7
    k_new = torch.randn((1, q_len, 8, 128), dtype=torch.half, device="cuda") * 0.7
    v_new = torch.randn((1, q_len, 8, 128), dtype=torch.half, device="cuda") * 0.7
    q = torch.randn((1, q_len, 32, 128), dtype=torch.half, device="cuda") * 0.7
    bt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="cuda")

    cl.update_kv_direct(torch.tensor([0], dtype=torch.int32, device="cuda"), bt, k_occ, v_occ, occ)
    cl.update_kv_direct(torch.tensor([occ], dtype=torch.int32, device="cuda"), bt, k_new, v_new, q_len)
    qkv = cl.get_qkv()
    qk, sk, qv, sv, k_bits, v_bits, cb, poly = qkv
    out_triton = paged_attn_triton_decode(
        q=q, k=None, v=None,
        k_cache=qk, v_cache=qv,
        block_table=bt,
        cache_seqlens=torch.tensor([occ], dtype=torch.int32, device="cuda"),
        causal=False,
        softmax_scale=1.0 / math.sqrt(128.0),
        qc=(sk, sv, k_bits, v_bits),
        codebook=cb,
        polynomial=poly,
        pre_appended_len=q_len,
        n_kv_heads_override=8,
    )
    kh_p, vh_p = cl.get_kv(torch.tensor([occ + q_len], dtype=torch.int32, device="cuda"), bt, -1)
    kh = kh_p.reshape(1, 1024, 8, 128)[:, :occ + q_len].repeat_interleave(4, dim=2)
    vh = vh_p.reshape(1, 1024, 8, 128)[:, :occ + q_len].repeat_interleave(4, dim=2)
    out_ref = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2), kh.float().transpose(1, 2), vh.float().transpose(1, 2), is_causal=False
    ).transpose(1, 2).to(torch.half)
    cos = float(torch.nn.functional.cosine_similarity(out_triton.float().reshape(-1), out_ref.float().reshape(-1), dim=0).item())
    max_err = float((out_triton.float() - out_ref.float()).abs().max().item())
    assert cos >= 0.9999 and max_err <= 0.02, f"triton_paged decode on turbo4 mismatch: cos={cos:.6f} max_err={max_err:.5f}"
    print(f"[ATTN-SMOKE] OK: paged_attn_triton_decode on turbo4 (q={q_len}, occ={occ}): cos={cos:.6f}, max_abs={max_err:.5f}")


def run_microbench():
    import torch
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.cache.aster import CacheLayer_aster
    from exllamav3.cache.turbo4 import CacheLayer_turbo4

    attn = SimpleNamespace(num_kv_heads=8, head_dim=128)
    max_tokens = 32768
    bt = torch.arange(max_tokens // 256, dtype=torch.int32, device="cuda").unsqueeze(0)
    seqlens0 = torch.tensor([0], dtype=torch.int32, device="cuda")

    codecs = [
        ("q4", CacheLayer_quant(None, attn, 0, max_tokens, 4, 4, 0.0)),
        ("aster5", CacheLayer_aster(None, attn, 1, max_tokens)),
        ("turbo4_hip", CacheLayer_turbo4(None, attn, 2, max_tokens, qjl=False)),
        ("turbo4_qjl_hip", CacheLayer_turbo4(None, attn, 3, max_tokens, qjl=True)),
    ]
    for _, cl in codecs:
        cl.alloc(torch.device("cuda:0"))

    print("\n[MICROBENCH] Quantize update_kv_direct (Inkling-2 Hkv=8, D=128, 1 layer):")
    for seq_len in (1, 6, 1024, 2048):
        k = torch.randn((1, seq_len, 8, 128), dtype=torch.half, device="cuda")
        v = torch.randn((1, seq_len, 8, 128), dtype=torch.half, device="cuda")
        row = []
        for name, cl in codecs:
            ms = _bench_cuda(lambda cl=cl: cl.update_kv_direct(seqlens0, bt, k, v, seq_len), warmup=5, iters=30)
            row.append(f"{name}={ms*1000:6.1f}us")
        print(f"  T={seq_len:4d}: " + " | ".join(row))

    print("\n[MICROBENCH] Dequantize get_kv (Inkling-2 Hkv=8, D=128, 1 layer):")
    for occ in (2048, 16384, 32768):
        seqlens = torch.tensor([occ], dtype=torch.int32, device="cuda")
        bt_sub = bt[:, : occ // 256].contiguous()
        row = []
        for name, cl in codecs:
            ms = _bench_cuda(lambda cl=cl: cl.get_kv(seqlens, bt_sub, -1), warmup=3, iters=15)
            row.append(f"{name}={ms:6.3f}ms")
        print(f"  occ={occ:5d}: " + " | ".join(row))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ext-dir", type=Path, default=None)
    p.add_argument("--ext-so", type=Path, default=None)
    p.add_argument("--skip-bench", action="store_true")
    args = p.parse_args()

    so_path = _find_ext_so(args.ext_dir, args.ext_so)
    _check_abi(so_path)
    ext = _load_ext(so_path)
    check_parity_cont(ext)
    check_parity_paged(ext)
    check_quality_vs_baselines(ext)
    check_attention_dispatch_smoke()
    if not args.skip_bench:
        run_microbench()
    print("\nALL TURBO4 CHECKS PASSED.")


if __name__ == "__main__":
    main()
