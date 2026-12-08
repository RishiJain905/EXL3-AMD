#!/usr/bin/env python3
"""Standalone parity and microbenchmark harness for RDNA3 Grouped-MoE Prefill WMMA
and Deduplicated Small-M Decode MoE (`exl3_moe_grouped_prefill`, `exl3_moe_grouped_decode_smallm`).

Run inside WSL `EXL3-Runtime` against a built extension directory (e.g.
`.runtime/gpu-tuning/inkling2-opt-v2/lib`) once the GPU is free:

    python scripts/check_inkling2_moe_prefill.py --ext-dir .runtime/gpu-tuning/inkling2-opt-v2/lib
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor" / "rocm-exl3")]

from quantlab.methods.exl3.oracle import reconstruct as oracle_reconstruct


MOE_ACT_SILU = 0
MOE_ACT_GELU = 1
MOE_ACT_RELU2_NOGATE = 2
MOE_ACT_SILU_SOFTCAP = 3


def load_extension(ext_dir: Path):
    matches = sorted(ext_dir.glob("exllamav3_ext*.so"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 exllamav3_ext*.so in {ext_dir}, found {matches}")
    so_path = matches[0]
    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = ext
    spec.loader.exec_module(ext)

    # Verify exported C ABI capability probes.
    lib = ctypes.CDLL(str(so_path))
    abi_fn = lib.quantlab_exl3_grouped_moe_abi
    abi_fn.argtypes = []
    abi_fn.restype = ctypes.c_int
    abi = int(abi_fn())
    if abi != 1:
        raise RuntimeError(f"Unexpected quantlab_exl3_grouped_moe_abi={abi}, expected 1")
    v3_abi = 0
    if hasattr(lib, "quantlab_exl3_grouped_moe_v3_abi"):
        v3_fn = lib.quantlab_exl3_grouped_moe_v3_abi
        v3_fn.argtypes = []
        v3_fn.restype = ctypes.c_int
        v3_abi = int(v3_fn())
    v4_abi = 0
    if hasattr(lib, "quantlab_exl3_grouped_moe_decode_v4_abi"):
        v4_fn = lib.quantlab_exl3_grouped_moe_decode_v4_abi
        v4_fn.argtypes = []
        v4_fn.restype = ctypes.c_int
        v4_abi = int(v4_fn())
    return ext, so_path, abi, v3_abi, v4_abi


def _fp32_act(g, u, act_fn: int, act_limit: float, act_up_limit: float):
    import torch
    import torch.nn.functional as F

    if act_fn == MOE_ACT_SILU_SOFTCAP:
        sig = torch.sigmoid(g)
        gc = act_limit * torch.tanh(g / act_limit) if act_limit > 0.0 else g
        uc = act_up_limit * torch.tanh(u / act_up_limit) if act_up_limit > 0.0 else u
        out = gc * sig * uc
    elif act_fn == MOE_ACT_SILU:
        ag = F.silu(g)
        if act_limit != 0.0:
            u = u.clamp(-act_limit, act_limit)
            ag = ag.clamp(max=act_limit)
        out = ag * u
    elif act_fn == MOE_ACT_GELU:
        ag = F.gelu(g, approximate="tanh")
        if act_limit != 0.0:
            u = u.clamp(-act_limit, act_limit)
            ag = ag.clamp(max=act_limit)
        out = ag * u
    elif act_fn == MOE_ACT_RELU2_NOGATE:
        ag = F.relu(u)
        if act_limit != 0.0:
            u = u.clamp(-act_limit, act_limit)
            ag = ag.clamp(max=act_limit)
        out = ag * u
    else:
        raise ValueError(f"Unknown act_fn={act_fn}")
    return out.clamp(-65504.0, 65504.0)


class SyntheticMoEFixture:
    """Synthetic EXL3 MoE layer with pointer tables + optional FP32 reference weights."""

    def __init__(
        self,
        torch,
        ext,
        rng: np.random.Generator,
        *,
        E: int,
        H: int,
        I: int,
        K_gate: int,
        K_up: int,
        K_down: int,
        cb_gate: int,
        cb_up: int,
        cb_down: int,
        build_ref: bool = True,
        use_cpu_oracle: bool = False,
    ):
        self.E = E
        self.H = H
        self.I = I
        self.K_gate, self.K_up, self.K_down = K_gate, K_up, K_down
        self.cb_gate, self.cb_up, self.cb_down = cb_gate, cb_up, cb_down
        self.gate_mcg, self.gate_mul1 = (cb_gate == 1), (cb_gate == 2)
        self.up_mcg, self.up_mul1 = (cb_up == 1), (cb_up == 2)
        self.down_mcg, self.down_mul1 = (cb_down == 1), (cb_down == 2)

        self._keepalive = []
        self.ref_g = []
        self.ref_u = []
        self.ref_d = []

        def _make_proj(in_dim, out_dim, K, cb, scale_mag):
            trellis_list, suh_list, svh_list, ref_list = [], [], [], []
            mcg, mul1 = (cb == 1), (cb == 2)
            for _ in range(E):
                t_np = rng.integers(-32768, 32768, (in_dim // 16, out_dim // 16, 16 * K), dtype=np.int16)
                su_np = rng.choice([-scale_mag, scale_mag], in_dim).astype(np.float16)
                sv_np = rng.choice([-scale_mag, scale_mag], out_dim).astype(np.float16)
                t_gpu = torch.from_numpy(t_np).cuda()
                su_gpu = torch.from_numpy(su_np).cuda()
                sv_gpu = torch.from_numpy(sv_np).cuda()
                trellis_list.append(t_gpu)
                suh_list.append(su_gpu)
                svh_list.append(sv_gpu)
                if build_ref:
                    if use_cpu_oracle and cb in (0, 2) and K in (2, 3, 4, 5, 6):
                        w = oracle_reconstruct(t_np, K, su_np, sv_np, codebook=cb)
                        ref_list.append(torch.from_numpy(w).cuda())
                    else:
                        w_fp16 = torch.empty((in_dim, out_dim), dtype=torch.half, device="cuda")
                        ext.reconstruct_had_slice(w_fp16, t_gpu, su_gpu, sv_gpu, K, mcg, mul1, 0)
                        ref_list.append(w_fp16.float())
            self._keepalive.extend(trellis_list + suh_list + svh_list)
            ptrs_t = torch.tensor([x.data_ptr() for x in trellis_list], dtype=torch.long, device="cuda")
            ptrs_su = torch.tensor([x.data_ptr() for x in suh_list], dtype=torch.long, device="cuda")
            ptrs_sv = torch.tensor([x.data_ptr() for x in svh_list], dtype=torch.long, device="cuda")
            return ptrs_t, ptrs_su, ptrs_sv, ref_list

        # Scale factors chosen so intermediate activations stay realistic without saturating FP16.
        s_gu = 1.0 / math.sqrt(math.sqrt(H)) * 0.35
        s_d = 1.0 / math.sqrt(math.sqrt(I)) * 0.35
        self.g_t, self.g_su, self.g_sv, self.ref_g = _make_proj(H, I, K_gate, cb_gate, s_gu)
        self.u_t, self.u_su, self.u_sv, self.ref_u = _make_proj(H, I, K_up, cb_up, s_gu)
        self.d_t, self.d_su, self.d_sv, self.ref_d = _make_proj(I, H, K_down, cb_down, s_d)

    def ref_forward(
        self,
        torch,
        x_fp16,
        selected_experts,
        routing_weights,
        *,
        routing_first: int,
        act_fn: int,
        act_limit: float,
        act_up_limit: float,
    ):
        bsz, H = x_fp16.shape
        out = torch.zeros((bsz, H), dtype=torch.float32, device=x_fp16.device)
        xf = x_fp16.float()
        sel_cpu = selected_experts.cpu().numpy()
        w_f32 = routing_weights.float()
        gated = act_fn != MOE_ACT_RELU2_NOGATE

        for e in range(self.E):
            global_e = routing_first + e
            toks, ks = np.where(sel_cpu == global_e)
            if len(toks) == 0:
                continue
            tok_t = torch.from_numpy(toks.astype(np.int64)).cuda()
            k_t = torch.from_numpy(ks.astype(np.int64)).cuda()
            xe = xf.index_select(0, tok_t)
            u = xe @ self.ref_u[e]
            g = (xe @ self.ref_g[e]) if gated else u
            a = _fp32_act(g, u, act_fn, act_limit, act_up_limit)
            d = a @ self.ref_d[e]
            we = w_f32[tok_t, k_t].unsqueeze(1)
            out.index_add_(0, tok_t, d * we)
        return out

    def call_grouped_prefill(
        self, ext, x, out, sel, rw, *, routing_first, act_fn, act_limit, act_up_limit
    ):
        ext.exl3_moe_grouped_prefill(
            x, out, sel, rw,
            self.H, self.I, routing_first,
            act_fn, self.K_gate, self.K_up, self.K_down,
            self.g_t, self.g_su, self.g_sv,
            self.u_t, self.u_su, self.u_sv,
            self.d_t, self.d_su, self.d_sv,
            self.gate_mcg, self.gate_mul1,
            self.up_mcg, self.up_mul1,
            self.down_mcg, self.down_mul1,
            act_limit, act_up_limit,
        )

    def call_grouped_decode(
        self, ext, x, out, sel, rw, *, routing_first, act_fn, act_limit, act_up_limit
    ):
        ext.exl3_moe_grouped_decode_smallm(
            x, out, sel, rw,
            self.H, self.I, routing_first,
            act_fn, self.K_gate, self.K_up, self.K_down,
            self.g_t, self.g_su, self.g_sv,
            self.u_t, self.u_su, self.u_sv,
            self.d_t, self.d_su, self.d_sv,
            self.gate_mcg, self.gate_mul1,
            self.up_mcg, self.up_mul1,
            self.down_mcg, self.down_mul1,
            act_limit, act_up_limit,
        )

    def call_grouped_decode_routed(
        self,
        ext,
        x,
        out,
        gate_t,
        bias,
        *,
        routed_scaling_factor: float,
        routing_act: int,
        top_k: int,
        routing_first: int,
        act_fn: int,
        act_limit: float,
        act_up_limit: float,
        workspace=None,
        out_sel=None,
        out_w=None,
    ):
        ext.exl3_moe_grouped_decode_routed(
            x, out, gate_t, bias,
            routed_scaling_factor, routing_act, top_k,
            self.H, self.I, routing_first,
            act_fn, self.K_gate, self.K_up, self.K_down,
            self.g_t, self.g_su, self.g_sv,
            self.u_t, self.u_su, self.u_sv,
            self.d_t, self.d_su, self.d_sv,
            self.gate_mcg, self.gate_mul1,
            self.up_mcg, self.up_mul1,
            self.down_mcg, self.down_mul1,
            act_limit, act_up_limit,
            workspace, out_sel, out_w,
        )

    def call_old_exl3_moe(
        self, torch, ext, x, out, sel, rw, *, act_fn, act_limit, act_up_limit, bufs
    ):
        num_tokens, top_k = sel.shape
        flat_exp = sel.reshape(-1)
        flat_w = rw.reshape(-1)
        flat_tok = torch.arange(num_tokens, dtype=torch.long, device=x.device).repeat_interleave(top_k)
        order = flat_exp.argsort()
        token_sorted = flat_tok[order]
        weight_sorted = flat_w[order]
        expert_count = torch.bincount(flat_exp, minlength=self.E + 1)
        ec_list = expert_count.tolist()
        num_active = sum(1 for c in ec_list[: self.E] if 0 < c <= 128)
        overflow = sum(1 for c in ec_list[: self.E] if c > 128)
        ext.exl3_moe(
            x, out, expert_count, token_sorted, weight_sorted,
            bufs[0], bufs[1], bufs[2], bufs[3],
            act_fn, self.K_gate, self.K_up, self.K_down,
            self.g_t, self.g_su, self.g_sv,
            self.u_t, self.u_su, self.u_sv,
            self.d_t, self.d_su, self.d_sv,
            self.gate_mcg, self.gate_mul1,
            self.up_mcg, self.up_mul1,
            self.down_mcg, self.down_mul1,
            act_limit, num_active, act_up_limit,
        )
        return overflow


def _make_routing(torch, rng, bsz: int, top_k: int, E: int, mode: str = "uniform", route_scale: float = 8.0):
    if mode == "uniform":
        sel = np.stack([rng.choice(E, size=top_k, replace=False) for _ in range(bsz)], axis=0)
    elif mode == "skewed_hot":
        # Zipfian weights so top experts easily exceed 128 tokens at M=1024.
        ranks = np.arange(1, E + 1, dtype=np.float64)
        probs = 1.0 / (ranks ** 1.15)
        probs /= probs.sum()
        sel = np.stack([rng.choice(E, size=top_k, replace=False, p=probs) for _ in range(bsz)], axis=0)
    elif mode == "all_one_expert":
        # Every token selects expert 0 (plus distinct extras if top_k > 1).
        base = np.arange(top_k, dtype=np.int64)
        sel = np.broadcast_to(base, (bsz, top_k)).copy()
    elif mode == "adversarial_max_tiles":
        # Put 1 token into each of E-1 experts, rest into expert 0.
        sel = np.zeros((bsz, top_k), dtype=np.int64)
        for i in range(bsz):
            for k in range(top_k):
                idx = i * top_k + k
                if k == 0 and i < E:
                    sel[i, k] = i
                else:
                    sel[i, k] = k if k != sel[i, 0] else (top_k % E)
    elif mode == "overlap_40pct":
        # Correlated decode/verify routing (~40-50% unique-expert overlap across M tokens).
        hot_pool = rng.choice(E, size=min(E, max(top_k * 2, int(E * 0.2))), replace=False)
        sel_rows = []
        for _ in range(bsz):
            n_hot = max(1, (top_k * 3) // 4)
            chosen_hot = rng.choice(hot_pool, size=min(n_hot, len(hot_pool)), replace=False)
            rem_pool = np.setdiff1d(np.arange(E), chosen_hot)
            chosen_cold = rng.choice(rem_pool, size=top_k - len(chosen_hot), replace=False)
            row = np.concatenate([chosen_hot, chosen_cold])
            rng.shuffle(row)
            sel_rows.append(row)
        sel = np.stack(sel_rows, axis=0)
    else:
        raise ValueError(f"Unknown routing mode: {mode}")

    raw_w = rng.uniform(0.1, 1.0, size=(bsz, top_k)).astype(np.float32)
    raw_w = (raw_w / raw_w.sum(axis=-1, keepdims=True)) * route_scale
    sel_t = torch.from_numpy(sel.astype(np.int64)).cuda()
    rw_t = torch.from_numpy(raw_w.astype(np.float16)).cuda()
    return sel_t, rw_t


def _check_close(torch, name: str, got, ref, *, rel_tol: float = 0.006, cos_tol: float = 0.9998):
    assert torch.isfinite(got).all(), f"[{name}] non-finite values in output!"
    got_f = got.double()
    ref_f = ref.double()
    ref_norm = float(torch.linalg.norm(ref_f).item())
    diff_norm = float(torch.linalg.norm(got_f - ref_f).item())
    if ref_norm < 1e-12:
        assert diff_norm < 1e-6, f"[{name}] expected exact zero, got diff_norm={diff_norm}"
        return 0.0, 1.0
    rel = diff_norm / ref_norm
    cos = float(torch.nn.functional.cosine_similarity(got_f.reshape(1, -1), ref_f.reshape(1, -1)).item())
    assert rel < rel_tol and cos > cos_tol, (
        f"[{name}] PARITY FAIL: rel_l2={rel:.6f} (tol={rel_tol}), cos={cos:.6f} (tol={cos_tol}), "
        f"got_max={float(got.abs().max().item()):.6f}, ref_max={float(ref.abs().max().item()):.6f}"
    )
    return rel, cos


def run_parity(torch, ext, rng: np.random.Generator):
    print("\n=== PARITY SUITE (vs exact FP32 / CPU-oracle reference + existing exl3_moe) ===")
    passed = 0
    worst_rel = 0.0
    worst_case = ""

    def record(name, rel, cos):
        nonlocal passed, worst_rel, worst_case
        passed += 1
        if rel > worst_rel:
            worst_rel = rel
            worst_case = f"{name} (rel={rel:.5f}, cos={cos:.6f})"

    # 1. All (K, cb) combinations with CPU oracle where supported, testing ALL 3 TILE_M + decode_smallm.
    k_cb_cases = (
        [(k, 2) for k in (2, 3, 4, 5, 6, 8)]
        + [(k, 1) for k in (2, 3, 4, 5, 6, 8)]
        + [(k, 0) for k in (2, 3, 4)]
    )
    for K, cb in k_cb_cases:
        fix = SyntheticMoEFixture(
            torch, ext, rng,
            E=8, H=256, I=128,
            K_gate=K, K_up=K, K_down=K,
            cb_gate=cb, cb_up=cb, cb_down=cb,
            build_ref=True, use_cpu_oracle=(cb in (0, 2) and K in (2, 3, 4, 5, 6)),
        )
        # Test small-M (bsz=6, top_k=4 -> S=24) on BOTH prefill and decode_smallm.
        x = torch.from_numpy((rng.standard_normal((6, 256)) * 0.4).astype(np.float16)).cuda()
        sel, rw = _make_routing(torch, rng, 6, 4, 8, mode="overlap_40pct")
        ref = fix.ref_forward(
            torch, x, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )

        # Canary-guarded output buffer on non-default stream (strictly stream-ordered).
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        for tile_m in (32, 64, 128):
            os.environ["EXL3_ROCM_MOE_TILE_M"] = str(tile_m)
            with torch.cuda.stream(stream):
                buf = torch.full((6 * 256 + 64,), 19.0, dtype=torch.float32, device="cuda")
                out = buf[32:-32].view(6, 256)
                out.zero_()
                fix.call_grouped_prefill(
                    ext, x, out, sel, rw, routing_first=0,
                    act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
                )
            stream.synchronize()
            torch.cuda.current_stream().wait_stream(stream)
            assert bool((buf[:32] == 19.0).all() and (buf[-32:] == 19.0).all()), "Prefill canary overwritten!"
            rel, cos = _check_close(torch, f"prefill K={K} cb={cb} TM={tile_m}", out, ref)
            record(f"prefill K={K} cb={cb} TM={tile_m}", rel, cos)
        os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)

        with torch.cuda.stream(stream):
            buf = torch.full((6 * 256 + 64,), 19.0, dtype=torch.float32, device="cuda")
            out_d = buf[32:-32].view(6, 256)
            out_d.zero_()
            fix.call_grouped_decode(
                ext, x, out_d, sel, rw, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )
        stream.synchronize()
        torch.cuda.current_stream().wait_stream(stream)
        assert bool((buf[:32] == 19.0).all() and (buf[-32:] == 19.0).all()), "Decode canary overwritten!"
        rel, cos = _check_close(torch, f"decode K={K} cb={cb}", out_d, ref)
        record(f"decode K={K} cb={cb}", rel, cos)
    print(f"  [OK] All 15 (K, cb) combinations x (TILE_M=32/64/128 + decode_smallm) passed ({passed} checks)")

    # 2. Mixed bitwidths (K_gate != K_up != K_down) on BOTH prefill and decode_smallm.
    for (kg, ku, kd) in ((3, 4, 5), (4, 6, 4), (5, 3, 6)):
        fix = SyntheticMoEFixture(
            torch, ext, rng,
            E=8, H=256, I=256,
            K_gate=kg, K_up=ku, K_down=kd,
            cb_gate=2, cb_up=2, cb_down=2,
            build_ref=True, use_cpu_oracle=True,
        )
        x = torch.from_numpy((rng.standard_normal((8, 256)) * 0.4).astype(np.float16)).cuda()
        sel, rw = _make_routing(torch, rng, 8, 4, 8, mode="overlap_40pct")
        ref = fix.ref_forward(
            torch, x, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        out_p = torch.zeros((8, 256), dtype=torch.float32, device="cuda")
        fix.call_grouped_prefill(
            ext, x, out_p, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        rel, cos = _check_close(torch, f"mixed prefill K=({kg},{ku},{kd})", out_p, ref)
        record(f"mixed prefill K=({kg},{ku},{kd})", rel, cos)

        out_d = torch.zeros((8, 256), dtype=torch.float32, device="cuda")
        fix.call_grouped_decode(
            ext, x, out_d, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        rel, cos = _check_close(torch, f"mixed decode K=({kg},{ku},{kd})", out_d, ref)
        record(f"mixed decode K=({kg},{ku},{kd})", rel, cos)
    print(f"  [OK] Mixed bitwidth projections passed ({passed} total)")

    # 3. All activation functions (SILU, SILU+limit, GELU, RELU2_NOGATE, SILU_SOFTCAP).
    fix_act = SyntheticMoEFixture(
        torch, ext, rng,
        E=8, H=256, I=256,
        K_gate=4, K_up=4, K_down=4,
        cb_gate=2, cb_up=2, cb_down=2,
        build_ref=True, use_cpu_oracle=True,
    )
    x_act = torch.from_numpy((rng.standard_normal((16, 256)) * 0.5).astype(np.float16)).cuda()
    sel_act, rw_act = _make_routing(torch, rng, 16, 4, 8, mode="uniform")
    act_cases = [
        ("silu", MOE_ACT_SILU, 0.0, 0.0),
        ("silu_lim7", MOE_ACT_SILU, 7.0, 0.0),
        ("gelu", MOE_ACT_GELU, 0.0, 0.0),
        ("relu2_nogate", MOE_ACT_RELU2_NOGATE, 0.0, 0.0),
        ("silu_softcap", MOE_ACT_SILU_SOFTCAP, 4.0, 25.0),
    ]
    for aname, afn, alim, aulim in act_cases:
        ref = fix_act.ref_forward(
            torch, x_act, sel_act, rw_act, routing_first=0,
            act_fn=afn, act_limit=alim, act_up_limit=aulim,
        )
        out_p = torch.zeros_like(ref)
        fix_act.call_grouped_prefill(
            ext, x_act, out_p, sel_act, rw_act, routing_first=0,
            act_fn=afn, act_limit=alim, act_up_limit=aulim,
        )
        rel, cos = _check_close(torch, f"act prefill {aname}", out_p, ref)
        record(f"act prefill {aname}", rel, cos)

        out_d = torch.zeros_like(ref)
        fix_act.call_grouped_decode(
            ext, x_act, out_d, sel_act, rw_act, routing_first=0,
            act_fn=afn, act_limit=alim, act_up_limit=aulim,
        )
        rel, cos = _check_close(torch, f"act decode {aname}", out_d, ref)
        record(f"act decode {aname}", rel, cos)
    print(f"  [OK] All 5 activation configs passed ({passed} total)")

    # 4. Boundary batch sizes, hot experts > 128 tokens, adversarial tiles, and sharding.
    fix_b = SyntheticMoEFixture(
        torch, ext, rng,
        E=16, H=384, I=256,
        K_gate=4, K_up=4, K_down=4,
        cb_gate=2, cb_up=2, cb_down=2,
        build_ref=True, use_cpu_oracle=False,
    )
    boundary_tests = [
        (1, 4, "uniform", None),
        (2, 8, "overlap_40pct", None),
        (4, 8, "overlap_40pct", None),
        (6, 8, "overlap_40pct", None),
        (8, 8, "overlap_40pct", None),
        (10, 8, "overlap_40pct", None),
        (12, 8, "overlap_40pct", None),
        (12, 8, "all_one_expert", None),   # cnt=12 > 8 rows/expert on decode_smallm!
        (9, 8, "uniform", 32),
        (15, 4, "uniform", 32),
        (16, 4, "uniform", 32),
        (17, 4, "uniform", 32),
        (31, 4, "uniform", 32),
        (32, 4, "uniform", 32),
        (33, 4, "uniform", 32),
        (49, 8, "skewed_hot", 32),
        (63, 4, "uniform", 64),
        (64, 4, "uniform", 64),
        (65, 4, "uniform", 64),
        (127, 4, "uniform", 128),
        (128, 4, "uniform", 128),
        (129, 4, "uniform", 128),
        (256, 8, "skewed_hot", 64),
        (300, 4, "all_one_expert", 32),   # 300 tokens on 1 hot expert!
        (300, 4, "all_one_expert", 64),   # 300 tokens on 1 hot expert!
        (300, 4, "all_one_expert", 128),  # 300 tokens on 1 hot expert!
        (512, 8, "adversarial_max_tiles", 64),
        (1024, 4, "skewed_hot", 128),     # Hot experts >> 128 tokens!
    ]
    for bsz, top_k, rmode, force_tm in boundary_tests:
        if force_tm is not None:
            os.environ["EXL3_ROCM_MOE_TILE_M"] = str(force_tm)
        else:
            os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
        x = torch.from_numpy((rng.standard_normal((bsz, 384)) * 0.4).astype(np.float16)).cuda()
        sel, rw = _make_routing(torch, rng, bsz, top_k, 16, mode=rmode)
        ref = fix_b.ref_forward(
            torch, x, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        out_p = torch.zeros_like(ref)
        fix_b.call_grouped_prefill(
            ext, x, out_p, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        rel, cos = _check_close(torch, f"boundary prefill M={bsz} {rmode} TM={force_tm}", out_p, ref)
        record(f"boundary prefill M={bsz} {rmode} TM={force_tm}", rel, cos)

        if bsz * top_k <= 128:
            out_d = torch.zeros_like(ref)
            fix_b.call_grouped_decode(
                ext, x, out_d, sel, rw, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )
            rel, cos = _check_close(torch, f"boundary decode M={bsz} {rmode}", out_d, ref)
            record(f"boundary decode M={bsz} {rmode}", rel, cos)
    os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
    print(f"  [OK] Boundary M=1..1024, hot-expert >128, and adversarial tile tests passed ({passed} total)")

    # 5. Sharded / CPU-split routing (routing_first > 0 and 0-local-active edge case).
    x_s = torch.from_numpy((rng.standard_normal((12, 384)) * 0.4).astype(np.float16)).cuda()
    sel_partial = torch.randint(0, 32, (12, 6), dtype=torch.long, device="cuda")
    rw_s = torch.full((12, 6), 1.0, dtype=torch.half, device="cuda")
    ref_partial = fix_b.ref_forward(
        torch, x_s, sel_partial, rw_s, routing_first=8,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    out_sp = torch.zeros_like(ref_partial)
    fix_b.call_grouped_prefill(
        ext, x_s, out_sp, sel_partial, rw_s, routing_first=8,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    rel, cos = _check_close(torch, "sharded prefill partial", out_sp, ref_partial)
    record("sharded prefill partial", rel, cos)

    out_sd = torch.zeros_like(ref_partial)
    fix_b.call_grouped_decode(
        ext, x_s, out_sd, sel_partial, rw_s, routing_first=8,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    rel, cos = _check_close(torch, "sharded decode partial", out_sd, ref_partial)
    record("sharded decode partial", rel, cos)

    # Zero local experts hit (all indices outside [routing_first, routing_first + E))
    sel_none = torch.zeros((8, 4), dtype=torch.long, device="cuda")
    rw_none = torch.ones((8, 4), dtype=torch.half, device="cuda")
    x_none = x_s[:8]
    ref_zero = torch.zeros((8, 384), dtype=torch.float32, device="cuda")
    out_zp = torch.zeros_like(ref_zero)
    fix_b.call_grouped_prefill(
        ext, x_none, out_zp, sel_none, rw_none, routing_first=10,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    _check_close(torch, "sharded prefill zero-active", out_zp, ref_zero)
    record("sharded prefill zero-active", 0.0, 1.0)
    out_zd = torch.zeros_like(ref_zero)
    fix_b.call_grouped_decode(
        ext, x_none, out_zd, sel_none, rw_none, routing_first=10,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    _check_close(torch, "sharded decode zero-active", out_zd, ref_zero)
    record("sharded decode zero-active", 0.0, 1.0)

    # 6. Cross-check against existing ext.exl3_moe on Inkling-2-Mini geometry (H=2304, I=1152, E=128, top_k=8).
    fix_ink = SyntheticMoEFixture(
        torch, ext, rng,
        E=128, H=2304, I=1152,
        K_gate=4, K_up=4, K_down=4,
        cb_gate=2, cb_up=2, cb_down=2,
        build_ref=False,
    )
    C = ext.exl3_moe_max_concurrency(0)
    old_bufs = (
        torch.empty((C, 128, 2304), dtype=torch.half, device="cuda"),
        torch.empty((C, 128, 2304), dtype=torch.half, device="cuda"),
        torch.empty((C, 128, 1152), dtype=torch.half, device="cuda"),
        torch.empty((C, 128, 1152), dtype=torch.half, device="cuda"),
    )
    x_ink = torch.from_numpy((rng.standard_normal((256, 2304)) * 0.3).astype(np.float16)).cuda()
    sel_ink, rw_ink = _make_routing(torch, rng, 256, 8, 128, mode="uniform")
    out_old = torch.zeros((256, 2304), dtype=torch.float32, device="cuda")
    overflow = fix_ink.call_old_exl3_moe(
        torch, ext, x_ink, out_old, sel_ink, rw_ink,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0, bufs=old_bufs,
    )
    assert overflow == 0, f"Expected 0 overflow experts on uniform M=256, got {overflow}"
    for tm in (32, 64, 128):
        os.environ["EXL3_ROCM_MOE_TILE_M"] = str(tm)
        out_new = torch.zeros((256, 2304), dtype=torch.float32, device="cuda")
        fix_ink.call_grouped_prefill(
            ext, x_ink, out_new, sel_ink, rw_ink, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        rel, cos = _check_close(torch, f"Inkling2 H=2304 I=1152 E=128 vs old exl3_moe TM={tm}", out_new, out_old)
        record(f"Inkling2 vs old exl3_moe TM={tm}", rel, cos)
    os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)

    # Also cross-check Inkling-2-Mini decode M=6 against old exl3_moe!
    x_dec = x_ink[:6].contiguous()
    sel_dec, rw_dec = _make_routing(torch, rng, 6, 8, 128, mode="overlap_40pct")
    out_dec_old = torch.zeros((6, 2304), dtype=torch.float32, device="cuda")
    fix_ink.call_old_exl3_moe(
        torch, ext, x_dec, out_dec_old, sel_dec, rw_dec,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0, bufs=old_bufs,
    )
    out_dec_new = torch.zeros((6, 2304), dtype=torch.float32, device="cuda")
    fix_ink.call_grouped_decode(
        ext, x_dec, out_dec_new, sel_dec, rw_dec, routing_first=0,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    rel, cos = _check_close(torch, "Inkling2 decode M=6 vs old exl3_moe", out_dec_new, out_dec_old)
    record("Inkling2 decode M=6 vs old exl3_moe", rel, cos)

    # 7. Track B.1 MoE Prefill v3 parity at M=2048 & M=4096 (TM64/TM128 + bounded scratch sub-batching)
    #    and Track A.3 decode_smallm M=12 cross-check on full Inkling-2-Mini geometry.
    for bsz_big in (2048, 4096):
        x_big = torch.from_numpy((rng.standard_normal((bsz_big, 2304)) * 0.3).astype(np.float16)).cuda()
        sel_big, rw_big = _make_routing(torch, rng, bsz_big, 8, 128, mode="skewed_hot")
        # Reference: v2 path (EXL3_ROCM_GROUPED_MOE_PREFILL_V3=0, TM=64)
        os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = "0"
        os.environ["EXL3_ROCM_MOE_TILE_M"] = "64"
        out_v2 = torch.zeros((bsz_big, 2304), dtype=torch.float32, device="cuda")
        fix_ink.call_grouped_prefill(
            ext, x_big, out_v2, sel_big, rw_big, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        for mode_label, v3_env, tm_env in (
            ("v3_f64", "2", "64"),
            ("v3_s128", "1", "128"),
        ):
            os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = v3_env
            os.environ["EXL3_ROCM_MOE_TILE_M"] = tm_env
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out_v3 = torch.zeros((bsz_big, 2304), dtype=torch.float32, device="cuda")
            fix_ink.call_grouped_prefill(
                ext, x_big, out_v3, sel_big, rw_big, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )
            torch.cuda.synchronize()
            peak_delta_mib = (torch.cuda.max_memory_allocated() - base_alloc - out_v3.nbytes) / (1024 * 1024)
            rel, cos = _check_close(torch, f"Inkling2 {mode_label} M={bsz_big} skewed vs v2", out_v3, out_v2)
            record(f"Inkling2 {mode_label} M={bsz_big} skewed (scratch={peak_delta_mib:.1f} MiB)", rel, cos)
            assert peak_delta_mib < 200.0, (
                f"{mode_label} transient scratch at M={bsz_big} exceeded bound: {peak_delta_mib:.1f} MiB"
            )
        if bsz_big == 4096:
            # Verify forced bounded-scratch sub-batching path (EXL3_ROCM_MOE_MAX_SCRATCH_MB=48)
            os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = "1"
            os.environ["EXL3_ROCM_MOE_TILE_M"] = "128"
            os.environ["EXL3_ROCM_MOE_MAX_SCRATCH_MB"] = "48"
            torch.cuda.synchronize()
            base_alloc = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out_chunked = torch.zeros((bsz_big, 2304), dtype=torch.float32, device="cuda")
            fix_ink.call_grouped_prefill(
                ext, x_big, out_chunked, sel_big, rw_big, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )
            torch.cuda.synchronize()
            chunk_delta_mib = (torch.cuda.max_memory_allocated() - base_alloc - out_chunked.nbytes) / (1024 * 1024)
            os.environ.pop("EXL3_ROCM_MOE_MAX_SCRATCH_MB", None)
            rel, cos = _check_close(torch, "Inkling2 v3 M=4096 scratch_cap=48MB vs v2", out_chunked, out_v2)
            record(f"Inkling2 v3 M=4096 scratch_cap=48MB (scratch={chunk_delta_mib:.1f} MiB)", rel, cos)
            assert chunk_delta_mib < 58.0, f"Bounded sub-batch scratch exceeded cap: {chunk_delta_mib:.1f} MiB"
            del out_chunked
        del x_big, sel_big, rw_big, out_v2, out_v3
    os.environ.pop("EXL3_ROCM_GROUPED_MOE_PREFILL_V3", None)
    os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
    torch.cuda.empty_cache()

    # Cross-check Inkling-2-Mini decode M=12 (tree verify) against grouped prefill v3!
    x_d12 = x_ink[:12].contiguous()
    sel_d12, rw_d12 = _make_routing(torch, rng, 12, 8, 128, mode="overlap_40pct")
    out_d12_ref = torch.zeros((12, 2304), dtype=torch.float32, device="cuda")
    fix_ink.call_grouped_prefill(
        ext, x_d12, out_d12_ref, sel_d12, rw_d12, routing_first=0,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    out_d12 = torch.zeros((12, 2304), dtype=torch.float32, device="cuda")
    fix_ink.call_grouped_decode(
        ext, x_d12, out_d12, sel_d12, rw_d12, routing_first=0,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    rel, cos = _check_close(torch, "Inkling2 decode M=12 vs prefill v3", out_d12, out_d12_ref)
    record("Inkling2 decode M=12 vs prefill v3", rel, cos)

    print(f"  [OK] Sharding + Inkling-2-Mini full-geometry (incl. M=2048/4096 v3 & M=12 decode) cross-checks passed!")
    print(f"PARITY PASS: {passed}/{passed} checks passed (worst: {worst_case})")
    return fix_ink, old_bufs


def run_decode_v4_parity(torch, ext, rng: np.random.Generator, fix_ink=None):
    print("\n=== TRACK A.1 DECODE v4 PARITY (Split-K + Fused + Routed + HIP Graph) ===")
    if not hasattr(ext, "exl3_moe_grouped_decode_routed"):
        print("  [SKIP] exl3_moe_grouped_decode_routed not present in this .so")
        return fix_ink

    passed = 0
    worst = ("", 0.0, 1.0)

    def record(name, rel, cos):
        nonlocal passed, worst
        passed += 1
        if rel > worst[1]:
            worst = (name, rel, cos)

    # 1. Explicit splitk vs fused parity across all 5 activations & mixed bitwidths & overwrite check
    fix_act = SyntheticMoEFixture(
        torch, ext, rng, E=16, H=256, I=256,
        K_gate=4, K_up=4, K_down=4, cb_gate=2, cb_up=2, cb_down=2,
        build_ref=True, use_cpu_oracle=False,
    )
    x_act = torch.from_numpy((rng.standard_normal((12, 256)) * 0.4).astype(np.float16)).cuda()
    sel_act, rw_act = _make_routing(torch, rng, 12, 8, 16, mode="all_one_expert")
    for mode in ("splitk", "fused"):
        os.environ["EXL3_ROCM_MOE_DECODE_MODE"] = mode
        for aname, afn, alim, aulim in (
            ("silu", MOE_ACT_SILU, 0.0, 0.0),
            ("silu_lim7", MOE_ACT_SILU, 7.0, 0.0),
            ("gelu", MOE_ACT_GELU, 0.0, 0.0),
            ("relu2_nogate", MOE_ACT_RELU2_NOGATE, 0.0, 0.0),
            ("silu_softcap", MOE_ACT_SILU_SOFTCAP, 4.0, 25.0),
        ):
            ref = fix_act.ref_forward(
                torch, x_act, sel_act, rw_act, routing_first=0,
                act_fn=afn, act_limit=alim, act_up_limit=aulim,
            )
            # Fill output with garbage to prove zero-init is NOT required!
            out = torch.full_like(ref, 777.0)
            fix_act.call_grouped_decode(
                ext, x_act, out, sel_act, rw_act, routing_first=0,
                act_fn=afn, act_limit=alim, act_up_limit=aulim,
            )
            rel, cos = _check_close(torch, f"decode_v4 {mode} {aname} cnt=12", out, ref)
            record(f"decode_v4 {mode} {aname}", rel, cos)

        # Sharded 0-local-active overwrite check (must overwrite garbage -> exact 0.0)
        sel_none = torch.zeros((4, 8), dtype=torch.long, device="cuda")
        rw_none = torch.ones((4, 8), dtype=torch.half, device="cuda")
        out_z = torch.full((4, 256), 999.0, dtype=torch.float32, device="cuda")
        fix_act.call_grouped_decode(
            ext, x_act[:4].contiguous(), out_z, sel_none, rw_none, routing_first=16,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        assert float(out_z.abs().max().item()) == 0.0, f"{mode} zero-active failed overwrite!"
        record(f"decode_v4 {mode} zero-active overwrite", 0.0, 1.0)

    # Mixed bitwidth splitk vs fused
    fix_mix = SyntheticMoEFixture(
        torch, ext, rng, E=8, H=256, I=256,
        K_gate=3, K_up=5, K_down=4, cb_gate=2, cb_up=2, cb_down=2,
        build_ref=True, use_cpu_oracle=False,
    )
    sel_m, rw_m = _make_routing(torch, rng, 6, 4, 8, mode="overlap_40pct")
    ref_m = fix_mix.ref_forward(
        torch, x_act[:6].contiguous(), sel_m, rw_m, routing_first=0,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    for mode in ("splitk", "fused"):
        os.environ["EXL3_ROCM_MOE_DECODE_MODE"] = mode
        out_m = torch.full_like(ref_m, -123.0)
        fix_mix.call_grouped_decode(
            ext, x_act[:6].contiguous(), out_m, sel_m, rw_m, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        rel, cos = _check_close(torch, f"decode_v4 {mode} mixed K=(3,5,4)", out_m, ref_m)
        record(f"decode_v4 {mode} mixed", rel, cos)
    del fix_act, fix_mix
    print(f"  [OK] Split-K & Fused activation/overwrite/mixed parity passed ({passed} total)")

    # 2. Full Inkling-2-Mini geometry Fused Router + TopK + Dedup + MoE parity vs routing_ds3_nogroup
    if fix_ink is None:
        fix_ink = SyntheticMoEFixture(
            torch, ext, rng, E=128, H=2304, I=1152,
            K_gate=4, K_up=4, K_down=4, cb_gate=2, cb_up=2, cb_down=2, build_ref=False,
        )
    gate = torch.from_numpy((rng.standard_normal((2304, 128)) * 0.08).astype(np.float16)).cuda()
    gate_t = gate.T.contiguous()
    esb = torch.from_numpy((rng.standard_normal((128,)) * 0.25).astype(np.float16)).cuda()

    for routing_act, bias_arg, blabel in (
        (0, esb, "sigmoid+bias"),
        (0, None, "sigmoid_nobias"),
        (1, esb, "sqrtsp+bias"),
    ):
        for bsz in (1, 2, 4, 6, 8, 12):
            x = torch.from_numpy((rng.standard_normal((bsz, 2304)) * 0.3).astype(np.float16)).cuda()
            # Reference routing via ext.routing_ds3_nogroup
            scores_ref = torch.empty((bsz, 128), dtype=torch.half, device="cuda")
            sel_ref = torch.empty((bsz, 8), dtype=torch.long, device="cuda")
            w_ref = torch.empty((bsz, 8), dtype=torch.half, device="cuda")
            ext.routing_ds3_nogroup(
                x, gate, scores_ref, bias_arg, sel_ref, w_ref, 8.0, gate_t, routing_act
            )
            out_ref = torch.zeros((bsz, 2304), dtype=torch.float32, device="cuda")
            fix_ink.call_grouped_prefill(
                ext, x, out_ref, sel_ref, w_ref, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )

            for mode in ("splitk", "fused"):
                os.environ["EXL3_ROCM_MOE_DECODE_MODE"] = mode
                out_got = torch.full((bsz, 2304), 555.0, dtype=torch.float32, device="cuda")
                sel_got = torch.empty((bsz, 8), dtype=torch.long, device="cuda")
                w_got = torch.empty((bsz, 8), dtype=torch.half, device="cuda")
                fix_ink.call_grouped_decode_routed(
                    ext, x, out_got, gate_t, bias_arg,
                    routed_scaling_factor=8.0, routing_act=routing_act, top_k=8,
                    routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP,
                    act_limit=4.0, act_up_limit=25.0,
                    out_sel=sel_got, out_w=w_got,
                )
                # Verify routing indices & weights match (allow rare 1-ULP FP16 tie flip via cosine check)
                idx_match = (sel_got == sel_ref).all().item()
                if not idx_match:
                    # Check if outputs still match closely (e.g. half2/fma rounding tie)
                    rel, cos = _check_close(
                        torch, f"routed {blabel} M={bsz} {mode} (tie)", out_got, out_ref,
                        rel_tol=5e-2, cos_min=0.998,
                    )
                else:
                    w_diff = float((w_got.float() - w_ref.float()).abs().max().item())
                    assert w_diff <= 1e-2, f"Routing weight mismatch: {w_diff}"
                    rel, cos = _check_close(torch, f"routed {blabel} M={bsz} {mode}", out_got, out_ref)
                record(f"routed {blabel} M={bsz} {mode}", rel, cos)

    # Non-multiple-of-32 E=36 router test (tests padded warp lanes in moe_topk_dedup_kernel)
    fix_36 = SyntheticMoEFixture(
        torch, ext, rng, E=36, H=256, I=256,
        K_gate=4, K_up=4, K_down=4, cb_gate=2, cb_up=2, cb_down=2, build_ref=True,
    )
    g36 = torch.from_numpy((rng.standard_normal((256, 36)) * 0.1).astype(np.float16)).cuda()
    g36_t = g36.T.contiguous()
    b36 = torch.from_numpy((rng.standard_normal((36,)) * 0.2).astype(np.float16)).cuda()
    x36 = torch.from_numpy((rng.standard_normal((4, 256)) * 0.3).astype(np.float16)).cuda()
    sc36 = torch.empty((4, 36), dtype=torch.half, device="cuda")
    sel36 = torch.empty((4, 8), dtype=torch.long, device="cuda")
    w36 = torch.empty((4, 8), dtype=torch.half, device="cuda")
    ext.routing_ds3_nogroup(x36, g36, sc36, b36, sel36, w36, 8.0, g36_t, 0)
    ref36 = fix_36.ref_forward(
        torch, x36, sel36, w36, routing_first=0,
        act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    os.environ["EXL3_ROCM_MOE_DECODE_MODE"] = "splitk"
    out36 = torch.full_like(ref36, 333.0)
    fix_36.call_grouped_decode_routed(
        ext, x36, out36, g36_t, b36,
        routed_scaling_factor=8.0, routing_act=0, top_k=8,
        routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
    )
    rel, cos = _check_close(torch, "routed E=36 non-mult32", out36, ref36)
    record("routed E=36 non-mult32", rel, cos)
    del fix_36
    print(f"  [OK] Fused Router + TopK + Dedup + MoE parity passed ({passed} total)")

    # 3. HIP Graph Capture & Replay verification (M=1, M=8, M=12; explicit workspace + cached workspace)
    ws_buf = torch.empty((2 * 1024 * 1024,), dtype=torch.uint8, device="cuda")
    for bsz, mode, use_ws in (
        (1, "splitk", True),
        (1, "splitk", False),
        (8, "splitk", True),
        (8, "fused", True),
        (12, "fused", True),
    ):
        os.environ["EXL3_ROCM_MOE_DECODE_MODE"] = mode
        x_buf = torch.from_numpy((rng.standard_normal((bsz, 2304)) * 0.3).astype(np.float16)).cuda()
        out_buf = torch.empty((bsz, 2304), dtype=torch.float32, device="cuda")
        ws_arg = ws_buf if use_ws else None
        # Eager warmup (required before graph capture)
        fix_ink.call_grouped_decode_routed(
            ext, x_buf, out_buf, gate_t, esb,
            routed_scaling_factor=8.0, routing_act=0, top_k=8,
            routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            workspace=ws_arg,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fix_ink.call_grouped_decode_routed(
                ext, x_buf, out_buf, gate_t, esb,
                routed_scaling_factor=8.0, routing_act=0, top_k=8,
                routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
                workspace=ws_arg,
            )
        # Replay with completely fresh input tensor copied into x_buf!
        x_new = torch.from_numpy((rng.standard_normal((bsz, 2304)) * 0.35).astype(np.float16)).cuda()
        x_buf.copy_(x_new)
        out_buf.fill_(888.0)
        g.replay()
        out_eager = torch.empty((bsz, 2304), dtype=torch.float32, device="cuda")
        fix_ink.call_grouped_decode_routed(
            ext, x_new, out_eager, gate_t, esb,
            routed_scaling_factor=8.0, routing_act=0, top_k=8,
            routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            workspace=ws_arg,
        )
        torch.cuda.synchronize()
        max_diff = float((out_buf - out_eager).abs().max().item())
        if mode == "splitk":
            assert max_diff == 0.0, f"HIP Graph replay mismatch ({mode} M={bsz}): max_diff={max_diff}"
        else:
            assert max_diff < 1e-3, f"HIP Graph replay mismatch ({mode} M={bsz}): max_diff={max_diff}"
        record(f"hip_graph M={bsz} {mode} ws={use_ws}", max_diff, 1.0)
        del g
    os.environ.pop("EXL3_ROCM_MOE_DECODE_MODE", None)
    print(f"  [OK] HIP Graph capture & replay passed (5/5 configs, bit-exact on splitk!)")
    print(f"DECODE v4 PARITY PASS: {passed}/{passed} checks passed (worst: {worst})")
    return fix_ink


def run_decode_v4_benchmarks(torch, ext, rng: np.random.Generator, fix_ink=None):
    print("\n=== TRACK A.1 DECODE v4 MICROBENCH (End-to-End Router + MoE, K=4, cb=2, H=2304, I=1152, E=128) ===")
    if not hasattr(ext, "exl3_moe_grouped_decode_routed"):
        print("  [SKIP] exl3_moe_grouped_decode_routed not present")
        return
    if fix_ink is None:
        fix_ink = SyntheticMoEFixture(
            torch, ext, rng, E=128, H=2304, I=1152,
            K_gate=4, K_up=4, K_down=4, cb_gate=2, cb_up=2, cb_down=2, build_ref=False,
        )

    gate = torch.from_numpy((rng.standard_normal((2304, 128)) * 0.08).astype(np.float16)).cuda()
    gate_t = gate.T.contiguous()
    esb = torch.from_numpy((rng.standard_normal((128,)) * 0.25).astype(np.float16)).cuda()
    ws_buf = torch.empty((2 * 1024 * 1024,), dtype=torch.uint8, device="cuda")

    print(
        f"{'Case':<16} {'uniq/S':>7} {'old_ms':>7} {'sk_ms':>7} {'fu_ms':>7} "
        f"{'gr_sk':>7} {'gr_fu':>7} {'best/old':>8} {'48v_old':>8} {'48v_best':>9} {'48v_gr':>8}"
    )
    for bsz in (1, 2, 4, 6, 8, 10, 12):
        S = bsz * 8
        # Build realistic correlated hidden states (40% overlap feel for bsz>1)
        base = rng.standard_normal((1, 2304))
        if bsz == 1:
            x_np = (base * 0.3).astype(np.float16)
        else:
            noise = rng.standard_normal((bsz, 2304))
            x_np = ((0.55 * base + 0.83 * noise) * 0.3).astype(np.float16)
        x = torch.from_numpy(x_np).cuda()

        # Measure unique count produced by real router
        scores = torch.empty((bsz, 128), dtype=torch.half, device="cuda")
        sel_r = torch.empty((bsz, 8), dtype=torch.long, device="cuda")
        w_r = torch.empty((bsz, 8), dtype=torch.half, device="cuda")
        ext.routing_ds3_nogroup(x, gate, scores, esb, sel_r, w_r, 8.0, gate_t, 0)
        uniq = int(torch.unique(sel_r).numel())

        # Baseline: routing_ds3_nogroup + un-deduplicated exl3_mgemm (matching BC_BlockSparseMLP::run_bszN)
        flat_tok = torch.arange(bsz, dtype=torch.long, device="cuda").repeat_interleave(8)
        yh = torch.empty((S, 1, 2304), dtype=torch.half, device="cuda")
        ig = torch.empty((S, 1, 1152), dtype=torch.half, device="cuda")
        iu = torch.empty((S, 1, 1152), dtype=torch.half, device="cuda")
        ia = torch.empty((S, 1, 1152), dtype=torch.half, device="cuda")
        od = torch.empty((S, 1, 2304), dtype=torch.float32, device="cuda")

        def run_old():
            ext.routing_ds3_nogroup(x, gate, scores, esb, sel_r, w_r, 8.0, gate_t if bsz == 1 else None, 0)
            sel_f = sel_r.reshape(1, -1)
            w_f = w_r.reshape(1, -1)
            yi = x.unsqueeze(0) if bsz == 1 else x.index_select(0, flat_tok).view(S, 1, 2304)
            ext.exl3_mgemm(yi, fix_ink.g_t, ig, fix_ink.g_su, yh, fix_ink.g_sv, sel_f, None, 4, -1, False, True, -1, -1, 0, bsz, None, None)
            ext.exl3_mgemm(yi, fix_ink.u_t, iu, fix_ink.u_su, yh, fix_ink.u_sv, sel_f, None, 4, -1, False, True, -1, -1, 0, bsz, None, None)
            ext.silu_softcap_mul(ig, iu, ia, 4.0, 25.0)
            ext.exl3_mgemm(ia, fix_ink.d_t, od, fix_ink.d_su, ig, fix_ink.d_sv, sel_f, w_f, 4, -1, False, True, -1, -1, 0, bsz, None, None)

        old_ms = _bench_fn(torch, run_old, warmup=5, iters=15)

        out_d = torch.empty((bsz, 2304), dtype=torch.float32, device="cuda")
        res = {}
        for mode in ("splitk", "fused"):
            os.environ["EXL3_ROCM_MOE_DECODE_MODE"] = mode
            res[mode] = _bench_fn(
                torch,
                lambda: fix_ink.call_grouped_decode_routed(
                    ext, x, out_d, gate_t, esb,
                    routed_scaling_factor=8.0, routing_act=0, top_k=8,
                    routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP,
                    act_limit=4.0, act_up_limit=25.0, workspace=ws_buf,
                ),
                warmup=5, iters=15,
            )
            # Capture & time HIP Graph replay
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                fix_ink.call_grouped_decode_routed(
                    ext, x, out_d, gate_t, esb,
                    routed_scaling_factor=8.0, routing_act=0, top_k=8,
                    routing_first=0, act_fn=MOE_ACT_SILU_SOFTCAP,
                    act_limit=4.0, act_up_limit=25.0, workspace=ws_buf,
                )
            res[f"gr_{mode}"] = _bench_fn(torch, gr.replay, warmup=5, iters=20)
            del gr

        best_eager = min(res["splitk"], res["fused"])
        best_gr = min(res["gr_splitk"], res["gr_fused"])
        print(
            f"{f'M={bsz} routed':<16} {uniq:3d}/{S:<3d} {old_ms:7.3f} "
            f"{res['splitk']:7.3f} {res['fused']:7.3f} "
            f"{res['gr_splitk']:7.3f} {res['gr_fused']:7.3f} "
            f"{old_ms/max(best_eager,1e-6):7.2f}x {old_ms*48:8.1f} "
            f"{best_eager*48:9.1f} {best_gr*48:8.1f}"
        )
    os.environ.pop("EXL3_ROCM_MOE_DECODE_MODE", None)


def _bench_fn(torch, fn, *, warmup: int = 3, iters: int = 10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return float(times[len(times) // 2])


def run_benchmarks(torch, ext, rng: np.random.Generator, fix_ink=None, old_bufs=None):
    print("\n=== MICROBENCHMARK (Inkling-2-Mini geometry: H=2304, I=1152, E=128, top_k=8, cb=2, softcap) ===")
    if fix_ink is None:
        fix_ink = SyntheticMoEFixture(
            torch, ext, rng,
            E=128, H=2304, I=1152,
            K_gate=4, K_up=4, K_down=4,
            cb_gate=2, cb_up=2, cb_down=2,
            build_ref=False,
        )
    if old_bufs is None:
        C = ext.exl3_moe_max_concurrency(0)
        old_bufs = (
            torch.empty((C, 128, 2304), dtype=torch.half, device="cuda"),
            torch.empty((C, 128, 2304), dtype=torch.half, device="cuda"),
            torch.empty((C, 128, 1152), dtype=torch.half, device="cuda"),
            torch.empty((C, 128, 1152), dtype=torch.half, device="cuda"),
        )

    print("\n--- Prefill (K=4, cb=2): v2 vs v3 (f64 / s128 / auto) + transient scratch ---")
    print(
        f"{'Case':<22} {'v2_ms':>7} {'f64_ms':>7} {'s128_ms':>8} {'auto_ms':>8} "
        f"{'auto/v2':>7} {'48v_v2':>8} {'48v_auto':>9} {'scr_MiB':>8}"
    )
    for bsz, rmode in (
        (49, "uniform"),
        (256, "uniform"),
        (512, "uniform"),
        (1024, "uniform"),
        (1024, "skewed_hot"),
        (2048, "uniform"),
        (2048, "skewed_hot"),
        (4096, "uniform"),
    ):
        x = torch.from_numpy((rng.standard_normal((bsz, 2304)) * 0.3).astype(np.float16)).cuda()
        sel, rw = _make_routing(torch, rng, bsz, 8, 128, mode=rmode)
        out = torch.zeros((bsz, 2304), dtype=torch.float32, device="cuda")

        os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = "0"
        os.environ["EXL3_ROCM_MOE_TILE_M"] = "64"
        v2_ms = _bench_fn(
            torch,
            lambda: (out.zero_(), fix_ink.call_grouped_prefill(
                ext, x, out, sel, rw, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )),
            warmup=2, iters=5,
        )

        v3_ms = {}
        for key, v3_env, tm_env in (
            ("f64", "2", "64"),
            ("s128", "1", "128"),
            ("auto", "1", None),
        ):
            os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = v3_env
            if tm_env is None:
                os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
            else:
                os.environ["EXL3_ROCM_MOE_TILE_M"] = tm_env
            v3_ms[key] = _bench_fn(
                torch,
                lambda: (out.zero_(), fix_ink.call_grouped_prefill(
                    ext, x, out, sel, rw, routing_first=0,
                    act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
                )),
                warmup=3, iters=7,
            )
        # Measure transient scratch allocated during v3 auto
        os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = "1"
        os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
        torch.cuda.synchronize()
        base_alloc = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out.zero_()
        fix_ink.call_grouped_prefill(
            ext, x, out, sel, rw, routing_first=0,
            act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
        )
        torch.cuda.synchronize()
        scr_mib = (torch.cuda.max_memory_allocated() - base_alloc) / (1024 * 1024)

        sp = v2_ms / max(v3_ms["auto"], 1e-6)
        label = f"M={bsz} {rmode}"
        print(
            f"{label:<22} {v2_ms:7.3f} {v3_ms['f64']:7.3f} {v3_ms['s128']:8.3f} "
            f"{v3_ms['auto']:8.3f} {sp:6.2f}x {v2_ms*48:8.1f} "
            f"{v3_ms['auto']*48:9.1f} {scr_mib:8.1f}"
        )
        del x, sel, rw, out
    os.environ.pop("EXL3_ROCM_GROUPED_MOE_PREFILL_V3", None)
    os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
    torch.cuda.empty_cache()

    # K=3, 5, 6 prefill M=1024 & M=2048 spot checks (v2 vs v3)
    print("\n--- Prefill across Inkling-2 bitwidths (K=3, 5, 6, cb=2): v2 vs v3 ---")
    for bsz_k in (1024, 2048):
        xk = torch.from_numpy((rng.standard_normal((bsz_k, 2304)) * 0.3).astype(np.float16)).cuda()
        selk, rwk = _make_routing(torch, rng, bsz_k, 8, 128, mode="uniform")
        outk = torch.zeros((bsz_k, 2304), dtype=torch.float32, device="cuda")
        for K in (3, 5, 6):
            fk = SyntheticMoEFixture(
                torch, ext, rng, E=128, H=2304, I=1152,
                K_gate=K, K_up=K, K_down=K, cb_gate=2, cb_up=2, cb_down=2, build_ref=False,
            )
            os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = "0"
            os.environ["EXL3_ROCM_MOE_TILE_M"] = "64"
            v2_k = _bench_fn(
                torch,
                lambda: (outk.zero_(), fk.call_grouped_prefill(
                    ext, xk, outk, selk, rwk, routing_first=0,
                    act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
                )),
                warmup=2, iters=5,
            )
            os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL_V3"] = "1"
            os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)
            v3_k = _bench_fn(
                torch,
                lambda: (outk.zero_(), fk.call_grouped_prefill(
                    ext, xk, outk, selk, rwk, routing_first=0,
                    act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
                )),
                warmup=3, iters=7,
            )
            print(
                f"  K={K} M={bsz_k}: v2={v2_k:.3f} ms ({v2_k*48:.1f} ms/48v) -> "
                f"v3={v3_k:.3f} ms ({v3_k*48:.1f} ms/48v) [{v2_k/max(v3_k,1e-6):.2f}x]"
            )
            del fk
            torch.cuda.empty_cache()
        del xk, selk, rwk, outk
    os.environ.pop("EXL3_ROCM_GROUPED_MOE_PREFILL_V3", None)
    os.environ.pop("EXL3_ROCM_MOE_TILE_M", None)

    # Decode Small-M benchmarks: M=1..12 (incl. Track A.3 tree verify M=10, 12)
    print("\n--- Decode Small-M (K=4, cb=2): un-dedup exl3_mgemm vs exl3_moe_grouped_decode_smallm ---")
    print(f"{'Case':<26} {'uniq/S':>8} {'mgemv_ms':>9} {'new_ms':>8} {'speedup':>8} {'48v_old':>8} {'48v_new':>8}")
    for bsz, rmode in (
        (1, "uniform"),
        (2, "overlap_40pct"),
        (4, "uniform"),
        (4, "overlap_40pct"),
        (6, "uniform"),
        (6, "overlap_40pct"),
        (8, "uniform"),
        (8, "overlap_40pct"),
        (10, "overlap_40pct"),
        (12, "overlap_40pct"),
    ):
        S = bsz * 8
        x = torch.from_numpy((rng.standard_normal((bsz, 2304)) * 0.3).astype(np.float16)).cuda()
        sel, rw = _make_routing(torch, rng, bsz, 8, 128, mode=rmode)
        uniq = int(torch.unique(sel).numel())

        # Un-deduplicated mgemv baseline matching BC_BlockSparseMLP::run_bszN
        flat_tok = torch.arange(bsz, dtype=torch.long, device="cuda").repeat_interleave(8)
        yh = torch.empty((S, 1, 2304), dtype=torch.half, device="cuda")
        ig = torch.empty((S, 1, 1152), dtype=torch.half, device="cuda")
        iu = torch.empty((S, 1, 1152), dtype=torch.half, device="cuda")
        ia = torch.empty((S, 1, 1152), dtype=torch.half, device="cuda")
        od = torch.empty((S, 1, 2304), dtype=torch.float32, device="cuda")
        sel_flat = sel.reshape(1, -1)
        rw_flat = rw.reshape(1, -1)

        def run_mgemv():
            yi = x.unsqueeze(0) if bsz == 1 else x.index_select(0, flat_tok).view(S, 1, 2304)
            ext.exl3_mgemm(yi, fix_ink.g_t, ig, fix_ink.g_su, yh, fix_ink.g_sv, sel_flat, None, 4, -1, False, True, -1, -1, 0, bsz, None, None)
            ext.exl3_mgemm(yi, fix_ink.u_t, iu, fix_ink.u_su, yh, fix_ink.u_sv, sel_flat, None, 4, -1, False, True, -1, -1, 0, bsz, None, None)
            ext.silu_softcap_mul(ig, iu, ia, 4.0, 25.0)
            ext.exl3_mgemm(ia, fix_ink.d_t, od, fix_ink.d_su, ig, fix_ink.d_sv, sel_flat, rw_flat, 4, -1, False, True, -1, -1, 0, bsz, None, None)

        out_d = torch.zeros((bsz, 2304), dtype=torch.float32, device="cuda")
        mgemv_ms = _bench_fn(torch, run_mgemv, warmup=5, iters=15)
        new_ms = _bench_fn(
            torch,
            lambda: (out_d.zero_(), fix_ink.call_grouped_decode(
                ext, x, out_d, sel, rw, routing_first=0,
                act_fn=MOE_ACT_SILU_SOFTCAP, act_limit=4.0, act_up_limit=25.0,
            )),
            warmup=5, iters=15,
        )
        label = f"M={bsz} {rmode}"
        print(
            f"{label:<26} {uniq:3d}/{S:<4d} {mgemv_ms:9.3f} {new_ms:8.3f} "
            f"{mgemv_ms/max(new_ms,1e-6):7.2f}x {mgemv_ms*48:8.1f} {new_ms*48:8.1f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ext-dir",
        type=Path,
        default=ROOT / ".runtime/gpu-tuning/inkling2-opt-v3/lib",
        help="Directory containing built exllamav3_ext*.so",
    )
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--decode-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch

    props = torch.cuda.get_device_properties(0)
    ext, so_path, abi, v3_abi, v4_abi = load_extension(args.ext_dir)
    print(f"Device: {props.name} ({props.gcnArchName}), SMs/WGPs={props.multi_processor_count}")
    print(f"Loaded: {so_path.name} (grouped_moe_abi={abi}, v3_abi={v3_abi}, decode_v4_abi={v4_abi})")

    rng = np.random.default_rng(args.seed)
    fix_ink = None
    old_bufs = None
    if args.decode_only:
        if not args.bench_only:
            fix_ink = run_decode_v4_parity(torch, ext, rng)
        if not args.skip_bench:
            run_decode_v4_benchmarks(torch, ext, rng, fix_ink=fix_ink)
        return

    if not args.bench_only:
        fix_ink, old_bufs = run_parity(torch, ext, rng)
        fix_ink = run_decode_v4_parity(torch, ext, rng, fix_ink=fix_ink)
    if not args.skip_bench:
        run_benchmarks(torch, ext, rng, fix_ink=fix_ink, old_bufs=old_bufs)
        run_decode_v4_benchmarks(torch, ext, rng, fix_ink=fix_ink)


if __name__ == "__main__":
    main()
