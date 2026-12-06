"""Standalone GPU parity, tree-verify, HIP-Graph stability, and latency harness for
Track A.1 `Inkling2DecodeRunner` (C++ 48-visit Inkling-2-Mini decode runner).

Modes:
  1. Fast synthetic mode (default, ~12s on RX 7800 XT, no model weights required):
     [1/6] ABI export probe (`quantlab_exl3_inkling2_decode_runner_abi() == 1`).
     [2/6] End-to-end 24-visit mini-Inkling2Loop parity across ALL 6 KV cache modes
           (FP16, Q4, Aster5 cubic, Aster5 codebook, Turbo4, Turbo4+QJL) at M=1 & M=6
           (hidden, DSpark export_states, conv_* + save_history, k_ring/v_ring, k_cache/v_cache).
     [3/6] Multi-M (M=1, 4, 6, 8, 12) + SWA ring wrap-around + log-scaling tau parity.
     [4/6] DSparkDraftTree (M=11 multi-branch) read-only parity vs branch-by-branch eager.
     [5/6] commit_tree_path() lossless multi-step continuation parity.
     [6/6] 200-step multi-turn HIP Graph stability stress test (mixed M=1/6/11 + cache resets
           + PyTorch allocator churn, verifying GRAPH=1 == GRAPH=0).
  2. Real Profile B mode (`--model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K`):
     - Real-weight logit parity (Eager vs Runner GRAPH=0 vs Runner GRAPH=1; M=1, M=6, M=11 tree).
     - Real-weight multi-turn HIP Graph stability check.
     - Decode latency benchmark table (M=1, 4, 6, 8, 12 linear & tree; occ=0..256K).
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import sys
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


def _resolve_so_path(ext_so: str | None, ext_dir: str | None) -> Path:
    if ext_so:
        return Path(ext_so)
    if ext_dir:
        d = Path(ext_dir)
        cands = sorted(d.glob("exllamav3_ext*.so"))
        if not cands:
            raise FileNotFoundError(f"No exllamav3_ext*.so found in {d}")
        return cands[0]
    default_dir = Path(".runtime/gpu-tuning/inkling2-opt-v3/lib")
    cands = sorted(default_dir.glob("exllamav3_ext*.so"))
    if cands:
        return cands[0]
    raise FileNotFoundError("Pass --ext-so or --ext-dir pointing to compiled exllamav3_ext*.so")


def _bench_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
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


def _check_close(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    *,
    max_abs_tol: float = 0.03,
    cos_tol: float = 0.9995,
) -> tuple[float, float]:
    g = got.float().reshape(-1)
    r = ref.float().reshape(-1)
    assert torch.isfinite(g).all(), f"[FAIL] {name}: non-finite values in got"
    assert torch.isfinite(r).all(), f"[FAIL] {name}: non-finite values in ref"
    diff = (g - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    gn = float(g.norm().item())
    rn = float(r.norm().item())
    if gn < 1e-8 and rn < 1e-8:
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item())
    ok = (max_abs <= max_abs_tol) and (cos >= cos_tol)
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name:<44s} max_abs={max_abs:.6f} (tol={max_abs_tol}) cos={cos:.7f}")
    assert ok, f"Parity failure on {name}: max_abs={max_abs} > {max_abs_tol} or cos={cos} < {cos_tol}"
    return max_abs, cos


# ==============================================================================
# Synthetic Mini-Inkling2Loop Fixture (real EXL3 weights, full loop + block_res)
# ==============================================================================


def _make_exl3_mat(in_f: int, out_f: int, K: int, cb: int, dev: torch.device, scale: float = 0.04):
    """Build valid random EXL3 trellis + suh + svh matching ExLlamaV3 layout."""
    trellis = torch.randint(
        -32768, 32767, (in_f // 16, out_f // 16, 16 * K), dtype=torch.int16, device=dev
    ).contiguous()
    suh = (torch.randint(0, 2, (in_f,), device=dev).float() * 2.0 - 1.0).half().contiguous()
    svh = (torch.randn(out_f, device=dev) * scale).half().contiguous()
    return trellis, suh, svh


def _exl3_ref_matmul(ext, x_f16: torch.Tensor, trellis, suh, svh, K: int, cb: int, out_dtype=torch.half):
    """Exact reference EXL3 forward via exl3_reconstruct + hadamard (or exl3_gemm)."""
    mcg = (cb == 1)
    mul1 = (cb == 2)
    w = ext.inkling2_reconstruct_had_multi([trellis], [suh], [svh], K, mcg, mul1)
    y = torch.matmul(x_f16.float(), w.float())
    return y.to(out_dtype)


class _MiniInkling2Fixture:
    """Self-contained synthetic Inkling2Loop network (12 physical layers -> 24 looped visits)
    with real EXL3 attention & MoE weights + all 6 KV cache modes.
    """

    def __init__(self, ext, dev: torch.device, kv_mode: int = 0, *, seed: int = 1234, router_margin: float = 1.5):
        torch.manual_seed(seed)
        self.ext = ext
        self.dev = dev
        self.kv_mode = kv_mode
        self.router_margin = router_margin

        self.H = 256
        self.num_layers = 12
        self.n_q = 24
        self.n_kv = 8
        self.head_dim = 128
        self.d_rel = 16
        self.rel_extent = 64
        self.sliding_window = 64
        self.ring_size = 128
        self.gate_rank = 32
        self.loop_start = 3
        self.loop_end = 9
        self.loop_num_passes = 3
        self.block_size = 3
        self.rms_norm_eps = 1e-6
        self.qk_l2_clip = 22.627417
        self.rel_l2_clip = 8.0
        self.log_scaling_n_floor = 32
        self.log_scaling_alpha = 0.1
        self.sm_scale = self.head_dim ** -0.5

        # Local layers: (i + 1) % block_size != 0 -> global layers are 2, 5, 8, 11
        self.local_ids = frozenset(i for i in range(self.num_layers) if (i + 1) % self.block_size != 0)
        self.layer_map = (
            list(range(0, self.loop_start))
            + list(range(self.loop_start, self.loop_end)) * self.loop_num_passes
            + list(range(self.loop_end, self.num_layers))
        )
        self.total_visits = len(self.layer_map)  # 3 + 18 + 3 = 24 visits!
        self.export_visits = [2, 11, 20, self.total_visits]

        # MoE geometry
        self.I = 256
        self.E = 16
        self.top_k = 4
        self.act_fn = 3  # ACT_SILU_SOFTCAP
        self.act_limit = 4.0
        self.act_up_limit = 25.0
        self.route_scale = 8.0

        self.embed_norm_w = (torch.ones(self.H, device=dev) + 0.05 * torch.randn(self.H, device=dev)).half()
        self.merged_msg_q = (torch.randn(self.loop_end - self.loop_start, 4, self.H, device=dev) * 0.2).float()
        self.final_out_q = (torch.randn(self.H, device=dev) * 0.2).float()
        self.final_norm_w = (torch.ones(self.H, device=dev) + 0.05 * torch.randn(self.H, device=dev)).half()

        self.layers = []
        for idx in range(self.num_layers):
            is_local = idx in self.local_ids
            is_loop = self.loop_start <= idx < self.loop_end
            is_boundary = (idx % self.block_size) == 0

            L = {
                "idx": idx,
                "is_local": is_local,
                "is_loop": is_loop,
                "is_boundary": is_boundary,
                "sconv_inv_kv": 1.0 / math.sqrt(5.0 if is_local else 9.0),
                "sconv_inv_res": 1.0 / math.sqrt(5.0),
                "attn_query": None if idx == 0 else (
                    torch.randn((1 if is_local else 3, self.H), device=dev) * 0.2
                ).float(),
                "mlp_query": (torch.randn((1, self.H), device=dev) * 0.2).float(),
                "attn_norm_w": (
                    torch.ones((self.H,) if is_local else (3, self.H), device=dev)
                    + 0.05 * torch.randn((self.H,) if is_local else (3, self.H), device=dev)
                ).half(),
                "mlp_norm_w": (torch.ones(self.H, device=dev) + 0.05 * torch.randn(self.H, device=dev)).half(),
            }
            if is_loop:
                for gname in ("q_gate", "k_gate", "v_gate", "mlp_gate"):
                    L[gname] = {
                        "down": (torch.randn(self.gate_rank, 2 * self.H, device=dev) * 0.04).bfloat16(),
                        "forget": (torch.randn(self.H, self.gate_rank, device=dev) * 0.04).bfloat16(),
                        "gain": (torch.randn(self.H, self.gate_rank, device=dev) * 0.04).bfloat16(),
                    }

            q_dim = self.n_q * self.head_dim
            kv_dim = self.n_kv * self.head_dim
            r_dim = self.n_q * self.d_rel
            K_attn = 8 if (idx % 2 == 0) else 4
            cb_attn = 2  # mul1
            specs = [
                (self.H, q_dim, K_attn, cb_attn),
                (self.H, q_dim, K_attn, cb_attn),
                (self.H, r_dim, K_attn, cb_attn),
                (self.H, kv_dim, K_attn, cb_attn),
                (self.H, kv_dim, K_attn, cb_attn),
                (q_dim, self.H, K_attn, cb_attn),
            ]
            mats = [_make_exl3_mat(inf, outf, kk, cc, dev, scale=0.05) for inf, outf, kk, cc in specs]
            L["attn_trellises"] = [m[0] for m in mats]
            L["attn_suhs"] = [m[1] for m in mats]
            L["attn_svhs"] = [m[2] for m in mats]
            L["attn_ks"] = [s[2] for s in specs]
            L["attn_cbs"] = [s[3] for s in specs]

            L["sink_w_t"] = (torch.randn(self.n_q, self.H, device=dev) * 0.05).half()
            L["sink_bias"] = (torch.randn(self.n_q, device=dev) * 0.1).half() if (idx % 2 == 1) else None
            L["q_scale"] = (torch.ones((self.n_q, self.head_dim), device=dev) + 0.15 * torch.randn((self.n_q, self.head_dim), device=dev)).bfloat16()
            L["rel_scale"] = (torch.ones((self.n_q, self.d_rel), device=dev) + 0.15 * torch.randn((self.n_q, self.d_rel), device=dev)).bfloat16()
            L["rel_proj_h_t"] = (torch.randn(self.rel_extent, self.d_rel, device=dev) * 0.08).half().contiguous()

            L["k_sconv_w"] = (torch.randn(kv_dim, 4, device=dev) * 0.1).float()
            L["v_sconv_w"] = (torch.randn(kv_dim, 4, device=dev) * 0.1).float()
            L["k_wproj"] = None if is_local else (torch.randn(self.n_kv * 4, self.H, device=dev) * 0.05).bfloat16()
            L["v_wproj"] = None if is_local else (torch.randn(self.n_kv * 4, self.H, device=dev) * 0.05).bfloat16()
            L["attn_sconv_w"] = (torch.randn(self.H, 4, device=dev) * 0.1).float()
            L["mlp_sconv_w"] = (torch.randn(self.H, 4, device=dev) * 0.1).float()

            # MoE weights (K=4, mul1)
            K_moe, cb_moe = 4, 2
            L["router_gate_t"] = (torch.randn(self.E, self.H, device=dev) * 0.06).half()
            rb = torch.randn(self.E, device=dev) * 0.05
            if self.router_margin > 0.0:
                perm = torch.randperm(self.E, device=dev)
                rb[perm[: self.top_k]] += self.router_margin
            L["router_bias"] = rb.half()
            g_t, g_su, g_sv = [], [], []
            u_t, u_su, u_sv = [], [], []
            d_t, d_su, d_sv = [], [], []
            for _ in range(self.E):
                t, su, sv = _make_exl3_mat(self.H, self.I, K_moe, cb_moe, dev, scale=0.05)
                g_t.append(t); g_su.append(su); g_sv.append(sv)
                t, su, sv = _make_exl3_mat(self.H, self.I, K_moe, cb_moe, dev, scale=0.05)
                u_t.append(t); u_su.append(su); u_sv.append(sv)
                t, su, sv = _make_exl3_mat(self.I, self.H, K_moe, cb_moe, dev, scale=0.05)
                d_t.append(t); d_su.append(su); d_sv.append(sv)
            L["moe_keep"] = (g_t, g_su, g_sv, u_t, u_su, u_sv, d_t, d_su, d_sv)
            L["K_moe"] = K_moe
            L["cb_moe"] = cb_moe
            L["g_ptrs"] = (
                torch.tensor([t.data_ptr() for t in g_t], dtype=torch.int64, device=dev),
                torch.tensor([t.data_ptr() for t in g_su], dtype=torch.int64, device=dev),
                torch.tensor([t.data_ptr() for t in g_sv], dtype=torch.int64, device=dev),
            )
            L["u_ptrs"] = (
                torch.tensor([t.data_ptr() for t in u_t], dtype=torch.int64, device=dev),
                torch.tensor([t.data_ptr() for t in u_su], dtype=torch.int64, device=dev),
                torch.tensor([t.data_ptr() for t in u_sv], dtype=torch.int64, device=dev),
            )
            L["d_ptrs"] = (
                torch.tensor([t.data_ptr() for t in d_t], dtype=torch.int64, device=dev),
                torch.tensor([t.data_ptr() for t in d_su], dtype=torch.int64, device=dev),
                torch.tensor([t.data_ptr() for t in d_sv], dtype=torch.int64, device=dev),
            )
            self.layers.append(L)

        # Aster5 codebook & poly constants
        from exllamav3.cache.aster_codebook import ASTER5_CENTROIDS, ASTER5_CUBIC
        self.aster_cb = torch.tensor(ASTER5_CENTROIDS, dtype=torch.float32, device=dev)
        self.aster_c0, self.aster_c1 = float(ASTER5_CUBIC[0]), float(ASTER5_CUBIC[1])
        # Custom symmetric 32-entry codebook for kv_mode=3
        custom_pos = torch.linspace(0.03, 0.99, 16, dtype=torch.float32, device=dev) ** 1.15
        self.custom_cb = torch.cat((-custom_pos.flip(0), custom_pos), dim=0).contiguous()

    def build_runner(self):
        r = self.ext.Inkling2DecodeRunner(
            self.dev.index if self.dev.index is not None else 0,
            self.H, self.num_layers, self.n_q, self.n_kv, self.head_dim, self.d_rel,
            self.rel_extent, self.sliding_window, self.gate_rank,
            self.loop_start, self.loop_end, self.loop_num_passes, self.block_size,
            self.rms_norm_eps, self.qk_l2_clip, self.rel_l2_clip,
            self.log_scaling_n_floor, self.log_scaling_alpha, self.sm_scale,
            list(self.layer_map),
            self.embed_norm_w, self.merged_msg_q, self.final_out_q, self.final_norm_w,
        )
        for L in self.layers:
            is_loop = L["is_loop"]
            r.register_layer(
                L["idx"], L["is_local"], is_loop, L["is_boundary"],
                L["sconv_inv_kv"], L["sconv_inv_res"],
                L["attn_query"], L["mlp_query"], L["attn_norm_w"], L["mlp_norm_w"],
                L["q_gate"]["down"] if is_loop else None,
                L["q_gate"]["forget"] if is_loop else None,
                L["q_gate"]["gain"] if is_loop else None,
                L["k_gate"]["down"] if is_loop else None,
                L["k_gate"]["forget"] if is_loop else None,
                L["k_gate"]["gain"] if is_loop else None,
                L["v_gate"]["down"] if is_loop else None,
                L["v_gate"]["forget"] if is_loop else None,
                L["v_gate"]["gain"] if is_loop else None,
                L["mlp_gate"]["down"] if is_loop else None,
                L["mlp_gate"]["forget"] if is_loop else None,
                L["mlp_gate"]["gain"] if is_loop else None,
                L["attn_trellises"], L["attn_suhs"], L["attn_svhs"], L["attn_ks"], L["attn_cbs"],
                L["sink_w_t"], L["sink_bias"], L["q_scale"], L["rel_scale"], L["rel_proj_h_t"],
                L["k_sconv_w"], L["v_sconv_w"], L["k_wproj"], L["v_wproj"],
                L["attn_sconv_w"], L["mlp_sconv_w"],
                self.I, self.E, self.E, 0, self.top_k, self.act_fn, self.act_limit, self.act_up_limit,
                L["router_gate_t"], L["router_bias"], self.route_scale, 0,
                L["K_moe"], L["cb_moe"], L["K_moe"], L["cb_moe"], L["K_moe"], L["cb_moe"],
                *L["g_ptrs"], *L["u_ptrs"], *L["d_ptrs"],
            )
        return r

    def alloc_cache(self, max_pages: int = 8, page_size: int = 256, max_bsz: int = 2, hist_len: int = 16):
        dev = self.dev
        kv_dim = self.n_kv * self.head_dim
        gpt = kv_dim // 32
        visits = []
        for v, lidx in enumerate(self.layer_map):
            is_local = lidx in self.local_ids
            vc = {
                "is_local": is_local,
                "conv_k": torch.zeros((max_bsz, kv_dim, hist_len), dtype=torch.float32, device=dev),
                "conv_v": torch.zeros((max_bsz, kv_dim, hist_len), dtype=torch.float32, device=dev),
                "conv_attn": torch.zeros((max_bsz, self.H, hist_len), dtype=torch.float32, device=dev),
                "conv_mlp": torch.zeros((max_bsz, self.H, hist_len), dtype=torch.float32, device=dev),
            }
            if is_local:
                vc["k_ring"] = torch.zeros((max_bsz, self.ring_size, self.n_kv, self.head_dim), dtype=torch.half, device=dev)
                vc["v_ring"] = torch.zeros((max_bsz, self.ring_size, self.n_kv, self.head_dim), dtype=torch.half, device=dev)
            else:
                vc["page_size"] = page_size
                vc["kv_mode"] = self.kv_mode
                if self.kv_mode == 0:
                    vc["k_cache"] = torch.zeros((max_pages, page_size, self.n_kv, self.head_dim), dtype=torch.half, device=dev)
                    vc["v_cache"] = torch.zeros((max_pages, page_size, self.n_kv, self.head_dim), dtype=torch.half, device=dev)
                    vc["k_scales"] = vc["v_scales"] = vc["codebook"] = vc["k_qjl"] = vc["k_qjl_scales"] = None
                    vc["poly_c0"] = vc["poly_c1"] = 0.0
                else:
                    bits = 5 if self.kv_mode in (2, 3) else 4
                    vc["k_cache"] = torch.zeros((max_pages, page_size, gpt * bits), dtype=torch.int32, device=dev)
                    vc["v_cache"] = torch.zeros((max_pages, page_size, gpt * bits), dtype=torch.int32, device=dev)
                    vc["k_scales"] = torch.zeros((max_pages, page_size, gpt), dtype=torch.half, device=dev)
                    vc["v_scales"] = torch.zeros((max_pages, page_size, gpt), dtype=torch.half, device=dev)
                    vc["codebook"] = self.aster_cb if self.kv_mode == 2 else (self.custom_cb if self.kv_mode == 3 else None)
                    vc["poly_c0"] = self.aster_c0 if self.kv_mode == 2 else 0.0
                    vc["poly_c1"] = self.aster_c1 if self.kv_mode == 2 else 0.0
                    if self.kv_mode == 5:
                        vc["k_qjl"] = torch.zeros((max_pages, page_size, gpt), dtype=torch.int32, device=dev)
                        vc["k_qjl_scales"] = torch.zeros((max_pages, page_size, gpt), dtype=torch.half, device=dev)
                    else:
                        vc["k_qjl"] = vc["k_qjl_scales"] = None
                # Also keep a shadow FP16 KV buffer for eager reference parity
                vc["ref_k"] = torch.zeros((max_pages, page_size, self.n_kv, self.head_dim), dtype=torch.half, device=dev)
                vc["ref_v"] = torch.zeros((max_pages, page_size, self.n_kv, self.head_dim), dtype=torch.half, device=dev)
            visits.append(vc)
        return visits

    def clone_cache(self, visits):
        out = []
        for vc in visits:
            c = {}
            for k, val in vc.items():
                c[k] = val.clone() if isinstance(val, torch.Tensor) else val
            out.append(c)
        return out

    def bind_cache(self, runner, visits):
        for v, vc in enumerate(visits):
            if vc["is_local"]:
                runner.bind_visit_cache(
                    v, vc["conv_k"], vc["conv_v"], vc["conv_attn"], vc["conv_mlp"],
                    vc["k_ring"], vc["v_ring"],
                    0, 256, 0.0, 0.0,
                    None, None, None, None, None, None, None,
                    None, None, None,
                )
            else:
                runner.bind_visit_cache(
                    v, vc["conv_k"], vc["conv_v"], vc["conv_attn"], vc["conv_mlp"],
                    None, None,
                    vc["kv_mode"], vc["page_size"], vc["poly_c0"], vc["poly_c1"],
                    vc["k_cache"], vc["v_cache"], vc["k_scales"], vc["v_scales"],
                    vc["codebook"], vc["k_qjl"], vc["k_qjl_scales"],
                    None, None, None,
                )

    def _ref_rmsnorm(self, x: torch.Tensor, w: torch.Tensor | None = None, out_f16: bool = True):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        if w is not None:
            y = y * w.float()
        return y.half() if out_f16 else y

    def _ref_block_attn_res(self, blocks, partial, query, norm_w=None):
        stacked = torch.stack([*blocks, partial], dim=-2).float() if blocks else partial.float().unsqueeze(-2)
        normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        q = query.float()
        if q.ndim == 1:
            q = q.unsqueeze(0)
        logits = torch.matmul(normed, q.T) * (self.H ** -0.5)
        weights = torch.softmax(logits, dim=-2)
        out = torch.matmul(weights.transpose(-1, -2), normed)
        if norm_w is not None:
            nw = norm_w.float()
            if nw.ndim == 2:
                nw = nw.view(*([1] * (out.ndim - 2)), nw.shape[0], nw.shape[1])
            out = self._ref_rmsnorm(out, nw, out_f16=True)
        return out

    def _ref_msg_gate(self, h, m, gd, norm_w):
        hf, mf = h.float(), m.float()
        nh = self._ref_rmsnorm(hf, None, out_f16=False)
        nm = self._ref_rmsnorm(mf, None, out_f16=False)
        cat = torch.cat((nh, nm), dim=-1).to(gd["down"].dtype)
        g = F.linear(cat, gd["down"]).float()
        fg = torch.tanh(F.linear(g, gd["forget"].float()))
        gg = torch.tanh(F.linear(g, gd["gain"].float()))
        out = (1.0 - fg) * hf + gg * mf
        return self._ref_rmsnorm(out, norm_w, out_f16=True)

    def _ref_static_sconv(self, x, w, buf, slot: int, save_history: bool, inv_scale: float):
        B, T, C = x.shape
        xf = x.float()
        x_ct = xf.transpose(1, 2)
        prev = buf[slot : slot + 1, :, :3]
        full = torch.cat((prev, x_ct), dim=-1)
        if save_history and T > 1 and buf.shape[-1] >= 3 + T - 1:
            hw = 3 + T - 1
            buf[slot : slot + 1, :, -hw:] = full[:, :, -hw:]
        buf[slot : slot + 1, :, :3] = full[:, :, -3:]
        out = F.conv1d(full, w.unsqueeze(1), padding=0, groups=C).transpose(1, 2)
        return (out + xf) * inv_scale

    def _ref_dynamic_sconv(self, x, dyn_in, sw_hdk, wproj, buf, slot: int, save_history: bool, inv_scale: float):
        B, T, C = x.shape
        dw = F.linear(dyn_in.to(wproj.dtype), wproj).float().view(B, T, self.n_kv, 1, 4)
        weights = sw_hdk.view(1, 1, self.n_kv, self.head_dim, 4) + dw
        xf = x.float()
        x_ct = xf.transpose(1, 2)
        prev = buf[slot : slot + 1, :, :3]
        full = torch.cat((prev, x_ct), dim=-1)
        if save_history and T > 1 and buf.shape[-1] >= 3 + T - 1:
            hw = 3 + T - 1
            buf[slot : slot + 1, :, -hw:] = full[:, :, -hw:]
        buf[slot : slot + 1, :, :3] = full[:, :, -3:]
        windows = full.unfold(-1, 4, 1).flip(-1).transpose(1, 2).reshape(B, T, self.n_kv, self.head_dim, 4)
        out = (windows * weights).sum(dim=-1).reshape(B, T, C)
        return (out + xf) * inv_scale

    def _ref_l2_clip(self, x, thr, scale=None, tau=None):
        xf = x.float()
        if scale is not None:
            xf = xf * scale.float()
        norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
        xf = xf * (thr / (norm + 1e-6)).clamp(max=1.0)
        if tau is not None:
            xf = xf * tau
        return xf.half()

    def _ref_dequant_global_kv(self, vc, bt, total_k: int):
        """Dequantize global paged KV [0..total_k) into FP32 (1, total_k, n_kv, head_dim)."""
        ps = vc["page_size"]
        dev = self.dev
        pos = torch.arange(total_k, device=dev)
        p_idx = pos // ps
        p_off = pos % ps
        phys = bt[0, p_idx].long()
        if vc["kv_mode"] == 0:
            k_all = vc["k_cache"][phys, p_off].float().unsqueeze(0)
            v_all = vc["v_cache"][phys, p_off].float().unsqueeze(0)
            return k_all, v_all
        # Quantized modes: exact inverse H32 dequantize on the stored quantized pages!
        from exllamav3.modules.attention_fn.triton_paged import _get_h32
        h32 = _get_h32(dev).float()
        gpt = self.n_kv * 4
        mode = vc["kv_mode"]

        def _deq(q_arr, sc_arr, is_k: bool):
            q_rows = q_arr[phys, p_off]       # (T, gpt * bits) int32
            sc_rows = sc_arr[phys, p_off].float()  # (T, gpt)
            T_len = q_rows.shape[0]
            if mode == 1:
                words = q_rows.view(T_len, gpt, 4)
                shifts = torch.arange(8, device=dev, dtype=torch.int32) * 4
                nibs = ((words.unsqueeze(-1) >> shifts) & 0xF).reshape(T_len, gpt, 32).float()
                y_rot = (nibs - 7.5) * (sc_rows.unsqueeze(-1) * 0.125)
            elif mode in (2, 3):
                words = q_rows.view(T_len, gpt, 5)
                shifts = torch.arange(8, device=dev, dtype=torch.int32) * 4
                hi = ((words[..., :4].unsqueeze(-1) >> shifts) & 0xF).reshape(T_len, gpt, 32)
                bsh = torch.arange(32, device=dev, dtype=torch.int32)
                lo = ((words[..., 4:5] >> bsh) & 1)
                q = (hi << 1) | lo
                if mode == 2:
                    x = q.float() * (2.0 / 31.0) - 1.0
                    y_rot = x * (vc["poly_c0"] + vc["poly_c1"] * x * x) * sc_rows.unsqueeze(-1)
                else:
                    y_rot = vc["codebook"][q.long()] * sc_rows.unsqueeze(-1)
            else:
                from exllamav3.cache.turbo4_codebook import TURBO4_CENTROIDS
                cb = torch.tensor(TURBO4_CENTROIDS, dtype=torch.float32, device=dev)
                words = q_rows.view(T_len, gpt, 4)
                shifts = torch.arange(8, device=dev, dtype=torch.int32) * 4
                q = ((words.unsqueeze(-1) >> shifts) & 0xF).reshape(T_len, gpt, 32)
                y_rot = cb[q.long()] * sc_rows.unsqueeze(-1)
                if mode == 5 and is_k:
                    kq = vc["k_qjl"][phys, p_off]
                    kr = vc["k_qjl_scales"][phys, p_off].float().unsqueeze(-1)
                    bsh = torch.arange(32, device=dev, dtype=torch.int32)
                    signs = torch.where(((kq.unsqueeze(-1) >> bsh) & 1) != 0, 1.0, -1.0)
                    y_rot = y_rot + signs * kr
            # Inverse normalized H32
            y = torch.matmul(y_rot.reshape(-1, 32), h32).reshape(1, T_len, self.n_kv, self.head_dim)
            return y

        return _deq(vc["k_cache"], vc["k_scales"], True), _deq(vc["v_cache"], vc["v_scales"], False)

    @torch.no_grad()
    def run_eager(
        self,
        x_in: torch.Tensor,
        visits,
        slot: int,
        seq0: int,
        bt: torch.Tensor,
        save_history: bool,
        export_visits: list[int],
        diag_router_gaps: list[tuple[int, float]] | None = None,
    ):
        """Exact FP32-math PyTorch reference for all 24 looped visits (linear)."""
        M = x_in.shape[1]
        x = self._ref_rmsnorm(x_in, self.embed_norm_w, out_f16=True)
        block_states: list[torch.Tensor] = []
        pre_loop = None
        prev_pass = None
        exports: list[torch.Tensor] = []
        counts = [0] * self.num_layers
        gqa = self.n_q // self.n_kv

        for v, lidx in enumerate(self.layer_map):
            inst = counts[lidx]
            counts[lidx] += 1
            L = self.layers[lidx]
            vc = visits[v]

            if lidx == self.loop_start:
                if inst == 0:
                    pre_loop = (x, list(block_states))
                else:
                    pre_h, pre_blocks = pre_loop
                    prev_pass = (block_states[len(pre_blocks) + 1 :], x)
                    x = pre_h
                    block_states = list(pre_blocks)

            if v in export_visits:
                exports.append(x.half().clamp(-65504.0, 65504.0))

            block_residual = x
            messages = None
            if L["is_loop"] and inst > 0:
                p_blks, p_h = prev_pass
                messages = self._ref_block_attn_res(p_blks, p_h, self.merged_msg_q[lidx - self.loop_start])

            if L["is_local"]:
                anw = L["attn_norm_w"]
                if messages is not None:
                    h_a = self._ref_block_attn_res(block_states, x, L["attn_query"])[:, :, 0, :] if L["attn_query"] is not None else x
                    qm, km, vm, mlp_m = messages.unbind(dim=-2)
                    q_in = self._ref_msg_gate(h_a, qm, L["q_gate"], anw)
                    k_in = self._ref_msg_gate(h_a, km, L["k_gate"], anw)
                    v_in = self._ref_msg_gate(h_a, vm, L["v_gate"], anw)
                else:
                    mlp_m = None
                    if L["attn_query"] is not None:
                        q_in = k_in = v_in = self._ref_block_attn_res(block_states, x, L["attn_query"], anw)[:, :, 0, :]
                    else:
                        q_in = k_in = v_in = self._ref_rmsnorm(x, anw, out_f16=True)
            else:
                anw = L["attn_norm_w"]
                if messages is not None:
                    qh, kh, vh = self._ref_block_attn_res(block_states, x, L["attn_query"]).unbind(dim=-2) if L["attn_query"] is not None else (x, x, x)
                    qm, km, vm, mlp_m = messages.unbind(dim=-2)
                    q_in = self._ref_msg_gate(qh, qm, L["q_gate"], anw[0])
                    k_in = self._ref_msg_gate(kh, km, L["k_gate"], anw[1])
                    v_in = self._ref_msg_gate(vh, vm, L["v_gate"], anw[2])
                else:
                    mlp_m = None
                    if L["attn_query"] is not None:
                        q_in, k_in, v_in = self._ref_block_attn_res(block_states, x, L["attn_query"], anw).unbind(dim=-2)
                    else:
                        q_in = self._ref_rmsnorm(x, anw[0], out_f16=True)
                        k_in = self._ref_rmsnorm(x, anw[1], out_f16=True)
                        v_in = self._ref_rmsnorm(x, anw[2], out_f16=True)

            q = _exl3_ref_matmul(self.ext, q_in, L["attn_trellises"][0], L["attn_suhs"][0], L["attn_svhs"][0], L["attn_ks"][0], L["attn_cbs"][0])
            gate = _exl3_ref_matmul(self.ext, q_in, L["attn_trellises"][1], L["attn_suhs"][1], L["attn_svhs"][1], L["attn_ks"][1], L["attn_cbs"][1])
            r = _exl3_ref_matmul(self.ext, q_in, L["attn_trellises"][2], L["attn_suhs"][2], L["attn_svhs"][2], L["attn_ks"][2], L["attn_cbs"][2])
            k = _exl3_ref_matmul(self.ext, k_in, L["attn_trellises"][3], L["attn_suhs"][3], L["attn_svhs"][3], L["attn_ks"][3], L["attn_cbs"][3])
            v_t = _exl3_ref_matmul(self.ext, v_in, L["attn_trellises"][4], L["attn_suhs"][4], L["attn_svhs"][4], L["attn_ks"][4], L["attn_cbs"][4])
            sinks = F.linear(q_in.float(), L["sink_w_t"].float(), L["sink_bias"].float() if L["sink_bias"] is not None else None)

            if L["is_local"]:
                tau = None
                k = self._ref_static_sconv(k, L["k_sconv_w"], vc["conv_k"], slot, save_history, L["sconv_inv_kv"])
                v_t = self._ref_static_sconv(v_t, L["v_sconv_w"], vc["conv_v"], slot, save_history, L["sconv_inv_kv"])
            else:
                k = self._ref_dynamic_sconv(k, k_in, L["k_sconv_w"], L["k_wproj"], vc["conv_k"], slot, save_history, L["sconv_inv_kv"])
                v_t = self._ref_dynamic_sconv(v_t, v_in, L["v_sconv_w"], L["v_wproj"], vc["conv_v"], slot, save_history, L["sconv_inv_kv"])
                pos = seq0 + torch.arange(M, device=self.dev)
                tau = (1.0 + self.log_scaling_alpha * torch.log(((pos + 1).float() / float(self.log_scaling_n_floor)).clamp(min=1.0))).view(1, M, 1, 1)

            q = self._ref_l2_clip(q.view(1, M, self.n_q, self.head_dim), self.qk_l2_clip, L["q_scale"], tau)
            r = self._ref_l2_clip(r.view(1, M, self.n_q, self.d_rel), self.rel_l2_clip, L["rel_scale"], tau)
            k = self._ref_l2_clip(k.view(1, M, self.n_kv, self.head_dim), self.qk_l2_clip)
            v_t = self._ref_rmsnorm(v_t.view(1, M, self.n_kv, self.head_dim), None, out_f16=True)

            # Write KV and run exact FP32 attention
            if L["is_local"]:
                for m_i in range(M):
                    rp = (seq0 + m_i) & (self.ring_size - 1)
                    vc["k_ring"][slot, rp] = k[0, m_i]
                    vc["v_ring"][slot, rp] = v_t[0, m_i]
                win_lo = max(0, seq0 - (self.sliding_window - 1))
                k_pos = torch.arange(win_lo, seq0 + M, device=self.dev)
                ridx = k_pos & (self.ring_size - 1)
                k_all = vc["k_ring"][slot, ridx].float().unsqueeze(0)
                v_all = vc["v_ring"][slot, ridx].float().unsqueeze(0)
            else:
                ps = vc["page_size"]
                sl_t = torch.tensor([seq0], dtype=torch.int32, device=self.dev)
                if vc["kv_mode"] == 0:
                    for m_i in range(M):
                        lg = seq0 + m_i
                        phys = int(bt[0, lg // ps].item())
                        vc["k_cache"][phys, lg % ps] = k[0, m_i]
                        vc["v_cache"][phys, lg % ps] = v_t[0, m_i]
                elif vc["kv_mode"] == 1:
                    self.ext.quant_cache_paged(k.contiguous(), vc["k_cache"], vc["k_scales"], v_t.contiguous(), vc["v_cache"], vc["v_scales"], sl_t, bt, ps, M, 0.0, True)
                elif vc["kv_mode"] in (2, 3):
                    from exllamav3.cache.aster import aster_quant_paged
                    gpt = self.n_kv * 4
                    chunks = (gpt + 3) // 4
                    aster_quant_paged[(M * chunks, 2)](
                        k.contiguous(), vc["k_cache"], vc["k_scales"],
                        v_t.contiguous(), vc["v_cache"], vc["v_scales"],
                        vc["codebook"], sl_t, bt, bt.shape[1], gpt, M, ps, chunks,
                        IN_CONTIGUOUS=True, GROUPS=4,
                    )
                elif vc["kv_mode"] == 4:
                    self.ext.turbo4_quant_paged(k.contiguous(), vc["k_cache"], vc["k_scales"], v_t.contiguous(), vc["v_cache"], vc["v_scales"], sl_t, bt, ps, M, True, None, None, 1)
                elif vc["kv_mode"] == 5:
                    self.ext.turbo4_quant_paged(k.contiguous(), vc["k_cache"], vc["k_scales"], v_t.contiguous(), vc["v_cache"], vc["v_scales"], sl_t, bt, ps, M, True, vc["k_qjl"], vc["k_qjl_scales"], 1)
                k_pos = torch.arange(0, seq0 + M, device=self.dev)
                k_all, v_all = self._ref_dequant_global_kv(vc, bt, seq0 + M)

            k_rep = k_all.repeat_interleave(gqa, dim=2)
            v_rep = v_all.repeat_interleave(gqa, dim=2)
            scores = torch.einsum("bmhd,bnhd->bhmn", q.float(), k_rep) * self.sm_scale
            q_abs = seq0 + torch.arange(M, device=self.dev)[:, None]
            dist = q_abs - k_pos[None, :]
            rel_full = torch.matmul(r.float(), L["rel_proj_h_t"].T.float())  # (1, M, H, rel_ext)
            in_rel = (dist >= 0) & (dist < self.rel_extent)
            dist_cl = dist.clamp(0, self.rel_extent - 1)
            rel_bias = rel_full.permute(0, 2, 1, 3).gather(-1, dist_cl[None, None].expand(1, self.n_q, M, -1))
            scores = scores + torch.where(in_rel[None, None], rel_bias, torch.zeros_like(rel_bias))
            valid = dist >= 0
            if L["is_local"]:
                valid = valid & (dist <= self.sliding_window - 1)
            scores = scores.masked_fill(~valid[None, None], float("-inf"))
            sink_col = sinks.permute(0, 2, 1).unsqueeze(-1)  # (1, H, M, 1)
            probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
            attn_out = torch.einsum("bhmn,bnhd->bmhd", probs, v_rep).half().reshape(1, M, -1)

            gated = (attn_out.float() * torch.sigmoid(gate.float())).half()
            wo_out = _exl3_ref_matmul(self.ext, gated, L["attn_trellises"][5], L["attn_suhs"][5], L["attn_svhs"][5], L["attn_ks"][5], L["attn_cbs"][5], out_dtype=torch.float)
            wo_sconv = self._ref_static_sconv(wo_out, L["attn_sconv_w"], vc["conv_attn"], slot, save_history, L["sconv_inv_res"])
            if L["is_boundary"]:
                block_states = [*block_states, block_residual]
                residual = wo_sconv
            else:
                residual = wo_sconv + block_residual.float()

            if mlp_m is not None:
                mlp_h = self._ref_block_attn_res(block_states, residual, L["mlp_query"])[:, :, 0, :]
                mlp_in = self._ref_msg_gate(mlp_h, mlp_m, L["mlp_gate"], L["mlp_norm_w"])
            else:
                mlp_in = self._ref_block_attn_res(block_states, residual, L["mlp_query"], L["mlp_norm_w"])[:, :, 0, :]

            # Reference MoE via exl3_moe_grouped_decode_routed (exact same routing/experts!)
            if diag_router_gaps is not None:
                rl = torch.sigmoid(torch.matmul(mlp_in.reshape(M, self.H).float(), L["router_gate_t"].T.float())) + L["router_bias"].float()
                top_vals, _ = torch.topk(rl, self.top_k + 1, dim=-1)
                min_gap = float((top_vals[:, self.top_k - 1] - top_vals[:, self.top_k]).min().item())
                diag_router_gaps.append((v, min_gap))
            mlp_out = torch.empty((M, self.H), dtype=torch.float32, device=self.dev)
            self.ext.exl3_moe_grouped_decode_routed(
                mlp_in.reshape(M, self.H).contiguous(),
                mlp_out,
                L["router_gate_t"], L["router_bias"], self.route_scale, 0, self.top_k,
                self.H, self.I, 0, self.act_fn,
                L["K_moe"], L["K_moe"], L["K_moe"],
                *L["g_ptrs"], *L["u_ptrs"], *L["d_ptrs"],
                L["cb_moe"] == 1, L["cb_moe"] == 2,
                L["cb_moe"] == 1, L["cb_moe"] == 2,
                L["cb_moe"] == 1, L["cb_moe"] == 2,
                self.act_limit, self.act_up_limit,
            )
            mlp_sconv = self._ref_static_sconv(mlp_out.view(1, M, self.H), L["mlp_sconv_w"], vc["conv_mlp"], slot, save_history, L["sconv_inv_res"])
            x = (residual + mlp_sconv).half()

        out_hidden = self._ref_block_attn_res(block_states, x, self.final_out_q, self.final_norm_w)[:, :, 0, :]
        if self.total_visits in export_visits:
            exports.append(out_hidden.half().clamp(-65504.0, 65504.0))
        return out_hidden, exports


# ==============================================================================
# Synthetic Test Suite [1/6 .. 6/6]
# ==============================================================================


@torch.no_grad()
def run_synthetic_suite(ext, so_path: Path, dev: torch.device):
    print("\n================ [1/6] ABI & CLASS PROBE ================")
    lib = ctypes.CDLL(str(so_path))
    abi_fn = lib.quantlab_exl3_inkling2_decode_runner_abi
    abi_fn.restype = ctypes.c_int
    abi_val = abi_fn()
    assert abi_val == 1, f"Expected abi==1, got {abi_val}"
    assert hasattr(ext, "Inkling2DecodeRunner"), "Missing ext.Inkling2DecodeRunner binding"
    print(f"  [PASS] quantlab_exl3_inkling2_decode_runner_abi() == {abi_val}, Inkling2DecodeRunner bound")

    print("\n================ [1.5/6] SURGICAL STAGE LOCALIZATION (FP16) ================")
    # First confirm #111 v=8 jump was a synthetic top-k router near-tie (margin=0 -> gap < 1e-2)
    # and verify all 24 visits pass at cos>=0.9999 when top-k margin prevents rounding flips.
    for r_margin in (0.0, 1.5):
        diag_fix = _MiniInkling2Fixture(ext, dev, kv_mode=0, seed=100, router_margin=r_margin)
        diag_runner = diag_fix.build_runner()
        diag_bt = torch.tensor([[3, 1, 5, 0, 2, 4, 6, 7]], dtype=torch.int32, device=dev)
        diag_slots = torch.tensor([1], dtype=torch.int32, device=dev)
        diag_export_mask = sum(1 << v for v in diag_fix.export_visits)

        def _inspect_run(label: str, x_t: torch.Tensor, seq0_v: int, c_r, c_g):
            sl_t = torch.tensor([seq0_v], dtype=torch.int32, device=dev)
            gaps: list[tuple[int, float]] = []
            rh, rexp = diag_fix.run_eager(
                x_t, c_r, 1, seq0_v, diag_bt, False, diag_fix.export_visits, diag_router_gaps=gaps
            )
            diag_fix.bind_cache(diag_runner, c_g)
            gh, gexp = diag_runner.forward(x_t, diag_slots, sl_t, diag_bt, False, diag_export_mask, False)
            diff_h = (gh.float() - rh.float()).abs().max().item()
            cos_h = float(F.cosine_similarity(gh.float().reshape(1, -1), rh.float().reshape(1, -1)).item())
            min_v, min_g = min(gaps, key=lambda kv: kv[1])
            print(f"  [DIAG margin={r_margin:.1f}] {label}: hidden max_abs={diff_h:.6f} cos={cos_h:.7f} (min_router_gap={min_g:.6f} @ v={min_v})")
            if diff_h > 0.05 or cos_h < 0.999:
                shown = 0
                gap_map = dict(gaps)
                for v in range(diag_fix.total_visits):
                    lidx = diag_fix.layer_map[v]
                    is_loc = diag_fix.layers[lidx]["is_local"]
                    keys = ("conv_k", "conv_v", "k_ring", "v_ring", "conv_attn", "conv_mlp") if is_loc else ("conv_k", "conv_v", "k_cache", "v_cache", "conv_attn", "conv_mlp")
                    parts = []
                    bad = False
                    for kn in keys:
                        a = c_g[v][kn].float().reshape(1, -1)
                        b = c_r[v][kn].float().reshape(1, -1)
                        d = (a - b).abs().max().item()
                        c = 1.0 if (a.norm().item() < 1e-8 and b.norm().item() < 1e-8) else float(F.cosine_similarity(a, b).item())
                        if d > 0.02 or c < 0.9995:
                            bad = True
                        parts.append(f"{kn}:d={d:.4f}/c={c:.5f}")
                    if bad:
                        print(f"    v={v:2d} (L={lidx:2d}, {'loc' if is_loc else 'glb'}, gap={gap_map[v]:.6f}): " + " | ".join(parts))
                        shown += 1
                        if shown >= 4:
                            break

        c_dr1 = diag_fix.alloc_cache()
        c_dg1 = diag_fix.clone_cache(c_dr1)
        c_dg1_graph = diag_fix.clone_cache(c_dr1)
        x_d1 = (torch.randn(1, 1, diag_fix.H, device=dev) * 0.5).half()
        _inspect_run("M=1 seq0=0 (cold)", x_d1, 0, c_dr1, c_dg1)

        if r_margin > 0.0:
            # Verify M=1 (zero-atomic splitk MoE) HIP Graph capture & replay is bit-exact with G0!
            sl0 = torch.tensor([0], dtype=torch.int32, device=dev)
            diag_fix.bind_cache(diag_runner, c_dg1_graph)
            gh1_a, _ = diag_runner.forward(x_d1, diag_slots, sl0, diag_bt, False, diag_export_mask, True)
            c_dg1_ref = diag_fix.clone_cache(diag_fix.alloc_cache())
            diag_fix.bind_cache(diag_runner, c_dg1_ref)
            gh0_a, _ = diag_runner.forward(x_d1, diag_slots, sl0, diag_bt, False, diag_export_mask, False)
            _check_close("M=1 cold bit-exact (G1 vs G0)", gh1_a, gh0_a, max_abs_tol=1e-5, cos_tol=0.9999999)

            c_dr12 = diag_fix.alloc_cache()
            c_dg12 = diag_fix.clone_cache(c_dr12)
            x_d12 = (torch.randn(1, 12, diag_fix.H, device=dev) * 0.5).half()
            _inspect_run("M=12 seq0=0 (warm)", x_d12, 0, c_dr12, c_dg12)
            x_d1b = (torch.randn(1, 1, diag_fix.H, device=dev) * 0.5).half()
            _inspect_run("M=1 seq0=12 (post-warm)", x_d1b, 12, c_dr12, c_dg12)

    print("\n================ [2/6] 24-VISIT PARITY ACROSS ALL 6 KV MODES ================")
    kv_names = {
        0: "FP16",
        1: "Q4",
        2: "Aster5_cubic",
        3: "Aster5_cb",
        4: "Turbo4",
        5: "Turbo4_QJL",
    }
    for kv_mode, kv_label in kv_names.items():
        fix = _MiniInkling2Fixture(ext, dev, kv_mode=kv_mode, seed=100 + kv_mode)
        runner = fix.build_runner()
        export_mask = sum(1 << v for v in fix.export_visits)
        bt = torch.tensor([[3, 1, 5, 0, 2, 4, 6, 7]], dtype=torch.int32, device=dev)
        slots = torch.tensor([1], dtype=torch.int32, device=dev)

        # Warm up 12 tokens first so conv_* & KV caches are non-trivial
        c_ref = fix.alloc_cache()
        c_g0 = fix.clone_cache(c_ref)
        c_g1 = fix.clone_cache(c_ref)
        x_warm = (torch.randn(1, 12, fix.H, device=dev) * 0.5).half()
        fix.run_eager(x_warm, c_ref, 1, 0, bt, False, fix.export_visits)

        fix.bind_cache(runner, c_g0)
        runner.forward(x_warm, slots, torch.tensor([0], dtype=torch.int32, device=dev), bt, False, export_mask, False)
        fix.bind_cache(runner, c_g1)
        runner.forward(x_warm, slots, torch.tensor([0], dtype=torch.int32, device=dev), bt, False, export_mask, True)

        # Verify M=1 and M=6 (with save_history=True)
        for M, seq0, shist in ((1, 12, False), (6, 13, True)):
            x = (torch.randn(1, M, fix.H, device=dev) * 0.5).half()
            sl = torch.tensor([seq0], dtype=torch.int32, device=dev)
            ref_h, ref_exp = fix.run_eager(x, c_ref, 1, seq0, bt, shist, fix.export_visits)

            fix.bind_cache(runner, c_g0)
            g0_h, g0_exp = runner.forward(x, slots, sl, bt, shist, export_mask, False)
            fix.bind_cache(runner, c_g1)
            g1_h, g1_exp = runner.forward(x, slots, sl, bt, shist, export_mask, True)

            tol_abs = 0.05 if kv_mode == 0 else 0.40
            tol_cos = 0.999 if kv_mode == 0 else 0.998
            _check_close(f"{kv_label} M={M} hidden (G0 vs ref)", g0_h, ref_h, max_abs_tol=tol_abs, cos_tol=tol_cos)
            # Note: x_warm (M=12) & M=6 use fused MoE FP32 atomicAdd across experts -> ~1e-3..1e-2 non-associative order diff across 24 visits
            _check_close(f"{kv_label} M={M} hidden (G1 vs G0)", g1_h, g0_h, max_abs_tol=0.025 if kv_mode == 0 else 0.25, cos_tol=0.9999 if kv_mode == 0 else 0.999)
            assert len(g0_exp) == len(ref_exp) == len(fix.export_visits)
            for ei, (ge, re) in enumerate(zip(g0_exp, ref_exp)):
                _check_close(f"{kv_label} M={M} export[{ei}]", ge, re, max_abs_tol=tol_abs, cos_tol=tol_cos)
            if shist:
                # Check conv rollback history on visit 0 and last visit
                conv_abs = 0.05 if kv_mode == 0 else 0.50
                conv_cos = 0.999 if kv_mode == 0 else 0.995
                for vi in (0, fix.total_visits - 1):
                    _check_close(f"{kv_label} M={M} v{vi} conv_attn", c_g0[vi]["conv_attn"][1], c_ref[vi]["conv_attn"][1], max_abs_tol=conv_abs, cos_tol=conv_cos)
                    _check_close(f"{kv_label} M={M} v{vi} conv_mlp", c_g0[vi]["conv_mlp"][1], c_ref[vi]["conv_mlp"][1], max_abs_tol=conv_abs, cos_tol=conv_cos)

    print("\n================ [3/6] MULTI-M (1,4,6,8,12) & RING WRAP / TAU PARITY ================")
    fix = _MiniInkling2Fixture(ext, dev, kv_mode=2, seed=202)
    runner = fix.build_runner()
    c_ref = fix.alloc_cache(max_pages=8)
    c_run = fix.clone_cache(c_ref)
    fix.bind_cache(runner, c_run)
    bt = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    export_mask = sum(1 << v for v in fix.export_visits)

    # Advance past ring_size (128) & log_scaling_n_floor (32) in chunks of 12
    seq = 0
    for _ in range(12):  # 144 tokens > ring_size=128
        xw = (torch.randn(1, 12, fix.H, device=dev) * 0.4).half()
        sl = torch.tensor([seq], dtype=torch.int32, device=dev)
        fix.run_eager(xw, c_ref, 0, seq, bt, False, [])
        runner.forward(xw, slots, sl, bt, False, 0, True)
        seq += 12

    for M in (1, 4, 6, 8, 12):
        x = (torch.randn(1, M, fix.H, device=dev) * 0.4).half()
        sl = torch.tensor([seq], dtype=torch.int32, device=dev)
        ref_h, _ = fix.run_eager(x, c_ref, 0, seq, bt, M > 1, fix.export_visits)
        run_h, _ = runner.forward(x, slots, sl, bt, M > 1, export_mask, True)
        _check_close(f"wrap seq={seq} M={M} Aster5 (G1 vs ref)", run_h, ref_h, max_abs_tol=0.35, cos_tol=0.998)
        seq += M

    print("\n================ [4/6] DSparkDraftTree (M=11) READ-ONLY PARITY ================")
    from exllamav3.architecture.inkling2_mtp import build_dspark_tree_topology
    tree = build_dspark_tree_topology(
        anchor_id=100,
        primary_toks=[10, 20, 30, 40, 50],
        branch_specs=[(0, 11, [21, 31]), (2, 32, [42])],
        max_nodes=12,
    )
    td = tree.to_tensors(dev)
    M_tree = tree.num_nodes  # 11

    for kv_mode in (0, 2, 4):
        kv_label = kv_names[kv_mode]
        fix = _MiniInkling2Fixture(ext, dev, kv_mode=kv_mode, seed=300 + kv_mode)
        runner = fix.build_runner()
        c_base = fix.alloc_cache(max_pages=4)
        bt = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device=dev)
        slots = torch.tensor([0], dtype=torch.int32, device=dev)
        export_mask = sum(1 << v for v in fix.export_visits)

        # Warm up 20 history tokens identically in c_base
        seq0 = 0
        for step_m in (12, 8):
            xw = (torch.randn(1, step_m, fix.H, device=dev) * 0.4).half()
            fix.run_eager(xw, c_base, 0, seq0, bt, False, [])
            seq0 += step_m

        c_tree = fix.clone_cache(c_base)
        c_snap = fix.clone_cache(c_base)
        fix.bind_cache(runner, c_tree)

        x_tree = (torch.randn(1, M_tree, fix.H, device=dev) * 0.4).half()
        sl0 = torch.tensor([seq0], dtype=torch.int32, device=dev)
        t_h0, t_exp0 = runner.forward(
            x_tree, slots, sl0, bt, False, export_mask, False,
            td["tree_depths"], td["tree_attn_mask"], td["tree_sconv_parents"], True,
        )
        t_h1, t_exp1 = runner.forward(
            x_tree, slots, sl0, bt, False, export_mask, True,
            td["tree_depths"], td["tree_attn_mask"], td["tree_sconv_parents"], True,
        )
        _check_close(f"Tree {kv_label} (G1 vs G0)", t_h1, t_h0, max_abs_tol=0.025, cos_tol=0.9999)

        # Verify 100% read-only on ALL conv_* and KV buffers!
        for v in range(fix.total_visits):
            for kname in ("conv_k", "conv_v", "conv_attn", "conv_mlp"):
                assert torch.equal(c_tree[v][kname], c_snap[v][kname]), f"Tree mutated {kname} at visit {v}!"
            if c_tree[v]["is_local"]:
                assert torch.equal(c_tree[v]["k_ring"], c_snap[v]["k_ring"]), f"Tree mutated k_ring at visit {v}!"
                assert torch.equal(c_tree[v]["v_ring"], c_snap[v]["v_ring"]), f"Tree mutated v_ring at visit {v}!"
            else:
                assert torch.equal(c_tree[v]["k_cache"], c_snap[v]["k_cache"]), f"Tree mutated k_cache at visit {v}!"
                assert torch.equal(c_tree[v]["v_cache"], c_snap[v]["v_cache"]), f"Tree mutated v_cache at visit {v}!"
        print(f"  [PASS] Tree {kv_label} read-only invariant (0 bytes mutated across all 24 visits)")

        # Compare EVERY branch independently against branch-by-branch eager reference!
        tol_abs = 0.05 if kv_mode == 0 else 0.40  # quantized modes attend FP16 in-tree vs quant-dequant in eager
        tol_cos = 0.999 if kv_mode == 0 else 0.995
        for b_idx, branch in enumerate(tree.branches):
            c_br = fix.clone_cache(c_base)
            idx_t = torch.tensor(branch, dtype=torch.long, device=dev)
            x_br = x_tree.index_select(1, idx_t).contiguous()
            ref_bh, ref_bexp = fix.run_eager(x_br, c_br, 0, seq0, bt, False, fix.export_visits)
            got_bh = t_h1.index_select(1, idx_t)
            _check_close(f"Tree {kv_label} branch {b_idx} {branch}", got_bh, ref_bh, max_abs_tol=tol_abs, cos_tol=tol_cos)
            for ei in range(len(fix.export_visits)):
                _check_close(
                    f"Tree {kv_label} br{b_idx} export[{ei}]",
                    t_exp1[ei].index_select(1, idx_t), ref_bexp[ei],
                    max_abs_tol=tol_abs, cos_tol=tol_cos,
                )

    print("\n================ [5/6] commit_tree_path() LOSSLESS CONTINUATION ================")
    # Commit secondary branch [0, 6, 7, 8] on FP16 and Aster5, then decode 3 more M=1 steps!
    for kv_mode in (0, 2):
        kv_label = kv_names[kv_mode]
        fix = _MiniInkling2Fixture(ext, dev, kv_mode=kv_mode, seed=400 + kv_mode)
        runner = fix.build_runner()
        c_base = fix.alloc_cache(max_pages=4)
        bt = torch.tensor([[1, 2, 0, 3]], dtype=torch.int32, device=dev)
        slots = torch.tensor([0], dtype=torch.int32, device=dev)
        export_mask = sum(1 << v for v in fix.export_visits)

        xw = (torch.randn(1, 10, fix.H, device=dev) * 0.4).half()
        fix.run_eager(xw, c_base, 0, 0, bt, False, [])
        seq0 = 10

        c_tree = fix.clone_cache(c_base)
        c_lin = fix.clone_cache(c_base)
        fix.bind_cache(runner, c_tree)

        x_tree = (torch.randn(1, M_tree, fix.H, device=dev) * 0.4).half()
        winning = [0, 6, 7, 8]
        win_t = torch.tensor(winning, dtype=torch.int32, device=dev)
        win_l = torch.tensor(winning, dtype=torch.long, device=dev)

        runner.forward(
            x_tree, slots, torch.tensor([seq0], dtype=torch.int32, device=dev), bt,
            False, export_mask, True,
            td["tree_depths"], td["tree_attn_mask"], td["tree_sconv_parents"], True,
        )
        comm_exp = runner.commit_tree_path(slots, torch.tensor([seq0], dtype=torch.int32, device=dev), bt, win_t)
        ref_h_win, ref_exp_win = fix.run_eager(x_tree.index_select(1, win_l).contiguous(), c_lin, 0, seq0, bt, False, fix.export_visits)
        for ei in range(len(fix.export_visits)):
            _check_close(f"Commit {kv_label} export[{ei}]", comm_exp[ei], ref_exp_win[ei], max_abs_tol=0.06 if kv_mode == 0 else 0.25, cos_tol=0.999 if kv_mode == 0 else 0.995)

        # Now decode 3 more M=1 steps after commit and compare against clean linear reference!
        seq_c = seq0 + len(winning)
        for step in range(3):
            x_nxt = (torch.randn(1, 1, fix.H, device=dev) * 0.4).half()
            sl = torch.tensor([seq_c], dtype=torch.int32, device=dev)
            got_nxt, _ = runner.forward(x_nxt, slots, sl, bt, False, export_mask, True)
            ref_nxt, _ = fix.run_eager(x_nxt, c_lin, 0, seq_c, bt, False, fix.export_visits)
            _check_close(f"Post-commit {kv_label} step+{step+1}", got_nxt, ref_nxt, max_abs_tol=0.06 if kv_mode == 0 else 0.25, cos_tol=0.999 if kv_mode == 0 else 0.995)
            seq_c += 1

    print("\n================ [6/6] 200-STEP MULTI-TURN HIP GRAPH STABILITY STRESS TEST ================")
    fix = _MiniInkling2Fixture(ext, dev, kv_mode=2, seed=505)
    runner_g0 = fix.build_runner()
    runner_g1 = fix.build_runner()
    export_mask = sum(1 << v for v in fix.export_visits)
    bt = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)

    worst_diff = 0.0
    worst_cos = 1.0
    total_steps = 0
    for turn in range(4):
        # Allocate brand-new cache + PyTorch allocator churn between turns!
        churn = [torch.empty((1024, 1024), dtype=torch.float32, device=dev) for _ in range(4)]
        del churn
        c0 = fix.alloc_cache(max_pages=8)
        c1 = fix.clone_cache(c0)
        fix.bind_cache(runner_g0, c0)
        fix.bind_cache(runner_g1, c1)
        seq = 0
        for s in range(50):
            if s % 15 == 10:
                # Tree verify + commit
                xt = (torch.randn(1, M_tree, fix.H, device=dev) * 0.4).half()
                sl = torch.tensor([seq], dtype=torch.int32, device=dev)
                h0, _ = runner_g0.forward(xt, slots, sl, bt, False, export_mask, False, td["tree_depths"], td["tree_attn_mask"], td["tree_sconv_parents"], True)
                h1, _ = runner_g1.forward(xt, slots, sl, bt, False, export_mask, True,  td["tree_depths"], td["tree_attn_mask"], td["tree_sconv_parents"], True)
                acc = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
                runner_g0.commit_tree_path(slots, sl, bt, acc)
                runner_g1.commit_tree_path(slots, sl, bt, acc)
                seq += 3
            elif s % 7 == 3:
                xm = (torch.randn(1, 6, fix.H, device=dev) * 0.4).half()
                sl = torch.tensor([seq], dtype=torch.int32, device=dev)
                h0, _ = runner_g0.forward(xm, slots, sl, bt, True, export_mask, False)
                h1, _ = runner_g1.forward(xm, slots, sl, bt, True, export_mask, True)
                seq += 6
            else:
                x1 = (torch.randn(1, 1, fix.H, device=dev) * 0.4).half()
                sl = torch.tensor([seq], dtype=torch.int32, device=dev)
                h0, _ = runner_g0.forward(x1, slots, sl, bt, False, export_mask, False)
                h1, _ = runner_g1.forward(x1, slots, sl, bt, False, export_mask, True)
                seq += 1
            d = float((h1.float() - h0.float()).abs().max().item())
            c_step = float(F.cosine_similarity(h1.float().reshape(1, -1), h0.float().reshape(1, -1)).item())
            worst_diff = max(worst_diff, d)
            worst_cos = min(worst_cos, c_step)
            assert d <= 0.15 and c_step >= 0.9985, f"HIP Graph divergence at turn={turn} step={s}: max_abs={d} cos={c_step}"
            total_steps += 1
    hits, caps, arena_b = runner_g1.stats()
    print(f"  [PASS] {total_steps} multi-turn steps (4 turns, allocator churn, M=1/6/11+commit): worst_diff={worst_diff:.6f}, worst_cos={worst_cos:.7f}, graph_hits={hits}, captures={caps}, arena={arena_b/1e6:.2f} MB")


# ==============================================================================
# Real Profile B Parity + Latency Benchmark (`--model-dir`)
# ==============================================================================


@torch.inference_mode()
def run_profile_b(ext, model_dir: str, kv_format: str, occ_list: list[int], dev: torch.device, bench_only: bool = False):
    from exllamav3.model.config import Config
    from exllamav3.model.model import Model
    from exllamav3.cache import Cache, CacheLayer_fp16, CacheLayer_quant
    from exllamav3.cache.aster import CacheLayer_aster
    from exllamav3.cache.turbo4 import CacheLayer_turbo4
    from exllamav3.architecture.inkling2_mtp import build_dspark_tree_topology

    print(f"\n================ PROFILE B VALIDATION & BENCHMARK ({kv_format}) ================")
    src_dir = Path("src").resolve()
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    cfg = Config.from_directory(model_dir)
    prepare_loaded_module = None
    try:
        from quantlab.methods.exl3.compat import install as install_compat, prepare_loaded_module as _prep_mod
        install_compat(
            cfg,
            native_smallm=True,
            native_smallm_max_rows=9,
            native_smallm_codebooks=(0, 2),
            native_smallm_highbit=True,
            native_smallm_k8=True,
            native_packed_mid=True,
            native_packed_prefill=True,
        )
        prepare_loaded_module = _prep_mod
    except Exception as exc:
        print(f"  [WARN] quantlab compat install skipped: {exc}")

    model = Model.from_config(cfg)
    max_ctx = max(max(occ_list) + 256, 2048)
    max_ctx = ((max_ctx + 255) // 256) * 256
    if kv_format == "fp16":
        cache_kw = {"layer_type": CacheLayer_fp16}
    elif kv_format == "q4":
        cache_kw = {"layer_type": CacheLayer_quant, "k_bits": 4, "v_bits": 4}
    elif kv_format == "turbo4":
        cache_kw = {"layer_type": CacheLayer_turbo4, "k_bits": 4, "v_bits": 4, "compand_a": 0, "qjl": False}
    elif kv_format == "turbo4_qjl":
        cache_kw = {"layer_type": CacheLayer_turbo4, "k_bits": 4, "v_bits": 4, "compand_a": 0, "qjl": True}
    else:
        cache_kw = {"layer_type": CacheLayer_aster, "k_bits": 5, "v_bits": 5, "compand_a": 0}

    cache = Cache(model, max_num_tokens=max_ctx, max_batch_size=1, max_history=12, **cache_kw)
    model.load(device=dev)
    if prepare_loaded_module is not None:
        for mod in model.modules:
            prepare_loaded_module(mod)
    torch.cuda.synchronize()
    print(f"  Loaded Profile B + {kv_format} cache (max_ctx={max_ctx}), VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    # 1. Parity check on real weights: Eager Python vs Runner GRAPH=0 vs Runner GRAPH=1
    prompt_ids = torch.tensor([[1, 234, 567, 890, 1234, 42, 99, 1001]], dtype=torch.long)
    export_layers = [5, 23, 41, 48]

    def _run_mode(runner_env: str, graph_env: str, ids: torch.Tensor, past_len: int, rs, tree=None):
        os.environ["EXL3_INKLING2_DECODE_RUNNER"] = runner_env
        os.environ["EXL3_INKLING2_DECODE_GRAPH"] = graph_env
        params = {
            "attn_mode": "flash_attn",
            "batch_shape": (1, max_ctx),
            "cache": cache,
            "past_len": past_len,
            "recurrent_states": [rs],
            "export_state_layers": export_layers,
        }
        if tree is not None:
            params["dspark_tree"] = tree
        logits = model.forward(ids, params)
        return logits, params.get("export_states", [])

    # Prefill 8 tokens once into slot 0, stash, then run M=1 & M=6 parity from identical snapshot
    rs0 = cache.get_new_state()
    model.prefill(prompt_ids, {
        "attn_mode": "flash_attn",
        "batch_shape": (1, max_ctx),
        "cache": cache,
        "past_len": 0,
        "recurrent_states": [rs0],
    })
    stashed = rs0.stash()
    # Snapshot global KV page 0 (only 2D+ paged tensors; skip 1D read-only codebooks)
    g_snaps = {
        k: [(t[:1].clone() if (t is not None and t.ndim >= 2) else None) for t in cl.get_tensors()]
        for k, cl in cache.layers.items()
    }

    def _restore_slot0():
        rs0.position = prompt_ids.shape[1]
        rs0.unstash(stashed)
        for k, cl in cache.layers.items():
            for dst, src in zip(cl.get_tensors(), g_snaps[k]):
                if src is not None:
                    dst[:1].copy_(src)

    tree = build_dspark_tree_topology(
        anchor_id=100,
        primary_toks=[101, 102, 103, 104, 105],
        branch_specs=[(0, 201, [202, 203]), (2, 303, [304])],
        max_nodes=12,
    )
    td = tree.to_tensors(dev)
    t_ids = td["token_ids"].unsqueeze(0).cpu()

    if not bench_only:
        for M in (1, 6):
            toks = torch.tensor([[100 + i for i in range(M)]], dtype=torch.long)
            _restore_slot0()
            l_eager, e_eager = _run_mode("0", "0", toks, prompt_ids.shape[1], rs0)
            _restore_slot0()
            l_g0, e_g0 = _run_mode("1", "0", toks, prompt_ids.shape[1], rs0)
            _restore_slot0()
            l_g1, e_g1 = _run_mode("1", "1", toks, prompt_ids.shape[1], rs0)

            top_e = l_eager.argmax(dim=-1).tolist()
            top_0 = l_g0.argmax(dim=-1).tolist()
            top_1 = l_g1.argmax(dim=-1).tolist()
            print(f"    ProfileB M={M} top-1: eager={top_e} g0={top_0} g1={top_1}")
            for ei, (ge, ee) in enumerate(zip(e_g0, e_eager)):
                _check_close(f"ProfileB M={M} export[{ei}] (v={export_layers[ei]})", ge, ee, max_abs_tol=2.5, cos_tol=0.999)
            _check_close(f"ProfileB M={M} logits (G0 vs Eager)", l_g0, l_eager, max_abs_tol=1.5, cos_tol=0.999)
            _check_close(f"ProfileB M={M} logits (G1 vs G0)", l_g1, l_g0, max_abs_tol=0.01 if M == 1 else 0.55, cos_tol=0.999995 if M == 1 else 0.9999)
            assert top_0 == top_1, f"G1 vs G0 top-1 mismatch: {top_0} vs {top_1}"

            if M == 1:
                # 10x back-to-back unsynchronized G1 replay determinism check (proves 0 stream races!)
                worst_rep = 0.0
                for rep in range(10):
                    _restore_slot0()
                    l_rep, _ = _run_mode("1", "1", toks, prompt_ids.shape[1], rs0)
                    worst_rep = max(worst_rep, float((l_rep.float() - l_g0.float()).abs().max().item()))
                print(f"  [PASS] ProfileB M=1 10x back-to-back G1 vs G0 determinism: worst_abs={worst_rep:.6f}")
                assert worst_rep <= 1e-3, f"Non-deterministic M=1 G1 replay: worst_abs={worst_rep}"

        # Real-weight DSparkDraftTree (M=11) parity + commit_dspark_tree_path check
        _restore_slot0()
        lt_g1, _ = _run_mode("1", "1", t_ids, prompt_ids.shape[1], rs0, tree=td)
        for bi, br in enumerate(tree.branches):
            _restore_slot0()
            br_ids = torch.tensor([tree.branch_token_ids[bi]], dtype=torch.long)
            lb_eager, _ = _run_mode("0", "0", br_ids, prompt_ids.shape[1], rs0)
            idx_t = torch.tensor(br, dtype=torch.long, device=lt_g1.device)
            _check_close(f"ProfileB Tree br{bi} (G1 vs Eager)", lt_g1.index_select(1, idx_t), lb_eager, max_abs_tol=3.0, cos_tol=0.998)

    # Zero all global KV pages before timing sweeps so high-occ pages contain clean finite values (0 NaNs/subnormals)
    for cl in cache.layers.values():
        for t in cl.get_tensors():
            if t is not None and t.ndim >= 2:
                t.zero_()
    torch.cuda.synchronize()

    # 2. Decode Latency Benchmark Table (Eager vs Runner GRAPH=0 vs Runner GRAPH=1)
    print(f"\n  {'occ':>7s} | {'mode':<12s} | {'Eager ms':>9s} | {'Run G0 ms':>9s} | {'Run G1 ms':>9s} | {'Speedup':>8s} | {'G1 tok/s':>9s}")
    print("  " + "-" * 78)
    for occ in occ_list:
        for M, is_tree in ((1, False), (4, False), (6, False), (8, False), (12, False), (11, True)):
            ids_b = t_ids if is_tree else torch.tensor([[100 + i for i in range(M)]], dtype=torch.long)
            label = f"Tree M={M}" if is_tree else f"Lin  M={M}"

            def _make_fn(r_env: str, g_env: str):
                os.environ["EXL3_INKLING2_DECODE_RUNNER"] = r_env
                os.environ["EXL3_INKLING2_DECODE_GRAPH"] = g_env
                def _step():
                    rs0.position = occ
                    step_params = {
                        "attn_mode": "flash_attn",
                        "batch_shape": (1, max_ctx),
                        "cache": cache,
                        "past_len": occ,
                        "recurrent_states": [rs0],
                        "export_state_layers": export_layers,
                    }
                    if is_tree:
                        step_params["dspark_tree"] = td
                    model.forward(ids_b, step_params)

                return _step

            e_ms = float("nan") if is_tree else _bench_ms(_make_fn("0", "0"), warmup=3, iters=12)
            g0_ms = _bench_ms(_make_fn("1", "0"), warmup=3, iters=15)
            g1_ms = _bench_ms(_make_fn("1", "1"), warmup=3, iters=20)
            spd = (e_ms / g1_ms) if not is_tree else float("nan")
            tps = (M * 1000.0 / g1_ms)
            e_s = f"{e_ms:9.2f}" if not is_tree else "      n/a"
            sp_s = f"{spd:7.2f}x" if not is_tree else "     n/a"
            print(f"  {occ:7d} | {label:<12s} | {e_s} | {g0_ms:9.2f} | {g1_ms:9.2f} | {sp_s} | {tps:9.1f}")

    hits, caps, arena_b = model._decode_runner.stats()
    print(f"\n  Runner stats: graph_hits={hits}, captures={caps}, arena+moe_ws={arena_b/1e6:.2f} MB, peak_vram={torch.cuda.max_memory_allocated()/1024**3:.2f} GiB")


def main():
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Track A.1 Decode Runner verification & benchmark")
    ap.add_argument("--ext-so", type=str, default=None, help="Path to compiled exllamav3_ext*.so")
    ap.add_argument("--ext-dir", type=str, default=None, help="Directory containing exllamav3_ext*.so")
    ap.add_argument("--source-dir", type=str, default="vendor/rocm-exl3", help="ExLlamaV3 Python source root")
    ap.add_argument("--model-dir", type=str, default=None, help="Optional Profile B model directory for real-weight check & bench")
    ap.add_argument("--kv-mode", type=str, default="aster5", choices=["fp16", "q4", "aster5", "turbo4", "turbo4_qjl"])
    ap.add_argument("--occ-list", type=str, default="0,16384", help="Comma-separated context occupancies for Profile B bench")
    ap.add_argument("--skip-synthetic", action="store_true", help="Skip synthetic tests when running --model-dir")
    ap.add_argument("--bench-only", action="store_true", help="Skip Profile B parity checks and run only latency table")
    args = ap.parse_args()

    so_path = _resolve_so_path(args.ext_so, args.ext_dir)
    ext = load_ext(so_path, Path(args.source_dir))
    assert torch.cuda.is_available(), "ROCm/CUDA GPU required"
    dev = torch.device("cuda:0")
    print(f"Loaded {so_path} on {torch.cuda.get_device_name(0)}")

    if not args.skip_synthetic:
        run_synthetic_suite(ext, so_path, dev)

    if args.model_dir:
        occ_list = [int(x.strip()) for x in args.occ_list.split(",") if x.strip()]
        run_profile_b(ext, args.model_dir, args.kv_mode, occ_list, dev, bench_only=args.bench_only)

    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
