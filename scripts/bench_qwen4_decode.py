"""Qwen4 single-token decode speed, optionally with per-module GPU time (Phase 3 baseline).

Prefills a Phase 0 prompt through the paged cache, then decodes greedily one token at a time
(argmax on the device, one host sync per token as in real generation). Reports warm tokens per
second. With --profile, HIP events around each module's forward attribute GPU time to: GDN and
QSA attention, MoE, PLE, final mixer, lm_head, and the rest of each block (hyper-connection
mixing, inject and residual writes). Event timing adds a little overhead; use the plain run for
speed and the profiled run for proportions.

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--prompt", default = "coding", help = "Phase 0 prompt name")
    p.add_argument("--tokens", type = int, default = 96)
    p.add_argument("--warmup", type = int, default = 16)
    p.add_argument("--chunk", type = int, default = 128, help = "prefill chunk")
    p.add_argument("--profile", action = "store_true")
    p.add_argument("--output-json", type = Path, default = None)
    args = p.parse_args()

    import qwen4_engine
    from exllamav3.architecture.qwen4 import Qwen4Block
    from exllamav3.modules.arch_specific.qwen4 import Qwen4PLE, Qwen4GatedResidual

    P = torch.load(args.ref / "prompts.pt", weights_only = False)
    ids = P["ids"][args.prompt]
    T = ids.shape[1]
    cache_tokens = (T + args.tokens + args.warmup + 255) // 256 * 256
    with qwen4_engine.gpu_lease(f"qwen4-decode-bench:{args.model_dir.name}"):
        cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = cache_tokens)
        mlp0 = model.modules[model.first_block_idx].mlp
        report = dict(model_dir = str(args.model_dir), prompt = args.prompt, prompt_tokens = T,
                      ext_so = sys.modules["exllamav3_ext"].__file__,
                      fused_shared_gate = mlp0.fused_shared_gate)
        blk0 = model.modules[model.first_block_idx]
        report["hc_native"] = bool(getattr(blk0.attn_hc, "native", False))
        gdn0 = next(m.attn for m in model.modules if isinstance(m, Qwen4Block) and m.attn.__class__.__name__ != "Qwen4QSA")
        report["gdn_native_norm"] = bool(gdn0.norm.native_gate)
        report["gdn_bc"] = getattr(gdn0, "bc", None) is not None
        qsa0 = next((m.attn for m in model.modules if isinstance(m, Qwen4Block) and m.attn.__class__.__name__ == "Qwen4QSA"), None)
        report["qsa_fused_rope_ready"] = qsa0 is not None and getattr(qsa0, "q_norm_raw", None) is not None

        events = []                                     # (category, start, end) of the current step
        timing = {"on": False}

        def wrap(m, category, attr = "forward"):
            orig = getattr(m, attr)

            def fwd(*a, **k):
                if not timing["on"]:
                    return orig(*a, **k)
                s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                s.record()
                y = orig(*a, **k)
                e.record()
                events.append((category, s, e))
                return y
            setattr(m, attr, fwd)

        if args.profile:
            for m in model.modules:
                if isinstance(m, Qwen4Block):
                    wrap(m, "block total")
                    is_qsa = m.attn.__class__.__name__ == "Qwen4QSA"
                    wrap(m.attn, "QSA" if is_qsa else "GDN")
                    if is_qsa:
                        wrap(m.attn, "QSA: selection (indexer)", "selection")
                        for lin in ("q_proj", "k_proj", "v_proj", "index_qk_proj", "o_proj"):
                            wrap(getattr(m.attn, lin), "QSA: projections")
                    wrap(m.mlp, "MoE")
                    if getattr(m.mlp, "shared_experts", None) is not None:
                        wrap(m.mlp.shared_experts, "MoE: shared expert")
                    if getattr(m.mlp, "shared_gate", None) is not None:
                        wrap(m.mlp.shared_gate, "MoE: shared gate projection")
                    for hc in (m.attn_hc, m.mlp_hc):
                        wrap(hc, "HC mix (all)", "mix")
                        wrap(hc, "HC residual write", "apply_")
                        wrap(hc.down, "HC down linear")
                        wrap(hc.up, "HC up linear")
                        wrap(hc.inject, "HC inject linear")
                elif isinstance(m, Qwen4PLE):
                    wrap(m, "PLE")
                    wrap(m, "PLE: n-gram rows (host hash, gather, upload)", "embeddings")
                elif isinstance(m, Qwen4GatedResidual):
                    wrap(m, "final mixer")
                elif m.key == "lm_head":
                    wrap(m, "lm_head")
                else:
                    wrap(m, m.__class__.__name__)

        def forward(chunk, past, rs):
            prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, cache_tokens), "past_len": past}
            if rs is not None:
                prm["recurrent_states"] = rs
            out = model.forward(chunk, prm)
            return out, prm["recurrent_states"]

        rs = None
        for p0 in range(0, T, args.chunk):
            logits, rs = forward(ids[:, p0:p0 + args.chunk], p0, rs)
        nxt = logits[:, -1:].argmax(-1).cpu()
        past = T
        generated = []
        step_times = []
        totals = defaultdict(float)
        for i in range(args.warmup + args.tokens):
            measured = i >= args.warmup
            timing["on"] = args.profile and measured
            events.clear()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits, rs = forward(nxt, past, rs)
            nxt = logits[:, -1:].argmax(-1).cpu()          # host sync, as in generation
            t1 = time.perf_counter()
            past += 1
            generated.append(int(nxt))
            if measured:
                step_times.append(t1 - t0)
                torch.cuda.synchronize()
                for cat, s, e in events:
                    totals[cat] += s.elapsed_time(e)
        for r in rs:
            r.free()

        n = len(step_times)
        ms = sum(step_times) / n * 1000
        report.update(decode_tokens = n, ms_per_token = round(ms, 3), tokens_per_s = round(1000 / ms, 2),
                      profiled = args.profile)
        if args.profile:
            per_tok = {k: v / n for k, v in totals.items()}
            block = per_tok.pop("block total", 0.0)
            mix = per_tok.pop("HC mix (all)", 0.0)
            lin = sum(per_tok.get(k, 0.0) for k in ("HC down linear", "HC up linear", "HC inject linear"))
            per_tok["HC mix glue (norm, casts, silu, sigmoid, mean)"] = mix - lin
            if "QSA" in per_tok:
                per_tok["QSA: rest (rope, cache I/O, attention)"] = per_tok["QSA"] - per_tok.get(
                    "QSA: selection (indexer)", 0.0) - per_tok.get("QSA: projections", 0.0)
            inner = sum(per_tok.get(k, 0.0) for k in ("GDN", "QSA", "MoE", "HC residual write")) + mix
            per_tok["block other"] = block - inner
            in_block = ("GDN", "QSA", "MoE", "MoE: shared expert", "MoE: shared gate projection", "QSA: selection (indexer)", "PLE: n-gram rows (host hash, gather, upload)", "QSA: projections",
                        "QSA: rest (rope, cache I/O, attention)", "HC residual write", "HC down linear", "HC up linear",
                        "HC inject linear", "HC mix glue (norm, casts, silu, sigmoid, mean)", "block other")
            gpu = block + sum(v for k, v in per_tok.items() if k not in in_block)
            report["gpu_ms_per_token"] = round(gpu, 3)
            report["host_gap_ms_per_token"] = round(ms - gpu, 3)
            report["breakdown_ms_per_token"] = {k: round(v, 3) for k, v in sorted(per_tok.items(), key = lambda kv: -kv[1])}
        report["text"] = model.config.tokenizer.decode(torch.tensor(generated)) if hasattr(model.config, "tokenizer") else None
        report["generated_ids"] = generated[:32]
    print(json.dumps({k: v for k, v in report.items() if k not in ("text", "generated_ids")}, indent = 1))
    if args.output_json:
        args.output_json.parent.mkdir(parents = True, exist_ok = True)
        args.output_json.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
