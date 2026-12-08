"""Phase 1: Qwen4 cached forward vs uncached forward (tiny checkpoint).

The same token sequence runs once uncached (one shot) and through the paged KV cache +
recurrent state in several chunkings: one shot, fixed chunks, token by token. The sequence
crosses group-of-4 boundaries, the tiny model's QSA budget (sparse selection) and an EOS (PLE
n-gram reset), so QSA's cached K/V and indexer keys, the PLE token history and conv state, and
GDN state all carry across chunk boundaries.

Per-layer teacher forcing: each module (PLE, decoder layers) is fed, chunk by chunk, exactly
the input it received in the uncached run, and its output is compared with the uncached
output. A wrong state carry shows as a large error at chunk boundaries; a correct one stays at
fp16 noise (different matrix shapes round differently). End-to-end logits are reported too,
for information: on random weights small differences flip MoE routing and grow.

Run with scripts/run_qwen4_exl3.sh.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, default = ROOT / ".runtime/qwen4-tiny")
    p.add_argument("--ref", type = Path, default = None, help = "reference.pt with the prompts (default: in --model-dir)")
    p.add_argument("--chunks", default = "0,5,4,1", help = "chunk sizes to test; 0 = one shot")
    p.add_argument("--tol", type = float, default = 3e-2, help = "p95 per-token relative error per layer")
    p.add_argument("--control", choices = ("none", "drop-ple", "drop-qsa"), default = "none",
                   help = "negative control: lose the PLE state or the QSA cache between chunks (must FAIL)")
    args = p.parse_args()

    import qwen4_engine
    from exllamav3.architecture.qwen4 import Qwen4Block
    from exllamav3.modules.arch_specific.qwen4 import Qwen4PLE
    from exllamav3.model.model import advance_recurrent_states

    ref = torch.load(args.ref or args.model_dir / "reference.pt", weights_only = False)
    ids = max(ref["prompts"], key = lambda t: t.shape[1])                    # longest tiny prompt
    T = ids.shape[1]
    max_tokens = 512
    cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = max_tokens)
    eos_at = (ids[0] == cfg.eos_token_id).nonzero().flatten().tolist()
    print(f"prompt T={T}, QSA budget {cfg.indexer_budget}, group {cfg.indexer_compress_ratio}, EOS at {eos_at}")
    print(f"fused shared gate: {model.modules[model.first_block_idx].mlp.fused_shared_gate}, "
          f"extension {sys.modules['exllamav3_ext'].__file__}")

    tracked = [m for m in model.modules if isinstance(m, (Qwen4Block, Qwen4PLE))]
    name = lambda m: "PLE" if isinstance(m, Qwen4PLE) else f"L{m.layer_idx}"  # noqa: E731

    # Uncached run, capturing every tracked module's input and output
    ins, outs = {}, {}
    params = {"attn_mode": "flash_attn_nc"}
    x = model.prepare_inputs(ids, params)
    for m in model.modules:
        x = m.prepare_for_device(x, params)
        if m in tracked:
            ins[name(m)] = x.clone()
        x = m.forward(x, params)
        if m in tracked:
            outs[name(m)] = x.float().cpu()
    uncached_logits = x[0].float().cpu()

    ok = True
    for chunk in [int(c) for c in args.chunks.split(",")]:
        size = T if chunk == 0 else chunk
        rs, got, e2e = None, {name(m): [] for m in tracked}, []
        for p0 in range(0, T, size):
            part = ids[:, p0:p0 + size]
            n = part.shape[1]
            # Teacher-forced per-layer pass
            prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, max_tokens), "past_len": p0}
            if rs is not None:
                prm["recurrent_states"] = rs
            model.prepare_inputs(part, prm)
            for m in tracked:
                y = m.forward(ins[name(m)][:, p0:p0 + n].clone(), prm)
                got[name(m)].append(y.float().cpu())
            advance_recurrent_states(part, prm, model)
            rs = prm["recurrent_states"]
            if args.control == "drop-ple":
                for m in tracked:
                    if isinstance(m, Qwen4PLE):
                        m._state(prm)[0].clear(rs[0].slot)
            elif args.control == "drop-qsa":
                for layer in cache.layers.values():
                    for t in layer.get_tensors():
                        t.zero_()
        for r in rs:
            r.free()
        # End-to-end cached pass (information only)
        rs = None
        for p0 in range(0, T, size):
            prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, max_tokens), "past_len": p0}
            if rs is not None:
                prm["recurrent_states"] = rs
            e2e.append(model.forward(ids[:, p0:p0 + size], prm)[0].float().cpu())
            rs = prm["recurrent_states"]
        for r in rs:
            r.free()
        e2e = torch.cat(e2e)
        e2e_top1 = float((e2e.argmax(-1) == uncached_logits.argmax(-1)).float().mean())

        # Criterion on the 95th percentile of per-token error: a wrong carry corrupts most tokens
        # after a chunk boundary, while a single MoE routing near-tie flipped by fp16 rounding
        # moves one token (tiny model, layer 1 token 9: 2nd/3rd expert gap 9e-5)
        worst = []
        for m in tracked:
            c = torch.cat(got[name(m)], dim = 1)[0]
            f = outs[name(m)][0]
            per_tok = (c - f).flatten(1).abs().amax(1) / f.abs().amax()
            worst.append((name(m), float(per_tok.quantile(0.95)), float(per_tok.max()), int(per_tok.argmax())))
        bad = [w for w in worst if w[1] > args.tol]
        ok &= not bad
        label = "one-shot" if chunk == 0 else f"chunk {chunk}"
        print(f"  {label}: per-layer p95 " + " ".join(f"{n}={v:.1e}" for n, v, _, _ in worst) +
              f" (max {max(w[2] for w in worst):.1e}) | end-to-end same top-1 {e2e_top1:.3f} -> "
              f"{'ok' if not bad else 'MISMATCH ' + str(bad)}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
