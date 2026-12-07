"""Qwen4 QSA gathered sparse decode (pooled-key plane) against the mask path, on real weights.

Prefills a Phase 0 prompt longer than the index budget through the paged cache, then decodes
single tokens. During each decode step every QSA layer runs twice on the same input: the mask
path (EXL3_QWEN4_QSA_POOL=0: re-pool all groups, attend over all N with a mask) and the
gathered path (selection from the cache's pooled-key plane, attention over the selected rows
only). Both write identical cache entries. Requires identical selected token sets and a small
output difference; the decode continues with the gathered path's output.

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--prompt", default = "long_code")
    p.add_argument("--steps", type = int, default = 8)
    p.add_argument("--tol", type = float, default = 1e-2, help = "max relative output difference")
    args = p.parse_args()

    import qwen4_engine
    from exllamav3.modules.arch_specific.qwen4 import Qwen4QSA

    P = torch.load(args.ref / "prompts.pt", weights_only = False)
    ids = P["ids"][args.prompt]
    T = ids.shape[1]
    cache_tokens = (T + args.steps + 255) // 256 * 256
    with qwen4_engine.gpu_lease("qwen4-qsa-sparse-check"):
        cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = cache_tokens)
        qsas = [m.attn for m in model.modules if isinstance(getattr(m, "attn", None), Qwen4QSA)]
        assert T > qsas[0].index_budget, "prompt must be longer than the index budget"
        stats = {q.layer_idx: dict(steps = 0, same_selection = 0, max_rel = 0.0) for q in qsas}
        dual = {"on": False}

        def wrap(q):
            orig = q.forward

            def fwd(x, params, *a, **k):
                if not dual["on"]:
                    return orig(x, params, *a, **k)
                os.environ["EXL3_QWEN4_QSA_POOL"] = "0"
                old = orig(x, params, *a, **k).float()
                sel_old = q.last_selection[0]
                os.environ["EXL3_QWEN4_QSA_POOL"] = "1"
                q.record_selection = True
                new = orig(x, params, *a, **k)
                sel_new = q.last_selection[0]
                st = stats[q.layer_idx]
                st["steps"] += 1
                st["same_selection"] += int(torch.equal(sel_old, sel_new))
                st["max_rel"] = max(st["max_rel"], ((new.float() - old).norm() / old.norm()).item())
                return new
            q.forward = fwd

        for q in qsas:
            wrap(q)

        rs = None

        def step(chunk, past):
            nonlocal rs
            prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, cache_tokens), "past_len": past}
            if rs is not None:
                prm["recurrent_states"] = rs
            out = model.forward(chunk, prm)
            rs = prm["recurrent_states"]
            return out

        for p0 in range(0, T, 128):
            logits = step(ids[:, p0:p0 + 128], p0)
        nxt = logits[:, -1:].argmax(-1).cpu()
        dual["on"] = True
        for i in range(args.steps):
            logits = step(nxt, T + i)
            nxt = logits[:, -1:].argmax(-1).cpu()
        for r in rs:
            r.free()
    os.environ.pop("EXL3_QWEN4_QSA_POOL", None)
    worst = max(s["max_rel"] for s in stats.values())
    all_same = all(s["same_selection"] == s["steps"] for s in stats.values())
    ok = all_same and worst <= args.tol
    print(json.dumps(dict(prompt_tokens = T, decode_steps = args.steps, qsa_layers = len(stats),
                          identical_selection = all_same, worst_rel = round(worst, 7), pass_ = ok)))
    for li, st in stats.items():
        print(li, st)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
