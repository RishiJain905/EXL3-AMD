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
    p.add_argument("--compare", choices = ("pool", "rope"), default = "pool",
                   help = "pool: gathered vs mask path past the budget (default); rope: fused q/k norm + "
                          "RoPE vs PyTorch ops (EXL3_QWEN4_QSA_FUSED_ROPE), at the --prompt's length")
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
        if args.compare == "pool":
            assert T > qsas[0].index_budget, "prompt must be longer than the index budget"
        env_key = "EXL3_QWEN4_QSA_POOL" if args.compare == "pool" else "EXL3_QWEN4_QSA_FUSED_ROPE"
        assert qsas[0].q_norm_raw is not None or args.compare == "pool", "fused RoPE is not available"
        stats = {q.layer_idx: dict(steps = 0, same_selection = 0, max_rel = 0.0) for q in qsas}
        dual = {"on": False}

        def wrap(q):
            orig = q.forward

            def fwd(x, params, *a, **k):
                if not dual["on"]:
                    return orig(x, params, *a, **k)
                os.environ[env_key] = "0"
                q.record_selection = True
                old = orig(x, params, *a, **k).float()
                sel_old = q.last_selection[0] if q.last_selection else None
                os.environ[env_key] = "1"
                calls["rope"] = 0
                new = orig(x, params, *a, **k)
                sel_new = q.last_selection[0] if q.last_selection else None
                st = stats[q.layer_idx]
                st["steps"] += 1
                st["fused_calls"] = st.get("fused_calls", 0) + calls["rope"]
                st["same_selection"] += int(sel_old is None and sel_new is None
                                            or (sel_old is not None and sel_new is not None and torch.equal(sel_old, sel_new)))
                st["max_rel"] = max(st["max_rel"], ((new.float() - old).norm() / old.norm()).item())
                return new
            q.forward = fwd

        calls = {"rope": 0}
        from exllamav3.modules.arch_specific import qwen4 as Q
        real_ext = Q.ext

        class ExtProxy:
            def __getattr__(self, k):
                if k == "rope":
                    def rope(*a, **kw):
                        calls["rope"] += 1
                        return real_ext.rope(*a, **kw)
                    return rope
                return getattr(real_ext, k)
        Q.ext = ExtProxy()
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
    os.environ.pop(env_key, None)
    worst = max(s["max_rel"] for s in stats.values())
    all_same = all(s["same_selection"] == s["steps"] for s in stats.values())
    fused_seen = all(s.get("fused_calls", 0) > 0 for s in stats.values()) if args.compare == "rope" else True
    ok = all_same and worst <= args.tol and fused_seen
    print(json.dumps(dict(prompt_tokens = T, decode_steps = args.steps, qsa_layers = len(stats),
                          compare = args.compare, identical_selection = all_same, fused_active = fused_seen,
                          worst_rel = round(worst, 7), pass_ = ok)))
    for li, st in stats.items():
        print(li, st)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
