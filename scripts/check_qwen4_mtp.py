"""Qwen4 MTP draft, teacher-forced: how often the draft's next-token prediction matches the target.

The target prefills a Phase 0 prompt through the paged cache and exports its pre-mixer residual
R at every position (the final mixer's input). The draft then runs over the same tokens with
its own cache: at position p it takes token p and R[p - 1] (zeros at p = 0), as the generator's
MTP prefill does, and its output at p predicts token p + 1, the same token the target predicts
at p. Reported: agreement of the draft's argmax with the quantized target's argmax and with the
BF16 reference argmax, over all positions and over trained (assistant) targets. Agreement with
the target is the acceptance rate of one draft token per round.

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--prompts", nargs = "+", default = None)
    p.add_argument("--chunk", type = int, default = 128)
    p.add_argument("--output-json", type = Path, default = None)
    args = p.parse_args()

    import qwen4_engine
    from exllamav3 import Model, Cache

    P = torch.load(args.ref / "prompts.pt", weights_only = False)
    trained = torch.load(args.ref / "trained_masks.pt", weights_only = False)
    names = args.prompts or P["names"]
    max_len = max(P["ids"][n].shape[1] for n in names)
    ct = (max_len + 255) // 256 * 256
    report = dict(model_dir = str(args.model_dir), prompts = {})
    with qwen4_engine.gpu_lease("qwen4-mtp-check"):
        cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = ct)
        draft = Model.from_config(cfg, component = "mtp")
        draft.attach_to(model)
        dcache = Cache(draft, max_num_tokens = ct, max_batch_size = 1)
        draft.load(device = "cuda:0")
        from quantlab.methods.exl3.compat import prepare_loaded_module
        for m in draft.modules:
            prepare_loaded_module(m)
        mixer_key = next(iter(draft.draft_verifier_params["export_state_norm_keys"]))
        report["vram_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        lm = model.modules[model.logit_layer_idx]
        for n in names:
            ids = P["ids"][n]
            T = ids.shape[1]
            # Target: logits and pre-mixer residuals at every position
            tlog, hid, rs = [], [], None
            for p0 in range(0, T, args.chunk):
                prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, ct), "past_len": p0,
                       "export_state_norm_keys": {mixer_key}}
                if rs is not None:
                    prm["recurrent_states"] = rs
                tlog.append(model.forward(ids[:, p0:p0 + args.chunk], prm)[0].float().cpu())
                hid.append(prm["export_states"][-1])
                rs = prm["recurrent_states"]
            for r in rs:
                r.free()
            R = torch.cat(hid, dim = 1)                                         # (1, T, 8192) half
            shifted = torch.cat([torch.zeros_like(R[:, :1]), R[:, :-1]], dim = 1)
            # Draft, teacher-forced over the same tokens
            dlog = []
            for p0 in range(0, T, args.chunk):
                prm = {"attn_mode": "flash_attn", "cache": dcache, "batch_shape": (1, ct), "past_len": p0,
                       "target_hidden": shifted[:, p0:p0 + args.chunk].contiguous()}
                state = draft.forward(ids[:, p0:p0 + args.chunk], prm)
                dlog.append(lm.forward(draft.head_input(state, prm), {}).float()[0].cpu())
            V = cfg.vocab_size
            d_arg = torch.cat(dlog)[:, :V].argmax(-1)
            t_arg = torch.cat(tlog)[:, :V].argmax(-1)
            ref_arg = torch.load(args.ref / f"logits_{n}.pt", mmap = True)[:, :V].argmax(-1)
            tm = torch.cat([trained[n][1:], torch.tensor([False])])
            valid = torch.ones(T, dtype = torch.bool)
            valid[0] = False                                                    # no residual before token 0
            def rate(a, b, m):
                m = m & valid
                return round(float((a[m] == b[m]).float().mean()), 4) if m.any() else None
            row = dict(tokens = T,
                       vs_target = rate(d_arg, t_arg, valid), vs_target_assistant = rate(d_arg, t_arg, tm),
                       vs_bf16 = rate(d_arg, ref_arg, valid), vs_bf16_assistant = rate(d_arg, ref_arg, tm),
                       target_vs_bf16_assistant = rate(t_arg, ref_arg, tm))
            report["prompts"][n] = row
            print(f"{n}: {json.dumps(row)}", flush = True)
    print(json.dumps({k: v for k, v in report.items() if k != "prompts"}))
    if args.output_json:
        args.output_json.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
