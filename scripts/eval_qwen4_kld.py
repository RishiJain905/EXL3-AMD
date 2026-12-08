"""Phase 2: KLD and same-top-1 of a converted Qwen4 EXL3 model on the Phase 0 prompts.

Loads the model as the runtime does (scripts/qwen4_engine.py: native capability probe and WSL
compat dispatch), runs every Phase 0 prompt through the paged cache in chunks (bounded
activation memory next to the weights), and compares the logits at every position with:

- the BF16 reference (`.runtime/qwen4-ref/logits_<name>.pt`), and
- the unquantized engine with the same n-gram source (`--baseline`, e.g. the fp16+engram
  logits saved by scripts/verify_qwen4_real_parity.py --save-logits), which isolates the cost
  of quantization from the engine's own floor and the engram's.

Reported per prompt, over all positions and over trained (assistant) targets.

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


def compare(lg: torch.Tensor, ref: torch.Tensor, tm: torch.Tensor) -> dict:
    """lg, ref: (T, V) logits; tm: (T,) bool trained-target mask. KLD(ref || lg).
    On the CPU: the model leaves almost no free VRAM next to a 248k-entry vocabulary."""
    T = lg.shape[0]
    kld = torch.empty(T)
    agree = torch.empty(T, dtype = torch.bool)
    for s in range(0, T, 128):
        e = min(T, s + 128)
        a, b = lg[s:e].float(), ref[s:e].float()
        lp_a, lp_b = F.log_softmax(a, -1), F.log_softmax(b, -1)
        kld[s:e] = (lp_b.exp() * (lp_b - lp_a)).sum(-1)
        agree[s:e] = a.argmax(-1) == b.argmax(-1)
    return dict(kld = round(float(kld.mean()), 5), top1 = round(float(agree.float().mean()), 4),
                assistant_kld = round(float(kld[tm].mean()), 5) if tm.any() else None,
                assistant_top1 = round(float(agree[tm].float().mean()), 4) if tm.any() else None)


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--baseline", type = Path, default = ROOT / ".runtime/qwen4-ref/engine_fp16_engram")
    p.add_argument("--chunk", type = int, default = 512)
    p.add_argument("--output-json", type = Path, required = True)
    p.add_argument("--prompts", nargs = "+", default = None, help = "subset of the Phase 0 prompt names")
    p.add_argument("--save-logits", type = Path, default = None, help = "write fp16 logits_<name>.pt here")
    p.add_argument("--vs-logits", type = Path, default = None,
                   help = "also compare with another run's --save-logits directory (e.g. A/B of two builds)")
    args = p.parse_args()

    import qwen4_engine

    P = torch.load(args.ref / "prompts.pt", weights_only = False)
    trained = torch.load(args.ref / "trained_masks.pt", weights_only = False)
    max_len = max(P["ids"][n].shape[1] for n in P["names"])
    cache_tokens = (max_len + 255) // 256 * 256
    report = dict(model_dir = str(args.model_dir), prompts = {})
    t0 = time.time()
    with qwen4_engine.gpu_lease(f"qwen4-kld:{args.model_dir.name}"):
        cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = cache_tokens)
        report["load_s"] = round(time.time() - t0, 1)
        report["vram_after_load_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        report["ngram_source"] = cfg.engram_path
        report["ext_so"] = sys.modules["exllamav3_ext"].__file__
        report["fused_shared_gate"] = model.modules[model.first_block_idx].mlp.fused_shared_gate
        for n in args.prompts or P["names"]:
            ids = P["ids"][n]
            T = ids.shape[1]
            outs, rs = [], None
            for p0 in range(0, T, args.chunk):
                prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, cache_tokens), "past_len": p0}
                if rs is not None:
                    prm["recurrent_states"] = rs
                outs.append(model.forward(ids[:, p0:p0 + args.chunk], prm)[0].half().cpu())
                rs = prm["recurrent_states"]
            for r in rs:
                r.free()
            lg = torch.cat(outs)
            tm = torch.cat([trained[n][1:], torch.tensor([False])])
            ref = torch.load(args.ref / f"logits_{n}.pt", mmap = True)
            V = ref.shape[-1]
            row = dict(tokens = T, vs_bf16 = compare(lg[:, :V], ref, tm))
            base_path = args.baseline / f"logits_{n}.pt"
            if base_path.is_file():
                row["vs_engine_fp16"] = compare(lg[:, :V], torch.load(base_path, mmap = True)[:, :V], tm)
            if args.vs_logits:
                row["vs_other_run"] = compare(lg[:, :V], torch.load(args.vs_logits / f"logits_{n}.pt", mmap = True)[:, :V], tm)
            if args.save_logits:
                args.save_logits.mkdir(parents = True, exist_ok = True)
                torch.save(lg[:, :V].clone(), args.save_logits / f"logits_{n}.pt")
            report["prompts"][n] = row
            print(f"{n}: T={T} {json.dumps(row)}", flush = True)
        report["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    report["elapsed_s"] = round(time.time() - t0, 1)
    args.output_json.parent.mkdir(parents = True, exist_ok = True)
    args.output_json.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "prompts"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
