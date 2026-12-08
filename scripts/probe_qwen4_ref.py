"""Behavioural probes for the Qwen4 BF16 reference, all in one checkpoint pass.

Each probe is a raw token sequence (no chat template) whose next-token loss
has an obvious expected shape:

  copy      a ~300-token Python block given twice; the second copy must be
            predicted almost perfectly by any working transformer/GDN stack
  count     "1, 2, 3, ..., 80"
  reason    "Reasoning effort is set to off." raw, and after <|endoftext|>

`--variants` adds chains run on the same tokens with one change, so a single
pass can test a hypothesis (e.g. `swap_gate_up` swaps the halves of every
routed expert's fused gate_up_proj).

Run with scripts/run_qwen4_reference.sh.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import qwen4_ref_harness as H  # must precede transformers

import torch
import torch.nn.functional as F

from transformers.models.qwen4_moe import modeling_qwen4_moe as M
import build_qwen4_reference as B

ROOT = Path(__file__).resolve().parent.parent
EOT = 248044

COPY_SOURCE = ROOT / "vendor/rocm-exl3/exllamav3/modules/gated_delta_net.py"


def probes(tok) -> dict[str, tuple[torch.Tensor, int]]:
    """name -> (ids [1, T], first position scored separately as the 'tail')."""
    enc = lambda s: tok.encode(s, allow_special_tokens=False)  # noqa: E731
    lines = COPY_SOURCE.read_text(encoding="utf-8").splitlines(keepends=True)
    block, n = [], 0
    for line in lines[40:]:
        block.append(line)
        n += len(enc(line))
        if n >= 300:
            break
    block_ids = enc("".join(block))
    copy = block_ids + enc("\n\n# The same code again:\n\n") + block_ids
    count = enc(", ".join(str(i) for i in range(1, 81)))
    reason = enc("Reasoning effort is set to off.\n\nYou are a helpful assistant.")
    out = {
        "copy": (torch.tensor([copy]), len(copy) - len(block_ids)),
        "count": (torch.tensor([count]), len(count) // 2),
        "reason": (torch.tensor([reason]), 0),
        "reason_eot": (torch.tensor([[EOT] + reason]), 1),
    }
    return out


def swap_gate_up(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    s = dict(state)
    w = s["mlp.experts.gate_up_proj"]
    half = w.shape[1] // 2
    s["mlp.experts.gate_up_proj"] = torch.cat([w[:, half:], w[:, :half]], dim=1)
    return s


VARIANTS = {"base": None, "swap_gate_up": swap_gate_up}


@torch.no_grad()
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument("--variants", nargs="*", default=["base"])
    p.add_argument("--variant-probes", nargs="*", default=["copy", "reason"],
                   help="probes also run under each non-base variant")
    p.add_argument("--output-json", type=Path, default=ROOT / ".runtime/qwen4-ref/probes.json")
    args = p.parse_args()

    device = torch.device("cuda")
    cfg = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))["text_config"]
    config = H.make_text_config(cfg)
    loader = H.CheckpointLoader(args.ckpt)
    tok = B.load_tokenizer(args.ckpt)
    P = probes(tok)

    chains = []  # (variant, probe)
    for v in args.variants:
        for name in P:
            if v == "base" or name in args.variant_probes:
                chains.append((v, name))
    embed_w = loader.top(f"{H.CKPT_PREFIX}embed_tokens.weight").to(device)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config).to(device)
    states = {c: H._prepare_prompt(config, rotary, embed_w, P[c[1]][0], device, torch.float32) for c in chains}
    del embed_w

    t0 = time.time()
    for li in range(config.num_hidden_layers):
        base_state = loader.layer_state(li)
        for v in args.variants:
            fn = VARIANTS[v]
            state = fn(base_state) if fn else base_state
            with torch.device("meta"):
                layer = M.Qwen4MoeTextDecoderLayer(config, li)
            gather = None
            if layer.ple is not None:
                gather = H.RowGather(loader.ngram_store(li), device, torch.float32)
                layer.ple.ple_embedding.ngram_embedding = gather
            H._materialize(layer, state, device, torch.float32)
            layer.eval()
            for c in chains:
                if c[0] != v:
                    continue
                st = states[c]
                st["hidden"] = layer(st["hidden"], position_embeddings=st["position_embeddings"],
                                     attention_mask=st["attention_mask"], conv_mask=st["conv_mask"],
                                     cache=None, ple_input_ids=st["ple_input_ids"])
            if gather is not None:
                gather.store.close()
            del layer, gather
            torch.cuda.empty_cache()
        print(f"[{time.time() - t0:7.1f}s] layer {li:02d} done", flush=True)

    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(config, use_combine=False)
    H._materialize(mixer, {k: loader.top(f"{H.CKPT_PREFIX}hyper_connection_mixer.{k}")
                           for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")},
                   device, torch.float32)
    lm_head = loader.top("lm_head.weight").to(device)
    results = {}
    for c in chains:
        ids, split = P[c[1]]
        logits = H.lm_head_logits(mixer(states[c]["hidden"])[0], lm_head)
        lp = F.log_softmax(logits[:-1].float(), -1)
        tgt = ids[0, 1:]
        nll = -lp.gather(1, tgt[:, None])[:, 0]
        pred = lp.argmax(-1)
        head, tail = nll[: max(split - 1, 0)], nll[max(split - 1, 0):]
        r = dict(
            tokens=int(ids.shape[1]),
            ppl_all=float(nll.mean().exp()),
            top1_all=float((pred == tgt).float().mean()),
            ppl_tail=float(tail.mean().exp()) if len(tail) else None,
            top1_tail=float((pred[max(split - 1, 0):] == tgt[max(split - 1, 0):]).float().mean()) if len(tail) else None,
            over10_tail=int((tail > 10).sum()),
            eot_argmax=int((pred == EOT).sum()),
            first_tokens=[dict(target=tok.decode([int(tgt[i])]), pred=tok.decode([int(pred[i])]), nll=round(float(nll[i]), 2))
                          for i in range(min(8, len(tgt)))],
        )
        results[f"{c[0]}/{c[1]}"] = r
        print(c, json.dumps({k: v for k, v in r.items() if k != "first_tokens"}), flush=True)
        print("   ", r["first_tokens"], flush=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
