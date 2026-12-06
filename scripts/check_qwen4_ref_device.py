"""Run a prefix of a saved reference prompt on the GPU and the CPU side by side.

Diagnoses the Phase 0 reference: each decoder layer is read once and applied
on both devices to the same prompt prefix, and the 8192-wide residuals are
compared after every layer. The GPU logits are also checked against the
saved full-length reference (causal, so the prefix must match), and the
next-token loss at the worst positions is reported for both devices.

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

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument("--ref", type=Path, default=ROOT / ".runtime/qwen4-ref")
    p.add_argument("--prompt", default="long_code")
    p.add_argument("--tokens", type=int, default=1040)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()

    cfg = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))["text_config"]
    config = H.make_text_config(cfg)
    loader = H.CheckpointLoader(args.ckpt)
    P = torch.load(args.ref / "prompts.pt", weights_only=False)
    ids = P["ids"][args.prompt][:, : args.tokens]
    T = ids.shape[1]
    devs = [torch.device("cuda"), torch.device("cpu")]

    embed_w = loader.top(f"{H.CKPT_PREFIX}embed_tokens.weight")
    states = {}
    for d in devs:
        rotary = M.Qwen4MoeTextRotaryEmbedding(config).to(d)
        states[d.type] = H._prepare_prompt(config, rotary, embed_w.to(d), ids, d, torch.float32)
    del embed_w

    per_layer = []
    rms = {d.type: [] for d in devs}
    t0 = time.time()
    for li in range(config.num_hidden_layers):
        state = loader.layer_state(li)
        for d in devs:
            with torch.device("meta"):
                layer = M.Qwen4MoeTextDecoderLayer(config, li)
            gather = None
            if layer.ple is not None:
                gather = H.RowGather(loader.ngram_store(li), d, torch.float32)
                layer.ple.ple_embedding.ngram_embedding = gather
            H._materialize(layer, state, d, torch.float32)
            layer.eval()
            st = states[d.type]
            st["hidden"] = layer(
                st["hidden"],
                position_embeddings=st["position_embeddings"],
                attention_mask=st["attention_mask"],
                conv_mask=st["conv_mask"],
                cache=None,
                ple_input_ids=st["ple_input_ids"],
            )
            rms[d.type].append(st["hidden"][0].float().pow(2).mean(-1).sqrt().cpu())
            if gather is not None:
                gather.store.close()
            del layer, gather
        g = states["cuda"]["hidden"][0].float().cpu()
        c = states["cpu"]["hidden"][0].float()
        diff = (g - c).norm(dim=-1) / c.norm(dim=-1).clamp_min(1e-30)
        per_layer.append(dict(layer=li, rel_max=float(diff.max()), rel_median=float(diff.median()),
                              worst_pos=int(diff.argmax())))
        print(f"[{time.time() - t0:7.1f}s] layer {li:02d} gpu-vs-cpu rel diff median={diff.median():.2e} "
              f"max={diff.max():.2e} @ {int(diff.argmax())}", flush=True)
        torch.cuda.empty_cache()

    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(config, use_combine=False)
    mixer_state = {
        k: loader.top(f"{H.CKPT_PREFIX}hyper_connection_mixer.{k}")
        for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")
    }
    lm_head = loader.top("lm_head.weight")
    logits = {}
    for d in devs:
        H._materialize(mixer, mixer_state, d, torch.float32)
        mixed = mixer(states[d.type]["hidden"])
        logits[d.type] = H.lm_head_logits(mixed[0], lm_head.to(d))

    saved = torch.load(args.ref / f"logits_{args.prompt}.pt", mmap=True)[:T].float()
    tgt = ids[0, 1:]

    def nll(lg: torch.Tensor) -> torch.Tensor:
        return -F.log_softmax(lg[:-1].float(), -1).gather(1, tgt[:, None])[:, 0]

    n_saved, n_gpu, n_cpu = nll(saved), nll(logits["cuda"]), nll(logits["cpu"])
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())  # noqa: E731
    worst = torch.topk(n_saved, 12).indices.sort().values
    result = dict(
        prompt=args.prompt,
        tokens=T,
        gpu_vs_saved_logits_rel=rel(logits["cuda"], saved),
        cpu_vs_gpu_logits_rel=rel(logits["cpu"], logits["cuda"]),
        ppl=dict(saved=float(n_saved.mean().exp()), gpu=float(n_gpu.mean().exp()), cpu=float(n_cpu.mean().exp())),
        over10=dict(saved=int((n_saved > 10).sum()), gpu=int((n_gpu > 10).sum()), cpu=int((n_cpu > 10).sum())),
        worst=[dict(pos=int(i), saved=float(n_saved[i]), gpu=float(n_gpu[i]), cpu=float(n_cpu[i])) for i in worst],
        per_layer=per_layer,
    )
    # Residual RMS by layer at the worst positions versus the median position.
    rms_cpu = torch.stack(rms["cpu"])  # [layers, T]
    med = rms_cpu.median(dim=1).values
    result["rms_ratio_at_worst"] = {
        int(i): [round(float(x), 2) for x in (rms_cpu[:, i] / med).tolist()] for i in worst[:6]
    }
    print(json.dumps({k: v for k, v in result.items() if k != "per_layer"}, indent=1))
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
