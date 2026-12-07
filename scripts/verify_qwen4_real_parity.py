"""Phase 1 real-weight parity: the EXL3 Qwen4 architecture on the BF16 checkpoint vs the Phase 0 reference.

One streamed pass (each decoder layer loaded once, uncached, fp16 activations in fp32 streams):

- single-layer replay on the short prompts: engine layer i (with the PLE in front of layer 1)
  is fed the saved Phase 0 residual after layer i-1 and compared with the saved residual
  after layer i (per-token relative error, p50/p95/max). Errors do not compound, so this is
  the per-layer criterion (two correct fp32 runs already drift end to end; VALIDATION.md);
- end to end on every prompt, the 3,996-token one included (past the 2,051-token sparse
  boundary): final logits against the saved BF16 logits, mean KLD(ref || engine) and
  same-top-1, overall and on trained (assistant) tokens;
- the PLE's n-gram row ids against the saved ones (exact).

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


@contextmanager
def gpu_lease(lock: Path, run: str):
    lock.parent.mkdir(parents = True, exist_ok = True)
    nonce = uuid.uuid4().hex
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, "w") as fh:
        json.dump({"pid": os.getpid(), "run": run, "nonce": nonce}, fh)
    try:
        yield
    finally:
        try:
            if json.loads(lock.read_text()).get("nonce") == nonce:
                lock.unlink()
        except (OSError, ValueError):
            pass


def token_rel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.float().cpu().flatten(1), b.float().cpu().flatten(1)
    return (a - b).abs().amax(dim = 1) / b.abs().amax().clamp_min(1e-12)


@torch.no_grad()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--ckpt", type = Path, default = Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--output-json", type = Path, default = ROOT / ".runtime/qwen4-ref/phase1_real_parity.json")
    p.add_argument("--skip-long", action = "store_true", help = "leave the 3,996-token prompt out of the end-to-end run")
    p.add_argument("--save-logits", type = Path, default = None,
                   help = "directory for the engine's end-to-end logits (fp16 .pt per prompt), as a baseline for quantized runs")
    p.add_argument("--lease", type = Path, default = ROOT / "artifacts/locks/local-gpu.lock")
    args = p.parse_args()

    from exllamav3 import Config, Model
    from exllamav3.architecture.qwen4 import Qwen4Block
    from exllamav3.modules.arch_specific.qwen4 import Qwen4PLE

    device = torch.device("cuda")
    P = torch.load(args.ref / "prompts.pt", weights_only = False)
    meta = json.loads((args.ref / "meta.json").read_text())
    names = [n for n in P["names"] if not (args.skip_long and n == "long_code")]
    replay_names = [n for n in names if meta["hidden_positions"][n] == meta["lengths"][n]]
    hidden = {n: torch.load(args.ref / f"hidden_{n}.pt", weights_only = False)["layers"] for n in replay_names}

    cfg = Config.from_directory(str(args.ckpt))
    model = Model.from_config(cfg)
    mods = model.modules
    H = cfg.hc_count

    def params(ids):
        prm = {"attn_mode": "flash_attn_nc"}
        model.prepare_inputs(ids, prm)
        return prm

    def streams(x_flat):
        return x_flat.to(device).float().view(1, x_flat.shape[0], H, -1).contiguous()

    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.1f}s] {msg}", flush = True)  # noqa: E731
    report = dict(layers = [], end_to_end = {}, ngram_rows = {})

    with gpu_lease(args.lease, "qwen4-phase1-real-parity"):
        # Embedding + stream expansion
        embed, expand = mods[0], mods[1]
        embed.load(device)
        state = {}
        for n in names:
            ids = P["ids"][n]
            prm = params(ids)
            state[n] = expand.forward(embed.forward(ids.to(device), prm), prm).cpu()
        embed.unload()
        log("embeddings done")

        pending_ple = None
        li = -1
        for m in mods[2:-2]:
            if isinstance(m, Qwen4PLE):
                pending_ple = m
                continue
            assert isinstance(m, Qwen4Block)
            li = m.layer_idx
            if pending_ple is not None:
                pending_ple.load(device)
            m.load(device)
            row = dict(layer = li)
            # Single-layer replay (short prompts)
            errs = []
            for n in replay_names:
                ids = P["ids"][n]
                # Layer 0 input: the embedding streams (engine-computed; a lookup and a broadcast)
                x = state[n].to(device) if li == 0 else streams(hidden[n][li - 1])
                prm = params(ids)
                if pending_ple is not None:
                    x = pending_ple.forward(x, prm)
                    rows_ok = torch.equal(pending_ple.last_rows[0].cpu(), P["ngram_rows"][n][0].cpu())
                    report["ngram_rows"][n] = rows_ok
                y = m.forward(x, prm)[0].flatten(-2)
                errs.append(token_rel(y, hidden[n][li]))
            e = torch.cat(errs)
            row.update(p50 = float(e.median()), p95 = float(e.quantile(0.95)), max = float(e.max()))
            # End to end (all prompts)
            for n in names:
                ids = P["ids"][n]
                prm = params(ids)
                x = state[n].to(device)
                if pending_ple is not None:
                    x = pending_ple.forward(x, prm)
                    if n not in report["ngram_rows"]:
                        report["ngram_rows"][n] = torch.equal(pending_ple.last_rows[0].cpu(), P["ngram_rows"][n][0].cpu())
                state[n] = m.forward(x, prm).cpu()
            m.unload()
            if pending_ple is not None:
                pending_ple.unload()
                pending_ple = None
            torch.cuda.empty_cache()
            report["layers"].append(row)
            log(f"layer {li:02d} replay p50 {row['p50']:.1e} p95 {row['p95']:.1e} max {row['max']:.1e}")

        # Mixer + lm_head, end-to-end logits vs saved BF16 logits
        mixer, head = mods[-2], mods[-1]
        mixer.load(device)
        head.load(device)
        # Trained-token masks from Qwen's own tokenizer (Phase 0 reference environment)
        trained = torch.load(args.ref / "trained_masks.pt", weights_only = False)
        for n in names:
            ids = P["ids"][n]
            prm = params(ids)
            ref_logits = torch.load(args.ref / f"logits_{n}.pt", mmap = True)
            T = ids.shape[1]
            mixed = mixer.forward(state[n].to(device), prm)
            kld, agree = torch.empty(T), torch.empty(T, dtype = torch.bool)
            saved = [] if args.save_logits else None
            for s in range(0, T, 256):
                e = min(T, s + 256)
                lg = head.forward(mixed[:, s:e], prm)[0].float()[:, : ref_logits.shape[-1]]
                if saved is not None:
                    saved.append(lg.half().cpu())
                rl = ref_logits[s:e].float().to(device)
                lp_r, lp_e = F.log_softmax(rl, -1), F.log_softmax(lg, -1)
                kld[s:e] = (lp_r.exp() * (lp_r - lp_e)).sum(-1).cpu()
                agree[s:e] = (lg.argmax(-1) == rl.argmax(-1)).cpu()
            if saved is not None:
                args.save_logits.mkdir(parents = True, exist_ok = True)
                torch.save(torch.cat(saved), args.save_logits / f"logits_{n}.pt")
            # prediction at position t scores token t+1
            tm = torch.cat([trained[n][1:], torch.tensor([False])])
            report["end_to_end"][n] = dict(
                tokens = T,
                kld_mean = float(kld.mean()), kld_p99 = float(kld.quantile(0.99)),
                same_top1 = float(agree.float().mean()),
                assistant_kld_mean = float(kld[tm].mean()) if tm.any() else None,
                assistant_same_top1 = float(agree[tm].float().mean()) if tm.any() else None,
            )
            log(f"{n}: T={T} KLD {report['end_to_end'][n]['kld_mean']:.4f} same-top1 {report['end_to_end'][n]['same_top1']:.4f} "
                f"(assistant KLD {report['end_to_end'][n]['assistant_kld_mean']}, top1 {report['end_to_end'][n]['assistant_same_top1']})")
        mixer.unload()
        head.unload()

    report["elapsed_s"] = round(time.time() - t0, 1)
    report["ngram_source"] = cfg.engram_path or "bf16-shards"
    args.output_json.write_text(json.dumps(report, indent = 2), encoding = "utf-8")
    worst = max(report["layers"], key = lambda r: r["p95"])
    print(json.dumps(dict(worst_layer = worst, ngram_rows = report["ngram_rows"], end_to_end = report["end_to_end"]), indent = 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
