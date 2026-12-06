"""Phase 1 fast parity: the EXL3 Qwen4 architecture against transformers on the tiny checkpoint.

Loads `.runtime/qwen4-tiny` (scripts/make_qwen4_tiny_checkpoint.py) through
`Config.from_directory` exactly as the real model would load, and checks against
`reference.pt` (transformers' full `Qwen4MoeTextModel`):

- single-layer replay: every engine decoder layer (with the PLE in front of its layer) is fed
  transformers' saved input to that layer and compared with transformers' saved output, so
  errors do not compound. MoE routing can flip on near-ties under fp16, which moves single
  tokens a lot, so the criterion is on the 95th-percentile per-token error, with the max shown;
- the final mixer + lm_head on transformers' last residual (relative error, same-top-1);
- the n-gram row ids hashed by the PLE (exact);
- an end-to-end run for information only (random weights amplify routing flips).

Negative controls must fail the replay criterion: a silu GDN gate instead of sigmoid, and the
n-gram rows shifted by one.

Run with scripts/run_qwen4_exl3.sh.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def token_rel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-token max abs error relative to the reference's max abs value. a, b: (T, ...)."""
    a, b = a.float().cpu().flatten(1), b.float().cpu().flatten(1)
    return (a - b).abs().amax(dim = 1) / b.abs().amax().clamp_min(1e-12)


class Engine:
    def __init__(self, model_dir: Path, device: torch.device):
        from exllamav3 import Config, Model
        from exllamav3.architecture.qwen4 import Qwen4Block
        from exllamav3.modules.arch_specific.qwen4 import Qwen4PLE

        self.device = device
        cfg = Config.from_directory(str(model_dir))
        self.model = Model.from_config(cfg)
        for m in self.model.modules:
            m.load(device)
        mods = self.model.modules
        self.embed, self.expand = mods[0], mods[1]
        self.blocks = [m for m in mods if isinstance(m, Qwen4Block)]
        self.ple = {}
        for i, m in enumerate(mods):
            if isinstance(m, Qwen4PLE):
                nxt = next(b for b in mods[i + 1:] if isinstance(b, Qwen4Block))
                self.ple[nxt.layer_idx] = m
        self.mixer, self.head = mods[-2], mods[-1]
        self.H = cfg.hc_count

    def params(self, ids: torch.Tensor) -> dict:
        p = {"attn_mode": "flash_attn_nc"}
        self.model.prepare_inputs(ids, p)
        return p

    @torch.no_grad()
    def layer(self, li: int, x_flat: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """One decoder layer on a (T, H*D) transformers-layout residual."""
        p = self.params(ids)
        x = x_flat.to(self.device).float().view(1, x_flat.shape[0], self.H, -1).contiguous()
        if li in self.ple:
            x = self.ple[li].forward(x, p)
        x = self.blocks[li].forward(x, p)
        return x[0].flatten(-2)

    @torch.no_grad()
    def embed_streams(self, ids: torch.Tensor) -> torch.Tensor:
        p = self.params(ids)
        e = self.embed.forward(ids.to(self.device), p)
        return self.expand.forward(e, p)[0].flatten(-2)

    @torch.no_grad()
    def logits(self, x_flat: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        p = self.params(ids)
        x = x_flat.to(self.device).float().view(1, x_flat.shape[0], self.H, -1).contiguous()
        return self.head.forward(self.mixer.forward(x, p), p)[0].float()

    @torch.no_grad()
    def end_to_end(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_streams(ids)
        for li in range(len(self.blocks)):
            x = self.layer(li, x, ids)
        return self.logits(x, ids)


def replay(engine: Engine, ref: dict, tag: str, verbose: bool) -> dict:
    p95_worst, max_worst, logit_worst, top1, rows_ok = 0.0, 0.0, 0.0, [], True
    for pi, ids in enumerate(ref["prompts"]):
        layers = ref["layers"][pi]                                  # (L, T, H*D)
        inputs = [engine.embed_streams(ids)] + [layers[i] for i in range(layers.shape[0] - 1)]
        p95s, maxs = [], []
        for li in range(layers.shape[0]):
            err = token_rel(engine.layer(li, inputs[li], ids), layers[li])
            p95s.append(float(err.quantile(0.95)))
            maxs.append(float(err.max()))
        lg = engine.logits(layers[-1], ids)[:, : ref["logits"][pi].shape[-1]].cpu()
        r_logit = float((lg - ref["logits"][pi]).abs().max() / ref["logits"][pi].abs().max())
        agree = float((lg.argmax(-1) == ref["logits"][pi].argmax(-1)).float().mean())
        ple_rows = next(iter(engine.ple.values())).last_rows if engine.ple else None
        rows_match = ple_rows is not None and torch.equal(ple_rows[0].cpu(), ref["ngram_rows"][pi][0].cpu())
        p95_worst, max_worst = max(p95_worst, max(p95s)), max(max_worst, max(maxs))
        logit_worst = max(logit_worst, r_logit)
        top1.append(agree)
        rows_ok &= rows_match
        if verbose:
            print(f"  [{tag}] prompt {pi} T={ids.shape[1]}: layer p95 " + " ".join(f"{v:.1e}" for v in p95s) +
                  f" (max {max(maxs):.1e}) | head rel {r_logit:.1e} same-top1 {agree:.3f} | "
                  f"ngram rows {'ok' if rows_match else 'DIFF'}")
    return dict(p95 = p95_worst, max = max_worst, logit = logit_worst, top1 = min(top1), rows_ok = rows_ok)


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, default = ROOT / ".runtime/qwen4-tiny")
    p.add_argument("--p95-tol", type = float, default = 2e-2)
    p.add_argument("--logit-tol", type = float, default = 2e-2)
    args = p.parse_args()

    import exllamav3.modules.gated_rmsnorm as GN

    device = torch.device("cuda")
    ref = torch.load(args.model_dir / "reference.pt", weights_only = False)
    engine = Engine(args.model_dir, device)

    print("single-layer replay, engine vs transformers (tiny checkpoint):")
    res = replay(engine, ref, "sigmoid", True)
    ok = res["p95"] <= args.p95_tol and res["logit"] <= args.logit_tol and res["top1"] >= 0.99 and res["rows_ok"]
    print(f"  worst layer p95 {res['p95']:.2e} (max {res['max']:.2e}), head rel {res['logit']:.2e}, "
          f"min same-top1 {res['top1']:.3f}, ngram rows {'ok' if res['rows_ok'] else 'DIFF'} -> {'PASS' if ok else 'FAIL'}")

    # Negative control 1: silu GDN gate (torch path, under a test-only name)
    GN._GATE_ACTIVATIONS["silu-test"] = torch.nn.functional.silu
    gdn_norms = [b.attn.norm for b in engine.blocks if hasattr(b.attn, "norm")]
    for n in gdn_norms:
        n.activation = "silu-test"
    ctl1 = replay(engine, ref, "silu-gate", False)
    for n in gdn_norms:
        n.activation = "sigmoid"
    caught1 = ctl1["p95"] > args.p95_tol
    print(f"  control silu GDN gate: worst layer p95 {ctl1['p95']:.2e} -> {'detected' if caught1 else 'MISSED'}")

    # Negative control 2: n-gram rows shifted by one
    ple = next(iter(engine.ple.values()))
    real_gather = ple.row_source.gather
    ple.row_source.gather = lambda rows: real_gather((rows + 1) % ple.row_source.rows)
    ctl2 = replay(engine, ref, "rolled-rows", False)
    ple.row_source.gather = real_gather
    caught2 = ctl2["p95"] > args.p95_tol
    print(f"  control rolled n-gram rows: worst layer p95 {ctl2['p95']:.2e} -> {'detected' if caught2 else 'MISSED'}")

    print("end to end (information only):")
    for pi, ids in enumerate(ref["prompts"]):
        lg = engine.end_to_end(ids)[:, : ref["logits"][pi].shape[-1]].cpu()
        agree = float((lg.argmax(-1) == ref["logits"][pi].argmax(-1)).float().mean())
        print(f"  prompt {pi} T={ids.shape[1]}: same-top1 {agree:.3f}")

    passed = ok and caught1 and caught2
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
