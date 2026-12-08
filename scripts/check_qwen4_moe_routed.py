"""Qwen4 fused routed MoE decode (softmax top-k routing) against the existing decode path.

For every MoE layer of a converted Qwen4 model, single-token inputs go through
BlockSparseMLP.forward twice: with `softmax_routed_decode` (exl3_moe_grouped_decode_routed,
routing_act SOFTMAX) and without it (routing_std + grouped decode). Reports the relative
difference of the outputs; both paths compute the same routing and expert math, so the
difference should be at FP16 rounding level, except where a near-tie flips an expert.

Run with scripts/run_qwen4_exl3.sh on a build exporting quantlab_exl3_moe_routing_softmax_abi.
Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--samples", type = int, default = 16)
    p.add_argument("--tol", type = float, default = 2e-2, help = "max median relative difference per layer")
    p.add_argument("--rows", type = int, default = 1, help = "tokens per forward (the routed decode covers 1-12)")
    args = p.parse_args()

    import qwen4_engine
    from exllamav3.architecture.qwen4 import Qwen4Block

    with qwen4_engine.gpu_lease("qwen4-moe-routed-check"):
        cfg, model, _ = qwen4_engine.load(args.model_dir)
        assert os.environ.get("EXL3_MOE_ROUTING_SOFTMAX") == "1", "binary lacks the softmax routing ABI"
        g = torch.Generator(device = "cuda").manual_seed(0)
        worst, report = 0.0, []
        for m in model.modules:
            if not isinstance(m, Qwen4Block):
                continue
            mlp = m.mlp
            rels = []
            for _ in range(args.samples):
                y = (torch.randn((1, args.rows, mlp.hidden_size), generator = g, device = "cuda") * 0.5).half()
                mlp.softmax_routed_decode = True
                a = mlp.forward(y, {}).float()
                mlp.softmax_routed_decode = False
                b = mlp.forward(y, {}).float()
                mlp.softmax_routed_decode = True
                rels.append(((a - b).norm() / b.norm()).item())
            rels.sort()
            med = rels[len(rels) // 2]
            worst = max(worst, med)
            report.append(dict(layer = m.layer_idx, median_rel = round(med, 6), max_rel = round(rels[-1], 6)))
        ok = worst <= args.tol
        print(json.dumps(dict(layers = len(report), worst_median_rel = round(worst, 6),
                              max_rel = max(r["max_rel"] for r in report), pass_ = ok)))
        for r in report:
            if r["median_rel"] > args.tol / 4:
                print(r)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
