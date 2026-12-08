"""Repro for the fused shared-expert gate kernels against torch (Qwen4 port, 2026-12-06).

`add_sigmoid_gate_proj` (x * sigmoid(y @ w) + z) is wrong on gfx1101: its block reduction
(`block_reduce_sum_broadcast_f`) lets every lane of warp 0 write `shared[0]`. The unfused
`add_sigmoid_gate` (precomputed gate logit) is exact. See docs/QWEN4-PORT-SCOPE.md, Phase 3.

    wsl -d EXL3-Runtime -- bash scripts/run_qwen4_exl3.sh check_sigmoid_gate_proj.py
"""

import torch
from exllamav3.ext import exllamav3_ext as ext

torch.manual_seed(0)
print("add_sigmoid_gate_proj (fused projection + gate):")
for dim in (128, 256, 512, 1024, 2048, 4096):
    for rows in (1, 7, 32):
        x = torch.randn(rows, dim, device="cuda", dtype=torch.float)
        y = (torch.randn(rows, dim, device="cuda") * 0.05).half()
        w = (torch.randn(dim, 1, device="cuda") * 0.05).half()
        z = torch.zeros(rows, dim, device="cuda", dtype=torch.float)
        ext.add_sigmoid_gate_proj(x, y, z, w)
        want = torch.sigmoid(y.float() @ w.float()) * x
        err = float((z - want).abs().max() / want.abs().max())
        print(f"  dim {dim:5d} rows {rows:3d}: rel {err:.2e}")
print("add_sigmoid_gate (precomputed gate logit):")
for dim in (256, 2048):
    for rows in (7, 64):
        x = torch.randn(rows, dim, device="cuda", dtype=torch.float)
        g = torch.randn(rows, 1, device="cuda")
        z = torch.zeros(rows, dim, device="cuda", dtype=torch.float)
        ext.add_sigmoid_gate(x, g, z)
        want = torch.sigmoid(g) * x
        err = float((z - want).abs().max() / want.abs().max())
        print(f"  dim {dim:5d} rows {rows:3d}: rel {err:.2e}")
