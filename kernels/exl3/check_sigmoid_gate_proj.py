"""Native fused shared-expert gate (`add_sigmoid_gate_proj`: z += x * sigmoid(y @ w)) against a
float64 CPU reference.

The kernel's block reduction (`block_reduce_sum_broadcast_f`, reduction.cuh) used to let every
lane of warp 0 write the broadcast slot, so most rows took a partial sum (2-60% error on
gfx1101). Builds exporting `quantlab_exl3_sigmoid_proj_reduce_abi` carry the lane-0 fix; an
older build fails this check. Used by Qwen3.5-MoE / Qwen3-Next style shared-expert gates and
by Qwen4 once its fused gate is re-enabled (docs/QWEN4-PORT-SCOPE.md, Phase 3).
"""
import hashlib
import math

import numpy as np


def run_checks(torch, extension):
    rng = np.random.default_rng(51973)
    records = []
    eps32 = float(np.finfo(np.float32).eps)

    def check(rows, dim, logit_scale, repeats=3):
        x = rng.normal(0, 1.0, (rows, dim)).astype(np.float32)
        y = rng.normal(0, 1.0, (rows, dim)).astype(np.float16)
        w = (rng.normal(0, 1.0, (dim, 1)) * logit_scale / math.sqrt(dim)).astype(np.float16)
        z0 = rng.normal(0, 0.5, (rows, dim)).astype(np.float32)

        products = y.astype(np.float64) * w[:, 0].astype(np.float64)
        logit = products.sum(-1, keepdims=True)
        gate = 1.0 / (1.0 + np.exp(-logit))
        expected = z0.astype(np.float64) + x.astype(np.float64) * gate
        # fp32 accumulation over dim terms in any order, the fast-exp sigmoid, and the final FMA
        logit_err = dim * eps32 * np.abs(products).sum(-1, keepdims=True) + 1e-6
        tol = np.abs(x) * (0.25 * logit_err + 1e-5) + 4 * eps32 * (np.abs(expected) + np.abs(z0))

        def guarded(shape):
            backing = torch.full((math.prod(shape) + 64,), 7.0, device='cuda', dtype=torch.float)
            return backing, backing[32:-32].view(shape)

        dx = torch.from_numpy(x).cuda()
        dy = torch.from_numpy(y).cuda()
        dw = torch.from_numpy(w).cuda()
        outputs = []
        for _ in range(repeats):
            backing, dz = guarded((rows, dim))
            dz.copy_(torch.from_numpy(z0))
            extension.add_sigmoid_gate_proj(dx, dy, dz, dw)
            torch.cuda.synchronize()
            assert bool((backing[:32] == 7.0).all() and (backing[-32:] == 7.0).all()), 'Canary overwritten'
            outputs.append(dz.cpu().numpy())
        actual = outputs[0]
        assert np.isfinite(actual).all()
        error = np.abs(actual.astype(np.float64) - expected)
        worst = int(np.argmax(error / tol))
        assert np.all(error <= tol), ('Fused sigmoid gate/reference', rows, dim,
                                      float(error.flat[worst]), float(tol.flat[worst]))
        for other in outputs[1:]:
            assert np.array_equal(other, actual), 'Fused sigmoid gate is not deterministic'
        records.append(dict(rows=rows, dim=dim, logit_scale=logit_scale,
                            max_abs_error=float(error.max()),
                            max_error_over_tol=float((error / tol).max()),
                            output_sha256=hashlib.sha256(actual.tobytes()).hexdigest()))

    for dim in (128, 256, 512, 1000, 2048, 3584, 4096, 5120):
        for rows in (1, 7, 32):
            check(rows, dim, 2.0)
    for logit_scale in (0.1, 8.0, 40.0):       # near 0.5, saturated, and the early-out region
        check(5, 2048, logit_scale)
    return records
