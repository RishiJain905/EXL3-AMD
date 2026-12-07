"""Fused Qwen4 hyper-connection kernels (rocm/qwen4_ops.hip) against a float64 CPU reference.

qwen4_hc_norm (per-stream RMSNorm with (1 + w), FP16 out, rsqrt scale), qwen4_hc_silu,
qwen4_hc_mix (sigmoid gate, mean over streams) and qwen4_hc_apply (inject-scaled residual
write, FP16 and FP32 block outputs, strided inject logits), at decode and prefill row counts.
"""
import hashlib
import math

import numpy as np


def run_checks(torch, extension):
    rng = np.random.default_rng(40417)
    records = []
    eps = 1e-6
    f32 = float(np.finfo(np.float32).eps)

    def rel(a, b):
        return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))

    def guarded(shape, dtype):
        backing = torch.full((math.prod(shape) + 64,), 11, device='cuda', dtype=dtype)
        return backing, backing[32:-32].view(shape)

    def canaries(*backings):
        for b in backings:
            assert bool((b[:32] == 11).all() and (b[-32:] == 11).all()), 'Canary overwritten'

    for M, H, D, L in ((1, 4, 2048, 256), (3, 4, 2048, 256), (8, 4, 2048, 256), (33, 4, 2048, 256), (2, 4, 256, 64)):
        x = (rng.normal(0, 1, (M, H, D)) * rng.uniform(0.1, 30, (M, H, 1))).astype(np.float32)
        w1p = (1.0 + rng.normal(0, 0.2, (H, D))).astype(np.float32)
        dx, dw = torch.from_numpy(x).cuda(), torch.from_numpy(w1p).cuda()

        # norm
        bx, xn = guarded((M, H * D), torch.half)
        br, rs = guarded((M, H), torch.float)
        extension.qwen4_hc_norm(dx, dw, xn, rs, eps)
        torch.cuda.synchronize()
        canaries(bx, br)
        x64 = x.astype(np.float64)
        rs_ref = 1.0 / np.sqrt((x64 ** 2).mean(-1) + eps)
        xn_ref = x64 * rs_ref[..., None] * w1p
        e_rs = rel(rs.cpu().numpy(), rs_ref)
        e_xn = np.abs(xn.float().cpu().numpy().reshape(M, H, D) - xn_ref).max() / np.abs(xn_ref).max()
        assert e_rs < 1e-5, ('hc_norm rs', M, D, e_rs)
        assert e_xn < 1e-3, ('hc_norm xn (FP16 out)', M, D, e_xn)

        # silu
        r = rng.normal(0, 3, (M, L)).astype(np.float32)
        bs, rh = guarded((M, L), torch.half)
        extension.qwen4_hc_silu(torch.from_numpy(r).cuda(), rh, 1.0 / H)
        torch.cuda.synchronize()
        canaries(bs)
        v = r.astype(np.float64) / H
        e_silu = rel(rh.float().cpu().numpy(), v / (1 + np.exp(-v)))
        assert e_silu < 1e-3, ('hc_silu (FP16 out)', M, e_silu)

        # mix, from the device rs so only the mix arithmetic is tested
        u = rng.normal(0, 2, (M, H * D)).astype(np.float32)
        bm, mixed = guarded((M, D), torch.float)
        extension.qwen4_hc_mix(torch.from_numpy(u).cuda(), dx, rs, dw, mixed)
        torch.cuda.synchronize()
        canaries(bm)
        rs_d = rs.cpu().numpy().astype(np.float64)
        g = 1 / (1 + np.exp(-u.astype(np.float64).reshape(M, H, D)))
        mix_ref = (g * x64 * rs_d[..., None] * w1p).mean(1)
        e_mix = rel(mixed.cpu().numpy(), mix_ref)
        assert e_mix < 1e-5, ('hc_mix', M, D, e_mix)

        # apply: FP16 and FP32 block output, inject logits with row stride 8 (narrow path) and H
        for y_dtype, ldz in ((torch.half, 8), (torch.float, H)):
            y = rng.normal(0, 1, (M, D)).astype(np.float32)
            dy = torch.from_numpy(y).cuda().to(y_dtype)
            zfull = torch.from_numpy(rng.normal(0, 4, (M, ldz)).astype(np.float32)).cuda()
            z = zfull[:, :H]
            bo, out = guarded((M, H, D), torch.float)
            extension.qwen4_hc_apply(dx, dy, z, out)
            torch.cuda.synchronize()
            canaries(bo)
            yv = dy.float().cpu().numpy().astype(np.float64)
            inj = 2 / (1 + np.exp(-z.cpu().numpy().astype(np.float64) / H))
            ref = x64 + inj[..., None] * yv[:, None, :]
            err = np.abs(out.cpu().numpy() - ref).max()
            tol = 4 * f32 * np.abs(ref).max() + 1e-6
            assert err <= tol, ('hc_apply', M, D, str(y_dtype), err, tol)
            records.append(dict(kernel='apply', M=M, D=D, y=str(y_dtype), ldz=ldz, max_abs=float(err)))
        records.append(dict(M=M, H=H, D=D, rs_rel=e_rs, xn_rel=float(e_xn), silu_rel=e_silu, mix_rel=e_mix,
                            xn_sha256=hashlib.sha256(xn.cpu().numpy().tobytes()).hexdigest()))
    return records
