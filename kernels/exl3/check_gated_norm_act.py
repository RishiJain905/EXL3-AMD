"""Gated RMSNorm with a selectable gate (gated_rms_norm_act: 0 silu, 1 sigmoid) against a float64
CPU reference, plus the 8-argument gated_rms_norm (silu) and the BC wrapper for both gates.

y = norm(x) * (w + bias) * act(g), or norm(x * act(g)) * (w + bias) with gate_first. BF16 input,
FP32/BF16 weights, FP32/BF16 gates, FP16/FP32 outputs, rows of 128 (Qwen4 GDN) and 1024.
"""
import numpy as np


def run_checks(torch, extension):
    rng = np.random.default_rng(23071)
    records = []
    eps = 1e-6

    def act(g, a):
        return g / (1 + np.exp(-g)) if a == 0 else 1 / (1 + np.exp(-g))

    def reference(x, w, g, a, bias, gate_first):
        x, w, g = (t.astype(np.float64) for t in (x, w, g))
        if gate_first:
            x = x * act(g, a)
        y = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * (w + bias)
        return y if gate_first else y * act(g, a)

    for dim in (128, 1024):
        for rows in (1, 32, 7):
            for a in (0, 1):
                for gate_first in (False, True):
                    for w_dtype, g_dtype, y_dtype in ((torch.float, torch.bfloat16, torch.float),
                                                      (torch.bfloat16, torch.float, torch.half),
                                                      (torch.float, torch.float, torch.half)):
                        bias = 0.0 if w_dtype == torch.float else 1.0
                        x = torch.from_numpy(rng.normal(0, 2, (rows, dim)).astype(np.float32)).to(torch.bfloat16)
                        w = torch.from_numpy(rng.normal(0, 0.5, dim).astype(np.float32)).to(w_dtype)
                        g = torch.from_numpy(rng.normal(0, 3, (rows, dim)).astype(np.float32)).to(g_dtype)
                        dx, dw, dg = x.cuda(), w.cuda(), g.cuda()
                        y = torch.empty((rows, dim), dtype=y_dtype, device='cuda')
                        extension.gated_rms_norm_act(dx, dw, y, dg, eps, bias, 1, gate_first, a)
                        torch.cuda.synchronize()
                        ref = reference(x.float().numpy(), w.float().numpy(), g.float().numpy(), a, bias, gate_first)
                        got = y.float().cpu().numpy()
                        err = float(np.abs(got - ref).max() / np.abs(ref).max())
                        tol = 2e-5 if y_dtype == torch.float else 2e-3
                        assert err < tol, ('gated_rms_norm_act', dim, rows, a, gate_first, str(w_dtype), err)
                        if a == 0:
                            y8 = torch.empty_like(y)
                            extension.gated_rms_norm(dx, dw, y8, dg, eps, bias, 1, gate_first)
                            torch.cuda.synchronize()
                            assert torch.equal(y8, y), 'gated_rms_norm (8 args) must equal gate_act=0'
                        bc = extension.BC_GatedRMSNorm(dw, eps, bias, 1, gate_first, gate_act=a)
                        yb = torch.empty_like(y)
                        bc.run(dx, yb, dg)
                        torch.cuda.synchronize()
                        assert torch.equal(yb, y), 'BC_GatedRMSNorm must equal gated_rms_norm_act'
                        records.append(dict(dim=dim, rows=rows, gate_act=a, gate_first=gate_first,
                                            w=str(w_dtype), g=str(g_dtype), y=str(y_dtype), rel=err))
    return records
