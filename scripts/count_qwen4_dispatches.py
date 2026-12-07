"""Count GPU-side operations of one Qwen4 single-token decode step (Phase 4 exit figure).

Counts every aten op that runs on a CUDA/HIP tensor (TorchDispatchMode) plus every call into
the native extension (exllamav3_ext functions and BC objects' run methods are counted where they
are reached through the Python modules). Native calls can launch several kernels, so the total
is a lower bound on kernel dispatches per token.

Run with scripts/run_qwen4_exl3.sh. Holds the GPU lease.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parent.parent


class CountAten(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        tensors = [a for a in list(args) + list((kwargs or {}).values()) if isinstance(a, torch.Tensor)]
        if isinstance(out, torch.Tensor):
            tensors.append(out)
        if any(t.is_cuda for t in tensors) and "empty" not in func.__name__ and "view" not in func.__name__:
            self.ops[str(func.overloadpacket.__name__)] += 1
        return out


@torch.inference_mode()
def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--ref", type = Path, default = ROOT / ".runtime/qwen4-ref")
    p.add_argument("--prompt", default = "coding")
    args = p.parse_args()

    import qwen4_engine
    ids = torch.load(args.ref / "prompts.pt", weights_only = False)["ids"][args.prompt]
    T = ids.shape[1]
    cache_tokens = (T + 64 + 255) // 256 * 256
    with qwen4_engine.gpu_lease("qwen4-dispatch-count"):
        cfg, model, cache = qwen4_engine.load(args.model_dir, cache_tokens = cache_tokens)
        prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, cache_tokens), "past_len": 0}
        model.forward(ids, prm)
        rs = prm["recurrent_states"]
        ext_mod = sys.modules["exllamav3_ext"]
        ext_calls = Counter()
        wrapped = {}
        for name in dir(ext_mod):
            f = getattr(ext_mod, name)
            if callable(f) and not isinstance(f, type) and not name.startswith("_"):
                def make(n, fn):
                    def w(*a, **k):
                        ext_calls[n] += 1
                        return fn(*a, **k)
                    return w
                wrapped[name] = f
                setattr(ext_mod, name, make(name, f))
        # Modules imported the extension as a module object, so attribute lookups go through it.
        # Quantized linears call C++ object methods (bc.run_alloc) the proxy cannot see: count
        # LinearEXL3 forwards instead (one-row calls: input rotation, dot, output rotation)
        from exllamav3.modules.quant.exl3 import LinearEXL3
        lin = {"n": 0}
        lin_fwd = LinearEXL3.forward

        def counted(self, *a, **k):
            lin["n"] += 1
            return lin_fwd(self, *a, **k)
        LinearEXL3.forward = counted
        past = T
        tok = torch.tensor([[1234]])
        for step in range(3):                                   # warm-up (lazy one-time setup)
            prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, cache_tokens),
                   "past_len": past, "recurrent_states": rs}
            model.forward(tok, prm)
            past += 1
        ext_calls.clear()
        lin["n"] = 0
        counter = CountAten()
        prm = {"attn_mode": "flash_attn", "cache": cache, "batch_shape": (1, cache_tokens),
               "past_len": past, "recurrent_states": rs}
        with counter:
            model.forward(tok, prm)
        torch.cuda.synchronize()
        for name, f in wrapped.items():
            setattr(ext_mod, name, f)
        LinearEXL3.forward = lin_fwd
        for r in rs:
            r.free()
    aten = sum(counter.ops.values())
    native = sum(ext_calls.values())
    print(json.dumps(dict(prompt_tokens = T, aten_gpu_ops = aten, native_calls = native,
                          exl3_linear_calls = lin["n"],
                          estimated_dispatches = aten + native + 3 * lin["n"],
                          top_aten = counter.ops.most_common(12), top_native = ext_calls.most_common(12))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
