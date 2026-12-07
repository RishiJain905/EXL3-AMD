"""Load a Qwen4 model the way the runtime does, for the Qwen4 verification scripts.

Quantized (EXL3) models must go through the project's native-capability probe and WSL compat
dispatch (`quantlab.methods.exl3.optimizations.configure_native`, `compat.install`,
`compat.prepare_loaded_module`), as scripts/benchmark_inkling2.py and the backend entry scripts
do; without them the cooperative-launch GEMM paths fault under WSL. Unquantized models load the
same way.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# compat.install requires the BC attention graph off, set before exllamav3 is imported
# (import this module before exllamav3)
os.environ.setdefault("EXL3_BC_ATTN", "0")
# Qwen4 default build: opt-v3 plus the shared-gate fix, sigmoid gated norm, fused HC, routed MoE (scripts/run_qwen4_exl3.sh)
DEFAULT_EXT = ROOT / ".runtime/gpu-tuning/qwen4-ops-v2/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so"


@contextmanager
def gpu_lease(run: str, lock: Path = ROOT / "artifacts/locks/local-gpu.lock"):
    """The repo's GPU lease (exclusive-create of the lock file, as scripts/launch_runtime.py)."""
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


def load(model_dir: Path, cache_tokens: int | None = None, ext_so: Path | None = None, device: str = "cuda:0",
         max_history: int = 0):
    """(config, model, cache or None). The extension is DEFAULT_EXT unless `ext_so` /
    EXL3_EXT_SO names another build. It is loaded from that file, so the capability probe and
    the kernels agree."""
    import importlib.util
    ext_so = Path(ext_so or os.environ.get("EXL3_EXT_SO") or DEFAULT_EXT).resolve()
    loaded = sys.modules.get("exllamav3_ext")
    if loaded is None:
        spec = importlib.util.spec_from_file_location("exllamav3_ext", ext_so)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules["exllamav3_ext"] = loaded
        spec.loader.exec_module(loaded)
    elif Path(loaded.__file__).resolve() != ext_so:
        raise RuntimeError(f"exllamav3_ext already loaded from {loaded.__file__}, not {ext_so}")
    sys.path.insert(0, str(ROOT / "src"))
    from quantlab.methods.exl3.optimizations import configure_native
    from quantlab.methods.exl3.compat import install as install_compat, prepare_loaded_module
    from exllamav3 import Config, Model, Cache

    native = configure_native(ext_so, native_smallm = True, prefill_gemm = "auto", narrow_gemm = None)
    cfg = Config.from_directory(str(model_dir))
    install_compat(
        cfg,
        native_smallm = True,
        native_smallm_max_rows = 9,
        native_smallm_codebooks = tuple(native.get("smallm_codebooks", (0, 2))),
        native_smallm_highbit = native.get("smallm_highbit_abi", 1) == 1,
        native_smallm_k8 = native.get("smallm_k8_abi") == 1,
        native_packed_mid = native.get("packed_mid", True),
        native_packed_prefill = native.get("packed_prefill", True),
    )
    model = Model.from_config(cfg)
    # max_history: rollback depth for speculative decoding (GDN / PLE per-token history)
    cache = (Cache(model, max_num_tokens = cache_tokens, max_batch_size = 1, max_history = max_history)
             if cache_tokens else None)
    model.load(device = device)
    for m in model.modules:
        prepare_loaded_module(m)
    return cfg, model, cache
