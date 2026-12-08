"""Check the engine's engram reader (`_EngramRows`) against gguf-py on the runtime engram copy.

The EXL3 Qwen4 PLE reads n-gram rows from the IQ4_NL engram GGUF with its own header parser
and dequantizer (engine code must not depend on gguf-py). This compares both on sampled
rows, including the first and last rows of the table, and the header-derived layout.

Run with .runtime/run_debug.sh-style PYTHONPATH: the vendored exllamav3 source and the
transformers side folder (for gguf).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

DEFAULT = Path("/home/ytrjx/.local/share/quantlab/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--engram", type = Path, default = DEFAULT)
    p.add_argument("--samples", type = int, default = 4096)
    args = p.parse_args()

    import gguf
    from exllamav3.modules.arch_specific.qwen4 import _EngramRows

    eng = _EngramRows(str(args.engram))
    reader = gguf.GGUFReader(str(args.engram))
    (t,) = list(reader.tensors)
    rows_ref, dim_ref = int(t.data.shape[0]), int(t.shape[0])
    print(f"engine: rows={eng.rows} dim={eng.dim} row_bytes={eng.row_bytes}; gguf-py: rows={rows_ref} dim={dim_ref} "
          f"offset={int(t.data_offset)}")
    ok = eng.rows == rows_ref and eng.dim == dim_ref

    rng = np.random.default_rng(0)
    ids = np.unique(np.concatenate([rng.integers(0, eng.rows, args.samples), [0, 1, eng.rows - 2, eng.rows - 1]]))
    got = eng.gather(ids).numpy()
    want = gguf.quants.dequantize(np.asarray(t.data[ids]), t.tensor_type).reshape(len(ids), dim_ref).astype(np.float32)
    err = float(np.abs(got - want).max())
    print(f"{len(ids)} rows: max abs diff {err:.3e} (max |value| {float(np.abs(want).max()):.3e})")
    ok &= err == 0.0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
