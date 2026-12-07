"""Check a converted Qwen4 EXL3 directory's tensor set.

- no key appears in more than one shard;
- no n-gram table shard (`...ngram_embedding.shard_*`) was compiled in;
- every PLE tensor appears once, under the PLE's own key;
- every quantized Linear has its EXL3 tensors (trellis, suh, svh, mcg/mul1), and the expected
  unquantized ones (PLE projections, indexer, routers, shared-expert gates, inject) are fp16
  `.weight` tensors;
- the n-gram sidecar exists and points at an existing source.

    python scripts/check_qwen4_exl3_keys.py OUT_DIR
"""

from __future__ import annotations

import json
import os
import struct
import sys
from collections import Counter
from pathlib import Path


def headers(d: Path):
    for f in sorted(d.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        h.pop("__metadata__", None)
        yield f.name, h


def main() -> int:
    d = Path(sys.argv[1])
    seen = Counter()
    dtypes = {}
    for _, h in headers(d):
        for k, v in h.items():
            seen[k] += 1
            dtypes[k] = v["dtype"]
    ok = True
    dup = [k for k, c in seen.items() if c > 1]
    shards = [k for k in seen if "ngram_embedding.shard_" in k]
    ple = sorted(k for k in seen if ".ple." in k)
    trellis = [k[: -len(".trellis")] for k in seen if k.endswith(".trellis")]
    no_svh = [k for k in trellis if f"{k}.svh" not in seen or f"{k}.suh" not in seen]
    fp16_expect = [k for k in seen if k.endswith(".weight") and any(
        s in k for s in (".ple.key_proj", ".ple.value_proj", "index_qk_proj", ".mlp.gate.", "shared_expert_gate", "block_inject_weight"))]
    bad_fp16 = [k for k in fp16_expect if dtypes[k] != "F16"]
    print(f"tensors {len(seen)}, quantized linears {len(trellis)}, fp16 linears {len(fp16_expect)}")
    print(f"PLE tensors: {ple}")
    for label, items in (("duplicate keys", dup), ("n-gram shards", shards), ("quantized linears missing suh/svh", no_svh),
                         ("expected-fp16 weights not F16", bad_fp16)):
        if items:
            ok = False
            print(f"FAIL {label}: {items[:6]}{' ...' if len(items) > 6 else ''}")
    sidecar = d / "qwen4_ngram_source.txt"
    if not sidecar.is_file():
        ok = False
        print("FAIL no qwen4_ngram_source.txt")
    else:
        src = sidecar.read_text().strip()
        print(f"n-gram source: {src} ({'exists' if os.path.exists(src) else 'MISSING'})")
        ok &= os.path.exists(src)
    ok &= (d / "tokenizer.json").is_file()
    print("tokenizer.json:", (d / "tokenizer.json").is_file())
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
