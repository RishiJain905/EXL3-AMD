"""Check an Unsloth Qwen4 engram GGUF against the BF16 n-gram table.

The engram file is the n-gram table the EXL3 runtime will read in place
(docs/QWEN4-PORT-SCOPE.md). This script:

1. Parses the GGUF with gguf-py and reports every tensor (name, type, shape,
   file offset) plus the header/padding bytes, instead of assuming a layout.
2. Dequantizes sampled rows with gguf-py's own dequantizer and compares them
   with the same rows read from the BF16 checkpoint shards: rows sampled
   uniformly over the whole table, every shard's first and last row, and the
   padding rows.
3. Runs a shuffled-row control (each BF16 row against a different GGUF row),
   which must score near zero, so a matching cosine means matching rows.

Run with transformers main and gguf on PYTHONPATH (scripts/run_qwen4_reference.sh).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import qwen4_ref_harness as H  # must precede transformers (via harness imports)

import numpy as np
import torch
import gguf

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument(
        "--engram",
        type=Path,
        default=Path("/mnt/d/LOCAL-MODELS/unsloth/Qwen4-35B-A3B-GGUF/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"),
    )
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-median-cos", type=float, default=0.98)
    p.add_argument("--min-cos", type=float, default=0.90)
    p.add_argument("--output-json", type=Path, default=ROOT / ".runtime/qwen4-ref/engram_check.json")
    args = p.parse_args()

    reader = gguf.GGUFReader(str(args.engram))
    file_size = args.engram.stat().st_size
    tensors = []
    for t in reader.tensors:
        tensors.append(
            dict(
                name=t.name,
                type=t.tensor_type.name,
                shape=[int(x) for x in t.shape],
                n_elements=int(t.n_elements),
                n_bytes=int(t.n_bytes),
                data_offset=int(t.data_offset),
            )
        )
    kv = {}
    for field in reader.fields.values():
        if field.name.startswith("GGUF."):
            continue
        try:
            value = field.contents()
        except Exception:  # pragma: no cover - unusual field types
            value = "<unreadable>"
        if isinstance(value, list) and len(value) > 16:
            value = f"<list len={len(value)}>"
        kv[field.name] = value
    print(json.dumps(dict(file_size=file_size, tensors=tensors, kv=kv), indent=2, default=str))

    table = [t for t in reader.tensors if "per_layer_token_embd" in t.name or "ngram" in t.name]
    if len(table) != 1:
        print(f"FAIL: expected one n-gram table tensor, found {[t.name for t in table]}")
        return 1
    table = table[0]
    qtype = table.tensor_type
    # gguf-py exposes quantized tensors as [rows, bytes_per_row] uint8.
    data = table.data
    rows_gguf = int(data.shape[0])
    dim = int(table.shape[0])
    trailing = file_size - (int(table.data_offset) + int(table.n_bytes))
    print(f"table {table.name}: type={qtype.name} rows={rows_gguf} dim={dim} row_bytes={data.shape[1] if data.ndim == 2 else '?'} "
          f"data_offset={int(table.data_offset)} trailing_bytes={trailing}")

    loader = H.CheckpointLoader(args.ckpt)
    store = loader.ngram_store(1)
    if store.dim != dim:
        print(f"FAIL: row width {dim} vs BF16 {store.dim}")
        return 1
    if rows_gguf != store.rows:
        print(f"FAIL: {rows_gguf} GGUF rows vs {store.rows} BF16 rows")
        return 1

    cfg = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))["text_config"]
    # Real (unpadded) rows: the 16 head sizes sum to this; the rest is padding.
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    config = H.make_text_config(cfg)
    real_rows = sum(
        M._find_nth_prime_after(config.ngram_vocab_size_base - 1, i + 1)
        for i in range((config.ngram_size - 1) * config.heads_per_ngram)
    )

    rng = np.random.default_rng(args.seed)
    uniform = rng.integers(0, real_rows, size=args.samples)
    boundaries = []
    for s in store.starts[:-1]:
        boundaries += [int(s), int(s) + 1]
    boundaries += [int(e) - 1 for e in store.starts[1:]]
    padding = list(range(real_rows, store.rows))[:64]
    ids = np.unique(np.concatenate([uniform, np.array(boundaries), np.array(padding, dtype=np.int64)])).astype(np.int64)
    ids = ids[ids < store.rows]

    ref = store.gather(ids).float().numpy()
    got = gguf.quants.dequantize(np.asarray(data[ids]), qtype).reshape(len(ids), dim).astype(np.float32)

    def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        return (a * b).sum(1) / np.maximum(na * nb, 1e-30)

    nonzero = np.linalg.norm(ref, axis=1) > 0
    pad_mask = ids >= real_rows
    real = nonzero & ~pad_mask
    c = cos(ref[real], got[real])
    rel_rmse = np.sqrt(((ref[real] - got[real]) ** 2).mean(1)) / np.sqrt((ref[real] ** 2).mean(1))
    shuffled = rng.permutation(np.flatnonzero(real))
    control = cos(ref[real], got[shuffled])

    pad_ref_max = float(np.abs(ref[pad_mask]).max()) if pad_mask.any() else 0.0
    pad_got_max = float(np.abs(got[pad_mask]).max()) if pad_mask.any() else 0.0
    zero_real_rows = int((~nonzero & ~pad_mask).sum())

    result = dict(
        engram=str(args.engram),
        type=qtype.name,
        rows=rows_gguf,
        real_rows=real_rows,
        dim=dim,
        data_offset=int(table.data_offset),
        trailing_bytes=trailing,
        compared_rows=int(real.sum()),
        zero_rows_in_bf16=zero_real_rows,
        cos_median=float(np.median(c)),
        cos_min=float(c.min()),
        cos_p01=float(np.quantile(c, 0.01)),
        rel_rmse_median=float(np.median(rel_rmse)),
        control_cos_median=float(np.median(control)),
        control_cos_abs_p99=float(np.quantile(np.abs(control), 0.99)),
        padding_rows_checked=int(pad_mask.sum()),
        padding_max_abs_bf16=pad_ref_max,
        padding_max_abs_gguf=pad_got_max,
    )
    ok = (
        result["cos_median"] >= args.min_median_cos
        and result["cos_min"] >= args.min_cos
        and abs(result["control_cos_median"]) < 0.1
    )
    result["pass"] = bool(ok)
    print(json.dumps(result, indent=2))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    store.close()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
