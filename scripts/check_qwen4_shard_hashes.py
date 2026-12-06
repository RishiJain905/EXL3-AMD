"""Hash the downloaded Qwen4 BF16 shards against the Hub's LFS sha256 values.

`--fetch` saves the expected hashes (one Hub metadata request, no download)
to `.runtime/qwen4-ref/shard_sha256.json`; without it the saved file is used,
so the hashing itself runs offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--expected", type=Path, default=ROOT / ".runtime/qwen4-ref/shard_sha256.json")
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()

    if args.fetch:
        from huggingface_hub import HfApi

        info = HfApi().model_info(args.repo, files_metadata=True)
        expected = {
            s.rfilename: dict(sha256=s.lfs.sha256, size=s.lfs.size)
            for s in info.siblings
            if s.lfs is not None and s.rfilename.endswith(".safetensors")
        }
        args.expected.parent.mkdir(parents=True, exist_ok=True)
        args.expected.write_text(json.dumps(dict(revision=info.sha, files=expected), indent=2), encoding="utf-8")
        print(f"saved {len(expected)} hashes for revision {info.sha}")
        return 0

    data = json.loads(args.expected.read_text(encoding="utf-8"))
    bad = []
    t0 = time.time()
    for name, want in sorted(data["files"].items()):
        path = args.ckpt / name
        if not path.exists():
            bad.append(name)
            print(f"MISSING {name}", flush=True)
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(64 << 20):
                h.update(chunk)
        ok = h.hexdigest() == want["sha256"] and path.stat().st_size == want["size"]
        if not ok:
            bad.append(name)
        print(f"[{time.time() - t0:7.1f}s] {'ok ' if ok else 'BAD'} {name}", flush=True)
    print("PASS" if not bad else f"FAIL: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
