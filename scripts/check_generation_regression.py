"""Greedy-generation regression check: run one model with a given exllamav3 source tree.

Runs the same prompt through `--source-dir` and records the greedy token ids, so two source
trees (e.g. the last commit's vendor/rocm-exl3 and the working tree) can be compared for
token-identical output. Used to confirm shared-code changes made for a new architecture leave
existing models unchanged.

    python scripts/check_generation_regression.py --model-dir M --source-dir S --ext-so SO \
        --output-json out.json [--compare other.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
PROMPT = ("Explain in three short paragraphs why the sky looks blue during the day and red at "
          "sunset, then give one everyday example of the same effect.")


@contextmanager
def gpu_lease(lock: Path, run: str):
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


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--model-dir", type = Path, required = True)
    p.add_argument("--source-dir", type = Path, required = True)
    p.add_argument("--ext-so", type = Path, required = True)
    p.add_argument("--output-json", type = Path, required = True)
    p.add_argument("--compare", type = Path, default = None, help = "earlier output to require identical tokens with")
    p.add_argument("--tokens", type = int, default = 128)
    p.add_argument("--ctx", type = int, default = 4096)
    p.add_argument("--lease", type = Path, default = ROOT / "artifacts/locks/local-gpu.lock")
    args = p.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    import benchmark_inkling2 as B

    B.load_ext(args.ext_so, args.source_dir)
    sys.path.insert(0, str(args.source_dir))
    sys.path.insert(0, str(ROOT / "src"))
    import exllamav3
    assert Path(exllamav3.__file__).resolve().is_relative_to(args.source_dir.resolve()), exllamav3.__file__
    from quantlab.methods.exl3.optimizations import configure_native
    native = configure_native(args.ext_so, native_smallm = True, prefill_gemm = "auto", narrow_gemm = None)

    # Qwen3.5 vision-language packages without a preprocessor are loaded text-only, as the
    # runtime does (scripts/inspect_exl3_source.py: mapped_text_config)
    raw = json.loads((args.model_dir / "config.json").read_text(encoding = "utf-8"))
    if raw.get("architectures") == ["Qwen3_5ForConditionalGeneration"] and \
            not (args.model_dir / "preprocessor_config.json").exists():
        from exllamav3.model.config import Config
        import inspect_exl3_source as I
        Config.from_directory = staticmethod(lambda d, **kw: I.mapped_text_config(d)[0])

    with gpu_lease(args.lease, f"generation-regression:{args.model_dir.name}"):
        cfg, model, cache, draft, draft_cache, tok, load_s = B.load_models(
            args.model_dir, ctx_size = args.ctx, use_dspark = False, cache_type = "f16", native_options = native)
        prompt = model.default_chat_prompt(PROMPT)
        ids = tok.encode(prompt, add_bos = False, add_eos = False, encode_special_tokens = True)
        t0 = time.time()
        res = B.run_generation(model, cache, tok, ids, max_new_tokens = args.tokens)
        gen_s = time.time() - t0
        B.unload_models(model, draft, cache, draft_cache)

    out = dict(model_dir = str(args.model_dir), source_dir = str(args.source_dir), exllamav3 = exllamav3.__file__,
               prompt_tokens = int(ids.shape[-1]), generated_tokens = res.get("generated_tokens"),
               text = res.get("text"), load_s = round(load_s, 1), gen_s = round(gen_s, 1))
    args.output_json.parent.mkdir(parents = True, exist_ok = True)
    args.output_json.write_text(json.dumps(out, indent = 2), encoding = "utf-8")
    print(f"{args.model_dir.name}: {out['generated_tokens']} tokens in {gen_s:.1f}s")
    print((out["text"] or "")[:400])

    if args.compare is not None:
        other = json.loads(args.compare.read_text(encoding = "utf-8"))
        same = other["text"] == out["text"] and other["generated_tokens"] == out["generated_tokens"]
        if not same:
            a, b = other["text"], out["text"]
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"DIFFERENT from {args.compare.name}: first difference at character {first}")
        else:
            print(f"IDENTICAL to {args.compare.name} ({out['generated_tokens']} tokens)")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
