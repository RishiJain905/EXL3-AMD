"""Build the Qwen4-35B-A3B BF16 reference cache (Phase 0 of docs/QWEN4-PORT-SCOPE.md).

Streams transformers' own Qwen4 decoder layers one at a time over the BF16
checkpoint (see qwen4_ref_harness.py) and saves, under --out:

  meta.json            prompts, lengths, source hashes, timings, sanity metrics
  prompts.pt           token ids, n-gram row ids, the synthetic EOS sequence
  logits_<name>.pt     fp32 logits [T, vocab] for every position
  premixer_<name>.pt   fp32 final pre-mixer residual [T, 8192] (MTP input)
  hidden_<name>.pt     fp32 residual after every layer at saved positions:
                       all positions for short prompts, a window around the
                       2,052-token dense/sparse boundary and the tail for the
                       long one

Compute is fp32 with BF16 weights. Run inside EXL3-Runtime with transformers
main on PYTHONPATH (scripts/run_qwen4_reference.sh).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import qwen4_ref_harness as H  # must precede transformers

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
LONG_SOURCE = "vendor/rocm-exl3/exllamav3/modules/gated_delta_net.py"
EOS = 248044

GREP_TOOL = {
    "type": "function",
    "function": {
        "name": "grep_code",
        "description": "Search repository files for a regular expression.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
}


def short_prompts() -> list[tuple[str, dict]]:
    """Chat conversations with full assistant turns (teacher forced)."""
    return [
        (
            "coding",
            dict(
                messages=[
                    {"role": "user", "content": "Write a Python function `merge_intervals(intervals)` that merges overlapping (start, end) intervals and returns them sorted."},
                    {
                        "role": "assistant",
                        "reasoning_content": "Sort by start, then sweep once, extending the last merged interval whenever the next one overlaps it.",
                        "content": "```python\ndef merge_intervals(intervals):\n    merged = []\n    for start, end in sorted(intervals):\n        if merged and start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return [tuple(iv) for iv in merged]\n```\nSorting costs O(n log n); the sweep is linear.",
                    },
                ],
                reasoning_effort="low",
            ),
        ),
        (
            "math",
            dict(
                messages=[
                    {"role": "user", "content": "A train covers 180 km in 2 hours 15 minutes. What is its average speed, and how long does 420 km take at that speed?"},
                    {
                        "role": "assistant",
                        "reasoning_content": "2 h 15 min is 2.25 h. 180 / 2.25 = 80 km/h. 420 / 80 = 5.25 h.",
                        "content": "The average speed is 180 / 2.25 = 80 km/h. At 80 km/h, 420 km takes 420 / 80 = 5.25 hours, which is 5 hours 15 minutes.",
                    },
                ],
                reasoning_effort="low",
            ),
        ),
        (
            "systems",
            dict(
                messages=[
                    {"role": "user", "content": "Why does a power-of-two ring buffer with acquire/release atomics avoid both modulo division and locks in a single-producer single-consumer queue?"},
                    {
                        "role": "assistant",
                        "content": "With a capacity N that is a power of two, wrapping an index is a bitwise AND with N - 1 instead of a division. Only the producer writes the tail and only the consumer writes the head, so a release store of one index paired with an acquire load on the other side orders the slot writes before the reader sees them. No read-modify-write atomics or mutex are needed.",
                    },
                ],
                reasoning_effort="off",
            ),
        ),
        (
            "tool_call",
            dict(
                messages=[
                    {"role": "user", "content": "Find where the exl3_moe kernel is defined inside vendor/rocm-exl3."},
                    {
                        "role": "assistant",
                        "content": "I'll search the vendored sources for the definition.",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "grep_code", "arguments": {"path": "vendor/rocm-exl3", "pattern": "void exl3_moe"}}}
                        ],
                    },
                    {"role": "tool", "content": "vendor/rocm-exl3/exllamav3/exllamav3_ext/quant/exl3_moe.cu:99:void exl3_moe"},
                    {"role": "assistant", "content": "It is defined in `exllamav3/exllamav3_ext/quant/exl3_moe.cu` at line 99."},
                ],
                tools=[GREP_TOOL],
                reasoning_effort="off",
            ),
        ),
        (
            "multilingual",
            dict(
                messages=[
                    {"role": "user", "content": "Explique en deux phrases ce qu'est un cache KV, puis traduis ta réponse en chinois."},
                    {
                        "role": "assistant",
                        "content": "Un cache KV conserve les clés et les valeurs d'attention déjà calculées pour les jetons précédents. Ainsi, chaque nouveau jeton ne calcule que sa propre projection au lieu de retraiter tout le contexte.\n\n中文：KV 缓存保存先前词元已经计算好的注意力键和值。因此，每个新词元只需计算自己的投影，而不必重新处理整个上下文。",
                    },
                ],
                reasoning_effort="off",
            ),
        ),
    ]


def long_prompt(tokenizer, target_tokens: int) -> tuple[str, dict, dict]:
    """A ~target_tokens code-reading conversation, so QSA runs past 2,051 tokens."""
    text = (ROOT / LONG_SOURCE).read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    taken: list[str] = []
    count = 0
    for line in lines:
        taken.append(line)
        count += len(tokenizer.encode(line, allow_special_tokens=False))
        if count >= target_tokens:
            break
    source = "".join(taken)
    conv = dict(
        messages=[
            {"role": "user", "content": f"Here is part of a Python module:\n\n```python\n{source}```\n\nSummarize what this code does in three sentences."},
            {
                "role": "assistant",
                "content": "The module implements a gated DeltaNet linear-attention layer for an inference engine. It projects the input into query, key, value and gate streams, runs a short causal convolution, and updates a per-head recurrent state with the gated delta rule, using native kernels when they are available. It also manages the recurrent and convolution state needed for incremental decoding and converts weights at load time.",
            },
        ],
        reasoning_effort="off",
    )
    info = dict(
        source=LONG_SOURCE,
        source_lines=len(taken),
        source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
    )
    return "long_code", conv, info


def encode(tokenizer, conv: dict) -> torch.Tensor:
    out = tokenizer.apply_chat_template(
        conv["messages"],
        tools=conv.get("tools") or [],
        add_generation_prompt=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        reasoning_effort=conv.get("reasoning_effort"),
        preserve_thinking=True,
    )
    ids = out["input_ids"]
    return ids if ids.ndim == 2 else ids.unsqueeze(0)


def check_tokenizer(tokenizer) -> None:
    """The id list printed in the checkpoint's README-tokenizer.md."""
    ids = encode(
        tokenizer,
        dict(
            messages=[{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
            reasoning_effort="high",
        ),
    )[0].tolist()
    expected_prefix = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
                       7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046]
    if ids[: len(expected_prefix)] != expected_prefix:
        raise RuntimeError(f"tokenizer does not reproduce the README ids: {ids[:40]}")


def load_tokenizer(ckpt: Path):
    """The checkpoint's own Qwen4Tokenizer, imported as a package from its folder.

    AutoTokenizer's remote-code import check rejects tokenization_qwen4.py
    because an optional method (init_xgrammar) imports xgrammar. Loading the
    module directly runs the same code without that dependency.
    """
    import importlib.util

    pkg = "qwen4_checkpoint_tokenizer"
    if pkg not in sys.modules:
        spec = importlib.util.spec_from_loader(pkg, loader=None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [str(ckpt)]
        sys.modules[pkg] = module
    tokenization = importlib.import_module(f"{pkg}.tokenization_qwen4")
    return tokenization.Qwen4Tokenizer.from_pretrained(str(ckpt), local_files_only=True)


@contextmanager
def gpu_lease(path: Path, run: str):
    """Same protocol as scripts/launch_runtime.py: exclusive create, nonce-checked removal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid4().hex
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), run=run, nonce=nonce), stream)
    try:
        yield
    finally:
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("nonce") == nonce:
                path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass


def token_roles(tokenizer, ids: torch.Tensor) -> tuple[list[str], torch.Tensor]:
    """Per-token chat role, and the mask of tokens Qwen4 post-training puts loss on.

    Follows encoding_qwen4.py in the checkpoint: inside an assistant turn the
    reasoning, content, tool calls, closing `</think>` (except the empty
    prefilled `<think></think>` of thinking-off turns) and `<|im_end|>` are
    trainable; role headers, the opening `<think>`, the newline after
    `<|im_end|>` and every non-assistant turn are masked. The model is never
    trained to predict masked tokens, so their next-token loss says nothing
    about whether the forward pass is right.
    """
    pieces = [tokenizer.decode([int(t)]) for t in ids[0]]
    T = len(pieces)
    roles = ["none"] * T
    trainable = torch.zeros(T, dtype=torch.bool)
    i, role = 0, "none"
    while i < T:
        p = pieces[i]
        if p == "<|im_start|>":
            role = pieces[i + 1].strip() if i + 1 < T else "?"
            n = 3 if i + 2 < T and pieces[i + 2] == "\n" else 2
            for j in range(i, min(T, i + n)):
                roles[j] = "header"
            i += n
            continue
        roles[i] = role
        if role == "assistant":
            if p == "<|im_end|>":
                trainable[i] = True
                role = "none"  # the newline after <|im_end|> is masked
            elif p == "<think>":
                pass
            elif p == "</think>":
                trainable[i] = not (i > 0 and pieces[i - 1] == "<think>")
            else:
                trainable[i] = True
        elif p == "<|im_end|>":
            role = "none"
        i += 1
    return roles, trainable


def teacher_forced(logits: torch.Tensor, ids: torch.Tensor, tokenizer=None) -> dict:
    """Next-token top-1 and perplexity: on trained (assistant) tokens, overall, and per role.

    `assistant` is the sanity number. `all` and `by_role` are diagnostics: the
    masked system/user/tool/header spans legitimately score badly.
    """
    targets = ids[0, 1:]
    lp = F.log_softmax(logits[:-1].float(), dim=-1)
    nll = -lp.gather(1, targets[:, None]).squeeze(1)
    pred = lp.argmax(-1)
    hit = pred == targets

    def summary(sel: torch.Tensor) -> dict:
        n = int(sel.sum())
        if n == 0:
            return dict(tokens=0)
        return dict(
            top1=round(hit[sel].float().mean().item(), 4),
            ppl=round(math.exp(nll[sel].mean().item()), 3),
            tokens=n,
            eot_argmax=int((pred[sel] == EOS).sum()),
        )

    out = dict(all=summary(torch.ones_like(targets, dtype=torch.bool)))
    if tokenizer is not None:
        roles, trainable = token_roles(tokenizer, ids)
        out["assistant"] = summary(trainable[1:])
        target_roles = roles[1:]
        out["by_role"] = {
            r: summary(torch.tensor([x == r for x in target_roles]))
            for r in sorted(set(target_roles))
        }
    return out


def recompute_sanity(out_dir: Path, tokenizer) -> dict:
    """Rewrite meta.json's sanity block from the saved logits (no forward pass)."""
    saved = torch.load(out_dir / "prompts.pt", weights_only=False)
    sanity = {}
    for n in saved["names"]:
        logits = torch.load(out_dir / f"logits_{n}.pt", mmap=True)
        sanity[n] = teacher_forced(logits, saved["ids"][n], tokenizer)
        del logits
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sanity"] = sanity
    meta["sanity_note"] = (
        "assistant = tokens Qwen4 post-training puts loss on (encoding_qwen4.py); "
        "all/by_role include masked system/user/tool/header spans, which are not trained"
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sanity


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument("--out", type=Path, default=ROOT / ".runtime/qwen4-ref")
    p.add_argument("--long-tokens", type=int, default=3900, help="source tokens in the long prompt")
    p.add_argument("--only", default=None, help="comma-separated prompt names (debug)")
    p.add_argument("--lease", type=Path, default=ROOT / "artifacts/locks/local-gpu.lock")
    p.add_argument("--recompute-sanity", action="store_true",
                   help="only rewrite meta.json's sanity metrics from the saved logits")
    args = p.parse_args()

    tokenizer = load_tokenizer(args.ckpt)
    check_tokenizer(tokenizer)
    if args.recompute_sanity:
        print(json.dumps(recompute_sanity(args.out, tokenizer), indent=2))
        return 0

    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)

    convs = short_prompts()
    name, conv, long_info = long_prompt(tokenizer, args.long_tokens)
    convs.append((name, conv))
    if args.only:
        keep = set(args.only.split(","))
        convs = [c for c in convs if c[0] in keep]
    names = [n for n, _ in convs]
    prompts = [encode(tokenizer, c) for _, c in convs]
    lengths = {n: int(t.shape[1]) for n, t in zip(names, prompts)}
    print(f"prompts: {lengths}", flush=True)

    config_json = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))
    config = H.make_text_config(config_json)
    boundary = config.indexer_budget + config.indexer_compress_ratio  # first sparse query count: 2052
    dense_limit = boundary - 1

    # Which positions to keep per layer.
    keep_pos: dict[str, torch.Tensor] = {}
    for n, t in zip(names, prompts):
        T = t.shape[1]
        if T <= dense_limit:
            keep_pos[n] = torch.arange(T)
        else:
            window = torch.arange(max(0, dense_limit - 24), min(T, dense_limit + 72))
            tail = torch.arange(max(0, T - 32), T)
            keep_pos[n] = torch.unique(torch.cat([window, tail]))
    hidden: dict[str, list[torch.Tensor]] = {n: [] for n in names}

    def hook(layer_idx: int, pi: int, h: torch.Tensor) -> None:
        n = names[pi]
        hidden[n].append(h[0, keep_pos[n].to(h.device)].float().cpu())

    synthetic = torch.tensor([[EOS, 1, 2, 3, EOS, 4, 5, EOS, EOS, 6, 7, 8, 248046, 9, 10]])
    loader = H.CheckpointLoader(args.ckpt)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    with gpu_lease(args.lease, str(args.out)):
        res = H.stream_forward(
            config, loader, prompts, device, torch.float32, layer_hook=hook, extra_ngram_ids=[synthetic], log=log
        )
        lm_head = loader.top("lm_head.weight")
        sanity = {}
        for pi, n in enumerate(names):
            logits = H.lm_head_logits(res["mixed"][pi], lm_head)
            sanity[n] = teacher_forced(logits, prompts[pi], tokenizer)
            torch.save(logits, args.out / f"logits_{n}.pt")
            torch.save(res["pre_mixer"][pi][0].float().cpu(), args.out / f"premixer_{n}.pt")
            torch.save(
                dict(positions=keep_pos[n], layers=torch.stack(hidden[n])),
                args.out / f"hidden_{n}.pt",
            )
            log(f"{n}: T={lengths[n]} {sanity[n]}")
            del logits
    elapsed = time.time() - t0

    torch.save(
        dict(
            names=names,
            ids={n: t for n, t in zip(names, prompts)},
            ngram_rows={n: r for n, r in zip(names, res["ngram_rows"])},
            synthetic_ids=synthetic,
            synthetic_ngram_rows=res["extra_ngram_rows"][0],
        ),
        args.out / "prompts.pt",
    )
    meta = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        checkpoint=str(args.ckpt),
        transformers=__import__("transformers").__version__,
        torch=torch.__version__,
        compute_dtype="float32",
        weights_dtype="bfloat16",
        attn_implementation=config._attn_implementation,
        experts_implementation=config._experts_implementation,
        lengths=lengths,
        dense_limit=dense_limit,
        long_prompt=long_info,
        hidden_positions={n: int(keep_pos[n].numel()) for n in names},
        sanity=sanity,
        elapsed_seconds=round(elapsed, 1),
    )
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta["sanity"], indent=2))
    print(f"wrote {args.out} in {elapsed:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
