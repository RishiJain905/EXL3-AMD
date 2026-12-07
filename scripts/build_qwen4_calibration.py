"""Build a pre-tokenized Qwen4 calibration file (`input_ids`, int64, rows x cols) for EXL3 conversion.

Sources: ExLlamaV3's standard calibration texts (upstream exllamav3/conversion/standard_cal_data,
pinned commit in SOURCE_COMMIT), split as the converter's default mix does, plus Qwen4 chat-format
rows and random-token rows:

  wiki (articles, title line dropped), c4 and multilingual (shuffled lines), code and technical
  (contiguous text), tiny (stories), chat (system/user/assistant turns with an empty think block,
  built from c4/wiki/code passages), random (uniform over the non-special vocabulary).

Documents inside a row are separated by <|endoftext|> (Qwen4's EOS, which also resets the PLE
n-gram window, as in pretraining packing). Tokenized with the checkpoint's tokenizer-compat
tokenizer.json, which gives the same ids as Qwen's tiktoken tokenizer (docs/VALIDATION.md).
None of the Phase 0 evaluation prompts (scripts/build_qwen4_reference.py) are used.

    python scripts/build_qwen4_calibration.py --data-dir .runtime/qwen4-cal/standard_cal_data \
        --tokenizer CKPT/tokenizer-compat/tokenizer.json --rows 64 --cols 1024 --out OUT.safetensors
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer

EOS = 248044
FIRST_SPECIAL = 248044      # ids from here up are special tokens in Qwen4's vocabulary

# rows out of 64; scaled to --rows
MIX = dict(wiki = 18, c4 = 8, code = 9, multilingual = 5, technical = 5, tiny = 2, chat = 10, random = 7)


def articles(name: str, text: str) -> list[str]:
    if name == "wiki":
        arts = [a[a.find("\n") + 1:] for a in text.split("</doc>\n")]
        return [a for a in arts if len(a) > 50]
    if name in ("c4", "multilingual"):
        lines = [l for l in text.split("\n") if l.strip()]
        random.Random(0).shuffle(lines)
        return lines
    if name == "tiny":
        return [a.strip() for a in text.split("<|endoftext|>") if a.strip()]
    return [text]                                   # code, technical: contiguous


def pack(tok: Tokenizer, docs: list[str], rows: int, cols: int) -> list[list[int]]:
    """Fill rows of exactly `cols` tokens from consecutive documents, EOS between documents."""
    out, cur, i = [], [], 0
    while len(out) < rows:
        if i >= len(docs):
            raise ValueError("source text too short for the requested rows")
        cur += tok.encode(docs[i], add_special_tokens = False).ids + [EOS]
        i += 1
        while len(cur) >= cols and len(out) < rows:
            out.append(cur[:cols])
            cur = cur[cols:]
    return out


def chat_docs(sources: dict[str, list[str]], n: int) -> list[str]:
    rnd = random.Random(1)
    prompts = ("Summarize the following text.", "Continue this passage.", "What is this text about?",
               "Rewrite this more concisely.", "Explain the main point of this.")
    docs = []
    for k in range(n):
        src = sources[("c4", "wiki", "code")[k % 3]]
        a, b = rnd.choice(src)[:1500], rnd.choice(src)[:2500]
        docs.append(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{rnd.choice(prompts)}\n\n{a}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>{b}<|im_end|>\n"
        )
    return docs


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type = Path, required = True)
    p.add_argument("--tokenizer", type = Path, required = True)
    p.add_argument("--rows", type = int, default = 64)
    p.add_argument("--cols", type = int, default = 1024)
    p.add_argument("--out", type = Path, required = True)
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    texts = {n: (args.data_dir / f"{n}.utf8").read_text(encoding = "utf-8")
             for n in ("wiki", "c4", "code", "multilingual", "technical", "tiny")}
    sources = {n: articles(n, t) for n, t in texts.items()}

    scale = args.rows / sum(MIX.values())
    counts = {k: max(1, round(v * scale)) for k, v in MIX.items()}
    counts["wiki"] += args.rows - sum(counts.values())

    rows, composition = [], {}
    for name, n in counts.items():
        if name == "random":
            g = torch.Generator().manual_seed(0)
            r = torch.randint(0, FIRST_SPECIAL, (n, args.cols), generator = g).tolist()
        elif name == "chat":
            # chat text uses the template's special tokens: encode with them enabled
            r, cur = [], []
            for d in chat_docs(sources, 10 * n):
                cur += tok.encode(d, add_special_tokens = False).ids + [EOS]
                while len(cur) >= args.cols and len(r) < n:
                    r.append(cur[:args.cols])
                    cur = cur[args.cols:]
                if len(r) == n:
                    break
        else:
            r = pack(tok, sources[name], n, args.cols)
        rows += r
        composition[name] = len(r)

    ids = torch.tensor(rows, dtype = torch.long)
    assert ids.shape == (args.rows, args.cols), ids.shape
    meta = dict(composition = json.dumps(composition), source_commit = (args.data_dir / "SOURCE_COMMIT").read_text().strip(),
                tokenizer = str(args.tokenizer))
    args.out.parent.mkdir(parents = True, exist_ok = True)
    save_file({"input_ids": ids.contiguous()}, str(args.out), metadata = meta)
    n_special = int((ids >= FIRST_SPECIAL).sum())
    print(f"wrote {args.out}: {tuple(ids.shape)}, composition {composition}, "
          f"special-token count {n_special}, EOS count {int((ids == EOS).sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
