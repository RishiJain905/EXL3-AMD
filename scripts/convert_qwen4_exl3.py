"""Convert Qwen4 MoE (Qwen4MoeForConditionalGeneration, text) to EXL3 with the generic converter.

Wraps exllamav3/conversion/convert_model.py (module-by-module capture, quantize, advance,
compile) with what Qwen4 needs around it (docs/QWEN4-PORT-SCOPE.md, Phase 2):

1. Staging. The checkpoint has no root tokenizer.json (only tokenizer-compat/, which gives
   the same ids as Qwen's tiktoken tokenizer, docs/VALIDATION.md). A staging directory holds
   symlinks to every checkpoint file plus tokenizer-compat's tokenizer files at its root, so
   the converter's EXL3 Tokenizer loads and the compiled model gets a tokenizer.json.
2. n-gram rows. The PLE reads its rows from `--ngram-source` (the engram GGUF on a local
   filesystem, as at runtime) instead of random BF16 shard reads from the source disk.
3. Bit allocation. A recipe built from the module tree by tensor role: routed experts per
   layer (`--expert-bits`, e.g. "0-39:3"; `--expert-down-bits` overrides down_proj), shared expert, GDN, QSA attention, hyper-connection
   projections, head. Uncovered or unknown tensors abort. `--dry-run` prints the recipe's
   bits per weight and storage without converting (bits cannot change on resume).
4. After compile, a `qwen4_ngram_source.txt` sidecar in the output names the engram.

    python scripts/convert_qwen4_exl3.py --in-dir CKPT --stage-dir STAGE --work-dir W \
        --out-dir OUT --cal-data CAL.safetensors --cal-rows 64 --cal-cols 1024 \
        --ngram-source ENGRAM --expert-bits 0-39:3 [--max-module N] [--resume] [--dry-run]

Run in EXL3-Runtime with the vendored source on PYTHONPATH (scripts/run_qwen4_exl3.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")


def stage(in_dir: Path, stage_dir: Path) -> None:
    """Symlink the checkpoint into stage_dir and put tokenizer-compat's files at its root."""
    stage_dir.mkdir(parents = True, exist_ok = True)
    compat = in_dir / "tokenizer-compat"
    if not (compat / "tokenizer.json").is_file():
        raise FileNotFoundError(f"{compat}/tokenizer.json not found")
    for item in in_dir.iterdir():
        if item.is_dir() or item.name in TOKENIZER_FILES:
            continue
        link = stage_dir / item.name
        if link.is_symlink() or link.exists():
            if link.is_symlink() and os.readlink(link) == str(item):
                continue
            link.unlink()
        link.symlink_to(item)
    for name in TOKENIZER_FILES:
        src = compat / name
        if src.is_file():
            shutil.copyfile(src, stage_dir / name)


def parse_layer_bits(spec: str, num_layers: int) -> dict[int, int]:
    """'0-9:3,10-39:4' -> {layer: bits}; every layer must be covered exactly once."""
    out = {}
    for part in spec.split(","):
        rng, bits = part.split(":")
        a, _, b = rng.partition("-")
        for i in range(int(a), int(b or a) + 1):
            if i in out:
                raise ValueError(f"layer {i} given twice in {spec!r}")
            out[i] = int(bits)
    missing = [i for i in range(num_layers) if i not in out]
    if missing:
        raise ValueError(f"layers without expert bits: {missing}")
    return out


def tensor_role(key: str) -> str:
    if ".mlp.experts." in key:
        return "expert"
    if ".mlp.shared_expert." in key:
        return "shared"
    if ".linear_attn." in key:
        return "gdn"
    if ".self_attn." in key:
        return "attn"
    if "_hyper_connection." in key or "hyper_connection_mixer." in key:
        return "hc"
    raise ValueError(f"no bit-width role for quantized tensor {key}")


def layer_of(key: str) -> int | None:
    parts = key.split(".")
    if "layers" in parts:
        return int(parts[parts.index("layers") + 1])
    return None


def build_recipe(model, args, mtp_model = None) -> tuple[dict, dict]:
    """Bits per quantized tensor by role. MTP tensors (keys under `mtp.`) take their roles' bits,
    except routed experts, which take --mtp-expert-bits."""
    from exllamav3.modules.linear import Linear

    n_layers = model.config.num_hidden_layers
    expert_bits = parse_layer_bits(args.expert_bits, n_layers)
    down_bits = parse_layer_bits(args.expert_down_bits, n_layers) if args.expert_down_bits else expert_bits
    role_bits = dict(shared = args.shared_bits, gdn = args.gdn_bits, attn = args.attn_bits, hc = args.hc_bits)
    tensors, stats = {}, {}
    head_numel = 0
    unquantized_numel = 0

    def walk(m):
        nonlocal head_numel, unquantized_numel
        if isinstance(m, Linear):
            n = m.in_features_unpadded * m.out_features_unpadded
            if m.qmap is None:
                unquantized_numel += n
            elif m.qbits_key == "head_bits":
                head_numel += n
            elif m.qbits_key == "bits":
                role = tensor_role(m.key)
                if role == "expert":
                    if m.key.startswith("mtp."):
                        bits = args.mtp_expert_bits
                    else:
                        per_layer = down_bits if m.key.endswith(".down_proj") else expert_bits
                        bits = per_layer[layer_of(m.key)]
                else:
                    bits = role_bits[role]
                tensors[m.key] = bits
                if m.key.startswith("mtp."):
                    role = "mtp_" + role
                s = stats.setdefault(role, [0, 0])
                s[0] += n
                s[1] += n * bits
            else:
                raise ValueError(f"unexpected qbits_key {m.qbits_key} on {m.key}")
        for sm in m.modules:
            walk(sm)

    for m in model.modules + (mtp_model.modules if mtp_model is not None else []):
        walk(m)
    trunk = {r: v for r, v in stats.items() if not r.startswith("mtp_")}
    numel = sum(s[0] for s in trunk.values())
    bits = sum(s[1] for s in trunk.values())
    report = dict(
        roles = {r: dict(params_m = round(s[0] / 1e6, 1), bpw = round(s[1] / s[0], 3)) for r, s in stats.items()},
        quantized_bpw = round(bits / numel, 4),
        mtp_gib = round(sum(s[1] for r, s in stats.items() if r.startswith("mtp_")) / 8 / 2**30, 3),
        quantized_gib = round(bits / 8 / 2**30, 2),
        head_gib = round(head_numel * args.head_bits / 8 / 2**30, 2),
        unquantized_linear_gib = round(unquantized_numel * 2 / 2**30, 2),
        tensors = len(tensors),
    )
    recipe = dict(tensors = tensors, target_bpw = report["quantized_bpw"], head_bits = args.head_bits)
    return recipe, report


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in-dir", type = Path, required = True)
    p.add_argument("--stage-dir", type = Path, required = True)
    p.add_argument("--work-dir", type = Path, required = True)
    p.add_argument("--out-dir", type = Path, required = True)
    p.add_argument("--cal-data", type = Path, required = True)
    p.add_argument("--cal-rows", type = int, required = True)
    p.add_argument("--cal-cols", type = int, required = True)
    p.add_argument("--ngram-source", type = str, required = True, help = "engram GGUF (or a BF16-shard directory)")
    p.add_argument("--expert-bits", default = "0-39:3", help = "routed-expert bits per layer, e.g. 0-39:3")
    p.add_argument("--expert-down-bits", default = None,
                   help = "routed-expert down_proj bits per layer (same syntax); default: --expert-bits")
    p.add_argument("--shared-bits", type = int, default = 5)
    p.add_argument("--gdn-bits", type = int, default = 5)
    p.add_argument("--attn-bits", type = int, default = 5)
    p.add_argument("--hc-bits", type = int, default = 6)
    p.add_argument("--mtp-expert-bits", type = int, default = 4, help = "MTP routed-expert bits")
    p.add_argument("--add-mtp", action = "store_true",
                   help = "with --resume on a finished job: add the MTP layer's tensors to the job's "
                          "strategy, quantize it as the converter's side model and compile to --out-dir")
    p.add_argument("--head-bits", type = int, default = 6)
    p.add_argument("--codebook", default = "mul1")
    p.add_argument("--max-module", type = int, default = None, help = "stop after this many modules (pilot)")
    p.add_argument("--checkpoint-interval", type = int, default = 600)
    p.add_argument("--resume", action = "store_true")
    p.add_argument("--dry-run", action = "store_true", help = "stage, build and print the recipe, then stop")
    args = p.parse_args()

    os.environ["EXL3_QWEN4_NGRAM_SOURCE"] = args.ngram_source
    stage(args.in_dir, args.stage_dir)

    from exllamav3 import Config, Model
    cfg = Config.from_directory(str(args.stage_dir))
    assert cfg.architecture == "Qwen4MoeForConditionalGeneration", cfg.architecture
    mtp_model = Model.from_config(cfg, component = "mtp") if "mtp" in cfg.model_classes else None
    recipe, report = build_recipe(Model.from_config(cfg), args, mtp_model)
    print(json.dumps(report, indent = 1), flush = True)
    args.work_dir.mkdir(parents = True, exist_ok = True)
    recipe_path = args.work_dir / "qwen4_recipe.yaml"
    if not (args.resume and recipe_path.exists()):
        import yaml
        recipe_path.write_text(yaml.safe_dump(recipe, sort_keys = True), encoding = "utf8")
    (args.work_dir / "qwen4_recipe_report.json").write_text(json.dumps(report, indent = 1), encoding = "utf8")
    if args.dry_run:
        return 0
    if args.add_mtp:
        # The converter keeps the strategy stored in the job (args.json), not the recipe file
        assert args.resume, "--add-mtp resumes a finished job"
        assert mtp_model is not None, "the checkpoint config declares no MTP layer"
        job_args = args.work_dir / "args.json"
        stored = json.loads(job_args.read_text(encoding = "utf8"))
        mtp = {k: v for k, v in recipe["tensors"].items() if k.startswith("mtp.")}
        assert mtp, "no MTP tensors in the recipe"
        stored["recipe_strategy"].update(mtp)
        job_args.write_text(json.dumps(stored, indent = 4), encoding = "utf8")
        print(f"added {len(mtp)} MTP tensors to the job strategy")

    # As scripts/run_exl3_conversion.py: keep fatal tracebacks, forbid C++ JIT builds (the
    # registered extension is used as is), and opt into the patched quantizer's compact host
    # buffers
    import faulthandler
    import torch.utils.cpp_extension as cpp

    def no_build(*_a, **_k):
        raise RuntimeError("C++ JIT build forbidden")

    faulthandler.enable()
    cpp.load = cpp.load_inline = no_build
    from exllamav3.conversion import convert_model as C
    original_quant_args = C.make_quant_args

    def compact_quant_args(*a, **k):
        result = original_quant_args(*a, **k)
        result["compact_cpu_buffers"] = True
        return result

    C.make_quant_args = compact_quant_args
    argv = [
        "-i", str(args.stage_dir), "-w", str(args.work_dir), "-o", str(args.out_dir),
        "-rcp", str(recipe_path), "-hb", str(args.head_bits), "-cb", args.codebook,
        "-cd", str(args.cal_data), "-cr", str(args.cal_rows), "-cc", str(args.cal_cols),
        "-cpi", str(args.checkpoint_interval),
    ]
    if args.max_module is not None:
        argv += ["--max_module", str(args.max_module)]
    if args.resume:
        argv += ["-r"]
    in_args, job_state, ok, err = C.prepare(C.parser.parse_args(argv))
    if not ok:
        print(f" !! Error: {err}")
        return 1
    from qwen4_engine import gpu_lease
    with gpu_lease(f"qwen4-convert:{args.out_dir.name}"):
        C.main(in_args, job_state)

    if (args.out_dir / "config.json").is_file():
        (args.out_dir / "qwen4_ngram_source.txt").write_text(args.ngram_source + "\n", encoding = "utf8")
        print(f"wrote {args.out_dir / 'qwen4_ngram_source.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
