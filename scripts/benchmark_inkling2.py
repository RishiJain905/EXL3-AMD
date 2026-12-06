"""Comprehensive GPU benchmark suite for Inkling-2-Mini EXL3 on AMD ROCm.

Measures:
  1. Quality / coherence checks (short coding, math, factual, reasoning prompts)
  2. Decode speed: Target-only vs DSpark (draft-n = 3, 5, 7) with exact acceptance stats
  3. Long-context benchmarks: 120K (122,880) with Q6/Q8 KV and 256K (262,144) with Q4/Q6 KV,
     including occupied-context prefill tok/s, decode tok/s, VRAM usage, and exact needle retrieval
  4. MoE RAM offload comparison: pure GPU vs per-layer CPU split (moe_cpu_split=16/32/64)
     vs whole-layer offload (moe_cpu_offload=4/8)
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import torch

os.environ.setdefault("EXL3_BC_ATTN", "0")


def load_ext(so_path: Path, source_dir: Path | None = None):
    ext_dir = str(so_path.parent)
    if ext_dir not in sys.path:
        sys.path.insert(0, ext_dir)
    # Ensure multiprocessing.spawn CPU MoE worker processes find prebuilt exllamav3_ext without JIT
    extra_py = [ext_dir]
    if source_dir is not None:
        extra_py.append(str(source_dir))
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in extra_py + ([cur_pp] if cur_pp else []) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)

    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = ext
    spec.loader.exec_module(ext)
    return ext


def format_inkling_prompt(user_text: str, effort: str = "0.2") -> str:
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_text}<|end_message|>"
    )


def run_generation(
    model,
    cache,
    tokenizer,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    draft_model=None,
    draft_cache=None,
    num_draft_tokens: int = 3,
    chunk_size: int = 1024,
    stop_on_eos: bool = True,
) -> dict:
    from exllamav3 import Generator, Job
    from exllamav3.generator.sampler import ArgmaxSampler

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=chunk_size,
        max_q_size=3,
        draft_model=draft_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens if draft_model is not None else None,
        enable_defrag=False,
        cpu_cache_size=0,
        recurrent_cache_size=1024**3,
        record_draft_stats=True,
    )
    stop_conds = [tokenizer.eos_token_id] if (stop_on_eos and tokenizer.eos_token_id is not None) else []
    job = Job(
        input_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        sampler=ArgmaxSampler(),
        stop_conditions=stop_conds,
    )
    gen.enqueue(job)

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    t_first_emit = None
    first_emit_tokens = 0
    total_tokens = 0
    text_parts: list[str] = []
    token_ids: list[int] = []
    iters = 0
    draft_accepted = 0
    draft_total = 0

    while gen.num_remaining_jobs():
        results = gen.iterate()
        iter_tokens = 0
        for r in results:
            if r["stage"] == "streaming":
                n_tok = len(r.get("token_ids", [])) if "token_ids" in r else (1 if r.get("text") else 0)
                if "token_ids" in r:
                    token_ids.extend(r["token_ids"])
                if r.get("text"):
                    text_parts.append(r["text"])
                if r.get("eos") and n_tok == 0 and not r.get("text"):
                    continue
                iter_tokens += n_tok
        if iter_tokens > 0:
            torch.cuda.synchronize()
            now = time.perf_counter()
            if t_first_emit is None:
                t_first_emit = now
                first_emit_tokens = iter_tokens
            total_tokens += iter_tokens
            iters += 1

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    prefill_s = (t_first_emit - t_start) if t_first_emit is not None else (t_end - t_start)
    decode_s = (t_end - t_first_emit) if t_first_emit is not None else 0.0
    decode_tokens = max(0, total_tokens - first_emit_tokens)

    acc = int(getattr(job, "accepted_draft_tokens", 0))
    rej = int(getattr(job, "rejected_draft_tokens", 0))
    tot = acc + rej
    gen.clear_queue()
    del gen

    return {
        "prompt_tokens": int(prompt_ids.shape[-1]),
        "generated_tokens": total_tokens,
        "decode_tokens_measured": decode_tokens,
        "iterations": iters,
        "prefill_seconds": round(prefill_s, 3),
        "prefill_tok_s": round(int(prompt_ids.shape[-1]) / max(prefill_s, 1e-6), 2),
        "decode_seconds": round(decode_s, 3),
        "decode_tok_s": round(decode_tokens / max(decode_s, 1e-6), 2) if decode_s > 0 and decode_tokens > 0 else 0.0,
        "overall_gen_tok_s": round(total_tokens / max(t_end - t_start, 1e-6), 2),
        "tokens_per_iter": round(total_tokens / max(iters, 1), 2),
        "draft_accepted": int(acc),
        "draft_total": int(tot),
        "draft_accept_rate": round(acc / tot, 4) if tot > 0 else None,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "reserved_vram_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "text": "".join(text_parts),
    }


def load_models(
    model_dir: Path,
    *,
    ctx_size: int,
    cache_type: str = "q6",
    use_dspark: bool = True,
    max_draft_tokens: int = 7,
    moe_cpu_offload: int = 0,
    moe_cpu_split: int = 0,
    moe_cpu_threads: int | None = None,
    native_options: dict | None = None,
):
    from exllamav3 import Config, Model, Cache, Tokenizer
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.cache.aster import CacheLayer_aster
    from exllamav3.cache.turbo4 import CacheLayer_turbo4
    from quantlab.methods.exl3.compat import install as install_compat, prepare_loaded_module

    cfg = Config.from_directory(str(model_dir))
    opts = native_options or {}
    install_compat(
        cfg,
        native_smallm=True,
        native_smallm_max_rows=9,
        native_smallm_codebooks=tuple(opts.get("smallm_codebooks", (0, 2))),
        native_smallm_highbit=opts.get("smallm_highbit_abi", 1) == 1,
        native_smallm_k8=opts.get("smallm_k8_abi") == 1,
        native_packed_mid=opts.get("packed_mid", True),
        native_packed_prefill=opts.get("packed_prefill", True),
    )
    if moe_cpu_offload:
        cfg.infer_params.moe_cpu_offload = moe_cpu_offload
        if moe_cpu_threads is not None:
            cfg.infer_params.moe_cpu_threads = moe_cpu_threads
    if moe_cpu_split:
        cfg.infer_params.moe_cpu_split = moe_cpu_split
        if moe_cpu_threads is not None:
            cfg.infer_params.moe_cpu_threads = moe_cpu_threads

    model = Model.from_config(cfg)
    draft = Model.from_config(cfg, component="mtp") if use_dspark else None
    cache_kw: dict = {}
    if cache_type == "aster5":
        cache_kw = {"layer_type": CacheLayer_aster, "k_bits": 5, "v_bits": 5, "compand_a": 0}
    elif cache_type in ("turbo4", "turbo4_qjl"):
        cache_kw = {
            "layer_type": CacheLayer_turbo4,
            "k_bits": 4,
            "v_bits": 4,
            "compand_a": 0,
            "qjl": cache_type == "turbo4_qjl",
        }
    elif cache_type in ("q8", "q6", "q5", "q4"):
        bits = int(cache_type[1:])
        cache_kw = {"layer_type": CacheLayer_quant, "k_bits": bits, "v_bits": bits}
    elif cache_type != "f16":
        raise ValueError(f"Unsupported cache_type: {cache_type}")

    cache = Cache(
        model,
        max_num_tokens=ctx_size,
        max_batch_size=1,
        max_history=max_draft_tokens if use_dspark else 0,
        **cache_kw,
    )
    draft_cache = (
        Cache(draft, max_num_tokens=ctx_size, max_batch_size=1, **cache_kw)
        if use_dspark
        else None
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if draft is not None:
        draft.load(device="cuda:0")
    model.load(device="cuda:0")
    for mod in model.modules:
        prepare_loaded_module(mod)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    tokenizer = Tokenizer.from_config(cfg)
    return cfg, model, cache, draft, draft_cache, tokenizer, load_s


def unload_models(model, draft, cache, draft_cache):
    if draft is not None:
        draft.unload()
    if model is not None:
        model.unload()
    del draft, model, cache, draft_cache
    gc.collect()
    torch.cuda.empty_cache()


def build_needle_prompt(tokenizer, target_tokens: int, needle_code: str = "COBALT-7492-FALCON") -> torch.Tensor:
    header = format_inkling_prompt(
        "Read the following technical log archive carefully. At the end, report the exact "
        "VERIFICATION_CODE recorded in the archive.\n\n",
        effort="0.1",
    )
    filler_line = (
        "2026-11-20T14:22:01Z INFO scheduler worker=04 queue_depth=12 latency_ms=4.18 "
        "status=healthy shard=west-2 checksum=9f8a7c6b5d4e3a21\n"
    )
    needle_line = (
        f"2026-11-20T18:05:44Z NOTICE audit_checkpoint VERIFICATION_CODE={needle_code} "
        "authority=primary status=confirmed\n"
    )
    tail = (
        "\nEnd of archive. What is the exact VERIFICATION_CODE? Reply with only the code."
        "<|end_message|>"
    )
    # Remove trailing <|end_message|> from header so needle sits inside the user turn
    header = header.removesuffix("<|end_message|>")

    h_ids = tokenizer.encode(header, add_bos=False, add_eos=False, encode_special_tokens=True)
    f_ids = tokenizer.encode(filler_line, add_bos=False, add_eos=False, encode_special_tokens=True)
    n_ids = tokenizer.encode(needle_line, add_bos=False, add_eos=False, encode_special_tokens=True)
    t_ids = tokenizer.encode(tail, add_bos=False, add_eos=False, encode_special_tokens=True)

    rem = target_tokens - (h_ids.shape[-1] + n_ids.shape[-1] + t_ids.shape[-1])
    reps = max(1, rem // f_ids.shape[-1])
    half = reps // 2
    parts = [h_ids] + [f_ids] * half + [n_ids] + [f_ids] * (reps - half) + [t_ids]
    full = torch.cat(parts, dim=-1)
    if full.shape[-1] > target_tokens:
        # Keep exact head + needle + tail by trimming filler before tail
        excess = full.shape[-1] - target_tokens
        full = torch.cat([full[:, :-t_ids.shape[-1] - excess], t_ids], dim=-1)
    return full.contiguous()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--ext-so", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--base-moe-split", type=int, default=0, help="CPU tail experts per layer for base/8K tests (e.g. 16 for Profile C)")
    p.add_argument("--long-moe-split", type=int, default=0, help="Default CPU tail experts per layer for 120K/256K tests if needed")
    p.add_argument("--ctx120k-moe-split", type=int, default=None, help="Override CPU tail experts for 120K test (defaults to --long-moe-split)")
    p.add_argument("--ctx256k-moe-split", type=int, default=None, help="Override CPU tail experts for 256K test (defaults to --long-moe-split)")
    p.add_argument(
        "--cache-type",
        choices=("f16", "q8", "q6", "q5", "q4", "aster5", "turbo4", "turbo4_qjl"),
        default="aster5",
        help="KV cache type for 8K core and 120K benchmarks (default: aster5)",
    )
    p.add_argument(
        "--cache-type-256k",
        choices=("f16", "q8", "q6", "q5", "q4", "aster5", "turbo4", "turbo4_qjl"),
        default="q4",
        help="KV cache type for 256K benchmark (default: q4)",
    )
    p.add_argument("--skip-256k", action="store_true")
    p.add_argument("--skip-offload", action="store_true")
    p.add_argument("--skip-core", action="store_true", help="Skip 8K Target/DSpark/quality section")
    p.add_argument("--merge-json", action="store_true", help="Merge into existing --output-json instead of replacing")
    args = p.parse_args()
    split_120k = args.long_moe_split if args.ctx120k_moe_split is None else args.ctx120k_moe_split
    split_256k = args.long_moe_split if args.ctx256k_moe_split is None else args.ctx256k_moe_split

    load_ext(args.ext_so, args.source_dir)
    sys.path.insert(0, str(args.source_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from quantlab.methods.exl3.optimizations import configure_native
    native_options = configure_native(args.ext_so, native_smallm=True, prefill_gemm="auto", narrow_gemm=None)
    print(f"Native options: {native_options}", flush=True)

    report: dict = {"model_dir": str(args.model_dir), "benchmarks": {}}
    if args.merge_json and args.output_json.is_file():
        try:
            prev = json.loads(args.output_json.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                report = prev
                report.setdefault("benchmarks", {})
        except Exception:
            pass

    def save_report():
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # =========================================================================
    # 1. Core Speed & Quality: Target-only vs DSpark (n=3, 5, 7) at 8K ctx AsterKV-5
    # =========================================================================
    if args.skip_core:
        print("\n=== 1. Core Speed & Quality SKIPPED (--skip-core) ===", flush=True)
    else:
        print(f"\n=== 1. Core Speed & Quality (8K ctx, {args.cache_type} KV, split={args.base_moe_split}): Target vs DSpark ===", flush=True)
        cfg, model, cache, draft, draft_cache, tok, load_s = load_models(
            args.model_dir, ctx_size=8192, cache_type=args.cache_type, use_dspark=True,
            max_draft_tokens=7, moe_cpu_split=args.base_moe_split,
            native_options=native_options,
        )
        report["load_seconds_gpu_dspark"] = round(load_s, 2)
        print(f"Loaded target + DSpark in {load_s:.2f}s (alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB)", flush=True)

        speed_prompt = tok.encode(
            format_inkling_prompt(
                "Write a Python binary search function that returns the first index of target in a sorted list, "
                "or -1 if absent, with type hints and edge-case tests.",
                effort="0.2",
            ),
            add_bos=False, add_eos=False, encode_special_tokens=True,
        )
        # Warmup
        _ = run_generation(model, cache, tok, speed_prompt, max_new_tokens=32, stop_on_eos=False)
        _ = run_generation(model, cache, tok, speed_prompt, max_new_tokens=32, draft_model=draft, draft_cache=draft_cache, num_draft_tokens=3, stop_on_eos=False)

        # Fixed 192-token speed comparisons
        base_res = run_generation(model, cache, tok, speed_prompt, max_new_tokens=192, stop_on_eos=False)
        report["benchmarks"]["gpu_target_only"] = {k: v for k, v in base_res.items() if k != "text"}
        print(f"  Target-only:  {base_res['decode_tok_s']:6.2f} tok/s (prefill {base_res['prefill_tok_s']:.1f} tok/s, peak {base_res['peak_vram_gib']:.2f} GiB)", flush=True)

        for n_draft in (3, 5, 7):
            d_res = run_generation(
                model, cache, tok, speed_prompt, max_new_tokens=192,
                draft_model=draft, draft_cache=draft_cache, num_draft_tokens=n_draft, stop_on_eos=False,
            )
            speedup = round(d_res["decode_tok_s"] / max(base_res["decode_tok_s"], 1e-6), 2)
            d_res["speedup_vs_target"] = speedup
            report["benchmarks"][f"gpu_dspark_n{n_draft}"] = {k: v for k, v in d_res.items() if k != "text"}
            print(
                f"  DSpark n={n_draft}:   {d_res['decode_tok_s']:6.2f} tok/s ({speedup:.2f}x, "
                f"tok/iter={d_res['tokens_per_iter']:.2f}, accept={d_res['draft_accept_rate']}, peak {d_res['peak_vram_gib']:.2f} GiB)",
                flush=True,
            )

        # Quality / coherence spot checks (natural stop, effort=0.2)
        quality_cases = [
            ("capital", "What is the capital of France? Answer in one short sentence."),
            ("math", "Compute 17 * 24 + 89. Show the steps briefly and give the final integer."),
            ("coding", "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals."),
        ]
        report["benchmarks"]["quality_samples"] = {}
        for qname, qprompt in quality_cases:
            qids = tok.encode(format_inkling_prompt(qprompt, effort="0.2"), add_bos=False, add_eos=False, encode_special_tokens=True)
            qres = run_generation(
                model, cache, tok, qids, max_new_tokens=384,
                draft_model=draft, draft_cache=draft_cache, num_draft_tokens=5, stop_on_eos=True,
            )
            report["benchmarks"]["quality_samples"][qname] = {
                "tokens": qres["generated_tokens"],
                "decode_tok_s": qres["decode_tok_s"],
                "tokens_per_iter": qres["tokens_per_iter"],
                "text": qres["text"],
            }
            print(f"  Quality [{qname}] ({qres['generated_tokens']} tok @ {qres['decode_tok_s']:.1f} tok/s): {qres['text'][:240]!r}", flush=True)

        unload_models(model, draft, cache, draft_cache)
        save_report()

    # =========================================================================
    # 2. RAM MoE Offload Comparison (8K ctx, aster5 KV + DSpark n=5)
    # =========================================================================
    if not args.skip_offload:
        print("\n=== 2. RAM MoE Offload Comparison (AVX-512 VBMI, auto physical-core threads) ===", flush=True)
        offload_configs = [
            ("cpu_split_16", {"moe_cpu_split": 16}),
            ("cpu_split_32", {"moe_cpu_split": 32}),
            ("cpu_split_48", {"moe_cpu_split": 48}),
            ("cpu_layers_4", {"moe_cpu_offload": 4}),
        ]
        for tag, kw in offload_configs:
            try:
                cfg, model, cache, draft, draft_cache, tok, load_s = load_models(
                    args.model_dir, ctx_size=8192, cache_type="aster5", use_dspark=True,
                    max_draft_tokens=5, native_options=native_options, **kw
                )
                sp = tok.encode(
                    format_inkling_prompt(
                        "Write a Python binary search function that returns the first index of target in a sorted list, "
                        "or -1 if absent, with type hints and edge-case tests.",
                        effort="0.2",
                    ),
                    add_bos=False, add_eos=False, encode_special_tokens=True,
                )
                _ = run_generation(model, cache, tok, sp, max_new_tokens=24, draft_model=draft, draft_cache=draft_cache, num_draft_tokens=5, stop_on_eos=False)
                ores = run_generation(model, cache, tok, sp, max_new_tokens=128, draft_model=draft, draft_cache=draft_cache, num_draft_tokens=5, stop_on_eos=False)
                report["benchmarks"][f"offload_{tag}"] = {k: v for k, v in ores.items() if k != "text"}
                print(
                    f"  {tag:14s}: {ores['decode_tok_s']:6.2f} tok/s (prefill {ores['prefill_tok_s']:.1f} tok/s, "
                    f"tok/iter={ores['tokens_per_iter']:.2f}, accept={ores['draft_accept_rate']}, "
                    f"peak VRAM {ores['peak_vram_gib']:.2f} GiB)",
                    flush=True,
                )
                unload_models(model, draft, cache, draft_cache)
                save_report()
            except Exception as exc:
                report["benchmarks"][f"offload_{tag}"] = {"error": str(exc)}
                print(f"  {tag:14s} FAILED: {exc}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                save_report()

    # =========================================================================
    # 3. 120K Context Benchmark (122,880 ctx, AsterKV-5 / Turbo4 + DSpark!)
    # =========================================================================
    ct120 = args.cache_type
    key_120 = f"ctx_120k_{ct120}_dspark"
    print(f"\n=== 3. 120K Context (122,880 ctx, {ct120} KV + DSpark, split={split_120k}) ===", flush=True)
    try:
        cfg, model, cache, draft, draft_cache, tok, load_s = load_models(
            args.model_dir, ctx_size=122880, cache_type=ct120, use_dspark=True,
            max_draft_tokens=5, moe_cpu_split=split_120k,
            native_options=native_options,
        )
        needle_code_120k = "COBALT-7492-FALCON"
        n_ids_120k = build_needle_prompt(tok, 120000, needle_code_120k)
        r120 = run_generation(
            model, cache, tok, n_ids_120k, max_new_tokens=128,
            draft_model=draft, draft_cache=draft_cache, num_draft_tokens=5, chunk_size=1024, stop_on_eos=True,
        )
        r120["needle_found"] = needle_code_120k in r120["text"]
        r120["moe_cpu_split"] = split_120k
        r120["cache_type"] = ct120
        report["benchmarks"][key_120] = r120
        print(
            f"  120K {ct120}+DSpark: prefill={r120['prefill_tok_s']:.1f} tok/s ({r120['prefill_seconds']:.1f}s), "
            f"decode={r120['decode_tok_s']:.2f} tok/s (tok/iter={r120['tokens_per_iter']:.2f}, accept={r120['draft_accept_rate']}), "
            f"peak={r120['peak_vram_gib']:.2f} GiB, needle_found={r120['needle_found']}, reply={r120['text'][:160]!r}",
            flush=True,
        )
        unload_models(model, draft, cache, draft_cache)
        save_report()
    except Exception as exc:
        report["benchmarks"][key_120] = {"error": str(exc)}
        print(f"  120K {ct120}+DSpark FAILED: {exc}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        save_report()

    # =========================================================================
    # 4. 256K Context Benchmark (262,144 ctx, Q4 / Turbo4 KV + DSpark)
    # =========================================================================
    if not args.skip_256k:
        ct256 = args.cache_type_256k
        key_256 = f"ctx_256k_{ct256}_dspark"
        print(f"\n=== 4. 256K Context (262,144 ctx, {ct256} KV + DSpark, split={split_256k}) ===", flush=True)
        try:
            cfg, model, cache, draft, draft_cache, tok, load_s = load_models(
                args.model_dir, ctx_size=262144, cache_type=ct256, use_dspark=True,
                max_draft_tokens=5, moe_cpu_split=split_256k,
                native_options=native_options,
            )
            needle_code_256k = "OBSIDIAN-9183-AURORA"
            n_ids_256k = build_needle_prompt(tok, 250000, needle_code_256k)
            r256 = run_generation(
                model, cache, tok, n_ids_256k, max_new_tokens=128,
                draft_model=draft, draft_cache=draft_cache, num_draft_tokens=5, chunk_size=1024, stop_on_eos=True,
            )
            r256["needle_found"] = needle_code_256k in r256["text"]
            r256["moe_cpu_split"] = split_256k
            r256["cache_type"] = ct256
            report["benchmarks"][key_256] = r256
            print(
                f"  256K {ct256}+DSpark: prefill={r256['prefill_tok_s']:.1f} tok/s ({r256['prefill_seconds']:.1f}s), "
                f"decode={r256['decode_tok_s']:.2f} tok/s (tok/iter={r256['tokens_per_iter']:.2f}, accept={r256['draft_accept_rate']}), "
                f"peak={r256['peak_vram_gib']:.2f} GiB, needle_found={r256['needle_found']}, reply={r256['text'][:160]!r}",
                flush=True,
            )
            unload_models(model, draft, cache, draft_cache)
            save_report()
        except Exception as exc:
            report["benchmarks"][key_256] = {"error": str(exc)}
            print(f"  256K {ct256}+DSpark FAILED: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            save_report()

    save_report()
    print(f"\nSaved benchmark report to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
