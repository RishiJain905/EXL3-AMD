"""Per-category GPU & host profiler for Inkling-2-Mini EXL3 on AMD ROCm/WSL.

Uses the three-pass HIP event + spin-kernel methodology (see docs/DECODE-PROFILING.md):
  1. normal:   uninstrumented wall time per prefill chunk or decode round.
  2. segments: spin kernel after every host sync (including expert_count.tolist())
               so each GPU segment runs back-to-back without host gaps.
               normal - segments = host sync / launch / bookkeeping idle time.
  3. kernels:  same pre-queued segments with one HIP event after every GPU op
               (ext.* functions, BC_BlockSparseMLP / BC_LinearEXL3 C++ methods,
               Triton kernels, and CUDA ATen ops), attributed to phase, module,
               and Inkling-2 category.

Respects the repository GPU lease lock in .runtime/installation.toml.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import launch_runtime as launcher

DEFAULT_MODEL = Path("/mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K")

# Torch ops that allocate or alias without launching a GPU kernel.
NO_KERNEL = frozenset((
    "empty", "empty_like", "empty_strided", "new_empty", "new_empty_strided",
    "view", "_unsafe_view", "reshape", "as_strided", "slice", "select",
    "unsqueeze", "squeeze", "permute", "t", "transpose", "expand", "detach",
    "alias", "split", "split_with_sizes", "narrow", "unbind", "chunk",
    "lift_fresh", "view_as", "flatten", "unflatten", "set_", "resize_",
    "record_stream", "is_pinned", "_pin_memory", "pin_memory", "contiguous",
    "clone_meta", "sym_size", "sym_stride", "sym_numel", "dim", "size",
    "contiguous_format",
))

CODING_PROMPT_TEXT = (
    "Write a Python binary search function that returns the first index of target in a sorted list, "
    "or -1 if absent, with type hints and edge-case tests."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def projection_role(key: str | None) -> str:
    parts = [p for p in (key or "").split(".") if p and not p.isdigit() and p not in ("model", "llm", "layers", "mtp")]
    return ".".join(parts[-2:]) if parts else "?"


def format_inkling_prompt(user_text: str, effort: str = "0.2") -> str:
    return (
        f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        f"<|message_user|><|content_text|>{user_text}<|end_message|>"
    )


def build_diverse_text_chunk(tokenizer, target_tokens: int) -> "torch.Tensor":
    """Build a realistic diverse-token prompt chunk from repo documentation & scripts."""
    chunks = []
    for rel in ("docs/DECODE-PROFILING.md", "README.md", "docs/SERVING.md", "scripts/benchmark_inkling2.py"):
        p = ROOT / rel
        if p.is_file():
            chunks.append(p.read_text(encoding="utf-8", errors="ignore"))
    corpus = "\n\n".join(chunks) or (CODING_PROMPT_TEXT + "\n") * 80
    text = format_inkling_prompt("Analyze the following technical document and summarize key engineering details:\n\n" + corpus, effort="0.2")
    ids = tokenizer.encode(text, add_bos=False, add_eos=False, encode_special_tokens=True)
    if ids.shape[-1] < target_tokens:
        reps = (target_tokens // max(1, ids.shape[-1])) + 2
        ids = ids.repeat(1, reps)
    return ids[:, :target_tokens].contiguous()


def build_occupied_prompt(tokenizer, target_tokens: int) -> "torch.Tensor":
    import torch
    if target_tokens <= 0:
        return tokenizer.encode(
            format_inkling_prompt(CODING_PROMPT_TEXT, effort="0.2"),
            add_bos=False, add_eos=False, encode_special_tokens=True,
        ).contiguous()
    header = format_inkling_prompt(
        "Read the following technical log archive carefully, then answer the coding request at the end.\n\n",
        effort="0.2",
    ).removesuffix("<|end_message|>")
    filler = (
        "2026-11-20T14:22:01Z INFO scheduler worker=04 queue_depth=12 latency_ms=4.18 "
        "status=healthy shard=west-2 checksum=9f8a7c6b5d4e3a21\n"
    )
    tail = f"\nEnd of archive.\n{CODING_PROMPT_TEXT}<|end_message|>"
    h_ids = tokenizer.encode(header, add_bos=False, add_eos=False, encode_special_tokens=True)
    f_ids = tokenizer.encode(filler, add_bos=False, add_eos=False, encode_special_tokens=True)
    t_ids = tokenizer.encode(tail, add_bos=False, add_eos=False, encode_special_tokens=True)
    rem = max(0, target_tokens - (h_ids.shape[-1] + t_ids.shape[-1]))
    reps = rem // f_ids.shape[-1] + 2
    mid = f_ids.repeat(1, reps)[:, :rem]
    return torch.cat([h_ids, mid, t_ids], dim=-1).contiguous()


class Profiler:
    """HIP event + spin-kernel profiler adapted for Inkling-2 prefill & decode."""

    def __init__(self, torch, per_op: bool, spin_cycles: int):
        self.torch = torch
        self.per_op = per_op
        self.spin_cycles = spin_cycles
        self.active = False
        self.depth = 0
        self.context: list[str] = []
        self.phase = "other"
        self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(2048 if per_op else 64)]
        self.used = 0
        self.marks: list[tuple] = []
        self.segments: list[dict] = []
        self.sync_ops: list[tuple] = []
        self.blockers: list[tuple[str, float]] = []
        self.hot_expert_counts: list[int] = []

    def event(self):
        if self.used == len(self.pool):
            self.pool.append(self.torch.cuda.Event(enable_timing=True))
        ev = self.pool[self.used]
        self.used += 1
        ev.record()
        return ev

    def mark(self, label: str | None):
        self.marks.append((self.event(), label, time.perf_counter()))

    def start_segment(self):
        spin_start = self.event()
        self.torch.cuda._sleep(self.spin_cycles)
        self.segments.append(dict(
            spin_start=spin_start,
            host_start=time.perf_counter(),
            base=len(self.marks),
        ))
        self.mark(None)

    def end_segment(self, reason: str):
        seg = self.segments[-1]
        seg["host_seconds"] = time.perf_counter() - seg["host_start"]
        ctx = self.context[-1] if self.context else ""
        seg["reason"] = f"{self.phase} | {reason}{(' @' + ctx) if ctx else ''}"
        self.mark("segment_end" if not self.per_op else None)
        seg["end"] = len(self.marks) - 1

    def op_done(self, label: str):
        if self.per_op:
            self.mark(label)

    def label(self, kind: str, detail: str = "") -> str:
        ctx = self.context[-1] if self.context else ""
        # Include parent context when innermost is a generic Linear/AttnFn wrapper
        if len(self.context) >= 2 and (
            ctx.startswith("LinearEXL3(")
            or ctx.startswith("LinearFP16(")
            or ctx.startswith("AttnFn(")
        ):
            parent = self.context[-2]
            ctx = f"{parent}>{ctx}"
        return f"{self.phase} | {kind}{(' ' + detail) if detail else ''}{(' @' + ctx) if ctx else ''}"

    def begin_round(self):
        self.used = 0
        self.marks, self.segments, self.sync_ops, self.blockers, self.hot_expert_counts = [], [], [], [], []
        self.active = True
        self.start_segment()

    def end_round(self) -> dict:
        self.end_segment("round_end")
        self.active = False
        self.torch.cuda.synchronize()
        ops: dict[str, list] = defaultdict(lambda: [0, 0.0])
        busy = 0.0
        starved = 0.0
        seg_records = []
        for seg in self.segments:
            first, last = seg["base"], seg["end"]
            spin = seg["spin_start"].elapsed_time(self.marks[first][0])
            seg_ms = self.marks[first][0].elapsed_time(self.marks[last][0])
            busy += seg_ms
            host_ms = seg["host_seconds"] * 1000.0
            if host_ms >= spin:
                starved += seg_ms
            waits = sorted(
                ((self.marks[i][2] - self.marks[i - 1][2]) * 1000.0, str(self.marks[i][1]))
                for i in range(first + 1, last + 1)
            )[-2:]
            seg_records.append(dict(
                reason=seg["reason"],
                gpu_ms=seg_ms,
                spin_ms=spin,
                host_ms=host_ms,
                marks=last - first,
                longest_host_waits=waits,
            ))
            for idx in range(first + 1, last + 1):
                lbl = self.marks[idx][1]
                if lbl is None or lbl == "segment_end":
                    continue
                ops[lbl][0] += 1
                ops[lbl][1] += self.marks[idx - 1][0].elapsed_time(self.marks[idx][0])
        sync_op_ms = 0.0
        for ev0, ev1, lbl in self.sync_ops:
            dt = ev0.elapsed_time(ev1)
            sync_op_ms += dt
            busy += dt
            if self.per_op:
                ops[lbl][0] += 1
                ops[lbl][1] += dt
        return dict(
            busy_ms=busy,
            sync_op_ms=sync_op_ms,
            starved_ms=starved,
            segments=seg_records,
            ops=dict(ops),
            blockers=[b for b in self.blockers if b[1] >= 5.0],
            hot_expert_counts=list(self.hot_expert_counts),
        )


class _BCMoEProxy:
    """Transparent proxy around C++ BC_BlockSparseMLP to time run_bszN / run_single_expert_dq."""

    def __init__(self, inner, prof: Profiler, leaf_fn, k_desc: str):
        self._inner = inner
        self._prof = prof
        self._leaf = leaf_fn
        self._k_desc = k_desc

    def run_bszN(self, y, selected_experts, routing_weights):
        bsz = int(y.shape[0])
        return self._leaf(
            lambda: self._prof.label(f"bc:moe_run_bszN bsz{bsz} {self._k_desc}"),
            lambda: self._inner.run_bszN(y, selected_experts, routing_weights),
        )

    def run_single_expert_dq(self, current_state, expert_idx, yh, interm, interm_a, out_state):
        cnt = int(current_state.shape[0])
        if self._prof.active:
            self._prof.hot_expert_counts.append(cnt)
        return self._leaf(
            lambda: self._prof.label(f"bc:moe_run_single_expert_dq {self._k_desc}"),
            lambda: self._inner.run_single_expert_dq(current_state, expert_idx, yh, interm, interm_a, out_state),
        )

    def run_single_expert(self, current_state, expert_idx):
        return self._leaf(
            lambda: self._prof.label(f"bc:moe_run_single_expert {self._k_desc}"),
            lambda: self._inner.run_single_expert(current_state, expert_idx),
        )

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _BCLinearEXL3Proxy:
    """Transparent proxy around C++ BC_LinearEXL3 to time run_alloc as a leaf."""

    def __init__(self, inner, prof: Profiler, leaf_fn):
        self._inner = inner
        self._prof = prof
        self._leaf = leaf_fn

    def run_alloc(self, x, out_features, fp32):
        return self._leaf(
            lambda: self._prof.label("bc:linear_exl3"),
            lambda: self._inner.run_alloc(x, out_features, fp32),
        )

    def __getattr__(self, name):
        return getattr(self._inner, name)


def install_hooks(prof: Profiler, model, draft=None, *, prefill_mode: bool = False):
    """Wrap ext functions, C++ BC proxies, Inkling2 modules, Triton kernels, and ATen ops."""
    torch = prof.torch
    from torch.utils._python_dispatch import TorchDispatchMode
    import triton.runtime.jit as triton_jit
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.module import Module
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.fp16 import LinearFP16
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    import exllamav3.modules.arch_specific.inkling2 as inkling2_mod
    from exllamav3.modules.arch_specific.inkling2 import (
        Inkling2Attention,
        Inkling2MessageGate,
    )

    restore = []

    def watched(describe, call):
        start = time.perf_counter()
        result = call()
        if prof.active:
            dt = (time.perf_counter() - start) * 1000.0
            if dt > 5.0:
                prof.blockers.append((describe(), dt))
        return result

    def leaf(label_fn, call):
        if not prof.active or prof.depth:
            return call()
        prof.depth += 1
        try:
            result = watched(label_fn, call)
        finally:
            prof.depth -= 1
        prof.op_done(label_fn())
        return result

    # 1. Wrap all ext.* C++/HIP functions
    for name in dir(ext):
        orig = getattr(ext, name)
        if name.startswith("_") or type(orig).__name__ != "builtin_function_or_method":
            continue
        def make_ext(name, orig):
            def wrapped(*args, **kwargs):
                return leaf(lambda: prof.label("ext:" + name), lambda: orig(*args, **kwargs))
            return wrapped
        setattr(ext, name, make_ext(name, orig))
        restore.append((ext, name, orig))

    # 2. Wrap LinearEXL3.forward as CONTEXT (NOT leaf!) so reconstruct_had_slice vs hgemm
    #    and bc.run_alloc are each timed cleanly underneath with exact projection role/K/shape.
    orig_exl3_fwd = LinearEXL3.forward
    def wrapped_exl3_fwd(self, x, params, out_dtype=None):
        rows = x.numel() // x.shape[-1]
        role = projection_role(self.key)
        prof.context.append(f"LinearEXL3({role} K{self.K} {self.in_features}x{self.out_features} r{rows})")
        try:
            return orig_exl3_fwd(self, x, params, out_dtype)
        finally:
            prof.context.pop()
    LinearEXL3.forward = wrapped_exl3_fwd
    restore.append((LinearEXL3, "forward", orig_exl3_fwd))

    orig_fp16_fwd = LinearFP16.forward
    def wrapped_fp16_fwd(self, x, params, out_dtype=None):
        rows = x.numel() // x.shape[-1]
        role = projection_role(self.key)
        prof.context.append(f"LinearFP16({role} {self.in_features}x{self.out_features} r{rows})")
        try:
            return orig_fp16_fwd(self, x, params, out_dtype)
        finally:
            prof.context.pop()
    LinearFP16.forward = wrapped_fp16_fwd
    restore.append((LinearFP16, "forward", orig_fp16_fwd))

    # 3. Proxy C++ .bc instances on BlockSparseMLP and non-expert LinearEXL3 modules
    for mod in model:
        if isinstance(mod, BlockSparseMLP) and mod.bc is not None:
            orig_bc = mod.bc
            kg = getattr(mod.multi_gate, "K", "?") if mod.multi_gate is not None else "?"
            kd = getattr(mod.multi_down, "K", "?") if mod.multi_down is not None else "?"
            k_desc = f"K{kg}" if kg == kd else f"K{kg}/{kd}"
            mod.bc = _BCMoEProxy(orig_bc, prof, leaf, k_desc)
            restore.append((mod, "bc", orig_bc))
        elif hasattr(mod, "inner") and isinstance(getattr(mod, "inner", None), LinearEXL3):
            inner = mod.inner
            if inner.bc is not None:
                orig_bc = inner.bc
                inner.bc = _BCLinearEXL3Proxy(orig_bc, prof, leaf)
                restore.append((inner, "bc", orig_bc))

    # 4. Wrap Inkling2 non-forward entry methods as context pushers
    orig_fwd_qkv = Inkling2Attention.forward_qkv
    def wrapped_fwd_qkv(self, q_in, k_in, v_in, layer_state, slots, params):
        tag = "swa" if self.is_local else "global"
        prof.context.append(f"Inkling2Attn({tag})")
        try:
            return orig_fwd_qkv(self, q_in, k_in, v_in, layer_state, slots, params)
        finally:
            prof.context.pop()
    Inkling2Attention.forward_qkv = wrapped_fwd_qkv
    restore.append((Inkling2Attention, "forward_qkv", orig_fwd_qkv))

    orig_msg_mix = Inkling2MessageGate.mix
    def wrapped_msg_mix(self, hidden_states, message, norm_w=None):
        prof.context.append(f"MsgGate({projection_role(self.key)})")
        try:
            return orig_msg_mix(self, hidden_states, message, norm_w)
        finally:
            prof.context.pop()
    Inkling2MessageGate.mix = wrapped_msg_mix
    restore.append((Inkling2MessageGate, "mix", orig_msg_mix))

    for fn_name, tag in (
        ("inkling2_attn_swa_ring", "AttnFn(swa_ring)"),
        ("inkling2_attn_paged_global", "AttnFn(paged_global)"),
        ("inkling2_attn_nocache", "AttnFn(nocache)"),
    ):
        orig_fn = getattr(inkling2_mod, fn_name)
        def make_attn_wrap(orig_fn, tag):
            def wrapped(*args, **kwargs):
                prof.context.append(tag)
                try:
                    return orig_fn(*args, **kwargs)
                finally:
                    prof.context.pop()
            return wrapped
        setattr(inkling2_mod, fn_name, make_attn_wrap(orig_fn, tag))
        restore.append((inkling2_mod, fn_name, orig_fn))

    # Wrap Module.forward for context stack
    classes = {type(m) for comp in (model, draft) if comp is not None for m in comp}
    wrapped_cls = set()
    for cls in classes:
        for owner in cls.__mro__:
            if (
                owner in wrapped_cls
                or owner in (LinearEXL3, LinearFP16)
                or "forward" not in owner.__dict__
                or not issubclass(owner, Module)
            ):
                continue
            wrapped_cls.add(owner)
            orig = owner.__dict__["forward"]
            def make_mod_fwd(orig, owner):
                def forward(self, *args, **kwargs):
                    role = projection_role(getattr(self, "key", None))
                    prof.context.append(f"{owner.__name__}({role})")
                    try:
                        return orig(self, *args, **kwargs)
                    finally:
                        prof.context.pop()
                return forward
            setattr(owner, "forward", make_mod_fwd(orig, owner))
            restore.append((owner, "forward", orig))

    # Wrap DSpark layer methods if draft present
    if draft is not None:
        from exllamav3.architecture.inkling2_mtp import Inkling2DSparkLayer
        orig_fb = Inkling2DSparkLayer.forward_block
        def wrapped_fb(self, x, params):
            tag = "local" if self.is_local else "global"
            prof.context.append(f"DSparkLayer({tag})")
            try:
                return orig_fb(self, x, params)
            finally:
                prof.context.pop()
        Inkling2DSparkLayer.forward_block = wrapped_fb
        restore.append((Inkling2DSparkLayer, "forward_block", orig_fb))

        orig_uckv = Inkling2DSparkLayer.update_ctx_kv
        def wrapped_uckv(self, targets, alpha, cache, block_table, cache_seqlens):
            tag = "local" if self.is_local else "global"
            prof.context.append(f"DSparkCtxKV({tag})")
            try:
                return orig_uckv(self, targets, alpha, cache, block_table, cache_seqlens)
            finally:
                prof.context.pop()
        Inkling2DSparkLayer.update_ctx_kv = wrapped_uckv
        restore.append((Inkling2DSparkLayer, "update_ctx_kv", orig_uckv))

    # 5. Phase hooks
    def wrap_phase(target, method: str, phase_name: str):
        orig = getattr(target, method)
        def wrapped(*args, **kwargs):
            prev, prof.phase = prof.phase, phase_name
            try:
                return orig(*args, **kwargs)
            finally:
                prof.phase = prev
        restore.append((target, method, vars(target).get(method)))
        setattr(target, method, wrapped)

    wrap_phase(model, "prefill", "prefill_target")
    wrap_phase(model, "forward", "target")
    if hasattr(model, "head") and model.head is not None:
        orig_head_fwd = model.head.forward
        def wrapped_head_fwd(*args, **kwargs):
            # Keep draft_lm_head phase when called from draft._lm_head_raw
            if prof.phase == "draft_lm_head":
                return orig_head_fwd(*args, **kwargs)
            prev, prof.phase = prof.phase, "target_lm_head"
            try:
                return orig_head_fwd(*args, **kwargs)
            finally:
                prof.phase = prev
        restore.append((model.head, "forward", vars(model.head).get("forward")))
        model.head.forward = wrapped_head_fwd

    if draft is not None:
        wrap_phase(draft, "forward", "draft")
        wrap_phase(draft, "sample_from_state", "draft_sample")
        wrap_phase(draft, "_lm_head_raw", "draft_lm_head")
        wrap_phase(
            draft,
            "update_kv_from_target",
            "prefill_draft_update" if prefill_mode else "draft_update",
        )

    # 6. Triton JITFunction.run hook
    orig_triton_run = triton_jit.JITFunction.run
    def wrapped_triton_run(self, *args, **kwargs):
        if kwargs.get("warmup"):
            return orig_triton_run(self, *args, **kwargs)
        kname = getattr(self, "__name__", "?")
        return leaf(
            lambda: prof.label("triton:" + kname),
            lambda: orig_triton_run(self, *args, **kwargs),
        )
    triton_jit.JITFunction.run = wrapped_triton_run
    restore.append((triton_jit.JITFunction, "run", orig_triton_run))

    # 7. Synchronization hooks
    def synchronizing(name: str, fn, *, record_gpu_op: bool = False):
        def wrapped(*args, **kwargs):
            if not prof.active or prof.depth:
                return fn(*args, **kwargs)
            prof.end_segment(name)
            ev0 = prof.event() if record_gpu_op else None
            lbl = prof.label(name) if record_gpu_op else None
            prof.depth += 1
            try:
                return fn(*args, **kwargs)
            finally:
                prof.depth -= 1
                if record_gpu_op and ev0 is not None and lbl is not None:
                    prof.sync_ops.append((ev0, prof.event(), lbl))
                prof.start_segment()
        return wrapped

    for owner, name in (
        (torch.cuda, "synchronize"),
        (torch.cuda.Event, "synchronize"),
        (torch.cuda.Stream, "synchronize"),
    ):
        orig = getattr(owner, name)
        setattr(owner, name, synchronizing("cuda." + name, orig))
        restore.append((owner, name, orig))

    # 8. TorchDispatchMode for ATen CUDA kernels + host-wait sync detection
    class Ops(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func.overloadpacket.__name__
            if prof.active and not prof.depth and name == "to" and is_host_wait(torch, name, args, kwargs):
                return synchronizing("aten:to", lambda: func(*args, **kwargs))()
            if not prof.active or prof.depth or name in NO_KERNEL or getattr(func, "is_view", False):
                if not prof.active:
                    return func(*args, **kwargs)
                return watched(lambda: f"nested aten:{name} depth={prof.depth}", lambda: func(*args, **kwargs))
            found = list(iter_tensors(torch, args, kwargs))
            if is_host_wait(torch, name, args, kwargs):
                return synchronizing(
                    "aten:" + name,
                    lambda: func(*args, **kwargs),
                    record_gpu_op=(name in ("bincount", "nonzero")),
                )()
            if not any(t.is_cuda for t in found):
                return watched(
                    lambda: f"host aten:{name}",
                    lambda: func(*args, **kwargs),
                )
            shape = "x".join(str(s) for s in found[0].shape) if found else ""
            return leaf(lambda: prof.label("aten:" + name, shape), lambda: func(*args, **kwargs))

    mode = Ops()
    mode.__enter__()

    def undo():
        mode.__exit__(None, None, None)
        for owner, name, orig in reversed(restore):
            if orig is None:
                if hasattr(owner, name):
                    delattr(owner, name)
            else:
                setattr(owner, name, orig)

    return undo


def iter_tensors(torch, args, kwargs):
    for v in list(args) + list(kwargs.values()):
        if isinstance(v, torch.Tensor):
            yield v
        elif isinstance(v, (list, tuple)):
            for item in v:
                if isinstance(item, torch.Tensor):
                    yield item


def is_host_wait(torch, name: str, args, kwargs) -> bool:
    if name in ("_local_scalar_dense", "nonzero", "equal", "is_nonzero", "bincount"):
        return any(t.is_cuda for t in iter_tensors(torch, args, kwargs))
    # Only device-to-host (D2H) transfers drain the GPU queue; tiny pageable H2D
    # metadata copies (cache_seqlens/block_table) are staged by HIP without waiting
    # on prior GPU kernels, so treating H2D as a sync injects spurious spin pauses.
    if name == "copy_":
        dst, src = args[0], args[1]
        if not (src.device.type == "cuda" and dst.device.type == "cpu"):
            return False
        blocking = not kwargs.get("non_blocking", args[2] if len(args) > 2 else False)
        return blocking or not dst.is_pinned()
    elif name in ("_to_copy", "to"):
        src = args[0]
        if src.device.type != "cuda":
            return False
        dev = kwargs.get("device")
        if dev is None and name == "to" and len(args) > 1:
            other = args[1]
            dev = other.device if isinstance(other, torch.Tensor) else (
                other if isinstance(other, (torch.device, str)) else None
            )
        if dev is None or torch.device(dev).type != "cpu":
            return False
        flags = [a for a in args[2:] if isinstance(a, bool)]
        blocking = not kwargs.get("non_blocking", flags[0] if flags else False)
        return blocking or not bool(kwargs.get("pin_memory"))
    return False


def spin_cycles_for(torch, milliseconds: float) -> tuple[int, float]:
    # Warm up sleep kernel so calibration does not include JIT/init overhead.
    torch.cuda._sleep(1_000_000)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    torch.cuda._sleep(10_000_000)
    e.record()
    torch.cuda.synchronize()
    per_ms = 10_000_000.0 / s.elapsed_time(e)
    return int(per_ms * milliseconds), per_ms


def dispatch_floor(torch, count: int = 2000) -> float:
    x = torch.zeros(1, device="cuda")
    for _ in range(10):
        x.add_(1)
    torch.cuda.synchronize()
    cycles, _ = spin_cycles_for(torch, 40.0)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(cycles)
    s.record()
    for _ in range(count):
        x.add_(1)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / count


# ---------------------------------------------------------------------------
# Category classification (mutually exclusive, sums to 100% of kernels ms)
# ---------------------------------------------------------------------------

def classify_prefill_label(label: str) -> str:
    phase, _, rest = label.partition(" | ")
    if phase == "prefill_draft_update":
        return "Prefill draft_update (DSpark ctx KV)"
    if "ext:exl3_moe" in rest:
        return "MoE: exl3_moe"
    if "bc:moe_run_single_expert_dq" in rest or "bc:moe_run_single_expert" in rest:
        return "MoE: run_single_expert_dq (fallback)"
    if "BlockSparseMLP(" in rest:
        if any(k in rest for k in ("aten:index_select", "aten:index_add_", "aten:mul_")):
            return "MoE: hot-expert gather/scatter"
        return "MoE: router / argsort / bincount"
    if "LinearEXL3(attn." in rest or ("Inkling2Attn(" in rest and "LinearEXL3(" in rest):
        if any(k in rest for k in ("ext:reconstruct_had_slice", "ext:reconstruct_slice", "ext:reconstruct", "ext:had_r_128")):
            return "Attn EXL3: reconstruct_had_slice"
        if "ext:hgemm" in rest or "bc:linear_exl3" in rest:
            return "Attn EXL3: hgemm"
        return "Attn EXL3: other"
    if "AttnFn(swa_ring)" in rest or "triton:_inkling2_swa_ring" in rest or "triton:_inkling2_ring_kv_update" in rest:
        return "Attn: SWA ring (40 visits)"
    if (
        "AttnFn(paged_global)" in rest
        or "triton:_inkling2_qc_stage" in rest
        or "triton:_inkling2_staged_prefill" in rest
        or "triton:_inkling2_paged_prefill" in rest
        or "triton:aster_quant_paged" in rest
    ):
        return "Attn: Global paged/staged (8 visits)"
    if "Inkling2Attn(" in rest and any(op in rest for op in ("aten:matmul", "aten:mm", "aten:bmm")) and "LinearFP16(" not in rest:
        if "x16 @" in rest or "x16 " in rest:
            return "Attn: rel_logits matmul"
        if "x2304 @" in rest or "x2304 " in rest:
            return "inkling2_ops: dynamic_sconv (+ proj)"
        return "Attn: rel_logits matmul"
    if "Inkling2Attn(global)" in rest and "aten:linear" in rest:
        return "inkling2_ops: dynamic_sconv (+ proj)"
    if "ext:inkling2_block_attn_res" in rest:
        return "inkling2_ops: block_attn_res"
    if "ext:inkling2_message_gate_mix" in rest or "MsgGate(" in rest:
        return "inkling2_ops: message_gate_mix"
    if "ext:inkling2_static_sconv" in rest:
        return "inkling2_ops: static_sconv"
    if "ext:inkling2_dynamic_sconv" in rest or "ext:inkling2_small_linear_f32" in rest:
        return "inkling2_ops: dynamic_sconv (+ proj)"
    if "ext:inkling2_l2_clip" in rest:
        return "inkling2_ops: l2_clip"
    return "Other (norms, adds, mul_sigmoid, sink, embed)"


def classify_decode_label(label: str) -> str:
    phase, _, rest = label.partition(" | ")
    if phase == "draft":
        return "DSpark: 3-layer forward"
    if phase == "draft_lm_head":
        return "DSpark: draft lm_head"
    if phase == "draft_sample":
        if "ext:inkling2_markov_bias_argmax" in rest:
            return "DSpark: Markov argmax kernel"
        return "DSpark: Markov RNN & prep"
    if phase == "draft_update":
        return "DSpark: KV updates (ctx)"
    if phase == "target_lm_head":
        return "Target: lm_head"
    if phase == "other":
        return "Generator / sampling / rewind"
    # phase == "target"
    if "bc:moe_run_bszN" in rest or "ext:exl3_mgemm" in rest or "ext:exl3_moe" in rest:
        return "MoE: exl3_mgemv / run_bszN"
    if "BlockSparseMLP(" in rest:
        return "MoE: router / prep"
    if "LinearEXL3(attn." in rest or ("Inkling2Attn(" in rest and "LinearEXL3(" in rest):
        return "Attn EXL3 projs (wq/wk/wv/wr/gate/wo)"
    if "AttnFn(swa_ring)" in rest or "triton:_inkling2_swa_ring" in rest or "triton:_inkling2_ring_kv_update" in rest:
        return "Attn: SWA ring (40 visits)"
    if (
        "AttnFn(paged_global)" in rest
        or "triton:_inkling2_paged_decode" in rest
        or "triton:aster_quant_paged" in rest
    ):
        return "Attn: Global paged (8 visits)"
    if "Inkling2Attn(" in rest and any(op in rest for op in ("aten:matmul", "aten:mm", "aten:bmm")) and "LinearFP16(" not in rest:
        if "x16 @" in rest or "x16 " in rest:
            return "Attn: rel_logits matmul"
        if "x2304 @" in rest or "x2304 " in rest:
            return "inkling2_ops: dynamic_sconv (+ proj)"
        return "Attn: rel_logits matmul"
    if "Inkling2Attn(global)" in rest and "aten:linear" in rest:
        return "inkling2_ops: dynamic_sconv (+ proj)"
    if "ext:inkling2_block_attn_res" in rest:
        return "inkling2_ops: block_attn_res"
    if "ext:inkling2_message_gate_mix" in rest or "MsgGate(" in rest:
        return "inkling2_ops: message_gate_mix"
    if "ext:inkling2_static_sconv" in rest:
        return "inkling2_ops: static_sconv"
    if "ext:inkling2_dynamic_sconv" in rest or "ext:inkling2_small_linear_f32" in rest:
        return "inkling2_ops: dynamic_sconv (+ proj)"
    if "ext:inkling2_l2_clip" in rest:
        return "inkling2_ops: l2_clip"
    return "Target other (norms, adds, mul_sigmoid, sink)"


def aggregate_categories(ops_list: list[dict], classifier) -> list[dict]:
    totals: dict[str, list] = defaultdict(lambda: [0.0, 0.0])
    for row in ops_list:
        cat = classifier(row["label"])
        totals[cat][0] += row["calls_per_round"]
        totals[cat][1] += row["ms_per_round"]
    total_ms = sum(v[1] for v in totals.values()) or 1e-9
    return sorted(
        (
            {
                "category": k,
                "calls": round(v[0], 2),
                "ms": round(v[1], 4),
                "share_pct": round(100.0 * v[1] / total_ms, 2),
            }
            for k, v in totals.items()
        ),
        key=lambda x: -x["ms"],
    )


def extract_subtables(ops_list: list[dict], *, prefill: bool) -> dict:
    """Extract fine-grained sub-breakdowns for Attn EXL3 projections, Global/SWA kernels, and DSpark."""
    attn_exl3: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    global_attn: dict[str, list] = defaultdict(lambda: [0.0, 0.0])
    swa_attn: dict[str, list] = defaultdict(lambda: [0.0, 0.0])
    dspark_sub: dict[str, list] = defaultdict(lambda: [0.0, 0.0])

    for row in ops_list:
        lbl = row["label"]
        c = row["calls_per_round"]
        ms = row["ms_per_round"]
        phase, _, rest = lbl.partition(" | ")

        # Attn EXL3 by projection role
        if "LinearEXL3(attn." in rest or ("Inkling2Attn(" in rest and "LinearEXL3(" in rest):
            for proj in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
                if f".{proj} " in rest or f"({proj} " in rest:
                    if "reconstruct" in rest or "had_r_128" in rest:
                        kind = "reconstruct_had"
                    elif "hgemm" in rest:
                        kind = "hgemm"
                    elif "bc:linear_exl3" in rest:
                        kind = "bc_linear_exl3"
                    else:
                        kind = "other"
                    attn_exl3[proj][kind + "_ms"] += ms
                    attn_exl3[proj][kind + "_calls"] += c
                    attn_exl3[proj]["total_ms"] += ms
                    break

        # Global attention kernel breakdown
        if "AttnFn(paged_global)" in rest or "triton:_inkling2_qc_stage" in rest or "triton:_inkling2_staged_prefill" in rest or "triton:_inkling2_paged_" in rest or (phase in ("prefill_target", "target") and "triton:aster_quant_paged" in rest):
            op = rest.split(" @")[0]
            global_attn[op][0] += c
            global_attn[op][1] += ms

        # SWA attention kernel breakdown
        if "AttnFn(swa_ring)" in rest or "triton:_inkling2_swa_ring" in rest or "triton:_inkling2_ring_kv_update" in rest:
            op = rest.split(" @")[0]
            swa_attn[op][0] += c
            swa_attn[op][1] += ms

        # DSpark sub-breakdown
        if phase in ("draft", "draft_lm_head", "draft_sample", "draft_update", "prefill_draft_update"):
            op = rest.split(" @")[0]
            if phase == "draft":
                if "aten:mm" in op or "aten:addmm" in op:
                    bucket = f"draft_dense_gemm ({op})"
                elif "triton:" in op:
                    bucket = f"draft_attn ({op})"
                else:
                    bucket = f"draft_other ({op})"
            else:
                bucket = f"{phase}:{op}"
            dspark_sub[bucket][0] += c
            dspark_sub[bucket][1] += ms

    def to_sorted(d):
        return sorted(
            ({"op": k, "calls": round(v[0], 2), "ms": round(v[1], 4)} for k, v in d.items()),
            key=lambda x: -x["ms"],
        )

    return {
        "attn_exl3_by_proj": {
            k: {sk: round(sv, 4) for sk, sv in sorted(v.items())}
            for k, v in sorted(attn_exl3.items(), key=lambda kv: -kv[1]["total_ms"])
        },
        "global_attn_ops": to_sorted(global_attn),
        "swa_attn_ops": to_sorted(swa_attn),
        "dspark_ops": to_sorted(dspark_sub),
    }


def summarize_ops(round_rows: list[dict]) -> list[dict]:
    if not round_rows:
        return []
    totals: dict[str, list] = defaultdict(lambda: [0, 0.0])
    for r in round_rows:
        for lbl, (cnt, ms) in r["ops"].items():
            totals[lbl][0] += cnt
            totals[lbl][1] += ms
    n = len(round_rows)
    return sorted(
        (
            {
                "label": k,
                "calls_per_round": v[0] / n,
                "ms_per_round": v[1] / n,
            }
            for k, v in totals.items()
        ),
        key=lambda x: -x["ms_per_round"],
    )


def summarize_segments(seg_list: list[dict]) -> dict:
    by_reason: dict[str, list] = defaultdict(lambda: [0, 0.0, 0.0])
    tolist_syncs = 0
    bincount_syncs = 0
    for s in seg_list:
        r = s["reason"]
        by_reason[r][0] += 1
        by_reason[r][1] += s["gpu_ms"]
        by_reason[r][2] += s["host_ms"]
        if "BlockSparseMLP(" in r and ("copy_" in r or "_to_copy" in r or "aten:to" in r):
            tolist_syncs += 1
        elif "BlockSparseMLP(" in r and "aten:bincount" in r:
            bincount_syncs += 1
    return {
        "segment_count": len(seg_list),
        "expert_count_tolist_syncs": tolist_syncs,
        "bincount_syncs": bincount_syncs,
        "by_reason": sorted(
            (
                {
                    "reason": k,
                    "count": v[0],
                    "gpu_ms": round(v[1], 3),
                    "host_enqueue_ms": round(v[2], 3),
                }
                for k, v in by_reason.items()
            ),
            key=lambda x: -x["count"],
        ),
    }


# ---------------------------------------------------------------------------
# Prefill profiling
# ---------------------------------------------------------------------------

def run_prefill_chunk(model, draft, cache, draft_cache, chunk_ids, block_table, start_pos: int, rec_state, prof: Profiler | None = None):
    import torch
    params = {
        "attn_mode": "flash_attn",
        "block_table": block_table,
        "cache": cache,
        "cache_seqlens": torch.tensor([start_pos], dtype=torch.int32),
        "recurrent_states": [rec_state],
    }
    if draft is not None:
        params.update(draft.draft_verifier_params)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if prof is not None:
        prof.begin_round()
    model.prefill(input_ids=chunk_ids, params=params)
    if draft is not None:
        draft.update_kv_from_target(
            target_hidden=params.get("export_states"),
            cache=draft_cache,
            params={
                "block_table": block_table,
                "cache_seqlens": params["cache_seqlens"],
            },
        )
    detail = prof.end_round() if prof is not None else None
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return wall_ms, detail


def profile_prefill_suite(
    model,
    draft,
    cache,
    draft_cache,
    tokenizer,
    torch,
    spin_prefill: int,
    chunk_size: int = 1024,
    real_occupied: int = 16384,
    synth_occupied: int = 118784,
) -> list[dict]:
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.modules.arch_specific.inkling2 import Inkling2State

    # Build diverse 1024-token chunk + repetitive 16K prefix so we test BOTH realistic diverse routing
    # and skewed repetitive routing (needle-style log filler), plus real 16K and synthetic 32K occupied KV.
    diverse_chunk = build_diverse_text_chunk(tokenizer, chunk_size)
    rep_full_ids = build_occupied_prompt(tokenizer, real_occupied + chunk_size)
    rep_chunk0 = rep_full_ids[:, :chunk_size].contiguous()

    # Allocate a single recurrent state slot 0
    rec_state = Inkling2State(cache, slot=0, position=0, clear=True)

    def measure_one_case(
        label: str,
        occupied: int,
        method: str,
        chunk_ids,
        block_table,
        stashed_state: dict | None,
        normal_reps: int = 2,
    ) -> dict:
        def reset_state():
            if stashed_state is None:
                rec_state.reset()
                rec_state.position = occupied
            else:
                rec_state.position = stashed_state["position"]
                rec_state.unstash(stashed_state)
                rec_state.position = occupied

        # Normal passes
        normal_ms_list = []
        for _ in range(normal_reps):
            reset_state()
            ms, _ = run_prefill_chunk(model, draft, cache, draft_cache, chunk_ids, block_table, occupied, rec_state, prof=None)
            normal_ms_list.append(ms)

        # Segments pass
        reset_state()
        prof_seg = Profiler(torch, per_op=False, spin_cycles=spin_prefill)
        undo = install_hooks(prof_seg, model, draft, prefill_mode=True)
        try:
            seg_wall_ms, seg_detail = run_prefill_chunk(
                model, draft, cache, draft_cache, chunk_ids, block_table, occupied, rec_state, prof=prof_seg
            )
        finally:
            undo()

        # Kernels pass
        reset_state()
        prof_kern = Profiler(torch, per_op=True, spin_cycles=spin_prefill)
        undo = install_hooks(prof_kern, model, draft, prefill_mode=True)
        try:
            kern_wall_ms, kern_detail = run_prefill_chunk(
                model, draft, cache, draft_cache, chunk_ids, block_table, occupied, rec_state, prof=prof_kern
            )
        finally:
            undo()

        # Trailing normal check
        reset_state()
        normal_after_ms, _ = run_prefill_chunk(
            model, draft, cache, draft_cache, chunk_ids, block_table, occupied, rec_state, prof=None
        )
        normal_med = statistics.median(normal_ms_list)
        seg_busy = seg_detail["busy_ms"]
        kern_busy = kern_detail["busy_ms"]
        ops_list = summarize_ops([kern_detail])
        cats = aggregate_categories(ops_list, classify_prefill_label)
        subtables = extract_subtables(ops_list, prefill=True)
        seg_summary = summarize_segments(seg_detail["segments"])
        hot_counts = kern_detail["hot_expert_counts"]
        total_ops = int(round(sum(r["calls_per_round"] for r in ops_list)))

        entry = {
            "label": label,
            "occupied": occupied,
            "chunk_tokens": int(chunk_ids.shape[-1]),
            "method": method,
            "normal_wall_ms": round(normal_med, 3),
            "normal_reps_ms": [round(x, 3) for x in normal_ms_list],
            "normal_after_ms": round(normal_after_ms, 3),
            "prefill_tok_s": round(int(chunk_ids.shape[-1]) / (normal_med / 1000.0), 2),
            "gpu_busy_ms": round(seg_busy, 3),
            "host_sync_idle_ms": round(normal_med - seg_busy, 3),
            "host_sync_idle_pct": round(100.0 * (normal_med - seg_busy) / max(normal_med, 1e-6), 2),
            "starved_ms": round(seg_detail["starved_ms"], 3),
            "kernels_sum_ms": round(kern_busy, 3),
            "event_overhead_ms": round(kern_busy - seg_busy, 3),
            "profiled_ops": total_ops,
            "segments_summary": seg_summary,
            "blockers_segments": seg_detail["blockers"][:10],
            "blockers_kernels": kern_detail["blockers"][:10],
            "hot_expert_fallback": {
                "calls": len(hot_counts),
                "total_tokens": sum(hot_counts),
                "min_tokens": min(hot_counts) if hot_counts else 0,
                "max_tokens": max(hot_counts) if hot_counts else 0,
            },
            "categories": cats,
            "subtables": subtables,
            "ops": ops_list,
        }
        print(
            f"  [Prefill {label} occ={occupied}] wall={normal_med:.1f}ms ({entry['prefill_tok_s']:.1f} tok/s), "
            f"gpu={seg_busy:.1f}ms, host_idle={normal_med - seg_busy:.1f}ms ({entry['host_sync_idle_pct']:.1f}%), "
            f"syncs(bincount={seg_summary['bincount_syncs']},tolist={seg_summary['expert_count_tolist_syncs']}), "
            f"hot_dq={len(hot_counts)}, ops={total_ops}, starved={entry['starved_ms']:.1f}ms",
            flush=True,
        )
        return entry

    cases = []

    # 1. Warmup (plain + TorchDispatchMode warmup so dispatch tables are compiled before timing)
    bt0 = torch.arange((chunk_size + PAGE_SIZE - 1) // PAGE_SIZE, dtype=torch.int32).unsqueeze(0)
    rec_state.reset()
    run_prefill_chunk(model, draft, cache, draft_cache, diverse_chunk, bt0, 0, rec_state, prof=None)
    rec_state.reset()
    _warm_prof = Profiler(torch, per_op=False, spin_cycles=spin_prefill)
    _warm_undo = install_hooks(_warm_prof, model, draft, prefill_mode=True)
    try:
        # prof.active stays False -> warms up TorchDispatchMode dispatch caches with zero spin/event overhead
        run_prefill_chunk(model, draft, cache, draft_cache, diverse_chunk, bt0, 0, rec_state, prof=None)
    finally:
        _warm_undo()

    # Diverse text at occupied=0 (realistic MoE routing) + repetitive log filler at occupied=0 (skewed hot experts)
    cases.append(measure_one_case("short_occ0_diverse", 0, "real_diverse_text", diverse_chunk, bt0, None))
    cases.append(measure_one_case("short_occ0_repetitive", 0, "real_repetitive_log", rep_chunk0, bt0, None))

    # 2. Real fill of 16,384 tokens (16 chunks of 1024), then measure chunk 17 (diverse) at occupied=16384
    print(f"  Filling real {real_occupied}-token context ({real_occupied // chunk_size} chunks)...", flush=True)
    rec_state.reset()
    pages_16k_plus = (real_occupied + chunk_size + PAGE_SIZE - 1) // PAGE_SIZE
    bt16 = torch.arange(pages_16k_plus, dtype=torch.int32).unsqueeze(0)
    t_fill0 = time.perf_counter()
    for pos in range(0, real_occupied, chunk_size):
        cid = rep_full_ids[:, pos : pos + chunk_size].contiguous()
        run_prefill_chunk(model, draft, cache, draft_cache, cid, bt16, pos, rec_state, prof=None)
    fill_s = time.perf_counter() - t_fill0
    print(f"  Real {real_occupied}-token fill done in {fill_s:.1f}s ({real_occupied / fill_s:.1f} tok/s)", flush=True)

    stashed_16k = rec_state.stash()
    cases.append(measure_one_case("real_occ16k", real_occupied, "real_diverse_after_16k_fill", diverse_chunk, bt16, stashed_16k))

    # 3. Synthetic 32K occupied KV (32,768 = exact multiple of 2048 & 256, tiles real 16K aster5 pages!)
    if synth_occupied > real_occupied:
        src_pages = real_occupied // PAGE_SIZE
        occ_pages = synth_occupied // PAGE_SIZE
        total_pages = (synth_occupied + chunk_size + PAGE_SIZE - 1) // PAGE_SIZE
        for cl in list(cache.layers.values()) + (list(draft_cache.layers.values()) if draft_cache is not None else []):
            for t in (cl.qk, cl.qv, cl.sk, cl.sv):
                if t is None:
                    continue
                for dst in range(src_pages, occ_pages, src_pages):
                    n = min(src_pages, occ_pages - dst)
                    t[dst : dst + n].copy_(t[:n])
        torch.cuda.synchronize()
        bt_synth = torch.arange(total_pages, dtype=torch.int32).unsqueeze(0)
        cases.append(
            measure_one_case(
                f"synth_occ{synth_occupied // 1024}k",
                synth_occupied,
                f"synthetic_tiled_from_real_{real_occupied}_aster5_kv",
                diverse_chunk,
                bt_synth,
                stashed_16k,
            )
        )

    rec_state.reset()
    torch.cuda.empty_cache()
    return cases


# ---------------------------------------------------------------------------
# Message gate Phase 1 / Phase 2 / Norm micro-breakdown at N=1024
# ---------------------------------------------------------------------------

def microbench_message_gate(model, torch, N: int = 1024, reps: int = 20) -> dict:
    from exllamav3.ext import exllamav3_ext as ext

    layer6 = None
    for m in model.modules:
        if getattr(m, "layer_idx", None) == 6 and getattr(m, "q_gate", None) is not None:
            layer6 = m
            break
    if layer6 is None:
        return {}

    gate = layer6.q_gate
    norm_w = layer6.attn_norm.weight.data if layer6.attn_norm is not None else layer6.q_input_norm.weight.data
    H = gate.hidden_size
    eps = gate.rms_norm_eps
    dev = gate.down_w.device

    h = torch.randn((1, N, H), dtype=torch.float32, device=dev)
    m = torch.randn((1, N, H), dtype=torch.float32, device=dev)
    dw = gate.down_w
    fw = gate.forget_w
    gw = gate.gain_w

    def bench(fn, warmup=5, iters=reps):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    full_ms = bench(lambda: ext.inkling2_message_gate_mix(h, m, dw, fw, gw, eps, norm_w))
    nonorm_ms = bench(lambda: ext.inkling2_message_gate_mix(h, m, dw, fw, gw, eps, None))
    norm_ms = max(0.0, full_ms - nonorm_ms)

    # Estimate Phase 1 components: cat prep (2x rms + concat -> dw.dtype) + at::linear(cat, dw)
    cat = torch.empty((N, 2 * H), dtype=dw.dtype, device=dev)
    g_bf16 = torch.randn((N, dw.shape[0]), dtype=fw.dtype, device=dev)
    down_gemm_ms = bench(lambda: torch.nn.functional.linear(cat, dw))
    # Approximate prep_cat using PyTorch rms+cat or 2x ext.rms_norm
    h_2d = h.view(N, H)
    m_2d = m.view(N, H)
    tmp_h = torch.empty((N, H), dtype=torch.half, device=dev)
    tmp_m = torch.empty((N, H), dtype=torch.half, device=dev)
    rms2_ms = bench(lambda: (ext.rms_norm(h_2d, None, tmp_h, eps, 0.0, 1.0, False, False),
                             ext.rms_norm(m_2d, None, tmp_m, eps, 0.0, 1.0, False, False)))
    p1_est_ms = down_gemm_ms + rms2_ms
    p2_est_ms = max(0.0, nonorm_ms - p1_est_ms)

    # Roofline for Phase 2 via BLAS GEMM: stacked [fw; gw] @ g.T
    fg_w = torch.cat((fw, gw), dim=0).contiguous()
    fg_gemm_ms = bench(lambda: torch.nn.functional.linear(g_bf16, fg_w))

    calls_per_chunk = 96  # 24 loop visits (L6-17 x passes 1 & 2) x 4 gates
    return {
        "N": N,
        "H": H,
        "R": int(dw.shape[0]),
        "weight_dtype": str(fw.dtype),
        "calls_per_chunk": calls_per_chunk,
        "per_call_ms": {
            "full_with_norm": round(full_ms, 4),
            "no_norm_p1_plus_p2": round(nonorm_ms, 4),
            "trailing_norm": round(norm_ms, 4),
            "phase1_down_gemm": round(down_gemm_ms, 4),
            "phase1_prep_est": round(rms2_ms, 4),
            "phase1_total_est": round(p1_est_ms, 4),
            "phase2_scalar_est": round(p2_est_ms, 4),
            "phase2_blas_roofline_stacked_fg": round(fg_gemm_ms, 4),
        },
        "per_chunk_96x_ms": {
            "full_with_norm": round(full_ms * calls_per_chunk, 2),
            "trailing_norm": round(norm_ms * calls_per_chunk, 2),
            "phase1_total_est": round(p1_est_ms * calls_per_chunk, 2),
            "phase2_scalar_est": round(p2_est_ms * calls_per_chunk, 2),
            "phase2_blas_roofline_stacked_fg": round(fg_gemm_ms * calls_per_chunk, 2),
        },
    }


def microbench_global_attn_scaling(torch, chunk_size: int = 1024, max_ctx: int = 122880) -> list[dict]:
    """Standalone 1-layer aster5 global attention scaling up to 120K (zero WDDM spill, ~150 MiB VRAM)."""
    from types import SimpleNamespace
    from exllamav3.cache.aster import CacheLayer_aster
    from exllamav3.constants import PAGE_SIZE
    from exllamav3.modules.attention_fn.inkling2_triton import inkling2_attn_paged_global

    dev = torch.device("cuda:0")
    dummy_attn = SimpleNamespace(num_kv_heads=8, head_dim=128)
    cl = CacheLayer_aster(None, dummy_attn, cache_id=0, max_num_tokens=max_ctx)
    cl.alloc(dev)

    # Populate 4 real quantized pages then tile across all 480 pages so scales/codes are finite and valid
    k_seed = torch.randn((1, 1024, 8, 128), dtype=torch.half, device=dev) * 0.25
    v_seed = torch.randn((1, 1024, 8, 128), dtype=torch.half, device=dev) * 0.25
    bt_seed = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0)
    cl.update_kv_direct(torch.tensor([0], dtype=torch.int32, device=dev), bt_seed, k_seed, v_seed, 1024)
    total_pages = max_ctx // PAGE_SIZE
    for t in (cl.qk, cl.qv, cl.sk, cl.sv):
        for dst in range(4, total_pages, 4):
            n = min(4, total_pages - dst)
            t[dst : dst + n].copy_(t[:n])
    torch.cuda.synchronize()

    scale = 128 ** -0.5
    rows = []
    for occ in (0, 16384, 32768, 65536, 118784):
        if occ + chunk_size > max_ctx:
            continue
        npages = (occ + chunk_size + PAGE_SIZE - 1) // PAGE_SIZE
        bt = torch.arange(npages, dtype=torch.int32, device=dev).unsqueeze(0)
        seqlens = torch.tensor([occ], dtype=torch.int32, device=dev)

        def bench_q(q_len: int, iters: int = 8) -> float:
            q = torch.randn((1, q_len, 24, 128), dtype=torch.half, device=dev) * 0.25
            k = torch.randn((1, q_len, 8, 128), dtype=torch.half, device=dev) * 0.25
            v = torch.randn((1, q_len, 8, 128), dtype=torch.half, device=dev) * 0.25
            rel = torch.randn((1, q_len, 24, 1024), dtype=torch.half, device=dev) * 0.1
            sinks = torch.zeros((1, q_len, 24), dtype=torch.float32, device=dev)
            for _ in range(3):
                inkling2_attn_paged_global(q, k, v, cl, bt, seqlens, rel, sinks, scale=scale)
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                inkling2_attn_paged_global(q, k, v, cl, bt, seqlens, rel, sinks, scale=scale)
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        pf_1 = bench_q(chunk_size, iters=6)
        m1_1 = bench_q(1, iters=12)
        m4_1 = bench_q(4, iters=12)
        m6_1 = bench_q(6, iters=12)
        rows.append({
            "occupied": occ,
            "prefill_T1024_1visit_ms": round(pf_1, 3),
            "prefill_T1024_8visits_ms": round(pf_1 * 8.0, 2),
            "decode_M1_8visits_ms": round(m1_1 * 8.0, 2),
            "decode_M4_8visits_ms": round(m4_1 * 8.0, 2),
            "decode_M6_8visits_ms": round(m6_1 * 8.0, 2),
        })
        print(
            f"  [Global 1-layer aster5 occ={occ:6d}] 8x prefill T=1024: {pf_1*8:6.2f} ms | "
            f"8x decode M1={m1_1*8:5.2f} ms, M4={m4_1*8:5.2f} ms, M6={m6_1*8:5.2f} ms",
            flush=True,
        )
    cl.free()
    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# Decode profiling
# ---------------------------------------------------------------------------

def make_generator(model, cache, tokenizer, draft, draft_cache, num_draft_tokens: int | None, chunk_size: int = 1024):
    from exllamav3 import Generator
    return Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=1,
        max_chunk_size=chunk_size,
        max_q_size=3,
        draft_model=draft if num_draft_tokens else None,
        draft_cache=draft_cache if num_draft_tokens else None,
        num_draft_tokens=num_draft_tokens if num_draft_tokens else None,
        enable_defrag=False,
        cpu_cache_size=0,
        recurrent_cache_size=1024**3,
        recurrent_checkpoint_interval=1_048_576,
        record_draft_stats=True,
    )


def run_decode_fresh(
    model, cache, tokenizer, draft, draft_cache, prompt_ids,
    *,
    num_draft_tokens: int | None,
    target_rounds: int,
    prof: Profiler | None = None,
    chunk_size: int = 1024,
) -> tuple[list[int], list[dict], dict]:
    import torch
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler

    gen = make_generator(model, cache, tokenizer, draft, draft_cache, num_draft_tokens, chunk_size)
    max_toks = target_rounds * ((num_draft_tokens or 0) + 1) + 16
    job = Job(
        input_ids=prompt_ids,
        max_new_tokens=max_toks,
        sampler=ArgmaxSampler(),
        stop_conditions=[],
    )
    gen.enqueue(job)
    emitted_all: list[int] = []
    decode_rows: list[dict] = []
    try:
        while gen.num_remaining_jobs() and len(decode_rows) < target_rounds:
            is_decode = job.is_prefill_done()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if prof is not None and is_decode:
                prof.begin_round()
            batch = gen.iterate()
            detail = prof.end_round() if (prof is not None and is_decode) else None
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0

            step_toks = []
            for ev in batch:
                ids_out = ev.get("token_ids")
                if ids_out is not None:
                    step_toks.extend(ids_out.flatten().tolist() if hasattr(ids_out, "flatten") else list(ids_out))
            emitted_all.extend(step_toks)
            if is_decode:
                row = dict(ms=wall_ms, tokens=len(step_toks))
                if detail is not None:
                    row.update(detail)
                decode_rows.append(row)
        stats = dict(
            accepted=int(getattr(job, "accepted_draft_tokens", 0)),
            rejected=int(getattr(job, "rejected_draft_tokens", 0)),
        )
        gen.clear_queue()
    finally:
        del gen
    return emitted_all, decode_rows, stats


def run_decode_single_prefill_multi_pass(
    model, cache, tokenizer, draft, draft_cache, prompt_ids,
    *,
    num_draft_tokens: int | None,
    spin_decode: int,
    warmup_rounds: int = 2,
    normal1_rounds: int = 16,
    seg_rounds: int = 10,
    kern_rounds: int = 10,
    normal2_rounds: int = 16,
    chunk_size: int = 1024,
) -> dict:
    """Prefill a long prompt ONCE, then run normal -> segments -> kernels -> normal across decode rounds."""
    import torch
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler

    total_rounds = warmup_rounds + normal1_rounds + seg_rounds + kern_rounds + normal2_rounds
    gen = make_generator(model, cache, tokenizer, draft, draft_cache, num_draft_tokens, chunk_size)
    max_toks = total_rounds * ((num_draft_tokens or 0) + 1) + 32
    job = Job(
        input_ids=prompt_ids,
        max_new_tokens=max_toks,
        sampler=ArgmaxSampler(),
        stop_conditions=[],
    )
    gen.enqueue(job)

    # Phase schedule over decode round index
    b1 = warmup_rounds
    b2 = b1 + normal1_rounds
    b3 = b2 + seg_rounds
    b4 = b3 + kern_rounds
    b5 = b4 + normal2_rounds

    buckets: dict[str, list[dict]] = defaultdict(list)
    active_mode = "normal"
    prof = None
    undo = None
    decode_idx = 0
    prefill_t0 = time.perf_counter()
    prefill_s = None

    try:
        while gen.num_remaining_jobs() and decode_idx < b5:
            is_decode = job.is_prefill_done()
            if is_decode:
                if prefill_s is None:
                    torch.cuda.synchronize()
                    prefill_s = time.perf_counter() - prefill_t0
                if decode_idx < b1:
                    want = "warmup"
                elif decode_idx < b2:
                    want = "normal1"
                elif decode_idx < b3:
                    want = "segments"
                elif decode_idx < b4:
                    want = "kernels"
                else:
                    want = "normal2"

                want_hook = "segments" if want == "segments" else ("kernels" if want == "kernels" else "normal")
                if want_hook != active_mode:
                    if undo is not None:
                        undo()
                        undo = None
                        prof = None
                    if want_hook in ("segments", "kernels"):
                        prof = Profiler(torch, per_op=(want_hook == "kernels"), spin_cycles=spin_decode)
                        undo = install_hooks(prof, model, draft if num_draft_tokens else None, prefill_mode=False)
                    active_mode = want_hook

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if prof is not None and is_decode:
                prof.begin_round()
            batch = gen.iterate()
            detail = prof.end_round() if (prof is not None and is_decode) else None
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0

            if is_decode:
                step_toks = 0
                for ev in batch:
                    ids_out = ev.get("token_ids")
                    if ids_out is not None:
                        step_toks += len(ids_out.flatten().tolist() if hasattr(ids_out, "flatten") else list(ids_out))
                row = dict(ms=wall_ms, tokens=step_toks)
                if detail is not None:
                    row.update(detail)
                buckets[want].append(row)
                decode_idx += 1

        stats = dict(
            accepted=int(getattr(job, "accepted_draft_tokens", 0)),
            rejected=int(getattr(job, "rejected_draft_tokens", 0)),
        )
        gen.clear_queue()
    finally:
        if undo is not None:
            undo()
        del gen

    return summarize_decode_case(
        buckets["normal1"],
        buckets["segments"],
        buckets["kernels"],
        buckets["normal2"],
        tokens_match=None,
        stats=stats,
        prefill_seconds=prefill_s,
    )


def summarize_decode_case(
    normal1: list[dict],
    seg_rows: list[dict],
    kern_rows: list[dict],
    normal2: list[dict],
    *,
    tokens_match: bool | None,
    stats: dict,
    prefill_seconds: float | None = None,
) -> dict:
    norm_med = statistics.median(r["ms"] for r in normal1)
    norm_mean = statistics.fmean(r["ms"] for r in normal1)
    norm2_med = statistics.median(r["ms"] for r in normal2) if normal2 else None
    toks_per_round = statistics.fmean(r["tokens"] for r in normal1)
    tok_s = sum(r["tokens"] for r in normal1) / (sum(r["ms"] for r in normal1) / 1000.0)

    seg_busy_med = statistics.median(r["busy_ms"] for r in seg_rows)
    seg_busy_mean = statistics.fmean(r["busy_ms"] for r in seg_rows)
    seg_starved = sum(r["starved_ms"] for r in seg_rows)
    segs_per_round = statistics.fmean(len(r["segments"]) for r in seg_rows)

    kern_busy_med = statistics.median(r["busy_ms"] for r in kern_rows)
    kern_busy_mean = statistics.fmean(r["busy_ms"] for r in kern_rows)
    ops_list = summarize_ops(kern_rows)
    cats = aggregate_categories(ops_list, classify_decode_label)
    subtables = extract_subtables(ops_list, prefill=False)
    total_ops = round(sum(r["calls_per_round"] for r in ops_list), 1)
    ex_segs = seg_rows[len(seg_rows) // 2]["segments"] if seg_rows else []

    tot_draft = stats.get("accepted", 0) + stats.get("rejected", 0)
    accept_rate = round(stats["accepted"] / tot_draft, 4) if tot_draft > 0 else None

    return {
        "normal_rounds": len(normal1),
        "segments_rounds": len(seg_rows),
        "kernels_rounds": len(kern_rows),
        "tokens_match": tokens_match,
        "prefill_seconds": round(prefill_seconds, 2) if prefill_seconds is not None else None,
        "median_wall_ms": round(norm_med, 3),
        "mean_wall_ms": round(norm_mean, 3),
        "normal_after_median_ms": round(norm2_med, 3) if norm2_med is not None else None,
        "decode_tok_s": round(tok_s, 2),
        "tokens_per_round": round(toks_per_round, 3),
        "draft_accept_rate": accept_rate,
        "median_gpu_busy_ms": round(seg_busy_med, 3),
        "mean_gpu_busy_ms": round(seg_busy_mean, 3),
        "host_idle_ms": round(norm_med - seg_busy_med, 3),
        "host_idle_pct": round(100.0 * (norm_med - seg_busy_med) / max(norm_med, 1e-6), 2),
        "starved_ms_total": round(seg_starved, 3),
        "segments_per_round": round(segs_per_round, 2),
        "kernels_mean_busy_ms": round(kern_busy_mean, 3),
        "event_overhead_ms": round(kern_busy_mean - seg_busy_mean, 3),
        "profiled_ops_per_round": total_ops,
        "example_segments": ex_segs,
        "blockers_segments": [b for r in seg_rows for b in r.get("blockers", [])][:10],
        "categories": cats,
        "subtables": subtables,
        "ops": ops_list,
    }


def profile_decode_suite(
    model, draft, cache, draft_cache, tokenizer, torch, spin_decode: int, occupied_list: list[int]
) -> list[dict]:
    modes = [
        ("target_m1", None, 1),
        ("dspark_n3_m4", 3, 4),
        ("dspark_n5_m6", 5, 6),
    ]
    results = []
    for occ in occupied_list:
        prompt_ids = build_occupied_prompt(tokenizer, occ)
        occ_entry = {"occupied": occ, "input_tokens": int(prompt_ids.shape[-1]), "modes": {}}
        print(f"\n=== Decode suite occupied={occ} (input_tokens={prompt_ids.shape[-1]}) ===", flush=True)
        for mname, n_draft, verify_m in modes:
            if occ == 0:
                # Fresh separate passes so we verify exact greedy token parity across all 4 passes
                ref_toks, norm1_all, stats = run_decode_fresh(
                    model, cache, tokenizer, draft, draft_cache, prompt_ids,
                    num_draft_tokens=n_draft, target_rounds=20, prof=None,
                )
                prof_seg = Profiler(torch, per_op=False, spin_cycles=spin_decode)
                undo = install_hooks(prof_seg, model, draft if n_draft else None, prefill_mode=False)
                try:
                    seg_toks, seg_all, _ = run_decode_fresh(
                        model, cache, tokenizer, draft, draft_cache, prompt_ids,
                        num_draft_tokens=n_draft, target_rounds=14, prof=prof_seg,
                    )
                finally:
                    undo()
                prof_kern = Profiler(torch, per_op=True, spin_cycles=spin_decode)
                undo = install_hooks(prof_kern, model, draft if n_draft else None, prefill_mode=False)
                try:
                    kern_toks, kern_all, _ = run_decode_fresh(
                        model, cache, tokenizer, draft, draft_cache, prompt_ids,
                        num_draft_tokens=n_draft, target_rounds=12, prof=prof_kern,
                    )
                finally:
                    undo()
                norm2_toks, norm2_all, _ = run_decode_fresh(
                    model, cache, tokenizer, draft, draft_cache, prompt_ids,
                    num_draft_tokens=n_draft, target_rounds=16, prof=None,
                )
                # Compare overlapping token prefixes
                mlen_s = min(len(ref_toks), len(seg_toks))
                mlen_k = min(len(ref_toks), len(kern_toks))
                mlen_n2 = min(len(ref_toks), len(norm2_toks))
                match = (
                    ref_toks[:mlen_s] == seg_toks[:mlen_s]
                    and ref_toks[:mlen_k] == kern_toks[:mlen_k]
                    and ref_toks[:mlen_n2] == norm2_toks[:mlen_n2]
                )
                summary = summarize_decode_case(
                    norm1_all[2:], seg_all[2:], kern_all[2:], norm2_all[2:],
                    tokens_match=match, stats=stats,
                )
            else:
                summary = run_decode_single_prefill_multi_pass(
                    model, cache, tokenizer, draft, draft_cache, prompt_ids,
                    num_draft_tokens=n_draft, spin_decode=spin_decode,
                )
            summary["num_draft_tokens"] = n_draft or 0
            summary["verify_M"] = verify_m
            occ_entry["modes"][mname] = summary
            print(
                f"  [{mname:12s}] wall={summary['median_wall_ms']:6.2f}ms ({summary['decode_tok_s']:5.1f} tok/s, "
                f"{summary['tokens_per_round']:.2f} tok/rnd), gpu={summary['median_gpu_busy_ms']:6.2f}ms, "
                f"host_idle={summary['host_idle_ms']:5.2f}ms ({summary['host_idle_pct']:4.1f}%), "
                f"segs={summary['segments_per_round']:.1f}, ops={summary['profiled_ops_per_round']:.0f}, "
                f"starved={summary['starved_ms_total']:.1f}ms",
                flush=True,
            )
            torch.cuda.empty_cache()
        results.append(occ_entry)
    return results


# ---------------------------------------------------------------------------
# Markdown summary generator
# ---------------------------------------------------------------------------

def render_markdown_summary(result: dict) -> str:
    lines = []
    lines.append("# Inkling-2-Mini Profile B GPU & Host Profiling Report (`profile_v1`)")
    lines.append("")
    lines.append(f"- **Device:** `{result['device']}`")
    lines.append(f"- **Model:** `{result['model_dir']}` (`aster5` KV, pure GPU `moe_cpu_split=0`, chunk `1024`)")
    lines.append(f"- **Extension SHA-256:** `{result['extension_sha256']}`")
    lines.append(f"- **Load time:** `{result['load_seconds']:.1f} s` | **Post-load VRAM:** `{result['post_load_vram_gib']:.2f} GiB` alloc / `{result['post_load_reserved_gib']:.2f} GiB` reserved | **Peak VRAM:** `{result['peak_vram_gib']:.2f} GiB`")
    lines.append(f"- **Dispatch floor (trivial kernel):** `{result['dispatch_floor_us']:.2f} us` | **Spin calibration:** `{result['spin']['cycles_per_ms']:.0f} cycles/ms`")
    lines.append("")

    # 1. Prefill overview
    lines.append("## 1. Prefill (`T=1024` chunk)")
    lines.append("")
    lines.append("| Case | Occupied | Method | Wall ms | Tok/s | GPU Busy (`segments`) | Host Sync/Idle | Idle % | `bincount`+`tolist()` Syncs | Hot-Expert DQ Calls | Ops | Starved ms |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for p in result["prefill"]:
        bs = p["segments_summary"].get("bincount_syncs", 0)
        ts = p["segments_summary"].get("expert_count_tolist_syncs", 0)
        lines.append(
            f"| {p['label']} | {p['occupied']} | {p['method']} | {p['normal_wall_ms']:.1f} | {p['prefill_tok_s']:.1f} "
            f"| {p['gpu_busy_ms']:.1f} | {p['host_sync_idle_ms']:.1f} | {p['host_sync_idle_pct']:.1f}% "
            f"| {bs}+{ts} | {p['hot_expert_fallback']['calls']} "
            f"| {p['profiled_ops']} | {p['starved_ms']:.1f} |"
        )
    lines.append("")

    for p in result["prefill"]:
        lines.append(f"### Prefill Ranked Categories: `{p['label']}` (`occupied={p['occupied']}`, `kernels` sum `{p['kernels_sum_ms']:.1f} ms`, event overhead `{p['event_overhead_ms']:.1f} ms`)")
        lines.append("")
        lines.append("| Rank | Category | Calls | GPU ms | Share |")
        lines.append("| ---: | --- | ---: | ---: | ---: |")
        for idx, c in enumerate(p["categories"], 1):
            lines.append(f"| {idx} | {c['category']} | {c['calls']:.0f} | {c['ms']:.2f} | {c['share_pct']:.1f}% |")
        lines.append("")

        # Sub-tables for short and long cases
        ae = p["subtables"]["attn_exl3_by_proj"]
        if ae:
            lines.append("**Attention EXL3 Projections (`reconstruct_had_slice` vs `hgemm`):**")
            lines.append("")
            lines.append("| Projection | Calls | `reconstruct_had` ms | `hgemm` ms | `bc:linear_exl3` ms | Total ms |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for proj, d in ae.items():
                calls = max(d.get("reconstruct_had_calls", 0), d.get("hgemm_calls", 0), d.get("bc_linear_exl3_calls", 0))
                lines.append(
                    f"| `{proj}` | {calls:.0f} | {d.get('reconstruct_had_ms', 0.0):.2f} | {d.get('hgemm_ms', 0.0):.2f} "
                    f"| {d.get('bc_linear_exl3_ms', 0.0):.2f} | {d.get('total_ms', 0.0):.2f} |"
                )
            lines.append("")

        ga = p["subtables"]["global_attn_ops"]
        sa = p["subtables"]["swa_attn_ops"]
        if ga or sa:
            lines.append("**SWA Ring (40 visits) vs Global Paged/Staged (8 visits) Kernel Sub-Breakdown:**")
            lines.append("")
            lines.append("| Group | Op | Calls | GPU ms |")
            lines.append("| --- | --- | ---: | ---: |")
            for row in sa:
                lines.append(f"| SWA | `{row['op']}` | {row['calls']:.0f} | {row['ms']:.2f} |")
            for row in ga:
                lines.append(f"| Global | `{row['op']}` | {row['calls']:.0f} | {row['ms']:.2f} |")
            lines.append("")

    # 2. message_gate_mix microbench
    mg = result.get("message_gate_microbench")
    if mg:
        lines.append(f"## 2. `inkling2_message_gate_mix` Phase 1 / Phase 2 / Norm Micro-Breakdown (`N={mg['N']}`, `H={mg['H']}`, `R={mg['R']}`, `96 calls/chunk`)")
        lines.append("")
        pc = mg["per_call_ms"]
        ch = mg["per_chunk_96x_ms"]
        lines.append("| Stage | Per Call (ms) | 96 Calls / Chunk (ms) |")
        lines.append("| --- | ---: | ---: |")
        lines.append(f"| Full `inkling2_message_gate_mix` (with norm) | {pc['full_with_norm']:.3f} | {ch['full_with_norm']:.2f} |")
        lines.append(f"| Phase 1 est (`prep_cat` + `down_w` GEMM: {pc['phase1_prep_est']:.3f} + {pc['phase1_down_gemm']:.3f}) | {pc['phase1_total_est']:.3f} | {ch['phase1_total_est']:.2f} |")
        lines.append(f"| Phase 2 est (current scalar FMA `MAX_BN=8`) | {pc['phase2_scalar_est']:.3f} | {ch['phase2_scalar_est']:.2f} |")
        lines.append(f"| Trailing `RMSNorm` (`out_f32 -> fp16`) | {pc['trailing_norm']:.3f} | {ch['trailing_norm']:.2f} |")
        lines.append(f"| Phase 2 BLAS roofline (`linear(g, [forget_w; gain_w])`) | {pc['phase2_blas_roofline_stacked_fg']:.3f} | {ch['phase2_blas_roofline_stacked_fg']:.2f} |")
        lines.append("")

    # 3. Decode overview
    lines.append("## 3. Decode Overview (`occupied=0` and `occupied=16384`)")
    lines.append("")
    lines.append("| Occupied | Mode | Verify M | Wall ms/rnd | Tok/s | Tok/rnd | Accept | GPU Busy (`segments`) | Host Idle | Idle % | Segs/rnd | Ops/rnd | Starved ms |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dcase in result["decode"]:
        occ = dcase["occupied"]
        for mname, m in dcase["modes"].items():
            acc = f"{m['draft_accept_rate']:.3f}" if m["draft_accept_rate"] is not None else "-"
            lines.append(
                f"| {occ} | `{mname}` | {m['verify_M']} | {m['median_wall_ms']:.2f} | {m['decode_tok_s']:.2f} "
                f"| {m['tokens_per_round']:.2f} | {acc} | {m['median_gpu_busy_ms']:.2f} | {m['host_idle_ms']:.2f} "
                f"| {m['host_idle_pct']:.1f}% | {m['segments_per_round']:.1f} | {m['profiled_ops_per_round']:.0f} "
                f"| {m['starved_ms_total']:.1f} |"
            )
    lines.append("")

    for dcase in result["decode"]:
        occ = dcase["occupied"]
        lines.append(f"### Decode Ranked Categories (`occupied={occ}`, `input_tokens={dcase['input_tokens']}`)")
        lines.append("")
        for mname, m in dcase["modes"].items():
            lines.append(
                f"#### `{mname}` (wall `{m['median_wall_ms']:.2f} ms`, GPU busy `{m['median_gpu_busy_ms']:.2f} ms`, "
                f"kernels sum `{m['kernels_mean_busy_ms']:.2f} ms`, event overhead `{m['event_overhead_ms']:.2f} ms`, "
                f"ops/rnd `{m['profiled_ops_per_round']:.0f}`)"
            )
            lines.append("")
            lines.append("| Rank | Category | Calls/rnd | GPU ms/rnd | Share |")
            lines.append("| ---: | --- | ---: | ---: | ---: |")
            for idx, c in enumerate(m["categories"], 1):
                lines.append(f"| {idx} | {c['category']} | {c['calls']:.1f} | {c['ms']:.2f} | {c['share_pct']:.1f}% |")
            lines.append("")
            ds = m["subtables"].get("dspark_ops")
            if ds:
                lines.append("**DSpark Sub-Breakdown (top ops):**")
                lines.append("")
                lines.append("| Op | Calls/rnd | GPU ms/rnd |")
                lines.append("| --- | ---: | ---: |")
                for row in ds[:12]:
                    lines.append(f"| `{row['op']}` | {row['calls']:.1f} | {row['ms']:.2f} |")
                lines.append("")

    gs = result.get("global_attn_scaling_1layer")
    if gs:
        lines.append("## 4. Standalone 1-Layer Global `aster5` Attention Scaling (Zero WDDM Spill, up to 120K)")
        lines.append("")
        lines.append("| Occupied | 8x Global Prefill `T=1024` (ms) | 8x Global Decode `M=1` (ms) | 8x Global Decode `M=4` (ms) | 8x Global Decode `M=6` (ms) |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for row in gs:
            lines.append(
                f"| {row['occupied']} | {row['prefill_T1024_8visits_ms']:.2f} | {row['decode_M1_8visits_ms']:.2f} "
                f"| {row['decode_M4_8visits_ms']:.2f} | {row['decode_M6_8visits_ms']:.2f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Worker & Probe entry points
# ---------------------------------------------------------------------------

def run_probe(request: dict) -> int:
    os.environ["EXL3_BC_ATTN"] = "0"
    import torch
    import triton
    import triton.language as tl
    import triton.runtime.jit as triton_jit

    so_path = Path(request["ext_so"])
    actual_sha = sha256_file(so_path)
    expected_sha = request["expected_extension_sha256"]
    assert actual_sha == expected_sha, f"Extension SHA mismatch: {actual_sha} != {expected_sha}"

    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = ext
    spec.loader.exec_module(ext)

    @triton.jit
    def _probe_add_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        v = tl.load(x_ptr + offs, mask=m, other=0.0)
        tl.store(y_ptr + offs, v + 1.0, mask=m)

    # Warmup triton kernel
    x = torch.ones(1024, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    _probe_add_kernel[(16,)](x, y, 1024, BLOCK=64)
    torch.cuda.synchronize()

    spin_cycles, per_ms = spin_cycles_for(torch, 10.0)
    floor_us = dispatch_floor(torch, count=500)

    # Test Profiler + TorchDispatchMode detecting .tolist() AND Triton JITFunction.run!
    prof = Profiler(torch, per_op=True, spin_cycles=spin_cycles)
    orig_triton_run = triton_jit.JITFunction.run
    def wrapped_triton_run(self, *args, **kwargs):
        if not prof.active or prof.depth or kwargs.get("warmup"):
            return orig_triton_run(self, *args, **kwargs)
        prof.depth += 1
        try:
            res = orig_triton_run(self, *args, **kwargs)
        finally:
            prof.depth -= 1
        prof.op_done(prof.label("triton:" + getattr(self, "__name__", "?")))
        return res
    triton_jit.JITFunction.run = wrapped_triton_run

    from torch.utils._python_dispatch import TorchDispatchMode
    class _TestMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = func.overloadpacket.__name__
            if not prof.active or prof.depth or name in NO_KERNEL:
                return func(*args, **kwargs)
            if is_host_wait(torch, name, args, kwargs):
                prof.end_segment("aten:" + name)
                rec = name in ("bincount", "nonzero")
                ev0 = prof.event() if rec else None
                lbl = prof.label("aten:" + name) if rec else None
                prof.depth += 1
                try:
                    return func(*args, **kwargs)
                finally:
                    prof.depth -= 1
                    if rec and ev0 is not None and lbl is not None:
                        prof.sync_ops.append((ev0, prof.event(), lbl))
                    prof.start_segment()
            prof.depth += 1
            try:
                res = func(*args, **kwargs)
            finally:
                prof.depth -= 1
            prof.op_done(prof.label("aten:" + name))
            return res

    counts = torch.randint(0, 128, (8192,), device="cuda", dtype=torch.int64)
    # Time bincount plain (no sleep, no dispatch mode) across 5 runs
    bc_times = []
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        bc = torch.bincount(counts, minlength=129)
        torch.cuda.synchronize()
        bc_times.append(round((time.perf_counter() - t0) * 1000.0, 3))
    # Time bincount AFTER a 10ms sleep (no dispatch mode)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    torch.cuda._sleep(spin_cycles)
    bc = torch.bincount(counts, minlength=129)
    torch.cuda.synchronize()
    bc_after_sleep_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Time bincount INSIDE _TestMode WITHOUT sleep vs WITH sleep
    with _TestMode():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        bc = torch.bincount(counts, minlength=129)
        torch.cuda.synchronize()
        bc_in_mode_nosleep_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    try:
        with _TestMode():
            prof.context.append("BlockSparseMLP(mlp)")
            prof.begin_round()
            _probe_add_kernel[(16,)](x, y, 1024, BLOCK=64)
            bc = torch.bincount(counts, minlength=129)
            _ = bc.tolist()
            _probe_add_kernel[(16,)](y, x, 1024, BLOCK=64)
            detail = prof.end_round()
            prof.context.pop()
    finally:
        triton_jit.JITFunction.run = orig_triton_run

    print(json.dumps({
        "probe_ok": True,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "ext_sha256_verified": actual_sha,
        "spin_cycles_per_ms": round(per_ms, 1),
        "dispatch_floor_us": round(floor_us, 2),
        "bc_plain_ms": bc_times,
        "bc_after_10ms_sleep_ms": bc_after_sleep_ms,
        "bc_in_mode_nosleep_ms": bc_in_mode_nosleep_ms,
        "segments_detected": len(detail["segments"]),
        "segments": detail["segments"],
        "ops": detail["ops"],
        "starved_ms": round(detail["starved_ms"], 3),
    }, indent=2), flush=True)
    return 0


def run_profile(request: dict) -> int:
    import faulthandler
    faulthandler.enable()
    os.environ["EXL3_BC_ATTN"] = "0"
    if request.get("baseline_v1", True):
        # Isolate exact v1 baseline behavior even if Phase 1 Python edits exist in vendor/rocm-exl3
        os.environ["EXL3_INKLING2_FUSED_REL"] = "0"
        os.environ["EXL3_DSPARK_COMPACT"] = "0"
        os.environ["EXL3_ROCM_GROUPED_MOE_PREFILL"] = "0"
        os.environ["EXL3_ROCM_GROUPED_MOE_DECODE"] = "0"
        os.environ["EXL3_INKLING2_MSG_GATE_FAST"] = "0"
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]
    import torch

    so_path = Path(request["ext_so"])
    source_dir = Path(request["source_dir"])
    model_dir = Path(request["model_dir"])
    out_dir = Path(request["run"])

    actual_sha = sha256_file(so_path)
    expected_sha = request["expected_extension_sha256"]
    if actual_sha != expected_sha:
        raise RuntimeError(f"Extension SHA-256 mismatch: {actual_sha} != {expected_sha}")

    # Reuse benchmark_inkling2 loader for identical production configuration
    from scripts import benchmark_inkling2 as bench
    bench.load_ext(so_path, source_dir)
    sys.path.insert(0, str(source_dir))
    from quantlab.methods.exl3.optimizations import configure_native
    native_options = configure_native(so_path, native_smallm=True, prefill_gemm="auto", narrow_gemm=None)
    print(f"Native options: {native_options}", flush=True)

    spin_prefill, per_ms = spin_cycles_for(torch, request["spin_prefill_ms"])
    spin_decode = int(per_ms * request["spin_decode_ms"])
    floor_us = dispatch_floor(torch)
    print(
        f"Device: {torch.cuda.get_device_name(0)} | spin={per_ms:.0f} cyc/ms | dispatch_floor={floor_us:.2f} us",
        flush=True,
    )

    print(f"Loading Profile B ({model_dir}) with ctx={request['ctx_size']}, aster5 KV, DSpark, pure GPU...", flush=True)
    cfg, model, cache, draft, draft_cache, tokenizer, load_s = bench.load_models(
        model_dir,
        ctx_size=request["ctx_size"],
        cache_type="aster5",
        use_dspark=True,
        max_draft_tokens=5,
        moe_cpu_split=0,
        native_options=native_options,
    )
    if draft is not None:
        draft.attach_to(model)
    torch.cuda.synchronize()
    post_load_alloc = torch.cuda.memory_allocated() / 1024**3
    post_load_res = torch.cuda.memory_reserved() / 1024**3
    print(
        f"Loaded in {load_s:.1f}s | VRAM alloc={post_load_alloc:.2f} GiB, reserved={post_load_res:.2f} GiB",
        flush=True,
    )

    result = {
        "device": torch.cuda.get_device_name(0),
        "model_dir": str(model_dir),
        "ext_so": str(so_path),
        "extension_sha256": actual_sha,
        "native_options": native_options,
        "ctx_size": request["ctx_size"],
        "cache_type": "aster5",
        "chunk_size": request["chunk_size"],
        "load_seconds": round(load_s, 2),
        "post_load_vram_gib": round(post_load_alloc, 3),
        "post_load_reserved_gib": round(post_load_res, 3),
        "spin": {
            "prefill_ms": request["spin_prefill_ms"],
            "decode_ms": request["spin_decode_ms"],
            "cycles_per_ms": round(per_ms, 2),
        },
        "dispatch_floor_us": round(floor_us, 3),
        "prefill": [],
        "message_gate_microbench": {},
        "decode": [],
    }

    prev_result = None
    if request.get("resume_prefill") and (out_dir / "result.json").is_file():
        try:
            cand = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
            if cand.get("prefill") and cand.get("message_gate_microbench"):
                prev_result = cand
                print(
                    f"Resuming with {len(prev_result['prefill'])} saved prefill cases + message_gate_microbench from result.json",
                    flush=True,
                )
        except Exception as exc:
            print(f"Could not resume from result.json ({exc}); running full suite.", flush=True)

    with torch.inference_mode():
        # Warmup decode paths (compile Triton decode kernels before timing)
        print("\n=== Warmup (short decode Target + DSpark n=3/n=5) ===", flush=True)
        wp = build_occupied_prompt(tokenizer, 0)
        for nd in (None, 3, 5):
            print(f"  warmup draft={nd}...", flush=True)
            run_decode_fresh(model, cache, tokenizer, draft, draft_cache, wp, num_draft_tokens=nd, target_rounds=4)
        torch.cuda.empty_cache()

        if prev_result is not None:
            result["prefill"] = prev_result["prefill"]
            result["message_gate_microbench"] = prev_result["message_gate_microbench"]
        else:
            # 1. Prefill profiling
            print("\n=== 1. Prefill Profiling (T=1024) ===", flush=True)
            result["prefill"] = profile_prefill_suite(
                model, draft, cache, draft_cache, tokenizer, torch,
                spin_prefill=spin_prefill,
                chunk_size=request["chunk_size"],
                real_occupied=request["prefill_real_occupied"],
                synth_occupied=request["prefill_synth_occupied"],
            )
            launcher.write_json(out_dir / "result.json", result | {"partial": True})

            # 2. Message gate Phase 1 / 2 / norm micro-breakdown
            print("\n=== 2. Message Gate Micro-Breakdown (N=1024) ===", flush=True)
            result["message_gate_microbench"] = microbench_message_gate(model, torch, N=request["chunk_size"])
            print("  msg_gate 96x/chunk:", json.dumps(result["message_gate_microbench"].get("per_chunk_96x_ms")), flush=True)
            launcher.write_json(out_dir / "result.json", result | {"partial": True})

        # 3. Decode profiling (save incrementally after each occupied length)
        print("\n=== 3. Decode Profiling ===", flush=True)
        result["decode"] = []
        for occ in request["decode_occupied"]:
            part = profile_decode_suite(
                model, draft, cache, draft_cache, tokenizer, torch,
                spin_decode=spin_decode,
                occupied_list=[occ],
            )
            result["decode"].extend(part)
            launcher.write_json(out_dir / "result.json", result | {"partial": True})

    result["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    result["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 1024**3, 3)

    bench.unload_models(model, draft, cache, draft_cache)

    # 4. Standalone 1-layer global aster5 scaling up to 120K (150 MiB VRAM -> guaranteed zero WDDM spill)
    print("\n=== 4. Standalone 1-Layer Global aster5 Attention Scaling (0..118K) ===", flush=True)
    with torch.inference_mode():
        result["global_attn_scaling_1layer"] = microbench_global_attn_scaling(
            torch, chunk_size=request["chunk_size"], max_ctx=122880
        )

    launcher.write_json(out_dir / "result.json", result)
    summary_md = render_markdown_summary(result)
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    print(f"\nSaved full JSON to {out_dir / 'result.json'} and summary to {out_dir / 'summary.md'}", flush=True)
    return 0


def find_ext_so(extension_dir: str) -> str:
    p = Path(extension_dir)
    matches = sorted(p.glob("exllamav3_ext*.so"))
    if not matches:
        raise FileNotFoundError(f"No exllamav3_ext*.so found in {extension_dir}")
    return str(matches[0])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / ".runtime/installation.toml")
    p.add_argument("--output", type=Path, required=True, help="Output directory for profile JSON & markdown")
    p.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--ctx-size", type=int, default=36864)
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--prefill-real-occupied", type=int, default=16384)
    p.add_argument("--prefill-synth-occupied", type=int, default=32768)
    p.add_argument("--decode-occupied", type=int, nargs="+", default=[0, 16384])
    p.add_argument("--spin-prefill-ms", type=float, default=20.0)
    p.add_argument("--spin-decode-ms", type=float, default=75.0)
    p.add_argument("--baseline-v1", action=argparse.BooleanOptionalAction, default=True,
                   help="Force v1 baseline kill-switches (EXL3_INKLING2_FUSED_REL=0, EXL3_DSPARK_COMPACT=0, etc.)")
    p.add_argument("--resume-prefill", action="store_true",
                   help="Reuse existing prefill & message_gate_microbench from <output>/result.json and run decode + scaling")
    p.add_argument("--wait", type=float, default=0.0, help="Seconds to wait for GPU lease")
    p.add_argument("--probe", action="store_true", help="Fast 5s environment & hook sanity probe only")
    args = p.parse_args(argv)

    if sys.platform != "linux":
        p.error("Run this profiler inside Linux / WSL (EXL3-Runtime)")

    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    if not all(config.get("execution", {}).get(k) is True for k in ("allow_backend_probes", "allow_local_inference")):
        p.error("Requires allow_backend_probes and allow_local_inference in installation.toml")

    runtime = dict(config["runtime"])
    for key in ("python", "sdk", "torch_lib", "hsa_preload", "server_deps", "extension_dir", "source_dir"):
        if runtime.get(key):
            runtime[key] = launcher.linux_path(runtime[key])

    ext_so = find_ext_so(runtime["extension_dir"])
    run_dir = args.output.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "process.log").exists():
        (run_dir / "process.log").unlink()

    request_file = run_dir / "request.json"
    timeout = min(int(config.get("limits", {}).get("max_capture_seconds", 900)), 1800)
    worker_flag = "--probe-worker" if args.probe else "--worker"
    request = {
        "run": str(run_dir),
        "root": str(ROOT),
        "runtime": runtime,
        "timeout": timeout,
        "model_dir": str(args.model.resolve()),
        "source_dir": runtime["source_dir"],
        "ext_so": ext_so,
        "expected_extension_sha256": runtime["extension_sha256"],
        "ctx_size": args.ctx_size,
        "chunk_size": args.chunk_size,
        "prefill_real_occupied": args.prefill_real_occupied,
        "prefill_synth_occupied": args.prefill_synth_occupied,
        "decode_occupied": args.decode_occupied,
        "spin_prefill_ms": args.spin_prefill_ms,
        "spin_decode_ms": args.spin_decode_ms,
        "baseline_v1": args.baseline_v1,
        "resume_prefill": args.resume_prefill,
        "argv": [runtime["python"], str(Path(__file__).resolve()), worker_flag, str(request_file)],
    }
    launcher.write_json(request_file, request)

    lock = Path(launcher.linux_path(runtime.get("lease_file", "artifacts/locks/local-gpu.lock")))
    deadline = time.monotonic() + args.wait
    while True:
        try:
            with launcher.lease(lock, run_dir):
                return launcher.worker(request_file)
        except FileExistsError:
            if time.monotonic() >= deadline:
                p.error(f"GPU lease is held: {lock}")
            time.sleep(2)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe-worker":
        sys.exit(run_probe(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))))
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(run_profile(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))))
    sys.exit(main())
