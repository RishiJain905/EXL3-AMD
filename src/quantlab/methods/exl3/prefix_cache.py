"""Prefix-reuse prefill accounting; Torch-free by design.

Separates actually computed prefill tokens from prompt tokens revived from a
persistent vendored Generator (hash-matched KV pages plus matching recurrent
checkpoints). The compute rate must never divide reused tokens by compute
time, so all rate math lives here in one place.
"""
from __future__ import annotations

# Mirror of exllamav3.constants.PAGE_SIZE. The vendored package needs Torch
# and the native extension, so this helper pins the value instead of
# importing it; a mismatch would only skew the cached/computed split.
PAGE_SIZE = 256


def cached_credit(job) -> int:
    """Prompt tokens already covered by cache state for this job.

    Vendored Job.allocate_pages credits full revived pages in cached_pages
    and partial-page copies in cached_tokens; prefill adds in-call skips to
    the same counters. Missing attributes (CPU fixtures) mean no reuse.
    """
    pages = getattr(job, "cached_pages", 0) or 0
    tokens = getattr(job, "cached_tokens", 0) or 0
    return int(pages) * PAGE_SIZE + int(tokens)


def split_prefill_advance(advanced: int, credit_before: int, credit_after: int):
    """Split one prefill call's kv advance into (computed, cached) tokens.

    kv_position advances over both recomputed chunks and skipped cached
    pages; only the counter delta identifies the skipped part. Clamped so a
    racing counter can never report negative compute.
    """
    cached_step = max(0, int(credit_after) - int(credit_before))
    cached_step = min(cached_step, max(0, int(advanced)))
    return max(0, int(advanced)) - cached_step, cached_step


def compute_rate(computed_tokens: int, compute_seconds: float):
    """Prefill compute rate, else None when nothing was computed."""
    if compute_seconds and computed_tokens > 0:
        return computed_tokens / compute_seconds
    return None


def prefill_telemetry(*, computed_tokens: int, cached_tokens: int,
                      compute_seconds: float, wall_seconds):
    """New usage-timing fields for one request's prefill phase."""
    return {
        "prefill_computed_tokens": int(computed_tokens),
        "prefill_cached_tokens": int(cached_tokens),
        "prefill_wall_seconds": wall_seconds,
        "prefill_tokens_per_second": compute_rate(computed_tokens, compute_seconds),
    }


def _array_nbytes(arr) -> int:
    if arr is None:
        return 0
    if hasattr(arr, "numel") and hasattr(arr, "element_size"):
        return int(arr.numel()) * int(arr.element_size())
    if hasattr(arr, "nbytes"):
        return int(arr.nbytes)
    return 0


def _copy_to_host(arr):
    if arr is None:
        return None
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "clone"):
        return arr.clone()
    if hasattr(arr, "copy"):
        return arr.copy()
    return arr


def stash_dspark_state(draft_model, position: int, batch_idx: int = 0) -> dict | None:
    """Torch-free duck-typed snapshot of DSpark local SWA rings + `_f_rnn` at `position`.

    Works identically on PyTorch GPU/CPU tensors and NumPy test stubs.
    """
    if draft_model is None or position < 0:
        return None
    layers = getattr(draft_model, "layers", None) or ()
    rings: dict[int, dict] = {}
    total_bytes = 0

    for idx, layer in enumerate(layers):
        k_ring = getattr(layer, "k_ring", None)
        v_ring = getattr(layer, "v_ring", None)
        if k_ring is None or v_ring is None:
            continue
        if batch_idx >= int(k_ring.shape[0]):
            continue
        ring_size = int(k_ring.shape[1])
        sw = int(getattr(layer, "sliding_window", ring_size) or ring_size)
        win = min(int(position), sw, ring_size)
        start_pos = int(position) - win
        if win > 0:
            slots = [(start_pos + o) % ring_size for o in range(win)]
            k_cpu = _copy_to_host(k_ring[batch_idx][slots])
            v_cpu = _copy_to_host(v_ring[batch_idx][slots])
            total_bytes += _array_nbytes(k_cpu) + _array_nbytes(v_cpu)
        else:
            k_cpu = None
            v_cpu = None
        rings[idx] = {
            "start_pos": start_pos,
            "ring_size": ring_size,
            "k": k_cpu,
            "v": v_cpu,
        }

    f_rnn = getattr(draft_model, "_f_rnn", None)
    f_rnn_cpu = None
    if f_rnn is not None and batch_idx < int(f_rnn.shape[0]):
        f_rnn_cpu = _copy_to_host(f_rnn[batch_idx:batch_idx + 1])
        total_bytes += _array_nbytes(f_rnn_cpu)

    if not rings and f_rnn_cpu is None and not hasattr(draft_model, "_f_rnn"):
        return None
    return {
        "position": int(position),
        "rings": rings,
        "f_rnn": f_rnn_cpu,
        "bytes": int(total_bytes),
    }


def clear_dspark_state(draft_model, batch_idx: int = 0) -> None:
    """Torch-free duck-typed reset of DSpark local SWA rings and `_f_rnn`."""
    if draft_model is None:
        return
    layers = getattr(draft_model, "layers", None) or ()
    for layer in layers:
        for attr in ("k_ring", "v_ring"):
            buf = getattr(layer, attr, None)
            if buf is None or batch_idx >= int(buf.shape[0]):
                continue
            if hasattr(buf, "zero_"):
                buf[batch_idx].zero_()
            else:
                buf[batch_idx] = 0
    if hasattr(draft_model, "_f_rnn"):
        f_rnn = getattr(draft_model, "_f_rnn", None)
        if f_rnn is None or int(f_rnn.shape[0]) <= 1:
            draft_model._f_rnn = None
        elif batch_idx < int(f_rnn.shape[0]):
            if hasattr(f_rnn, "zero_"):
                f_rnn[batch_idx].zero_()
            else:
                f_rnn[batch_idx] = 0


def restore_dspark_state(draft_model, snapshot: dict | None, position: int, batch_idx: int = 0) -> bool:
    """Torch-free duck-typed restore of DSpark local SWA rings and `_f_rnn`."""
    clear_dspark_state(draft_model, batch_idx=batch_idx)
    if draft_model is None or not isinstance(snapshot, dict):
        return False
    if int(snapshot.get("position", -1)) != int(position):
        return False
    layers = getattr(draft_model, "layers", None) or ()
    rings = snapshot.get("rings") or {}
    for idx, entry in rings.items():
        if idx >= len(layers):
            continue
        layer = layers[idx]
        k_cpu, v_cpu = entry.get("k"), entry.get("v")
        k_ring = getattr(layer, "k_ring", None)
        v_ring = getattr(layer, "v_ring", None)
        if k_cpu is None or v_cpu is None or k_ring is None or v_ring is None:
            continue
        if batch_idx >= int(k_ring.shape[0]):
            continue
        ring_size = int(k_ring.shape[1])
        start_pos = int(entry["start_pos"])
        win = int(k_cpu.shape[0])
        slots = [(start_pos + o) % ring_size for o in range(win)]
        k_src = k_cpu.to(device=k_ring.device, dtype=k_ring.dtype) if hasattr(k_cpu, "to") and hasattr(k_ring, "device") else k_cpu
        v_src = v_cpu.to(device=v_ring.device, dtype=v_ring.dtype) if hasattr(v_cpu, "to") and hasattr(v_ring, "device") else v_cpu
        k_ring[batch_idx][slots] = k_src
        v_ring[batch_idx][slots] = v_src

    f_rnn_cpu = snapshot.get("f_rnn")
    if f_rnn_cpu is not None and hasattr(draft_model, "_f_rnn"):
        cur = getattr(draft_model, "_f_rnn", None)
        if cur is None:
            dev = getattr(draft_model, "device", None)
            val = f_rnn_cpu.to(device=dev) if (dev is not None and hasattr(f_rnn_cpu, "to")) else _copy_to_host(f_rnn_cpu)
            draft_model._f_rnn = val
        elif batch_idx < int(cur.shape[0]):
            src = f_rnn_cpu.to(device=cur.device, dtype=cur.dtype) if hasattr(f_rnn_cpu, "to") and hasattr(cur, "device") else f_rnn_cpu
            cur[batch_idx:batch_idx + 1] = src
    return True
