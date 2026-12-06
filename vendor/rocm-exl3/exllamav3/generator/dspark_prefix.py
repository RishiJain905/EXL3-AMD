"""DSpark / DFlash draft-state snapshot helpers for Inkling-2 prefix KV caching.

Inkling-2-Mini's DSpark drafter (Inkling2MTPModel) holds:
  - 1 global paged KV layer in `draft_cache` (managed by PageTable alongside target's 8 global layers),
  - 2 local SWA circular ring layers (`draft_model.layers[i].k_ring` / `v_ring`), and
  - 1 Markov/RNN latent vector (`draft_model._f_rnn`).

Without stashing/restoring/clearing the local rings and `_f_rnn` alongside the target
`Inkling2State` checkpoint in `RecurrentCache`, prefix cache hits (especially after an
interleaved request or an exact-page hit) leave DSpark reading stale ring tokens or an
uninitialized `_f_rnn`.
"""
from __future__ import annotations

import torch


def _tensor_nbytes(t) -> int:
    if t is None:
        return 0
    return int(t.numel()) * int(t.element_size())


def stash_dspark_state(draft_model, position: int, batch_idx: int = 0) -> dict | None:
    """Copy DSpark's active local SWA ring windows and `_f_rnn` to CPU for prefix reuse."""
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
            slots = (torch.arange(start_pos, int(position), device=k_ring.device, dtype=torch.long) % ring_size)
            k_cpu = k_ring[batch_idx].index_select(0, slots).detach().cpu().contiguous()
            v_cpu = v_ring[batch_idx].index_select(0, slots).detach().cpu().contiguous()
            total_bytes += _tensor_nbytes(k_cpu) + _tensor_nbytes(v_cpu)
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
        f_rnn_cpu = f_rnn[batch_idx:batch_idx + 1].detach().cpu().contiguous().clone()
        total_bytes += _tensor_nbytes(f_rnn_cpu)

    if not rings and f_rnn_cpu is None and not hasattr(draft_model, "_f_rnn"):
        return None

    return {
        "position": int(position),
        "rings": rings,
        "f_rnn": f_rnn_cpu,
        "bytes": int(total_bytes),
    }


def clear_dspark_state(draft_model, batch_idx: int = 0) -> None:
    """Reset DSpark's local SWA ring buffers and `_f_rnn` for a fresh/uncached request."""
    if draft_model is None:
        return
    layers = getattr(draft_model, "layers", None) or ()
    for layer in layers:
        k_ring = getattr(layer, "k_ring", None)
        v_ring = getattr(layer, "v_ring", None)
        if k_ring is not None and batch_idx < int(k_ring.shape[0]):
            k_ring[batch_idx].zero_()
        if v_ring is not None and batch_idx < int(v_ring.shape[0]):
            v_ring[batch_idx].zero_()

    if hasattr(draft_model, "_f_rnn"):
        f_rnn = getattr(draft_model, "_f_rnn", None)
        if f_rnn is None or int(f_rnn.shape[0]) <= 1:
            draft_model._f_rnn = None
        elif batch_idx < int(f_rnn.shape[0]):
            f_rnn[batch_idx].zero_()


def restore_dspark_state(draft_model, snapshot: dict | None, position: int, batch_idx: int = 0) -> bool:
    """Restore DSpark's local SWA ring buffers and `_f_rnn` from a stashed checkpoint."""
    clear_dspark_state(draft_model, batch_idx=batch_idx)
    if draft_model is None or not isinstance(snapshot, dict):
        return False
    if int(snapshot.get("position", -1)) != int(position):
        return False

    layers = getattr(draft_model, "layers", None) or ()
    rings = snapshot.get("rings") or {}
    target_device = getattr(draft_model, "device", None)

    for idx, entry in rings.items():
        if idx >= len(layers):
            continue
        layer = layers[idx]
        k_cpu = entry.get("k")
        v_cpu = entry.get("v")
        if k_cpu is None or v_cpu is None:
            continue
        k_ring = getattr(layer, "k_ring", None)
        v_ring = getattr(layer, "v_ring", None)
        if k_ring is None or v_ring is None:
            ring_size = int(entry.get("ring_size", k_cpu.shape[0]))
            dev = getattr(layer, "device", None) or target_device or k_cpu.device
            k_ring = torch.zeros((batch_idx + 1, ring_size, *k_cpu.shape[1:]), dtype=k_cpu.dtype, device=dev)
            v_ring = torch.zeros((batch_idx + 1, ring_size, *v_cpu.shape[1:]), dtype=v_cpu.dtype, device=dev)
            layer.k_ring = k_ring
            layer.v_ring = v_ring
        if batch_idx >= int(k_ring.shape[0]):
            continue
        ring_size = int(k_ring.shape[1])
        start_pos = int(entry["start_pos"])
        win = int(k_cpu.shape[0])
        slots = (torch.arange(start_pos, start_pos + win, device=k_ring.device, dtype=torch.long) % ring_size)
        k_ring[batch_idx].index_copy_(0, slots, k_cpu.to(device=k_ring.device, dtype=k_ring.dtype))
        v_ring[batch_idx].index_copy_(0, slots, v_cpu.to(device=v_ring.device, dtype=v_ring.dtype))
        if target_device is None:
            target_device = k_ring.device

    f_rnn_cpu = snapshot.get("f_rnn")
    if f_rnn_cpu is not None and hasattr(draft_model, "_f_rnn"):
        dev = target_device or f_rnn_cpu.device
        cur = getattr(draft_model, "_f_rnn", None)
        if cur is None:
            draft_model._f_rnn = f_rnn_cpu.to(device=dev).clone()
        elif batch_idx < int(cur.shape[0]):
            cur[batch_idx:batch_idx + 1].copy_(f_rnn_cpu.to(device=cur.device, dtype=cur.dtype))

    return True


def attach_dspark_stash(recurrent_cache, phash, draft_model, position: int, batch_idx: int = 0) -> bool:
    """Attach a DSpark snapshot to an existing RecurrentCache entry and keep byte limits accurate."""
    if recurrent_cache is None or draft_model is None:
        return False
    stashed = recurrent_cache.get(phash)
    if not isinstance(stashed, dict) or "dspark_state" in stashed:
        return False
    snap = stash_dspark_state(draft_model, position, batch_idx=batch_idx)
    if snap is None:
        return False
    stashed["dspark_state"] = snap
    stashed["checkpoint_size"] = int(stashed.get("checkpoint_size", 0)) + int(snap["bytes"])

    # Enforce RecurrentCache.max_size if the small DSpark ring delta crossed the limit.
    max_size = getattr(recurrent_cache, "max_size", None)
    update_fn = getattr(recurrent_cache, "update_total_size", None)
    if callable(update_fn):
        total = update_fn()
        if max_size is not None:
            while total > max_size and len(recurrent_cache) > 1:
                evict_key = next((k for k in recurrent_cache if k != phash), None)
                if evict_key is None:
                    break
                recurrent_cache.pop(evict_key)
                metrics = getattr(recurrent_cache, "metrics", None)
                if isinstance(metrics, dict) and "stash_evictions" in metrics:
                    metrics["stash_evictions"] += 1
                total = update_fn()
    return True
