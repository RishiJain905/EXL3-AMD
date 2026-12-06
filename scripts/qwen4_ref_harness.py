"""Layer-streamed Qwen4-35B-A3B reference built from transformers' own modules.

The full model does not fit in this machine's memory (about 72 GB of core
weights against a 24 GiB WSL limit), so this harness constructs one
`Qwen4MoeTextDecoderLayer` at a time on the meta device, loads only that
layer's tensors, runs every prompt through it, and frees it. Everything
outside the layer loop copies `Qwen4MoeTextModel.forward` (rotary, masks,
the 4-stream repeat, the final mixer).

Layer 1's 160M-row n-gram `nn.Embedding` is never allocated; `RowGather`
replaces it and reads only the rows the prompts hash to.

Requires transformers with `models/qwen4_moe` (main as of 2026-12). In
EXL3-Runtime that lives in a side directory; see docs/QWEN4-PORT-SCOPE.md.
Import this module before anything imports transformers: it hides the
`fla` package so the GDN layers take transformers' pure torch path.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

# transformers picks FLA's Triton GDN kernels when `fla` imports. The
# reference must use the plain torch implementation instead.
if "transformers" in sys.modules:
    raise RuntimeError("import qwen4_ref_harness before transformers")
sys.modules["fla"] = None  # type: ignore[assignment]

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

CKPT_PREFIX = "model.language_model."
NGRAM_KEY = "ple.ple_embedding.ngram_embedding"


def make_text_config(config_json: dict) -> Qwen4MoeTextConfig:
    """Text config from a checkpoint config.json, with literal implementations."""
    text = config_json.get("text_config", config_json)
    config = Qwen4MoeTextConfig(**text)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


# --------------------------------------------------------------------------
# n-gram row stores


class TensorRowStore:
    """Rows from an in-memory table (used by the harness equivalence check)."""

    def __init__(self, table: torch.Tensor):
        self.table = table.detach().cpu()
        self.rows, self.dim = self.table.shape

    def gather(self, row_ids: np.ndarray) -> torch.Tensor:
        return self.table[torch.from_numpy(row_ids.astype(np.int64))]


class ShardRowStore:
    """Rows of the BF16 n-gram table, read in place from the checkpoint shards.

    The table is split into `split_ngram_parts` tensors named
    `...ngram_embedding.shard_{i}.weight`, concatenated on rows in numeric
    order. Rows are read with pread, sorted by file offset, so a pass over a
    prompt set costs one seek per distinct row.
    """

    def __init__(self, ckpt_dir: Path, weight_map: dict[str, str], layer_idx: int):
        prefix = f"{CKPT_PREFIX}layers.{layer_idx}.{NGRAM_KEY}.shard_"
        names = [k for k in weight_map if k.startswith(prefix)]
        if not names:
            raise KeyError(f"no n-gram shards under {prefix}")
        shard_ids = sorted(int(k[len(prefix):].split(".")[0]) for k in names)
        if shard_ids != list(range(len(shard_ids))):
            raise ValueError("n-gram shard ids are not contiguous from 0")
        headers: dict[str, tuple[int, dict]] = {}
        self.parts: list[tuple[str, int, int]] = []  # (file, absolute data offset, rows)
        dim = None
        for sid in shard_ids:
            key = f"{prefix}{sid}.weight"
            fname = weight_map[key]
            if fname not in headers:
                headers[fname] = _read_safetensors_header(ckpt_dir / fname)
            data_start, header = headers[fname]
            info = header[key]
            if info["dtype"] != "BF16":
                raise ValueError(f"{key}: expected BF16, got {info['dtype']}")
            rows, d = info["shape"]
            if dim is None:
                dim = d
            elif d != dim:
                raise ValueError("n-gram shards disagree on row width")
            begin, end = info["data_offsets"]
            if end - begin != rows * d * 2:
                raise ValueError(f"{key}: data size does not match shape")
            self.parts.append((str(ckpt_dir / fname), data_start + begin, rows))
        self.dim = int(dim)
        self.row_bytes = self.dim * 2
        self.starts = np.cumsum([0] + [p[2] for p in self.parts])
        self.rows = int(self.starts[-1])
        self._fds: dict[str, int] = {}

    def _fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
        return fd

    def gather(self, row_ids: np.ndarray) -> torch.Tensor:
        row_ids = np.asarray(row_ids, dtype=np.int64)
        if row_ids.size and (row_ids.min() < 0 or row_ids.max() >= self.rows):
            raise IndexError("n-gram row id out of range")
        out = np.empty((row_ids.size, self.dim), dtype=np.uint16)
        part = np.searchsorted(self.starts, row_ids, side="right") - 1
        order = np.lexsort((row_ids, part))
        for i in order:
            p = int(part[i])
            path, base, _ = self.parts[p]
            local = int(row_ids[i] - self.starts[p])
            buf = os.pread(self._fd(path), self.row_bytes, base + local * self.row_bytes)
            if len(buf) != self.row_bytes:
                raise IOError(f"short read from {path}")
            out[i] = np.frombuffer(buf, dtype=np.uint16)
        return torch.from_numpy(out).view(torch.bfloat16)

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def _read_safetensors_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


class RowGather(nn.Module):
    """Stands in for the n-gram `nn.Embedding`: gathers only the requested rows.

    transformers reads `.weight.device` to place the lookup, so `weight` is a
    plain (unregistered) empty tensor on the compute device. Every lookup's
    row ids are recorded for the reference cache.
    """

    def __init__(self, store, device: torch.device, dtype: torch.dtype):
        super().__init__()
        self.store = store
        self.weight = torch.empty(0, device=device, dtype=dtype)
        self.out_dtype = dtype
        self.calls: list[torch.Tensor] = []

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu()
        uniq, inverse = torch.unique(flat, return_inverse=True)
        rows = self.store.gather(uniq.numpy())
        self.calls.append(ids.detach().cpu().clone())
        out = rows[inverse].reshape(*ids.shape, rows.shape[-1])
        return out.to(device=ids.device, dtype=self.out_dtype)


# --------------------------------------------------------------------------
# weight loaders


class CheckpointLoader:
    """Per-layer tensors from the sharded HF checkpoint (BF16 safetensors)."""

    def __init__(self, ckpt_dir: Path):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.dir = Path(ckpt_dir)
        index = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.weight_map: dict[str, str] = index["weight_map"]

    def _read(self, names: Iterable[str]) -> dict[str, torch.Tensor]:
        by_file: dict[str, list[str]] = defaultdict(list)
        for n in names:
            by_file[self.weight_map[n]].append(n)
        out = {}
        for fname, keys in sorted(by_file.items()):
            with self._safe_open(str(self.dir / fname), framework="pt", device="cpu") as f:
                for k in keys:
                    out[k] = f.get_tensor(k)
        return out

    def top(self, name: str) -> torch.Tensor:
        return self._read([name])[name]

    def layer_state(self, layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"{CKPT_PREFIX}layers.{layer_idx}."
        names = [k for k in self.weight_map if k.startswith(prefix) and NGRAM_KEY not in k]
        tensors = self._read(names)
        return {k[len(prefix):]: v for k, v in tensors.items()}

    def ngram_store(self, layer_idx: int):
        return ShardRowStore(self.dir, self.weight_map, layer_idx)


class StateDictLoader:
    """The same interface over an in-memory `Qwen4MoeTextModel` state dict."""

    def __init__(self, state: dict[str, torch.Tensor], prefix: str = ""):
        self.state = state
        self.prefix = prefix

    def top(self, name: str) -> torch.Tensor:
        return self.state[name]

    def layer_state(self, layer_idx: int) -> dict[str, torch.Tensor]:
        prefix = f"{self.prefix}layers.{layer_idx}."
        return {k[len(prefix):]: v for k, v in self.state.items() if k.startswith(prefix) and NGRAM_KEY not in k}

    def ngram_store(self, layer_idx: int):
        return TensorRowStore(self.state[f"{self.prefix}layers.{layer_idx}.{NGRAM_KEY}.weight"])


# --------------------------------------------------------------------------
# streamed forward


def _materialize(module: nn.Module, state: dict[str, torch.Tensor], device, dtype) -> None:
    """Load `state` into a meta-constructed module; every tensor must be accounted for."""
    expected = set(module.state_dict().keys())
    got = set(state.keys())
    missing, unexpected = sorted(expected - got), sorted(got - expected)
    if missing or unexpected:
        raise KeyError(f"layer state mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    cast = {
        k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
        for k, v in state.items()
    }
    module.load_state_dict(cast, strict=True, assign=True)
    for name, t in list(module.named_parameters()) + list(module.named_buffers()):
        if t.device.type == "meta":
            raise RuntimeError(f"{name} is still on the meta device after loading")


def _prepare_prompt(config, rotary, embed_w: torch.Tensor, ids: torch.Tensor, device, dtype) -> dict:
    """Copy of the `Qwen4MoeTextModel.forward` preamble for one unpadded prompt."""
    ids = ids.to(device)
    inputs_embeds = F.embedding(ids, embed_w).to(dtype)
    seq_len = ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).view(1, 1, -1).expand(4, ids.shape[0], -1)[1:]
    mask_kwargs = {"config": config, "inputs_embeds": inputs_embeds, "attention_mask": None, "cache": None}
    indexed_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    ple_input_ids = ids
    if config.ple_layer_ids and conv_mask is not None:
        eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
        ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos)
    position_embeddings = rotary(inputs_embeds, position_ids)
    hidden = inputs_embeds.repeat(1, 1, config.hc_count)
    return dict(
        hidden=hidden,
        position_embeddings=position_embeddings,
        attention_mask=indexed_mask,
        conv_mask=conv_mask,
        ple_input_ids=ple_input_ids,
    )


LayerHook = Callable[[int, int, torch.Tensor], None]


@torch.no_grad()
def stream_forward(
    config: Qwen4MoeTextConfig,
    loader,
    prompts: list[torch.Tensor],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    layer_hook: LayerHook | None = None,
    extra_ngram_ids: list[torch.Tensor] | None = None,
    log: Callable[[str], None] | None = None,
    embed_weight: torch.Tensor | None = None,
) -> dict:
    """Run every prompt through the model one layer at a time.

    Returns the final pre-mixer residuals (CPU), the mixed outputs on
    `device`, and the n-gram row ids each prompt hashed to. `layer_hook(layer,
    prompt, hidden)` sees the 8192-wide residual after every layer.
    `extra_ngram_ids` are token sequences pushed only through the n-gram
    hash, to record their row ids.
    """
    embed_w = (embed_weight if embed_weight is not None else loader.top(f"{_top_prefix(loader)}embed_tokens.weight"))
    embed_w = embed_w.to(device)
    rotary = M.Qwen4MoeTextRotaryEmbedding(config).to(device)
    states = [_prepare_prompt(config, rotary, embed_w, ids, device, dtype) for ids in prompts]
    del embed_w

    ngram_rows: list[torch.Tensor] = []
    extra_rows: list[torch.Tensor] = []
    for layer_idx in range(config.num_hidden_layers):
        with torch.device("meta"):
            layer = M.Qwen4MoeTextDecoderLayer(config, layer_idx)
        gather = None
        if layer.ple is not None:
            gather = RowGather(loader.ngram_store(layer_idx), device, dtype)
            layer.ple.ple_embedding.ngram_embedding = gather
        _materialize(layer, loader.layer_state(layer_idx), device, dtype)
        layer.eval()

        for pi, st in enumerate(states):
            st["hidden"] = layer(
                st["hidden"],
                position_embeddings=st["position_embeddings"],
                attention_mask=st["attention_mask"],
                conv_mask=st["conv_mask"],
                cache=None,
                ple_input_ids=st["ple_input_ids"],
            )
            if layer_hook is not None:
                layer_hook(layer_idx, pi, st["hidden"])

        if gather is not None:
            ngram_rows = list(gather.calls)
            if len(ngram_rows) != len(states):
                raise RuntimeError("expected one n-gram lookup per prompt")
            for seq in extra_ngram_ids or []:
                layer.ple.ple_embedding(seq.to(device), None)
            extra_rows = list(gather.calls[len(states):])
            store = gather.store
            if hasattr(store, "close"):
                store.close()
        if log is not None:
            log(f"layer {layer_idx:02d} done")
        del layer, gather
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pre_mixer = [st["hidden"] for st in states]
    with torch.device("meta"):
        mixer = M.Qwen4MoeTextGatedResidual(config, use_combine=False)
    tp = _top_prefix(loader)
    mixer_state = {
        k: loader.top(f"{tp}hyper_connection_mixer.{k}")
        for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")
    }
    _materialize(mixer, mixer_state, device, dtype)
    mixed = [mixer(h) for h in pre_mixer]
    return dict(pre_mixer=pre_mixer, mixed=mixed, ngram_rows=ngram_rows, extra_ngram_rows=extra_rows)


def _top_prefix(loader) -> str:
    return CKPT_PREFIX if isinstance(loader, CheckpointLoader) else getattr(loader, "prefix", "")


@torch.no_grad()
def lm_head_logits(mixed: torch.Tensor, lm_head_w: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """fp32 logits on the CPU, computed in row chunks to bound GPU memory."""
    x = mixed.reshape(-1, mixed.shape[-1])
    w = lm_head_w.to(device=x.device, dtype=x.dtype)
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32)
    for s in range(0, x.shape[0], chunk):
        out[s : s + chunk] = F.linear(x[s : s + chunk], w).float().cpu()
    return out
