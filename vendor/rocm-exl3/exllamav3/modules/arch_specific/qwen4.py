"""Qwen4 (qwen4_moe) modules: gated-residual hyper-connections, PLE n-gram embedding, QSA attention.

Phase 1 of docs/QWEN4-PORT-SCOPE.md: a PyTorch reference path inside the engine. Every
formula mirrors transformers' `models/qwen4_moe/modeling_qwen4_moe.py` (git fbdb715c41); the
spec with line references is docs/QWEN4-ARCHITECTURE.md. Native kernels come in Phase 3.

The residual is carried as hc_count fp32 streams shaped (bsz, seq, hc_count, hidden), the
same layout as DeepSeek-V4's ExpandStreams; transformers' flat (.., hc_count * hidden)
residual is the stream-major flattening of it.
"""

from __future__ import annotations

import json
import math
import os
import struct
from typing_extensions import override

import numpy as np
import torch
import torch.nn.functional as F

from ...constants import PAGE_SIZE
from ...model.config import Config
from ...cache.fp16 import CacheLayer_fp16
from ...util.tensor import get_for_device
from ..module import Module
from ..linear import Linear
from ...ext import exllamav3_ext as ext
from ..attention_fn import attn_dispatch


def _rms_1p(x: torch.Tensor, w1p: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen4 RMSNorm over the last dim in fp32 with a precomputed (1 + w) multiplier."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + eps) * w1p


def _load_1p(config: Config, key: str, device) -> torch.Tensor:
    w = config.stc.get_tensor(key, device, allow_bf16 = True, no_defer = True)
    return (1.0 + w.float()).contiguous()


# --------------------------------------------------------------------------------------------
# Hyper-connections


class Qwen4GatedResidual(Module):
    """One gated-residual site (`Qwen4MoeTextGatedResidual`).

    Read:   Xn = grouped RMSNorm(X) per stream with (1 + w)
            G  = sigmoid(up(silu(down(Xn) / H)))            per channel, (b, s, H, D)
            mixed = mean_s(G * Xn)                          (b, s, D), the block input
            inj   = 2 * sigmoid(inject(Xn) / H)             (b, s, H)
    Write:  X += inj[..., None] * block_out                 per stream

    Duck-types TransformerBlock's hyperconnection hooks: mix() -> (inj, None, mixed) and
    apply_(). With use_combine=False it is the final mixer: forward() returns `mixed`.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        hc_count: int,
        hidden_size: int,
        hc_lowrank: int,
        rms_norm_eps: float,
        use_combine: bool = True,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = torch.half,
    ):
        super().__init__(config, key, None)
        self.module_name = "Qwen4GatedResidual"
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.hc_lowrank = hc_lowrank
        self.rms_norm_eps = rms_norm_eps
        self.use_combine = use_combine
        self.out_dtype = out_dtype
        width = hc_count * hidden_size

        self.down = Linear(
            config, f"{key}.input_mix_weight_down", width, hc_lowrank,
            qmap = qmap, out_dtype = torch.float, trim_padded_out = True,
        )
        self.up = Linear(
            config, f"{key}.input_mix_weight_up", hc_lowrank, width,
            qmap = (qmap + ".up") if qmap else None, out_dtype = torch.float,
        )
        self.register_submodule(self.down)
        self.register_submodule(self.up)
        if use_combine:
            # 4 outputs: kept unquantized and unpadded (80 sites x 128-row padding would be ~170 MB)
            self.inject = Linear(
                config, f"{key}.block_inject_weight", width, hc_count,
                qmap = None, out_dtype = torch.float, pad_to = 1,
            )
            self.register_submodule(self.inject)
        else:
            self.inject = None
        self.norm_w = None
        self.inject_w8 = None
        self.native = False
        # MTP draft mixer: forward() returns its input (the pre-mixer residual, flattened, FP16)
        # so the generator chains drafts on it; the draft's head_input() mixes for the head
        self.passthrough = False

    @override
    def optimizer_targets(self):
        return [[self.down.optimizer_targets()], [self.up.optimizer_targets()]]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.norm_w = _load_1p(self.config, f"{self.key}.hc_norm.weight", device) \
            .view(self.hc_count, self.hidden_size)
        self.inject_w8 = None                # built on first decode call (loads are deferred)
        # Fused HC kernels (rocm/qwen4_ops.hip) when the verified binary has them: the capability
        # probe sets EXL3_QWEN4_HC_NATIVE; EXL3_QWEN4_HC_FUSED=0 keeps the PyTorch path
        self.native = (os.environ.get("EXL3_QWEN4_HC_NATIVE") == "1"
                       and os.environ.get("EXL3_QWEN4_HC_FUSED", "1") != "0"
                       and hasattr(ext, "qwen4_hc_norm"))

    def _inject_w8(self):
        """Runtime copy of the inject weight padded to 8 columns (64 KB per site; the stored
        tensor keeps its 4 columns). At decode, N = 8 takes the narrow dense GEMM (5 us per call)
        where N = 4 falls back to the WMMA tile path (140 us). Built on first use, not in load():
        tensor loading is deferred, and a copy taken in load() was all zeros.
        EXL3_QWEN4_INJECT_NARROW=0 keeps the plain projection (diagnostic override)."""
        if self.inject_w8 is None:
            w = getattr(getattr(self.inject, "inner", None), "weight", None)
            if (w is None or w.dim() != 2 or w.shape[1] != self.hc_count or self.hc_count >= 8
                    or os.environ.get("EXL3_QWEN4_INJECT_NARROW", "1") == "0"):
                self.inject_w8 = False
            else:
                self.inject_w8 = torch.zeros((w.shape[0], 8), dtype = w.dtype, device = w.device)
                self.inject_w8[:, :self.hc_count] = w
        return self.inject_w8

    @override
    def unload(self):
        super().unload()
        self.norm_w = None
        self.inject_w8 = None

    @override
    def get_tensors(self):
        return {f"{self.key}.hc_norm.weight": (self.norm_w.flatten() - 1.0).contiguous()}

    def _read(self, x: torch.Tensor, params: dict):
        H = self.hc_count
        if self.native and x.dtype == torch.float and x.is_contiguous():
            b, s = x.shape[0], x.shape[1]
            xn_h = torch.empty((b, s, H * self.hidden_size), dtype = torch.half, device = x.device)
            rs = torch.empty((b, s, H), dtype = torch.float, device = x.device)
            ext.qwen4_hc_norm(x, self.norm_w, xn_h, rs, self.rms_norm_eps)
            d = self.down.forward(xn_h, params).contiguous()
            r = torch.empty(d.shape, dtype = torch.half, device = x.device)
            ext.qwen4_hc_silu(d, r, 1.0 / H)
            u = self.up.forward(r, params).contiguous()
            mixed = torch.empty((b, s, self.hidden_size), dtype = torch.float, device = x.device)
            ext.qwen4_hc_mix(u, x, rs, self.norm_w, mixed)
            return xn_h, mixed
        xn = _rms_1p(x, self.norm_w, self.rms_norm_eps)                   # (b, s, H, D) fp32
        xn_h = xn.flatten(-2).half()
        r = F.silu(self.down.forward(xn_h, params) / H)
        g = torch.sigmoid(self.up.forward(r.half(), params)).view_as(xn)
        mixed = (g * xn).mean(dim = -2)                                    # (b, s, D) fp32
        return xn_h, mixed

    def mix(self, x: torch.Tensor, params: dict):
        xn_h, mixed = self._read(x, params)
        H = self.hc_count
        xf = xn_h.view(-1, xn_h.shape[-1])
        # Only within the narrow kernel's 1-8 rows: at more rows hgemm takes the WMMA path,
        # and N = 8 there corrupted the 35B model's prefill (KLD 12 vs BF16) although the
        # projection's own values were right, so larger M keeps the original projection
        w8 = self._inject_w8() if xn_h.dtype == torch.half and xf.shape[0] <= 8 else False
        if w8 is not False:
            z8 = torch.empty((xf.shape[0], 8), dtype = torch.float, device = xf.device)
            ext.hgemm(xf, w8, z8)
            z = z8[:, :H]                                                     # (M, H), row stride 8
        else:
            z = self.inject.forward(xn_h, params).view(-1, H)
        if self.native:
            # Raw inject logits; apply_ applies 2 * sigmoid(z / H) inside the fused residual write
            return z, "raw", mixed
        inj = 2.0 * torch.sigmoid(z.reshape(*xn_h.shape[:-1], H) / H)
        return inj, None, mixed

    def apply_(self, x: torch.Tensor, y: torch.Tensor, inj: torch.Tensor, mode, params: dict):
        # Not in place: conversion forwards the same stored input states twice
        if mode == "raw":
            x = x if x.is_contiguous() else x.contiguous()
            out = torch.empty_like(x)
            y2 = y.reshape(-1, y.shape[-1])
            ext.qwen4_hc_apply(x, y2 if y2.is_contiguous() else y2.contiguous(), inj, out)
            return out
        return x + inj.unsqueeze(-1) * y.float().unsqueeze(-2)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        assert not self.use_combine, "A combining gated-residual site is driven by TransformerBlock"
        # The MTP head consumes the 8192-wide pre-mixer residual of the last trunk layer
        if params.get("qwen4_keep_premixer"):
            params["qwen4_premixer"] = x
        if self.passthrough:
            return x.flatten(-2).half()
        # MTP drafting: the verifier asks for this site's input (the 8192-wide pre-mixer residual)
        if self.key in params.get("export_state_norm_keys", ()):
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            states.append(x.flatten(-2).half())
        _, mixed = self._read(x, params)
        return mixed.to(out_dtype or self.out_dtype)


# --------------------------------------------------------------------------------------------
# MTP input


class Qwen4MTPInput(Module):
    """MTP input (`MtpLayerHC`): e = e_proj(enorm(embed(token))), h = h_proj(hnorm(R)) per stream,
    streams = h + e. R is the target's 8192-wide pre-mixer residual at the previous position
    (params["target_hidden"], (b, s, H*D)); `x` holds the token ids. The embedding is the
    target's (attach via `target_embed`). e_proj / h_proj stay FP16 (2 x 2048 x 2048)."""

    def __init__(self, config: Config, key: str, hc_count: int, hidden_size: int, rms_norm_eps: float):
        super().__init__(config, key, None)
        self.module_name = "Qwen4MTPInput"
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.rms_norm_eps = rms_norm_eps
        self.e_proj = Linear(config, f"{key}.fc_embedding", hidden_size, hidden_size, qmap = None, out_dtype = torch.float)
        self.h_proj = Linear(config, f"{key}.fc_hidden", hidden_size, hidden_size, qmap = None, out_dtype = torch.float)
        self.register_submodule(self.e_proj)
        self.register_submodule(self.h_proj)
        self.enorm_w = None
        self.hnorm_w = None
        self.target_embed = None         # weakref to the target's Embedding (set by attach_to)

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.enorm_w = _load_1p(self.config, f"{self.key}.pre_fc_norm_embedding.weight", device)
        self.hnorm_w = _load_1p(self.config, f"{self.key}.pre_fc_norm_hidden.weight", device) \
            .view(self.hc_count, self.hidden_size)

    @override
    def unload(self):
        super().unload()
        self.enorm_w = self.hnorm_w = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}.pre_fc_norm_embedding.weight": (self.enorm_w - 1.0).contiguous(),
            f"{self.key}.pre_fc_norm_hidden.weight": (self.hnorm_w.flatten() - 1.0).contiguous(),
        }

    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x                         # token ids go to the (CPU) target embedding as they are

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        H, D = self.hc_count, self.hidden_size
        emb_mod = self.target_embed() if self.target_embed is not None else None
        assert emb_mod is not None, "Qwen4 MTP input needs the target embedding (attach_to)"
        ids = x if x.device == emb_mod.device or emb_mod.device is None else x.to(emb_mod.device)
        emb = emb_mod.forward(emb_mod.prepare_for_device(ids, params), params).to(self.device)
        e = self.e_proj.forward(_rms_1p(emb, self.enorm_w, self.rms_norm_eps).half(), params)   # (b, s, D)
        r = get_for_device(params, "target_hidden", self.device).float()
        b, s = r.shape[0], r.shape[1]
        hn = _rms_1p(r.view(b, s, H, D), self.hnorm_w, self.rms_norm_eps)                     # (b, s, H, D)
        h = self.h_proj.forward(hn.half(), params)                                              # (b, s, H, D)
        return (h + e.unsqueeze(-2)).contiguous()


# --------------------------------------------------------------------------------------------
# PLE n-gram rows


class _BF16ShardRows:
    """Rows of the BF16 n-gram table straight from the checkpoint's `shard_{i}` tensors (pread).

    Used for parity against the BF16 reference; the runtime reads the engram instead."""

    def __init__(self, directory: str, shard_prefix: str):
        files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".safetensors")]
        found = {}
        for path in files:
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            for name, info in header.items():
                if name.startswith(shard_prefix) and name.endswith(".weight"):
                    idx = int(name[len(shard_prefix):].split(".")[0])
                    assert info["dtype"] == "BF16", f"{name}: expected BF16, got {info['dtype']}"
                    found[idx] = (path, 8 + n + info["data_offsets"][0], info["shape"])
        assert found and sorted(found) == list(range(len(found))), f"n-gram shards missing under {shard_prefix}"
        self.parts = [found[i] for i in range(len(found))]
        self.dim = self.parts[0][2][1]
        self.starts = np.cumsum([0] + [p[2][0] for p in self.parts])
        self.rows = int(self.starts[-1])
        self._fds = {}

    def gather(self, rows: np.ndarray) -> torch.Tensor:
        out = np.empty((len(rows), self.dim), dtype = np.uint16)
        row_bytes = self.dim * 2
        part = np.searchsorted(self.starts, rows, side = "right") - 1
        for i in np.argsort(rows, kind = "stable"):
            path, base, _ = self.parts[part[i]]
            fd = self._fds.get(path)
            if fd is None:
                fd = self._fds[path] = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            off = base + int(rows[i] - self.starts[part[i]]) * row_bytes
            out[i] = np.frombuffer(os.pread(fd, row_bytes, off), dtype = np.uint16)
        return torch.from_numpy(out).view(torch.bfloat16).float()

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}


_IQ4NL_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype = np.float32)
_GGUF_IQ4_NL = 20  # ggml_type


class _EngramRows:
    """Rows of an IQ4_NL engram GGUF (Unsloth `*-engram-IQ4_NL.gguf_file`): one 2-D tensor of
    n_rows x dim, 32-element blocks of (fp16 scale, 16 bytes of 4-bit indices), memory-mapped.
    Keep the file on a local filesystem (not /mnt/*): every token reads scattered rows."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as fh:
            name, shape, ggml_type, data_offset = _read_gguf_single_tensor(fh)
        assert ggml_type == _GGUF_IQ4_NL, f"{path}: tensor {name} is ggml type {ggml_type}, expected IQ4_NL"
        self.dim, self.rows = int(shape[0]), int(shape[1])
        assert self.dim % 32 == 0
        self.row_bytes = self.dim // 32 * 18
        self.data = np.memmap(path, dtype = np.uint8, mode = "r", offset = data_offset,
                              shape = (self.rows, self.row_bytes))
        self._prewarm()

    def _prewarm(self):
        """Read the whole file once in a background thread so the page cache holds it: a decode
        token's 16 scattered rows cost ~4 ms from disk and ~12 us from the cache. The cache is
        reclaimable (evicted under memory pressure, never an allocation failure).
        EXL3_QWEN4_ENGRAM_PREWARM=0 skips it."""
        if os.environ.get("EXL3_QWEN4_ENGRAM_PREWARM", "1") == "0":
            return
        import threading

        def run(path):
            buf = bytearray(64 << 20)
            try:
                with open(path, "rb", buffering = 0) as fh:
                    while fh.readinto(buf):
                        pass
            except OSError:
                pass

        threading.Thread(target = run, args = (self.path,), daemon = True, name = "engram-prewarm").start()

    def gather(self, rows: np.ndarray) -> torch.Tensor:
        raw = np.asarray(self.data[rows]).reshape(len(rows), self.dim // 32, 18)
        d = raw[..., :2].copy().view(np.float16).astype(np.float32)          # (n, blocks, 1)
        qs = raw[..., 2:]
        lo = _IQ4NL_VALUES[qs & 0x0F]
        hi = _IQ4NL_VALUES[qs >> 4]
        vals = np.concatenate([lo, hi], axis = -1) * d                         # (n, blocks, 32)
        return torch.from_numpy(vals.reshape(len(rows), self.dim))

    def close(self):
        self.data = None


def _read_gguf_single_tensor(fh):
    """Minimal GGUF v2/v3 reader: skip the metadata, return (name, shape, type, data offset) of
    the only tensor. Engram files hold exactly one."""

    def u32(): return struct.unpack("<I", fh.read(4))[0]
    def u64(): return struct.unpack("<Q", fh.read(8))[0]
    def string(): return fh.read(u64()).decode("utf-8")

    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(vtype):
        if vtype in scalar:
            fh.read(scalar[vtype])
        elif vtype == 8:
            string()
        elif vtype == 9:
            etype, n = u32(), u64()
            for _ in range(n):
                skip(etype)
        else:
            raise ValueError(f"GGUF: unknown value type {vtype}")

    assert fh.read(4) == b"GGUF", "not a GGUF file"
    version = u32()
    assert version in (2, 3), f"GGUF version {version} not supported"
    n_tensors, n_kv = u64(), u64()
    alignment = 32
    for _ in range(n_kv):
        key = string()
        vtype = u32()
        if key == "general.alignment" and vtype == 4:
            alignment = u32()
        else:
            skip(vtype)
    assert n_tensors == 1, f"engram GGUF should hold one tensor, found {n_tensors}"
    name = string()
    shape = [u64() for _ in range(u32())]
    ggml_type = u32()
    rel = u64()
    pos = fh.tell()
    data_start = (pos + alignment - 1) // alignment * alignment
    return name, shape, ggml_type, data_start + rel


# --------------------------------------------------------------------------------------------
# PLE


_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1


def _splitmix64(v: int) -> int:
    v = (v + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def ngram_multipliers(vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    half_bound = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base_seed = seed + 10007 * ple_layer_index
    return [2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
            for i in range(ngram_size)]


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def ngram_head_sizes(base: int, ple_layer_index: int, num_heads: int) -> list[int]:
    """Head i of PLE layer L uses the (L * num_heads + i + 1)-th prime after base - 1."""
    sizes, prime, count = [], base - 1, 0
    target = (ple_layer_index + 1) * num_heads
    while count < target:
        prime += 1
        while not _is_prime(prime):
            prime += 1
        count += 1
        if count > ple_layer_index * num_heads:
            sizes.append(prime)
    return sizes


class Qwen4NgramHash:
    """Token ids -> n-gram table rows (`Qwen4MoeTextNGramEmbedding.forward`), on the CPU.

    For each position t and n in 2..ngram_size: mixed = XOR_{j<n} tok[t-j] * m_j, where a
    token before the start of its EOS-delimited segment (or before the sequence) reads as EOS;
    row = mixed mod size_h + offset_h for the heads_per_ngram heads of that n."""

    def __init__(self, vocab_size: int, ngram_size: int, heads_per_ngram: int, base: int,
                 ple_layer_index: int, seed: int, eos: int):
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.eos = eos
        self.num_heads = (ngram_size - 1) * heads_per_ngram
        self.mult = torch.tensor(ngram_multipliers(vocab_size, ngram_size, ple_layer_index, seed), dtype = torch.long)
        sizes = ngram_head_sizes(base, ple_layer_index, self.num_heads)
        self.sizes = torch.tensor(sizes, dtype = torch.long)
        self.offsets = torch.tensor(np.cumsum([0] + sizes[:-1]), dtype = torch.long)
        self.total_rows = int(sum(sizes))

    def shifted(self, ids: torch.Tensor, history: torch.Tensor) -> list[torch.Tensor]:
        """ids (b, s) after `history` (b, ngram_size - 1) previous tokens (EOS at sequence start).
        Returns tok[t - j] for j = 0..ngram_size-1, EOS outside the token's segment."""
        hist = torch.cat([history, ids], dim = 1)
        b, n = hist.shape
        pos = torch.arange(n)
        eos_pos = torch.where(hist == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, dim = 1).values
        prev = torch.cat([torch.full((b, 1), -1, dtype = torch.long), prev_incl[:, :-1]], dim = 1)
        in_seg = pos.unsqueeze(0) - (prev + 1)
        out = []
        for j in range(self.ngram_size):
            src = (pos - j).clamp_min(0).unsqueeze(0).expand(b, -1)
            shifted = hist.gather(1, src)
            valid = (in_seg >= j) & (pos - j >= 0).unsqueeze(0)
            out.append(torch.where(valid, shifted, torch.full_like(shifted, self.eos))[:, history.shape[1]:])
        return out

    def rows(self, ids: torch.Tensor, history: torch.Tensor | None = None) -> torch.Tensor:
        """(b, s) token ids -> (b, s, num_heads) int64 rows. NumPy implementation of rows_torch,
        bit-exact (wrapping int64 multiply, xor, remainder with the divisor's sign) and much
        cheaper per decode token than dozens of tiny CPU tensor ops."""
        ids = ids.long().cpu().numpy()
        b = ids.shape[0]
        if history is None:
            hist_np = np.full((b, self.ngram_size - 1), self.eos, dtype = np.int64)
        else:
            hist_np = history.long().cpu().numpy()
        hist = np.concatenate([hist_np, ids], axis = 1)
        n_tot = hist.shape[1]
        start = hist_np.shape[1]
        pos = np.arange(n_tot)
        eos_pos = np.where(hist == self.eos, pos, -1)
        prev_incl = np.maximum.accumulate(eos_pos, axis = 1)
        prev = np.concatenate([np.full((b, 1), -1, dtype = np.int64), prev_incl[:, :-1]], axis = 1)
        in_seg = pos[None, :] - (prev + 1)
        sh = []
        for j in range(self.ngram_size):
            src = np.maximum(pos - j, 0)
            valid = (in_seg >= j) & (pos - j >= 0)[None, :]
            sh.append(np.where(valid, hist[:, src], self.eos)[:, start:])
        mult, sizes_all, offs_all = self._np_consts()
        blocks = []
        with np.errstate(over = "ignore"):
            for n in range(2, self.ngram_size + 1):
                mixed = sh[0] * mult[0]
                for j in range(1, n):
                    mixed = np.bitwise_xor(mixed, sh[j] * mult[j])
                h0 = (n - 2) * self.heads_per_ngram
                sizes = sizes_all[h0:h0 + self.heads_per_ngram]
                offs = offs_all[h0:h0 + self.heads_per_ngram]
                blocks.append(np.remainder(mixed[..., None], sizes) + offs)
        return torch.from_numpy(np.concatenate(blocks, axis = -1))

    def _np_consts(self):
        if getattr(self, "_np", None) is None:
            self._np = (self.mult.numpy(), self.sizes.numpy(), self.offsets.numpy())
        return self._np

    def rows_torch(self, ids: torch.Tensor, history: torch.Tensor | None = None) -> torch.Tensor:
        """Reference implementation of rows() with CPU tensor ops (kept for checks)."""
        ids = ids.long().cpu()
        if history is None:
            history = torch.full((ids.shape[0], self.ngram_size - 1), self.eos, dtype = torch.long)
        sh = self.shifted(ids, history.long().cpu())
        blocks = []
        for n in range(2, self.ngram_size + 1):
            mixed = sh[0] * self.mult[0]
            for j in range(1, n):
                mixed = torch.bitwise_xor(mixed, sh[j] * self.mult[j])
            h0 = (n - 2) * self.heads_per_ngram
            sizes = self.sizes[h0:h0 + self.heads_per_ngram]
            offs = self.offsets[h0:h0 + self.heads_per_ngram]
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offs)
        return torch.cat(blocks, dim = -1)


class Qwen4PLELayerState:
    """Per-slot PLE state: the last ngram_size - 1 token ids (CPU, for the hash) and the last
    (conv_kernel - 1) * dilation rows of the normalized gated value (device, for the conv).
    Lives under GDNState next to the GDN layer states. For speculative decoding a forward with
    params["recurrent_history"] records its window and token history (record()), and rewind()
    restores the state as of n tokens before the end of that forward."""

    def __init__(self, module: "Qwen4PLEStateSlot", max_batch_size: int, max_history: int, cache_id: int):
        self.module = module
        self.max_batch_size = max_batch_size
        self.max_history = max_history
        self.cache_id = cache_id
        ple = module.ple
        self.tokens = torch.full((max_batch_size, ple.hash.ngram_size - 1), ple.hash.eos, dtype = torch.long)
        self.conv_len = (ple.conv_kernel_size - 1) * ple.dilation
        self.width = ple.hc_count * ple.hidden_size
        self.conv = None
        self.device = None
        self.history = {}                # slot -> (window (pad + s, W) device, tokens (n,) CPU)

    def record(self, slots, window: torch.Tensor, hist: torch.Tensor):
        for i, slot in enumerate(slots):
            self.history[int(slot)] = (window[i], hist[i])

    def get_checkpoint_size(self):
        return self.conv_len * self.width * 4 + self.tokens.shape[1] * 8

    def storage_size(self):
        return self.max_batch_size * self.get_checkpoint_size()

    def alloc(self, device):
        self.device = device
        self.conv = torch.zeros((self.max_batch_size, self.conv_len, self.width), dtype = torch.float, device = device)
        self.tokens.fill_(self.module.ple.hash.eos)

    def free(self):
        self.conv = None
        self.device = None

    def clear(self, idx: int):
        self.tokens[idx].fill_(self.module.ple.hash.eos)
        if self.conv is not None:
            self.conv[idx].zero_()

    def rewind(self, slot: int, last_history: int, num_tokens: int):
        if not num_tokens:
            self.history.pop(int(slot), None)
            return
        rec = self.history.pop(int(slot), None)
        assert rec is not None, "Qwen4 PLE rewind without a recorded history forward"
        window, hist = rec
        assert num_tokens <= window.shape[0] - self.conv_len, "Qwen4 PLE rewind past the recorded forward"
        self.conv[slot].copy_(window[:window.shape[0] - num_tokens][-self.conv_len:])
        keep = hist[:hist.shape[0] - num_tokens]
        self.tokens[slot].copy_(keep[-self.tokens.shape[1]:])

    def stash(self, slot, position: int = 0):
        # copy = True: on a CPU state .cpu() would alias the slot, and a later clear() would wipe it
        return self.tokens[slot].clone(), self.conv[slot].to("cpu", copy = True)

    def unstash(self, slot, stashed, position: int = 0):
        t, c = stashed
        self.tokens[slot].copy_(t)
        self.conv[slot].copy_(c)

    def tp_export(self, plan):
        raise NotImplementedError("Qwen4 PLE: tensor parallelism is not supported")


class Qwen4PLEStateSlot(Module):
    """Holds the PLE's recurrent cache registration. A separate child with its own layer index
    (1000 + the decoder layer it precedes) keeps the PLE state from colliding with that
    layer's GDN state in the cache's (layer_idx, instance) map."""

    def __init__(self, config: Config, ple: "Qwen4PLE", layer_idx: int):
        super().__init__(config, f"{ple.key}.__state", None)
        self.ple = ple
        self.layer_idx = 1000 + layer_idx
        self.caps.update({"recurrent_cache": True})
        self.layer_state_cls = Qwen4PLELayerState
        self.recurrent_layers = []

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device, **kwargs):
        self.device = device
        for rl in self.recurrent_layers:
            rl.alloc(device)

    @override
    def unload(self):
        for rl in self.recurrent_layers:
            rl.free()
        self.device = None

    @override
    def get_compile_sizes(self, stc):
        return []

    @override
    def get_compile_tensors(self, stc):
        return {}

    @override
    def forward(self, x, params, out_dtype = None):
        raise RuntimeError("Qwen4PLEStateSlot is not a forward module")


class Qwen4PLE(Module):
    """Per-layer n-gram embedding added to the residual before one decoder layer (`Qwen4MoeTextPLELayer`).

    E = concat_h(table[row_h])                                (b, s, ple_embed_dim)
    K = norm_key(key_proj(E)) per stream; V = value_proj(E); Q = norm_query(X) per stream
    gate = sqrt|K.Q / sqrt(D)| * sign;   GV = sigmoid(gate) * V    (b, s, H, D)
    X += GV + silu(causal depthwise conv(norm_conv(GV)), kernel K, dilation ngram_size)

    Rows come from `engram_path`: an engram GGUF file, or a directory with the BF16
    `shard_{i}` tensors; None means the model directory's own shards (parity runs). With recurrent state (generation) the last
    ngram_size - 1 tokens and the conv window carry across forwards (Qwen4PLELayerState);
    speculative-decoding rollback is not implemented yet.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        hc_count: int,
        hidden_size: int,
        ple_embed_dim: int,
        conv_kernel_size: int,
        ngram_hash: Qwen4NgramHash,
        rms_norm_eps: float,
        target_layer_idx: int,
        engram_path: str | None = None,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.module_name = "Qwen4PLE"
        self.target_layer_idx = target_layer_idx
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.ple_embed_dim = ple_embed_dim
        self.conv_kernel_size = conv_kernel_size
        self.dilation = ngram_hash.ngram_size
        self.hash = ngram_hash
        self.rms_norm_eps = rms_norm_eps
        self.engram_path = engram_path
        self.shard_prefix = f"{key}.ple_embedding.ngram_embedding.shard_"
        width = hc_count * hidden_size

        self.key_proj = Linear(config, f"{key}.key_proj", ple_embed_dim, width, qmap = qmap, out_dtype = torch.float)
        self.value_proj = Linear(config, f"{key}.value_proj", ple_embed_dim, hidden_size, qmap = qmap, out_dtype = torch.float)
        self.register_submodule(self.key_proj)
        self.register_submodule(self.value_proj)
        self.state_slot = Qwen4PLEStateSlot(config, self, target_layer_idx)
        self.register_submodule(self.state_slot)
        self.norm_key = self.norm_query = self.norm_conv = None
        self.conv_w = None
        self.row_source = None
        self.last_rows = None  # (b, s, heads) of the last forward, for parity checks

    @override
    def optimizer_targets(self):
        return [[self.key_proj.optimizer_targets(), self.value_proj.optimizer_targets()]]

    def _open_rows(self):
        if self.engram_path and os.path.isfile(self.engram_path):
            src = _EngramRows(self.engram_path)
        else:
            src = _BF16ShardRows(self.engram_path or self.config.directory, self.shard_prefix)
        head_dim = self.ple_embed_dim // self.hash.num_heads
        assert src.dim == head_dim, f"n-gram rows are {src.dim} wide, expected {head_dim}"
        assert src.rows >= self.hash.total_rows, f"n-gram table has {src.rows} rows, hash needs {self.hash.total_rows}"
        return src

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        D = self.hidden_size
        self.norm_key = _load_1p(self.config, f"{self.key}.norm_key.weight", device).view(self.hc_count, D)
        self.norm_query = _load_1p(self.config, f"{self.key}.norm_query.weight", device).view(self.hc_count, D)
        self.norm_conv = _load_1p(self.config, f"{self.key}.norm_conv.weight", device).view(self.hc_count, D)
        w = self.config.stc.get_tensor(f"{self.key}.conv1d.weight", device, allow_bf16 = True, no_defer = True)
        self.conv_w = w.float().view(self.hc_count * D, self.conv_kernel_size).contiguous()
        self.row_source = self._open_rows()

    @override
    def unload(self):
        super().unload()
        if self.row_source is not None:
            self.row_source.close()
        self.row_source = None
        self.norm_key = self.norm_query = self.norm_conv = self.conv_w = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}.norm_key.weight": (self.norm_key.flatten() - 1.0).contiguous(),
            f"{self.key}.norm_query.weight": (self.norm_query.flatten() - 1.0).contiguous(),
            f"{self.key}.norm_conv.weight": (self.norm_conv.flatten() - 1.0).contiguous(),
            f"{self.key}.conv1d.weight": self.conv_w.view(-1, 1, self.conv_kernel_size).contiguous(),
        }

    # The n-gram shards (tens of GB in the real model) live under this module's key prefix but
    # are never compiled into the EXL3 model: the runtime reads the engram file instead.
    def _owned(self, stc):
        return [k for k in stc.list_tensors(self.key) if not k.startswith(self.shard_prefix)]

    @override
    def get_compile_sizes(self, stc):
        return [stc.get_tensor_size(k) for k in self._owned(stc)]

    @override
    def get_compile_tensors(self, stc):
        return {k: stc.get_tensor(k, allow_bf16 = True) for k in self._owned(stc)}

    def embeddings(self, ids: torch.Tensor, history: torch.Tensor | None = None) -> torch.Tensor:
        rows = self.hash.rows(ids, history)                          # (b, s, heads)
        self.last_rows = rows
        flat = rows.flatten().numpy()
        uniq, inv = np.unique(flat, return_inverse = True)
        table = self.row_source.gather(uniq)                         # (u, head_dim) fp32
        e = table[torch.from_numpy(inv)].view(*rows.shape[:2], -1)   # (b, s, ple_embed_dim)
        return e

    def _state(self, params: dict):
        """(layer state, slot list) when the forward carries recurrent state, else (None, None)."""
        rsg = params.get("recurrent_states")
        if not rsg:
            return None, None
        inst = (self.state_slot.layer_idx, params.get("layer_instance", 0))
        return rsg[0].cache.get_recurrent_layer(inst), [r.slot for r in rsg]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        b, s, H, D = x.shape
        ids = params.get("input_ids")
        if ids is None:
            assert params.get("autosplit_measure"), "Qwen4PLE needs params['input_ids'] (Model.prepare_inputs)"
            ids = torch.zeros((b, s), dtype = torch.long)
        assert ids.shape == (b, s), "PLE needs the token ids of exactly this forward"
        state, slots = self._state(params)
        history = state.tokens[slots] if state is not None else None
        e = self.embeddings(ids, history)
        if x.device.type == "cuda":
            # Pinned + non_blocking: a pageable copy blocks the host until all queued GPU work
            # (embedding, layer 0) has run, a pipeline stall per token. The caching host
            # allocator reuses a pinned block only after its copy has completed.
            e = e.pin_memory().to(x.device, non_blocking = True)
        e = e.to(x.device).half()
        k = _rms_1p(self.key_proj.forward(e, params).view(b, s, H, D), self.norm_key, self.rms_norm_eps)
        v = self.value_proj.forward(e, params)                                     # (b, s, D) fp32
        q = _rms_1p(x, self.norm_query, self.rms_norm_eps)
        gate = (k * q).sum(dim = -1, keepdim = True) / math.sqrt(D)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * v.unsqueeze(-2)                                 # (b, s, H, D)
        gvn = _rms_1p(gv, self.norm_conv, self.rms_norm_eps).flatten(-2)           # (b, s, H*D)
        pad = (self.conv_kernel_size - 1) * self.dilation
        # Causal dilated conv over [previous `pad` rows | this chunk]; zeros before the sequence
        prev = state.conv[slots] if state is not None else gvn.new_zeros((b, pad, H * D))
        window = torch.cat([prev, gvn], dim = 1)
        conv = F.conv1d(
            window.transpose(1, 2),
            self.conv_w.unsqueeze(1),
            groups = H * D,
            dilation = self.dilation,
        ).transpose(1, 2)
        if state is not None:
            state.conv[slots] = window[:, -pad:]
            hist = torch.cat([history, ids.long().cpu()], dim = 1)
            state.tokens[slots] = hist[:, -state.tokens.shape[1]:]
            # Speculative decoding: keep this forward's full window and token history so the
            # state can be rewound by up to s tokens (Qwen4PLELayerState.rewind)
            if params.get("recurrent_history"):
                state.record(slots, window, hist)
        return x + (gv.flatten(-2) + F.silu(conv)).view(b, s, H, D)


# --------------------------------------------------------------------------------------------
# QSA attention


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim = -1)
    return torch.cat((-x2, x1), dim = -1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Partial NeoX RoPE on the first cos.shape[-1] dims. x (.., seq, heads, dim); cos (.., seq, rot)."""
    rot = cos.shape[-1]
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    xr, xp = x[..., :rot], x[..., rot:]
    return torch.cat([xr * cos + _rotate_half(xr) * sin, xp], dim = -1)


class Qwen4QSACacheLayer(CacheLayer_fp16):
    """Paged fp16 K/V (as CacheLayer_fp16) plus two fp32 planes: the raw (un-normed, un-roped)
    indexer key per token, and the pooled indexer key per complete group of `compress_ratio`
    tokens (mean of the group's raw keys, k_layernorm, RoPE at the group start), written when
    the group's last token is written (Qwen4QSA._write_cache) so selection needs no re-pooling."""

    def __init__(self, config, attention, cache_id: int, max_num_tokens: int):
        super().__init__(config, attention, cache_id, max_num_tokens)
        if attention:
            g = attention.compress_ratio
            assert PAGE_SIZE % g == 0, "QSA groups must not straddle cache pages"
            self.shape_i = (max_num_tokens // PAGE_SIZE, PAGE_SIZE, attention.index_head_dim)
            self.shape_p = (max_num_tokens // PAGE_SIZE, PAGE_SIZE // g, attention.index_head_dim)
            self.group = g
        else:
            self.shape_i = self.shape_p = self.group = None
        self.k_idx = None
        self.k_pool = None

    @override
    def alloc(self, device: torch.device):
        super().alloc(device)
        self.k_idx = torch.zeros(self.shape_i, dtype = torch.float, device = device) if self.shape_i else None
        self.k_pool = torch.zeros(self.shape_p, dtype = torch.float, device = device) if self.shape_p else None

    @override
    def free(self):
        super().free()
        self.k_idx = None
        self.k_pool = None

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        super().copy_page(source, from_page, to_page, num_tokens)
        self.k_idx[to_page, :num_tokens].copy_(source.k_idx[from_page, :num_tokens], non_blocking = True)
        ng = num_tokens // self.group
        self.k_pool[to_page, :ng].copy_(source.k_pool[from_page, :ng], non_blocking = True)

    @override
    def get_tensors(self):
        return [self.k, self.v, self.k_idx, self.k_pool]

    @override
    def storage_size(self):
        return super().storage_size() + int(np.prod(self.shape_i)) * 4 + int(np.prod(self.shape_p)) * 4

    @override
    def tp_export(self, plan):
        raise NotImplementedError("Qwen4 QSA cache: tensor parallelism is not supported")


class Qwen4QSA(Module):
    """QSA: gated-query GQA attention restricted to indexer-selected tokens (`Qwen4MoeTextAttention`).

    Indexer: keys mean-pooled over complete groups of `compress_ratio` tokens, k_layernorm, RoPE at
    the group's first position; per query, score_g = sum_h relu(q_h . k_g) / sqrt(d_idx) over its
    complete groups; the top budget/compress_ratio groups plus the unfinished tail group are
    attended. Below budget + compress_ratio tokens every earlier token is selected (dense).

    Torch path (Phase 1), uncached or over the paged cache (Qwen4QSACacheLayer: fp16 K/V plus
    the raw indexer key per token); both paths share one implementation, past tokens coming
    from the cache or being absent. Text-only positions: the M-RoPE sections collapse to plain
    RoPE because the temporal/height/width position ids are equal.
    """

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        hidden_size: int,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        rope_theta: float,
        partial_rotary_factor: float,
        index_n_heads: int,
        index_head_dim: int,
        index_budget: int,
        compress_ratio: int,
        rms_norm_eps: float,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = torch.float,
    ):
        super().__init__(config, key, None)
        self.module_name = "Qwen4QSA"
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.rope_theta = rope_theta
        self.rot_dim = int(head_dim * partial_rotary_factor)
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_budget = index_budget
        self.compress_ratio = compress_ratio
        self.rms_norm_eps = rms_norm_eps
        self.out_dtype = out_dtype

        self.q_proj = Linear(config, f"{key}.q_proj", hidden_size, 2 * num_q_heads * head_dim,
                             qmap = qmap + ".input" if qmap else None, out_dtype = torch.float)
        self.k_proj = Linear(config, f"{key}.k_proj", hidden_size, num_kv_heads * head_dim,
                             qmap = qmap + ".input" if qmap else None, out_dtype = torch.float)
        self.v_proj = Linear(config, f"{key}.v_proj", hidden_size, num_kv_heads * head_dim,
                             qmap = qmap + ".input" if qmap else None, out_dtype = torch.float)
        self.o_proj = Linear(config, f"{key}.o_proj", num_q_heads * head_dim, hidden_size,
                             qmap = qmap + ".output" if qmap else None, out_dtype = out_dtype)
        # Indexer projection stays unquantized (scope: routers, indexer and PLE projections FP16)
        self.index_qk_proj = Linear(config, f"{key}.indexer.index_qk_proj", hidden_size,
                                    (index_n_heads + 1) * index_head_dim, qmap = None, out_dtype = torch.float)
        for m in (self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.index_qk_proj):
            self.register_submodule(m)
        self.q_norm = self.k_norm = self.idx_q_norm = self.idx_k_norm = None
        self.inv_freq = None
        self.last_selection = None  # per sequence (s, N) bool of the last forward, for parity checks
        self.record_selection = False  # build last_selection on the gathered decode path too (checks)
        self.caps.update({"kv_cache": True})
        self.cache_layers = []

    @override
    def optimizer_targets(self):
        return [[self.q_proj.optimizer_targets(), self.k_proj.optimizer_targets(), self.v_proj.optimizer_targets()],
                [self.o_proj.optimizer_targets()]]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.q_norm = _load_1p(self.config, f"{self.key}.q_norm.weight", device)
        self.k_norm = _load_1p(self.config, f"{self.key}.k_norm.weight", device)
        self.idx_q_norm = _load_1p(self.config, f"{self.key}.indexer.q_layernorm.weight", device)
        self.idx_k_norm = _load_1p(self.config, f"{self.key}.indexer.k_layernorm.weight", device)
        # Raw q/k norm weights for the fused norm + RoPE kernel (ext.rope adds the 1 as its
        # norm_constant_bias); only kept when stored as FP16/BF16, which the kernel reads
        self.q_norm_raw = self.config.stc.get_tensor(f"{self.key}.q_norm.weight", device, allow_bf16 = True, no_defer = True)
        self.k_norm_raw = self.config.stc.get_tensor(f"{self.key}.k_norm.weight", device, allow_bf16 = True, no_defer = True)
        # Stored FP32 (widened from the BF16 checkpoint): use a BF16 copy when that is exact
        def narrow(w):
            if w.dtype == torch.float:
                wb = w.bfloat16()
                return wb if torch.equal(wb.float(), w) else None
            return w if w.dtype in (torch.half, torch.bfloat16) else None
        self.q_norm_raw, self.k_norm_raw = narrow(self.q_norm_raw), narrow(self.k_norm_raw)
        if self.q_norm_raw is None or self.k_norm_raw is None or self.k_norm_raw.dtype != self.q_norm_raw.dtype:
            self.q_norm_raw = self.k_norm_raw = None
        self.inv_freq = 1.0 / (self.rope_theta ** (
            torch.arange(0, self.rot_dim, 2, dtype = torch.float, device = device) / self.rot_dim))
        for cl in self.cache_layers:
            cl.alloc(device)

    @override
    def unload(self):
        super().unload()
        for cl in self.cache_layers:
            cl.free()
        self.q_norm = self.k_norm = self.idx_q_norm = self.idx_k_norm = self.inv_freq = None
        self.q_norm_raw = self.k_norm_raw = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}.q_norm.weight": (self.q_norm - 1.0).contiguous(),
            f"{self.key}.k_norm.weight": (self.k_norm - 1.0).contiguous(),
            f"{self.key}.indexer.q_layernorm.weight": (self.idx_q_norm - 1.0).contiguous(),
            f"{self.key}.indexer.k_layernorm.weight": (self.idx_k_norm - 1.0).contiguous(),
        }

    def _cos_sin(self, positions: torch.Tensor):
        freqs = positions.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat([freqs, freqs], dim = -1)
        return emb.cos(), emb.sin()

    def selection(self, q_idx: torch.Tensor, k_raw: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        """Tokens each query attends.

        q_idx: (s, nI, dI) normed + roped indexer queries at absolute positions qpos (s,);
        k_raw: (N, dI) raw indexer keys of the sequence's tokens 0..N-1 (N > max(qpos)).
        Returns (s, N) bool."""
        g, dI = self.compress_ratio, self.index_head_dim
        N = k_raw.shape[0]
        dev = k_raw.device
        kpos = torch.arange(N, device = dev)
        causal = kpos.view(1, -1) <= qpos.view(-1, 1)
        if N <= self.index_budget:
            return causal
        # Candidates are ceil(N / g) groups, the unfinished last one included and always masked,
        # matching transformers' score shape so topk breaks ties the same way
        n_cand = (N + g - 1) // g
        pooled = F.pad(k_raw.float(), (0, 0, 0, n_cand * g - N)).view(n_cand, g, dI).mean(dim = 1)
        pooled = _rms_1p(pooled, self.idx_k_norm, self.rms_norm_eps)
        gc, gs = self._cos_sin(torch.arange(n_cand, device = dev) * g)          # RoPE at group start
        pooled = _rope(pooled.unsqueeze(-2), gc, gs).squeeze(-2)                 # (G, dI)
        scores = torch.einsum("shd,gd->shg", q_idx.float(), pooled.float()).relu().sum(dim = 1) / math.sqrt(dI)
        complete = (qpos + 1) // g                                               # groups visible to each query
        gidx = torch.arange(n_cand, device = dev)
        scores = scores.masked_fill(gidx.view(1, -1) >= complete.view(-1, 1), float("-inf"))
        k_sel = min(self.index_budget // g, n_cand)
        top_s, top_i = scores.topk(k_sel, dim = -1)                              # (s, k)
        chosen = torch.zeros(qpos.shape[0], n_cand, dtype = torch.bool, device = dev)
        chosen.scatter_(-1, top_i, top_s > float("-inf"))
        sel = chosen[:, kpos // g]
        tail = (kpos.view(1, -1) >= (complete * g).view(-1, 1)) & causal         # unfinished group
        return (sel & causal) | tail

    def _pool(self, raw: torch.Tensor, group_starts: torch.Tensor) -> torch.Tensor:
        """(G, g, dI) raw indexer keys of complete groups -> (G, dI) pooled, normed, roped keys:
        the per-group arithmetic of selection()."""
        pooled = _rms_1p(raw.float().mean(dim = 1), self.idx_k_norm, self.rms_norm_eps)
        gc, gs = self._cos_sin(group_starts)
        return _rope(pooled.unsqueeze(-2), gc, gs).squeeze(-2)

    def _write_cache(self, layer, bt_row, p0: int, s: int, k_idx_b: torch.Tensor,
                     kb: torch.Tensor | None = None, vb: torch.Tensor | None = None):
        """Write tokens p0..p0+s-1 of one sequence: K/V (unless the attention kernel already did),
        the raw indexer keys, and the pooled key of every group this write completes."""
        dev = k_idx_b.device
        tok = torch.arange(p0, p0 + s, device = dev)
        pages = bt_row[tok // PAGE_SIZE].long()
        offs = tok % PAGE_SIZE
        if kb is not None:
            layer.k[pages, offs] = kb
            layer.v[pages, offs] = vb
        layer.k_idx[pages, offs] = k_idx_b
        g = self.compress_ratio
        g0, g1 = p0 // g, (p0 + s) // g
        if g1 > g0:
            gi = torch.arange(g0, g1, device = dev)
            gtok = gi.unsqueeze(1) * g + torch.arange(g, device = dev)            # (G, g)
            raw = layer.k_idx[bt_row[gtok // PAGE_SIZE].long(), gtok % PAGE_SIZE]   # (G, g, dI)
            gpos = gi * g
            layer.k_pool[bt_row[gpos // PAGE_SIZE].long(), (gpos % PAGE_SIZE) // g] = self._pool(raw, gpos)

    def _select_groups(self, layer, bt_row, q_idx_b: torch.Tensor, qpos: torch.Tensor, N: int):
        """Top-k groups from the pooled-key plane (N > index budget): scores over the ceil(N / g)
        candidates as selection(), the unfinished last group masked. Returns (top_s, top_i, complete)."""
        g, dI = self.compress_ratio, self.index_head_dim
        dev = q_idx_b.device
        n_cand = (N + g - 1) // g
        per_page = PAGE_SIZE // g
        npages = (n_cand + per_page - 1) // per_page
        pooled = layer.k_pool[bt_row[:npages].long()].flatten(0, 1)[:n_cand]       # (G, dI)
        scores = torch.einsum("shd,gd->shg", q_idx_b.float(), pooled).relu().sum(dim = 1) / math.sqrt(dI)
        complete = (qpos + 1) // g
        gidx = torch.arange(n_cand, device = dev)
        scores = scores.masked_fill(gidx.view(1, -1) >= complete.view(-1, 1), float("-inf"))
        k_sel = min(self.index_budget // g, n_cand)
        top_s, top_i = scores.topk(k_sel, dim = -1)
        return top_s, top_i, complete

    # ---- cache

    def cache_layer_type(self, requested_type, requested_kwargs):
        # K/V plus the raw indexer-key plane, fp16/fp32; quantized KV for this layer is later work.
        # Refuse a quantized request instead of silently storing fp16 under a quantized label
        if requested_type is not None and not issubclass(requested_type, CacheLayer_fp16):
            raise ValueError("Qwen4 QSA attention supports only an f16 KV cache (got "
                             f"{requested_type.__name__})")
        return Qwen4QSACacheLayer, {}

    def _cache_layer(self, params: dict):
        cache = params.get("cache")
        if cache is None:
            return None
        return cache.layers[self.layer_idx, params.get("layer_instance") or 0]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        b, s, _ = x.shape
        hd, nq, nkv = self.head_dim, self.num_q_heads, self.num_kv_heads
        dI, nI = self.index_head_dim, self.index_n_heads
        layer = self._cache_layer(params)
        if layer is not None:
            block_table = get_for_device(params, "block_table", self.device)
            # Host copy: .tolist() on the device copy would sync the host once per QSA layer
            past = params["cache_seqlens"].tolist()
        else:
            past = [int(params.get("position", 0))] * b
            assert past[0] == 0 or b == 1, "uncached Qwen4QSA with an offset expects one sequence"

        qg = self.q_proj.forward(x, params).view(b, s, nq, 2 * hd)
        q_raw, gate = qg[..., :hd], qg[..., hd:].reshape(b, s, nq * hd)
        k_raw = self.k_proj.forward(x, params).view(b, s, nkv, hd)
        v = self.v_proj.forward(x, params).view(b, s, nkv, hd)
        qk = self.index_qk_proj.forward(x, params)
        k_idx = qk[..., nI * dI:].float()                                         # (b, s, dI) raw

        # Dense native path: while every sequence fits the index budget, the selection is plain
        # causal attention, so the paged attention kernels used by standard Attention layers
        # (attn_dispatch: cache write + attention) give the same result in one call. The raw
        # indexer keys still go to the k_idx plane for later sparse steps.
        # EXL3_QWEN4_QSA_NATIVE_DENSE=0 keeps the PyTorch path (diagnostic override).
        if (layer is not None and max(past) + s <= self.index_budget
                and os.environ.get("EXL3_QWEN4_QSA_NATIVE_DENSE", "1") != "0"):
            for bi in range(b):
                self._write_cache(layer, block_table[bi], past[bi], s, k_idx[bi])
            # The indexer query is not needed here: below the budget the selection is causal
            # Fused q/k RMSNorm (1 + w) + partial NeoX RoPE in one kernel (positions from the
            # device sequence lengths). EXL3_QWEN4_QSA_FUSED_ROPE=0 keeps the PyTorch ops.
            if (self.q_norm_raw is not None
                    and os.environ.get("EXL3_QWEN4_QSA_FUSED_ROPE", "1") != "0"):
                # The kernel takes FP16 q/k (the projections emit FP32): rounded before the norm
                # instead of after it, as the dense path rounds its outputs anyway
                qin = q_raw.half().contiguous()
                kin = k_raw.half().contiguous()
                qn, kn = torch.empty_like(qin), torch.empty_like(kin)
                ext.rope(qin, qn, kin, kn, self.inv_freq, 0,
                         get_for_device(params, "cache_seqlens", self.device), None,
                         2, 1.0, self.q_norm_raw, self.k_norm_raw, self.rms_norm_eps, 1.0, 0.0, 1, 1, 0)
            else:
                qr, kr = [], []
                for bi in range(b):
                    tok = torch.arange(past[bi], past[bi] + s, device = x.device)
                    cos, sin = self._cos_sin(tok)
                    qr.append(_rope(_rms_1p(q_raw[bi], self.q_norm, self.rms_norm_eps), cos, sin))
                    kr.append(_rope(_rms_1p(k_raw[bi], self.k_norm, self.rms_norm_eps), cos, sin))
                qn, kn = torch.stack(qr).half(), torch.stack(kr).half()
            o = attn_dispatch(
                q = qn, k = kn, v = v.half(),
                cache = layer, block_table = block_table,
                cache_seqlens = get_for_device(params, "cache_seqlens", self.device),
                causal = True, sm_scale = hd ** -0.5,
            )
            self.last_selection = None
            o = o.reshape(b, s, nq * hd).float() * torch.sigmoid(gate)
            return self.o_proj.forward(o.half(), params, out_dtype = out_dtype or self.out_dtype)

        # (Fusing q/k norm + RoPE here as on the dense path measured no gain: 2026-12-08)
        q = _rms_1p(q_raw, self.q_norm, self.rms_norm_eps)
        k = _rms_1p(k_raw, self.k_norm, self.rms_norm_eps)
        q_idx = _rms_1p(qk[..., :nI * dI].view(b, s, nI, dI), self.idx_q_norm, self.rms_norm_eps)
        outs, selections = [], []
        rep = nq // nkv
        for bi in range(b):
            p0 = past[bi]
            qpos = torch.arange(p0, p0 + s, device = x.device)
            cos, sin = self._cos_sin(qpos)
            qb, kb = _rope(q[bi], cos, sin), _rope(k[bi], cos, sin)               # (s, h, hd)
            # K/V are kept in fp16, as the cache stores them, on both paths
            kb, vb = kb.half(), v[bi].half()
            qib = _rope(q_idx[bi], cos, sin)
            if layer is not None:
                self._write_cache(layer, block_table[bi], p0, s, k_idx[bi], kb, vb)
                N = p0 + s
                # Single-token decode past the budget: select from the pooled-key plane and
                # attend over only the selected groups' rows plus the unfinished tail group
                # (k_sel * g + g gathered rows, tail rows past the query masked). Same token set
                # as the mask path. EXL3_QWEN4_QSA_POOL=0 keeps the mask path (override).
                if (s == 1 and N > self.index_budget
                        and os.environ.get("EXL3_QWEN4_QSA_POOL", "1") != "0"):
                    top_s, top_i, complete = self._select_groups(layer, block_table[bi], qib, qpos, N)
                    g = self.compress_ratio
                    ar = torch.arange(g, device = x.device)
                    tok_sel = (top_i[0].unsqueeze(1) * g + ar).flatten()
                    ok_sel = (top_s[0] > float("-inf")).unsqueeze(1).expand(-1, g).flatten()
                    tail = complete[0] * g + ar
                    idx = torch.cat([tok_sel, tail.clamp(max = N - 1)])
                    ok = torch.cat([ok_sel, tail <= qpos[0]])
                    rows_p = block_table[bi, idx // PAGE_SIZE].long()
                    rows_o = idx % PAGE_SIZE
                    kh = layer.k[rows_p, rows_o].float().transpose(0, 1)          # (nkv, S, hd)
                    vh = layer.v[rows_p, rows_o].float().transpose(0, 1)
                    qh = qb.transpose(0, 1).reshape(nkv, rep, hd)
                    scores = torch.matmul(qh, kh.transpose(-1, -2)) * hd ** -0.5  # (nkv, rep, S)
                    scores = scores.masked_fill(~ok.view(1, 1, -1), float("-inf"))
                    o = torch.matmul(torch.softmax(scores, dim = -1), vh)         # (nkv, rep, hd)
                    outs.append(o.reshape(1, nq * hd))
                    if self.record_selection:
                        sel = torch.zeros((1, N), dtype = torch.bool, device = x.device)
                        sel[0, idx[ok]] = True
                        selections.append(sel)
                    continue
                allpos = torch.arange(p0 + s, device = x.device)
                apages = block_table[bi, allpos // PAGE_SIZE].long()
                aoffs = allpos % PAGE_SIZE
                k_all, v_all, ki_all = layer.k[apages, aoffs], layer.v[apages, aoffs], layer.k_idx[apages, aoffs]
            else:
                k_all, v_all, ki_all = kb, vb, k_idx[bi]
            allowed = self.selection(qib, ki_all, qpos)                          # (s, N)
            selections.append(allowed)
            # GQA without repeating K/V: the `rep` query heads that share a KV head are stacked
            # along the row dim, one matmul per KV head (head h uses KV head h // rep)
            qh = qb.transpose(0, 1).reshape(nkv, rep * s, hd)                    # (nkv, rep*s, hd)
            kh = k_all.float().transpose(0, 1)                                   # (nkv, N, hd)
            vh = v_all.float().transpose(0, 1)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) * hd ** -0.5         # (nkv, rep*s, N)
            scores = scores.view(nkv, rep, s, -1).masked_fill(~allowed.view(1, 1, s, -1), float("-inf"))
            o = torch.matmul(torch.softmax(scores.view(nkv, rep * s, -1), dim = -1), vh)
            outs.append(o.view(nq, s, hd).transpose(0, 1).reshape(s, nq * hd))
        self.last_selection = selections
        o = torch.stack(outs) * torch.sigmoid(gate)
        return self.o_proj.forward(o.half(), params, out_dtype = out_dtype or self.out_dtype)
