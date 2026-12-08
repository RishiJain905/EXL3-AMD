"""Runtime modules for Inkling-2-Mini (Inkling2LoopForConditionalGeneration).

Implements:
  - Inkling2State / Inkling2LayerState: recurrent conv (4 short-conv states with
    speculative verify rollback) + power-of-two sliding-window KV ring buffer.
  - Inkling2EmbedNorm: embedding RMSNorm + cross-pass message queries + loop state init.
  - Inkling2Attention: Q/K/V/R/gate/sink projections, L2-clip + log-scaling, static/dynamic
    short causal convolutions, value RMSNorm, Triton attention (uncached, SWA ring, and
    paged FP16/quantized global KV), and gated output projection.
  - Inkling2DecoderLayer: block attention residuals, cross-pass message retrieval + rank-64
    message gates (passes 1 & 2), attention + sconv, BlockSparseMLP (softcapped SwiGLU) + sconv.
  - Inkling2FinalNorm: final block attention residual + final RMSNorm + DSpark tap 48 export.
"""

from __future__ import annotations

import math
import os
from typing_extensions import override
import torch
import torch.nn.functional as F

from ..module import Module
from ..linear import Linear
from ..rmsnorm import RMSNorm
from ..block_sparse_mlp import BlockSparseMLP
from ..attention_fn.inkling2_triton import (
    inkling2_attn_nocache,
    inkling2_attn_swa_ring,
    inkling2_attn_paged_global,
    _hip_attn_enabled,
    _hip_fused_rel_mode,
    _sparse_prefill_enabled,
)
from ...cache import Cache
from ...ext import exllamav3_ext as ext
from ...model.config import Config
from ...util.tensor import get_for_device


SWA_RING_SIZE = 2048  # Power-of-2 ring buffer >= sliding_window (1024) + rollback/chunk margin


def _use_fused_ops() -> bool:
    return os.environ.get("EXL3_INKLING2_FUSED_OPS", "1").strip() != "0"


def _use_fused_qkv() -> bool:
    return os.environ.get("EXL3_INKLING2_FUSED_QKV", "1").strip() != "0"


def _fused_qkv_min_rows() -> int:
    raw = os.environ.get("EXL3_INKLING2_FUSED_QKV_MIN_ROWS", "").strip()
    if raw:
        return max(1, int(raw))
    return 256


def _can_batch_exl3_linears(linears: tuple[Linear, ...], params: dict, rows: int) -> bool:
    if rows < 64 or "capture" in params or "ovr" in params:
        return False
    first_in = None
    first_k = None
    first_mcg = None
    first_mul1 = None
    for lin in linears:
        if (
            lin.lora_a_tensors
            or lin.pre_scale != 1.0
            or lin.post_scale != 1.0
            or lin.softcap != 0.0
            or lin.trim_padded_out
            or lin.in_features != lin.in_features_unpadded
            or lin.out_features != lin.out_features_unpadded
        ):
            return False
        inner = lin.inner
        if (
            inner is None
            or getattr(inner, "quant_type", None) != "exl3"
            or inner.bias is not None
            or inner.in_features % 128 != 0
            or inner.out_features % 128 != 0
            or getattr(inner.config.infer_params, "no_reconstruct", False)
        ):
            return False
        if first_in is None:
            first_in = inner.in_features
            first_k = inner.K
            first_mcg = inner.mcg
            first_mul1 = inner.mul1
        elif (
            inner.in_features != first_in
            or inner.K != first_k
            or inner.mcg != first_mcg
            or inner.mul1 != first_mul1
        ):
            return False
    return True


def _run_batched_exl3_hgemm(x: torch.Tensor, linears: tuple[Linear, ...]) -> torch.Tensor:
    inners = [lin.inner for lin in linears]
    first = inners[0]
    rows = x.numel() // first.in_features
    total_n = sum(inn.out_features for inn in inners)
    w_cat = ext.inkling2_reconstruct_had_multi(
        [inn.trellis for inn in inners],
        [inn.suh for inn in inners],
        [inn.svh for inn in inners],
        first.K,
        first.mcg,
        first.mul1,
    )
    y_cat = torch.empty((rows, total_n), dtype=torch.half, device=x.device)
    ext.hgemm(x.view(rows, first.in_features), w_cat, y_cat)
    del w_cat
    return y_cat.view(*x.shape[:-1], total_n)


def _use_fused_rel(q_len: int) -> bool:
    mode = os.environ.get("EXL3_INKLING2_FUSED_REL", "1").strip().lower()
    if mode in ("0", "false", "off", "no"):
        return False
    if mode in ("all", "force", "always"):
        return True
    # Measured on gfx1101: on-the-fly r @ rel_proj_h wins on decode/verify (q_len <= 16:
    # eliminates 48 BLAS launches, 1.12x-1.35x faster SWA), while prefill (q_len > 16)
    # is faster with rocBLAS-materialized rel_logits in L3 cache.
    return q_len <= 16


def _unweighted_rmsnorm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _block_attn_res(
    blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
    norm_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Block attention residual over [*blocks, partial] -> (B, T, Q, H).

    Returns fp32 when norm_w is None, or fp16 with trailing RMSNorm when norm_w is provided.
    """
    if (
        _use_fused_ops()
        and partial.is_cuda
        and len(blocks) <= 15
        and hasattr(ext, "inkling2_block_attn_res")
    ):
        return ext.inkling2_block_attn_res(blocks, partial, query, eps, norm_w)

    if blocks:
        stacked = torch.stack([*blocks, partial], dim=-2).float()
    else:
        stacked = partial.float().unsqueeze(-2)
    normed = stacked * torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    q = query.float()
    if q.ndim == 1:
        q = q.unsqueeze(0)
    scale = normed.shape[-1] ** -0.5
    # normed: (B, T, S, H), q.T: (H, Q) -> logits: (B, T, S, Q)
    logits = torch.matmul(normed, q.T) * scale
    weights = torch.softmax(logits, dim=-2)
    # weights.transpose(-1, -2): (B, T, Q, S) @ normed: (B, T, S, H) -> (B, T, Q, H)
    out = torch.matmul(weights.transpose(-1, -2), normed)
    if norm_w is not None:
        nw = norm_w.float()
        if nw.ndim == 2:
            nw = nw.view(*([1] * (out.ndim - 2)), nw.shape[0], nw.shape[1])
        out = (_unweighted_rmsnorm_f32(out, eps) * nw).to(torch.half)
    return out


def _l2_clip(
    x: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    log_scale_tau: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        _use_fused_ops()
        and x.is_cuda
        and x.ndim == 4
        and hasattr(ext, "inkling2_l2_clip")
    ):
        return ext.inkling2_l2_clip(x, threshold, scale, log_scale_tau)

    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    xf = xf * (threshold / (norm + 1e-6)).clamp(max=1.0)
    if log_scale_tau is not None:
        xf = xf * log_scale_tau
    return xf.to(torch.half)


def _static_sconv(
    x: torch.Tensor,
    weight_c_k: torch.Tensor,
    conv_buf: torch.Tensor | None,
    slots: torch.Tensor | None,
    save_history: bool,
    inv_scale: float,
    out_fp16: bool = False,
    residual_add: torch.Tensor | None = None,
) -> torch.Tensor:
    """Static depthwise causal short convolution (kernel_size=4) in fp32 with residual."""
    if (
        _use_fused_ops()
        and x.is_cuda
        and weight_c_k.shape[-1] <= 8
        and hasattr(ext, "inkling2_static_sconv")
    ):
        if residual_add is None:
            return ext.inkling2_static_sconv(
                x, weight_c_k, conv_buf, slots, save_history, inv_scale, out_fp16
            )
        if hasattr(ext, "inkling2_qr_l2_clip"):
            return ext.inkling2_static_sconv(
                x, weight_c_k, conv_buf, slots, save_history, inv_scale, out_fp16, residual_add
            )
        res = ext.inkling2_static_sconv(
            x, weight_c_k, conv_buf, slots, save_history, inv_scale, False
        )
        res = res + residual_add.float()
        return res.to(torch.half) if out_fp16 else res

    bsz, seqlen, dim = x.shape
    xf = x.float()
    residual = xf
    x_ct = xf.transpose(1, 2)  # (B, C, T)
    k = weight_c_k.shape[-1]
    state_len = k - 1

    if conv_buf is None or slots is None:
        full = F.pad(x_ct, (state_len, 0))
    else:
        prev = conv_buf.index_select(0, slots)[:, :, :state_len]  # (B, C, 3)
        full = torch.cat((prev, x_ct), dim=-1)  # (B, C, 3 + T)
        new_tail = full[:, :, -state_len:]
        if save_history and seqlen > 1 and conv_buf.shape[-1] >= state_len + seqlen - 1:
            hist_w = state_len + seqlen - 1
            hist_slice = full[:, :, -hist_w:]
            conv_buf[slots, :, -hist_w:] = hist_slice
        conv_buf[slots, :, :state_len] = new_tail

    if seqlen == 1:
        # full: (B, C, 4), weight_c_k: (C, 4)
        out = (full * weight_c_k.unsqueeze(0)).sum(dim=-1, keepdim=True).transpose(1, 2)
    else:
        out = F.conv1d(full, weight_c_k.unsqueeze(1), padding=0, groups=dim).transpose(1, 2)

    res = (out + residual) * inv_scale
    if residual_add is not None:
        res = res + residual_add.float()
    return res.to(torch.half) if out_fp16 else res


def _dynamic_sconv(
    x: torch.Tensor,
    dyn_input: torch.Tensor,
    static_w_hdk: torch.Tensor,
    weight_proj: torch.Tensor,
    num_heads: int,
    conv_buf: torch.Tensor | None,
    slots: torch.Tensor | None,
    save_history: bool,
    inv_scale: float,
) -> torch.Tensor:
    """Dynamic per-token per-KV-head causal short convolution (kernel_size=4) in fp32."""
    bsz, seqlen, dim = x.shape
    k = static_w_hdk.shape[-1]

    if (
        _use_fused_ops()
        and x.is_cuda
        and k <= 8
        and hasattr(ext, "inkling2_dynamic_sconv")
    ):
        if bsz * seqlen <= 16 and dyn_input.is_cuda and hasattr(ext, "inkling2_small_linear_f32"):
            dyn_w = ext.inkling2_small_linear_f32(dyn_input, weight_proj)
        else:
            dyn_w = F.linear(dyn_input.to(weight_proj.dtype), weight_proj).float()
        return ext.inkling2_dynamic_sconv(
            x, dyn_w, static_w_hdk, conv_buf, slots, save_history, inv_scale, False
        )

    state_len = k - 1
    head_dim = dim // num_heads

    dyn_w = F.linear(dyn_input.to(weight_proj.dtype), weight_proj).float()
    dyn_w = dyn_w.view(bsz, seqlen, num_heads, 1, k)
    weights = static_w_hdk.unsqueeze(0).unsqueeze(0) + dyn_w  # (B, T, H, D, K)

    xf = x.float()
    residual = xf
    x_ct = xf.transpose(1, 2)  # (B, C, T)

    if conv_buf is None or slots is None:
        full = F.pad(x_ct, (state_len, 0))
    else:
        prev = conv_buf.index_select(0, slots)[:, :, :state_len]
        full = torch.cat((prev, x_ct), dim=-1)
        new_tail = full[:, :, -state_len:]
        if save_history and seqlen > 1 and conv_buf.shape[-1] >= state_len + seqlen - 1:
            hist_w = state_len + seqlen - 1
            hist_slice = full[:, :, -hist_w:]
            conv_buf[slots, :, -hist_w:] = hist_slice
        conv_buf[slots, :, :state_len] = new_tail

    # windows[..., lag] = token `lag` steps back (lag 0 = current, lag 3 = t-3)
    windows = full.unfold(-1, k, 1).flip(-1).transpose(1, 2)
    windows = windows.reshape(bsz, seqlen, num_heads, head_dim, k)
    out = (windows * weights).sum(dim=-1).reshape(bsz, seqlen, dim)
    return (out + residual) * inv_scale


class Inkling2State:
    """Per-sequence recurrent state handle covering all 48 logical Inkling2 visits."""

    exported = False

    def __init__(
        self,
        cache: Cache,
        slot: int,
        position: int,
        clear: bool = True,
        stashed: dict | None = None,
        test_state: bool = False,
    ):
        assert test_state or position == 0 or stashed is not None, (
            "State must be new, restored from checkpoint or marked as a test state."
        )
        self.slot = slot
        self.position = position
        self.cache = cache
        self.last_history = 0

        if clear and stashed is None:
            for layer_state in self.cache.get_all_recurrent_layers().values():
                layer_state.clear(slot)

        if stashed is not None:
            self.unstash(stashed)

        self.checkpoint_size = sum(
            layer_state.get_checkpoint_size()
            for layer_state in self.cache.get_all_recurrent_layers().values()
        )

    def free(self):
        self.cache.release_state(self)

    def rewind(self, num_tokens: int):
        assert num_tokens <= self.last_history, (
            f"Inkling2State rewind({num_tokens}) exceeds recorded history ({self.last_history})"
        )
        for layer_state in self.cache.get_all_recurrent_layers().values():
            layer_state.rewind(self.slot, self.last_history, num_tokens)
        self.position -= num_tokens
        self.last_history = 0

    def rollback_capacity(self):
        return 0

    def stash(self):
        stashed = {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size,
        }
        for k, layer_state in self.cache.get_all_recurrent_layers().items():
            stashed[k] = layer_state.stash(self.slot, self.position)
        return stashed

    def unstash(self, stashed: dict):
        assert self.position == stashed["position"]
        for k, layer_state in self.cache.get_all_recurrent_layers().items():
            layer_state.unstash(self.slot, stashed[k], self.position)

    def post_advance(self):
        pass

    def reset(self):
        self.position = 0
        self.last_history = 0
        for layer_state in self.cache.get_all_recurrent_layers().values():
            layer_state.clear(self.slot)


class Inkling2LayerState:
    """Recurrent conv buffers (k, v, attn, mlp) + optional SWA ring buffer for one logical visit."""

    def __init__(
        self,
        module: Inkling2DecoderLayer,
        max_batch_size: int,
        max_history: int,
        cache_id: int,
    ):
        self.module = module
        self.max_batch_size = max_batch_size
        self.max_history = max_history
        self.cache_id = cache_id
        self.device = None

        self.state_len = module.conv_kernel_size - 1
        hist_w = self.state_len + max_history
        kv_dim = module.attn.num_kv_heads * module.attn.head_dim
        h_dim = module.hidden_size

        self.conv_k = torch.empty((max_batch_size, kv_dim, hist_w), dtype=torch.float32, device="meta")
        self.conv_v = torch.empty((max_batch_size, kv_dim, hist_w), dtype=torch.float32, device="meta")
        self.conv_attn = torch.empty((max_batch_size, h_dim, hist_w), dtype=torch.float32, device="meta")
        self.conv_mlp = torch.empty((max_batch_size, h_dim, hist_w), dtype=torch.float32, device="meta")

        self.is_local = module.is_local
        if self.is_local:
            self.k_ring = torch.empty(
                (max_batch_size, SWA_RING_SIZE, module.attn.num_kv_heads, module.attn.head_dim),
                dtype=torch.half,
                device="meta",
            )
            self.v_ring = torch.empty(
                (max_batch_size, SWA_RING_SIZE, module.attn.num_kv_heads, module.attn.head_dim),
                dtype=torch.half,
                device="meta",
            )
        else:
            self.k_ring = None
            self.v_ring = None

    def get_checkpoint_size(self):
        kv_dim = self.module.attn.num_kv_heads * self.module.attn.head_dim
        h_dim = self.module.hidden_size
        conv_bytes = (2 * kv_dim + 2 * h_dim) * self.state_len * 4
        if self.is_local:
            swa_bytes = 2 * self.module.attn.sliding_window * kv_dim * 2
        else:
            swa_bytes = 0
        return conv_bytes + swa_bytes

    def storage_size(self):
        tensors = [self.conv_k, self.conv_v, self.conv_attn, self.conv_mlp]
        if self.is_local:
            tensors += [self.k_ring, self.v_ring]
        return sum(t.numel() * t.element_size() for t in tensors)

    def alloc(self, device):
        self.device = device
        self.conv_k = torch.zeros_like(self.conv_k, device=device)
        self.conv_v = torch.zeros_like(self.conv_v, device=device)
        self.conv_attn = torch.zeros_like(self.conv_attn, device=device)
        self.conv_mlp = torch.zeros_like(self.conv_mlp, device=device)
        if self.is_local:
            self.k_ring = torch.zeros_like(self.k_ring, device=device)
            self.v_ring = torch.zeros_like(self.v_ring, device=device)

    def free(self):
        self.device = None
        self.conv_k = torch.empty_like(self.conv_k, device="meta")
        self.conv_v = torch.empty_like(self.conv_v, device="meta")
        self.conv_attn = torch.empty_like(self.conv_attn, device="meta")
        self.conv_mlp = torch.empty_like(self.conv_mlp, device="meta")
        if self.is_local:
            self.k_ring = torch.empty_like(self.k_ring, device="meta")
            self.v_ring = torch.empty_like(self.v_ring, device="meta")

    def clear(self, idx: int):
        if self.device is None:
            return
        self.conv_k[idx].zero_()
        self.conv_v[idx].zero_()
        self.conv_attn[idx].zero_()
        self.conv_mlp[idx].zero_()
        if self.is_local:
            self.k_ring[idx].zero_()
            self.v_ring[idx].zero_()

    def rewind(self, slot: int, last_history: int, num_tokens: int):
        if num_tokens <= 0 or last_history <= 0:
            return
        s = self.state_len
        for buf in (self.conv_k, self.conv_v, self.conv_attn, self.conv_mlp):
            p = buf.shape[-1] - num_tokens
            rewound = buf[slot, :, p - s : p].clone()
            buf[slot, :, :s].copy_(rewound)

    def stash(self, slot: int, position: int = 0):
        s = self.state_len
        data = {
            "conv_k": self.conv_k[slot, :, :s].cpu(),
            "conv_v": self.conv_v[slot, :, :s].cpu(),
            "conv_attn": self.conv_attn[slot, :, :s].cpu(),
            "conv_mlp": self.conv_mlp[slot, :, :s].cpu(),
        }
        if self.is_local:
            w = min(position, self.module.attn.sliding_window)
            if w > 0:
                idx = (torch.arange(position - w, position, device=self.device) & (SWA_RING_SIZE - 1))
                data["k_ring"] = self.k_ring[slot].index_select(0, idx).cpu()
                data["v_ring"] = self.v_ring[slot].index_select(0, idx).cpu()
            else:
                data["k_ring"] = None
                data["v_ring"] = None
        return data

    def unstash(self, slot: int, stashed: dict, position: int = 0):
        s = self.state_len
        self.conv_k[slot, :, :s].copy_(stashed["conv_k"])
        self.conv_v[slot, :, :s].copy_(stashed["conv_v"])
        self.conv_attn[slot, :, :s].copy_(stashed["conv_attn"])
        self.conv_mlp[slot, :, :s].copy_(stashed["conv_mlp"])
        if self.is_local and stashed.get("k_ring") is not None:
            k_cpu = stashed["k_ring"]
            v_cpu = stashed["v_ring"]
            w = k_cpu.shape[0]
            idx = (torch.arange(position - w, position, device=self.device) & (SWA_RING_SIZE - 1))
            self.k_ring[slot].index_copy_(0, idx, k_cpu.to(self.device))
            self.v_ring[slot].index_copy_(0, idx, v_cpu.to(self.device))


class Inkling2EmbedNorm(Module):
    """Applies embed_norm, owns cross-pass message queries, and initializes per-forward loop state."""

    def __init__(self, config: Config, key: str, hidden_size: int, rms_norm_eps: float, prefix: str = "model.llm"):
        super().__init__(config, key, None)
        self.module_name = "Inkling2EmbedNorm"
        self.hidden_size = hidden_size
        self.embed_norm = RMSNorm(config, f"{prefix}.embed_norm", rms_norm_eps, out_dtype=torch.half)
        self.register_submodule(self.embed_norm)
        self.key_msg_q = f"{prefix}.middle_cycle_cross_pass_queries"
        self.key_msg_kv_q = f"{prefix}.middle_cycle_cross_pass_kv_queries"
        self.raw_msg_q: torch.Tensor | None = None
        self.raw_msg_kv_q: torch.Tensor | None = None
        self.merged_msg_queries: torch.Tensor | None = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.device = device
        self.raw_msg_q = self.config.stc.get_tensor(
            self.key_msg_q, device, float2half=False, allow_bf16=True, no_defer=True
        ).float()
        self.raw_msg_kv_q = self.config.stc.get_tensor(
            self.key_msg_kv_q, device, float2half=False, allow_bf16=True, no_defer=True
        ).float()
        # (num_loop_layers, 2, H): [query, mlp] and [key, value] -> (num_loop_layers, 4, H): [q, k, v, mlp]
        q_mlp = self.raw_msg_q.unflatten(0, (-1, 2))
        kv = self.raw_msg_kv_q.unflatten(0, (-1, 2))
        self.merged_msg_queries = torch.cat((q_mlp[:, :1], kv, q_mlp[:, 1:]), dim=1).contiguous()

    @override
    def unload(self):
        self.raw_msg_q = None
        self.raw_msg_kv_q = None
        self.merged_msg_queries = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.raw_msg_q is not None:
            t[self.key_msg_q] = self.raw_msg_q.contiguous()
        if self.raw_msg_kv_q is not None:
            t[self.key_msg_kv_q] = self.raw_msg_kv_q.contiguous()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        x = self.embed_norm.forward(x, params, out_dtype=torch.half)
        params["inkling_block_states"] = []
        params["inkling_pre_loop"] = None
        params["inkling_prev_pass"] = None
        params["inkling_visit"] = 0
        params["inkling_msg_queries"] = self.merged_msg_queries
        params.pop("inkling_tau", None)
        return x


class Inkling2MessageGate(Module):
    """Rank-64 cross-pass message gate: (1 - tanh(forget)) * h + tanh(gain) * msg."""

    def __init__(self, config: Config, key: str, hidden_size: int, gate_rank: int, rms_norm_eps: float):
        super().__init__(config, key, None)
        self.module_name = "Inkling2MessageGate"
        self.hidden_size = hidden_size
        self.gate_rank = gate_rank
        self.rms_norm_eps = rms_norm_eps
        self.key_down = f"{key}.down_weight"
        self.key_forget = f"{key}.forget_weight"
        self.key_gain = f"{key}.gain_weight"
        self.down_w: torch.Tensor | None = None
        self.forget_w: torch.Tensor | None = None
        self.gain_w: torch.Tensor | None = None
        self._fg_w: torch.Tensor | None = None

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        self.down_w = self.config.stc.get_tensor(
            self.key_down, device, float2half=False, allow_bf16=True, no_defer=True
        ).contiguous()
        fw = self.config.stc.get_tensor(
            self.key_forget, device, float2half=False, allow_bf16=True, no_defer=True
        )
        gw = self.config.stc.get_tensor(
            self.key_gain, device, float2half=False, allow_bf16=True, no_defer=True
        )
        if gw.dtype != fw.dtype:
            gw = gw.to(fw.dtype)
        # Pack [forget_w; gain_w] into one contiguous tensor (zero extra VRAM) so
        # prefill runs a single GEMM in inkling2_message_gate_mix.
        self._fg_w = torch.cat((fw, gw), dim=0).contiguous()
        h_dim = fw.shape[0]
        self.forget_w = self._fg_w[:h_dim]
        self.gain_w = self._fg_w[h_dim:]

    @override
    def unload(self):
        self.down_w = None
        self.forget_w = None
        self.gain_w = None
        self._fg_w = None
        self.device = None

    @override
    def get_tensors(self):
        t = {}
        if self.down_w is not None:
            t[self.key_down] = self.down_w.contiguous()
        if self.forget_w is not None:
            t[self.key_forget] = self.forget_w.contiguous()
        if self.gain_w is not None:
            t[self.key_gain] = self.gain_w.contiguous()
        return t

    def mix(
        self,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        norm_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _use_fused_ops()
            and hidden_states.is_cuda
            and hasattr(ext, "inkling2_message_gate_mix")
        ):
            return ext.inkling2_message_gate_mix(
                hidden_states,
                message,
                self.down_w,
                self.forget_w,
                self.gain_w,
                self.rms_norm_eps,
                norm_w,
            )

        hf = hidden_states.float()
        mf = message.float()
        nh = _unweighted_rmsnorm_f32(hf, self.rms_norm_eps)
        nm = _unweighted_rmsnorm_f32(mf, self.rms_norm_eps)
        cat = torch.cat((nh, nm), dim=-1)
        g = F.linear(cat.to(self.down_w.dtype), self.down_w).float()
        forget = torch.tanh(F.linear(g, self.forget_w.float()))
        gain = torch.tanh(F.linear(g, self.gain_w.float()))
        out = (1.0 - forget) * hf + gain * mf
        if norm_w is not None:
            out = (_unweighted_rmsnorm_f32(out, self.rms_norm_eps) * norm_w.float()).to(torch.half)
        return out

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        raise NotImplementedError("Use Inkling2MessageGate.mix(hidden_states, message)")


class Inkling2Attention(Module):
    """Inkling-2 attention: Q/K/V/R/gate/sink + L2-clip/log-scale + sconv + rel-bias Triton attn."""

    def __init__(
        self,
        config: Config,
        key: str,
        layer_idx: int,
        is_local: bool,
        separate_qkv_qmap: bool,
        select_hq_bits: int = 2,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2Attention"
        self.layer_idx = layer_idx
        self.is_local = is_local
        self.hidden_size = config.hidden_size
        self.num_q_heads = config.swa_num_q_heads if is_local else config.num_q_heads
        self.num_kv_heads = config.swa_num_kv_heads if is_local else config.num_kv_heads
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        self.d_rel = config.d_rel
        self.sliding_window = config.sliding_window_size if is_local else -1
        self.rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.log_scaling_n_floor = config.log_scaling_n_floor
        self.log_scaling_alpha = config.log_scaling_alpha
        self.qk_l2_clip = config.qk_l2_clip_threshold
        self.rel_l2_clip = config.rel_l2_clip_threshold
        self.rms_norm_eps = config.rms_norm_eps
        self.conv_kernel_size = config.sconv_kernel_size
        self.sm_scale = self.head_dim ** -0.5

        if not is_local:
            self.caps.update({"kv_cache": True})
            self.cache_layers = []

        q_qmap = "block.attn.q"
        k_qmap = "block.attn.k" if separate_qkv_qmap else q_qmap
        v_qmap = "block.attn.v" if separate_qkv_qmap else q_qmap
        o_qmap = "block.attn.o"

        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        r_dim = self.num_q_heads * self.d_rel

        self.wq_du = Linear(
            config, f"{key}.wq_du", self.hidden_size, q_dim,
            qmap=q_qmap, out_dtype=torch.half, select_hq_bits=select_hq_bits, qgroup=f"{key}.qkv",
        )
        self.wk_dv = Linear(
            config, f"{key}.wk_dv", self.hidden_size, kv_dim,
            qmap=k_qmap, out_dtype=torch.half, select_hq_bits=select_hq_bits, qgroup=f"{key}.qkv",
        )
        self.wv_dv = Linear(
            config, f"{key}.wv_dv", self.hidden_size, kv_dim,
            qmap=v_qmap, out_dtype=torch.half, select_hq_bits=select_hq_bits, qgroup=f"{key}.qkv",
        )
        self.wr_du = Linear(
            config, f"{key}.wr_du", self.hidden_size, r_dim,
            qmap=q_qmap, out_dtype=torch.half, select_hq_bits=select_hq_bits, qgroup=f"{key}.qkv",
        )
        self.gate_attn = Linear(
            config, f"{key}.gate_attn", self.hidden_size, q_dim,
            qmap=q_qmap, out_dtype=torch.half, select_hq_bits=select_hq_bits, qgroup=f"{key}.qkv",
        )
        self.wo_ud = Linear(
            config, f"{key}.wo_ud", q_dim, self.hidden_size,
            qmap=o_qmap, out_dtype=torch.float, select_hq_bits=select_hq_bits, qgroup=f"{key}.o",
        )
        self.attn_sink_proj = Linear(
            config, f"{key}.attn_sink_proj", self.hidden_size, self.num_q_heads,
            qmap=None, pad_to=1, out_dtype=torch.float,
        )
        for m in (self.wq_du, self.wk_dv, self.wv_dv, self.wr_du, self.gate_attn, self.wo_ud, self.attn_sink_proj):
            self.register_submodule(m)

        self.key_q_scale = f"{key}.q_l2_clip.scale"
        self.key_rel_scale = f"{key}.rel_l2_clip.scale"
        self.key_rel_proj = f"{key}.rel_logits_proj.proj"

        self.q_scale: torch.Tensor | None = None
        self.rel_scale: torch.Tensor | None = None
        self.rel_proj: torch.Tensor | None = None
        self.rel_proj_h: torch.Tensor | None = None
        self.rel_proj_h_t: torch.Tensor | None = None

        if is_local:
            self.key_k_sconv = f"{key}.k_sconv.weight"
            self.key_v_sconv = f"{key}.v_sconv.weight"
            self.k_sconv_raw: torch.Tensor | None = None
            self.v_sconv_raw: torch.Tensor | None = None
            self.k_sconv_w: torch.Tensor | None = None
            self.v_sconv_w: torch.Tensor | None = None
            self.sconv_inv_scale = 1.0 / math.sqrt(self.conv_kernel_size + 1)
        else:
            self.key_k_static = f"{key}.k_sconv.static_w"
            self.key_k_proj = f"{key}.k_sconv.weight_proj"
            self.key_v_static = f"{key}.v_sconv.static_w"
            self.key_v_proj = f"{key}.v_sconv.weight_proj"
            self.k_static_raw: torch.Tensor | None = None
            self.v_static_raw: torch.Tensor | None = None
            self.k_static_hdk: torch.Tensor | None = None
            self.v_static_hdk: torch.Tensor | None = None
            self.k_wproj: torch.Tensor | None = None
            self.v_wproj: torch.Tensor | None = None
            self.sconv_inv_scale = 1.0 / math.sqrt(2 * self.conv_kernel_size + 1)

    @override
    def optimizer_targets(self):
        return [
            [self.wq_du.key, self.wk_dv.key, self.wv_dv.key, self.wr_du.key, self.gate_attn.key],
            [self.wo_ud.key],
        ]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.device = device
        stc = self.config.stc
        self.q_scale = stc.get_tensor(self.key_q_scale, device, float2half=False, allow_bf16=True, no_defer=True)
        self.rel_scale = stc.get_tensor(self.key_rel_scale, device, float2half=False, allow_bf16=True, no_defer=True)
        self.rel_proj = stc.get_tensor(self.key_rel_proj, device, float2half=False, allow_bf16=True, no_defer=True)
        self.rel_proj_h = self.rel_proj.half().contiguous()
        self.rel_proj_h_t = self.rel_proj_h.t().contiguous()
        if not self.is_local:
            for cl in self.cache_layers:
                cl.alloc(device)
        if self.is_local:
            self.k_sconv_raw = stc.get_tensor(self.key_k_sconv, device, float2half=False, allow_bf16=True, no_defer=True)
            self.v_sconv_raw = stc.get_tensor(self.key_v_sconv, device, float2half=False, allow_bf16=True, no_defer=True)
            self.k_sconv_w = self.k_sconv_raw.squeeze(1).float().contiguous()
            self.v_sconv_w = self.v_sconv_raw.squeeze(1).float().contiguous()
        else:
            self.k_static_raw = stc.get_tensor(self.key_k_static, device, float2half=False, allow_bf16=True, no_defer=True)
            self.v_static_raw = stc.get_tensor(self.key_v_static, device, float2half=False, allow_bf16=True, no_defer=True)
            self.k_wproj = stc.get_tensor(self.key_k_proj, device, float2half=False, allow_bf16=True, no_defer=True)
            self.v_wproj = stc.get_tensor(self.key_v_proj, device, float2half=False, allow_bf16=True, no_defer=True)
            self.k_static_hdk = self.k_static_raw.float().T.view(self.num_kv_heads, self.head_dim, self.conv_kernel_size).contiguous()
            self.v_static_hdk = self.v_static_raw.float().T.view(self.num_kv_heads, self.head_dim, self.conv_kernel_size).contiguous()

    @override
    def unload(self):
        self.q_scale = None
        self.rel_scale = None
        self.rel_proj = None
        self.rel_proj_h = None
        self.rel_proj_h_t = None
        if not self.is_local:
            for cl in self.cache_layers:
                cl.free()
        if self.is_local:
            self.k_sconv_raw = None
            self.v_sconv_raw = None
            self.k_sconv_w = None
            self.v_sconv_w = None
        else:
            self.k_static_raw = None
            self.v_static_raw = None
            self.k_static_hdk = None
            self.v_static_hdk = None
            self.k_wproj = None
            self.v_wproj = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.q_scale is not None:
            t[self.key_q_scale] = self.q_scale.contiguous()
        if self.rel_scale is not None:
            t[self.key_rel_scale] = self.rel_scale.contiguous()
        if self.rel_proj is not None:
            t[self.key_rel_proj] = self.rel_proj.contiguous()
        if self.is_local:
            if self.k_sconv_raw is not None:
                t[self.key_k_sconv] = self.k_sconv_raw.contiguous()
            if self.v_sconv_raw is not None:
                t[self.key_v_sconv] = self.v_sconv_raw.contiguous()
        else:
            if self.k_static_raw is not None:
                t[self.key_k_static] = self.k_static_raw.contiguous()
            if self.v_static_raw is not None:
                t[self.key_v_static] = self.v_static_raw.contiguous()
            if self.k_wproj is not None:
                t[self.key_k_proj] = self.k_wproj.contiguous()
            if self.v_wproj is not None:
                t[self.key_v_proj] = self.v_wproj.contiguous()
        return t

    def forward_qkv(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        layer_state: Inkling2LayerState | None,
        slots: torch.Tensor | None,
        params: dict,
    ) -> torch.Tensor:
        bsz, seqlen, _ = q_in.shape
        rows = bsz * seqlen
        save_history = bool(params.get("recurrent_history"))
        use_fused = _use_fused_ops()

        # Track B.2a: Batched 32 KB-LDS multi-matrix EXL3 reconstruct + single rocBLAS HGEMM
        # for prefill QKV+R+Gate projections (zero-copy strided slices into fused downstream ops).
        can_qkv_v3 = (
            use_fused
            and _use_fused_qkv()
            and rows >= _fused_qkv_min_rows()
            and q_in.is_cuda
            and q_in.dtype == torch.half
            and hasattr(ext, "inkling2_reconstruct_had_multi")
        )
        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        r_dim = self.num_q_heads * self.d_rel
        y_qkv_owner = None
        y_kv_owner = None

        if (
            can_qkv_v3
            and self.is_local
            and q_in.data_ptr() == k_in.data_ptr() == v_in.data_ptr()
            and q_in.is_contiguous()
            and _can_batch_exl3_linears(
                (self.wq_du, self.gate_attn, self.wr_du, self.wk_dv, self.wv_dv), params, rows
            )
        ):
            y_qkv_owner = _run_batched_exl3_hgemm(
                q_in, (self.wq_du, self.gate_attn, self.wr_du, self.wk_dv, self.wv_dv)
            )
            q = y_qkv_owner[..., 0:q_dim]
            gate = y_qkv_owner[..., q_dim : 2 * q_dim]
            r = y_qkv_owner[..., 2 * q_dim : 2 * q_dim + r_dim]
            k = y_qkv_owner[..., 2 * q_dim + r_dim : 2 * q_dim + r_dim + kv_dim]
            v = y_qkv_owner[..., 2 * q_dim + r_dim + kv_dim :]
        elif (
            can_qkv_v3
            and q_in.is_contiguous()
            and _can_batch_exl3_linears((self.wq_du, self.gate_attn, self.wr_du), params, rows)
        ):
            y_qkv_owner = _run_batched_exl3_hgemm(q_in, (self.wq_du, self.gate_attn, self.wr_du))
            q = y_qkv_owner[..., 0:q_dim]
            gate = y_qkv_owner[..., q_dim : 2 * q_dim]
            r = y_qkv_owner[..., 2 * q_dim : 2 * q_dim + r_dim]
            if (
                k_in.data_ptr() == v_in.data_ptr()
                and k_in.is_contiguous()
                and k_in.dtype == torch.half
                and _can_batch_exl3_linears((self.wk_dv, self.wv_dv), params, rows)
            ):
                y_kv_owner = _run_batched_exl3_hgemm(k_in, (self.wk_dv, self.wv_dv))
                k = y_kv_owner[..., 0:kv_dim]
                v = y_kv_owner[..., kv_dim:]
            else:
                if (
                    rows >= 512
                    and k_in.is_contiguous()
                    and k_in.dtype == torch.half
                    and _can_batch_exl3_linears((self.wk_dv,), params, rows)
                ):
                    k = _run_batched_exl3_hgemm(k_in, (self.wk_dv,))
                else:
                    k = self.wk_dv.forward(k_in, params, out_dtype=torch.half)
                if (
                    rows >= 512
                    and v_in.is_contiguous()
                    and v_in.dtype == torch.half
                    and _can_batch_exl3_linears((self.wv_dv,), params, rows)
                ):
                    v = _run_batched_exl3_hgemm(v_in, (self.wv_dv,))
                else:
                    v = self.wv_dv.forward(v_in, params, out_dtype=torch.half)
        else:
            q = self.wq_du.forward(q_in, params, out_dtype=torch.half)
            k = self.wk_dv.forward(k_in, params, out_dtype=torch.half)
            v = self.wv_dv.forward(v_in, params, out_dtype=torch.half)
            r = self.wr_du.forward(q_in, params, out_dtype=torch.half)
            gate = self.gate_attn.forward(q_in, params, out_dtype=torch.half)

        # For M > 8 (prefill), FP16 output routes through fast rocBLAS HGEMM instead of
        # FP32 fallback (4.6x faster; Triton/HIP attention loads sinks directly FP16 -> FP32).
        # For M <= 8 (decode/verify), FP32 keeps the narrow_gemm fast path.
        sink_dtype = torch.half if (rows > 8 and use_fused) else torch.float
        sinks = self.attn_sink_proj.forward(q_in, params, out_dtype=sink_dtype)

        # Short causal convolutions on K and V (+ fused K L2-clip & V RMSNorm on local visits)
        conv_k_buf = layer_state.conv_k if layer_state is not None else None
        conv_v_buf = layer_state.conv_v if layer_state is not None else None
        kv_fused = False
        if self.is_local:
            tau = None
            if (
                use_fused
                and k.is_cuda
                and v.is_cuda
                and self.conv_kernel_size <= 8
                and hasattr(ext, "inkling2_local_kv_sconv_norm")
            ):
                k, v = ext.inkling2_local_kv_sconv_norm(
                    k, v, self.k_sconv_w, self.v_sconv_w,
                    conv_k_buf, conv_v_buf, slots, save_history,
                    self.sconv_inv_scale, self.num_kv_heads, self.head_dim,
                    self.qk_l2_clip, self.rms_norm_eps,
                )
                kv_fused = True
            else:
                k = _static_sconv(k, self.k_sconv_w, conv_k_buf, slots, save_history, self.sconv_inv_scale)
                v = _static_sconv(v, self.v_sconv_w, conv_v_buf, slots, save_history, self.sconv_inv_scale)
        else:
            k = _dynamic_sconv(
                k, k_in, self.k_static_hdk, self.k_wproj, self.num_kv_heads,
                conv_k_buf, slots, save_history, self.sconv_inv_scale,
            )
            v = _dynamic_sconv(
                v, v_in, self.v_static_hdk, self.v_wproj, self.num_kv_heads,
                conv_v_buf, slots, save_history, self.sconv_inv_scale,
            )
            # Logarithmic query/relative scaling for full attention layers (cached once per forward)
            tau = params.get("inkling_tau")
            if (
                tau is None
                or tau.device != self.device
                or tau.shape[0] != bsz
                or tau.shape[1] != seqlen
            ):
                cache_seqlens = params.get("cache_seqlens")
                if cache_seqlens is not None:
                    seqlens_dev = get_for_device(params, "cache_seqlens", self.device)
                    pos = seqlens_dev[:, None] + torch.arange(seqlen, device=self.device)[None, :]
                else:
                    pos = torch.arange(seqlen, device=self.device)[None, :].expand(bsz, -1)
                tau = 1.0 + self.log_scaling_alpha * torch.log(
                    ((pos + 1).float() / float(self.log_scaling_n_floor)).clamp(min=1.0)
                )
                tau = tau[:, :, None, None].contiguous()
                params["inkling_tau"] = tau

        # Reshape and apply L2-clip / value RMSNorm
        q_view = q.view(bsz, seqlen, self.num_q_heads, self.head_dim)
        r_view = r.view(bsz, seqlen, self.num_q_heads, self.d_rel)
        if use_fused and q_view.is_cuda and r_view.is_cuda and hasattr(ext, "inkling2_qr_l2_clip"):
            q, r = ext.inkling2_qr_l2_clip(
                q_view, r_view, self.qk_l2_clip, self.rel_l2_clip,
                self.q_scale, self.rel_scale, tau,
            )
        else:
            q = _l2_clip(q_view, self.qk_l2_clip, self.q_scale, tau)
            r = _l2_clip(r_view, self.rel_l2_clip, self.rel_scale, tau)
        del q_view, r_view

        if not kv_fused:
            k = _l2_clip(k.view(bsz, seqlen, self.num_kv_heads, self.head_dim), self.qk_l2_clip)
            v_view = v.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
            if (
                use_fused
                and v_view.is_cuda
                and v_view.is_contiguous()
                and v_view.dtype in (torch.float, torch.half)
                and (self.head_dim % 4 == 0)
                and hasattr(ext, "rms_norm")
            ):
                v_out = torch.empty_like(v_view, dtype=torch.half)
                ext.rms_norm(v_view, None, v_out, self.rms_norm_eps, 0.0, 1.0, False, False)
                v = v_out
            else:
                v = _unweighted_rmsnorm_f32(v_view, self.rms_norm_eps).to(torch.half)

        # Release intermediate KV owner tensor once k/v have been consumed into contiguous FP16
        del y_kv_owner

        # Data-dependent relative position bias:
        #   - Decode/verify (q_len <= 16): on-the-fly r @ rel_proj_h inside Triton.
        #   - Track B.2b Global HIP WMMA prefill: on-the-fly r @ rel_proj_h_t (0% interior
        #     cost, eliminates 8x 48-192 MiB rel_logits allocations & rocBLAS matmuls).
        #   - Track B.2c SWA Ring T > 1024: defer to inkling2_attn_swa_ring so rel_logits is
        #     sub-chunked in <= 1024-token slices (<= 48 MiB peak VRAM, ring-safe).
        cache = params.get("cache")
        hip_frel_mode = _hip_fused_rel_mode()
        hip_attn_geom_ok = r.is_cuda and self.head_dim == 128 and self.d_rel == 16 and self.rel_proj_h is not None
        global_uses_hip = False
        if cache is not None and not self.is_local and seqlen > 16 and hip_attn_geom_ok and hasattr(ext, "inkling2_paged_global_prefill_wmma"):
            if _hip_attn_enabled() or _sparse_prefill_enabled():
                global_uses_hip = True
            else:
                instance = params.get("layer_instance", 0)
                cl_chk = cache.layers.get((self.layer_idx, instance))
                if getattr(cl_chk, "cache_format", None) == "turbo4_qjl":
                    global_uses_hip = True
        defer_rel_global_hip = (
            global_uses_hip
            and hip_frel_mode not in ("0", "false", "off")
        )
        defer_rel_swa_subchunk = (
            cache is not None
            and self.is_local
            and seqlen > 1024
            and r.is_cuda
            and self.rel_proj_h is not None
        )
        defer_rel_swa_hip_frel = (
            cache is not None
            and self.is_local
            and seqlen > 16
            and _hip_attn_enabled()
            and hip_attn_geom_ok
            and hasattr(ext, "inkling2_swa_ring_prefill_wmma")
            and hip_frel_mode in ("1", "true", "on", "yes", "all", "force")
        )
        if (
            (_use_fused_rel(seqlen) and r.is_cuda and self.rel_proj_h is not None)
            or defer_rel_global_hip
            or defer_rel_swa_subchunk
            or defer_rel_swa_hip_frel
        ):
            rel_logits = None
            rel_q_arg = r
            rel_proj_arg = self.rel_proj_h
            rel_proj_t_arg = self.rel_proj_h_t
        else:
            rel_logits = torch.matmul(r, self.rel_proj_h)
            rel_q_arg = None
            rel_proj_arg = None
            rel_proj_t_arg = None

        # Attention dispatch
        if cache is None:
            attn_out = inkling2_attn_nocache(
                q, k, v, rel_logits, sinks,
                scale=self.sm_scale,
                window_left=(self.sliding_window - 1) if self.is_local else -1,
                rel_q=rel_q_arg,
                rel_proj=rel_proj_arg,
            )
        elif self.is_local:
            assert layer_state is not None and slots is not None
            seqlens_dev = get_for_device(params, "cache_seqlens", self.device)
            attn_out = inkling2_attn_swa_ring(
                q, k, v, layer_state.k_ring, layer_state.v_ring,
                rel_logits, sinks, slots, seqlens_dev,
                scale=self.sm_scale,
                window_left=self.sliding_window - 1,
                rel_q=rel_q_arg,
                rel_proj=rel_proj_arg,
                rel_proj_t=rel_proj_t_arg,
            )
        else:
            instance = params.get("layer_instance", 0)
            cache_layer = cache.layers[(self.layer_idx, instance)]
            block_table = get_for_device(params, "block_table", self.device)
            seqlens_dev = get_for_device(params, "cache_seqlens", self.device)
            attn_out = inkling2_attn_paged_global(
                q, k, v, cache_layer, block_table, seqlens_dev,
                rel_logits, sinks,
                scale=self.sm_scale,
                rel_q=rel_q_arg,
                rel_proj=rel_proj_arg,
                rel_proj_t=rel_proj_t_arg,
            )

        # Release rel_logits before output projection
        del rel_logits

        # Gated output projection (supports zero-copy strided gate from batched QKV+R+Gate)
        attn_flat = attn_out.reshape(bsz, seqlen, -1)
        if (
            use_fused
            and attn_flat.is_cuda
            and attn_flat.dtype == torch.half
            and gate.dtype == torch.half
            and attn_flat.is_contiguous()
        ):
            if gate.is_contiguous() and (attn_flat.numel() % 2 == 0) and hasattr(ext, "mul_sigmoid_"):
                ext.mul_sigmoid_(attn_flat, gate)
                gated = attn_flat
            elif gate.stride(-1) == 1 and hasattr(ext, "inkling2_mul_sigmoid_strided_"):
                ext.inkling2_mul_sigmoid_strided_(attn_flat, gate)
                gated = attn_flat
            else:
                gated = (attn_flat.float() * torch.sigmoid(gate.float())).to(torch.half)
        else:
            gated = (attn_flat.float() * torch.sigmoid(gate.float())).to(torch.half)

        del gate, y_qkv_owner

        # Track B.2a: Fast double-buffered 30 KB-LDS transposed-B FP32 WMMA for prefill wo_ud
        if (
            can_qkv_v3
            and gated.is_contiguous()
            and gated.dtype == torch.half
            and hasattr(ext, "inkling2_hgemm_f32_wmma")
            and _can_batch_exl3_linears((self.wo_ud,), params, rows)
        ):
            wo = self.wo_ud.inner
            w_o = ext.inkling2_reconstruct_had_multi(
                [wo.trellis], [wo.suh], [wo.svh], wo.K, wo.mcg, wo.mul1
            )
            out = torch.empty((bsz, seqlen, wo.out_features), dtype=torch.float, device=gated.device)
            ext.inkling2_hgemm_f32_wmma(
                gated.view(rows, wo.in_features),
                w_o,
                out.view(rows, wo.out_features),
            )
            del w_o
            return out

        return self.wo_ud.forward(gated, params, out_dtype=torch.float)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return self.forward_qkv(x, x, x, None, None, params)


class Inkling2DecoderLayer(Module):
    """One physical decoder layer (24 total; layers 6..17 executed 3 times with cross-pass gating)."""

    def __init__(self, config: Config, key: str, layer_idx: int):
        super().__init__(config, key, None)
        self.module_name = "Inkling2DecoderLayer"
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.conv_kernel_size = config.sconv_kernel_size
        self.is_local = layer_idx in config.local_layer_ids
        self.is_loop_layer = config.loop_start <= layer_idx < config.loop_end
        self.is_block_boundary = (layer_idx % config.n_layers_per_attn_res_block) == 0
        self.loop_start = config.loop_start
        self.sconv_inv_scale = 1.0 / math.sqrt(self.conv_kernel_size + 1)

        self.caps.update({"recurrent_cache": True})
        self.layer_state_cls = Inkling2LayerState
        self.recurrent_layers = []

        # Block attention residual query keys (top-level model.llm.attn_res.*)
        self.key_attn_query = f"model.llm.attn_res.attn_queries.{layer_idx - 1}" if layer_idx > 0 else None
        self.key_mlp_query = f"model.llm.attn_res.mlp_queries.{layer_idx}"
        self.attn_query: torch.Tensor | None = None
        self.mlp_query: torch.Tensor | None = None

        # Input layernorms
        if self.is_local:
            self.attn_norm = RMSNorm(config, f"{key}.attn_norm", config.rms_norm_eps, out_dtype=torch.half)
            self.q_input_norm = self.k_input_norm = self.v_input_norm = None
            self.register_submodule(self.attn_norm)
        else:
            self.attn_norm = None
            self.q_input_norm = RMSNorm(config, f"{key}.q_input_norm", config.rms_norm_eps, out_dtype=torch.half)
            self.k_input_norm = RMSNorm(config, f"{key}.k_input_norm", config.rms_norm_eps, out_dtype=torch.half)
            self.v_input_norm = RMSNorm(config, f"{key}.v_input_norm", config.rms_norm_eps, out_dtype=torch.half)
            self.register_submodule(self.q_input_norm)
            self.register_submodule(self.k_input_norm)
            self.register_submodule(self.v_input_norm)

        self.mlp_norm = RMSNorm(config, f"{key}.mlp_norm", config.rms_norm_eps, out_dtype=torch.half)
        self.register_submodule(self.mlp_norm)

        # Cross-pass message gates for loop layers 6..17
        if self.is_loop_layer:
            self.q_gate = Inkling2MessageGate(config, f"{key}.controllers.attn", config.hidden_size, config.loop_gate_rank, config.rms_norm_eps)
            self.k_gate = Inkling2MessageGate(config, f"{key}.controllers.k", config.hidden_size, config.loop_gate_rank, config.rms_norm_eps)
            self.v_gate = Inkling2MessageGate(config, f"{key}.controllers.v", config.hidden_size, config.loop_gate_rank, config.rms_norm_eps)
            self.mlp_gate = Inkling2MessageGate(config, f"{key}.controllers.mlp", config.hidden_size, config.loop_gate_rank, config.rms_norm_eps)
            for g in (self.q_gate, self.k_gate, self.v_gate, self.mlp_gate):
                self.register_submodule(g)
        else:
            self.q_gate = self.k_gate = self.v_gate = self.mlp_gate = None

        # Attention submodule (separate Q/K/V qmaps whenever Q/K/V inputs can differ: full or loop layers)
        self.attn = Inkling2Attention(
            config, f"{key}.attn", layer_idx,
            is_local=self.is_local,
            separate_qkv_qmap=(not self.is_local) or self.is_loop_layer,
            select_hq_bits=2,
        )
        self.register_submodule(self.attn)

        # Sparse MoE MLP (128 experts, top-8, softcapped SwiGLU)
        # Layers 20..23 are originally MXFP8 (higher quantization sensitivity) -> select_hq_bits=1
        self.mlp = BlockSparseMLP(
            config=config,
            key=f"{key}.mlp",
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            key_gate="experts.{expert_idx}.gate_proj",
            key_up="experts.{expert_idx}.up_proj",
            key_down="experts.{expert_idx}.down_proj",
            key_routing_gate="gate",
            key_e_score_bias="gate.bias",
            qmap="block.mlp",
            interm_dtype=torch.half,
            out_dtype=torch.float,
            activation_fn="swiglu_softcap",
            act_limit=config.mlp_gate_softcap,
            act_up_limit=config.mlp_up_softcap,
            router_type="dots",
            routed_scaling_factor=config.route_scale,
        )
        if layer_idx >= 20:
            for exp_m in self.mlp.gates + self.mlp.ups + self.mlp.downs:
                exp_m.select_hq_bits = 1
        self.register_submodule(self.mlp)

        self.key_attn_sconv = f"{key}.attn_sconv.weight"
        self.key_mlp_sconv = f"{key}.mlp_sconv.weight"
        self.attn_sconv_raw: torch.Tensor | None = None
        self.mlp_sconv_raw: torch.Tensor | None = None
        self.attn_sconv_w: torch.Tensor | None = None
        self.mlp_sconv_w: torch.Tensor | None = None
        self.qkv_input_norm_w: torch.Tensor | None = None

    @override
    def optimizer_targets(self):
        return self.attn.optimizer_targets() + self.mlp.optimizer_targets()

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.device = device
        stc = self.config.stc
        if self.key_attn_query is not None:
            self.attn_query = stc.get_tensor(
                self.key_attn_query, device, float2half=False, allow_bf16=True, no_defer=True
            ).float().contiguous()
        self.mlp_query = stc.get_tensor(
            self.key_mlp_query, device, float2half=False, allow_bf16=True, no_defer=True
        ).float().contiguous()
        self.attn_sconv_raw = stc.get_tensor(
            self.key_attn_sconv, device, float2half=False, allow_bf16=True, no_defer=True
        )
        self.mlp_sconv_raw = stc.get_tensor(
            self.key_mlp_sconv, device, float2half=False, allow_bf16=True, no_defer=True
        )
        self.attn_sconv_w = self.attn_sconv_raw.squeeze(1).float().contiguous()
        self.mlp_sconv_w = self.mlp_sconv_raw.squeeze(1).float().contiguous()
        # Do NOT stack q_input_norm/k_input_norm/v_input_norm weights here: RMSNorm.load() uses
        # deferred loading, so their buffers are populated only after end_deferred_load() runs.
        self.qkv_input_norm_w = None
        for rl in self.recurrent_layers:
            rl.alloc(device)

    @override
    def unload(self):
        self.attn_query = None
        self.mlp_query = None
        self.attn_sconv_raw = None
        self.mlp_sconv_raw = None
        self.attn_sconv_w = None
        self.mlp_sconv_w = None
        self.qkv_input_norm_w = None
        for rl in self.recurrent_layers:
            rl.free()
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.key_attn_query is not None and self.attn_query is not None:
            t[self.key_attn_query] = self.attn_query.contiguous()
        if self.mlp_query is not None:
            t[self.key_mlp_query] = self.mlp_query.contiguous()
        if self.attn_sconv_raw is not None:
            t[self.key_attn_sconv] = self.attn_sconv_raw.contiguous()
        if self.mlp_sconv_raw is not None:
            t[self.key_mlp_sconv] = self.mlp_sconv_raw.contiguous()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        instance = params.get("layer_instance", 0)
        visit = params.get("inkling_visit", self.layer_idx)

        # Loop pass transitions at core_start (layer 6)
        if self.layer_idx == self.loop_start and not params.get("inkling_external_loop_state"):
            if instance == 0:
                params["inkling_pre_loop"] = (x, list(params["inkling_block_states"]))
            else:
                pre_h, pre_blocks = params["inkling_pre_loop"]
                prev_blocks = params["inkling_block_states"][len(pre_blocks) + 1 :]
                prev_h = x
                params["inkling_prev_pass"] = (prev_blocks, prev_h)
                x = pre_h
                params["inkling_block_states"] = list(pre_blocks)

        # Export pre-layer hidden state (state.partial) for DSpark target_layer_ids (visits 5, 23, 41)
        export_layers = params.get("export_state_layers")
        if export_layers and visit in export_layers:
            es = params.get("export_states")
            if es is None:
                es = params["export_states"] = []
            es.append(x.half().clamp(-65504.0, 65504.0))

        block_states: list[torch.Tensor] = params["inkling_block_states"]
        block_residual = x

        # Retrieve cross-pass messages on loop passes 1 and 2
        messages = None
        if self.is_loop_layer and instance > 0:
            prev_blocks, prev_h = params["inkling_prev_pass"]
            msg_q = params["inkling_msg_queries"][self.layer_idx - self.loop_start]
            messages = _block_attn_res(prev_blocks, prev_h, msg_q, self.rms_norm_eps)

        use_fused = _use_fused_ops()

        # Attention residual input + message gate + fused input norm(s)
        if self.is_local:
            attn_nw = self.attn_norm.weight.data
            if messages is not None:
                if self.attn_query is not None:
                    h_attn = _block_attn_res(block_states, x, self.attn_query, self.rms_norm_eps)[:, :, 0, :]
                else:
                    h_attn = x
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(dim=-2)
                if use_fused and h_attn.is_cuda and hasattr(ext, "inkling2_message_gate_mix_qkv"):
                    q_in, k_in, v_in = ext.inkling2_message_gate_mix_qkv(
                        h_attn, h_attn, h_attn,
                        q_msg, k_msg, v_msg,
                        self.q_gate.down_w, self.q_gate.forget_w, self.q_gate.gain_w,
                        self.k_gate.down_w, self.k_gate.forget_w, self.k_gate.gain_w,
                        self.v_gate.down_w, self.v_gate.forget_w, self.v_gate.gain_w,
                        self.rms_norm_eps, attn_nw,
                    )
                else:
                    q_in = self.q_gate.mix(h_attn, q_msg, norm_w=attn_nw)
                    k_in = self.k_gate.mix(h_attn, k_msg, norm_w=attn_nw)
                    v_in = self.v_gate.mix(h_attn, v_msg, norm_w=attn_nw)
            else:
                mlp_msg = None
                if self.attn_query is not None:
                    q_in = k_in = v_in = _block_attn_res(
                        block_states, x, self.attn_query, self.rms_norm_eps, norm_w=attn_nw
                    )[:, :, 0, :]
                else:
                    q_in = k_in = v_in = self.attn_norm.forward(x, params, out_dtype=torch.half)
        else:
            if self.q_input_norm is not None:
                if self.qkv_input_norm_w is None:
                    qw = self.q_input_norm.weight.data
                    kw = self.k_input_norm.weight.data
                    vw = self.v_input_norm.weight.data
                    if kw.dtype != qw.dtype or vw.dtype != qw.dtype:
                        qw, kw, vw = qw.half(), kw.half(), vw.half()
                    self.qkv_input_norm_w = torch.stack((qw, kw, vw), dim=0).contiguous()
            if messages is not None:
                if self.attn_query is not None:
                    q_h, k_h, v_h = _block_attn_res(block_states, x, self.attn_query, self.rms_norm_eps).unbind(dim=-2)
                else:
                    q_h = k_h = v_h = x
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(dim=-2)
                if (
                    use_fused
                    and q_h.is_cuda
                    and self.qkv_input_norm_w is not None
                    and hasattr(ext, "inkling2_message_gate_mix_qkv")
                ):
                    q_in, k_in, v_in = ext.inkling2_message_gate_mix_qkv(
                        q_h, k_h, v_h,
                        q_msg, k_msg, v_msg,
                        self.q_gate.down_w, self.q_gate.forget_w, self.q_gate.gain_w,
                        self.k_gate.down_w, self.k_gate.forget_w, self.k_gate.gain_w,
                        self.v_gate.down_w, self.v_gate.forget_w, self.v_gate.gain_w,
                        self.rms_norm_eps, self.qkv_input_norm_w,
                    )
                else:
                    q_in = self.q_gate.mix(q_h, q_msg, norm_w=self.q_input_norm.weight.data)
                    k_in = self.k_gate.mix(k_h, k_msg, norm_w=self.k_input_norm.weight.data)
                    v_in = self.v_gate.mix(v_h, v_msg, norm_w=self.v_input_norm.weight.data)
            else:
                mlp_msg = None
                if self.attn_query is not None and self.q_input_norm is not None:
                    qkv_in = _block_attn_res(
                        block_states, x, self.attn_query, self.rms_norm_eps, norm_w=self.qkv_input_norm_w
                    )
                    q_in, k_in, v_in = qkv_in.unbind(dim=-2)
                    if not q_in.is_contiguous():
                        q_in = q_in.contiguous()
                        k_in = k_in.contiguous()
                        v_in = v_in.contiguous()
                else:
                    q_in = self.q_input_norm.forward(x, params, out_dtype=torch.half)
                    k_in = self.k_input_norm.forward(x, params, out_dtype=torch.half)
                    v_in = self.v_input_norm.forward(x, params, out_dtype=torch.half)

        # Fetch recurrent layer state if cached
        cache = params.get("cache")
        if cache is not None:
            layer_state = cache.recurrent_layers[(self.layer_idx, instance)]
            slots = get_for_device(params, "recurrent_slots", self.device)
        else:
            layer_state = None
            slots = None
        save_history = bool(params.get("recurrent_history"))

        # Attention + post-attention short conv (+ fused residual add on non-boundary visits)
        attn_out = self.attn.forward_qkv(q_in, k_in, v_in, layer_state, slots, params)
        attn_conv_buf = layer_state.conv_attn if layer_state is not None else None
        if self.is_block_boundary:
            attn_out = _static_sconv(attn_out, self.attn_sconv_w, attn_conv_buf, slots, save_history, self.sconv_inv_scale)
            block_states_next = [*block_states, block_residual]
            residual = attn_out  # fp32
        else:
            block_states_next = block_states
            if (
                use_fused
                and attn_out.is_cuda
                and block_residual.is_cuda
                and hasattr(ext, "inkling2_static_sconv")
                and hasattr(ext, "inkling2_qr_l2_clip")
            ):
                residual = _static_sconv(
                    attn_out, self.attn_sconv_w, attn_conv_buf, slots, save_history,
                    self.sconv_inv_scale, out_fp16=False, residual_add=block_residual,
                )
            else:
                attn_out = _static_sconv(attn_out, self.attn_sconv_w, attn_conv_buf, slots, save_history, self.sconv_inv_scale)
                if (
                    use_fused
                    and block_residual.is_cuda
                    and attn_out.is_cuda
                    and block_residual.dtype in (torch.half, torch.float)
                    and attn_out.dtype == torch.float
                    and block_residual.is_contiguous()
                    and attn_out.is_contiguous()
                    and hasattr(ext, "add")
                ):
                    ext.add(block_residual, attn_out, attn_out)
                    residual = attn_out
                else:
                    residual = block_residual.float() + attn_out

        # MLP attention residual input + optional message gate + fused norm + MoE + post-MLP sconv
        mlp_nw = self.mlp_norm.weight.data
        if mlp_msg is not None:
            mlp_h = _block_attn_res(block_states_next, residual, self.mlp_query, self.rms_norm_eps)[:, :, 0, :]
            mlp_in = self.mlp_gate.mix(mlp_h, mlp_msg, norm_w=mlp_nw)
        else:
            mlp_in = _block_attn_res(
                block_states_next, residual, self.mlp_query, self.rms_norm_eps, norm_w=mlp_nw
            )[:, :, 0, :]
        mlp_out = self.mlp.forward(mlp_in, params, out_dtype=torch.float)
        mlp_conv_buf = layer_state.conv_mlp if layer_state is not None else None
        target_dtype = out_dtype or torch.half
        if (
            use_fused
            and mlp_out.is_cuda
            and residual.is_cuda
            and target_dtype in (torch.half, torch.float)
            and hasattr(ext, "inkling2_static_sconv")
            and hasattr(ext, "inkling2_qr_l2_clip")
        ):
            out = _static_sconv(
                mlp_out, self.mlp_sconv_w, mlp_conv_buf, slots, save_history,
                self.sconv_inv_scale, out_fp16=(target_dtype == torch.half), residual_add=residual,
            )
        else:
            mlp_out = _static_sconv(mlp_out, self.mlp_sconv_w, mlp_conv_buf, slots, save_history, self.sconv_inv_scale)
            if (
                use_fused
                and residual.is_cuda
                and mlp_out.is_cuda
                and residual.dtype in (torch.half, torch.float)
                and mlp_out.dtype in (torch.half, torch.float)
                and target_dtype in (torch.half, torch.float)
                and residual.is_contiguous()
                and mlp_out.is_contiguous()
                and hasattr(ext, "add")
            ):
                out = torch.empty_like(mlp_out, dtype=target_dtype)
                ext.add(residual, mlp_out, out)
            else:
                out = (residual + mlp_out).to(target_dtype)
        params["inkling_block_states"] = block_states_next
        params["inkling_visit"] = visit + 1
        return out


class Inkling2FinalNorm(Module):
    """Final block attention residual + final RMSNorm + DSpark final tap export."""

    def __init__(self, config: Config, key: str, total_visits: int, prefix: str = "model.llm"):
        super().__init__(config, key, None)
        self.module_name = "Inkling2FinalNorm"
        self.rms_norm_eps = config.rms_norm_eps
        self.total_visits = total_visits
        self.key_output_query = f"{prefix}.attn_res.output_query"
        self.output_query: torch.Tensor | None = None
        self.norm = RMSNorm(config, f"{prefix}.norm", config.rms_norm_eps, out_dtype=torch.half)
        self.register_submodule(self.norm)

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        self.device = device
        self.output_query = self.config.stc.get_tensor(
            self.key_output_query, device, float2half=False, allow_bf16=True, no_defer=True
        ).float().contiguous()

    @override
    def unload(self):
        self.output_query = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.output_query is not None:
            t[self.key_output_query] = self.output_query.contiguous()
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        block_states = params.get("inkling_block_states", [])
        target_dtype = out_dtype or torch.half
        if target_dtype == torch.half and self.norm.weight is not None:
            out = _block_attn_res(
                block_states, x, self.output_query, self.rms_norm_eps, norm_w=self.norm.weight.data
            )[:, :, 0, :]
        else:
            h = _block_attn_res(block_states, x, self.output_query, self.rms_norm_eps)[:, :, 0, :]
            out = self.norm.forward(h, params, out_dtype=target_dtype)

        export_layers = params.get("export_state_layers")
        if export_layers and self.total_visits in export_layers:
            es = params.get("export_states")
            if es is None:
                es = params["export_states"] = []
            es.append(out.half().clamp(-65504.0, 65504.0))

        # Release loop intermediates promptly
        for k in ("inkling_block_states", "inkling_pre_loop", "inkling_prev_pass", "inkling_visit", "inkling_msg_queries", "inkling_tau"):
            params.pop(k, None)
        return out
