"""Inkling-2-Mini DSpark block drafter (mtp.safetensors) for ExLlamaV3.

3-layer dense transformer with per-layer target hidden tap fusion (`fuse_weight` + `dflare_norm`),
separate context KV projections (`k_proj_ctx`, `v_proj_ctx`, `k_norm_ctx`), RoPE (theta=1e6, NEOX),
local sliding window (1024) on layers 0 & 2, full attention on layer 1, and an RNN Markov head
(`markov_w1`, `rnn_proj`, `hidden_out`) folded into the attached target's LM head.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import weakref
from typing_extensions import override
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from ..cache import Cache, CacheLayer_quant
from ..constants import PAGE_SIZE
from ..model.model import Model
from ..modules.module import Module
from ..modules.attention_fn.triton_paged import (
    has_triton,
    paged_attn_triton_decode,
    _paged_kv_update_kernel,
    triton,
    tl,
)
from ..util.rope import RoPE, RopeSettings, RopeStyle
from ..util.tensor import get_for_device
from ..ext import exllamav3_ext as ext


DSPARK_RING_SIZE = 1024  # Power-of-2 ring buffer >= sliding_window (1024); forward_block reads <= 1023 hist
_LOG2E = 1.4426950408889634


def _use_fused_ops() -> bool:
    return os.environ.get("EXL3_INKLING2_FUSED_OPS", "1").strip() != "0"


def _use_dspark_compact() -> bool:
    return os.environ.get("EXL3_DSPARK_COMPACT", "1").strip() != "0"


def _use_dspark_v3_ops() -> bool:
    return _use_fused_ops() and os.environ.get("EXL3_DSPARK_V3_OPS", "1").strip() != "0"


def _use_dspark_hip_swa() -> bool:
    # Triton WMMA SWA (45.8 us @ hist=1023) beats scalar HIP SWA (134.9 us) on gfx1101;
    # keep HIP SWA opt-in (EXL3_DSPARK_HIP_SWA=1) or as fallback when Triton is unavailable.
    return os.environ.get("EXL3_DSPARK_HIP_SWA", "0").strip() == "1"


def _use_dspark_adaptive_depth() -> bool:
    # Opt-in until C++ Decode Runner eliminates dynamic-M Triton shape churn on gfx1101
    # (fixed v3 n=5 achieves 78.10 tok/s, +17.4% over v2 on Profile B).
    return os.environ.get("EXL3_DSPARK_ADAPTIVE_DEPTH", "0").strip() == "1"


def _dspark_conf_skip_thr() -> float:
    return float(os.environ.get("EXL3_DSPARK_CONF_SKIP", "0.20").strip())


def _dspark_conf_reach_thr() -> float:
    return float(os.environ.get("EXL3_DSPARK_CONF_REACH", "0.06").strip())


def _dspark_markov_softcap() -> float:
    return float(os.environ.get("EXL3_DSPARK_SOFTCAP", "30.0").strip())


def _use_dspark_tree() -> bool:
    # Opt-in native single-forward DSparkDraftTree in Generator (EXL3_DSPARK_TREE=1).
    return os.environ.get("EXL3_DSPARK_TREE", "0").strip() == "1"


def _dspark_tree_max_nodes() -> int:
    # Default M=8 (only +3.08 ms over M=6 on RX 7800 XT vs +10.88 ms for M=12).
    return max(2, min(12, int(os.environ.get("EXL3_DSPARK_TREE_NODES", "8").strip())))


def _dspark_q4_group_size() -> int:
    val = int(os.environ.get("EXL3_DSPARK_Q4_GROUP", "64").strip())
    if val not in (32, 64):
        raise ValueError(f"EXL3_DSPARK_Q4_GROUP must be 32 or 64, got {val}")
    return val


def _dspark_q4_clip() -> bool:
    return os.environ.get("EXL3_DSPARK_Q4_CLIP", "1").strip() != "0"


def _dspark_markov_w1_mode() -> str:
    mode = os.environ.get("EXL3_DSPARK_MARKOV_W1", "auto").strip().lower()
    if mode not in ("auto", "pinned", "cpu", "gpu"):
        raise ValueError(f"EXL3_DSPARK_MARKOV_W1 must be auto|pinned|cpu|gpu, got {mode!r}")
    return mode


def _dspark_folded_quant() -> str:
    mode = os.environ.get("EXL3_DSPARK_FOLDED_QUANT", "int8").strip().lower()
    if mode not in ("int8", "fp16"):
        raise ValueError(f"EXL3_DSPARK_FOLDED_QUANT must be int8|fp16, got {mode!r}")
    return mode


def _has_dspark_q4_ext() -> bool:
    return (
        hasattr(ext, "inkling2_dspark_q4_quantize")
        and hasattr(ext, "inkling2_dspark_q4_linear")
        and hasattr(ext, "inkling2_dspark_q4_gate_up_silu")
    )


def quantize_i8_rowwise(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization -> (q_i8: (N, K) int8, scale: (N,) fp16)."""
    wf = weight.float()
    amax = wf.abs().amax(dim=-1, keepdim=True)
    scale_h = torch.where(
        amax > 1e-7,
        (amax / 127.0).to(torch.half),
        torch.zeros_like(amax, dtype=torch.half),
    )
    sf = scale_h.float()
    q = torch.where(
        sf > 0.0,
        torch.clamp(torch.round(wf / sf.clamp(min=1e-12)), -127.0, 127.0),
        torch.zeros_like(wf),
    ).to(torch.int8)
    return q.contiguous(), scale_h.squeeze(-1).contiguous()


def quantize_q4_ref(
    weight: torch.Tensor,
    group_size: int = 32,
    clip: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching inkling2_dspark_q4_quantize interleaved packing."""
    if group_size not in (32, 64):
        raise ValueError(f"group_size must be 32 or 64, got {group_size}")
    N, K = weight.shape
    if K % group_size != 0 or K % 8 != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size}")
    wf = weight.float().reshape(N, K // group_size, group_size)
    wmin0 = wf.amin(dim=-1, keepdim=True)
    wmax0 = wf.amax(dim=-1, keepdim=True)
    mid = 0.5 * (wmin0 + wmax0)
    half0 = 0.5 * (wmax0 - wmin0)

    shrinks = (1.0, 0.94, 0.88, 0.82) if clip else (1.0,)
    best_err = torch.full((N, K // group_size), float("inf"), dtype=torch.float32, device=wf.device)
    best_s = torch.zeros((N, K // group_size, 1), dtype=torch.half, device=wf.device)
    best_z = wmin0.to(torch.half)
    best_q = torch.zeros_like(wf, dtype=torch.int32)

    for idx, sh in enumerate(shrinks):
        cur_min = wmin0 if idx == 0 else (mid - half0 * sh)
        cur_max = wmax0 if idx == 0 else (mid + half0 * sh)
        rng = cur_max - cur_min
        s_h = torch.where(rng > 1e-7, (rng / 15.0).to(torch.half), torch.zeros_like(rng, dtype=torch.half))
        z_h = cur_min.to(torch.half)
        s_f = s_h.float()
        z_f = z_h.float()
        q = torch.where(
            s_f > 0.0,
            torch.clamp(torch.round((wf - z_f) / s_f.clamp(min=1e-12)), 0.0, 15.0),
            torch.zeros_like(wf),
        ).to(torch.int32)
        rec = q.float() * s_f + z_f
        err = (wf - rec).square().sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        b3 = better.unsqueeze(-1)
        best_s = torch.where(b3, s_h, best_s)
        best_z = torch.where(b3, z_h, best_z)
        best_q = torch.where(b3, q, best_q)

    # Interleaved nibble layout: [q0,q2,q4,q6] in low 16 bits, [q1,q3,q5,q7] in high 16 bits
    q8 = best_q.reshape(N, K // 8, 8).to(torch.int64)
    packed = (
        q8[..., 0]
        | (q8[..., 2] << 4)
        | (q8[..., 4] << 8)
        | (q8[..., 6] << 12)
        | (q8[..., 1] << 16)
        | (q8[..., 3] << 20)
        | (q8[..., 5] << 24)
        | (q8[..., 7] << 28)
    ).to(torch.int32).contiguous()
    scale_zero = torch.cat((best_s, best_z), dim=-1).contiguous()
    return packed, scale_zero


def dequantize_q4_ref(
    qweight: torch.Tensor,
    scale_zero: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """Pure-PyTorch inverse of quantize_q4_ref -> (N, K) float16."""
    N, K8 = qweight.shape
    K = K8 * 8
    p = qweight.to(torch.int64) & 0xFFFFFFFF
    q8 = torch.stack(
        (
            p & 0xF,
            (p >> 16) & 0xF,
            (p >> 4) & 0xF,
            (p >> 20) & 0xF,
            (p >> 8) & 0xF,
            (p >> 24) & 0xF,
            (p >> 12) & 0xF,
            (p >> 28) & 0xF,
        ),
        dim=-1,
    ).reshape(N, K // group_size, group_size).float()
    s = scale_zero[..., 0:1].float()
    z = scale_zero[..., 1:2].float()
    return (q8 * s + z).to(torch.half).reshape(N, K).contiguous()


def _q4_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scale_zero: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.is_cuda and _has_dspark_q4_ext():
        return ext.inkling2_dspark_q4_linear(x, qweight, scale_zero, group_size, residual)
    w_f16 = dequantize_q4_ref(qweight, scale_zero, group_size)
    y = F.linear(x.to(torch.half), w_f16)
    if residual is not None:
        y = y + residual.to(torch.half)
    return y


def _q4_gate_up_silu(
    x: torch.Tensor,
    gate_q: torch.Tensor,
    gate_sz: torch.Tensor,
    up_q: torch.Tensor,
    up_sz: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    if x.is_cuda and _has_dspark_q4_ext():
        return ext.inkling2_dspark_q4_gate_up_silu(x, gate_q, gate_sz, up_q, up_sz, group_size)
    g = F.linear(x.to(torch.half), dequantize_q4_ref(gate_q, gate_sz, group_size)).float()
    u = F.linear(x.to(torch.half), dequantize_q4_ref(up_q, up_sz, group_size)).float()
    return (F.silu(g) * u).to(torch.half)


def _compute_adaptive_draft_len(
    conf_p1,
    skip_thr: float = 0.12,
    reach_thr: float = 0.04,
) -> int:
    """Choose adaptive draft length in 0..gamma from per-step top-1 Markov probabilities.

    conf_p1: (B, gamma) tensor or nested sequence of probabilities in [0, 1].
    If step 0 has p1 < skip_thr for every batch row, returns 0 so target runs fast M=1.
    Otherwise keeps the longest prefix whose cumulative reach prod_{j<=s} p1[j] >= reach_thr
    (always keeping >= 1 token once step 0 clears skip_thr), taking max across batch rows.
    """
    rows = conf_p1.tolist() if isinstance(conf_p1, torch.Tensor) else conf_p1
    if not rows:
        return 0
    if isinstance(rows[0], (int, float)):
        rows = [rows]
    best = 0
    for row in rows:
        gamma = len(row)
        if gamma == 0:
            continue
        p0 = float(row[0])
        if p0 < skip_thr:
            continue
        row_len = 1
        cum = p0
        for s in range(1, gamma):
            cum *= float(row[s])
            if cum >= reach_thr:
                row_len = s + 1
            else:
                break
        if row_len > best:
            best = row_len
    return best


@dataclass
class DSparkDraftTree:
    """Candidate token tree produced by DSpark Markov top-2 branching (M <= 12).

    Matches the flat tree-verify contract for Inkling-2-Mini (k=4 sconv + causal tree mask),
    plus `branches` / `branch_token_ids` root-to-leaf paths for exact lossless linear verify.
    """

    token_ids: list[int]
    tree_parent_idx: list[int]
    tree_depths: list[int]
    tree_attn_mask: list[list[int]]
    tree_sconv_parents: list[list[int]]
    branches: list[list[int]]
    branch_token_ids: list[list[int]]
    primary_p1: list[float]
    primary_p2: list[float]

    @property
    def num_nodes(self) -> int:
        return len(self.token_ids)

    def to_tensors(self, device: torch.device | str) -> dict[str, torch.Tensor]:
        return {
            "token_ids": torch.tensor(self.token_ids, dtype=torch.long, device=device),
            "tree_parent_idx": torch.tensor(self.tree_parent_idx, dtype=torch.int32, device=device),
            "tree_depths": torch.tensor(self.tree_depths, dtype=torch.int32, device=device),
            "tree_attn_mask": torch.tensor(self.tree_attn_mask, dtype=torch.uint8, device=device),
            "tree_sconv_parents": torch.tensor(self.tree_sconv_parents, dtype=torch.int32, device=device),
        }


def build_dspark_tree_topology(
    anchor_id: int,
    primary_toks,
    branch_specs=(),
    primary_p1=(),
    primary_p2=(),
    max_nodes: int = 12,
) -> DSparkDraftTree:
    """Assemble a topologically ordered DSparkDraftTree with exact attention & k=4 sconv metadata.

    - Node 0 is `anchor_id` (parent=-1, depth=0).
    - Nodes 1..L_prim are `primary_toks` forming the greedy primary chain.
    - Each `branch_specs` entry is `(start_step, alt_tok, ext_toks)` branching off parent node
      `start_step` (`0 <= start_step < L_prim`), where `alt_tok` is a distinct sibling of
      `primary_toks[start_step]`, followed by `ext_toks`.
    - `tree_sconv_parents[i]` gives `[lag1, lag2, lag3]` for causal k=4 short conv:
      `>= 0` indexes an intra-tree ancestor node, `< 0` indexes history lag `-1 - h` (`-1` = latest).
    """
    max_nodes = max(1, int(max_nodes))
    token_ids: list[int] = [int(anchor_id)]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    children_toks: dict[int, set[int]] = {0: set()}

    prim_list = [int(t) for t in primary_toks]
    prim_len = 0
    for tok in prim_list:
        if len(token_ids) >= max_nodes:
            break
        parent = prim_len
        idx = len(token_ids)
        token_ids.append(tok)
        parents.append(parent)
        depths.append(depths[parent] + 1)
        children_toks.setdefault(parent, set()).add(tok)
        children_toks[idx] = set()
        prim_len += 1

    for start_step, alt_tok, ext_toks in branch_specs:
        if len(token_ids) >= max_nodes:
            break
        s = int(start_step)
        if s < 0 or s >= prim_len:
            continue
        t0 = int(alt_tok)
        if t0 < 0 or t0 in children_toks.get(s, ()):
            continue
        idx = len(token_ids)
        token_ids.append(t0)
        parents.append(s)
        depths.append(depths[s] + 1)
        children_toks.setdefault(s, set()).add(t0)
        children_toks[idx] = set()
        cur = idx
        for et in ext_toks:
            if len(token_ids) >= max_nodes:
                break
            ti = int(et)
            if ti < 0:
                break
            nidx = len(token_ids)
            token_ids.append(ti)
            parents.append(cur)
            depths.append(depths[cur] + 1)
            children_toks.setdefault(cur, set()).add(ti)
            children_toks[nidx] = set()
            cur = nidx

    M = len(token_ids)
    attn_mask: list[list[int]] = [[0] * M for _ in range(M)]
    for i in range(M):
        u = i
        while u >= 0:
            attn_mask[i][u] = 1
            u = parents[u]

    sconv_parents: list[list[int]] = []
    for i in range(M):
        p = parents[i]
        lag1 = p if p >= 0 else -1
        lag2 = (parents[lag1] if parents[lag1] >= 0 else -1) if lag1 >= 0 else (lag1 - 1)
        lag3 = (parents[lag2] if parents[lag2] >= 0 else -1) if lag2 >= 0 else (lag2 - 1)
        sconv_parents.append([lag1, lag2, lag3])

    has_child = [False] * M
    for i in range(1, M):
        has_child[parents[i]] = True

    # Order leaves deterministically: primary leaf first, then secondary leaves in node order
    leaves: list[int] = []
    if prim_len < M and not has_child[prim_len]:
        leaves.append(prim_len)
    for i in range(M):
        if not has_child[i] and i not in leaves:
            leaves.append(i)

    branches: list[list[int]] = []
    branch_token_ids: list[list[int]] = []
    for leaf in leaves:
        path: list[int] = []
        u = leaf
        while u >= 0:
            path.append(u)
            u = parents[u]
        path.reverse()
        branches.append(path)
        branch_token_ids.append([token_ids[n] for n in path])

    return DSparkDraftTree(
        token_ids=token_ids,
        tree_parent_idx=parents,
        tree_depths=depths,
        tree_attn_mask=attn_mask,
        tree_sconv_parents=sconv_parents,
        branches=branches,
        branch_token_ids=branch_token_ids,
        primary_p1=[float(x) for x in primary_p1[:prim_len]],
        primary_p2=[float(x) for x in primary_p2[:prim_len]],
    )


def _select_best_first_tree_budget(
    prim_reach: list[float],
    branch_start_steps: list[int],
    branch_root_reach: list[float],
    branch_ext_reach: list[list[float]],
    max_nodes: int,
    min_branch_reach: float = 0.0,
) -> tuple[int, list[int]]:
    """Select exact (prim_len, branch_taken_counts) maximizing sum P(reach(u)) within max_nodes.

    Always keeps root (anchor) + primary[0] (2 nodes), then greedily picks the highest-reach
    valid child among the next primary token or next secondary branch root/extension up to
    `max_nodes`. Returns `(prim_len, taken)` where `taken[b] == 0` means branch `b` unused,
    `1` means only its root alt token is included, and `1 + t` includes `t` extensions.
    """
    gamma = len(prim_reach)
    if max_nodes <= 1 or gamma == 0:
        return 0, [0] * len(branch_start_steps)
    prim_len = 1
    taken = [0] * len(branch_start_steps)
    budget = max(0, int(max_nodes) - 2)
    min_ext_reach = min_branch_reach * 0.5

    for _ in range(budget):
        best_score = -1.0
        best_kind = None  # ("prim", None) or ("br", bi)
        if prim_len < gamma:
            best_score = prim_reach[prim_len]
            best_kind = ("prim", -1)
        for bi, s_b in enumerate(branch_start_steps):
            tk = taken[bi]
            if tk == 0:
                # Branch forks off parent node s_b (must already be in tree: s_b <= prim_len,
                # and strictly < prim_len so it is a sibling of primary[s_b]).
                if s_b < prim_len and branch_root_reach[bi] >= min_branch_reach:
                    if branch_root_reach[bi] > best_score:
                        best_score = branch_root_reach[bi]
                        best_kind = ("br", bi)
            else:
                ext_idx = tk - 1
                if ext_idx < len(branch_ext_reach[bi]):
                    r_ext = branch_ext_reach[bi][ext_idx]
                    if r_ext >= min_ext_reach and r_ext > best_score:
                        best_score = r_ext
                        best_kind = ("br", bi)
        if best_kind is None:
            break
        if best_kind[0] == "prim":
            prim_len += 1
        else:
            taken[best_kind[1]] += 1

    return prim_len, taken


def verify_tree_greedy(
    tree: DSparkDraftTree,
    node_target_tokens,
) -> tuple[list[int], list[int]]:
    """Exact lossless greedy tree verification.

    `node_target_tokens[u]` is the target model's greedy next-token prediction given the
    causal ancestor chain ending at node `u`. Walks from root node 0 along matching children
    and emits every accepted draft token plus the final target bonus token.

    Returns `(emitted_tokens, accepted_node_indices)` with identical lengths >= 1.
    """
    preds = node_target_tokens.tolist() if isinstance(node_target_tokens, torch.Tensor) else list(node_target_tokens)
    M = tree.num_nodes
    if len(preds) < M:
        raise ValueError(f"verify_tree_greedy expected >= {M} target predictions, got {len(preds)}")

    children: list[list[int]] = [[] for _ in range(M)]
    for i in range(1, M):
        p = tree.tree_parent_idx[i]
        if p >= 0:
            children[p].append(i)

    emitted: list[int] = []
    accepted_nodes: list[int] = [0]
    cur = 0
    while True:
        t_next = int(preds[cur])
        emitted.append(t_next)
        matched = None
        for v in children[cur]:
            if tree.token_ids[v] == t_next:
                matched = v
                break
        if matched is None:
            break
        cur = matched
        accepted_nodes.append(cur)
    return emitted, accepted_nodes


def _rmsnorm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _rmsnorm_fast(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = out_dtype or x.dtype
    if (
        _use_fused_ops()
        and x.is_cuda
        and x.dtype in (torch.half, torch.float)
        and target_dtype in (torch.half, torch.float)
        and weight.dtype in (torch.half, torch.bfloat16)
        and (x.shape[-1] % 4 == 0)
        and hasattr(ext, "rms_norm")
    ):
        x_c = x.contiguous()
        x_2d = x_c.view(-1, x_c.shape[-1])
        y_2d = torch.empty_like(x_2d, dtype=target_dtype)
        ext.rms_norm(x_2d, weight, y_2d, eps, 0.0, 1.0, False, False)
        return y_2d.view_as(x_c)
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(target_dtype)


def _mix_rmsnorm(
    targets: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Weighted sum over tap axis (-2) followed by RMSNorm.

    targets: (..., num_taps, hidden), alpha: (num_taps,) -> (..., hidden) in fp16.
    """
    mixed = (targets.float() * alpha.float().view(*([1] * (targets.ndim - 2)), -1, 1)).sum(dim=-2)
    return _rmsnorm_fast(mixed, weight, eps, out_dtype=torch.half)


def _mix_rmsnorm_taps(
    taps: list[torch.Tensor],
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Zero-stack tap weighted-sum + RMSNorm -> fp16."""
    if (
        _use_fused_ops()
        and taps
        and taps[0].is_cuda
        and len(taps) <= 8
        and hasattr(ext, "inkling2_dspark_mix_rmsnorm")
    ):
        return ext.inkling2_dspark_mix_rmsnorm(taps, alpha, weight, eps)
    stacked = torch.stack(taps, dim=-2)
    return _mix_rmsnorm(stacked, alpha, weight, eps)


@triton.jit
def _dspark_ring_kv_update_kernel(
    k_new,
    v_new,
    k_ring,
    v_ring,
    cache_seqlens,
    seqlen,
    n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr,
    ring_mask: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)

    batch = pid_bt // seqlen
    t = pid_bt - batch * seqlen
    pos = (tl.load(cache_seqlens + batch) + t) & ring_mask

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    src = ((batch * seqlen + t) * n_kv_heads + pid_h) * head_dim + offs_d
    dst = ((batch * ring_size + pos) * n_kv_heads + pid_h) * head_dim + offs_d
    mask = offs_d < head_dim
    tl.store(k_ring + dst, tl.load(k_new + src, mask=mask, other=0.0), mask=mask)
    tl.store(v_ring + dst, tl.load(v_new + src, mask=mask, other=0.0), mask=mask)


@triton.jit
def _dspark_swa_block_attn_split_kernel(
    q,
    k_ring,
    v_ring,
    k_blk,
    v_blk,
    cache_seqlens,
    part_acc,
    part_m,
    part_l,
    block_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    ring_size: tl.constexpr,
    ring_mask: tl.constexpr,
    max_hist: tl.constexpr,
    head_dim: tl.constexpr,
    sm_scale_log2e: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_BLK: tl.constexpr,
):
    """Non-causal GQA split-KV attention over [ring_hist (<= sliding_window - 1) ++ block_len]."""
    pid_bh = tl.program_id(0)
    split_id = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    batch = pid_bh // n_kv_heads
    kv_head = pid_bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h_local = rows // BLOCK_M
    q_head = kv_head * group_size + row_h_local
    valid_row = (row_q < block_len) & (row_h_local < group_size)
    row_q_safe = tl.where(valid_row, row_q, 0)
    q_head_safe = tl.where(valid_row, q_head, 0)

    offs_d = tl.arange(0, head_dim)
    q_base = ((batch * block_len + row_q_safe) * n_q_heads + q_head_safe) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None], other=0.0)

    p0 = tl.load(cache_seqlens + batch)
    hist = tl.minimum(max_hist, p0)
    hist_base = p0 - hist

    total_tiles = tl.cdiv(hist, BLOCK_N)
    tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
    n_start = split_id * tiles_per_split * BLOCK_N
    n_end = tl.minimum(hist, (split_id + 1) * tiles_per_split * BLOCK_N)

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_ROWS,), tl.float32)
    acc = tl.zeros((BLOCK_ROWS, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        valid_n = offs_n < n_end
        ring_pos = (hist_base + offs_n) & ring_mask

        k_ptrs = k_ring + (((batch * ring_size + ring_pos[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=valid_n[None, :], other=0.0)
        scores = tl.dot(q_tile, k_tile) * sm_scale_log2e
        valid_s = valid_row[:, None] & valid_n[None, :]
        scores = tl.where(valid_s, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        p = tl.where(valid_s, p, 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v_ring + (((batch * ring_size + ring_pos[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        v_tile = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new

    if split_id == 0:
        offs_b = tl.arange(0, BLOCK_BLK)
        valid_b = offs_b < block_len
        kb_ptrs = k_blk + (((batch * block_len + offs_b[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        kb_tile = tl.load(kb_ptrs, mask=valid_b[None, :], other=0.0)
        scores_b = tl.dot(q_tile, kb_tile) * sm_scale_log2e
        valid_sb = valid_row[:, None] & valid_b[None, :]
        scores_b = tl.where(valid_sb, scores_b, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores_b, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p_b = tl.exp2(scores_b - m_exp[:, None])
        p_b = tl.where(valid_sb, p_b, 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p_b, axis=1)

        vb_ptrs = v_blk + (((batch * block_len + offs_b[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        vb_tile = tl.load(vb_ptrs, mask=valid_b[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p_b.to(vb_tile.dtype), vb_tile)
        m = m_new

    row_idx = (batch * block_len + row_q_safe) * n_q_heads + q_head_safe
    slot_idx = row_idx * NUM_SPLITS + split_id
    tl.store(part_m + slot_idx, m, mask=valid_row)
    tl.store(part_l + slot_idx, l, mask=valid_row)
    tl.store(part_acc + slot_idx[:, None] * head_dim + offs_d[None, :], acc, mask=valid_row[:, None])


@triton.jit
def _dspark_swa_block_attn_combine_kernel(
    part_acc,
    part_m,
    part_l,
    out,
    head_dim: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_s = tl.arange(0, NUM_SPLITS)
    offs_d = tl.arange(0, head_dim)

    m_s = tl.load(part_m + pid * NUM_SPLITS + offs_s)
    l_s = tl.load(part_l + pid * NUM_SPLITS + offs_s)
    m_max = tl.max(m_s, axis=0)
    w_s = tl.where(m_s == -float("inf"), 0.0, tl.exp2(m_s - m_max))
    l_tot = tl.sum(l_s * w_s, axis=0)

    acc_s = tl.load(part_acc + (pid * NUM_SPLITS + offs_s[:, None]) * head_dim + offs_d[None, :])
    acc_tot = tl.sum(acc_s * w_s[:, None], axis=0)
    out_v = acc_tot / tl.where(l_tot == 0.0, 1.0, l_tot)
    tl.store(out + pid * head_dim + offs_d, out_v.to(tl.float16))


def _dspark_swa_block_attn(
    q: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    seqlens_dev: torch.Tensor,
    sliding_window: int,
    sm_scale: float,
) -> torch.Tensor:
    bsz, block_len, n_q_heads, head_dim = q.shape
    n_kv_heads = k_blk.shape[2]
    ring_size = k_ring.shape[1]
    group_size = n_q_heads // n_kv_heads

    block_m = triton.next_power_of_2(block_len)
    block_h = triton.next_power_of_2(group_size)
    block_rows = max(16, block_m * block_h)
    block_blk = max(16, triton.next_power_of_2(block_len))
    num_splits = 4 if (bsz * n_kv_heads <= 16) else 2

    part_acc = torch.empty((bsz, block_len, n_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device)
    part_m = torch.empty((bsz, block_len, n_q_heads, num_splits), dtype=torch.float32, device=q.device)
    part_l = torch.empty((bsz, block_len, n_q_heads, num_splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)

    _dspark_swa_block_attn_split_kernel[(bsz * n_kv_heads, num_splits)](
        q, k_ring, v_ring, k_blk, v_blk, seqlens_dev,
        part_acc, part_m, part_l,
        block_len=block_len,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        ring_size=ring_size,
        ring_mask=ring_size - 1,
        max_hist=sliding_window - 1,
        head_dim=head_dim,
        sm_scale_log2e=sm_scale * _LOG2E,
        NUM_SPLITS=num_splits,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
        BLOCK_ROWS=block_rows,
        BLOCK_N=32,
        BLOCK_BLK=block_blk,
        num_warps=4,
    )
    _dspark_swa_block_attn_combine_kernel[(bsz * block_len * n_q_heads,)](
        part_acc, part_m, part_l, out,
        head_dim=head_dim,
        NUM_SPLITS=num_splits,
        num_warps=2,
    )
    return out


class _DSparkGlobalAttnStub(Module):
    """Lightweight module stub so Cache allocates a paged KV layer ONLY for global drafter layer 1."""

    def __init__(self, config, key: str, layer_idx: int, num_kv_heads: int, head_dim: int):
        super().__init__(config, key, None)
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.caps.update({"kv_cache": True})
        self.cache_layers = []

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device

    @override
    def unload(self):
        self.device = None

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype=None) -> torch.Tensor:
        return x


class Inkling2DSparkLayer(Module):
    """One dense DSpark drafter transformer layer."""

    def __init__(
        self,
        config,
        key: str,
        layer_idx: int,
        is_local: bool,
        hidden_size: int,
        intermediate_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: int,
        rms_norm_eps: float,
        rope_settings: RopeSettings,
    ):
        super().__init__(config, key, None)
        self.module_name = "Inkling2DSparkLayer"
        self.layer_idx = layer_idx
        self.is_local = is_local
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window if is_local else -1
        self.rms_norm_eps = rms_norm_eps
        self.rope_settings = rope_settings
        self.sm_scale = head_dim ** -0.5

        if not is_local:
            self.caps.update({"kv_cache": True})
            self.cache_layers = []

        self.rope: RoPE | None = None
        self.k_ring: torch.Tensor | None = None
        self.v_ring: torch.Tensor | None = None

        # Weights populated from mtp.safetensors by Inkling2MTPModel.load()
        self.dflare_norm_w: torch.Tensor | None = None
        self.input_ln_w: torch.Tensor | None = None
        self.post_ln_w: torch.Tensor | None = None
        self.q_proj: torch.Tensor | None = None
        self.k_proj: torch.Tensor | None = None
        self.v_proj: torch.Tensor | None = None
        self.o_proj: torch.Tensor | None = None
        self.k_proj_ctx: torch.Tensor | None = None
        self.v_proj_ctx: torch.Tensor | None = None
        self.q_norm_w: torch.Tensor | None = None
        self.k_norm_w: torch.Tensor | None = None
        self.k_norm_ctx_w: torch.Tensor | None = None
        self.gate_proj: torch.Tensor | None = None
        self.up_proj: torch.Tensor | None = None
        self.down_proj: torch.Tensor | None = None

        # Compact Q4A weight storage (EXL3_DSPARK_COMPACT=1)
        self._compact_q4: bool = False
        self._q4_group_size: int = 32
        self.qkv_q: torch.Tensor | None = None
        self.qkv_sz: torch.Tensor | None = None
        self.kv_ctx_q: torch.Tensor | None = None
        self.kv_ctx_sz: torch.Tensor | None = None
        self.o_q: torch.Tensor | None = None
        self.o_sz: torch.Tensor | None = None
        self.gate_q: torch.Tensor | None = None
        self.gate_sz: torch.Tensor | None = None
        self.up_q: torch.Tensor | None = None
        self.up_sz: torch.Tensor | None = None
        self.down_q: torch.Tensor | None = None
        self.down_sz: torch.Tensor | None = None

    def bind_weights(
        self,
        state: dict[str, torch.Tensor],
        device: torch.device,
        *,
        compact_q4: bool = False,
        q4_group_size: int = 32,
        q4_clip: bool = True,
        consume: bool = False,
    ):
        self.device = device
        p = f"layers.{self.layer_idx}."

        def pop_raw(name: str) -> torch.Tensor:
            key = p + name
            return state.pop(key) if consume else state[key]

        def get_h(name: str) -> torch.Tensor:
            return pop_raw(name).to(device=device, dtype=torch.half).contiguous()

        def pack_q4(t_cpu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if device.type == "cuda" and _has_dspark_q4_ext():
                t_dev = t_cpu.to(device=device, dtype=torch.half).contiguous()
                q, sz = ext.inkling2_dspark_q4_quantize(t_dev, q4_group_size, q4_clip)
                del t_dev
                return q, sz
            q, sz = quantize_q4_ref(t_cpu, group_size=q4_group_size, clip=q4_clip)
            return q.to(device=device), sz.to(device=device)

        self.dflare_norm_w = get_h("dflare_norm.weight")
        self.input_ln_w = get_h("input_layernorm.weight")
        self.post_ln_w = get_h("post_attention_layernorm.weight")
        self.q_norm_w = get_h("self_attn.q_norm.weight")
        self.k_norm_w = get_h("self_attn.k_norm.weight")
        self.k_norm_ctx_w = get_h("self_attn.k_norm_ctx.weight")

        self._compact_q4 = bool(compact_q4)
        self._q4_group_size = int(q4_group_size)

        if self._compact_q4:
            self.q_proj = self.k_proj = self.v_proj = None
            self.o_proj = self.k_proj_ctx = self.v_proj_ctx = None
            self.gate_proj = self.up_proj = self.down_proj = None

            qkv_cpu = torch.cat(
                (
                    pop_raw("self_attn.q_proj.weight"),
                    pop_raw("self_attn.k_proj.weight"),
                    pop_raw("self_attn.v_proj.weight"),
                ),
                dim=0,
            )
            self.qkv_q, self.qkv_sz = pack_q4(qkv_cpu)
            del qkv_cpu

            kv_ctx_cpu = torch.cat(
                (
                    pop_raw("self_attn.k_proj_ctx.weight"),
                    pop_raw("self_attn.v_proj_ctx.weight"),
                ),
                dim=0,
            )
            self.kv_ctx_q, self.kv_ctx_sz = pack_q4(kv_ctx_cpu)
            del kv_ctx_cpu

            self.o_q, self.o_sz = pack_q4(pop_raw("self_attn.o_proj.weight"))
            self.gate_q, self.gate_sz = pack_q4(pop_raw("mlp.gate_proj.weight"))
            self.up_q, self.up_sz = pack_q4(pop_raw("mlp.up_proj.weight"))
            self.down_q, self.down_sz = pack_q4(pop_raw("mlp.down_proj.weight"))
        else:
            self.qkv_q = self.qkv_sz = self.kv_ctx_q = self.kv_ctx_sz = None
            self.o_q = self.o_sz = self.gate_q = self.gate_sz = None
            self.up_q = self.up_sz = self.down_q = self.down_sz = None

            self.q_proj = get_h("self_attn.q_proj.weight")
            self.k_proj = get_h("self_attn.k_proj.weight")
            self.v_proj = get_h("self_attn.v_proj.weight")
            self.o_proj = get_h("self_attn.o_proj.weight")
            self.k_proj_ctx = get_h("self_attn.k_proj_ctx.weight")
            self.v_proj_ctx = get_h("self_attn.v_proj_ctx.weight")
            self.gate_proj = get_h("mlp.gate_proj.weight")
            self.up_proj = get_h("mlp.up_proj.weight")
            self.down_proj = get_h("mlp.down_proj.weight")

        self.rope = RoPE(device, self.rope_settings)

        if self.is_local:
            self.k_ring = torch.zeros(
                (1, DSPARK_RING_SIZE, self.num_kv_heads, self.head_dim),
                dtype=torch.half,
                device=device,
            )
            self.v_ring = torch.zeros(
                (1, DSPARK_RING_SIZE, self.num_kv_heads, self.head_dim),
                dtype=torch.half,
                device=device,
            )

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device

    @override
    def unload(self):
        self.rope = None
        self.k_ring = None
        self.v_ring = None
        self._compact_q4 = False
        for attr in (
            "dflare_norm_w", "input_ln_w", "post_ln_w",
            "q_proj", "k_proj", "v_proj", "o_proj",
            "k_proj_ctx", "v_proj_ctx",
            "q_norm_w", "k_norm_w", "k_norm_ctx_w",
            "gate_proj", "up_proj", "down_proj",
            "qkv_q", "qkv_sz", "kv_ctx_q", "kv_ctx_sz",
            "o_q", "o_sz", "gate_q", "gate_sz",
            "up_q", "up_sz", "down_q", "down_sz",
        ):
            setattr(self, attr, None)
        self.device = None

    def _apply_rope(
        self,
        q: torch.Tensor | None,
        k: torch.Tensor,
        positions: torch.Tensor,
        q_norm_w: torch.Tensor | None = None,
        k_norm_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        # q: (B, T, Hq, D) or None, k: (B, T, Hkv, D), positions: (B,) int32
        if q is not None:
            ext.rope(
                q, q, k, k,
                self.rope.inv_freq, 0, positions, None,
                int(RopeStyle.NEOX), 1.0, q_norm_w, k_norm_w,
                self.rms_norm_eps, 0.0, 0.0, 0, 1, 0,
            )
            return q, k
        ext.rope(
            k, k, None, None,
            self.rope.inv_freq, 0, positions, None,
            int(RopeStyle.NEOX), 1.0, k_norm_w, None,
            self.rms_norm_eps, 0.0, 0.0, 0, 1, 0,
        )
        return None, k

    def update_ctx_kv(
        self,
        targets: torch.Tensor | list[torch.Tensor],
        alpha: torch.Tensor,
        cache: Cache,
        block_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
    ):
        if isinstance(targets, (list, tuple)):
            bsz, seqlen, _ = targets[0].shape
            ctx = _mix_rmsnorm_taps(list(targets), alpha, self.dflare_norm_w, self.rms_norm_eps)
        else:
            bsz, seqlen, _, _ = targets.shape
            ctx = _mix_rmsnorm(targets, alpha, self.dflare_norm_w, self.rms_norm_eps)

        use_v3 = _use_dspark_v3_ops()
        if self._compact_q4:
            kv_dim = self.num_kv_heads * self.head_dim
            if use_v3 and ctx.is_cuda and hasattr(ext, "inkling2_dspark_q4_kv_split"):
                k_flat, v_flat = ext.inkling2_dspark_q4_kv_split(
                    ctx, self.kv_ctx_q, self.kv_ctx_sz, kv_dim, self._q4_group_size
                )
                k_ctx = k_flat.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
                v_ctx = v_flat.view(bsz, seqlen, self.num_kv_heads, self.head_dim)
            else:
                kv = _q4_linear(ctx, self.kv_ctx_q, self.kv_ctx_sz, self._q4_group_size)
                k_ctx = kv[..., :kv_dim].view(bsz, seqlen, self.num_kv_heads, self.head_dim).contiguous()
                v_ctx = kv[..., kv_dim:].view(bsz, seqlen, self.num_kv_heads, self.head_dim).contiguous()
        else:
            k_ctx = F.linear(ctx, self.k_proj_ctx).view(bsz, seqlen, self.num_kv_heads, self.head_dim).contiguous()
            v_ctx = F.linear(ctx, self.v_proj_ctx).view(bsz, seqlen, self.num_kv_heads, self.head_dim).contiguous()

        seqlens_dev = cache_seqlens.to(device=self.device, dtype=torch.int32)
        _, k_ctx = self._apply_rope(None, k_ctx, seqlens_dev, k_norm_w=self.k_norm_ctx_w)

        if self.is_local:
            if self.k_ring.shape[0] < bsz:
                self.k_ring = torch.zeros(
                    (bsz, DSPARK_RING_SIZE, self.num_kv_heads, self.head_dim),
                    dtype=torch.half,
                    device=self.device,
                )
                self.v_ring = torch.zeros_like(self.k_ring)
            if use_v3 and k_ctx.is_cuda and hasattr(ext, "inkling2_dspark_ring_kv_update"):
                ext.inkling2_dspark_ring_kv_update(k_ctx, v_ctx, self.k_ring, self.v_ring, seqlens_dev)
            else:
                ring_k, ring_v = k_ctx, v_ctx
                ring_seqlen = seqlen
                ring_seqlens_dev = seqlens_dev
                ring_seqlens_host = cache_seqlens
                if seqlen > DSPARK_RING_SIZE:
                    drop = seqlen - DSPARK_RING_SIZE
                    ring_k = k_ctx[:, drop:].contiguous()
                    ring_v = v_ctx[:, drop:].contiguous()
                    ring_seqlen = DSPARK_RING_SIZE
                    ring_seqlens_dev = seqlens_dev + drop
                    ring_seqlens_host = cache_seqlens + drop
                if _use_fused_ops() and has_triton and ring_k.is_cuda:
                    block_d = min(128, triton.next_power_of_2(self.head_dim))
                    _dspark_ring_kv_update_kernel[(bsz * ring_seqlen, self.num_kv_heads, triton.cdiv(self.head_dim, block_d))](
                        ring_k, ring_v, self.k_ring, self.v_ring, ring_seqlens_dev, ring_seqlen,
                        n_kv_heads=self.num_kv_heads,
                        ring_size=DSPARK_RING_SIZE,
                        ring_mask=DSPARK_RING_SIZE - 1,
                        head_dim=self.head_dim,
                        BLOCK_D=block_d,
                        num_warps=4,
                    )
                else:
                    mask = DSPARK_RING_SIZE - 1
                    for b in range(bsz):
                        p0 = int(ring_seqlens_host[b].item())
                        idx = (torch.arange(p0, p0 + ring_seqlen, device=self.device) & mask)
                        self.k_ring[b].index_copy_(0, idx, ring_k[b])
                        self.v_ring[b].index_copy_(0, idx, ring_v[b])
        else:
            layer = cache.layers[(self.layer_idx, 0)]
            bt_dev = block_table.to(device=self.device, dtype=torch.int32)
            if isinstance(layer, CacheLayer_quant) and layer.compand_a == 0.0:
                layer.update_kv_direct(seqlens_dev, bt_dev, k_ctx, v_ctx, seqlen)
            else:
                k_cache, v_cache = layer.get_kv(seqlens_dev, bt_dev, -1)
                page_size = k_cache.shape[1]
                block_d = min(128, self.head_dim)
                _paged_kv_update_kernel[(bsz * seqlen, self.num_kv_heads, triton.cdiv(self.head_dim, block_d))](
                    k_ctx, v_ctx, k_cache, v_cache, bt_dev, seqlens_dev, bt_dev.shape[1], seqlen,
                    self.num_kv_heads, page_size, self.head_dim, block_d,
                    num_warps=4,
                )
                layer.update_kv(seqlens_dev, bt_dev, k_cache, v_cache, seqlen)

    def forward_block(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        bsz, block_len, _ = x.shape
        use_fused = _use_fused_ops()
        use_v3 = _use_dspark_v3_ops()
        h_norm = _rmsnorm_fast(x, self.input_ln_w, self.rms_norm_eps)
        if self._compact_q4:
            q_dim = self.num_q_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            if use_v3 and h_norm.is_cuda and hasattr(ext, "inkling2_dspark_q4_qkv_split"):
                q_flat, k_flat, v_flat = ext.inkling2_dspark_q4_qkv_split(
                    h_norm, self.qkv_q, self.qkv_sz, q_dim, kv_dim, self._q4_group_size
                )
                q = q_flat.view(bsz, block_len, self.num_q_heads, self.head_dim)
                k_blk = k_flat.view(bsz, block_len, self.num_kv_heads, self.head_dim)
                v_blk = v_flat.view(bsz, block_len, self.num_kv_heads, self.head_dim)
            else:
                qkv = _q4_linear(h_norm, self.qkv_q, self.qkv_sz, self._q4_group_size)
                q = qkv[..., :q_dim].view(bsz, block_len, self.num_q_heads, self.head_dim).contiguous()
                k_blk = qkv[..., q_dim : q_dim + kv_dim].view(bsz, block_len, self.num_kv_heads, self.head_dim).contiguous()
                v_blk = qkv[..., q_dim + kv_dim :].view(bsz, block_len, self.num_kv_heads, self.head_dim).contiguous()
        else:
            q = F.linear(h_norm, self.q_proj).view(bsz, block_len, self.num_q_heads, self.head_dim).contiguous()
            k_blk = F.linear(h_norm, self.k_proj).view(bsz, block_len, self.num_kv_heads, self.head_dim).contiguous()
            v_blk = F.linear(h_norm, self.v_proj).view(bsz, block_len, self.num_kv_heads, self.head_dim).contiguous()

        seqlens_host = params["cache_seqlens"]
        seqlens_dev = get_for_device(params, "cache_seqlens", self.device)
        q, k_blk = self._apply_rope(q, k_blk, seqlens_dev, q_norm_w=self.q_norm_w, k_norm_w=self.k_norm_w)

        if self.is_local:
            # Non-causal attention over [last <= (sliding_window - 1) ctx rows ++ block_len rows]
            if (
                use_v3
                and (_use_dspark_hip_swa() or not has_triton)
                and q.is_cuda
                and self.head_dim == 128
                and (self.num_q_heads % self.num_kv_heads == 0)
                and hasattr(ext, "inkling2_dspark_swa_block_attn")
            ):
                attn_out = ext.inkling2_dspark_swa_block_attn(
                    q, self.k_ring, self.v_ring, k_blk, v_blk,
                    seqlens_dev, self.sliding_window, self.sm_scale,
                ).reshape(bsz, block_len, -1)
            elif (
                use_fused
                and has_triton
                and q.is_cuda
                and block_len <= 16
                and self.head_dim >= 16
                and (self.head_dim & (self.head_dim - 1)) == 0
                and (self.num_q_heads % self.num_kv_heads == 0)
            ):
                attn_out = _dspark_swa_block_attn(
                    q, self.k_ring, self.v_ring, k_blk, v_blk,
                    seqlens_dev, self.sliding_window, self.sm_scale,
                ).reshape(bsz, block_len, -1)
            else:
                outs = []
                mask = DSPARK_RING_SIZE - 1
                rep = self.num_q_heads // self.num_kv_heads
                for b in range(bsz):
                    p0 = int(seqlens_host[b].item())
                    hist = min(self.sliding_window - 1, p0)
                    if hist > 0:
                        idx = (torch.arange(p0 - hist, p0, device=self.device) & mask)
                        k_cat = torch.cat((self.k_ring[b].index_select(0, idx), k_blk[b]), dim=0)
                        v_cat = torch.cat((self.v_ring[b].index_select(0, idx), v_blk[b]), dim=0)
                    else:
                        k_cat = k_blk[b]
                        v_cat = v_blk[b]
                    # (1, Hq, block_len, D) x (1, Hq, kv_len, D) via SDPA (non-causal)
                    qb = q[b].transpose(0, 1).unsqueeze(0)
                    kb = k_cat.transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
                    vb = v_cat.transpose(0, 1).repeat_interleave(rep, dim=0).unsqueeze(0)
                    ob = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False, scale=self.sm_scale)
                    outs.append(ob.squeeze(0).transpose(0, 1))
                attn_out = torch.stack(outs, dim=0).reshape(bsz, block_len, -1)
        else:
            cache = params["cache"]
            layer = cache.layers[(self.layer_idx, 0)]
            bt_dev = get_for_device(params, "block_table", self.device)
            if isinstance(layer, CacheLayer_quant) and layer.compand_a == 0.0:
                layer.update_kv_direct(seqlens_dev, bt_dev, k_blk, v_blk, block_len)
                qkv = layer.get_qkv()
                qk, sk, qv, sv, k_bits, v_bits = qkv[:6]
                attn_out = paged_attn_triton_decode(
                    q=q, k=None, v=None,
                    k_cache=qk, v_cache=qv,
                    block_table=bt_dev, cache_seqlens=seqlens_dev,
                    causal=False, softmax_scale=self.sm_scale,
                    qc=(sk, sv, k_bits, v_bits),
                    codebook=qkv[6] if len(qkv) >= 7 else None,
                    polynomial=qkv[7] if len(qkv) >= 8 else None,
                    pre_appended_len=block_len,
                    n_kv_heads_override=self.num_kv_heads,
                )
            else:
                k_cache, v_cache = layer.get_kv(seqlens_dev, bt_dev, -1)
                attn_out = paged_attn_triton_decode(
                    q=q, k=k_blk, v=v_blk,
                    k_cache=k_cache, v_cache=v_cache,
                    block_table=bt_dev, cache_seqlens=seqlens_dev,
                    causal=False, softmax_scale=self.sm_scale,
                )
            attn_out = attn_out.reshape(bsz, block_len, -1)

        if self._compact_q4:
            x = _q4_linear(attn_out.to(torch.half), self.o_q, self.o_sz, self._q4_group_size, residual=x)
            m_in = _rmsnorm_fast(x, self.post_ln_w, self.rms_norm_eps)
            act = _q4_gate_up_silu(
                m_in, self.gate_q, self.gate_sz, self.up_q, self.up_sz, self._q4_group_size
            )
            x = _q4_linear(act, self.down_q, self.down_sz, self._q4_group_size, residual=x)
            return x

        x = x + F.linear(attn_out.to(torch.half), self.o_proj)

        # Standard dense SwiGLU MLP (no softcap in MTP drafter)
        m_in = _rmsnorm_fast(x, self.post_ln_w, self.rms_norm_eps)
        g = F.linear(m_in, self.gate_proj)
        u = F.linear(m_in, self.up_proj)
        if (
            use_fused
            and g.is_cuda
            and g.dtype == torch.half
            and u.dtype == torch.half
            and g.is_contiguous()
            and u.is_contiguous()
            and (g.numel() % 2 == 0)
            and hasattr(ext, "silu_mul")
        ):
            ext.silu_mul(g, u, g, 0.0)
            act = g
        else:
            act = (F.silu(g.float()) * u.float()).to(torch.half)
        x = x + F.linear(act, self.down_proj)
        return x

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return self.forward_block(x, params)


class Inkling2MTPModel(Model):
    """Inkling-2-Mini DSpark block drafter loaded directly from BF16 mtp.safetensors."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        mtp = config.mtp_config
        if not isinstance(mtp, dict):
            raise ValueError("Inkling2MTPModel requires mtp_config in config.json")

        self.hidden_size = int(mtp["hidden_size"])
        self.num_layers = int(mtp["num_hidden_layers"])
        self.num_q_heads = int(mtp["num_attention_heads"])
        self.num_kv_heads = int(mtp["num_key_value_heads"])
        self.head_dim = int(mtp["head_dim"])
        self.intermediate_size = int(mtp["intermediate_size"])
        self.rms_norm_eps = float(mtp.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(mtp.get("rope_theta", 1000000.0))
        self.local_layer_ids = frozenset(int(i) for i in mtp.get("local_layer_ids", [0, 2]))
        self.sliding_window = int(mtp.get("sliding_window_size", 1024))
        self.block_size = int(mtp.get("block_size", 8))
        self.markov_rank = int(mtp.get("markov_rank", 256))
        self.target_layer_ids = [int(i) for i in mtp.get("target_layer_ids", [5, 23, 41, 48])]
        self.mtp_path = os.path.join(config.directory, "mtp.safetensors")

        # Generator reads draft_model.config.block_size
        self.config.block_size = self.block_size

        rope_settings = RopeSettings(
            head_dim=self.head_dim,
            rope_theta=self.rope_theta,
            rope_style=RopeStyle.NEOX,
            max_position_embeddings=int(mtp.get("max_position_embeddings", 1048576)),
        )

        self.layers: list[Inkling2DSparkLayer] = []
        for idx in range(self.num_layers):
            layer = Inkling2DSparkLayer(
                config=config,
                key=f"mtp.layers.{idx}",
                layer_idx=idx,
                is_local=(idx in self.local_layer_ids),
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                sliding_window=self.sliding_window,
                rms_norm_eps=self.rms_norm_eps,
                rope_settings=rope_settings,
            )
            self.layers.append(layer)
            self.modules.append(layer)

        self.last_kv_module_idx = len(self.modules) - 1
        self.logit_layer_idx = None

        self.fuse_alpha: torch.Tensor | None = None
        self.mask_embed: torch.Tensor | None = None
        self.final_norm_w: torch.Tensor | None = None
        self.markov_dflare_norm_w: torch.Tensor | None = None
        self.markov_w1: torch.Tensor | None = None
        self._markov_w1_pinned: torch.Tensor | None = None
        self._markov_w1_mode: str = "gpu"
        self.rnn_proj_w: torch.Tensor | None = None
        self.rnn_proj_w_i8: torch.Tensor | None = None
        self.rnn_proj_s: torch.Tensor | None = None
        self.rnn_proj_b: torch.Tensor | None = None
        self.hidden_out_w: torch.Tensor | None = None
        self.hidden_out_b: torch.Tensor | None = None

        # Pre-folded target_lm_head @ hidden_out for ultra-fast Markov bias GEMV
        self._folded_w: torch.Tensor | None = None
        self._folded_w_i8: torch.Tensor | None = None
        self._folded_w_scale: torch.Tensor | None = None
        self._folded_b: torch.Tensor | None = None
        self._compact_enabled: bool = False
        self._f_rnn: torch.Tensor | None = None
        self._device: torch.device | None = None
        self.attached_model = None

        self.caps.update({
            "supports_tp": False,
            "autosplit_load_fwd": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": self.block_size - 1,
        })
        self.draft_verifier_params.update({
            "export_state_layers": set(self.target_layer_ids),
        })

    def attach_to(self, target):
        self.attached_model = weakref.ref(target)
        if self._device is not None and self.hidden_out_w is not None:
            self._build_folded_markov(target)

    def _lm_head_raw(self, target, x: torch.Tensor) -> torch.Tensor:
        """Project hidden states through target lm_head WITHOUT final softcap."""
        lm = target.modules[target.logit_layer_idx]
        x = lm.prepare_for_device(x.to(torch.half), {})
        saved_softcap = lm.softcap
        lm.softcap = 0.0
        try:
            return lm.forward(x, {})
        finally:
            lm.softcap = saved_softcap

    def _bind_markov_w1(self, raw_w1: torch.Tensor, dev: torch.device, compact: bool):
        """Place markov_w1 ([V, 256]) in pinned zero-copy host RAM, CPU RAM, or GPU VRAM."""
        self._markov_w1_pinned = None
        mode = _dspark_markov_w1_mode() if compact else "gpu"

        if mode == "gpu" or dev.type != "cuda":
            if mode == "cpu" and dev.type == "cpu":
                self.markov_w1 = raw_w1.to(device="cpu", dtype=torch.half).contiguous()
                self._markov_w1_mode = "cpu"
                return
            self.markov_w1 = raw_w1.to(device=dev, dtype=torch.half).contiguous()
            self._markov_w1_mode = "gpu" if dev.type == "cuda" else "cpu"
            return

        w1_cpu = raw_w1.to(device="cpu", dtype=torch.half).contiguous()
        if mode in ("auto", "pinned") and hasattr(ext, "pinned_cuda_view"):
            try:
                p = torch.empty(w1_cpu.shape, dtype=torch.half, device="cpu", pin_memory=True)
                p.copy_(w1_cpu)
                del w1_cpu
                dev_idx = dev.index if dev.index is not None else 0
                view = ext.pinned_cuda_view(p, dev_idx)
                # Self-verify zero-copy GPU read of row 0 before committing
                probe_idx = torch.zeros((1,), dtype=torch.long, device=dev)
                probe_row = F.embedding(probe_idx, view).cpu()[0]
                if torch.equal(probe_row, p[0]):
                    self._markov_w1_pinned = p
                    self.markov_w1 = view
                    self._markov_w1_mode = "pinned"
                    return
                # Probe mismatch: fall back safely to CPU embedding
                self.markov_w1 = p
                self._markov_w1_mode = "cpu"
                return
            except Exception:
                # Fall back cleanly to CPU embedding (still 0 MiB GPU VRAM)
                w1_cpu = raw_w1.to(device="cpu", dtype=torch.half).contiguous()

        self.markov_w1 = w1_cpu
        self._markov_w1_mode = "cpu"

    @torch.no_grad()
    def _build_folded_markov(self, target):
        """Precompute lm_head(hidden_out.weight.T) and lm_head(hidden_out.bias) with low peak VRAM."""
        lm = target.modules[target.logit_layer_idx]
        if lm.device is None:
            return

        dev = self._device
        if dev.type == "cuda":
            # Release any reserved-unallocated blocks (e.g. post-model.load()) before
            # allocating _folded_w_i8 so 256K pure-GPU startup stays within VRAM headroom.
            torch.cuda.empty_cache()

        b_in = self.hidden_out_b.view(1, 1, -1).to(device=dev, dtype=torch.half).contiguous()
        fb = self._lm_head_raw(target, b_in).view(-1).contiguous().to(device=dev, dtype=torch.half)
        del b_in
        self._folded_b = fb

        V = int(fb.shape[0])
        R = int(self.hidden_out_w.shape[1])
        # Keep chunk_r <= 8 (<= native_smallm_max_rows) so lm_head uses its zero-scratch
        # head_repacked/smallm kernel instead of reconstruct_hgemm (~144 MiB temp w_).
        chunk_r = 8

        use_i8 = (
            self._compact_enabled
            and _dspark_folded_quant() == "int8"
            and (dev.type != "cuda" or hasattr(ext, "inkling2_markov_bias_argmax_i8"))
        )

        if use_i8:
            # Stage lm_head(hidden_out.T) in 8-col chunks (~3 MiB GPU temp) on CPU, then
            # quantize rowwise to INT8 in 8K-vocab slices (~4 MiB GPU temp).
            fw_cpu = torch.empty((V, R), dtype=torch.half, device="cpu")
            for c0 in range(0, R, chunk_r):
                c1 = min(R, c0 + chunk_r)
                w_chunk = self.hidden_out_w[:, c0:c1].T.unsqueeze(0).to(device=dev, dtype=torch.half).contiguous()
                out_chunk = self._lm_head_raw(target, w_chunk).squeeze(0).T
                fw_cpu[:, c0:c1].copy_(out_chunk.to(device="cpu", dtype=torch.half))
                del w_chunk, out_chunk

            fw_i8 = torch.empty((V, R), dtype=torch.int8, device=dev)
            fw_scale = torch.empty((V,), dtype=torch.half, device=dev)
            v_chunk = 8192
            for v0 in range(0, V, v_chunk):
                v1 = min(V, v0 + v_chunk)
                sl = fw_cpu[v0:v1].to(device=dev)
                q_sl, s_sl = quantize_i8_rowwise(sl)
                fw_i8[v0:v1].copy_(q_sl)
                fw_scale[v0:v1].copy_(s_sl)
                del sl, q_sl, s_sl
            del fw_cpu

            self._folded_w = None
            self._folded_w_i8 = fw_i8
            self._folded_w_scale = fw_scale
        else:
            # Chunked FP16 build eliminates both the 144 MiB reconstruct_hgemm temp and double 98 MiB copy
            fw = torch.empty((V, R), dtype=torch.half, device=dev)
            for c0 in range(0, R, chunk_r):
                c1 = min(R, c0 + chunk_r)
                w_chunk = self.hidden_out_w[:, c0:c1].T.unsqueeze(0).to(device=dev, dtype=torch.half).contiguous()
                out_chunk = self._lm_head_raw(target, w_chunk).squeeze(0).T
                fw[:, c0:c1].copy_(out_chunk.to(device=dev, dtype=torch.half))
                del w_chunk, out_chunk

            self._folded_w = fw
            self._folded_w_i8 = None
            self._folded_w_scale = None

        if dev.type == "cuda":
            torch.cuda.empty_cache()

    @override
    def load(self, device: torch.device | str | None = None, **kwargs):
        if device is None:
            dev = torch.device("cuda:0")
        elif isinstance(device, str):
            dev = torch.device(device)
        else:
            dev = device
        self._device = dev
        self.output_device = dev
        self.active_devices = [dev.index if dev.index is not None else 0]

        if not os.path.isfile(self.mtp_path):
            raise FileNotFoundError(f"Inkling2 DSpark weights not found: {self.mtp_path}")
        state = load_file(self.mtp_path, device="cpu")

        compact = _use_dspark_compact()
        self._compact_enabled = compact
        compact_q4 = compact and (dev.type != "cuda" or _has_dspark_q4_ext())
        q4_group = _dspark_q4_group_size()
        q4_clip = _dspark_q4_clip()

        self.fuse_alpha = torch.softmax(state.pop("fuse_weight").float(), dim=-1).to(device=dev)
        self.mask_embed = state.pop("mask_embed").to(device=dev, dtype=torch.half).contiguous()
        self.final_norm_w = state.pop("norm.weight").to(device=dev, dtype=torch.half).contiguous()
        self.markov_dflare_norm_w = state.pop("markov_head.dflare_norm.weight").to(device=dev, dtype=torch.half).contiguous()

        raw_w1 = state.pop("markov_head.markov_w1.weight")
        self._bind_markov_w1(raw_w1, dev, compact=compact)
        del raw_w1

        raw_rnn_w = state.pop("markov_head.rnn_proj.weight")
        self.rnn_proj_b = state.pop("markov_head.rnn_proj.bias").to(device=dev, dtype=torch.half).contiguous()
        use_rnn_i8 = compact and (
            dev.type != "cuda" or hasattr(ext, "inkling2_dspark_markov_rnn_step_i8")
        )
        if use_rnn_i8:
            rnn_tmp = raw_rnn_w.to(device=dev, dtype=torch.half).contiguous()
            self.rnn_proj_w_i8, self.rnn_proj_s = quantize_i8_rowwise(rnn_tmp)
            self.rnn_proj_w = None
            del rnn_tmp
        else:
            self.rnn_proj_w = raw_rnn_w.to(device=dev, dtype=torch.half).contiguous()
            self.rnn_proj_w_i8 = None
            self.rnn_proj_s = None
        del raw_rnn_w

        # Keep hidden_out on CPU in compact mode (0 MiB GPU; projected in 32-col chunks on attach)
        ho_dev = torch.device("cpu") if compact else dev
        self.hidden_out_w = state.pop("markov_head.hidden_out.weight").to(device=ho_dev, dtype=torch.half).contiguous()
        self.hidden_out_b = state.pop("markov_head.hidden_out.bias").to(device=ho_dev, dtype=torch.half).contiguous()

        for layer in self.layers:
            layer.bind_weights(
                state,
                dev,
                compact_q4=compact_q4,
                q4_group_size=q4_group,
                q4_clip=q4_clip,
                consume=True,
            )
        del state

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Allocate any attached caches (only global layer 1 has kv_cache=True)
        for ref in self.cache_weakrefs.values():
            cache = ref()
            if cache is not None:
                for cl in cache.layers.values():
                    cl.alloc(dev)
                cache.initialized = True

        if self.attached_model is not None:
            target = self.attached_model()
            if target is not None:
                self._build_folded_markov(target)

    @override
    def unload(self):
        for layer in self.layers:
            layer.unload()
        for attr in (
            "fuse_alpha", "mask_embed", "final_norm_w", "markov_dflare_norm_w",
            "markov_w1", "_markov_w1_pinned",
            "rnn_proj_w", "rnn_proj_w_i8", "rnn_proj_s", "rnn_proj_b",
            "hidden_out_w", "hidden_out_b",
            "_folded_w", "_folded_w_i8", "_folded_w_scale", "_folded_b", "_f_rnn",
        ):
            setattr(self, attr, None)
        self._markov_w1_mode = "gpu"
        self._compact_enabled = False
        for ref in self.cache_weakrefs.values():
            cache = ref()
            if cache is not None:
                for cl in cache.layers.values():
                    cl.free()
                cache.initialized = False
        self._device = None

    def vram_summary(self) -> dict:
        """Exact non-KV GPU VRAM and host RAM byte accounting for diagnostics."""
        def _nbytes(t: torch.Tensor | None, on_gpu: bool) -> int:
            if t is None:
                return 0
            # pinned_cuda_view aliases host memory (0 GPU VRAM)
            if t is self.markov_w1 and self._markov_w1_mode == "pinned":
                return 0 if on_gpu else (t.numel() * t.element_size())
            is_gpu = t.is_cuda
            return (t.numel() * t.element_size()) if (is_gpu == on_gpu) else 0

        layer_gpu = 0
        rings_gpu = 0
        for layer in self.layers:
            for attr in (
                "dflare_norm_w", "input_ln_w", "post_ln_w",
                "q_proj", "k_proj", "v_proj", "o_proj",
                "k_proj_ctx", "v_proj_ctx",
                "q_norm_w", "k_norm_w", "k_norm_ctx_w",
                "gate_proj", "up_proj", "down_proj",
                "qkv_q", "qkv_sz", "kv_ctx_q", "kv_ctx_sz",
                "o_q", "o_sz", "gate_q", "gate_sz",
                "up_q", "up_sz", "down_q", "down_sz",
            ):
                layer_gpu += _nbytes(getattr(layer, attr, None), True)
            rings_gpu += _nbytes(layer.k_ring, True) + _nbytes(layer.v_ring, True)

        folded_gpu = (
            _nbytes(self._folded_w, True)
            + _nbytes(self._folded_w_i8, True)
            + _nbytes(self._folded_w_scale, True)
            + _nbytes(self._folded_b, True)
        )
        markov_w1_gpu = _nbytes(self.markov_w1, True)
        markov_w1_cpu = _nbytes(self.markov_w1, False)
        rnn_gpu = (
            _nbytes(self.rnn_proj_w, True)
            + _nbytes(self.rnn_proj_w_i8, True)
            + _nbytes(self.rnn_proj_s, True)
            + _nbytes(self.rnn_proj_b, True)
        )
        other_gpu = (
            _nbytes(self.fuse_alpha, True)
            + _nbytes(self.mask_embed, True)
            + _nbytes(self.final_norm_w, True)
            + _nbytes(self.markov_dflare_norm_w, True)
            + _nbytes(self.hidden_out_w, True)
            + _nbytes(self.hidden_out_b, True)
        )
        total_gpu = layer_gpu + rings_gpu + folded_gpu + markov_w1_gpu + rnn_gpu + other_gpu
        mib = 1048576.0
        return {
            "compact": self._compact_enabled,
            "layer_q4": bool(self.layers and self.layers[0]._compact_q4),
            "q4_group_size": self.layers[0]._q4_group_size if self.layers else None,
            "markov_w1_mode": self._markov_w1_mode,
            "folded_quant": "int8" if self._folded_w_i8 is not None else ("fp16" if self._folded_w is not None else "none"),
            "rnn_proj_quant": "int8" if self.rnn_proj_w_i8 is not None else "fp16",
            "layers_gpu_mib": round(layer_gpu / mib, 3),
            "rings_gpu_mib": round(rings_gpu / mib, 3),
            "folded_gpu_mib": round(folded_gpu / mib, 3),
            "markov_w1_gpu_mib": round(markov_w1_gpu / mib, 3),
            "markov_w1_cpu_mib": round(markov_w1_cpu / mib, 3),
            "rnn_gpu_mib": round(rnn_gpu / mib, 3),
            "other_gpu_mib": round(other_gpu / mib, 3),
            "total_non_kv_gpu_mib": round(total_gpu / mib, 3),
        }

    @override
    def prepare_layer_map(self):
        # DSpark drafter always runs its 3 physical layers once (never inherits target layer_map)
        self.fwd_modules = [(m, 0, idx) for idx, m in enumerate(self.modules)]
        self.last_kv_module_idx_instance = (self.last_kv_module_idx, 0)

    def update_kv_from_target(
        self,
        target_hidden: list[torch.Tensor],
        cache: Cache,
        params: dict,
        lengths: list[int] | None = None,
    ):
        """Update all 3 drafter layers' ctx KV and stage f_rnn for the next draft round."""
        if not target_hidden or len(target_hidden) != len(self.target_layer_ids):
            raise ValueError(
                f"Inkling2 DSpark expected {len(self.target_layer_ids)} tap tensors, got {0 if not target_hidden else len(target_hidden)}"
            )
        if lengths is not None:
            max_len = max(lengths)
            target_hidden = [t[:, :max_len] for t in target_hidden]

        # Keep taps as a list on drafter device (zero torch.stack copy; avoids ~90 MiB prefill peak)
        taps_dev = [t if t.device == self._device else t.to(self._device) for t in target_hidden]
        bsz = taps_dev[0].shape[0]

        # Compute f_rnn from the last accepted/prefilled token of each sequence
        if lengths is not None:
            idx = torch.tensor([max(0, l - 1) for l in lengths], dtype=torch.long, device=self._device)
            b_idx = torch.arange(bsz, device=self._device)
            last_taps = [t[b_idx, idx] for t in taps_dev]
        else:
            last_taps = [t[:, -1] for t in taps_dev]
        self._f_rnn = _mix_rmsnorm_taps(last_taps, self.fuse_alpha[-1], self.markov_dflare_norm_w, self.rms_norm_eps)

        block_table = params["block_table"]
        cache_seqlens = params["cache_seqlens"]
        for i, layer in enumerate(self.layers):
            layer.update_ctx_kv(taps_dev, self.fuse_alpha[i], cache, block_table, cache_seqlens)

    @override
    @torch.inference_mode
    def forward(self, input_ids: torch.Tensor, params: dict, **kwargs) -> torch.Tensor:
        """Draft-block forward: [anchor_emb, mask_embed x (block_size - 1)] -> 3 layers -> final norm."""
        target = self.attached_model()
        assert target is not None, "Inkling2MTPModel must be attached to target model"
        if self._folded_w is None and self._folded_w_i8 is None:
            self._build_folded_markov(target)

        bsz = input_ids.shape[0]
        params["dspark_anchor_ids"] = input_ids

        # Embed anchor using target's embed + embed_norm (matches sglang get_draft_input_embeddings)
        emb = target.embed.forward(input_ids.to(target.embed.device), {})
        emb = emb.to(target.embed_norm.device)
        emb = target.embed_norm.embed_norm.forward(emb, {}, out_dtype=torch.half).to(self._device)

        x = self.mask_embed.view(1, 1, self.hidden_size).expand(bsz, self.block_size, self.hidden_size).clone()
        x[:, :1, :] = emb[:, -1:, :]

        for layer in self.layers:
            x = layer.forward_block(x, params)
        return _rmsnorm_fast(x, self.final_norm_w, self.rms_norm_eps)

    def _markov_rnn_step_fallback(
        self,
        prev_tok: torch.Tensor,
        rnn_state: torch.Tensor,
        step_h: torch.Tensor,
        f_rnn: torch.Tensor,
        use_fused_rnn_i8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if use_fused_rnn_i8:
            if self.markov_w1.is_cuda:
                return ext.inkling2_dspark_markov_rnn_step_i8(
                    self.markov_w1,
                    prev_tok,
                    rnn_state,
                    step_h,
                    f_rnn,
                    self.rnn_proj_w_i8,
                    self.rnn_proj_s,
                    self.rnn_proj_b,
                )
            prev_emb = F.embedding(prev_tok.cpu(), self.markov_w1).to(device=self._device, dtype=torch.half)
            return ext.inkling2_dspark_markov_rnn_step_i8(
                prev_emb,
                None,
                rnn_state,
                step_h,
                f_rnn,
                self.rnn_proj_w_i8,
                self.rnn_proj_s,
                self.rnn_proj_b,
            )
        if self.markov_w1.device == prev_tok.device:
            prev_emb = F.embedding(prev_tok, self.markov_w1)
        else:
            prev_emb = F.embedding(prev_tok.to(self.markov_w1.device), self.markov_w1).to(
                device=self._device, dtype=torch.half
            )
        rnn_in = torch.cat((rnn_state, prev_emb, step_h, f_rnn), dim=-1)
        if self.rnn_proj_w_i8 is not None:
            w_deq = (self.rnn_proj_w_i8.float() * self.rnn_proj_s.float().unsqueeze(-1)).to(rnn_in.dtype)
            proj = F.linear(rnn_in, w_deq, self.rnn_proj_b).float()
        else:
            proj = F.linear(rnn_in, self.rnn_proj_w, self.rnn_proj_b).float()
        gate_raw, cand_raw, out_raw = proj.chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        next_state = (gate * rnn_state.float() + (1.0 - gate) * torch.tanh(cand_raw)).to(torch.half)
        latent = torch.tanh(out_raw).to(torch.half)
        return next_state, latent

    def _markov_logits_step_torch(
        self,
        base_logits_step: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        if self._folded_w_i8 is not None:
            fw = self._folded_w_i8.float() * self._folded_w_scale.float().unsqueeze(-1)
            bias = torch.addmm(self._folded_b.float(), latent.float(), fw.T)
            return base_logits_step.float() + bias
        bias = torch.addmm(self._folded_b, latent, self._folded_w.T).float()
        return base_logits_step.float() + bias

    def _markov_rollout_primary(
        self,
        anchor: torch.Tensor,
        sample_hidden: torch.Tensor,
        base_logits: torch.Tensor,
        f_rnn: torch.Tensor,
        block_len: int,
        softcap: float,
        need_stats: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        bsz, gamma, _ = sample_hidden.shape
        use_i8_markov = self._folded_w_i8 is not None
        use_fused_rnn_i8 = (
            _use_fused_ops()
            and self.rnn_proj_w_i8 is not None
            and self._device.type == "cuda"
            and hasattr(ext, "inkling2_dspark_markov_rnn_step_i8")
        )

        if (
            need_stats
            and use_i8_markov
            and use_fused_rnn_i8
            and self.markov_w1.is_cuda
            and base_logits.is_cuda
            and _use_dspark_v3_ops()
            and hasattr(ext, "inkling2_dspark_markov_sample_i8")
        ):
            return ext.inkling2_dspark_markov_sample_i8(
                anchor,
                sample_hidden,
                base_logits,
                f_rnn,
                self.markov_w1,
                self.rnn_proj_w_i8,
                self.rnn_proj_s,
                self.rnn_proj_b,
                self._folded_w_i8,
                self._folded_w_scale,
                self._folded_b,
                block_len,
                float(softcap),
            )

        out = torch.zeros((bsz, block_len), dtype=torch.long, device=self._device)
        out[:, 0] = anchor

        use_fused_markov = (
            not need_stats
            and _use_fused_ops()
            and base_logits.is_cuda
            and (
                hasattr(ext, "inkling2_markov_bias_argmax_i8")
                if use_i8_markov
                else hasattr(ext, "inkling2_markov_bias_argmax")
            )
        )
        if not use_fused_markov and base_logits.dtype != torch.float32:
            base_logits = base_logits.float()

        top2_ids = torch.full((bsz, gamma), -1, dtype=torch.long, device=self._device) if need_stats else None
        conf_p1 = torch.zeros((bsz, gamma), dtype=torch.float32, device=self._device) if need_stats else None
        conf_p2 = torch.zeros((bsz, gamma), dtype=torch.float32, device=self._device) if need_stats else None
        margins = torch.zeros((bsz, gamma), dtype=torch.float32, device=self._device) if need_stats else None
        saved_states = (
            torch.empty((bsz, gamma, self.markov_rank), dtype=torch.half, device=self._device)
            if need_stats
            else None
        )

        rnn_state = torch.zeros((bsz, self.markov_rank), dtype=torch.half, device=self._device)
        prev_tok = anchor
        for step in range(gamma):
            step_h = sample_hidden[:, step]
            rnn_state, latent = self._markov_rnn_step_fallback(
                prev_tok, rnn_state, step_h, f_rnn, use_fused_rnn_i8
            )
            if saved_states is not None:
                saved_states[:, step] = rnn_state

            if use_fused_markov:
                if use_i8_markov:
                    next_tok = ext.inkling2_markov_bias_argmax_i8(
                        base_logits[:, step],
                        latent,
                        self._folded_w_i8,
                        self._folded_w_scale,
                        self._folded_b,
                    )
                else:
                    next_tok = ext.inkling2_markov_bias_argmax(
                        base_logits[:, step], latent, self._folded_w, self._folded_b
                    )
            else:
                step_logits = self._markov_logits_step_torch(base_logits[:, step], latent)
                if need_stats:
                    k_top = min(2, int(step_logits.shape[-1]))
                    topv, topi = torch.topk(step_logits, k=k_top, dim=-1, largest=True, sorted=True)
                    next_tok = topi[:, 0]
                    scaled = (softcap * torch.tanh(step_logits / softcap)) if softcap > 0.0 else step_logits
                    probs = torch.softmax(scaled, dim=-1)
                    conf_p1[:, step] = probs.gather(-1, topi[:, 0:1]).squeeze(-1)
                    if k_top >= 2:
                        top2_ids[:, step] = topi[:, 1]
                        conf_p2[:, step] = probs.gather(-1, topi[:, 1:2]).squeeze(-1)
                        margins[:, step] = topv[:, 0] - topv[:, 1]
                else:
                    next_tok = torch.argmax(step_logits, dim=-1)
            out[:, step + 1] = next_tok
            prev_tok = next_tok

        return out, top2_ids, conf_p1, conf_p2, margins, saved_states

    @torch.inference_mode
    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        """Sequential RNN Markov sampling over slots 1..gamma (up to block_size - 1).

        Returns (B, block_size) ids [anchor, d_1, ..., d_gamma, ...]; generator crops anchor.
        """
        target = self.attached_model()
        assert target is not None
        bsz, block_len, _ = state.shape
        req_draft = int(params.get("num_draft_tokens", block_len - 1))
        gamma = max(0, min(block_len - 1, req_draft))

        anchor = params["dspark_anchor_ids"][:, -1].to(device=self._device, dtype=torch.long)
        if gamma == 0:
            out = torch.zeros((bsz, block_len), dtype=torch.long, device=self._device)
            out[:, 0] = anchor
            return out

        sample_hidden = state[:, 1 : 1 + gamma, :].contiguous()  # (B, gamma, H)
        base_logits = self._lm_head_raw(target, sample_hidden).to(self._device)  # (B, gamma, V)
        f_rnn = self._f_rnn[:bsz]
        softcap = float(params.get("dspark_softcap", _dspark_markov_softcap()))

        export_conf = bool(params.get("export_draft_conf", False))
        export_stats = bool(params.get("export_dspark_stats", False))
        adaptive = (
            not export_conf
            and _use_dspark_adaptive_depth()
            and not bool(params.get("disable_adaptive_depth", False))
        )
        # On the non-v3 fallback path, avoid full-vocab softmax overhead unless explicitly requested
        can_v3_fast = (
            self._folded_w_i8 is not None
            and self.rnn_proj_w_i8 is not None
            and self.markov_w1.is_cuda
            and base_logits.is_cuda
            and _use_dspark_v3_ops()
            and hasattr(ext, "inkling2_dspark_markov_sample_i8")
        )
        need_stats = export_conf or export_stats or (adaptive and (can_v3_fast or self._device.type == "cpu"))

        out, top2_ids, conf_p1, conf_p2, margins, _ = self._markov_rollout_primary(
            anchor, sample_hidden, base_logits, f_rnn, block_len, softcap, need_stats
        )

        if conf_p1 is not None:
            if export_conf or export_stats:
                draft_conf = torch.ones((bsz, block_len), dtype=torch.float32, device=self._device)
                draft_conf[:, 1 : 1 + gamma] = conf_p1
                params["draft_conf"] = draft_conf
            if export_stats:
                params["dspark_top2_ids"] = top2_ids
                params["dspark_conf_p1"] = conf_p1
                params["dspark_conf_p2"] = conf_p2
                params["dspark_margins"] = margins
            if adaptive:
                skip_thr = float(params.get("dspark_conf_skip", _dspark_conf_skip_thr()))
                reach_thr = float(params.get("dspark_conf_reach", _dspark_conf_reach_thr()))
                params["draft_confidence_len"] = _compute_adaptive_draft_len(
                    conf_p1.detach().cpu(), skip_thr=skip_thr, reach_thr=reach_thr
                )

        return out

    @torch.inference_mode
    def sample_tree_from_state(
        self,
        state: torch.Tensor,
        params: dict,
        *,
        max_nodes: int = 12,
        max_branches: int = 3,
        branch_reach_thr: float = 0.08,
        max_branch_depth: int = 3,
    ) -> DSparkDraftTree:
        """Build a lossless candidate DSparkDraftTree (M <= 12) via top-2 Markov branching.

        Shares the exact same forward() & base_logits pass as linear drafting, then rolls out
        up to `max_branches` (<= 4) high-reach secondary branches in one batched GPU sweep
        sharing folded_w_i8 loads (`inkling2_dspark_markov_branch_rollout_i8`).
        """
        target = self.attached_model()
        assert target is not None
        bsz, block_len, _ = state.shape
        if bsz != 1:
            raise ValueError(f"sample_tree_from_state currently supports batch_size=1, got {bsz}")

        req_draft = int(params.get("num_draft_tokens", block_len - 1))
        gamma = max(0, min(block_len - 1, req_draft))
        anchor = params["dspark_anchor_ids"][:, -1].to(device=self._device, dtype=torch.long)
        anchor_id = int(anchor[0].item())
        if gamma == 0:
            return build_dspark_tree_topology(anchor_id, [], (), (), (), max_nodes=max_nodes)

        sample_hidden = state[:, 1 : 1 + gamma, :].contiguous()
        base_logits = self._lm_head_raw(target, sample_hidden).to(self._device)
        f_rnn = self._f_rnn[:1]
        softcap = float(params.get("dspark_softcap", _dspark_markov_softcap()))

        out, top2_ids, conf_p1, conf_p2, _, saved_states = self._markov_rollout_primary(
            anchor, sample_hidden, base_logits, f_rnn, block_len, softcap, need_stats=True
        )

        primary_toks = [int(t) for t in out[0, 1 : 1 + gamma].detach().cpu().tolist()]
        top2_list = [int(t) for t in top2_ids[0].detach().cpu().tolist()]
        p1_list = [float(x) for x in conf_p1[0].detach().cpu().tolist()]
        p2_list = [float(x) for x in conf_p2[0].detach().cpu().tolist()]

        max_nodes = max(1, min(12, int(max_nodes)))
        if max_nodes == 1:
            return build_dspark_tree_topology(anchor_id, [], (), (), (), max_nodes=1)

        if _use_dspark_adaptive_depth() and not bool(params.get("disable_adaptive_depth", False)):
            skip_thr = float(params.get("dspark_conf_skip", _dspark_conf_skip_thr()))
            reach_thr = float(params.get("dspark_conf_reach", _dspark_conf_reach_thr()))
            adapt_len = _compute_adaptive_draft_len([p1_list], skip_thr=skip_thr, reach_thr=reach_thr)
            if adapt_len == 0:
                return build_dspark_tree_topology(anchor_id, [], (), (), (), max_nodes=max_nodes)
            eff_gamma = min(gamma, adapt_len)
        else:
            eff_gamma = gamma

        # Compute exact primary reach P(reach primary[s]) and top-2 root reach P(reach alt[s])
        prim_reach: list[float] = []
        candidates: list[tuple[float, int, int]] = []
        prefix_reach = 1.0
        max_branch_parent = min(eff_gamma, max_nodes - 2)
        for s in range(eff_gamma):
            alt_tok = top2_list[s]
            p2_reach = prefix_reach * p2_list[s]
            if (
                s < max_branch_parent
                and alt_tok >= 0
                and alt_tok != primary_toks[s]
                and p2_reach >= branch_reach_thr
            ):
                candidates.append((p2_reach, s, alt_tok))
            prefix_reach *= p1_list[s]
            prim_reach.append(prefix_reach)

        candidates.sort(key=lambda item: item[0], reverse=True)
        chosen = candidates[: min(len(candidates), max(0, int(max_branches)), 4)]
        if not chosen or max_nodes <= 2:
            prim_len = min(eff_gamma, max_nodes - 1)
            return build_dspark_tree_topology(
                anchor_id, primary_toks[:prim_len], (), p1_list[:prim_len], p2_list[:prim_len], max_nodes=max_nodes
            )

        # Roll out secondary branch extensions in ONE batched GPU sweep sharing folded_w_i8 reads
        ext_caps = [min(max(0, int(max_branch_depth) - 1), eff_gamma - 1 - s) for _, s, _ in chosen]
        max_ext = max(ext_caps) if ext_caps else 0
        br_toks_cpu: list[list[int]] = [[] for _ in chosen]
        br_ext_reach: list[list[float]] = [[] for _ in chosen]
        if max_ext > 0:
            init_toks = torch.tensor([alt for _, _, alt in chosen], dtype=torch.long, device=self._device)
            start_steps = [int(s) for _, s, _ in chosen]
            init_states = saved_states[0, start_steps, :].contiguous()

            use_gpu_branch = (
                self._folded_w_i8 is not None
                and self.rnn_proj_w_i8 is not None
                and self.markov_w1.is_cuda
                and base_logits.is_cuda
                and _use_dspark_v3_ops()
                and hasattr(ext, "inkling2_dspark_markov_branch_rollout_i8")
            )
            if use_gpu_branch:
                br_toks_t, br_p1_t = ext.inkling2_dspark_markov_branch_rollout_i8(
                    init_toks,
                    init_states,
                    start_steps,
                    ext_caps,
                    sample_hidden,
                    base_logits,
                    f_rnn,
                    self.markov_w1,
                    self.rnn_proj_w_i8,
                    self.rnn_proj_s,
                    self.rnn_proj_b,
                    self._folded_w_i8,
                    self._folded_w_scale,
                    self._folded_b,
                    float(softcap),
                )
                raw_toks = br_toks_t.detach().cpu().tolist()
                raw_p1 = br_p1_t.detach().cpu().tolist()
            else:
                b_br = len(chosen)
                raw_toks = [[0] * max_ext for _ in range(b_br)]
                raw_p1 = [[0.0] * max_ext for _ in range(b_br)]
                rs = init_states
                pt = init_toks
                fr_rep = f_rnn.expand(b_br, -1).contiguous()
                use_fused_rnn_i8 = (
                    _use_fused_ops()
                    and self.rnn_proj_w_i8 is not None
                    and self._device.type == "cuda"
                    and hasattr(ext, "inkling2_dspark_markov_rnn_step_i8")
                )
                for t in range(max_ext):
                    step_idxs = [min(gamma - 1, s + 1 + t) for s in start_steps]
                    sh_t = sample_hidden[0, step_idxs, :].contiguous()
                    rs, lat = self._markov_rnn_step_fallback(pt, rs, sh_t, fr_rep, use_fused_rnn_i8)
                    bl_t = base_logits[0, step_idxs, :]
                    logits_t = self._markov_logits_step_torch(bl_t, lat)
                    nxt = torch.argmax(logits_t, dim=-1)
                    scaled = (softcap * torch.tanh(logits_t / softcap)) if softcap > 0.0 else logits_t
                    probs = torch.softmax(scaled, dim=-1)
                    p1_t = probs.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
                    nxt_list = nxt.detach().cpu().tolist()
                    p1_step = p1_t.detach().cpu().tolist()
                    for bi in range(b_br):
                        raw_toks[bi][t] = int(nxt_list[bi])
                        raw_p1[bi][t] = float(p1_step[bi])
                    pt = nxt

            for bi, (reach0, _, _) in enumerate(chosen):
                r_cur = reach0
                toks_bi: list[int] = []
                reach_bi: list[float] = []
                for t in range(ext_caps[bi]):
                    r_cur *= float(raw_p1[bi][t])
                    toks_bi.append(int(raw_toks[bi][t]))
                    reach_bi.append(r_cur)
                br_toks_cpu[bi] = toks_bi
                br_ext_reach[bi] = reach_bi

        # Best-first node budget allocation maximizing expected accepted tokens sum P(reach(u))
        prim_len, taken = _select_best_first_tree_budget(
            prim_reach=prim_reach,
            branch_start_steps=[int(s) for _, s, _ in chosen],
            branch_root_reach=[float(r) for r, _, _ in chosen],
            branch_ext_reach=br_ext_reach,
            max_nodes=max_nodes,
            min_branch_reach=branch_reach_thr,
        )

        branch_specs = [
            (s, alt_tok, br_toks_cpu[bi][: max(0, taken[bi] - 1)])
            for bi, (_, s, alt_tok) in enumerate(chosen)
            if taken[bi] > 0
        ]
        return build_dspark_tree_topology(
            anchor_id,
            primary_toks[:prim_len],
            branch_specs,
            p1_list[:prim_len],
            p2_list[:prim_len],
            max_nodes=max_nodes,
        )

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        raise NotImplementedError("Inkling2MTPModel does not have its own chat template")

    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long

    def default_load_params(self, max_chunk_size):
        return {}
