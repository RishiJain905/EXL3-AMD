"""Dequantize a Qwen4 (`qwen4exp`) GGUF into an HF-layout checkpoint, for like-for-like scoring.

The output holds the GGUF's own weights (dequantized with gguf-py, stored in the HF tensor's
dtype) under the HF names and shapes of the BF16 checkpoint, so the engine's unquantized path
(scripts/verify_qwen4_real_parity.py --ckpt OUT) scores a GGUF quant on the same prompts, n-gram
table and reference as an EXL3 model. Not copied: the n-gram table (the output names the engram
through the sidecar, as an EXL3 output does) and the vision tower.

llama.cpp's converter (conversion/qwen.py, qwen4exp.py) changes tensors on the way in; this
script inverts each change:
- shapes: GGUF dims are innermost first, so a numpy view is the HF (out, in) layout;
- experts: gate/up/down stacked per layer; HF stores gate_up_proj = cat(gate, up) on dim 1;
- linear attention: V heads reordered from grouped-by-K to tiled order (qkv's V rows, z rows,
  a/b rows, A_log / dt_bias, conv1d's V channels, out_proj's columns), qkv + z fused into
  attn_qkv_gate, b + a fused into ssm_beta_alpha, ssm_a = -exp(A_log), conv1d squeezed;
- zero-centred norms stored as w + 1;
- the HC down projection fused with the 4-row block inject; the indexer's q/k projection split.
The MTP layer is copied from the BF16 checkpoint (its GGUF input fusion differs from the
converter code read here, and KLD scoring does not run it).

Every tensor is checked against the BF16 checkpoint: exact for tensors the GGUF keeps in a float
type, a relative error bounded by the quantization for the rest (a wrong layout gives ~1.4). The
report (check.json) lists each tensor's GGUF type, bits and relative error.

Runs in the EXL3-Runtime distro with the transformers side folder on PYTHONPATH (gguf-py).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import gguf
from gguf.quants import dequantize

NK, NV, DK, DV = 16, 32, 128, 128      # linear_num_key_heads, value heads, key / value head dims
VPK = NV // NK
FLOAT_TYPES = {"F32", "F16", "BF16"}


def tiled_to_grouped(t: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
    """Inverse of llama.cpp's _reorder_v_heads: tiled [K0, K1, .., K0, K1, ..] -> grouped by K head."""
    shape = list(t.shape)
    dim %= len(shape)
    t = t.reshape(*shape[:dim], VPK, NK, head_dim, *shape[dim + 1:])
    perm = list(range(t.dim()))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(shape)


class Gguf:
    def __init__(self, path: Path):
        self.r = gguf.GGUFReader(str(path))
        self.t = {t.name: t for t in self.r.tensors}

    def get(self, name: str) -> tuple[torch.Tensor, str]:
        t = self.t[name]
        q = t.tensor_type
        if q in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            a = np.array(t.data, dtype = np.float32)
        elif q == gguf.GGMLQuantizationType.BF16:
            a = (np.array(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            a = dequantize(t.data, q)
        shape = tuple(int(d) for d in reversed(t.shape))
        return torch.from_numpy(np.ascontiguousarray(a).reshape(shape)), q.name


def plan(n_layers: int, layer_types: list[str]) -> list[tuple[str, list[str], callable]]:
    """(hf_name, [gguf names], fn(list of tensors) -> hf tensor) for every mapped tensor."""
    P = []
    L = "model.language_model."

    def add(hf, srcs, fn = lambda xs: xs[0]):
        P.append((hf, srcs, fn))

    add(L + "embed_tokens.weight", ["token_embd.weight"])
    add("lm_head.weight", ["output.weight"])

    def mixer(hf_pre, g_down, g_up, g_norm):
        add(hf_pre + "hc_norm.weight", [g_norm], lambda xs: xs[0] - 1)
        add(hf_pre + "input_mix_weight_down.weight", [g_down])
        add(hf_pre + "input_mix_weight_up.weight", [g_up])

    mixer(L + "hyper_connection_mixer.", "output_hc_down.weight", "output_hc_up.weight", "output_hc_norm.weight")

    def block(hf, b, kind, mtp = False):
        for site, g in (("attn", "attn"), ("mlp", "ffn")):
            pre = f"{hf}{site}_hyper_connection."
            add(pre + "hc_norm.weight", [f"{b}hc_{g}_norm.weight"], lambda xs: xs[0] - 1)
            add(pre + "input_mix_weight_down.weight", [f"{b}hc_{g}_down_inject.weight"], lambda xs: xs[0][:256])
            add(pre + "block_inject_weight.weight", [f"{b}hc_{g}_down_inject.weight"], lambda xs: xs[0][256:])
            add(pre + "input_mix_weight_up.weight", [f"{b}hc_{g}_up.weight"])
        m = hf + "mlp."
        add(m + "gate.weight", [b + "ffn_gate_inp.weight"])
        add(m + "shared_expert_gate.weight", [b + "ffn_gate_inp_shexp.weight"], lambda xs: xs[0].view(1, -1))
        for p in ("gate", "up", "down"):
            add(f"{m}shared_expert.{p}_proj.weight", [f"{b}ffn_{p}_shexp.weight"])
        add(m + "experts.gate_up_proj", [b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"],
            lambda xs: torch.cat(xs, dim = 1))
        add(m + "experts.down_proj", [b + "ffn_down_exps.weight"])
        if kind == "linear_attention":
            a = hf + "linear_attn."
            qk = 2 * NK * DK

            def qkv(xs):
                w = xs[0][:qk + NV * DV]
                return torch.cat([w[:qk], tiled_to_grouped(w[qk:], 0, DV)])
            add(a + "in_proj_qkv.weight", [b + "attn_qkv_gate.weight"], qkv)
            add(a + "in_proj_z.weight", [b + "attn_qkv_gate.weight"],
                lambda xs: tiled_to_grouped(xs[0][qk + NV * DV:], 0, DV))
            add(a + "in_proj_b.weight", [b + "ssm_beta_alpha.weight"], lambda xs: tiled_to_grouped(xs[0][:NV], 0, 1))
            add(a + "in_proj_a.weight", [b + "ssm_beta_alpha.weight"], lambda xs: tiled_to_grouped(xs[0][NV:], 0, 1))
            add(a + "A_log", [b + "ssm_a"], lambda xs: torch.log(-tiled_to_grouped(xs[0].view(-1, 1), 0, 1).view(-1)))
            add(a + "dt_bias", [b + "ssm_dt.bias"], lambda xs: tiled_to_grouped(xs[0].view(-1, 1), 0, 1).view(-1))

            def conv(xs):
                w = xs[0]
                return torch.cat([w[:qk], tiled_to_grouped(w[qk:], 0, DV)]).unsqueeze(1)
            add(a + "conv1d.weight", [b + "ssm_conv1d.weight"], conv)
            add(a + "norm.weight", [b + "ssm_norm.weight"])
            add(a + "out_proj.weight", [b + "ssm_out.weight"], lambda xs: tiled_to_grouped(xs[0], 1, DV))
        else:
            s = hf + "self_attn."
            for p, g in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "output")):
                add(f"{s}{p}_proj.weight", [f"{b}attn_{g}.weight"])
            add(s + "q_norm.weight", [b + "attn_q_norm.weight"], lambda xs: xs[0] - 1)
            add(s + "k_norm.weight", [b + "attn_k_norm.weight"], lambda xs: xs[0] - 1)
            add(s + "indexer.index_qk_proj.weight", [b + "indexer.q_proj.weight", b + "indexer.k_proj.weight"],
                lambda xs: torch.cat(xs))
            add(s + "indexer.q_layernorm.weight", [b + "indexer.q_norm.weight"], lambda xs: xs[0] - 1)
            add(s + "indexer.k_layernorm.weight", [b + "indexer.k_norm.weight"], lambda xs: xs[0] - 1)

    for i in range(n_layers):
        b = f"blk.{i}."
        hf = f"{L}layers.{i}."
        block(hf, b, layer_types[i])
    # PLE (layer 1 in Qwen4-35B-A3B; found from the GGUF's tensor names)
    return P


def ple_plan(P, gg: Gguf):
    L = "model.language_model."
    for name in gg.t:
        m = re.match(r"blk\.(\d+)\.ple_(key|value)\.weight", name)
        if m:
            i, k = m.groups()
            P.append((f"{L}layers.{i}.ple.{k}_proj.weight", [name], lambda xs: xs[0]))
        m = re.match(r"blk\.(\d+)\.ple_norm_(conv|key|query)\.weight", name)
        if m:
            i, k = m.groups()
            P.append((f"{L}layers.{i}.ple.norm_{k}.weight", [name], lambda xs: xs[0] - 1))
        m = re.match(r"blk\.(\d+)\.ple_conv1d\.weight", name)
        if m:
            P.append((f"{L}layers.{m.group(1)}.ple.conv1d.weight", [name], lambda xs: xs[0].unsqueeze(1)))


class Hf:
    def __init__(self, d: Path):
        self.d = d
        self.idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self.h = {}

    def get(self, name: str) -> torch.Tensor:
        f = self.idx[name]
        if f not in self.h:
            self.h[f] = safe_open(str(self.d / f), "pt")
        return self.h[f].get_tensor(name)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """||a - b|| / ||b||, accumulated in float64 over float32 chunks (expert tensors are 0.5G values)."""
    a, b = a.reshape(-1), b.reshape(-1)
    num = den = 0.0
    for i in range(0, a.numel(), 1 << 24):
        x, y = a[i:i + (1 << 24)].float(), b[i:i + (1 << 24)].float()
        num += float((x - y).square().sum(dtype = torch.float64))
        den += float(y.square().sum(dtype = torch.float64))
    return (num / max(den, 1e-300)) ** 0.5


def main():
    p = argparse.ArgumentParser(description = __doc__)
    p.add_argument("--gguf", type = Path, required = True, help = "shard 1 of a quant (weights)")
    p.add_argument("--hf", type = Path, default = Path("/mnt/d/LOCAL-MODELS/Qwen/Qwen4-35B-A3B"))
    p.add_argument("--out", type = Path, required = True)
    p.add_argument("--engram", type = str,
                   default = "/home/ytrjx/.local/share/quantlab/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
    p.add_argument("--check-only", action = "store_true", help = "map and check every tensor, write nothing")
    p.add_argument("--layers", type = str, default = None, help = "regex on HF names to restrict (with --check-only)")
    args = p.parse_args()

    cfg = json.loads((args.hf / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    gg = Gguf(args.gguf)
    hf = Hf(args.hf)
    P = plan(tc["num_hidden_layers"], tc["layer_types"])
    ple_plan(P, gg)
    if args.layers:
        P = [x for x in P if re.search(args.layers, x[0])]

    # Every GGUF tensor must be used, and every HF text tensor produced (or deliberately skipped)
    used = {s for _, srcs, _ in P for s in srcs}
    mtp_block = f"blk.{tc['num_hidden_layers']}."
    unused = sorted(n for n in set(gg.t) - used if not n.startswith(mtp_block))
    hf_text = {n for n in hf.idx if not n.startswith(("model.visual", "visual"))
               and ".ngram_embedding.shard_" not in n}
    produced = {x[0] for x in P}
    ints = sorted(n for n in hf_text - produced if n.endswith(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")))
    # MTP: Unsloth's converter fuses the MTP input projections and norms differently from the
    # qwen4exp code read here (fc_embedding / pre_fc_norm_hidden do not match the checkpoint),
    # and KLD scoring never runs the MTP layer, so it is copied from the BF16 checkpoint
    mtp_copy = sorted(n for n in hf_text - produced if n.startswith("mtp."))
    ints += mtp_copy
    missing = sorted(hf_text - produced - set(ints))
    if not args.layers:
        print(f"plan: {len(P)} HF tensors from {len(used)} GGUF tensors; unused GGUF: {unused}; "
              f"missing HF: {missing}; copied from BF16: {len(ints) - len(mtp_copy)} int constants, {len(mtp_copy)} MTP tensors", flush = True)
        if missing or unused:
            raise SystemExit("mapping incomplete")

    t0 = time.time()
    report, cache = [], {}
    shards, cur, cur_bytes = [], {}, 0
    out_index = {}

    def flush():
        nonlocal cur, cur_bytes
        if not cur:
            return
        fname = f"model-{len(shards) + 1:05d}.safetensors"
        save_file(cur, str(args.out / fname), metadata = {"format": "pt"})
        for k in cur:
            out_index[k] = fname
        shards.append(fname)
        cur, cur_bytes = {}, 0

    if not args.check_only:
        args.out.mkdir(parents = True, exist_ok = False)
    for hf_name, srcs, fn in P:
        xs, types = [], []
        for s in srcs:
            if s not in cache:
                if len(cache) > 3:
                    cache.clear()
                cache[s] = gg.get(s)
            x, q = cache[s]
            xs.append(x)
            types.append(q)
        w = fn(xs)
        ref = hf.get(hf_name)
        if tuple(w.shape) != tuple(ref.shape):
            raise SystemExit(f"{hf_name}: shape {tuple(w.shape)} vs HF {tuple(ref.shape)}")
        e = rel(w, ref)
        exact = all(q in FLOAT_TYPES for q in types)
        report.append(dict(name = hf_name, gguf = srcs, types = types, rel = e))
        # float-typed sources must reproduce the checkpoint up to storage rounding
        if exact and e > 2e-2:
            raise SystemExit(f"{hf_name}: float-typed GGUF tensor differs from HF, rel {e:.3g} ({types})")
        if not exact and e > 0.9:
            raise SystemExit(f"{hf_name}: quantized tensor rel {e:.3g} ({types}); layout wrong")
        if not args.check_only:
            cur[hf_name] = w.to(ref.dtype).contiguous()
            cur_bytes += cur[hf_name].numel() * cur[hf_name].element_size()
            if cur_bytes > 1 << 30:
                flush()
        if args.layers or len(report) % 50 == 0:
            print(f"[{time.time() - t0:6.0f}s] {len(report)}/{len(P)} {hf_name} {types} rel {e:.4f}", flush = True)

    if not args.check_only:
        for n in ints:
            cur[n] = hf.get(n)
            cur_bytes += cur[n].numel() * cur[n].element_size()
            if cur_bytes > 1 << 30:
                flush()
        flush()
        (args.out / "model.safetensors.index.json").write_text(json.dumps(
            dict(metadata = dict(source_gguf = str(args.gguf)), weight_map = out_index), indent = 1))
        for f in args.hf.iterdir():
            if f.suffix in (".json", ".jinja", ".txt") and f.name != "model.safetensors.index.json":
                shutil.copy(f, args.out / f.name)
        (args.out / "qwen4_ngram_source.txt").write_text(args.engram + "\n")
        (args.out / "check.json").write_text(json.dumps(report, indent = 1))
    by_type = {}
    for r in report:
        k = "+".join(sorted(set(r["types"])))
        by_type.setdefault(k, []).append(r["rel"])
    print(json.dumps({k: dict(n = len(v), max_rel = max(v), mean_rel = sum(v) / len(v)) for k, v in by_type.items()}, indent = 1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
