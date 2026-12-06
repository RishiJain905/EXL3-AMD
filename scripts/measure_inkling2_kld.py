"""Measure exact Mean KLD and Top-1 token agreement of Inkling-2-Mini EXL3 models vs BF16.

Computes exact BF16 reference logits once (single streaming pass across all 4 eval prompts so
each BF16 shard is read once, cached to disk), then evaluates any EXL3 model directory against
those exact BF16 distributions — directly comparable to Unsloth's GGUF KLD benchmark table.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open

os.environ.setdefault("EXL3_BC_ATTN", "0")

from verify_inkling2_parity import (
    load_ext,
    _rms,
    _rms_w,
    _l2_clip,
    _block_res,
    _msg_gate,
    _sconv_static,
    _sconv_dynamic,
)


EVAL_PROMPTS = [
    (
        "coding",
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
        "that merges all overlapping intervals and returns them sorted.<|end_message|>"
        "<|message_model|><|content_text|>```python\ndef merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    if not intervals:\n        return []\n    sorted_iv = sorted(intervals, key=lambda x: x[0])\n"
        "    merged = [list(sorted_iv[0])]\n    for start, end in sorted_iv[1:]:\n        if start <= merged[-1][1]:\n"
        "            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n"
        "    return [(a, b) for a, b in merged]\n```<|end_message|>",
    ),
    (
        "math",
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>If a train travels 180 km in 2 hours and 15 minutes, what is its average speed in km/h? "
        "Also compute how long it takes to cover 420 km at the same speed.<|end_message|>"
        "<|message_model|><|content_text|>First convert 2 hours 15 minutes to hours: 2 + 15/60 = 2.25 hours. "
        "Average speed = 180 / 2.25 = 80 km/h. Time to travel 420 km = 420 / 80 = 5.25 hours, which is 5 hours and 15 minutes.<|end_message|>",
    ),
    (
        "systems",
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>Explain why a power-of-two ring buffer with atomic acquire/release memory ordering avoids "
        "modulo division and mutex contention in a single-producer single-consumer queue.<|end_message|>"
        "<|message_model|><|content_text|>With power-of-two capacity N, index wrapping reduces from integer division to a single bitwise AND "
        "with (N - 1). Because only the producer writes tail and only the consumer writes head, release stores paired with acquire loads "
        "establish happens-before synchronization for buffer slots without any lock or read-modify-write atomic instructions.<|end_message|>",
    ),
    (
        "json_tool",
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Search repository files\",\"name\":\"grep_code\","
        "\"parameters\":{\"properties\":{\"path\":{\"type\":\"string\"},\"pattern\":{\"type\":\"string\"}},\"required\":[\"pattern\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>Find where exl3_moe is defined inside vendor/rocm-exl3.<|end_message|>"
        "<|message_model|>grep_code<|content_invoke_tool_json|>{\"name\":\"grep_code\",\"args\":{\"path\":\"vendor/rocm-exl3\",\"pattern\":\"void exl3_moe\"}}<|end_message|>",
    ),
]


@torch.no_grad()
def run_hf_reference_multi(
    bf16_dir: Path,
    prompt_ids_list: list[tuple[str, torch.Tensor]],
    device: torch.device,
) -> dict[str, dict]:
    """Run exact modeling_inkling2_loop.py across multiple prompts in ONE streaming pass over shards."""
    cfg = json.loads((bf16_dir / "config.json").read_text(encoding="utf-8"))["text_config"]
    eps = cfg["rms_norm_eps"]
    local_ids = set(cfg["local_layer_ids"])
    loop_start = cfg["loop_config"]["core_start"]
    loop_end = cfg["loop_config"]["core_end"]
    num_passes = cfg["loop_config"]["num_passes"]
    n_blk = cfg["n_layers_per_attn_res_block"]
    Hq, Hkv, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    d_rel, rel_ext = cfg["d_rel"], cfg["rel_extent"]
    win = cfg["sliding_window_size"]
    qk_thr, rel_thr = cfg["qk_l2_clip_threshold"], cfg["rel_l2_clip_threshold"]
    n_floor, alpha = cfg["log_scaling_n_floor"], cfg["log_scaling_alpha"]
    gate_cap, up_cap, route_scale = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"], cfg["route_scale"]
    top_k = cfg["num_experts_per_tok"]
    final_cap = cfg["final_logit_softcapping"]
    n_layers = cfg["num_hidden_layers"]

    base = {}
    with safe_open(str(bf16_dir / "model-base.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            base[k] = f.get_tensor(k)

    q_mlp = base["model.llm.middle_cycle_cross_pass_queries"].float().unflatten(0, (-1, 2))
    kv = base["model.llm.middle_cycle_cross_pass_kv_queries"].float().unflatten(0, (-1, 2))
    msg_queries = torch.cat([q_mlp[:, :1], kv, q_mlp[:, 1:]], dim=1).to(device)
    embed_norm_w = base["model.llm.embed_norm.weight"].to(device)

    n_p = len(prompt_ids_list)
    xs = []
    dists = []
    taus = []
    block_states_list: list[list[torch.Tensor]] = [[] for _ in range(n_p)]
    for _, ids in prompt_ids_list:
        seqlen = ids.shape[1]
        x = F.embedding(ids.cpu(), base["model.llm.embed.weight"]).to(device)
        x = _rms_w(x, embed_norm_w, eps)
        xs.append(x)
        pos = torch.arange(seqlen, device=device)[None, :]
        dists.append(pos[0, :, None] - pos[0, None, :])
        taus.append((1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0)))[:, :, None, None])

    dtype = xs[0].dtype
    visit_plan = (
        [(i, 0) for i in range(0, loop_start)]
        + [(i, p) for p in range(num_passes) for i in range(loop_start, loop_end)]
        + [(i, 0) for i in range(loop_end, n_layers)]
    )

    pre_loop_h = None
    pre_loop_blocks = None
    prev_blocks = None
    prev_h = None

    t0_all = time.time()
    for visit_idx, (layer_idx, pass_idx) in enumerate(visit_plan):
        if layer_idx == loop_start:
            if pass_idx == 0:
                pre_loop_h = [x.clone() for x in xs]
                pre_loop_blocks = [[b.clone() for b in bl] for bl in block_states_list]
            else:
                prev_blocks = [
                    block_states_list[pi][len(pre_loop_blocks[pi]) + 1 :]
                    for pi in range(n_p)
                ]
                prev_h = list(xs)
                xs = [x.clone() for x in pre_loop_h]
                block_states_list = [[b.clone() for b in bl] for bl in pre_loop_blocks]

        shard_path = bf16_dir / f"model-layer-{layer_idx:02d}.safetensors"
        pfx = f"model.llm.layers.{layer_idx}."
        is_local = layer_idx in local_ids
        is_boundary = (layer_idx % n_blk) == 0

        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            def gt(name):
                return f.get_tensor(pfx + name).to(device)

            # Load shared non-expert layer weights once for all prompts
            attn_q = base[f"model.llm.attn_res.attn_queries.{layer_idx - 1}"].to(device) if layer_idx > 0 else None
            mlp_q = base[f"model.llm.attn_res.mlp_queries.{layer_idx}"].to(device)
            an_w = gt("attn_norm.weight") if is_local else None
            qin_w = None if is_local else gt("q_input_norm.weight")
            kin_w = None if is_local else gt("k_input_norm.weight")
            vin_w = None if is_local else gt("v_input_norm.weight")
            mn_w = gt("mlp_norm.weight")
            wq, wk, wv = gt("attn.wq_du.weight"), gt("attn.wk_dv.weight"), gt("attn.wv_dv.weight")
            wr, wg, wsink, wo = gt("attn.wr_du.weight"), gt("attn.gate_attn.weight"), gt("attn.attn_sink_proj.weight"), gt("attn.wo_ud.weight")
            q_scale, rel_scale, rel_proj = gt("attn.q_l2_clip.scale"), gt("attn.rel_l2_clip.scale"), gt("attn.rel_logits_proj.proj").float()
            if is_local:
                ks_w, vs_w = gt("attn.k_sconv.weight"), gt("attn.v_sconv.weight")
            else:
                ks_st, ks_wp = gt("attn.k_sconv.static_w"), gt("attn.k_sconv.weight_proj")
                vs_st, vs_wp = gt("attn.v_sconv.static_w"), gt("attn.v_sconv.weight_proj")
            asconv_w, msconv_w = gt("attn_sconv.weight"), gt("mlp_sconv.weight")
            router_w, router_b = gt("mlp.gate.weight").float(), gt("mlp.gate.bias").float()

            ctrls = None
            if loop_start <= layer_idx < loop_end and pass_idx > 0:
                ctrls = {
                    c: (gt(f"controllers.{c}.down_weight"), gt(f"controllers.{c}.forget_weight"), gt(f"controllers.{c}.gain_weight"))
                    for c in ("attn", "k", "v", "mlp")
                }

            # Run attention + router for all prompts first, collect union of active experts
            mlp_inputs = []
            residuals = []
            topk_idxs = []
            topk_ws = []
            active_experts: set[int] = set()

            for pi in range(n_p):
                x = xs[pi]
                bsz, seqlen, _ = x.shape
                block_states = block_states_list[pi]
                block_res = x
                dist = dists[pi]

                msgs = None
                if ctrls is not None:
                    msgs = _block_res(prev_blocks[pi], prev_h[pi], msg_queries[layer_idx - loop_start], eps)

                if is_local:
                    h_a = _block_res(block_states, x, attn_q, eps)[:, :, 0, :] if attn_q is not None else x.float()
                    if msgs is not None:
                        qm, km, vm, mm = msgs.unbind(-2)
                        q_in = _rms_w(_msg_gate(h_a, qm, *ctrls["attn"], eps).to(dtype), an_w, eps)
                        k_in = _rms_w(_msg_gate(h_a, km, *ctrls["k"], eps).to(dtype), an_w, eps)
                        v_in = _rms_w(_msg_gate(h_a, vm, *ctrls["v"], eps).to(dtype), an_w, eps)
                    else:
                        mm = None
                        q_in = k_in = v_in = _rms_w(h_a.to(dtype), an_w, eps)
                else:
                    qh, kh, vh = _block_res(block_states, x, attn_q, eps).unbind(-2)
                    if msgs is not None:
                        qm, km, vm, mm = msgs.unbind(-2)
                        qh = _msg_gate(qh, qm, *ctrls["attn"], eps)
                        kh = _msg_gate(kh, km, *ctrls["k"], eps)
                        vh = _msg_gate(vh, vm, *ctrls["v"], eps)
                    else:
                        mm = None
                    q_in = _rms_w(qh.to(dtype), qin_w, eps)
                    k_in = _rms_w(kh.to(dtype), kin_w, eps)
                    v_in = _rms_w(vh.to(dtype), vin_w, eps)

                q = F.linear(q_in, wq).view(bsz, seqlen, Hq, D)
                k = F.linear(k_in, wk)
                v = F.linear(v_in, wv)
                r = F.linear(q_in, wr).view(bsz, seqlen, Hq, d_rel)
                gate = F.linear(q_in, wg)
                sinks = F.linear(q_in, wsink).float()

                if is_local:
                    k = _sconv_static(k, ks_w).to(dtype).view(bsz, seqlen, Hkv, D)
                    v = _sconv_static(v, vs_w).to(dtype).view(bsz, seqlen, Hkv, D)
                    t_use = None
                else:
                    k = _sconv_dynamic(k, k_in, ks_st, ks_wp, Hkv).to(dtype).view(bsz, seqlen, Hkv, D)
                    v = _sconv_dynamic(v, v_in, vs_st, vs_wp, Hkv).to(dtype).view(bsz, seqlen, Hkv, D)
                    t_use = taus[pi]

                q = _l2_clip(q, qk_thr, q_scale, t_use)
                k = _l2_clip(k, qk_thr)
                v = _rms(v, eps).to(dtype)
                r = _l2_clip(r, rel_thr, rel_scale, t_use)

                rel_logits = torch.matmul(r.float(), rel_proj).transpose(1, 2)
                valid = dist >= 0
                if is_local:
                    valid = valid & (dist < win)
                in_rel = valid & (dist < rel_ext)
                gidx = dist.clamp(0, rel_ext - 1)[None, None].expand(bsz, Hq, -1, -1)
                bias = rel_logits.gather(-1, gidx).masked_fill(~in_rel[None, None], 0.0)

                rep = Hq // Hkv
                qf = q.float().transpose(1, 2)
                kf = k.float().repeat_interleave(rep, dim=2).transpose(1, 2)
                vf = v.float().repeat_interleave(rep, dim=2).transpose(1, 2)
                scores = (torch.matmul(qf, kf.transpose(-1, -2)) * (D ** -0.5) + bias).masked_fill(~valid[None, None], float("-inf"))
                comb = torch.cat([scores, sinks.transpose(1, 2).unsqueeze(-1)], dim=-1)
                probs = torch.softmax(comb, dim=-1)[..., :-1]
                ao = torch.matmul(probs, vf).transpose(1, 2).reshape(bsz, seqlen, -1)
                ao = (ao * torch.sigmoid(gate.float())).to(dtype)
                ao = F.linear(ao, wo)
                ao = _sconv_static(ao, asconv_w)

                if is_boundary:
                    block_states_list[pi] = [*block_states, block_res]
                    residual = ao
                else:
                    residual = block_res.float() + ao

                mlp_h = _block_res(block_states_list[pi], residual, mlp_q, eps)[:, :, 0, :]
                if mm is not None:
                    mlp_h = _msg_gate(mlp_h, mm, *ctrls["mlp"], eps)
                mlp_in = _rms_w(mlp_h.to(dtype), mn_w, eps)

                flat = mlp_in.reshape(-1, mlp_in.shape[-1])
                r_scores = torch.sigmoid(F.linear(flat.float(), router_w))
                tk_idx = torch.topk(r_scores + router_b, top_k, dim=-1, sorted=False).indices
                tk_w = r_scores.gather(1, tk_idx)
                tk_w = tk_w / (tk_w.sum(dim=-1, keepdim=True) + 1e-20) * route_scale

                mlp_inputs.append(flat)
                residuals.append(residual)
                topk_idxs.append(tk_idx)
                topk_ws.append(tk_w)
                active_experts.update(torch.unique(tk_idx).tolist())

            # Load each touched expert ONCE across all prompts
            mlp_outs = [torch.zeros_like(flat, dtype=torch.float32) for flat in mlp_inputs]
            for e in sorted(active_experts):
                gw = gt(f"mlp.experts.{e}.gate_proj.weight")
                uw = gt(f"mlp.experts.{e}.up_proj.weight")
                dw = gt(f"mlp.experts.{e}.down_proj.weight")
                for pi in range(n_p):
                    tok_pos, k_pos = torch.where(topk_idxs[pi] == e)
                    if tok_pos.numel() == 0:
                        continue
                    xe = mlp_inputs[pi][tok_pos]
                    gv = F.linear(xe, gw).float()
                    uv = F.linear(xe, uw).float()
                    act = (gate_cap * torch.tanh(gv / gate_cap) * torch.sigmoid(gv) * up_cap * torch.tanh(uv / up_cap)).to(dtype)
                    eo = F.linear(act, dw).float() * topk_ws[pi][tok_pos, k_pos, None]
                    mlp_outs[pi].index_add_(0, tok_pos, eo)

            for pi in range(n_p):
                bsz, seqlen, _ = xs[pi].shape
                mo = _sconv_static(mlp_outs[pi].view(bsz, seqlen, -1).to(dtype), msconv_w)
                xs[pi] = (residuals[pi] + mo).to(dtype)

        if visit_idx % 8 == 0 or visit_idx == len(visit_plan) - 1:
            print(f"  [BF16 ref visit {visit_idx:02d}/{len(visit_plan)-1}] layer={layer_idx} pass={pass_idx} [{time.time()-t0_all:.1f}s]", flush=True)

    out_q = base["model.llm.attn_res.output_query"].to(device)
    final_nw = base["model.llm.norm.weight"].to(device)
    unembed_w = base["model.llm.unembed.weight"].to(device)
    ref_data = {}
    for pi, (name, ids) in enumerate(prompt_ids_list):
        h_final = _block_res(block_states_list[pi], xs[pi], out_q, eps)[:, :, 0, :]
        h_final = _rms_w(h_final.to(dtype), final_nw, eps)
        logits = F.linear(h_final, unembed_w).float()
        logits = final_cap * torch.tanh(logits / final_cap)
        ref_data[name] = {"ids": ids, "logits": logits[0].to(torch.float16).cpu()}
    return ref_data


def compute_kld_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict:
    ref_logp = F.log_softmax(ref_logits, dim=-1)
    cand_logp = F.log_softmax(cand_logits, dim=-1)
    ref_p = ref_logp.exp()
    kld_per_tok = (ref_p * (ref_logp - cand_logp)).sum(dim=-1)
    top1_match = (ref_logits.argmax(dim=-1) == cand_logits.argmax(dim=-1)).float()
    return {
        "tokens": int(ref_logits.shape[0]),
        "mean_kld": float(kld_per_tok.mean().item()),
        "median_kld": float(kld_per_tok.median().item()),
        "p95_kld": float(torch.quantile(kld_per_tok, 0.95).item()),
        "top1_agreement": float(top1_match.mean().item()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bf16-dir", type=Path, required=True)
    p.add_argument("--ref-cache", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--ext-so", type=Path, required=True)
    p.add_argument("--moe-cpu-split", type=int, default=0)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()

    load_ext(args.ext_so)
    sys.path.insert(0, str(args.source_dir))
    from transformers import AutoTokenizer

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir), local_files_only=True)

    if args.ref_cache.is_file():
        ref_data = torch.load(args.ref_cache, map_location="cpu", weights_only=True)
        print(f"Loaded BF16 KLD reference cache from {args.ref_cache} ({sum(v['ids'].shape[1] for v in ref_data.values())} tokens)", flush=True)
    else:
        prompt_ids_list = [
            (name, torch.tensor([tok.encode(text, add_special_tokens=False)], dtype=torch.long))
            for name, text in EVAL_PROMPTS
        ]
        tot_t = sum(ids.shape[1] for _, ids in prompt_ids_list)
        print(f"Computing BF16 KLD reference across {len(prompt_ids_list)} prompts ({tot_t} tokens) in 1 pass...", flush=True)
        ref_data = run_hf_reference_multi(args.bf16_dir, prompt_ids_list, dev)
        args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ref_data, args.ref_cache)
        print(f"Saved BF16 KLD reference cache to {args.ref_cache}", flush=True)

    if args.model_dir is None:
        return

    from exllamav3 import Config, Model
    from quantlab.methods.exl3.compat import install as install_compat, prepare_loaded_module
    from quantlab.methods.exl3.optimizations import configure_native

    native_options = configure_native(args.ext_so, native_smallm=True, prefill_gemm="auto", narrow_gemm=None)
    cfg = Config.from_directory(str(args.model_dir))
    install_compat(
        cfg,
        native_smallm=True,
        native_smallm_max_rows=9,
        native_smallm_codebooks=tuple(native_options["smallm_codebooks"]),
        native_smallm_highbit=native_options["smallm_highbit_abi"] == 1,
        native_smallm_k8=native_options.get("smallm_k8_abi") == 1,
        native_packed_mid=native_options["packed_mid"],
        native_packed_prefill=native_options["packed_prefill"],
    )
    if args.moe_cpu_split:
        cfg.infer_params.moe_cpu_split = args.moe_cpu_split
    model = Model.from_config(cfg)
    model.load(device="cuda:0")
    for mod in model.modules:
        prepare_loaded_module(mod)

    per_domain = {}
    tot_tokens = 0
    weighted_kld = 0.0
    weighted_top1 = 0.0
    with torch.inference_mode():
        for name, entry in ref_data.items():
            ids = entry["ids"]
            ref_l = entry["logits"].float()
            out_l = model.forward(ids, {"attn_mode": "flash_attn_nc"})[0].float().cpu()
            m = compute_kld_metrics(ref_l, out_l)
            per_domain[name] = m
            tot_tokens += m["tokens"]
            weighted_kld += m["mean_kld"] * m["tokens"]
            weighted_top1 += m["top1_agreement"] * m["tokens"]
            print(
                f"  [{name:10s}] tokens={m['tokens']:3d}  mean_KLD={m['mean_kld']:.5f}  "
                f"median_KLD={m['median_kld']:.5f}  top1={m['top1_agreement']*100:.2f}%",
                flush=True,
            )

    model.unload()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "model_dir": str(args.model_dir),
        "total_tokens": tot_tokens,
        "mean_kld": round(weighted_kld / max(tot_tokens, 1), 6),
        "top1_agreement": round(weighted_top1 / max(tot_tokens, 1), 6),
        "per_domain": per_domain,
    }
    print(
        f"OVERALL [{args.model_dir.name}]: mean_KLD={summary['mean_kld']:.5f}  "
        f"top1_agreement={summary['top1_agreement']*100:.2f}%  ({tot_tokens} tokens)",
        flush=True,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
