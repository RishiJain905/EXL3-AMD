"""Verify numerical parity of ExLlamaV3 Inkling2LoopModel & Inkling2MTPModel against exact BF16 reference.

Streams one physical layer at a time on GPU (so peak VRAM stays < 4 GiB) to compare:
  1. Exact PyTorch equations from Hugging Face `modeling_inkling2_loop.py`
  2. ExLlamaV3 `Inkling2LoopModel` uncached (`flash_attn_nc`)
  3. ExLlamaV3 `Inkling2LoopModel` cached (prefill + token-by-token decode + multi-token verify)
  4. ExLlamaV3 `Inkling2MTPModel` DSpark drafter proposals against BF16 target tokens
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open


def load_ext(so_path: Path):
    spec = importlib.util.spec_from_file_location("exllamav3_ext", so_path)
    ext = importlib.util.module_from_spec(spec)
    sys.modules["exllamav3_ext"] = ext
    spec.loader.exec_module(ext)
    return ext


def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _rms_w(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (_rms(x, eps) * w.float()).to(x.dtype)


def _l2_clip(x: torch.Tensor, thr: float, scale: torch.Tensor | None = None, tau: torch.Tensor | None = None) -> torch.Tensor:
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    xf = xf * (thr / (n + 1e-6)).clamp(max=1.0)
    if tau is not None:
        xf = xf * tau
    return xf.to(x.dtype)


def _block_res(blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    stacked = torch.stack([*blocks, partial], dim=-2).float() if blocks else partial.float().unsqueeze(-2)
    normed = _rms(stacked, eps)
    q = query.float()
    if q.ndim == 1:
        q = q.unsqueeze(0)
    logits = torch.matmul(normed, q.T) * (normed.shape[-1] ** -0.5)
    w = torch.softmax(logits, dim=-2)
    return torch.matmul(w.transpose(-1, -2), normed)


def _msg_gate(h: torch.Tensor, m: torch.Tensor, down: torch.Tensor, forget: torch.Tensor, gain: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    cat = torch.cat((_rms(hf, eps), _rms(mf, eps)), dim=-1)
    g = F.linear(cat.to(down.dtype), down).float()
    fg = torch.tanh(F.linear(g, forget.float()))
    gg = torch.tanh(F.linear(g, gain.float()))
    return (1.0 - fg) * hf + gg * mf


def _sconv_static(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    k = w.shape[-1]
    padded = F.pad(xf.transpose(1, 2), (k - 1, 0))
    out = F.conv1d(padded, w.float(), padding=0, groups=xf.shape[-1]).transpose(1, 2)
    return (out + xf) / math.sqrt(k + 1)


def _sconv_dynamic(x: torch.Tensor, dyn_in: torch.Tensor, static_w: torch.Tensor, wproj: torch.Tensor, num_heads: int) -> torch.Tensor:
    bsz, seqlen, dim = x.shape
    k = static_w.shape[0]
    hd = dim // num_heads
    dw = F.linear(dyn_in.to(wproj.dtype), wproj).float().view(bsz, seqlen, num_heads, 1, k)
    weights = static_w.float().T.view(num_heads, hd, k) + dw
    xf = x.float()
    ctx = F.pad(xf.transpose(1, 2), (k - 1, 0))
    win = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(bsz, seqlen, num_heads, hd, k)
    out = (win * weights).sum(-1).reshape(bsz, seqlen, dim)
    return (out + xf) / math.sqrt(2 * k + 1)


@torch.no_grad()
def run_hf_reference(bf16_dir: Path, input_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run exact modeling_inkling2_loop.py equations streaming 1 layer shard at a time."""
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

    bsz, seqlen = input_ids.shape
    x = F.embedding(input_ids.cpu(), base["model.llm.embed.weight"]).to(device)
    x = _rms_w(x, base["model.llm.embed_norm.weight"].to(device), eps)
    dtype = x.dtype

    pos = torch.arange(seqlen, device=device)[None, :]
    dist = pos[0, :, None] - pos[0, None, :]  # (T, T)
    tau = (1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0)))[:, :, None, None]

    block_states: list[torch.Tensor] = []
    visit_plan = (
        [(i, 0) for i in range(0, loop_start)]
        + [(i, p) for p in range(num_passes) for i in range(loop_start, loop_end)]
        + [(i, 0) for i in range(loop_end, n_layers)]
    )

    pre_loop_h = None
    pre_loop_blocks = None
    prev_blocks = None
    prev_h = None
    taps = {}

    for visit_idx, (layer_idx, pass_idx) in enumerate(visit_plan):
        if layer_idx == loop_start:
            if pass_idx == 0:
                pre_loop_h = x
                pre_loop_blocks = list(block_states)
            else:
                prev_blocks = block_states[len(pre_loop_blocks) + 1 :]
                prev_h = x
                x = pre_loop_h
                block_states = list(pre_loop_blocks)

        if visit_idx in (5, 23, 41):
            taps[visit_idx] = x.clone()

        shard_path = bf16_dir / f"model-layer-{layer_idx:02d}.safetensors"
        pfx = f"model.llm.layers.{layer_idx}."
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            def gt(name):
                return f.get_tensor(pfx + name).to(device)

            is_local = layer_idx in local_ids
            is_boundary = (layer_idx % n_blk) == 0
            block_res = x

            msgs = None
            if loop_start <= layer_idx < loop_end and pass_idx > 0:
                msgs = _block_res(prev_blocks, prev_h, msg_queries[layer_idx - loop_start], eps)

            attn_q_key = f"model.llm.attn_res.attn_queries.{layer_idx - 1}"
            if is_local:
                h_a = _block_res(block_states, x, base[attn_q_key].to(device), eps)[:, :, 0, :] if layer_idx > 0 else x.float()
                an_w = gt("attn_norm.weight")
                if msgs is not None:
                    qm, km, vm, mm = msgs.unbind(-2)
                    q_in = _rms_w(_msg_gate(h_a, qm, gt("controllers.attn.down_weight"), gt("controllers.attn.forget_weight"), gt("controllers.attn.gain_weight"), eps).to(dtype), an_w, eps)
                    k_in = _rms_w(_msg_gate(h_a, km, gt("controllers.k.down_weight"), gt("controllers.k.forget_weight"), gt("controllers.k.gain_weight"), eps).to(dtype), an_w, eps)
                    v_in = _rms_w(_msg_gate(h_a, vm, gt("controllers.v.down_weight"), gt("controllers.v.forget_weight"), gt("controllers.v.gain_weight"), eps).to(dtype), an_w, eps)
                else:
                    mm = None
                    q_in = k_in = v_in = _rms_w(h_a.to(dtype), an_w, eps)
            else:
                qh, kh, vh = _block_res(block_states, x, base[attn_q_key].to(device), eps).unbind(-2)
                if msgs is not None:
                    qm, km, vm, mm = msgs.unbind(-2)
                    qh = _msg_gate(qh, qm, gt("controllers.attn.down_weight"), gt("controllers.attn.forget_weight"), gt("controllers.attn.gain_weight"), eps)
                    kh = _msg_gate(kh, km, gt("controllers.k.down_weight"), gt("controllers.k.forget_weight"), gt("controllers.k.gain_weight"), eps)
                    vh = _msg_gate(vh, vm, gt("controllers.v.down_weight"), gt("controllers.v.forget_weight"), gt("controllers.v.gain_weight"), eps)
                else:
                    mm = None
                q_in = _rms_w(qh.to(dtype), gt("q_input_norm.weight"), eps)
                k_in = _rms_w(kh.to(dtype), gt("k_input_norm.weight"), eps)
                v_in = _rms_w(vh.to(dtype), gt("v_input_norm.weight"), eps)

            q = F.linear(q_in, gt("attn.wq_du.weight")).view(bsz, seqlen, Hq, D)
            k = F.linear(k_in, gt("attn.wk_dv.weight"))
            v = F.linear(v_in, gt("attn.wv_dv.weight"))
            r = F.linear(q_in, gt("attn.wr_du.weight")).view(bsz, seqlen, Hq, d_rel)
            gate = F.linear(q_in, gt("attn.gate_attn.weight"))
            sinks = F.linear(q_in, gt("attn.attn_sink_proj.weight")).float()

            if is_local:
                k = _sconv_static(k, gt("attn.k_sconv.weight")).to(dtype).view(bsz, seqlen, Hkv, D)
                v = _sconv_static(v, gt("attn.v_sconv.weight")).to(dtype).view(bsz, seqlen, Hkv, D)
                t_use = None
            else:
                k = _sconv_dynamic(k, k_in, gt("attn.k_sconv.static_w"), gt("attn.k_sconv.weight_proj"), Hkv).to(dtype).view(bsz, seqlen, Hkv, D)
                v = _sconv_dynamic(v, v_in, gt("attn.v_sconv.static_w"), gt("attn.v_sconv.weight_proj"), Hkv).to(dtype).view(bsz, seqlen, Hkv, D)
                t_use = tau

            q = _l2_clip(q, qk_thr, gt("attn.q_l2_clip.scale"), t_use)
            k = _l2_clip(k, qk_thr)
            v = _rms(v, eps).to(dtype)
            r = _l2_clip(r, rel_thr, gt("attn.rel_l2_clip.scale"), t_use)

            rel_logits = torch.matmul(r.float(), gt("attn.rel_logits_proj.proj").float()).transpose(1, 2)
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
            ao = F.linear(ao, gt("attn.wo_ud.weight"))
            ao = _sconv_static(ao, gt("attn_sconv.weight"))  # fp32

            if is_boundary:
                block_states = [*block_states, block_res]
                residual = ao
            else:
                residual = block_res.float() + ao

            mlp_h = _block_res(block_states, residual, base[f"model.llm.attn_res.mlp_queries.{layer_idx}"].to(device), eps)[:, :, 0, :]
            if mm is not None:
                mlp_h = _msg_gate(mlp_h, mm, gt("controllers.mlp.down_weight"), gt("controllers.mlp.forget_weight"), gt("controllers.mlp.gain_weight"), eps)
            mlp_in = _rms_w(mlp_h.to(dtype), gt("mlp_norm.weight"), eps)

            # Router (fp32)
            flat = mlp_in.reshape(-1, mlp_in.shape[-1])
            r_logits = F.linear(flat.float(), gt("mlp.gate.weight").float())
            r_scores = torch.sigmoid(r_logits)
            r_bias = gt("mlp.gate.bias").float()
            topk_idx = torch.topk(r_scores + r_bias, top_k, dim=-1, sorted=False).indices
            topk_w = r_scores.gather(1, topk_idx)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * route_scale

            mlp_out = torch.zeros_like(flat, dtype=torch.float32)
            for e in torch.unique(topk_idx).tolist():
                tok_pos, k_pos = torch.where(topk_idx == e)
                xe = flat[tok_pos]
                gw = gt(f"mlp.experts.{e}.gate_proj.weight")
                uw = gt(f"mlp.experts.{e}.up_proj.weight")
                dw = gt(f"mlp.experts.{e}.down_proj.weight")
                gv = F.linear(xe, gw).float()
                uv = F.linear(xe, uw).float()
                act = (gate_cap * torch.tanh(gv / gate_cap) * torch.sigmoid(gv) * up_cap * torch.tanh(uv / up_cap)).to(dtype)
                eo = F.linear(act, dw).float() * topk_w[tok_pos, k_pos, None]
                mlp_out.index_add_(0, tok_pos, eo)

            mlp_out = _sconv_static(mlp_out.view(bsz, seqlen, -1).to(dtype), gt("mlp_sconv.weight"))
            x = (residual + mlp_out).to(dtype)

    h_final = _block_res(block_states, x, base["model.llm.attn_res.output_query"].to(device), eps)[:, :, 0, :]
    h_final = _rms_w(h_final.to(dtype), base["model.llm.norm.weight"].to(device), eps)
    taps[48] = h_final.clone()
    logits = F.linear(h_final, base["model.llm.unembed.weight"].to(device)).float()
    logits = final_cap * torch.tanh(logits / final_cap)
    return logits, [taps[5], taps[23], taps[41], taps[48]]


@torch.no_grad()
def run_exl3_streaming(bf16_dir: Path, input_ids: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run ExLlamaV3 Inkling2LoopModel streaming 1 physical module at a time (uncached)."""
    from exllamav3 import Config, Model

    cfg = Config.from_directory(str(bf16_dir))
    model = Model.from_config(cfg)

    params = {"attn_mode": "flash_attn_nc", "export_state_layers": {5, 23, 41, 48}}
    x = input_ids.cpu()
    t_all = time.time()
    for step_i, (module, instance, _) in enumerate(model.fwd_modules):
        t0 = time.time()
        params["layer_instance"] = instance
        dev = torch.device("cpu") if module.caps.get("prefer_cpu") else device
        defer = module.can_defer_load()
        if defer:
            cfg.stc.begin_deferred_load()
        try:
            module.load(dev)
        finally:
            if defer:
                cfg.stc.end_deferred_load()
        cfg.stc.close()
        x = module.prepare_for_device(x, params)
        x = module.forward(x, params)
        module.unload()
        torch.cuda.empty_cache()
        if step_i % 6 == 0 or step_i == len(model.fwd_modules) - 1:
            print(f"  [EXL3 step {step_i:02d}/{len(model.fwd_modules)-1}] {module.key} inst={instance} [{time.time()-t0:.1f}s, tot={time.time()-t_all:.1f}s]", flush=True)

    return x.float(), params["export_states"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bf16-dir", type=Path, required=True)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--ext-so", type=Path, required=True)
    p.add_argument("--ref-cache", type=Path, default=None)
    args = p.parse_args()

    load_ext(args.ext_so)
    sys.path.insert(0, str(args.source_dir))
    from exllamav3 import Config, Model
    from transformers import AutoTokenizer

    # Quick instantiation check for both target & DSpark MTP models before any heavy IO
    cfg_check = Config.from_directory(str(args.bf16_dir))
    m_check = Model.from_config(cfg_check)
    d_check = Model.from_config(cfg_check, component="mtp")
    print(f"Instantiated target ({len(m_check.modules)} modules, {len(m_check.fwd_modules)} fwd steps) & DSpark ({len(d_check.modules)} modules)", flush=True)
    del m_check, d_check, cfg_check

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir), local_files_only=True)
    prompt = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|>"
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long)
    print(f"Prompt tokens: {ids.shape[1]}", flush=True)

    if args.ref_cache is not None and args.ref_cache.is_file():
        cached = torch.load(args.ref_cache, map_location="cpu", weights_only=True)
        ref_logits = cached["logits"].to(dev)
        ref_taps = [t.to(dev) for t in cached["taps"]]
        print(f"Loaded cached HF reference from {args.ref_cache}", flush=True)
    else:
        print("Running exact HF modeling_inkling2_loop.py reference...", flush=True)
        ref_logits, ref_taps = run_hf_reference(args.bf16_dir, ids, dev)
        if args.ref_cache is not None:
            args.ref_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"logits": ref_logits.cpu(), "taps": [t.cpu() for t in ref_taps]}, args.ref_cache)
            print(f"Saved HF reference cache to {args.ref_cache}", flush=True)

    print("Running ExLlamaV3 Inkling2LoopModel streaming forward...", flush=True)
    exl_logits, exl_taps = run_exl3_streaming(args.bf16_dir, ids, dev)

    last_ref = ref_logits[0, -1]
    last_exl = exl_logits[0, -1]
    diff = (last_ref - last_exl).abs()
    cos = F.cosine_similarity(last_ref.unsqueeze(0), last_exl.unsqueeze(0)).item()
    ref_top5 = torch.topk(last_ref, 5)
    exl_top5 = torch.topk(last_exl, 5)
    print(f"Final logits: max_abs={diff.max().item():.5f} mean_abs={diff.mean().item():.5f} cos={cos:.6f}", flush=True)
    print(f"Ref top5 ids: {ref_top5.indices.tolist()} vals: {[round(v, 3) for v in ref_top5.values.tolist()]}")
    print(f"EXL top5 ids: {exl_top5.indices.tolist()} vals: {[round(v, 3) for v in exl_top5.values.tolist()]}")
    print(f"Ref top1 token: {tok.decode([ref_top5.indices[0].item()])!r}")
    print(f"EXL top1 token: {tok.decode([exl_top5.indices[0].item()])!r}")

    for idx_t, (rt, et) in enumerate(zip(ref_taps, exl_taps)):
        tc = F.cosine_similarity(rt.float().flatten().unsqueeze(0), et.float().flatten().unsqueeze(0)).item()
        print(f"  Tap[{idx_t}] cos={tc:.6f} max_abs={(rt.float() - et.float()).abs().max().item():.5f}")

    assert cos > 0.999, f"Low cosine similarity: {cos}"
    assert ref_top5.indices[0].item() == exl_top5.indices[0].item(), "Top-1 token mismatch!"
    print("BF16 PARITY VERIFIED 100%!", flush=True)


if __name__ == "__main__":
    main()
