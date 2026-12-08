"""Write a tiny random Qwen4 checkpoint in the real file layout, with transformers' outputs.

Phase 1's fast parity loop (docs/QWEN4-PORT-SCOPE.md): the EXL3 Qwen4
architecture loads this directory exactly as it would the real checkpoint,
and its per-layer residuals, final logits and n-gram row ids are compared with
`reference.pt`, which comes from transformers' full `Qwen4MoeTextModel`.

The layout mirrors Qwen/Qwen4-35B-A3B:
- `config.json` with `architectures = ["Qwen4MoeForConditionalGeneration"]`
  and a `text_config` (layer_types say "full_attention", as in the real file);
- text weights under `model.language_model.`, an untied `lm_head.weight`;
- the n-gram table split into `ngram_embedding.shard_{i}.weight` parts;
- a fake `mtp.*` set is not written (MTP is Phase 5).

The tiny model keeps every structural feature and the real head sizes (GDN
heads of 128, attention heads of 256 with 25% partial RoPE and the real
M-RoPE sections, indexer heads of 128), so engine code paths that assume
those sizes run unchanged. Only counts shrink: hidden 256, [GDN x3, QSA] x2,
4 HC streams, PLE on layer index 1, 2 key / 4 value GDN heads, 4/2 attention
heads, 8 experts, and a QSA budget of 16 with groups of 4 so prompts run
well past the dense regime.

Run with transformers main on PYTHONPATH (scripts/run_qwen4_reference.sh).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import qwen4_ref_harness as H  # must precede transformers (hides fla)

import torch
from safetensors.torch import save_file

from transformers.models.qwen4_moe import modeling_qwen4_moe as M

ROOT = Path(__file__).resolve().parent.parent
EOS = 500
SPLIT_PARTS = 4

TEXT_CONFIG = dict(
    attention_bias=False,
    attention_dropout=0.0,
    bos_token_id=EOS,
    eos_token_id=EOS,
    full_attention_interval=4,
    hc_count=4,
    hc_lowrank=32,
    head_dim=256,
    heads_per_ngram=8,
    hidden_act="silu",
    hidden_size=256,
    indexer_budget=16,
    indexer_compress_ratio=4,
    indexer_head_dim=128,
    indexer_kv_heads=1,
    indexer_n_heads=4,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=128,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_value_head_dim=128,
    make_ngram_vocab_size_divisible_by=512,
    moe_intermediate_size=128,
    ngram_size=3,
    ngram_vocab_size_base=1000,
    num_attention_heads=4,
    num_experts=8,
    num_experts_per_tok=2,
    num_hidden_layers=8,
    num_key_value_heads=2,
    output_gate_type="sigmoid",
    partial_rotary_factor=0.25,
    ple_conv_kernel_size=4,
    ple_embed_dim=256,
    ple_layer_ids=[2],
    rms_norm_eps=1e-6,
    rope_parameters=dict(
        mrope_interleaved=True,
        mrope_section=[11, 11, 10],
        partial_rotary_factor=0.25,
        rope_theta=10000000,
        rope_type="default",
    ),
    shared_expert_intermediate_size=128,
    split_ngram_parts=SPLIT_PARTS,
    tie_word_embeddings=False,
    vocab_size=512,
    mtp_num_hidden_layers=0,
    model_type="qwen4_moe_text",
    dtype="bfloat16",
)

# Buffers transformers registers that the real checkpoint does not store.
DERIVED_BUFFERS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets", "inv_freq")


def prompts() -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    out = []
    for length in (7, 37, 83):
        ids = torch.randint(0, 499, (1, length), generator=gen)
        if length > 20:
            ids[0, length // 3] = EOS  # mid-sequence EOS: n-gram window reset
        out.append(ids)
    out.append(torch.tensor([[11, 12, EOS, 13, 14, 15, EOS, EOS, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]]))
    return out


@torch.no_grad()
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / ".runtime/qwen4-tiny")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    config = H.make_text_config(dict(TEXT_CONFIG, layer_types=[
        "indexed_attention" if t == "full_attention" else t for t in TEXT_CONFIG["layer_types"]
    ]))
    model = M.Qwen4MoeTextModel(config).float().eval()
    for name, param in model.named_parameters():
        if name.endswith("A_log"):
            param.uniform_(-1.0, 1.0)
        elif name.endswith("dt_bias"):
            param.uniform_(-2.0, 1.0)
        else:
            param.normal_(0.0, 0.2)
    lm_head = torch.randn(config.vocab_size, config.hidden_size) * 0.2

    # Weights in the real key layout (bf16, like the checkpoint); the reference
    # below runs on the same bf16-rounded values in fp32.
    tensors: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if any(k.endswith(b) for b in DERIVED_BUFFERS):
            continue
        v = v.to(torch.bfloat16)
        if k.endswith("ngram_embedding.weight"):
            base = k[: -len("weight")]
            for i, part in enumerate(torch.chunk(v, SPLIT_PARTS, dim=0)):
                tensors[f"model.language_model.{base}shard_{i}.weight"] = part.contiguous()
        else:
            tensors[f"model.language_model.{k}"] = v.contiguous()
    tensors["lm_head.weight"] = lm_head.to(torch.bfloat16)
    save_file(tensors, str(args.out / "model.safetensors"), metadata={"format": "pt"})

    state = {k: v for k, v in model.state_dict().items()}
    for k in list(state):
        if not any(k.endswith(b) for b in DERIVED_BUFFERS):
            state[k] = state[k].to(torch.bfloat16).float()
    model.load_state_dict(state)
    lm_head = lm_head.to(torch.bfloat16).float()

    cfg_json = dict(
        architectures=["Qwen4MoeForConditionalGeneration"],
        model_type="qwen4_moe",
        language_model_only=True,
        tie_word_embeddings=False,
        text_config=TEXT_CONFIG,
    )
    (args.out / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    # Reference outputs from the full transformers model.
    ref = dict(prompts=[], layers=[], pre_mixer=[], mixed=[], logits=[], ngram_rows=[])
    ngram_mod = model.layers[1].ple.ple_embedding
    real_embedding = ngram_mod.ngram_embedding
    for ids in prompts():
        captured: list[torch.Tensor] = []
        hooks = [layer.register_forward_hook(lambda _m, _i, out, c=captured: c.append(out.detach().clone()))
                 for layer in model.layers]
        recorder = H.RowGather(H.TensorRowStore(real_embedding.weight.detach()), torch.device("cpu"), torch.float32)
        ngram_mod.ngram_embedding = recorder
        out = model(input_ids=ids, use_cache=False)
        ngram_mod.ngram_embedding = real_embedding
        for h in hooks:
            h.remove()
        ref["prompts"].append(ids)
        ref["layers"].append(torch.stack([c[0] for c in captured]))  # [L, T, 8192]
        ref["pre_mixer"].append(captured[-1][0])
        ref["mixed"].append(out.last_hidden_state[0])
        ref["logits"].append(out.last_hidden_state[0] @ lm_head.T)
        ref["ngram_rows"].append(recorder.calls[0])
    torch.save(ref, args.out / "reference.pt")
    sparse = max(i.shape[1] for i in ref["prompts"]) > config.indexer_budget + config.indexer_compress_ratio - 1
    print(f"wrote {args.out}: {len(tensors)} tensors, prompts {[i.shape[1] for i in ref['prompts']]}, sparse={sparse}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
