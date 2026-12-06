"""Check the layer-streamed Qwen4 harness against transformers' full model.

Builds a tiny random `Qwen4MoeTextModel` (same layer pattern, HC, PLE on
layer index 1, QSA with a 16-token budget so prompts run well past the
dense regime), runs it whole, then runs the same weights through
`qwen4_ref_harness.stream_forward`. Every per-layer residual, the final
mixer output and the n-gram row ids must match.

Needs no checkpoint. Run with transformers main on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import sys

import qwen4_ref_harness as H  # must precede transformers

import torch

from transformers.models.qwen4_moe import modeling_qwen4_moe as M


def tiny_config(eos: int):
    layer_types = ["linear_attention"] * 3 + ["full_attention"]
    return H.make_text_config(
        dict(
            vocab_size=512,
            hidden_size=64,
            num_hidden_layers=8,
            layer_types=layer_types * 2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            hc_count=4,
            hc_lowrank=16,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=16,
            indexer_compress_ratio=4,
            ple_layer_ids=[2],
            ple_embed_dim=64,
            ngram_size=3,
            heads_per_ngram=8,
            ngram_vocab_size_base=1000,
            make_ngram_vocab_size_divisible_by=512,
            split_ngram_parts=1,
            ple_conv_kernel_size=4,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000.0,
                partial_rotary_factor=0.25,
                mrope_section=[2, 1, 1],
                mrope_interleaved=True,
            ),
            partial_rotary_factor=0.25,
            rms_norm_eps=1e-6,
            eos_token_id=500,
            bos_token_id=500,
            output_gate_type="sigmoid",
            hidden_act="silu",
            tie_word_embeddings=False,
            dtype="float32",
        )
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--atol", type=float, default=1e-5)
    args = p.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)

    eos = 500
    config = tiny_config(eos)
    model = M.Qwen4MoeTextModel(config).to(device=device, dtype=torch.float32).eval()
    # post_init zeroes norms and the PLE conv; randomise everything so no
    # path is trivially zero.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("A_log"):
                param.uniform_(-1.0, 1.0)
            else:
                param.normal_(0.0, 0.2)
    lm_head = torch.randn(config.vocab_size, config.hidden_size, device=device) * 0.2

    gen = torch.Generator().manual_seed(1)
    prompts = []
    for length in (7, 37, 83):
        ids = torch.randint(0, 499, (1, length), generator=gen)
        if length > 20:
            ids[0, length // 3] = eos  # EOS mid-sequence exercises the n-gram window reset
        prompts.append(ids)
    synthetic = torch.tensor([[11, 12, eos, 13, 14, 15, eos, eos, 16]])

    # Full model, with per-layer outputs captured by hooks.
    full_layers: list[list[torch.Tensor]] = []
    full_mixed = []
    for ids in prompts:
        captured: list[torch.Tensor] = []
        hooks = [
            layer.register_forward_hook(lambda _m, _i, out, c=captured: c.append(out.detach().clone()))
            for layer in model.layers
        ]
        with torch.no_grad():
            out = model(input_ids=ids.to(device), use_cache=False)
        for h in hooks:
            h.remove()
        full_layers.append(captured)
        full_mixed.append(out.last_hidden_state)

    # Expected n-gram row ids straight from the real n-gram module.
    ngram_mod = model.layers[1].ple.ple_embedding
    expected_rows = []
    real_embedding = ngram_mod.ngram_embedding
    recorder = H.RowGather(H.TensorRowStore(real_embedding.weight.detach()), device, torch.float32)
    ngram_mod.ngram_embedding = recorder
    with torch.no_grad():
        for ids in prompts + [synthetic]:
            ngram_mod(ids.to(device), None)
    ngram_mod.ngram_embedding = real_embedding
    expected_rows = recorder.calls

    # Streamed harness over the same weights.
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loader = H.StateDictLoader(state)
    streamed_layers: list[list[torch.Tensor]] = [[] for _ in prompts]

    def hook(layer_idx: int, pi: int, hidden: torch.Tensor) -> None:
        streamed_layers[pi].append(hidden.detach().clone())

    res = H.stream_forward(
        config, loader, prompts, device, torch.float32, layer_hook=hook, extra_ngram_ids=[synthetic]
    )

    failures = 0
    worst = 0.0

    def compare(tag: str, a: torch.Tensor, b: torch.Tensor) -> None:
        nonlocal failures, worst
        scale = max(1.0, b.float().abs().max().item())
        d = (a.float() - b.float()).abs().max().item() / scale
        worst = max(worst, d)
        if d > args.atol:
            failures += 1
            print(f"FAIL {tag}: max diff {d:.3e} (relative to max |x| {scale:.3g})")

    for pi, ids in enumerate(prompts):
        if len(streamed_layers[pi]) != config.num_hidden_layers:
            print(f"FAIL prompt {pi}: {len(streamed_layers[pi])} layer outputs")
            failures += 1
            continue
        for li in range(config.num_hidden_layers):
            compare(f"prompt {pi} layer {li}", streamed_layers[pi][li], full_layers[pi][li])
        compare(f"prompt {pi} mixed", res["mixed"][pi], full_mixed[pi])
        logits_s = H.lm_head_logits(res["mixed"][pi], lm_head)
        logits_f = H.lm_head_logits(full_mixed[pi], lm_head)
        compare(f"prompt {pi} logits", logits_s, logits_f)

    got_rows = res["ngram_rows"] + res["extra_ngram_rows"]
    if len(got_rows) != len(expected_rows):
        print(f"FAIL n-gram lookups: {len(got_rows)} vs {len(expected_rows)}")
        failures += 1
    for i, (g, e) in enumerate(zip(got_rows, expected_rows)):
        if not torch.equal(g, e):
            print(f"FAIL n-gram row ids, sequence {i}")
            failures += 1

    # The sparse path must actually have been exercised: 83 tokens > budget 16 + tail 3.
    longest = max(ids.shape[1] for ids in prompts)
    sparse = longest > config.indexer_budget + config.indexer_compress_ratio - 1
    print(
        f"prompts={[ids.shape[1] for ids in prompts]} layers={config.num_hidden_layers} "
        f"sparse_exercised={sparse} worst_rel_diff={worst:.3e} failures={failures}"
    )
    if not sparse:
        failures += 1

    # Negative control: the same comparison must catch a corrupted n-gram
    # table (rows rolled by one) at layer 1.
    key = f"layers.1.{H.NGRAM_KEY}.weight"
    bad_state = dict(state)
    bad_state[key] = torch.roll(state[key], shifts=1, dims=0)
    bad_layers: list[torch.Tensor] = []
    H.stream_forward(
        config,
        H.StateDictLoader(bad_state),
        prompts[-1:],
        device,
        torch.float32,
        layer_hook=lambda li, _pi, h: bad_layers.append(h.detach().clone()) if li == 1 else None,
    )
    control = (bad_layers[0] - full_layers[-1][1]).abs().max().item()
    control_ok = control > 1e3 * max(worst, 1e-6)
    print(f"negative control (rolled n-gram rows): layer-1 diff {control:.3e} detected={control_ok}")
    if not control_ok:
        failures += 1
    print("PASS" if failures == 0 else "FAIL")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
