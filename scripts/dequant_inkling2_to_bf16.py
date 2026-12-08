"""Dequantize official thinkingmachines/Inkling-2-Mini (NVFP4 + MXFP8 + BF16) to sharded BF16.

Matches Hugging Face transformers `Inkling2LoopDequantizeExperts` + `Interleave(dim=1)`
exactly, splitting MoE experts into per-expert gate_proj/up_proj/down_proj BF16 weights
and writing one safetensors shard per physical decoder layer for low-RAM EXL3 conversion.
Also copies tokenizer, configs, chat template, and mtp.safetensors unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch


E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
EXPERTS_PER_CHUNK = 16


@torch.no_grad()
def dequantize_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor | None,
    denominator: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize NVFP4 (amax present) or MXFP8 (amax None) expert tensor to BF16.

    Exact match to transformers `Inkling2LoopDequantizeExperts`:
    - NVFP4: two E2M1 nibbles per uint8 byte (low nibble = even index), float8_e4m3fn
      scale per 16 values, per-expert factor = amax / outer_scale_denominator.
    - MXFP8: float8_e4m3fn values with uint8 UE8M0 scale `2 ** (scale - 127)` per 32 values.
    """
    num_experts, rows = weight.shape[:2]
    columns = weight.shape[2] * 2 if amax is not None else weight.shape[2]
    output = torch.empty((num_experts, rows, columns), dtype=torch.bfloat16, device="cpu")

    byte_to_values = None
    expert_factor = None
    if amax is not None:
        e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
        byte_idx = torch.arange(256, device=device)
        byte_to_values = torch.stack((e2m1[byte_idx & 0xF], e2m1[byte_idx >> 4]), dim=-1)
        expert_factor = amax.to(device=device, dtype=torch.float32) / denominator.to(
            device=device, dtype=torch.float32
        )

    for start in range(0, num_experts, EXPERTS_PER_CHUNK):
        end = min(start + EXPERTS_PER_CHUNK, num_experts)
        sl = slice(start, end)
        w_chunk = weight[sl].to(device=device)
        s_chunk = scale[sl].to(device=device, dtype=torch.float32)
        if amax is None:
            values = w_chunk.to(torch.float32).view(*s_chunk.shape, 32)
            values = values * torch.exp2(s_chunk - 127.0)[..., None]
        else:
            codes = w_chunk.to(torch.uint8).long()
            values = byte_to_values[codes].view(*s_chunk.shape, 16) * s_chunk[..., None]
            values = values * expert_factor[sl, None, None, None]
        output[sl] = values.reshape(end - start, rows, columns).to(torch.bfloat16).cpu()

    return output


def deinterleave_w13(w13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """De-interleave checkpoint w13 [E, 2*I, H] -> (gate [E, I, H], up [E, I, H]).

    Matches transformers `Interleave(dim=1)` followed by `chunk(2, dim=1)`:
    checkpoint rows along dim=1 alternate [gate_0, up_0, gate_1, up_1, ...].
    """
    num_experts, two_i, hidden = w13.shape
    assert two_i % 2 == 0
    paired = w13.view(num_experts, two_i // 2, 2, hidden)
    gate = paired[:, :, 0, :].contiguous()
    up = paired[:, :, 1, :].contiguous()
    return gate, up


def convert_checkpoint(
    source_dir: Path,
    output_dir: Path,
    *,
    include_vision: bool = False,
    device_str: str = "auto",
) -> None:
    t0 = time.time()
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty or new: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"Dequantizing {source_dir} -> {output_dir} on {device}", flush=True)

    config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(config["text_config"]["num_hidden_layers"])
    unpadded_vocab = int(config["text_config"]["unpadded_vocab_size"])

    # Copy tokenizer / metadata / mtp.safetensors unchanged
    copy_names = [
        "chat_template.jinja",
        "generation_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "mtp.safetensors",
        "README.md",
    ]
    for name in copy_names:
        src = source_dir / name
        if src.is_file():
            shutil.copy2(src, output_dir / name)
    tiktoken_src = source_dir / "tiktoken"
    if tiktoken_src.is_dir():
        shutil.copytree(tiktoken_src, output_dir / "tiktoken")

    # Write clean BF16 config (drop NVFP4 modelopt quantization_config)
    bf16_config = dict(config)
    bf16_config.pop("quantization_config", None)
    (output_dir / "config.json").write_text(
        json.dumps(bf16_config, indent=2) + "\n", encoding="utf-8"
    )

    model_file = source_dir / "model-00001-of-00001.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing {model_file}")

    weight_map: dict[str, str] = {}
    total_bytes = 0

    def write_shard(filename: str, tensors: dict[str, torch.Tensor]) -> None:
        nonlocal total_bytes
        path = output_dir / filename
        save_file(tensors, str(path), metadata={"format": "pt"})
        for k, v in tensors.items():
            weight_map[k] = filename
            total_bytes += v.numel() * v.element_size()

    with safe_open(str(model_file), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        layer_prefix = "model.llm.layers."
        base_tensors: dict[str, torch.Tensor] = {}
        vision_tensors: dict[str, torch.Tensor] = {}
        layer_keys: list[list[str]] = [[] for _ in range(num_layers)]

        for k in all_keys:
            if k.startswith("model.visual."):
                if include_vision:
                    vision_tensors[k] = f.get_tensor(k)
                continue
            if k.startswith(layer_prefix):
                rest = k[len(layer_prefix):]
                layer_idx = int(rest.split(".", 1)[0])
                layer_keys[layer_idx].append(k)
            else:
                t = f.get_tensor(k)
                if k == "model.llm.unembed.weight" and t.shape[0] > unpadded_vocab:
                    t = t[:unpadded_vocab].contiguous()
                base_tensors[k] = t

        print(f"Writing base shard ({len(base_tensors)} tensors)...", flush=True)
        write_shard("model-base.safetensors", base_tensors)
        del base_tensors

        if include_vision and vision_tensors:
            print(f"Writing vision shard ({len(vision_tensors)} tensors)...", flush=True)
            write_shard("model-vision.safetensors", vision_tensors)
            del vision_tensors

        for layer_idx in range(num_layers):
            lt0 = time.time()
            keys = set(layer_keys[layer_idx])
            prefix = f"model.llm.layers.{layer_idx}."
            exp_prefix = prefix + "mlp.experts."
            out_tensors: dict[str, torch.Tensor] = {}

            # Copy all non-expert tensors for this layer verbatim
            for k in sorted(keys):
                if not k.startswith(exp_prefix):
                    out_tensors[k] = f.get_tensor(k)

            # Dequantize w13 and w2
            w13_key = exp_prefix + "w13_weight"
            w2_key = exp_prefix + "w2_weight"
            is_nvfp4 = (w13_key + "_amax") in keys
            w13 = dequantize_experts(
                f.get_tensor(w13_key),
                f.get_tensor(w13_key + "_scale"),
                f.get_tensor(w13_key + "_amax") if is_nvfp4 else None,
                f.get_tensor(w13_key + "_outer_scale_denominator") if is_nvfp4 else None,
                device=device,
            )
            gate, up = deinterleave_w13(w13)
            del w13
            down = dequantize_experts(
                f.get_tensor(w2_key),
                f.get_tensor(w2_key + "_scale"),
                f.get_tensor(w2_key + "_amax") if is_nvfp4 else None,
                f.get_tensor(w2_key + "_outer_scale_denominator") if is_nvfp4 else None,
                device=device,
            )

            num_experts = gate.shape[0]
            for e in range(num_experts):
                out_tensors[f"{exp_prefix}{e}.gate_proj.weight"] = gate[e].contiguous()
                out_tensors[f"{exp_prefix}{e}.up_proj.weight"] = up[e].contiguous()
                out_tensors[f"{exp_prefix}{e}.down_proj.weight"] = down[e].contiguous()
            del gate, up, down

            shard_name = f"model-layer-{layer_idx:02d}.safetensors"
            write_shard(shard_name, out_tensors)
            del out_tensors
            fmt = "NVFP4" if is_nvfp4 else "MXFP8"
            print(
                f"  Layer {layer_idx:02d}/{num_layers - 1} ({fmt} -> BF16) -> {shard_name} "
                f"[{time.time() - lt0:.1f}s]",
                flush=True,
            )

    index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map,
    }
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Done: {len(weight_map)} tensors, {total_bytes / 1024**3:.2f} GiB in {time.time() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-vision", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    convert_checkpoint(
        args.source,
        args.output,
        include_vision=args.include_vision,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
