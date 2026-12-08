"""Unit and contract tests for Inkling-2-Mini dequantization and runtime CLI wiring."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_loaded_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "torch not installed in host Python")
class Inkling2DequantTests(unittest.TestCase):
    def test_dequantize_nvfp4_and_mxfp8(self):
        mod = _load_script("dequant_inkling2_to_bf16")

        # NVFP4: 1 expert, 2 rows, 32 cols -> packed u8 [1, 2, 16], scale [1, 2, 2]
        # Nibble 0x2 = 1.0, nibble 0x4 = 2.0 -> byte 0x42 = (low=1.0, high=2.0)
        w_u8 = torch.full((1, 2, 16), 0x42, dtype=torch.uint8)
        scale = torch.full((1, 2, 2), 2.0, dtype=torch.float8_e4m3fn)
        amax = torch.tensor([6.0], dtype=torch.float32)
        denom = torch.tensor([2.0], dtype=torch.float32)  # factor = 3.0
        out = mod.dequantize_experts(w_u8, scale, amax, denom, device=torch.device("cpu"))
        self.assertEqual(tuple(out.shape), (1, 2, 32))
        self.assertEqual(out.dtype, torch.bfloat16)
        # even cols = 1.0 * 2.0 * 3.0 = 6.0; odd cols = 2.0 * 2.0 * 3.0 = 12.0
        self.assertTrue(torch.allclose(out[0, :, 0::2].float(), torch.full((2, 16), 6.0)))
        self.assertTrue(torch.allclose(out[0, :, 1::2].float(), torch.full((2, 16), 12.0)))

        # MXFP8: 1 expert, 2 rows, 64 cols, scale=128 => 2^(128-127) = 2.0
        w_fp8 = torch.full((1, 2, 64), 1.5, dtype=torch.float8_e4m3fn)
        s_u8 = torch.full((1, 2, 2), 128, dtype=torch.uint8)
        out8 = mod.dequantize_experts(w_fp8, s_u8, None, None, device=torch.device("cpu"))
        self.assertEqual(tuple(out8.shape), (1, 2, 64))
        self.assertTrue(torch.allclose(out8.float(), torch.full((1, 2, 64), 3.0)))

    def test_deinterleave_w13(self):
        mod = _load_script("dequant_inkling2_to_bf16")
        # 2 experts, 2*3 rows, 4 cols: even rows are gate, odd rows are up
        w13 = torch.arange(2 * 6 * 4, dtype=torch.bfloat16).view(2, 6, 4)
        gate, up = mod.deinterleave_w13(w13)
        self.assertEqual(tuple(gate.shape), (2, 3, 4))
        self.assertEqual(tuple(up.shape), (2, 3, 4))
        self.assertTrue(torch.equal(gate, w13[:, 0::2, :]))
        self.assertTrue(torch.equal(up, w13[:, 1::2, :]))


class Inkling2LauncherParserTests(unittest.TestCase):
    def test_dspark_and_moe_split_flags(self):
        launcher = _load_script("launch_runtime")
        p = launcher.parser()
        args = p.parse_args(["speed", "-m", "dummy", "--spec-type", "draft-dspark", "--moe-cpu-split", "32"])
        self.assertEqual(args.spec_type, "draft-dspark")
        self.assertEqual(args.moe_cpu_split, 32)
        self.assertIsNone(args.mtp)


class Inkling2OptimizationContractTests(unittest.TestCase):
    """Static and CPU-level contract checks for Inkling-2 runtime optimizations."""

    def _read_vendor(self, rel_path: str) -> str:
        return (ROOT / "vendor" / "rocm-exl3" / rel_path).read_text(encoding="utf-8")

    def test_diagnostic_env_overrides_and_memory_contracts(self):
        inkling2_src = self._read_vendor("exllamav3/modules/arch_specific/inkling2.py")
        self.assertIn("EXL3_INKLING2_FUSED_OPS", inkling2_src)
        self.assertNotIn("forget_w_f32", inkling2_src)
        self.assertNotIn("gain_w_f32", inkling2_src)
        self.assertIn("inkling2_block_attn_res", inkling2_src)
        self.assertIn("inkling2_message_gate_mix", inkling2_src)
        self.assertIn("inkling2_static_sconv", inkling2_src)
        self.assertIn("inkling2_dynamic_sconv", inkling2_src)
        self.assertIn("inkling2_l2_clip", inkling2_src)

        triton_src = self._read_vendor("exllamav3/modules/attention_fn/inkling2_triton.py")
        self.assertIn("EXL3_INKLING2_ATTN_OPT", triton_src)
        self.assertIn("EXL3_QC_STAGING", triton_src)

        bsm_src = self._read_vendor("exllamav3/modules/block_sparse_mlp.py")
        self.assertIn("EXL3_ROCM_SHARDED_MGEMV", bsm_src)

        mch_src = self._read_vendor("exllamav3/model/moe_cpu_host.py")
        self.assertIn("EXL3_MOE_HOST_HANDOFF", mch_src)
        self.assertIn("_detect_physical_cores", mch_src)

        bsm_cpu_src = self._read_vendor("exllamav3/modules/block_sparse_mlp_cpu.py")
        self.assertIn("select_cpu_offload_layers", bsm_cpu_src)
        self.assertIn("EXL3_MOE_CPU_OFFLOAD_ORDER", bsm_cpu_src)

        gen_src = self._read_vendor("exllamav3/generator/generator.py")
        self.assertIn('params["num_draft_tokens"] = window', gen_src)

        mtp_src = self._read_vendor("exllamav3/architecture/inkling2_mtp.py")
        self.assertIn("inkling2_markov_bias_argmax", mtp_src)
        self.assertIn('params.get("num_draft_tokens"', mtp_src)

    def test_rocm_bindings_guarded_for_cuda_builds(self):
        bindings_src = self._read_vendor("exllamav3/exllamav3_ext/bindings.cpp")
        self.assertIn("rocm/inkling2_ops.hip.h", bindings_src)
        self.assertIn("USE_ROCM", bindings_src)
        for op in (
            "inkling2_block_attn_res",
            "inkling2_message_gate_mix",
            "inkling2_static_sconv",
            "inkling2_dynamic_sconv",
            "inkling2_small_linear_f32",
            "inkling2_l2_clip",
            "inkling2_markov_bias_argmax",
        ):
            self.assertIn(f'"{op}"', bindings_src)

    def test_select_cpu_offload_layers_visit_and_byte_priority(self):
        import os
        from types import ModuleType, SimpleNamespace
        from unittest import mock

        # Load block_sparse_mlp_cpu cleanly even when host Python lacks torch/exllamav3_ext.
        fake_torch = ModuleType("torch")
        fake_ext = ModuleType("exllamav3_ext")
        fake_pkg = ModuleType("exllamav3")
        fake_ext_pkg = ModuleType("exllamav3.ext")
        fake_ext_pkg.exllamav3_ext = fake_ext
        fake_mod_pkg = ModuleType("exllamav3.modules")
        bsm_path = ROOT / "vendor" / "rocm-exl3" / "exllamav3" / "modules" / "block_sparse_mlp_cpu.py"

        with mock.patch.dict(
            sys.modules,
            {
                "torch": torch if torch is not None else fake_torch,
                "exllamav3": fake_pkg,
                "exllamav3.ext": fake_ext_pkg,
                "exllamav3.modules": fake_mod_pkg,
            },
        ):
            spec = importlib.util.spec_from_file_location("exllamav3.modules.block_sparse_mlp_cpu", bsm_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            select = mod.select_cpu_offload_layers

        # Simulate Inkling-2 Profile A: L0-5 (1x, 3b), L6-17 (3x, 4b), L18-19 (1x, 3b), L20-23 (1x, 5b)
        layer_map = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
        bits_by_layer = {i: (3 if i < 6 or i in (18, 19) else (4 if i < 18 else 5)) for i in range(24)}
        tmap = {}
        headers = {"shard.safetensors": {}}
        rels = [[".experts.0.gate_proj"], [".experts.0.up_proj"], [".experts.0.down_proj"]]
        for i, b in bits_by_layer.items():
            for group in rels:
                base = f"model.llm.layers.{i}.mlp{group[0]}"
                nbytes = b * 1000
                for suffix, sz, shp in (
                    (".trellis", nbytes, [16, 16, 16 * b]),
                    (".suh", 64, [256]),
                    (".svh", 64, [256]),
                    (".mul1", 4, [1]),
                ):
                    tmap[base + suffix] = "shard.safetensors"
                    headers["shard.safetensors"][base + suffix] = {"data_offsets": [0, sz], "shape": shp}

        stc = SimpleNamespace(tensor_file_map=tmap, file_headers=headers)
        cfg_loop = SimpleNamespace(layer_map=layer_map, num_hidden_layers=24, stc=stc)
        sample = "model.llm.layers.0.mlp"

        # budget=3 -> highest-VRAM 1x layers (L23, L22, L21)
        pick3 = select(cfg_loop, sample, rels, budget=3, order_mode="auto")
        self.assertEqual([c["layer_idx"] for c in pick3], [23, 22, 21])

        # budget=6 -> all 5b 1x layers then 3b 1x layers in descending index order (L23..L18)
        pick6 = select(cfg_loop, sample, rels, budget=6, order_mode="auto")
        self.assertEqual([c["layer_idx"] for c in pick6], [23, 22, 21, 20, 19, 18])

        # budget=14 -> all 12 1x-visited layers BEFORE any 3x-visited loop layer (L6..17)
        pick14 = select(cfg_loop, sample, rels, budget=14, order_mode="auto")
        self.assertEqual([c["layer_idx"] for c in pick14][:12], [23, 22, 21, 20, 19, 18, 5, 4, 3, 2, 1, 0])
        self.assertTrue(all(6 <= c["layer_idx"] <= 17 for c in pick14[12:]))

        # Explicit sequential override returns None (preserves greedy load order)
        self.assertIsNone(select(cfg_loop, sample, rels, budget=4, order_mode="sequential"))
        with mock.patch.dict(os.environ, {"EXL3_MOE_CPU_OFFLOAD_ORDER": "sequential"}):
            self.assertIsNone(select(cfg_loop, sample, rels, budget=4))

        # Standard uniform / non-looped model returns None in auto mode
        cfg_uniform = SimpleNamespace(layer_map=list(range(24)), num_hidden_layers=24, stc=stc)
        self.assertIsNone(select(cfg_uniform, sample, rels, budget=4, order_mode="auto"))
        cfg_nomap = SimpleNamespace(layer_map=None, num_hidden_layers=24, stc=stc)
        self.assertIsNone(select(cfg_nomap, sample, rels, budget=4, order_mode="auto"))

    def test_qkv_input_norm_w_not_stacked_during_deferred_load(self):
        """Regression: RMSNorm.load() uses deferred tensor fills, so Inkling2DecoderLayer.load()
        must leave qkv_input_norm_w=None and stack lazily on first forward() after end_deferred_load()."""
        inkling2_src = self._read_vendor("exllamav3/modules/arch_specific/inkling2.py")
        load_start = inkling2_src.index("class Inkling2DecoderLayer")
        load_def = inkling2_src.index("def load(", load_start)
        unload_def = inkling2_src.index("def unload(", load_def)
        forward_def = inkling2_src.index("def forward(", unload_def)

        load_body = inkling2_src[load_def:unload_def]
        forward_body = inkling2_src[forward_def:]

        self.assertIn("self.qkv_input_norm_w = None", load_body)
        self.assertNotIn("torch.stack((qw, kw, vw)", load_body)
        self.assertIn("if self.qkv_input_norm_w is None:", forward_body)
        self.assertIn("torch.stack((qw, kw, vw)", forward_body)


if __name__ == "__main__":
    unittest.main()
