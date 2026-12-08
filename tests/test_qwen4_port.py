"""Unit tests for the Qwen4 port's CPU-side helpers (conversion recipe, staging, GPU lease,
calibration packing, n-gram source resolution). No model, GPU or extension needed."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_loaded_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _can_symlink(tmp: Path) -> bool:
    try:
        (tmp / "_probe_link").symlink_to(tmp)
        (tmp / "_probe_link").unlink()
        return True
    except (OSError, NotImplementedError):
        return False


class ConvertRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conv = _load_script("convert_qwen4_exl3")

    def test_parse_layer_bits_ranges_and_singles(self):
        bits = self.conv.parse_layer_bits("0-1:4,2:3,3-4:2", 5)
        self.assertEqual(bits, {0: 4, 1: 4, 2: 3, 3: 2, 4: 2})

    def test_parse_layer_bits_rejects_overlap(self):
        with self.assertRaisesRegex(ValueError, "given twice"):
            self.conv.parse_layer_bits("0-3:3,3-4:4", 5)

    def test_parse_layer_bits_rejects_missing_layers(self):
        with self.assertRaisesRegex(ValueError, r"\[3, 4\]"):
            self.conv.parse_layer_bits("0-2:3", 5)

    def test_tensor_role(self):
        p = "model.language_model.layers.7."
        cases = {
            p + "mlp.experts.12.down_proj": "expert",
            p + "mlp.shared_expert.gate_proj": "shared",
            p + "linear_attn.in_proj_qkv": "gdn",
            p + "self_attn.q_proj": "attn",
            p + "attn_hyper_connection.input_mix_weight_up": "hc",
            p + "mlp_hyper_connection.input_mix_weight_down": "hc",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up": "hc",
        }
        for key, role in cases.items():
            self.assertEqual(self.conv.tensor_role(key), role, key)

    def test_tensor_role_unknown_raises(self):
        # An uncovered tensor must stop the conversion, not silently take some default width
        with self.assertRaisesRegex(ValueError, "no bit-width role"):
            self.conv.tensor_role("model.language_model.layers.1.ple.key_proj")

    def test_tensor_role_mtp_keys(self):
        cases = {
            "mtp.layers.0.mlp.experts.3.gate_proj": "expert",
            "mtp.layers.0.mlp.shared_expert.up_proj": "shared",
            "mtp.layers.0.self_attn.q_proj": "attn",
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down": "hc",
            "mtp.hyper_connection_mixer.input_mix_weight_up": "hc",
        }
        for key, role in cases.items():
            self.assertEqual(self.conv.tensor_role(key), role, key)
        self.assertEqual(self.conv.layer_of("mtp.layers.0.mlp.experts.3.gate_proj"), 0)

    def test_build_recipe_expert_down_bits_override(self):
        import types

        class Linear:
            def __init__(self, key):
                self.key, self.qmap, self.qbits_key, self.modules = key, "q", "bits", []
                self.in_features_unpadded = self.out_features_unpadded = 4

        fake = types.ModuleType("exllamav3.modules.linear")
        fake.Linear = Linear
        p = "model.language_model.layers.{}.mlp.experts.0.{}"
        mods = [Linear(p.format(i, proj)) for i in range(2) for proj in ("gate_proj", "up_proj", "down_proj")]
        model = types.SimpleNamespace(modules = mods, config = types.SimpleNamespace(num_hidden_layers = 2))
        args = types.SimpleNamespace(expert_bits = "0-1:2", expert_down_bits = "0:3,1:4", mtp_expert_bits = 4,
                                     shared_bits = 5, gdn_bits = 5, attn_bits = 5, hc_bits = 6, head_bits = 6)
        with mock.patch.dict(sys.modules, {"exllamav3": types.ModuleType("exllamav3"),
                                           "exllamav3.modules": types.ModuleType("exllamav3.modules"),
                                           "exllamav3.modules.linear": fake}):
            recipe, _ = self.conv.build_recipe(model, args)
            self.assertEqual(recipe["tensors"][p.format(0, "gate_proj")], 2)
            self.assertEqual(recipe["tensors"][p.format(0, "down_proj")], 3)
            self.assertEqual(recipe["tensors"][p.format(1, "down_proj")], 4)
            args.expert_down_bits = None
            recipe, _ = self.conv.build_recipe(model, args)
            self.assertEqual(recipe["tensors"][p.format(1, "down_proj")], 2)

    def test_layer_of(self):
        self.assertEqual(self.conv.layer_of("model.language_model.layers.31.mlp.experts.0.up_proj"), 31)
        self.assertIsNone(self.conv.layer_of("lm_head"))

    def test_stage_links_checkpoint_and_copies_compat_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            if not _can_symlink(td):
                self.skipTest("symlinks not permitted here")
            ckpt, stage_dir = td / "ckpt", td / "stage"
            (ckpt / "tokenizer-compat").mkdir(parents = True)
            (ckpt / "config.json").write_text("{}")
            (ckpt / "model-00001.safetensors").write_text("w")
            (ckpt / "tokenizer_config.json").write_text("root")      # superseded by compat's
            (ckpt / "tokenizer-compat" / "tokenizer.json").write_text("tok")
            (ckpt / "tokenizer-compat" / "tokenizer_config.json").write_text("compat")

            self.conv.stage(ckpt, stage_dir)
            self.conv.stage(ckpt, stage_dir)        # idempotent

            self.assertTrue((stage_dir / "config.json").is_symlink())
            self.assertTrue((stage_dir / "model-00001.safetensors").is_symlink())
            self.assertFalse((stage_dir / "tokenizer.json").is_symlink())
            self.assertEqual((stage_dir / "tokenizer.json").read_text(), "tok")
            self.assertEqual((stage_dir / "tokenizer_config.json").read_text(), "compat")
            self.assertFalse((stage_dir / "tokenizer-compat").exists())

    def test_stage_requires_compat_tokenizer(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt"
            ckpt.mkdir()
            with self.assertRaises(FileNotFoundError):
                self.conv.stage(ckpt, Path(td) / "stage")


class GpuLeaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.dict(os.environ):       # the module sets EXL3_BC_ATTN on import
            cls.engine = _load_script("qwen4_engine")

    def test_lease_is_exclusive_and_released(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "locks" / "local-gpu.lock"
            with self.engine.gpu_lease("test-run", lock = lock):
                held = json.loads(lock.read_text())
                self.assertEqual(held["run"], "test-run")
                self.assertEqual(held["pid"], os.getpid())
                with self.assertRaises(FileExistsError):
                    with self.engine.gpu_lease("second", lock = lock):
                        pass
                self.assertTrue(lock.exists())      # the failed second lease leaves it alone
            self.assertFalse(lock.exists())

    def test_lease_keeps_a_lock_it_does_not_own(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "local-gpu.lock"
            with self.engine.gpu_lease("mine", lock = lock):
                lock.write_text(json.dumps({"pid": 1, "run": "other", "nonce": "x"}))
            self.assertEqual(json.loads(lock.read_text())["run"], "other")


@unittest.skipIf(torch is None, "torch not installed in host Python")
class CalibrationPackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.cal = _load_script("build_qwen4_calibration")
        except ImportError as e:
            raise unittest.SkipTest(f"calibration deps missing: {e}")

    class _Tok:
        def encode(self, text, add_special_tokens = False):
            return mock.Mock(ids = [ord(c) for c in text])

    def test_pack_rows_exact_width_with_eos_between_documents(self):
        rows = self.cal.pack(self._Tok(), ["abc", "de", "fghij"], rows = 2, cols = 4)
        eos = self.cal.EOS
        self.assertEqual(rows, [[97, 98, 99, eos], [100, 101, eos, 102]])

    def test_pack_raises_when_text_runs_out(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            self.cal.pack(self._Tok(), ["ab"], rows = 2, cols = 4)

    def test_mix_fills_64_rows(self):
        self.assertEqual(sum(self.cal.MIX.values()), 64)

    def test_articles_drops_wiki_title_and_short_entries(self):
        text = "Title A\n" + "x" * 60 + "</doc>\nTitle B\nshort</doc>\n"
        self.assertEqual(self.cal.articles("wiki", text), ["x" * 60])


@unittest.skipIf(torch is None, "torch not installed in host Python")
class NgramSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "vendor" / "rocm-exl3"))
        try:
            from exllamav3.architecture import qwen4
        except Exception as e:      # the vendored package needs its native extension
            raise unittest.SkipTest(f"exllamav3 not importable: {e}")
        cls.q = qwen4

    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("EXL3_QWEN4_NGRAM_SOURCE", None)
        os.environ.pop("EXL3_QWEN4_ENGRAM", None)

    def test_priority_override_env_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            a, b, c = (td / n for n in ("a.gguf", "b.gguf", "c.gguf"))
            for f in (a, b, c):
                f.write_text("")
            (td / self.q.NGRAM_SIDECAR).write_text(f"{c}\n")
            self.assertEqual(self.q.resolve_ngram_source(str(td)), str(c))
            os.environ["EXL3_QWEN4_ENGRAM"] = str(b)
            self.assertEqual(self.q.resolve_ngram_source(str(td)), str(b))
            self.assertEqual(self.q.resolve_ngram_source(str(td), str(a)), str(a))

    def test_ple_state_rewind_restores_window_and_history(self):
        from types import SimpleNamespace
        ple = SimpleNamespace(hash = SimpleNamespace(ngram_size = 3, eos = 99), conv_kernel_size = 4,
                              dilation = 3, hc_count = 2, hidden_size = 4)
        from exllamav3.modules.arch_specific.qwen4 import Qwen4PLELayerState
        st = Qwen4PLELayerState(SimpleNamespace(ple = ple), max_batch_size = 2, max_history = 4, cache_id = 0)
        st.alloc("cpu")
        pad, W = st.conv_len, st.width                                    # 9, 8
        # A forward of s = 3 tokens on slot 1 after a history of 2 tokens
        prev = torch.randn(1, pad, W)
        gvn = torch.randn(1, 3, W)
        window = torch.cat([prev, gvn], dim = 1)
        hist = torch.tensor([[5, 6, 7, 8, 9]])                            # 2 history + 3 new tokens
        st.conv[1] = window[0, -pad:]
        st.tokens[1] = hist[0, -2:]
        st.record([1], window, hist)
        st.rewind(1, 2, 2)                                                # keep only the first new token
        self.assertTrue(torch.equal(st.conv[1], window[0, :pad + 1][-pad:]))
        self.assertTrue(torch.equal(st.tokens[1], torch.tensor([6, 7])))
        st.record([1], window, hist)
        st.rewind(1, 2, 0)                                                # nothing rejected: state kept
        self.assertNotIn(1, st.history)
        with self.assertRaises(AssertionError):
            st.rewind(1, 2, 1)                                            # no recorded forward left

    def test_ple_state_stash_round_trip(self):
        from types import SimpleNamespace
        from exllamav3.modules.arch_specific.qwen4 import Qwen4PLELayerState
        ple = SimpleNamespace(hash = SimpleNamespace(ngram_size = 3, eos = 99), conv_kernel_size = 4,
                              dilation = 3, hc_count = 2, hidden_size = 4)
        st = Qwen4PLELayerState(SimpleNamespace(ple = ple), max_batch_size = 2, max_history = 0, cache_id = 0)
        st.alloc("cpu")
        st.conv[0] = torch.randn(st.conv_len, st.width)
        st.tokens[0] = torch.tensor([3, 4])
        saved = st.stash(0)
        conv0, tok0 = st.conv[0].clone(), st.tokens[0].clone()
        st.clear(0)
        self.assertFalse(torch.equal(st.conv[0], conv0))
        st.unstash(1, saved)                                              # restore into another slot
        self.assertTrue(torch.equal(st.conv[1], conv0) and torch.equal(st.tokens[1], tok0))

    def test_numpy_ngram_hash_matches_torch_reference(self):
        h = self.q.Qwen4NgramHash(vocab_size = 248320, ngram_size = 3, heads_per_ngram = 8,
                                  base = 20000003, ple_layer_index = 0, seed = 1234, eos = 248044)
        g = torch.Generator().manual_seed(7)
        for b, s in ((1, 1), (1, 9), (3, 17)):
            ids = torch.randint(0, 248320, (b, s), generator = g)
            ids[ids % 5 == 0] = 248044                                   # EOS segment breaks
            for hist in (None, torch.randint(0, 248320, (b, 2), generator = g)):
                self.assertTrue(torch.equal(h.rows(ids, hist), h.rows_torch(ids, hist)))

    def test_default_is_model_shards_and_missing_source_raises(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(self.q.resolve_ngram_source(td))
            with self.assertRaises(FileNotFoundError):
                self.q.resolve_ngram_source(td, os.path.join(td, "missing.gguf"))


if __name__ == "__main__":
    unittest.main()
