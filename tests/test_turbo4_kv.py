"""Host-runnable unit tests for Turbo4 / Turbo4-QJL KV cache and Inkling-2 prefix caching.

Runs on Windows/Linux CPU without requiring GPU, ROCm, or Triton. Torch-backed
CacheLayer_turbo4 tests run automatically when PyTorch is available and are skipped
only when Torch is absent.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
VENDOR = ROOT / "vendor" / "rocm-exl3"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantlab.methods.exl3 import cache_policy, cache_precision, prefix_cache  # noqa: E402

# Load turbo4_codebook directly by file path so tests stay Torch-free on CPU hosts.
_cb_spec = importlib.util.spec_from_file_location(
    "turbo4_codebook_under_test",
    VENDOR / "exllamav3" / "cache" / "turbo4_codebook.py",
)
turbo4_cb = importlib.util.module_from_spec(_cb_spec)
_cb_spec.loader.exec_module(turbo4_cb)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


def _uniform_q4_roundtrip_np(x: np.ndarray) -> np.ndarray:
    """Reference ExLlamaV3 uniform Q4 (H32 + absmax + 16 midpoint bins)."""
    arr = np.asarray(x, dtype=np.float16).astype(np.float32)
    lead, dim = arr.shape[:-1], arr.shape[-1]
    y = turbo4_cb.hadamard_h32_np(arr).reshape(*lead, dim // 32, 32)
    s = np.max(np.abs(y), axis=-1, keepdims=True) + np.float32(1e-10)
    q = np.clip(np.floor(y / s * 8.0 + 8.0), 0, 15)
    s16 = s.astype(np.float16).astype(np.float32)
    y_hat = ((q - 7.5) / 8.0) * s16
    return turbo4_cb.hadamard_h32_np(y_hat.reshape(*lead, dim)).astype(np.float16)


class Turbo4CodebookTests(unittest.TestCase):
    def test_centroids_valid_symmetric_monotone(self):
        vals = turbo4_cb.validate_turbo4_centroids(turbo4_cb.TURBO4_CENTROIDS)
        self.assertEqual(len(vals), 16)
        self.assertTrue(all(-1.0 <= v <= 1.0 for v in vals))
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        for i in range(8):
            self.assertAlmostEqual(vals[i], -vals[15 - i], places=7)

    def test_invalid_centroids_rejected(self):
        with self.assertRaises(ValueError):
            turbo4_cb.validate_turbo4_centroids(turbo4_cb.TURBO4_CENTROIDS[:15])
        with self.assertRaises(ValueError):
            turbo4_cb.validate_turbo4_centroids(list(turbo4_cb.TURBO4_CENTROIDS[:-1]) + [1.2])
        asym = list(turbo4_cb.TURBO4_CENTROIDS)
        asym[0] += 0.01
        with self.assertRaises(ValueError):
            turbo4_cb.validate_turbo4_centroids(asym)

    def test_hip_header_centroids_match_python_codebook(self):
        hdr = (VENDOR / "exllamav3" / "exllamav3_ext" / "rocm" / "turbo4_kv_rdna.hip.h").read_text(encoding="utf-8")
        m = re.search(r"POS_CENTROIDS\[8\]\s*=\s*\{([^}]+)\}", hdr)
        self.assertIsNotNone(m, "POS_CENTROIDS[8] missing from turbo4_kv_rdna.hip.h")
        nums = [float(x.strip().rstrip("f")) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
        self.assertEqual(len(nums), 8)
        for a, b in zip(nums, turbo4_cb.TURBO4_POS_CENTROIDS):
            self.assertAlmostEqual(a, b, places=8)

    def test_hip_kernel_rdna3_constraints_and_abi_export(self):
        hip = (VENDOR / "exllamav3" / "exllamav3_ext" / "rocm" / "turbo4_kv_rdna.hip").read_text(encoding="utf-8")
        self.assertIn("quantlab_exl3_turbo4_kv_abi()", hip)
        self.assertIn("return 1;", hip)
        self.assertNotIn("hipLaunchCooperativeKernel", hip)
        self.assertNotIn("cudaLaunchCooperativeKernel", hip)
        self.assertNotIn("__shared__", hip)

    def test_h32_is_orthogonal_self_inverse(self):
        rng = np.random.default_rng(123)
        q = rng.standard_normal((16, 128)).astype(np.float32)
        k = rng.standard_normal((16, 128)).astype(np.float32)
        q_rot = turbo4_cb.hadamard_h32_np(q)
        k_rot = turbo4_cb.hadamard_h32_np(k)
        q_back = turbo4_cb.hadamard_h32_np(q_rot)
        np.testing.assert_allclose(q_back, q, atol=1e-5)
        dot_orig = np.sum(q * k, axis=-1)
        dot_rot = np.sum(q_rot * k_rot, axis=-1)
        np.testing.assert_allclose(dot_rot, dot_orig, atol=1e-4)

    def test_pack_unpack_roundtrip_bit_exact(self):
        rng = np.random.default_rng(7)
        q_idx = rng.integers(0, 16, size=(5, 4, 32), dtype=np.uint32)
        packed = turbo4_cb.pack_nibbles_np(q_idx)
        self.assertEqual(packed.shape, (5, 16))
        self.assertEqual(packed.dtype, np.int32)
        unpacked = turbo4_cb.unpack_nibbles_np(packed)
        np.testing.assert_array_equal(unpacked, q_idx)

        signs = rng.random((5, 4, 32)) >= 0.5
        kq = turbo4_cb.pack_qjl_bits_np(signs)
        self.assertEqual(kq.shape, (5, 4))
        self.assertEqual(kq.dtype, np.int32)
        unsigns = turbo4_cb.unpack_qjl_bits_np(kq)
        np.testing.assert_array_equal(unsigns > 0, signs)

    def test_zero_and_extreme_rows_finite(self):
        x = np.zeros((4, 128), dtype=np.float16)
        x[1, :32] = np.float16(1e-4)
        x[2, 0] = np.float16(1000.0)
        x[3, :] = np.float16(-50.0)
        for qjl in (False, True):
            qw, sc, kq, kr = turbo4_cb.turbo4_quant_np(x, qjl=qjl)
            rec = turbo4_cb.turbo4_dequant_np(qw, sc, kq, kr)
            self.assertTrue(np.isfinite(rec).all())
            np.testing.assert_array_equal(rec[0], np.zeros(128, dtype=np.float16))

    def test_turbo4_beats_uniform_q4_and_qjl_improves_inner_product(self):
        rng = np.random.default_rng(2025)
        ch_scale = (1.0 + 3.0 * (rng.random((1, 128)) < 0.08)).astype(np.float32)
        ch_bias = (0.4 * rng.standard_normal((1, 128))).astype(np.float32)
        k = (rng.standard_normal((512, 128)) * ch_scale + ch_bias).astype(np.float16)
        q_ind = rng.standard_normal((512, 128)).astype(np.float32)
        q_corr = (0.6 * k.astype(np.float32) + 0.8 * q_ind)

        k_q4 = _uniform_q4_roundtrip_np(k).astype(np.float32)
        qw4, sc4, _, _ = turbo4_cb.turbo4_quant_np(k, qjl=False)
        k_t4 = turbo4_cb.turbo4_dequant_np(qw4, sc4).astype(np.float32)
        qwj, scj, kqj, krj = turbo4_cb.turbo4_quant_np(k, qjl=True)
        k_qjl = turbo4_cb.turbo4_dequant_np(qwj, scj, kqj, krj).astype(np.float32)

        kf = k.astype(np.float32)
        mse_q4 = float(np.mean((k_q4 - kf) ** 2) / np.mean(kf ** 2))
        mse_t4 = float(np.mean((k_t4 - kf) ** 2) / np.mean(kf ** 2))
        mse_qjl = float(np.mean((k_qjl - kf) ** 2) / np.mean(kf ** 2))

        self.assertLess(mse_t4, mse_q4 * 0.92, f"turbo4 ({mse_t4:.6f}) should beat q4 ({mse_q4:.6f})")
        self.assertLess(mse_qjl, mse_t4 * 0.35, f"turbo4_qjl ({mse_qjl:.6f}) should strongly beat turbo4 ({mse_t4:.6f})")

        # Inner product unbiasedness & rotated-domain equivalence
        k_qjl_rot = turbo4_cb.turbo4_dequant_rotated_np(qwj, scj, kqj, krj)
        q_corr_rot = turbo4_cb.hadamard_h32_np(q_corr)
        dot_rot = np.sum(q_corr_rot * k_qjl_rot, axis=-1)
        dot_dec = np.sum(q_corr * k_qjl, axis=-1)
        np.testing.assert_allclose(dot_rot, dot_dec, rtol=1e-2, atol=5e-2)

        # Correlated inner-product bias & RMSE
        dot_true = np.sum(q_corr * kf, axis=-1)
        bias_q4 = abs(float(np.mean(np.sum(q_corr * k_q4, axis=-1) - dot_true)))
        bias_qjl = abs(float(np.mean(dot_dec - dot_true)))
        self.assertLess(bias_qjl, bias_q4 * 0.35)


class Turbo4CLIAndPolicyWiringTests(unittest.TestCase):
    def test_cli_and_resolve_support_turbo4_and_turbo4_qjl(self):
        parser = argparse.ArgumentParser()
        cache_precision.add_cache_precision_args(parser)
        for fmt in ("turbo4", "turbo4_qjl"):
            args = parser.parse_args(["--cache-type", fmt])
            self.assertEqual(cache_precision.resolve_cache_types(args), (fmt, fmt))
            self.assertTrue(cache_precision.is_quantized(fmt, fmt))
            self.assertEqual(cache_precision.qc_staging_env(fmt, fmt, "off"), "0")
            self.assertIsNone(cache_precision.qc_staging_env(fmt, fmt, "on"))

    def test_mixing_turbo4_rejected(self):
        for fmt in ("turbo4", "turbo4_qjl"):
            for other in ("f16", "q4", "q5", "q6", "q8", "aster5", "turbo4", "turbo4_qjl"):
                if other == fmt:
                    continue
                for k, v in ((fmt, other), (other, fmt)):
                    with self.subTest(k=k, v=v):
                        ns = SimpleNamespace(cache_type=None, cache_type_k=k, cache_type_v=v)
                        with self.assertRaisesRegex(ValueError, "mix"):
                            cache_precision.resolve_cache_types(ns)
                        with self.assertRaisesRegex(ValueError, "mix"):
                            cache_precision.cache_kwargs(k, v)

    def test_cache_kwargs_and_storage_reporting(self):
        sentinel = type("CacheLayer_turbo4", (), {})
        kw = cache_precision.cache_kwargs("turbo4", "turbo4", turbo4_layer_type=sentinel)
        self.assertEqual(kw, {"layer_type": sentinel, "k_bits": 4, "v_bits": 4, "compand_a": 0, "qjl": False})
        kw_qjl = cache_precision.cache_kwargs("turbo4_qjl", "turbo4_qjl", turbo4_layer_type=sentinel)
        self.assertEqual(kw_qjl, {"layer_type": sentinel, "k_bits": 4, "v_bits": 4, "compand_a": 0, "qjl": True})

        class _T:
            def __init__(self, n, es, shape):
                self._n, self._es, self.shape = n, es, shape
            def numel(self): return self._n
            def element_size(self): return self._es

        class _Layer:
            def __init__(self, fmt, tensors, meta):
                self.cache_format = fmt
                self.k_bits = 4
                self.v_bits = 4
                self._tensors = tensors
                self._meta = meta
            def get_tensors(self): return self._tensors
            def get_metadata_tensors(self): return self._meta

        layer_t4 = _Layer("turbo4", [_T(1024, 4, (1, 256, 4))], [_T(16, 4, (16,))])
        st = cache_precision.cache_storage(SimpleNamespace(layers={(0, 0): layer_t4}))
        self.assertEqual((st["cache_k"], st["cache_v"]), ("turbo4", "turbo4"))
        self.assertEqual(st["tensor_bytes"], 1024 * 4 + 64)

        layer_qjl = _Layer("turbo4_qjl", [_T(1024, 4, (1, 256, 4)), _T(256, 4, (1, 256, 1)), _T(256, 2, (1, 256, 1))], [_T(16, 4, (16,))])
        st2 = cache_precision.cache_storage(SimpleNamespace(layers={(0, 0): layer_qjl}))
        self.assertEqual((st2["cache_k"], st2["cache_v"]), ("turbo4_qjl", "turbo4_qjl"))

    def test_cache_policy_accepts_turbo4_and_rejects_mixed_sides(self):
        cfg = b'{"model_type":"inkling2"}'
        for fmt in ("turbo4", "turbo4_qjl"):
            pol = {
                "version": 1,
                "config_sha256": hashlib.sha256(cfg).hexdigest(),
                "components": {"target": [{"layer_idx": 5, "kv_heads": 8, "head_dim": 128, "k": fmt, "v": fmt}]},
            }
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "pol.json"
                p.write_text(json.dumps(pol), encoding="utf-8")
                loaded = cache_policy.load_cache_policy(p)
                descs = {"target": [{"layer_idx": 5, "kv_heads": 8, "head_dim": 128}]}
                self.assertEqual(cache_policy.validate_cache_policy(loaded, cfg, descs), {"target": {5: (fmt, fmt)}})

                pol["components"]["target"][0]["v"] = "q4"
                p.write_text(json.dumps(pol), encoding="utf-8")
                with self.assertRaises(ValueError):
                    cache_policy.load_cache_policy(p)


class Inkling2PrefixCacheAndDSparkStateTests(unittest.TestCase):
    def _make_fake_dspark(self, ring_size: int = 16, sliding_window: int = 12, hidden: int = 8):
        class _RingLayer:
            def __init__(self):
                self.sliding_window = sliding_window
                self.k_ring = np.zeros((1, ring_size, 2, 4), dtype=np.float32)
                self.v_ring = np.zeros((1, ring_size, 2, 4), dtype=np.float32)

        class _GlobalLayer:
            pass

        class _FakeDSpark:
            def __init__(self):
                self.layers = [_RingLayer(), _GlobalLayer(), _RingLayer()]
                self._f_rnn = None

        return _FakeDSpark()

    def test_dspark_stash_restore_wraparound_and_interleaved_isolation(self):
        draft = self._make_fake_dspark(ring_size=16, sliding_window=12, hidden=8)
        rng = np.random.default_rng(99)

        # Turn 1 writes 20 tokens (wraps ring_size=16; active sliding_window=12 covers positions [8..20))
        pos_turn1 = 20
        expected_k0 = {}
        expected_v0 = {}
        expected_k2 = {}
        expected_v2 = {}
        for p in range(pos_turn1):
            slot = p % 16
            k0 = rng.standard_normal((2, 4)).astype(np.float32)
            v0 = rng.standard_normal((2, 4)).astype(np.float32)
            k2 = rng.standard_normal((2, 4)).astype(np.float32)
            v2 = rng.standard_normal((2, 4)).astype(np.float32)
            draft.layers[0].k_ring[0, slot] = k0
            draft.layers[0].v_ring[0, slot] = v0
            draft.layers[2].k_ring[0, slot] = k2
            draft.layers[2].v_ring[0, slot] = v2
            if p >= pos_turn1 - 12:
                expected_k0[slot] = k0.copy()
                expected_v0[slot] = v0.copy()
                expected_k2[slot] = k2.copy()
                expected_v2[slot] = v2.copy()
        turn1_frnn = rng.standard_normal((1, 8)).astype(np.float32)
        draft._f_rnn = turn1_frnn.copy()

        snap = prefix_cache.stash_dspark_state(draft, position=pos_turn1)
        self.assertIsNotNone(snap)
        self.assertEqual(snap["position"], pos_turn1)
        self.assertEqual(set(snap["rings"].keys()), {0, 2})
        self.assertEqual(snap["rings"][0]["start_pos"], 8)
        self.assertEqual(snap["rings"][0]["k"].shape, (12, 2, 4))
        self.assertGreater(snap["bytes"], 0)

        # Interleaved Request B pollutes all rings and _f_rnn with unrelated garbage
        draft.layers[0].k_ring[:] = 999.0
        draft.layers[0].v_ring[:] = -999.0
        draft.layers[2].k_ring[:] = 777.0
        draft.layers[2].v_ring[:] = -777.0
        draft._f_rnn = np.full((1, 8), -42.0, dtype=np.float32)

        # Request C (cache miss) clears DSpark rings & _f_rnn cleanly
        prefix_cache.clear_dspark_state(draft)
        self.assertIsNone(draft._f_rnn)
        self.assertEqual(float(np.abs(draft.layers[0].k_ring).max()), 0.0)
        self.assertEqual(float(np.abs(draft.layers[2].v_ring).max()), 0.0)

        # Turn 2 hits Request A's prefix cache at position=20 -> active window restored bit-exact
        restored = prefix_cache.restore_dspark_state(draft, snap, position=pos_turn1)
        self.assertTrue(restored)
        np.testing.assert_array_equal(draft._f_rnn, turn1_frnn)
        for slot in range(16):
            if slot in expected_k0:
                np.testing.assert_array_equal(draft.layers[0].k_ring[0, slot], expected_k0[slot])
                np.testing.assert_array_equal(draft.layers[0].v_ring[0, slot], expected_v0[slot])
                np.testing.assert_array_equal(draft.layers[2].k_ring[0, slot], expected_k2[slot])
                np.testing.assert_array_equal(draft.layers[2].v_ring[0, slot], expected_v2[slot])
            else:
                # Inactive wrapped slots must stay zeroed, never holding Request B garbage
                self.assertEqual(float(np.abs(draft.layers[0].k_ring[0, slot]).max()), 0.0)

        # Mismatched position refuses stale snapshot and leaves state cleanly cleared
        self.assertFalse(prefix_cache.restore_dspark_state(draft, snap, position=pos_turn1 + 4))
        self.assertIsNone(draft._f_rnn)
        self.assertEqual(float(np.abs(draft.layers[0].k_ring).max()), 0.0)

    def test_vendor_generator_prefix_cache_hooks_present(self):
        job_src = (VENDOR / "exllamav3" / "generator" / "job.py").read_text(encoding="utf-8")
        gen_src = (VENDOR / "exllamav3" / "generator" / "generator.py").read_text(encoding="utf-8")
        pt_src = (VENDOR / "exllamav3" / "generator" / "pagetable.py").read_text(encoding="utf-8")
        self.assertIn("attach_dspark_stash", job_src)
        self.assertIn("restore_dspark_state", job_src)
        self.assertIn("clear_dspark_state", job_src)
        self.assertIn("seq.prefill_complete", job_src)
        self.assertIn('getattr(self.draft_model, "_f_rnn", None) is None', gen_src)
        self.assertIn("self.generator.draft_cache.get_all_tensors()", pt_src)

    def test_triton_paged_check_qc_codebook_accepts_turbo4_and_aster5(self):
        src_path = VENDOR / "exllamav3" / "modules" / "attention_fn" / "triton_paged.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_check_qc_codebook")
        fake_torch = SimpleNamespace(float16="f16", float32="f32", int32="i32")
        env = {"math": math, "torch": fake_torch, "_check_tensor": lambda *a, **k: None}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src_path), "exec"), env)
        check = env["_check_qc_codebook"]

        q = SimpleNamespace(device="cuda:0")
        cb16 = SimpleNamespace(dtype="f32", shape=(16,), device="cuda:0")
        cb32 = SimpleNamespace(dtype="f32", shape=(32,), device="cuda:0")
        # Valid turbo4 (4-bit, 16 entries, no polynomial) & aster5 (5-bit, 32 entries, optional cubic)
        check(cb16, q, 4, 4, None)
        check(cb32, q, 5, 5, (0.83, 0.17))
        check(cb32, q, 5, 5, None)
        # Invalid combinations must fail fast
        with self.assertRaises(ValueError):
            check(cb16, q, 4, 4, (0.83, 0.17))
        with self.assertRaises(ValueError):
            check(cb32, q, 4, 4, None)
        with self.assertRaises(ValueError):
            check(cb16, q, 5, 5, None)
        with self.assertRaises(ValueError):
            check(cb16, q, 6, 6, None)

    def test_job_checkpoint_boundary_and_desync_guard_behavior(self):
        src_path = VENDOR / "exllamav3" / "generator" / "job.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        job_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Job")
        fn_bound = next(n for n in job_cls.body if isinstance(n, ast.FunctionDef) and n.name == "is_checkpoint_boundary")
        fn_stash = next(n for n in job_cls.body if isinstance(n, ast.FunctionDef) and n.name == "maybe_stash_recurrent")

        attached = []
        env = {
            "PAGE_SIZE": 256,
            "attach_dspark_stash": lambda cache, ph, dm, pos: attached.append((ph, pos)),
        }
        exec(compile(ast.Module(body=[fn_bound, fn_stash], type_ignores=[]), str(src_path), "exec"), env)
        is_bound = env["is_checkpoint_boundary"]
        maybe_stash = env["maybe_stash_recurrent"]

        class _FakeJob:
            def __init__(self, seq_len, kv_pos, prefill_complete, last_cp=None, cached_pages=0, state_pos=None):
                page = SimpleNamespace(kv_position=256, phash=b"page0")
                self.sequences = [SimpleNamespace(
                    sequence_ids=list(range(seq_len)),
                    kv_position=kv_pos,
                    prefill_complete=prefill_complete,
                    allocated_pages=[page] * max(1, (kv_pos // 256) + 1),
                )]
                self.cached_pages = cached_pages
                self.last_recurrent_checkpoint_pos = last_cp
                self.recurrent_state = SimpleNamespace(position=kv_pos if state_pos is None else state_pos)
                self.generator = SimpleNamespace(
                    max_chunk_size=1024,
                    recurrent_checkpoint_interval=2048,
                    recurrent_checkpoint_interval_pp=4096,
                    dflash_draft=True,
                    draft_model=object(),
                )
            def is_checkpoint_boundary(self, override_interval=None):
                return is_bound(self, override_interval)

        # Short-prompt Turn 1 crossing page 0 during generation -> MUST stash!
        j_short = _FakeJob(seq_len=257, kv_pos=256, prefill_complete=True, last_cp=None)
        self.assertTrue(is_bound(j_short))
        # Once stashed at 256, page 512 follows normal interval=2048 (no extra decode overhead)
        j_after = _FakeJob(seq_len=513, kv_pos=512, prefill_complete=True, last_cp=256)
        self.assertFalse(is_bound(j_after))
        # Long-prompt prefill does NOT trigger premature stash at 256
        j_long_pf = _FakeJob(seq_len=10000, kv_pos=256, prefill_complete=False, last_cp=None)
        self.assertFalse(is_bound(j_long_pf))

        # maybe_stash_recurrent skips desynced speculative overshoot, stashes when synced + attaches DSpark
        stashed_puts = []
        fake_rc = SimpleNamespace(put=lambda ph, st: stashed_puts.append((ph, st.position)))
        j_desync = _FakeJob(seq_len=257, kv_pos=256, prefill_complete=True, last_cp=None, state_pos=260)
        maybe_stash(j_desync, fake_rc)
        self.assertEqual(stashed_puts, [])
        self.assertEqual(attached, [])

        maybe_stash(j_short, fake_rc)
        self.assertEqual(stashed_puts, [(b"page0", 256)])
        self.assertEqual(attached, [(b"page0", 256)])


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed on this host")
class Turbo4CacheLayerCPUTests(unittest.TestCase):
    def _load_turbo4_cls(self):
        # Load CacheLayer_turbo4 with stubbed ext if exllamav3_ext is not built/loaded.
        if str(VENDOR) not in sys.path:
            sys.path.insert(0, str(VENDOR))
        if "exllamav3_ext" not in sys.modules:
            import importlib.machinery
            import types
            stub = types.ModuleType("exllamav3_ext")
            ext_suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
            stub.__spec__ = importlib.machinery.ModuleSpec(
                "exllamav3_ext",
                loader=object(),
                origin=f"exllamav3_ext{ext_suffix}",
            )
            sys.modules["exllamav3_ext"] = stub
        from exllamav3.cache.turbo4 import CacheLayer_turbo4
        return CacheLayer_turbo4

    def test_cpu_paged_roundtrip_and_copy_page(self):
        CacheLayer_turbo4 = self._load_turbo4_cls()
        attn = SimpleNamespace(num_kv_heads=4, head_dim=64)
        for qjl in (False, True):
            cl = CacheLayer_turbo4(None, attn, 0, 512, qjl=qjl)
            cl.alloc(torch.device("cpu"))
            self.assertEqual(cl.cache_format, "turbo4_qjl" if qjl else "turbo4")
            self.assertEqual(len(cl.get_tensors()), 6 if qjl else 4)
            self.assertEqual(len(cl.get_qkv()), 10 if qjl else 8)
            k = torch.randn((1, 20, 4, 64), dtype=torch.half)
            v = torch.randn((1, 20, 4, 64), dtype=torch.half)
            seqlens = torch.tensor([10], dtype=torch.int32)
            bt = torch.tensor([[1, 0]], dtype=torch.int32)
            cl.update_kv_direct(seqlens, bt, k, v, 20)
            kh, vh = cl.get_kv(seqlens + 20, bt, sliding_window=20)
            cos_k = float(torch.nn.functional.cosine_similarity(kh[1, 10:30].float().reshape(-1), k[0].float().reshape(-1), dim=0))
            cos_v = float(torch.nn.functional.cosine_similarity(vh[1, 10:30].float().reshape(-1), v[0].float().reshape(-1), dim=0))
            self.assertGreater(cos_k, 0.998 if qjl else 0.993)
            self.assertGreater(cos_v, 0.993)

            cl2 = CacheLayer_turbo4(None, attn, 1, 512, qjl=qjl)
            cl2.alloc(torch.device("cpu"))
            cl2.copy_page(cl, 1, 0, 30)
            self.assertTrue(torch.equal(cl2.qk[0, :30], cl.qk[1, :30]))
            if qjl:
                self.assertTrue(torch.equal(cl2.kq[0, :30], cl.kq[1, :30]))
                self.assertTrue(torch.equal(cl2.kr[0, :30], cl.kr[1, :30]))

    def test_torch_dspark_prefix_stash_restore_and_eviction(self):
        self._load_turbo4_cls()
        from collections import OrderedDict
        from exllamav3.generator.dspark_prefix import (
            attach_dspark_stash,
            clear_dspark_state,
            restore_dspark_state,
        )

        class _FakeRC(OrderedDict):
            def __init__(self, max_size):
                super().__init__()
                self.max_size = max_size
                self.current_size = 0
                self.metrics = {"stash_evictions": 0}
            def update_total_size(self):
                self.current_size = sum(v["checkpoint_size"] for v in self.values())
                return self.current_size

        layer0 = SimpleNamespace(
            sliding_window=8,
            k_ring=torch.randn((1, 16, 2, 4), dtype=torch.half),
            v_ring=torch.randn((1, 16, 2, 4), dtype=torch.half),
        )
        layer2 = SimpleNamespace(
            sliding_window=8,
            k_ring=torch.randn((1, 16, 2, 4), dtype=torch.half),
            v_ring=torch.randn((1, 16, 2, 4), dtype=torch.half),
        )
        draft = SimpleNamespace(layers=[layer0, SimpleNamespace(), layer2], _f_rnn=torch.randn((1, 16)), device=torch.device("cpu"))
        orig_k0 = layer0.k_ring.clone()
        orig_frnn = draft._f_rnn.clone()

        rc = _FakeRC(max_size=1024)
        rc[b"old"] = {"checkpoint_size": 900}
        rc[b"cur"] = {"checkpoint_size": 100}
        ok = attach_dspark_stash(rc, b"cur", draft, position=20)
        self.assertTrue(ok)
        self.assertIn("dspark_state", rc[b"cur"])
        self.assertNotIn(b"old", rc)
        self.assertEqual(rc.metrics["stash_evictions"], 1)

        # Pollute and verify restore recovers active wrapped slots [12..20) % 16 exactly
        layer0.k_ring.fill_(99.0)
        draft._f_rnn.fill_(-5.0)
        self.assertTrue(restore_dspark_state(draft, rc[b"cur"]["dspark_state"], position=20))
        self.assertTrue(torch.equal(draft._f_rnn, orig_frnn))
        active_slots = [(12 + i) % 16 for i in range(8)]
        for s in range(16):
            if s in active_slots:
                self.assertTrue(torch.equal(layer0.k_ring[0, s], orig_k0[0, s]))
            else:
                self.assertEqual(float(layer0.k_ring[0, s].abs().max().item()), 0.0)
        clear_dspark_state(draft)
        self.assertIsNone(draft._f_rnn)


if __name__ == "__main__":
    unittest.main()
