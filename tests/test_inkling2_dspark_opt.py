"""CPU unit and static contract tests for Inkling-2-Mini DSpark compaction (Step 4)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "rocm-exl3"
MTP_PATH = VENDOR / "exllamav3" / "architecture" / "inkling2_mtp.py"
GEN_PATH = VENDOR / "exllamav3" / "generator" / "generator.py"
HIP_PATH = VENDOR / "exllamav3" / "exllamav3_ext" / "rocm" / "inkling2_dspark_ops.hip"
HIP_H_PATH = VENDOR / "exllamav3" / "exllamav3_ext" / "rocm" / "inkling2_dspark_ops.hip.h"


class DSparkOptContractTests(unittest.TestCase):
    """Static RDNA3/contract checks that run on any Python without torch or GPU."""

    def test_files_and_abi_symbol_exist(self):
        self.assertTrue(MTP_PATH.is_file())
        self.assertTrue(HIP_PATH.is_file())
        self.assertTrue(HIP_H_PATH.is_file())

        hip_src = HIP_PATH.read_text(encoding="utf-8")
        hip_h = HIP_H_PATH.read_text(encoding="utf-8")
        mtp_src = MTP_PATH.read_text(encoding="utf-8")

        self.assertIn("quantlab_exl3_inkling2_dspark_ops_abi", hip_src)
        self.assertIn("quantlab_exl3_inkling2_dspark_v3_abi", hip_src)
        for fn in (
            "inkling2_dspark_q4_quantize",
            "inkling2_dspark_q4_dequant",
            "inkling2_dspark_q4_linear",
            "inkling2_dspark_q4_qkv_split",
            "inkling2_dspark_q4_kv_split",
            "inkling2_dspark_q4_gate_up_silu",
            "inkling2_dspark_mix_rmsnorm",
            "inkling2_dspark_ring_kv_update",
            "inkling2_dspark_swa_block_attn",
            "inkling2_dspark_markov_rnn_step_i8",
            "inkling2_markov_bias_argmax_i8",
            "inkling2_dspark_markov_sample_i8",
            "inkling2_dspark_markov_branch_rollout_i8",
        ):
            self.assertIn(fn, hip_h)
            self.assertIn(fn, hip_src)

        for fn in (
            "inkling2_dspark_q4_quantize",
            "inkling2_dspark_q4_linear",
            "inkling2_dspark_q4_qkv_split",
            "inkling2_dspark_q4_kv_split",
            "inkling2_dspark_q4_gate_up_silu",
            "inkling2_dspark_mix_rmsnorm",
            "inkling2_dspark_ring_kv_update",
            "inkling2_dspark_swa_block_attn",
            "inkling2_dspark_markov_rnn_step_i8",
            "inkling2_markov_bias_argmax_i8",
            "inkling2_dspark_markov_sample_i8",
            "inkling2_dspark_markov_branch_rollout_i8",
        ):
            self.assertIn(fn, mtp_src)

        # Preserve existing kill-switches and contracts + Track A.3 contracts
        for token in (
            "EXL3_DSPARK_COMPACT",
            "EXL3_DSPARK_V3_OPS",
            "EXL3_DSPARK_ADAPTIVE_DEPTH",
            "EXL3_DSPARK_CONF_SKIP",
            "EXL3_DSPARK_CONF_REACH",
            "EXL3_DSPARK_SOFTCAP",
            "EXL3_DSPARK_TREE",
            "EXL3_DSPARK_TREE_NODES",
            "EXL3_DSPARK_HIP_SWA",
            "EXL3_DSPARK_Q4_GROUP",
            'EXL3_DSPARK_Q4_GROUP", "64"',
            "DSPARK_RING_SIZE = 1024",
            "if seqlen > DSPARK_RING_SIZE:",
            "EXL3_DSPARK_Q4_CLIP",
            "EXL3_DSPARK_MARKOV_W1",
            "EXL3_DSPARK_FOLDED_QUANT",
            "EXL3_INKLING2_FUSED_OPS",
            "inkling2_markov_bias_argmax",
            'params.get("num_draft_tokens"',
            '"draft_confidence_len"',
            '"draft_conf"',
            "DSparkDraftTree",
            "build_dspark_tree_topology",
            "_select_best_first_tree_budget",
            "verify_tree_greedy",
            "sample_tree_from_state",
            "pinned_cuda_view",
        ):
            self.assertIn(token, mtp_src)

        gen_src = GEN_PATH.read_text(encoding="utf-8")
        for token in (
            "EXL3_DSPARK_TREE",
            "EXL3_DSPARK_TREE_NODES",
            "_iterate_gen_dspark_tree",
            "commit_dspark_tree_path",
            '"dspark_tree"',
        ):
            self.assertIn(token, gen_src)

    def test_hip_rdna3_safety_invariants(self):
        hip_src = HIP_PATH.read_text(encoding="utf-8")
        # No cooperative launches (hipDeviceAttributeCooperativeLaunch == 0 on WSL2)
        self.assertNotIn("cooperative_groups", hip_src)
        self.assertNotIn("LaunchCooperative", hip_src)
        # Wave32 shuffles only: every __shfl* call must specify width 32
        for m in re.finditer(r"__shfl(?:_xor|_down|_up)?\s*\(([^)]+)\)", hip_src):
            args = [a.strip() for a in m.group(1).split(",")]
            self.assertEqual(args[-1], "32", f"Expected wave32 width in {m.group(0)}")

    def test_q4_interleaved_fp16_magic_unpack_numpy(self):
        """Verify IEEE-754 binary16 0x6400 magic nibble unpack matches exact [q0..q7]."""
        rng = np.random.default_rng(42)
        N, K = 16, 128
        q = rng.integers(0, 16, size=(N, K // 8, 8), dtype=np.uint32)
        # Exact interleaved bit packing used in inkling2_dspark_ops.hip
        packed = (
            q[..., 0]
            | (q[..., 2] << 4)
            | (q[..., 4] << 8)
            | (q[..., 6] << 12)
            | (q[..., 1] << 16)
            | (q[..., 3] << 20)
            | (q[..., 5] << 24)
            | (q[..., 7] << 28)
        ).astype(np.uint32)

        def decode_pair(u32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lo = (u32 & 0xFFFF).astype(np.uint16).view(np.float16) - np.float16(1024.0)
            hi = (u32 >> 16).astype(np.uint16).view(np.float16) - np.float16(1024.0)
            return lo, hi

        q0, q1 = decode_pair((packed & 0x000F000F) | 0x64006400)
        q2, q3 = decode_pair(((packed >> 4) & 0x000F000F) | 0x64006400)
        q4, q5 = decode_pair(((packed >> 8) & 0x000F000F) | 0x64006400)
        q6, q7 = decode_pair(((packed >> 12) & 0x000F000F) | 0x64006400)

        rec = np.stack([q0, q1, q2, q3, q4, q5, q6, q7], axis=-1).astype(np.uint32)
        np.testing.assert_array_equal(rec, q)


_MTP_MOD = None


def _import_mtp_module():
    """Import inkling2_mtp helpers cleanly on CPU without building the native extension."""
    global _MTP_MOD
    if _MTP_MOD is not None:
        return _MTP_MOD

    import importlib
    from types import ModuleType

    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))

    # Avoid importing native exllamav3_ext when running pure-CPU unit tests,
    # without using mock.patch.dict(sys.modules) which would evict transitive torch modules.
    if "exllamav3.ext" not in sys.modules:
        import importlib.machinery
        fake_ext = ModuleType("exllamav3_ext")
        fake_ext.__spec__ = importlib.machinery.ModuleSpec("exllamav3_ext", None)
        fake_ext_pkg = ModuleType("exllamav3.ext")
        fake_ext_pkg.exllamav3_ext = fake_ext
        sys.modules.setdefault("exllamav3_ext", fake_ext)
        sys.modules.setdefault("exllamav3.ext", fake_ext_pkg)

    _MTP_MOD = importlib.import_module("exllamav3.architecture.inkling2_mtp")
    return _MTP_MOD


@unittest.skipIf(torch is None, "torch not installed in host Python")
class DSparkOptTorchCpuTests(unittest.TestCase):
    def test_q4_ref_roundtrip_g32_and_g64_and_zero_rows(self):
        mtp = _import_mtp_module()
        torch.manual_seed(0)
        w = torch.randn(32, 256, dtype=torch.float16) * 0.02
        w[0].zero_()
        w[1].fill_(0.125)

        for g in (32, 64):
            for clip in (False, True):
                q, sz = mtp.quantize_q4_ref(w, group_size=g, clip=clip)
                self.assertEqual(tuple(q.shape), (32, 32))
                self.assertEqual(q.dtype, torch.int32)
                self.assertEqual(tuple(sz.shape), (32, 256 // g, 2))
                self.assertEqual(sz.dtype, torch.float16)

                rec = mtp.dequantize_q4_ref(q, sz, group_size=g)
                self.assertEqual(rec.shape, w.shape)
                self.assertEqual(rec.dtype, torch.float16)
                self.assertTrue(torch.isfinite(rec).all())
                self.assertTrue(torch.allclose(rec[0], torch.zeros_like(rec[0])))
                self.assertTrue(torch.allclose(rec[1], w[1], atol=1e-3))

                rel_rms = (rec.float() - w.float()).pow(2).mean().sqrt() / w.float().pow(2).mean().sqrt()
                self.assertLess(float(rel_rms), 0.11)

    def test_i8_rowwise_quant_and_zero_row(self):
        mtp = _import_mtp_module()
        torch.manual_seed(1)
        w = torch.randn(64, 256, dtype=torch.float16) * 0.5
        w[0].zero_()
        q, s = mtp.quantize_i8_rowwise(w)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(s.dtype, torch.float16)
        rec = q.float() * s.float().unsqueeze(-1)
        self.assertTrue(torch.isfinite(rec).all())
        self.assertEqual(float(rec[0].abs().max()), 0.0)
        rel_rms = (rec - w.float()).pow(2).mean().sqrt() / w.float().pow(2).mean().sqrt()
        self.assertLess(float(rel_rms), 0.015)

    def test_q4_linear_and_gate_up_silu_cpu_ref(self):
        mtp = _import_mtp_module()
        torch.manual_seed(2)
        x = torch.randn(1, 8, 128, dtype=torch.float16)
        res = torch.randn(1, 8, 64, dtype=torch.float16)
        w = torch.randn(64, 128, dtype=torch.float16) * 0.05
        wg = torch.randn(64, 128, dtype=torch.float16) * 0.05
        wu = torch.randn(64, 128, dtype=torch.float16) * 0.05

        qw, szw = mtp.quantize_q4_ref(w, group_size=32, clip=True)
        y = mtp._q4_linear(x, qw, szw, 32, residual=res)
        y_ref = torch.nn.functional.linear(x, mtp.dequantize_q4_ref(qw, szw, 32)) + res
        self.assertTrue(torch.allclose(y, y_ref, atol=1e-3, rtol=1e-3))

        qg, szg = mtp.quantize_q4_ref(wg, group_size=32, clip=True)
        qu, szu = mtp.quantize_q4_ref(wu, group_size=32, clip=True)
        act = mtp._q4_gate_up_silu(x, qg, szg, qu, szu, 32)
        g_ref = torch.nn.functional.linear(x, mtp.dequantize_q4_ref(qg, szg, 32)).float()
        u_ref = torch.nn.functional.linear(x, mtp.dequantize_q4_ref(qu, szu, 32)).float()
        act_ref = (torch.nn.functional.silu(g_ref) * u_ref).to(torch.float16)
        self.assertTrue(torch.allclose(act, act_ref, atol=1e-3, rtol=1e-3))

    def test_chunked_folded_markov_and_sample_from_state_cpu(self):
        from types import SimpleNamespace
        from unittest import mock

        mtp = _import_mtp_module()
        torch.manual_seed(3)
        H, R, V = 64, 64, 130
        cfg = SimpleNamespace(
            directory="/nonexistent",
            mtp_config={
                "hidden_size": H,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "intermediate_size": 128,
                "local_layer_ids": [0],
                "sliding_window_size": 64,
                "block_size": 6,
                "markov_rank": R,
                "target_layer_ids": [0, 1],
            },
        )

        # Fake target lm_head
        lm_w = torch.randn(V, H, dtype=torch.float16) * 0.1

        class FakeLM:
            device = torch.device("cpu")
            softcap = 30.0

            def prepare_for_device(self, x, params):
                return x

            def forward(self, x, params):
                return torch.nn.functional.linear(x, lm_w)

        class FakeTarget:
            def __init__(self, lm):
                self.modules = [lm]
                self.logit_layer_idx = 0

        target = FakeTarget(FakeLM())
        ho_w = torch.randn(H, R, dtype=torch.float16) * 0.1
        ho_b = torch.randn(H, dtype=torch.float16) * 0.1
        w1 = torch.randn(V, R, dtype=torch.float16) * 0.1
        rnn_w = torch.randn(3 * R, 2 * R + 2 * H, dtype=torch.float16) * 0.05
        rnn_b = torch.randn(3 * R, dtype=torch.float16) * 0.05
        state = torch.randn(1, 6, H, dtype=torch.float16) * 0.2
        f_rnn = torch.randn(1, H, dtype=torch.float16) * 0.2
        params = {"dspark_anchor_ids": torch.tensor([[7]], dtype=torch.long), "num_draft_tokens": 5}

        # Compact INT8 mode vs FP16 baseline
        outs = {}
        for mode in ("fp16", "int8"):
            m = mtp.Inkling2MTPModel(cfg)
            m._device = torch.device("cpu")
            m._compact_enabled = (mode == "int8")
            m.hidden_out_w = ho_w
            m.hidden_out_b = ho_b
            m.markov_w1 = w1
            m._markov_w1_mode = "cpu"
            m.rnn_proj_b = rnn_b
            if mode == "int8":
                m.rnn_proj_w_i8, m.rnn_proj_s = mtp.quantize_i8_rowwise(rnn_w)
            else:
                m.rnn_proj_w = rnn_w
            m._f_rnn = f_rnn
            with mock.patch.dict(os.environ, {"EXL3_DSPARK_FOLDED_QUANT": mode}):
                m.attach_to(target)
                if mode == "int8":
                    self.assertIsNotNone(m._folded_w_i8)
                    self.assertIsNone(m._folded_w)
                else:
                    self.assertIsNotNone(m._folded_w)
                    self.assertIsNone(m._folded_w_i8)
                outs[mode] = m.sample_from_state(state, params)
                summary = m.vram_summary()
                self.assertEqual(summary["folded_quant"], mode)
                m.unload()
                self.assertIsNone(m._folded_w)
                self.assertIsNone(m._folded_w_i8)
                self.assertIsNone(m.markov_w1)

        # Verify chunked FP16 matches exact lm_head(ho_w.T).T
        expected_fw = torch.nn.functional.linear(ho_w.T, lm_w).T
        m_chk = mtp.Inkling2MTPModel(cfg)
        m_chk._device = torch.device("cpu")
        m_chk._compact_enabled = False
        m_chk.hidden_out_w = ho_w
        m_chk.hidden_out_b = ho_b
        m_chk.attach_to(target)
        self.assertTrue(torch.allclose(m_chk._folded_w, expected_fw, atol=1e-3, rtol=1e-3))
        self.assertEqual(tuple(outs["int8"].shape), (1, 6))
        self.assertEqual(int(outs["int8"][0, 0].item()), 7)

    def test_adaptive_draft_len_edges(self):
        mtp = _import_mtp_module()
        fn = mtp._compute_adaptive_draft_len
        self.assertEqual(fn([]), 0)
        self.assertEqual(fn([[]]), 0)
        # Below skip_thr -> 0 (skip to fast M=1)
        self.assertEqual(fn([[0.08, 0.9, 0.9]], skip_thr=0.12, reach_thr=0.04), 0)
        # All high confidence -> keeps full gamma=7
        self.assertEqual(fn([[0.9, 0.85, 0.8, 0.8, 0.75, 0.75, 0.7]], skip_thr=0.12, reach_thr=0.04), 7)
        # Step 0 clears skip_thr (0.20 >= 0.12), step 1 cum=0.06 >= 0.04, step 2 cum=0.018 < 0.04 -> cut=2
        self.assertEqual(fn([[0.20, 0.30, 0.30, 0.90]], skip_thr=0.12, reach_thr=0.04), 2)
        # Batch B=2 takes max cut across rows
        t = torch.tensor([[0.05, 0.9, 0.9], [0.5, 0.5, 0.1]], dtype=torch.float32)
        self.assertEqual(fn(t, skip_thr=0.12, reach_thr=0.04), 2)

    def test_dspark_tree_topology_and_sconv_parents(self):
        mtp = _import_mtp_module()
        tree = mtp.build_dspark_tree_topology(
            anchor_id=100,
            primary_toks=[10, 20, 30, 40, 50],
            branch_specs=[
                (0, 11, [21, 31]),  # nodes 6, 7, 8 (forks off anchor node 0)
                (2, 32, [42]),      # nodes 9, 10 (forks off primary node 2)
                (0, 10, [99]),      # duplicate sibling of primary[0]=10 -> ignored
            ],
            primary_p1=[0.6, 0.7, 0.5, 0.8, 0.9],
            primary_p2=[0.3, 0.1, 0.35, 0.05, 0.02],
            max_nodes=12,
        )
        self.assertEqual(tree.num_nodes, 11)
        self.assertEqual(tree.token_ids, [100, 10, 20, 30, 40, 50, 11, 21, 31, 32, 42])
        self.assertEqual(tree.tree_parent_idx, [-1, 0, 1, 2, 3, 4, 0, 6, 7, 2, 9])
        self.assertEqual(tree.tree_depths, [0, 1, 2, 3, 4, 5, 1, 2, 3, 3, 4])

        # Exact k=4 causal sconv parent lags [lag1, lag2, lag3]
        self.assertEqual(tree.tree_sconv_parents[0], [-1, -2, -3])
        self.assertEqual(tree.tree_sconv_parents[1], [0, -1, -2])
        self.assertEqual(tree.tree_sconv_parents[2], [1, 0, -1])
        self.assertEqual(tree.tree_sconv_parents[3], [2, 1, 0])
        self.assertEqual(tree.tree_sconv_parents[6], [0, -1, -2])
        self.assertEqual(tree.tree_sconv_parents[7], [6, 0, -1])
        self.assertEqual(tree.tree_sconv_parents[8], [7, 6, 0])
        self.assertEqual(tree.tree_sconv_parents[9], [2, 1, 0])
        self.assertEqual(tree.tree_sconv_parents[10], [9, 2, 1])

        # Exact ancestor attention mask: branches are mutually invisible
        self.assertEqual(tree.tree_attn_mask[8], [1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0])
        self.assertEqual(tree.tree_attn_mask[10], [1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1])

        # Branches: primary first, then secondary leaves
        self.assertEqual(tree.branches, [[0, 1, 2, 3, 4, 5], [0, 6, 7, 8], [0, 1, 2, 9, 10]])
        self.assertEqual(
            tree.branch_token_ids,
            [[100, 10, 20, 30, 40, 50], [100, 11, 21, 31], [100, 10, 20, 32, 42]],
        )

        # Tensor export contract (#58)
        td = tree.to_tensors("cpu")
        self.assertEqual(td["token_ids"].dtype, torch.long)
        self.assertEqual(tuple(td["tree_parent_idx"].shape), (11,))
        self.assertEqual(td["tree_parent_idx"].dtype, torch.int32)
        self.assertEqual(tuple(td["tree_attn_mask"].shape), (11, 11))
        self.assertEqual(td["tree_attn_mask"].dtype, torch.uint8)
        self.assertEqual(tuple(td["tree_sconv_parents"].shape), (11, 3))
        self.assertEqual(td["tree_sconv_parents"].dtype, torch.int32)

    def test_verify_tree_greedy_lossless_equivalence(self):
        mtp = _import_mtp_module()
        tree = mtp.build_dspark_tree_topology(
            anchor_id=100,
            primary_toks=[10, 20, 30],
            branch_specs=[(0, 11, [21, 31]), (1, 22, [33])],
            max_nodes=12,
        )
        # Nodes: 0:100, 1:10, 2:20, 3:30, 4:11, 5:21, 6:31, 7:22, 8:33

        def run_oracle_check(oracle_map: dict[tuple[int, ...], int], default_tok: int = 999):
            # Compute target greedy next-token for each node given its exact ancestor prefix
            preds = []
            for i in range(tree.num_nodes):
                path = []
                u = i
                while u >= 0:
                    path.append(tree.token_ids[u])
                    u = tree.tree_parent_idx[u]
                path.reverse()
                preds.append(oracle_map.get(tuple(path), default_tok))

            emitted, acc_nodes = mtp.verify_tree_greedy(tree, preds)
            # Compare against sequential target-only greedy decoding
            seq = [100]
            expected = []
            for _ in range(len(emitted)):
                nxt = oracle_map.get(tuple(seq), default_tok)
                expected.append(nxt)
                seq.append(nxt)
            self.assertEqual(emitted, expected)
            self.assertEqual(len(emitted), len(acc_nodes))
            return emitted, acc_nodes

        # Case 1: Root mismatch -> 0 drafts accepted, 1 bonus token
        em, an = run_oracle_check({(100,): 777})
        self.assertEqual(em, [777])
        self.assertEqual(an, [0])

        # Case 2: Secondary branch at root (11 -> 21 -> 31 -> bonus 888)
        em, an = run_oracle_check({
            (100,): 11,
            (100, 11): 21,
            (100, 11, 21): 31,
            (100, 11, 21, 31): 888,
        })
        self.assertEqual(em, [11, 21, 31, 888])
        self.assertEqual(an, [0, 4, 5, 6])

        # Case 3: Primary step 0 (10), then secondary branch at step 1 (22 -> 33 -> bonus 555)
        em, an = run_oracle_check({
            (100,): 10,
            (100, 10): 22,
            (100, 10, 22): 33,
            (100, 10, 22, 33): 555,
        })
        self.assertEqual(em, [10, 22, 33, 555])
        self.assertEqual(an, [0, 1, 7, 8])

    def test_sample_from_state_adaptive_and_tree_cpu(self):
        from types import SimpleNamespace
        from unittest import mock

        mtp = _import_mtp_module()
        torch.manual_seed(17)
        H, R, V = 64, 64, 128
        cfg = SimpleNamespace(
            directory="/nonexistent",
            mtp_config={
                "hidden_size": H,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "intermediate_size": 128,
                "local_layer_ids": [0],
                "sliding_window_size": 64,
                "block_size": 6,
                "markov_rank": R,
                "target_layer_ids": [0, 1],
            },
        )
        lm_w = torch.randn(V, H, dtype=torch.float16) * 0.1

        class FakeLM:
            device = torch.device("cpu")
            softcap = 30.0
            def prepare_for_device(self, x, params):
                return x
            def forward(self, x, params):
                return torch.nn.functional.linear(x, lm_w)

        class FakeTarget:
            def __init__(self, lm):
                self.modules = [lm]
                self.logit_layer_idx = 0

        m = mtp.Inkling2MTPModel(cfg)
        m._device = torch.device("cpu")
        m._compact_enabled = True
        m.hidden_out_w = torch.randn(H, R, dtype=torch.float16) * 0.1
        m.hidden_out_b = torch.randn(H, dtype=torch.float16) * 0.1
        m.markov_w1 = torch.randn(V, R, dtype=torch.float16) * 0.1
        m._markov_w1_mode = "cpu"
        rnn_w = torch.randn(3 * R, 2 * R + 2 * H, dtype=torch.float16) * 0.05
        m.rnn_proj_w_i8, m.rnn_proj_s = mtp.quantize_i8_rowwise(rnn_w)
        m.rnn_proj_b = torch.randn(3 * R, dtype=torch.float16) * 0.05
        m._f_rnn = torch.randn(1, H, dtype=torch.float16) * 0.2
        target = FakeTarget(FakeLM())
        m.attach_to(target)

        state = torch.randn(1, 6, H, dtype=torch.float16) * 0.2
        params_conf = {
            "dspark_anchor_ids": torch.tensor([[5]], dtype=torch.long),
            "num_draft_tokens": 5,
            "export_draft_conf": True,
        }
        out_conf = m.sample_from_state(state, params_conf)
        self.assertEqual(tuple(out_conf.shape), (1, 6))
        self.assertIn("draft_conf", params_conf)
        self.assertEqual(tuple(params_conf["draft_conf"].shape), (1, 6))
        self.assertNotIn("draft_confidence_len", params_conf)

        params_adapt = {
            "dspark_anchor_ids": torch.tensor([[5]], dtype=torch.long),
            "num_draft_tokens": 5,
            "dspark_conf_skip": 0.0,
            "dspark_conf_reach": 0.0,
        }
        with mock.patch.dict(os.environ, {"EXL3_DSPARK_ADAPTIVE_DEPTH": "1"}):
            out_adapt = m.sample_from_state(state, params_adapt)
        self.assertTrue(torch.equal(out_conf, out_adapt))
        self.assertEqual(params_adapt["draft_confidence_len"], 5)

        tree = m.sample_tree_from_state(
            state,
            {"dspark_anchor_ids": torch.tensor([[5]], dtype=torch.long), "num_draft_tokens": 5, "disable_adaptive_depth": True},
            max_nodes=12,
            max_branches=3,
            branch_reach_thr=0.0,
            max_branch_depth=3,
        )
        self.assertGreaterEqual(tree.num_nodes, 7)
        self.assertLessEqual(tree.num_nodes, 12)
        self.assertEqual(tree.token_ids[0], 5)
        self.assertEqual(
            tree.branch_token_ids[0],
            out_conf[0, : len(tree.branch_token_ids[0])].tolist(),
        )
        m.unload()

    def test_best_first_tree_budget_m8(self):
        mtp = _import_mtp_module()
        sel = mtp._select_best_first_tree_budget

        # High confidence: all 7 primary tokens beat any secondary branch -> pure linear M=8
        prim_hi = [0.95 ** (s + 1) for s in range(7)]
        pl, tk = sel(prim_hi, [0, 1], [0.02, 0.02], [[0.015], [0.015]], max_nodes=8, min_branch_reach=0.06)
        self.assertEqual(pl, 7)
        self.assertEqual(tk, [0, 0])

        # Uncertain step 0: top-2 branch (0.35, 0.28, 0.21) beats primary tail (0.132, 0.092, 0.065)
        prim_unc = [0.55, 0.385, 0.270, 0.189, 0.132, 0.092, 0.065]
        pl, tk = sel(prim_unc, [0, 1], [0.35, 0.0825], [[0.28, 0.21], [0.05]], max_nodes=8, min_branch_reach=0.06)
        self.assertEqual(pl, 4)
        self.assertEqual(tk, [3, 0])
        self.assertEqual(1 + pl + sum(tk), 8)


if __name__ == "__main__":
    unittest.main()
