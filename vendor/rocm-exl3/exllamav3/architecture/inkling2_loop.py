"""Inkling-2-Mini (Inkling2LoopForConditionalGeneration) architecture for ExLlamaV3."""

from __future__ import annotations

import os
from typing_extensions import override
import torch

from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import Embedding, Linear
from ..modules.attn import prepare_for_attn
from ..modules.block_sparse_mlp import ROUTING_ACT_SIGMOID, ROUTING_ACT_SQRTSP, _esb_h
from ..modules.arch_specific.inkling2 import (
    Inkling2DecoderLayer,
    Inkling2EmbedNorm,
    Inkling2FinalNorm,
    Inkling2State,
)
from ..modules.attention_fn.inkling2_triton import (
    _get_or_alloc_page_k_summary,
    _resolve_hip_kv_mode,
    _sparse_prefill_enabled,
)
from ..cache import CacheLayer_quant
from ..cache.recurrent_util import prepare_for_recurrence
from ..ext import exllamav3_ext as ext
from ..util.tensor import get_for_device
from .inkling2_mtp import Inkling2MTPModel


def _decode_runner_enabled() -> bool:
    return os.environ.get("EXL3_INKLING2_DECODE_RUNNER", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )


def _decode_graph_enabled() -> bool:
    # Promoted ON by default after hardware verification (10/10 bit-exact M=1,
    # 200-step multi-turn allocator-churn stress test, 1.38x M=1 / 1.09-1.26x M=4..12).
    # Set EXL3_INKLING2_DECODE_GRAPH=0 as diagnostic kill-switch to run non-graphed C++ runner.
    return os.environ.get("EXL3_INKLING2_DECODE_GRAPH", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )


def _norm_device(d) -> torch.device | None:
    if d is None:
        return None
    td = torch.device(d)
    if td.type == "cuda" and td.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return td


def _resolve_exl3_cb(inner) -> int:
    if inner.mul1:
        return 2
    if inner.mcg:
        return 1
    return 0


class Inkling2LoopConfig(Config):
    arch_string = "Inkling2LoopForConditionalGeneration"

    def __init__(self, directory: str, **kwargs):
        model_classes = {"text": Inkling2LoopModel}
        if os.path.isfile(os.path.join(directory, "mtp.safetensors")):
            model_classes["mtp"] = Inkling2MTPModel
        super().__init__(directory, model_classes, **kwargs)

        self.padded_vocab_size = self.read_cfg(int, "text_config->vocab_size", 201024)
        self.vocab_size = self.read_cfg(int, "text_config->unpadded_vocab_size", self.padded_vocab_size)
        self.hidden_size = self.read_cfg(int, "text_config->hidden_size", no_default)
        self.num_hidden_layers = self.read_cfg(int, "text_config->num_hidden_layers", no_default)

        self.num_q_heads = self.read_cfg(int, "text_config->num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "text_config->num_key_value_heads", self.num_q_heads)
        self.head_dim = self.read_cfg(int, "text_config->head_dim", 128)

        self.swa_num_q_heads = self.read_cfg(int, "text_config->swa_num_attention_heads", self.num_q_heads)
        self.swa_num_kv_heads = self.read_cfg(int, "text_config->swa_num_key_value_heads", self.num_kv_heads)
        self.swa_head_dim = self.read_cfg(int, "text_config->swa_head_dim", self.head_dim)
        self.sliding_window_size = self.read_cfg(int, "text_config->sliding_window_size", 1024)

        self.d_rel = self.read_cfg(int, "text_config->d_rel", 16)
        self.rel_extent = self.read_cfg(int, "text_config->rel_extent", 1024)
        self.log_scaling_n_floor = self.read_cfg(int, "text_config->log_scaling_n_floor", 8192)
        self.log_scaling_alpha = self.read_cfg(float, "text_config->log_scaling_alpha", 0.1)
        self.qk_l2_clip_threshold = self.read_cfg(float, "text_config->qk_l2_clip_threshold", 22.627416997969522)
        self.rel_l2_clip_threshold = self.read_cfg(float, "text_config->rel_l2_clip_threshold", 8.0)

        self.rms_norm_eps = self.read_cfg(float, "text_config->rms_norm_eps", 1e-6)
        self.sconv_kernel_size = self.read_cfg(int, "text_config->sconv_kernel_size", 4)
        self.n_layers_per_attn_res_block = self.read_cfg(int, "text_config->n_layers_per_attn_res_block", 6)
        self.final_logit_softcapping = self.read_cfg(float, "text_config->final_logit_softcapping", 30.0)

        self.n_routed_experts = self.read_cfg(int, "text_config->n_routed_experts", 128)
        self.num_experts_per_tok = self.read_cfg(int, "text_config->num_experts_per_tok", 8)
        self.intermediate_size = self.read_cfg(int, "text_config->intermediate_size", 1152)
        self.mlp_gate_softcap = self.read_cfg(float, "text_config->mlp_gate_softcap", 4.0)
        self.mlp_up_softcap = self.read_cfg(float, "text_config->mlp_up_softcap", 25.0)
        self.route_scale = self.read_cfg(float, "text_config->route_scale", 8.0)

        local_ids = self.read_cfg(list, "text_config->local_layer_ids", None)
        if local_ids is None:
            local_ids = [i for i in range(self.num_hidden_layers) if (i + 1) % self.n_layers_per_attn_res_block != 0]
        self.local_layer_ids = frozenset(int(i) for i in local_ids)

        self.loop_start = self.read_cfg(int, "text_config->loop_config->core_start", 6)
        self.loop_end = self.read_cfg(int, "text_config->loop_config->core_end", 18)
        self.loop_num_passes = self.read_cfg(int, "text_config->loop_config->num_passes", 3)
        self.loop_gate_rank = self.read_cfg(int, "text_config->loop_config->gate_rank", 64)

        self.layer_map = (
            list(range(0, self.loop_start))
            + list(range(self.loop_start, self.loop_end)) * self.loop_num_passes
            + list(range(self.loop_end, self.num_hidden_layers))
        )
        self.total_num_visits = len(self.layer_map)

        # Optional DSpark drafter metadata from mtp_config
        self.mtp_config = self.read_cfg(dict, "mtp_config", None)
        self.eos_token_id_list = [self.read_cfg(int, "eos_token_id", 200006)]
        self.vision = None


class Inkling2LoopModel(Model):
    config_class = Inkling2LoopConfig

    def __init__(self, config: Inkling2LoopConfig, **kwargs):
        super().__init__(config, **kwargs)

        self.embed = Embedding(
            config=config,
            key="model.llm.embed",
            vocab_size=config.padded_vocab_size,
            hidden_size=config.hidden_size,
        )
        self.embed_norm = Inkling2EmbedNorm(
            config=config,
            key="model.llm.embed_norm_module",
            hidden_size=config.hidden_size,
            rms_norm_eps=config.rms_norm_eps,
            prefix="model.llm",
        )
        self.modules += [self.embed, self.embed_norm]
        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            self.modules += [
                Inkling2DecoderLayer(
                    config=config,
                    key=f"model.llm.layers.{idx}",
                    layer_idx=idx,
                )
            ]

        self.final_norm_idx = len(self.modules)
        self.final_norm = Inkling2FinalNorm(
            config=config,
            key="model.llm.final_norm_module",
            total_visits=config.total_num_visits,
            prefix="model.llm",
        )
        self.modules += [self.final_norm]

        self.logit_layer_idx = len(self.modules)
        self.head = Linear(
            config=config,
            key="model.llm.unembed",
            in_features=config.hidden_size,
            out_features=config.vocab_size,
            qmap="block",
            qbits_key="head_bits",
            pad_to=128,
            trim_padded_out=True,
            softcap=config.final_logit_softcapping,
            caps={"logits_output": True},
        )
        self.modules += [self.head]

        # Stop prefill after final_norm so DSpark tap index 48 is exported during prefill
        self.last_kv_module_idx = self.final_norm_idx - 1  # adjusted in prepare_layer_map

        self.caps.update({
            "supports_tp": False,
            "recurrent_states": True,
            "default_recurrent_checkpoint_interval": 2048,
        })
        self.recurrent_state_cls = Inkling2State
        self.calibration_all_experts = True

        # Track A.1: lazy C++ 48-visit decode runner & cache binding state
        self._decode_runner = None
        self._decode_runner_disabled = False
        self._decode_runner_device: torch.device | None = None
        self._decode_runner_cache_sig = None

    @override
    def unload(self):
        self._decode_runner = None
        self._decode_runner_disabled = False
        self._decode_runner_device = None
        self._decode_runner_cache_sig = None
        super().unload()

    def _get_or_build_decode_runner(self):
        if self._decode_runner is not None:
            return self._decode_runner
        if self._decode_runner_disabled or not hasattr(ext, "Inkling2DecodeRunner"):
            return None

        cfg = self.config
        dev = _norm_device(self.embed_norm.device)
        if (
            dev is None
            or dev.type != "cuda"
            or cfg.hidden_size % 128 != 0
            or cfg.hidden_size > 4096
            or cfg.head_dim != 128
            or cfg.swa_head_dim != 128
            or cfg.d_rel != 16
            or cfg.sconv_kernel_size != 4
            or cfg.swa_num_q_heads != cfg.num_q_heads
            or cfg.swa_num_kv_heads != cfg.num_kv_heads
            or cfg.num_q_heads % cfg.num_kv_heads != 0
            or (cfg.num_q_heads // cfg.num_kv_heads) > 8
            or cfg.loop_gate_rank % 8 != 0
            or cfg.loop_gate_rank > 128
            or self.embed_norm.embed_norm.weight is None
            or self.embed_norm.merged_msg_queries is None
            or self.final_norm.output_query is None
            or self.final_norm.norm.weight is None
            or _norm_device(self.final_norm.device) != dev
        ):
            self._decode_runner_disabled = True
            return None

        decoder_layers = [
            self.modules[self.first_block_idx + i]
            for i in range(cfg.num_hidden_layers)
        ]
        supported_bits = (2, 3, 4, 5, 6, 8)
        for layer in decoder_layers:
            if not isinstance(layer, Inkling2DecoderLayer) or _norm_device(layer.device) != dev:
                self._decode_runner_disabled = True
                return None
            attn = layer.attn
            for lin in (attn.wq_du, attn.gate_attn, attn.wr_du, attn.wk_dv, attn.wv_dv, attn.wo_ud):
                inn = lin.inner
                if (
                    lin.lora_a_tensors
                    or lin.pre_scale != 1.0
                    or lin.post_scale != 1.0
                    or lin.softcap != 0.0
                    or lin.trim_padded_out
                    or lin.in_features != lin.in_features_unpadded
                    or lin.out_features != lin.out_features_unpadded
                    or inn is None
                    or getattr(inn, "quant_type", None) != "exl3"
                    or inn.bias is not None
                    or inn.K not in supported_bits
                    or inn.in_features % 128 != 0
                    or inn.out_features % 128 != 0
                    or _norm_device(inn.trellis.device) != dev
                ):
                    self._decode_runner_disabled = True
                    return None
            sink_inn = attn.attn_sink_proj.inner
            if (
                sink_inn is None
                or getattr(sink_inn, "quant_type", None) != "fp16"
                or _norm_device(sink_inn.weight.device) != dev
            ):
                self._decode_runner_disabled = True
                return None
            mlp = layer.mlp
            if (
                not getattr(mlp, "support_grouped_moe", False)
                or mlp.cpu_offload
                or mlp.cpu_split_first is not None
                or mlp.shared_experts is not None
                or mlp.routed_pre_norm is not None
                or mlp.routed_post_norm is not None
                or mlp.router_pre_norm is not None
                or mlp.router_type not in ("dots", "sqrtsp")
                or mlp.routing_cfg is None
                or _norm_device(mlp.device) != dev
            ):
                self._decode_runner_disabled = True
                return None

        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        runner = ext.Inkling2DecodeRunner(
            dev_idx,
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.d_rel,
            cfg.rel_extent,
            cfg.sliding_window_size,
            cfg.loop_gate_rank,
            cfg.loop_start,
            cfg.loop_end,
            cfg.loop_num_passes,
            cfg.n_layers_per_attn_res_block,
            float(cfg.rms_norm_eps),
            float(cfg.qk_l2_clip_threshold),
            float(cfg.rel_l2_clip_threshold),
            int(cfg.log_scaling_n_floor),
            float(cfg.log_scaling_alpha),
            float(cfg.head_dim ** -0.5),
            list(cfg.layer_map),
            self.embed_norm.embed_norm.weight.data,
            self.embed_norm.merged_msg_queries,
            self.final_norm.output_query,
            self.final_norm.norm.weight.data,
        )

        for idx, layer in enumerate(decoder_layers):
            attn = layer.attn
            if layer.is_local:
                attn_nw = layer.attn_norm.weight.data
            else:
                if layer.qkv_input_norm_w is None:
                    qw = layer.q_input_norm.weight.data
                    kw = layer.k_input_norm.weight.data
                    vw = layer.v_input_norm.weight.data
                    if kw.dtype != qw.dtype or vw.dtype != qw.dtype:
                        qw, kw, vw = qw.half(), kw.half(), vw.half()
                    layer.qkv_input_norm_w = torch.stack((qw, kw, vw), dim=0).contiguous()
                attn_nw = layer.qkv_input_norm_w

            attn_lins = (attn.wq_du, attn.gate_attn, attn.wr_du, attn.wk_dv, attn.wv_dv, attn.wo_ud)
            trellises = [lin.inner.trellis for lin in attn_lins]
            suhs = [lin.inner.suh for lin in attn_lins]
            svhs = [lin.inner.svh for lin in attn_lins]
            ks = [int(lin.inner.K) for lin in attn_lins]
            cbs = [_resolve_exl3_cb(lin.inner) for lin in attn_lins]

            sink_w_t = attn.attn_sink_proj.inner.weight.T.contiguous().half()
            sink_bias = attn.attn_sink_proj.inner.bias

            if layer.is_local:
                k_sw = attn.k_sconv_w
                v_sw = attn.v_sconv_w
                k_wp = None
                v_wp = None
            else:
                k_sw = attn.k_static_hdk.reshape(-1, attn.conv_kernel_size).contiguous()
                v_sw = attn.v_static_hdk.reshape(-1, attn.conv_kernel_size).contiguous()
                k_wp = attn.k_wproj
                v_wp = attn.v_wproj

            mlp = layer.mlp
            rcfg = mlp.routing_cfg
            if rcfg.gate_tensor_t is None:
                rcfg.gate_tensor_t = rcfg.gate_tensor.T.contiguous()
            router_bias = _esb_h(rcfg)
            routing_act = ROUTING_ACT_SIGMOID if mlp.router_type == "dots" else ROUTING_ACT_SQRTSP
            mg = mlp.multi_gate if mlp.gated else mlp.multi_up
            mu = mlp.multi_up
            md = mlp.multi_down

            runner.register_layer(
                idx,
                bool(layer.is_local),
                bool(layer.is_loop_layer),
                bool(layer.is_block_boundary),
                float(attn.sconv_inv_scale),
                float(layer.sconv_inv_scale),
                layer.attn_query,
                layer.mlp_query,
                attn_nw,
                layer.mlp_norm.weight.data,
                layer.q_gate.down_w if layer.is_loop_layer else None,
                layer.q_gate.forget_w if layer.is_loop_layer else None,
                layer.q_gate.gain_w if layer.is_loop_layer else None,
                layer.k_gate.down_w if layer.is_loop_layer else None,
                layer.k_gate.forget_w if layer.is_loop_layer else None,
                layer.k_gate.gain_w if layer.is_loop_layer else None,
                layer.v_gate.down_w if layer.is_loop_layer else None,
                layer.v_gate.forget_w if layer.is_loop_layer else None,
                layer.v_gate.gain_w if layer.is_loop_layer else None,
                layer.mlp_gate.down_w if layer.is_loop_layer else None,
                layer.mlp_gate.forget_w if layer.is_loop_layer else None,
                layer.mlp_gate.gain_w if layer.is_loop_layer else None,
                trellises,
                suhs,
                svhs,
                ks,
                cbs,
                sink_w_t,
                sink_bias,
                attn.q_scale,
                attn.rel_scale,
                attn.rel_proj_h_t,
                k_sw,
                v_sw,
                k_wp,
                v_wp,
                layer.attn_sconv_w,
                layer.mlp_sconv_w,
                int(mlp.intermediate_size),
                int(mlp.num_experts),
                int(mlp.num_local_experts),
                int(mlp.routing_first or 0),
                int(mlp.num_experts_per_tok),
                int(mlp.activation_fn_idx),
                float(mlp.act_limit or 0.0),
                float(mlp.act_up_limit or 0.0),
                rcfg.gate_tensor_t,
                router_bias,
                float(rcfg.routed_scaling_factor or 1.0),
                int(routing_act),
                int(mg.K), _resolve_exl3_cb(mg),
                int(mu.K), _resolve_exl3_cb(mu),
                int(md.K), _resolve_exl3_cb(md),
                mg.ptrs_trellis, mg.ptrs_suh, mg.ptrs_svh,
                mu.ptrs_trellis, mu.ptrs_suh, mu.ptrs_svh,
                md.ptrs_trellis, md.ptrs_suh, md.ptrs_svh,
            )

        self._decode_runner = runner
        self._decode_runner_device = dev
        self._decode_runner_cache_sig = None
        return runner

    def _bind_decode_runner_cache(self, runner, cache) -> bool:
        cfg = self.config
        dev = self._decode_runner_device
        sparse_on = _sparse_prefill_enabled()

        # Fast path check: verify cache id + sparse mode + first/last layer tensor pointers
        sig_parts = [id(cache), sparse_on]
        counts = [0] * cfg.num_hidden_layers
        visit_info = []
        for v, lidx in enumerate(cfg.layer_map):
            inst = counts[lidx]
            counts[lidx] += 1
            rs = cache.recurrent_layers.get((lidx, inst))
            if rs is None or _norm_device(rs.device) != dev:
                return False
            layer = self.modules[self.first_block_idx + lidx]
            if layer.is_local:
                if rs.k_ring is None or rs.v_ring is None:
                    return False
                sig_parts.append((rs.conv_k.data_ptr(), rs.k_ring.data_ptr()))
                visit_info.append((v, True, rs, None))
            else:
                cl = cache.layers.get((lidx, inst))
                if cl is None or _norm_device(cl.device) != dev:
                    return False
                if isinstance(cl, CacheLayer_quant):
                    if cl.compand_a != 0.0 or cl.qk is None:
                        return False
                    k_ptr = cl.qk.data_ptr()
                else:
                    if getattr(cl, "k", None) is None or getattr(cl, "v", None) is None:
                        return False
                    k_ptr = cl.k.data_ptr()
                kmin_ptr = getattr(cl, "_ink2_k_min_i8", None)
                sig_parts.append((rs.conv_k.data_ptr(), k_ptr, kmin_ptr.data_ptr() if kmin_ptr is not None else 0))
                visit_info.append((v, False, rs, cl))

        sig = tuple(sig_parts)
        if sig == self._decode_runner_cache_sig:
            return True

        for v, is_local, rs, cl in visit_info:
            if is_local:
                runner.bind_visit_cache(
                    v,
                    rs.conv_k, rs.conv_v, rs.conv_attn, rs.conv_mlp,
                    rs.k_ring, rs.v_ring,
                    0, 256, 0.0, 0.0,
                    None, None, None, None, None, None, None,
                    None, None, None,
                )
            else:
                is_qc = isinstance(cl, CacheLayer_quant) and cl.compand_a == 0.0
                if is_qc:
                    qkv = cl.get_qkv()
                    k_cache, k_scales, v_cache, v_scales, qck, qcv = qkv[:6]
                    codebook = qkv[6] if len(qkv) >= 7 else None
                    polynomial = qkv[7] if len(qkv) >= 8 else None
                    k_qjl = qkv[8] if len(qkv) >= 10 else None
                    k_qjl_scales = qkv[9] if len(qkv) >= 10 else None
                    kv_mode, poly_c0, poly_c1 = _resolve_hip_kv_mode(
                        cl, True, qck, qcv, codebook, polynomial, k_qjl, k_qjl_scales
                    )
                    if kv_mode < 0:
                        return False
                    page_size = int(k_cache.shape[1])
                else:
                    k_cache, v_cache = cl.k, cl.v
                    if k_cache.dtype != torch.half or v_cache.dtype != torch.half:
                        return False
                    k_scales = v_scales = codebook = k_qjl = k_qjl_scales = None
                    kv_mode, poly_c0, poly_c1 = 0, 0.0, 0.0
                    page_size = int(k_cache.shape[1])

                if page_size % 16 != 0:
                    return False

                k_min = k_max = k_sc = None
                if sparse_on:
                    k_min, k_max, k_sc = _get_or_alloc_page_k_summary(
                        cl, int(k_cache.shape[0]), cfg.num_kv_heads, cfg.head_dim, dev
                    )

                runner.bind_visit_cache(
                    v,
                    rs.conv_k, rs.conv_v, rs.conv_attn, rs.conv_mlp,
                    None, None,
                    int(kv_mode), int(page_size), float(poly_c0), float(poly_c1),
                    k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales,
                    k_min, k_max, k_sc,
                )

        if sparse_on:
            # Refresh signature with newly allocated page summary pointers
            sig_parts = [id(cache), sparse_on]
            for _, is_local, rs, cl in visit_info:
                if is_local:
                    sig_parts.append((rs.conv_k.data_ptr(), rs.k_ring.data_ptr()))
                else:
                    k_ptr = cl.qk.data_ptr() if isinstance(cl, CacheLayer_quant) else cl.k.data_ptr()
                    kmin = getattr(cl, "_ink2_k_min_i8", None)
                    sig_parts.append((rs.conv_k.data_ptr(), k_ptr, kmin.data_ptr() if kmin is not None else 0))
            sig = tuple(sig_parts)

        self._decode_runner_cache_sig = sig
        return True

    def commit_dspark_tree_path(
        self,
        accepted_nodes: torch.Tensor | list[int],
        params: dict,
        advance_state: bool = True,
    ) -> list[torch.Tensor]:
        """Commit winning branch from last read-only DSparkDraftTree verify into KV & conv caches."""
        runner = self._decode_runner
        assert runner is not None, "commit_dspark_tree_path called without active Inkling2DecodeRunner"
        dev = self._decode_runner_device
        slots_dev = get_for_device(params, "recurrent_slots", dev)
        seqlens_dev = get_for_device(params, "cache_seqlens", dev)
        block_table_dev = get_for_device(params, "block_table", dev)
        if not isinstance(accepted_nodes, torch.Tensor):
            accepted_nodes = torch.tensor(list(accepted_nodes), dtype=torch.int32, device=dev)
        committed_exports = runner.commit_tree_path(slots_dev, seqlens_dev, block_table_dev, accepted_nodes)
        if advance_state:
            rs = params.get("recurrent_states")
            if rs:
                n_acc = int(accepted_nodes.numel())
                for r in rs:
                    r.position += n_acc
                    r.last_history = 0
                    r.post_advance()
        return committed_exports

    @override
    @torch.inference_mode
    def forward(self, input_ids: torch.Tensor, params: dict | None = None):
        if params is not None and params.get("dspark_tree") is not None and not self.loaded_tp:
            x = self.prepare_inputs(input_ids, params)
            # Read-only DSparkDraftTree verify: do NOT advance recurrent_states until commit_dspark_tree_path()
            return self.forward_ls(x, params)
        return super().forward(input_ids, params)

    @override
    def forward_ls(self, x: torch.Tensor, params: dict):
        cache = params.get("cache")
        if (
            _decode_runner_enabled()
            and cache is not None
            and x.ndim == 2
            and x.shape[0] == 1
            and 1 <= x.shape[1] <= 12
            and params.get("recurrent_slots") is not None
            and params.get("cache_seqlens") is not None
            and params.get("block_table") is not None
            and "capture" not in params
            and "ovr" not in params
            and not params.get("autosplit_measure")
            and not params.get("inkling_external_loop_state")
            and not params.get("activate_all_experts")
            and not params.get("loras")
            and not getattr(self.config, "moe_cpu_hosts", None)
        ):
            runner = self._get_or_build_decode_runner()
            if runner is not None and self._bind_decode_runner_cache(runner, cache):
                dev = self._decode_runner_device
                x_emb = self.embed.prepare_for_device(x, params)
                x_emb = self.embed.forward(x_emb, params)
                x_emb = self.embed_norm.prepare_for_device(x_emb, params)

                slots_dev = get_for_device(params, "recurrent_slots", dev)
                seqlens_dev = get_for_device(params, "cache_seqlens", dev)
                block_table_dev = get_for_device(params, "block_table", dev)
                save_history = bool(params.get("recurrent_history"))

                export_mask = 0
                export_layers = params.get("export_state_layers")
                if export_layers:
                    for v_id in export_layers:
                        if 0 <= int(v_id) <= self.config.total_num_visits:
                            export_mask |= 1 << int(v_id)

                tree_spec = params.get("dspark_tree")
                tree_depths = tree_attn_mask = tree_sconv_parents = None
                save_tree_staging = False
                if tree_spec is not None:
                    if hasattr(tree_spec, "to_tensors"):
                        tree_spec = tree_spec.to_tensors(dev)
                    tree_depths = tree_spec["tree_depths"]
                    tree_attn_mask = tree_spec["tree_attn_mask"]
                    tree_sconv_parents = tree_spec["tree_sconv_parents"]
                    save_tree_staging = bool(params.get("dspark_tree_save_staging", True))

                use_graph = _decode_graph_enabled() and not bool(params.get("disable_decode_graph"))
                hidden, exports = runner.forward(
                    x_emb,
                    slots_dev,
                    seqlens_dev,
                    block_table_dev,
                    save_history,
                    export_mask,
                    use_graph,
                    tree_depths,
                    tree_attn_mask,
                    tree_sconv_parents,
                    save_tree_staging,
                )

                if exports:
                    es = params.get("export_states")
                    if es is None:
                        es = params["export_states"] = []
                    es.extend(exports)

                if tree_spec is None and (num := params.get("last_tokens_only")):
                    hidden = hidden[..., -num:, :].contiguous()
                hidden = self.head.prepare_for_device(hidden, params)
                return self.head.forward(hidden, params)

        return super().forward_ls(x, params)

    @override
    def prepare_layer_map(self):
        super().prepare_layer_map()
        # Run final_norm during prefill_ls (skipping only lm_head) so DSpark tap 48 is available
        self.last_kv_module_idx = self.final_norm_idx
        self.last_kv_module_idx_instance = (self.final_norm_idx, 0)

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        input_ids = prepare_for_attn(input_ids, params)
        if params.get("cache") is not None:
            prepare_for_recurrence(input_ids, params, self)
        return input_ids

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|message_system|><|content_text|>{system_prompt}<|end_message|>"
        p += "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
        p += f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        return p
