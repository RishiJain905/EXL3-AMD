"""Qwen4 MoE (`Qwen4MoeForConditionalGeneration`, e.g. Qwen/Qwen4-35B-A3B), text model.

Phase 1 of docs/QWEN4-PORT-SCOPE.md: a PyTorch reference path in the engine, checked against
transformers. Layout per layer: [GDN x3, QSA] repeating, every sublayer wrapped in a Qwen4
gated-residual hyper-connection over hc_count fp32 streams, a PLE n-gram embedding added
before the layers in `ple_layer_ids` (1-based), MoE MLPs, and a final stream mixer feeding an
untied lm_head (no final RMSNorm). Uncached and cached (paged KV + recurrent state) forwards
are supported; speculative-decoding rollback, the vision tower and the MTP head are not wired
up yet.

The n-gram rows (PLE) come from the source `resolve_ngram_source` picks: an engram GGUF file
(runtime) or a directory holding the BF16 `shard_{i}` tensors (parity runs, conversion
checks); by default the model directory's own shards. A converted EXL3 model has no shards,
so it names its engram in a `qwen4_ngram_source.txt` sidecar next to config.json.
"""

from __future__ import annotations

import os
import weakref
import torch
from typing_extensions import override

from ..model.config import Config, no_default
from ..model.model import Model
from ..modules import (
    Embedding,
    TransformerBlock,
    GatedDeltaNet,
    GatedRMSNorm,
    BlockSparseMLP,
    GatedMLP,
    Linear,
)
from ..modules.attn import prepare_for_attn
from ..modules.hyperconnections import ExpandStreams
from ..modules.arch_specific.qwen4 import Qwen4GatedResidual, Qwen4PLE, Qwen4QSA, Qwen4NgramHash, Qwen4MTPInput
from ..cache.recurrent_util import prepare_for_recurrence
from ..modules.gated_delta_net import GDNState

NGRAM_SIDECAR = "qwen4_ngram_source.txt"


def resolve_ngram_source(directory: str, override: str | None = None) -> str | None:
    """n-gram row source, first match wins: the `ngram_source` config kwarg, the
    EXL3_QWEN4_NGRAM_SOURCE / EXL3_QWEN4_ENGRAM environment variables, the model directory's
    sidecar file. A file is an engram GGUF, a directory holds BF16 shards; None means the
    model directory's own shards."""
    src = override or os.environ.get("EXL3_QWEN4_NGRAM_SOURCE") or os.environ.get("EXL3_QWEN4_ENGRAM")
    sidecar = os.path.join(directory, NGRAM_SIDECAR)
    if not src and os.path.isfile(sidecar):
        with open(sidecar, encoding = "utf8") as f:
            src = f.read().strip() or None
    if src and not os.path.exists(src):
        raise FileNotFoundError(f"Qwen4 n-gram source not found: {src}")
    return src


class Qwen4MoeConfig(Config):
    arch_string = "Qwen4MoeForConditionalGeneration"

    def __init__(self, directory: str, **kwargs):
        super().__init__(directory, {"text": Qwen4MoeModel}, **kwargs)

        def t(key):
            return f"text_config->{key}"

        # Attention (QSA)
        self.hidden_size = self.read_cfg(int, t("hidden_size"), no_default)
        self.head_dim = self.read_cfg(int, t("head_dim"), no_default)
        self.num_q_heads = self.read_cfg(int, t("num_attention_heads"), no_default)
        self.num_kv_heads = self.read_cfg(int, t("num_key_value_heads"), no_default)
        self.assert_cfg(bool, t("attention_bias"), False, True)
        rope = self.read_cfg(dict, t("rope_parameters"), no_default)
        assert rope.get("rope_type", "default") == "default", "Qwen4: only default RoPE is supported"
        self.rope_theta = float(rope["rope_theta"])
        self.partial_rotary_factor = float(rope.get("partial_rotary_factor",
                                                    self.read_cfg(float, t("partial_rotary_factor"), 1.0)))
        self.indexer_n_heads = self.read_cfg(int, t("indexer_n_heads"), no_default)
        self.indexer_head_dim = self.read_cfg(int, t("indexer_head_dim"), no_default)
        self.assert_cfg(int, t("indexer_kv_heads"), 1, True)
        self.indexer_budget = self.read_cfg(int, t("indexer_budget"), no_default)
        self.indexer_compress_ratio = self.read_cfg(int, t("indexer_compress_ratio"), no_default)

        # Gated DeltaNet
        self.linear_conv_kernel_dim = self.read_cfg(int, t("linear_conv_kernel_dim"), no_default)
        self.linear_num_key_heads = self.read_cfg(int, t("linear_num_key_heads"), no_default)
        self.linear_num_value_heads = self.read_cfg(int, t("linear_num_value_heads"), no_default)
        self.linear_key_head_dim = self.read_cfg(int, t("linear_key_head_dim"), no_default)
        self.linear_value_head_dim = self.read_cfg(int, t("linear_value_head_dim"), no_default)
        self.gdn_gate = self.read_cfg(str, t("output_gate_type"), "silu") or "silu"

        # MoE
        self.assert_cfg(str, t("hidden_act"), "silu", True)
        self.moe_intermediate_size = self.read_cfg(int, t("moe_intermediate_size"), no_default)
        self.num_experts = self.read_cfg(int, t("num_experts"), no_default)
        self.num_experts_per_tok = self.read_cfg(int, t("num_experts_per_tok"), no_default)
        self.shared_expert_intermediate_size = self.read_cfg(int, t("shared_expert_intermediate_size"), no_default)

        # Hyper-connections
        self.hc_count = self.read_cfg(int, t("hc_count"), no_default)
        self.hc_lowrank = self.read_cfg(int, t("hc_lowrank"), no_default)

        # PLE / n-gram embedding
        self.ple_layer_ids = self.read_cfg(list, t("ple_layer_ids"), [])
        self.ple_embed_dim = self.read_cfg(int, t("ple_embed_dim"), no_default)
        self.ple_conv_kernel_size = self.read_cfg(int, t("ple_conv_kernel_size"), no_default)
        self.ngram_size = self.read_cfg(int, t("ngram_size"), no_default)
        self.heads_per_ngram = self.read_cfg(int, t("heads_per_ngram"), no_default)
        self.ngram_vocab_size_base = self.read_cfg(int, t("ngram_vocab_size_base"), no_default)
        self.ngram_seed = self.read_cfg(int, t("seed"), 1234)  # transformers' config default
        self.engram_path = resolve_ngram_source(directory, kwargs.get("ngram_source"))

        # Layers
        self.rms_norm_eps = self.read_cfg(float, t("rms_norm_eps"), no_default)
        self.num_hidden_layers = self.read_cfg(int, t("num_hidden_layers"), no_default)
        self.tie_word_embeddings = self.read_cfg(bool, ["tie_word_embeddings", t("tie_word_embeddings")], False)
        assert not self.tie_word_embeddings, "Qwen4: tied embeddings are not supported"
        layer_types = self.read_cfg(list, t("layer_types"), no_default)
        assert len(layer_types) == self.num_hidden_layers
        self.layer_types = ["linear_attention" if lt == "linear_attention" else "indexed_attention"
                            for lt in layer_types]

        # MTP (Phase 5): one QSA layer with HC and MoE, drafted from the pre-mixer residual
        self.mtp_num_hidden_layers = self.read_cfg(int, t("mtp_num_hidden_layers"), 0)
        if self.mtp_num_hidden_layers > 0:
            self.model_classes["mtp"] = Qwen4MTPModel

    @override
    def default_max_position_embeddings(self):
        return 262144


def _qwen4_block(config, key: str, idx: int, gr, layer_type: str | None = None):
    """One decoder layer (GDN or QSA attention, MoE, attention/MLP gated-residual sites), as in
    the trunk; also used for the MTP layer (key prefix `mtp.layers.N`, layer_type given)."""
    D = config.hidden_size
    if (layer_type or config.layer_types[idx]) == "linear_attention":
        attn = GatedDeltaNet(
            config = config,
            key = f"{key}.linear_attn",
            layer_idx = idx,
            hidden_size = D,
            k_head_dim = config.linear_key_head_dim,
            v_head_dim = config.linear_value_head_dim,
            num_k_heads = config.linear_num_key_heads,
            num_v_heads = config.linear_num_value_heads,
            rms_norm_eps = config.rms_norm_eps,
            conv_kernel_size = config.linear_conv_kernel_dim,
            key_a_log = "A_log",
            key_dt_bias = "dt_bias",
            key_conv1d = "conv1d",
            key_qkv = "in_proj_qkv",
            key_z = "in_proj_z",
            key_b = "in_proj_b",
            key_a = "in_proj_a",
            key_o = "out_proj",
            norm = GatedRMSNorm(
                config, f"{key}.linear_attn.norm", config.rms_norm_eps,
                out_dtype = torch.half, activation = config.gdn_gate,
            ),
            qmap = "block.attn",
            out_dtype = torch.float,
            select_hq_bits = 2,
        )
    else:
        attn = Qwen4QSA(
            config = config,
            key = f"{key}.self_attn",
            layer_idx = idx,
            hidden_size = D,
            head_dim = config.head_dim,
            num_q_heads = config.num_q_heads,
            num_kv_heads = config.num_kv_heads,
            rope_theta = config.rope_theta,
            partial_rotary_factor = config.partial_rotary_factor,
            index_n_heads = config.indexer_n_heads,
            index_head_dim = config.indexer_head_dim,
            index_budget = config.indexer_budget,
            compress_ratio = config.indexer_compress_ratio,
            rms_norm_eps = config.rms_norm_eps,
            qmap = "block.attn",
            out_dtype = torch.float,
        )

    mlp = BlockSparseMLP(
        config = config,
        key = f"{key}.mlp",
        hidden_size = D,
        intermediate_size = config.moe_intermediate_size,
        num_experts = config.num_experts,
        num_experts_per_tok = config.num_experts_per_tok,
        key_up = "experts.{expert_idx}.up_proj",
        key_gate = "experts.{expert_idx}.gate_proj",
        key_down = "experts.{expert_idx}.down_proj",
        key_gate_up_split = "experts.gate_up_proj",
        key_down_split = "experts.down_proj",
        key_routing_gate = "gate",
        key_shared_gate = "shared_expert_gate",
        transpose_fused_weights = False,
        # The fused add_sigmoid_gate_proj kernel is wrong on gfx1101 in builds without
        # the block-reduction fix; the native capability probe sets this for builds with it
        fused_shared_gate = os.environ.get("EXL3_FUSED_SIGMOID_GATE") == "1",
        qmap = "block.mlp",
        interm_dtype = torch.half,
        out_dtype = torch.float,
        shared_experts = GatedMLP(
            config = config,
            key = f"{key}.mlp.shared_expert",
            hidden_size = D,
            intermediate_size = config.shared_expert_intermediate_size,
            key_up = "up_proj",
            key_gate = "gate_proj",
            key_down = "down_proj",
            qmap = "block.mlp",
            interm_dtype = torch.half,
            out_dtype = torch.float,
            select_hq_bits = 2,
        ),
    )
    # Fused routed decode with softmax top-k routing (EXL3_MOE_ROUTING_SOFTMAX=1 on binaries
    # exporting quantlab_exl3_moe_routing_softmax_abi; EXL3_QWEN4_MOE_ROUTED=0 opts out)
    mlp.softmax_routed_decode = os.environ.get("EXL3_QWEN4_MOE_ROUTED", "1") != "0"
    # EXL3_QWEN4_DETERMINISTIC=1: multi-row MoE forwards run one row at a time. Every
    # multi-row expert path accumulates with atomics and varies run to run (from 2 rows
    # up); the single-row path is bitwise reproducible. Slower prefill: a validation and
    # reproducibility mode (docs/QWEN4-PORT-SCOPE.md, Phase 3 item 7).
    if os.environ.get("EXL3_QWEN4_DETERMINISTIC") == "1":
        _rowwise_forward(mlp)

    return Qwen4Block(
        config = config,
        key = key,
        layer_idx = idx,
        attn = attn,
        attn_hc = gr(f"{key}.attn_hyper_connection", "attn"),
        mlp = mlp,
        mlp_hc = gr(f"{key}.mlp_hyper_connection", "mlp"),
    )


class Qwen4MoeModel(Model):
    config_class = Qwen4MoeConfig

    def __init__(self, config: Qwen4MoeConfig, **kwargs):
        super().__init__(config, **kwargs)
        p = "model.language_model"
        H, D = config.hc_count, config.hidden_size

        self.modules += [
            Embedding(config = config, key = f"{p}.embed_tokens", vocab_size = config.vocab_size, hidden_size = D),
            ExpandStreams(config = config, key = "qwen4.hc_expand", hc_mult = H),
        ]
        self.first_block_idx = len(self.modules)

        def gr(key: str, site: str, combine: bool = True):
            return Qwen4GatedResidual(
                config = config, key = key, hc_count = H, hidden_size = D, hc_lowrank = config.hc_lowrank,
                rms_norm_eps = config.rms_norm_eps, use_combine = combine, qmap = f"block.{site}_hc",
            )

        self.ngram_hash = Qwen4NgramHash(
            vocab_size = config.vocab_size,
            ngram_size = config.ngram_size,
            heads_per_ngram = config.heads_per_ngram,
            base = config.ngram_vocab_size_base,
            ple_layer_index = 0,
            seed = config.ngram_seed,
            eos = config.eos_token_id,
        )
        assert len(config.ple_layer_ids) <= 1, "Qwen4: more than one PLE layer is not supported yet"

        for idx in range(config.num_hidden_layers):
            key = f"{p}.layers.{idx}"
            if idx + 1 in config.ple_layer_ids:
                self.modules += [
                    Qwen4PLE(
                        config = config,
                        key = f"{key}.ple",
                        hc_count = H,
                        hidden_size = D,
                        ple_embed_dim = config.ple_embed_dim,
                        conv_kernel_size = config.ple_conv_kernel_size,
                        ngram_hash = self.ngram_hash,
                        rms_norm_eps = config.rms_norm_eps,
                        target_layer_idx = idx,
                        engram_path = config.engram_path,
                        qmap = None,  # PLE projections stay unquantized (scope, Phase 2)
                    )
                ]

            self.modules += [_qwen4_block(config, key, idx, gr)]

        self.last_kv_module_idx = len(self.modules) - 1

        self.modules += [
            gr(f"{p}.hyper_connection_mixer", "head", combine = False),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                in_features = D,
                out_features = config.vocab_size,
                qmap = "block",
                caps = {"logits_output": True},
            ),
        ]
        self.logit_layer_idx = len(self.modules) - 1
        self.calibration_all_experts = True

        self.caps.update({
            "recurrent_states": True,
            "default_recurrent_checkpoint_interval": 2048,
            "linear_attn": True,
        })
        self.recurrent_state_cls = GDNState

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        params["input_ids"] = input_ids  # PLE hashes token ids
        input_ids = prepare_for_attn(input_ids, params)
        prepare_for_recurrence(input_ids, params, self)
        return input_ids

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        p = ""
        if system_prompt:
            p += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        p += f"<|im_start|>user\n{prompt}<|im_end|>\n"
        p += "<|im_start|>assistant\n"
        return p


def _rowwise_forward(module):
    """Make `module.forward` process (b, s, D) inputs one row at a time (deterministic MoE)."""
    inner = module.forward

    def forward(x, params, *args, **kwargs):
        rows = x.shape[0] * x.shape[1]
        if rows <= 1:
            return inner(x, params, *args, **kwargs)
        flat = x.reshape(rows, 1, 1, x.shape[-1])
        outs = [inner(flat[i], params, *args, **kwargs) for i in range(rows)]
        return torch.cat(outs, dim = 1).view(*x.shape[:-1], -1)

    module.forward = forward


class Qwen4Block(TransformerBlock):
    """TransformerBlock with Qwen4 gated-residual sites. Adds the HC projections to the
    quantization targets (the base class lists only attn and mlp)."""

    @override
    def optimizer_targets(self):
        a = self.attn.optimizer_targets() if self.attn else []
        m = self.mlp.optimizer_targets() if self.mlp else []
        return [self.attn_hc.optimizer_targets(), a, self.mlp_hc.optimizer_targets(), m]

    # The PLE in front of a layer is a separate top-level module whose key ("layers.N.ple")
    # sits under this block's prefix: exclude it here, or the block would claim the PLE's
    # tensors a second time (and, reading from the source, the ~41 GB n-gram shards)
    def _owned(self, stc):
        skip = f"{self.key}.ple."
        return [k for k in stc.list_tensors(self.key) if not k.startswith(skip)]

    @override
    def get_compile_sizes(self, stc):
        return [stc.get_tensor_size(k) for k in self._owned(stc)]

    @override
    def get_compile_tensors(self, stc):
        return {k: stc.get_tensor(k, allow_bf16 = True) for k in self._owned(stc)}


class Qwen4MTPModel(Model):
    """Qwen4 MTP draft (`MtpModel` / `MtpLayerHC`): input fusion of the target's pre-mixer
    residual at position t with the embedding of token t + 1 (Qwen4MTPInput), one QSA decoder
    layer with gated-residual sites and MoE (its own KV / indexer cache), and the MTP mixer.

    forward() returns the layer's own pre-mixer residual (b, s, H*D) FP16, the state the generator
    feeds back as `target_hidden` for the next chained draft; head_input() applies the MTP mixer
    to such a state for the target's lm_head (sample_from_state, speculative sampling)."""

    def __init__(self, config: Qwen4MoeConfig, **kwargs):
        super().__init__(config, **kwargs)
        H, D = config.hc_count, config.hidden_size
        assert config.mtp_num_hidden_layers == 1, "Qwen4 MTP: one layer supported"

        def gr(key: str, site: str, combine: bool = True):
            return Qwen4GatedResidual(
                config = config, key = key, hc_count = H, hidden_size = D, hc_lowrank = config.hc_lowrank,
                rms_norm_eps = config.rms_norm_eps, use_combine = combine, qmap = f"block.{site}_hc",
            )

        self.input_layer = Qwen4MTPInput(config, "mtp", H, D, config.rms_norm_eps)
        self.modules = [self.input_layer]
        self.first_block_idx = len(self.modules)
        self.modules.append(_qwen4_block(config, "mtp.layers.0", 0, gr, layer_type = "indexed_attention"))
        self.last_kv_module_idx = len(self.modules) - 1
        self.mixer = gr("mtp.hyper_connection_mixer", "head", combine = False)
        self.mixer.passthrough = True
        self.modules.append(self.mixer)

        self.caps.update({
            "supports_tp": False,
            "attach_target": True,
            "mtp_draft": True,
            "default_draft_size": 1,
            "autosplit_load_fwd": False,
        })
        self.target_embed = None
        self.target_lm_head = None
        self.attached_model = None

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError("MTP draft model does not have its own chat template")

    def attach_to(self, target):
        """Borrow the target's embedding and lm_head, and ask it to export its final mixer's input
        (the pre-mixer residual) when verifying."""
        self.attached_model = weakref.ref(target)
        emb = next(m for m in target.modules if isinstance(m, Embedding))
        self.target_embed = weakref.ref(emb)
        self.input_layer.target_embed = self.target_embed
        self.target_lm_head = weakref.ref(target.modules[target.logit_layer_idx])
        target_mixer = target.modules[target.logit_layer_idx - 1]
        assert isinstance(target_mixer, Qwen4GatedResidual), "expected the final mixer before lm_head"
        self.draft_verifier_params.update({"export_state_norm_keys": {target_mixer.key}})

    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long

    def default_load_params(self, max_chunk_size):
        return {}

    def head_input(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        """(b, s, H*D) pre-mixer residual -> (b, s, D) FP16 mixer output for the lm_head."""
        H, D = self.config.hc_count, self.config.hidden_size
        x = state.to(self.mixer.device).float().view(*state.shape[:-1], H, D)
        _, mixed = self.mixer._read(x, params)
        return mixed.half()

    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        lm = self.target_lm_head()
        logits = lm.forward(lm.prepare_for_device(self.head_input(state, params), params), params)
        if params.get("export_draft_conf"):
            logits = logits[..., :self.attached_model().config.vocab_size]
            conf, ids = torch.max(logits, dim = -1)
            params["draft_conf"] = conf
            return ids
        return torch.argmax(logits, dim = -1)
