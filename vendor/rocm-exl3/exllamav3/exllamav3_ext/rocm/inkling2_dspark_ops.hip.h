#pragma once
//
// Fused ROCm/HIP compaction and acceleration kernels for Inkling-2-Mini DSpark
// block drafter (Inkling2MTPModel), targeting RDNA3 wave32 (gfx1101, ROCm 7.2.4).
//
// Declarations only; implementations live in the ROCm-only translation unit
// rocm/inkling2_dspark_ops.hip. Included from bindings.cpp under
// `#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)` so CUDA builds stay
// untouched.
//

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <tuple>
#include <vector>

// Asymmetric groupwise 4-bit weight quantization (group_size in {32, 64}).
// Weight: (N, K) fp16/bf16/fp32 with K % group_size == 0.
// Returns (qweight: (N, K/8) int32 interleaved for RDNA3 fdot2,
//          scale_zero: (N, K/group_size, 2) float16 storing (scale, zero)).
std::tuple<at::Tensor, at::Tensor> inkling2_dspark_q4_quantize(
    const at::Tensor& weight,
    int group_size = 32,
    bool clip = true
);

// Dequantize packed Q4A weights back to (N, K) float16 (used for prefill M > 16).
at::Tensor inkling2_dspark_q4_dequant(
    const at::Tensor& qweight,
    const at::Tensor& scale_zero,
    int group_size = 32
);

// Fused Q4A weight-only linear (+ optional residual add) -> float16.
// x: (*leading, K) fp16; qweight: (N, K/8) int32; scale_zero: (N, K/G, 2) fp16.
// Uses LDS-staged RDNA3 fdot2 GEMV/small-M kernel for M <= 16 and falls back
// to dequant + rocBLAS linear for M > 16.
at::Tensor inkling2_dspark_q4_linear(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scale_zero,
    int group_size = 32,
    const c10::optional<at::Tensor>& residual = c10::nullopt
);

// Fused Q4A QKV projection writing directly to 3 contiguous (q, k, v) tensors
// with zero intermediate slice/copy kernels for M <= 16.
std::tuple<at::Tensor, at::Tensor, at::Tensor> inkling2_dspark_q4_qkv_split(
    const at::Tensor& x,
    const at::Tensor& qkv_q,
    const at::Tensor& qkv_sz,
    int q_dim,
    int kv_dim,
    int group_size = 64
);

// Fused Q4A KV projection writing directly to 2 contiguous (k, v) tensors
// with zero intermediate slice/copy kernels for M <= 16.
std::tuple<at::Tensor, at::Tensor> inkling2_dspark_q4_kv_split(
    const at::Tensor& x,
    const at::Tensor& kv_q,
    const at::Tensor& kv_sz,
    int kv_dim,
    int group_size = 64
);

// Fused Q4A SwiGLU projection: silu(x @ gate.T) * (x @ up.T) -> float16.
// Eliminates intermediate gate/up buffers and silu_mul launch for M <= 16.
at::Tensor inkling2_dspark_q4_gate_up_silu(
    const at::Tensor& x,
    const at::Tensor& gate_q,
    const at::Tensor& gate_sz,
    const at::Tensor& up_q,
    const at::Tensor& up_sz,
    int group_size = 32
);

// Fused tap weighted-sum + RMSNorm -> float16 without stacking taps into FP32.
// taps: 1..8 tensors of identical shape (*leading, H); alpha: (num_taps,);
// weight: (H,). Eliminates ~90 MiB transient prefill allocations in update_kv_from_target.
at::Tensor inkling2_dspark_mix_rmsnorm(
    const std::vector<at::Tensor>& taps,
    const at::Tensor& alpha,
    const at::Tensor& weight,
    float eps = 1e-6f
);

// Native HIP wave32 ring KV update for local DSpark layers (0 & 2).
// Replaces Triton dispatch overhead; handles arbitrary seqlen safely.
void inkling2_dspark_ring_kv_update(
    const at::Tensor& k_new,
    const at::Tensor& v_new,
    const at::Tensor& k_ring,
    const at::Tensor& v_ring,
    const at::Tensor& cache_seqlens
);

// Native single-launch HIP wave32 non-causal FlashAttention for local DSpark
// layers (0 & 2) over [ring_hist (<= sliding_window - 1) ++ block_len].
// Eliminates Triton split/combine dispatch + 3 FP32 scratch allocations per layer.
at::Tensor inkling2_dspark_swa_block_attn(
    const at::Tensor& q,
    const at::Tensor& k_ring,
    const at::Tensor& v_ring,
    const at::Tensor& k_blk,
    const at::Tensor& v_blk,
    const at::Tensor& cache_seqlens,
    int sliding_window,
    float sm_scale
);

// Fused Markov RNN step with rowwise INT8 rnn_proj (single step).
std::tuple<at::Tensor, at::Tensor> inkling2_dspark_markov_rnn_step_i8(
    const at::Tensor& prev_emb_or_w1,
    const c10::optional<at::Tensor>& prev_tok,
    const at::Tensor& rnn_state,
    const at::Tensor& step_hidden,
    const at::Tensor& f_rnn,
    const at::Tensor& w_i8,
    const at::Tensor& w_scale,
    const at::Tensor& bias
);

// Fused DSpark Markov bias + deterministic argmax with per-row INT8 folded_w (single step).
at::Tensor inkling2_markov_bias_argmax_i8(
    const at::Tensor& base_logits_step,
    const at::Tensor& latent,
    const at::Tensor& folded_w_i8,
    const at::Tensor& folded_w_scale,
    const at::Tensor& folded_b
);

// Track A.3: Fused C++/HIP multi-step Markov sampler with exact top-2 + calibrated
// softmax confidence (zero per-step Python crossings or scratch allocations).
// Returns (out_ids: (B, block_len) int64,
//          top2_ids: (B, gamma) int64,
//          conf_p1: (B, gamma) float32,
//          conf_p2: (B, gamma) float32,
//          margins: (B, gamma) float32,
//          saved_rnn_states: (B, gamma, R) fp16).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
inkling2_dspark_markov_sample_i8(
    const at::Tensor& anchor_ids,
    const at::Tensor& sample_hidden,
    const at::Tensor& base_logits,
    const at::Tensor& f_rnn,
    const at::Tensor& markov_w1,
    const at::Tensor& rnn_w_i8,
    const at::Tensor& rnn_w_scale,
    const at::Tensor& rnn_bias,
    const at::Tensor& folded_w_i8,
    const at::Tensor& folded_w_scale,
    const at::Tensor& folded_b,
    int block_len,
    float softcap = 30.0f
);

// Track A.3: Batched multi-branch Markov tree rollout (B_br <= 4 branches rolled out
// simultaneously sharing ONE folded_w_i8 read per extension step).
// Returns (branch_toks: (B_br, max_ext) int64, branch_p1: (B_br, max_ext) float32).
std::tuple<at::Tensor, at::Tensor>
inkling2_dspark_markov_branch_rollout_i8(
    const at::Tensor& branch_init_toks,
    const at::Tensor& branch_init_states,
    const std::vector<int64_t>& branch_start_steps,
    const std::vector<int64_t>& branch_ext_lens,
    const at::Tensor& sample_hidden,
    const at::Tensor& base_logits,
    const at::Tensor& f_rnn,
    const at::Tensor& markov_w1,
    const at::Tensor& rnn_w_i8,
    const at::Tensor& rnn_w_scale,
    const at::Tensor& rnn_bias,
    const at::Tensor& folded_w_i8,
    const at::Tensor& folded_w_scale,
    const at::Tensor& folded_b,
    float softcap = 30.0f
);
