#pragma once
//
// Fused ROCm/HIP kernels for Inkling-2-Mini (Inkling2Loop + DSpark MTP).
//
// Declarations only; implementations live in the ROCm-only translation unit
// rocm/inkling2_ops.hip. Included from bindings.cpp under
// `#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)` so CUDA builds stay
// untouched.
//

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <tuple>
#include <vector>

// Block attention residual over [*blocks, partial] -> (*leading, Q, H).
// - When norm_w is nullopt: outputs FP32 matching _block_attn_res.
// - When norm_w is provided ((H,) or (Q, H)): fuses trailing RMSNorm and
//   outputs FP16 directly.
at::Tensor inkling2_block_attn_res(
    const std::vector<at::Tensor>& blocks,
    const at::Tensor& partial,
    const at::Tensor& query,
    float eps = 1e-6f,
    const c10::optional<at::Tensor>& norm_w = c10::nullopt
);

// Rank-R cross-pass message gate:
//   nh = rms(h, eps), nm = rms(m, eps)
//   g = down_w @ concat(nh, nm)
//   out = (1 - tanh(forget_w @ g)) * h + tanh(gain_w @ g) * m
// Reads BF16/FP16 forget_w/gain_w directly (no duplicate FP32 weight copies).
// When norm_w is provided ((H,)), fuses trailing RMSNorm -> FP16 output.
at::Tensor inkling2_message_gate_mix(
    const at::Tensor& h,
    const at::Tensor& m,
    const at::Tensor& down_w,
    const at::Tensor& forget_w,
    const at::Tensor& gain_w,
    float eps = 1e-6f,
    const c10::optional<at::Tensor>& norm_w = c10::nullopt
);

// Static depthwise causal short convolution (k <= 8) in FP32 with residual and
// optional in-place conv_buf + speculative rollback history update + optional
// fused trailing residual addition (e.g., block_residual + attn_sconv or residual + mlp_sconv).
at::Tensor inkling2_static_sconv(
    const at::Tensor& x,
    const at::Tensor& weight_c_k,
    const c10::optional<at::Tensor>& conv_buf = c10::nullopt,
    const c10::optional<at::Tensor>& slots = c10::nullopt,
    bool save_history = false,
    float inv_scale = 1.0f,
    bool out_fp16 = false,
    const c10::optional<at::Tensor>& residual_add = c10::nullopt
);

// Fused local-attention K/V static sconv + K L2-clip + V unweighted RMSNorm -> (K_f16, V_f16).
// Eliminates intermediate FP32 K/V round-trips and reduces 4 ops to 1 launch (T <= 32)
// or 2 launches (T > 32 with conv state update).
std::tuple<at::Tensor, at::Tensor> inkling2_local_kv_sconv_norm(
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_weight_c_k,
    const at::Tensor& v_weight_c_k,
    const c10::optional<at::Tensor>& conv_k = c10::nullopt,
    const c10::optional<at::Tensor>& conv_v = c10::nullopt,
    const c10::optional<at::Tensor>& slots = c10::nullopt,
    bool save_history = false,
    float inv_scale = 1.0f,
    int num_kv_heads = 8,
    int head_dim = 128,
    float qk_l2_clip = 1.0f,
    float rms_eps = 1e-6f
);

// Fused paired Q + R L2-clip (+ optional scales + shared optional log-scale tau -> FP16).
// Eliminates half-idle wave32 dispatch on D_r = 16 and saves 48 launches/forward.
std::tuple<at::Tensor, at::Tensor> inkling2_qr_l2_clip(
    const at::Tensor& q,
    const at::Tensor& r,
    float q_threshold,
    float r_threshold,
    const c10::optional<at::Tensor>& q_scale = c10::nullopt,
    const c10::optional<at::Tensor>& r_scale = c10::nullopt,
    const c10::optional<at::Tensor>& tau = c10::nullopt
);

// Batched Q/K/V rank-R cross-pass message gate (+ optional trailing RMSNorm -> FP16).
// For N <= 16 (decode/verify): runs 3 grid.z=3 batched kernels instead of 9 separate launches.
// For N > 16 (prefill): executes the fast GEMM + fused epilogue path inside C++ with 1-branch scratch.
std::tuple<at::Tensor, at::Tensor, at::Tensor> inkling2_message_gate_mix_qkv(
    const at::Tensor& h_q,
    const at::Tensor& h_k,
    const at::Tensor& h_v,
    const at::Tensor& m_q,
    const at::Tensor& m_k,
    const at::Tensor& m_v,
    const at::Tensor& q_down_w,
    const at::Tensor& q_forget_w,
    const at::Tensor& q_gain_w,
    const at::Tensor& k_down_w,
    const at::Tensor& k_forget_w,
    const at::Tensor& k_gain_w,
    const at::Tensor& v_down_w,
    const at::Tensor& v_forget_w,
    const at::Tensor& v_gain_w,
    float eps = 1e-6f,
    const c10::optional<at::Tensor>& norm_w = c10::nullopt
);

// Dynamic per-token per-KV-head causal short convolution (k <= 8) in FP32 with
// residual and optional in-place conv_buf + speculative rollback history update.
// Matches lag ordering: lag 0 = current token, lag (k-1) = oldest token.
at::Tensor inkling2_dynamic_sconv(
    const at::Tensor& x,
    const at::Tensor& dyn_w,
    const at::Tensor& static_w_hdk,
    const c10::optional<at::Tensor>& conv_buf = c10::nullopt,
    const c10::optional<at::Tensor>& slots = c10::nullopt,
    bool save_history = false,
    float inv_scale = 1.0f,
    bool out_fp16 = false
);

// Fast decode/verify row-major small linear: F.linear(x.to(weight.dtype), weight).float().
// Used for dynamic sconv weight_proj (2304 -> 32) at small B*T <= 16.
at::Tensor inkling2_small_linear_f32(
    const at::Tensor& x,
    const at::Tensor& weight
);

// Fused L2 norm clip + optional scale + optional log-scale tau -> FP16 output.
// x: (B, T, H, D) fp16/fp32/bf16.
at::Tensor inkling2_l2_clip(
    const at::Tensor& x,
    float threshold,
    const c10::optional<at::Tensor>& scale = c10::nullopt,
    const c10::optional<at::Tensor>& tau = c10::nullopt
);

// Fused DSpark Markov bias + argmax:
//   argmax_v (base_logits_step[b, v] + folded_b[v] + dot(latent[b], folded_w[v]))
// Returns (B,) int64 without materializing intermediate (B, V) bias/logit tensors.
at::Tensor inkling2_markov_bias_argmax(
    const at::Tensor& base_logits_step,
    const at::Tensor& latent,
    const at::Tensor& folded_w,
    const at::Tensor& folded_b
);

// Track B.2a: 32 KB LDS (2x occupancy) multi-matrix fused reconstruct + 2-sided Hadamard
// into one contiguous [K, sum(N_i)] FP16 matrix (1..5 EXL3 projections in a single launch).
at::Tensor inkling2_reconstruct_had_multi(
    const std::vector<at::Tensor>& trellises,
    const std::vector<at::Tensor>& suhs,
    const std::vector<at::Tensor>& svhs,
    int K,
    bool mcg,
    bool mul1
);

// Track B.2a: Fast double-buffered 30 KB LDS transposed-B FP16xFP16 -> FP32 RDNA3 WMMA GEMM
// for prefill wo_ud (3072 -> 2304, M >= 64, K%128==0, N%128==0).
void inkling2_hgemm_f32_wmma(
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& c
);

// Track B.2a: In-place x *= sigmoid(gate) supporting strided gate slices from batched QKV+R+Gate output.
void inkling2_mul_sigmoid_strided_(
    at::Tensor& x,
    const at::Tensor& gate
);
