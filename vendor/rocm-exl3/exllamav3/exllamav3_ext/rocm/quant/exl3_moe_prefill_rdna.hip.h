#pragma once
//
// Non-cooperative Grouped-MoE Prefill WMMA and Deduplicated Small-M Decode MoE
// for AMD RDNA3/3.5 (gfx1101 wave32, 64 KB LDS, no cooperative launch).
//
// Host-safe declarations only; implementations live in:
//   - rocm/quant/exl3_moe_prefill_rdna.hip
//   - rocm/quant/exl3_moe_decode_rdna.hip
// Included from bindings.cpp and rocm/inkling2_decode_runner.hip under
// `#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)`.
//

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cstddef>
#include <cstdint>
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime_api.h>
#endif

// ABI capability probes:
//   - quantlab_exl3_grouped_moe_abi()           -> 1 (v2 grouped prefill + deduplicated small-M decode)
//   - quantlab_exl3_grouped_moe_v3_abi()        -> 1 (v3 s128/f64 grouped prefill, M<=4096)
//   - quantlab_exl3_grouped_moe_decode_v4_abi() -> 1 (v4 zero-alloc graph-capturable routed + split-K decode)
extern "C" __attribute__((visibility("default")))
int quantlab_exl3_grouped_moe_abi();

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_grouped_moe_v3_abi();

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_grouped_moe_decode_v4_abi();

#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)

// Routing activation types (matching routing.cu)
constexpr int EXL3_MOE_ROUTING_ACT_SIGMOID = 0;  // Inkling-2-Mini / DS3 / dots
constexpr int EXL3_MOE_ROUTING_ACT_SQRTSP  = 1;  // DeepSeek-V4
constexpr int EXL3_MOE_ROUTING_ACT_SOFTMAX = 2;  // Qwen4: softmax over the top-k logits (renormalised)

// Per-layer static device descriptor for zero-allocation / HIP-graph-capturable decode MoE.
struct Exl3MoeLayerDesc
{
    int hidden_dim;
    int intermediate_dim;
    int num_experts;           // Total router experts E (<= 512, e.g. 128)
    int num_local_experts;     // Local GPU shard experts (e.g. 128)
    int routing_first;         // Local shard offset (0 for unsharded)
    int top_k;                 // Active experts per token (<= 16, e.g. 8)
    int act_function;          // 0=SILU, 1=GELU, 2=RELU2_NOGATE, 3=SILU_SOFTCAP
    float act_limit;           // e.g. 4.0f (gate softcap)
    float act_up_limit;        // e.g. 25.0f (up softcap)

    // Router parameters (static device pointers; router_gate_t is row-major [E, H] fp16)
    const void* router_gate_t;        // [E, H] fp16
    const void* router_e_score_bias;  // [E] fp16 or nullptr
    float routed_scaling_factor;      // e.g. 8.0f
    int routing_act;                  // EXL3_MOE_ROUTING_ACT_SIGMOID (0) or SQRTSP (1)

    // EXL3 expert weight parameters (device arrays of num_local_experts pointers)
    int K_gate, cb_gate;
    int K_up,   cb_up;
    int K_down, cb_down;
    const uint16_t* const* gate_trellis;
    const void* const*     gate_suh;  // half*
    const void* const*     gate_svh;  // half*
    const uint16_t* const* up_trellis;
    const void* const*     up_suh;    // half*
    const void* const*     up_svh;    // half*
    const uint16_t* const* down_trellis;
    const void* const*     down_suh;  // half*
    const void* const*     down_svh;  // half*
};

// Required reusable workspace size (bytes) for up to (max_bsz, top_k, num_experts, H, I).
// Caller allocates ONE workspace buffer once and reuses it across all visits (HIP-graph-safe).
size_t exl3_moe_decode_workspace_bytes(
    int max_bsz,
    int top_k,
    int num_experts,
    int hidden_dim,
    int intermediate_dim
);

// Raw-pointer, zero-allocation, 100% HIP-graph-capturable decode MoE (bsz * top_k <= 128, M=1..12):
//   - Runs fused Router GEMV + Sigmoid/SqrtSP + Bias + Top-K + Dedup -> HadIn -> Gate/Up/GUAD -> Down + HadOut + Reduce.
//   - Directly overwrites output_state_f32 ([bsz, hidden_dim] fp32; no prior zero-init needed).
//   - out_selected_experts ([bsz, top_k] int64) and out_routing_weights_f16 ([bsz, top_k] fp16) are optional.
void exl3_moe_decode_routed_raw(
    const Exl3MoeLayerDesc& desc,
    const void* hidden_state_f16,
    float* output_state_f32,
    int bsz,
    uint8_t* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    int64_t* out_selected_experts = nullptr,
    void* out_routing_weights_f16 = nullptr
);

// Raw-pointer, zero-allocation, 100% HIP-graph-capturable decode MoE with pre-computed routing.
// Directly overwrites output_state_f32 ([bsz, hidden_dim] fp32; no prior zero-init needed).
void exl3_moe_decode_smallm_raw(
    const Exl3MoeLayerDesc& desc,
    const void* hidden_state_f16,
    float* output_state_f32,
    const int64_t* selected_experts,
    const void* routing_weights_f16,
    int bsz,
    uint8_t* workspace,
    size_t workspace_bytes,
    hipStream_t stream
);

#endif

// Non-cooperative Grouped-MoE Prefill WMMA (zero host sync, arbitrary token counts).
// Computes routed MoE contribution and accumulates into zero-initialized FP32 `output_state`.
void exl3_moe_grouped_prefill
(
    const at::Tensor& hidden_state,       // (bsz, hidden_dim) fp16
    const at::Tensor& output_state,       // (bsz, hidden_dim) fp32, zero-initialized
    const at::Tensor& selected_experts,   // (bsz, top_k) int64
    const at::Tensor& routing_weights,    // (bsz, top_k) fp16

    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,

    const int act_function,               // 0=SILU, 1=GELU, 2=RELU2_NOGATE, 3=SILU_SOFTCAP
    const int K_gate,
    const int K_up,
    const int K_down,

    const at::Tensor& gate_ptrs_trellis,  // (num_local_experts,) int64
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const float act_up_limit = 0.0f
);

// Non-cooperative Deduplicated Small-M Grouped MoE (bsz * top_k <= 128, e.g. M=1..12 decode/verify/tree).
// Directly overwrites `output_state` ([bsz, hidden_dim] fp32; no prior zero-init needed).
void exl3_moe_grouped_decode_smallm
(
    const at::Tensor& hidden_state,       // (bsz, hidden_dim) fp16
    const at::Tensor& output_state,       // (bsz, hidden_dim) fp32 (overwritten)
    const at::Tensor& selected_experts,   // (bsz, top_k) int64
    const at::Tensor& routing_weights,    // (bsz, top_k) fp16

    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,

    const int act_function,               // 0=SILU, 1=GELU, 2=RELU2_NOGATE, 3=SILU_SOFTCAP
    const int K_gate,
    const int K_up,
    const int K_down,

    const at::Tensor& gate_ptrs_trellis,  // (num_local_experts,) int64
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const float act_up_limit = 0.0f
);

// Fused Router GEMV + Sigmoid/SqrtSP + Bias + Top-K + Dedup + Small-M Decode MoE (M=1..12, S<=128).
// Directly overwrites `output_state` ([bsz, hidden_dim] fp32; no prior zero-init needed).
// Zero per-call allocation & HIP-graph-capturable when workspace is provided (or after first eager warmup).
void exl3_moe_grouped_decode_routed
(
    const at::Tensor& hidden_state,                  // (bsz, hidden_dim) fp16
    const at::Tensor& output_state,                  // (bsz, hidden_dim) fp32 (overwritten)
    const at::Tensor& router_gate_t,                 // (num_experts, hidden_dim) fp16
    const c10::optional<at::Tensor>& router_bias,    // (num_experts,) fp16 or nullopt
    const float routed_scaling_factor,
    const int routing_act,                           // 0=SIGMOID, 1=SQRTSP
    const int top_k,

    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,

    const int act_function,                          // 0=SILU, 1=GELU, 2=RELU2_NOGATE, 3=SILU_SOFTCAP
    const int K_gate,
    const int K_up,
    const int K_down,

    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const float act_up_limit = 0.0f,
    const c10::optional<at::Tensor>& workspace = c10::nullopt,
    const c10::optional<at::Tensor>& out_selected_experts = c10::nullopt,
    const c10::optional<at::Tensor>& out_routing_weights = c10::nullopt
);
