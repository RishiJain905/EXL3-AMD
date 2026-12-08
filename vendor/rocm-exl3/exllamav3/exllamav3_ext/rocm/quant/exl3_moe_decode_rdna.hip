// =============================================================================
// Deduplicated Small-M Grouped MoE for AMD RDNA3/3.5 (gfx1101) — Track A.1 v4
// =============================================================================
//
// Targets M=1..12 single-token decode, DSpark linear verify, and DSpark tree
// verify (S = M * top_k <= 128). Zero dynamic allocations on the raw-pointer
// path and 100% HIP-graph-capturable (zero host syncs, zero memsets, fixed
// caller-provided workspace).
//
// Two empirically selectable execution backends sharing one workspace layout:
//
//   1. Split-K Batched Backend (EXL3_ROCM_MOE_DECODE_MODE=splitk, default M==1):
//      - Eliminates the M=1 72-block tail-wave penalty on 60 CUs (30 WGPs):
//        launches dim3(I/16, max_u, 2) = 1152 blocks (Gate+Up in ONE launch!)
//        and dim3(H/16, max_u, 1) = 1152 blocks (Down), 4 warps/block, 1 KB LDS,
//        barrier-free fdot2 direct core reusing weights across 1..4 shared rows.
//      - Fuses Down output Hadamard + weight + deterministic FP32 token sum
//        (zero atomicAdd, zero output_state memset — direct overwrite!).
//      - Empirically fastest inside HIP Graph at M=1 (gr_sk 0.132 vs gr_fu 0.139 ms).
//
//   2. Fused-Tile Backend (EXL3_ROCM_MOE_DECODE_MODE=fused, default M>=2):
//      - Fused 16-warp Gate+Up+GUAD (8 KB LDS) + Fused 8-warp Down+HadOut+atomicAdd
//        (4 KB LDS), avoiding intermediate L2 traffic at M=2..12 (beats splitk
//        by 0.34..3.60 ms/48v on RX 7800 XT).
//      - Output zeroing is fused into Router GEMV (or HadIn) — zero memset launch!
//
// Fused Router Pipeline (exl3_moe_decode_routed_raw / exl3_moe_grouped_decode_routed):
//   - moe_router_gemv_kernel : E blocks x 4-way split-K along H (reads gate_t
//                              ONCE across all M tokens; optional fused output zero).
//   - moe_topk_dedup_kernel  : 1 block computes Sigmoid/SqrtSP + Bias + Top-K +
//                              Normalize + Scale + deterministic LDS Dedup
//                              (bit-exact with routing_ds3_nogroup_topk_kernel).
//
// Derived from ExLlamaV3 / the CarouselAether ROCm port (MIT).
// =============================================================================

#include "exl3_moe_prefill_rdna.hip.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "../../util.h"
#include "../../util.cuh"
#include "../../quant/exl3_moe_common.cuh"
#include "../../quant/hadamard_inner.cuh"
#include "../rdna_wmma.hip.h"
#include "exl3_dq_rdna.hip.h"

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_grouped_moe_decode_v4_abi()
{
    return 1;
}

namespace {

constexpr float kHadScale128 = 0.088388347648f;  // 1 / sqrt(128)
constexpr int kMaxSmallMSlots = 128;
constexpr int kMaxRouterExperts = 512;
constexpr int kMaxRouterTopK = 16;

static inline size_t align256(size_t n)
{
    return (n + 255u) & ~size_t(255u);
}

static inline int resolve_codebook(bool mcg, bool mul1)
{
    TORCH_CHECK(!(mcg && mul1), "exl3_moe_decode: cannot set both mcg and mul1");
    if (mul1) return 2;
    if (mcg) return 1;
    return 0;
}

static inline bool is_supported_k_cb(int K, int cb)
{
    if (cb == 0) return (K >= 2 && K <= 4);
    if (cb == 1 || cb == 2) return (K >= 2 && K <= 6) || K == 8;
    return false;
}

static inline bool choose_decode_splitk(int bsz)
{
    if (const char* env = std::getenv("EXL3_ROCM_MOE_DECODE_MODE"))
    {
        if (std::strcmp(env, "splitk") == 0 || std::strcmp(env, "1") == 0) return true;
        if (std::strcmp(env, "fused") == 0 || std::strcmp(env, "0") == 0) return false;
    }
    // Verified on RX 7800 XT (gfx1101): splitk wins M=1 HIP Graph (bit-exact, 0 atomics,
    // 0.132 vs 0.139 ms), while fused wins M=2..12 across both eager & graph (0.34..3.60 ms/48v).
    int max_bsz = 1;
    if (const char* env = std::getenv("EXL3_ROCM_MOE_DECODE_SPLITK_MAX_BSZ"))
    {
        max_bsz = std::atoi(env);
    }
    return bsz <= max_bsz;
}

// Per-device persistent scratch for PyBind wrappers when caller omits `workspace`.
// Pre-allocates >= 2 MiB on first eager call so subsequent HIP graph captures
// never allocate or synchronize.
static uint8_t* get_per_device_workspace(int device, size_t min_bytes, hipStream_t stream)
{
    static std::mutex mtx;
    struct WsSlot { uint8_t* ptr; size_t cap; };
    static WsSlot slots[64] = {};

    TORCH_CHECK(device >= 0 && device < 64, "Invalid HIP device id: ", device);
    std::lock_guard<std::mutex> lock(mtx);
    if (slots[device].cap >= min_bytes)
        return slots[device].ptr;

    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    (void)hipStreamIsCapturing(stream, &cap_status);
    TORCH_CHECK(
        cap_status == hipStreamCaptureStatusNone,
        "exl3_moe_decode: workspace must be pre-warmed or passed explicitly before HIP graph capture"
    );

    if (slots[device].ptr)
    {
        (void)hipStreamSynchronize(stream);
        (void)hipFree(slots[device].ptr);
        slots[device].ptr = nullptr;
        slots[device].cap = 0;
    }

    const size_t alloc_bytes = (min_bytes > (size_t(2) << 20)) ? align256(min_bytes) : (size_t(2) << 20);
    void* p = nullptr;
    cuda_check(hipMalloc(&p, alloc_bytes));
    slots[device].ptr = reinterpret_cast<uint8_t*>(p);
    slots[device].cap = alloc_bytes;
    return slots[device].ptr;
}

struct DecodeWorkspaceView
{
    half*    router_logits;      // [bsz, E] (only when E > 0)
    int32_t* unique_expert;      // [S]
    int32_t* unique_slot_start;  // [S]
    int32_t* unique_count;       // [S]
    int32_t* sorted_token;       // [S]
    int32_t* sorted_expert;      // [S]
    int32_t* orig_to_slot;       // [S]
    int32_t* d_num_unique;       // [1]
    int32_t* d_total_slots;      // [1]
    half*    sorted_weight;      // [S]
    half*    A_had_u;            // [S, H]
    half*    A_had_g;            // [S, H] (aliases A_had_u when !gated)
    float*   down_out;           // [S, H] fp32 (aliases A_had_u+A_had_g — non-overlapping liveness!)
    half*    interm_a;           // [S, I] (also holds interm_g before in-place GUAD)
    half*    interm_u;           // [S, I]
};

static inline size_t compute_workspace_bytes(
    int bsz, int top_k, int num_experts, int hidden_dim, int intermediate_dim)
{
    const int S = bsz * top_k;
    const size_t sz_rlogits  = (num_experts > 0) ? align256((size_t)bsz * (size_t)num_experts * sizeof(half)) : 0u;
    const size_t sz_meta     = align256((size_t)(6 * S + 4) * sizeof(int32_t));
    const size_t sz_sorted_w = align256((size_t)S * sizeof(half));
    const size_t sz_ahad_one = align256((size_t)S * (size_t)hidden_dim * sizeof(half));
    const size_t sz_down_out = align256((size_t)S * (size_t)hidden_dim * sizeof(float));
    const size_t sz_stage_a  = (2u * sz_ahad_one > sz_down_out) ? (2u * sz_ahad_one) : sz_down_out;
    const size_t sz_interm   = align256((size_t)S * (size_t)intermediate_dim * sizeof(half));
    return sz_rlogits + sz_meta + sz_sorted_w + sz_stage_a + 2u * sz_interm;
}

static inline DecodeWorkspaceView carve_workspace(
    uint8_t* base_ptr, int bsz, int top_k, int num_experts, int hidden_dim, int intermediate_dim, bool gated)
{
    const int S = bsz * top_k;
    const size_t sz_rlogits  = (num_experts > 0) ? align256((size_t)bsz * (size_t)num_experts * sizeof(half)) : 0u;
    const size_t sz_meta     = align256((size_t)(6 * S + 4) * sizeof(int32_t));
    const size_t sz_sorted_w = align256((size_t)S * sizeof(half));
    const size_t sz_ahad_one = align256((size_t)S * (size_t)hidden_dim * sizeof(half));
    const size_t sz_down_out = align256((size_t)S * (size_t)hidden_dim * sizeof(float));
    const size_t sz_stage_a  = (2u * sz_ahad_one > sz_down_out) ? (2u * sz_ahad_one) : sz_down_out;
    const size_t sz_interm   = align256((size_t)S * (size_t)intermediate_dim * sizeof(half));

    DecodeWorkspaceView v{};
    size_t cursor = 0;

    v.router_logits = (sz_rlogits > 0) ? reinterpret_cast<half*>(base_ptr + cursor) : nullptr;
    cursor += sz_rlogits;

    int32_t* meta       = reinterpret_cast<int32_t*>(base_ptr + cursor);
    v.unique_expert     = meta + 0 * S;
    v.unique_slot_start = meta + 1 * S;
    v.unique_count      = meta + 2 * S;
    v.sorted_token      = meta + 3 * S;
    v.sorted_expert     = meta + 4 * S;
    v.orig_to_slot      = meta + 5 * S;
    v.d_num_unique      = meta + 6 * S;
    v.d_total_slots     = meta + 6 * S + 1;
    cursor += sz_meta;

    v.sorted_weight = reinterpret_cast<half*>(base_ptr + cursor);
    cursor += sz_sorted_w;

    // Stage-A buffer holds (A_had_u, A_had_g) during Stages 1-2, then aliases down_out in Stage 4.
    v.A_had_u  = reinterpret_cast<half*>(base_ptr + cursor);
    v.A_had_g  = gated ? reinterpret_cast<half*>(base_ptr + cursor + sz_ahad_one) : v.A_had_u;
    v.down_out = reinterpret_cast<float*>(base_ptr + cursor);
    cursor += sz_stage_a;

    v.interm_a = reinterpret_cast<half*>(base_ptr + cursor);
    cursor += sz_interm;
    v.interm_u = reinterpret_cast<half*>(base_ptr + cursor);

    return v;
}

// =============================================================================
// Kernel 0: Fused Split-K Router GEMV (reads gate_t ONCE across all M tokens)
//           with optional zero-cost output_state zero-initialization
// =============================================================================
// Grid: dim3(num_experts), Block: dim3(128) (4 warps = 4-way split-K along H).
// LDS: 192 bytes (sh_red[12 * 4]).

template <bool ZERO_OUT>
__global__ __launch_bounds__(128)
void moe_router_gemv_kernel(
    const half* __restrict__ hidden_state,    // [bsz, H] fp16
    const half* __restrict__ router_gate_t,   // [E, H] fp16 row-major
    half* __restrict__ router_logits,         // [bsz, E] fp16
    float* __restrict__ output_state,         // [bsz, H] fp32 (zeroed only when ZERO_OUT)
    const int bsz,
    const int hidden_dim,
    const int num_experts
)
{
    const int e = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ZERO_OUT)
    {
        const int total_f4 = (bsz * hidden_dim) >> 2;
        const int g_tid = blockIdx.x * 128 + tid;
        const int stride = gridDim.x * 128;
        for (int i = g_tid; i < total_f4; i += stride)
            ((float4*)output_state)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if (e >= num_experts) return;

    __shared__ float sh_red[12 * 4];

    const int k4 = hidden_dim >> 2;
    const half4* w4 = (const half4*)(router_gate_t + (size_t)e * hidden_dim);

    #define RGEMV_ACCUM_ROW(R, SUM) do { \
        const half4 x = ((const half4*)(hidden_state + (size_t)(b0 + (R)) * hidden_dim))[j]; \
        const float2 x01 = __half22float2(x.x); \
        const float2 x23 = __half22float2(x.y); \
        SUM = fmaf(x01.x, w01.x, SUM); \
        SUM = fmaf(x01.y, w01.y, SUM); \
        SUM = fmaf(x23.x, w23.x, SUM); \
        SUM = fmaf(x23.y, w23.y, SUM); \
    } while (0)

    #define RGEMV_REDUCE_ROW(R, SUM) do { \
        float _rg_s = (SUM); \
        _rg_s += __shfl_down(_rg_s, 16, 32); \
        _rg_s += __shfl_down(_rg_s,  8, 32); \
        _rg_s += __shfl_down(_rg_s,  4, 32); \
        _rg_s += __shfl_down(_rg_s,  2, 32); \
        _rg_s += __shfl_down(_rg_s,  1, 32); \
        if (lane == 0) sh_red[(R) * 4 + warp] = _rg_s; \
    } while (0)

    for (int b0 = 0; b0 < bsz; b0 += 12)
    {
        const int bc = ((bsz - b0) < 12) ? (bsz - b0) : 12;

        if (bc == 1)
        {
            float s0 = 0.0f;
            for (int j = tid; j < k4; j += 128)
            {
                const half4 w = w4[j];
                const float2 w01 = __half22float2(w.x);
                const float2 w23 = __half22float2(w.y);
                RGEMV_ACCUM_ROW(0, s0);
            }
            RGEMV_REDUCE_ROW(0, s0);
        }
        else if (bc == 2)
        {
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = tid; j < k4; j += 128)
            {
                const half4 w = w4[j];
                const float2 w01 = __half22float2(w.x);
                const float2 w23 = __half22float2(w.y);
                RGEMV_ACCUM_ROW(0, s0);
                RGEMV_ACCUM_ROW(1, s1);
            }
            RGEMV_REDUCE_ROW(0, s0);
            RGEMV_REDUCE_ROW(1, s1);
        }
        else if (bc <= 4)
        {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int j = tid; j < k4; j += 128)
            {
                const half4 w = w4[j];
                const float2 w01 = __half22float2(w.x);
                const float2 w23 = __half22float2(w.y);
                RGEMV_ACCUM_ROW(0, s0);
                RGEMV_ACCUM_ROW(1, s1);
                RGEMV_ACCUM_ROW(2, s2);
                if (bc > 3) RGEMV_ACCUM_ROW(3, s3);
            }
            RGEMV_REDUCE_ROW(0, s0);
            RGEMV_REDUCE_ROW(1, s1);
            RGEMV_REDUCE_ROW(2, s2);
            if (bc > 3) RGEMV_REDUCE_ROW(3, s3);
        }
        else if (bc <= 8)
        {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int j = tid; j < k4; j += 128)
            {
                const half4 w = w4[j];
                const float2 w01 = __half22float2(w.x);
                const float2 w23 = __half22float2(w.y);
                RGEMV_ACCUM_ROW(0, s0);
                RGEMV_ACCUM_ROW(1, s1);
                RGEMV_ACCUM_ROW(2, s2);
                RGEMV_ACCUM_ROW(3, s3);
                RGEMV_ACCUM_ROW(4, s4);
                if (bc > 5) RGEMV_ACCUM_ROW(5, s5);
                if (bc > 6) RGEMV_ACCUM_ROW(6, s6);
                if (bc > 7) RGEMV_ACCUM_ROW(7, s7);
            }
            RGEMV_REDUCE_ROW(0, s0);
            RGEMV_REDUCE_ROW(1, s1);
            RGEMV_REDUCE_ROW(2, s2);
            RGEMV_REDUCE_ROW(3, s3);
            RGEMV_REDUCE_ROW(4, s4);
            if (bc > 5) RGEMV_REDUCE_ROW(5, s5);
            if (bc > 6) RGEMV_REDUCE_ROW(6, s6);
            if (bc > 7) RGEMV_REDUCE_ROW(7, s7);
        }
        else
        {
            float s[12];
            #pragma unroll
            for (int r = 0; r < 12; ++r) s[r] = 0.0f;
            for (int j = tid; j < k4; j += 128)
            {
                const half4 w = w4[j];
                const float2 w01 = __half22float2(w.x);
                const float2 w23 = __half22float2(w.y);
                for (int r = 0; r < bc; ++r)
                {
                    RGEMV_ACCUM_ROW(r, s[r]);
                }
            }
            for (int r = 0; r < bc; ++r)
            {
                RGEMV_REDUCE_ROW(r, s[r]);
            }
        }

        __syncthreads();
        if (tid < bc)
        {
            const float tot = sh_red[tid * 4 + 0] + sh_red[tid * 4 + 1]
                            + sh_red[tid * 4 + 2] + sh_red[tid * 4 + 3];
            router_logits[(b0 + tid) * num_experts + e] = __float2half_rn(tot);
        }
        if (b0 + 12 < bsz) __syncthreads();
    }

    #undef RGEMV_ACCUM_ROW
    #undef RGEMV_REDUCE_ROW
}

// =============================================================================
// Kernel 1a: Fused Top-K (Sigmoid/SqrtSP + Bias + Norm + Scale) + LDS Dedup
// =============================================================================
// Bit-exact with routing_ds3_nogroup_topk_kernel (routing.cu) and immediately
// runs deterministic LDS deduplication + slot grouping without leaving the block.

__device__ __forceinline__ float moe_routing_act(float xf, int routing_act)
{
    if (routing_act == EXL3_MOE_ROUTING_ACT_SQRTSP)
    {
        const float sp = (xf > 20.0f) ? xf : log1pf(__expf(xf));
        return sqrtf(sp);
    }
    const float ez = __expf(-fabsf(xf));
    const float base = ez / (1.0f + ez);
    return (xf >= 0.0f) ? (1.0f - base) : base;
}

__device__ __forceinline__ void moe_warp_reduce_best_f32(float& key, float& payload, int& idx)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        const float ok = __shfl_down(key, offset, 32);
        const float op = __shfl_down(payload, offset, 32);
        const int oi = __shfl_down(idx, offset, 32);
        if (ok > key)
        {
            key = ok;
            payload = op;
            idx = oi;
        }
    }
    key = __shfl(key, 0, 32);
    payload = __shfl(payload, 0, 32);
    idx = __shfl(idx, 0, 32);
}

__global__ __launch_bounds__(512)
void moe_topk_dedup_kernel(
    const half* __restrict__ router_logits,       // [bsz, E]
    const half* __restrict__ e_score_bias,        // [E] or nullptr
    int32_t* __restrict__ unique_expert,          // [S]
    int32_t* __restrict__ unique_slot_start,      // [S]
    int32_t* __restrict__ unique_count,           // [S]
    int32_t* __restrict__ sorted_token,           // [S]
    int32_t* __restrict__ sorted_expert,          // [S]
    int32_t* __restrict__ orig_to_slot,           // [S]
    half* __restrict__ sorted_weight,             // [S]
    int32_t* __restrict__ d_num_unique,           // [1]
    int32_t* __restrict__ d_total_slots,          // [1]
    int64_t* __restrict__ out_selected_experts,   // optional [bsz, top_k]
    half* __restrict__ out_routing_weights,       // optional [bsz, top_k]
    const float scaling_factor,
    const int routing_act,
    const int bsz,
    const int top_k,
    const int num_experts,
    const int routing_first,
    const int num_local_experts
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_warps_e = (num_experts + 31) >> 5;
    const int S = bsz * top_k;

    __shared__ float   sh_key[256];
    __shared__ float   sh_payload[256];
    __shared__ int32_t sh_idx[256];
    __shared__ int32_t sh_exp[128];
    __shared__ half    sh_w[128];
    __shared__ int32_t sh_slot_start[128];
    __shared__ int32_t sh_warp_u[4];
    __shared__ int32_t sh_warp_c[4];

    if (tid < 128)
    {
        sh_exp[tid] = -1;
        sh_w[tid] = __float2half(0.0f);
    }

    const bool mask = (tid < num_experts);
    const float bias_f = (e_score_bias && mask) ? __half2float(e_score_bias[tid]) : 0.0f;

    for (int row = 0; row < bsz; ++row)
    {
        if (warp < num_warps_e)
        {
            const float logit = mask ? __half2float(router_logits[row * num_experts + tid]) : -1.0e30f;
            const float act = (e_score_bias && mask) ? moe_routing_act(logit, routing_act) : 0.0f;
            float key = mask ? (e_score_bias ? (act + bias_f) : logit) : -1.0e30f;
            const float payload = e_score_bias ? act : logit;
            const int idx = mask ? tid : -1;

            for (int k = 0; k < top_k; ++k)
            {
                float best_key = key;
                float best_payload = payload;
                int best_idx = idx;
                moe_warp_reduce_best_f32(best_key, best_payload, best_idx);
                if (best_key <= -0.9e30f) best_idx = -1;
                if (lane == k)
                {
                    sh_key[warp * top_k + k] = best_key;
                    sh_payload[warp * top_k + k] = best_payload;
                    sh_idx[warp * top_k + k] = best_idx;
                }
                if (idx == best_idx) key = -1.0e30f;
            }
        }
        __syncthreads();

        int num_candidates = num_warps_e * top_k;
        while (num_candidates > 32)
        {
            const int stage_warps = (num_candidates + 31) >> 5;
            float key = -1.0e30f;
            float payload = 0.0f;
            int idx = -1;
            if (warp < stage_warps && tid < num_candidates)
            {
                key = sh_key[tid];
                payload = sh_payload[tid];
                idx = sh_idx[tid];
            }
            __syncthreads();

            if (warp < stage_warps)
            {
                for (int k = 0; k < top_k; ++k)
                {
                    float best_key = key;
                    float best_payload = payload;
                    int best_idx = idx;
                    moe_warp_reduce_best_f32(best_key, best_payload, best_idx);
                    if (lane == k)
                    {
                        sh_key[warp * top_k + k] = best_key;
                        sh_payload[warp * top_k + k] = best_payload;
                        sh_idx[warp * top_k + k] = best_idx;
                    }
                    if (idx == best_idx) key = -1.0e30f;
                }
            }
            __syncthreads();
            num_candidates = stage_warps * top_k;
        }

        if (warp == 0)
        {
            float key = (lane < num_candidates) ? sh_key[lane] : -1.0e30f;
            float payload = (lane < num_candidates) ? sh_payload[lane] : 0.0f;
            int idx = (lane < num_candidates) ? sh_idx[lane] : -1;

            for (int k = 0; k < top_k; ++k)
            {
                float best_key = key;
                float best_payload = payload;
                int best_idx = idx;
                moe_warp_reduce_best_f32(best_key, best_payload, best_idx);
                if (best_key <= -0.9e30f) best_idx = -1;
                if (lane == k)
                {
                    // SOFTMAX keeps the raw logit; k = 0 is the largest, used as the max below
                    sh_payload[k] = (e_score_bias || routing_act == EXL3_MOE_ROUTING_ACT_SOFTMAX)
                        ? best_payload : moe_routing_act(best_payload, routing_act);
                    sh_idx[k] = best_idx;
                }
                if (idx == best_idx) key = -1.0e30f;
            }
            __syncwarp();

            // SOFTMAX: exp(l - l_max) over the top-k, normalised below = routing_std_topk_kernel
            const float o = (lane < top_k)
                ? (routing_act == EXL3_MOE_ROUTING_ACT_SOFTMAX ? expf(sh_payload[lane] - sh_payload[0]) : sh_payload[lane])
                : 0.0f;
            float sum = o;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1)
                sum += __shfl_xor(sum, off, 32);
            sum += 1e-20f;

            if (lane < top_k)
            {
                const int glob_e = sh_idx[lane];
                const half w_h = __float2half_rn(o * scaling_factor / sum);
                const int slot_id = row * top_k + lane;
                if (out_selected_experts) out_selected_experts[slot_id] = (int64_t)glob_e;
                if (out_routing_weights) out_routing_weights[slot_id] = w_h;
                const int raw = glob_e - routing_first;
                sh_exp[slot_id] = (raw >= 0 && raw < num_local_experts) ? raw : -1;
                sh_w[slot_id] = w_h;
            }
        }
        __syncthreads();
    }

    // Deterministic LDS deduplication over S <= 128 slots (all threads hit barriers).
    int e = -1;
    half w = __float2half(0.0f);
    int first_occ = tid;
    int rank_in_exp = 0;
    int is_first = 0;
    int my_cnt = 0;
    int su = 0, sc = 0;

    if (tid < 128)
    {
        e = sh_exp[tid];
        w = sh_w[tid];
        int cnt_e = 0;
        if (e >= 0)
        {
            if (bsz == 1)
            {
                // Top-K guarantees strictly distinct experts for a single token.
                cnt_e = 1;
            }
            else
            {
                for (int j = 0; j < tid; ++j)
                {
                    if (sh_exp[j] == e)
                    {
                        if (rank_in_exp == 0) first_occ = j;
                        rank_in_exp++;
                    }
                }
                if (rank_in_exp == 0)
                {
                    cnt_e = 1;
                    for (int j = tid + 1; j < S; ++j)
                    {
                        if (sh_exp[j] == e) cnt_e++;
                    }
                }
            }
        }

        is_first = (e >= 0 && rank_in_exp == 0) ? 1 : 0;
        my_cnt = is_first ? cnt_e : 0;

        su = is_first;
        sc = my_cnt;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            const int gu = __shfl_up(su, d, 32);
            const int gc = __shfl_up(sc, d, 32);
            if (lane >= d)
            {
                su += gu;
                sc += gc;
            }
        }
        if (lane == 31)
        {
            sh_warp_u[warp] = su;
            sh_warp_c[warp] = sc;
        }
    }
    __syncthreads();

    if (warp == 0)
    {
        int wu = (lane < 4) ? sh_warp_u[lane] : 0;
        int wc = (lane < 4) ? sh_warp_c[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 4; d <<= 1)
        {
            const int gu = __shfl_up(wu, d, 32);
            const int gc = __shfl_up(wc, d, 32);
            if (lane >= d)
            {
                wu += gu;
                wc += gc;
            }
        }
        if (lane < 4)
        {
            sh_warp_u[lane] = wu;
            sh_warp_c[lane] = wc;
        }
    }
    __syncthreads();

    if (tid < 128)
    {
        const int pref_u = ((warp > 0) ? sh_warp_u[warp - 1] : 0) + su - is_first;
        const int pref_c = ((warp > 0) ? sh_warp_c[warp - 1] : 0) + sc - my_cnt;
        sh_slot_start[tid] = pref_c;
        if (is_first)
        {
            unique_expert[pref_u] = e;
            unique_slot_start[pref_u] = pref_c;
            unique_count[pref_u] = my_cnt;
        }
    }
    __syncthreads();

    if (tid < S)
    {
        if (e >= 0)
        {
            const int pos = sh_slot_start[first_occ] + rank_in_exp;
            sorted_token[pos] = tid / top_k;
            sorted_expert[pos] = e;
            sorted_weight[pos] = w;
            orig_to_slot[tid] = pos;
        }
        else
        {
            orig_to_slot[tid] = -1;
        }
    }

    if (tid == 0)
    {
        *d_num_unique = sh_warp_u[3];
        *d_total_slots = sh_warp_c[3];
    }
}

// =============================================================================
// Kernel 1b: Single-block deterministic expert deduplication (pre-computed routing)
// =============================================================================

__global__ __launch_bounds__(128)
void moe_smallm_dedup_kernel(
    const int64_t* __restrict__ selected_experts,
    const half* __restrict__ routing_weights,
    int32_t* __restrict__ unique_expert,
    int32_t* __restrict__ unique_slot_start,
    int32_t* __restrict__ unique_count,
    int32_t* __restrict__ sorted_token,
    int32_t* __restrict__ sorted_expert,
    int32_t* __restrict__ orig_to_slot,
    half* __restrict__ sorted_weight,
    int32_t* __restrict__ d_num_unique,
    int32_t* __restrict__ d_total_slots,
    const int S,
    const int top_k,
    const int routing_first,
    const int num_local_experts
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t sh_exp[128];
    __shared__ int32_t sh_slot_start[128];
    __shared__ int32_t sh_warp_u[4];
    __shared__ int32_t sh_warp_c[4];

    int e = -1;
    half w = __float2half(0.0f);
    if (tid < S)
    {
        const int raw = (int)selected_experts[tid] - routing_first;
        if (raw >= 0 && raw < num_local_experts)
        {
            e = raw;
            w = routing_weights[tid];
        }
    }
    sh_exp[tid] = e;
    __syncthreads();

    int first_occ = tid;
    int rank_in_exp = 0;
    int cnt_e = 0;
    if (e >= 0)
    {
        for (int j = 0; j < tid; ++j)
        {
            if (sh_exp[j] == e)
            {
                if (rank_in_exp == 0) first_occ = j;
                rank_in_exp++;
            }
        }
        if (rank_in_exp == 0)
        {
            cnt_e = 1;
            for (int j = tid + 1; j < S; ++j)
            {
                if (sh_exp[j] == e) cnt_e++;
            }
        }
    }

    const int is_first = (e >= 0 && rank_in_exp == 0) ? 1 : 0;
    const int my_cnt = is_first ? cnt_e : 0;

    int su = is_first;
    int sc = my_cnt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1)
    {
        const int gu = __shfl_up(su, d, 32);
        const int gc = __shfl_up(sc, d, 32);
        if (lane >= d)
        {
            su += gu;
            sc += gc;
        }
    }
    if (lane == 31)
    {
        sh_warp_u[warp] = su;
        sh_warp_c[warp] = sc;
    }
    __syncthreads();

    if (warp == 0)
    {
        int wu = (lane < 4) ? sh_warp_u[lane] : 0;
        int wc = (lane < 4) ? sh_warp_c[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 4; d <<= 1)
        {
            const int gu = __shfl_up(wu, d, 32);
            const int gc = __shfl_up(wc, d, 32);
            if (lane >= d)
            {
                wu += gu;
                wc += gc;
            }
        }
        if (lane < 4)
        {
            sh_warp_u[lane] = wu;
            sh_warp_c[lane] = wc;
        }
    }
    __syncthreads();

    const int pref_u = ((warp > 0) ? sh_warp_u[warp - 1] : 0) + su - is_first;
    const int pref_c = ((warp > 0) ? sh_warp_c[warp - 1] : 0) + sc - my_cnt;

    sh_slot_start[tid] = pref_c;
    if (is_first)
    {
        unique_expert[pref_u] = e;
        unique_slot_start[pref_u] = pref_c;
        unique_count[pref_u] = my_cnt;
    }
    __syncthreads();

    if (tid < S)
    {
        if (e >= 0)
        {
            const int pos = sh_slot_start[first_occ] + rank_in_exp;
            sorted_token[pos] = tid / top_k;
            sorted_expert[pos] = e;
            sorted_weight[pos] = w;
            orig_to_slot[tid] = pos;
        }
        else
        {
            orig_to_slot[tid] = -1;
        }
    }

    if (tid == 0)
    {
        *d_num_unique = sh_warp_u[3];
        *d_total_slots = sh_warp_c[3];
    }
}

// =============================================================================
// Kernel 2: Dual gather + input Hadamard (optional fused output_state zeroing)
// =============================================================================

__global__ __launch_bounds__(256)
void moe_smallm_had_in_dual_kernel(
    const half* __restrict__ hidden_state,
    const half* const* __restrict__ gate_suh_ptrs,
    const half* const* __restrict__ up_suh_ptrs,
    const int32_t* __restrict__ sorted_token,
    const int32_t* __restrict__ sorted_expert,
    const int32_t* __restrict__ d_total_slots,
    half* __restrict__ A_had_g,
    half* __restrict__ A_had_u,
    float* __restrict__ zero_output_state,   // non-null only when fused_down needs zeroing
    const int bsz,
    const int hidden_dim,
    const bool gated
)
{
    const int g_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (zero_output_state)
    {
        const int total_f4 = (bsz * hidden_dim) >> 2;
        const int stride = gridDim.x * blockDim.x;
        for (int i = g_tid; i < total_f4; i += stride)
            ((float4*)zero_output_state)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int g_warp = g_tid >> 5;
    const int total_slots = *d_total_slots;
    const int k_segs = hidden_dim >> 7;
    const int slot = g_warp / k_segs;
    if (slot >= total_slots) return;
    const int seg = g_warp - slot * k_segs;

    const int tok = sorted_token[slot];
    const int exp_id = sorted_expert[slot];
    const half* in_ptr = hidden_state + (size_t)tok * hidden_dim + seg * 128;
    const size_t out_off = (size_t)slot * hidden_dim + seg * 128;

    if (gated)
    {
        had_hf_r_128_inner<true, false>(
            in_ptr, A_had_g + out_off, gate_suh_ptrs[exp_id] + seg * 128, kHadScale128);
    }
    had_hf_r_128_inner<true, false>(
        in_ptr, A_had_u + out_off, up_suh_ptrs[exp_id] + seg * 128, kHadScale128);
}

// =============================================================================
// Shared FP32 Hadamard-128 and MoE Activation Helpers
// =============================================================================

__device__ __forceinline__ void had4x32_fp32_inplace(
    float& v0, float& v1, float& v2, float& v3, int lane)
{
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
    shuffle_had_f4x32(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ float apply_moe_act_fp32(
    float g, float u, int act_function, float act_limit, float act_up_limit)
{
    float out;
    if (act_function == MOE_ACT_SILU_SOFTCAP)
    {
        const float sig = 1.0f / (1.0f + __expf(-g));
        const float gc = (act_limit > 0.0f) ? (act_limit * tanhf(g / act_limit)) : g;
        const float uc = (act_up_limit > 0.0f) ? (act_up_limit * tanhf(u / act_up_limit)) : u;
        out = gc * sig * uc;
    }
    else
    {
        float act_g;
        if (act_function == MOE_ACT_SILU)
        {
            act_g = g / (1.0f + __expf(-g));
        }
        else if (act_function == MOE_ACT_GELU)
        {
            constexpr float c = 0.797884560803f;
            act_g = 0.5f * g * (1.0f + tanh_opt(c * (g + 0.044715f * g * g * g)));
        }
        else  // MOE_ACT_RELU2_NOGATE
        {
            act_g = fmaxf(u, 0.0f);
        }

        if (act_limit != 0.0f)
        {
            u = fminf(fmaxf(u, -act_limit), act_limit);
            act_g = fminf(act_g, act_limit);
        }
        out = act_g * u;
    }
    return fminf(fmaxf(out, -65504.0f), 65504.0f);
}

// =============================================================================
// Split-K Batched Backend (4-way split-K, 1 KB LDS, 0% CU tail at M=1..4)
// =============================================================================
// Handles:
//   - Batched Gate + Up in ONE launch (grid.z = 2, OUT_FP32 = false)
//   - Non-gated / mixed-bit single projection (grid.z = 1, OUT_FP32 = false)
//   - Down projection (grid.z = 1, OUT_FP32 = true)

template <int BITS, int CB, bool OUT_FP32>
__global__
__launch_bounds__(128)
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void moe_smallm_splitk_proj_kernel(
    const half* __restrict__ A0,
    const uint16_t* const* __restrict__ B0_ptrs,
    void* __restrict__ C0,
    const half* __restrict__ A1,
    const uint16_t* const* __restrict__ B1_ptrs,
    void* __restrict__ C1,
    const int32_t* __restrict__ unique_expert,
    const int32_t* __restrict__ unique_slot_start,
    const int32_t* __restrict__ unique_count,
    const int32_t* __restrict__ d_num_unique,
    const int size_k,
    const int size_n
)
{
    constexpr int WARPS = 4;

    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    const int exp_id = unique_expert[u];
    const int slot_start = unique_slot_start[u];
    const int cnt = unique_count[u];
    const int tile_n = blockIdx.x;
    const int n_tiles = size_n >> 4;
    const int num_k_tiles = size_k >> 4;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) * 2;

    const bool is_second = (blockIdx.z != 0);
    const half* A_ptr = is_second ? A1 : A0;
    const uint16_t* B = (is_second ? B1_ptrs : B0_ptrs)[exp_id];
    void* C_ptr = is_second ? C1 : C0;

    const int chunk = (num_k_tiles + WARPS - 1) / WARPS;
    const int kb0 = warp * chunk;
    const int kb1 = (kb0 + chunk < num_k_tiles) ? (kb0 + chunk) : num_k_tiles;

    __shared__ __align__(32) float sh_red[4 * WARPS * 16];  // 1 KB LDS

    #define SK_DOT(R, AA, AB) do { \
        const half2* ar = (const half2*)(A_base + (size_t)(R) * size_k + k_tile * 16); \
        const half2 a01 = ar[r0 >> 1]; \
        const half2 a89 = ar[(r0 >> 1) + 4]; \
        AA = __builtin_amdgcn_fdot2(a01, frag0[0], AA, false); \
        AA = __builtin_amdgcn_fdot2(a89, frag0[1], AA, false); \
        AB = __builtin_amdgcn_fdot2(a01, frag1[0], AB, false); \
        AB = __builtin_amdgcn_fdot2(a89, frag1[1], AB, false); \
    } while (0)

    #define SK_STORE_SH(R, AA, AB) do { \
        float a = AA, b = AB; \
        a += __shfl_xor(a, 1, 32); \
        a += __shfl_xor(a, 2, 32); \
        b += __shfl_xor(b, 1, 32); \
        b += __shfl_xor(b, 2, 32); \
        const float va = __shfl(a, (lane & 7) * 4, 32); \
        const float vb = __shfl(b, (lane & 7) * 4, 32); \
        if (lane < 16) sh_red[((R) * WARPS + warp) * 16 + lane] = (lane & 8) ? vb : va; \
    } while (0)

    for (int base = 0; base < cnt; base += 4)
    {
        const int r_cnt = ((cnt - base) < 4) ? (cnt - base) : 4;
        const half* A_base = A_ptr + (size_t)(slot_start + base) * size_k;

        if (r_cnt == 1)
        {
            float aa0 = 0.0f, ab0 = 0.0f;
            #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
            for (int k_tile = kb0; k_tile < kb1; ++k_tile)
            {
                const uint32_t* packed = (const uint32_t*)
                    (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
                FragB frag0, frag1;
                dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
                SK_DOT(0, aa0, ab0);
            }
            SK_STORE_SH(0, aa0, ab0);
        }
        else if (r_cnt == 2)
        {
            float aa0 = 0.0f, ab0 = 0.0f;
            float aa1 = 0.0f, ab1 = 0.0f;
            #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
            for (int k_tile = kb0; k_tile < kb1; ++k_tile)
            {
                const uint32_t* packed = (const uint32_t*)
                    (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
                FragB frag0, frag1;
                dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
                SK_DOT(0, aa0, ab0);
                SK_DOT(1, aa1, ab1);
            }
            SK_STORE_SH(0, aa0, ab0);
            SK_STORE_SH(1, aa1, ab1);
        }
        else if (r_cnt == 3)
        {
            float aa0 = 0.0f, ab0 = 0.0f;
            float aa1 = 0.0f, ab1 = 0.0f;
            float aa2 = 0.0f, ab2 = 0.0f;
            #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
            for (int k_tile = kb0; k_tile < kb1; ++k_tile)
            {
                const uint32_t* packed = (const uint32_t*)
                    (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
                FragB frag0, frag1;
                dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
                SK_DOT(0, aa0, ab0);
                SK_DOT(1, aa1, ab1);
                SK_DOT(2, aa2, ab2);
            }
            SK_STORE_SH(0, aa0, ab0);
            SK_STORE_SH(1, aa1, ab1);
            SK_STORE_SH(2, aa2, ab2);
        }
        else
        {
            float aa0 = 0.0f, ab0 = 0.0f;
            float aa1 = 0.0f, ab1 = 0.0f;
            float aa2 = 0.0f, ab2 = 0.0f;
            float aa3 = 0.0f, ab3 = 0.0f;
            #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
            for (int k_tile = kb0; k_tile < kb1; ++k_tile)
            {
                const uint32_t* packed = (const uint32_t*)
                    (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
                FragB frag0, frag1;
                dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
                SK_DOT(0, aa0, ab0);
                SK_DOT(1, aa1, ab1);
                SK_DOT(2, aa2, ab2);
                SK_DOT(3, aa3, ab3);
            }
            SK_STORE_SH(0, aa0, ab0);
            SK_STORE_SH(1, aa1, ab1);
            SK_STORE_SH(2, aa2, ab2);
            SK_STORE_SH(3, aa3, ab3);
        }

        __syncthreads();

        // Warps 0..r_cnt-1 reduce and store one output row each in parallel.
        if (warp < r_cnt && lane < 16)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w)
                sum += sh_red[(warp * WARPS + w) * 16 + lane];

            const size_t out_idx = (size_t)(slot_start + base + warp) * size_n + tile_n * 16 + lane;
            if constexpr (OUT_FP32)
                ((float*)C_ptr)[out_idx] = sum;
            else
                ((half*)C_ptr)[out_idx] = __float2half_rn(sum);
        }

        if (base + 4 < cnt) __syncthreads();
    }

    #undef SK_DOT
    #undef SK_STORE_SH
}

// L2-resident fused svh_gate + svh_up + activation + suh_down -> interm_a (in-place safe).
__global__ __launch_bounds__(256)
void moe_smallm_guad_kernel(
    const half* __restrict__ interm_g,
    const half* __restrict__ interm_u,
    half* __restrict__ interm_out,
    const half* const* __restrict__ gate_svh_ptrs,
    const half* const* __restrict__ up_svh_ptrs,
    const half* const* __restrict__ down_suh_ptrs,
    const int32_t* __restrict__ sorted_expert,
    const int32_t* __restrict__ d_total_slots,
    const int intermediate_dim,
    const int act_function,
    const float act_limit,
    const float act_up_limit
)
{
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_slots = *d_total_slots;
    const int i_segs = intermediate_dim >> 7;
    const int slot = g_warp / i_segs;
    if (slot >= total_slots) return;
    const int seg = g_warp - slot * i_segs;

    const int exp_id = sorted_expert[slot];
    const int n0 = seg * 128;
    const size_t off = (size_t)slot * intermediate_dim + n0;
    const bool gated = (act_function != MOE_ACT_RELU2_NOGATE);

    const half4 su4 = ((const half4*)(up_svh_ptrs[exp_id] + n0))[lane];
    const half4 sd4 = ((const half4*)(down_suh_ptrs[exp_id] + n0))[lane];
    const half4 vu4 = ((const half4*)(interm_u + off))[lane];
    float u0 = __low2float(vu4.x), u1 = __high2float(vu4.x);
    float u2 = __low2float(vu4.y), u3 = __high2float(vu4.y);
    had4x32_fp32_inplace(u0, u1, u2, u3, lane);
    u0 *= kHadScale128 * __low2float(su4.x);
    u1 *= kHadScale128 * __high2float(su4.x);
    u2 *= kHadScale128 * __low2float(su4.y);
    u3 *= kHadScale128 * __high2float(su4.y);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    if (gated)
    {
        const half4 sg4 = ((const half4*)(gate_svh_ptrs[exp_id] + n0))[lane];
        const half4 vg4 = ((const half4*)(interm_g + off))[lane];
        g0 = __low2float(vg4.x); g1 = __high2float(vg4.x);
        g2 = __low2float(vg4.y); g3 = __high2float(vg4.y);
        had4x32_fp32_inplace(g0, g1, g2, g3, lane);
        g0 *= kHadScale128 * __low2float(sg4.x);
        g1 *= kHadScale128 * __high2float(sg4.x);
        g2 *= kHadScale128 * __low2float(sg4.y);
        g3 *= kHadScale128 * __high2float(sg4.y);
    }

    float a0 = apply_moe_act_fp32(g0, u0, act_function, act_limit, act_up_limit) * __low2float(sd4.x);
    float a1 = apply_moe_act_fp32(g1, u1, act_function, act_limit, act_up_limit) * __high2float(sd4.x);
    float a2 = apply_moe_act_fp32(g2, u2, act_function, act_limit, act_up_limit) * __low2float(sd4.y);
    float a3 = apply_moe_act_fp32(g3, u3, act_function, act_limit, act_up_limit) * __high2float(sd4.y);

    had4x32_fp32_inplace(a0, a1, a2, a3, lane);

    half4 out4;
    out4.x = __floats2half2_rn(a0 * kHadScale128, a1 * kHadScale128);
    out4.y = __floats2half2_rn(a2 * kHadScale128, a3 * kHadScale128);
    ((half4*)(interm_out + off))[lane] = out4;
}

// L2-resident fused Down output Hadamard + weight + deterministic FP32 token sum.
// Overwrites output_state directly (zero atomicAdd, zero prior zero-init needed!).
// Grid: dim3(hidden_dim / 128, bsz, 1), Block: dim3(256).
__global__ __launch_bounds__(256)
void moe_smallm_down_had_reduce_kernel(
    const float* __restrict__ down_out,           // [S, H] fp32
    const half* const* __restrict__ down_svh_ptrs,
    const int32_t* __restrict__ orig_to_slot,     // [S]
    const int32_t* __restrict__ sorted_expert,    // [S]
    const half* __restrict__ sorted_weight,       // [S]
    float* __restrict__ output_state,             // [bsz, H] fp32 (overwritten)
    const int top_k,
    const int hidden_dim
)
{
    const int n0 = blockIdx.x * 128;
    const int tok = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ __align__(32) float sh_sum[8 * 128];  // 4 KB LDS

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k = warp; k < top_k; k += 8)
    {
        const int slot = orig_to_slot[tok * top_k + k];
        if (slot >= 0)
        {
            const int exp_id = sorted_expert[slot];
            const float4 v = ((const float4*)(down_out + (size_t)slot * hidden_dim + n0))[lane];
            float h0 = v.x, h1 = v.y, h2 = v.z, h3 = v.w;
            had4x32_fp32_inplace(h0, h1, h2, h3, lane);

            const half4 sv4 = ((const half4*)(down_svh_ptrs[exp_id] + n0))[lane];
            const float scale = kHadScale128 * __half2float(sorted_weight[slot]);
            acc0 += h0 * (scale * __low2float(sv4.x));
            acc1 += h1 * (scale * __high2float(sv4.x));
            acc2 += h2 * (scale * __low2float(sv4.y));
            acc3 += h3 * (scale * __high2float(sv4.y));
        }
    }

    ((float4*)(sh_sum + warp * 128))[lane] = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp == 0)
    {
        const int active_w = (top_k < 8) ? top_k : 8;
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < active_w; ++w)
        {
            const float4 p = ((const float4*)(sh_sum + w * 128))[lane];
            s.x += p.x;
            s.y += p.y;
            s.z += p.z;
            s.w += p.w;
        }
        ((float4*)(output_state + (size_t)tok * hidden_dim + n0))[lane] = s;
    }
}

// =============================================================================
// Fused-Tile Backend (8-row direct core, optimal at higher M=6..12)
// =============================================================================

template <int BITS, int CB>
__device__ __forceinline__ void moe_smallm_dot_direct_to_lds(
    const half* __restrict__ A_base,   // [r_cnt, size_k]
    const uint16_t* __restrict__ B,    // trellis for this expert
    const int size_k,
    const int n_tiles,
    const int tile_n,
    const int warp,
    const int lane,
    const int r_cnt,                   // in [1, 8], block-uniform
    float* __restrict__ sh_out         // [8, 128]
)
{
    const int k_tiles = size_k >> 4;
    const int r0 = (lane & 3) * 2;

    #define DOT_STEP(R, AA, AB) do { \
        const half2* ar = (const half2*)(A_base + (size_t)(R) * size_k + k_tile * 16); \
        const half2 a01 = ar[r0 >> 1]; \
        const half2 a89 = ar[(r0 >> 1) + 4]; \
        AA = __builtin_amdgcn_fdot2(a01, frag0[0], AA, false); \
        AA = __builtin_amdgcn_fdot2(a89, frag0[1], AA, false); \
        AB = __builtin_amdgcn_fdot2(a01, frag1[0], AB, false); \
        AB = __builtin_amdgcn_fdot2(a89, frag1[1], AB, false); \
    } while (0)

    #define REDUCE_STORE(R, AA, AB) do { \
        float a = AA, b = AB; \
        a += __shfl_xor(a, 1, 32); \
        a += __shfl_xor(a, 2, 32); \
        b += __shfl_xor(b, 1, 32); \
        b += __shfl_xor(b, 2, 32); \
        const float va = __shfl(a, (lane & 7) * 4, 32); \
        const float vb = __shfl(b, (lane & 7) * 4, 32); \
        if (lane < 16) sh_out[(R) * 128 + warp * 16 + lane] = (lane & 8) ? vb : va; \
    } while (0)

    if (r_cnt == 1)
    {
        float acc_a0 = 0.0f, acc_b0 = 0.0f;
        #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const uint32_t* packed = (const uint32_t*)
                (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
            FragB frag0, frag1;
            dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
            DOT_STEP(0, acc_a0, acc_b0);
        }
        REDUCE_STORE(0, acc_a0, acc_b0);
    }
    else if (r_cnt == 2)
    {
        float acc_a0 = 0.0f, acc_b0 = 0.0f;
        float acc_a1 = 0.0f, acc_b1 = 0.0f;
        #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const uint32_t* packed = (const uint32_t*)
                (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
            FragB frag0, frag1;
            dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
            DOT_STEP(0, acc_a0, acc_b0);
            DOT_STEP(1, acc_a1, acc_b1);
        }
        REDUCE_STORE(0, acc_a0, acc_b0);
        REDUCE_STORE(1, acc_a1, acc_b1);
    }
    else if (r_cnt <= 4)
    {
        float acc_a0 = 0.0f, acc_b0 = 0.0f;
        float acc_a1 = 0.0f, acc_b1 = 0.0f;
        float acc_a2 = 0.0f, acc_b2 = 0.0f;
        float acc_a3 = 0.0f, acc_b3 = 0.0f;
        #pragma clang loop unroll_count(((BITS >= 3 && BITS <= 6) || BITS == 8) ? 2 : 1)
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const uint32_t* packed = (const uint32_t*)
                (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
            FragB frag0, frag1;
            dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
            DOT_STEP(0, acc_a0, acc_b0);
            DOT_STEP(1, acc_a1, acc_b1);
            DOT_STEP(2, acc_a2, acc_b2);
            if (r_cnt > 3) DOT_STEP(3, acc_a3, acc_b3);
        }
        REDUCE_STORE(0, acc_a0, acc_b0);
        REDUCE_STORE(1, acc_a1, acc_b1);
        REDUCE_STORE(2, acc_a2, acc_b2);
        if (r_cnt > 3) REDUCE_STORE(3, acc_a3, acc_b3);
    }
    else
    {
        float acc_a0 = 0.0f, acc_b0 = 0.0f;
        float acc_a1 = 0.0f, acc_b1 = 0.0f;
        float acc_a2 = 0.0f, acc_b2 = 0.0f;
        float acc_a3 = 0.0f, acc_b3 = 0.0f;
        float acc_a4 = 0.0f, acc_b4 = 0.0f;
        float acc_a5 = 0.0f, acc_b5 = 0.0f;
        float acc_a6 = 0.0f, acc_b6 = 0.0f;
        float acc_a7 = 0.0f, acc_b7 = 0.0f;
        #pragma clang loop unroll_count(1)
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const uint32_t* packed = (const uint32_t*)
                (B + ((size_t)k_tile * n_tiles + tile_n) * (16 * BITS));
            FragB frag0, frag1;
            dq_dispatch<BITS, CB>(packed, lane << 3, frag0, frag1);
            DOT_STEP(0, acc_a0, acc_b0);
            DOT_STEP(1, acc_a1, acc_b1);
            DOT_STEP(2, acc_a2, acc_b2);
            DOT_STEP(3, acc_a3, acc_b3);
            DOT_STEP(4, acc_a4, acc_b4);
            if (r_cnt > 5) {
                DOT_STEP(5, acc_a5, acc_b5);
                if (r_cnt > 6) {
                    DOT_STEP(6, acc_a6, acc_b6);
                    if (r_cnt > 7) {
                        DOT_STEP(7, acc_a7, acc_b7);
                    }
                }
            }
        }
        REDUCE_STORE(0, acc_a0, acc_b0);
        REDUCE_STORE(1, acc_a1, acc_b1);
        REDUCE_STORE(2, acc_a2, acc_b2);
        REDUCE_STORE(3, acc_a3, acc_b3);
        REDUCE_STORE(4, acc_a4, acc_b4);
        if (r_cnt > 5) {
            REDUCE_STORE(5, acc_a5, acc_b5);
            if (r_cnt > 6) {
                REDUCE_STORE(6, acc_a6, acc_b6);
                if (r_cnt > 7) {
                    REDUCE_STORE(7, acc_a7, acc_b7);
                }
            }
        }
    }

    #undef DOT_STEP
    #undef REDUCE_STORE
}

template <int BITS, int CB>
__global__
__launch_bounds__(512)
__attribute__((amdgpu_flat_work_group_size(256, 512)))
void moe_smallm_fused_guad_kernel(
    const half* __restrict__ A_had_g,
    const half* __restrict__ A_had_u,
    const uint16_t* const* __restrict__ gate_trellis_ptrs,
    const uint16_t* const* __restrict__ up_trellis_ptrs,
    const half* const* __restrict__ gate_svh_ptrs,
    const half* const* __restrict__ up_svh_ptrs,
    const half* const* __restrict__ down_suh_ptrs,
    const int32_t* __restrict__ unique_expert,
    const int32_t* __restrict__ unique_slot_start,
    const int32_t* __restrict__ unique_count,
    const int32_t* __restrict__ d_num_unique,
    half* __restrict__ interm_a,
    const int hidden_dim,
    const int intermediate_dim,
    const int act_function,
    const float act_limit,
    const float act_up_limit
)
{
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    const int exp_id = unique_expert[u];
    const int slot_start = unique_slot_start[u];
    const int cnt = unique_count[u];
    const int n0 = blockIdx.x * 128;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_gate = warp >> 3;
    const int sub_warp = warp & 7;
    const int tile_n = (n0 >> 4) + sub_warp;
    const int n_tiles = intermediate_dim >> 4;
    const bool gated = (act_function != MOE_ACT_RELU2_NOGATE);

    __shared__ __align__(32) float sh_u[8 * 128];
    __shared__ __align__(32) float sh_g[8 * 128];

    const uint16_t* my_B = is_gate ? gate_trellis_ptrs[exp_id] : up_trellis_ptrs[exp_id];
    const half* my_A_base = is_gate ? A_had_g : A_had_u;
    float* my_sh = is_gate ? sh_g : sh_u;

    for (int base = 0; base < cnt; base += 8)
    {
        const int r_cnt = ((cnt - base) < 8) ? (cnt - base) : 8;
        const size_t row_off = (size_t)(slot_start + base) * hidden_dim;

        moe_smallm_dot_direct_to_lds<BITS, CB>(
            my_A_base + row_off, my_B, hidden_dim, n_tiles, tile_n, sub_warp, lane, r_cnt, my_sh);
        __syncthreads();

        if (warp < r_cnt)
        {
            const half4 su4 = ((const half4*)(up_svh_ptrs[exp_id] + n0))[lane];
            const half4 sd4 = ((const half4*)(down_suh_ptrs[exp_id] + n0))[lane];

            const float4 vu = ((const float4*)(sh_u + warp * 128))[lane];
            float u0 = vu.x, u1 = vu.y, u2 = vu.z, u3 = vu.w;
            had4x32_fp32_inplace(u0, u1, u2, u3, lane);
            u0 *= kHadScale128 * __low2float(su4.x);
            u1 *= kHadScale128 * __high2float(su4.x);
            u2 *= kHadScale128 * __low2float(su4.y);
            u3 *= kHadScale128 * __high2float(su4.y);

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            if (gated)
            {
                const half4 sg4 = ((const half4*)(gate_svh_ptrs[exp_id] + n0))[lane];
                const float4 vg = ((const float4*)(sh_g + warp * 128))[lane];
                g0 = vg.x; g1 = vg.y; g2 = vg.z; g3 = vg.w;
                had4x32_fp32_inplace(g0, g1, g2, g3, lane);
                g0 *= kHadScale128 * __low2float(sg4.x);
                g1 *= kHadScale128 * __high2float(sg4.x);
                g2 *= kHadScale128 * __low2float(sg4.y);
                g3 *= kHadScale128 * __high2float(sg4.y);
            }

            float a0 = apply_moe_act_fp32(g0, u0, act_function, act_limit, act_up_limit) * __low2float(sd4.x);
            float a1 = apply_moe_act_fp32(g1, u1, act_function, act_limit, act_up_limit) * __high2float(sd4.x);
            float a2 = apply_moe_act_fp32(g2, u2, act_function, act_limit, act_up_limit) * __low2float(sd4.y);
            float a3 = apply_moe_act_fp32(g3, u3, act_function, act_limit, act_up_limit) * __high2float(sd4.y);

            had4x32_fp32_inplace(a0, a1, a2, a3, lane);

            half4 out4;
            out4.x = __floats2half2_rn(a0 * kHadScale128, a1 * kHadScale128);
            out4.y = __floats2half2_rn(a2 * kHadScale128, a3 * kHadScale128);
            half* dst = interm_a + (size_t)(slot_start + base + warp) * intermediate_dim + n0;
            ((half4*)dst)[lane] = out4;
        }

        if (base + 8 < cnt) __syncthreads();
    }
}

template <int BITS, int CB>
__global__
__launch_bounds__(256)
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_smallm_single_proj_kernel(
    const half* __restrict__ A_had,
    const uint16_t* const* __restrict__ B_ptrs,
    const int32_t* __restrict__ unique_expert,
    const int32_t* __restrict__ unique_slot_start,
    const int32_t* __restrict__ unique_count,
    const int32_t* __restrict__ d_num_unique,
    half* __restrict__ C_half,
    const int size_k,
    const int size_n
)
{
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    const int exp_id = unique_expert[u];
    const int slot_start = unique_slot_start[u];
    const int cnt = unique_count[u];
    const int n0 = blockIdx.x * 128;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_n = (n0 >> 4) + warp;
    const int n_tiles = size_n >> 4;

    __shared__ __align__(32) float sh_c[8 * 128];
    const uint16_t* B = B_ptrs[exp_id];

    for (int base = 0; base < cnt; base += 8)
    {
        const int r_cnt = ((cnt - base) < 8) ? (cnt - base) : 8;
        moe_smallm_dot_direct_to_lds<BITS, CB>(
            A_had + (size_t)(slot_start + base) * size_k, B, size_k, n_tiles, tile_n,
            warp, lane, r_cnt, sh_c);
        __syncthreads();

        if (warp < r_cnt)
        {
            const float4 v = ((const float4*)(sh_c + warp * 128))[lane];
            half4 h4;
            h4.x = __floats2half2_rn(v.x, v.y);
            h4.y = __floats2half2_rn(v.z, v.w);
            half* dst = C_half + (size_t)(slot_start + base + warp) * size_n + n0;
            ((half4*)dst)[lane] = h4;
        }
        if (base + 8 < cnt) __syncthreads();
    }
}

template <int BITS, int CB>
__global__
__launch_bounds__(256)
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void moe_smallm_fused_down_kernel(
    const half* __restrict__ interm_a,
    const uint16_t* const* __restrict__ down_trellis_ptrs,
    const half* const* __restrict__ down_svh_ptrs,
    const int32_t* __restrict__ unique_expert,
    const int32_t* __restrict__ unique_slot_start,
    const int32_t* __restrict__ unique_count,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ sorted_token,
    const half* __restrict__ sorted_weight,
    float* __restrict__ output_state,
    const int intermediate_dim,
    const int hidden_dim
)
{
    const int u = blockIdx.y;
    if (u >= *d_num_unique) return;

    const int exp_id = unique_expert[u];
    const int slot_start = unique_slot_start[u];
    const int cnt = unique_count[u];
    const int n0 = blockIdx.x * 128;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_n = (n0 >> 4) + warp;
    const int n_tiles = hidden_dim >> 4;

    __shared__ __align__(32) float sh_d[8 * 128];
    const uint16_t* B_down = down_trellis_ptrs[exp_id];

    for (int base = 0; base < cnt; base += 8)
    {
        const int r_cnt = ((cnt - base) < 8) ? (cnt - base) : 8;
        moe_smallm_dot_direct_to_lds<BITS, CB>(
            interm_a + (size_t)(slot_start + base) * intermediate_dim,
            B_down, intermediate_dim, n_tiles, tile_n, warp, lane, r_cnt, sh_d);
        __syncthreads();

        if (warp < r_cnt)
        {
            const half4 sv4 = ((const half4*)(down_svh_ptrs[exp_id] + n0))[lane];
            const float sv0 = __low2float(sv4.x);
            const float sv1 = __high2float(sv4.x);
            const float sv2 = __low2float(sv4.y);
            const float sv3 = __high2float(sv4.y);

            float* row_sh = sh_d + warp * 128;
            const float4 v = ((const float4*)row_sh)[lane];
            float h0 = v.x, h1 = v.y, h2 = v.z, h3 = v.w;
            had4x32_fp32_inplace(h0, h1, h2, h3, lane);

            const int slot = slot_start + base + warp;
            const float scale = kHadScale128 * __half2float(sorted_weight[slot]);
            h0 *= scale * sv0;
            h1 *= scale * sv1;
            h2 *= scale * sv2;
            h3 *= scale * sv3;

            ((float4*)row_sh)[lane] = make_float4(h0, h1, h2, h3);
            __syncwarp();

            float* out_ptr = output_state + (size_t)sorted_token[slot] * hidden_dim + n0;
            atomicAdd(out_ptr +  0 + lane, row_sh[ 0 + lane]);
            atomicAdd(out_ptr + 32 + lane, row_sh[32 + lane]);
            atomicAdd(out_ptr + 64 + lane, row_sh[64 + lane]);
            atomicAdd(out_ptr + 96 + lane, row_sh[96 + lane]);
        }

        if (base + 8 < cnt) __syncthreads();
    }
}

// =============================================================================
// Typed launch dispatch macro + shared post-dedup execution core
// =============================================================================

#define DISPATCH_SMALLM_K_CB(K_VAL, CB_VAL, FN) do { \
    if ((CB_VAL) == 2) { \
        switch (K_VAL) { \
            case 2: FN(2, 2); break; \
            case 3: FN(3, 2); break; \
            case 4: FN(4, 2); break; \
            case 5: FN(5, 2); break; \
            case 6: FN(6, 2); break; \
            case 8: FN(8, 2); break; \
            default: TORCH_CHECK(false, "Unsupported K for cb=2: ", K_VAL); \
        } \
    } else if ((CB_VAL) == 1) { \
        switch (K_VAL) { \
            case 2: FN(2, 1); break; \
            case 3: FN(3, 1); break; \
            case 4: FN(4, 1); break; \
            case 5: FN(5, 1); break; \
            case 6: FN(6, 1); break; \
            case 8: FN(8, 1); break; \
            default: TORCH_CHECK(false, "Unsupported K for cb=1: ", K_VAL); \
        } \
    } else if ((CB_VAL) == 0) { \
        switch (K_VAL) { \
            case 2: FN(2, 0); break; \
            case 3: FN(3, 0); break; \
            case 4: FN(4, 0); break; \
            default: TORCH_CHECK(false, "Unsupported K for cb=0: ", K_VAL); \
        } \
    } else { \
        TORCH_CHECK(false, "Unsupported codebook: ", CB_VAL); \
    } \
} while (0)

static void run_post_dedup_stages(
    const Exl3MoeLayerDesc& desc,
    const half* hidden_ptr,
    float* output_ptr,
    const int bsz,
    const DecodeWorkspaceView& ws,
    const bool use_splitk,
    const bool output_already_zeroed,
    hipStream_t stream
)
{
    const int S = bsz * desc.top_k;
    const int E = desc.num_local_experts;
    const int max_u = (S < E) ? S : E;
    const bool gated = (desc.act_function != MOE_ACT_RELU2_NOGATE);
    const bool same_gu = (!gated) || (desc.K_gate == desc.K_up && desc.cb_gate == desc.cb_up);

    const half* const* gate_suh = (const half* const*)desc.gate_suh;
    const half* const* gate_svh = (const half* const*)desc.gate_svh;
    const half* const* up_suh   = (const half* const*)desc.up_suh;
    const half* const* up_svh   = (const half* const*)desc.up_svh;
    const half* const* down_suh = (const half* const*)desc.down_suh;
    const half* const* down_svh = (const half* const*)desc.down_svh;

    // Stage 2: Dual gather + input Hadamard (fuses output zeroing if fused_down needs it).
    {
        const int blocks = CEIL_DIVIDE(S * (desc.hidden_dim / 128), 8);
        float* zero_out = (!use_splitk && !output_already_zeroed) ? output_ptr : nullptr;
        hipLaunchKernelGGL(
            moe_smallm_had_in_dual_kernel,
            dim3(blocks), dim3(256), 0, stream,
            hidden_ptr, gate_suh, up_suh,
            ws.sorted_token, ws.sorted_expert, ws.d_total_slots,
            ws.A_had_g, ws.A_had_u, zero_out, bsz, desc.hidden_dim, gated
        );
    }

    if (use_splitk)
    {
        // Stage 3s: 4-way Split-K Gate + Up (single batched grid.z=2 launch when same_gu).
        if (same_gu)
        {
            const dim3 grid(desc.intermediate_dim / 16, max_u, gated ? 2 : 1);
            #define LAUNCH_SK_GU(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_splitk_proj_kernel<B_V, C_V, false>), \
                    grid, dim3(128), 0, stream, \
                    ws.A_had_u, desc.up_trellis, (void*)ws.interm_u, \
                    ws.A_had_g, desc.gate_trellis, (void*)ws.interm_a, \
                    ws.unique_expert, ws.unique_slot_start, ws.unique_count, ws.d_num_unique, \
                    desc.hidden_dim, desc.intermediate_dim)
            DISPATCH_SMALLM_K_CB(desc.K_up, desc.cb_up, LAUNCH_SK_GU);
            #undef LAUNCH_SK_GU
        }
        else
        {
            const dim3 grid(desc.intermediate_dim / 16, max_u, 1);
            #define LAUNCH_SK_G(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_splitk_proj_kernel<B_V, C_V, false>), \
                    grid, dim3(128), 0, stream, \
                    ws.A_had_g, desc.gate_trellis, (void*)ws.interm_a, \
                    nullptr, nullptr, nullptr, \
                    ws.unique_expert, ws.unique_slot_start, ws.unique_count, ws.d_num_unique, \
                    desc.hidden_dim, desc.intermediate_dim)
            DISPATCH_SMALLM_K_CB(desc.K_gate, desc.cb_gate, LAUNCH_SK_G);
            #undef LAUNCH_SK_G

            #define LAUNCH_SK_U(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_splitk_proj_kernel<B_V, C_V, false>), \
                    grid, dim3(128), 0, stream, \
                    ws.A_had_u, desc.up_trellis, (void*)ws.interm_u, \
                    nullptr, nullptr, nullptr, \
                    ws.unique_expert, ws.unique_slot_start, ws.unique_count, ws.d_num_unique, \
                    desc.hidden_dim, desc.intermediate_dim)
            DISPATCH_SMALLM_K_CB(desc.K_up, desc.cb_up, LAUNCH_SK_U);
            #undef LAUNCH_SK_U
        }

        // Stage 4s: L2-resident GUAD (interm_g=interm_a, interm_u -> interm_a in-place).
        {
            const int guad_blocks = CEIL_DIVIDE(S * (desc.intermediate_dim / 128), 8);
            hipLaunchKernelGGL(
                moe_smallm_guad_kernel,
                dim3(guad_blocks), dim3(256), 0, stream,
                ws.interm_a, ws.interm_u, ws.interm_a,
                gate_svh, up_svh, down_suh,
                ws.sorted_expert, ws.d_total_slots,
                desc.intermediate_dim, desc.act_function, desc.act_limit, desc.act_up_limit
            );
        }

        // Stage 5s: 4-way Split-K Down -> ws.down_out (fp32, aliases dead A_had buffer).
        {
            const dim3 grid(desc.hidden_dim / 16, max_u, 1);
            #define LAUNCH_SK_DOWN(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_splitk_proj_kernel<B_V, C_V, true>), \
                    grid, dim3(128), 0, stream, \
                    ws.interm_a, desc.down_trellis, (void*)ws.down_out, \
                    nullptr, nullptr, nullptr, \
                    ws.unique_expert, ws.unique_slot_start, ws.unique_count, ws.d_num_unique, \
                    desc.intermediate_dim, desc.hidden_dim)
            DISPATCH_SMALLM_K_CB(desc.K_down, desc.cb_down, LAUNCH_SK_DOWN);
            #undef LAUNCH_SK_DOWN
        }

        // Stage 6s: L2-resident Down Hadamard + weight + deterministic FP32 sum -> overwrite output_ptr.
        {
            const dim3 grid(desc.hidden_dim / 128, bsz, 1);
            hipLaunchKernelGGL(
                moe_smallm_down_had_reduce_kernel,
                grid, dim3(256), 0, stream,
                ws.down_out, down_svh, ws.orig_to_slot, ws.sorted_expert, ws.sorted_weight,
                output_ptr, desc.top_k, desc.hidden_dim
            );
        }
    }
    else
    {
        // Fused-tile backend (optimal at larger M=6..12 where 9*unique saturates all WGPs).
        const dim3 gu_grid(desc.intermediate_dim / 128, max_u, 1);
        if (same_gu)
        {
            const dim3 gu_block(gated ? 512 : 256);
            #define LAUNCH_FUSED_GUAD(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_fused_guad_kernel<B_V, C_V>), \
                    gu_grid, gu_block, 0, stream, \
                    ws.A_had_g, ws.A_had_u, desc.gate_trellis, desc.up_trellis, \
                    gate_svh, up_svh, down_suh, \
                    ws.unique_expert, ws.unique_slot_start, ws.unique_count, ws.d_num_unique, \
                    ws.interm_a, desc.hidden_dim, desc.intermediate_dim, \
                    desc.act_function, desc.act_limit, desc.act_up_limit)
            DISPATCH_SMALLM_K_CB(desc.K_up, desc.cb_up, LAUNCH_FUSED_GUAD);
            #undef LAUNCH_FUSED_GUAD
        }
        else
        {
            #define LAUNCH_PROJ_G(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_single_proj_kernel<B_V, C_V>), \
                    gu_grid, dim3(256), 0, stream, \
                    ws.A_had_g, desc.gate_trellis, ws.unique_expert, ws.unique_slot_start, \
                    ws.unique_count, ws.d_num_unique, ws.interm_a, desc.hidden_dim, desc.intermediate_dim)
            DISPATCH_SMALLM_K_CB(desc.K_gate, desc.cb_gate, LAUNCH_PROJ_G);
            #undef LAUNCH_PROJ_G

            #define LAUNCH_PROJ_U(B_V, C_V) \
                hipLaunchKernelGGL( \
                    (moe_smallm_single_proj_kernel<B_V, C_V>), \
                    gu_grid, dim3(256), 0, stream, \
                    ws.A_had_u, desc.up_trellis, ws.unique_expert, ws.unique_slot_start, \
                    ws.unique_count, ws.d_num_unique, ws.interm_u, desc.hidden_dim, desc.intermediate_dim)
            DISPATCH_SMALLM_K_CB(desc.K_up, desc.cb_up, LAUNCH_PROJ_U);
            #undef LAUNCH_PROJ_U

            const int guad_blocks = CEIL_DIVIDE(S * (desc.intermediate_dim / 128), 8);
            hipLaunchKernelGGL(
                moe_smallm_guad_kernel,
                dim3(guad_blocks), dim3(256), 0, stream,
                ws.interm_a, ws.interm_u, ws.interm_a,
                gate_svh, up_svh, down_suh,
                ws.sorted_expert, ws.d_total_slots,
                desc.intermediate_dim, desc.act_function, desc.act_limit, desc.act_up_limit
            );
        }

        const dim3 down_grid(desc.hidden_dim / 128, max_u, 1);
        #define LAUNCH_FUSED_DOWN(B_V, C_V) \
            hipLaunchKernelGGL( \
                (moe_smallm_fused_down_kernel<B_V, C_V>), \
                down_grid, dim3(256), 0, stream, \
                ws.interm_a, desc.down_trellis, down_svh, \
                ws.unique_expert, ws.unique_slot_start, ws.unique_count, ws.d_num_unique, \
                ws.sorted_token, ws.sorted_weight, output_ptr, \
                desc.intermediate_dim, desc.hidden_dim)
        DISPATCH_SMALLM_K_CB(desc.K_down, desc.cb_down, LAUNCH_FUSED_DOWN);
        #undef LAUNCH_FUSED_DOWN
    }
}

static void validate_desc_common(const Exl3MoeLayerDesc& desc, int bsz)
{
    const int S = bsz * desc.top_k;
    TORCH_CHECK(bsz >= 0 && desc.top_k >= 0, "Invalid bsz/top_k");
    TORCH_CHECK(S <= kMaxSmallMSlots, "exl3_moe_decode requires bsz * top_k <= 128, got ", S);
    TORCH_CHECK(desc.hidden_dim > 0 && (desc.hidden_dim % 128) == 0, "hidden_dim must be a positive multiple of 128");
    TORCH_CHECK(desc.intermediate_dim > 0 && (desc.intermediate_dim % 128) == 0, "intermediate_dim must be a positive multiple of 128");
    TORCH_CHECK(desc.act_function >= 0 && desc.act_function <= 3, "Unsupported act_function: ", desc.act_function);
    const bool gated = (desc.act_function != MOE_ACT_RELU2_NOGATE);
    if (gated) TORCH_CHECK(is_supported_k_cb(desc.K_gate, desc.cb_gate), "Unsupported gate K/cb: ", desc.K_gate, "/", desc.cb_gate);
    TORCH_CHECK(is_supported_k_cb(desc.K_up, desc.cb_up), "Unsupported up K/cb: ", desc.K_up, "/", desc.cb_up);
    TORCH_CHECK(is_supported_k_cb(desc.K_down, desc.cb_down), "Unsupported down K/cb: ", desc.K_down, "/", desc.cb_down);
}

} // anonymous namespace

// =============================================================================
// Public Raw-Pointer / Zero-Allocation / HIP-Graph-Capturable C++ API
// =============================================================================

size_t exl3_moe_decode_workspace_bytes(
    int max_bsz,
    int top_k,
    int num_experts,
    int hidden_dim,
    int intermediate_dim
)
{
    if (max_bsz <= 0 || top_k <= 0) return 256u;
    return compute_workspace_bytes(max_bsz, top_k, num_experts, hidden_dim, intermediate_dim);
}

void exl3_moe_decode_routed_raw(
    const Exl3MoeLayerDesc& desc,
    const void* hidden_state_f16,
    float* output_state_f32,
    int bsz,
    uint8_t* workspace,
    size_t workspace_bytes,
    hipStream_t stream,
    int64_t* out_selected_experts,
    void* out_routing_weights_f16
)
{
    validate_desc_common(desc, bsz);
    const int S = bsz * desc.top_k;
    if (S == 0) return;
    if (desc.num_local_experts <= 0)
    {
        cuda_check(hipMemsetAsync(output_state_f32, 0, (size_t)bsz * (size_t)desc.hidden_dim * sizeof(float), stream));
        return;
    }

    TORCH_CHECK(desc.num_experts > 0 && desc.num_experts <= kMaxRouterExperts,
                "exl3_moe_decode_routed_raw requires 1 <= num_experts <= 512, got ", desc.num_experts);
    TORCH_CHECK(desc.top_k >= 1 && desc.top_k <= kMaxRouterTopK && desc.top_k <= desc.num_experts,
                "exl3_moe_decode_routed_raw requires 1 <= top_k <= min(16, num_experts), got ", desc.top_k);
    TORCH_CHECK(desc.router_gate_t != nullptr, "router_gate_t must be non-null");
    TORCH_CHECK(desc.routing_act != EXL3_MOE_ROUTING_ACT_SOFTMAX || desc.router_e_score_bias == nullptr,
                "softmax routing takes no score bias");
    TORCH_CHECK(desc.routing_act == EXL3_MOE_ROUTING_ACT_SIGMOID || desc.routing_act == EXL3_MOE_ROUTING_ACT_SQRTSP ||
                desc.routing_act == EXL3_MOE_ROUTING_ACT_SOFTMAX,
                "Unsupported routing_act: ", desc.routing_act);

    const size_t req = compute_workspace_bytes(bsz, desc.top_k, desc.num_experts, desc.hidden_dim, desc.intermediate_dim);
    TORCH_CHECK(workspace != nullptr && workspace_bytes >= req,
                "exl3_moe_decode_routed_raw workspace too small: ", workspace_bytes, " < ", req);

    const bool gated = (desc.act_function != MOE_ACT_RELU2_NOGATE);
    const DecodeWorkspaceView ws = carve_workspace(
        workspace, bsz, desc.top_k, desc.num_experts, desc.hidden_dim, desc.intermediate_dim, gated);
    const bool use_splitk = choose_decode_splitk(bsz);

    // Stage 0: Split-K Router GEMV (+ fused output zeroing when using fused_down).
    if (use_splitk)
    {
        hipLaunchKernelGGL(
            (moe_router_gemv_kernel<false>),
            dim3(desc.num_experts), dim3(128), 0, stream,
            (const half*)hidden_state_f16, (const half*)desc.router_gate_t,
            ws.router_logits, output_state_f32,
            bsz, desc.hidden_dim, desc.num_experts
        );
    }
    else
    {
        hipLaunchKernelGGL(
            (moe_router_gemv_kernel<true>),
            dim3(desc.num_experts), dim3(128), 0, stream,
            (const half*)hidden_state_f16, (const half*)desc.router_gate_t,
            ws.router_logits, output_state_f32,
            bsz, desc.hidden_dim, desc.num_experts
        );
    }

    // Stage 1: Fused Sigmoid/SqrtSP + Bias + Top-K + Normalize + Scale + LDS Dedup.
    {
        int threads = ((desc.num_experts + 31) >> 5) * 32;
        if (threads < 128) threads = 128;
        hipLaunchKernelGGL(
            moe_topk_dedup_kernel,
            dim3(1), dim3(threads), 0, stream,
            ws.router_logits, (const half*)desc.router_e_score_bias,
            ws.unique_expert, ws.unique_slot_start, ws.unique_count,
            ws.sorted_token, ws.sorted_expert, ws.orig_to_slot, ws.sorted_weight,
            ws.d_num_unique, ws.d_total_slots,
            out_selected_experts, (half*)out_routing_weights_f16,
            desc.routed_scaling_factor, desc.routing_act,
            bsz, desc.top_k, desc.num_experts, desc.routing_first, desc.num_local_experts
        );
    }

    run_post_dedup_stages(
        desc, (const half*)hidden_state_f16, output_state_f32,
        bsz, ws, use_splitk, !use_splitk /* output_already_zeroed */, stream);

    cuda_check(cudaPeekAtLastError());
}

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
)
{
    validate_desc_common(desc, bsz);
    const int S = bsz * desc.top_k;
    if (S == 0) return;
    if (desc.num_local_experts <= 0)
    {
        cuda_check(hipMemsetAsync(output_state_f32, 0, (size_t)bsz * (size_t)desc.hidden_dim * sizeof(float), stream));
        return;
    }

    const size_t req = compute_workspace_bytes(bsz, desc.top_k, 0, desc.hidden_dim, desc.intermediate_dim);
    TORCH_CHECK(workspace != nullptr && workspace_bytes >= req,
                "exl3_moe_decode_smallm_raw workspace too small: ", workspace_bytes, " < ", req);

    const bool gated = (desc.act_function != MOE_ACT_RELU2_NOGATE);
    const DecodeWorkspaceView ws = carve_workspace(
        workspace, bsz, desc.top_k, 0, desc.hidden_dim, desc.intermediate_dim, gated);
    const bool use_splitk = choose_decode_splitk(bsz);

    hipLaunchKernelGGL(
        moe_smallm_dedup_kernel,
        dim3(1), dim3(128), 0, stream,
        selected_experts, (const half*)routing_weights_f16,
        ws.unique_expert, ws.unique_slot_start, ws.unique_count,
        ws.sorted_token, ws.sorted_expert, ws.orig_to_slot, ws.sorted_weight,
        ws.d_num_unique, ws.d_total_slots,
        S, desc.top_k, desc.routing_first, desc.num_local_experts
    );

    run_post_dedup_stages(
        desc, (const half*)hidden_state_f16, output_state_f32,
        bsz, ws, use_splitk, false /* output_already_zeroed */, stream);

    cuda_check(cudaPeekAtLastError());
}

// =============================================================================
// PyBind Tensor Entrypoints
// =============================================================================

void exl3_moe_grouped_decode_smallm
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& selected_experts,
    const at::Tensor& routing_weights,

    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,

    const int act_function,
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
    const float act_up_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(hidden_state.is_cuda() && hidden_state.is_contiguous(), "hidden_state must be contiguous CUDA");
    TORCH_CHECK(output_state.is_cuda() && output_state.is_contiguous(), "output_state must be contiguous CUDA");
    TORCH_CHECK(selected_experts.is_cuda() && selected_experts.is_contiguous(), "selected_experts must be contiguous CUDA");
    TORCH_CHECK(routing_weights.is_cuda() && routing_weights.is_contiguous(), "routing_weights must be contiguous CUDA");

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_SHAPES_FULL(output_state, hidden_state);
    TORCH_CHECK_DTYPE(selected_experts, kLong);
    TORCH_CHECK_DIM(selected_experts, 2);
    TORCH_CHECK_DTYPE(routing_weights, kHalf);
    TORCH_CHECK_SHAPES_FULL(routing_weights, selected_experts);

    const int bsz = (int)hidden_state.size(0);
    const int top_k = (int)selected_experts.size(1);
    const int E = (int)up_ptrs_trellis.size(0);
    TORCH_CHECK((int)hidden_state.size(1) == hidden_dim, "hidden_dim mismatch");
    TORCH_CHECK((int)selected_experts.size(0) == bsz, "selected_experts bsz mismatch");

    TORCH_CHECK_DIM(up_ptrs_trellis, 1);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, up_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, up_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_svh);

    if (bsz == 0 || top_k == 0 || E == 0) return;

    Exl3MoeLayerDesc desc{};
    desc.hidden_dim = hidden_dim;
    desc.intermediate_dim = intermediate_dim;
    desc.num_experts = E;
    desc.num_local_experts = E;
    desc.routing_first = routing_first;
    desc.top_k = top_k;
    desc.act_function = act_function;
    desc.act_limit = act_limit;
    desc.act_up_limit = act_up_limit;
    desc.K_gate = K_gate;
    desc.cb_gate = resolve_codebook(gate_mcg, gate_mul1);
    desc.K_up = K_up;
    desc.cb_up = resolve_codebook(up_mcg, up_mul1);
    desc.K_down = K_down;
    desc.cb_down = resolve_codebook(down_mcg, down_mul1);
    desc.gate_trellis = (const uint16_t* const*)gate_ptrs_trellis.data_ptr();
    desc.gate_suh     = (const void* const*)gate_ptrs_suh.data_ptr();
    desc.gate_svh     = (const void* const*)gate_ptrs_svh.data_ptr();
    desc.up_trellis   = (const uint16_t* const*)up_ptrs_trellis.data_ptr();
    desc.up_suh       = (const void* const*)up_ptrs_suh.data_ptr();
    desc.up_svh       = (const void* const*)up_ptrs_svh.data_ptr();
    desc.down_trellis = (const uint16_t* const*)down_ptrs_trellis.data_ptr();
    desc.down_suh     = (const void* const*)down_ptrs_suh.data_ptr();
    desc.down_svh     = (const void* const*)down_ptrs_svh.data_ptr();

    const size_t req = compute_workspace_bytes(bsz, top_k, 0, hidden_dim, intermediate_dim);
    uint8_t* ws_ptr = get_per_device_workspace(hidden_state.device().index(), req, stream);

    exl3_moe_decode_smallm_raw(
        desc,
        hidden_state.data_ptr(),
        output_state.data_ptr<float>(),
        selected_experts.data_ptr<int64_t>(),
        routing_weights.data_ptr(),
        bsz,
        ws_ptr,
        req,
        stream
    );
}

void exl3_moe_grouped_decode_routed
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& router_gate_t,
    const c10::optional<at::Tensor>& router_bias,
    const float routed_scaling_factor,
    const int routing_act,
    const int top_k,

    const int hidden_dim,
    const int intermediate_dim,
    const int routing_first,

    const int act_function,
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
    const float act_up_limit,
    const c10::optional<at::Tensor>& workspace,
    const c10::optional<at::Tensor>& out_selected_experts,
    const c10::optional<at::Tensor>& out_routing_weights
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(hidden_state.is_cuda() && hidden_state.is_contiguous(), "hidden_state must be contiguous CUDA");
    TORCH_CHECK(output_state.is_cuda() && output_state.is_contiguous(), "output_state must be contiguous CUDA");
    TORCH_CHECK(router_gate_t.is_cuda() && router_gate_t.is_contiguous(), "router_gate_t must be contiguous CUDA");

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_SHAPES_FULL(output_state, hidden_state);
    TORCH_CHECK_DTYPE(router_gate_t, kHalf);
    TORCH_CHECK_DIM(router_gate_t, 2);

    const int bsz = (int)hidden_state.size(0);
    const int num_experts = (int)router_gate_t.size(0);
    const int num_local_experts = (int)up_ptrs_trellis.size(0);
    TORCH_CHECK((int)hidden_state.size(1) == hidden_dim, "hidden_dim mismatch");
    TORCH_CHECK((int)router_gate_t.size(1) == hidden_dim, "router_gate_t hidden_dim mismatch");

    const void* bias_ptr = nullptr;
    if (router_bias.has_value() && router_bias.value().defined())
    {
        const at::Tensor& rb = router_bias.value();
        TORCH_CHECK(rb.is_cuda() && rb.is_contiguous(), "router_bias must be contiguous CUDA");
        TORCH_CHECK_DTYPE(rb, kHalf);
        TORCH_CHECK(rb.numel() == num_experts, "router_bias numel mismatch");
        bias_ptr = rb.data_ptr();
    }

    int64_t* out_sel_ptr = nullptr;
    if (out_selected_experts.has_value() && out_selected_experts.value().defined())
    {
        const at::Tensor& osel = out_selected_experts.value();
        TORCH_CHECK(osel.is_cuda() && osel.is_contiguous(), "out_selected_experts must be contiguous CUDA");
        TORCH_CHECK_DTYPE(osel, kLong);
        TORCH_CHECK(osel.numel() == (int64_t)bsz * top_k, "out_selected_experts numel mismatch");
        out_sel_ptr = osel.data_ptr<int64_t>();
    }

    void* out_w_ptr = nullptr;
    if (out_routing_weights.has_value() && out_routing_weights.value().defined())
    {
        const at::Tensor& ow = out_routing_weights.value();
        TORCH_CHECK(ow.is_cuda() && ow.is_contiguous(), "out_routing_weights must be contiguous CUDA");
        TORCH_CHECK_DTYPE(ow, kHalf);
        TORCH_CHECK(ow.numel() == (int64_t)bsz * top_k, "out_routing_weights numel mismatch");
        out_w_ptr = ow.data_ptr();
    }

    TORCH_CHECK_DIM(up_ptrs_trellis, 1);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, gate_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, up_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, up_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(up_ptrs_trellis, down_ptrs_svh);

    if (bsz == 0 || top_k == 0 || num_local_experts == 0) return;

    Exl3MoeLayerDesc desc{};
    desc.hidden_dim = hidden_dim;
    desc.intermediate_dim = intermediate_dim;
    desc.num_experts = num_experts;
    desc.num_local_experts = num_local_experts;
    desc.routing_first = routing_first;
    desc.top_k = top_k;
    desc.act_function = act_function;
    desc.act_limit = act_limit;
    desc.act_up_limit = act_up_limit;
    desc.router_gate_t = router_gate_t.data_ptr();
    desc.router_e_score_bias = bias_ptr;
    desc.routed_scaling_factor = routed_scaling_factor;
    desc.routing_act = routing_act;
    desc.K_gate = K_gate;
    desc.cb_gate = resolve_codebook(gate_mcg, gate_mul1);
    desc.K_up = K_up;
    desc.cb_up = resolve_codebook(up_mcg, up_mul1);
    desc.K_down = K_down;
    desc.cb_down = resolve_codebook(down_mcg, down_mul1);
    desc.gate_trellis = (const uint16_t* const*)gate_ptrs_trellis.data_ptr();
    desc.gate_suh     = (const void* const*)gate_ptrs_suh.data_ptr();
    desc.gate_svh     = (const void* const*)gate_ptrs_svh.data_ptr();
    desc.up_trellis   = (const uint16_t* const*)up_ptrs_trellis.data_ptr();
    desc.up_suh       = (const void* const*)up_ptrs_suh.data_ptr();
    desc.up_svh       = (const void* const*)up_ptrs_svh.data_ptr();
    desc.down_trellis = (const uint16_t* const*)down_ptrs_trellis.data_ptr();
    desc.down_suh     = (const void* const*)down_ptrs_suh.data_ptr();
    desc.down_svh     = (const void* const*)down_ptrs_svh.data_ptr();

    const size_t req = compute_workspace_bytes(bsz, top_k, num_experts, hidden_dim, intermediate_dim);
    uint8_t* ws_ptr = nullptr;
    size_t ws_bytes = 0;
    if (workspace.has_value() && workspace.value().defined())
    {
        const at::Tensor& w = workspace.value();
        TORCH_CHECK(w.is_cuda() && w.is_contiguous(), "workspace must be contiguous CUDA");
        ws_ptr = reinterpret_cast<uint8_t*>(w.data_ptr());
        ws_bytes = (size_t)w.numel() * (size_t)w.element_size();
    }
    else
    {
        ws_ptr = get_per_device_workspace(hidden_state.device().index(), req, stream);
        ws_bytes = req;
    }

    exl3_moe_decode_routed_raw(
        desc,
        hidden_state.data_ptr(),
        output_state.data_ptr<float>(),
        bsz,
        ws_ptr,
        ws_bytes,
        stream,
        out_sel_ptr,
        out_w_ptr
    );
}

// Routed decode accepts EXL3_MOE_ROUTING_ACT_SOFTMAX (Qwen4)
extern "C" int quantlab_exl3_moe_routing_softmax_abi() { return 1; }
