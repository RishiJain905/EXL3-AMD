// =============================================================================
// Track A.1: Zero-Alloc, HIP-Graph-Capturable C++ 48-Visit Decode Runner
// for Inkling-2-Mini (Inkling2Loop) on AMD RDNA3 (gfx1101, wave32, 64 KB LDS).
// =============================================================================

#include "inkling2_decode_runner.hip.h"

#include "quant/exl3_moe_prefill_rdna.hip.h"
#include "quant/exl3_dq_rdna.hip.h"
#include "rdna_wmma.hip.h"
#include "turbo4_kv_rdna.hip.h"
#include "../quant/hadamard_inner.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#include "util.h"
#include "util.cuh"

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_decode_runner_abi()
{
    return 1;
}

namespace {

static constexpr int MAX_M = 12;
static constexpr int MAX_BLOCKS = 8;
static constexpr int MAX_PAGES = 2048;       // Up to 512K context @ page_size=256
static constexpr int MAX_EXPORTS = 8;
static constexpr int HEAD_DIM = 128;
static constexpr int D_REL = 16;
static constexpr int CONV_K = 4;
static constexpr int STATE_LEN = 3;
static constexpr int SWA_SPLITS = 8;
static constexpr int GLOBAL_SPLITS = 32;
static constexpr int QKV_SPLIT_K = 2;
static constexpr int WO_SPLIT_K = 4;
static constexpr float kHadScale128 = 0.088388347648f;  // 1 / sqrt(128)
static constexpr float LOG2E = 1.4426950408889634074f;
static constexpr float NEG_INF_GUARD = -1e29f;

enum DTypeTag : int {
    DT_F32  = 0,
    DT_F16  = 1,
    DT_BF16 = 2,
};

inline int resolve_dtype_tag(at::ScalarType st, const char* name)
{
    if (st == at::kFloat) return DT_F32;
    if (st == at::kHalf) return DT_F16;
    if (st == at::kBFloat16) return DT_BF16;
    TORCH_CHECK(false, name, ": expected float32, float16, or bfloat16");
}

inline size_t align256(size_t n)
{
    return (n + 255u) & ~size_t(255u);
}

// =============================================================================
// Device primitives: dtype conversion, warp reductions, H128, KV dequant
// =============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t v)
{
    return __uint_as_float((uint32_t)v << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v)
{
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float load_scalar_tag(const void* ptr, int tag, size_t idx)
{
    if (tag == DT_F32) return static_cast<const float*>(ptr)[idx];
    if (tag == DT_F16) return __half2float(static_cast<const half*>(ptr)[idx]);
    return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
}

template <int TAG>
__device__ __forceinline__ float4 load_f4_t(const void* ptr, size_t idx4)
{
    if constexpr (TAG == DT_F32)
    {
        return static_cast<const float4*>(ptr)[idx4];
    }
    else if constexpr (TAG == DT_F16)
    {
        uint2 raw = static_cast<const uint2*>(ptr)[idx4];
        float2 lo = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        float2 hi = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    else
    {
        uint2 raw = static_cast<const uint2*>(ptr)[idx4];
        return make_float4(
            bf16_to_f32((uint16_t)(raw.x & 0xffffu)),
            bf16_to_f32((uint16_t)(raw.x >> 16)),
            bf16_to_f32((uint16_t)(raw.y & 0xffffu)),
            bf16_to_f32((uint16_t)(raw.y >> 16))
        );
    }
}

__device__ __forceinline__ float4 load_f4_tag(const void* ptr, int tag, size_t idx4)
{
    if (tag == DT_F32) return load_f4_t<DT_F32>(ptr, idx4);
    if (tag == DT_F16) return load_f4_t<DT_F16>(ptr, idx4);
    return load_f4_t<DT_BF16>(ptr, idx4);
}

template <int TAG>
__device__ __forceinline__ float round_to_tag(float v)
{
    if constexpr (TAG == DT_F32) return v;
    else if constexpr (TAG == DT_F16) return __half2float(__float2half_rn(v));
    else return bf16_to_f32(f32_to_bf16_rn(v));
}

template <int TAG>
__device__ __forceinline__ float4 round_f4_to_tag(float4 v)
{
    if constexpr (TAG == DT_F32) return v;
    return make_float4(
        round_to_tag<TAG>(v.x),
        round_to_tag<TAG>(v.y),
        round_to_tag<TAG>(v.z),
        round_to_tag<TAG>(v.w)
    );
}

template <int TAG>
__device__ __forceinline__ void load_f8_t(const void* ptr, size_t idx8, float out[8])
{
    if constexpr (TAG == DT_F32)
    {
        const float4* p4 = static_cast<const float4*>(ptr) + idx8 * 2;
        float4 a = p4[0];
        float4 b = p4[1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
    else if constexpr (TAG == DT_F16)
    {
        uint4 raw = static_cast<const uint4*>(ptr)[idx8];
        float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
        out[4] = p2.x; out[5] = p2.y; out[6] = p3.x; out[7] = p3.y;
    }
    else
    {
        uint4 raw = static_cast<const uint4*>(ptr)[idx8];
        out[0] = bf16_to_f32((uint16_t)(raw.x & 0xffffu));
        out[1] = bf16_to_f32((uint16_t)(raw.x >> 16));
        out[2] = bf16_to_f32((uint16_t)(raw.y & 0xffffu));
        out[3] = bf16_to_f32((uint16_t)(raw.y >> 16));
        out[4] = bf16_to_f32((uint16_t)(raw.z & 0xffffu));
        out[5] = bf16_to_f32((uint16_t)(raw.z >> 16));
        out[6] = bf16_to_f32((uint16_t)(raw.w & 0xffffu));
        out[7] = bf16_to_f32((uint16_t)(raw.w >> 16));
    }
}

__device__ __forceinline__ void store_h4(half* ptr, size_t idx4, const float4& v)
{
    uint2 u;
    half2 lo = __floats2half2_rn(v.x, v.y);
    half2 hi = __floats2half2_rn(v.z, v.w);
    u.x = *reinterpret_cast<const uint32_t*>(&lo);
    u.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(ptr)[idx4] = u;
}

__device__ __forceinline__ float warp_reduce_sum(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v)
{
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Warp-local 128-element input Hadamard (blockIdx-independent, exact match to had_hf_r_128_inner)
__device__ __forceinline__ void had128_f16_in_warp(
    const half* __restrict__ in_seg,   // 128 halves
    half* __restrict__ out_seg,        // 128 halves
    const half* __restrict__ suh_seg,  // 128 halves
    int lane
)
{
    const uint2 raw_in = reinterpret_cast<const uint2*>(in_seg)[lane];
    const uint2 raw_sc = reinterpret_cast<const uint2*>(suh_seg)[lane];
    half2 a0 = __hmul2(*reinterpret_cast<const half2*>(&raw_in.x), *reinterpret_cast<const half2*>(&raw_sc.x));
    half2 a1 = __hmul2(*reinterpret_cast<const half2*>(&raw_in.y), *reinterpret_cast<const half2*>(&raw_sc.y));

    const float2 f0 = __half22float2(a0);
    const float2 f1 = __half22float2(a1);
    const float s0 = f0.x + f0.y;
    const float d0 = f0.x - f0.y;
    const float s1 = f1.x + f1.y;
    const float d1 = f1.x - f1.y;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    shuffle_had_f4x32(h0, h1, h2, h3, lane);

    uint2 out_u;
    const half2 o0 = __floats2half2_rn(h0 * kHadScale128, h1 * kHadScale128);
    const half2 o1 = __floats2half2_rn(h2 * kHadScale128, h3 * kHadScale128);
    out_u.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&o1);
    reinterpret_cast<uint2*>(out_seg)[lane] = out_u;
}

// In-register 128-element Hadamard on 4 FP32 values per lane
__device__ __forceinline__ void had128_f32_inplace(
    float& v0, float& v1, float& v2, float& v3, int lane
)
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
    v0 *= kHadScale128;
    v1 *= kHadScale128;
    v2 *= kHadScale128;
    v3 *= kHadScale128;
}

// =============================================================================
// Tiny utility kernels (pure kernel nodes -> 100% HIP-Graph safe)
// =============================================================================

__global__ __launch_bounds__(256)
void copy_f16_kernel(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int n_halves,
    bool clamp_f16
)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_halves >> 2;
    if (tid < n4)
    {
        uint2 v = reinterpret_cast<const uint2*>(src)[tid];
        if (clamp_f16)
        {
            float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
            float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
            a.x = fminf(fmaxf(a.x, -65504.0f), 65504.0f);
            a.y = fminf(fmaxf(a.y, -65504.0f), 65504.0f);
            b.x = fminf(fmaxf(b.x, -65504.0f), 65504.0f);
            b.y = fminf(fmaxf(b.y, -65504.0f), 65504.0f);
            half2 ha = __floats2half2_rn(a.x, a.y);
            half2 hb = __floats2half2_rn(b.x, b.y);
            v.x = *reinterpret_cast<const uint32_t*>(&ha);
            v.y = *reinterpret_cast<const uint32_t*>(&hb);
        }
        reinterpret_cast<uint2*>(dst)[tid] = v;
    }
}

__global__ __launch_bounds__(256)
void copy_f32_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n_floats
)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_floats >> 2;
    if (tid < n4)
        reinterpret_cast<float4*>(dst)[tid] = reinterpret_cast<const float4*>(src)[tid];
}

// =============================================================================
// Kernel 1: RMSNorm (embed_norm, layer-0 attn_norm / qkv_input_norm, msg_gate post-norm)
// =============================================================================

__global__ __launch_bounds__(256)
void rmsnorm_raw_kernel(
    const void* __restrict__ x_ptr,     // [num_br, M, H] (when in_is_batched) or [M, H] (broadcast across Q)
    const void* __restrict__ w_ptr,     // [Q, H] or [H]
    half* __restrict__ out_ptr,         // [Q, M, H]
    int x_tag,
    int w_tag,
    int M,
    int H,
    int Q,
    bool in_per_q,
    bool w_per_q,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int m = blockIdx.x;
    const int q = blockIdx.y;
    if (m >= M || q >= Q) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;
    const size_t x_row4 = ((size_t)(in_per_q ? (q * M + m) : m)) * H4;
    const size_t w_row4 = (size_t)(w_per_q ? q : 0) * H4;
    const size_t o_row4 = ((size_t)q * M + m) * H4;

    __shared__ float s_red[WARPS];
    __shared__ float s_inv;

    float sq = 0.0f;
    for (int c = tid; c < H4; c += THREADS)
    {
        float4 v = load_f4_tag(x_ptr, x_tag, x_row4 + c);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0)
    {
        float tot = (lane < WARPS) ? s_red[lane] : 0.0f;
        tot += __shfl_xor(tot, 4, 32);
        tot += __shfl_xor(tot, 2, 32);
        tot += __shfl_xor(tot, 1, 32);
        if (lane == 0) s_inv = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();

    const float inv = s_inv;
    for (int c = tid; c < H4; c += THREADS)
    {
        float4 v = load_f4_tag(x_ptr, x_tag, x_row4 + c);
        float4 w = load_f4_tag(w_ptr, w_tag, w_row4 + c);
        float4 o;
        o.x = v.x * inv * w.x;
        o.y = v.y * inv * w.y;
        o.z = v.z * inv * w.z;
        o.w = v.w * inv * w.w;
        store_h4(out_ptr, o_row4 + c, o);
    }
}

// =============================================================================
// Kernel 2: Block Attention Residual (+ optional fused RMSNorm -> FP16)
//   Reads blocks[0..num_blocks-1] (FP16, stride block_stride_elems) + partial
//   Writes [Q, M, H] (FP32 if !HAS_NORM, FP16 if HAS_NORM).
// =============================================================================

template <bool HAS_NORM>
__global__ __launch_bounds__(256)
void block_attn_res_raw_kernel(
    const half* __restrict__ blocks_base,  // [MAX_BLOCKS, MAX_M, H] fp16
    const void* __restrict__ partial_ptr,  // [M, H] fp16 or fp32
    const float* __restrict__ query_ptr,   // [Q, H] fp32
    const void* __restrict__ norm_w_ptr,   // [H] or [Q, H] (only if HAS_NORM)
    void* __restrict__ out_ptr,            // [Q, M, H] fp32 (!HAS_NORM) or fp16 (HAS_NORM)
    int partial_tag,
    int norm_w_tag,
    bool norm_w_per_q,
    int num_blocks,
    int block_stride_m,                    // MAX_M
    int M,
    int Q,
    int H,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    constexpr int MAX_S = MAX_BLOCKS + 1;
    constexpr int MAX_Q = 4;

    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;
    const int S = num_blocks + 1;
    const float inv_H = 1.0f / (float)H;
    const float scale = rsqrtf((float)H);

    __shared__ float s_red[WARPS];
    __shared__ float s_inv[MAX_S];
    __shared__ float s_w[MAX_Q][MAX_S];
    __shared__ float s_out_inv;

    // Pass 1: inv_rms for each source s = 0..S-1
    for (int s = 0; s < S; ++s)
    {
        float sq = 0.0f;
        if (s < num_blocks)
        {
            const size_t row4 = ((size_t)s * block_stride_m + m) * H4;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 v = load_f4_t<DT_F16>(blocks_base, row4 + c);
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        else
        {
            const size_t row4 = (size_t)m * H4;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 v = load_f4_tag(partial_ptr, partial_tag, row4 + c);
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0)
        {
            float tot = (lane < WARPS) ? s_red[lane] : 0.0f;
            tot += __shfl_xor(tot, 4, 32);
            tot += __shfl_xor(tot, 2, 32);
            tot += __shfl_xor(tot, 1, 32);
            if (lane == 0) s_inv[s] = rsqrtf(tot * inv_H + eps);
        }
        __syncthreads();
    }

    // Pass 2: logits[q][s] = dot(normed[s], query[q]) * scale
    float logits_local[MAX_Q][MAX_S];
    for (int s = 0; s < S; ++s)
    {
        const float inv_s = s_inv[s];
        float dot_q[MAX_Q];
        #pragma unroll
        for (int q = 0; q < MAX_Q; ++q) dot_q[q] = 0.0f;

        if (s < num_blocks)
        {
            const size_t row4 = ((size_t)s * block_stride_m + m) * H4;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 v = load_f4_t<DT_F16>(blocks_base, row4 + c);
                v.x *= inv_s; v.y *= inv_s; v.z *= inv_s; v.w *= inv_s;
                for (int q = 0; q < Q; ++q)
                {
                    float4 qv = reinterpret_cast<const float4*>(query_ptr)[(size_t)q * H4 + c];
                    dot_q[q] = fmaf(v.x, qv.x, fmaf(v.y, qv.y, fmaf(v.z, qv.z, fmaf(v.w, qv.w, dot_q[q]))));
                }
            }
        }
        else
        {
            const size_t row4 = (size_t)m * H4;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 v = load_f4_tag(partial_ptr, partial_tag, row4 + c);
                v.x *= inv_s; v.y *= inv_s; v.z *= inv_s; v.w *= inv_s;
                for (int q = 0; q < Q; ++q)
                {
                    float4 qv = reinterpret_cast<const float4*>(query_ptr)[(size_t)q * H4 + c];
                    dot_q[q] = fmaf(v.x, qv.x, fmaf(v.y, qv.y, fmaf(v.z, qv.z, fmaf(v.w, qv.w, dot_q[q]))));
                }
            }
        }

        for (int q = 0; q < Q; ++q)
        {
            float d = warp_reduce_sum(dot_q[q]);
            if (lane == 0) s_red[warp] = d;
            __syncthreads();
            if (warp == 0)
            {
                float tot = (lane < WARPS) ? s_red[lane] : 0.0f;
                tot += __shfl_xor(tot, 4, 32);
                tot += __shfl_xor(tot, 2, 32);
                tot += __shfl_xor(tot, 1, 32);
                if (lane == 0) logits_local[q][s] = tot * scale;
            }
            __syncthreads();
        }
    }

    // Softmax over s = 0..S-1 for each q = 0..Q-1 (single thread -> 0 race)
    if (tid == 0)
    {
        for (int q = 0; q < Q; ++q)
        {
            float mx = logits_local[q][0];
            for (int s = 1; s < S; ++s) mx = fmaxf(mx, logits_local[q][s]);
            float sm = 0.0f;
            for (int s = 0; s < S; ++s)
            {
                float e = expf(logits_local[q][s] - mx);
                s_w[q][s] = e;
                sm += e;
            }
            const float inv_sm = 1.0f / sm;
            for (int s = 0; s < S; ++s) s_w[q][s] *= inv_sm;
        }
    }
    __syncthreads();

    // Pass 3: weighted sum (+ optional fused RMSNorm -> FP16)
    for (int q = 0; q < Q; ++q)
    {
        const size_t o_row4 = ((size_t)q * M + m) * H4;
        if constexpr (!HAS_NORM)
        {
            float4* dst4 = static_cast<float4*>(out_ptr) + o_row4;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < S; ++s)
                {
                    const float ws = s_w[q][s] * s_inv[s];
                    float4 v = (s < num_blocks)
                        ? load_f4_t<DT_F16>(blocks_base, ((size_t)s * block_stride_m + m) * H4 + c)
                        : load_f4_tag(partial_ptr, partial_tag, (size_t)m * H4 + c);
                    acc.x = fmaf(ws, v.x, acc.x);
                    acc.y = fmaf(ws, v.y, acc.y);
                    acc.z = fmaf(ws, v.z, acc.z);
                    acc.w = fmaf(ws, v.w, acc.w);
                }
                dst4[c] = acc;
            }
        }
        else
        {
            // Keep up to 4 float4s per thread in registers (covers H <= 4096)
            float4 reg[4];
            float sq = 0.0f;
            int it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int s = 0; s < S; ++s)
                {
                    const float ws = s_w[q][s] * s_inv[s];
                    float4 v = (s < num_blocks)
                        ? load_f4_t<DT_F16>(blocks_base, ((size_t)s * block_stride_m + m) * H4 + c)
                        : load_f4_tag(partial_ptr, partial_tag, (size_t)m * H4 + c);
                    acc.x = fmaf(ws, v.x, acc.x);
                    acc.y = fmaf(ws, v.y, acc.y);
                    acc.z = fmaf(ws, v.z, acc.z);
                    acc.w = fmaf(ws, v.w, acc.w);
                }
                if (it < 4) reg[it] = acc;
                sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
            }
            sq = warp_reduce_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0)
            {
                float tot = (lane < WARPS) ? s_red[lane] : 0.0f;
                tot += __shfl_xor(tot, 4, 32);
                tot += __shfl_xor(tot, 2, 32);
                tot += __shfl_xor(tot, 1, 32);
                if (lane == 0) s_out_inv = rsqrtf(tot * inv_H + eps);
            }
            __syncthreads();

            const float o_inv = s_out_inv;
            const size_t nw_row4 = (size_t)(norm_w_per_q ? q : 0) * H4;
            half* out_h = static_cast<half*>(out_ptr);
            it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 acc;
                if (it < 4)
                {
                    acc = reg[it];
                }
                else
                {
                    acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int s = 0; s < S; ++s)
                    {
                        const float ws = s_w[q][s] * s_inv[s];
                        float4 v = (s < num_blocks)
                            ? load_f4_t<DT_F16>(blocks_base, ((size_t)s * block_stride_m + m) * H4 + c)
                            : load_f4_tag(partial_ptr, partial_tag, (size_t)m * H4 + c);
                        acc.x = fmaf(ws, v.x, acc.x);
                        acc.y = fmaf(ws, v.y, acc.y);
                        acc.z = fmaf(ws, v.z, acc.z);
                        acc.w = fmaf(ws, v.w, acc.w);
                    }
                }
                float4 nw = load_f4_tag(norm_w_ptr, norm_w_tag, nw_row4 + c);
                float4 o;
                o.x = acc.x * o_inv * nw.x;
                o.y = acc.y * o_inv * nw.y;
                o.z = acc.z * o_inv * nw.z;
                o.w = acc.w * o_inv * nw.w;
                store_h4(out_h, o_row4 + c, o);
            }
        }
    }
}

// =============================================================================
// Kernel 3: Rank-R Cross-Pass Message Gate (Batched 1 or 3 branches, M <= 12)
//   Phase 1: g[br, m, r] = down_w[br, r] @ [rms(h), rms(m)]  (64 * num_br WGs)
//   Phase 2: mix[br, m, c] = (1 - tanh(fw @ g)) * h + tanh(gw @ g) * m
//            (ceil(H/32) * num_br WGs, 8-lane coalesced loads, 1x weight read!)
//   Followed by rmsnorm_raw_kernel -> FP16 [num_br, M, H]
// =============================================================================

struct MsgGateRawArgs {
    const void* h_ptr[3];
    const float* m_ptr[3];
    const void* down_w[3];
    const void* forget_w[3];
    const void* gain_w[3];
    int h_tag[3];
};

template <int W_TAG>
__global__ __launch_bounds__(256)
void msg_gate_p1_raw_kernel(
    MsgGateRawArgs args,
    float* __restrict__ g_out,   // [num_br, M, R]
    int M,
    int H,
    int R,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int r = blockIdx.x;
    const int br = blockIdx.y;
    if (r >= R) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;
    const float inv_H = 1.0f / (float)H;

    const void* h_ptr = args.h_ptr[br];
    const int h_tag = args.h_tag[br];
    const float* m_ptr = args.m_ptr[br];
    const void* down_w = args.down_w[br];

    __shared__ float smem_ss[MAX_M][WARPS][2];
    __shared__ float s_inv[MAX_M][2];
    __shared__ float smem_dot[MAX_M][WARPS];

    for (int j = 0; j < M; ++j)
    {
        const size_t off4 = (size_t)j * H4;
        float ssh = 0.0f, ssm = 0.0f;
        for (int c = tid; c < H4; c += THREADS)
        {
            float4 hv = load_f4_tag(h_ptr, h_tag, off4 + c);
            float4 mv = load_f4_t<DT_F32>(m_ptr, off4 + c);
            ssh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ssh))));
            ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
        }
        ssh = warp_reduce_sum(ssh);
        ssm = warp_reduce_sum(ssm);
        if (lane == 0) { smem_ss[j][warp][0] = ssh; smem_ss[j][warp][1] = ssm; }
    }
    __syncthreads();

    if (tid < M)
    {
        float th = 0.0f, tm = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w)
        {
            th += smem_ss[tid][w][0];
            tm += smem_ss[tid][w][1];
        }
        s_inv[tid][0] = rsqrtf(th * inv_H + eps);
        s_inv[tid][1] = rsqrtf(tm * inv_H + eps);
    }
    __syncthreads();

    const size_t w_row4 = (size_t)r * (2 * H4);
    float acc[MAX_M];
    #pragma unroll
    for (int j = 0; j < MAX_M; ++j) acc[j] = 0.0f;

    for (int c = tid; c < H4; c += THREADS)
    {
        float4 wh = load_f4_t<W_TAG>(down_w, w_row4 + c);
        float4 wm = load_f4_t<W_TAG>(down_w, w_row4 + H4 + c);
        for (int j = 0; j < M; ++j)
        {
            const float inv_h = s_inv[j][0];
            const float inv_m = s_inv[j][1];
            const size_t off4 = (size_t)j * H4 + c;
            float4 hv = load_f4_tag(h_ptr, h_tag, off4);
            hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
            hv = round_f4_to_tag<W_TAG>(hv);

            float4 mv = load_f4_t<DT_F32>(m_ptr, off4);
            mv.x *= inv_m; mv.y *= inv_m; mv.z *= inv_m; mv.w *= inv_m;
            mv = round_f4_to_tag<W_TAG>(mv);

            float d = acc[j];
            d = fmaf(hv.x, wh.x, fmaf(hv.y, wh.y, fmaf(hv.z, wh.z, fmaf(hv.w, wh.w, d))));
            d = fmaf(mv.x, wm.x, fmaf(mv.y, wm.y, fmaf(mv.z, wm.z, fmaf(mv.w, wm.w, d))));
            acc[j] = d;
        }
    }

    for (int j = 0; j < M; ++j)
    {
        float d = warp_reduce_sum(acc[j]);
        if (lane == 0) smem_dot[j][warp] = d;
    }
    __syncthreads();

    if (tid < M)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += smem_dot[tid][w];
        g_out[((size_t)br * M + tid) * R + r] = tot;
    }
}

// Phase 2: 32 channels/WG (8 lanes per channel, coalesced 128-bit weight loads, 1x weight read over M=1..12)
template <int W_TAG>
__global__ __launch_bounds__(256)
void msg_gate_p2_raw_kernel(
    MsgGateRawArgs args,
    const float* __restrict__ g_in,  // [num_br, M, R]
    float* __restrict__ mix_out,     // [num_br, M, H]
    int M,
    int H,
    int R
)
{
    const int br = blockIdx.y;
    const int tid = threadIdx.x;
    const int sub = tid & 7;         // 0..7 along R (8 elems/lane -> 64)
    const int ch_in_blk = tid >> 3;  // 0..31 channels per WG
    const int c = blockIdx.x * 32 + ch_in_blk;

    __shared__ float sh_g[MAX_M][128];
    const float* g_br = g_in + (size_t)br * M * R;
    for (int idx = tid; idx < M * R; idx += 256)
    {
        const int j = idx / R;
        const int r = idx - j * R;
        sh_g[j][r] = g_br[idx];
    }
    __syncthreads();

    if (c >= H) return;

    const void* fw_ptr = args.forget_w[br];
    const void* gw_ptr = args.gain_w[br];
    const void* h_ptr = args.h_ptr[br];
    const int h_tag = args.h_tag[br];
    const float* m_ptr = args.m_ptr[br];

    const int R8 = R >> 3;
    float fg_acc[MAX_M];
    float gg_acc[MAX_M];
    #pragma unroll
    for (int j = 0; j < MAX_M; ++j) { fg_acc[j] = 0.0f; gg_acc[j] = 0.0f; }

    for (int r8 = sub; r8 < R8; r8 += 8)
    {
        const size_t w_idx8 = (size_t)c * R8 + r8;
        float fw8[8], gw8[8];
        load_f8_t<W_TAG>(fw_ptr, w_idx8, fw8);
        load_f8_t<W_TAG>(gw_ptr, w_idx8, gw8);
        const int r_base = r8 << 3;
        for (int j = 0; j < M; ++j)
        {
            float fa = fg_acc[j];
            float ga = gg_acc[j];
            #pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                const float gv = sh_g[j][r_base + k];
                fa = fmaf(fw8[k], gv, fa);
                ga = fmaf(gw8[k], gv, ga);
            }
            fg_acc[j] = fa;
            gg_acc[j] = ga;
        }
    }

    for (int j = 0; j < M; ++j)
    {
        float fg = subwarp8_reduce_sum(fg_acc[j]);
        float gg = subwarp8_reduce_sum(gg_acc[j]);
        if (sub == 0)
        {
            const float hv = load_scalar_tag(h_ptr, h_tag, (size_t)j * H + c);
            const float mv = m_ptr[(size_t)j * H + c];
            const float out_v = fmaf(1.0f - tanhf(fg), hv, tanhf(gg) * mv);
            mix_out[((size_t)br * M + j) * H + c] = out_v;
        }
    }
}

inline void launch_msg_gate_p1(
    const MsgGateRawArgs& args,
    float* g_out,
    int num_br, int M, int H, int R, float eps, int w_tag, hipStream_t stream
)
{
    dim3 grid(R, num_br);
    dim3 block(256);
    if (w_tag == DT_BF16)
        hipLaunchKernelGGL((msg_gate_p1_raw_kernel<DT_BF16>), grid, block, 0, stream, args, g_out, M, H, R, eps);
    else if (w_tag == DT_F16)
        hipLaunchKernelGGL((msg_gate_p1_raw_kernel<DT_F16>), grid, block, 0, stream, args, g_out, M, H, R, eps);
    else
        hipLaunchKernelGGL((msg_gate_p1_raw_kernel<DT_F32>), grid, block, 0, stream, args, g_out, M, H, R, eps);
}

inline void launch_msg_gate_p2(
    const MsgGateRawArgs& args,
    const float* g_in,
    float* mix_out,
    int num_br, int M, int H, int R, int w_tag, hipStream_t stream
)
{
    dim3 grid((H + 31) / 32, num_br);
    dim3 block(256);
    if (w_tag == DT_BF16)
        hipLaunchKernelGGL((msg_gate_p2_raw_kernel<DT_BF16>), grid, block, 0, stream, args, g_in, mix_out, M, H, R);
    else if (w_tag == DT_F16)
        hipLaunchKernelGGL((msg_gate_p2_raw_kernel<DT_F16>), grid, block, 0, stream, args, g_in, mix_out, M, H, R);
    else
        hipLaunchKernelGGL((msg_gate_p2_raw_kernel<DT_F32>), grid, block, 0, stream, args, g_in, mix_out, M, H, R);
}

// =============================================================================
// Kernel 4: Fused 5-Matrix Input Hadamard + attn_sink_proj (1 launch/visit)
// =============================================================================

struct HadInSinkArgs {
    const half* in_ptrs[5];     // [M, H] (wq, gate, wr -> q_in; wk -> k_in; wv -> v_in)
    const half* suh_ptrs[5];    // [H]
    half* out_ptrs[5];          // [M, H]
};

__global__ __launch_bounds__(128)
void multi_had_in_and_sink_kernel(
    HadInSinkArgs args,
    const half* __restrict__ q_in,        // [M, H]
    const half* __restrict__ sink_w_t,    // [n_q, H] fp16
    const half* __restrict__ sink_bias,   // [n_q] fp16 or nullptr
    float* __restrict__ sinks_out,        // [M, n_q] fp32
    int M,
    int H,
    int n_q
)
{
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int k_segs = H >> 7;
    const int total_had_warps = 5 * M * k_segs;

    if (g_warp < total_had_warps)
    {
        const int p = g_warp / (M * k_segs);
        const int rem = g_warp - p * (M * k_segs);
        const int m = rem / k_segs;
        const int seg = rem - m * k_segs;
        const size_t off = (size_t)m * H + (size_t)seg * 128;
        had128_f16_in_warp(args.in_ptrs[p] + off, args.out_ptrs[p] + off, args.suh_ptrs[p] + seg * 128, lane);
    }
    else
    {
        const int s_idx = g_warp - total_had_warps;
        if (s_idx >= M * n_q) return;
        const int m = s_idx / n_q;
        const int h = s_idx - m * n_q;
        const half2* x2 = reinterpret_cast<const half2*>(q_in + (size_t)m * H);
        const half2* w2 = reinterpret_cast<const half2*>(sink_w_t + (size_t)h * H);
        const int H2 = H >> 1;
        float acc = 0.0f;
        for (int i = lane; i < H2; i += 32)
            acc = __builtin_amdgcn_fdot2(x2[i], w2[i], acc, false);
        acc = warp_reduce_sum(acc);
        if (lane == 0)
        {
            if (sink_bias != nullptr) acc += __half2float(sink_bias[h]);
            sinks_out[(size_t)m * n_q + h] = acc;
        }
    }
}

// =============================================================================
// Kernel 5: Unified Multi-Matrix Barrier-Free EXL3 Split-K Dot + HadOut Reduce
//   Handles 1..5 EXL3 projections sharing (K, cb) in ONE launch (64 cols/WG,
//   4 warps/WG, 0 LDS, dequantizes each 16x16 trellis tile ONCE across M=1..12).
// =============================================================================

struct MultiExl3Args {
    const half* A_ptrs[5];      // [M, size_k]
    const uint16_t* B_ptrs[5];  // trellis
    const half* svh_ptrs[5];    // [N_i]
    half* out_ptrs[5];          // [M, N_i] (unused for wo_ud which fuses sconv)
    int col_off[6];             // prefix sum of N_i (each N_i % 128 == 0)
    int num_mats;
};

template <int M_CAP, int BITS, int CB>
__global__
__launch_bounds__(128)
__attribute__((amdgpu_flat_work_group_size(128, 128)))
void exl3_multi_dot_splitk_kernel(
    MultiExl3Args args,
    float* __restrict__ partial_out,   // [split_k, M, total_N]
    int M,
    int size_k,
    int split_k
)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int split_id = blockIdx.y;
    const int global_col0 = blockIdx.x * 64;
    const int total_N = args.col_off[args.num_mats];
    if (global_col0 >= total_N) return;

    int mat = 0;
    #pragma unroll
    for (int p = 0; p < 5; ++p)
    {
        if (p < args.num_mats && global_col0 >= args.col_off[p] && global_col0 < args.col_off[p + 1])
            mat = p;
    }

    const int mat_n = args.col_off[mat + 1] - args.col_off[mat];
    const int local_col0 = global_col0 - args.col_off[mat];
    const int n_tiles = mat_n >> 4;
    const int tile_n = (local_col0 >> 4) + warp_id;

    const half* A_base = args.A_ptrs[mat];
    const uint16_t* B = args.B_ptrs[mat];

    const int total_k_tiles = size_k >> 4;
    const int kt_per_split = (total_k_tiles + split_k - 1) / split_k;
    const int kb_begin = split_id * kt_per_split;
    const int kb_end = min(kb_begin + kt_per_split, total_k_tiles);

    constexpr int tile_elements = 16 * BITS;
    const int r0 = (lane & 3) * 2;
    const int half2_off0 = r0 >> 1;
    const int half2_off8 = half2_off0 + 4;

    float accA[M_CAP];
    float accB[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) { accA[m] = 0.0f; accB[m] = 0.0f; }

    #pragma clang loop unroll_count((M_CAP <= 4 && ((BITS >= 3 && BITS <= 6) || BITS == 8)) ? 2 : 1)
    for (int k_tile = kb_begin; k_tile < kb_end; ++k_tile)
    {
        const uint32_t* b_ptr = reinterpret_cast<const uint32_t*>(
            B + ((size_t)k_tile * n_tiles + tile_n) * tile_elements
        );
        FragB frag0, frag1;
        dq_dispatch<BITS, CB>(b_ptr, lane << 3, frag0, frag1);

        #pragma unroll
        for (int m = 0; m < M_CAP; ++m)
        {
            const int ms = (m < M) ? m : 0;
            const half2* a2 = reinterpret_cast<const half2*>(A_base + (size_t)ms * size_k + k_tile * 16);
            const half2 a01 = a2[half2_off0];
            const half2 a89 = a2[half2_off8];
            accA[m] = __builtin_amdgcn_fdot2(a01, frag0[0], accA[m], false);
            accA[m] = __builtin_amdgcn_fdot2(a89, frag0[1], accA[m], false);
            accB[m] = __builtin_amdgcn_fdot2(a01, frag1[0], accB[m], false);
            accB[m] = __builtin_amdgcn_fdot2(a89, frag1[1], accB[m], false);
        }
    }

    const int src_lane = (lane & 7) * 4;
    const bool take_b = (lane & 8) != 0;
    const int out_col = global_col0 + (warp_id << 4) + lane;

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        float a = accA[m];
        float b = accB[m];
        a += __shfl_xor(a, 1, 32);
        a += __shfl_xor(a, 2, 32);
        b += __shfl_xor(b, 1, 32);
        b += __shfl_xor(b, 2, 32);
        const float vA = __shfl(a, src_lane, 32);
        const float vB = __shfl(b, src_lane, 32);
        if (lane < 16 && m < M)
            partial_out[((size_t)split_id * M + m) * total_N + out_col] = take_b ? vB : vA;
    }
}

template <int M_CAP, int CB>
inline void dispatch_exl3_dot_bits(
    const MultiExl3Args& args, float* partial_out,
    int M, int size_k, int split_k, int bits, dim3 grid, hipStream_t stream
)
{
    dim3 block(128);
    switch (bits)
    {
        case 2: hipLaunchKernelGGL((exl3_multi_dot_splitk_kernel<M_CAP, 2, CB>), grid, block, 0, stream, args, partial_out, M, size_k, split_k); break;
        case 3: hipLaunchKernelGGL((exl3_multi_dot_splitk_kernel<M_CAP, 3, CB>), grid, block, 0, stream, args, partial_out, M, size_k, split_k); break;
        case 4: hipLaunchKernelGGL((exl3_multi_dot_splitk_kernel<M_CAP, 4, CB>), grid, block, 0, stream, args, partial_out, M, size_k, split_k); break;
        case 5: hipLaunchKernelGGL((exl3_multi_dot_splitk_kernel<M_CAP, 5, CB>), grid, block, 0, stream, args, partial_out, M, size_k, split_k); break;
        case 6: hipLaunchKernelGGL((exl3_multi_dot_splitk_kernel<M_CAP, 6, CB>), grid, block, 0, stream, args, partial_out, M, size_k, split_k); break;
        case 8: hipLaunchKernelGGL((exl3_multi_dot_splitk_kernel<M_CAP, 8, CB>), grid, block, 0, stream, args, partial_out, M, size_k, split_k); break;
        default: TORCH_CHECK(false, "Inkling2DecodeRunner: unsupported EXL3 bitwidth ", bits);
    }
}

template <int M_CAP>
inline void dispatch_exl3_dot_cb(
    const MultiExl3Args& args, float* partial_out,
    int M, int size_k, int split_k, int bits, int cb, dim3 grid, hipStream_t stream
)
{
    if (cb == 2)      dispatch_exl3_dot_bits<M_CAP, 2>(args, partial_out, M, size_k, split_k, bits, grid, stream);
    else if (cb == 1) dispatch_exl3_dot_bits<M_CAP, 1>(args, partial_out, M, size_k, split_k, bits, grid, stream);
    else              dispatch_exl3_dot_bits<M_CAP, 0>(args, partial_out, M, size_k, split_k, bits, grid, stream);
}

inline void launch_exl3_multi_dot_splitk(
    const MultiExl3Args& args, float* partial_out,
    int M, int size_k, int split_k, int bits, int cb, hipStream_t stream
)
{
    const int total_N = args.col_off[args.num_mats];
    dim3 grid(total_N / 64, split_k);
    if (M == 1)      dispatch_exl3_dot_cb<1>(args, partial_out, M, size_k, split_k, bits, cb, grid, stream);
    else if (M <= 4) dispatch_exl3_dot_cb<4>(args, partial_out, M, size_k, split_k, bits, cb, grid, stream);
    else if (M <= 6) dispatch_exl3_dot_cb<6>(args, partial_out, M, size_k, split_k, bits, cb, grid, stream);
    else if (M <= 8) dispatch_exl3_dot_cb<8>(args, partial_out, M, size_k, split_k, bits, cb, grid, stream);
    else             dispatch_exl3_dot_cb<12>(args, partial_out, M, size_k, split_k, bits, cb, grid, stream);
}

// Reduces partial_out [split_k, M, total_N] -> had_128 + svh (FP16) -> scatters into args.out_ptrs[0..num_mats-1]
__global__ __launch_bounds__(128)
void exl3_multi_had_out_reduce_kernel(
    MultiExl3Args args,
    const float* __restrict__ partial_out,
    int M,
    int split_k
)
{
    const int g_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_N = args.col_off[args.num_mats];
    const int n_segs = total_N >> 7;
    if (g_warp >= M * n_segs) return;

    const int m = g_warp / n_segs;
    const int seg = g_warp - m * n_segs;
    const int global_col0 = seg << 7;

    int mat = 0;
    #pragma unroll
    for (int p = 0; p < 5; ++p)
    {
        if (p < args.num_mats && global_col0 >= args.col_off[p] && global_col0 < args.col_off[p + 1])
            mat = p;
    }

    const int mat_n = args.col_off[mat + 1] - args.col_off[mat];
    const int local_col0 = global_col0 - args.col_off[mat];

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s)
    {
        const float4* src4 = reinterpret_cast<const float4*>(
            partial_out + ((size_t)s * M + m) * total_N + global_col0
        );
        const float4 v = src4[lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    had128_f32_inplace(sum.x, sum.y, sum.z, sum.w, lane);

    const uint2 sc_raw = reinterpret_cast<const uint2*>(args.svh_ptrs[mat] + local_col0)[lane];
    half2 o0 = __hmul2(__floats2half2_rn(sum.x, sum.y), *reinterpret_cast<const half2*>(&sc_raw.x));
    half2 o1 = __hmul2(__floats2half2_rn(sum.z, sum.w), *reinterpret_cast<const half2*>(&sc_raw.y));
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&o0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&o1);
    reinterpret_cast<uint2*>(args.out_ptrs[mat] + (size_t)m * mat_n + local_col0)[lane] = out_u;
}

// =============================================================================
// Kernel 6: Local K/V static sconv + K L2-clip + V RMSNorm (+ fused SWA Ring append!)
//   1 warp per (is_v, kv_head) = 16 warps (4 elements/lane = 128 dims).
//   - IS_TREE=false: updates conv_k/conv_v (incl. save_history) AND writes k_ring/v_ring directly!
//   - IS_TREE=true : read-only on conv_k/conv_v, uses tree_sconv_parents, writes k_norm/v_norm!
// =============================================================================

template <bool IS_TREE>
__global__ __launch_bounds__(32)
void local_kv_sconv_norm_append_kernel(
    const half* __restrict__ k_raw,
    const half* __restrict__ v_raw,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    float* __restrict__ conv_k,
    float* __restrict__ conv_v,
    half* __restrict__ k_ring,          // [max_bsz, ring_size, n_kv, 128]
    half* __restrict__ v_ring,
    half* __restrict__ k_norm_out,      // [M, n_kv, 128] (written if IS_TREE or k_norm_out!=nullptr)
    half* __restrict__ v_norm_out,
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_tree_sconv_parents,  // [M, 3] if IS_TREE
    int M,
    int n_kv,
    int hist_len_k,
    int hist_len_v,
    int ring_size,
    bool save_history,
    float inv_scale,
    float qk_l2_clip,
    float rms_eps
)
{
    const int lane = threadIdx.x;  // 0..31
    const int h_idx = blockIdx.x;  // 0 .. 2*n_kv - 1
    if (h_idx >= 2 * n_kv) return;

    const bool is_v = (h_idx >= n_kv);
    const int h = is_v ? (h_idx - n_kv) : h_idx;
    const int C = n_kv * HEAD_DIM;
    const int c_head = h * HEAD_DIM;
    const int slot = *d_slot;
    const int seq0 = *d_seqlen;
    const int ring_mask = ring_size - 1;
    const float inv_D = 1.0f / (float)HEAD_DIM;

    const half* x_ptr = is_v ? v_raw : k_raw;
    const float* w_ptr = is_v ? v_w : k_w;
    float* conv_buf = is_v ? conv_v : conv_k;
    half* ring_ptr = is_v ? v_ring : k_ring;
    half* norm_out = is_v ? v_norm_out : k_norm_out;
    const int hist_len = is_v ? hist_len_v : hist_len_k;
    const size_t slot_c_base = (size_t)slot * C + c_head;

    float w[4][CONV_K];
    #pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        const int d = lane + (e << 5);
        const int c = c_head + d;
        #pragma unroll
        for (int j = 0; j < CONV_K; ++j)
            w[e][j] = w_ptr[(size_t)c * CONV_K + j];
    }

    if constexpr (!IS_TREE)
    {
        const bool do_hist = save_history && (M > 1) && (hist_len >= STATE_LEN + M - 1);
        const int hist_start = do_hist ? (hist_len - (STATE_LEN + M - 1)) : 0;

        float win[4][CONV_K];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = lane + (e << 5);
            const size_t buf_base = (slot_c_base + d) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                win[e][j] = conv_buf[buf_base + j];
            if (do_hist)
            {
                #pragma unroll
                for (int j = 1; j < STATE_LEN; ++j)
                {
                    int pos = hist_start + (j - 1);
                    if (pos >= STATE_LEN) conv_buf[buf_base + pos] = win[e][j];
                }
            }
        }

        for (int m = 0; m < M; ++m)
        {
            const size_t in_base = (size_t)m * C + c_head;
            const int ring_pos = (seq0 + m) & ring_mask;
            const size_t ring_base = (((size_t)slot * ring_size + ring_pos) * n_kv + h) * HEAD_DIM;
            float y_val[4];
            float sq = 0.0f;

            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                const float xt = __half2float(x_ptr[in_base + d]);
                win[e][STATE_LEN] = xt;
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < CONV_K; ++j)
                    acc = fmaf(win[e][j], w[e][j], acc);
                const float y = (acc + xt) * inv_scale;
                y_val[e] = y;
                sq = fmaf(y, y, sq);

                if (do_hist)
                {
                    int pos = hist_start + (STATE_LEN - 1) + m;
                    if (pos >= STATE_LEN) conv_buf[(slot_c_base + d) * hist_len + pos] = xt;
                }
                #pragma unroll
                for (int j = 0; j < STATE_LEN; ++j)
                    win[e][j] = win[e][j + 1];
            }

            sq = warp_reduce_sum(sq);
            const float factor = is_v
                ? rsqrtf(sq * inv_D + rms_eps)
                : fminf(qk_l2_clip / (sqrtf(sq) + 1e-6f), 1.0f);

            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                const half hv = __float2half_rn(y_val[e] * factor);
                ring_ptr[ring_base + d] = hv;
            }
        }

        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = lane + (e << 5);
            const size_t buf_base = (slot_c_base + d) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                conv_buf[buf_base + j] = win[e][j];
        }
    }
    else
    {
        // Tree mode: 100% read-only on conv_buf & ring; stage all M raw values in 6 KB LDS
        __shared__ float sh_x[MAX_M][HEAD_DIM];
        float pre[4][STATE_LEN];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = lane + (e << 5);
            const size_t buf_base = (slot_c_base + d) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                pre[e][j] = conv_buf[buf_base + j];
            for (int m = 0; m < M; ++m)
                sh_x[m][d] = __half2float(x_ptr[(size_t)m * C + c_head + d]);
        }
        __syncwarp();

        for (int m = 0; m < M; ++m)
        {
            const int p1 = d_tree_sconv_parents[m * 3 + 0];  // lag 1 -> w[2]
            const int p2 = d_tree_sconv_parents[m * 3 + 1];  // lag 2 -> w[1]
            const int p3 = d_tree_sconv_parents[m * 3 + 2];  // lag 3 -> w[0]

            float y_val[4];
            float sq = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                const float x0 = sh_x[m][d];
                const float x1 = (p1 >= 0) ? sh_x[p1][d] : pre[e][STATE_LEN + p1];
                const float x2 = (p2 >= 0) ? sh_x[p2][d] : pre[e][STATE_LEN + p2];
                const float x3 = (p3 >= 0) ? sh_x[p3][d] : pre[e][STATE_LEN + p3];
                float acc = fmaf(x3, w[e][0], fmaf(x2, w[e][1], fmaf(x1, w[e][2], x0 * w[e][3])));
                const float y = (acc + x0) * inv_scale;
                y_val[e] = y;
                sq = fmaf(y, y, sq);
            }

            sq = warp_reduce_sum(sq);
            const float factor = is_v
                ? rsqrtf(sq * inv_D + rms_eps)
                : fminf(qk_l2_clip / (sqrtf(sq) + 1e-6f), 1.0f);

            const size_t out_base = (size_t)m * C + c_head;
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                norm_out[out_base + d] = __float2half_rn(y_val[e] * factor);
            }
        }
    }
}

// =============================================================================
// Kernel 7: Global Dynamic K/V weight_proj + Fused dynamic sconv + K L2-clip + V RMSNorm
// =============================================================================

template <int W_TAG>
__global__ __launch_bounds__(256)
void global_dyn_wproj_kernel(
    const half* __restrict__ k_in,     // [M, H]
    const half* __restrict__ v_in,     // [M, H]
    const void* __restrict__ k_wproj,  // [n_kv*4, H]
    const void* __restrict__ v_wproj,  // [n_kv*4, H]
    float* __restrict__ dyn_w_out,     // [2, M, n_kv*4]
    int M,
    int H,
    int out_dim                        // n_kv * 4 = 32
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int o = blockIdx.x;
    const int is_v = blockIdx.y;
    if (o >= out_dim) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;

    const half* x_ptr = is_v ? v_in : k_in;
    const void* w_ptr = is_v ? v_wproj : k_wproj;

    __shared__ float smem[MAX_M][WARPS];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const size_t w_row4 = (size_t)o * H4;
    for (int c = tid; c < H4; c += THREADS)
    {
        float4 wv = load_f4_t<W_TAG>(w_ptr, w_row4 + c);
        for (int m = 0; m < M; ++m)
        {
            float4 xv = load_f4_t<DT_F16>(x_ptr, (size_t)m * H4 + c);
            xv = round_f4_to_tag<W_TAG>(xv);
            acc[m] = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc[m]))));
        }
    }

    for (int m = 0; m < M; ++m)
    {
        float d = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][warp] = d;
    }
    __syncthreads();

    if (tid < M)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += smem[tid][w];
        dyn_w_out[((size_t)is_v * M + tid) * out_dim + o] = tot;
    }
}

template <bool IS_TREE>
__global__ __launch_bounds__(32)
void global_dyn_kv_sconv_norm_kernel(
    const half* __restrict__ k_raw,
    const half* __restrict__ v_raw,
    const float* __restrict__ dyn_w,          // [2, M, n_kv, 4]
    const float* __restrict__ k_static_hdk,   // [n_kv*128, 4] (lag order: lag 0..3)
    const float* __restrict__ v_static_hdk,
    float* __restrict__ conv_k,
    float* __restrict__ conv_v,
    half* __restrict__ k_norm_out,            // [M, n_kv, 128]
    half* __restrict__ v_norm_out,
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_tree_sconv_parents,
    int M,
    int n_kv,
    int hist_len_k,
    int hist_len_v,
    bool save_history,
    float inv_scale,
    float qk_l2_clip,
    float rms_eps
)
{
    const int lane = threadIdx.x;
    const int h_idx = blockIdx.x;
    if (h_idx >= 2 * n_kv) return;

    const bool is_v = (h_idx >= n_kv);
    const int h = is_v ? (h_idx - n_kv) : h_idx;
    const int C = n_kv * HEAD_DIM;
    const int c_head = h * HEAD_DIM;
    const int slot = *d_slot;
    const float inv_D = 1.0f / (float)HEAD_DIM;

    const half* x_ptr = is_v ? v_raw : k_raw;
    const float* sw_ptr = is_v ? v_static_hdk : k_static_hdk;
    float* conv_buf = is_v ? conv_v : conv_k;
    half* norm_out = is_v ? v_norm_out : k_norm_out;
    const int hist_len = is_v ? hist_len_v : hist_len_k;
    const size_t slot_c_base = (size_t)slot * C + c_head;
    const float* dw_side = dyn_w + (size_t)(is_v ? 1 : 0) * M * n_kv * CONV_K;

    float sw[4][CONV_K];
    #pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        const int d = lane + (e << 5);
        const int c = c_head + d;
        #pragma unroll
        for (int lag = 0; lag < CONV_K; ++lag)
            sw[e][lag] = sw_ptr[(size_t)c * CONV_K + lag];
    }

    if constexpr (!IS_TREE)
    {
        const bool do_hist = save_history && (M > 1) && (hist_len >= STATE_LEN + M - 1);
        const int hist_start = do_hist ? (hist_len - (STATE_LEN + M - 1)) : 0;

        float win[4][CONV_K];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = lane + (e << 5);
            const size_t buf_base = (slot_c_base + d) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                win[e][j] = conv_buf[buf_base + j];
            if (do_hist)
            {
                #pragma unroll
                for (int j = 1; j < STATE_LEN; ++j)
                {
                    int pos = hist_start + (j - 1);
                    if (pos >= STATE_LEN) conv_buf[buf_base + pos] = win[e][j];
                }
            }
        }

        for (int m = 0; m < M; ++m)
        {
            const size_t base = (size_t)m * C + c_head;
            const float* dw = dw_side + ((size_t)m * n_kv + h) * CONV_K;
            const float dw0 = dw[0], dw1 = dw[1], dw2 = dw[2], dw3 = dw[3];
            float y_val[4];
            float sq = 0.0f;

            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                const float xt = __half2float(x_ptr[base + d]);
                win[e][STATE_LEN] = xt;
                float acc = 0.0f;
                acc = fmaf(win[e][3], sw[e][0] + dw0, acc);
                acc = fmaf(win[e][2], sw[e][1] + dw1, acc);
                acc = fmaf(win[e][1], sw[e][2] + dw2, acc);
                acc = fmaf(win[e][0], sw[e][3] + dw3, acc);
                const float y = (acc + xt) * inv_scale;
                y_val[e] = y;
                sq = fmaf(y, y, sq);

                if (do_hist)
                {
                    int pos = hist_start + (STATE_LEN - 1) + m;
                    if (pos >= STATE_LEN) conv_buf[(slot_c_base + d) * hist_len + pos] = xt;
                }
                #pragma unroll
                for (int j = 0; j < STATE_LEN; ++j)
                    win[e][j] = win[e][j + 1];
            }

            sq = warp_reduce_sum(sq);
            const float factor = is_v
                ? rsqrtf(sq * inv_D + rms_eps)
                : fminf(qk_l2_clip / (sqrtf(sq) + 1e-6f), 1.0f);

            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                norm_out[base + d] = __float2half_rn(y_val[e] * factor);
            }
        }

        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = lane + (e << 5);
            const size_t buf_base = (slot_c_base + d) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                conv_buf[buf_base + j] = win[e][j];
        }
    }
    else
    {
        __shared__ float sh_x[MAX_M][HEAD_DIM];
        float pre[4][STATE_LEN];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = lane + (e << 5);
            const size_t buf_base = (slot_c_base + d) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                pre[e][j] = conv_buf[buf_base + j];
            for (int m = 0; m < M; ++m)
                sh_x[m][d] = __half2float(x_ptr[(size_t)m * C + c_head + d]);
        }
        __syncwarp();

        for (int m = 0; m < M; ++m)
        {
            const int p1 = d_tree_sconv_parents[m * 3 + 0];  // lag 1
            const int p2 = d_tree_sconv_parents[m * 3 + 1];  // lag 2
            const int p3 = d_tree_sconv_parents[m * 3 + 2];  // lag 3
            const float* dw = dw_side + ((size_t)m * n_kv + h) * CONV_K;
            const float dw0 = dw[0], dw1 = dw[1], dw2 = dw[2], dw3 = dw[3];

            float y_val[4];
            float sq = 0.0f;
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                const float x0 = sh_x[m][d];
                const float x1 = (p1 >= 0) ? sh_x[p1][d] : pre[e][STATE_LEN + p1];
                const float x2 = (p2 >= 0) ? sh_x[p2][d] : pre[e][STATE_LEN + p2];
                const float x3 = (p3 >= 0) ? sh_x[p3][d] : pre[e][STATE_LEN + p3];
                float acc = fmaf(x0, sw[e][0] + dw0,
                            fmaf(x1, sw[e][1] + dw1,
                            fmaf(x2, sw[e][2] + dw2,
                                 x3 * (sw[e][3] + dw3))));
                const float y = (acc + x0) * inv_scale;
                y_val[e] = y;
                sq = fmaf(y, y, sq);
            }

            sq = warp_reduce_sum(sq);
            const float factor = is_v
                ? rsqrtf(sq * inv_D + rms_eps)
                : fminf(qk_l2_clip / (sqrtf(sq) + 1e-6f), 1.0f);

            const size_t base = (size_t)m * C + c_head;
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = lane + (e << 5);
                norm_out[base + d] = __float2half_rn(y_val[e] * factor);
            }
        }
    }
}

// =============================================================================
// Kernel 8: Paired Q + R L2-clip (+ on-the-fly global log-scale tau from *d_seqlen)
// =============================================================================

template <bool IS_GLOBAL, bool IS_TREE>
__global__ __launch_bounds__(32)
void qr_l2_clip_raw_kernel(
    const half* __restrict__ q_raw,       // [M, n_q, 128]
    const half* __restrict__ r_raw,       // [M, n_q, 16]
    const float* __restrict__ q_scale,    // [n_q, 128] fp32
    const float* __restrict__ rel_scale,  // [n_q, 16] fp32
    half* __restrict__ q_out,             // [M, n_q, 128]
    half* __restrict__ r_out,             // [M, n_q, 16]
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_tree_depths,
    int M,
    int n_q,
    float q_thr,
    float r_thr,
    int n_floor,
    float alpha
)
{
    const int idx = blockIdx.x;  // 0 .. M * n_q - 1
    if (idx >= M * n_q) return;
    const int lane = threadIdx.x;
    const int m = idx / n_q;
    const int qh = idx - m * n_q;

    float tau = 1.0f;
    if constexpr (IS_GLOBAL)
    {
        const int depth = IS_TREE ? d_tree_depths[m] : m;
        const int pos = (*d_seqlen) + depth;
        const float ratio = fmaxf((float)(pos + 1) / (float)n_floor, 1.0f);
        tau = 1.0f + alpha * logf(ratio);
    }

    // Q (128 dims -> 4 contiguous elements per lane -> matches had32/attention layout!)
    const size_t q_base = (size_t)idx * HEAD_DIM;
    const uint2 q_u = reinterpret_cast<const uint2*>(q_raw + q_base)[lane];
    const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&q_u.x));
    const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&q_u.y));
    const float4 qs = reinterpret_cast<const float4*>(q_scale + (size_t)qh * HEAD_DIM)[lane];
    const float q0 = q01.x * qs.x;
    const float q1 = q01.y * qs.y;
    const float q2 = q23.x * qs.z;
    const float q3 = q23.y * qs.w;
    float q_sq = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
    q_sq = warp_reduce_sum(q_sq);
    const float q_fac = fminf(q_thr / (sqrtf(q_sq) + 1e-6f), 1.0f) * tau;
    store_h4(q_out, (q_base >> 2) + lane, make_float4(q0 * q_fac, q1 * q_fac, q2 * q_fac, q3 * q_fac));

    // R (16 dims -> lanes 0..15)
    const size_t r_base = (size_t)idx * D_REL;
    float rv = 0.0f;
    if (lane < D_REL)
        rv = __half2float(r_raw[r_base + lane]) * rel_scale[(size_t)qh * D_REL + lane];
    float r_sq = rv * rv;
    r_sq += __shfl_xor(r_sq, 8, 32);
    r_sq += __shfl_xor(r_sq, 4, 32);
    r_sq += __shfl_xor(r_sq, 2, 32);
    r_sq += __shfl_xor(r_sq, 1, 32);
    if (lane < D_REL)
    {
        const float r_fac = fminf(r_thr / (sqrtf(r_sq) + 1e-6f), 1.0f) * tau;
        r_out[r_base + lane] = __float2half_rn(rv * r_fac);
    }
}

// =============================================================================
// Kernel 9: Fused wo_ud Split-K Reduce + HadOut + attn_sconv (linear/tree) + Residual Add
//   Grid: (H / 128), Block: 32 (1 warp per 128-col segment).
// =============================================================================

template <bool IS_TREE>
__global__ __launch_bounds__(32)
void wo_reduce_had_out_sconv_res_kernel(
    const float* __restrict__ wo_partial,      // [split_k, M, H]
    const half* __restrict__ wo_svh,           // [H]
    const float* __restrict__ attn_sconv_w,    // [H, 4]
    float* __restrict__ conv_attn,             // [max_bsz, H, hist_len]
    const half* __restrict__ block_residual,   // [M, H] fp16 (unused if is_block_boundary)
    float* __restrict__ residual_out,          // [M, H] fp32
    float* __restrict__ raw_stage_out,         // [M, H] fp32 or nullptr (tree staging)
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_tree_sconv_parents,
    int M,
    int H,
    int split_k,
    int hist_len,
    bool save_history,
    bool is_block_boundary,
    float inv_scale
)
{
    const int seg = blockIdx.x;
    const int lane = threadIdx.x;
    const int col0 = seg << 7;
    if (col0 >= H) return;

    const int slot = *d_slot;
    const uint2 sc_raw = reinterpret_cast<const uint2*>(wo_svh + col0)[lane];
    const float2 sc01 = __half22float2(*reinterpret_cast<const half2*>(&sc_raw.x));
    const float2 sc23 = __half22float2(*reinterpret_cast<const half2*>(&sc_raw.y));
    const float sv[4] = { sc01.x, sc01.y, sc23.x, sc23.y };

    float w[4][CONV_K];
    #pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        const int c = col0 + (lane << 2) + e;
        #pragma unroll
        for (int j = 0; j < CONV_K; ++j)
            w[e][j] = attn_sconv_w[(size_t)c * CONV_K + j];
    }

    if constexpr (!IS_TREE)
    {
        const bool do_hist = save_history && (M > 1) && (hist_len >= STATE_LEN + M - 1);
        const int hist_start = do_hist ? (hist_len - (STATE_LEN + M - 1)) : 0;

        float win[4][CONV_K];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int c = col0 + (lane << 2) + e;
            const size_t buf_base = ((size_t)slot * H + c) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                win[e][j] = conv_attn[buf_base + j];
            if (do_hist)
            {
                #pragma unroll
                for (int j = 1; j < STATE_LEN; ++j)
                {
                    int pos = hist_start + (j - 1);
                    if (pos >= STATE_LEN) conv_attn[buf_base + pos] = win[e][j];
                }
            }
        }

        for (int m = 0; m < M; ++m)
        {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < split_k; ++s)
            {
                const float4 v = reinterpret_cast<const float4*>(
                    wo_partial + ((size_t)s * M + m) * H + col0
                )[lane];
                sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            had128_f32_inplace(sum.x, sum.y, sum.z, sum.w, lane);
            const float xv[4] = { sum.x * sv[0], sum.y * sv[1], sum.z * sv[2], sum.w * sv[3] };

            float4 br = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!is_block_boundary)
                br = load_f4_t<DT_F16>(block_residual, (((size_t)m * H + col0) >> 2) + lane);
            const float brv[4] = { br.x, br.y, br.z, br.w };

            float out_v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int c = col0 + (lane << 2) + e;
                const float xt = xv[e];
                win[e][STATE_LEN] = xt;
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < CONV_K; ++j)
                    acc = fmaf(win[e][j], w[e][j], acc);
                out_v[e] = (acc + xt) * inv_scale + brv[e];

                if (do_hist)
                {
                    int pos = hist_start + (STATE_LEN - 1) + m;
                    if (pos >= STATE_LEN) conv_attn[((size_t)slot * H + c) * hist_len + pos] = xt;
                }
                #pragma unroll
                for (int j = 0; j < STATE_LEN; ++j)
                    win[e][j] = win[e][j + 1];
            }

            reinterpret_cast<float4*>(residual_out + (size_t)m * H + col0)[lane] =
                make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);
        }

        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int c = col0 + (lane << 2) + e;
            const size_t buf_base = ((size_t)slot * H + c) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                conv_attn[buf_base + j] = win[e][j];
        }
    }
    else
    {
        // Tree mode: stage M * 128 pre-sconv values in 6 KB LDS
        __shared__ float sh_x[MAX_M][128];
        float pre[4][STATE_LEN];
        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int c = col0 + (lane << 2) + e;
            const size_t buf_base = ((size_t)slot * H + c) * hist_len;
            #pragma unroll
            for (int j = 0; j < STATE_LEN; ++j)
                pre[e][j] = conv_attn[buf_base + j];
        }

        for (int m = 0; m < M; ++m)
        {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < split_k; ++s)
            {
                const float4 v = reinterpret_cast<const float4*>(
                    wo_partial + ((size_t)s * M + m) * H + col0
                )[lane];
                sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            had128_f32_inplace(sum.x, sum.y, sum.z, sum.w, lane);
            const float4 x4 = make_float4(sum.x * sv[0], sum.y * sv[1], sum.z * sv[2], sum.w * sv[3]);
            sh_x[m][(lane << 2) + 0] = x4.x;
            sh_x[m][(lane << 2) + 1] = x4.y;
            sh_x[m][(lane << 2) + 2] = x4.z;
            sh_x[m][(lane << 2) + 3] = x4.w;
            if (raw_stage_out != nullptr)
                reinterpret_cast<float4*>(raw_stage_out + (size_t)m * H + col0)[lane] = x4;
        }
        __syncwarp();

        for (int m = 0; m < M; ++m)
        {
            const int p1 = d_tree_sconv_parents[m * 3 + 0];
            const int p2 = d_tree_sconv_parents[m * 3 + 1];
            const int p3 = d_tree_sconv_parents[m * 3 + 2];

            float4 br = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!is_block_boundary)
                br = load_f4_t<DT_F16>(block_residual, (((size_t)m * H + col0) >> 2) + lane);
            const float brv[4] = { br.x, br.y, br.z, br.w };

            float out_v[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = (lane << 2) + e;
                const float x0 = sh_x[m][d];
                const float x1 = (p1 >= 0) ? sh_x[p1][d] : pre[e][STATE_LEN + p1];
                const float x2 = (p2 >= 0) ? sh_x[p2][d] : pre[e][STATE_LEN + p2];
                const float x3 = (p3 >= 0) ? sh_x[p3][d] : pre[e][STATE_LEN + p3];
                const float acc = fmaf(x3, w[e][0], fmaf(x2, w[e][1], fmaf(x1, w[e][2], x0 * w[e][3])));
                out_v[e] = (acc + x0) * inv_scale + brv[e];
            }
            reinterpret_cast<float4*>(residual_out + (size_t)m * H + col0)[lane] =
                make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);
        }
    }
}

// =============================================================================
// Kernel 10: Post-MoE mlp_sconv (linear or tree) + residual_add -> FP16 x_cur
// =============================================================================

template <bool IS_TREE>
__global__ __launch_bounds__(64)
void mlp_sconv_res_raw_kernel(
    const float* __restrict__ mlp_out,        // [M, H] fp32
    const float* __restrict__ mlp_sconv_w,    // [H, 4]
    float* __restrict__ conv_mlp,             // [max_bsz, H, hist_len]
    const float* __restrict__ residual_in,    // [M, H] fp32
    half* __restrict__ x_out,                 // [M, H] fp16
    float* __restrict__ raw_stage_out,        // [M, H] fp32 or nullptr
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_tree_sconv_parents,
    int M,
    int H,
    int hist_len,
    bool save_history,
    float inv_scale
)
{
    const int c = blockIdx.x * 64 + threadIdx.x;
    if (c >= H) return;

    const int slot = *d_slot;
    const size_t buf_base = ((size_t)slot * H + c) * hist_len;
    const float w0 = mlp_sconv_w[(size_t)c * CONV_K + 0];
    const float w1 = mlp_sconv_w[(size_t)c * CONV_K + 1];
    const float w2 = mlp_sconv_w[(size_t)c * CONV_K + 2];
    const float w3 = mlp_sconv_w[(size_t)c * CONV_K + 3];

    if constexpr (!IS_TREE)
    {
        const bool do_hist = save_history && (M > 1) && (hist_len >= STATE_LEN + M - 1);
        const int hist_start = do_hist ? (hist_len - (STATE_LEN + M - 1)) : 0;

        float win[CONV_K];
        win[0] = conv_mlp[buf_base + 0];
        win[1] = conv_mlp[buf_base + 1];
        win[2] = conv_mlp[buf_base + 2];

        if (do_hist)
        {
            for (int j = 1; j < STATE_LEN; ++j)
            {
                int pos = hist_start + (j - 1);
                if (pos >= STATE_LEN) conv_mlp[buf_base + pos] = win[j];
            }
        }

        for (int m = 0; m < M; ++m)
        {
            const size_t idx = (size_t)m * H + c;
            const float xt = mlp_out[idx];
            win[3] = xt;
            const float acc = fmaf(win[0], w0, fmaf(win[1], w1, fmaf(win[2], w2, xt * w3)));
            const float y = (acc + xt) * inv_scale + residual_in[idx];
            x_out[idx] = __float2half_rn(y);

            if (do_hist)
            {
                int pos = hist_start + (STATE_LEN - 1) + m;
                if (pos >= STATE_LEN) conv_mlp[buf_base + pos] = xt;
            }
            win[0] = win[1];
            win[1] = win[2];
            win[2] = xt;
        }

        conv_mlp[buf_base + 0] = win[0];
        conv_mlp[buf_base + 1] = win[1];
        conv_mlp[buf_base + 2] = win[2];
    }
    else
    {
        const float pre0 = conv_mlp[buf_base + 0];
        const float pre1 = conv_mlp[buf_base + 1];
        const float pre2 = conv_mlp[buf_base + 2];
        float raw[MAX_M];
        for (int m = 0; m < M; ++m)
        {
            const float v = mlp_out[(size_t)m * H + c];
            raw[m] = v;
            if (raw_stage_out != nullptr) raw_stage_out[(size_t)m * H + c] = v;
        }
        for (int m = 0; m < M; ++m)
        {
            const int p1 = d_tree_sconv_parents[m * 3 + 0];
            const int p2 = d_tree_sconv_parents[m * 3 + 1];
            const int p3 = d_tree_sconv_parents[m * 3 + 2];
            const float x0 = raw[m];
            const float x1 = (p1 >= 0) ? raw[p1] : ((p1 == -1) ? pre2 : ((p1 == -2) ? pre1 : pre0));
            const float x2 = (p2 >= 0) ? raw[p2] : ((p2 == -1) ? pre2 : ((p2 == -2) ? pre1 : pre0));
            const float x3 = (p3 >= 0) ? raw[p3] : ((p3 == -1) ? pre2 : ((p3 == -2) ? pre1 : pre0));
            const float acc = fmaf(x3, w0, fmaf(x2, w1, fmaf(x1, w2, x0 * w3)));
            const size_t idx = (size_t)m * H + c;
            x_out[idx] = __float2half_rn((acc + x0) * inv_scale + residual_in[idx]);
        }
    }
}

// =============================================================================
// Kernel 11: Native HIP Global Paged KV Append / Quantize (all 6 KV modes)
//   Supports contiguous linear append (src_indices == nullptr) and
//   commit_tree_path gather (src_indices != nullptr).
//   Grid: (len, 2) [blockIdx.y=0 -> K, 1 -> V], Block: (n_kv * 32)
// =============================================================================

template <int KV_MODE>
__global__ __launch_bounds__(256)
void global_kv_append_kernel(
    const half* __restrict__ k_in,             // [src_M, n_kv, 128]
    const half* __restrict__ v_in,             // [src_M, n_kv, 128]
    void* __restrict__ k_cache,                // half* (mode 0) or int32_t* (mode >= 1)
    void* __restrict__ v_cache,
    half* __restrict__ k_scales,               // [num_pages, page_size, gpt]
    half* __restrict__ v_scales,
    const float* __restrict__ codebook,        // [32] for aster5 (optional for cubic)
    int32_t* __restrict__ k_qjl,               // [num_pages, page_size, gpt] (mode 5)
    half* __restrict__ k_qjl_scales,           // [num_pages, page_size, gpt] (mode 5)
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_num_pages,
    const int32_t* __restrict__ src_indices,   // nullptr for linear 0..len-1, else [len]
    int len,
    int n_kv,
    int page_size,
    float poly_c0,
    float poly_c1
)
{
    const int t = blockIdx.x;
    const bool is_v = (blockIdx.y != 0);
    const int kv_head = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= len || kv_head >= n_kv) return;

    __shared__ float sh_cb[32];
    if constexpr (KV_MODE == 2 || KV_MODE == 3)
    {
        if (threadIdx.x < 32)
        {
            if (codebook != nullptr)
            {
                sh_cb[threadIdx.x] = codebook[threadIdx.x];
            }
            else
            {
                const float x = (float)threadIdx.x * (2.0f / 31.0f) - 1.0f;
                sh_cb[threadIdx.x] = x * fmaf(poly_c1, x * x, poly_c0);
            }
        }
        __syncthreads();
    }

    const int src_m = (src_indices != nullptr) ? src_indices[t] : t;
    const int logic = (*d_seqlen) + t;
    const int page_idx = logic / page_size;
    const int page_off = logic - page_idx * page_size;
    if (page_idx >= *d_num_pages) return;
    const int phys_page = d_block_table[page_idx];
    const int64_t tok_row = (int64_t)phys_page * page_size + page_off;

    const half* in_vec = (is_v ? v_in : k_in) + ((size_t)src_m * n_kv + kv_head) * HEAD_DIM;

    if constexpr (KV_MODE == 0)
    {
        half* dst_vec = static_cast<half*>(is_v ? v_cache : k_cache) +
                        (tok_row * n_kv + kv_head) * HEAD_DIM;
        reinterpret_cast<uint2*>(dst_vec)[lane] = reinterpret_cast<const uint2*>(in_vec)[lane];
    }
    else
    {
        const int sg = lane >> 3;  // 0..3
        const int sl = lane & 7;   // 0..7
        const int gpt = n_kv * 4;
        const int grp = (kv_head << 2) + sg;

        const uint2 raw = reinterpret_cast<const uint2*>(in_vec)[lane];
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

        exl3_turbo4::had32_subgroup_norm(v0, v1, v2, v3, lane);

        float s = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) + 1e-10f;
        #pragma unroll
        for (int i = 1; i < 8; i <<= 1)
            s = fmaxf(s, __shfl_xor(s, i, 32));

        uint32_t* out_q = static_cast<uint32_t*>(is_v ? v_cache : k_cache);
        half* out_sc = is_v ? v_scales : k_scales;

        if constexpr (KV_MODE == 1)
        {
            // Uniform Q4 (exact match to q_cache_kernels.cuh)
            const float inv_s = 1.0f / s;
            int iq0 = max(min(__float2int_rd(fmaf(v0 * inv_s, 8.0f, 8.0f)), 15), 0);
            int iq1 = max(min(__float2int_rd(fmaf(v1 * inv_s, 8.0f, 8.0f)), 15), 0);
            int iq2 = max(min(__float2int_rd(fmaf(v2 * inv_s, 8.0f, 8.0f)), 15), 0);
            int iq3 = max(min(__float2int_rd(fmaf(v3 * inv_s, 8.0f, 8.0f)), 15), 0);
            const uint32_t nib4 = (uint32_t)iq0 | ((uint32_t)iq1 << 4) | ((uint32_t)iq2 << 8) | ((uint32_t)iq3 << 12);
            const uint32_t peer = __shfl_xor(nib4, 1, 32);
            if ((sl & 1) == 0)
                out_q[tok_row * (gpt * 4) + grp * 4 + (sl >> 1)] = nib4 | (peer << 16);
            if (sl == 0)
                out_sc[tok_row * gpt + grp] = __float2half_rn(s);
        }
        else if constexpr (KV_MODE == 2 || KV_MODE == 3)
        {
            // Aster5 (exact match to aster.py:102-124)
            const float inv_s = 1.0f / s;
            const float vals[4] = { v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s };
            uint32_t q[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                int lo = 0, hi = 31;
                #pragma unroll
                for (int step = 0; step < 5; ++step)
                {
                    const int mid = (lo + hi) >> 1;
                    const float thr = 0.5f * (sh_cb[mid] + sh_cb[mid + 1]);
                    if (vals[e] > thr) lo = mid + 1;
                    else hi = mid;
                }
                q[e] = (uint32_t)lo;
            }
            const uint32_t nib4 = (q[0] >> 1) | ((q[1] >> 1) << 4) | ((q[2] >> 1) << 8) | ((q[3] >> 1) << 12);
            const uint32_t peer = __shfl_xor(nib4, 1, 32);
            const int64_t gbase = tok_row * (gpt * 5) + grp * 5;
            if ((sl & 1) == 0)
                out_q[gbase + (sl >> 1)] = nib4 | (peer << 16);

            const uint32_t lo4 = (q[0] & 1u) | ((q[1] & 1u) << 1) | ((q[2] & 1u) << 2) | ((q[3] & 1u) << 3);
            uint32_t w4 = lo4 << (sl * 4);
            w4 |= __shfl_xor(w4, 1, 32);
            w4 |= __shfl_xor(w4, 2, 32);
            w4 |= __shfl_xor(w4, 4, 32);
            if (sl == 0)
            {
                out_q[gbase + 4] = w4;
                out_sc[tok_row * gpt + grp] = __float2half_rn(s);
            }
        }
        else if constexpr (KV_MODE == 4 || KV_MODE == 5)
        {
            // Turbo4 / Turbo4+QJL (exact match to turbo4_kv_rdna.hip:64-147, ls_steps=1)
            const float inv_s0 = 1.0f / s;
            uint32_t q0 = exl3_turbo4::encode_scalar(v0 * inv_s0);
            uint32_t q1 = exl3_turbo4::encode_scalar(v1 * inv_s0);
            uint32_t q2 = exl3_turbo4::encode_scalar(v2 * inv_s0);
            uint32_t q3 = exl3_turbo4::encode_scalar(v3 * inv_s0);

            const float c0 = exl3_turbo4::decode_centroid(q0);
            const float c1 = exl3_turbo4::decode_centroid(q1);
            const float c2 = exl3_turbo4::decode_centroid(q2);
            const float c3 = exl3_turbo4::decode_centroid(q3);
            float num = v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3;
            float den = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
            #pragma unroll
            for (int i = 1; i < 8; i <<= 1)
            {
                num += __shfl_xor(num, i, 32);
                den += __shfl_xor(den, i, 32);
            }
            float s_cur = (den > 1e-20f) ? fmaxf(num / den, 1e-10f) : s;
            s_cur = fminf(s_cur, 65504.0f);

            const half s_h = __float2half_rn(s_cur);
            const float s_eff = __half2float(s_h);
            const float inv_eff = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
            q0 = exl3_turbo4::encode_scalar(v0 * inv_eff);
            q1 = exl3_turbo4::encode_scalar(v1 * inv_eff);
            q2 = exl3_turbo4::encode_scalar(v2 * inv_eff);
            q3 = exl3_turbo4::encode_scalar(v3 * inv_eff);

            const uint32_t nib4 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
            const uint32_t peer = __shfl_xor(nib4, 1, 32);
            if ((sl & 1) == 0)
                out_q[tok_row * (gpt * 4) + grp * 4 + (sl >> 1)] = nib4 | (peer << 16);
            if (sl == 0)
                out_sc[tok_row * gpt + grp] = s_h;

            if constexpr (KV_MODE == 5)
            {
                if (!is_v && k_qjl != nullptr && k_qjl_scales != nullptr)
                {
                    const float r0 = v0 - exl3_turbo4::decode_centroid(q0) * s_eff;
                    const float r1 = v1 - exl3_turbo4::decode_centroid(q1) * s_eff;
                    const float r2 = v2 - exl3_turbo4::decode_centroid(q2) * s_eff;
                    const float r3 = v3 - exl3_turbo4::decode_centroid(q3) * s_eff;
                    const uint32_t b4 =
                        (r0 >= 0.0f ? 1u : 0u) |
                        (r1 >= 0.0f ? 2u : 0u) |
                        (r2 >= 0.0f ? 4u : 0u) |
                        (r3 >= 0.0f ? 8u : 0u);
                    uint32_t kq_word = b4 << (sl * 4);
                    float l1 = fabsf(r0) + fabsf(r1) + fabsf(r2) + fabsf(r3);
                    #pragma unroll
                    for (int i = 1; i < 8; i <<= 1)
                    {
                        kq_word |= __shfl_xor(kq_word, i, 32);
                        l1 += __shfl_xor(l1, i, 32);
                    }
                    if (sl == 0)
                    {
                        k_qjl[tok_row * gpt + grp] = (int32_t)kq_word;
                        k_qjl_scales[tok_row * gpt + grp] = __float2half_rn(fminf(l1 * (1.0f / 32.0f), 65504.0f));
                    }
                }
            }
        }
    }
}

inline void launch_global_kv_append(
    int kv_mode,
    const half* k_in, const half* v_in,
    void* k_cache, void* v_cache,
    half* k_scales, half* v_scales,
    const float* codebook,
    int32_t* k_qjl, half* k_qjl_scales,
    const int32_t* d_seqlen, const int32_t* d_block_table, const int32_t* d_num_pages,
    const int32_t* src_indices,
    int len, int n_kv, int page_size, float poly_c0, float poly_c1, hipStream_t stream
)
{
    dim3 grid(len, 2);
    dim3 block(n_kv * 32);
    switch (kv_mode)
    {
        case 0: hipLaunchKernelGGL((global_kv_append_kernel<0>), grid, block, 0, stream, k_in, v_in, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, d_seqlen, d_block_table, d_num_pages, src_indices, len, n_kv, page_size, poly_c0, poly_c1); break;
        case 1: hipLaunchKernelGGL((global_kv_append_kernel<1>), grid, block, 0, stream, k_in, v_in, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, d_seqlen, d_block_table, d_num_pages, src_indices, len, n_kv, page_size, poly_c0, poly_c1); break;
        case 2: hipLaunchKernelGGL((global_kv_append_kernel<2>), grid, block, 0, stream, k_in, v_in, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, d_seqlen, d_block_table, d_num_pages, src_indices, len, n_kv, page_size, poly_c0, poly_c1); break;
        case 3: hipLaunchKernelGGL((global_kv_append_kernel<3>), grid, block, 0, stream, k_in, v_in, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, d_seqlen, d_block_table, d_num_pages, src_indices, len, n_kv, page_size, poly_c0, poly_c1); break;
        case 4: hipLaunchKernelGGL((global_kv_append_kernel<4>), grid, block, 0, stream, k_in, v_in, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, d_seqlen, d_block_table, d_num_pages, src_indices, len, n_kv, page_size, poly_c0, poly_c1); break;
        case 5: hipLaunchKernelGGL((global_kv_append_kernel<5>), grid, block, 0, stream, k_in, v_in, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, d_seqlen, d_block_table, d_num_pages, src_indices, len, n_kv, page_size, poly_c0, poly_c1); break;
        default: TORCH_CHECK(false, "Inkling2DecodeRunner: unsupported kv_mode ", kv_mode);
    }
}

// =============================================================================
// Kernel 12: Optional B.3a Sparse Prefill INT8 [k_min, k_max] Page Summary Update
//   Grid: (n_kv,), Block: 32 (1 warp per KV head, handles up to 2 pages crossed by len <= 12).
// =============================================================================

__global__ __launch_bounds__(32)
void update_page_k_summary_raw_kernel(
    const half* __restrict__ k_in,             // [src_M, n_kv, 128]
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_num_pages,
    const int32_t* __restrict__ src_indices,   // nullptr for 0..len-1
    int8_t* __restrict__ k_min_i8,             // [num_pages, n_kv, 128]
    int8_t* __restrict__ k_max_i8,
    half* __restrict__ k_sum_scale,            // [num_pages, n_kv]
    int len,
    int n_kv,
    int page_size
)
{
    const int kv_head = blockIdx.x;
    const int lane = threadIdx.x;
    if (kv_head >= n_kv || len <= 0) return;

    const int seq0 = *d_seqlen;
    const int p_first = seq0 / page_size;
    const int p_last = (seq0 + len - 1) / page_size;

    for (int p = p_first; p <= p_last; ++p)
    {
        if (p >= *d_num_pages) break;
        const int phys_page = d_block_table[p];
        const int64_t ph_idx = (int64_t)phys_page * n_kv + kv_head;
        const int64_t base_d = ph_idx * HEAD_DIM;

        const int p_start_logic = p * page_size;
        const int t_lo = max(0, p_start_logic - seq0);
        const int t_hi = min(len, p_start_logic + page_size - seq0);
        const bool is_fresh_page = (seq0 + t_lo) == p_start_logic;

        float mn[4], mx[4];
        if (is_fresh_page)
        {
            #pragma unroll
            for (int e = 0; e < 4; ++e) { mn[e] = 1e30f; mx[e] = -1e30f; }
        }
        else
        {
            const float old_sc = __half2float(k_sum_scale[ph_idx]);
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int d = (lane << 2) + e;
                mn[e] = (float)k_min_i8[base_d + d] * old_sc;
                mx[e] = (float)k_max_i8[base_d + d] * old_sc;
            }
        }

        for (int t = t_lo; t < t_hi; ++t)
        {
            const int sm = (src_indices != nullptr) ? src_indices[t] : t;
            const uint2 raw = reinterpret_cast<const uint2*>(k_in + ((size_t)sm * n_kv + kv_head) * HEAD_DIM)[lane];
            const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const float v[4] = { f01.x, f01.y, f23.x, f23.y };
            #pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                mn[e] = fminf(mn[e], v[e]);
                mx[e] = fmaxf(mx[e], v[e]);
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int e = 0; e < 4; ++e)
            amax = fmaxf(amax, fmaxf(fabsf(mn[e]), fabsf(mx[e])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));

        const half sc_h = __float2half_rn(fmaxf(amax / 126.0f, 1e-5f));
        const float sc_eff = __half2float(sc_h);
        const float inv_sc = 1.0f / sc_eff;
        if (lane == 0) k_sum_scale[ph_idx] = sc_h;

        #pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            const int d = (lane << 2) + e;
            const int qmin = max(-127, min(127, (int)floorf(mn[e] * inv_sc)));
            const int qmax = max(-127, min(127, (int)ceilf(mx[e] * inv_sc)));
            k_min_i8[base_d + d] = (int8_t)qmin;
            k_max_i8[base_d + d] = (int8_t)qmax;
        }
    }
}

// =============================================================================
// Device helper: 32-element group quantized KV unpack (4x fewer scale/lo_word loads!)
//   Supports both row-major destination (TRANSPOSE_DST=false -> dst[d_base..+31])
//   and transposed WMMA V destination (TRANSPOSE_DST=true -> sh_vt[d_base..+31][t]).
// =============================================================================

template <int KV_MODE, bool IS_KEY, bool TRANSPOSE_DST, int VT_STRIDE = 24>
__device__ __forceinline__ void dequant_group32_decode(
    const int32_t* __restrict__ q_cache,
    const half* __restrict__ scales,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ k_qjl,
    const half* __restrict__ k_qjl_scales,
    int64_t tok_row,
    int gpt,
    int grp,
    float poly_c0,
    float poly_c1,
    half* __restrict__ dst_base    // row pointer (&sh_k[t][d_base]) if !TRANSPOSE_DST, else (&sh_vt[d_base][t])
)
{
    auto emit8 = [&](int w, __half2 h0, __half2 h1, __half2 h2, __half2 h3) {
        if constexpr (!TRANSPOSE_DST)
        {
            uint4 p;
            p.x = *reinterpret_cast<const uint32_t*>(&h0);
            p.y = *reinterpret_cast<const uint32_t*>(&h1);
            p.z = *reinterpret_cast<const uint32_t*>(&h2);
            p.w = *reinterpret_cast<const uint32_t*>(&h3);
            reinterpret_cast<uint4*>(dst_base + (w << 3))[0] = p;
        }
        else
        {
            const int d0 = w << 3;
            dst_base[(d0 + 0) * VT_STRIDE] = __low2half(h0);
            dst_base[(d0 + 1) * VT_STRIDE] = __high2half(h0);
            dst_base[(d0 + 2) * VT_STRIDE] = __low2half(h1);
            dst_base[(d0 + 3) * VT_STRIDE] = __high2half(h1);
            dst_base[(d0 + 4) * VT_STRIDE] = __low2half(h2);
            dst_base[(d0 + 5) * VT_STRIDE] = __high2half(h2);
            dst_base[(d0 + 6) * VT_STRIDE] = __low2half(h3);
            dst_base[(d0 + 7) * VT_STRIDE] = __high2half(h3);
        }
    };

    const float sc = __half2float(scales[tok_row * gpt + grp]);
    if constexpr (KV_MODE == 1)
    {
        const uint4 w4 = *reinterpret_cast<const uint4*>(q_cache + tok_row * (gpt * 4) + grp * 4);
        const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
        const float s8 = sc * 0.125f;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            const uint32_t word = words[w];
            __half2 h0 = __floats2half2_rn(((float)(word & 0xFu) - 7.5f) * s8, ((float)((word >> 4) & 0xFu) - 7.5f) * s8);
            __half2 h1 = __floats2half2_rn(((float)((word >> 8) & 0xFu) - 7.5f) * s8, ((float)((word >> 12) & 0xFu) - 7.5f) * s8);
            __half2 h2 = __floats2half2_rn(((float)((word >> 16) & 0xFu) - 7.5f) * s8, ((float)((word >> 20) & 0xFu) - 7.5f) * s8);
            __half2 h3 = __floats2half2_rn(((float)((word >> 24) & 0xFu) - 7.5f) * s8, ((float)((word >> 28) & 0xFu) - 7.5f) * s8);
            emit8(w, h0, h1, h2, h3);
        }
    }
    else if constexpr (KV_MODE == 2)
    {
        const int64_t gbase = tok_row * (gpt * 5) + grp * 5;
        const uint32_t words[4] = {
            (uint32_t)q_cache[gbase + 0],
            (uint32_t)q_cache[gbase + 1],
            (uint32_t)q_cache[gbase + 2],
            (uint32_t)q_cache[gbase + 3]
        };
        const uint32_t lo_all = (uint32_t)q_cache[gbase + 4];
        #pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            const uint32_t word = words[w];
            const uint32_t lo_byte = (lo_all >> (w << 3)) & 0xFFu;
            float vals[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const uint32_t q = (((word >> (j << 2)) & 0xFu) << 1) | ((lo_byte >> j) & 1u);
                const float x = (float)q * (2.0f / 31.0f) - 1.0f;
                vals[j] = x * fmaf(poly_c1, x * x, poly_c0) * sc;
            }
            emit8(w,
                  __floats2half2_rn(vals[0], vals[1]),
                  __floats2half2_rn(vals[2], vals[3]),
                  __floats2half2_rn(vals[4], vals[5]),
                  __floats2half2_rn(vals[6], vals[7]));
        }
    }
    else if constexpr (KV_MODE == 3)
    {
        const int64_t gbase = tok_row * (gpt * 5) + grp * 5;
        const uint32_t words[4] = {
            (uint32_t)q_cache[gbase + 0],
            (uint32_t)q_cache[gbase + 1],
            (uint32_t)q_cache[gbase + 2],
            (uint32_t)q_cache[gbase + 3]
        };
        const uint32_t lo_all = (uint32_t)q_cache[gbase + 4];
        #pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            const uint32_t word = words[w];
            const uint32_t lo_byte = (lo_all >> (w << 3)) & 0xFFu;
            float vals[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const uint32_t q = (((word >> (j << 2)) & 0xFu) << 1) | ((lo_byte >> j) & 1u);
                vals[j] = codebook[q] * sc;
            }
            emit8(w,
                  __floats2half2_rn(vals[0], vals[1]),
                  __floats2half2_rn(vals[2], vals[3]),
                  __floats2half2_rn(vals[4], vals[5]),
                  __floats2half2_rn(vals[6], vals[7]));
        }
    }
    else if constexpr (KV_MODE == 4)
    {
        const uint4 w4 = *reinterpret_cast<const uint4*>(q_cache + tok_row * (gpt * 4) + grp * 4);
        const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
        #pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            __half2 h0, h1, h2, h3;
            exl3_turbo4::dequant_word8_h2_rot(words[w], sc, h0, h1, h2, h3);
            emit8(w, h0, h1, h2, h3);
        }
    }
    else if constexpr (KV_MODE == 5)
    {
        const uint4 w4 = *reinterpret_cast<const uint4*>(q_cache + tok_row * (gpt * 4) + grp * 4);
        const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
        if constexpr (IS_KEY)
        {
            const uint32_t kq_word = (uint32_t)k_qjl[tok_row * gpt + grp];
            const float kr_sc = __half2float(k_qjl_scales[tok_row * gpt + grp]);
            #pragma unroll
            for (int w = 0; w < 4; ++w)
            {
                __half2 h0, h1, h2, h3;
                exl3_turbo4::qjl_dequant_k_word8_h2_rot(words[w], sc, (kq_word >> (w << 3)) & 0xFFu, kr_sc, h0, h1, h2, h3);
                emit8(w, h0, h1, h2, h3);
            }
        }
        else
        {
            #pragma unroll
            for (int w = 0; w < 4; ++w)
            {
                __half2 h0, h1, h2, h3;
                exl3_turbo4::dequant_word8_h2_rot(words[w], sc, h0, h1, h2, h3);
                emit8(w, h0, h1, h2, h3);
            }
        }
    }
}

// =============================================================================
// Shared Wave32 RDNA3 WMMA 16-token Attention Tile Core (handles ALL M=2..12!)
//   Computes S[16,16] = Q[16,128] @ K[16,128]^T (8 WMMAs), lane-local online
//   softmax (2 shuffles total!), zero-LDS P pack, and O[16,128] += P @ V (8 WMMAs).
//   Constant ~80 VGPRs across ALL M=2..12 -> ZERO VGPR spilling at 120K!
// =============================================================================

static constexpr int WMMA_K_STRIDE = 136;
static constexpr int WMMA_VT_STRIDE = 24;

template <bool CHECK_MASK, bool CHECK_WINDOW, bool ADD_REL, bool IS_TREE_KEYS>
__device__ __forceinline__ void decode_attn_tile16_wmma(
    const half (&sh_q)[4][16][WMMA_K_STRIDE],
    const half (&sh_r)[4][16][D_REL],
    const half (&sh_k)[16][WMMA_K_STRIDE],
    const half (&sh_vt)[HEAD_DIM][WMMA_VT_STRIDE],
    const half* __restrict__ rel_proj_t,
    const int32_t* __restrict__ d_tree_depths,
    const uint8_t* __restrict__ d_tree_attn_mask,
    WmmaFragC o_frag[8],
    float& m_cur,
    float& l_cur,
    int warp,
    int lane,
    int m,
    int col_base,
    bool lane_hi,
    int q_abs_m,
    int depth_m,
    int k_base,
    int k_cnt,
    int M,
    int window_left,
    int rel_extent,
    float qk_scale_log2e
)
{
    WmmaFragC s_frag;
    s_frag.clear();

    // 1. S[16, 16] = Q[16, 128] @ K[16, 128]^T (8 WMMA instructions for ALL M queries!)
    #pragma unroll
    for (int k_sub = 0; k_sub < 8; ++k_sub)
    {
        const int k0 = k_sub << 4;
        WmmaFragA qa;
        uint4* qa_u = reinterpret_cast<uint4*>(&qa.data);
        qa_u[0] = *reinterpret_cast<const uint4*>(&sh_q[warp][m][k0]);
        qa_u[1] = *reinterpret_cast<const uint4*>(&sh_q[warp][m][k0 + 8]);

        WmmaFragB kb;
        uint4* kb_u = reinterpret_cast<uint4*>(&kb.data);
        kb_u[0] = *reinterpret_cast<const uint4*>(&sh_k[m][k0]);
        kb_u[1] = *reinterpret_cast<const uint4*>(&sh_k[m][k0 + 8]);

        rdna_wmma::mma_sync(s_frag, qa, kb);
    }

    // 2. Scale, optional on-the-fly rel_bias, causal/window/tree mask, & 1-shuffle max!
    half2 r_h2[8];
    if constexpr (ADD_REL)
    {
        if (m < M)
        {
            const half2* r_src = reinterpret_cast<const half2*>(&sh_r[warp][m][0]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) r_h2[j] = r_src[j];
        }
    }

    float sv[8];
    float tile_max = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int t = (i << 1) + col_base;
        if (m < M && t < k_cnt)
        {
            int dist;
            bool valid = true;
            if constexpr (IS_TREE_KEYS)
            {
                dist = depth_m - d_tree_depths[t];
                valid = (d_tree_attn_mask[m * M + t] != 0) && (dist >= 0);
            }
            else
            {
                dist = q_abs_m - (k_base + t);
                if constexpr (CHECK_MASK)
                    valid = (dist >= 0);
            }
            if constexpr (CHECK_WINDOW)
                valid = valid && (dist <= window_left);

            if (valid)
            {
                float v = s_frag[i] * qk_scale_log2e;
                if constexpr (ADD_REL)
                {
                    if (dist < rel_extent)
                    {
                        const half2* rp2 = reinterpret_cast<const half2*>(rel_proj_t + (size_t)dist * D_REL);
                        float rd = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            rd = __builtin_amdgcn_fdot2(r_h2[j], rp2[j], rd, false);
                        v = fmaf(rd, LOG2E, v);
                    }
                }
                sv[i] = v;
                tile_max = fmaxf(tile_max, v);
            }
            else
            {
                sv[i] = -INFINITY;
            }
        }
        else
        {
            sv[i] = -INFINITY;
        }
    }

    tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 32));

    // 3. Online softmax rescale + zero-LDS P pack into WmmaFragA
    const float m_old = m_cur;
    const float m_new = (tile_max > NEG_INF_GUARD) ? fmaxf(m_old, tile_max) : m_old;
    const float alpha = (tile_max > NEG_INF_GUARD && m_old > NEG_INF_GUARD) ? exp2f(m_old - m_new) : 0.0f;

    if (tile_max > NEG_INF_GUARD)
    {
        #pragma unroll
        for (int d_sub = 0; d_sub < 8; ++d_sub)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                o_frag[d_sub][i] *= alpha;
        }
    }

    unsigned short ph[8];
    float l_loc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const float p = (sv[i] > NEG_INF_GUARD) ? exp2f(sv[i] - m_new) : 0.0f;
        l_loc += p;
        ph[i] = __half_as_ushort(__float2half_rn(p));
    }
    l_loc += __shfl_xor(l_loc, 16, 32);

    if (tile_max > NEG_INF_GUARD)
    {
        l_cur = l_cur * alpha + l_loc;
        m_cur = m_new;
    }

    WmmaFragA p_a;
    uint32_t* p_dst = reinterpret_cast<uint32_t*>(&p_a.data);
    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        const uint32_t u = (uint32_t)ph[2 * k] | ((uint32_t)ph[2 * k + 1] << 16);
        const uint32_t v = __shfl_xor(u, 16, 32);
        const uint32_t even_u = lane_hi ? v : u;
        const uint32_t odd_u  = lane_hi ? u : v;
        p_dst[2 * k]     = (even_u & 0xFFFFu) | ((odd_u & 0xFFFFu) << 16);
        p_dst[2 * k + 1] = (even_u >> 16)     | (odd_u & 0xFFFF0000u);
    }

    // 4. O[16, 128] += P[16, 16] @ V[16, 128] (8 WMMA instructions for ALL M queries!)
    #pragma unroll
    for (int d_sub = 0; d_sub < 8; ++d_sub)
    {
        WmmaFragB vb;
        uint4* vb_u = reinterpret_cast<uint4*>(&vb.data);
        const int d_row = (d_sub << 4) + m;
        vb_u[0] = *reinterpret_cast<const uint4*>(&sh_vt[d_row][0]);
        vb_u[1] = *reinterpret_cast<const uint4*>(&sh_vt[d_row][8]);
        rdna_wmma::mma_sync(o_frag[d_sub], p_a, vb);
    }
}

// =============================================================================
// Shared Wave32 16-token Attention Tile Compute Body (for both SWA & Global!)
//   Fuses Q@K (fdot2) + on-the-fly r@rel_proj_t in the SAME warp_reduce_sum
//   (0 extra shuffles!) + 1x online-softmax rescale per 16 tokens + P@V.
// =============================================================================

template <int M_CAP, bool CHECK_MASK, bool CHECK_WINDOW, bool ADD_REL>
__device__ __forceinline__ void decode_attn_tile16(
    const half2 q_h2[M_CAP][2],
    const float r_f[M_CAP],
    float m_cur[M_CAP],
    float l_cur[M_CAP],
    float o0[M_CAP],
    float o1[M_CAP],
    float o2[M_CAP],
    float o3[M_CAP],
    const half (&sh_k)[16][HEAD_DIM],
    const half (&sh_v)[16][HEAD_DIM],
    const half* __restrict__ rel_proj_t,   // [rel_extent, 16] fp16
    const int q_abs_arr[M_CAP],
    int k_base,
    int k_cnt,
    int M,
    int window_left,
    int rel_extent,
    float qk_scale_log2e,
    int lane
)
{
    const int d0 = lane << 2;
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        if (m >= M) break;
        const int q_abs = q_abs_arr[m];
        const half2 qa = q_h2[m][0];
        const half2 qb = q_h2[m][1];
        const float rf = r_f[m];

        float s[16];
        float tile_max = -INFINITY;

        for (int t = 0; t < k_cnt; ++t)
        {
            const int dist = q_abs - (k_base + t);
            bool valid = true;
            if constexpr (CHECK_MASK)
                valid = (dist >= 0);
            if constexpr (CHECK_WINDOW)
                valid = valid && (dist <= window_left);

            if (valid)
            {
                const uint2 ku = reinterpret_cast<const uint2*>(&sh_k[t][d0])[0];
                const half2 k0 = *reinterpret_cast<const half2*>(&ku.x);
                const half2 k1 = *reinterpret_cast<const half2*>(&ku.y);
                float acc = __builtin_amdgcn_fdot2(qa, k0, 0.0f, false);
                acc = __builtin_amdgcn_fdot2(qb, k1, acc, false);
                acc *= qk_scale_log2e;
                if constexpr (ADD_REL)
                {
                    if (lane < D_REL && dist < rel_extent)
                        acc = fmaf(rf, __half2float(rel_proj_t[(size_t)dist * D_REL + lane]) * LOG2E, acc);
                }
                const float score = warp_reduce_sum(acc);
                s[t] = score;
                tile_max = fmaxf(tile_max, score);
            }
            else
            {
                s[t] = -INFINITY;
            }
        }

        if (tile_max > NEG_INF_GUARD)
        {
            const float m_old = m_cur[m];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = (m_old > NEG_INF_GUARD) ? exp2f(m_old - m_new) : 0.0f;
            float a0 = o0[m] * alpha;
            float a1 = o1[m] * alpha;
            float a2 = o2[m] * alpha;
            float a3 = o3[m] * alpha;
            float l_acc = l_cur[m] * alpha;

            for (int t = 0; t < k_cnt; ++t)
            {
                if (!CHECK_MASK || s[t] > NEG_INF_GUARD)
                {
                    const float p = exp2f(s[t] - m_new);
                    l_acc += p;
                    const uint2 vu = reinterpret_cast<const uint2*>(&sh_v[t][d0])[0];
                    const float2 v01 = __half22float2(*reinterpret_cast<const half2*>(&vu.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const half2*>(&vu.y));
                    a0 = fmaf(p, v01.x, a0);
                    a1 = fmaf(p, v01.y, a1);
                    a2 = fmaf(p, v23.x, a2);
                    a3 = fmaf(p, v23.y, a3);
                }
            }
            o0[m] = a0; o1[m] = a1; o2[m] = a2; o3[m] = a3;
            l_cur[m] = l_acc;
            m_cur[m] = m_new;
        }
    }
}

// In-tree keys body for DSparkDraftTree (M <= 12 tokens already staged in sh_k/sh_v)
template <int M_CAP, bool CHECK_WINDOW>
__device__ __forceinline__ void decode_attn_tree_keys(
    const half2 q_h2[M_CAP][2],
    const float r_f[M_CAP],
    float m_cur[M_CAP],
    float l_cur[M_CAP],
    float o0[M_CAP],
    float o1[M_CAP],
    float o2[M_CAP],
    float o3[M_CAP],
    const half (&sh_k)[16][HEAD_DIM],
    const half (&sh_v)[16][HEAD_DIM],
    const half* __restrict__ rel_proj_t,
    const int32_t* __restrict__ d_tree_depths,
    const uint8_t* __restrict__ d_tree_attn_mask,
    int M,
    int window_left,
    int rel_extent,
    float qk_scale_log2e,
    int lane
)
{
    const int d0 = lane << 2;
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        if (m >= M) break;
        const int depth_m = d_tree_depths[m];
        const half2 qa = q_h2[m][0];
        const half2 qb = q_h2[m][1];
        const float rf = r_f[m];

        float s[MAX_M];
        float tile_max = -INFINITY;

        for (int j = 0; j < M; ++j)
        {
            const int dist = depth_m - d_tree_depths[j];
            bool valid = (d_tree_attn_mask[m * M + j] != 0) && (dist >= 0);
            if constexpr (CHECK_WINDOW)
                valid = valid && (dist <= window_left);

            if (valid)
            {
                const uint2 ku = reinterpret_cast<const uint2*>(&sh_k[j][d0])[0];
                const half2 k0 = *reinterpret_cast<const half2*>(&ku.x);
                const half2 k1 = *reinterpret_cast<const half2*>(&ku.y);
                float acc = __builtin_amdgcn_fdot2(qa, k0, 0.0f, false);
                acc = __builtin_amdgcn_fdot2(qb, k1, acc, false);
                acc *= qk_scale_log2e;
                if (lane < D_REL && dist < rel_extent)
                    acc = fmaf(rf, __half2float(rel_proj_t[(size_t)dist * D_REL + lane]) * LOG2E, acc);
                const float score = warp_reduce_sum(acc);
                s[j] = score;
                tile_max = fmaxf(tile_max, score);
            }
            else
            {
                s[j] = -INFINITY;
            }
        }

        if (tile_max > NEG_INF_GUARD)
        {
            const float m_old = m_cur[m];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = (m_old > NEG_INF_GUARD) ? exp2f(m_old - m_new) : 0.0f;
            float a0 = o0[m] * alpha;
            float a1 = o1[m] * alpha;
            float a2 = o2[m] * alpha;
            float a3 = o3[m] * alpha;
            float l_acc = l_cur[m] * alpha;

            for (int j = 0; j < M; ++j)
            {
                if (s[j] > NEG_INF_GUARD)
                {
                    const float p = exp2f(s[j] - m_new);
                    l_acc += p;
                    const uint2 vu = reinterpret_cast<const uint2*>(&sh_v[j][d0])[0];
                    const float2 v01 = __half22float2(*reinterpret_cast<const half2*>(&vu.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const half2*>(&vu.y));
                    a0 = fmaf(p, v01.x, a0);
                    a1 = fmaf(p, v01.y, a1);
                    a2 = fmaf(p, v23.x, a2);
                    a3 = fmaf(p, v23.y, a3);
                }
            }
            o0[m] = a0; o1[m] = a1; o2[m] = a2; o3[m] = a3;
            l_cur[m] = l_acc;
            m_cur[m] = m_new;
        }
    }
}

// =============================================================================
// Kernel 13: Native HIP Wave32 Split-KV SWA Ring Decode (M=1..12, Linear & Tree)
//   Grid: (n_kv, SWA_SPLITS), Block: (group_size * 32), 8 KB LDS, 0 spills!
// =============================================================================

template <int M_CAP, bool IS_TREE>
__global__ __launch_bounds__(256)
void swa_ring_decode_split_kernel(
    const half* __restrict__ q_norm,              // [M, n_q, 128]
    const half* __restrict__ r_norm,              // [M, n_q, 16]
    const half* __restrict__ rel_proj_t,          // [rel_extent, 16]
    const half* __restrict__ k_ring,              // [max_bsz, ring_size, n_kv, 128]
    const half* __restrict__ v_ring,
    const half* __restrict__ k_tree_norm,         // [M, n_kv, 128] (IS_TREE only)
    const half* __restrict__ v_tree_norm,
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_tree_depths,
    const uint8_t* __restrict__ d_tree_attn_mask,
    float* __restrict__ partial_o,                // [num_splits, M, n_q, 128]
    float* __restrict__ partial_ml,               // [num_splits, M, n_q, 2]
    int M,
    int n_q,
    int n_kv,
    int ring_size,
    int window_left,
    int rel_extent,
    int num_splits,
    float scale
)
{
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_q / n_kv;
    if (kv_head >= n_kv || warp >= group_size) return;

    const int qh = kv_head * group_size + warp;
    const int slot = *d_slot;
    const int seq0 = *d_seqlen;
    const int ring_mask = ring_size - 1;

    const int win_lo = max(0, seq0 - window_left);
    const int hist_end = IS_TREE ? seq0 : (seq0 + M);
    const int total_win = max(0, hist_end - win_lo);
    const int n_tiles = (total_win + 15) >> 4;
    const int tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
    const int t0 = split * tiles_per_split;
    const int t1 = min(t0 + tiles_per_split, n_tiles);

    // Fast exit for empty splits (never skips split 0 in tree mode!)
    if (t0 >= t1 && !(IS_TREE && split == 0))
    {
        if (lane == 0)
        {
            for (int m = 0; m < M; ++m)
            {
                const size_t ml_idx = (((size_t)split * M + m) * n_q + qh) * 2;
                partial_ml[ml_idx + 0] = -INFINITY;
                partial_ml[ml_idx + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ half sh_k[16][HEAD_DIM];
    __shared__ half sh_v[16][HEAD_DIM];

    half2 q_h2[M_CAP][2];
    float r_f[M_CAP];
    float m_cur[M_CAP], l_cur[M_CAP];
    float o0[M_CAP], o1[M_CAP], o2[M_CAP], o3[M_CAP];
    int q_abs_arr[M_CAP];

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        m_cur[m] = -INFINITY;
        l_cur[m] = 0.0f;
        o0[m] = o1[m] = o2[m] = o3[m] = 0.0f;
        r_f[m] = 0.0f;
        q_abs_arr[m] = seq0;
        if (m < M)
        {
            const uint2 qu = reinterpret_cast<const uint2*>(q_norm + ((size_t)m * n_q + qh) * HEAD_DIM)[lane];
            q_h2[m][0] = *reinterpret_cast<const half2*>(&qu.x);
            q_h2[m][1] = *reinterpret_cast<const half2*>(&qu.y);
            if (lane < D_REL)
                r_f[m] = __half2float(r_norm[((size_t)m * n_q + qh) * D_REL + lane]);
            q_abs_arr[m] = seq0 + (IS_TREE ? d_tree_depths[m] : m);
        }
    }

    const float qk_scale_log2e = scale * LOG2E;
    const int64_t slot_ring_base = (int64_t)slot * ring_size;

    for (int ti = t0; ti < t1; ++ti)
    {
        const int k_base = win_lo + (ti << 4);
        const int k_cnt = min(16, hist_end - k_base);

        // Cooperative uint4 (8-half) load of 16 K + 16 V tokens -> 8 KB LDS
        for (int idx = tid; idx < 256; idx += nthreads)
        {
            const int t = idx >> 4;
            const int c8 = idx & 15;
            if (t < k_cnt)
            {
                const int rpos = (k_base + t) & ring_mask;
                const int64_t off = ((slot_ring_base + rpos) * n_kv + kv_head) * HEAD_DIM + (c8 << 3);
                reinterpret_cast<uint4*>(&sh_k[t][c8 << 3])[0] = *reinterpret_cast<const uint4*>(k_ring + off);
                reinterpret_cast<uint4*>(&sh_v[t][c8 << 3])[0] = *reinterpret_cast<const uint4*>(v_ring + off);
            }
        }
        __syncthreads();

        decode_attn_tile16<M_CAP, true, true, true>(
            q_h2, r_f, m_cur, l_cur, o0, o1, o2, o3,
            sh_k, sh_v, rel_proj_t, q_abs_arr,
            k_base, k_cnt, M, window_left, rel_extent, qk_scale_log2e, lane
        );
        __syncthreads();
    }

    if constexpr (IS_TREE)
    {
        if (split == 0)
        {
            for (int idx = tid; idx < M * 16; idx += nthreads)
            {
                const int j = idx >> 4;
                const int c8 = idx & 15;
                const size_t off = ((size_t)j * n_kv + kv_head) * HEAD_DIM + (c8 << 3);
                reinterpret_cast<uint4*>(&sh_k[j][c8 << 3])[0] = *reinterpret_cast<const uint4*>(k_tree_norm + off);
                reinterpret_cast<uint4*>(&sh_v[j][c8 << 3])[0] = *reinterpret_cast<const uint4*>(v_tree_norm + off);
            }
            __syncthreads();

            decode_attn_tree_keys<M_CAP, true>(
                q_h2, r_f, m_cur, l_cur, o0, o1, o2, o3,
                sh_k, sh_v, rel_proj_t, d_tree_depths, d_tree_attn_mask,
                M, window_left, rel_extent, qk_scale_log2e, lane
            );
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        if (m >= M) break;
        const size_t row = ((size_t)split * M + m) * n_q + qh;
        reinterpret_cast<float4*>(partial_o + row * HEAD_DIM)[lane] = make_float4(o0[m], o1[m], o2[m], o3[m]);
        if (lane == 0)
        {
            partial_ml[row * 2 + 0] = m_cur[m];
            partial_ml[row * 2 + 1] = l_cur[m];
        }
    }
}

// =============================================================================
// Kernel 14: Native HIP Wave32 Split-KV Global Paged Decode (All 6 KV Modes, Linear & Tree)
//   Grid: (n_kv, GLOBAL_SPLITS), Block: (group_size * 32), 8 KB LDS, 0 spills!
// =============================================================================

template <int M_CAP, int KV_MODE, bool IS_TREE>
__global__ __launch_bounds__(256)
void global_paged_decode_split_kernel(
    const half* __restrict__ q_norm,              // [M, n_q, 128]
    const half* __restrict__ r_norm,              // [M, n_q, 16]
    const half* __restrict__ rel_proj_t,          // [rel_extent, 16]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ k_qjl,
    const half* __restrict__ k_qjl_scales,
    const half* __restrict__ k_tree_norm,         // [M, n_kv, 128] (IS_TREE only)
    const half* __restrict__ v_tree_norm,
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_num_pages,
    const int32_t* __restrict__ d_tree_depths,
    const uint8_t* __restrict__ d_tree_attn_mask,
    float* __restrict__ partial_o,                // [num_splits, M, n_q, 128]
    float* __restrict__ partial_ml,               // [num_splits, M, n_q, 2]
    int M,
    int n_q,
    int n_kv,
    int page_size,
    int rel_extent,
    int num_splits,
    float scale,
    float poly_c0,
    float poly_c1
)
{
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_q / n_kv;
    if (kv_head >= n_kv || warp >= group_size) return;

    const int qh = kv_head * group_size + warp;
    const int seq0 = *d_seqlen;
    const int num_pages = *d_num_pages;
    const int hist_end = IS_TREE ? seq0 : (seq0 + M);
    const int n_tiles = (hist_end + 15) >> 4;
    const int tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
    const int t0 = split * tiles_per_split;
    const int t1 = min(t0 + tiles_per_split, n_tiles);

    if (t0 >= t1 && !(IS_TREE && split == 0))
    {
        if (lane == 0)
        {
            for (int m = 0; m < M; ++m)
            {
                const size_t ml_idx = (((size_t)split * M + m) * n_q + qh) * 2;
                partial_ml[ml_idx + 0] = -INFINITY;
                partial_ml[ml_idx + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ half sh_k[16][HEAD_DIM];
    __shared__ half sh_v[16][HEAD_DIM];

    half2 q_h2[M_CAP][2];
    float r_f[M_CAP];
    float m_cur[M_CAP], l_cur[M_CAP];
    float o0[M_CAP], o1[M_CAP], o2[M_CAP], o3[M_CAP];
    int q_abs_arr[M_CAP];

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        m_cur[m] = -INFINITY;
        l_cur[m] = 0.0f;
        o0[m] = o1[m] = o2[m] = o3[m] = 0.0f;
        r_f[m] = 0.0f;
        q_abs_arr[m] = seq0;
        if (m < M)
        {
            const uint2 qu = reinterpret_cast<const uint2*>(q_norm + ((size_t)m * n_q + qh) * HEAD_DIM)[lane];
            if constexpr (KV_MODE == 0)
            {
                q_h2[m][0] = *reinterpret_cast<const half2*>(&qu.x);
                q_h2[m][1] = *reinterpret_cast<const half2*>(&qu.y);
            }
            else
            {
                // Rotate Q once into H32 domain matching packed quantized KV cache!
                const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&qu.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&qu.y));
                float q0 = f01.x, q1 = f01.y, q2 = f23.x, q3 = f23.y;
                exl3_turbo4::had32_subgroup_norm(q0, q1, q2, q3, lane);
                q_h2[m][0] = __floats2half2_rn(q0, q1);
                q_h2[m][1] = __floats2half2_rn(q2, q3);
            }
            if (lane < D_REL)
                r_f[m] = __half2float(r_norm[((size_t)m * n_q + qh) * D_REL + lane]);
            q_abs_arr[m] = seq0 + (IS_TREE ? d_tree_depths[m] : m);
        }
    }

    const float qk_scale_log2e = scale * LOG2E;
    const int gpt = n_kv * 4;

    for (int ti = t0; ti < t1; ++ti)
    {
        const int k_base = ti << 4;
        const int k_cnt = min(16, hist_end - k_base);
        const int page_idx = k_base / page_size;
        const int page_off = k_base - page_idx * page_size;
        const int phys_page = (page_idx < num_pages) ? d_block_table[page_idx] : 0;
        const int64_t page_tok_base = (int64_t)phys_page * page_size + page_off;

        if constexpr (KV_MODE == 0)
        {
            const half* kc = static_cast<const half*>(k_cache);
            const half* vc = static_cast<const half*>(v_cache);
            for (int idx = tid; idx < 256; idx += nthreads)
            {
                const int t = idx >> 4;
                const int c8 = idx & 15;
                if (t < k_cnt)
                {
                    const int64_t off = ((page_tok_base + t) * n_kv + kv_head) * HEAD_DIM + (c8 << 3);
                    reinterpret_cast<uint4*>(&sh_k[t][c8 << 3])[0] = *reinterpret_cast<const uint4*>(kc + off);
                    reinterpret_cast<uint4*>(&sh_v[t][c8 << 3])[0] = *reinterpret_cast<const uint4*>(vc + off);
                }
            }
        }
        else
        {
            const int32_t* kc = static_cast<const int32_t*>(k_cache);
            const int32_t* vc = static_cast<const int32_t*>(v_cache);
            // 64 K-groups + 64 V-groups = 128 groups (1..2 ops/thread, 4x fewer scale/lo_word loads!)
            for (int idx = tid; idx < 128; idx += nthreads)
            {
                const bool load_v = (idx >= 64);
                const int gi = load_v ? (idx - 64) : idx;
                const int t = gi >> 2;
                const int g = gi & 3;
                if (t < k_cnt)
                {
                    const int grp = (kv_head << 2) + g;
                    const int64_t tok_row = page_tok_base + t;
                    if (!load_v)
                    {
                        dequant_group32_decode<KV_MODE, true, false>(
                            kc, k_scales, codebook, k_qjl, k_qjl_scales,
                            tok_row, gpt, grp, poly_c0, poly_c1, &sh_k[t][g << 5]
                        );
                    }
                    else
                    {
                        dequant_group32_decode<KV_MODE, false, false>(
                            vc, v_scales, codebook, nullptr, nullptr,
                            tok_row, gpt, grp, poly_c0, poly_c1, &sh_v[t][g << 5]
                        );
                    }
                }
            }
        }
        __syncthreads();

        // Fast unmasked interior path (>94% of tiles at 16K-256K: zero causal check, zero rel_proj load!)
        const bool is_interior = (k_cnt == 16) && ((seq0 - (k_base + 15)) >= rel_extent);
        if (is_interior)
        {
            decode_attn_tile16<M_CAP, false, false, false>(
                q_h2, r_f, m_cur, l_cur, o0, o1, o2, o3,
                sh_k, sh_v, rel_proj_t, q_abs_arr,
                k_base, 16, M, 0, rel_extent, qk_scale_log2e, lane
            );
        }
        else
        {
            decode_attn_tile16<M_CAP, true, false, true>(
                q_h2, r_f, m_cur, l_cur, o0, o1, o2, o3,
                sh_k, sh_v, rel_proj_t, q_abs_arr,
                k_base, k_cnt, M, 0, rel_extent, qk_scale_log2e, lane
            );
        }
        __syncthreads();
    }

    if constexpr (IS_TREE)
    {
        if (split == 0)
        {
            // Load M in-tree K/V tokens into sh_k/sh_v (apply H32 in-reg if KV_MODE >= 1!)
            for (int j = warp; j < M; j += group_size)
            {
                const size_t off = ((size_t)j * n_kv + kv_head) * HEAD_DIM;
                const uint2 ku = reinterpret_cast<const uint2*>(k_tree_norm + off)[lane];
                const uint2 vu = reinterpret_cast<const uint2*>(v_tree_norm + off)[lane];
                if constexpr (KV_MODE == 0)
                {
                    reinterpret_cast<uint2*>(&sh_k[j][lane << 2])[0] = ku;
                    reinterpret_cast<uint2*>(&sh_v[j][lane << 2])[0] = vu;
                }
                else
                {
                    float2 kf01 = __half22float2(*reinterpret_cast<const half2*>(&ku.x));
                    float2 kf23 = __half22float2(*reinterpret_cast<const half2*>(&ku.y));
                    exl3_turbo4::had32_subgroup_norm(kf01.x, kf01.y, kf23.x, kf23.y, lane);
                    store_h4(&sh_k[j][0], lane, make_float4(kf01.x, kf01.y, kf23.x, kf23.y));

                    float2 vf01 = __half22float2(*reinterpret_cast<const half2*>(&vu.x));
                    float2 vf23 = __half22float2(*reinterpret_cast<const half2*>(&vu.y));
                    exl3_turbo4::had32_subgroup_norm(vf01.x, vf01.y, vf23.x, vf23.y, lane);
                    store_h4(&sh_v[j][0], lane, make_float4(vf01.x, vf01.y, vf23.x, vf23.y));
                }
            }
            __syncthreads();

            decode_attn_tree_keys<M_CAP, false>(
                q_h2, r_f, m_cur, l_cur, o0, o1, o2, o3,
                sh_k, sh_v, rel_proj_t, d_tree_depths, d_tree_attn_mask,
                M, 0, rel_extent, qk_scale_log2e, lane
            );
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m)
    {
        if (m >= M) break;
        const size_t row = ((size_t)split * M + m) * n_q + qh;
        reinterpret_cast<float4*>(partial_o + row * HEAD_DIM)[lane] = make_float4(o0[m], o1[m], o2[m], o3[m]);
        if (lane == 0)
        {
            partial_ml[row * 2 + 0] = m_cur[m];
            partial_ml[row * 2 + 1] = l_cur[m];
        }
    }
}

// =============================================================================
// Kernel 13b & 14b: Zero-Spill RDNA3 WMMA Split-KV SWA & Global Decode (M=2..12)
//   Shares 16-token K/V tiles across ALL M=2..12 queries via native 16x16x16 WMMA!
//   29.25 KB LDS (<= 32 KB -> 2 WGs/WGP), ~80 VGPRs constant for ALL M=2..12.
// =============================================================================

template <bool IS_TREE>
__global__ __launch_bounds__(128)
void swa_ring_decode_split_wmma_kernel(
    const half* __restrict__ q_norm,
    const half* __restrict__ r_norm,
    const half* __restrict__ rel_proj_t,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    const half* __restrict__ k_tree_norm,
    const half* __restrict__ v_tree_norm,
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_tree_depths,
    const uint8_t* __restrict__ d_tree_attn_mask,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int M,
    int n_q,
    int n_kv,
    int ring_size,
    int window_left,
    int rel_extent,
    int num_splits,
    float scale
)
{
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_q / n_kv;
    if (kv_head >= n_kv || warp >= group_size) return;

    const int qh = kv_head * group_size + warp;
    const int slot = *d_slot;
    const int seq0 = *d_seqlen;
    const int ring_mask = ring_size - 1;

    const int win_lo = max(0, seq0 - window_left);
    const int hist_end = IS_TREE ? seq0 : (seq0 + M);
    const int total_win = max(0, hist_end - win_lo);
    const int n_tiles = (total_win + 15) >> 4;
    const int tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
    const int t0 = split * tiles_per_split;
    const int t1 = min(t0 + tiles_per_split, n_tiles);

    if (t0 >= t1 && !(IS_TREE && split == 0))
    {
        if (lane == 0)
        {
            for (int mi = 0; mi < M; ++mi)
            {
                const size_t ml_idx = (((size_t)split * M + mi) * n_q + qh) * 2;
                partial_ml[ml_idx + 0] = -INFINITY;
                partial_ml[ml_idx + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(32) half sh_q[4][16][WMMA_K_STRIDE];
    __shared__ __align__(32) half sh_r[4][16][D_REL];
    __shared__ __align__(32) half sh_k[16][WMMA_K_STRIDE];
    __shared__ __align__(32) half sh_vt[HEAD_DIM][WMMA_VT_STRIDE];

    // Stage each warp's Q[0..15, 128] & R[0..15, 16] into LDS (zero-pad m >= M)
    const uint2 z2 = make_uint2(0u, 0u);
    for (int mi = 0; mi < 16; ++mi)
    {
        if (mi < M)
        {
            reinterpret_cast<uint2*>(&sh_q[warp][mi][lane << 2])[0] =
                reinterpret_cast<const uint2*>(q_norm + ((size_t)mi * n_q + qh) * HEAD_DIM)[lane];
            if (lane < D_REL)
                sh_r[warp][mi][lane] = r_norm[((size_t)mi * n_q + qh) * D_REL + lane];
        }
        else
        {
            reinterpret_cast<uint2*>(&sh_q[warp][mi][lane << 2])[0] = z2;
            if (lane < D_REL)
                sh_r[warp][mi][lane] = __float2half(0.0f);
        }
    }

    const int m = lane & 15;
    const int col_base = lane >> 4;
    const bool lane_hi = (col_base != 0);
    const int depth_m = (m < M) ? (IS_TREE ? d_tree_depths[m] : m) : 0;
    const int q_abs_m = seq0 + depth_m;

    WmmaFragC o_frag[8];
    #pragma unroll
    for (int d_sub = 0; d_sub < 8; ++d_sub) o_frag[d_sub].clear();
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const float qk_scale_log2e = scale * LOG2E;
    const int64_t slot_ring_base = (int64_t)slot * ring_size;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const half h_zero = __float2half(0.0f);

    for (int ti = t0; ti < t1; ++ti)
    {
        const int k_base = win_lo + (ti << 4);
        const int k_cnt = min(16, hist_end - k_base);

        for (int idx = tid; idx < 256; idx += nthreads)
        {
            const int t = idx >> 4;
            const int c8 = idx & 15;
            const int d0 = c8 << 3;
            if (t < k_cnt)
            {
                const int rpos = (k_base + t) & ring_mask;
                const int64_t off = ((slot_ring_base + rpos) * n_kv + kv_head) * HEAD_DIM + d0;
                reinterpret_cast<uint4*>(&sh_k[t][d0])[0] = *reinterpret_cast<const uint4*>(k_ring + off);
                const uint4 vu = *reinterpret_cast<const uint4*>(v_ring + off);
                const half* vh = reinterpret_cast<const half*>(&vu);
                #pragma unroll
                for (int e = 0; e < 8; ++e) sh_vt[d0 + e][t] = vh[e];
            }
            else
            {
                reinterpret_cast<uint4*>(&sh_k[t][d0])[0] = z4;
                #pragma unroll
                for (int e = 0; e < 8; ++e) sh_vt[d0 + e][t] = h_zero;
            }
        }
        __syncthreads();

        decode_attn_tile16_wmma<true, true, true, false>(
            sh_q, sh_r, sh_k, sh_vt, rel_proj_t, d_tree_depths, d_tree_attn_mask,
            o_frag, m_cur, l_cur, warp, lane, m, col_base, lane_hi,
            q_abs_m, depth_m, k_base, k_cnt, M, window_left, rel_extent, qk_scale_log2e
        );
        __syncthreads();
    }

    if constexpr (IS_TREE)
    {
        if (split == 0)
        {
            for (int idx = tid; idx < 256; idx += nthreads)
            {
                const int j = idx >> 4;
                const int c8 = idx & 15;
                const int d0 = c8 << 3;
                if (j < M)
                {
                    const size_t off = ((size_t)j * n_kv + kv_head) * HEAD_DIM + d0;
                    reinterpret_cast<uint4*>(&sh_k[j][d0])[0] = *reinterpret_cast<const uint4*>(k_tree_norm + off);
                    const uint4 vu = *reinterpret_cast<const uint4*>(v_tree_norm + off);
                    const half* vh = reinterpret_cast<const half*>(&vu);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sh_vt[d0 + e][j] = vh[e];
                }
                else
                {
                    reinterpret_cast<uint4*>(&sh_k[j][d0])[0] = z4;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sh_vt[d0 + e][j] = h_zero;
                }
            }
            __syncthreads();

            decode_attn_tile16_wmma<true, true, true, true>(
                sh_q, sh_r, sh_k, sh_vt, rel_proj_t, d_tree_depths, d_tree_attn_mask,
                o_frag, m_cur, l_cur, warp, lane, m, col_base, lane_hi,
                q_abs_m, depth_m, 0, M, M, window_left, rel_extent, qk_scale_log2e
            );
        }
    }

    if (m < M)
    {
        const size_t row = ((size_t)split * M + m) * n_q + qh;
        float* po_row = partial_o + row * HEAD_DIM;
        #pragma unroll
        for (int d_sub = 0; d_sub < 8; ++d_sub)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                po_row[(d_sub << 4) + (i << 1) + col_base] = o_frag[d_sub][i];
        }
        if (!lane_hi)
        {
            partial_ml[row * 2 + 0] = m_cur;
            partial_ml[row * 2 + 1] = l_cur;
        }
    }
}

template <int KV_MODE, bool IS_TREE>
__global__ __launch_bounds__(128)
void global_paged_decode_split_wmma_kernel(
    const half* __restrict__ q_norm,
    const half* __restrict__ r_norm,
    const half* __restrict__ rel_proj_t,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ k_qjl,
    const half* __restrict__ k_qjl_scales,
    const half* __restrict__ k_tree_norm,
    const half* __restrict__ v_tree_norm,
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ d_block_table,
    const int32_t* __restrict__ d_num_pages,
    const int32_t* __restrict__ d_tree_depths,
    const uint8_t* __restrict__ d_tree_attn_mask,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int M,
    int n_q,
    int n_kv,
    int page_size,
    int rel_extent,
    int num_splits,
    float scale,
    float poly_c0,
    float poly_c1
)
{
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_size = n_q / n_kv;
    if (kv_head >= n_kv || warp >= group_size) return;

    const int qh = kv_head * group_size + warp;
    const int seq0 = *d_seqlen;
    const int num_pages = *d_num_pages;
    const int hist_end = IS_TREE ? seq0 : (seq0 + M);
    const int n_tiles = (hist_end + 15) >> 4;
    const int tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
    const int t0 = split * tiles_per_split;
    const int t1 = min(t0 + tiles_per_split, n_tiles);

    if (t0 >= t1 && !(IS_TREE && split == 0))
    {
        if (lane == 0)
        {
            for (int mi = 0; mi < M; ++mi)
            {
                const size_t ml_idx = (((size_t)split * M + mi) * n_q + qh) * 2;
                partial_ml[ml_idx + 0] = -INFINITY;
                partial_ml[ml_idx + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(32) half sh_q[4][16][WMMA_K_STRIDE];
    __shared__ __align__(32) half sh_r[4][16][D_REL];
    __shared__ __align__(32) half sh_k[16][WMMA_K_STRIDE];
    __shared__ __align__(32) half sh_vt[HEAD_DIM][WMMA_VT_STRIDE];

    const uint2 z2 = make_uint2(0u, 0u);
    for (int mi = 0; mi < 16; ++mi)
    {
        if (mi < M)
        {
            const uint2 qu = reinterpret_cast<const uint2*>(q_norm + ((size_t)mi * n_q + qh) * HEAD_DIM)[lane];
            if constexpr (KV_MODE == 0)
            {
                reinterpret_cast<uint2*>(&sh_q[warp][mi][lane << 2])[0] = qu;
            }
            else
            {
                const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&qu.x));
                const float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&qu.y));
                float q0 = f01.x, q1 = f01.y, q2 = f23.x, q3 = f23.y;
                exl3_turbo4::had32_subgroup_norm(q0, q1, q2, q3, lane);
                store_h4(&sh_q[warp][mi][0], lane, make_float4(q0, q1, q2, q3));
            }
            if (lane < D_REL)
                sh_r[warp][mi][lane] = r_norm[((size_t)mi * n_q + qh) * D_REL + lane];
        }
        else
        {
            reinterpret_cast<uint2*>(&sh_q[warp][mi][lane << 2])[0] = z2;
            if (lane < D_REL)
                sh_r[warp][mi][lane] = __float2half(0.0f);
        }
    }

    const int m = lane & 15;
    const int col_base = lane >> 4;
    const bool lane_hi = (col_base != 0);
    const int depth_m = (m < M) ? (IS_TREE ? d_tree_depths[m] : m) : 0;
    const int q_abs_m = seq0 + depth_m;

    WmmaFragC o_frag[8];
    #pragma unroll
    for (int d_sub = 0; d_sub < 8; ++d_sub) o_frag[d_sub].clear();
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const float qk_scale_log2e = scale * LOG2E;
    const int gpt = n_kv * 4;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const half h_zero = __float2half(0.0f);

    for (int ti = t0; ti < t1; ++ti)
    {
        const int k_base = ti << 4;
        const int k_cnt = min(16, hist_end - k_base);
        const int page_idx = k_base / page_size;
        const int page_off = k_base - page_idx * page_size;
        const int phys_page = (page_idx < num_pages) ? d_block_table[page_idx] : 0;
        const int64_t page_tok_base = (int64_t)phys_page * page_size + page_off;

        if constexpr (KV_MODE == 0)
        {
            const half* kc = static_cast<const half*>(k_cache);
            const half* vc = static_cast<const half*>(v_cache);
            for (int idx = tid; idx < 256; idx += nthreads)
            {
                const int t = idx >> 4;
                const int c8 = idx & 15;
                const int d0 = c8 << 3;
                if (t < k_cnt)
                {
                    const int64_t off = ((page_tok_base + t) * n_kv + kv_head) * HEAD_DIM + d0;
                    reinterpret_cast<uint4*>(&sh_k[t][d0])[0] = *reinterpret_cast<const uint4*>(kc + off);
                    const uint4 vu = *reinterpret_cast<const uint4*>(vc + off);
                    const half* vh = reinterpret_cast<const half*>(&vu);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sh_vt[d0 + e][t] = vh[e];
                }
                else
                {
                    reinterpret_cast<uint4*>(&sh_k[t][d0])[0] = z4;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) sh_vt[d0 + e][t] = h_zero;
                }
            }
        }
        else
        {
            const int32_t* kc = static_cast<const int32_t*>(k_cache);
            const int32_t* vc = static_cast<const int32_t*>(v_cache);
            // 64 K-groups + 64 V-groups = 128 groups (1..2 ops/thread, 4x fewer scale/lo_word loads!)
            for (int idx = tid; idx < 128; idx += nthreads)
            {
                const bool load_v = (idx >= 64);
                const int gi = load_v ? (idx - 64) : idx;
                const int t = gi >> 2;
                const int g = gi & 3;
                const int d_base = g << 5;
                if (t < k_cnt)
                {
                    const int grp = (kv_head << 2) + g;
                    const int64_t tok_row = page_tok_base + t;
                    if (!load_v)
                    {
                        dequant_group32_decode<KV_MODE, true, false>(
                            kc, k_scales, codebook, k_qjl, k_qjl_scales,
                            tok_row, gpt, grp, poly_c0, poly_c1, &sh_k[t][d_base]
                        );
                    }
                    else
                    {
                        dequant_group32_decode<KV_MODE, false, true, WMMA_VT_STRIDE>(
                            vc, v_scales, codebook, nullptr, nullptr,
                            tok_row, gpt, grp, poly_c0, poly_c1, &sh_vt[d_base][t]
                        );
                    }
                }
                else
                {
                    if (!load_v)
                    {
                        #pragma unroll
                        for (int w = 0; w < 4; ++w)
                            reinterpret_cast<uint4*>(&sh_k[t][d_base + (w << 3)])[0] = z4;
                    }
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j)
                            sh_vt[d_base + j][t] = h_zero;
                    }
                }
            }
        }
        __syncthreads();

        const bool is_interior = (k_cnt == 16) && ((seq0 - (k_base + 15)) >= rel_extent);
        if (is_interior)
        {
            decode_attn_tile16_wmma<false, false, false, false>(
                sh_q, sh_r, sh_k, sh_vt, rel_proj_t, d_tree_depths, d_tree_attn_mask,
                o_frag, m_cur, l_cur, warp, lane, m, col_base, lane_hi,
                q_abs_m, depth_m, k_base, 16, M, 0, rel_extent, qk_scale_log2e
            );
        }
        else
        {
            decode_attn_tile16_wmma<true, false, true, false>(
                sh_q, sh_r, sh_k, sh_vt, rel_proj_t, d_tree_depths, d_tree_attn_mask,
                o_frag, m_cur, l_cur, warp, lane, m, col_base, lane_hi,
                q_abs_m, depth_m, k_base, k_cnt, M, 0, rel_extent, qk_scale_log2e
            );
        }
        __syncthreads();
    }

    if constexpr (IS_TREE)
    {
        if (split == 0)
        {
            for (int j = warp; j < 16; j += group_size)
            {
                const int d0 = lane << 2;
                if (j < M)
                {
                    const size_t off = ((size_t)j * n_kv + kv_head) * HEAD_DIM;
                    const uint2 ku = reinterpret_cast<const uint2*>(k_tree_norm + off)[lane];
                    const uint2 vu = reinterpret_cast<const uint2*>(v_tree_norm + off)[lane];
                    if constexpr (KV_MODE == 0)
                    {
                        reinterpret_cast<uint2*>(&sh_k[j][d0])[0] = ku;
                        const half* vh = reinterpret_cast<const half*>(&vu);
                        sh_vt[d0 + 0][j] = vh[0];
                        sh_vt[d0 + 1][j] = vh[1];
                        sh_vt[d0 + 2][j] = vh[2];
                        sh_vt[d0 + 3][j] = vh[3];
                    }
                    else
                    {
                        float2 kf01 = __half22float2(*reinterpret_cast<const half2*>(&ku.x));
                        float2 kf23 = __half22float2(*reinterpret_cast<const half2*>(&ku.y));
                        exl3_turbo4::had32_subgroup_norm(kf01.x, kf01.y, kf23.x, kf23.y, lane);
                        store_h4(&sh_k[j][0], lane, make_float4(kf01.x, kf01.y, kf23.x, kf23.y));

                        float2 vf01 = __half22float2(*reinterpret_cast<const half2*>(&vu.x));
                        float2 vf23 = __half22float2(*reinterpret_cast<const half2*>(&vu.y));
                        exl3_turbo4::had32_subgroup_norm(vf01.x, vf01.y, vf23.x, vf23.y, lane);
                        sh_vt[d0 + 0][j] = __float2half_rn(vf01.x);
                        sh_vt[d0 + 1][j] = __float2half_rn(vf01.y);
                        sh_vt[d0 + 2][j] = __float2half_rn(vf23.x);
                        sh_vt[d0 + 3][j] = __float2half_rn(vf23.y);
                    }
                }
                else
                {
                    reinterpret_cast<uint2*>(&sh_k[j][d0])[0] = z2;
                    sh_vt[d0 + 0][j] = h_zero;
                    sh_vt[d0 + 1][j] = h_zero;
                    sh_vt[d0 + 2][j] = h_zero;
                    sh_vt[d0 + 3][j] = h_zero;
                }
            }
            __syncthreads();

            decode_attn_tile16_wmma<true, false, true, true>(
                sh_q, sh_r, sh_k, sh_vt, rel_proj_t, d_tree_depths, d_tree_attn_mask,
                o_frag, m_cur, l_cur, warp, lane, m, col_base, lane_hi,
                q_abs_m, depth_m, 0, M, M, 0, rel_extent, qk_scale_log2e
            );
        }
    }

    if (m < M)
    {
        const size_t row = ((size_t)split * M + m) * n_q + qh;
        float* po_row = partial_o + row * HEAD_DIM;
        #pragma unroll
        for (int d_sub = 0; d_sub < 8; ++d_sub)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                po_row[(d_sub << 4) + (i << 1) + col_base] = o_frag[d_sub][i];
        }
        if (!lane_hi)
        {
            partial_ml[row * 2 + 0] = m_cur;
            partial_ml[row * 2 + 1] = l_cur;
        }
    }
}

template <bool IS_TREE>
inline void dispatch_global_attn_wmma_mode(
    int kv_mode,
    const half* q_norm, const half* r_norm, const half* rel_proj_t,
    const void* k_cache, const void* v_cache,
    const half* k_scales, const half* v_scales, const float* codebook,
    const int32_t* k_qjl, const half* k_qjl_scales,
    const half* k_tree_norm, const half* v_tree_norm,
    const int32_t* d_seqlen, const int32_t* d_block_table, const int32_t* d_num_pages,
    const int32_t* d_tree_depths, const uint8_t* d_tree_attn_mask,
    float* partial_o, float* partial_ml,
    int M, int n_q, int n_kv, int page_size, int rel_extent, int num_splits,
    float scale, float poly_c0, float poly_c1, dim3 grid, dim3 block, hipStream_t stream
)
{
    switch (kv_mode)
    {
        case 0: hipLaunchKernelGGL((global_paged_decode_split_wmma_kernel<0, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 1: hipLaunchKernelGGL((global_paged_decode_split_wmma_kernel<1, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 2: hipLaunchKernelGGL((global_paged_decode_split_wmma_kernel<2, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 3: hipLaunchKernelGGL((global_paged_decode_split_wmma_kernel<3, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 4: hipLaunchKernelGGL((global_paged_decode_split_wmma_kernel<4, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 5: hipLaunchKernelGGL((global_paged_decode_split_wmma_kernel<5, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        default: TORCH_CHECK(false, "Inkling2DecodeRunner: unsupported kv_mode ", kv_mode);
    }
}

template <int M_CAP, bool IS_TREE>
inline void dispatch_global_attn_mode(
    int kv_mode,
    const half* q_norm, const half* r_norm, const half* rel_proj_t,
    const void* k_cache, const void* v_cache,
    const half* k_scales, const half* v_scales, const float* codebook,
    const int32_t* k_qjl, const half* k_qjl_scales,
    const half* k_tree_norm, const half* v_tree_norm,
    const int32_t* d_seqlen, const int32_t* d_block_table, const int32_t* d_num_pages,
    const int32_t* d_tree_depths, const uint8_t* d_tree_attn_mask,
    float* partial_o, float* partial_ml,
    int M, int n_q, int n_kv, int page_size, int rel_extent, int num_splits,
    float scale, float poly_c0, float poly_c1, dim3 grid, dim3 block, hipStream_t stream
)
{
    switch (kv_mode)
    {
        case 0: hipLaunchKernelGGL((global_paged_decode_split_kernel<M_CAP, 0, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 1: hipLaunchKernelGGL((global_paged_decode_split_kernel<M_CAP, 1, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 2: hipLaunchKernelGGL((global_paged_decode_split_kernel<M_CAP, 2, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 3: hipLaunchKernelGGL((global_paged_decode_split_kernel<M_CAP, 3, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 4: hipLaunchKernelGGL((global_paged_decode_split_kernel<M_CAP, 4, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        case 5: hipLaunchKernelGGL((global_paged_decode_split_kernel<M_CAP, 5, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1); break;
        default: TORCH_CHECK(false, "Inkling2DecodeRunner: unsupported kv_mode ", kv_mode);
    }
}

template <bool IS_TREE>
inline void launch_swa_decode_split(
    const half* q_norm, const half* r_norm, const half* rel_proj_t,
    const half* k_ring, const half* v_ring,
    const half* k_tree_norm, const half* v_tree_norm,
    const int32_t* d_slot, const int32_t* d_seqlen,
    const int32_t* d_tree_depths, const uint8_t* d_tree_attn_mask,
    float* partial_o, float* partial_ml,
    int M, int n_q, int n_kv, int ring_size, int window_left, int rel_extent,
    int num_splits, float scale, hipStream_t stream
)
{
    const int group_size = n_q / n_kv;
    dim3 grid(n_kv, num_splits);
    dim3 block(group_size * 32);
    if (M == 1)
        hipLaunchKernelGGL((swa_ring_decode_split_kernel<1, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_ring, v_ring, k_tree_norm, v_tree_norm, d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, ring_size, window_left, rel_extent, num_splits, scale);
    else if (group_size <= 4)
        hipLaunchKernelGGL((swa_ring_decode_split_wmma_kernel<IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_ring, v_ring, k_tree_norm, v_tree_norm, d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, ring_size, window_left, rel_extent, num_splits, scale);
    else if (M <= 4)
        hipLaunchKernelGGL((swa_ring_decode_split_kernel<4, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_ring, v_ring, k_tree_norm, v_tree_norm, d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, ring_size, window_left, rel_extent, num_splits, scale);
    else if (M <= 6)
        hipLaunchKernelGGL((swa_ring_decode_split_kernel<6, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_ring, v_ring, k_tree_norm, v_tree_norm, d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, ring_size, window_left, rel_extent, num_splits, scale);
    else if (M <= 8)
        hipLaunchKernelGGL((swa_ring_decode_split_kernel<8, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_ring, v_ring, k_tree_norm, v_tree_norm, d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, ring_size, window_left, rel_extent, num_splits, scale);
    else
        hipLaunchKernelGGL((swa_ring_decode_split_kernel<12, IS_TREE>), grid, block, 0, stream, q_norm, r_norm, rel_proj_t, k_ring, v_ring, k_tree_norm, v_tree_norm, d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, ring_size, window_left, rel_extent, num_splits, scale);
}

template <bool IS_TREE>
inline void launch_global_decode_split(
    int kv_mode,
    const half* q_norm, const half* r_norm, const half* rel_proj_t,
    const void* k_cache, const void* v_cache,
    const half* k_scales, const half* v_scales, const float* codebook,
    const int32_t* k_qjl, const half* k_qjl_scales,
    const half* k_tree_norm, const half* v_tree_norm,
    const int32_t* d_seqlen, const int32_t* d_block_table, const int32_t* d_num_pages,
    const int32_t* d_tree_depths, const uint8_t* d_tree_attn_mask,
    float* partial_o, float* partial_ml,
    int M, int n_q, int n_kv, int page_size, int rel_extent, int num_splits,
    float scale, float poly_c0, float poly_c1, hipStream_t stream
)
{
    const int group_size = n_q / n_kv;
    dim3 grid(n_kv, num_splits);
    dim3 block(group_size * 32);
    if (M == 1)
        dispatch_global_attn_mode<1, IS_TREE>(kv_mode, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1, grid, block, stream);
    else if (group_size <= 4)
        dispatch_global_attn_wmma_mode<IS_TREE>(kv_mode, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1, grid, block, stream);
    else if (M <= 4)
        dispatch_global_attn_mode<4, IS_TREE>(kv_mode, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1, grid, block, stream);
    else if (M <= 6)
        dispatch_global_attn_mode<6, IS_TREE>(kv_mode, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1, grid, block, stream);
    else if (M <= 8)
        dispatch_global_attn_mode<8, IS_TREE>(kv_mode, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1, grid, block, stream);
    else
        dispatch_global_attn_mode<12, IS_TREE>(kv_mode, q_norm, r_norm, rel_proj_t, k_cache, v_cache, k_scales, v_scales, codebook, k_qjl, k_qjl_scales, k_tree_norm, v_tree_norm, d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask, partial_o, partial_ml, M, n_q, n_kv, page_size, rel_extent, num_splits, scale, poly_c0, poly_c1, grid, block, stream);
}

// =============================================================================
// Kernel 15: Fused Split-KV Combine + Sink + Optional H32(O) + mul_sigmoid + wo_had_in!
//   1 warp per (m, q_head) -> directly outputs d_wo_had_in[m, q_head*128 .. +127] (FP16).
//   Eliminates d_attn_out HBM round-trip and saves 96 launches/forward!
// =============================================================================

template <bool APPLY_H32_OUT>
__global__ __launch_bounds__(32)
void attn_combine_mul_sigmoid_wo_had_in_kernel(
    const float* __restrict__ partial_o,   // [num_splits, M, n_q, 128]
    const float* __restrict__ partial_ml,  // [num_splits, M, n_q, 2]
    const float* __restrict__ sinks,       // [M, n_q] fp32
    const half* __restrict__ gate_raw,     // [M, n_q * 128] fp16
    const half* __restrict__ wo_suh,       // [n_q * 128] fp16
    half* __restrict__ wo_had_in_out,      // [M, n_q * 128] fp16
    int M,
    int n_q,
    int num_splits
)
{
    const int idx = blockIdx.x;  // 0 .. M * n_q - 1
    if (idx >= M * n_q) return;
    const int lane = threadIdx.x;
    const int m = idx / n_q;
    const int qh = idx - m * n_q;

    const float sink_l2 = sinks[(size_t)m * n_q + qh] * LOG2E;
    float m_max = sink_l2;
    for (int s = 0; s < num_splits; ++s)
    {
        const size_t row = ((size_t)s * M + m) * n_q + qh;
        const float ms = partial_ml[row * 2 + 0];
        if (ms > m_max) m_max = ms;
    }

    float l_tot = exp2f(sink_l2 - m_max);
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s)
    {
        const size_t row = ((size_t)s * M + m) * n_q + qh;
        const float ms = partial_ml[row * 2 + 0];
        if (ms > NEG_INF_GUARD)
        {
            const float ls = partial_ml[row * 2 + 1];
            const float w = exp2f(ms - m_max);
            l_tot += w * ls;
            const float4 po = reinterpret_cast<const float4*>(partial_o + row * HEAD_DIM)[lane];
            o_acc.x = fmaf(w, po.x, o_acc.x);
            o_acc.y = fmaf(w, po.y, o_acc.y);
            o_acc.z = fmaf(w, po.z, o_acc.z);
            o_acc.w = fmaf(w, po.w, o_acc.w);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float o0 = o_acc.x * inv_l;
    float o1 = o_acc.y * inv_l;
    float o2 = o_acc.z * inv_l;
    float o3 = o_acc.w * inv_l;

    if constexpr (APPLY_H32_OUT)
        exl3_turbo4::had32_subgroup_norm(o0, o1, o2, o3, lane);

    // Match eager FP16 attn_out -> mul_sigmoid_ -> FP16 -> wo.suh -> had_128
    const half2 oh0 = __floats2half2_rn(o0, o1);
    const half2 oh1 = __floats2half2_rn(o2, o3);
    const float2 of0 = __half22float2(oh0);
    const float2 of1 = __half22float2(oh1);

    const size_t q_off = ((size_t)m * n_q + qh) * HEAD_DIM;
    const uint2 gu = reinterpret_cast<const uint2*>(gate_raw + q_off)[lane];
    const float2 gf0 = __half22float2(*reinterpret_cast<const half2*>(&gu.x));
    const float2 gf1 = __half22float2(*reinterpret_cast<const half2*>(&gu.y));

    const half2 g0 = __floats2half2_rn(
        of0.x / (1.0f + __expf(-gf0.x)),
        of0.y / (1.0f + __expf(-gf0.y))
    );
    const half2 g1 = __floats2half2_rn(
        of1.x / (1.0f + __expf(-gf1.x)),
        of1.y / (1.0f + __expf(-gf1.y))
    );

    const uint2 sc_u = reinterpret_cast<const uint2*>(wo_suh + (size_t)qh * HEAD_DIM)[lane];
    const half2 a0 = __hmul2(g0, *reinterpret_cast<const half2*>(&sc_u.x));
    const half2 a1 = __hmul2(g1, *reinterpret_cast<const half2*>(&sc_u.y));
    const float2 fa0 = __half22float2(a0);
    const float2 fa1 = __half22float2(a1);
    float h0 = fa0.x, h1 = fa0.y, h2 = fa1.x, h3 = fa1.y;
    had128_f32_inplace(h0, h1, h2, h3, lane);

    const half2 r0 = __floats2half2_rn(h0, h1);
    const half2 r1 = __floats2half2_rn(h2, h3);
    uint2 out_u;
    out_u.x = *reinterpret_cast<const uint32_t*>(&r0);
    out_u.y = *reinterpret_cast<const uint32_t*>(&r1);
    reinterpret_cast<uint2*>(wo_had_in_out + q_off)[lane] = out_u;
}

// =============================================================================
// Kernel 16: Tree Commit Kernels (commit_tree_path: 0 target re-runs, 0 rollback)
// =============================================================================

template <bool SRC_IS_F16>
__global__ __launch_bounds__(64)
void commit_conv_buf_kernel(
    const void* __restrict__ staged_raw,       // [M_tree, C] fp16 or fp32
    float* __restrict__ conv_buf,              // [max_bsz, C, hist_len]
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ accepted_nodes,// [L]
    int L,
    int C,
    int hist_len
)
{
    const int c = blockIdx.x * 64 + threadIdx.x;
    if (c >= C || L <= 0) return;

    const int slot = *d_slot;
    const size_t buf_base = ((size_t)slot * C + c) * hist_len;

    float old_prev[STATE_LEN];
    if (L < STATE_LEN)
    {
        for (int j = 0; j < STATE_LEN; ++j)
            old_prev[j] = conv_buf[buf_base + j];
    }

    float new_tail[STATE_LEN];
    for (int j = 0; j < STATE_LEN; ++j)
    {
        const int src = L - STATE_LEN + j;
        if (src >= 0)
        {
            const int node = accepted_nodes[src];
            const size_t idx = (size_t)node * C + c;
            new_tail[j] = SRC_IS_F16
                ? __half2float(static_cast<const half*>(staged_raw)[idx])
                : static_cast<const float*>(staged_raw)[idx];
        }
        else
        {
            new_tail[j] = old_prev[STATE_LEN + src];
        }
    }
    for (int j = 0; j < STATE_LEN; ++j)
        conv_buf[buf_base + j] = new_tail[j];
}

__global__ __launch_bounds__(256)
void commit_swa_ring_kernel(
    const half* __restrict__ staged_k_norm,    // [M_tree, n_kv, 128]
    const half* __restrict__ staged_v_norm,
    half* __restrict__ k_ring,                 // [max_bsz, ring_size, n_kv, 128]
    half* __restrict__ v_ring,
    const int32_t* __restrict__ d_slot,
    const int32_t* __restrict__ d_seqlen,
    const int32_t* __restrict__ accepted_nodes,// [L]
    int L,
    int n_kv,
    int ring_size
)
{
    const int t = blockIdx.x;
    const int kv_head = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= L || kv_head >= n_kv) return;

    const int slot = *d_slot;
    const int seq0 = *d_seqlen;
    const int node = accepted_nodes[t];
    const int rpos = (seq0 + t) & (ring_size - 1);

    const size_t src_off = ((size_t)node * n_kv + kv_head) * HEAD_DIM;
    const size_t dst_off = (((size_t)slot * ring_size + rpos) * n_kv + kv_head) * HEAD_DIM;
    reinterpret_cast<uint2*>(k_ring + dst_off)[lane] = reinterpret_cast<const uint2*>(staged_k_norm + src_off)[lane];
    reinterpret_cast<uint2*>(v_ring + dst_off)[lane] = reinterpret_cast<const uint2*>(staged_v_norm + src_off)[lane];
}

__global__ __launch_bounds__(32)
void cast_i64_to_i32_kernel(const int64_t* __restrict__ src, int32_t* __restrict__ dst, int n)
{
    const int i = threadIdx.x;
    if (i < n) dst[i] = (int32_t)src[i];
}

__global__ __launch_bounds__(32)
void write_scalar_i32_kernel(int32_t* __restrict__ dst, int32_t val)
{
    if (threadIdx.x == 0) *dst = val;
}

}  // anonymous namespace

// =============================================================================
// Inkling2DecodeRunner::Impl
// =============================================================================

struct Inkling2DecodeRunner::Impl
{
    struct Exl3MatDesc {
        const uint16_t* trellis = nullptr;
        const half* suh = nullptr;
        const half* svh = nullptr;
        int K = 0;
        int cb = 0;
        int out_features = 0;
    };

    struct MsgGateDesc {
        const void* down_w = nullptr;
        const void* forget_w = nullptr;
        const void* gain_w = nullptr;
        int down_tag = DT_BF16;
        int fg_tag = DT_BF16;
    };

    struct LayerDesc {
        bool registered = false;
        bool is_local = true;
        bool is_loop_layer = false;
        bool is_block_boundary = false;
        float sconv_inv_scale_kv = 1.0f;
        float sconv_inv_scale_res = 1.0f;

        const float* attn_query = nullptr;  // [1 or 3, H] fp32 or nullptr
        const float* mlp_query = nullptr;   // [1, H] fp32
        const void* attn_norm_w = nullptr;  // [H] or [3, H]
        int attn_norm_tag = DT_F16;
        const void* mlp_norm_w = nullptr;   // [H]
        int mlp_norm_tag = DT_F16;

        MsgGateDesc q_gate, k_gate, v_gate, mlp_gate;

        // 0=wq, 1=gate, 2=wr, 3=wk, 4=wv, 5=wo
        Exl3MatDesc attn_mats[6];

        const half* sink_w_t = nullptr;     // [n_q, H] fp16
        const half* sink_bias = nullptr;    // [n_q] fp16 or nullptr
        const float* q_scale_f32 = nullptr; // [128] fp32
        const float* rel_scale_f32 = nullptr; // [16] fp32
        const half* rel_proj_h_t = nullptr; // [rel_extent, 16] fp16

        const float* k_sconv_w = nullptr;   // [kv_dim, 4] fp32
        const float* v_sconv_w = nullptr;
        const void* k_wproj = nullptr;      // [n_kv*4, H] global only
        const void* v_wproj = nullptr;
        int wproj_tag = DT_BF16;
        const float* attn_sconv_w = nullptr;// [H, 4] fp32
        const float* mlp_sconv_w = nullptr; // [H, 4] fp32

        Exl3MoeLayerDesc moe_desc{};

        // Keep owned/referenced tensors alive
        std::vector<at::Tensor> kept;
    };

    struct VisitCacheDesc {
        bool bound = false;
        float* conv_k = nullptr;
        float* conv_v = nullptr;
        float* conv_attn = nullptr;
        float* conv_mlp = nullptr;
        int hist_len_k = 0;
        int hist_len_v = 0;
        int hist_len_attn = 0;
        int hist_len_mlp = 0;

        // Local SWA ring
        half* k_ring = nullptr;
        half* v_ring = nullptr;
        int ring_size = 0;

        // Global paged KV
        int kv_mode = 0;
        int page_size = 256;
        float poly_c0 = 0.0f;
        float poly_c1 = 0.0f;
        void* k_cache = nullptr;
        void* v_cache = nullptr;
        half* k_scales = nullptr;
        half* v_scales = nullptr;
        const float* codebook = nullptr;
        int32_t* k_qjl = nullptr;
        half* k_qjl_scales = nullptr;
        int8_t* k_min_i8 = nullptr;
        int8_t* k_max_i8 = nullptr;
        half* k_sum_scale = nullptr;

        std::vector<at::Tensor> kept;
    };

    struct GraphKey {
        int M = 0;
        int x_in_tag = DT_F16;
        bool is_tree = false;
        bool save_history = false;
        bool save_tree_staging = false;
        uint64_t export_mask = 0;

        bool operator==(const GraphKey& o) const
        {
            return M == o.M && x_in_tag == o.x_in_tag && is_tree == o.is_tree &&
                   save_history == o.save_history &&
                   save_tree_staging == o.save_tree_staging && export_mask == o.export_mask;
        }
    };

    struct GraphKeyHash {
        size_t operator()(const GraphKey& k) const
        {
            size_t h = (size_t)k.M;
            h = (h * 31u) ^ (size_t)k.x_in_tag;
            h = (h * 31u) ^ (size_t)k.is_tree;
            h = (h * 31u) ^ (size_t)k.save_history;
            h = (h * 31u) ^ (size_t)k.save_tree_staging;
            h = (h * 1315423911u) ^ (size_t)k.export_mask;
            return h;
        }
    };

    struct CapturedGraph {
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
    };

    // Model geometry
    int device_index = 0;
    int H = 0;
    int num_layers = 0;
    int n_q = 0;
    int n_kv = 0;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window = 1024;
    int gate_rank = 64;
    int loop_start = 6;
    int loop_end = 18;
    int loop_num_passes = 3;
    int block_size = 6;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip = 22.627417f;
    float rel_l2_clip = 8.0f;
    int log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    float sm_scale = 0.088388347648f;

    std::vector<int> layer_map;
    std::vector<int> visit_instance;
    int total_visits = 0;

    // Top-level model weights
    const void* embed_norm_w = nullptr;
    int embed_norm_tag = DT_F16;
    const float* merged_msg_queries = nullptr;  // [num_loop_layers, 4, H] fp32
    const float* final_output_query = nullptr;  // [H] fp32
    const void* final_norm_w = nullptr;
    int final_norm_tag = DT_F16;
    std::vector<at::Tensor> top_kept;

    std::vector<LayerDesc> layers;
    std::vector<VisitCacheDesc> visit_caches;

    // Static scratch arena (allocated once; 0 per-step allocations!)
    at::Tensor arena_tensor;
    size_t arena_bytes = 0;

    // Static arena pointers
    void* d_x_in = nullptr;               // [MAX_M, H] fp32 / fp16 / bf16
    int32_t* d_slot = nullptr;
    int32_t* d_seqlen = nullptr;
    int32_t* d_block_table = nullptr;
    int32_t* d_num_pages = nullptr;
    int32_t* d_tree_depths = nullptr;
    uint8_t* d_tree_attn_mask = nullptr;
    int32_t* d_tree_sconv_parents = nullptr;
    int32_t* d_accepted_nodes = nullptr;

    half* d_x_cur = nullptr;
    half* d_block_states = nullptr;       // [MAX_BLOCKS, MAX_M, H]
    half* d_pre_loop_h = nullptr;
    half* d_pre_loop_blocks = nullptr;    // [MAX_BLOCKS, MAX_M, H]
    half* d_prev_pass_h = nullptr;
    half* d_prev_pass_blocks = nullptr;   // [MAX_BLOCKS, MAX_M, H]
    float* d_residual = nullptr;          // [MAX_M, H]

    float* d_messages = nullptr;          // [4, MAX_M, H]
    float* d_attn_h = nullptr;            // [3, MAX_M, H]
    float* d_mix_tmp = nullptr;           // [3, MAX_M, H]
    half* d_qkv_in = nullptr;             // [3, MAX_M, H]
    float* d_mlp_h = nullptr;             // [MAX_M, H]
    half* d_mlp_in = nullptr;             // [MAX_M, H]
    float* d_msg_g = nullptr;             // [3, MAX_M, gate_rank]

    half* d_a_had = nullptr;              // [5, MAX_M, H]
    float* d_sinks = nullptr;             // [MAX_M, n_q]
    float* d_qkv_partial = nullptr;       // [QKV_SPLIT_K, MAX_M, qkv_total_n]
    half* d_q_raw = nullptr;              // [MAX_M, q_dim]
    half* d_gate_raw = nullptr;           // [MAX_M, q_dim]
    half* d_r_raw = nullptr;              // [MAX_M, r_dim]
    half* d_k_raw = nullptr;              // [MAX_M, kv_dim]
    half* d_v_raw = nullptr;              // [MAX_M, kv_dim]
    float* d_dyn_w = nullptr;             // [2, MAX_M, n_kv, 4]
    half* d_q_norm = nullptr;             // [MAX_M, n_q, 128]
    half* d_r_norm = nullptr;             // [MAX_M, n_q, 16]
    half* d_k_norm = nullptr;             // [MAX_M, n_kv, 128]
    half* d_v_norm = nullptr;             // [MAX_M, n_kv, 128]

    float* d_attn_partial_o = nullptr;    // [GLOBAL_SPLITS, MAX_M, n_q, 128]
    float* d_attn_partial_ml = nullptr;   // [GLOBAL_SPLITS, MAX_M, n_q, 2]
    half* d_wo_had_in = nullptr;          // [MAX_M, q_dim]
    float* d_wo_partial = nullptr;        // [WO_SPLIT_K, MAX_M, H]
    float* d_mlp_out = nullptr;           // [MAX_M, H]

    half* d_out_hidden = nullptr;         // [MAX_M, H]
    half* d_export_buf = nullptr;         // [MAX_EXPORTS, MAX_M, H]

    // MoE workspace (allocated lazily once when first layer registers MoE dims)
    at::Tensor moe_ws_tensor;
    uint8_t* d_moe_ws = nullptr;
    size_t moe_ws_bytes = 0;

    // Optional lazy tree staging arena (allocated only on first save_tree_staging=True)
    at::Tensor tree_stage_tensor;
    half* d_tree_k_raw = nullptr;         // [total_visits, MAX_M, kv_dim]
    half* d_tree_v_raw = nullptr;
    half* d_tree_k_norm = nullptr;        // [total_visits, MAX_M, kv_dim]
    half* d_tree_v_norm = nullptr;
    float* d_tree_attn_raw = nullptr;     // [total_visits, MAX_M, H]
    float* d_tree_mlp_raw = nullptr;      // [total_visits, MAX_M, H]
    bool last_tree_staged = false;
    int last_tree_M = 0;
    std::vector<at::Tensor> last_tree_exports;

    // Private non-blocking capture/replay stream & directional sync events
    hipStream_t capture_stream = nullptr;
    hipEvent_t sync_ev_in = nullptr;
    hipEvent_t sync_ev_out = nullptr;
    std::unordered_map<GraphKey, CapturedGraph, GraphKeyHash> graphs;
    int64_t graph_hits = 0;
    int64_t graph_captures = 0;

    void alloc_arena()
    {
        const int q_dim = n_q * head_dim;
        const int kv_dim = n_kv * head_dim;
        const int r_dim = n_q * d_rel;
        const int qkv_total_n = 2 * q_dim + r_dim + 2 * kv_dim;

        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = align256(off + bytes);
            return cur;
        };

        const size_t o_x_in       = reserve((size_t)MAX_M * H * sizeof(float));
        const size_t o_slot       = reserve(sizeof(int32_t));
        const size_t o_seqlen     = reserve(sizeof(int32_t));
        const size_t o_bt         = reserve((size_t)MAX_PAGES * sizeof(int32_t));
        const size_t o_num_pages  = reserve(sizeof(int32_t));
        const size_t o_t_depths   = reserve((size_t)MAX_M * sizeof(int32_t));
        const size_t o_t_mask     = reserve((size_t)MAX_M * MAX_M * sizeof(uint8_t));
        const size_t o_t_parents  = reserve((size_t)MAX_M * 3 * sizeof(int32_t));
        const size_t o_accepted   = reserve((size_t)MAX_M * sizeof(int32_t));

        const size_t o_x_cur      = reserve((size_t)MAX_M * H * sizeof(half));
        const size_t o_blk_st     = reserve((size_t)MAX_BLOCKS * MAX_M * H * sizeof(half));
        const size_t o_pre_h      = reserve((size_t)MAX_M * H * sizeof(half));
        const size_t o_pre_blk    = reserve((size_t)MAX_BLOCKS * MAX_M * H * sizeof(half));
        const size_t o_prev_h     = reserve((size_t)MAX_M * H * sizeof(half));
        const size_t o_prev_blk   = reserve((size_t)MAX_BLOCKS * MAX_M * H * sizeof(half));
        const size_t o_residual   = reserve((size_t)MAX_M * H * sizeof(float));

        const size_t o_messages   = reserve((size_t)4 * MAX_M * H * sizeof(float));
        const size_t o_attn_h     = reserve((size_t)3 * MAX_M * H * sizeof(float));
        const size_t o_mix_tmp    = reserve((size_t)3 * MAX_M * H * sizeof(float));
        const size_t o_qkv_in     = reserve((size_t)3 * MAX_M * H * sizeof(half));
        const size_t o_mlp_h      = reserve((size_t)MAX_M * H * sizeof(float));
        const size_t o_mlp_in     = reserve((size_t)MAX_M * H * sizeof(half));
        const size_t o_msg_g      = reserve((size_t)3 * MAX_M * gate_rank * sizeof(float));

        const size_t o_a_had      = reserve((size_t)5 * MAX_M * H * sizeof(half));
        const size_t o_sinks      = reserve((size_t)MAX_M * n_q * sizeof(float));
        const size_t o_qkv_part   = reserve((size_t)QKV_SPLIT_K * MAX_M * qkv_total_n * sizeof(float));
        const size_t o_q_raw      = reserve((size_t)MAX_M * q_dim * sizeof(half));
        const size_t o_gate_raw   = reserve((size_t)MAX_M * q_dim * sizeof(half));
        const size_t o_r_raw      = reserve((size_t)MAX_M * r_dim * sizeof(half));
        const size_t o_k_raw      = reserve((size_t)MAX_M * kv_dim * sizeof(half));
        const size_t o_v_raw      = reserve((size_t)MAX_M * kv_dim * sizeof(half));
        const size_t o_dyn_w      = reserve((size_t)2 * MAX_M * n_kv * CONV_K * sizeof(float));
        const size_t o_q_norm     = reserve((size_t)MAX_M * q_dim * sizeof(half));
        const size_t o_r_norm     = reserve((size_t)MAX_M * r_dim * sizeof(half));
        const size_t o_k_norm     = reserve((size_t)MAX_M * kv_dim * sizeof(half));
        const size_t o_v_norm     = reserve((size_t)MAX_M * kv_dim * sizeof(half));

        const size_t o_part_o     = reserve((size_t)GLOBAL_SPLITS * MAX_M * n_q * HEAD_DIM * sizeof(float));
        const size_t o_part_ml    = reserve((size_t)GLOBAL_SPLITS * MAX_M * n_q * 2 * sizeof(float));
        const size_t o_wo_had_in  = reserve((size_t)MAX_M * q_dim * sizeof(half));
        const size_t o_wo_part    = reserve((size_t)WO_SPLIT_K * MAX_M * H * sizeof(float));
        const size_t o_mlp_out    = reserve((size_t)MAX_M * H * sizeof(float));

        const size_t o_out_hid    = reserve((size_t)MAX_M * H * sizeof(half));
        const size_t o_exports    = reserve((size_t)MAX_EXPORTS * MAX_M * H * sizeof(half));

        arena_bytes = off;
        auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device_index);
        arena_tensor = at::zeros({(int64_t)arena_bytes}, opts);
        uint8_t* base = arena_tensor.data_ptr<uint8_t>();

        d_x_in               = static_cast<void*>(base + o_x_in);
        d_slot               = reinterpret_cast<int32_t*>(base + o_slot);
        d_seqlen             = reinterpret_cast<int32_t*>(base + o_seqlen);
        d_block_table        = reinterpret_cast<int32_t*>(base + o_bt);
        d_num_pages          = reinterpret_cast<int32_t*>(base + o_num_pages);
        d_tree_depths        = reinterpret_cast<int32_t*>(base + o_t_depths);
        d_tree_attn_mask     = reinterpret_cast<uint8_t*>(base + o_t_mask);
        d_tree_sconv_parents = reinterpret_cast<int32_t*>(base + o_t_parents);
        d_accepted_nodes     = reinterpret_cast<int32_t*>(base + o_accepted);

        d_x_cur              = reinterpret_cast<half*>(base + o_x_cur);
        d_block_states       = reinterpret_cast<half*>(base + o_blk_st);
        d_pre_loop_h         = reinterpret_cast<half*>(base + o_pre_h);
        d_pre_loop_blocks    = reinterpret_cast<half*>(base + o_pre_blk);
        d_prev_pass_h        = reinterpret_cast<half*>(base + o_prev_h);
        d_prev_pass_blocks   = reinterpret_cast<half*>(base + o_prev_blk);
        d_residual           = reinterpret_cast<float*>(base + o_residual);

        d_messages           = reinterpret_cast<float*>(base + o_messages);
        d_attn_h             = reinterpret_cast<float*>(base + o_attn_h);
        d_mix_tmp            = reinterpret_cast<float*>(base + o_mix_tmp);
        d_qkv_in             = reinterpret_cast<half*>(base + o_qkv_in);
        d_mlp_h              = reinterpret_cast<float*>(base + o_mlp_h);
        d_mlp_in             = reinterpret_cast<half*>(base + o_mlp_in);
        d_msg_g              = reinterpret_cast<float*>(base + o_msg_g);

        d_a_had              = reinterpret_cast<half*>(base + o_a_had);
        d_sinks              = reinterpret_cast<float*>(base + o_sinks);
        d_qkv_partial        = reinterpret_cast<float*>(base + o_qkv_part);
        d_q_raw              = reinterpret_cast<half*>(base + o_q_raw);
        d_gate_raw           = reinterpret_cast<half*>(base + o_gate_raw);
        d_r_raw              = reinterpret_cast<half*>(base + o_r_raw);
        d_k_raw              = reinterpret_cast<half*>(base + o_k_raw);
        d_v_raw              = reinterpret_cast<half*>(base + o_v_raw);
        d_dyn_w              = reinterpret_cast<float*>(base + o_dyn_w);
        d_q_norm             = reinterpret_cast<half*>(base + o_q_norm);
        d_r_norm             = reinterpret_cast<half*>(base + o_r_norm);
        d_k_norm             = reinterpret_cast<half*>(base + o_k_norm);
        d_v_norm             = reinterpret_cast<half*>(base + o_v_norm);

        d_attn_partial_o     = reinterpret_cast<float*>(base + o_part_o);
        d_attn_partial_ml    = reinterpret_cast<float*>(base + o_part_ml);
        d_wo_had_in          = reinterpret_cast<half*>(base + o_wo_had_in);
        d_wo_partial         = reinterpret_cast<float*>(base + o_wo_part);
        d_mlp_out            = reinterpret_cast<float*>(base + o_mlp_out);

        d_out_hidden         = reinterpret_cast<half*>(base + o_out_hid);
        d_export_buf         = reinterpret_cast<half*>(base + o_exports);
    }

    void ensure_moe_workspace(int top_k, int num_experts, int intermediate_dim)
    {
        const size_t req = exl3_moe_decode_workspace_bytes(MAX_M, top_k, num_experts, H, intermediate_dim);
        if (req > moe_ws_bytes)
        {
            clear_graphs();
            auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device_index);
            moe_ws_tensor = at::zeros({(int64_t)align256(req)}, opts);
            d_moe_ws = moe_ws_tensor.data_ptr<uint8_t>();
            moe_ws_bytes = (size_t)moe_ws_tensor.numel();
        }
    }

    void ensure_tree_staging()
    {
        if (tree_stage_tensor.defined()) return;
        const int kv_dim = n_kv * head_dim;
        size_t off = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            size_t cur = off;
            off = align256(off + bytes);
            return cur;
        };
        const size_t o_kr = reserve((size_t)total_visits * MAX_M * kv_dim * sizeof(half));
        const size_t o_vr = reserve((size_t)total_visits * MAX_M * kv_dim * sizeof(half));
        const size_t o_kn = reserve((size_t)total_visits * MAX_M * kv_dim * sizeof(half));
        const size_t o_vn = reserve((size_t)total_visits * MAX_M * kv_dim * sizeof(half));
        const size_t o_ar = reserve((size_t)total_visits * MAX_M * H * sizeof(float));
        const size_t o_mr = reserve((size_t)total_visits * MAX_M * H * sizeof(float));

        auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device_index);
        tree_stage_tensor = at::empty({(int64_t)off}, opts);
        uint8_t* base = tree_stage_tensor.data_ptr<uint8_t>();
        d_tree_k_raw    = reinterpret_cast<half*>(base + o_kr);
        d_tree_v_raw    = reinterpret_cast<half*>(base + o_vr);
        d_tree_k_norm   = reinterpret_cast<half*>(base + o_kn);
        d_tree_v_norm   = reinterpret_cast<half*>(base + o_vn);
        d_tree_attn_raw = reinterpret_cast<float*>(base + o_ar);
        d_tree_mlp_raw  = reinterpret_cast<float*>(base + o_mr);
    }

    void clear_graphs()
    {
        if (graphs.empty()) return;
        const at::cuda::OptionalCUDAGuard guard(at::Device(at::kCUDA, device_index));
        for (auto& kv : graphs)
        {
            if (kv.second.exec) hipGraphExecDestroy(kv.second.exec);
            if (kv.second.graph) hipGraphDestroy(kv.second.graph);
        }
        graphs.clear();
    }

    void destroy_stream_and_graphs()
    {
        clear_graphs();
        if (sync_ev_in)
        {
            hipEventDestroy(sync_ev_in);
            sync_ev_in = nullptr;
        }
        if (sync_ev_out)
        {
            hipEventDestroy(sync_ev_out);
            sync_ev_out = nullptr;
        }
        if (capture_stream)
        {
            hipStreamDestroy(capture_stream);
            capture_stream = nullptr;
        }
    }

    inline void launch_copy_f16(const half* src, half* dst, int n_halves, bool clamp_f16, hipStream_t stream)
    {
        const int n4 = n_halves >> 2;
        const int blocks = (n4 + 255) >> 8;
        hipLaunchKernelGGL(copy_f16_kernel, dim3(blocks), dim3(256), 0, stream, src, dst, n_halves, clamp_f16);
    }

    void run_48_visits(
        int M,
        int x_in_tag,
        bool is_tree,
        bool save_history,
        bool save_tree_staging,
        uint64_t export_mask,
        hipStream_t stream
    )
    {
        const int q_dim = n_q * head_dim;
        const int kv_dim = n_kv * head_dim;
        const int r_dim = n_q * d_rel;

        // 0. Embed RMSNorm: d_x_in (native fp32/fp16/bf16) -> d_x_cur (fp16)
        hipLaunchKernelGGL(
            rmsnorm_raw_kernel, dim3(M, 1), dim3(256), 0, stream,
            d_x_in, embed_norm_w, d_x_cur,
            x_in_tag, embed_norm_tag, M, H, 1, false, false, rms_norm_eps
        );

        int cur_blocks = 0;
        int pre_loop_blocks = 0;
        int prev_pass_blocks = 0;
        int export_slot = 0;

        for (int v = 0; v < total_visits; ++v)
        {
            const int lidx = layer_map[v];
            const int inst = visit_instance[v];
            const LayerDesc& L = layers[lidx];
            const VisitCacheDesc& VC = visit_caches[v];
            TORCH_CHECK(L.registered, "Inkling2DecodeRunner: layer ", lidx, " not registered");
            TORCH_CHECK(VC.bound, "Inkling2DecodeRunner: visit ", v, " cache not bound");

            // 1. Loop pass transitions at core_start (exact match to inkling2.py:1364-1373)
            if (lidx == loop_start)
            {
                if (inst == 0)
                {
                    pre_loop_blocks = cur_blocks;
                    launch_copy_f16(d_x_cur, d_pre_loop_h, M * H, false, stream);
                    for (int b = 0; b < cur_blocks; ++b)
                    {
                        launch_copy_f16(
                            d_block_states + (size_t)b * MAX_M * H,
                            d_pre_loop_blocks + (size_t)b * MAX_M * H,
                            M * H, false, stream
                        );
                    }
                }
                else
                {
                    const int prev_start = pre_loop_blocks + 1;
                    prev_pass_blocks = std::max(0, cur_blocks - prev_start);
                    for (int b = 0; b < prev_pass_blocks; ++b)
                    {
                        launch_copy_f16(
                            d_block_states + (size_t)(prev_start + b) * MAX_M * H,
                            d_prev_pass_blocks + (size_t)b * MAX_M * H,
                            M * H, false, stream
                        );
                    }
                    launch_copy_f16(d_x_cur, d_prev_pass_h, M * H, false, stream);
                    launch_copy_f16(d_pre_loop_h, d_x_cur, M * H, false, stream);
                    for (int b = 0; b < pre_loop_blocks; ++b)
                    {
                        launch_copy_f16(
                            d_pre_loop_blocks + (size_t)b * MAX_M * H,
                            d_block_states + (size_t)b * MAX_M * H,
                            M * H, false, stream
                        );
                    }
                    cur_blocks = pre_loop_blocks;
                }
            }

            // 2. Export pre-layer hidden state tap (e.g., visits 5, 23, 41)
            if ((export_mask >> v) & 1ULL)
            {
                TORCH_CHECK(export_slot < MAX_EXPORTS, "Inkling2DecodeRunner: too many export taps");
                launch_copy_f16(
                    d_x_cur,
                    d_export_buf + (size_t)export_slot * MAX_M * H,
                    M * H, true, stream
                );
                export_slot++;
            }

            // 3. Cross-pass message retrieval on loop passes 1 & 2
            const bool has_msg = L.is_loop_layer && (inst > 0);
            if (has_msg)
            {
                const float* msg_q = merged_msg_queries + (size_t)(lidx - loop_start) * 4 * H;
                hipLaunchKernelGGL(
                    (block_attn_res_raw_kernel<false>), dim3(M), dim3(256), 0, stream,
                    d_prev_pass_blocks, d_prev_pass_h, msg_q, nullptr, d_messages,
                    DT_F16, DT_F16, false, prev_pass_blocks, MAX_M, M, 4, H, rms_norm_eps
                );
            }

            // 4. Attention input block_attn_res + optional Q/K/V message gates + RMSNorm -> q_in, k_in, v_in
            const half* q_in_ptr = d_qkv_in;
            const half* k_in_ptr = d_qkv_in;
            const half* v_in_ptr = d_qkv_in;

            if (L.is_local)
            {
                if (has_msg)
                {
                    const void* h_src = d_x_cur;
                    int h_tag = DT_F16;
                    if (L.attn_query != nullptr)
                    {
                        hipLaunchKernelGGL(
                            (block_attn_res_raw_kernel<false>), dim3(M), dim3(256), 0, stream,
                            d_block_states, d_x_cur, L.attn_query, nullptr, d_attn_h,
                            DT_F16, DT_F16, false, cur_blocks, MAX_M, M, 1, H, rms_norm_eps
                        );
                        h_src = d_attn_h;
                        h_tag = DT_F32;
                    }
                    MsgGateRawArgs mg{};
                    mg.h_ptr[0] = h_src; mg.h_ptr[1] = h_src; mg.h_ptr[2] = h_src;
                    mg.h_tag[0] = h_tag; mg.h_tag[1] = h_tag; mg.h_tag[2] = h_tag;
                    mg.m_ptr[0] = d_messages + (size_t)0 * M * H;
                    mg.m_ptr[1] = d_messages + (size_t)1 * M * H;
                    mg.m_ptr[2] = d_messages + (size_t)2 * M * H;
                    mg.down_w[0] = L.q_gate.down_w; mg.down_w[1] = L.k_gate.down_w; mg.down_w[2] = L.v_gate.down_w;
                    mg.forget_w[0] = L.q_gate.forget_w; mg.forget_w[1] = L.k_gate.forget_w; mg.forget_w[2] = L.v_gate.forget_w;
                    mg.gain_w[0] = L.q_gate.gain_w; mg.gain_w[1] = L.k_gate.gain_w; mg.gain_w[2] = L.v_gate.gain_w;

                    launch_msg_gate_p1(mg, d_msg_g, 3, M, H, gate_rank, rms_norm_eps, L.q_gate.down_tag, stream);
                    launch_msg_gate_p2(mg, d_msg_g, d_mix_tmp, 3, M, H, gate_rank, L.q_gate.fg_tag, stream);
                    hipLaunchKernelGGL(
                        rmsnorm_raw_kernel, dim3(M, 3), dim3(256), 0, stream,
                        d_mix_tmp, L.attn_norm_w, d_qkv_in,
                        DT_F32, L.attn_norm_tag, M, H, 3, true, false, rms_norm_eps
                    );
                    q_in_ptr = d_qkv_in + (size_t)0 * M * H;
                    k_in_ptr = d_qkv_in + (size_t)1 * M * H;
                    v_in_ptr = d_qkv_in + (size_t)2 * M * H;
                }
                else
                {
                    if (L.attn_query != nullptr)
                    {
                        hipLaunchKernelGGL(
                            (block_attn_res_raw_kernel<true>), dim3(M), dim3(256), 0, stream,
                            d_block_states, d_x_cur, L.attn_query, L.attn_norm_w, d_qkv_in,
                            DT_F16, L.attn_norm_tag, false, cur_blocks, MAX_M, M, 1, H, rms_norm_eps
                        );
                    }
                    else
                    {
                        hipLaunchKernelGGL(
                            rmsnorm_raw_kernel, dim3(M, 1), dim3(256), 0, stream,
                            d_x_cur, L.attn_norm_w, d_qkv_in,
                            DT_F16, L.attn_norm_tag, M, H, 1, false, false, rms_norm_eps
                        );
                    }
                    q_in_ptr = k_in_ptr = v_in_ptr = d_qkv_in;
                }
            }
            else
            {
                if (has_msg)
                {
                    MsgGateRawArgs mg{};
                    if (L.attn_query != nullptr)
                    {
                        hipLaunchKernelGGL(
                            (block_attn_res_raw_kernel<false>), dim3(M), dim3(256), 0, stream,
                            d_block_states, d_x_cur, L.attn_query, nullptr, d_attn_h,
                            DT_F16, DT_F16, false, cur_blocks, MAX_M, M, 3, H, rms_norm_eps
                        );
                        mg.h_ptr[0] = d_attn_h + (size_t)0 * M * H;
                        mg.h_ptr[1] = d_attn_h + (size_t)1 * M * H;
                        mg.h_ptr[2] = d_attn_h + (size_t)2 * M * H;
                        mg.h_tag[0] = mg.h_tag[1] = mg.h_tag[2] = DT_F32;
                    }
                    else
                    {
                        mg.h_ptr[0] = mg.h_ptr[1] = mg.h_ptr[2] = d_x_cur;
                        mg.h_tag[0] = mg.h_tag[1] = mg.h_tag[2] = DT_F16;
                    }
                    mg.m_ptr[0] = d_messages + (size_t)0 * M * H;
                    mg.m_ptr[1] = d_messages + (size_t)1 * M * H;
                    mg.m_ptr[2] = d_messages + (size_t)2 * M * H;
                    mg.down_w[0] = L.q_gate.down_w; mg.down_w[1] = L.k_gate.down_w; mg.down_w[2] = L.v_gate.down_w;
                    mg.forget_w[0] = L.q_gate.forget_w; mg.forget_w[1] = L.k_gate.forget_w; mg.forget_w[2] = L.v_gate.forget_w;
                    mg.gain_w[0] = L.q_gate.gain_w; mg.gain_w[1] = L.k_gate.gain_w; mg.gain_w[2] = L.v_gate.gain_w;

                    launch_msg_gate_p1(mg, d_msg_g, 3, M, H, gate_rank, rms_norm_eps, L.q_gate.down_tag, stream);
                    launch_msg_gate_p2(mg, d_msg_g, d_mix_tmp, 3, M, H, gate_rank, L.q_gate.fg_tag, stream);
                    hipLaunchKernelGGL(
                        rmsnorm_raw_kernel, dim3(M, 3), dim3(256), 0, stream,
                        d_mix_tmp, L.attn_norm_w, d_qkv_in,
                        DT_F32, L.attn_norm_tag, M, H, 3, true, true, rms_norm_eps
                    );
                }
                else
                {
                    if (L.attn_query != nullptr)
                    {
                        hipLaunchKernelGGL(
                            (block_attn_res_raw_kernel<true>), dim3(M), dim3(256), 0, stream,
                            d_block_states, d_x_cur, L.attn_query, L.attn_norm_w, d_qkv_in,
                            DT_F16, L.attn_norm_tag, true, cur_blocks, MAX_M, M, 3, H, rms_norm_eps
                        );
                    }
                    else
                    {
                        hipLaunchKernelGGL(
                            rmsnorm_raw_kernel, dim3(M, 3), dim3(256), 0, stream,
                            d_x_cur, L.attn_norm_w, d_qkv_in,
                            DT_F16, L.attn_norm_tag, M, H, 3, false, true, rms_norm_eps
                        );
                    }
                }
                q_in_ptr = d_qkv_in + (size_t)0 * M * H;
                k_in_ptr = d_qkv_in + (size_t)1 * M * H;
                v_in_ptr = d_qkv_in + (size_t)2 * M * H;
            }

            // 5. Fused 5-matrix Input Hadamard + attn_sink_proj
            {
                HadInSinkArgs hargs{};
                hargs.in_ptrs[0] = q_in_ptr;
                hargs.in_ptrs[1] = q_in_ptr;
                hargs.in_ptrs[2] = q_in_ptr;
                hargs.in_ptrs[3] = k_in_ptr;
                hargs.in_ptrs[4] = v_in_ptr;
                for (int p = 0; p < 5; ++p)
                {
                    hargs.suh_ptrs[p] = L.attn_mats[p].suh;
                    hargs.out_ptrs[p] = d_a_had + (size_t)p * M * H;
                }
                const int total_warps = 5 * M * (H >> 7) + M * n_q;
                const int blocks = (total_warps + 3) >> 2;
                hipLaunchKernelGGL(
                    multi_had_in_and_sink_kernel, dim3(blocks), dim3(128), 0, stream,
                    hargs, q_in_ptr, L.sink_w_t, L.sink_bias, d_sinks, M, H, n_q
                );
            }

            // 6. Fused EXL3 QKV + Gate + R projections (batches contiguous matching (K, cb))
            half* k_raw_dst = (is_tree && save_tree_staging)
                ? (d_tree_k_raw + (size_t)v * MAX_M * kv_dim)
                : d_k_raw;
            half* v_raw_dst = (is_tree && save_tree_staging)
                ? (d_tree_v_raw + (size_t)v * MAX_M * kv_dim)
                : d_v_raw;
            half* raw_dsts[5] = { d_q_raw, d_gate_raw, d_r_raw, k_raw_dst, v_raw_dst };

            {
                int p = 0;
                while (p < 5)
                {
                    const int grp_k = L.attn_mats[p].K;
                    const int grp_cb = L.attn_mats[p].cb;
                    MultiExl3Args margs{};
                    margs.col_off[0] = 0;
                    int cnt = 0;
                    while (p < 5 && L.attn_mats[p].K == grp_k && L.attn_mats[p].cb == grp_cb)
                    {
                        margs.A_ptrs[cnt] = d_a_had + (size_t)p * M * H;
                        margs.B_ptrs[cnt] = L.attn_mats[p].trellis;
                        margs.svh_ptrs[cnt] = L.attn_mats[p].svh;
                        margs.out_ptrs[cnt] = raw_dsts[p];
                        margs.col_off[cnt + 1] = margs.col_off[cnt] + L.attn_mats[p].out_features;
                        cnt++;
                        p++;
                    }
                    margs.num_mats = cnt;
                    launch_exl3_multi_dot_splitk(margs, d_qkv_partial, M, H, QKV_SPLIT_K, grp_k, grp_cb, stream);
                    const int red_warps = M * (margs.col_off[cnt] >> 7);
                    hipLaunchKernelGGL(
                        exl3_multi_had_out_reduce_kernel,
                        dim3((red_warps + 3) >> 2), dim3(128), 0, stream,
                        margs, d_qkv_partial, M, QKV_SPLIT_K
                    );
                }
            }

            // 7. KV sconv + norm (+ KV append if !is_tree), Q+R L2-clip, Split-KV Attn, Fused Combine+wo_had_in
            half* k_norm_dst = (is_tree && save_tree_staging)
                ? (d_tree_k_norm + (size_t)v * MAX_M * kv_dim)
                : d_k_norm;
            half* v_norm_dst = (is_tree && save_tree_staging)
                ? (d_tree_v_norm + (size_t)v * MAX_M * kv_dim)
                : d_v_norm;

            if (L.is_local)
            {
                if (!is_tree)
                {
                    hipLaunchKernelGGL(
                        (local_kv_sconv_norm_append_kernel<false>), dim3(2 * n_kv), dim3(32), 0, stream,
                        k_raw_dst, v_raw_dst, L.k_sconv_w, L.v_sconv_w,
                        VC.conv_k, VC.conv_v, VC.k_ring, VC.v_ring, k_norm_dst, v_norm_dst,
                        d_slot, d_seqlen, nullptr,
                        M, n_kv, VC.hist_len_k, VC.hist_len_v, VC.ring_size,
                        save_history, L.sconv_inv_scale_kv, qk_l2_clip, rms_norm_eps
                    );
                    hipLaunchKernelGGL(
                        (qr_l2_clip_raw_kernel<false, false>), dim3(M * n_q), dim3(32), 0, stream,
                        d_q_raw, d_r_raw, L.q_scale_f32, L.rel_scale_f32, d_q_norm, d_r_norm,
                        d_seqlen, nullptr, M, n_q, qk_l2_clip, rel_l2_clip, log_scaling_n_floor, log_scaling_alpha
                    );
                    launch_swa_decode_split<false>(
                        d_q_norm, d_r_norm, L.rel_proj_h_t,
                        VC.k_ring, VC.v_ring, nullptr, nullptr,
                        d_slot, d_seqlen, nullptr, nullptr,
                        d_attn_partial_o, d_attn_partial_ml,
                        M, n_q, n_kv, VC.ring_size, sliding_window - 1, rel_extent,
                        SWA_SPLITS, sm_scale, stream
                    );
                }
                else
                {
                    hipLaunchKernelGGL(
                        (local_kv_sconv_norm_append_kernel<true>), dim3(2 * n_kv), dim3(32), 0, stream,
                        k_raw_dst, v_raw_dst, L.k_sconv_w, L.v_sconv_w,
                        VC.conv_k, VC.conv_v, VC.k_ring, VC.v_ring, k_norm_dst, v_norm_dst,
                        d_slot, d_seqlen, d_tree_sconv_parents,
                        M, n_kv, VC.hist_len_k, VC.hist_len_v, VC.ring_size,
                        false, L.sconv_inv_scale_kv, qk_l2_clip, rms_norm_eps
                    );
                    hipLaunchKernelGGL(
                        (qr_l2_clip_raw_kernel<false, true>), dim3(M * n_q), dim3(32), 0, stream,
                        d_q_raw, d_r_raw, L.q_scale_f32, L.rel_scale_f32, d_q_norm, d_r_norm,
                        d_seqlen, d_tree_depths, M, n_q, qk_l2_clip, rel_l2_clip, log_scaling_n_floor, log_scaling_alpha
                    );
                    launch_swa_decode_split<true>(
                        d_q_norm, d_r_norm, L.rel_proj_h_t,
                        VC.k_ring, VC.v_ring, k_norm_dst, v_norm_dst,
                        d_slot, d_seqlen, d_tree_depths, d_tree_attn_mask,
                        d_attn_partial_o, d_attn_partial_ml,
                        M, n_q, n_kv, VC.ring_size, sliding_window - 1, rel_extent,
                        SWA_SPLITS, sm_scale, stream
                    );
                }
                hipLaunchKernelGGL(
                    (attn_combine_mul_sigmoid_wo_had_in_kernel<false>), dim3(M * n_q), dim3(32), 0, stream,
                    d_attn_partial_o, d_attn_partial_ml, d_sinks, d_gate_raw, L.attn_mats[5].suh, d_wo_had_in,
                    M, n_q, SWA_SPLITS
                );
            }
            else
            {
                // Global layer: dynamic weight_proj -> dynamic sconv+norm -> optional append -> QR -> Global paged attn -> combine
                const int wproj_out = n_kv * CONV_K;
                if (L.wproj_tag == DT_BF16)
                    hipLaunchKernelGGL((global_dyn_wproj_kernel<DT_BF16>), dim3(wproj_out, 2), dim3(256), 0, stream, k_in_ptr, v_in_ptr, L.k_wproj, L.v_wproj, d_dyn_w, M, H, wproj_out);
                else if (L.wproj_tag == DT_F16)
                    hipLaunchKernelGGL((global_dyn_wproj_kernel<DT_F16>), dim3(wproj_out, 2), dim3(256), 0, stream, k_in_ptr, v_in_ptr, L.k_wproj, L.v_wproj, d_dyn_w, M, H, wproj_out);
                else
                    hipLaunchKernelGGL((global_dyn_wproj_kernel<DT_F32>), dim3(wproj_out, 2), dim3(256), 0, stream, k_in_ptr, v_in_ptr, L.k_wproj, L.v_wproj, d_dyn_w, M, H, wproj_out);

                if (!is_tree)
                {
                    hipLaunchKernelGGL(
                        (global_dyn_kv_sconv_norm_kernel<false>), dim3(2 * n_kv), dim3(32), 0, stream,
                        k_raw_dst, v_raw_dst, d_dyn_w, L.k_sconv_w, L.v_sconv_w,
                        VC.conv_k, VC.conv_v, k_norm_dst, v_norm_dst,
                        d_slot, nullptr, M, n_kv, VC.hist_len_k, VC.hist_len_v,
                        save_history, L.sconv_inv_scale_kv, qk_l2_clip, rms_norm_eps
                    );
                    launch_global_kv_append(
                        VC.kv_mode, k_norm_dst, v_norm_dst,
                        VC.k_cache, VC.v_cache, VC.k_scales, VC.v_scales, VC.codebook,
                        VC.k_qjl, VC.k_qjl_scales,
                        d_seqlen, d_block_table, d_num_pages, nullptr,
                        M, n_kv, VC.page_size, VC.poly_c0, VC.poly_c1, stream
                    );
                    if (VC.k_min_i8 != nullptr)
                    {
                        hipLaunchKernelGGL(
                            update_page_k_summary_raw_kernel, dim3(n_kv), dim3(32), 0, stream,
                            k_norm_dst, d_seqlen, d_block_table, d_num_pages, nullptr,
                            VC.k_min_i8, VC.k_max_i8, VC.k_sum_scale, M, n_kv, VC.page_size
                        );
                    }
                    hipLaunchKernelGGL(
                        (qr_l2_clip_raw_kernel<true, false>), dim3(M * n_q), dim3(32), 0, stream,
                        d_q_raw, d_r_raw, L.q_scale_f32, L.rel_scale_f32, d_q_norm, d_r_norm,
                        d_seqlen, nullptr, M, n_q, qk_l2_clip, rel_l2_clip, log_scaling_n_floor, log_scaling_alpha
                    );
                    launch_global_decode_split<false>(
                        VC.kv_mode, d_q_norm, d_r_norm, L.rel_proj_h_t,
                        VC.k_cache, VC.v_cache, VC.k_scales, VC.v_scales, VC.codebook,
                        VC.k_qjl, VC.k_qjl_scales, nullptr, nullptr,
                        d_seqlen, d_block_table, d_num_pages, nullptr, nullptr,
                        d_attn_partial_o, d_attn_partial_ml,
                        M, n_q, n_kv, VC.page_size, rel_extent, GLOBAL_SPLITS,
                        sm_scale, VC.poly_c0, VC.poly_c1, stream
                    );
                }
                else
                {
                    hipLaunchKernelGGL(
                        (global_dyn_kv_sconv_norm_kernel<true>), dim3(2 * n_kv), dim3(32), 0, stream,
                        k_raw_dst, v_raw_dst, d_dyn_w, L.k_sconv_w, L.v_sconv_w,
                        VC.conv_k, VC.conv_v, k_norm_dst, v_norm_dst,
                        d_slot, d_tree_sconv_parents, M, n_kv, VC.hist_len_k, VC.hist_len_v,
                        false, L.sconv_inv_scale_kv, qk_l2_clip, rms_norm_eps
                    );
                    hipLaunchKernelGGL(
                        (qr_l2_clip_raw_kernel<true, true>), dim3(M * n_q), dim3(32), 0, stream,
                        d_q_raw, d_r_raw, L.q_scale_f32, L.rel_scale_f32, d_q_norm, d_r_norm,
                        d_seqlen, d_tree_depths, M, n_q, qk_l2_clip, rel_l2_clip, log_scaling_n_floor, log_scaling_alpha
                    );
                    launch_global_decode_split<true>(
                        VC.kv_mode, d_q_norm, d_r_norm, L.rel_proj_h_t,
                        VC.k_cache, VC.v_cache, VC.k_scales, VC.v_scales, VC.codebook,
                        VC.k_qjl, VC.k_qjl_scales, k_norm_dst, v_norm_dst,
                        d_seqlen, d_block_table, d_num_pages, d_tree_depths, d_tree_attn_mask,
                        d_attn_partial_o, d_attn_partial_ml,
                        M, n_q, n_kv, VC.page_size, rel_extent, GLOBAL_SPLITS,
                        sm_scale, VC.poly_c0, VC.poly_c1, stream
                    );
                }

                if (VC.kv_mode == 0)
                {
                    hipLaunchKernelGGL(
                        (attn_combine_mul_sigmoid_wo_had_in_kernel<false>), dim3(M * n_q), dim3(32), 0, stream,
                        d_attn_partial_o, d_attn_partial_ml, d_sinks, d_gate_raw, L.attn_mats[5].suh, d_wo_had_in,
                        M, n_q, GLOBAL_SPLITS
                    );
                }
                else
                {
                    hipLaunchKernelGGL(
                        (attn_combine_mul_sigmoid_wo_had_in_kernel<true>), dim3(M * n_q), dim3(32), 0, stream,
                        d_attn_partial_o, d_attn_partial_ml, d_sinks, d_gate_raw, L.attn_mats[5].suh, d_wo_had_in,
                        M, n_q, GLOBAL_SPLITS
                    );
                }
            }

            // 8. wo_ud Split-K EXL3 dot + fused wo_reduce_had_out + attn_sconv + residual_add
            {
                MultiExl3Args wo_args{};
                wo_args.A_ptrs[0] = d_wo_had_in;
                wo_args.B_ptrs[0] = L.attn_mats[5].trellis;
                wo_args.svh_ptrs[0] = L.attn_mats[5].svh;
                wo_args.col_off[0] = 0;
                wo_args.col_off[1] = H;
                wo_args.num_mats = 1;
                launch_exl3_multi_dot_splitk(
                    wo_args, d_wo_partial, M, q_dim, WO_SPLIT_K,
                    L.attn_mats[5].K, L.attn_mats[5].cb, stream
                );

                float* attn_stage_ptr = (is_tree && save_tree_staging)
                    ? (d_tree_attn_raw + (size_t)v * MAX_M * H)
                    : nullptr;
                if (!is_tree)
                {
                    hipLaunchKernelGGL(
                        (wo_reduce_had_out_sconv_res_kernel<false>), dim3(H >> 7), dim3(32), 0, stream,
                        d_wo_partial, L.attn_mats[5].svh, L.attn_sconv_w, VC.conv_attn,
                        d_x_cur, d_residual, nullptr, d_slot, nullptr,
                        M, H, WO_SPLIT_K, VC.hist_len_attn, save_history,
                        L.is_block_boundary, L.sconv_inv_scale_res
                    );
                }
                else
                {
                    hipLaunchKernelGGL(
                        (wo_reduce_had_out_sconv_res_kernel<true>), dim3(H >> 7), dim3(32), 0, stream,
                        d_wo_partial, L.attn_mats[5].svh, L.attn_sconv_w, VC.conv_attn,
                        d_x_cur, d_residual, attn_stage_ptr, d_slot, d_tree_sconv_parents,
                        M, H, WO_SPLIT_K, VC.hist_len_attn, false,
                        L.is_block_boundary, L.sconv_inv_scale_res
                    );
                }
            }

            // Block boundary push: block_states_next = [*block_states, block_residual]
            if (L.is_block_boundary)
            {
                TORCH_CHECK(cur_blocks < MAX_BLOCKS, "Inkling2DecodeRunner: MAX_BLOCKS exceeded");
                launch_copy_f16(
                    d_x_cur,
                    d_block_states + (size_t)cur_blocks * MAX_M * H,
                    M * H, false, stream
                );
                cur_blocks++;
            }

            // 9. MLP block_attn_res + optional cross-pass mlp_gate + RMSNorm -> d_mlp_in
            if (has_msg)
            {
                hipLaunchKernelGGL(
                    (block_attn_res_raw_kernel<false>), dim3(M), dim3(256), 0, stream,
                    d_block_states, d_residual, L.mlp_query, nullptr, d_mlp_h,
                    DT_F32, DT_F16, false, cur_blocks, MAX_M, M, 1, H, rms_norm_eps
                );
                MsgGateRawArgs mg{};
                mg.h_ptr[0] = d_mlp_h;
                mg.h_tag[0] = DT_F32;
                mg.m_ptr[0] = d_messages + (size_t)3 * M * H;
                mg.down_w[0] = L.mlp_gate.down_w;
                mg.forget_w[0] = L.mlp_gate.forget_w;
                mg.gain_w[0] = L.mlp_gate.gain_w;
                launch_msg_gate_p1(mg, d_msg_g, 1, M, H, gate_rank, rms_norm_eps, L.mlp_gate.down_tag, stream);
                launch_msg_gate_p2(mg, d_msg_g, d_mix_tmp, 1, M, H, gate_rank, L.mlp_gate.fg_tag, stream);
                hipLaunchKernelGGL(
                    rmsnorm_raw_kernel, dim3(M, 1), dim3(256), 0, stream,
                    d_mix_tmp, L.mlp_norm_w, d_mlp_in,
                    DT_F32, L.mlp_norm_tag, M, H, 1, false, false, rms_norm_eps
                );
            }
            else
            {
                hipLaunchKernelGGL(
                    (block_attn_res_raw_kernel<true>), dim3(M), dim3(256), 0, stream,
                    d_block_states, d_residual, L.mlp_query, L.mlp_norm_w, d_mlp_in,
                    DT_F32, L.mlp_norm_tag, false, cur_blocks, MAX_M, M, 1, H, rms_norm_eps
                );
            }

            // 10. MoE MLP (zero-alloc, zero-atomic, HIP-graph-safe raw C++ call!)
            exl3_moe_decode_routed_raw(
                L.moe_desc,
                d_mlp_in,
                d_mlp_out,
                M,
                d_moe_ws,
                moe_ws_bytes,
                stream,
                nullptr,
                nullptr
            );

            // 11. Post-MoE mlp_sconv + residual_add -> FP16 d_x_cur
            float* mlp_stage_ptr = (is_tree && save_tree_staging)
                ? (d_tree_mlp_raw + (size_t)v * MAX_M * H)
                : nullptr;
            if (!is_tree)
            {
                hipLaunchKernelGGL(
                    (mlp_sconv_res_raw_kernel<false>), dim3((H + 63) >> 6), dim3(64), 0, stream,
                    d_mlp_out, L.mlp_sconv_w, VC.conv_mlp, d_residual, d_x_cur, nullptr,
                    d_slot, nullptr, M, H, VC.hist_len_mlp, save_history, L.sconv_inv_scale_res
                );
            }
            else
            {
                hipLaunchKernelGGL(
                    (mlp_sconv_res_raw_kernel<true>), dim3((H + 63) >> 6), dim3(64), 0, stream,
                    d_mlp_out, L.mlp_sconv_w, VC.conv_mlp, d_residual, d_x_cur, mlp_stage_ptr,
                    d_slot, d_tree_sconv_parents, M, H, VC.hist_len_mlp, false, L.sconv_inv_scale_res
                );
            }
        }

        // 12. Final block_attn_res + final RMSNorm -> d_out_hidden (FP16)
        hipLaunchKernelGGL(
            (block_attn_res_raw_kernel<true>), dim3(M), dim3(256), 0, stream,
            d_block_states, d_x_cur, final_output_query, final_norm_w, d_out_hidden,
            DT_F16, final_norm_tag, false, cur_blocks, MAX_M, M, 1, H, rms_norm_eps
        );

        // 13. Export final_norm tap (visit == total_visits, e.g. 48)
        if (total_visits < 64 && ((export_mask >> total_visits) & 1ULL))
        {
            TORCH_CHECK(export_slot < MAX_EXPORTS, "Inkling2DecodeRunner: too many export taps");
            launch_copy_f16(
                d_out_hidden,
                d_export_buf + (size_t)export_slot * MAX_M * H,
                M * H, true, stream
            );
        }
    }

    void copy_i32_or_i64_to_dev(const at::Tensor& src, int32_t* dst, int n, hipStream_t stream)
    {
        if (src.is_cuda())
        {
            at::Tensor sc = src.contiguous();
            if (sc.scalar_type() == at::kInt)
            {
                cuda_check(hipMemcpyAsync(dst, sc.data_ptr<int32_t>(), (size_t)n * sizeof(int32_t), hipMemcpyDeviceToDevice, stream));
            }
            else if (sc.scalar_type() == at::kLong)
            {
                TORCH_CHECK(n <= 32, "Inkling2DecodeRunner: i64->i32 cast supports n <= 32");
                hipLaunchKernelGGL(cast_i64_to_i32_kernel, dim3(1), dim3(32), 0, stream, sc.data_ptr<int64_t>(), dst, n);
            }
            else
            {
                TORCH_CHECK(false, "Inkling2DecodeRunner: expected int32 or int64 tensor");
            }
        }
        else if (n == 1)
        {
            int32_t val = (src.scalar_type() == at::kLong)
                ? (int32_t)src.contiguous().data_ptr<int64_t>()[0]
                : src.to(at::kInt).contiguous().data_ptr<int32_t>()[0];
            hipLaunchKernelGGL(write_scalar_i32_kernel, dim3(1), dim3(32), 0, stream, dst, val);
        }
        else
        {
            at::Tensor sc = src.to(at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device_index)).contiguous();
            cuda_check(hipMemcpyAsync(dst, sc.data_ptr<int32_t>(), (size_t)n * sizeof(int32_t), hipMemcpyDeviceToDevice, stream));
        }
    }
};

// =============================================================================
// Inkling2DecodeRunner Public Methods
// =============================================================================

Inkling2DecodeRunner::Inkling2DecodeRunner(
    int device_index,
    int hidden_size,
    int num_hidden_layers,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int d_rel,
    int rel_extent,
    int sliding_window,
    int gate_rank,
    int loop_start,
    int loop_end,
    int loop_num_passes,
    int block_size,
    float rms_norm_eps,
    float qk_l2_clip,
    float rel_l2_clip,
    int log_scaling_n_floor,
    float log_scaling_alpha,
    float sm_scale,
    const std::vector<int>& layer_map,
    const at::Tensor& embed_norm_w,
    const at::Tensor& merged_msg_queries,
    const at::Tensor& final_output_query,
    const at::Tensor& final_norm_w
) : impl_(std::make_unique<Impl>())
{
    TORCH_CHECK(hidden_size % 128 == 0 && hidden_size <= 4096, "Inkling2DecodeRunner: hidden_size must be multiple of 128 <= 4096");
    TORCH_CHECK(head_dim == HEAD_DIM, "Inkling2DecodeRunner: head_dim must be 128");
    TORCH_CHECK(d_rel == D_REL, "Inkling2DecodeRunner: d_rel must be 16");
    TORCH_CHECK(num_q_heads % num_kv_heads == 0 && (num_q_heads / num_kv_heads) <= 8, "Inkling2DecodeRunner: unsupported GQA ratio");
    TORCH_CHECK(gate_rank % 8 == 0 && gate_rank <= 128, "Inkling2DecodeRunner: gate_rank must be multiple of 8 <= 128");
    TORCH_CHECK(!layer_map.empty() && layer_map.size() < 64, "Inkling2DecodeRunner: layer_map must have 1..63 visits");

    const at::cuda::OptionalCUDAGuard guard(at::Device(at::kCUDA, device_index));

    impl_->device_index = device_index;
    impl_->H = hidden_size;
    impl_->num_layers = num_hidden_layers;
    impl_->n_q = num_q_heads;
    impl_->n_kv = num_kv_heads;
    impl_->head_dim = head_dim;
    impl_->d_rel = d_rel;
    impl_->rel_extent = rel_extent;
    impl_->sliding_window = sliding_window;
    impl_->gate_rank = gate_rank;
    impl_->loop_start = loop_start;
    impl_->loop_end = loop_end;
    impl_->loop_num_passes = loop_num_passes;
    impl_->block_size = block_size;
    impl_->rms_norm_eps = rms_norm_eps;
    impl_->qk_l2_clip = qk_l2_clip;
    impl_->rel_l2_clip = rel_l2_clip;
    impl_->log_scaling_n_floor = log_scaling_n_floor;
    impl_->log_scaling_alpha = log_scaling_alpha;
    impl_->sm_scale = sm_scale;
    impl_->layer_map = layer_map;
    impl_->total_visits = (int)layer_map.size();

    std::vector<int> counts(num_hidden_layers, 0);
    impl_->visit_instance.resize(impl_->total_visits);
    for (int v = 0; v < impl_->total_visits; ++v)
    {
        int li = layer_map[v];
        TORCH_CHECK(li >= 0 && li < num_hidden_layers, "layer_map out of range");
        impl_->visit_instance[v] = counts[li]++;
    }

    at::Tensor enw = embed_norm_w.contiguous();
    at::Tensor mmq = merged_msg_queries.to(at::kFloat).contiguous();
    at::Tensor foq = final_output_query.to(at::kFloat).contiguous();
    at::Tensor fnw = final_norm_w.contiguous();
    impl_->embed_norm_w = enw.data_ptr();
    impl_->embed_norm_tag = resolve_dtype_tag(enw.scalar_type(), "embed_norm_w");
    impl_->merged_msg_queries = mmq.data_ptr<float>();
    impl_->final_output_query = foq.data_ptr<float>();
    impl_->final_norm_w = fnw.data_ptr();
    impl_->final_norm_tag = resolve_dtype_tag(fnw.scalar_type(), "final_norm_w");
    impl_->top_kept = { enw, mmq, foq, fnw };

    impl_->layers.resize(num_hidden_layers);
    impl_->visit_caches.resize(impl_->total_visits);

    impl_->alloc_arena();
    cuda_check(hipStreamCreateWithFlags(&impl_->capture_stream, hipStreamNonBlocking));
    cuda_check(hipEventCreateWithFlags(&impl_->sync_ev_in, hipEventDisableTiming));
    cuda_check(hipEventCreateWithFlags(&impl_->sync_ev_out, hipEventDisableTiming));
}

Inkling2DecodeRunner::~Inkling2DecodeRunner()
{
    if (impl_) impl_->destroy_stream_and_graphs();
}

void Inkling2DecodeRunner::register_layer(
    int layer_idx,
    bool is_local,
    bool is_loop_layer,
    bool is_block_boundary,
    float sconv_inv_scale_kv,
    float sconv_inv_scale_res,
    const c10::optional<at::Tensor>& attn_query,
    const at::Tensor& mlp_query,
    const at::Tensor& attn_norm_w,
    const at::Tensor& mlp_norm_w,
    const c10::optional<at::Tensor>& q_down_w,
    const c10::optional<at::Tensor>& q_forget_w,
    const c10::optional<at::Tensor>& q_gain_w,
    const c10::optional<at::Tensor>& k_down_w,
    const c10::optional<at::Tensor>& k_forget_w,
    const c10::optional<at::Tensor>& k_gain_w,
    const c10::optional<at::Tensor>& v_down_w,
    const c10::optional<at::Tensor>& v_forget_w,
    const c10::optional<at::Tensor>& v_gain_w,
    const c10::optional<at::Tensor>& mlp_down_w,
    const c10::optional<at::Tensor>& mlp_forget_w,
    const c10::optional<at::Tensor>& mlp_gain_w,
    const std::vector<at::Tensor>& attn_trellises,
    const std::vector<at::Tensor>& attn_suhs,
    const std::vector<at::Tensor>& attn_svhs,
    const std::vector<int>& attn_ks,
    const std::vector<int>& attn_cbs,
    const at::Tensor& sink_w_t,
    const c10::optional<at::Tensor>& sink_bias,
    const at::Tensor& q_scale,
    const at::Tensor& rel_scale,
    const at::Tensor& rel_proj_h_t,
    const at::Tensor& k_sconv_w,
    const at::Tensor& v_sconv_w,
    const c10::optional<at::Tensor>& k_wproj,
    const c10::optional<at::Tensor>& v_wproj,
    const at::Tensor& attn_sconv_w,
    const at::Tensor& mlp_sconv_w,
    int intermediate_dim,
    int num_experts,
    int num_local_experts,
    int routing_first,
    int top_k,
    int act_function,
    float act_limit,
    float act_up_limit,
    const at::Tensor& router_gate_t,
    const c10::optional<at::Tensor>& router_e_score_bias,
    float routed_scaling_factor,
    int routing_act,
    int K_gate, int cb_gate,
    int K_up, int cb_up,
    int K_down, int cb_down,
    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh
)
{
    TORCH_CHECK(layer_idx >= 0 && layer_idx < impl_->num_layers, "layer_idx out of range");
    TORCH_CHECK(attn_trellises.size() == 6 && attn_suhs.size() == 6 && attn_svhs.size() == 6 &&
                attn_ks.size() == 6 && attn_cbs.size() == 6,
                "attn_* vectors must have size 6 [wq, gate, wr, wk, wv, wo]");

    const at::cuda::OptionalCUDAGuard guard(at::Device(at::kCUDA, impl_->device_index));
    impl_->clear_graphs();

    Impl::LayerDesc& L = impl_->layers[layer_idx];
    L = Impl::LayerDesc{};
    L.registered = true;
    L.is_local = is_local;
    L.is_loop_layer = is_loop_layer;
    L.is_block_boundary = is_block_boundary;
    L.sconv_inv_scale_kv = sconv_inv_scale_kv;
    L.sconv_inv_scale_res = sconv_inv_scale_res;

    auto keep = [&](at::Tensor t) -> at::Tensor {
        t = t.contiguous();
        L.kept.push_back(t);
        return t;
    };

    if (attn_query.has_value() && attn_query.value().defined())
    {
        at::Tensor aq = keep(attn_query.value().to(at::kFloat));
        L.attn_query = aq.data_ptr<float>();
    }
    at::Tensor mq = keep(mlp_query.to(at::kFloat));
    L.mlp_query = mq.data_ptr<float>();

    at::Tensor anw = keep(attn_norm_w);
    L.attn_norm_w = anw.data_ptr();
    L.attn_norm_tag = resolve_dtype_tag(anw.scalar_type(), "attn_norm_w");

    at::Tensor mnw = keep(mlp_norm_w);
    L.mlp_norm_w = mnw.data_ptr();
    L.mlp_norm_tag = resolve_dtype_tag(mnw.scalar_type(), "mlp_norm_w");

    if (is_loop_layer)
    {
        auto bind_gate = [&](Impl::MsgGateDesc& gd,
                             const c10::optional<at::Tensor>& dw,
                             const c10::optional<at::Tensor>& fw,
                             const c10::optional<at::Tensor>& gw) {
            TORCH_CHECK(dw.has_value() && fw.has_value() && gw.has_value(), "loop layer requires message gate tensors");
            at::Tensor td = keep(dw.value());
            at::Tensor tf = keep(fw.value());
            at::Tensor tg = keep(gw.value());
            gd.down_w = td.data_ptr();
            gd.forget_w = tf.data_ptr();
            gd.gain_w = tg.data_ptr();
            gd.down_tag = resolve_dtype_tag(td.scalar_type(), "msg_gate.down_w");
            gd.fg_tag = resolve_dtype_tag(tf.scalar_type(), "msg_gate.forget_w");
            TORCH_CHECK(resolve_dtype_tag(tg.scalar_type(), "msg_gate.gain_w") == gd.fg_tag,
                        "msg_gate forget_w and gain_w dtype mismatch");
        };
        bind_gate(L.q_gate, q_down_w, q_forget_w, q_gain_w);
        bind_gate(L.k_gate, k_down_w, k_forget_w, k_gain_w);
        bind_gate(L.v_gate, v_down_w, v_forget_w, v_gain_w);
        bind_gate(L.mlp_gate, mlp_down_w, mlp_forget_w, mlp_gain_w);
        TORCH_CHECK(L.q_gate.down_tag == L.k_gate.down_tag && L.q_gate.down_tag == L.v_gate.down_tag,
                    "q/k/v down_w dtypes must match");
        TORCH_CHECK(L.q_gate.fg_tag == L.k_gate.fg_tag && L.q_gate.fg_tag == L.v_gate.fg_tag,
                    "q/k/v forget/gain dtypes must match");
    }

    const int expected_out[6] = {
        impl_->n_q * impl_->head_dim,
        impl_->n_q * impl_->head_dim,
        impl_->n_q * impl_->d_rel,
        impl_->n_kv * impl_->head_dim,
        impl_->n_kv * impl_->head_dim,
        impl_->H
    };
    for (int p = 0; p < 6; ++p)
    {
        at::Tensor tr = keep(attn_trellises[p]);
        at::Tensor su = keep(attn_suhs[p]);
        at::Tensor sv = keep(attn_svhs[p]);
        L.attn_mats[p].trellis = reinterpret_cast<const uint16_t*>(tr.data_ptr());
        L.attn_mats[p].suh = reinterpret_cast<const half*>(su.data_ptr());
        L.attn_mats[p].svh = reinterpret_cast<const half*>(sv.data_ptr());
        L.attn_mats[p].K = attn_ks[p];
        L.attn_mats[p].cb = attn_cbs[p];
        L.attn_mats[p].out_features = expected_out[p];
    }

    at::Tensor sw = keep(sink_w_t.to(at::kHalf));
    L.sink_w_t = reinterpret_cast<const half*>(sw.data_ptr());
    if (sink_bias.has_value() && sink_bias.value().defined())
    {
        at::Tensor sb = keep(sink_bias.value().to(at::kHalf));
        L.sink_bias = reinterpret_cast<const half*>(sb.data_ptr());
    }

    auto normalize_head_scale = [&](const at::Tensor& s, int n_heads, int dim, const char* name) -> at::Tensor {
        at::Tensor sf = s.to(at::kFloat).contiguous();
        const int64_t sn = sf.numel();
        if (sn == (int64_t)n_heads * dim)
            return sf.view({n_heads, dim});
        if (sn == dim && sf.size(-1) == dim)
            return sf.view({1, dim}).expand({n_heads, dim}).contiguous();
        if (sn == n_heads && sf.dim() >= 2 && sf.size(-1) == 1 && sf.size(-2) == n_heads)
            return sf.view({n_heads, 1}).expand({n_heads, dim}).contiguous();
        if (sn == 1)
            return sf.view({1, 1}).expand({n_heads, dim}).contiguous();
        TORCH_CHECK(false, name, ": unsupported scale shape for (", n_heads, ", ", dim, ")");
    };
    at::Tensor qs = keep(normalize_head_scale(q_scale, impl_->n_q, HEAD_DIM, "q_scale"));
    at::Tensor rs = keep(normalize_head_scale(rel_scale, impl_->n_q, D_REL, "rel_scale"));
    at::Tensor rpt = keep(rel_proj_h_t.to(at::kHalf));
    L.q_scale_f32 = qs.data_ptr<float>();
    L.rel_scale_f32 = rs.data_ptr<float>();
    L.rel_proj_h_t = reinterpret_cast<const half*>(rpt.data_ptr());

    at::Tensor ksw = keep(k_sconv_w.to(at::kFloat));
    at::Tensor vsw = keep(v_sconv_w.to(at::kFloat));
    L.k_sconv_w = ksw.data_ptr<float>();
    L.v_sconv_w = vsw.data_ptr<float>();
    if (!is_local)
    {
        TORCH_CHECK(k_wproj.has_value() && v_wproj.has_value(), "global layer requires k_wproj and v_wproj");
        at::Tensor kwp = keep(k_wproj.value());
        at::Tensor vwp = keep(v_wproj.value());
        L.k_wproj = kwp.data_ptr();
        L.v_wproj = vwp.data_ptr();
        L.wproj_tag = resolve_dtype_tag(kwp.scalar_type(), "k_wproj");
        TORCH_CHECK(resolve_dtype_tag(vwp.scalar_type(), "v_wproj") == L.wproj_tag, "k_wproj/v_wproj dtype mismatch");
    }

    at::Tensor asw = keep(attn_sconv_w.to(at::kFloat));
    at::Tensor msw = keep(mlp_sconv_w.to(at::kFloat));
    L.attn_sconv_w = asw.data_ptr<float>();
    L.mlp_sconv_w = msw.data_ptr<float>();

    // MoE descriptor
    at::Tensor rgt = keep(router_gate_t.to(at::kHalf));
    const void* rb_ptr = nullptr;
    if (router_e_score_bias.has_value() && router_e_score_bias.value().defined())
    {
        at::Tensor rbt = keep(router_e_score_bias.value().to(at::kHalf));
        rb_ptr = rbt.data_ptr();
    }
    at::Tensor gpt = keep(gate_ptrs_trellis);
    at::Tensor gps = keep(gate_ptrs_suh);
    at::Tensor gpv = keep(gate_ptrs_svh);
    at::Tensor upt = keep(up_ptrs_trellis);
    at::Tensor ups = keep(up_ptrs_suh);
    at::Tensor upv = keep(up_ptrs_svh);
    at::Tensor dpt = keep(down_ptrs_trellis);
    at::Tensor dps = keep(down_ptrs_suh);
    at::Tensor dpv = keep(down_ptrs_svh);

    Exl3MoeLayerDesc& md = L.moe_desc;
    md.hidden_dim = impl_->H;
    md.intermediate_dim = intermediate_dim;
    md.num_experts = num_experts;
    md.num_local_experts = num_local_experts;
    md.routing_first = routing_first;
    md.top_k = top_k;
    md.act_function = act_function;
    md.act_limit = act_limit;
    md.act_up_limit = act_up_limit;
    md.router_gate_t = rgt.data_ptr();
    md.router_e_score_bias = rb_ptr;
    md.routed_scaling_factor = routed_scaling_factor;
    md.routing_act = routing_act;
    md.K_gate = K_gate; md.cb_gate = cb_gate;
    md.K_up   = K_up;   md.cb_up   = cb_up;
    md.K_down = K_down; md.cb_down = cb_down;
    md.gate_trellis = reinterpret_cast<const uint16_t* const*>(gpt.data_ptr());
    md.gate_suh     = reinterpret_cast<const void* const*>(gps.data_ptr());
    md.gate_svh     = reinterpret_cast<const void* const*>(gpv.data_ptr());
    md.up_trellis   = reinterpret_cast<const uint16_t* const*>(upt.data_ptr());
    md.up_suh       = reinterpret_cast<const void* const*>(ups.data_ptr());
    md.up_svh       = reinterpret_cast<const void* const*>(upv.data_ptr());
    md.down_trellis = reinterpret_cast<const uint16_t* const*>(dpt.data_ptr());
    md.down_suh     = reinterpret_cast<const void* const*>(dps.data_ptr());
    md.down_svh     = reinterpret_cast<const void* const*>(dpv.data_ptr());

    impl_->ensure_moe_workspace(top_k, num_experts, intermediate_dim);
}

void Inkling2DecodeRunner::bind_visit_cache(
    int visit_idx,
    const at::Tensor& conv_k,
    const at::Tensor& conv_v,
    const at::Tensor& conv_attn,
    const at::Tensor& conv_mlp,
    const c10::optional<at::Tensor>& k_ring,
    const c10::optional<at::Tensor>& v_ring,
    int kv_mode,
    int page_size,
    float poly_c0,
    float poly_c1,
    const c10::optional<at::Tensor>& k_cache,
    const c10::optional<at::Tensor>& v_cache,
    const c10::optional<at::Tensor>& k_scales,
    const c10::optional<at::Tensor>& v_scales,
    const c10::optional<at::Tensor>& codebook,
    const c10::optional<at::Tensor>& k_qjl,
    const c10::optional<at::Tensor>& k_qjl_scales,
    const c10::optional<at::Tensor>& k_min_i8,
    const c10::optional<at::Tensor>& k_max_i8,
    const c10::optional<at::Tensor>& k_sum_scale
)
{
    TORCH_CHECK(visit_idx >= 0 && visit_idx < impl_->total_visits, "visit_idx out of range");
    Impl::VisitCacheDesc& VC = impl_->visit_caches[visit_idx];

    Impl::VisitCacheDesc next{};
    next.bound = true;
    next.conv_k = conv_k.data_ptr<float>();
    next.conv_v = conv_v.data_ptr<float>();
    next.conv_attn = conv_attn.data_ptr<float>();
    next.conv_mlp = conv_mlp.data_ptr<float>();
    next.hist_len_k = (int)conv_k.size(-1);
    next.hist_len_v = (int)conv_v.size(-1);
    next.hist_len_attn = (int)conv_attn.size(-1);
    next.hist_len_mlp = (int)conv_mlp.size(-1);
    next.kept = { conv_k, conv_v, conv_attn, conv_mlp };

    if (k_ring.has_value() && k_ring.value().defined())
    {
        TORCH_CHECK(v_ring.has_value() && v_ring.value().defined(), "v_ring required with k_ring");
        next.k_ring = reinterpret_cast<half*>(k_ring.value().data_ptr());
        next.v_ring = reinterpret_cast<half*>(v_ring.value().data_ptr());
        next.ring_size = (int)k_ring.value().size(1);
        next.kept.push_back(k_ring.value());
        next.kept.push_back(v_ring.value());
    }
    else
    {
        TORCH_CHECK(k_cache.has_value() && v_cache.has_value(), "k_cache/v_cache required for global visit");
        next.kv_mode = kv_mode;
        next.page_size = page_size;
        next.poly_c0 = poly_c0;
        next.poly_c1 = poly_c1;
        next.k_cache = k_cache.value().data_ptr();
        next.v_cache = v_cache.value().data_ptr();
        next.kept.push_back(k_cache.value());
        next.kept.push_back(v_cache.value());
        if (k_scales.has_value() && k_scales.value().defined())
        {
            next.k_scales = reinterpret_cast<half*>(k_scales.value().data_ptr());
            next.kept.push_back(k_scales.value());
        }
        if (v_scales.has_value() && v_scales.value().defined())
        {
            next.v_scales = reinterpret_cast<half*>(v_scales.value().data_ptr());
            next.kept.push_back(v_scales.value());
        }
        if (codebook.has_value() && codebook.value().defined())
        {
            at::Tensor cb = codebook.value().to(at::kFloat).contiguous();
            next.codebook = cb.data_ptr<float>();
            next.kept.push_back(cb);
        }
        if (k_qjl.has_value() && k_qjl.value().defined())
        {
            next.k_qjl = k_qjl.value().data_ptr<int32_t>();
            next.kept.push_back(k_qjl.value());
        }
        if (k_qjl_scales.has_value() && k_qjl_scales.value().defined())
        {
            next.k_qjl_scales = reinterpret_cast<half*>(k_qjl_scales.value().data_ptr());
            next.kept.push_back(k_qjl_scales.value());
        }
        if (k_min_i8.has_value() && k_min_i8.value().defined() &&
            k_max_i8.has_value() && k_max_i8.value().defined() &&
            k_sum_scale.has_value() && k_sum_scale.value().defined())
        {
            next.k_min_i8 = k_min_i8.value().data_ptr<int8_t>();
            next.k_max_i8 = k_max_i8.value().data_ptr<int8_t>();
            next.k_sum_scale = reinterpret_cast<half*>(k_sum_scale.value().data_ptr());
            next.kept.push_back(k_min_i8.value());
            next.kept.push_back(k_max_i8.value());
            next.kept.push_back(k_sum_scale.value());
        }
    }

    const bool ptrs_changed =
        !VC.bound ||
        VC.conv_k != next.conv_k || VC.conv_v != next.conv_v ||
        VC.conv_attn != next.conv_attn || VC.conv_mlp != next.conv_mlp ||
        VC.k_ring != next.k_ring || VC.v_ring != next.v_ring ||
        VC.kv_mode != next.kv_mode || VC.page_size != next.page_size ||
        VC.k_cache != next.k_cache || VC.v_cache != next.v_cache ||
        VC.k_scales != next.k_scales || VC.v_scales != next.v_scales ||
        VC.codebook != next.codebook ||
        VC.k_qjl != next.k_qjl || VC.k_qjl_scales != next.k_qjl_scales ||
        VC.k_min_i8 != next.k_min_i8 || VC.k_max_i8 != next.k_max_i8 ||
        VC.k_sum_scale != next.k_sum_scale;

    VC = std::move(next);
    if (ptrs_changed) impl_->clear_graphs();
}

void Inkling2DecodeRunner::clear_graphs()
{
    impl_->clear_graphs();
}

void Inkling2DecodeRunner::clear_cache_bindings()
{
    impl_->clear_graphs();
    for (auto& vc : impl_->visit_caches) vc = Impl::VisitCacheDesc{};
    impl_->last_tree_staged = false;
    impl_->last_tree_exports.clear();
}

std::tuple<at::Tensor, std::vector<at::Tensor>> Inkling2DecodeRunner::forward(
    const at::Tensor& x_in,
    const at::Tensor& slots,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    bool save_history,
    uint64_t export_mask,
    bool use_graph,
    const c10::optional<at::Tensor>& tree_depths,
    const c10::optional<at::Tensor>& tree_attn_mask,
    const c10::optional<at::Tensor>& tree_sconv_parents,
    bool save_tree_staging
)
{
    TORCH_CHECK(x_in.dim() == 3 && x_in.size(0) == 1, "Inkling2DecodeRunner: x_in must have shape (1, M, H)");
    const int M = (int)x_in.size(1);
    TORCH_CHECK(M >= 1 && M <= MAX_M, "Inkling2DecodeRunner: M must be in 1..12");
    TORCH_CHECK((int)x_in.size(2) == impl_->H, "Inkling2DecodeRunner: hidden_size mismatch");

    const bool is_tree = tree_depths.has_value() && tree_depths.value().defined();
    if (is_tree)
    {
        TORCH_CHECK(tree_attn_mask.has_value() && tree_attn_mask.value().defined(), "tree_attn_mask required");
        TORCH_CHECK(tree_sconv_parents.has_value() && tree_sconv_parents.value().defined(), "tree_sconv_parents required");
        if (save_tree_staging) impl_->ensure_tree_staging();
    }
    else
    {
        save_tree_staging = false;
    }

    const at::cuda::OptionalCUDAGuard guard(at::Device(at::kCUDA, impl_->device_index));
    hipStream_t caller_stream = at::cuda::getCurrentCUDAStream().stream();
    hipStream_t run_stream = use_graph ? impl_->capture_stream : caller_stream;
    at::Device dev(at::kCUDA, impl_->device_index);

    // -------------------------------------------------------------------------
    // Phase A (strictly on caller_stream BEFORE sync_ev_in):
    //   Prepare ALL ATen conversions/contiguous copies AND allocate output tensors
    //   so run_stream NEVER races with caller_stream casts or recycled allocator blocks!
    // -------------------------------------------------------------------------
    const int x_in_tag = resolve_dtype_tag(x_in.scalar_type(), "x_in");
    const size_t x_elem_bytes = (x_in_tag == DT_F32) ? sizeof(float) : sizeof(half);
    at::Tensor x_prep = (x_in.is_cuda() && x_in.is_contiguous())
        ? x_in : x_in.to(dev).contiguous();

    auto prep_i32_or_i64 = [&](const at::Tensor& src, int n, int32_t& host_scalar_out, bool& is_host_scalar) -> at::Tensor {
        is_host_scalar = false;
        host_scalar_out = 0;
        if (src.is_cuda())
        {
            return src.is_contiguous() ? src : src.contiguous();
        }
        if (n == 1)
        {
            is_host_scalar = true;
            host_scalar_out = (src.scalar_type() == at::kLong)
                ? (int32_t)src.contiguous().data_ptr<int64_t>()[0]
                : src.to(at::kInt).contiguous().data_ptr<int32_t>()[0];
            return at::Tensor();
        }
        return src.to(at::TensorOptions().dtype(at::kInt).device(dev)).contiguous();
    };

    int32_t slot_host = 0, seq_host = 0, td_host = 0;
    bool slot_is_host = false, seq_is_host = false, td_is_host = false;
    at::Tensor slots_prep = prep_i32_or_i64(slots, 1, slot_host, slot_is_host);
    at::Tensor seq_prep   = prep_i32_or_i64(cache_seqlens, 1, seq_host, seq_is_host);

    int num_pages = 0;
    at::Tensor bt_prep;
    if (block_table.defined() && block_table.numel() > 0)
    {
        num_pages = std::min((int)block_table.numel(), MAX_PAGES);
        bt_prep = (block_table.is_cuda() && block_table.scalar_type() == at::kInt && block_table.is_contiguous())
            ? block_table : block_table.to(at::TensorOptions().dtype(at::kInt).device(dev)).contiguous();
    }

    at::Tensor td_prep, tm_prep, tp_prep;
    if (is_tree)
    {
        td_prep = prep_i32_or_i64(tree_depths.value(), M, td_host, td_is_host);
        tm_prep = (tree_attn_mask.value().is_cuda() && tree_attn_mask.value().scalar_type() == at::kByte && tree_attn_mask.value().is_contiguous())
            ? tree_attn_mask.value() : tree_attn_mask.value().to(at::TensorOptions().dtype(at::kByte).device(dev)).contiguous();
        tp_prep = (tree_sconv_parents.value().is_cuda() && tree_sconv_parents.value().scalar_type() == at::kInt && tree_sconv_parents.value().is_contiguous())
            ? tree_sconv_parents.value() : tree_sconv_parents.value().to(at::TensorOptions().dtype(at::kInt).device(dev)).contiguous();
    }

    // Allocate outputs on caller_stream BEFORE sync_ev_in so recycled blocks are safe on run_stream
    auto f16_opts = at::TensorOptions().dtype(at::kHalf).device(dev);
    at::Tensor out_hidden = at::empty({1, M, impl_->H}, f16_opts);
    std::vector<at::Tensor> exports;
    int num_exports = 0;
    for (int v = 0; v <= impl_->total_visits && v < 64; ++v)
    {
        if ((export_mask >> v) & 1ULL)
        {
            exports.push_back(at::empty({1, M, impl_->H}, f16_opts));
            num_exports++;
        }
    }

    // Event Sync 1: caller_stream -> run_stream (ZERO ATen ops allowed until Event Sync 2!)
    if (use_graph)
    {
        cuda_check(hipEventRecord(impl_->sync_ev_in, caller_stream));
        cuda_check(hipStreamWaitEvent(run_stream, impl_->sync_ev_in, 0));
    }

    // -------------------------------------------------------------------------
    // Phase B (strictly raw HIP ops on run_stream):
    //   Stage dynamic inputs into fixed arena -> run/replay 48 visits -> copy outputs
    // -------------------------------------------------------------------------
    cuda_check(hipMemcpyAsync(
        impl_->d_x_in, x_prep.data_ptr(), (size_t)M * impl_->H * x_elem_bytes,
        hipMemcpyDeviceToDevice, run_stream
    ));

    auto stage_i32 = [&](const at::Tensor& prep, bool is_host, int32_t host_val, int32_t* dst, int n) {
        if (is_host)
        {
            hipLaunchKernelGGL(write_scalar_i32_kernel, dim3(1), dim3(32), 0, run_stream, dst, host_val);
        }
        else if (prep.scalar_type() == at::kInt)
        {
            cuda_check(hipMemcpyAsync(dst, prep.data_ptr<int32_t>(), (size_t)n * sizeof(int32_t), hipMemcpyDeviceToDevice, run_stream));
        }
        else if (prep.scalar_type() == at::kLong)
        {
            TORCH_CHECK(n <= 32, "Inkling2DecodeRunner: i64->i32 cast supports n <= 32");
            hipLaunchKernelGGL(cast_i64_to_i32_kernel, dim3(1), dim3(32), 0, run_stream, prep.data_ptr<int64_t>(), dst, n);
        }
        else
        {
            TORCH_CHECK(false, "Inkling2DecodeRunner: expected int32 or int64 tensor");
        }
    };

    stage_i32(slots_prep, slot_is_host, slot_host, impl_->d_slot, 1);
    stage_i32(seq_prep,   seq_is_host,  seq_host,  impl_->d_seqlen, 1);

    if (num_pages > 0)
    {
        cuda_check(hipMemcpyAsync(
            impl_->d_block_table, bt_prep.data_ptr<int32_t>(), (size_t)num_pages * sizeof(int32_t),
            hipMemcpyDeviceToDevice, run_stream
        ));
    }
    hipLaunchKernelGGL(write_scalar_i32_kernel, dim3(1), dim3(32), 0, run_stream, impl_->d_num_pages, num_pages);

    if (is_tree)
    {
        stage_i32(td_prep, td_is_host, td_host, impl_->d_tree_depths, M);
        cuda_check(hipMemcpyAsync(
            impl_->d_tree_attn_mask, tm_prep.data_ptr<uint8_t>(), (size_t)M * M,
            hipMemcpyDeviceToDevice, run_stream
        ));
        cuda_check(hipMemcpyAsync(
            impl_->d_tree_sconv_parents, tp_prep.data_ptr<int32_t>(), (size_t)M * 3 * sizeof(int32_t),
            hipMemcpyDeviceToDevice, run_stream
        ));
    }

    // Execute 48 visits (static-shape HIP Graph capture/replay or direct eager)
    if (use_graph)
    {
        Impl::GraphKey key{ M, x_in_tag, is_tree, save_history, save_tree_staging, export_mask };
        auto it = impl_->graphs.find(key);
        if (it == impl_->graphs.end())
        {
            cuda_check(hipDeviceSynchronize());
            cuda_check(hipStreamBeginCapture(run_stream, hipStreamCaptureModeThreadLocal));
            impl_->run_48_visits(M, x_in_tag, is_tree, save_history, save_tree_staging, export_mask, run_stream);
            Impl::CapturedGraph cg{};
            cuda_check(hipStreamEndCapture(run_stream, &cg.graph));
            cuda_check(hipGraphInstantiate(&cg.exec, cg.graph, nullptr, nullptr, 0));
            it = impl_->graphs.emplace(key, cg).first;
            impl_->graph_captures++;
        }
        else
        {
            impl_->graph_hits++;
        }
        cuda_check(hipGraphLaunch(it->second.exec, run_stream));
    }
    else
    {
        impl_->run_48_visits(M, x_in_tag, is_tree, save_history, save_tree_staging, export_mask, run_stream);
    }

    // Copy outputs out of static arena so caller tensors never alias internal buffers
    cuda_check(hipMemcpyAsync(
        out_hidden.data_ptr(), impl_->d_out_hidden,
        (size_t)M * impl_->H * sizeof(half), hipMemcpyDeviceToDevice, run_stream
    ));
    for (int exp_idx = 0; exp_idx < num_exports; ++exp_idx)
    {
        cuda_check(hipMemcpyAsync(
            exports[exp_idx].data_ptr(), impl_->d_export_buf + (size_t)exp_idx * MAX_M * impl_->H,
            (size_t)M * impl_->H * sizeof(half), hipMemcpyDeviceToDevice, run_stream
        ));
    }

    // Event Sync 2: run_stream -> caller_stream (before returning or freeing local *_prep tensors!)
    if (use_graph)
    {
        cuda_check(hipEventRecord(impl_->sync_ev_out, run_stream));
        cuda_check(hipStreamWaitEvent(caller_stream, impl_->sync_ev_out, 0));
    }

    if (is_tree && save_tree_staging)
    {
        impl_->last_tree_staged = true;
        impl_->last_tree_M = M;
        impl_->last_tree_exports = exports;
    }
    else
    {
        impl_->last_tree_staged = false;
        impl_->last_tree_exports.clear();
    }

    cuda_check(cudaPeekAtLastError());
    return std::make_tuple(out_hidden, exports);
}

std::vector<at::Tensor> Inkling2DecodeRunner::commit_tree_path(
    const at::Tensor& slots,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    const at::Tensor& accepted_nodes
)
{
    TORCH_CHECK(impl_->last_tree_staged, "commit_tree_path: no staged tree state (call forward with save_tree_staging=True first)");
    const int L = (int)accepted_nodes.numel();
    TORCH_CHECK(L >= 1 && L <= impl_->last_tree_M, "commit_tree_path: accepted_nodes length out of range");

    const at::cuda::OptionalCUDAGuard guard(at::Device(at::kCUDA, impl_->device_index));
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    impl_->copy_i32_or_i64_to_dev(slots, impl_->d_slot, 1, stream);
    impl_->copy_i32_or_i64_to_dev(cache_seqlens, impl_->d_seqlen, 1, stream);
    impl_->copy_i32_or_i64_to_dev(accepted_nodes, impl_->d_accepted_nodes, L, stream);

    if (block_table.defined() && block_table.numel() > 0)
    {
        const int num_pages = std::min((int)block_table.numel(), MAX_PAGES);
        at::Device dev(at::kCUDA, impl_->device_index);
        at::Tensor bt = (block_table.is_cuda() && block_table.scalar_type() == at::kInt && block_table.is_contiguous())
            ? block_table : block_table.to(at::TensorOptions().dtype(at::kInt).device(dev)).contiguous();
        cuda_check(hipMemcpyAsync(
            impl_->d_block_table, bt.data_ptr<int32_t>(), (size_t)num_pages * sizeof(int32_t),
            hipMemcpyDeviceToDevice, stream
        ));
        hipLaunchKernelGGL(write_scalar_i32_kernel, dim3(1), dim3(32), 0, stream, impl_->d_num_pages, num_pages);
    }

    const int kv_dim = impl_->n_kv * impl_->head_dim;
    const int H = impl_->H;

    for (int v = 0; v < impl_->total_visits; ++v)
    {
        const Impl::LayerDesc& Lyr = impl_->layers[impl_->layer_map[v]];
        const Impl::VisitCacheDesc& VC = impl_->visit_caches[v];

        const half* kr = impl_->d_tree_k_raw + (size_t)v * MAX_M * kv_dim;
        const half* vr = impl_->d_tree_v_raw + (size_t)v * MAX_M * kv_dim;
        const half* kn = impl_->d_tree_k_norm + (size_t)v * MAX_M * kv_dim;
        const half* vn = impl_->d_tree_v_norm + (size_t)v * MAX_M * kv_dim;
        const float* ar = impl_->d_tree_attn_raw + (size_t)v * MAX_M * H;
        const float* mr = impl_->d_tree_mlp_raw + (size_t)v * MAX_M * H;

        // 1. Update all 4 short-conv state tails (last 3 nodes along accepted path)
        hipLaunchKernelGGL((commit_conv_buf_kernel<true>),  dim3((kv_dim + 63) >> 6), dim3(64), 0, stream, kr, VC.conv_k,    impl_->d_slot, impl_->d_accepted_nodes, L, kv_dim, VC.hist_len_k);
        hipLaunchKernelGGL((commit_conv_buf_kernel<true>),  dim3((kv_dim + 63) >> 6), dim3(64), 0, stream, vr, VC.conv_v,    impl_->d_slot, impl_->d_accepted_nodes, L, kv_dim, VC.hist_len_v);
        hipLaunchKernelGGL((commit_conv_buf_kernel<false>), dim3((H + 63) >> 6),      dim3(64), 0, stream, ar, VC.conv_attn, impl_->d_slot, impl_->d_accepted_nodes, L, H,      VC.hist_len_attn);
        hipLaunchKernelGGL((commit_conv_buf_kernel<false>), dim3((H + 63) >> 6),      dim3(64), 0, stream, mr, VC.conv_mlp,  impl_->d_slot, impl_->d_accepted_nodes, L, H,      VC.hist_len_mlp);

        // 2. Commit winning path's K/V into SWA ring or global paged cache
        if (Lyr.is_local)
        {
            hipLaunchKernelGGL(
                commit_swa_ring_kernel, dim3(L), dim3(impl_->n_kv * 32), 0, stream,
                kn, vn, VC.k_ring, VC.v_ring,
                impl_->d_slot, impl_->d_seqlen, impl_->d_accepted_nodes,
                L, impl_->n_kv, VC.ring_size
            );
        }
        else
        {
            launch_global_kv_append(
                VC.kv_mode, kn, vn,
                VC.k_cache, VC.v_cache, VC.k_scales, VC.v_scales, VC.codebook,
                VC.k_qjl, VC.k_qjl_scales,
                impl_->d_seqlen, impl_->d_block_table, impl_->d_num_pages, impl_->d_accepted_nodes,
                L, impl_->n_kv, VC.page_size, VC.poly_c0, VC.poly_c1, stream
            );
            if (VC.k_min_i8 != nullptr)
            {
                hipLaunchKernelGGL(
                    update_page_k_summary_raw_kernel, dim3(impl_->n_kv), dim3(32), 0, stream,
                    kn, impl_->d_seqlen, impl_->d_block_table, impl_->d_num_pages, impl_->d_accepted_nodes,
                    VC.k_min_i8, VC.k_max_i8, VC.k_sum_scale, L, impl_->n_kv, VC.page_size
                );
            }
        }
    }

    // Slice exported DSpark taps to winning path [1, L, H]
    std::vector<at::Tensor> committed_exports;
    if (!impl_->last_tree_exports.empty())
    {
        at::Tensor idx_l = accepted_nodes.to(at::TensorOptions().dtype(at::kLong).device(at::kCUDA, impl_->device_index)).contiguous();
        committed_exports.reserve(impl_->last_tree_exports.size());
        for (const auto& t : impl_->last_tree_exports)
            committed_exports.push_back(t.index_select(1, idx_l).contiguous());
    }

    impl_->last_tree_staged = false;
    impl_->last_tree_exports.clear();
    cuda_check(cudaPeekAtLastError());
    return committed_exports;
}

std::tuple<int64_t, int64_t, int64_t> Inkling2DecodeRunner::stats() const
{
    return std::make_tuple(
        impl_->graph_hits,
        impl_->graph_captures,
        (int64_t)(impl_->arena_bytes + impl_->moe_ws_bytes)
    );
}
