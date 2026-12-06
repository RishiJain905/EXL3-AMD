// Fused ROCm/HIP compaction and acceleration kernels for Inkling-2-Mini DSpark
// block drafter (Inkling2MTPModel), targeting RDNA3 wave32 (gfx1101, ROCm 7.2.4).
//
// Kernels:
//   1. inkling2_dspark_q4_quantize       : GPU asymmetric 4-bit (g=32|64) packer with MSE clipping
//   2. inkling2_dspark_q4_dequant        : Fast FP16 unpack for prefill M > 16 rocBLAS fallback
//   3. inkling2_dspark_q4_linear         : Barrier-free RDNA3 fdot2 Q4A GEMV/small-M (+ residual)
//   4. inkling2_dspark_q4_gate_up_silu   : Fused Q4A SwiGLU gate*up+SiLU for M <= 16
//   5. inkling2_dspark_mix_rmsnorm       : Zero-stack tap mix + RMSNorm -> FP16
//   6. inkling2_dspark_markov_rnn_step_i8: Fused lookup+cat+INT8 rnn_proj+GRU step
//   7. inkling2_markov_bias_argmax_i8    : Per-row INT8 _folded_w Markov bias + deterministic argmax

#include "inkling2_dspark_ops.hip.h"

#include <ATen/ATen.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "util.h"
#include "util.cuh"

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_dspark_ops_abi() { return 1; }

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_dspark_v3_abi() { return 1; }

namespace {

enum DSparkDTypeTag : int {
    DS_DT_F32  = 0,
    DS_DT_F16  = 1,
    DS_DT_BF16 = 2,
};

inline int ds_dtype_tag(at::ScalarType st, const char* name)
{
    if (st == at::kFloat) return DS_DT_F32;
    if (st == at::kHalf) return DS_DT_F16;
    if (st == at::kBFloat16) return DS_DT_BF16;
    TORCH_CHECK(false, name, ": expected float32, float16, or bfloat16");
}

inline size_t ds_dtype_elem_size(int tag)
{
    return (tag == DS_DT_F32) ? 4 : 2;
}

__device__ __forceinline__ float ds_bf16_to_f32(uint16_t v)
{
    return __uint_as_float((uint32_t) v << 16);
}

__device__ __forceinline__ float ds_load_scalar_f32(const void* ptr, int tag, size_t idx)
{
    if (tag == DS_DT_F32) return static_cast<const float*>(ptr)[idx];
    if (tag == DS_DT_F16) return __half2float(static_cast<const half*>(ptr)[idx]);
    return ds_bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ float4 ds_load_f4_tag(const void* ptr, int tag, size_t idx4)
{
    if (tag == DS_DT_F32)
    {
        return static_cast<const float4*>(ptr)[idx4];
    }
    if (tag == DS_DT_F16)
    {
        uint2 raw = static_cast<const uint2*>(ptr)[idx4];
        float2 lo = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        float2 hi = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    uint2 raw = static_cast<const uint2*>(ptr)[idx4];
    return make_float4(
        ds_bf16_to_f32((uint16_t)(raw.x & 0xffffu)),
        ds_bf16_to_f32((uint16_t)(raw.x >> 16)),
        ds_bf16_to_f32((uint16_t)(raw.y & 0xffffu)),
        ds_bf16_to_f32((uint16_t)(raw.y >> 16))
    );
}

__device__ __forceinline__ void ds_store_h4(half* ptr, size_t idx4, const float4& v)
{
    half4 h4(
        __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y)),
        __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w))
    );
    WRITE64(reinterpret_cast<half4*>(ptr) + idx4, h4);
}

__device__ __forceinline__ float ds_warp_reduce_sum(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float ds_warp_reduce_min(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fminf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float ds_warp_reduce_max(float v)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ bool ds_is_better_cand(float v_new, int i_new, float v_cur, int i_cur)
{
    if (i_new < 0) return false;
    if (i_cur < 0) return true;
    return (v_new > v_cur) || (v_new == v_cur && i_new < i_cur);
}

__device__ __forceinline__ void ds_warp_reduce_argmax(float& val, int& idx)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        float ov = __shfl_xor(val, off, 32);
        int oi = __shfl_xor(idx, off, 32);
        if (ds_is_better_cand(ov, oi, val, idx))
        {
            val = ov;
            idx = oi;
        }
    }
}

// Unpack 8 interleaved 4-bit unsigned nibbles in `p` into 4 FP16 half2 pairs:
//   bits  0..3 : q0, bits 16..19: q1 -> w01 = (q0, q1) * s + z
//   bits  4..7 : q2, bits 20..23: q3 -> w23 = (q2, q3) * s + z
//   bits  8..11: q4, bits 24..27: q5 -> w45 = (q4, q5) * s + z
//   bits 12..15: q6, bits 28..31: q7 -> w67 = (q6, q7) * s + z
// Uses IEEE-754 binary16 exact bias 0x6400 == 1024.0h (ULP == 1.0) so
// (0x6400 | nibble) - 1024.0h == float16(nibble) with zero int->float casts.
__device__ __forceinline__ void unpack_q4_8(
    uint32_t p,
    half2 s2,
    half2 z2,
    half2& w01,
    half2& w23,
    half2& w45,
    half2& w67
)
{
    const half2 c1024 = __float2half2_rn(1024.0f);
    uint32_t u01 = ( p        & 0x000F000Fu) | 0x64006400u;
    uint32_t u23 = ((p >>  4) & 0x000F000Fu) | 0x64006400u;
    uint32_t u45 = ((p >>  8) & 0x000F000Fu) | 0x64006400u;
    uint32_t u67 = ((p >> 12) & 0x000F000Fu) | 0x64006400u;
    w01 = __hfma2(__hsub2(half2_uint32(u01).as_half2, c1024), s2, z2);
    w23 = __hfma2(__hsub2(half2_uint32(u23).as_half2, c1024), s2, z2);
    w45 = __hfma2(__hsub2(half2_uint32(u45).as_half2, c1024), s2, z2);
    w67 = __hfma2(__hsub2(half2_uint32(u67).as_half2, c1024), s2, z2);
}

__device__ __forceinline__ uint32_t pack_8_nibbles_from_warp(int q, int lane)
{
    const int base = lane & ~7;
    int q0 = __shfl(q, base + 0, 32);
    int q1 = __shfl(q, base + 1, 32);
    int q2 = __shfl(q, base + 2, 32);
    int q3 = __shfl(q, base + 3, 32);
    int q4 = __shfl(q, base + 4, 32);
    int q5 = __shfl(q, base + 5, 32);
    int q6 = __shfl(q, base + 6, 32);
    int q7 = __shfl(q, base + 7, 32);
    return ((uint32_t)(q0 & 0xF))        | ((uint32_t)(q2 & 0xF) << 4)  |
           ((uint32_t)(q4 & 0xF) << 8)   | ((uint32_t)(q6 & 0xF) << 12) |
           ((uint32_t)(q1 & 0xF) << 16)  | ((uint32_t)(q3 & 0xF) << 20) |
           ((uint32_t)(q5 & 0xF) << 24)  | ((uint32_t)(q7 & 0xF) << 28);
}

// ============================================================================
// 1. GPU Asymmetric Groupwise Q4 Quantizer (GROUP_SIZE = 32 or 64)
// ============================================================================

template <int GROUP_SIZE>
__global__ __launch_bounds__(128)
void inkling2_dspark_q4_quantize_kernel(
    const void* __restrict__ weight,
    uint32_t* __restrict__ out_q,     // (N, K / 8)
    half2* __restrict__ out_sz,       // (N, K / GROUP_SIZE)
    int w_tag,
    int N,
    int K,
    int num_groups,
    int do_clip
)
{
    constexpr int WARPS = 4;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t g_global = (int64_t) blockIdx.x * WARPS + warp;
    const int64_t total_groups = (int64_t) N * num_groups;
    if (g_global >= total_groups) return;

    const int row = (int) (g_global / num_groups);
    const int g_col = (int) (g_global - (int64_t) row * num_groups);
    const size_t base_col = (size_t) row * K + (size_t) g_col * GROUP_SIZE;

    if constexpr (GROUP_SIZE == 32)
    {
        const float v = ds_load_scalar_f32(weight, w_tag, base_col + lane);
        const float wmin0 = ds_warp_reduce_min(v);
        const float wmax0 = ds_warp_reduce_max(v);
        const float mid = 0.5f * (wmin0 + wmax0);
        const float half0 = 0.5f * (wmax0 - wmin0);

        float best_err = INFINITY;
        half best_s = __float2half_rn(0.0f);
        half best_z = __float2half_rn(wmin0);
        int best_q = 0;

        constexpr float SHRINKS[4] = {1.0f, 0.94f, 0.88f, 0.82f};
        const int n_try = do_clip ? 4 : 1;

        for (int t = 0; t < n_try; ++t)
        {
            const float sh = SHRINKS[t];
            const float cur_min = (t == 0) ? wmin0 : (mid - half0 * sh);
            const float cur_max = (t == 0) ? wmax0 : (mid + half0 * sh);
            const float rng = cur_max - cur_min;
            half s_h = (rng > 1e-7f) ? __float2half_rn(rng / 15.0f) : __float2half_rn(0.0f);
            half z_h = __float2half_rn(cur_min);
            const float s_f = __half2float(s_h);
            const float z_f = __half2float(z_h);

            int q = 0;
            if (s_f > 0.0f)
            {
                float qf = rintf((v - z_f) / s_f);
                q = (int) fminf(15.0f, fmaxf(0.0f, qf));
            }
            const float rec = fmaf((float) q, s_f, z_f);
            const float d = v - rec;
            const float err = ds_warp_reduce_sum(d * d);
            if (err < best_err)
            {
                best_err = err;
                best_s = s_h;
                best_z = z_h;
                best_q = q;
            }
        }

        const uint32_t packed = pack_8_nibbles_from_warp(best_q, lane);
        if ((lane & 7) == 0)
        {
            const int K8 = K >> 3;
            out_q[(size_t) row * K8 + (size_t) g_col * 4 + (lane >> 3)] = packed;
        }
        if (lane == 0)
        {
            out_sz[(size_t) row * num_groups + g_col] = __halves2half2(best_s, best_z);
        }
    }
    else
    {
        // GROUP_SIZE == 64: lane holds v0 (offset lane) and v1 (offset lane + 32)
        const float v0 = ds_load_scalar_f32(weight, w_tag, base_col + lane);
        const float v1 = ds_load_scalar_f32(weight, w_tag, base_col + 32 + lane);
        const float wmin0 = ds_warp_reduce_min(fminf(v0, v1));
        const float wmax0 = ds_warp_reduce_max(fmaxf(v0, v1));
        const float mid = 0.5f * (wmin0 + wmax0);
        const float half0 = 0.5f * (wmax0 - wmin0);

        float best_err = INFINITY;
        half best_s = __float2half_rn(0.0f);
        half best_z = __float2half_rn(wmin0);
        int best_q0 = 0;
        int best_q1 = 0;

        constexpr float SHRINKS[4] = {1.0f, 0.94f, 0.88f, 0.82f};
        const int n_try = do_clip ? 4 : 1;

        for (int t = 0; t < n_try; ++t)
        {
            const float sh = SHRINKS[t];
            const float cur_min = (t == 0) ? wmin0 : (mid - half0 * sh);
            const float cur_max = (t == 0) ? wmax0 : (mid + half0 * sh);
            const float rng = cur_max - cur_min;
            half s_h = (rng > 1e-7f) ? __float2half_rn(rng / 15.0f) : __float2half_rn(0.0f);
            half z_h = __float2half_rn(cur_min);
            const float s_f = __half2float(s_h);
            const float z_f = __half2float(z_h);

            int q0 = 0, q1 = 0;
            if (s_f > 0.0f)
            {
                q0 = (int) fminf(15.0f, fmaxf(0.0f, rintf((v0 - z_f) / s_f)));
                q1 = (int) fminf(15.0f, fmaxf(0.0f, rintf((v1 - z_f) / s_f)));
            }
            const float d0 = v0 - fmaf((float) q0, s_f, z_f);
            const float d1 = v1 - fmaf((float) q1, s_f, z_f);
            const float err = ds_warp_reduce_sum(d0 * d0 + d1 * d1);
            if (err < best_err)
            {
                best_err = err;
                best_s = s_h;
                best_z = z_h;
                best_q0 = q0;
                best_q1 = q1;
            }
        }

        const uint32_t packed0 = pack_8_nibbles_from_warp(best_q0, lane);
        const uint32_t packed1 = pack_8_nibbles_from_warp(best_q1, lane);
        if ((lane & 7) == 0)
        {
            const int K8 = K >> 3;
            out_q[(size_t) row * K8 + (size_t) g_col * 8 + (lane >> 3)] = packed0;
            out_q[(size_t) row * K8 + (size_t) g_col * 8 + 4 + (lane >> 3)] = packed1;
        }
        if (lane == 0)
        {
            out_sz[(size_t) row * num_groups + g_col] = __halves2half2(best_s, best_z);
        }
    }
}

// ============================================================================
// 2. Fast Q4A -> FP16 Dequantizer (for prefill M > 16 rocBLAS path)
// ============================================================================

template <int GROUP_SIZE>
__global__ __launch_bounds__(256)
void inkling2_dspark_q4_dequant_kernel(
    const uint32_t* __restrict__ qweight,   // (N, K / 8)
    const half2* __restrict__ scale_zero,   // (N, K / GROUP_SIZE)
    uint4* __restrict__ out_u4,             // (N, K / 8) uint4 == (N, K) half
    int N,
    int K8,
    int num_groups
)
{
    constexpr int G_SHIFT = (GROUP_SIZE == 32) ? 2 : 3;  // 4 or 8 uint32 per group
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) N * K8;
    if (idx >= total) return;

    const int row = (int) (idx / K8);
    const int k8 = (int) (idx - (int64_t) row * K8);
    const int g = k8 >> G_SHIFT;

    const uint32_t p = qweight[idx];
    const half2 sz = scale_zero[(size_t) row * num_groups + g];
    const half2 s2 = __half2half2(__low2half(sz));
    const half2 z2 = __half2half2(__high2half(sz));

    half2 w01, w23, w45, w67;
    unpack_q4_8(p, s2, z2, w01, w23, w45, w67);

    uint4 out_val;
    out_val.x = half2_uint32(w01).as_uint32;
    out_val.y = half2_uint32(w23).as_uint32;
    out_val.z = half2_uint32(w45).as_uint32;
    out_val.w = half2_uint32(w67).as_uint32;
    out_u4[idx] = out_val;
}

// ============================================================================
// 3. LDS-Staged RDNA3 fdot2 Q4A Linear (+ optional residual) for small M
// ============================================================================

template <int BM, int GROUP_SIZE, bool HAS_RESIDUAL>
__global__ __launch_bounds__(256)
void inkling2_dspark_q4_linear_kernel(
    const uint4* __restrict__ x_u4,          // (M, K / 8) uint4 == (M, K) half
    const uint32_t* __restrict__ qweight,    // (N, K / 8)
    const half2* __restrict__ scale_zero,    // (N, K / GROUP_SIZE)
    const half* __restrict__ residual,       // optional (M, N)
    half* __restrict__ out,                  // (M, N)
    int M,
    int N,
    int K8,
    int num_groups
)
{
    constexpr int WARPS = 8;
    constexpr int THREADS = 256;
    constexpr int G_SHIFT = (GROUP_SIZE == 32) ? 2 : 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n = blockIdx.x * WARPS + warp;
    const bool valid_n = (n < N);

    const int m0 = blockIdx.y * BM;
    const int bm = (m0 + BM <= M) ? BM : (M - m0);
    const bool full_bm = (bm == BM);

    const uint32_t* qw_row = valid_n ? (qweight + (size_t) n * K8) : nullptr;
    const half2* sz_row = valid_n ? (scale_zero + (size_t) n * num_groups) : nullptr;

    // 4 KB LDS for BM=8 (8 x 32 x 16B): 8 warps share 1 cooperative load of X per 256-col tile,
    // cutting X L1/L2 traffic 8x and eliminating L1D thrashing on wide K=9216 down_proj.
    __shared__ uint4 s_x[BM][32];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int k_base = 0; k_base < K8; k_base += 32)
    {
        if (full_bm && (k_base + 32 <= K8))
        {
            if constexpr (BM == 8)
            {
                s_x[warp][lane] = x_u4[(size_t) (m0 + warp) * K8 + k_base + lane];
            }
            else
            {
                if (tid < BM * 32)
                {
                    const int m = tid >> 5;
                    const int c = tid & 31;
                    s_x[m][c] = x_u4[(size_t) (m0 + m) * K8 + k_base + c];
                }
            }
        }
        else
        {
            for (int idx = tid; idx < bm * 32; idx += THREADS)
            {
                const int m = idx >> 5;
                const int c = idx & 31;
                const int k8_ld = k_base + c;
                s_x[m][c] = (k8_ld < K8) ? x_u4[(size_t) (m0 + m) * K8 + k8_ld] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int k8 = k_base + lane;
        if (valid_n && k8 < K8)
        {
            const uint32_t p = qw_row[k8];
            const half2 sz = sz_row[k8 >> G_SHIFT];
            const half2 s2 = __half2half2(__low2half(sz));
            const half2 z2 = __half2half2(__high2half(sz));

            half2 w01, w23, w45, w67;
            unpack_q4_8(p, s2, z2, w01, w23, w45, w67);

            if (full_bm)
            {
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                {
                    const uint4 xr = s_x[m][lane];
                    acc[m] = __builtin_amdgcn_fdot2(w01, half2_uint32(xr.x).as_half2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w23, half2_uint32(xr.y).as_half2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w45, half2_uint32(xr.z).as_half2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w67, half2_uint32(xr.w).as_half2, acc[m], false);
                }
            }
            else
            {
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                {
                    if (m < bm)
                    {
                        const uint4 xr = s_x[m][lane];
                        acc[m] = __builtin_amdgcn_fdot2(w01, half2_uint32(xr.x).as_half2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w23, half2_uint32(xr.y).as_half2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w45, half2_uint32(xr.z).as_half2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w67, half2_uint32(xr.w).as_half2, acc[m], false);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n)
    {
        #pragma unroll
        for (int m = 0; m < BM; ++m)
        {
            if (m < bm)
            {
                float sum = ds_warp_reduce_sum(acc[m]);
                if (lane == 0)
                {
                    if constexpr (HAS_RESIDUAL)
                        sum += __half2float(residual[(size_t) (m0 + m) * N + n]);
                    out[(size_t) (m0 + m) * N + n] = __float2half_rn(sum);
                }
            }
        }
    }
}

// ============================================================================
// 4. Fused Q4A SwiGLU: silu(x @ gate.T) * (x @ up.T) for small M
// ============================================================================

template <int BM, int GROUP_SIZE>
__global__ __launch_bounds__(256)
void inkling2_dspark_q4_gate_up_silu_kernel(
    const uint4* __restrict__ x_u4,         // (M, K / 8)
    const uint32_t* __restrict__ gate_q,    // (N, K / 8)
    const half2* __restrict__ gate_sz,      // (N, K / GROUP_SIZE)
    const uint32_t* __restrict__ up_q,      // (N, K / 8)
    const half2* __restrict__ up_sz,        // (N, K / GROUP_SIZE)
    half* __restrict__ out,                 // (M, N)
    int M,
    int N,
    int K8,
    int num_groups
)
{
    constexpr int WARPS = 8;
    constexpr int THREADS = 256;
    constexpr int G_SHIFT = (GROUP_SIZE == 32) ? 2 : 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n = blockIdx.x * WARPS + warp;
    const bool valid_n = (n < N);

    const int m0 = blockIdx.y * BM;
    const int bm = (m0 + BM <= M) ? BM : (M - m0);
    const bool full_bm = (bm == BM);

    const uint32_t* gq_row = valid_n ? (gate_q + (size_t) n * K8) : nullptr;
    const half2* gsz_row = valid_n ? (gate_sz + (size_t) n * num_groups) : nullptr;
    const uint32_t* uq_row = valid_n ? (up_q + (size_t) n * K8) : nullptr;
    const half2* usz_row = valid_n ? (up_sz + (size_t) n * num_groups) : nullptr;

    __shared__ uint4 s_x[BM][32];

    float acc_g[BM];
    float acc_u[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m)
    {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (int k_base = 0; k_base < K8; k_base += 32)
    {
        if (full_bm && (k_base + 32 <= K8))
        {
            if constexpr (BM == 8)
            {
                s_x[warp][lane] = x_u4[(size_t) (m0 + warp) * K8 + k_base + lane];
            }
            else
            {
                if (tid < BM * 32)
                {
                    const int m = tid >> 5;
                    const int c = tid & 31;
                    s_x[m][c] = x_u4[(size_t) (m0 + m) * K8 + k_base + c];
                }
            }
        }
        else
        {
            for (int idx = tid; idx < bm * 32; idx += THREADS)
            {
                const int m = idx >> 5;
                const int c = idx & 31;
                const int k8_ld = k_base + c;
                s_x[m][c] = (k8_ld < K8) ? x_u4[(size_t) (m0 + m) * K8 + k8_ld] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int k8 = k_base + lane;
        if (valid_n && k8 < K8)
        {
            const int g = k8 >> G_SHIFT;
            const uint32_t pg = gq_row[k8];
            const half2 szg = gsz_row[g];
            const uint32_t pu = uq_row[k8];
            const half2 szu = usz_row[g];

            half2 wg01, wg23, wg45, wg67;
            half2 wu01, wu23, wu45, wu67;
            unpack_q4_8(pg, __half2half2(__low2half(szg)), __half2half2(__high2half(szg)), wg01, wg23, wg45, wg67);
            unpack_q4_8(pu, __half2half2(__low2half(szu)), __half2half2(__high2half(szu)), wu01, wu23, wu45, wu67);

            if (full_bm)
            {
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                {
                    const uint4 xr = s_x[m][lane];
                    const half2 x01 = half2_uint32(xr.x).as_half2;
                    const half2 x23 = half2_uint32(xr.y).as_half2;
                    const half2 x45 = half2_uint32(xr.z).as_half2;
                    const half2 x67 = half2_uint32(xr.w).as_half2;
                    acc_g[m] = __builtin_amdgcn_fdot2(wg01, x01, acc_g[m], false);
                    acc_g[m] = __builtin_amdgcn_fdot2(wg23, x23, acc_g[m], false);
                    acc_g[m] = __builtin_amdgcn_fdot2(wg45, x45, acc_g[m], false);
                    acc_g[m] = __builtin_amdgcn_fdot2(wg67, x67, acc_g[m], false);
                    acc_u[m] = __builtin_amdgcn_fdot2(wu01, x01, acc_u[m], false);
                    acc_u[m] = __builtin_amdgcn_fdot2(wu23, x23, acc_u[m], false);
                    acc_u[m] = __builtin_amdgcn_fdot2(wu45, x45, acc_u[m], false);
                    acc_u[m] = __builtin_amdgcn_fdot2(wu67, x67, acc_u[m], false);
                }
            }
            else
            {
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                {
                    if (m < bm)
                    {
                        const uint4 xr = s_x[m][lane];
                        const half2 x01 = half2_uint32(xr.x).as_half2;
                        const half2 x23 = half2_uint32(xr.y).as_half2;
                        const half2 x45 = half2_uint32(xr.z).as_half2;
                        const half2 x67 = half2_uint32(xr.w).as_half2;
                        acc_g[m] = __builtin_amdgcn_fdot2(wg01, x01, acc_g[m], false);
                        acc_g[m] = __builtin_amdgcn_fdot2(wg23, x23, acc_g[m], false);
                        acc_g[m] = __builtin_amdgcn_fdot2(wg45, x45, acc_g[m], false);
                        acc_g[m] = __builtin_amdgcn_fdot2(wg67, x67, acc_g[m], false);
                        acc_u[m] = __builtin_amdgcn_fdot2(wu01, x01, acc_u[m], false);
                        acc_u[m] = __builtin_amdgcn_fdot2(wu23, x23, acc_u[m], false);
                        acc_u[m] = __builtin_amdgcn_fdot2(wu45, x45, acc_u[m], false);
                        acc_u[m] = __builtin_amdgcn_fdot2(wu67, x67, acc_u[m], false);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n)
    {
        #pragma unroll
        for (int m = 0; m < BM; ++m)
        {
            if (m < bm)
            {
                const float gv = ds_warp_reduce_sum(acc_g[m]);
                const float uv = ds_warp_reduce_sum(acc_u[m]);
                if (lane == 0)
                {
                    const float sig = 1.0f / (1.0f + expf(-gv));
                    out[(size_t) (m0 + m) * N + n] = __float2half_rn(gv * sig * uv);
                }
            }
        }
    }
}

// ============================================================================
// 5. Zero-Stack Tap Mix + RMSNorm -> FP16
// ============================================================================

constexpr int DSPARK_MAX_TAPS = 8;

struct DSparkTapPtrs {
    const void* ptr[DSPARK_MAX_TAPS];
    uint8_t dtype[DSPARK_MAX_TAPS];
};

__global__ __launch_bounds__(256)
void inkling2_dspark_mix_rmsnorm_kernel(
    DSparkTapPtrs taps,
    const float* __restrict__ alpha,
    const void* __restrict__ norm_w,
    half* __restrict__ out,
    int num_taps,
    int H,
    int nw_tag,
    int vec4_ok,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_alpha[DSPARK_MAX_TAPS];
    __shared__ float s_red[WARPS];
    if (tid < num_taps) s_alpha[tid] = alpha[tid];
    __syncthreads();

    const float inv_H = 1.0f / (float) H;

    if (vec4_ok)
    {
        const int H4 = H >> 2;
        const size_t row_off4 = (size_t) row * H4;
        if (H4 <= THREADS * 4)
        {
            float4 reg[4];
            float sq = 0.0f;
            int it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int t = 0; t < num_taps; ++t)
                {
                    float4 xv = ds_load_f4_tag(taps.ptr[t], (int) taps.dtype[t], row_off4 + c);
                    float a = s_alpha[t];
                    acc.x = fmaf(a, xv.x, acc.x);
                    acc.y = fmaf(a, xv.y, acc.y);
                    acc.z = fmaf(a, xv.z, acc.z);
                    acc.w = fmaf(a, xv.w, acc.w);
                }
                reg[it] = acc;
                sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
            }
            sq = ds_warp_reduce_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0)
            {
                float v = (lane < WARPS) ? s_red[lane] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) s_red[0] = rsqrtf(v * inv_H + eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];

            it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 w4 = ds_load_f4_tag(norm_w, nw_tag, c);
                float4 o = reg[it];
                o.x = o.x * inv_rms * w4.x;
                o.y = o.y * inv_rms * w4.y;
                o.z = o.z * inv_rms * w4.z;
                o.w = o.w * inv_rms * w4.w;
                ds_store_h4(out, row_off4 + c, o);
            }
        }
        else
        {
            float sq = 0.0f;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int t = 0; t < num_taps; ++t)
                {
                    float4 xv = ds_load_f4_tag(taps.ptr[t], (int) taps.dtype[t], row_off4 + c);
                    float a = s_alpha[t];
                    acc.x = fmaf(a, xv.x, acc.x);
                    acc.y = fmaf(a, xv.y, acc.y);
                    acc.z = fmaf(a, xv.z, acc.z);
                    acc.w = fmaf(a, xv.w, acc.w);
                }
                sq = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, sq))));
            }
            sq = ds_warp_reduce_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0)
            {
                float v = (lane < WARPS) ? s_red[lane] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) s_red[0] = rsqrtf(v * inv_H + eps);
            }
            __syncthreads();
            const float inv_rms = s_red[0];

            for (int c = tid; c < H4; c += THREADS)
            {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int t = 0; t < num_taps; ++t)
                {
                    float4 xv = ds_load_f4_tag(taps.ptr[t], (int) taps.dtype[t], row_off4 + c);
                    float a = s_alpha[t];
                    acc.x = fmaf(a, xv.x, acc.x);
                    acc.y = fmaf(a, xv.y, acc.y);
                    acc.z = fmaf(a, xv.z, acc.z);
                    acc.w = fmaf(a, xv.w, acc.w);
                }
                float4 w4 = ds_load_f4_tag(norm_w, nw_tag, c);
                acc.x = acc.x * inv_rms * w4.x;
                acc.y = acc.y * inv_rms * w4.y;
                acc.z = acc.z * inv_rms * w4.z;
                acc.w = acc.w * inv_rms * w4.w;
                ds_store_h4(out, row_off4 + c, acc);
            }
        }
    }
    else
    {
        const size_t row_off = (size_t) row * H;
        float sq = 0.0f;
        for (int c = tid; c < H; c += THREADS)
        {
            float acc = 0.0f;
            for (int t = 0; t < num_taps; ++t)
                acc = fmaf(s_alpha[t], ds_load_scalar_f32(taps.ptr[t], (int) taps.dtype[t], row_off + c), acc);
            sq = fmaf(acc, acc, sq);
        }
        sq = ds_warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0)
        {
            float v = (lane < WARPS) ? s_red[lane] : 0.0f;
            v += __shfl_xor(v, 4, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 1, 32);
            if (lane == 0) s_red[0] = rsqrtf(v * inv_H + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];

        for (int c = tid; c < H; c += THREADS)
        {
            float acc = 0.0f;
            for (int t = 0; t < num_taps; ++t)
                acc = fmaf(s_alpha[t], ds_load_scalar_f32(taps.ptr[t], (int) taps.dtype[t], row_off + c), acc);
            float wv = ds_load_scalar_f32(norm_w, nw_tag, c);
            out[row_off + c] = __float2half_rn(acc * inv_rms * wv);
        }
    }
}

// ============================================================================
// 6. Fused Markov RNN Step (lookup + cat + INT8 rnn_proj + GRU update)
// ============================================================================

__device__ __forceinline__ float dot4_i8_f4(uint32_t packed, const float4& x)
{
    const float w0 = (float) static_cast<int8_t>(packed & 0xFFu);
    const float w1 = (float) static_cast<int8_t>((packed >> 8) & 0xFFu);
    const float w2 = (float) static_cast<int8_t>((packed >> 16) & 0xFFu);
    const float w3 = (float) static_cast<int8_t>((packed >> 24) & 0xFFu);
    return fmaf(w3, x.w, fmaf(w2, x.z, fmaf(w1, x.y, w0 * x.x)));
}

__global__ __launch_bounds__(128)
void inkling2_dspark_markov_rnn_step_i8_kernel(
    const half* __restrict__ prev_emb_or_w1,  // (V, R) if has_tok else (B, R)
    const void* __restrict__ prev_tok,        // optional (B,) int64/int32
    const half* __restrict__ rnn_state_in,    // (B, R)
    const half* __restrict__ step_hidden,     // (B, H)
    const half* __restrict__ f_rnn,           // (B, H)
    const uint32_t* __restrict__ w_i8_u4,     // (3*R, K/4) int8 packed as uint32
    const void* __restrict__ w_scale,         // (3*R,)
    const void* __restrict__ bias,            // (3*R,)
    half* __restrict__ rnn_state_out,         // (B, R)
    half* __restrict__ latent_out,            // (B, R)
    int has_tok,
    int tok_i64,
    int V,
    int R,
    int H,
    int scale_tag,
    int bias_tag
)
{
    constexpr int THREADS = 128;
    constexpr int WARPS = 4;
    const int d = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int R4 = R >> 2;
    const int H4 = H >> 2;
    const int K4 = 2 * R4 + 2 * H4;

    const half* s_row = rnn_state_in + (size_t) b * R;
    const half* p_row;
    if (has_tok)
    {
        int64_t tok = tok_i64
            ? static_cast<const int64_t*>(prev_tok)[b]
            : (int64_t) static_cast<const int32_t*>(prev_tok)[b];
        if (tok < 0) tok = 0;
        if (tok >= V) tok = V - 1;
        p_row = prev_emb_or_w1 + (size_t) tok * R;
    }
    else
    {
        p_row = prev_emb_or_w1 + (size_t) b * R;
    }
    const half* h_row = step_hidden + (size_t) b * H;
    const half* f_row = f_rnn + (size_t) b * H;

    const uint32_t* wg = w_i8_u4 + (size_t) d * K4;
    const uint32_t* wc = w_i8_u4 + (size_t) (R + d) * K4;
    const uint32_t* wo = w_i8_u4 + (size_t) (2 * R + d) * K4;

    float acc_g = 0.0f;
    float acc_c = 0.0f;
    float acc_o = 0.0f;

    for (int c = tid; c < K4; c += THREADS)
    {
        float4 xv;
        if (c < R4)
            xv = ds_load_f4_tag(s_row, DS_DT_F16, c);
        else if (c < 2 * R4)
            xv = ds_load_f4_tag(p_row, DS_DT_F16, c - R4);
        else if (c < 2 * R4 + H4)
            xv = ds_load_f4_tag(h_row, DS_DT_F16, c - 2 * R4);
        else
            xv = ds_load_f4_tag(f_row, DS_DT_F16, c - 2 * R4 - H4);

        acc_g += dot4_i8_f4(wg[c], xv);
        acc_c += dot4_i8_f4(wc[c], xv);
        acc_o += dot4_i8_f4(wo[c], xv);
    }

    acc_g = ds_warp_reduce_sum(acc_g);
    acc_c = ds_warp_reduce_sum(acc_c);
    acc_o = ds_warp_reduce_sum(acc_o);

    __shared__ float smem[WARPS][3];
    if (lane == 0)
    {
        smem[warp][0] = acc_g;
        smem[warp][1] = acc_c;
        smem[warp][2] = acc_o;
    }
    __syncthreads();

    if (tid == 0)
    {
        float tot_g = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0];
        float tot_c = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1];
        float tot_o = smem[0][2] + smem[1][2] + smem[2][2] + smem[3][2];

        const float g_raw = tot_g * ds_load_scalar_f32(w_scale, scale_tag, d)
                          + ds_load_scalar_f32(bias, bias_tag, d);
        const float c_raw = tot_c * ds_load_scalar_f32(w_scale, scale_tag, R + d)
                          + ds_load_scalar_f32(bias, bias_tag, R + d);
        const float o_raw = tot_o * ds_load_scalar_f32(w_scale, scale_tag, 2 * R + d)
                          + ds_load_scalar_f32(bias, bias_tag, 2 * R + d);

        const float gate = 1.0f / (1.0f + expf(-g_raw));
        const float old_s = __half2float(s_row[d]);
        const float new_s = gate * old_s + (1.0f - gate) * tanhf(c_raw);
        rnn_state_out[(size_t) b * R + d] = __float2half_rn(new_s);
        latent_out[(size_t) b * R + d] = __float2half_rn(tanhf(o_raw));
    }
}

// ============================================================================
// 7. Per-Row INT8 Markov Bias + Deterministic 2-Stage Argmax
// ============================================================================

__device__ __forceinline__ float dot4_i8_ptr(uint32_t packed, const float* l)
{
    const float w0 = (float) static_cast<int8_t>(packed & 0xFFu);
    const float w1 = (float) static_cast<int8_t>((packed >> 8) & 0xFFu);
    const float w2 = (float) static_cast<int8_t>((packed >> 16) & 0xFFu);
    const float w3 = (float) static_cast<int8_t>((packed >> 24) & 0xFFu);
    return fmaf(w3, l[3], fmaf(w2, l[2], fmaf(w1, l[1], w0 * l[0])));
}

// Fast path: R == 256, B == 1, folded_w_i8 16-byte aligned.
// 16-lane subwarp reads 16 x uint4 = 256 bytes = 1 full vocab row.
// Adjacent subwarps (lanes 0..15 & 16..31) read consecutive rows v & v+1 ->
// single 512-byte coalesced 128-bit load per wave32!
__global__ __launch_bounds__(256)
void inkling2_markov_bias_argmax_i8_s1_r256_b1_kernel(
    const void* __restrict__ base_logits,      // (1, V)
    const void* __restrict__ latent,           // (1, 256)
    const uint4* __restrict__ folded_w_u4,     // (V, 16) uint4 == (V, 256) int8
    const void* __restrict__ folded_scale,     // (V,)
    const void* __restrict__ folded_b,         // (V,)
    float* __restrict__ part_val,              // (1, num_blocks)
    int32_t* __restrict__ part_idx,            // (1, num_blocks)
    int base_tag,
    int lat_tag,
    int scale_tag,
    int bias_tag,
    int V
)
{
    constexpr int SUBWARPS = 16;
    constexpr int ROWS_PER_SUBWARP = 32;  // 512 vocab rows per block
    const int tid = threadIdx.x;
    const int subwarp = tid >> 4;         // 0..15
    const int slane = tid & 15;           // 0..15

    float lat[16];
    const int k_base = slane << 4;
    #pragma unroll
    for (int u = 0; u < 16; ++u)
        lat[u] = ds_load_scalar_f32(latent, lat_tag, k_base + u);

    float best_val = -INFINITY;
    int best_idx = -1;

    const int v_block = blockIdx.x * (SUBWARPS * ROWS_PER_SUBWARP);
    for (int step = 0; step < ROWS_PER_SUBWARP; ++step)
    {
        const int v = v_block + step * SUBWARPS + subwarp;
        if (v < V)
        {
            const uint4 raw = folded_w_u4[(size_t) v * 16 + slane];
            float acc = dot4_i8_ptr(raw.x, &lat[0])
                      + dot4_i8_ptr(raw.y, &lat[4])
                      + dot4_i8_ptr(raw.z, &lat[8])
                      + dot4_i8_ptr(raw.w, &lat[12]);

            // 16-lane subwarp sum reduction (stays within [0..15] and [16..31])
            acc += __shfl_xor(acc, 8, 32);
            acc += __shfl_xor(acc, 4, 32);
            acc += __shfl_xor(acc, 2, 32);
            acc += __shfl_xor(acc, 1, 32);

            if (slane == 0)
            {
                const float sc = ds_load_scalar_f32(folded_scale, scale_tag, v);
                const float bv = ds_load_scalar_f32(folded_b, bias_tag, v);
                const float bl = ds_load_scalar_f32(base_logits, base_tag, v);
                const float score = bl + bv + acc * sc;
                if (ds_is_better_cand(score, v, best_val, best_idx))
                {
                    best_val = score;
                    best_idx = v;
                }
            }
        }
    }

    __shared__ float smem_val[SUBWARPS];
    __shared__ int smem_idx[SUBWARPS];
    if (slane == 0)
    {
        smem_val[subwarp] = best_val;
        smem_idx[subwarp] = best_idx;
    }
    __syncthreads();

    if (tid < 32)
    {
        float v = (tid < SUBWARPS) ? smem_val[tid] : -INFINITY;
        int idx = (tid < SUBWARPS) ? smem_idx[tid] : -1;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1)
        {
            float ov = __shfl_xor(v, off, 32);
            int oi = __shfl_xor(idx, off, 32);
            if (ds_is_better_cand(ov, oi, v, idx)) { v = ov; idx = oi; }
        }
        if (tid == 0)
        {
            part_val[blockIdx.x] = v;
            part_idx[blockIdx.x] = idx;
        }
    }
}

// Generic Stage 1 for arbitrary B or R != 256
__global__ __launch_bounds__(256)
void inkling2_markov_bias_argmax_i8_s1_generic_kernel(
    const void* __restrict__ base_logits,
    const void* __restrict__ latent,
    const int8_t* __restrict__ folded_w_i8,
    const void* __restrict__ folded_scale,
    const void* __restrict__ folded_b,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int base_tag,
    int lat_tag,
    int scale_tag,
    int bias_tag,
    int V,
    int R,
    int num_blocks
)
{
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = 16;  // 128 vocab rows per block
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;

    __shared__ float s_lat[1024];
    const bool use_smem = (R <= 1024);
    if (use_smem)
    {
        for (int k = tid; k < R; k += 256)
            s_lat[k] = ds_load_scalar_f32(latent, lat_tag, (size_t) b * R + k);
        __syncthreads();
    }

    float best_val = -INFINITY;
    int best_idx = -1;
    const int v_block = blockIdx.x * (WARPS * ROWS_PER_WARP);

    for (int step = 0; step < ROWS_PER_WARP; ++step)
    {
        const int v = v_block + step * WARPS + warp;
        if (v >= V) break;

        float acc = 0.0f;
        const size_t w_off = (size_t) v * R;
        for (int k = lane; k < R; k += 32)
        {
            float lv = use_smem ? s_lat[k] : ds_load_scalar_f32(latent, lat_tag, (size_t) b * R + k);
            acc = fmaf(lv, (float) folded_w_i8[w_off + k], acc);
        }
        acc = ds_warp_reduce_sum(acc);
        if (lane == 0)
        {
            const float sc = ds_load_scalar_f32(folded_scale, scale_tag, v);
            const float bv = ds_load_scalar_f32(folded_b, bias_tag, v);
            const float bl = ds_load_scalar_f32(base_logits, base_tag, (size_t) b * V + v);
            const float score = bl + bv + acc * sc;
            if (ds_is_better_cand(score, v, best_val, best_idx))
            {
                best_val = score;
                best_idx = v;
            }
        }
    }

    __shared__ float smem_val[WARPS];
    __shared__ int smem_idx[WARPS];
    if (lane == 0)
    {
        smem_val[warp] = best_val;
        smem_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0)
    {
        float v = (lane < WARPS) ? smem_val[lane] : -INFINITY;
        int idx = (lane < WARPS) ? smem_idx[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
        {
            float ov = __shfl_xor(v, off, 32);
            int oi = __shfl_xor(idx, off, 32);
            if (ds_is_better_cand(ov, oi, v, idx)) { v = ov; idx = oi; }
        }
        if (lane == 0)
        {
            part_val[(size_t) b * num_blocks + blockIdx.x] = v;
            part_idx[(size_t) b * num_blocks + blockIdx.x] = idx;
        }
    }
}

__global__ __launch_bounds__(256)
void inkling2_markov_bias_argmax_i8_s2_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int64_t* __restrict__ out_idx,
    int num_blocks
)
{
    constexpr int WARPS = 8;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float bv = -INFINITY;
    int bi = -1;
    const size_t base = (size_t) b * num_blocks;
    for (int i = tid; i < num_blocks; i += 256)
    {
        float v = part_val[base + i];
        int idx = part_idx[base + i];
        if (ds_is_better_cand(v, idx, bv, bi)) { bv = v; bi = idx; }
    }

    ds_warp_reduce_argmax(bv, bi);

    __shared__ float smem_val[WARPS];
    __shared__ int smem_idx[WARPS];
    if (lane == 0)
    {
        smem_val[warp] = bv;
        smem_idx[warp] = bi;
    }
    __syncthreads();

    if (warp == 0)
    {
        float v = (lane < WARPS) ? smem_val[lane] : -INFINITY;
        int idx = (lane < WARPS) ? smem_idx[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
        {
            float ov = __shfl_xor(v, off, 32);
            int oi = __shfl_xor(idx, off, 32);
            if (ds_is_better_cand(ov, oi, v, idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_idx[b] = (int64_t) idx;
    }
}

// ============================================================================
// 8. Track A.3: Fused Q4A QKV-Split / KV-Split Kernels (zero slice/copy)
// ============================================================================

template <int BM, int GROUP_SIZE, bool IS_QKV>
__global__ __launch_bounds__(256)
void inkling2_dspark_q4_split_linear_kernel(
    const uint4* __restrict__ x_u4,          // (M, K / 8)
    const uint32_t* __restrict__ qweight,    // (N, K / 8)
    const half2* __restrict__ scale_zero,    // (N, K / GROUP_SIZE)
    half* __restrict__ out0,                 // Q (M, q_dim) if IS_QKV else K (M, kv_dim)
    half* __restrict__ out1,                 // K (M, kv_dim) if IS_QKV else V (M, kv_dim)
    half* __restrict__ out2,                 // V (M, kv_dim) if IS_QKV else nullptr
    int M,
    int N,
    int K8,
    int num_groups,
    int q_dim,
    int kv_dim
)
{
    constexpr int WARPS = 8;
    constexpr int THREADS = 256;
    constexpr int G_SHIFT = (GROUP_SIZE == 32) ? 2 : 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n = blockIdx.x * WARPS + warp;
    const bool valid_n = (n < N);

    const int m0 = blockIdx.y * BM;
    const int bm = (m0 + BM <= M) ? BM : (M - m0);
    const bool full_bm = (bm == BM);

    const uint32_t* qw_row = valid_n ? (qweight + (size_t) n * K8) : nullptr;
    const half2* sz_row = valid_n ? (scale_zero + (size_t) n * num_groups) : nullptr;

    __shared__ uint4 s_x[BM][32];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int k_base = 0; k_base < K8; k_base += 32)
    {
        if (full_bm && (k_base + 32 <= K8))
        {
            if constexpr (BM == 8)
            {
                s_x[warp][lane] = x_u4[(size_t) (m0 + warp) * K8 + k_base + lane];
            }
            else if (tid < BM * 32)
            {
                s_x[tid >> 5][tid & 31] = x_u4[(size_t) (m0 + (tid >> 5)) * K8 + k_base + (tid & 31)];
            }
        }
        else
        {
            for (int idx = tid; idx < bm * 32; idx += THREADS)
            {
                const int m = idx >> 5;
                const int c = idx & 31;
                const int k8_ld = k_base + c;
                s_x[m][c] = (k8_ld < K8) ? x_u4[(size_t) (m0 + m) * K8 + k8_ld] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int k8 = k_base + lane;
        if (valid_n && k8 < K8)
        {
            const uint32_t p = qw_row[k8];
            const half2 sz = sz_row[k8 >> G_SHIFT];
            half2 w01, w23, w45, w67;
            unpack_q4_8(p, __half2half2(__low2half(sz)), __half2half2(__high2half(sz)), w01, w23, w45, w67);

            if (full_bm)
            {
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                {
                    const uint4 xr = s_x[m][lane];
                    acc[m] = __builtin_amdgcn_fdot2(w01, half2_uint32(xr.x).as_half2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w23, half2_uint32(xr.y).as_half2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w45, half2_uint32(xr.z).as_half2, acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w67, half2_uint32(xr.w).as_half2, acc[m], false);
                }
            }
            else
            {
                #pragma unroll
                for (int m = 0; m < BM; ++m)
                {
                    if (m < bm)
                    {
                        const uint4 xr = s_x[m][lane];
                        acc[m] = __builtin_amdgcn_fdot2(w01, half2_uint32(xr.x).as_half2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w23, half2_uint32(xr.y).as_half2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w45, half2_uint32(xr.z).as_half2, acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w67, half2_uint32(xr.w).as_half2, acc[m], false);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_n)
    {
        half* dst_base;
        int dst_stride;
        int dst_col;
        if constexpr (IS_QKV)
        {
            if (n < q_dim)
            {
                dst_base = out0;
                dst_stride = q_dim;
                dst_col = n;
            }
            else if (n < q_dim + kv_dim)
            {
                dst_base = out1;
                dst_stride = kv_dim;
                dst_col = n - q_dim;
            }
            else
            {
                dst_base = out2;
                dst_stride = kv_dim;
                dst_col = n - q_dim - kv_dim;
            }
        }
        else
        {
            if (n < kv_dim)
            {
                dst_base = out0;
                dst_stride = kv_dim;
                dst_col = n;
            }
            else
            {
                dst_base = out1;
                dst_stride = kv_dim;
                dst_col = n - kv_dim;
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m)
        {
            if (m < bm)
            {
                float sum = ds_warp_reduce_sum(acc[m]);
                if (lane == 0)
                    dst_base[(size_t) (m0 + m) * dst_stride + dst_col] = __float2half_rn(sum);
            }
        }
    }
}

// ============================================================================
// 9. Track A.3: Native HIP Ring KV Update & Single-Launch SWA Block Attention
// ============================================================================

__global__ __launch_bounds__(32)
void inkling2_dspark_ring_kv_update_hip_kernel(
    const uint2* __restrict__ k_new_u2,      // (B, T, Hkv, D/4)
    const uint2* __restrict__ v_new_u2,      // (B, T, Hkv, D/4)
    uint2* __restrict__ k_ring_u2,           // (B_ring, ring_size, Hkv, D/4)
    uint2* __restrict__ v_ring_u2,           // (B_ring, ring_size, Hkv, D/4)
    const int32_t* __restrict__ cache_seqlens,
    int seqlen,
    int drop,
    int n_kv_heads,
    int ring_size,
    int ring_mask,
    int D4
)
{
    const int bt = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;

    const int eff_len = seqlen - drop;
    const int b = bt / eff_len;
    const int t_eff = bt - b * eff_len;
    const int t_src = t_eff + drop;
    const int pos = (cache_seqlens[b] + t_src) & ring_mask;

    const size_t src_base = (((size_t) b * seqlen + t_src) * n_kv_heads + h) * D4;
    const size_t dst_base = (((size_t) b * ring_size + pos) * n_kv_heads + h) * D4;

    for (int c = lane; c < D4; c += 32)
    {
        k_ring_u2[dst_base + c] = k_new_u2[src_base + c];
        v_ring_u2[dst_base + c] = v_new_u2[src_base + c];
    }
}

constexpr float DS_LOG2E = 1.4426950408889634f;

// Single-launch non-causal FlashAttention over [ring_hist (<= sliding_window - 1) ++ block_len]
// for head_dim == 128. 8 warps split KV inside each block while sharing every K/V load across
// GQA_G * Q_BLK queries (6 queries per KV load for Inkling-2 GQA=3, Q_BLK=2), using RDNA3
// fdot2 + single-instruction exp2f and 4.16 KB reused LDS (0 scratch allocations).
template <int GQA_G, int Q_BLK>
__global__ __launch_bounds__(256)
void inkling2_dspark_swa_block_attn_d128_kernel(
    const half* __restrict__ q,              // (B, block_len, Hq, 128)
    const half* __restrict__ k_ring,         // (B_ring, ring_size, Hkv, 128)
    const half* __restrict__ v_ring,         // (B_ring, ring_size, Hkv, 128)
    const half* __restrict__ k_blk,          // (B, block_len, Hkv, 128)
    const half* __restrict__ v_blk,          // (B, block_len, Hkv, 128)
    const int32_t* __restrict__ cache_seqlens,
    half* __restrict__ out,                  // (B, block_len, Hq, 128)
    int block_len,
    int n_q_heads,
    int n_kv_heads,
    int ring_size,
    int ring_mask,
    int max_hist,
    float sm_scale_log2e
)
{
    constexpr int WARPS = 8;
    constexpr int D4 = 32;  // head_dim == 128 -> 4 FP16 elements (uint2) per wave32 lane
    constexpr int NQ = GQA_G * Q_BLK;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int b = blockIdx.z;
    const int q_pos_base = blockIdx.y * Q_BLK;
    const int group_size = n_q_heads / n_kv_heads;
    const int kv_head = (GQA_G > 1) ? (int) blockIdx.x : ((int) blockIdx.x / group_size);
    const int q_head_base = (GQA_G > 1) ? ((int) blockIdx.x * GQA_G) : (int) blockIdx.x;

    const uint2* q_u2_base = reinterpret_cast<const uint2*>(q);
    const uint2* kr_u2_base = reinterpret_cast<const uint2*>(k_ring);
    const uint2* kb_u2_base = reinterpret_cast<const uint2*>(k_blk);

    uint2 q_reg[NQ];
    float m[NQ];
    float l_sum[NQ];
    float4 acc[NQ];

    #pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
    {
        const int qp = q_pos_base + (qi / GQA_G);
        const int qh = q_head_base + (qi % GQA_G);
        if (qp < block_len)
        {
            const size_t q_off4 = (((size_t) b * block_len + qp) * n_q_heads + qh) * D4;
            q_reg[qi] = q_u2_base[q_off4 + lane];
        }
        else
        {
            q_reg[qi] = make_uint2(0u, 0u);
        }
        m[qi] = -INFINITY;
        l_sum[qi] = 0.0f;
        acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    int p0 = cache_seqlens[b];
    if (p0 < 0) p0 = 0;
    const int hist = (p0 < max_hist) ? p0 : max_hist;
    const int hist_base = p0 - hist;
    const int total_kv = hist + block_len;

    const size_t ring_b_base = (size_t) b * ring_size;
    const size_t blk_b_base = (size_t) b * block_len;
    const bool has_q1 = (Q_BLK > 1) && (q_pos_base + 1 < block_len);

    for (int kv_i = warp; kv_i < total_kv; kv_i += WARPS)
    {
        uint2 k_u2;
        float4 vv;
        if (kv_i < hist)
        {
            const int rpos = (hist_base + kv_i) & ring_mask;
            const size_t r_off4 = ((ring_b_base + rpos) * n_kv_heads + kv_head) * D4;
            k_u2 = kr_u2_base[r_off4 + lane];
            vv = ds_load_f4_tag(v_ring, DS_DT_F16, r_off4 + lane);
        }
        else
        {
            const int bi = kv_i - hist;
            const size_t b_off4 = ((blk_b_base + bi) * n_kv_heads + kv_head) * D4;
            k_u2 = kb_u2_base[b_off4 + lane];
            vv = ds_load_f4_tag(v_blk, DS_DT_F16, b_off4 + lane);
        }
        const half2 k01 = half2_uint32(k_u2.x).as_half2;
        const half2 k23 = half2_uint32(k_u2.y).as_half2;

        #pragma unroll
        for (int qi = 0; qi < NQ; ++qi)
        {
            const bool active = (qi < GQA_G) || has_q1;
            if (active)
            {
                float dot = __builtin_amdgcn_fdot2(half2_uint32(q_reg[qi].x).as_half2, k01, 0.0f, false);
                dot = __builtin_amdgcn_fdot2(half2_uint32(q_reg[qi].y).as_half2, k23, dot, false);
                const float score = ds_warp_reduce_sum(dot) * sm_scale_log2e;
                const float m_new = fmaxf(m[qi], score);
                const float alpha = (m[qi] == -INFINITY) ? 0.0f : exp2f(m[qi] - m_new);
                const float p = exp2f(score - m_new);
                l_sum[qi] = l_sum[qi] * alpha + p;
                acc[qi].x = fmaf(p, vv.x, acc[qi].x * alpha);
                acc[qi].y = fmaf(p, vv.y, acc[qi].y * alpha);
                acc[qi].z = fmaf(p, vv.z, acc[qi].z * alpha);
                acc[qi].w = fmaf(p, vv.w, acc[qi].w * alpha);
                m[qi] = m_new;
            }
        }
    }

    __shared__ float s_m[WARPS];
    __shared__ float s_l[WARPS];
    __shared__ float4 s_acc[WARPS][32];

    #pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
    {
        const int qp = q_pos_base + (qi / GQA_G);
        if (qp >= block_len) continue;
        const int qh = q_head_base + (qi % GQA_G);

        if (lane == 0)
        {
            s_m[warp] = m[qi];
            s_l[warp] = l_sum[qi];
        }
        s_acc[warp][lane] = acc[qi];
        __syncthreads();

        if (warp == 0)
        {
            float m_max = s_m[0];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) m_max = fmaxf(m_max, s_m[w]);

            float l_tot = 0.0f;
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < WARPS; ++w)
            {
                const float mw = s_m[w];
                const float ww = (mw == -INFINITY) ? 0.0f : exp2f(mw - m_max);
                l_tot += s_l[w] * ww;
                const float4 aw = s_acc[w][lane];
                o.x = fmaf(aw.x, ww, o.x);
                o.y = fmaf(aw.y, ww, o.y);
                o.z = fmaf(aw.z, ww, o.z);
                o.w = fmaf(aw.w, ww, o.w);
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            o.x *= inv_l;
            o.y *= inv_l;
            o.z *= inv_l;
            o.w *= inv_l;
            const size_t q_off4 = (((size_t) b * block_len + qp) * n_q_heads + qh) * D4;
            ds_store_h4(out, q_off4 + lane, o);
        }
        __syncthreads();
    }
}

// ============================================================================
// 10. Track A.3: Fused Multi-Step Markov Top-2 + Calibrated Confidence + Tree Rollout
// ============================================================================

struct DSparkStepOffsets {
    int idx[4];
};

struct Top2Conf {
    float v1;
    int   i1;
    float v2;
    int   i2;
    float se;  // sum_exp relative to ds_apply_softcap(v1, softcap)
};

__device__ __forceinline__ float ds_exp_diff_le0(float a, float b)
{
    // Safe single-instruction RDNA3 exp2f for exp(a - b) when a <= b (avoids NaN when both -INF).
    if (a == b) return 1.0f;
    const float d = (a - b) * DS_LOG2E;
    return (d < -126.0f) ? 0.0f : exp2f(d);
}

__device__ __forceinline__ float ds_apply_softcap(float v, float softcap, float inv_softcap)
{
    if (softcap <= 0.0f) return v;
    // Fast hardware tanh(z) = sign(z) * (1 - e^(-2|z|)) / (1 + e^(-2|z|)) using 1x exp2f + rcp.
    const float z = v * inv_softcap;
    const float az = fabsf(z);
    if (az >= 9.0f) return copysignf(softcap, z);
    const float e = exp2f((-2.0f * DS_LOG2E) * az);
    const float t = (1.0f - e) / (1.0f + e);
    return copysignf(softcap * t, z);
}

__device__ __forceinline__ void ds_insert_top2_conf(
    Top2Conf& cur,
    float& sv1,
    float v,
    int idx,
    float softcap,
    float inv_softcap
)
{
    const float sv = ds_apply_softcap(v, softcap, inv_softcap);
    if (ds_is_better_cand(v, idx, cur.v1, cur.i1))
    {
        cur.se = (cur.i1 >= 0) ? (cur.se * ds_exp_diff_le0(sv1, sv) + 1.0f) : 1.0f;
        cur.v2 = cur.v1;
        cur.i2 = cur.i1;
        cur.v1 = v;
        cur.i1 = idx;
        sv1 = sv;
    }
    else
    {
        cur.se += ds_exp_diff_le0(sv, sv1);
        if (ds_is_better_cand(v, idx, cur.v2, cur.i2))
        {
            cur.v2 = v;
            cur.i2 = idx;
        }
    }
}

__device__ __forceinline__ Top2Conf ds_merge_top2_disjoint(
    const Top2Conf& a,
    const Top2Conf& b,
    float softcap,
    float inv_softcap
)
{
    if (b.i1 < 0) return a;
    if (a.i1 < 0) return b;
    const float sva = ds_apply_softcap(a.v1, softcap, inv_softcap);
    const float svb = ds_apply_softcap(b.v1, softcap, inv_softcap);
    Top2Conf out;
    if (ds_is_better_cand(b.v1, b.i1, a.v1, a.i1))
    {
        out.v1 = b.v1;
        out.i1 = b.i1;
        out.se = b.se + a.se * ds_exp_diff_le0(sva, svb);
        if (ds_is_better_cand(a.v1, a.i1, b.v2, b.i2))
        {
            out.v2 = a.v1;
            out.i2 = a.i1;
        }
        else
        {
            out.v2 = b.v2;
            out.i2 = b.i2;
        }
    }
    else
    {
        out.v1 = a.v1;
        out.i1 = a.i1;
        out.se = a.se + b.se * ds_exp_diff_le0(svb, sva);
        if (ds_is_better_cand(b.v1, b.i1, a.v2, a.i2))
        {
            out.v2 = b.v1;
            out.i2 = b.i1;
        }
        else
        {
            out.v2 = a.v2;
            out.i2 = a.i2;
        }
    }
    return out;
}

__device__ __forceinline__ Top2Conf ds_shfl_xor_top2(const Top2Conf& cur, int off)
{
    Top2Conf o;
    o.v1 = __shfl_xor(cur.v1, off, 32);
    o.i1 = __shfl_xor(cur.i1, off, 32);
    o.v2 = __shfl_xor(cur.v2, off, 32);
    o.i2 = __shfl_xor(cur.i2, off, 32);
    o.se = __shfl_xor(cur.se, off, 32);
    return o;
}

// Generalized RNN step kernel for fused multi-step sampling & batched branch rollout:
// - reads prev_tok at prev_tok_ptr[b * prev_tok_stride + prev_tok_col]
// - if init_zero_rnn != 0, treats rnn_state_in as all-zero (eliminates at::zeros launch)
// - if copy_anchor_out != nullptr, writes copy_anchor_out[b * copy_anchor_stride] = raw_tok
// - reads step_hidden at step_hidden_base[(h_batch_stride ? b * h_batch_stride : 0) + h_steps.idx[b]] * H
// - optionally saves new_rnn_state into save_state_out[b * save_state_stride + save_state_col, d]
__global__ __launch_bounds__(128)
void inkling2_dspark_markov_rnn_step_strided_i8_kernel(
    const half* __restrict__ markov_w1,       // (V_emb, R)
    const int64_t* __restrict__ prev_tok_ptr, // strided int64 token buffer
    int prev_tok_stride,
    int prev_tok_col,
    const half* __restrict__ rnn_state_in,    // (B, R) or ignored when init_zero_rnn != 0
    int init_zero_rnn,
    int64_t* __restrict__ copy_anchor_out,    // optional out_ids to receive col 0 = raw_tok
    int copy_anchor_stride,
    const half* __restrict__ sample_hidden,   // (B_h, gamma, H)
    int h_batch_stride,                       // gamma if per-batch else 0 (broadcast)
    DSparkStepOffsets h_steps,                // per-batch step index into sample_hidden
    const half* __restrict__ f_rnn,           // (B_f, H)
    int f_batch_stride,                       // H if per-batch else 0 (broadcast)
    const uint32_t* __restrict__ w_i8_u4,     // (3*R, K/4)
    const void* __restrict__ w_scale,         // (3*R,)
    const void* __restrict__ bias,            // (3*R,)
    half* __restrict__ rnn_state_out,         // (B, R)
    half* __restrict__ save_state_out,        // optional (B, gamma, R)
    int save_state_stride,
    int save_state_col,
    half* __restrict__ latent_out,            // (B, R)
    int V_emb,
    int R,
    int H,
    int scale_tag,
    int bias_tag
)
{
    constexpr int THREADS = 128;
    constexpr int WARPS = 4;
    const int d = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int R4 = R >> 2;
    const int H4 = H >> 2;
    const int K4 = 2 * R4 + 2 * H4;

    const half* s_row = (init_zero_rnn == 0) ? (rnn_state_in + (size_t) b * R) : nullptr;
    const int64_t raw_tok = prev_tok_ptr[(size_t) b * prev_tok_stride + prev_tok_col];
    if (copy_anchor_out != nullptr && d == 0 && tid == 0)
        copy_anchor_out[(size_t) b * copy_anchor_stride] = raw_tok;

    int64_t tok = raw_tok;
    if (tok < 0) tok = 0;
    if (tok >= V_emb) tok = V_emb - 1;
    const half* p_row = markov_w1 + (size_t) tok * R;
    const int h_slot = (h_batch_stride > 0) ? (b * h_batch_stride + h_steps.idx[b < 4 ? b : 0]) : h_steps.idx[b < 4 ? b : 0];
    const half* h_row = sample_hidden + (size_t) h_slot * H;
    const half* f_row = f_rnn + (size_t) b * f_batch_stride;

    const uint32_t* wg = w_i8_u4 + (size_t) d * K4;
    const uint32_t* wc = w_i8_u4 + (size_t) (R + d) * K4;
    const uint32_t* wo = w_i8_u4 + (size_t) (2 * R + d) * K4;

    float acc_g = 0.0f;
    float acc_c = 0.0f;
    float acc_o = 0.0f;

    const int c_start = (init_zero_rnn != 0) ? R4 : 0;
    for (int c = c_start + tid; c < K4; c += THREADS)
    {
        float4 xv;
        if (c < R4)
            xv = ds_load_f4_tag(s_row, DS_DT_F16, c);
        else if (c < 2 * R4)
            xv = ds_load_f4_tag(p_row, DS_DT_F16, c - R4);
        else if (c < 2 * R4 + H4)
            xv = ds_load_f4_tag(h_row, DS_DT_F16, c - 2 * R4);
        else
            xv = ds_load_f4_tag(f_row, DS_DT_F16, c - 2 * R4 - H4);

        acc_g += dot4_i8_f4(wg[c], xv);
        acc_c += dot4_i8_f4(wc[c], xv);
        acc_o += dot4_i8_f4(wo[c], xv);
    }

    acc_g = ds_warp_reduce_sum(acc_g);
    acc_c = ds_warp_reduce_sum(acc_c);
    acc_o = ds_warp_reduce_sum(acc_o);

    __shared__ float smem[WARPS][3];
    if (lane == 0)
    {
        smem[warp][0] = acc_g;
        smem[warp][1] = acc_c;
        smem[warp][2] = acc_o;
    }
    __syncthreads();

    if (tid == 0)
    {
        const float tot_g = smem[0][0] + smem[1][0] + smem[2][0] + smem[3][0];
        const float tot_c = smem[0][1] + smem[1][1] + smem[2][1] + smem[3][1];
        const float tot_o = smem[0][2] + smem[1][2] + smem[2][2] + smem[3][2];

        const float g_raw = tot_g * ds_load_scalar_f32(w_scale, scale_tag, d)
                          + ds_load_scalar_f32(bias, bias_tag, d);
        const float c_raw = tot_c * ds_load_scalar_f32(w_scale, scale_tag, R + d)
                          + ds_load_scalar_f32(bias, bias_tag, R + d);
        const float o_raw = tot_o * ds_load_scalar_f32(w_scale, scale_tag, 2 * R + d)
                          + ds_load_scalar_f32(bias, bias_tag, 2 * R + d);

        const float gate = 1.0f / (1.0f + expf(-g_raw));
        const float old_s = (init_zero_rnn == 0) ? __half2float(s_row[d]) : 0.0f;
        const half new_sh = __float2half_rn(gate * old_s + (1.0f - gate) * tanhf(c_raw));
        rnn_state_out[(size_t) b * R + d] = new_sh;
        if (save_state_out != nullptr)
            save_state_out[((size_t) b * save_state_stride + save_state_col) * R + d] = new_sh;
        latent_out[(size_t) b * R + d] = __float2half_rn(tanhf(o_raw));
    }
}

// Fast R==256 Stage-1 Top-2 + calibrated softmax sum_exp kernel specialized on EXACT compile-time
// BM in {1, 2, 3, 4}: keeps lat[BM][16], best[BM], sv1[BM] 100% in VGPRs (0 local-memory spills,
// 0 LDS reads inside the 200K loop), sharing ONE folded_w_i8 + scale + bias read across all BM rows.
template <int BM>
__global__ __launch_bounds__(256)
void inkling2_markov_bias_top2_conf_i8_s1_r256_kernel(
    const void* __restrict__ base_logits,      // (B_base, gamma, V)
    int base_batch_stride,                     // gamma if per-batch else 0 (tree branches share B=1)
    DSparkStepOffsets base_steps,              // per-branch step index into base_logits
    const void* __restrict__ latent,           // (BM, 256)
    const uint4* __restrict__ folded_w_u4,     // (V, 16) uint4 == (V, 256) int8
    const void* __restrict__ folded_scale,     // (V,)
    const void* __restrict__ folded_b,         // (V,)
    float* __restrict__ part_v1,               // (BM, num_blocks)
    int32_t* __restrict__ part_i1,             // (BM, num_blocks)
    float* __restrict__ part_v2,               // (BM, num_blocks)
    int32_t* __restrict__ part_i2,             // (BM, num_blocks)
    float* __restrict__ part_se,               // (BM, num_blocks)
    int base_tag,
    int lat_tag,
    int scale_tag,
    int bias_tag,
    int V,
    int num_blocks,
    float softcap,
    float inv_softcap
)
{
    constexpr int SUBWARPS = 16;
    constexpr int ROWS_PER_SUBWARP = 32;  // 512 vocab rows per block
    const int tid = threadIdx.x;
    const int subwarp = tid >> 4;         // 0..15
    const int slane = tid & 15;           // 0..15
    const int k_base = slane << 4;

    float lat[BM][16];
    #pragma unroll
    for (int j = 0; j < BM; ++j)
    {
        const size_t l_off = (size_t) j * 256 + k_base;
        #pragma unroll
        for (int u = 0; u < 16; ++u)
            lat[j][u] = ds_load_scalar_f32(latent, lat_tag, l_off + u);
    }

    Top2Conf best[BM];
    float sv1_cache[BM];
    #pragma unroll
    for (int j = 0; j < BM; ++j)
    {
        best[j] = {-INFINITY, -1, -INFINITY, -1, 0.0f};
        sv1_cache[j] = -INFINITY;
    }

    int b_slots[BM];
    #pragma unroll
    for (int j = 0; j < BM; ++j)
    {
        b_slots[j] = (base_batch_stride > 0)
            ? (j * base_batch_stride + base_steps.idx[j])
            : base_steps.idx[j];
    }

    const int v_block = blockIdx.x * (SUBWARPS * ROWS_PER_SUBWARP);
    for (int step = 0; step < ROWS_PER_SUBWARP; ++step)
    {
        const int v = v_block + step * SUBWARPS + subwarp;
        if (v < V)
        {
            const uint4 raw = folded_w_u4[(size_t) v * 16 + slane];
            float acc[BM];
            #pragma unroll
            for (int j = 0; j < BM; ++j)
            {
                float a = dot4_i8_ptr(raw.x, &lat[j][0])
                        + dot4_i8_ptr(raw.y, &lat[j][4])
                        + dot4_i8_ptr(raw.z, &lat[j][8])
                        + dot4_i8_ptr(raw.w, &lat[j][12]);
                a += __shfl_xor(a, 8, 32);
                a += __shfl_xor(a, 4, 32);
                a += __shfl_xor(a, 2, 32);
                a += __shfl_xor(a, 1, 32);
                acc[j] = a;
            }

            if (slane == 0)
            {
                const float sc = ds_load_scalar_f32(folded_scale, scale_tag, v);
                const float bv = ds_load_scalar_f32(folded_b, bias_tag, v);
                #pragma unroll
                for (int j = 0; j < BM; ++j)
                {
                    const size_t bl_off = (size_t) b_slots[j] * V + v;
                    const float score = ds_load_scalar_f32(base_logits, base_tag, bl_off) + bv + acc[j] * sc;
                    ds_insert_top2_conf(best[j], sv1_cache[j], score, v, softcap, inv_softcap);
                }
            }
        }
    }

    __shared__ Top2Conf smem[BM][SUBWARPS];
    if (slane == 0)
    {
        #pragma unroll
        for (int j = 0; j < BM; ++j)
            smem[j][subwarp] = best[j];
    }
    __syncthreads();

    if (tid < 32)
    {
        #pragma unroll
        for (int j = 0; j < BM; ++j)
        {
            Top2Conf cur = (tid < SUBWARPS) ? smem[j][tid] : Top2Conf{-INFINITY, -1, -INFINITY, -1, 0.0f};
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
            {
                Top2Conf o = ds_shfl_xor_top2(cur, off);
                cur = ds_merge_top2_disjoint(cur, o, softcap, inv_softcap);
            }
            if (tid == 0)
            {
                const size_t slot = (size_t) j * num_blocks + blockIdx.x;
                part_v1[slot] = cur.v1;
                part_i1[slot] = cur.i1;
                part_v2[slot] = cur.v2;
                part_i2[slot] = cur.i2;
                part_se[slot] = cur.se;
            }
        }
    }
}

// Generic Stage-1 Top-2 + confidence kernel for arbitrary R or B > 4
__global__ __launch_bounds__(256)
void inkling2_markov_bias_top2_conf_i8_s1_generic_kernel(
    const void* __restrict__ base_logits,
    int base_batch_stride,
    DSparkStepOffsets base_steps,
    const void* __restrict__ latent,
    const int8_t* __restrict__ folded_w_i8,
    const void* __restrict__ folded_scale,
    const void* __restrict__ folded_b,
    float* __restrict__ part_v1,
    int32_t* __restrict__ part_i1,
    float* __restrict__ part_v2,
    int32_t* __restrict__ part_i2,
    float* __restrict__ part_se,
    int base_tag,
    int lat_tag,
    int scale_tag,
    int bias_tag,
    int V,
    int R,
    int num_blocks,
    float softcap,
    float inv_softcap
)
{
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b = blockIdx.y;

    __shared__ float s_lat[1024];
    const bool use_smem = (R <= 1024);
    if (use_smem)
    {
        for (int k = tid; k < R; k += 256)
            s_lat[k] = ds_load_scalar_f32(latent, lat_tag, (size_t) b * R + k);
        __syncthreads();
    }

    Top2Conf best = {-INFINITY, -1, -INFINITY, -1, 0.0f};
    float sv1_cache = -INFINITY;
    const int v_block = blockIdx.x * (WARPS * ROWS_PER_WARP);
    const int b_slot = (base_batch_stride > 0)
        ? (b * base_batch_stride + base_steps.idx[b < 4 ? b : 0])
        : base_steps.idx[b < 4 ? b : 0];

    for (int step = 0; step < ROWS_PER_WARP; ++step)
    {
        const int v = v_block + step * WARPS + warp;
        if (v >= V) break;

        float acc = 0.0f;
        const size_t w_off = (size_t) v * R;
        for (int k = lane; k < R; k += 32)
        {
            float lv = use_smem ? s_lat[k] : ds_load_scalar_f32(latent, lat_tag, (size_t) b * R + k);
            acc = fmaf(lv, (float) folded_w_i8[w_off + k], acc);
        }
        acc = ds_warp_reduce_sum(acc);
        if (lane == 0)
        {
            const float sc = ds_load_scalar_f32(folded_scale, scale_tag, v);
            const float bv = ds_load_scalar_f32(folded_b, bias_tag, v);
            const float bl = ds_load_scalar_f32(base_logits, base_tag, (size_t) b_slot * V + v);
            ds_insert_top2_conf(best, sv1_cache, bl + bv + acc * sc, v, softcap, inv_softcap);
        }
    }

    __shared__ Top2Conf smem[WARPS];
    if (lane == 0) smem[warp] = best;
    __syncthreads();

    if (warp == 0)
    {
        Top2Conf cur = (lane < WARPS) ? smem[lane] : Top2Conf{-INFINITY, -1, -INFINITY, -1, 0.0f};
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
        {
            Top2Conf o = ds_shfl_xor_top2(cur, off);
            cur = ds_merge_top2_disjoint(cur, o, softcap, inv_softcap);
        }
        if (lane == 0)
        {
            const size_t slot = (size_t) b * num_blocks + blockIdx.x;
            part_v1[slot] = cur.v1;
            part_i1[slot] = cur.i1;
            part_v2[slot] = cur.v2;
            part_i2[slot] = cur.i2;
            part_se[slot] = cur.se;
        }
    }
}

// Stage-2 Top-2 + calibrated softmax confidence reduction writing directly to strided output slots
__global__ __launch_bounds__(256)
void inkling2_markov_bias_top2_conf_i8_s2_kernel(
    const float* __restrict__ part_v1,
    const int32_t* __restrict__ part_i1,
    const float* __restrict__ part_v2,
    const int32_t* __restrict__ part_i2,
    const float* __restrict__ part_se,
    int64_t* __restrict__ out_tok,
    int out_tok_stride,
    int out_tok_col,
    int zero_tail_end,
    int64_t* __restrict__ out_top2,
    float* __restrict__ out_p1,
    float* __restrict__ out_p2,
    float* __restrict__ out_margin,
    int out_stat_stride,
    int out_stat_col,
    int num_blocks,
    float softcap,
    float inv_softcap
)
{
    constexpr int WARPS = 8;
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    Top2Conf cur = {-INFINITY, -1, -INFINITY, -1, 0.0f};
    const size_t base = (size_t) b * num_blocks;
    for (int i = tid; i < num_blocks; i += 256)
    {
        Top2Conf blk = {
            part_v1[base + i], part_i1[base + i],
            part_v2[base + i], part_i2[base + i],
            part_se[base + i]
        };
        cur = ds_merge_top2_disjoint(cur, blk, softcap, inv_softcap);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        Top2Conf o = ds_shfl_xor_top2(cur, off);
        cur = ds_merge_top2_disjoint(cur, o, softcap, inv_softcap);
    }

    __shared__ Top2Conf smem[WARPS];
    if (lane == 0) smem[warp] = cur;
    __syncthreads();

    if (warp == 0)
    {
        Top2Conf res = (lane < WARPS) ? smem[lane] : Top2Conf{-INFINITY, -1, -INFINITY, -1, 0.0f};
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
        {
            Top2Conf o = ds_shfl_xor_top2(res, off);
            res = ds_merge_top2_disjoint(res, o, softcap, inv_softcap);
        }
        if (lane == 0)
        {
            const size_t tok_base = (size_t) b * out_tok_stride;
            out_tok[tok_base + out_tok_col] = (int64_t) res.i1;
            for (int zc = out_tok_col + 1; zc < zero_tail_end; ++zc)
                out_tok[tok_base + zc] = 0;

            const size_t s_slot = (size_t) b * out_stat_stride + out_stat_col;
            if (out_top2 != nullptr) out_top2[s_slot] = (int64_t) res.i2;
            const float p1 = (res.se > 0.0f) ? (1.0f / res.se) : 0.0f;
            if (out_p1 != nullptr) out_p1[s_slot] = p1;
            if (out_p2 != nullptr)
            {
                float p2 = 0.0f;
                if (res.i2 >= 0 && res.se > 0.0f)
                {
                    const float sv1 = ds_apply_softcap(res.v1, softcap, inv_softcap);
                    const float sv2 = ds_apply_softcap(res.v2, softcap, inv_softcap);
                    p2 = ds_exp_diff_le0(sv2, sv1) / res.se;
                }
                out_p2[s_slot] = p2;
            }
            if (out_margin != nullptr)
                out_margin[s_slot] = (res.i2 >= 0) ? (res.v1 - res.v2) : 0.0f;
        }
    }
}

}  // namespace

// ============================================================================
// Host Entry Points
// ============================================================================

std::tuple<at::Tensor, at::Tensor> inkling2_dspark_q4_quantize(
    const at::Tensor& weight,
    int group_size,
    bool clip
)
{
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 2,
                "inkling2_dspark_q4_quantize: weight must be 2D CUDA/HIP tensor");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "inkling2_dspark_q4_quantize: group_size must be 32 or 64");
    const int64_t N64 = weight.size(0);
    const int64_t K64 = weight.size(1);
    TORCH_CHECK(K64 > 0 && (K64 % group_size) == 0 && (K64 % 8) == 0,
                "inkling2_dspark_q4_quantize: K must be divisible by group_size");

    const at::cuda::OptionalCUDAGuard device_guard(weight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor w_use = weight.is_contiguous() ? weight : weight.contiguous();
    const int w_tag = ds_dtype_tag(w_use.scalar_type(), "inkling2_dspark_q4_quantize weight");

    const int num_groups = (int) (K64 / group_size);
    at::Tensor out_q = at::empty({N64, K64 / 8}, weight.options().dtype(at::kInt));
    at::Tensor out_sz = at::empty({N64, (int64_t) num_groups, 2}, weight.options().dtype(at::kHalf));
    if (N64 == 0) return {out_q, out_sz};

    const int64_t total_groups = N64 * num_groups;
    const int blocks = (int) CEIL_DIVIDE(total_groups, (int64_t) 4);
    const int N = (int) N64;
    const int K = (int) K64;

    if (group_size == 32)
    {
        inkling2_dspark_q4_quantize_kernel<32><<<blocks, 128, 0, stream>>>(
            w_use.data_ptr(),
            reinterpret_cast<uint32_t*>(out_q.data_ptr<int32_t>()),
            reinterpret_cast<half2*>(out_sz.data_ptr()),
            w_tag, N, K, num_groups, clip ? 1 : 0
        );
    }
    else
    {
        inkling2_dspark_q4_quantize_kernel<64><<<blocks, 128, 0, stream>>>(
            w_use.data_ptr(),
            reinterpret_cast<uint32_t*>(out_q.data_ptr<int32_t>()),
            reinterpret_cast<half2*>(out_sz.data_ptr()),
            w_tag, N, K, num_groups, clip ? 1 : 0
        );
    }
    cuda_check(cudaPeekAtLastError());
    return {out_q, out_sz};
}

at::Tensor inkling2_dspark_q4_dequant(
    const at::Tensor& qweight,
    const at::Tensor& scale_zero,
    int group_size
)
{
    TORCH_CHECK(qweight.is_cuda() && scale_zero.is_cuda(),
                "inkling2_dspark_q4_dequant: inputs must be CUDA/HIP tensors");
    TORCH_CHECK(qweight.dim() == 2 && qweight.scalar_type() == at::kInt,
                "inkling2_dspark_q4_dequant: qweight must be (N, K/8) int32");
    TORCH_CHECK(scale_zero.dim() == 3 && scale_zero.scalar_type() == at::kHalf && scale_zero.size(2) == 2,
                "inkling2_dspark_q4_dequant: scale_zero must be (N, K/G, 2) fp16");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "inkling2_dspark_q4_dequant: group_size must be 32 or 64");

    const int64_t N64 = qweight.size(0);
    const int64_t K8_64 = qweight.size(1);
    const int64_t K64 = K8_64 * 8;
    const int64_t num_groups64 = K64 / group_size;
    TORCH_CHECK(scale_zero.size(0) == N64 && scale_zero.size(1) == num_groups64,
                "inkling2_dspark_q4_dequant: scale_zero shape mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(qweight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor qw_use = qweight.is_contiguous() ? qweight : qweight.contiguous();
    at::Tensor sz_use = scale_zero.is_contiguous() ? scale_zero : scale_zero.contiguous();
    at::Tensor out = at::empty({N64, K64}, qweight.options().dtype(at::kHalf));
    if (N64 == 0 || K64 == 0) return out;

    const int64_t total = N64 * K8_64;
    const int blocks = (int) CEIL_DIVIDE(total, (int64_t) 256);
    if (group_size == 32)
    {
        inkling2_dspark_q4_dequant_kernel<32><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(qw_use.data_ptr<int32_t>()),
            reinterpret_cast<const half2*>(sz_use.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            (int) N64, (int) K8_64, (int) num_groups64
        );
    }
    else
    {
        inkling2_dspark_q4_dequant_kernel<64><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(qw_use.data_ptr<int32_t>()),
            reinterpret_cast<const half2*>(sz_use.data_ptr()),
            reinterpret_cast<uint4*>(out.data_ptr()),
            (int) N64, (int) K8_64, (int) num_groups64
        );
    }
    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_dspark_q4_linear(
    const at::Tensor& x,
    const at::Tensor& qweight,
    const at::Tensor& scale_zero,
    int group_size,
    const c10::optional<at::Tensor>& residual
)
{
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scale_zero.is_cuda(),
                "inkling2_dspark_q4_linear: inputs must be CUDA/HIP tensors");
    TORCH_CHECK(x.dim() >= 2 && qweight.dim() == 2 && qweight.scalar_type() == at::kInt,
                "inkling2_dspark_q4_linear: invalid shapes/dtypes");
    TORCH_CHECK(scale_zero.dim() == 3 && scale_zero.scalar_type() == at::kHalf && scale_zero.size(2) == 2,
                "inkling2_dspark_q4_linear: scale_zero must be (N, K/G, 2) fp16");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "inkling2_dspark_q4_linear: group_size must be 32 or 64");

    const int64_t K64 = x.size(-1);
    const int64_t N64 = qweight.size(0);
    const int64_t K8_64 = qweight.size(1);
    TORCH_CHECK(K64 == K8_64 * 8 && (K64 % group_size) == 0,
                "inkling2_dspark_q4_linear: K mismatch");
    const int64_t num_groups64 = K64 / group_size;
    TORCH_CHECK(scale_zero.size(0) == N64 && scale_zero.size(1) == num_groups64,
                "inkling2_dspark_q4_linear: scale_zero shape mismatch");

    const int64_t M64 = x.numel() / K64;
    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end() - 1);
    out_sizes.push_back(N64);

    const bool has_res = residual.has_value() && residual.value().defined();
    if (M64 == 0 || N64 == 0) return at::empty(out_sizes, x.options().dtype(at::kHalf));

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor x_use = (x.scalar_type() == at::kHalf) ? x : x.to(at::kHalf);
    if (!x_use.is_contiguous() || (reinterpret_cast<uintptr_t>(x_use.data_ptr()) % 16 != 0))
        x_use = x_use.clone(at::MemoryFormat::Contiguous);

    at::Tensor res_use;
    if (has_res)
    {
        res_use = residual.value();
        TORCH_CHECK(res_use.device() == x.device() && res_use.numel() == M64 * N64,
                    "inkling2_dspark_q4_linear: residual shape/device mismatch");
        if (res_use.scalar_type() != at::kHalf) res_use = res_use.to(at::kHalf);
        if (!res_use.is_contiguous()) res_use = res_use.contiguous();
    }

    // For prefill (M > 16), dequantize once and dispatch rocBLAS HGEMM
    if (M64 > 16)
    {
        at::Tensor w_f16 = inkling2_dspark_q4_dequant(qweight, scale_zero, group_size);
        at::Tensor y = at::linear(x_use, w_f16);
        if (has_res) y = y + res_use.view(out_sizes);
        return y;
    }

    at::Tensor qw_use = qweight.is_contiguous() ? qweight : qweight.contiguous();
    at::Tensor sz_use = scale_zero.is_contiguous() ? scale_zero : scale_zero.contiguous();
    at::Tensor out = at::empty(out_sizes, x.options().dtype(at::kHalf));

    const int M = (int) M64;
    const int N = (int) N64;
    const int K8 = (int) K8_64;
    const int num_groups = (int) num_groups64;
    const half* res_ptr = has_res ? static_cast<const half*>(res_use.data_ptr()) : nullptr;

    #define LAUNCH_Q4_LIN(BM_V, GS_V, HR_V) \
        inkling2_dspark_q4_linear_kernel<BM_V, GS_V, HR_V> \
            <<<dim3(CEIL_DIVIDE(N, 8), CEIL_DIVIDE(M, BM_V)), 256, 0, stream>>>( \
                reinterpret_cast<const uint4*>(x_use.data_ptr()), \
                reinterpret_cast<const uint32_t*>(qw_use.data_ptr<int32_t>()), \
                reinterpret_cast<const half2*>(sz_use.data_ptr()), \
                res_ptr, \
                static_cast<half*>(out.data_ptr()), \
                M, N, K8, num_groups)

    #define DISPATCH_Q4_LIN_GS(GS_V, HR_V) \
        do { \
            if (M == 1)      LAUNCH_Q4_LIN(1, GS_V, HR_V); \
            else if (M == 2) LAUNCH_Q4_LIN(2, GS_V, HR_V); \
            else if (M <= 4) LAUNCH_Q4_LIN(4, GS_V, HR_V); \
            else             LAUNCH_Q4_LIN(8, GS_V, HR_V); \
        } while (0)

    if (group_size == 32)
    {
        if (has_res) DISPATCH_Q4_LIN_GS(32, true);
        else         DISPATCH_Q4_LIN_GS(32, false);
    }
    else
    {
        if (has_res) DISPATCH_Q4_LIN_GS(64, true);
        else         DISPATCH_Q4_LIN_GS(64, false);
    }
    #undef DISPATCH_Q4_LIN_GS
    #undef LAUNCH_Q4_LIN

    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_dspark_q4_gate_up_silu(
    const at::Tensor& x,
    const at::Tensor& gate_q,
    const at::Tensor& gate_sz,
    const at::Tensor& up_q,
    const at::Tensor& up_sz,
    int group_size
)
{
    TORCH_CHECK(x.is_cuda() && gate_q.is_cuda() && gate_sz.is_cuda() && up_q.is_cuda() && up_sz.is_cuda(),
                "inkling2_dspark_q4_gate_up_silu: inputs must be CUDA/HIP tensors");
    TORCH_CHECK(x.dim() >= 2 && gate_q.dim() == 2 && up_q.dim() == 2,
                "inkling2_dspark_q4_gate_up_silu: invalid tensor dims");
    TORCH_CHECK(gate_q.sizes() == up_q.sizes() && gate_sz.sizes() == up_sz.sizes(),
                "inkling2_dspark_q4_gate_up_silu: gate/up shape mismatch");
    TORCH_CHECK(gate_q.scalar_type() == at::kInt && up_q.scalar_type() == at::kInt &&
                gate_sz.scalar_type() == at::kHalf && up_sz.scalar_type() == at::kHalf,
                "inkling2_dspark_q4_gate_up_silu: invalid dtypes");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "inkling2_dspark_q4_gate_up_silu: group_size must be 32 or 64");

    const int64_t K64 = x.size(-1);
    const int64_t N64 = gate_q.size(0);
    const int64_t K8_64 = gate_q.size(1);
    TORCH_CHECK(K64 == K8_64 * 8 && (K64 % group_size) == 0,
                "inkling2_dspark_q4_gate_up_silu: K mismatch");
    const int64_t num_groups64 = K64 / group_size;
    TORCH_CHECK(gate_sz.size(0) == N64 && gate_sz.size(1) == num_groups64 && gate_sz.size(2) == 2,
                "inkling2_dspark_q4_gate_up_silu: scale_zero shape mismatch");

    const int64_t M64 = x.numel() / K64;
    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end() - 1);
    out_sizes.push_back(N64);
    if (M64 == 0 || N64 == 0) return at::empty(out_sizes, x.options().dtype(at::kHalf));

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor x_use = (x.scalar_type() == at::kHalf) ? x : x.to(at::kHalf);
    if (!x_use.is_contiguous() || (reinterpret_cast<uintptr_t>(x_use.data_ptr()) % 16 != 0))
        x_use = x_use.clone(at::MemoryFormat::Contiguous);

    if (M64 > 16)
    {
        at::Tensor wg = inkling2_dspark_q4_dequant(gate_q, gate_sz, group_size);
        at::Tensor g = at::linear(x_use, wg).to(at::kFloat);
        at::Tensor wu = inkling2_dspark_q4_dequant(up_q, up_sz, group_size);
        at::Tensor u = at::linear(x_use, wu).to(at::kFloat);
        return (at::silu(g) * u).to(at::kHalf);
    }

    at::Tensor gq = gate_q.is_contiguous() ? gate_q : gate_q.contiguous();
    at::Tensor gsz = gate_sz.is_contiguous() ? gate_sz : gate_sz.contiguous();
    at::Tensor uq = up_q.is_contiguous() ? up_q : up_q.contiguous();
    at::Tensor usz = up_sz.is_contiguous() ? up_sz : up_sz.contiguous();
    at::Tensor out = at::empty(out_sizes, x.options().dtype(at::kHalf));

    const int M = (int) M64;
    const int N = (int) N64;
    const int K8 = (int) K8_64;
    const int num_groups = (int) num_groups64;

    #define LAUNCH_Q4_GUS(BM_V, GS_V) \
        inkling2_dspark_q4_gate_up_silu_kernel<BM_V, GS_V> \
            <<<dim3(CEIL_DIVIDE(N, 8), CEIL_DIVIDE(M, BM_V)), 256, 0, stream>>>( \
                reinterpret_cast<const uint4*>(x_use.data_ptr()), \
                reinterpret_cast<const uint32_t*>(gq.data_ptr<int32_t>()), \
                reinterpret_cast<const half2*>(gsz.data_ptr()), \
                reinterpret_cast<const uint32_t*>(uq.data_ptr<int32_t>()), \
                reinterpret_cast<const half2*>(usz.data_ptr()), \
                static_cast<half*>(out.data_ptr()), \
                M, N, K8, num_groups)

    if (group_size == 32)
    {
        if (M == 1)      LAUNCH_Q4_GUS(1, 32);
        else if (M == 2) LAUNCH_Q4_GUS(2, 32);
        else if (M <= 4) LAUNCH_Q4_GUS(4, 32);
        else             LAUNCH_Q4_GUS(8, 32);
    }
    else
    {
        if (M == 1)      LAUNCH_Q4_GUS(1, 64);
        else if (M == 2) LAUNCH_Q4_GUS(2, 64);
        else if (M <= 4) LAUNCH_Q4_GUS(4, 64);
        else             LAUNCH_Q4_GUS(8, 64);
    }
    #undef LAUNCH_Q4_GUS

    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_dspark_mix_rmsnorm(
    const std::vector<at::Tensor>& taps,
    const at::Tensor& alpha,
    const at::Tensor& weight,
    float eps
)
{
    const int num_taps = (int) taps.size();
    TORCH_CHECK(num_taps >= 1 && num_taps <= DSPARK_MAX_TAPS,
                "inkling2_dspark_mix_rmsnorm: expected 1..8 taps");
    const at::Tensor& t0 = taps[0];
    TORCH_CHECK(t0.is_cuda() && t0.dim() >= 2,
                "inkling2_dspark_mix_rmsnorm: taps must be >=2D CUDA/HIP tensors");

    const at::cuda::OptionalCUDAGuard device_guard(t0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t H64 = t0.size(-1);
    const int64_t N64 = t0.numel() / H64;
    at::Tensor out = at::empty(t0.sizes(), t0.options().dtype(at::kHalf));
    if (N64 == 0 || H64 == 0) return out;

    at::Tensor alpha_use = (alpha.scalar_type() == at::kFloat) ? alpha : alpha.to(at::kFloat);
    if (alpha_use.device() != t0.device()) alpha_use = alpha_use.to(t0.device());
    if (!alpha_use.is_contiguous()) alpha_use = alpha_use.contiguous();
    TORCH_CHECK(alpha_use.numel() == num_taps, "inkling2_dspark_mix_rmsnorm: alpha size mismatch");

    at::Tensor nw_use = weight.is_contiguous() ? weight : weight.contiguous();
    TORCH_CHECK(nw_use.device() == t0.device() && nw_use.numel() == H64,
                "inkling2_dspark_mix_rmsnorm: weight mismatch");
    const int nw_tag = ds_dtype_tag(nw_use.scalar_type(), "inkling2_dspark_mix_rmsnorm weight");

    std::vector<at::Tensor> owned;
    owned.reserve(num_taps);
    DSparkTapPtrs ptrs{};
    bool vec4_ok = (H64 % 4 == 0) &&
                   ((reinterpret_cast<uintptr_t>(nw_use.data_ptr()) % (4 * ds_dtype_elem_size(nw_tag))) == 0);
    for (int i = 0; i < num_taps; ++i)
    {
        TORCH_CHECK(taps[i].device() == t0.device() && taps[i].sizes() == t0.sizes(),
                    "inkling2_dspark_mix_rmsnorm: all taps must share shape and device");
        at::Tensor t = taps[i].is_contiguous() ? taps[i] : taps[i].contiguous();
        int tag = ds_dtype_tag(t.scalar_type(), "inkling2_dspark_mix_rmsnorm tap");
        if (reinterpret_cast<uintptr_t>(t.data_ptr()) % (4 * ds_dtype_elem_size(tag)) != 0)
            vec4_ok = false;
        ptrs.ptr[i] = t.data_ptr();
        ptrs.dtype[i] = (uint8_t) tag;
        owned.push_back(std::move(t));
    }

    inkling2_dspark_mix_rmsnorm_kernel<<<(int) N64, 256, 0, stream>>>(
        ptrs, alpha_use.data_ptr<float>(), nw_use.data_ptr(),
        static_cast<half*>(out.data_ptr()),
        num_taps, (int) H64, nw_tag, vec4_ok ? 1 : 0, eps
    );
    cuda_check(cudaPeekAtLastError());
    return out;
}

std::tuple<at::Tensor, at::Tensor> inkling2_dspark_markov_rnn_step_i8(
    const at::Tensor& prev_emb_or_w1,
    const c10::optional<at::Tensor>& prev_tok,
    const at::Tensor& rnn_state,
    const at::Tensor& step_hidden,
    const at::Tensor& f_rnn,
    const at::Tensor& w_i8,
    const at::Tensor& w_scale,
    const at::Tensor& bias
)
{
    TORCH_CHECK(prev_emb_or_w1.is_cuda() && rnn_state.is_cuda() &&
                step_hidden.is_cuda() && f_rnn.is_cuda() &&
                w_i8.is_cuda() && w_scale.is_cuda() && bias.is_cuda(),
                "inkling2_dspark_markov_rnn_step_i8: all inputs must be CUDA/HIP tensors");
    TORCH_CHECK(rnn_state.dim() == 2 && step_hidden.dim() == 2 && f_rnn.dim() == 2 &&
                w_i8.dim() == 2 && w_i8.scalar_type() == at::kChar,
                "inkling2_dspark_markov_rnn_step_i8: invalid dims or w_i8 dtype");

    const int64_t B64 = rnn_state.size(0);
    const int64_t R64 = rnn_state.size(1);
    const int64_t H64 = step_hidden.size(1);
    TORCH_CHECK(step_hidden.size(0) == B64 && f_rnn.size(0) == B64 && f_rnn.size(1) == H64,
                "inkling2_dspark_markov_rnn_step_i8: batch/hidden mismatch");
    TORCH_CHECK((R64 % 4) == 0 && (H64 % 4) == 0,
                "inkling2_dspark_markov_rnn_step_i8: R and H must be multiples of 4");
    TORCH_CHECK(w_i8.size(0) == 3 * R64 && w_i8.size(1) == 2 * R64 + 2 * H64,
                "inkling2_dspark_markov_rnn_step_i8: w_i8 shape mismatch");
    TORCH_CHECK(w_scale.numel() == 3 * R64 && bias.numel() == 3 * R64,
                "inkling2_dspark_markov_rnn_step_i8: scale/bias size mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(rnn_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor new_state = at::empty({B64, R64}, rnn_state.options().dtype(at::kHalf));
    at::Tensor latent = at::empty({B64, R64}, rnn_state.options().dtype(at::kHalf));
    if (B64 == 0 || R64 == 0) return {new_state, latent};

    const bool has_tok = prev_tok.has_value() && prev_tok.value().defined();
    at::Tensor tok_use;
    int tok_i64 = 1;
    int V = 0;
    if (has_tok)
    {
        TORCH_CHECK(prev_emb_or_w1.dim() == 2 && prev_emb_or_w1.size(1) == R64,
                    "inkling2_dspark_markov_rnn_step_i8: markov_w1 shape mismatch");
        V = (int) prev_emb_or_w1.size(0);
        tok_use = prev_tok.value().is_contiguous() ? prev_tok.value() : prev_tok.value().contiguous();
        TORCH_CHECK(tok_use.is_cuda() && tok_use.numel() >= B64,
                    "inkling2_dspark_markov_rnn_step_i8: prev_tok must be CUDA/HIP with >= B entries");
        if (tok_use.scalar_type() == at::kLong) tok_i64 = 1;
        else if (tok_use.scalar_type() == at::kInt) tok_i64 = 0;
        else TORCH_CHECK(false, "inkling2_dspark_markov_rnn_step_i8: prev_tok must be int64 or int32");
    }
    else
    {
        TORCH_CHECK(prev_emb_or_w1.dim() == 2 && prev_emb_or_w1.size(0) == B64 && prev_emb_or_w1.size(1) == R64,
                    "inkling2_dspark_markov_rnn_step_i8: prev_emb shape mismatch");
    }

    auto ensure_h16_a8 = [](const at::Tensor& t) -> at::Tensor {
        at::Tensor r = (t.scalar_type() == at::kHalf) ? t : t.to(at::kHalf);
        if (!r.is_contiguous() || (reinterpret_cast<uintptr_t>(r.data_ptr()) % 8 != 0))
            r = r.clone(at::MemoryFormat::Contiguous);
        return r;
    };
    at::Tensor p_use = ensure_h16_a8(prev_emb_or_w1);
    at::Tensor rs_use = ensure_h16_a8(rnn_state);
    at::Tensor sh_use = ensure_h16_a8(step_hidden);
    at::Tensor fr_use = ensure_h16_a8(f_rnn);
    at::Tensor w_use = w_i8.is_contiguous() ? w_i8 : w_i8.contiguous();
    if (reinterpret_cast<uintptr_t>(w_use.data_ptr()) % 4 != 0)
        w_use = w_use.clone(at::MemoryFormat::Contiguous);
    at::Tensor ws_use = w_scale.is_contiguous() ? w_scale : w_scale.contiguous();
    at::Tensor b_use = bias.is_contiguous() ? bias : bias.contiguous();

    const int scale_tag = ds_dtype_tag(ws_use.scalar_type(), "inkling2_dspark_markov_rnn_step_i8 w_scale");
    const int bias_tag = ds_dtype_tag(b_use.scalar_type(), "inkling2_dspark_markov_rnn_step_i8 bias");

    inkling2_dspark_markov_rnn_step_i8_kernel<<<dim3((int) R64, (int) B64), 128, 0, stream>>>(
        static_cast<const half*>(p_use.data_ptr()),
        has_tok ? tok_use.data_ptr() : nullptr,
        static_cast<const half*>(rs_use.data_ptr()),
        static_cast<const half*>(sh_use.data_ptr()),
        static_cast<const half*>(fr_use.data_ptr()),
        reinterpret_cast<const uint32_t*>(w_use.data_ptr<int8_t>()),
        ws_use.data_ptr(),
        b_use.data_ptr(),
        static_cast<half*>(new_state.data_ptr()),
        static_cast<half*>(latent.data_ptr()),
        has_tok ? 1 : 0,
        tok_i64,
        V,
        (int) R64,
        (int) H64,
        scale_tag,
        bias_tag
    );
    cuda_check(cudaPeekAtLastError());
    return {new_state, latent};
}

at::Tensor inkling2_markov_bias_argmax_i8(
    const at::Tensor& base_logits_step,
    const at::Tensor& latent,
    const at::Tensor& folded_w_i8,
    const at::Tensor& folded_w_scale,
    const at::Tensor& folded_b
)
{
    TORCH_CHECK(base_logits_step.is_cuda() && latent.is_cuda() &&
                folded_w_i8.is_cuda() && folded_w_scale.is_cuda() && folded_b.is_cuda(),
                "inkling2_markov_bias_argmax_i8: all inputs must be CUDA/HIP tensors");
    TORCH_CHECK(base_logits_step.dim() == 2 && latent.dim() == 2 &&
                folded_w_i8.dim() == 2 && folded_w_scale.dim() == 1 && folded_b.dim() == 1,
                "inkling2_markov_bias_argmax_i8: expected (B, V), (B, R), (V, R), (V,), (V,)");
    TORCH_CHECK(folded_w_i8.scalar_type() == at::kChar,
                "inkling2_markov_bias_argmax_i8: folded_w_i8 must be int8");

    const int64_t B64 = base_logits_step.size(0);
    const int64_t V64 = base_logits_step.size(1);
    const int64_t R64 = latent.size(1);
    TORCH_CHECK(latent.size(0) == B64, "inkling2_markov_bias_argmax_i8: batch mismatch");
    TORCH_CHECK(folded_w_i8.size(0) == V64 && folded_w_i8.size(1) == R64,
                "inkling2_markov_bias_argmax_i8: folded_w_i8 shape mismatch");
    TORCH_CHECK(folded_w_scale.size(0) == V64 && folded_b.size(0) == V64 && V64 > 0,
                "inkling2_markov_bias_argmax_i8: scale/bias shape mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(base_logits_step.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor out = at::empty({B64}, base_logits_step.options().dtype(at::kLong));
    if (B64 == 0) return out;

    at::Tensor bl_use = base_logits_step.is_contiguous() ? base_logits_step : base_logits_step.contiguous();
    at::Tensor lat_use = latent.is_contiguous() ? latent : latent.contiguous();
    at::Tensor fw_use = folded_w_i8.is_contiguous() ? folded_w_i8 : folded_w_i8.contiguous();
    at::Tensor fs_use = folded_w_scale.is_contiguous() ? folded_w_scale : folded_w_scale.contiguous();
    at::Tensor fb_use = folded_b.is_contiguous() ? folded_b : folded_b.contiguous();

    const int base_tag = ds_dtype_tag(bl_use.scalar_type(), "inkling2_markov_bias_argmax_i8 base_logits");
    const int lat_tag = ds_dtype_tag(lat_use.scalar_type(), "inkling2_markov_bias_argmax_i8 latent");
    const int scale_tag = ds_dtype_tag(fs_use.scalar_type(), "inkling2_markov_bias_argmax_i8 folded_w_scale");
    const int bias_tag = ds_dtype_tag(fb_use.scalar_type(), "inkling2_markov_bias_argmax_i8 folded_b");

    const int B = (int) B64;
    const int V = (int) V64;
    const int R = (int) R64;

    const bool fast_r256_b1 =
        (B == 1) && (R == 256) &&
        ((reinterpret_cast<uintptr_t>(fw_use.data_ptr()) % 16) == 0);

    const int rows_per_block = fast_r256_b1 ? 512 : 128;
    const int num_blocks = CEIL_DIVIDE(V, rows_per_block);

    at::Tensor part_val = at::empty({B64, (int64_t) num_blocks}, base_logits_step.options().dtype(at::kFloat));
    at::Tensor part_idx = at::empty({B64, (int64_t) num_blocks}, base_logits_step.options().dtype(at::kInt));

    if (fast_r256_b1)
    {
        inkling2_markov_bias_argmax_i8_s1_r256_b1_kernel<<<num_blocks, 256, 0, stream>>>(
            bl_use.data_ptr(),
            lat_use.data_ptr(),
            reinterpret_cast<const uint4*>(fw_use.data_ptr<int8_t>()),
            fs_use.data_ptr(),
            fb_use.data_ptr(),
            part_val.data_ptr<float>(),
            part_idx.data_ptr<int32_t>(),
            base_tag, lat_tag, scale_tag, bias_tag, V
        );
    }
    else
    {
        inkling2_markov_bias_argmax_i8_s1_generic_kernel<<<dim3(num_blocks, B), 256, 0, stream>>>(
            bl_use.data_ptr(),
            lat_use.data_ptr(),
            fw_use.data_ptr<int8_t>(),
            fs_use.data_ptr(),
            fb_use.data_ptr(),
            part_val.data_ptr<float>(),
            part_idx.data_ptr<int32_t>(),
            base_tag, lat_tag, scale_tag, bias_tag, V, R, num_blocks
        );
    }
    cuda_check(cudaPeekAtLastError());

    inkling2_markov_bias_argmax_i8_s2_kernel<<<B, 256, 0, stream>>>(
        part_val.data_ptr<float>(),
        part_idx.data_ptr<int32_t>(),
        out.data_ptr<int64_t>(),
        num_blocks
    );
    cuda_check(cudaPeekAtLastError());
    return out;
}

// ============================================================================
// Track A.3 Host Entry Points
// ============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> inkling2_dspark_q4_qkv_split(
    const at::Tensor& x,
    const at::Tensor& qkv_q,
    const at::Tensor& qkv_sz,
    int q_dim,
    int kv_dim,
    int group_size
)
{
    TORCH_CHECK(x.is_cuda() && qkv_q.is_cuda() && qkv_sz.is_cuda(),
                "inkling2_dspark_q4_qkv_split: inputs must be CUDA/HIP tensors");
    TORCH_CHECK(x.dim() >= 2 && qkv_q.dim() == 2 && qkv_q.scalar_type() == at::kInt,
                "inkling2_dspark_q4_qkv_split: invalid shapes/dtypes");
    TORCH_CHECK(qkv_sz.dim() == 3 && qkv_sz.scalar_type() == at::kHalf && qkv_sz.size(2) == 2,
                "inkling2_dspark_q4_qkv_split: scale_zero must be (N, K/G, 2) fp16");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "inkling2_dspark_q4_qkv_split: group_size must be 32 or 64");

    const int64_t K64 = x.size(-1);
    const int64_t N64 = qkv_q.size(0);
    const int64_t K8_64 = qkv_q.size(1);
    TORCH_CHECK(N64 == (int64_t) q_dim + 2 * (int64_t) kv_dim && q_dim > 0 && kv_dim > 0,
                "inkling2_dspark_q4_qkv_split: q_dim + 2*kv_dim must equal N");
    TORCH_CHECK(K64 == K8_64 * 8 && (K64 % group_size) == 0,
                "inkling2_dspark_q4_qkv_split: K mismatch");
    const int64_t num_groups64 = K64 / group_size;
    TORCH_CHECK(qkv_sz.size(0) == N64 && qkv_sz.size(1) == num_groups64,
                "inkling2_dspark_q4_qkv_split: scale_zero shape mismatch");

    const int64_t M64 = x.numel() / K64;
    std::vector<int64_t> q_sizes(x.sizes().begin(), x.sizes().end() - 1);
    std::vector<int64_t> kv_sizes = q_sizes;
    q_sizes.push_back(q_dim);
    kv_sizes.push_back(kv_dim);

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (M64 == 0)
    {
        return {
            at::empty(q_sizes, x.options().dtype(at::kHalf)),
            at::empty(kv_sizes, x.options().dtype(at::kHalf)),
            at::empty(kv_sizes, x.options().dtype(at::kHalf)),
        };
    }

    if (M64 > 16)
    {
        at::Tensor qkv = inkling2_dspark_q4_linear(x, qkv_q, qkv_sz, group_size, c10::nullopt);
        at::Tensor q = qkv.narrow(-1, 0, q_dim).contiguous();
        at::Tensor k = qkv.narrow(-1, q_dim, kv_dim).contiguous();
        at::Tensor v = qkv.narrow(-1, q_dim + kv_dim, kv_dim).contiguous();
        return {q, k, v};
    }

    at::Tensor x_use = (x.scalar_type() == at::kHalf) ? x : x.to(at::kHalf);
    if (!x_use.is_contiguous() || (reinterpret_cast<uintptr_t>(x_use.data_ptr()) % 16 != 0))
        x_use = x_use.clone(at::MemoryFormat::Contiguous);
    at::Tensor qw_use = qkv_q.is_contiguous() ? qkv_q : qkv_q.contiguous();
    at::Tensor sz_use = qkv_sz.is_contiguous() ? qkv_sz : qkv_sz.contiguous();

    at::Tensor q_out = at::empty(q_sizes, x.options().dtype(at::kHalf));
    at::Tensor k_out = at::empty(kv_sizes, x.options().dtype(at::kHalf));
    at::Tensor v_out = at::empty(kv_sizes, x.options().dtype(at::kHalf));

    const int M = (int) M64;
    const int N = (int) N64;
    const int K8 = (int) K8_64;
    const int num_groups = (int) num_groups64;

    #define LAUNCH_QKV_SPLIT(BM_V, GS_V) \
        inkling2_dspark_q4_split_linear_kernel<BM_V, GS_V, true> \
            <<<dim3(CEIL_DIVIDE(N, 8), CEIL_DIVIDE(M, BM_V)), 256, 0, stream>>>( \
                reinterpret_cast<const uint4*>(x_use.data_ptr()), \
                reinterpret_cast<const uint32_t*>(qw_use.data_ptr<int32_t>()), \
                reinterpret_cast<const half2*>(sz_use.data_ptr()), \
                static_cast<half*>(q_out.data_ptr()), \
                static_cast<half*>(k_out.data_ptr()), \
                static_cast<half*>(v_out.data_ptr()), \
                M, N, K8, num_groups, q_dim, kv_dim)

    if (group_size == 32)
    {
        if (M == 1)      LAUNCH_QKV_SPLIT(1, 32);
        else if (M == 2) LAUNCH_QKV_SPLIT(2, 32);
        else if (M <= 4) LAUNCH_QKV_SPLIT(4, 32);
        else             LAUNCH_QKV_SPLIT(8, 32);
    }
    else
    {
        if (M == 1)      LAUNCH_QKV_SPLIT(1, 64);
        else if (M == 2) LAUNCH_QKV_SPLIT(2, 64);
        else if (M <= 4) LAUNCH_QKV_SPLIT(4, 64);
        else             LAUNCH_QKV_SPLIT(8, 64);
    }
    #undef LAUNCH_QKV_SPLIT

    cuda_check(cudaPeekAtLastError());
    return {q_out, k_out, v_out};
}

std::tuple<at::Tensor, at::Tensor> inkling2_dspark_q4_kv_split(
    const at::Tensor& x,
    const at::Tensor& kv_q,
    const at::Tensor& kv_sz,
    int kv_dim,
    int group_size
)
{
    TORCH_CHECK(x.is_cuda() && kv_q.is_cuda() && kv_sz.is_cuda(),
                "inkling2_dspark_q4_kv_split: inputs must be CUDA/HIP tensors");
    TORCH_CHECK(x.dim() >= 2 && kv_q.dim() == 2 && kv_q.scalar_type() == at::kInt,
                "inkling2_dspark_q4_kv_split: invalid shapes/dtypes");
    TORCH_CHECK(kv_sz.dim() == 3 && kv_sz.scalar_type() == at::kHalf && kv_sz.size(2) == 2,
                "inkling2_dspark_q4_kv_split: scale_zero must be (N, K/G, 2) fp16");
    TORCH_CHECK(group_size == 32 || group_size == 64,
                "inkling2_dspark_q4_kv_split: group_size must be 32 or 64");

    const int64_t K64 = x.size(-1);
    const int64_t N64 = kv_q.size(0);
    const int64_t K8_64 = kv_q.size(1);
    TORCH_CHECK(N64 == 2 * (int64_t) kv_dim && kv_dim > 0,
                "inkling2_dspark_q4_kv_split: 2*kv_dim must equal N");
    TORCH_CHECK(K64 == K8_64 * 8 && (K64 % group_size) == 0,
                "inkling2_dspark_q4_kv_split: K mismatch");
    const int64_t num_groups64 = K64 / group_size;
    TORCH_CHECK(kv_sz.size(0) == N64 && kv_sz.size(1) == num_groups64,
                "inkling2_dspark_q4_kv_split: scale_zero shape mismatch");

    const int64_t M64 = x.numel() / K64;
    std::vector<int64_t> kv_sizes(x.sizes().begin(), x.sizes().end() - 1);
    kv_sizes.push_back(kv_dim);

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (M64 == 0)
    {
        return {
            at::empty(kv_sizes, x.options().dtype(at::kHalf)),
            at::empty(kv_sizes, x.options().dtype(at::kHalf)),
        };
    }

    if (M64 > 16)
    {
        at::Tensor kv = inkling2_dspark_q4_linear(x, kv_q, kv_sz, group_size, c10::nullopt);
        at::Tensor k = kv.narrow(-1, 0, kv_dim).contiguous();
        at::Tensor v = kv.narrow(-1, kv_dim, kv_dim).contiguous();
        return {k, v};
    }

    at::Tensor x_use = (x.scalar_type() == at::kHalf) ? x : x.to(at::kHalf);
    if (!x_use.is_contiguous() || (reinterpret_cast<uintptr_t>(x_use.data_ptr()) % 16 != 0))
        x_use = x_use.clone(at::MemoryFormat::Contiguous);
    at::Tensor qw_use = kv_q.is_contiguous() ? kv_q : kv_q.contiguous();
    at::Tensor sz_use = kv_sz.is_contiguous() ? kv_sz : kv_sz.contiguous();

    at::Tensor k_out = at::empty(kv_sizes, x.options().dtype(at::kHalf));
    at::Tensor v_out = at::empty(kv_sizes, x.options().dtype(at::kHalf));

    const int M = (int) M64;
    const int N = (int) N64;
    const int K8 = (int) K8_64;
    const int num_groups = (int) num_groups64;

    #define LAUNCH_KV_SPLIT(BM_V, GS_V) \
        inkling2_dspark_q4_split_linear_kernel<BM_V, GS_V, false> \
            <<<dim3(CEIL_DIVIDE(N, 8), CEIL_DIVIDE(M, BM_V)), 256, 0, stream>>>( \
                reinterpret_cast<const uint4*>(x_use.data_ptr()), \
                reinterpret_cast<const uint32_t*>(qw_use.data_ptr<int32_t>()), \
                reinterpret_cast<const half2*>(sz_use.data_ptr()), \
                static_cast<half*>(k_out.data_ptr()), \
                static_cast<half*>(v_out.data_ptr()), \
                nullptr, \
                M, N, K8, num_groups, 0, kv_dim)

    if (group_size == 32)
    {
        if (M == 1)      LAUNCH_KV_SPLIT(1, 32);
        else if (M == 2) LAUNCH_KV_SPLIT(2, 32);
        else if (M <= 4) LAUNCH_KV_SPLIT(4, 32);
        else             LAUNCH_KV_SPLIT(8, 32);
    }
    else
    {
        if (M == 1)      LAUNCH_KV_SPLIT(1, 64);
        else if (M == 2) LAUNCH_KV_SPLIT(2, 64);
        else if (M <= 4) LAUNCH_KV_SPLIT(4, 64);
        else             LAUNCH_KV_SPLIT(8, 64);
    }
    #undef LAUNCH_KV_SPLIT

    cuda_check(cudaPeekAtLastError());
    return {k_out, v_out};
}

void inkling2_dspark_ring_kv_update(
    const at::Tensor& k_new,
    const at::Tensor& v_new,
    const at::Tensor& k_ring,
    const at::Tensor& v_ring,
    const at::Tensor& cache_seqlens
)
{
    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_ring.is_cuda() && v_ring.is_cuda() && cache_seqlens.is_cuda(),
                "inkling2_dspark_ring_kv_update: all tensors must be CUDA/HIP");
    TORCH_CHECK(k_new.dim() == 4 && v_new.sizes() == k_new.sizes() &&
                k_ring.dim() == 4 && v_ring.sizes() == k_ring.sizes(),
                "inkling2_dspark_ring_kv_update: expected 4D (B, T, Hkv, D) tensors");
    TORCH_CHECK(k_new.scalar_type() == at::kHalf && v_new.scalar_type() == at::kHalf &&
                k_ring.scalar_type() == at::kHalf && v_ring.scalar_type() == at::kHalf,
                "inkling2_dspark_ring_kv_update: expected float16 KV tensors");
    TORCH_CHECK(k_ring.is_contiguous() && v_ring.is_contiguous(),
                "inkling2_dspark_ring_kv_update: ring buffers must be contiguous");

    const int B = (int) k_new.size(0);
    const int T = (int) k_new.size(1);
    const int Hkv = (int) k_new.size(2);
    const int D = (int) k_new.size(3);
    const int ring_size = (int) k_ring.size(1);
    TORCH_CHECK(ring_size > 0 && (ring_size & (ring_size - 1)) == 0,
                "inkling2_dspark_ring_kv_update: ring_size must be a power of 2");
    TORCH_CHECK(k_ring.size(0) >= B && k_ring.size(2) == Hkv && k_ring.size(3) == D && (D % 4) == 0,
                "inkling2_dspark_ring_kv_update: ring shape / D%4 mismatch");
    if (B == 0 || T == 0) return;

    const at::cuda::OptionalCUDAGuard device_guard(k_new.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor kn = k_new.is_contiguous() ? k_new : k_new.contiguous();
    at::Tensor vn = v_new.is_contiguous() ? v_new : v_new.contiguous();
    at::Tensor sl = (cache_seqlens.scalar_type() == at::kInt) ? cache_seqlens : cache_seqlens.to(at::kInt);
    if (!sl.is_contiguous()) sl = sl.contiguous();

    const int drop = (T > ring_size) ? (T - ring_size) : 0;
    const int eff_len = T - drop;
    inkling2_dspark_ring_kv_update_hip_kernel<<<dim3(B * eff_len, Hkv), 32, 0, stream>>>(
        reinterpret_cast<const uint2*>(kn.data_ptr()),
        reinterpret_cast<const uint2*>(vn.data_ptr()),
        reinterpret_cast<uint2*>(k_ring.data_ptr()),
        reinterpret_cast<uint2*>(v_ring.data_ptr()),
        sl.data_ptr<int32_t>(),
        T, drop, Hkv, ring_size, ring_size - 1, D >> 2
    );
    cuda_check(cudaPeekAtLastError());
}

at::Tensor inkling2_dspark_swa_block_attn(
    const at::Tensor& q,
    const at::Tensor& k_ring,
    const at::Tensor& v_ring,
    const at::Tensor& k_blk,
    const at::Tensor& v_blk,
    const at::Tensor& cache_seqlens,
    int sliding_window,
    float sm_scale
)
{
    TORCH_CHECK(q.is_cuda() && k_ring.is_cuda() && v_ring.is_cuda() &&
                k_blk.is_cuda() && v_blk.is_cuda() && cache_seqlens.is_cuda(),
                "inkling2_dspark_swa_block_attn: all tensors must be CUDA/HIP");
    TORCH_CHECK(q.dim() == 4 && k_ring.dim() == 4 && k_blk.dim() == 4,
                "inkling2_dspark_swa_block_attn: expected 4D tensors");
    const int B = (int) q.size(0);
    const int block_len = (int) q.size(1);
    const int Hq = (int) q.size(2);
    const int D = (int) q.size(3);
    const int ring_size = (int) k_ring.size(1);
    const int Hkv = (int) k_blk.size(2);
    TORCH_CHECK(D == 128 && (Hq % Hkv) == 0 && ring_size > 0 && (ring_size & (ring_size - 1)) == 0,
                "inkling2_dspark_swa_block_attn: requires head_dim==128, Hq%Hkv==0, power-of-2 ring_size");
    TORCH_CHECK(k_ring.size(0) >= B && k_ring.size(2) == Hkv && k_ring.size(3) == D &&
                v_ring.sizes() == k_ring.sizes() &&
                k_blk.size(0) == B && k_blk.size(1) == block_len && k_blk.size(3) == D &&
                v_blk.sizes() == k_blk.sizes(),
                "inkling2_dspark_swa_block_attn: shape mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor out = at::empty(q.sizes(), q.options().dtype(at::kHalf));
    if (B == 0 || block_len == 0) return out;

    auto ensure_h16_c = [](const at::Tensor& t) -> at::Tensor {
        at::Tensor r = (t.scalar_type() == at::kHalf) ? t : t.to(at::kHalf);
        return r.is_contiguous() ? r : r.contiguous();
    };
    at::Tensor q_use = ensure_h16_c(q);
    at::Tensor kr_use = ensure_h16_c(k_ring);
    at::Tensor vr_use = ensure_h16_c(v_ring);
    at::Tensor kb_use = ensure_h16_c(k_blk);
    at::Tensor vb_use = ensure_h16_c(v_blk);
    at::Tensor sl = (cache_seqlens.scalar_type() == at::kInt) ? cache_seqlens : cache_seqlens.to(at::kInt);
    if (!sl.is_contiguous()) sl = sl.contiguous();

    const float sm_scale_log2e = sm_scale * DS_LOG2E;
    const int max_hist = MAX(0, sliding_window - 1);
    const int group_size = Hq / Hkv;
    const int q_tiles = CEIL_DIVIDE(block_len, 2);

    if (group_size == 3)
    {
        inkling2_dspark_swa_block_attn_d128_kernel<3, 2><<<dim3(Hkv, q_tiles, B), 256, 0, stream>>>(
            static_cast<const half*>(q_use.data_ptr()),
            static_cast<const half*>(kr_use.data_ptr()),
            static_cast<const half*>(vr_use.data_ptr()),
            static_cast<const half*>(kb_use.data_ptr()),
            static_cast<const half*>(vb_use.data_ptr()),
            sl.data_ptr<int32_t>(),
            static_cast<half*>(out.data_ptr()),
            block_len, Hq, Hkv, ring_size, ring_size - 1,
            max_hist, sm_scale_log2e
        );
    }
    else
    {
        inkling2_dspark_swa_block_attn_d128_kernel<1, 2><<<dim3(Hq, q_tiles, B), 256, 0, stream>>>(
            static_cast<const half*>(q_use.data_ptr()),
            static_cast<const half*>(kr_use.data_ptr()),
            static_cast<const half*>(vr_use.data_ptr()),
            static_cast<const half*>(kb_use.data_ptr()),
            static_cast<const half*>(vb_use.data_ptr()),
            sl.data_ptr<int32_t>(),
            static_cast<half*>(out.data_ptr()),
            block_len, Hq, Hkv, ring_size, ring_size - 1,
            max_hist, sm_scale_log2e
        );
    }
    cuda_check(cudaPeekAtLastError());
    return out;
}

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
    float softcap
)
{
    TORCH_CHECK(anchor_ids.is_cuda() && sample_hidden.is_cuda() && base_logits.is_cuda() &&
                f_rnn.is_cuda() && markov_w1.is_cuda() && rnn_w_i8.is_cuda() &&
                rnn_w_scale.is_cuda() && rnn_bias.is_cuda() &&
                folded_w_i8.is_cuda() && folded_w_scale.is_cuda() && folded_b.is_cuda(),
                "inkling2_dspark_markov_sample_i8: all inputs must be CUDA/HIP tensors");
    TORCH_CHECK(sample_hidden.dim() == 3 && base_logits.dim() == 3 && f_rnn.dim() == 2 &&
                markov_w1.dim() == 2 && rnn_w_i8.dim() == 2 && folded_w_i8.dim() == 2,
                "inkling2_dspark_markov_sample_i8: invalid tensor dims");
    TORCH_CHECK(rnn_w_i8.scalar_type() == at::kChar && folded_w_i8.scalar_type() == at::kChar,
                "inkling2_dspark_markov_sample_i8: rnn_w_i8 and folded_w_i8 must be int8");

    const int64_t B64 = sample_hidden.size(0);
    const int64_t gamma64 = sample_hidden.size(1);
    const int64_t H64 = sample_hidden.size(2);
    const int64_t V64 = base_logits.size(2);
    const int64_t R64 = markov_w1.size(1);
    const int64_t V_emb64 = markov_w1.size(0);

    TORCH_CHECK(base_logits.size(0) == B64 && base_logits.size(1) == gamma64 &&
                f_rnn.size(0) == B64 && f_rnn.size(1) == H64 &&
                anchor_ids.numel() >= B64 && block_len >= gamma64 + 1,
                "inkling2_dspark_markov_sample_i8: batch/gamma/hidden/block_len mismatch");
    TORCH_CHECK(rnn_w_i8.size(0) == 3 * R64 && rnn_w_i8.size(1) == 2 * R64 + 2 * H64 &&
                folded_w_i8.size(0) == V64 && folded_w_i8.size(1) == R64 &&
                folded_w_scale.size(0) == V64 && folded_b.size(0) == V64 &&
                (R64 % 4) == 0 && (H64 % 4) == 0 && V64 > 0,
                "inkling2_dspark_markov_sample_i8: weight shape mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(sample_hidden.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto i64_opts = sample_hidden.options().dtype(at::kLong);
    auto f32_opts = sample_hidden.options().dtype(at::kFloat);
    auto f16_opts = sample_hidden.options().dtype(at::kHalf);

    at::Tensor top2_ids = at::empty({B64, gamma64}, i64_opts);
    at::Tensor conf_p1 = at::empty({B64, gamma64}, f32_opts);
    at::Tensor conf_p2 = at::empty({B64, gamma64}, f32_opts);
    at::Tensor margins = at::empty({B64, gamma64}, f32_opts);
    at::Tensor saved_states = at::empty({B64, gamma64, R64}, f16_opts);

    if (B64 == 0 || gamma64 == 0)
    {
        at::Tensor out_ids = at::zeros({B64, (int64_t) block_len}, i64_opts);
        if (B64 > 0)
        {
            at::Tensor anc_use = (anchor_ids.scalar_type() == at::kLong) ? anchor_ids : anchor_ids.to(at::kLong);
            out_ids.select(1, 0).copy_(anc_use.reshape({B64}));
        }
        return {out_ids, top2_ids, conf_p1, conf_p2, margins, saved_states};
    }

    // Zero at::zeros / .copy_() launches: col 0 is written by step 0 RNN kernel,
    // cols 1..gamma by s2_kernel, and any tail gamma+1..block_len-1 by final s2_kernel.
    at::Tensor out_ids = at::empty({B64, (int64_t) block_len}, i64_opts);
    at::Tensor anc_use = (anchor_ids.scalar_type() == at::kLong) ? anchor_ids : anchor_ids.to(at::kLong);
    if (!anc_use.is_contiguous()) anc_use = anc_use.contiguous();

    auto ensure_h16_a8 = [](const at::Tensor& t) -> at::Tensor {
        at::Tensor r = (t.scalar_type() == at::kHalf) ? t : t.to(at::kHalf);
        if (!r.is_contiguous() || (reinterpret_cast<uintptr_t>(r.data_ptr()) % 8 != 0))
            r = r.clone(at::MemoryFormat::Contiguous);
        return r;
    };
    at::Tensor sh_use = ensure_h16_a8(sample_hidden);
    at::Tensor fr_use = ensure_h16_a8(f_rnn);
    at::Tensor w1_use = ensure_h16_a8(markov_w1);
    at::Tensor bl_use = base_logits.is_contiguous() ? base_logits : base_logits.contiguous();
    at::Tensor rw_use = rnn_w_i8.is_contiguous() ? rnn_w_i8 : rnn_w_i8.contiguous();
    if (reinterpret_cast<uintptr_t>(rw_use.data_ptr()) % 4 != 0)
        rw_use = rw_use.clone(at::MemoryFormat::Contiguous);
    at::Tensor rws_use = rnn_w_scale.is_contiguous() ? rnn_w_scale : rnn_w_scale.contiguous();
    at::Tensor rwb_use = rnn_bias.is_contiguous() ? rnn_bias : rnn_bias.contiguous();
    at::Tensor fw_use = folded_w_i8.is_contiguous() ? folded_w_i8 : folded_w_i8.contiguous();
    at::Tensor fs_use = folded_w_scale.is_contiguous() ? folded_w_scale : folded_w_scale.contiguous();
    at::Tensor fb_use = folded_b.is_contiguous() ? folded_b : folded_b.contiguous();

    const int base_tag = ds_dtype_tag(bl_use.scalar_type(), "markov_sample base_logits");
    const int rws_tag = ds_dtype_tag(rws_use.scalar_type(), "markov_sample rnn_w_scale");
    const int rwb_tag = ds_dtype_tag(rwb_use.scalar_type(), "markov_sample rnn_bias");
    const int fs_tag = ds_dtype_tag(fs_use.scalar_type(), "markov_sample folded_w_scale");
    const int fb_tag = ds_dtype_tag(fb_use.scalar_type(), "markov_sample folded_b");

    const int B = (int) B64;
    const int gamma = (int) gamma64;
    const int H = (int) H64;
    const int V = (int) V64;
    const int R = (int) R64;
    const int V_emb = (int) V_emb64;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    const bool fast_r256 =
        (R == 256) && (B <= 4) &&
        ((reinterpret_cast<uintptr_t>(fw_use.data_ptr()) % 16) == 0);
    const int rows_per_block = fast_r256 ? 512 : 128;
    const int num_blocks = CEIL_DIVIDE(V, rows_per_block);

    // Pre-allocate ALL scratch ONCE outside the gamma loop (all at::empty, 0 memset launches!)
    at::Tensor rnn_buf0 = at::empty({B64, R64}, f16_opts);
    at::Tensor rnn_buf1 = at::empty({B64, R64}, f16_opts);
    at::Tensor latent = at::empty({B64, R64}, f16_opts);
    at::Tensor part_v1 = at::empty({B64, (int64_t) num_blocks}, f32_opts);
    at::Tensor part_i1 = at::empty({B64, (int64_t) num_blocks}, sample_hidden.options().dtype(at::kInt));
    at::Tensor part_v2 = at::empty({B64, (int64_t) num_blocks}, f32_opts);
    at::Tensor part_i2 = at::empty({B64, (int64_t) num_blocks}, sample_hidden.options().dtype(at::kInt));
    at::Tensor part_se = at::empty({B64, (int64_t) num_blocks}, f32_opts);

    half* rnn_ptrs[2] = {
        static_cast<half*>(rnn_buf0.data_ptr()),
        static_cast<half*>(rnn_buf1.data_ptr())
    };

    #define LAUNCH_MK_S1_BM(BM_V) \
        inkling2_markov_bias_top2_conf_i8_s1_r256_kernel<BM_V><<<num_blocks, 256, 0, stream>>>( \
            bl_use.data_ptr(), gamma, step_offs, \
            latent.data_ptr(), \
            reinterpret_cast<const uint4*>(fw_use.data_ptr<int8_t>()), \
            fs_use.data_ptr(), fb_use.data_ptr(), \
            part_v1.data_ptr<float>(), part_i1.data_ptr<int32_t>(), \
            part_v2.data_ptr<float>(), part_i2.data_ptr<int32_t>(), \
            part_se.data_ptr<float>(), \
            base_tag, DS_DT_F16, fs_tag, fb_tag, \
            V, num_blocks, softcap, inv_softcap)

    for (int step = 0; step < gamma; ++step)
    {
        DSparkStepOffsets step_offs = {{step, step, step, step}};
        half* rs_in = rnn_ptrs[step & 1];
        half* rs_out = rnn_ptrs[(step + 1) & 1];

        inkling2_dspark_markov_rnn_step_strided_i8_kernel<<<dim3(R, B), 128, 0, stream>>>(
            static_cast<const half*>(w1_use.data_ptr()),
            (step == 0) ? anc_use.data_ptr<int64_t>() : out_ids.data_ptr<int64_t>(),
            (step == 0) ? 1 : block_len,
            (step == 0) ? 0 : step,
            rs_in,
            (step == 0) ? 1 : 0,
            (step == 0) ? out_ids.data_ptr<int64_t>() : nullptr,
            block_len,
            static_cast<const half*>(sh_use.data_ptr()),
            gamma, step_offs,
            static_cast<const half*>(fr_use.data_ptr()),
            H,
            reinterpret_cast<const uint32_t*>(rw_use.data_ptr<int8_t>()),
            rws_use.data_ptr(),
            rwb_use.data_ptr(),
            rs_out,
            static_cast<half*>(saved_states.data_ptr()),
            gamma, step,
            static_cast<half*>(latent.data_ptr()),
            V_emb, R, H, rws_tag, rwb_tag
        );

        if (fast_r256)
        {
            if (B == 1)      LAUNCH_MK_S1_BM(1);
            else if (B == 2) LAUNCH_MK_S1_BM(2);
            else if (B == 3) LAUNCH_MK_S1_BM(3);
            else             LAUNCH_MK_S1_BM(4);
        }
        else
        {
            inkling2_markov_bias_top2_conf_i8_s1_generic_kernel<<<dim3(num_blocks, B), 256, 0, stream>>>(
                bl_use.data_ptr(), gamma, step_offs,
                latent.data_ptr(),
                fw_use.data_ptr<int8_t>(),
                fs_use.data_ptr(), fb_use.data_ptr(),
                part_v1.data_ptr<float>(), part_i1.data_ptr<int32_t>(),
                part_v2.data_ptr<float>(), part_i2.data_ptr<int32_t>(),
                part_se.data_ptr<float>(),
                base_tag, DS_DT_F16, fs_tag, fb_tag,
                V, R, num_blocks, softcap, inv_softcap
            );
        }

        inkling2_markov_bias_top2_conf_i8_s2_kernel<<<B, 256, 0, stream>>>(
            part_v1.data_ptr<float>(), part_i1.data_ptr<int32_t>(),
            part_v2.data_ptr<float>(), part_i2.data_ptr<int32_t>(),
            part_se.data_ptr<float>(),
            out_ids.data_ptr<int64_t>(), block_len, step + 1,
            (step == gamma - 1) ? block_len : 0,
            top2_ids.data_ptr<int64_t>(),
            conf_p1.data_ptr<float>(),
            conf_p2.data_ptr<float>(),
            margins.data_ptr<float>(),
            gamma, step,
            num_blocks, softcap, inv_softcap
        );
    }
    #undef LAUNCH_MK_S1_BM

    cuda_check(cudaPeekAtLastError());
    return {out_ids, top2_ids, conf_p1, conf_p2, margins, saved_states};
}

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
    float softcap
)
{
    const int64_t B_br64 = branch_init_toks.size(0);
    TORCH_CHECK(B_br64 >= 1 && B_br64 <= 4,
                "inkling2_dspark_markov_branch_rollout_i8: B_br must be in 1..4");
    TORCH_CHECK((int64_t) branch_start_steps.size() == B_br64 && (int64_t) branch_ext_lens.size() == B_br64,
                "inkling2_dspark_markov_branch_rollout_i8: branch metadata size mismatch");
    TORCH_CHECK(sample_hidden.is_cuda() && sample_hidden.dim() == 3 && sample_hidden.size(0) == 1 &&
                base_logits.is_cuda() && base_logits.dim() == 3 && base_logits.size(0) == 1 &&
                f_rnn.is_cuda() && markov_w1.is_cuda() && rnn_w_i8.is_cuda() &&
                rnn_w_scale.is_cuda() && rnn_bias.is_cuda() &&
                folded_w_i8.is_cuda() && folded_w_scale.is_cuda() && folded_b.is_cuda(),
                "inkling2_dspark_markov_branch_rollout_i8: expects single-sequence (1, gamma, ...) CUDA/HIP tensors");
    TORCH_CHECK(rnn_w_i8.scalar_type() == at::kChar && folded_w_i8.scalar_type() == at::kChar,
                "inkling2_dspark_markov_branch_rollout_i8: rnn_w_i8 and folded_w_i8 must be int8");
    TORCH_CHECK(branch_init_states.dim() == 2 && branch_init_states.size(0) == B_br64 &&
                branch_init_states.size(1) == markov_w1.size(1) &&
                f_rnn.dim() == 2 && f_rnn.size(0) >= 1 && f_rnn.size(1) == sample_hidden.size(2) &&
                base_logits.size(1) == sample_hidden.size(1) &&
                folded_w_i8.size(0) == base_logits.size(2) && folded_w_i8.size(1) == markov_w1.size(1) &&
                folded_w_scale.size(0) == base_logits.size(2) && folded_b.size(0) == base_logits.size(2),
                "inkling2_dspark_markov_branch_rollout_i8: weight/state shape mismatch");

    int64_t max_ext = 0;
    for (int64_t el : branch_ext_lens) max_ext = MAX(max_ext, el);

    const at::cuda::OptionalCUDAGuard device_guard(sample_hidden.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto i64_opts = sample_hidden.options().dtype(at::kLong);
    auto f32_opts = sample_hidden.options().dtype(at::kFloat);
    auto f16_opts = sample_hidden.options().dtype(at::kHalf);

    at::Tensor out_toks = at::empty({B_br64, max_ext}, i64_opts);
    at::Tensor out_p1 = at::empty({B_br64, max_ext}, f32_opts);
    if (max_ext == 0) return {out_toks, out_p1};

    const int B_br = (int) B_br64;
    const int gamma = (int) sample_hidden.size(1);
    const int H = (int) sample_hidden.size(2);
    const int V = (int) base_logits.size(2);
    const int R = (int) markov_w1.size(1);
    const int V_emb = (int) markov_w1.size(0);
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    auto ensure_h16_a8 = [](const at::Tensor& t) -> at::Tensor {
        at::Tensor r = (t.scalar_type() == at::kHalf) ? t : t.to(at::kHalf);
        if (!r.is_contiguous() || (reinterpret_cast<uintptr_t>(r.data_ptr()) % 8 != 0))
            r = r.clone(at::MemoryFormat::Contiguous);
        return r;
    };
    at::Tensor sh_use = ensure_h16_a8(sample_hidden);
    at::Tensor fr_use = ensure_h16_a8(f_rnn);
    at::Tensor w1_use = ensure_h16_a8(markov_w1);
    at::Tensor bl_use = base_logits.is_contiguous() ? base_logits : base_logits.contiguous();
    at::Tensor rw_use = rnn_w_i8.is_contiguous() ? rnn_w_i8 : rnn_w_i8.contiguous();
    if (reinterpret_cast<uintptr_t>(rw_use.data_ptr()) % 4 != 0)
        rw_use = rw_use.clone(at::MemoryFormat::Contiguous);
    at::Tensor rws_use = rnn_w_scale.is_contiguous() ? rnn_w_scale : rnn_w_scale.contiguous();
    at::Tensor rwb_use = rnn_bias.is_contiguous() ? rnn_bias : rnn_bias.contiguous();
    at::Tensor fw_use = folded_w_i8.is_contiguous() ? folded_w_i8 : folded_w_i8.contiguous();
    at::Tensor fs_use = folded_w_scale.is_contiguous() ? folded_w_scale : folded_w_scale.contiguous();
    at::Tensor fb_use = folded_b.is_contiguous() ? folded_b : folded_b.contiguous();

    const int base_tag = ds_dtype_tag(bl_use.scalar_type(), "branch_rollout base_logits");
    const int rws_tag = ds_dtype_tag(rws_use.scalar_type(), "branch_rollout rnn_w_scale");
    const int rwb_tag = ds_dtype_tag(rwb_use.scalar_type(), "branch_rollout rnn_bias");
    const int fs_tag = ds_dtype_tag(fs_use.scalar_type(), "branch_rollout folded_w_scale");
    const int fb_tag = ds_dtype_tag(fb_use.scalar_type(), "branch_rollout folded_b");

    const bool fast_r256 =
        (R == 256) && ((reinterpret_cast<uintptr_t>(fw_use.data_ptr()) % 16) == 0);
    const int rows_per_block = fast_r256 ? 512 : 128;
    const int num_blocks = CEIL_DIVIDE(V, rows_per_block);

    at::Tensor init_t = (branch_init_toks.scalar_type() == at::kLong && branch_init_toks.device() == sample_hidden.device())
        ? branch_init_toks
        : branch_init_toks.to(sample_hidden.device(), at::kLong);
    if (!init_t.is_contiguous()) init_t = init_t.contiguous();

    at::Tensor init_s = ensure_h16_a8(
        (branch_init_states.device() == sample_hidden.device())
            ? branch_init_states
            : branch_init_states.to(sample_hidden.device())
    );
    at::Tensor rnn_buf0 = at::empty({B_br64, (int64_t) R}, f16_opts);
    at::Tensor rnn_buf1 = at::empty({B_br64, (int64_t) R}, f16_opts);
    at::Tensor latent = at::empty({B_br64, (int64_t) R}, f16_opts);
    at::Tensor part_v1 = at::empty({B_br64, (int64_t) num_blocks}, f32_opts);
    at::Tensor part_i1 = at::empty({B_br64, (int64_t) num_blocks}, sample_hidden.options().dtype(at::kInt));
    at::Tensor part_v2 = at::empty({B_br64, (int64_t) num_blocks}, f32_opts);
    at::Tensor part_i2 = at::empty({B_br64, (int64_t) num_blocks}, sample_hidden.options().dtype(at::kInt));
    at::Tensor part_se = at::empty({B_br64, (int64_t) num_blocks}, f32_opts);

    half* rnn_ptrs[2] = {
        static_cast<half*>(rnn_buf0.data_ptr()),
        static_cast<half*>(rnn_buf1.data_ptr())
    };
    const int ext_stride = (int) max_ext;

    #define LAUNCH_BR_S1_BM(BM_V) \
        inkling2_markov_bias_top2_conf_i8_s1_r256_kernel<BM_V><<<num_blocks, 256, 0, stream>>>( \
            bl_use.data_ptr(), 0, step_offs, \
            latent.data_ptr(), \
            reinterpret_cast<const uint4*>(fw_use.data_ptr<int8_t>()), \
            fs_use.data_ptr(), fb_use.data_ptr(), \
            part_v1.data_ptr<float>(), part_i1.data_ptr<int32_t>(), \
            part_v2.data_ptr<float>(), part_i2.data_ptr<int32_t>(), \
            part_se.data_ptr<float>(), \
            base_tag, DS_DT_F16, fs_tag, fb_tag, \
            V, num_blocks, softcap, inv_softcap)

    for (int t = 0; t < (int) max_ext; ++t)
    {
        DSparkStepOffsets step_offs = {{0, 0, 0, 0}};
        for (int b = 0; b < B_br; ++b)
        {
            int s = (int) branch_start_steps[b] + 1 + t;
            if (s < 0) s = 0;
            if (s >= gamma) s = gamma - 1;
            step_offs.idx[b] = s;
        }
        const half* rs_in = (t == 0) ? static_cast<const half*>(init_s.data_ptr()) : rnn_ptrs[t & 1];
        half* rs_out = rnn_ptrs[(t + 1) & 1];

        // h_batch_stride=0 and f_batch_stride=0 broadcast sequence 0 across all branches
        inkling2_dspark_markov_rnn_step_strided_i8_kernel<<<dim3(R, B_br), 128, 0, stream>>>(
            static_cast<const half*>(w1_use.data_ptr()),
            (t == 0) ? init_t.data_ptr<int64_t>() : out_toks.data_ptr<int64_t>(),
            (t == 0) ? 1 : ext_stride,
            (t == 0) ? 0 : (t - 1),
            rs_in,
            0,
            nullptr, 0,
            static_cast<const half*>(sh_use.data_ptr()),
            0, step_offs,
            static_cast<const half*>(fr_use.data_ptr()),
            0,
            reinterpret_cast<const uint32_t*>(rw_use.data_ptr<int8_t>()),
            rws_use.data_ptr(),
            rwb_use.data_ptr(),
            rs_out,
            nullptr, 0, 0,
            static_cast<half*>(latent.data_ptr()),
            V_emb, R, H, rws_tag, rwb_tag
        );

        if (fast_r256)
        {
            if (B_br == 1)      LAUNCH_BR_S1_BM(1);
            else if (B_br == 2) LAUNCH_BR_S1_BM(2);
            else if (B_br == 3) LAUNCH_BR_S1_BM(3);
            else                LAUNCH_BR_S1_BM(4);
        }
        else
        {
            inkling2_markov_bias_top2_conf_i8_s1_generic_kernel<<<dim3(num_blocks, B_br), 256, 0, stream>>>(
                bl_use.data_ptr(), 0, step_offs,
                latent.data_ptr(),
                fw_use.data_ptr<int8_t>(),
                fs_use.data_ptr(), fb_use.data_ptr(),
                part_v1.data_ptr<float>(), part_i1.data_ptr<int32_t>(),
                part_v2.data_ptr<float>(), part_i2.data_ptr<int32_t>(),
                part_se.data_ptr<float>(),
                base_tag, DS_DT_F16, fs_tag, fb_tag,
                V, R, num_blocks, softcap, inv_softcap
            );
        }

        inkling2_markov_bias_top2_conf_i8_s2_kernel<<<B_br, 256, 0, stream>>>(
            part_v1.data_ptr<float>(), part_i1.data_ptr<int32_t>(),
            part_v2.data_ptr<float>(), part_i2.data_ptr<int32_t>(),
            part_se.data_ptr<float>(),
            out_toks.data_ptr<int64_t>(), ext_stride, t,
            0,
            nullptr,
            out_p1.data_ptr<float>(),
            nullptr, nullptr,
            ext_stride, t,
            num_blocks, softcap, inv_softcap
        );
    }
    #undef LAUNCH_BR_S1_BM

    cuda_check(cudaPeekAtLastError());
    return {out_toks, out_p1};
}
