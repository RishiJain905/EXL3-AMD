// Fused ROCm/HIP elementwise and layer kernels for Inkling-2-Mini
// (Inkling2Loop + DSpark MTP), targeting RDNA3 wave32 (gfx1101, ROCm 7.2.4).
//
// Eliminates thousands of eager PyTorch launches and hundreds of tiny rocBLAS
// calls per token across:
//   1. inkling2_block_attn_res      (120 calls/tok + optional fused RMSNorm)
//   2. inkling2_message_gate_mix    (96 calls/tok + optional fused RMSNorm, no FP32 weight dupes)
//   3. inkling2_static_sconv        (176 calls/tok, fused state + rollback history)
//   4. inkling2_dynamic_sconv       (16 calls/tok, lag-reversed + fused state/history)
//   5. inkling2_small_linear_f32    (16 calls/tok, fast M<=16 row-major weight_proj)
//   6. inkling2_l2_clip             (144 calls/tok, fused scale + L2 clip + log tau)
//   7. inkling2_markov_bias_argmax  (3..7 calls/draft, zero [B, V] intermediate tensors)

#include "inkling2_ops.hip.h"

#include <ATen/ATen.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <tuple>
#include <vector>

#include "util.h"
#include "util.cuh"
#include "rdna_wmma.hip.h"
#include "quant/exl3_dq_rdna.hip.h"
#include "../quant/hadamard_inner.cuh"

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_ops_abi() { return 1; }

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_msg_gate_fast_abi() { return 1; }

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_macro_fusions_abi() { return 1; }

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_qkv_v3_abi() { return 1; }

namespace {

enum DTypeTag : int {
    DT_F32  = 0,
    DT_F16  = 1,
    DT_BF16 = 2,
};

inline int dtype_tag(at::ScalarType st, const char* name)
{
    if (st == at::kFloat) return DT_F32;
    if (st == at::kHalf) return DT_F16;
    if (st == at::kBFloat16) return DT_BF16;
    TORCH_CHECK(false, name, ": expected float32, float16, or bfloat16");
}

inline size_t dtype_elem_size(int tag)
{
    return (tag == DT_F32) ? 4 : 2;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v)
{
    return __uint_as_float((uint32_t) v << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v)
{
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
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
    else return make_float4(
        round_to_tag<TAG>(v.x),
        round_to_tag<TAG>(v.y),
        round_to_tag<TAG>(v.z),
        round_to_tag<TAG>(v.w)
    );
}

__device__ __forceinline__ float load_scalar_f32_tag(const void* ptr, int tag, size_t idx)
{
    if (tag == DT_F32) return static_cast<const float*>(ptr)[idx];
    if (tag == DT_F16) return __half2float(static_cast<const half*>(ptr)[idx]);
    return bf16_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
}

__device__ __forceinline__ void store_scalar_f32_tag(void* ptr, int tag, size_t idx, float v)
{
    if (tag == DT_F32) static_cast<float*>(ptr)[idx] = v;
    else if (tag == DT_F16) static_cast<half*>(ptr)[idx] = __float2half_rn(v);
    else static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_rn(v);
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
    half4 h4(
        __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y)),
        __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w))
    );
    WRITE64(reinterpret_cast<half4*>(ptr) + idx4, h4);
}

__device__ __forceinline__ void store_bf16_4(uint16_t* ptr, size_t idx4, const float4& v)
{
    uint2 packed;
    packed.x = (uint32_t) f32_to_bf16_rn(v.x) | ((uint32_t) f32_to_bf16_rn(v.y) << 16);
    packed.y = (uint32_t) f32_to_bf16_rn(v.z) | ((uint32_t) f32_to_bf16_rn(v.w) << 16);
    reinterpret_cast<uint2*>(ptr)[idx4] = packed;
}

template <int TAG>
__device__ __forceinline__ void store_f4_t(void* ptr, size_t idx4, const float4& v)
{
    if constexpr (TAG == DT_F32)
    {
        static_cast<float4*>(ptr)[idx4] = v;
    }
    else if constexpr (TAG == DT_F16)
    {
        store_h4(static_cast<half*>(ptr), idx4, v);
    }
    else
    {
        store_bf16_4(static_cast<uint16_t*>(ptr), idx4, v);
    }
}

__device__ __forceinline__ void store_f4_tag(void* ptr, int tag, size_t idx4, const float4& v)
{
    if (tag == DT_F32) store_f4_t<DT_F32>(ptr, idx4, v);
    else if (tag == DT_F16) store_f4_t<DT_F16>(ptr, idx4, v);
    else store_f4_t<DT_BF16>(ptr, idx4, v);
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

__device__ __forceinline__ bool is_better_cand(float v_new, int i_new, float v_cur, int i_cur)
{
    if (i_new < 0) return false;
    if (i_cur < 0) return true;
    return (v_new > v_cur) || (v_new == v_cur && i_new < i_cur);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx)
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        float ov = __shfl_xor(val, off, 32);
        int oi = __shfl_xor(idx, off, 32);
        if (is_better_cand(ov, oi, val, idx))
        {
            val = ov;
            idx = oi;
        }
    }
}

// ============================================================================
// 1. Fused Block Attention Residual (+ optional fused trailing RMSNorm -> fp16)
// ============================================================================

constexpr int INKLING2_MAX_BLOCKS = 16;

struct Inkling2BlockPtrs {
    const void* ptr[INKLING2_MAX_BLOCKS];
    uint8_t dtype[INKLING2_MAX_BLOCKS];
};

template <int Q, bool HAS_NORM>
__global__ __launch_bounds__(256)
void inkling2_block_attn_res_kernel(
    Inkling2BlockPtrs blk,
    const float* __restrict__ query,   // (Q, H)
    const void* __restrict__ norm_w,   // optional (H,) or (Q, H)
    void* __restrict__ out,            // (N, Q, H) float or half
    int S,
    int H,
    int nw_tag,
    int nw_stride_q,
    int vec4_ok,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float smem_red[INKLING2_MAX_BLOCKS][WARPS][1 + Q];
    __shared__ float s_inv_rms[INKLING2_MAX_BLOCKS];
    __shared__ float s_logit[Q][INKLING2_MAX_BLOCKS];
    __shared__ float s_coeff[Q][INKLING2_MAX_BLOCKS];
    __shared__ float s_norm_red[WARPS];

    const float inv_H = 1.0f / (float) H;
    const float inv_sqrt_H = rsqrtf((float) H);

    // Pass 1: compute per-block sum_sq and (when S > 1) dot(block[s], query[q])
    if (vec4_ok)
    {
        const int H4 = H >> 2;
        const size_t row_off4 = (size_t) row * H4;
        for (int s = 0; s < S; ++s)
        {
            const void* bp = blk.ptr[s];
            const int btag = (int) blk.dtype[s];
            float sum_sq = 0.0f;
            float dot[Q];
            #pragma unroll
            for (int q = 0; q < Q; ++q) dot[q] = 0.0f;

            for (int c = tid; c < H4; c += THREADS)
            {
                float4 x4 = load_f4_tag(bp, btag, row_off4 + c);
                sum_sq = fmaf(x4.x, x4.x, sum_sq);
                sum_sq = fmaf(x4.y, x4.y, sum_sq);
                sum_sq = fmaf(x4.z, x4.z, sum_sq);
                sum_sq = fmaf(x4.w, x4.w, sum_sq);
                if (S > 1)
                {
                    #pragma unroll
                    for (int q = 0; q < Q; ++q)
                    {
                        float4 q4 = reinterpret_cast<const float4*>(query + (size_t) q * H)[c];
                        dot[q] = fmaf(x4.x, q4.x, dot[q]);
                        dot[q] = fmaf(x4.y, q4.y, dot[q]);
                        dot[q] = fmaf(x4.z, q4.z, dot[q]);
                        dot[q] = fmaf(x4.w, q4.w, dot[q]);
                    }
                }
            }

            sum_sq = warp_reduce_sum(sum_sq);
            if (lane == 0) smem_red[s][warp][0] = sum_sq;
            if (S > 1)
            {
                #pragma unroll
                for (int q = 0; q < Q; ++q)
                {
                    float d = warp_reduce_sum(dot[q]);
                    if (lane == 0) smem_red[s][warp][1 + q] = d;
                }
            }
        }
    }
    else
    {
        const size_t row_off = (size_t) row * H;
        for (int s = 0; s < S; ++s)
        {
            const void* bp = blk.ptr[s];
            const int btag = (int) blk.dtype[s];
            float sum_sq = 0.0f;
            float dot[Q];
            #pragma unroll
            for (int q = 0; q < Q; ++q) dot[q] = 0.0f;

            for (int c = tid; c < H; c += THREADS)
            {
                float xv = load_scalar_f32_tag(bp, btag, row_off + c);
                sum_sq = fmaf(xv, xv, sum_sq);
                if (S > 1)
                {
                    #pragma unroll
                    for (int q = 0; q < Q; ++q)
                        dot[q] = fmaf(xv, query[(size_t) q * H + c], dot[q]);
                }
            }

            sum_sq = warp_reduce_sum(sum_sq);
            if (lane == 0) smem_red[s][warp][0] = sum_sq;
            if (S > 1)
            {
                #pragma unroll
                for (int q = 0; q < Q; ++q)
                {
                    float d = warp_reduce_sum(dot[q]);
                    if (lane == 0) smem_red[s][warp][1 + q] = d;
                }
            }
        }
    }
    __syncthreads();

    // Reduce across 8 warps per block s -> inv_rms[s] and logit[q][s]
    if (tid < S)
    {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot_sq += smem_red[tid][w][0];
        float ir = rsqrtf(tot_sq * inv_H + eps);
        s_inv_rms[tid] = ir;
        if (S > 1)
        {
            #pragma unroll
            for (int q = 0; q < Q; ++q)
            {
                float tot_d = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) tot_d += smem_red[tid][w][1 + q];
                s_logit[q][tid] = tot_d * ir * inv_sqrt_H;
            }
        }
    }
    __syncthreads();

    // Softmax over s for each query q -> fused weight s_coeff[q][s] = w[q, s] * inv_rms[s]
    if (tid < Q)
    {
        if (S == 1)
        {
            s_coeff[tid][0] = s_inv_rms[0];
        }
        else
        {
            float mx = s_logit[tid][0];
            for (int s = 1; s < S; ++s) mx = fmaxf(mx, s_logit[tid][s]);
            float ex[INKLING2_MAX_BLOCKS];
            float sum_e = 0.0f;
            for (int s = 0; s < S; ++s)
            {
                ex[s] = expf(s_logit[tid][s] - mx);
                sum_e += ex[s];
            }
            float inv_e = 1.0f / sum_e;
            for (int s = 0; s < S; ++s)
                s_coeff[tid][s] = (ex[s] * inv_e) * s_inv_rms[s];
        }
    }
    __syncthreads();

    // Pass 2: weighted sum (+ optional fused trailing RMSNorm -> fp16)
    if constexpr (!HAS_NORM)
    {
        if (vec4_ok)
        {
            const int H4 = H >> 2;
            const size_t row_off4 = (size_t) row * H4;
            float4* out4 = static_cast<float4*>(out);
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 acc[Q];
                #pragma unroll
                for (int q = 0; q < Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                for (int s = 0; s < S; ++s)
                {
                    float4 x4 = load_f4_tag(blk.ptr[s], (int) blk.dtype[s], row_off4 + c);
                    #pragma unroll
                    for (int q = 0; q < Q; ++q)
                    {
                        float cf = s_coeff[q][s];
                        acc[q].x = fmaf(cf, x4.x, acc[q].x);
                        acc[q].y = fmaf(cf, x4.y, acc[q].y);
                        acc[q].z = fmaf(cf, x4.z, acc[q].z);
                        acc[q].w = fmaf(cf, x4.w, acc[q].w);
                    }
                }
                #pragma unroll
                for (int q = 0; q < Q; ++q)
                    out4[((size_t) row * Q + q) * H4 + c] = acc[q];
            }
        }
        else
        {
            const size_t row_off = (size_t) row * H;
            float* out_f = static_cast<float*>(out);
            for (int c = tid; c < H; c += THREADS)
            {
                float acc[Q];
                #pragma unroll
                for (int q = 0; q < Q; ++q) acc[q] = 0.0f;

                for (int s = 0; s < S; ++s)
                {
                    float xv = load_scalar_f32_tag(blk.ptr[s], (int) blk.dtype[s], row_off + c);
                    #pragma unroll
                    for (int q = 0; q < Q; ++q)
                        acc[q] = fmaf(s_coeff[q][s], xv, acc[q]);
                }
                #pragma unroll
                for (int q = 0; q < Q; ++q)
                    out_f[((size_t) row * Q + q) * H + c] = acc[q];
            }
        }
    }
    else
    {
        half* out_h = static_cast<half*>(out);
        if (vec4_ok)
        {
            const int H4 = H >> 2;
            const size_t row_off4 = (size_t) row * H4;
            const bool fit_regs = (H4 <= THREADS * 4);
            #pragma unroll
            for (int q = 0; q < Q; ++q)
            {
                const size_t nw_off4 = ((size_t) q * nw_stride_q) >> 2;
                if (fit_regs)
                {
                    float4 reg[4];
                    float sq = 0.0f;
                    int it = 0;
                    for (int c = tid; c < H4; c += THREADS, ++it)
                    {
                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (int s = 0; s < S; ++s)
                        {
                            float4 x4 = load_f4_tag(blk.ptr[s], (int) blk.dtype[s], row_off4 + c);
                            float cf = s_coeff[q][s];
                            acc.x = fmaf(cf, x4.x, acc.x);
                            acc.y = fmaf(cf, x4.y, acc.y);
                            acc.z = fmaf(cf, x4.z, acc.z);
                            acc.w = fmaf(cf, x4.w, acc.w);
                        }
                        reg[it] = acc;
                        sq = fmaf(acc.x, acc.x, sq);
                        sq = fmaf(acc.y, acc.y, sq);
                        sq = fmaf(acc.z, acc.z, sq);
                        sq = fmaf(acc.w, acc.w, sq);
                    }
                    sq = warp_reduce_sum(sq);
                    if (lane == 0) s_norm_red[warp] = sq;
                    __syncthreads();
                    if (warp == 0)
                    {
                        float v = (lane < WARPS) ? s_norm_red[lane] : 0.0f;
                        v += __shfl_xor(v, 4, 32);
                        v += __shfl_xor(v, 2, 32);
                        v += __shfl_xor(v, 1, 32);
                        if (lane == 0) s_norm_red[0] = rsqrtf(v * inv_H + eps);
                    }
                    __syncthreads();
                    const float rmf = s_norm_red[0];

                    it = 0;
                    for (int c = tid; c < H4; c += THREADS, ++it)
                    {
                        float4 w4 = load_f4_tag(norm_w, nw_tag, nw_off4 + c);
                        float4 o = reg[it];
                        o.x = o.x * rmf * w4.x;
                        o.y = o.y * rmf * w4.y;
                        o.z = o.z * rmf * w4.z;
                        o.w = o.w * rmf * w4.w;
                        store_h4(out_h, ((size_t) row * Q + q) * H4 + c, o);
                    }
                }
                else
                {
                    float sq = 0.0f;
                    for (int c = tid; c < H4; c += THREADS)
                    {
                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (int s = 0; s < S; ++s)
                        {
                            float4 x4 = load_f4_tag(blk.ptr[s], (int) blk.dtype[s], row_off4 + c);
                            float cf = s_coeff[q][s];
                            acc.x = fmaf(cf, x4.x, acc.x);
                            acc.y = fmaf(cf, x4.y, acc.y);
                            acc.z = fmaf(cf, x4.z, acc.z);
                            acc.w = fmaf(cf, x4.w, acc.w);
                        }
                        sq = fmaf(acc.x, acc.x, sq);
                        sq = fmaf(acc.y, acc.y, sq);
                        sq = fmaf(acc.z, acc.z, sq);
                        sq = fmaf(acc.w, acc.w, sq);
                    }
                    sq = warp_reduce_sum(sq);
                    if (lane == 0) s_norm_red[warp] = sq;
                    __syncthreads();
                    if (warp == 0)
                    {
                        float v = (lane < WARPS) ? s_norm_red[lane] : 0.0f;
                        v += __shfl_xor(v, 4, 32);
                        v += __shfl_xor(v, 2, 32);
                        v += __shfl_xor(v, 1, 32);
                        if (lane == 0) s_norm_red[0] = rsqrtf(v * inv_H + eps);
                    }
                    __syncthreads();
                    const float rmf = s_norm_red[0];

                    for (int c = tid; c < H4; c += THREADS)
                    {
                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (int s = 0; s < S; ++s)
                        {
                            float4 x4 = load_f4_tag(blk.ptr[s], (int) blk.dtype[s], row_off4 + c);
                            float cf = s_coeff[q][s];
                            acc.x = fmaf(cf, x4.x, acc.x);
                            acc.y = fmaf(cf, x4.y, acc.y);
                            acc.z = fmaf(cf, x4.z, acc.z);
                            acc.w = fmaf(cf, x4.w, acc.w);
                        }
                        float4 w4 = load_f4_tag(norm_w, nw_tag, nw_off4 + c);
                        acc.x = acc.x * rmf * w4.x;
                        acc.y = acc.y * rmf * w4.y;
                        acc.z = acc.z * rmf * w4.z;
                        acc.w = acc.w * rmf * w4.w;
                        store_h4(out_h, ((size_t) row * Q + q) * H4 + c, acc);
                    }
                }
                if constexpr (Q > 1) __syncthreads();
            }
        }
        else
        {
            const size_t row_off = (size_t) row * H;
            #pragma unroll
            for (int q = 0; q < Q; ++q)
            {
                const size_t nw_off = (size_t) q * nw_stride_q;
                float sq = 0.0f;
                for (int c = tid; c < H; c += THREADS)
                {
                    float acc = 0.0f;
                    for (int s = 0; s < S; ++s)
                        acc = fmaf(s_coeff[q][s], load_scalar_f32_tag(blk.ptr[s], (int) blk.dtype[s], row_off + c), acc);
                    sq = fmaf(acc, acc, sq);
                }
                sq = warp_reduce_sum(sq);
                if (lane == 0) s_norm_red[warp] = sq;
                __syncthreads();
                if (warp == 0)
                {
                    float v = (lane < WARPS) ? s_norm_red[lane] : 0.0f;
                    v += __shfl_xor(v, 4, 32);
                    v += __shfl_xor(v, 2, 32);
                    v += __shfl_xor(v, 1, 32);
                    if (lane == 0) s_norm_red[0] = rsqrtf(v * inv_H + eps);
                }
                __syncthreads();
                const float rmf = s_norm_red[0];

                for (int c = tid; c < H; c += THREADS)
                {
                    float acc = 0.0f;
                    for (int s = 0; s < S; ++s)
                        acc = fmaf(s_coeff[q][s], load_scalar_f32_tag(blk.ptr[s], (int) blk.dtype[s], row_off + c), acc);
                    float wv = load_scalar_f32_tag(norm_w, nw_tag, nw_off + c);
                    out_h[((size_t) row * Q + q) * H + c] = __float2half_rn(acc * rmf * wv);
                }
                if constexpr (Q > 1) __syncthreads();
            }
        }
    }
}

// ============================================================================
// 2. Fused Rank-R Cross-Pass Message Gate (+ optional trailing RMSNorm -> fp16)
// ============================================================================

__device__ __forceinline__ size_t strided_row_off(int row, int T, int64_t s0, int64_t s1)
{
    int b = row / T;
    int t = row - b * T;
    return (size_t) ((int64_t) b * s0 + (int64_t) t * s1);
}

// Phase 1 (N <= 16): fused RMSNorm(h, m) -> round to down_w dtype -> down_w @ concat -> g[N, R]
// Grid: (R, CEIL_DIVIDE(N, MAX_BN)), Block: 256. Each block reads down_w[r, :] ONCE across MAX_BN tokens.
template <int MAX_BN, int W_TAG>
__device__ __forceinline__
void msg_gate_phase1_impl(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    const void* __restrict__ down_w,   // (R, 2*H)
    float* __restrict__ g_out,         // (N, R)
    float (&smem_ss)[MAX_BN][8][2],
    float (&s_inv)[MAX_BN][2],
    float (&smem_dot)[MAX_BN][8],
    int h_tag,
    int m_tag,
    int N,
    int T,
    int H,
    int R,
    int64_t h_s0,
    int64_t h_s1,
    int64_t m_s0,
    int64_t m_s1,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int r = blockIdx.x;
    const int n0 = blockIdx.y * MAX_BN;
    const int bn = (n0 + MAX_BN <= N) ? MAX_BN : (N - n0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int H4 = H >> 2;
    const float inv_H = 1.0f / (float) H;

    if constexpr (MAX_BN == 1)
    {
        const size_t h_off4 = strided_row_off(n0, T, h_s0, h_s1) >> 2;
        const size_t m_off4 = strided_row_off(n0, T, m_s0, m_s1) >> 2;
        const size_t w_row4 = (size_t) r * (2 * H4);

        if (H4 <= THREADS * 4)
        {
            float4 h_reg[4], m_reg[4];
            float ssh = 0.0f, ssm = 0.0f;
            int it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                h_reg[it] = hv;
                m_reg[it] = mv;
                ssh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ssh))));
                ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
            }
            ssh = warp_reduce_sum(ssh);
            ssm = warp_reduce_sum(ssm);
            if (lane == 0) { smem_ss[0][warp][0] = ssh; smem_ss[0][warp][1] = ssm; }
            __syncthreads();
            if (warp == 0 && lane < 2)
            {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) tot += smem_ss[0][w][lane];
                s_inv[0][lane] = rsqrtf(tot * inv_H + eps);
            }
            __syncthreads();
            const float inv_h = s_inv[0][0];
            const float inv_m = s_inv[0][1];

            float dot = 0.0f;
            it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 hv = h_reg[it];
                hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
                hv = round_f4_to_tag<W_TAG>(hv);

                float4 mv = m_reg[it];
                mv.x *= inv_m; mv.y *= inv_m; mv.z *= inv_m; mv.w *= inv_m;
                mv = round_f4_to_tag<W_TAG>(mv);

                float4 wh = load_f4_t<W_TAG>(down_w, w_row4 + c);
                float4 wm = load_f4_t<W_TAG>(down_w, w_row4 + H4 + c);
                dot = fmaf(hv.x, wh.x, fmaf(hv.y, wh.y, fmaf(hv.z, wh.z, fmaf(hv.w, wh.w, dot))));
                dot = fmaf(mv.x, wm.x, fmaf(mv.y, wm.y, fmaf(mv.z, wm.z, fmaf(mv.w, wm.w, dot))));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) smem_dot[0][warp] = dot;
            __syncthreads();
            if (warp == 0)
            {
                float v = (lane < WARPS) ? smem_dot[0][lane] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) g_out[(size_t) n0 * R + r] = v;
            }
        }
        else
        {
            float ssh = 0.0f, ssm = 0.0f;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                ssh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ssh))));
                ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
            }
            ssh = warp_reduce_sum(ssh);
            ssm = warp_reduce_sum(ssm);
            if (lane == 0) { smem_ss[0][warp][0] = ssh; smem_ss[0][warp][1] = ssm; }
            __syncthreads();
            if (warp == 0 && lane < 2)
            {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) tot += smem_ss[0][w][lane];
                s_inv[0][lane] = rsqrtf(tot * inv_H + eps);
            }
            __syncthreads();
            const float inv_h = s_inv[0][0];
            const float inv_m = s_inv[0][1];

            float dot = 0.0f;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
                hv = round_f4_to_tag<W_TAG>(hv);

                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                mv.x *= inv_m; mv.y *= inv_m; mv.z *= inv_m; mv.w *= inv_m;
                mv = round_f4_to_tag<W_TAG>(mv);

                float4 wh = load_f4_t<W_TAG>(down_w, w_row4 + c);
                float4 wm = load_f4_t<W_TAG>(down_w, w_row4 + H4 + c);
                dot = fmaf(hv.x, wh.x, fmaf(hv.y, wh.y, fmaf(hv.z, wh.z, fmaf(hv.w, wh.w, dot))));
                dot = fmaf(mv.x, wm.x, fmaf(mv.y, wm.y, fmaf(mv.z, wm.z, fmaf(mv.w, wm.w, dot))));
            }
            dot = warp_reduce_sum(dot);
            if (lane == 0) smem_dot[0][warp] = dot;
            __syncthreads();
            if (warp == 0)
            {
                float v = (lane < WARPS) ? smem_dot[0][lane] : 0.0f;
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (lane == 0) g_out[(size_t) n0 * R + r] = v;
            }
        }
    }
    else
    {
        size_t h_off4[MAX_BN], m_off4[MAX_BN];
        for (int j = 0; j < bn; ++j)
        {
            h_off4[j] = strided_row_off(n0 + j, T, h_s0, h_s1) >> 2;
            m_off4[j] = strided_row_off(n0 + j, T, m_s0, m_s1) >> 2;
            float ssh = 0.0f, ssm = 0.0f;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4[j] + c);
                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4[j] + c);
                ssh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ssh))));
                ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
            }
            ssh = warp_reduce_sum(ssh);
            ssm = warp_reduce_sum(ssm);
            if (lane == 0) { smem_ss[j][warp][0] = ssh; smem_ss[j][warp][1] = ssm; }
        }
        __syncthreads();

        if (tid < bn)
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

        const size_t w_row4 = (size_t) r * (2 * H4);
        float acc[MAX_BN];
        #pragma unroll
        for (int j = 0; j < MAX_BN; ++j) acc[j] = 0.0f;

        for (int c = tid; c < H4; c += THREADS)
        {
            float4 wh = load_f4_t<W_TAG>(down_w, w_row4 + c);
            float4 wm = load_f4_t<W_TAG>(down_w, w_row4 + H4 + c);
            for (int j = 0; j < bn; ++j)
            {
                const float inv_h = s_inv[j][0];
                const float inv_m = s_inv[j][1];
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4[j] + c);
                hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
                hv = round_f4_to_tag<W_TAG>(hv);

                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4[j] + c);
                mv.x *= inv_m; mv.y *= inv_m; mv.z *= inv_m; mv.w *= inv_m;
                mv = round_f4_to_tag<W_TAG>(mv);

                float d = acc[j];
                d = fmaf(hv.x, wh.x, fmaf(hv.y, wh.y, fmaf(hv.z, wh.z, fmaf(hv.w, wh.w, d))));
                d = fmaf(mv.x, wm.x, fmaf(mv.y, wm.y, fmaf(mv.z, wm.z, fmaf(mv.w, wm.w, d))));
                acc[j] = d;
            }
        }

        for (int j = 0; j < bn; ++j)
        {
            float d = warp_reduce_sum(acc[j]);
            if (lane == 0) smem_dot[j][warp] = d;
        }
        __syncthreads();

        if (tid < bn)
        {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += smem_dot[tid][w];
            g_out[(size_t) (n0 + tid) * R + r] = tot;
        }
    }
}

template <int MAX_BN, int W_TAG>
__global__ __launch_bounds__(256)
void inkling2_msg_gate_phase1_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    const void* __restrict__ down_w,
    float* __restrict__ g_out,
    int h_tag,
    int m_tag,
    int N,
    int T,
    int H,
    int R,
    int64_t h_s0,
    int64_t h_s1,
    int64_t m_s0,
    int64_t m_s1,
    float eps
)
{
    __shared__ float smem_ss[MAX_BN][8][2];
    __shared__ float s_inv[MAX_BN][2];
    __shared__ float smem_dot[MAX_BN][8];
    msg_gate_phase1_impl<MAX_BN, W_TAG>(
        h_ptr, m_ptr, down_w, g_out, smem_ss, s_inv, smem_dot,
        h_tag, m_tag, N, T, H, R, h_s0, h_s1, m_s0, m_s1, eps
    );
}

struct MsgGateQkvP1Args {
    const void* h_ptr[3];
    const void* m_ptr[3];
    const void* down_w[3];
    int h_tag[3];
    int m_tag[3];
    int64_t h_s0[3];
    int64_t h_s1[3];
    int64_t m_s0[3];
    int64_t m_s1[3];
};

template <int MAX_BN, int W_TAG>
__global__ __launch_bounds__(256)
void inkling2_msg_gate_qkv_phase1_kernel(
    MsgGateQkvP1Args args,
    float* __restrict__ g_out,   // (3, N, R)
    int N,
    int T,
    int H,
    int R,
    float eps
)
{
    const int br = blockIdx.z;
    __shared__ float smem_ss[MAX_BN][8][2];
    __shared__ float s_inv[MAX_BN][2];
    __shared__ float smem_dot[MAX_BN][8];
    msg_gate_phase1_impl<MAX_BN, W_TAG>(
        args.h_ptr[br], args.m_ptr[br], args.down_w[br],
        g_out + (size_t) br * N * R,
        smem_ss, s_inv, smem_dot,
        args.h_tag[br], args.m_tag[br], N, T, H, R,
        args.h_s0[br], args.h_s1[br], args.m_s0[br], args.m_s1[br], eps
    );
}

// Prefill Phase 1 helper (N > 16): fused RMSNorm(h, m) -> concat [nh, nm] in down_w.dtype
__global__ __launch_bounds__(256)
void inkling2_msg_gate_prep_cat_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    void* __restrict__ cat_out,       // (N, 2*H) in out_tag
    int h_tag,
    int m_tag,
    int out_tag,
    int T,
    int H,
    int64_t h_s0,
    int64_t h_s1,
    int64_t m_s0,
    int64_t m_s1,
    int vec4_ok,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float smem[WARPS][2];
    __shared__ float s_inv[2];

    const float inv_H = 1.0f / (float) H;

    if (vec4_ok)
    {
        const int H4 = H >> 2;
        const size_t h_off4 = strided_row_off(row, T, h_s0, h_s1) >> 2;
        const size_t m_off4 = strided_row_off(row, T, m_s0, m_s1) >> 2;
        const size_t c_off4 = (size_t) row * (2 * H4);

        if (H4 <= THREADS * 4)
        {
            float4 h_reg[4], m_reg[4];
            float ssh = 0.0f, ssm = 0.0f;
            int it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                h_reg[it] = hv;
                m_reg[it] = mv;
                ssh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ssh))));
                ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
            }
            ssh = warp_reduce_sum(ssh);
            ssm = warp_reduce_sum(ssm);
            if (lane == 0) { smem[warp][0] = ssh; smem[warp][1] = ssm; }
            __syncthreads();

            if (warp == 0 && lane < 2)
            {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) tot += smem[w][lane];
                s_inv[lane] = rsqrtf(tot * inv_H + eps);
            }
            __syncthreads();

            const float inv_h = s_inv[0];
            const float inv_m = s_inv[1];
            it = 0;
            for (int c = tid; c < H4; c += THREADS, ++it)
            {
                float4 hv = h_reg[it];
                hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
                float4 mv = m_reg[it];
                mv.x *= inv_m; mv.y *= inv_m; mv.z *= inv_m; mv.w *= inv_m;
                store_f4_tag(cat_out, out_tag, c_off4 + c, hv);
                store_f4_tag(cat_out, out_tag, c_off4 + H4 + c, mv);
            }
        }
        else
        {
            float ssh = 0.0f, ssm = 0.0f;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                ssh = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, ssh))));
                ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
            }
            ssh = warp_reduce_sum(ssh);
            ssm = warp_reduce_sum(ssm);
            if (lane == 0) { smem[warp][0] = ssh; smem[warp][1] = ssm; }
            __syncthreads();

            if (warp == 0 && lane < 2)
            {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) tot += smem[w][lane];
                s_inv[lane] = rsqrtf(tot * inv_H + eps);
            }
            __syncthreads();

            const float inv_h = s_inv[0];
            const float inv_m = s_inv[1];
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 hv = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
                float4 mv = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                mv.x *= inv_m; mv.y *= inv_m; mv.z *= inv_m; mv.w *= inv_m;
                store_f4_tag(cat_out, out_tag, c_off4 + c, hv);
                store_f4_tag(cat_out, out_tag, c_off4 + H4 + c, mv);
            }
        }
    }
    else
    {
        const size_t h_off = strided_row_off(row, T, h_s0, h_s1);
        const size_t m_off = strided_row_off(row, T, m_s0, m_s1);
        const size_t c_off = (size_t) row * (2 * H);

        float ssh = 0.0f, ssm = 0.0f;
        for (int c = tid; c < H; c += THREADS)
        {
            float hv = load_scalar_f32_tag(h_ptr, h_tag, h_off + c);
            float mv = load_scalar_f32_tag(m_ptr, m_tag, m_off + c);
            ssh = fmaf(hv, hv, ssh);
            ssm = fmaf(mv, mv, ssm);
        }
        ssh = warp_reduce_sum(ssh);
        ssm = warp_reduce_sum(ssm);
        if (lane == 0) { smem[warp][0] = ssh; smem[warp][1] = ssm; }
        __syncthreads();

        if (warp == 0 && lane < 2)
        {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += smem[w][lane];
            s_inv[lane] = rsqrtf(tot * inv_H + eps);
        }
        __syncthreads();

        const float inv_h = s_inv[0];
        const float inv_m = s_inv[1];
        for (int c = tid; c < H; c += THREADS)
        {
            float hv = load_scalar_f32_tag(h_ptr, h_tag, h_off + c) * inv_h;
            float mv = load_scalar_f32_tag(m_ptr, m_tag, m_off + c) * inv_m;
            store_scalar_f32_tag(cat_out, out_tag, c_off + c, hv);
            store_scalar_f32_tag(cat_out, out_tag, c_off + H + c, mv);
        }
    }
}

// Prefill Phase 2 fused epilogue (N > 16):
//   fg = tanh(fg_pre), gg = tanh(gg_pre)
//   mixed = (1 - fg) * h + gg * m
//   if HAS_NORM: out_f16 = rmsnorm(mixed, eps) * norm_w (ZERO out_f32 round-trip!)
//   else:        out_f32 = mixed
template <bool HAS_NORM, int PRE_TAG>
__global__ __launch_bounds__(256)
void inkling2_msg_gate_epilogue_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    const void* __restrict__ fg_ptr,
    const void* __restrict__ gg_ptr,
    const void* __restrict__ norm_w,
    void* __restrict__ out_ptr,
    int h_tag,
    int m_tag,
    int nw_tag,
    int T,
    int H,
    int64_t fg_row_stride,
    int64_t h_s0,
    int64_t h_s1,
    int64_t m_s0,
    int64_t m_s1,
    int vec4_ok,
    float eps
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_H = 1.0f / (float) H;

    __shared__ float s_red[WARPS];

    if (vec4_ok)
    {
        const int H4 = H >> 2;
        const size_t h_off4 = strided_row_off(row, T, h_s0, h_s1) >> 2;
        const size_t m_off4 = strided_row_off(row, T, m_s0, m_s1) >> 2;
        const size_t fg_off4 = ((size_t) row * (size_t) fg_row_stride) >> 2;
        const size_t out_off4 = (size_t) row * H4;

        if constexpr (!HAS_NORM)
        {
            float4* out4 = static_cast<float4*>(out_ptr) + out_off4;
            for (int c = tid; c < H4; c += THREADS)
            {
                float4 f4 = load_f4_t<PRE_TAG>(fg_ptr, fg_off4 + c);
                float4 g4 = load_f4_t<PRE_TAG>(gg_ptr, fg_off4 + c);
                float4 h4 = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                float4 m4 = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                float4 o4;
                o4.x = fmaf(1.0f - tanhf(f4.x), h4.x, tanhf(g4.x) * m4.x);
                o4.y = fmaf(1.0f - tanhf(f4.y), h4.y, tanhf(g4.y) * m4.y);
                o4.z = fmaf(1.0f - tanhf(f4.z), h4.z, tanhf(g4.z) * m4.z);
                o4.w = fmaf(1.0f - tanhf(f4.w), h4.w, tanhf(g4.w) * m4.w);
                out4[c] = o4;
            }
        }
        else
        {
            half* out_h = static_cast<half*>(out_ptr);
            if (H4 <= THREADS * 4)
            {
                float4 reg[4];
                float sq = 0.0f;
                int it = 0;
                for (int c = tid; c < H4; c += THREADS, ++it)
                {
                    float4 f4 = load_f4_t<PRE_TAG>(fg_ptr, fg_off4 + c);
                    float4 g4 = load_f4_t<PRE_TAG>(gg_ptr, fg_off4 + c);
                    float4 h4 = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                    float4 m4 = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                    float4 o4;
                    o4.x = fmaf(1.0f - tanhf(f4.x), h4.x, tanhf(g4.x) * m4.x);
                    o4.y = fmaf(1.0f - tanhf(f4.y), h4.y, tanhf(g4.y) * m4.y);
                    o4.z = fmaf(1.0f - tanhf(f4.z), h4.z, tanhf(g4.z) * m4.z);
                    o4.w = fmaf(1.0f - tanhf(f4.w), h4.w, tanhf(g4.w) * m4.w);
                    reg[it] = o4;
                    sq = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, fmaf(o4.w, o4.w, sq))));
                }
                sq = warp_reduce_sum(sq);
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
                const float rmf = s_red[0];

                it = 0;
                for (int c = tid; c < H4; c += THREADS, ++it)
                {
                    float4 w4 = load_f4_tag(norm_w, nw_tag, c);
                    float4 o = reg[it];
                    o.x = o.x * rmf * w4.x;
                    o.y = o.y * rmf * w4.y;
                    o.z = o.z * rmf * w4.z;
                    o.w = o.w * rmf * w4.w;
                    store_h4(out_h, out_off4 + c, o);
                }
            }
            else
            {
                float sq = 0.0f;
                for (int c = tid; c < H4; c += THREADS)
                {
                    float4 f4 = load_f4_t<PRE_TAG>(fg_ptr, fg_off4 + c);
                    float4 g4 = load_f4_t<PRE_TAG>(gg_ptr, fg_off4 + c);
                    float4 h4 = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                    float4 m4 = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                    float4 o4;
                    o4.x = fmaf(1.0f - tanhf(f4.x), h4.x, tanhf(g4.x) * m4.x);
                    o4.y = fmaf(1.0f - tanhf(f4.y), h4.y, tanhf(g4.y) * m4.y);
                    o4.z = fmaf(1.0f - tanhf(f4.z), h4.z, tanhf(g4.z) * m4.z);
                    o4.w = fmaf(1.0f - tanhf(f4.w), h4.w, tanhf(g4.w) * m4.w);
                    sq = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, fmaf(o4.w, o4.w, sq))));
                }
                sq = warp_reduce_sum(sq);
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
                const float rmf = s_red[0];

                for (int c = tid; c < H4; c += THREADS)
                {
                    float4 f4 = load_f4_t<PRE_TAG>(fg_ptr, fg_off4 + c);
                    float4 g4 = load_f4_t<PRE_TAG>(gg_ptr, fg_off4 + c);
                    float4 h4 = load_f4_tag(h_ptr, h_tag, h_off4 + c);
                    float4 m4 = load_f4_tag(m_ptr, m_tag, m_off4 + c);
                    float4 w4 = load_f4_tag(norm_w, nw_tag, c);
                    float4 o4;
                    o4.x = fmaf(1.0f - tanhf(f4.x), h4.x, tanhf(g4.x) * m4.x) * rmf * w4.x;
                    o4.y = fmaf(1.0f - tanhf(f4.y), h4.y, tanhf(g4.y) * m4.y) * rmf * w4.y;
                    o4.z = fmaf(1.0f - tanhf(f4.z), h4.z, tanhf(g4.z) * m4.z) * rmf * w4.z;
                    o4.w = fmaf(1.0f - tanhf(f4.w), h4.w, tanhf(g4.w) * m4.w) * rmf * w4.w;
                    store_h4(out_h, out_off4 + c, o4);
                }
            }
        }
    }
    else
    {
        const size_t h_off = strided_row_off(row, T, h_s0, h_s1);
        const size_t m_off = strided_row_off(row, T, m_s0, m_s1);
        const size_t fg_off = (size_t) row * (size_t) fg_row_stride;
        const size_t out_off = (size_t) row * H;

        if constexpr (!HAS_NORM)
        {
            float* out_f = static_cast<float*>(out_ptr);
            for (int c = tid; c < H; c += THREADS)
            {
                float fv = load_scalar_f32_tag(fg_ptr, PRE_TAG, fg_off + c);
                float gv = load_scalar_f32_tag(gg_ptr, PRE_TAG, fg_off + c);
                float hv = load_scalar_f32_tag(h_ptr, h_tag, h_off + c);
                float mv = load_scalar_f32_tag(m_ptr, m_tag, m_off + c);
                out_f[out_off + c] = fmaf(1.0f - tanhf(fv), hv, tanhf(gv) * mv);
            }
        }
        else
        {
            half* out_h = static_cast<half*>(out_ptr);
            float sq = 0.0f;
            for (int c = tid; c < H; c += THREADS)
            {
                float fv = load_scalar_f32_tag(fg_ptr, PRE_TAG, fg_off + c);
                float gv = load_scalar_f32_tag(gg_ptr, PRE_TAG, fg_off + c);
                float hv = load_scalar_f32_tag(h_ptr, h_tag, h_off + c);
                float mv = load_scalar_f32_tag(m_ptr, m_tag, m_off + c);
                float ov = fmaf(1.0f - tanhf(fv), hv, tanhf(gv) * mv);
                sq = fmaf(ov, ov, sq);
            }
            sq = warp_reduce_sum(sq);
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
            const float rmf = s_red[0];

            for (int c = tid; c < H; c += THREADS)
            {
                float fv = load_scalar_f32_tag(fg_ptr, PRE_TAG, fg_off + c);
                float gv = load_scalar_f32_tag(gg_ptr, PRE_TAG, fg_off + c);
                float hv = load_scalar_f32_tag(h_ptr, h_tag, h_off + c);
                float mv = load_scalar_f32_tag(m_ptr, m_tag, m_off + c);
                float wv = load_scalar_f32_tag(norm_w, nw_tag, c);
                float ov = fmaf(1.0f - tanhf(fv), hv, tanhf(gv) * mv);
                out_h[out_off + c] = __float2half_rn(ov * rmf * wv);
            }
        }
    }
}

// Phase 2 (all N >= 1): fg = tanh(forget_w @ g), gg = tanh(gain_w @ g), out = (1-fg)*h + gg*m
// 8 threads per channel -> 32 channels per 256-thread block.
// Coalesced 128-byte uint4 reads of forget_w[h_idx, :] and gain_w[h_idx, :] ONCE per MAX_BN tokens.
template <int MAX_BN, int W_TAG>
__device__ __forceinline__
void msg_gate_phase2_impl(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    const float* __restrict__ g_ptr,      // (N, R)
    const void* __restrict__ forget_w,    // (H, R)
    const void* __restrict__ gain_w,      // (H, R)
    float* __restrict__ out_f32,          // (N, H)
    float (&s_g)[MAX_BN][256],
    int h_tag,
    int m_tag,
    int N,
    int T,
    int H,
    int R,
    int vec8_ok,
    int64_t h_s0,
    int64_t h_s1,
    int64_t m_s0,
    int64_t m_s1
)
{
    constexpr int THREADS = 256;
    const int n0 = blockIdx.y * MAX_BN;
    const int bn = (n0 + MAX_BN <= N) ? MAX_BN : (N - n0);
    const int tid = threadIdx.x;
    const int ch_local = tid >> 3;   // 0..31
    const int lane8 = tid & 7;       // 0..7
    const int h_idx = blockIdx.x * 32 + ch_local;

    const bool use_smem_g = (R <= 256);
    if (use_smem_g)
    {
        for (int idx = tid; idx < bn * R; idx += THREADS)
        {
            int j = idx / R;
            int k = idx - j * R;
            s_g[j][k] = g_ptr[(size_t) (n0 + j) * R + k];
        }
        __syncthreads();
    }

    if (h_idx >= H) return;

    float fg_acc[MAX_BN];
    float gg_acc[MAX_BN];
    #pragma unroll
    for (int j = 0; j < MAX_BN; ++j) { fg_acc[j] = 0.0f; gg_acc[j] = 0.0f; }

    if (vec8_ok && use_smem_g)
    {
        const int R8 = R >> 3;
        const size_t w_base8 = (size_t) h_idx * R8;
        for (int k8 = lane8; k8 < R8; k8 += 8)
        {
            float fw[8], gw[8];
            load_f8_t<W_TAG>(forget_w, w_base8 + k8, fw);
            load_f8_t<W_TAG>(gain_w, w_base8 + k8, gw);
            const int k = k8 << 3;
            for (int j = 0; j < bn; ++j)
            {
                const float* gj = &s_g[j][k];
                float f = fg_acc[j];
                float g = gg_acc[j];
                #pragma unroll
                for (int u = 0; u < 8; ++u)
                {
                    float gv = gj[u];
                    f = fmaf(fw[u], gv, f);
                    g = fmaf(gw[u], gv, g);
                }
                fg_acc[j] = f;
                gg_acc[j] = g;
            }
        }
    }
    else
    {
        const size_t w_base = (size_t) h_idx * R;
        for (int k = lane8; k < R; k += 8)
        {
            float fw = load_scalar_f32_tag(forget_w, W_TAG, w_base + k);
            float gw = load_scalar_f32_tag(gain_w, W_TAG, w_base + k);
            for (int j = 0; j < bn; ++j)
            {
                float gv = use_smem_g ? s_g[j][k] : g_ptr[(size_t) (n0 + j) * R + k];
                fg_acc[j] = fmaf(fw, gv, fg_acc[j]);
                gg_acc[j] = fmaf(gw, gv, gg_acc[j]);
            }
        }
    }

    for (int j = 0; j < bn; ++j)
    {
        float f = subwarp8_reduce_sum(fg_acc[j]);
        float g = subwarp8_reduce_sum(gg_acc[j]);
        if (lane8 == 0)
        {
            float fg = tanhf(f);
            float gg = tanhf(g);
            const int row = n0 + j;
            float hv = load_scalar_f32_tag(h_ptr, h_tag, strided_row_off(row, T, h_s0, h_s1) + h_idx);
            float mv = load_scalar_f32_tag(m_ptr, m_tag, strided_row_off(row, T, m_s0, m_s1) + h_idx);
            out_f32[(size_t) row * H + h_idx] = fmaf(1.0f - fg, hv, gg * mv);
        }
    }
}

template <int MAX_BN, int W_TAG>
__global__ __launch_bounds__(256)
void inkling2_msg_gate_phase2_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ m_ptr,
    const float* __restrict__ g_ptr,
    const void* __restrict__ forget_w,
    const void* __restrict__ gain_w,
    float* __restrict__ out_f32,
    int h_tag,
    int m_tag,
    int N,
    int T,
    int H,
    int R,
    int vec8_ok,
    int64_t h_s0,
    int64_t h_s1,
    int64_t m_s0,
    int64_t m_s1
)
{
    __shared__ float s_g[MAX_BN][256];
    msg_gate_phase2_impl<MAX_BN, W_TAG>(
        h_ptr, m_ptr, g_ptr, forget_w, gain_w, out_f32, s_g,
        h_tag, m_tag, N, T, H, R, vec8_ok, h_s0, h_s1, m_s0, m_s1
    );
}

struct MsgGateQkvP2Args {
    const void* h_ptr[3];
    const void* m_ptr[3];
    const void* forget_w[3];
    const void* gain_w[3];
    float* out_f32[3];
    int h_tag[3];
    int m_tag[3];
    int64_t h_s0[3];
    int64_t h_s1[3];
    int64_t m_s0[3];
    int64_t m_s1[3];
};

template <int MAX_BN, int W_TAG>
__global__ __launch_bounds__(256)
void inkling2_msg_gate_qkv_phase2_kernel(
    MsgGateQkvP2Args args,
    const float* __restrict__ g_ptr,   // (3, N, R)
    int N,
    int T,
    int H,
    int R,
    int vec8_ok
)
{
    const int br = blockIdx.z;
    __shared__ float s_g[MAX_BN][256];
    msg_gate_phase2_impl<MAX_BN, W_TAG>(
        args.h_ptr[br], args.m_ptr[br], g_ptr + (size_t) br * N * R,
        args.forget_w[br], args.gain_w[br], args.out_f32[br], s_g,
        args.h_tag[br], args.m_tag[br], N, T, H, R, vec8_ok,
        args.h_s0[br], args.h_s1[br], args.m_s0[br], args.m_s1[br]
    );
}

// Self-contained trailing RMSNorm (fp32 -> fp16, supports fp16/bf16/fp32 norm_w)
__device__ __forceinline__
void rmsnorm_f32_to_f16_impl(
    const float* __restrict__ x,
    const void* __restrict__ w,
    half* __restrict__ y,
    float* s_red,
    int row,
    int H,
    int nw_tag,
    int vec4_ok,
    float eps
)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    const float inv_H = 1.0f / (float) H;

    if (vec4_ok)
    {
        const int H4 = H >> 2;
        const size_t off4 = (size_t) row * H4;
        const float4* x4_ptr = reinterpret_cast<const float4*>(x) + off4;
        if (H4 <= (int) blockDim.x)
        {
            float4 x4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sq = 0.0f;
            if (tid < H4)
            {
                x4 = x4_ptr[tid];
                sq = fmaf(x4.x, x4.x, fmaf(x4.y, x4.y, fmaf(x4.z, x4.z, x4.w * x4.w)));
            }
            sq = warp_reduce_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0)
            {
                float v = (lane < num_warps) ? s_red[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) s_red[0] = rsqrtf(v * inv_H + eps);
            }
            __syncthreads();
            if (tid < H4)
            {
                const float rmf = s_red[0];
                float4 w4 = load_f4_tag(w, nw_tag, tid);
                x4.x = x4.x * rmf * w4.x;
                x4.y = x4.y * rmf * w4.y;
                x4.z = x4.z * rmf * w4.z;
                x4.w = x4.w * rmf * w4.w;
                store_h4(y, off4 + tid, x4);
            }
        }
        else
        {
            float sq = 0.0f;
            for (int c = tid; c < H4; c += blockDim.x)
            {
                float4 x4 = x4_ptr[c];
                sq = fmaf(x4.x, x4.x, fmaf(x4.y, x4.y, fmaf(x4.z, x4.z, fmaf(x4.w, x4.w, sq))));
            }
            sq = warp_reduce_sum(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0)
            {
                float v = (lane < num_warps) ? s_red[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) s_red[0] = rsqrtf(v * inv_H + eps);
            }
            __syncthreads();
            const float rmf = s_red[0];
            for (int c = tid; c < H4; c += blockDim.x)
            {
                float4 x4 = x4_ptr[c];
                float4 w4 = load_f4_tag(w, nw_tag, c);
                x4.x = x4.x * rmf * w4.x;
                x4.y = x4.y * rmf * w4.y;
                x4.z = x4.z * rmf * w4.z;
                x4.w = x4.w * rmf * w4.w;
                store_h4(y, off4 + c, x4);
            }
        }
    }
    else
    {
        const size_t off = (size_t) row * H;
        float sq = 0.0f;
        for (int c = tid; c < H; c += blockDim.x)
        {
            float xv = x[off + c];
            sq = fmaf(xv, xv, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0)
        {
            float v = (lane < num_warps) ? s_red[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) s_red[0] = rsqrtf(v * inv_H + eps);
        }
        __syncthreads();
        const float rmf = s_red[0];
        for (int c = tid; c < H; c += blockDim.x)
        {
            float xv = x[off + c];
            float wv = load_scalar_f32_tag(w, nw_tag, c);
            y[off + c] = __float2half_rn(xv * rmf * wv);
        }
    }
}

__global__ __launch_bounds__(1024)
void inkling2_rmsnorm_f32_to_f16_kernel(
    const float* __restrict__ x,
    const void* __restrict__ w,
    half* __restrict__ y,
    int H,
    int nw_tag,
    int vec4_ok,
    float eps
)
{
    __shared__ float s_red[32];
    rmsnorm_f32_to_f16_impl(x, w, y, s_red, blockIdx.x, H, nw_tag, vec4_ok, eps);
}

struct MsgGateQkvNormArgs {
    const float* x_ptr[3];
    const void* w_ptr[3];
    half* y_ptr[3];
};

__global__ __launch_bounds__(1024)
void inkling2_rmsnorm_qkv_f32_to_f16_kernel(
    MsgGateQkvNormArgs args,
    int H,
    int nw_tag,
    int vec4_ok,
    float eps
)
{
    const int br = blockIdx.y;
    __shared__ float s_red[32];
    rmsnorm_f32_to_f16_impl(
        args.x_ptr[br], args.w_ptr[br], args.y_ptr[br],
        s_red, blockIdx.x, H, nw_tag, vec4_ok, eps
    );
}

// ============================================================================
// 3 & 4. Fused Static & Dynamic Causal Short Convolution (k <= 8)
// ============================================================================

constexpr int SCONV_MAX_K = 8;

__device__ __forceinline__ int64_t load_slot(const void* slots, int slots_i64, int b)
{
    return slots_i64 ? static_cast<const int64_t*>(slots)[b]
                     : (int64_t) static_cast<const int32_t*>(slots)[b];
}

// Single-launch fused static sconv for T <= 32 (decode T=1, verify T=2..8)
__global__ __launch_bounds__(64)
void inkling2_static_sconv_fused_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ weight_c_k,
    float* __restrict__ conv_buf,
    const void* __restrict__ slots,
    const void* __restrict__ res_ptr,
    void* __restrict__ out_ptr,
    int x_tag,
    int res_tag,
    int out_fp16,
    int slots_i64,
    int B,
    int T,
    int C,
    int K,
    int hist_len,
    int save_history,
    float inv_scale
)
{
    const int c = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const int state_len = K - 1;
    float w[SCONV_MAX_K];
    for (int j = 0; j < K; ++j)
        w[j] = weight_c_k[(size_t) c * K + j];

    float win[SCONV_MAX_K];
    size_t buf_base = 0;
    const bool has_buf = (conv_buf != nullptr && slots != nullptr);
    const bool do_hist = has_buf && save_history && (T > 1) && (hist_len >= state_len + T - 1);
    const int hist_start = do_hist ? (hist_len - (state_len + T - 1)) : 0;

    if (has_buf)
    {
        int64_t slot = load_slot(slots, slots_i64, b);
        buf_base = ((size_t) slot * C + c) * hist_len;
        for (int j = 0; j < state_len; ++j)
            win[j] = conv_buf[buf_base + j];
    }
    else
    {
        for (int j = 0; j < state_len; ++j)
            win[j] = 0.0f;
    }

    if (do_hist)
    {
        for (int j = 1; j < state_len; ++j)
        {
            int pos = hist_start + (j - 1);
            if (pos >= state_len) conv_buf[buf_base + pos] = win[j];
        }
    }

    for (int t = 0; t < T; ++t)
    {
        const size_t x_idx = ((size_t) b * T + t) * C + c;
        float xt = load_scalar_f32_tag(x_ptr, x_tag, x_idx);
        win[state_len] = xt;

        float acc = 0.0f;
        for (int j = 0; j < K; ++j)
            acc = fmaf(win[j], w[j], acc);

        float y = (acc + xt) * inv_scale;
        if (res_ptr != nullptr)
            y += load_scalar_f32_tag(res_ptr, res_tag, x_idx);
        if (out_fp16) static_cast<half*>(out_ptr)[x_idx] = __float2half_rn(y);
        else static_cast<float*>(out_ptr)[x_idx] = y;

        if (do_hist)
        {
            int pos = hist_start + (state_len - 1) + t;
            if (pos >= state_len) conv_buf[buf_base + pos] = xt;
        }

        for (int j = 0; j < state_len; ++j)
            win[j] = win[j + 1];
    }

    if (has_buf)
    {
        for (int j = 0; j < state_len; ++j)
            conv_buf[buf_base + j] = win[j];
    }
}

// Parallel-in-T static sconv compute kernel for T > 32 (prefill; read-only on conv_buf)
__global__ __launch_bounds__(64)
void inkling2_static_sconv_tiled_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ weight_c_k,
    const float* __restrict__ conv_buf,
    const void* __restrict__ slots,
    const void* __restrict__ res_ptr,
    void* __restrict__ out_ptr,
    int x_tag,
    int res_tag,
    int out_fp16,
    int slots_i64,
    int B,
    int T,
    int C,
    int K,
    int hist_len,
    float inv_scale
)
{
    constexpr int TILE_T = 16;
    const int c = blockIdx.x * 64 + threadIdx.x;
    const int t0 = blockIdx.y * TILE_T;
    const int b = blockIdx.z;
    if (c >= C || b >= B || t0 >= T) return;

    const int state_len = K - 1;
    float w[SCONV_MAX_K];
    for (int j = 0; j < K; ++j)
        w[j] = weight_c_k[(size_t) c * K + j];

    const bool has_buf = (conv_buf != nullptr && slots != nullptr);
    size_t buf_base = 0;
    if (has_buf && t0 < state_len)
    {
        int64_t slot = load_slot(slots, slots_i64, b);
        buf_base = ((size_t) slot * C + c) * hist_len;
    }

    float win[SCONV_MAX_K];
    for (int j = 0; j < state_len; ++j)
    {
        int src_t = t0 - state_len + j;
        if (src_t >= 0)
            win[j] = load_scalar_f32_tag(x_ptr, x_tag, ((size_t) b * T + src_t) * C + c);
        else if (has_buf)
            win[j] = conv_buf[buf_base + (state_len + src_t)];
        else
            win[j] = 0.0f;
    }

    const int t1 = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;
    for (int t = t0; t < t1; ++t)
    {
        const size_t x_idx = ((size_t) b * T + t) * C + c;
        float xt = load_scalar_f32_tag(x_ptr, x_tag, x_idx);
        win[state_len] = xt;

        float acc = 0.0f;
        for (int j = 0; j < K; ++j)
            acc = fmaf(win[j], w[j], acc);

        float y = (acc + xt) * inv_scale;
        if (res_ptr != nullptr)
            y += load_scalar_f32_tag(res_ptr, res_tag, x_idx);
        if (out_fp16) static_cast<half*>(out_ptr)[x_idx] = __float2half_rn(y);
        else static_cast<float*>(out_ptr)[x_idx] = y;

        for (int j = 0; j < state_len; ++j)
            win[j] = win[j + 1];
    }
}

// Fused local K/V static sconv + K L2-clip + V unweighted RMSNorm -> (K_f16, V_f16)
// Single launch for T <= 32: 1 wave32 per (is_v, kv_head, batch).
// Supports strided (B, T, C) inputs (stride(-1) == 1) for zero-copy batched QKV slices.
template <int MAX_E, int MAX_K>
__global__ __launch_bounds__(32)
void inkling2_local_kv_sconv_norm_fused_kernel(
    const void* __restrict__ k_ptr,
    const void* __restrict__ v_ptr,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    float* __restrict__ conv_k,
    float* __restrict__ conv_v,
    const void* __restrict__ slots,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int k_tag,
    int v_tag,
    int slots_i64,
    int B,
    int T,
    int num_kv_heads,
    int head_dim,
    int K,
    int hist_len_k,
    int hist_len_v,
    int save_history,
    float inv_scale,
    float qk_l2_clip,
    float rms_eps,
    int64_t k_s0,
    int64_t k_s1,
    int64_t v_s0,
    int64_t v_s1
)
{
    const int lane = threadIdx.x;  // 0..31
    const int h_idx = blockIdx.x;  // 0 .. 2*num_kv_heads - 1
    const int b = blockIdx.y;
    if (b >= B || h_idx >= num_kv_heads * 2) return;

    const bool is_v = (h_idx >= num_kv_heads);
    const int h = is_v ? (h_idx - num_kv_heads) : h_idx;
    const int C = num_kv_heads * head_dim;
    const int c_head = h * head_dim;
    const int state_len = K - 1;
    const float inv_D = 1.0f / (float) head_dim;

    const void* x_ptr = is_v ? v_ptr : k_ptr;
    const int x_tag = is_v ? v_tag : k_tag;
    const int64_t x_s0 = is_v ? v_s0 : k_s0;
    const int64_t x_s1 = is_v ? v_s1 : k_s1;
    const float* w_ptr = is_v ? v_w : k_w;
    float* conv_buf = is_v ? conv_v : conv_k;
    const int hist_len = is_v ? hist_len_v : hist_len_k;
    half* out_ptr = is_v ? v_out : k_out;

    const bool has_buf = (conv_buf != nullptr && slots != nullptr);
    const bool do_hist = has_buf && save_history && (T > 1) && (hist_len >= state_len + T - 1);
    const int hist_start = do_hist ? (hist_len - (state_len + T - 1)) : 0;
    const size_t slot_c_base = has_buf ? ((size_t) load_slot(slots, slots_i64, b) * C + c_head) : 0;

    float w[MAX_E][MAX_K];
    float win[MAX_E][MAX_K];

    #pragma unroll
    for (int e = 0; e < MAX_E; ++e)
    {
        const int d = lane + (e << 5);
        if (d < head_dim)
        {
            const int c = c_head + d;
            for (int j = 0; j < K; ++j)
                w[e][j] = w_ptr[(size_t) c * K + j];
            if (has_buf)
            {
                const size_t buf_base = (slot_c_base + d) * hist_len;
                for (int j = 0; j < state_len; ++j)
                    win[e][j] = conv_buf[buf_base + j];
                if (do_hist)
                {
                    for (int j = 1; j < state_len; ++j)
                    {
                        int pos = hist_start + (j - 1);
                        if (pos >= state_len) conv_buf[buf_base + pos] = win[e][j];
                    }
                }
            }
            else
            {
                for (int j = 0; j < state_len; ++j)
                    win[e][j] = 0.0f;
            }
        }
    }

    for (int t = 0; t < T; ++t)
    {
        const size_t in_base = (size_t)((int64_t) b * x_s0 + (int64_t) t * x_s1) + c_head;
        const size_t out_base = ((size_t) b * T + t) * C + c_head;
        float y_val[MAX_E];
        float sq = 0.0f;

        #pragma unroll
        for (int e = 0; e < MAX_E; ++e)
        {
            const int d = lane + (e << 5);
            if (d < head_dim)
            {
                float xt = load_scalar_f32_tag(x_ptr, x_tag, in_base + d);
                win[e][state_len] = xt;
                float acc = 0.0f;
                for (int j = 0; j < K; ++j)
                    acc = fmaf(win[e][j], w[e][j], acc);
                float y = (acc + xt) * inv_scale;
                y_val[e] = y;
                sq = fmaf(y, y, sq);

                if (do_hist)
                {
                    int pos = hist_start + (state_len - 1) + t;
                    if (pos >= state_len)
                        conv_buf[(slot_c_base + d) * hist_len + pos] = xt;
                }
                for (int j = 0; j < state_len; ++j)
                    win[e][j] = win[e][j + 1];
            }
        }

        sq = warp_reduce_sum(sq);
        float factor = is_v
            ? rsqrtf(sq * inv_D + rms_eps)
            : fminf(qk_l2_clip / (sqrtf(sq) + 1e-6f), 1.0f);

        #pragma unroll
        for (int e = 0; e < MAX_E; ++e)
        {
            const int d = lane + (e << 5);
            if (d < head_dim)
                out_ptr[out_base + d] = __float2half_rn(y_val[e] * factor);
        }
    }

    if (has_buf)
    {
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e)
        {
            const int d = lane + (e << 5);
            if (d < head_dim)
            {
                const size_t buf_base = (slot_c_base + d) * hist_len;
                for (int j = 0; j < state_len; ++j)
                    conv_buf[buf_base + j] = win[e][j];
            }
        }
    }
}

// Parallel-in-T local K/V static sconv + K L2-clip + V RMSNorm compute kernel for T > 32
// Read-only on conv_k/conv_v; pair with inkling2_sconv_kv_state_update_kernel when buffered.
template <int MAX_E, int MAX_K>
__global__ __launch_bounds__(32)
void inkling2_local_kv_sconv_norm_tiled_kernel(
    const void* __restrict__ k_ptr,
    const void* __restrict__ v_ptr,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    const float* __restrict__ conv_k,
    const float* __restrict__ conv_v,
    const void* __restrict__ slots,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int k_tag,
    int v_tag,
    int slots_i64,
    int B,
    int T,
    int num_kv_heads,
    int head_dim,
    int K,
    int hist_len_k,
    int hist_len_v,
    float inv_scale,
    float qk_l2_clip,
    float rms_eps,
    int64_t k_s0,
    int64_t k_s1,
    int64_t v_s0,
    int64_t v_s1
)
{
    constexpr int TILE_T = 16;
    const int lane = threadIdx.x;  // 0..31
    const int h_idx = blockIdx.x;  // 0 .. 2*num_kv_heads - 1
    const int t0 = blockIdx.y * TILE_T;
    const int b = blockIdx.z;
    if (b >= B || t0 >= T || h_idx >= num_kv_heads * 2) return;

    const bool is_v = (h_idx >= num_kv_heads);
    const int h = is_v ? (h_idx - num_kv_heads) : h_idx;
    const int C = num_kv_heads * head_dim;
    const int c_head = h * head_dim;
    const int state_len = K - 1;
    const float inv_D = 1.0f / (float) head_dim;

    const void* x_ptr = is_v ? v_ptr : k_ptr;
    const int x_tag = is_v ? v_tag : k_tag;
    const int64_t x_s0 = is_v ? v_s0 : k_s0;
    const int64_t x_s1 = is_v ? v_s1 : k_s1;
    const float* w_ptr = is_v ? v_w : k_w;
    const float* conv_buf = is_v ? conv_v : conv_k;
    const int hist_len = is_v ? hist_len_v : hist_len_k;
    half* out_ptr = is_v ? v_out : k_out;

    const bool has_buf = (conv_buf != nullptr && slots != nullptr);
    const size_t slot_c_base = (has_buf && t0 < state_len)
        ? ((size_t) load_slot(slots, slots_i64, b) * C + c_head)
        : 0;

    float w[MAX_E][MAX_K];
    float win[MAX_E][MAX_K];

    #pragma unroll
    for (int e = 0; e < MAX_E; ++e)
    {
        const int d = lane + (e << 5);
        if (d < head_dim)
        {
            const int c = c_head + d;
            for (int j = 0; j < K; ++j)
                w[e][j] = w_ptr[(size_t) c * K + j];
            for (int j = 0; j < state_len; ++j)
            {
                int src_t = t0 - state_len + j;
                if (src_t >= 0)
                    win[e][j] = load_scalar_f32_tag(x_ptr, x_tag, (size_t)((int64_t) b * x_s0 + (int64_t) src_t * x_s1) + c);
                else if (has_buf)
                    win[e][j] = conv_buf[(slot_c_base + d) * hist_len + (state_len + src_t)];
                else
                    win[e][j] = 0.0f;
            }
        }
    }

    const int t1 = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;
    for (int t = t0; t < t1; ++t)
    {
        const size_t in_base = (size_t)((int64_t) b * x_s0 + (int64_t) t * x_s1) + c_head;
        const size_t out_base = ((size_t) b * T + t) * C + c_head;
        float y_val[MAX_E];
        float sq = 0.0f;

        #pragma unroll
        for (int e = 0; e < MAX_E; ++e)
        {
            const int d = lane + (e << 5);
            if (d < head_dim)
            {
                float xt = load_scalar_f32_tag(x_ptr, x_tag, in_base + d);
                win[e][state_len] = xt;
                float acc = 0.0f;
                for (int j = 0; j < K; ++j)
                    acc = fmaf(win[e][j], w[e][j], acc);
                float y = (acc + xt) * inv_scale;
                y_val[e] = y;
                sq = fmaf(y, y, sq);

                for (int j = 0; j < state_len; ++j)
                    win[e][j] = win[e][j + 1];
            }
        }

        sq = warp_reduce_sum(sq);
        float factor = is_v
            ? rsqrtf(sq * inv_D + rms_eps)
            : fminf(qk_l2_clip / (sqrtf(sq) + 1e-6f), 1.0f);

        #pragma unroll
        for (int e = 0; e < MAX_E; ++e)
        {
            const int d = lane + (e << 5);
            if (d < head_dim)
                out_ptr[out_base + d] = __float2half_rn(y_val[e] * factor);
        }
    }
}

// Combined K/V state + rollback history update kernel for T > 32
__global__ __launch_bounds__(64)
void inkling2_sconv_kv_state_update_kernel(
    const void* __restrict__ k_ptr,
    const void* __restrict__ v_ptr,
    float* __restrict__ conv_k,
    float* __restrict__ conv_v,
    const void* __restrict__ slots,
    int k_tag,
    int v_tag,
    int slots_i64,
    int B,
    int T,
    int C,
    int state_len,
    int hist_len_k,
    int hist_len_v,
    int save_history,
    int64_t k_s0,
    int64_t k_s1,
    int64_t v_s0,
    int64_t v_s1
)
{
    const int c = blockIdx.x * 64 + threadIdx.x;
    const bool is_v = (blockIdx.y != 0);
    const int b = blockIdx.z;
    if (c >= C || b >= B || state_len <= 0) return;

    float* conv_buf = is_v ? conv_v : conv_k;
    if (conv_buf == nullptr) return;
    const void* x_ptr = is_v ? v_ptr : k_ptr;
    const int x_tag = is_v ? v_tag : k_tag;
    const int64_t x_s0 = is_v ? v_s0 : k_s0;
    const int64_t x_s1 = is_v ? v_s1 : k_s1;
    const int hist_len = is_v ? hist_len_v : hist_len_k;

    int64_t slot = load_slot(slots, slots_i64, b);
    const size_t buf_base = ((size_t) slot * C + c) * hist_len;

    const bool do_hist = save_history && (T > 1) && (hist_len >= state_len + T - 1);
    float prev[SCONV_MAX_K];
    if (do_hist || T < state_len)
    {
        for (int j = 0; j < state_len; ++j)
            prev[j] = conv_buf[buf_base + j];
    }

    if (do_hist)
    {
        const int hist_start = hist_len - (state_len + T - 1);
        for (int j = 1; j < state_len; ++j)
        {
            int pos = hist_start + (j - 1);
            if (pos >= state_len) conv_buf[buf_base + pos] = prev[j];
        }
        for (int t = 0; t < T; ++t)
        {
            int pos = hist_start + (state_len - 1) + t;
            if (pos >= state_len)
                conv_buf[buf_base + pos] = load_scalar_f32_tag(x_ptr, x_tag, (size_t)((int64_t) b * x_s0 + (int64_t) t * x_s1) + c);
        }
    }

    for (int j = 0; j < state_len; ++j)
    {
        int src_t = T - state_len + j;
        float v = (src_t >= 0)
            ? load_scalar_f32_tag(x_ptr, x_tag, (size_t)((int64_t) b * x_s0 + (int64_t) src_t * x_s1) + c)
            : prev[state_len + src_t];
        conv_buf[buf_base + j] = v;
    }
}

// Single-launch fused dynamic sconv for T <= 32 (lag 0 = current, lag K-1 = oldest)
__global__ __launch_bounds__(64)
void inkling2_dynamic_sconv_fused_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ dyn_w,        // (B, T, num_heads, K)
    const float* __restrict__ static_w_hdk, // (num_heads, head_dim, K) == (C, K)
    float* __restrict__ conv_buf,
    const void* __restrict__ slots,
    void* __restrict__ out_ptr,
    int x_tag,
    int out_fp16,
    int slots_i64,
    int B,
    int T,
    int C,
    int num_heads,
    int head_dim,
    int K,
    int hist_len,
    int save_history,
    float inv_scale
)
{
    const int c = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const int h = c / head_dim;
    const int state_len = K - 1;
    float sw[SCONV_MAX_K];
    for (int lag = 0; lag < K; ++lag)
        sw[lag] = static_w_hdk[(size_t) c * K + lag];

    float win[SCONV_MAX_K];
    size_t buf_base = 0;
    const bool has_buf = (conv_buf != nullptr && slots != nullptr);
    const bool do_hist = has_buf && save_history && (T > 1) && (hist_len >= state_len + T - 1);
    const int hist_start = do_hist ? (hist_len - (state_len + T - 1)) : 0;

    if (has_buf)
    {
        int64_t slot = load_slot(slots, slots_i64, b);
        buf_base = ((size_t) slot * C + c) * hist_len;
        for (int j = 0; j < state_len; ++j)
            win[j] = conv_buf[buf_base + j];
    }
    else
    {
        for (int j = 0; j < state_len; ++j)
            win[j] = 0.0f;
    }

    if (do_hist)
    {
        for (int j = 1; j < state_len; ++j)
        {
            int pos = hist_start + (j - 1);
            if (pos >= state_len) conv_buf[buf_base + pos] = win[j];
        }
    }

    for (int t = 0; t < T; ++t)
    {
        const size_t x_idx = ((size_t) b * T + t) * C + c;
        float xt = load_scalar_f32_tag(x_ptr, x_tag, x_idx);
        win[state_len] = xt;

        const size_t dw_base = (((size_t) b * T + t) * num_heads + h) * K;
        float acc = 0.0f;
        for (int lag = 0; lag < K; ++lag)
            acc = fmaf(win[state_len - lag], sw[lag] + dyn_w[dw_base + lag], acc);

        float y = (acc + xt) * inv_scale;
        if (out_fp16) static_cast<half*>(out_ptr)[x_idx] = __float2half_rn(y);
        else static_cast<float*>(out_ptr)[x_idx] = y;

        if (do_hist)
        {
            int pos = hist_start + (state_len - 1) + t;
            if (pos >= state_len) conv_buf[buf_base + pos] = xt;
        }

        for (int j = 0; j < state_len; ++j)
            win[j] = win[j + 1];
    }

    if (has_buf)
    {
        for (int j = 0; j < state_len; ++j)
            conv_buf[buf_base + j] = win[j];
    }
}

// Parallel-in-T dynamic sconv compute kernel for T > 32 (read-only on conv_buf)
__global__ __launch_bounds__(64)
void inkling2_dynamic_sconv_tiled_kernel(
    const void* __restrict__ x_ptr,
    const float* __restrict__ dyn_w,
    const float* __restrict__ static_w_hdk,
    const float* __restrict__ conv_buf,
    const void* __restrict__ slots,
    void* __restrict__ out_ptr,
    int x_tag,
    int out_fp16,
    int slots_i64,
    int B,
    int T,
    int C,
    int num_heads,
    int head_dim,
    int K,
    int hist_len,
    float inv_scale
)
{
    constexpr int TILE_T = 16;
    const int c = blockIdx.x * 64 + threadIdx.x;
    const int t0 = blockIdx.y * TILE_T;
    const int b = blockIdx.z;
    if (c >= C || b >= B || t0 >= T) return;

    const int h = c / head_dim;
    const int state_len = K - 1;
    float sw[SCONV_MAX_K];
    for (int lag = 0; lag < K; ++lag)
        sw[lag] = static_w_hdk[(size_t) c * K + lag];

    const bool has_buf = (conv_buf != nullptr && slots != nullptr);
    size_t buf_base = 0;
    if (has_buf && t0 < state_len)
    {
        int64_t slot = load_slot(slots, slots_i64, b);
        buf_base = ((size_t) slot * C + c) * hist_len;
    }

    float win[SCONV_MAX_K];
    for (int j = 0; j < state_len; ++j)
    {
        int src_t = t0 - state_len + j;
        if (src_t >= 0)
            win[j] = load_scalar_f32_tag(x_ptr, x_tag, ((size_t) b * T + src_t) * C + c);
        else if (has_buf)
            win[j] = conv_buf[buf_base + (state_len + src_t)];
        else
            win[j] = 0.0f;
    }

    const int t1 = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;
    for (int t = t0; t < t1; ++t)
    {
        const size_t x_idx = ((size_t) b * T + t) * C + c;
        float xt = load_scalar_f32_tag(x_ptr, x_tag, x_idx);
        win[state_len] = xt;

        const size_t dw_base = (((size_t) b * T + t) * num_heads + h) * K;
        float acc = 0.0f;
        for (int lag = 0; lag < K; ++lag)
            acc = fmaf(win[state_len - lag], sw[lag] + dyn_w[dw_base + lag], acc);

        float y = (acc + xt) * inv_scale;
        if (out_fp16) static_cast<half*>(out_ptr)[x_idx] = __float2half_rn(y);
        else static_cast<float*>(out_ptr)[x_idx] = y;

        for (int j = 0; j < state_len; ++j)
            win[j] = win[j + 1];
    }
}

// Shared state + history update kernel for T > 32 when conv_buf is active
__global__ __launch_bounds__(64)
void inkling2_sconv_state_update_kernel(
    const void* __restrict__ x_ptr,
    float* __restrict__ conv_buf,
    const void* __restrict__ slots,
    int x_tag,
    int slots_i64,
    int B,
    int T,
    int C,
    int state_len,
    int hist_len,
    int save_history
)
{
    const int c = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B || state_len <= 0) return;

    int64_t slot = load_slot(slots, slots_i64, b);
    const size_t buf_base = ((size_t) slot * C + c) * hist_len;

    const bool do_hist = save_history && (T > 1) && (hist_len >= state_len + T - 1);
    float prev[SCONV_MAX_K];
    if (do_hist || T < state_len)
    {
        for (int j = 0; j < state_len; ++j)
            prev[j] = conv_buf[buf_base + j];
    }

    if (do_hist)
    {
        const int hist_start = hist_len - (state_len + T - 1);
        for (int j = 1; j < state_len; ++j)
        {
            int pos = hist_start + (j - 1);
            if (pos >= state_len) conv_buf[buf_base + pos] = prev[j];
        }
        for (int t = 0; t < T; ++t)
        {
            int pos = hist_start + (state_len - 1) + t;
            if (pos >= state_len)
                conv_buf[buf_base + pos] = load_scalar_f32_tag(x_ptr, x_tag, ((size_t) b * T + t) * C + c);
        }
    }

    for (int j = 0; j < state_len; ++j)
    {
        int src_t = T - state_len + j;
        float v = (src_t >= 0)
            ? load_scalar_f32_tag(x_ptr, x_tag, ((size_t) b * T + src_t) * C + c)
            : prev[state_len + src_t];
        conv_buf[buf_base + j] = v;
    }
}

// ============================================================================
// 5. Fast decode/verify small row-major linear: F.linear(x.to(w.dtype), w).float()
// ============================================================================

template <int MAX_BM, int W_TAG>
__global__ __launch_bounds__(256)
void inkling2_small_linear_f32_kernel(
    const void* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,  // (N, K) row-major
    float* __restrict__ out_ptr,     // (M, N)
    int x_tag,
    int M,
    int N,
    int K
)
{
    constexpr int THREADS = 256;
    constexpr int WARPS = 8;
    const int n = blockIdx.x;
    const int m0 = blockIdx.y * MAX_BM;
    const int bm = (m0 + MAX_BM <= M) ? MAX_BM : (M - m0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int K4 = K >> 2;
    const size_t w_row4 = (size_t) n * K4;

    float acc[MAX_BM];
    #pragma unroll
    for (int j = 0; j < MAX_BM; ++j) acc[j] = 0.0f;

    for (int c = tid; c < K4; c += THREADS)
    {
        float4 w4 = load_f4_t<W_TAG>(w_ptr, w_row4 + c);
        for (int j = 0; j < bm; ++j)
        {
            float4 x4 = load_f4_tag(x_ptr, x_tag, (size_t) (m0 + j) * K4 + c);
            x4 = round_f4_to_tag<W_TAG>(x4);
            acc[j] = fmaf(x4.x, w4.x, fmaf(x4.y, w4.y, fmaf(x4.z, w4.z, fmaf(x4.w, w4.w, acc[j]))));
        }
    }

    __shared__ float smem[MAX_BM][WARPS];
    for (int j = 0; j < bm; ++j)
    {
        float d = warp_reduce_sum(acc[j]);
        if (lane == 0) smem[j][warp] = d;
    }
    __syncthreads();

    if (tid < bm)
    {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += smem[tid][w];
        out_ptr[(size_t) (m0 + tid) * N + n] = tot;
    }
}

// ============================================================================
// 6. Fused L2 Clip (+ optional scale + optional log-scale tau -> FP16)
// ============================================================================

__device__ __forceinline__
void l2_clip_row_impl(
    const void* __restrict__ x_ptr,
    const void* __restrict__ scale_ptr,
    half* __restrict__ out_ptr,
    int x_tag,
    int scale_mode,
    int scale_tag,
    int lane,
    int h,
    int D,
    size_t in_off,
    size_t out_off,
    float threshold,
    bool has_tau,
    float tau_val
)
{
    float s_row = 1.0f;
    if (scale_mode == 1) s_row = load_scalar_f32_tag(scale_ptr, scale_tag, 0);
    else if (scale_mode == 3) s_row = load_scalar_f32_tag(scale_ptr, scale_tag, h);

    if (D <= 256)
    {
        float vals[8];
        float sq = 0.0f;
        int it = 0;
        for (int d = lane; d < D; d += 32, ++it)
        {
            float v = load_scalar_f32_tag(x_ptr, x_tag, in_off + d);
            if (scale_mode == 1 || scale_mode == 3) v *= s_row;
            else if (scale_mode == 2) v *= load_scalar_f32_tag(scale_ptr, scale_tag, d);
            else if (scale_mode == 4) v *= load_scalar_f32_tag(scale_ptr, scale_tag, (size_t) h * D + d);
            vals[it] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        float factor = fminf(threshold / (sqrtf(sq) + 1e-6f), 1.0f);
        if (has_tau) factor *= tau_val;

        it = 0;
        for (int d = lane; d < D; d += 32, ++it)
            out_ptr[out_off + d] = __float2half_rn(vals[it] * factor);
    }
    else
    {
        float sq = 0.0f;
        for (int d = lane; d < D; d += 32)
        {
            float v = load_scalar_f32_tag(x_ptr, x_tag, in_off + d);
            if (scale_mode == 1 || scale_mode == 3) v *= s_row;
            else if (scale_mode == 2) v *= load_scalar_f32_tag(scale_ptr, scale_tag, d);
            else if (scale_mode == 4) v *= load_scalar_f32_tag(scale_ptr, scale_tag, (size_t) h * D + d);
            sq = fmaf(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        float factor = fminf(threshold / (sqrtf(sq) + 1e-6f), 1.0f);
        if (has_tau) factor *= tau_val;

        for (int d = lane; d < D; d += 32)
        {
            float v = load_scalar_f32_tag(x_ptr, x_tag, in_off + d);
            if (scale_mode == 1 || scale_mode == 3) v *= s_row;
            else if (scale_mode == 2) v *= load_scalar_f32_tag(scale_ptr, scale_tag, d);
            else if (scale_mode == 4) v *= load_scalar_f32_tag(scale_ptr, scale_tag, (size_t) h * D + d);
            out_ptr[out_off + d] = __float2half_rn(v * factor);
        }
    }
}

template <int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void inkling2_l2_clip_kernel(
    const void* __restrict__ x_ptr,
    const void* __restrict__ scale_ptr,
    const void* __restrict__ tau_ptr,
    half* __restrict__ out_ptr,
    int x_tag,
    int scale_mode,   // 0=none, 1=scalar, 2=per_D, 3=per_H, 4=per_HD
    int scale_tag,
    int tau_tag,
    int R_tot,        // B * T * H
    int H,
    int D,
    float threshold
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= R_tot) return;

    const int h = row % H;
    const int bt = row / H;
    const bool has_tau = (tau_ptr != nullptr);
    const float tau_val = has_tau ? load_scalar_f32_tag(tau_ptr, tau_tag, bt) : 1.0f;
    const size_t row_off = (size_t) row * D;
    l2_clip_row_impl(
        x_ptr, scale_ptr, out_ptr, x_tag, scale_mode, scale_tag,
        lane, h, D, row_off, row_off, threshold, has_tau, tau_val
    );
}

// Paired Q + R L2-clip in a single launch (1 wave32 per (b, t, head), shared tau load)
// Supports strided (B, T, H, D) slices from batched QKV+R+Gate output (stride(3)==1, stride(2)==D).
template <int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void inkling2_qr_l2_clip_kernel(
    const void* __restrict__ q_ptr,
    const void* __restrict__ r_ptr,
    const void* __restrict__ q_scale_ptr,
    const void* __restrict__ r_scale_ptr,
    const void* __restrict__ tau_ptr,
    half* __restrict__ q_out,
    half* __restrict__ r_out,
    int q_tag,
    int r_tag,
    int q_scale_mode,
    int q_scale_tag,
    int r_scale_mode,
    int r_scale_tag,
    int tau_tag,
    int R_tot,
    int T,
    int H,
    int Dq,
    int Dr,
    int64_t q_s0,
    int64_t q_s1,
    int64_t r_s0,
    int64_t r_s1,
    float q_threshold,
    float r_threshold
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (row >= R_tot) return;

    const int h = row % H;
    const int bt = row / H;
    const int b = bt / T;
    const int t = bt - b * T;
    const bool has_tau = (tau_ptr != nullptr);
    const float tau_val = has_tau ? load_scalar_f32_tag(tau_ptr, tau_tag, bt) : 1.0f;

    const size_t q_in_off = (size_t)((int64_t) b * q_s0 + (int64_t) t * q_s1 + (int64_t) h * Dq);
    const size_t r_in_off = (size_t)((int64_t) b * r_s0 + (int64_t) t * r_s1 + (int64_t) h * Dr);

    l2_clip_row_impl(
        q_ptr, q_scale_ptr, q_out, q_tag, q_scale_mode, q_scale_tag,
        lane, h, Dq, q_in_off, (size_t) row * Dq, q_threshold, has_tau, tau_val
    );
    l2_clip_row_impl(
        r_ptr, r_scale_ptr, r_out, r_tag, r_scale_mode, r_scale_tag,
        lane, h, Dr, r_in_off, (size_t) row * Dr, r_threshold, has_tau, tau_val
    );
}

// ============================================================================
// 7. Fused DSpark Markov Bias + Argmax (2-stage deterministic reduction)
// ============================================================================

// Fast path: R == 256, folded_w is FP16 16-byte aligned.
// 1 wave32 reads 32 x uint4 = 512 bytes = 1 full vocab row coalesced in 1 instruction!
template <int MAX_BM>
__global__ __launch_bounds__(256)
void inkling2_markov_bias_argmax_s1_r256_f16_kernel(
    const void* __restrict__ base_logits,   // (B, V)
    const void* __restrict__ latent,        // (B, 256)
    const uint4* __restrict__ folded_w_u4,  // (V, 32) uint4 == (V, 256) half
    const void* __restrict__ folded_b,      // (V,)
    float* __restrict__ part_val,           // (B, num_blocks)
    int32_t* __restrict__ part_idx,         // (B, num_blocks)
    int base_tag,
    int lat_tag,
    int bias_tag,
    int B,
    int V,
    int num_blocks
)
{
    constexpr int WARPS = 8;
    constexpr int ROWS_PER_WARP = 32;  // 256 vocab rows per block
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b0 = blockIdx.y * MAX_BM;
    const int bm = (b0 + MAX_BM <= B) ? MAX_BM : (B - b0);

    // Each lane caches its 8 latent elements (8*lane .. 8*lane + 7) in registers
    float lat[MAX_BM][8];
    const int k_base = lane << 3;
    for (int j = 0; j < bm; ++j)
    {
        const size_t l_off = (size_t) (b0 + j) * 256 + k_base;
        #pragma unroll
        for (int u = 0; u < 8; ++u)
            lat[j][u] = load_scalar_f32_tag(latent, lat_tag, l_off + u);
    }

    float best_val[MAX_BM];
    int best_idx[MAX_BM];
    #pragma unroll
    for (int j = 0; j < MAX_BM; ++j)
    {
        best_val[j] = -INFINITY;
        best_idx[j] = -1;
    }

    const int v_block = blockIdx.x * (WARPS * ROWS_PER_WARP);
    for (int step = 0; step < ROWS_PER_WARP; ++step)
    {
        const int v = v_block + step * WARPS + warp;
        if (v >= V) break;

        uint4 raw = folded_w_u4[(size_t) v * 32 + lane];
        float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float2 p2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        float2 p3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));

        float bv = (lane == 0) ? load_scalar_f32_tag(folded_b, bias_tag, v) : 0.0f;

        for (int j = 0; j < bm; ++j)
        {
            float acc = p0.x * lat[j][0];
            acc = fmaf(p0.y, lat[j][1], acc);
            acc = fmaf(p1.x, lat[j][2], acc);
            acc = fmaf(p1.y, lat[j][3], acc);
            acc = fmaf(p2.x, lat[j][4], acc);
            acc = fmaf(p2.y, lat[j][5], acc);
            acc = fmaf(p3.x, lat[j][6], acc);
            acc = fmaf(p3.y, lat[j][7], acc);
            acc = warp_reduce_sum(acc);
            if (lane == 0)
            {
                float score = load_scalar_f32_tag(base_logits, base_tag, (size_t) (b0 + j) * V + v) + bv + acc;
                if (is_better_cand(score, v, best_val[j], best_idx[j]))
                {
                    best_val[j] = score;
                    best_idx[j] = v;
                }
            }
        }
    }

    __shared__ float smem_val[MAX_BM][WARPS];
    __shared__ int smem_idx[MAX_BM][WARPS];
    if (lane == 0)
    {
        for (int j = 0; j < bm; ++j)
        {
            smem_val[j][warp] = best_val[j];
            smem_idx[j][warp] = best_idx[j];
        }
    }
    __syncthreads();

    if (warp == 0)
    {
        for (int j = 0; j < bm; ++j)
        {
            float v = (lane < WARPS) ? smem_val[j][lane] : -INFINITY;
            int idx = (lane < WARPS) ? smem_idx[j][lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1)
            {
                float ov = __shfl_xor(v, off, 32);
                int oi = __shfl_xor(idx, off, 32);
                if (is_better_cand(ov, oi, v, idx)) { v = ov; idx = oi; }
            }
            if (lane == 0)
            {
                part_val[(size_t) (b0 + j) * num_blocks + blockIdx.x] = v;
                part_idx[(size_t) (b0 + j) * num_blocks + blockIdx.x] = idx;
            }
        }
    }
}

// Generic Stage 1 for arbitrary R or non-FP16 folded_w
__global__ __launch_bounds__(256)
void inkling2_markov_bias_argmax_s1_generic_kernel(
    const void* __restrict__ base_logits,
    const void* __restrict__ latent,
    const void* __restrict__ folded_w,
    const void* __restrict__ folded_b,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int base_tag,
    int lat_tag,
    int w_tag,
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
            s_lat[k] = load_scalar_f32_tag(latent, lat_tag, (size_t) b * R + k);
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
            float lv = use_smem ? s_lat[k] : load_scalar_f32_tag(latent, lat_tag, (size_t) b * R + k);
            float wv = load_scalar_f32_tag(folded_w, w_tag, w_off + k);
            acc = fmaf(lv, wv, acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0)
        {
            float score = load_scalar_f32_tag(base_logits, base_tag, (size_t) b * V + v)
                        + load_scalar_f32_tag(folded_b, bias_tag, v) + acc;
            if (is_better_cand(score, v, best_val, best_idx))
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
            if (is_better_cand(ov, oi, v, idx)) { v = ov; idx = oi; }
        }
        if (lane == 0)
        {
            part_val[(size_t) b * num_blocks + blockIdx.x] = v;
            part_idx[(size_t) b * num_blocks + blockIdx.x] = idx;
        }
    }
}

__global__ __launch_bounds__(256)
void inkling2_markov_bias_argmax_s2_kernel(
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
        if (is_better_cand(v, idx, bv, bi)) { bv = v; bi = idx; }
    }

    warp_reduce_argmax(bv, bi);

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
            if (is_better_cand(ov, oi, v, idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_idx[b] = (int64_t) idx;
    }
}

// ============================================================================
// 8. Track B.2a: Multi-Matrix 32 KB LDS Reconstruct+Had, Fast FP32 WMMA HGEMM,
//    and Strided Mul-Sigmoid
// ============================================================================

constexpr int MAX_RECON_MATS = 5;

struct ReconHadMultiArgs {
    const uint16_t* packed[MAX_RECON_MATS];
    const half* suh[MAX_RECON_MATS];
    const half* svh[MAX_RECON_MATS];
    int n_tiles_prefix[MAX_RECON_MATS + 1];  // cumulative 128-col tiles
    int packed_blocks_n[MAX_RECON_MATS];     // N_i / 16
    int num_mats;
};

// 32 KB LDS (2x occupancy on RDNA3 vs 48 KB single-matrix reconstruct_had_kernel):
// dq_dispatch reads directly from L1-cached global trellis (256 B per 16x16 tile ->
// 4 cache lines shared across wave32), eliminating 16 KB s_packed LDS + 1 barrier.
template <int K, int cb>
__global__ __launch_bounds__(256)
void inkling2_reconstruct_had_multi_kernel(
    half* __restrict__ g_unpacked,   // (total_K, total_N)
    ReconHadMultiArgs args
)
{
    constexpr int RH_THREADS = 256;
    constexpr int packed_size = 256 * K / 16;  // uint16s per 16x16 tile
    constexpr float r_scale = 0.08838834764831845f;

    const int t = threadIdx.x;
    const int lane_id = t & 31;
    const int warp_id = t >> 5;
    const int kb = blockIdx.y;
    const int nb_global = blockIdx.x;
    const int total_N = gridDim.x * 128;

    int mat = 0;
    #pragma unroll
    for (int m = 1; m < MAX_RECON_MATS; ++m)
    {
        if (m < args.num_mats && nb_global >= args.n_tiles_prefix[m])
            mat = m;
    }
    const int nb_local = nb_global - args.n_tiles_prefix[mat];
    const int n_local = nb_local * 8;
    const int packed_blocks_n = args.packed_blocks_n[mat];
    const uint16_t* g_packed = args.packed[mat];
    const half* suh = args.suh[mat];
    const half* svh = args.svh[mat];

    // Exact 32.0 KB LDS: 128 rows x 64 half2 (swizzled half4 chunks)
    __shared__ half2 stile[128 * 64];

    auto tix = [](int R, int q, int p) -> int {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    const int wn = warp_id;  // 0..7 -> 8 16-col blocks
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const uint16_t* gp = g_packed +
            ((size_t)((kb * 8 + j) * packed_blocks_n + n_local + wn)) * packed_size;
        FragB frag[2];
        dq_dispatch<K, cb>(reinterpret_cast<const uint32_t*>(gp), lane_id * 8, frag[0], frag[1]);

        half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
        half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
        half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
        half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

        if (!(lane_id & 4))
        {
            half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            int r0 = j * 16 + (lane_id & 3) * 2;
            int r1 = r0 + 1;
            int r2 = r0 + 8;
            int r3 = r0 + 9;
            int c0 = lane_id >> 3;
            int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
            int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();

    const half2 rs2 = __float2half2_rn(r_scale);
    constexpr int CHUNKS_PW = 32 / (RH_THREADS / 32);
    #pragma unroll
    for (int qq = 0; qq < CHUNKS_PW; ++qq)
    {
        int q = warp_id * CHUNKS_PW + qq;
        int qs = q ^ lane_id;
        half2 a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v = *((const half4*)(stile + (lane_id * 4 + i) * 64 + qs * 2));
            a[i] = v.x;
            b[i] = v.y;
        }
        #pragma unroll
        for (int x = 0; x < 2; ++x)
        {
            half2* v = (x == 0) ? a : b;
            half2 s0 = __hadd2(v[0], v[1]), d0 = __hsub2(v[0], v[1]);
            half2 s1 = __hadd2(v[2], v[3]), d1 = __hsub2(v[2], v[3]);
            v[0] = __hmul2(__hadd2(s0, s1), rs2);
            v[1] = __hmul2(__hadd2(d0, d1), rs2);
            v[2] = __hmul2(__hsub2(s0, s1), rs2);
            v[3] = __hmul2(__hsub2(d0, d1), rs2);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = shuffle_had_h2x32(v[i], lane_id);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v;
            v.x = a[i];
            v.y = b[i];
            *((half4*)(stile + (lane_id * 4 + i) * 64 + qs * 2)) = v;
        }
    }
    __syncthreads();

    constexpr int ROWS_PW = 128 / (RH_THREADS / 32);
    const half4 sv4 = ((const half4*) svh)[nb_local * 32 + lane_id];
    #pragma unroll
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = shuffle_had_h2x32(h01, lane_id);
        h23 = shuffle_had_h2x32(h23, lane_id);
        half2 su2 = __half2half2(suh[kb * 128 + R]);
        half4 v;
        v.x = __hmul2(__hmul2(h01, su2), sv4.x);
        v.y = __hmul2(__hmul2(h23, su2), sv4.y);
        *((half4*)(g_unpacked + (size_t)(kb * 128 + R) * total_N + nb_global * 128 + lane_id * 4)) = v;
    }
}

#define __(i, cb) inkling2_reconstruct_had_multi_kernel<i, cb>
constexpr auto inkling2_recon_had_multi_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2)
};
#undef __

// Fast double-buffered 30 KB LDS transposed-B FP16xFP16 -> FP32 RDNA3 WMMA GEMM:
//   TILE_M=64, TILE_N=128, TILE_K=32, 8 waves (256 threads), 2x2 WMMA/wave (32x32).
//   SA = SB_T = 40 halves -> 0 bank conflicts on 2x ds_load_b128 for BOTH A & B!
//   1 __syncthreads() per K-tile with global prefetch overlapped behind WMMA.
__global__ __launch_bounds__(256)
__attribute__((amdgpu_flat_work_group_size(256, 256)))
void inkling2_hgemm_f32_wmma_kernel(
    const half* __restrict__ A,   // (M, K) fp16
    const half* __restrict__ B,   // (K, N) fp16
    float* __restrict__ C,        // (M, N) fp32
    int M,
    int N,
    int K,
    int ldc
)
{
    constexpr int TILE_M = 64;
    constexpr int TILE_N = 128;
    constexpr int TILE_K = 32;
    constexpr int SA = 40;
    constexpr int SB_T = 40;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 2;  // 0..1
    const int wave_n = wave & 3;   // 0..3
    const int m0 = blockIdx.y * TILE_M;
    const int n0 = blockIdx.x * TILE_N;

    // 2 * (64*40 + 128*40) * 2B = 30,720 bytes = 30.0 KB (<= 32 KB -> 2 WGs/SIMD-pair)
    __shared__ __align__(32) half sh_a[2][TILE_M * SA];
    __shared__ __align__(32) half sh_bt[2][TILE_N * SB_T];

    WmmaFragC acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j].clear();

    // Thread load coordinates (fixed across all K-tiles):
    // A: 1 half8 (16B) per thread -> 256 threads cover 64 x 32 exact.
    const int a_row = tid >> 2;          // 0..63
    const int a_col = (tid & 3) << 3;    // 0, 8, 16, 24
    const int a_grow = m0 + a_row;
    const bool a_valid = (a_grow < M);

    // B: 2 pairs of (k_even, k_even+1) x half4 per thread -> 256 threads cover 32 x 128 exact.
    const int b_n4 = (tid & 31) << 2;    // 0, 4, ..., 124
    const int b_p0 = (tid >> 5) << 1;    // 0, 2, ..., 14

    auto load_a = [&](int k0) -> half8_t {
        if (a_valid)
            return *reinterpret_cast<const half8_t*>(A + (size_t) a_grow * K + k0 + a_col);
        half8_t z;
        #pragma unroll
        for (int u = 0; u < 8; ++u) ((_Float16*)&z)[u] = (_Float16) 0.0f;
        return z;
    };

    auto store_a = [&](int buf, const half8_t& va) {
        *reinterpret_cast<half8_t*>(sh_a[buf] + a_row * SA + a_col) = va;
    };

    auto load_b = [&](int k0, half4 (&b0)[2], half4 (&b1)[2]) {
        #pragma unroll
        for (int u = 0; u < 2; ++u)
        {
            const int ke = k0 + ((b_p0 + u) << 1);
            b0[u] = *reinterpret_cast<const half4*>(B + (size_t) ke * N + n0 + b_n4);
            b1[u] = *reinterpret_cast<const half4*>(B + (size_t)(ke + 1) * N + n0 + b_n4);
        }
    };

    auto store_bt = [&](int buf, const half4 (&b0)[2], const half4 (&b1)[2]) {
        #pragma unroll
        for (int u = 0; u < 2; ++u)
        {
            const int ke = (b_p0 + u) << 1;
            half2* dst0 = reinterpret_cast<half2*>(sh_bt[buf] + (b_n4 + 0) * SB_T + ke);
            half2* dst1 = reinterpret_cast<half2*>(sh_bt[buf] + (b_n4 + 1) * SB_T + ke);
            half2* dst2 = reinterpret_cast<half2*>(sh_bt[buf] + (b_n4 + 2) * SB_T + ke);
            half2* dst3 = reinterpret_cast<half2*>(sh_bt[buf] + (b_n4 + 3) * SB_T + ke);
            *dst0 = __halves2half2(__low2half(b0[u].x), __low2half(b1[u].x));
            *dst1 = __halves2half2(__high2half(b0[u].x), __high2half(b1[u].x));
            *dst2 = __halves2half2(__low2half(b0[u].y), __low2half(b1[u].y));
            *dst3 = __halves2half2(__high2half(b0[u].y), __high2half(b1[u].y));
        }
    };

    const int k_tiles = K / TILE_K;
    {
        half8_t va0 = load_a(0);
        half4 b0[2], b1[2];
        load_b(0, b0, b1);
        store_a(0, va0);
        store_bt(0, b0, b1);
    }
    __syncthreads();

    const int l15 = lane & 15;
    const int base_m = wave_m * 32 + l15;
    const int base_n = wave_n * 32 + l15;

    for (int kt = 0; kt < k_tiles; ++kt)
    {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kt + 1 < k_tiles);

        half8_t va_next;
        half4 b0_next[2], b1_next[2];
        if (has_next)
        {
            const int k_next = (kt + 1) * TILE_K;
            va_next = load_a(k_next);
            load_b(k_next, b0_next, b1_next);
        }

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk)
        {
            const int k_sub = kk * 16;
            WmmaFragA af[2];
            WmmaFragB bf[2];
            af[0].data = *reinterpret_cast<const half16_t*>(sh_a[cur] + (base_m + 0) * SA + k_sub);
            af[1].data = *reinterpret_cast<const half16_t*>(sh_a[cur] + (base_m + 16) * SA + k_sub);
            bf[0].data = *reinterpret_cast<const half16_t*>(sh_bt[cur] + (base_n + 0) * SB_T + k_sub);
            bf[1].data = *reinterpret_cast<const half16_t*>(sh_bt[cur] + (base_n + 16) * SB_T + k_sub);

            rdna_wmma::mma_sync(acc[0][0], af[0], bf[0]);
            rdna_wmma::mma_sync(acc[0][1], af[0], bf[1]);
            rdna_wmma::mma_sync(acc[1][0], af[1], bf[0]);
            rdna_wmma::mma_sync(acc[1][1], af[1], bf[1]);
        }

        if (has_next)
        {
            store_a(nxt, va_next);
            store_bt(nxt, b0_next, b1_next);
            __syncthreads();
        }
    }

    const int col_base = (lane >= 16) ? 1 : 0;
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm)
    {
        const int row = m0 + wave_m * 32 + wm * 16 + l15;
        if (row < M)
        {
            float* c_row = C + (size_t) row * ldc + n0 + wave_n * 32;
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn)
            {
                float* dst = c_row + wn * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    dst[i * 2 + col_base] = acc[wm][wn][i];
            }
        }
    }
}

// In-place x *= sigmoid(gate) supporting strided gate rows (stride(-1) == 1)
__global__ __launch_bounds__(256)
void inkling2_mul_sigmoid_strided_kernel(
    half* __restrict__ x_ptr,          // (B, T, C) contiguous
    const half* __restrict__ gate_ptr, // (B, T, C) strided (g_s0, g_s1, 1)
    int B,
    int T,
    int C,
    int64_t g_s0,
    int64_t g_s1,
    int vec4_ok
)
{
    const int row = blockIdx.y;
    const int b = row / T;
    const int t = row - b * T;
    if (b >= B) return;

    if (vec4_ok)
    {
        const int C4 = C >> 2;
        const int c4 = blockIdx.x * 256 + threadIdx.x;
        if (c4 >= C4) return;
        const size_t x_off4 = ((size_t) row * C4) + c4;
        const size_t g_off4 = ((size_t)((int64_t) b * g_s0 + (int64_t) t * g_s1) >> 2) + c4;
        float4 xv = load_f4_t<DT_F16>(x_ptr, x_off4);
        float4 gv = load_f4_t<DT_F16>(gate_ptr, g_off4);
        xv.x *= 1.0f / (1.0f + expf(-gv.x));
        xv.y *= 1.0f / (1.0f + expf(-gv.y));
        xv.z *= 1.0f / (1.0f + expf(-gv.z));
        xv.w *= 1.0f / (1.0f + expf(-gv.w));
        store_h4(x_ptr, x_off4, xv);
    }
    else
    {
        const int c = blockIdx.x * 256 + threadIdx.x;
        if (c >= C) return;
        const size_t x_off = (size_t) row * C + c;
        const size_t g_off = (size_t)((int64_t) b * g_s0 + (int64_t) t * g_s1) + c;
        float xv = __half2float(x_ptr[x_off]);
        float gv = __half2float(gate_ptr[g_off]);
        x_ptr[x_off] = __float2half_rn(xv / (1.0f + expf(-gv)));
    }
}

}  // namespace

// ============================================================================
// Host Entry Points
// ============================================================================

at::Tensor inkling2_block_attn_res(
    const std::vector<at::Tensor>& blocks,
    const at::Tensor& partial,
    const at::Tensor& query,
    float eps,
    const c10::optional<at::Tensor>& norm_w
)
{
    TORCH_CHECK(partial.is_cuda(), "inkling2_block_attn_res: partial must be a CUDA/HIP tensor");
    TORCH_CHECK(partial.dim() >= 2, "inkling2_block_attn_res: partial must have ndim >= 2");
    const int S = (int) blocks.size() + 1;
    TORCH_CHECK(S >= 1 && S <= INKLING2_MAX_BLOCKS,
                "inkling2_block_attn_res: total inputs (blocks + partial) must be in 1..16");

    const at::cuda::OptionalCUDAGuard device_guard(partial.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t H64 = partial.size(-1);
    TORCH_CHECK(H64 > 0 && H64 <= std::numeric_limits<int>::max(), "inkling2_block_attn_res: invalid H");
    const int H = (int) H64;
    const int64_t N64 = partial.numel() / H64;

    at::Tensor q_use = (query.scalar_type() == at::kFloat) ? query : query.to(at::kFloat);
    if (!q_use.is_contiguous()) q_use = q_use.contiguous();
    TORCH_CHECK(q_use.device() == partial.device(), "inkling2_block_attn_res: query device mismatch");
    int Q = 1;
    if (q_use.dim() == 1)
    {
        TORCH_CHECK(q_use.size(0) == H64, "inkling2_block_attn_res: query shape mismatch");
        Q = 1;
    }
    else if (q_use.dim() == 2)
    {
        TORCH_CHECK(q_use.size(1) == H64 && q_use.size(0) >= 1 && q_use.size(0) <= 4,
                    "inkling2_block_attn_res: query must be (H,) or (Q, H) with 1 <= Q <= 4");
        Q = (int) q_use.size(0);
    }
    else
    {
        TORCH_CHECK(false, "inkling2_block_attn_res: query must be 1D or 2D");
    }

    const bool has_norm = norm_w.has_value() && norm_w.value().defined();
    at::Tensor nw_use;
    int nw_tag = DT_F16;
    int nw_stride_q = 0;
    if (has_norm)
    {
        nw_use = norm_w.value().is_contiguous() ? norm_w.value() : norm_w.value().contiguous();
        TORCH_CHECK(nw_use.device() == partial.device(), "inkling2_block_attn_res: norm_w device mismatch");
        nw_tag = dtype_tag(nw_use.scalar_type(), "inkling2_block_attn_res norm_w");
        if (nw_use.dim() == 1)
        {
            TORCH_CHECK(nw_use.size(0) == H64, "inkling2_block_attn_res: norm_w shape mismatch");
            nw_stride_q = 0;
        }
        else if (nw_use.dim() == 2 && nw_use.size(0) == Q && nw_use.size(1) == H64)
        {
            nw_stride_q = H;
        }
        else
        {
            TORCH_CHECK(false, "inkling2_block_attn_res: norm_w must be (H,) or (Q, H)");
        }
    }

    std::vector<int64_t> out_sizes(partial.sizes().begin(), partial.sizes().end() - 1);
    out_sizes.push_back(Q);
    out_sizes.push_back(H64);
    auto out_opts = partial.options().dtype(has_norm ? at::kHalf : at::kFloat);
    at::Tensor out = at::empty(out_sizes, out_opts);
    if (N64 == 0) return out;

    // Keep owning handles to any temporary contiguous copies alive through launch
    std::vector<at::Tensor> owned;
    owned.reserve(S);
    Inkling2BlockPtrs blk{};
    bool vec4_ok = (H % 4 == 0) && ((reinterpret_cast<uintptr_t>(q_use.data_ptr()) % 16) == 0);
    if (has_norm)
    {
        size_t align = 4 * dtype_elem_size(nw_tag);
        if (reinterpret_cast<uintptr_t>(nw_use.data_ptr()) % align != 0) vec4_ok = false;
    }

    for (int i = 0; i < S; ++i)
    {
        const at::Tensor& src = (i < S - 1) ? blocks[i] : partial;
        TORCH_CHECK(src.device() == partial.device() && src.sizes() == partial.sizes(),
                    "inkling2_block_attn_res: all blocks and partial must match device and shape");
        at::Tensor t = src.is_contiguous() ? src : src.contiguous();
        int tag = dtype_tag(t.scalar_type(), "inkling2_block_attn_res block");
        size_t align = 4 * dtype_elem_size(tag);
        if (reinterpret_cast<uintptr_t>(t.data_ptr()) % align != 0) vec4_ok = false;
        blk.ptr[i] = t.data_ptr();
        blk.dtype[i] = (uint8_t) tag;
        owned.push_back(std::move(t));
    }

    const int N = (int) N64;
    const void* nw_ptr = has_norm ? nw_use.data_ptr() : nullptr;

    #define LAUNCH_BAR(QQ, HN) \
        inkling2_block_attn_res_kernel<QQ, HN><<<N, 256, 0, stream>>>( \
            blk, static_cast<const float*>(q_use.data_ptr()), nw_ptr, out.data_ptr(), \
            S, H, nw_tag, nw_stride_q, vec4_ok ? 1 : 0, eps)

    if (!has_norm)
    {
        switch (Q)
        {
            case 1: LAUNCH_BAR(1, false); break;
            case 2: LAUNCH_BAR(2, false); break;
            case 3: LAUNCH_BAR(3, false); break;
            case 4: LAUNCH_BAR(4, false); break;
        }
    }
    else
    {
        switch (Q)
        {
            case 1: LAUNCH_BAR(1, true); break;
            case 2: LAUNCH_BAR(2, true); break;
            case 3: LAUNCH_BAR(3, true); break;
            case 4: LAUNCH_BAR(4, true); break;
        }
    }
    #undef LAUNCH_BAR

    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_message_gate_mix(
    const at::Tensor& h,
    const at::Tensor& m,
    const at::Tensor& down_w,
    const at::Tensor& forget_w,
    const at::Tensor& gain_w,
    float eps,
    const c10::optional<at::Tensor>& norm_w
)
{
    TORCH_CHECK(h.is_cuda() && m.is_cuda(), "inkling2_message_gate_mix: h and m must be CUDA/HIP tensors");
    TORCH_CHECK(h.sizes() == m.sizes() && h.dim() >= 2, "inkling2_message_gate_mix: h and m shape mismatch");
    TORCH_CHECK(down_w.dim() == 2 && forget_w.dim() == 2 && gain_w.dim() == 2,
                "inkling2_message_gate_mix: weights must be 2D");

    const at::cuda::OptionalCUDAGuard device_guard(h.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t H64 = h.size(-1);
    const int64_t R64 = down_w.size(0);
    TORCH_CHECK(down_w.size(1) == 2 * H64, "inkling2_message_gate_mix: down_w must be (R, 2*H)");
    TORCH_CHECK(forget_w.size(0) == H64 && forget_w.size(1) == R64, "inkling2_message_gate_mix: forget_w shape");
    TORCH_CHECK(gain_w.size(0) == H64 && gain_w.size(1) == R64, "inkling2_message_gate_mix: gain_w shape");

    const int H = (int) H64;
    const int R = (int) R64;
    const int64_t N64 = h.numel() / H64;

    const bool has_norm = norm_w.has_value() && norm_w.value().defined();
    at::Tensor nw_use;
    int nw_tag = DT_F16;
    if (has_norm)
    {
        nw_use = norm_w.value().is_contiguous() ? norm_w.value() : norm_w.value().contiguous();
        TORCH_CHECK(nw_use.device() == h.device() && nw_use.numel() == H64,
                    "inkling2_message_gate_mix: norm_w must have H elements on same device");
        nw_tag = dtype_tag(nw_use.scalar_type(), "inkling2_message_gate_mix norm_w");
    }

    if (N64 == 0)
        return at::empty(h.sizes(), h.options().dtype(has_norm ? at::kHalf : at::kFloat));

    // Support strided 2D/3D (e.g. messages.unbind(-2)) with zero copy when last dim is contiguous
    at::Tensor h_use = h;
    at::Tensor m_use = m;
    int T_eff = (int) N64;
    int64_t h_s0 = 0, h_s1 = H64;
    int64_t m_s0 = 0, m_s1 = H64;

    if (h.dim() == 3 && h.stride(2) == 1 && m.stride(2) == 1)
    {
        T_eff = (int) h.size(1);
        h_s0 = h.stride(0); h_s1 = h.stride(1);
        m_s0 = m.stride(0); m_s1 = m.stride(1);
    }
    else if (h.dim() == 2 && h.stride(1) == 1 && m.stride(1) == 1)
    {
        T_eff = (int) h.size(0);
        h_s0 = 0; h_s1 = h.stride(0);
        m_s0 = 0; m_s1 = m.stride(0);
    }
    else
    {
        if (!h_use.is_contiguous()) h_use = h_use.contiguous();
        if (!m_use.is_contiguous()) m_use = m_use.contiguous();
        T_eff = (int) N64;
        h_s0 = 0; h_s1 = H64;
        m_s0 = 0; m_s1 = H64;
    }

    at::Tensor dw_use = down_w.is_contiguous() ? down_w : down_w.contiguous();
    at::Tensor fw_use = forget_w.is_contiguous() ? forget_w : forget_w.contiguous();
    at::Tensor gw_use = gain_w.is_contiguous() ? gain_w : gain_w.contiguous();
    if (gw_use.scalar_type() != fw_use.scalar_type())
        gw_use = gw_use.to(fw_use.scalar_type()).contiguous();

    const int h_tag = dtype_tag(h_use.scalar_type(), "inkling2_message_gate_mix h");
    const int m_tag = dtype_tag(m_use.scalar_type(), "inkling2_message_gate_mix m");
    const int dw_tag = dtype_tag(dw_use.scalar_type(), "inkling2_message_gate_mix down_w");
    const int fg_tag = dtype_tag(fw_use.scalar_type(), "inkling2_message_gate_mix forget_w");
    const int N = (int) N64;

    // Phase 1: compute g (N, R)
    const char* fast_env = std::getenv("EXL3_INKLING2_MSG_GATE_FAST");
    const bool msg_gate_fast = !(fast_env != nullptr && fast_env[0] == '0' && fast_env[1] == '\0');

    at::Tensor g;
    at::Tensor g_raw;
    const bool hm_vec4_aligned =
        (H % 4 == 0) &&
        (h_s0 % 4 == 0) && (h_s1 % 4 == 0) &&
        (m_s0 % 4 == 0) && (m_s1 % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(h_use.data_ptr()) % (4 * dtype_elem_size(h_tag)) == 0) &&
        (reinterpret_cast<uintptr_t>(m_use.data_ptr()) % (4 * dtype_elem_size(m_tag)) == 0);
    const bool p1_aligned =
        hm_vec4_aligned &&
        (reinterpret_cast<uintptr_t>(dw_use.data_ptr()) % (4 * dtype_elem_size(dw_tag)) == 0);

    if (N <= 16 && p1_aligned)
    {
        g = at::empty({N64, R64}, h.options().dtype(at::kFloat));
        #define LAUNCH_P1(BN, WT) \
            inkling2_msg_gate_phase1_kernel<BN, WT><<<dim3(R, CEIL_DIVIDE(N, BN)), 256, 0, stream>>>( \
                h_use.data_ptr(), m_use.data_ptr(), dw_use.data_ptr(), g.data_ptr<float>(), \
                h_tag, m_tag, N, T_eff, H, R, h_s0, h_s1, m_s0, m_s1, eps)
        if (N == 1)
        {
            if (dw_tag == DT_BF16) LAUNCH_P1(1, DT_BF16);
            else if (dw_tag == DT_F16) LAUNCH_P1(1, DT_F16);
            else LAUNCH_P1(1, DT_F32);
        }
        else
        {
            if (dw_tag == DT_BF16) LAUNCH_P1(8, DT_BF16);
            else if (dw_tag == DT_F16) LAUNCH_P1(8, DT_F16);
            else LAUNCH_P1(8, DT_F32);
        }
        #undef LAUNCH_P1
        cuda_check(cudaPeekAtLastError());
    }
    else
    {
        at::Tensor cat = at::empty({N64, 2 * H64}, h.options().dtype(dw_use.scalar_type()));
        const bool cat_vec4 =
            hm_vec4_aligned &&
            (reinterpret_cast<uintptr_t>(cat.data_ptr()) % (4 * dtype_elem_size(dw_tag)) == 0);
        inkling2_msg_gate_prep_cat_kernel<<<N, 256, 0, stream>>>(
            h_use.data_ptr(), m_use.data_ptr(), cat.data_ptr(),
            h_tag, m_tag, dw_tag, T_eff, H, h_s0, h_s1, m_s0, m_s1, cat_vec4 ? 1 : 0, eps
        );
        cuda_check(cudaPeekAtLastError());
        g_raw = at::linear(cat, dw_use);
    }

    // Fast prefill Phase 2 (N > 16): BLAS/WMMA GEMM for [forget_w; gain_w] @ g +
    // single fused tanh / mix / optional RMSNorm -> FP16 epilogue (zero out_f32 round-trip).
    if (N > 16 && msg_gate_fast)
    {
        at::Tensor g_w = g_raw.defined() ? g_raw : g;
        if (g_w.scalar_type() != fw_use.scalar_type())
            g_w = g_w.to(fw_use.scalar_type());

        const bool stacked_fg =
            fw_use.storage().is_alias_of(gw_use.storage()) &&
            (reinterpret_cast<const uint8_t*>(gw_use.data_ptr()) ==
             reinterpret_cast<const uint8_t*>(fw_use.data_ptr()) + fw_use.nbytes());

        at::Tensor fg_gg, fg_pre, gg_pre;
        const void* fg_ptr = nullptr;
        const void* gg_ptr = nullptr;
        int64_t fg_row_stride = H64;
        int pre_tag = fg_tag;

        if (stacked_fg)
        {
            at::Tensor fg_w = at::from_blob(fw_use.data_ptr(), {2 * H64, R64}, fw_use.options());
            fg_gg = at::linear(g_w, fg_w);
            if (!fg_gg.is_contiguous()) fg_gg = fg_gg.contiguous();
            pre_tag = dtype_tag(fg_gg.scalar_type(), "inkling2_message_gate_mix fg_gg");
            fg_ptr = fg_gg.data_ptr();
            gg_ptr = static_cast<const uint8_t*>(fg_gg.data_ptr()) + (size_t) H * dtype_elem_size(pre_tag);
            fg_row_stride = 2 * H64;
        }
        else
        {
            fg_pre = at::linear(g_w, fw_use);
            gg_pre = at::linear(g_w, gw_use);
            if (!fg_pre.is_contiguous()) fg_pre = fg_pre.contiguous();
            if (!gg_pre.is_contiguous()) gg_pre = gg_pre.contiguous();
            if (gg_pre.scalar_type() != fg_pre.scalar_type())
                gg_pre = gg_pre.to(fg_pre.scalar_type()).contiguous();
            pre_tag = dtype_tag(fg_pre.scalar_type(), "inkling2_message_gate_mix fg_pre");
            fg_ptr = fg_pre.data_ptr();
            gg_ptr = gg_pre.data_ptr();
            fg_row_stride = H64;
        }

        at::Tensor out = at::empty(h.sizes(), h.options().dtype(has_norm ? at::kHalf : at::kFloat));
        const size_t pre_align = 4 * dtype_elem_size(pre_tag);
        const size_t out_align = has_norm ? 8 : 16;
        bool epi_vec4 =
            hm_vec4_aligned &&
            (fg_row_stride % 4 == 0) &&
            (reinterpret_cast<uintptr_t>(fg_ptr) % pre_align == 0) &&
            (reinterpret_cast<uintptr_t>(gg_ptr) % pre_align == 0) &&
            (reinterpret_cast<uintptr_t>(out.data_ptr()) % out_align == 0);
        if (has_norm)
        {
            if (reinterpret_cast<uintptr_t>(nw_use.data_ptr()) % (4 * dtype_elem_size(nw_tag)) != 0)
                epi_vec4 = false;
        }

        const void* nw_ptr = has_norm ? nw_use.data_ptr() : nullptr;
        #define LAUNCH_EPI(HN, PT) \
            inkling2_msg_gate_epilogue_kernel<HN, PT><<<N, 256, 0, stream>>>( \
                h_use.data_ptr(), m_use.data_ptr(), fg_ptr, gg_ptr, nw_ptr, out.data_ptr(), \
                h_tag, m_tag, nw_tag, T_eff, H, fg_row_stride, h_s0, h_s1, m_s0, m_s1, \
                epi_vec4 ? 1 : 0, eps)
        if (has_norm)
        {
            if (pre_tag == DT_BF16) LAUNCH_EPI(true, DT_BF16);
            else if (pre_tag == DT_F16) LAUNCH_EPI(true, DT_F16);
            else LAUNCH_EPI(true, DT_F32);
        }
        else
        {
            if (pre_tag == DT_BF16) LAUNCH_EPI(false, DT_BF16);
            else if (pre_tag == DT_F16) LAUNCH_EPI(false, DT_F16);
            else LAUNCH_EPI(false, DT_F32);
        }
        #undef LAUNCH_EPI
        cuda_check(cudaPeekAtLastError());
        return out;
    }

    if (!g.defined())
    {
        g = g_raw;
        if (g.scalar_type() != at::kFloat) g = g.to(at::kFloat);
        if (!g.is_contiguous()) g = g.contiguous();
    }

    // Phase 2 (decode N <= 16 or EXL3_INKLING2_MSG_GATE_FAST=0):
    // fg = tanh(forget_w @ g), gg = tanh(gain_w @ g), out_f32 = (1-fg)*h + gg*m
    at::Tensor out_f32 = at::empty(h.sizes(), h.options().dtype(at::kFloat));
    const bool vec8_ok =
        (R % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(fw_use.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(gw_use.data_ptr()) % 16 == 0);

    #define LAUNCH_P2(BN, WT) \
        inkling2_msg_gate_phase2_kernel<BN, WT><<<dim3(CEIL_DIVIDE(H, 32), CEIL_DIVIDE(N, BN)), 256, 0, stream>>>( \
            h_use.data_ptr(), m_use.data_ptr(), g.data_ptr<float>(), \
            fw_use.data_ptr(), gw_use.data_ptr(), out_f32.data_ptr<float>(), \
            h_tag, m_tag, N, T_eff, H, R, vec8_ok ? 1 : 0, h_s0, h_s1, m_s0, m_s1)

    if (N == 1)
    {
        if (fg_tag == DT_BF16) LAUNCH_P2(1, DT_BF16);
        else if (fg_tag == DT_F16) LAUNCH_P2(1, DT_F16);
        else LAUNCH_P2(1, DT_F32);
    }
    else
    {
        if (fg_tag == DT_BF16) LAUNCH_P2(8, DT_BF16);
        else if (fg_tag == DT_F16) LAUNCH_P2(8, DT_F16);
        else LAUNCH_P2(8, DT_F32);
    }
    #undef LAUNCH_P2
    cuda_check(cudaPeekAtLastError());

    if (!has_norm) return out_f32;

    // Optional fused trailing RMSNorm -> FP16 output
    at::Tensor out_f16 = at::empty(h.sizes(), h.options().dtype(at::kHalf));
    const bool rn_vec4 =
        (H % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(nw_use.data_ptr()) % (4 * dtype_elem_size(nw_tag)) == 0);
    const int threads = rn_vec4 ? MIN(1024, MAX(32, CEIL_DIVIDE(H / 4, 32) * 32)) : 256;
    inkling2_rmsnorm_f32_to_f16_kernel<<<N, threads, 0, stream>>>(
        out_f32.data_ptr<float>(), nw_use.data_ptr(),
        static_cast<half*>(out_f16.data_ptr()),
        H, nw_tag, rn_vec4 ? 1 : 0, eps
    );
    cuda_check(cudaPeekAtLastError());
    return out_f16;
}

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
    float eps,
    const c10::optional<at::Tensor>& norm_w
)
{
    TORCH_CHECK(h_q.is_cuda() && h_k.is_cuda() && h_v.is_cuda() &&
                m_q.is_cuda() && m_k.is_cuda() && m_v.is_cuda(),
                "inkling2_message_gate_mix_qkv: all h/m inputs must be CUDA/HIP tensors");
    TORCH_CHECK(h_q.dim() >= 2 &&
                h_k.sizes() == h_q.sizes() && h_v.sizes() == h_q.sizes() &&
                m_q.sizes() == h_q.sizes() && m_k.sizes() == h_q.sizes() && m_v.sizes() == h_q.sizes(),
                "inkling2_message_gate_mix_qkv: all h/m shapes must match and have dim >= 2");

    const at::cuda::OptionalCUDAGuard device_guard(h_q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t H64 = h_q.size(-1);
    const int64_t N64 = h_q.numel() / H64;
    const bool has_norm = norm_w.has_value() && norm_w.value().defined();

    if (N64 == 0)
    {
        auto opts = h_q.options().dtype(has_norm ? at::kHalf : at::kFloat);
        return std::make_tuple(
            at::empty(h_q.sizes(), opts),
            at::empty(h_k.sizes(), opts),
            at::empty(h_v.sizes(), opts)
        );
    }

    at::Tensor nw_use;
    int nw_tag = DT_F16;
    bool nw_per_branch = false;
    if (has_norm)
    {
        nw_use = norm_w.value().is_contiguous() ? norm_w.value() : norm_w.value().contiguous();
        TORCH_CHECK(nw_use.device() == h_q.device(), "inkling2_message_gate_mix_qkv: norm_w device mismatch");
        nw_tag = dtype_tag(nw_use.scalar_type(), "inkling2_message_gate_mix_qkv norm_w");
        if (nw_use.dim() == 1 && nw_use.size(0) == H64)
        {
            nw_per_branch = false;
        }
        else if (nw_use.dim() == 2 && nw_use.size(0) == 3 && nw_use.size(1) == H64)
        {
            nw_per_branch = true;
        }
        else
        {
            TORCH_CHECK(false, "inkling2_message_gate_mix_qkv: norm_w must be (H,) or (3, H)");
        }
    }

    auto fallback_3 = [&]() {
        c10::optional<at::Tensor> nw_q = c10::nullopt;
        c10::optional<at::Tensor> nw_k = c10::nullopt;
        c10::optional<at::Tensor> nw_v = c10::nullopt;
        if (has_norm)
        {
            if (nw_per_branch)
            {
                nw_q = nw_use[0];
                nw_k = nw_use[1];
                nw_v = nw_use[2];
            }
            else
            {
                nw_q = nw_use;
                nw_k = nw_use;
                nw_v = nw_use;
            }
        }
        return std::make_tuple(
            inkling2_message_gate_mix(h_q, m_q, q_down_w, q_forget_w, q_gain_w, eps, nw_q),
            inkling2_message_gate_mix(h_k, m_k, k_down_w, k_forget_w, k_gain_w, eps, nw_k),
            inkling2_message_gate_mix(h_v, m_v, v_down_w, v_forget_w, v_gain_w, eps, nw_v)
        );
    };

    // Prefill (N > 16): run verified 2.94x GEMM + fused epilogue per branch inside C++
    // (saves Python crossings while keeping temporary scratch bounded to 1 branch for 256K VRAM).
    if (N64 > 16) return fallback_3();

    const at::Tensor* h_in[3]  = {&h_q, &h_k, &h_v};
    const at::Tensor* m_in[3]  = {&m_q, &m_k, &m_v};
    const at::Tensor* dw_in[3] = {&q_down_w, &k_down_w, &v_down_w};
    const at::Tensor* fw_in[3] = {&q_forget_w, &k_forget_w, &v_forget_w};
    const at::Tensor* gw_in[3] = {&q_gain_w, &k_gain_w, &v_gain_w};

    const int64_t R64 = q_down_w.size(0);
    for (int br = 0; br < 3; ++br)
    {
        TORCH_CHECK(dw_in[br]->dim() == 2 && fw_in[br]->dim() == 2 && gw_in[br]->dim() == 2,
                    "inkling2_message_gate_mix_qkv: weights must be 2D");
        TORCH_CHECK(dw_in[br]->size(1) == 2 * H64,
                    "inkling2_message_gate_mix_qkv: down_w must be (R, 2*H)");
        TORCH_CHECK(fw_in[br]->size(0) == H64 && fw_in[br]->size(1) == dw_in[br]->size(0),
                    "inkling2_message_gate_mix_qkv: forget_w shape");
        TORCH_CHECK(gw_in[br]->size(0) == H64 && gw_in[br]->size(1) == dw_in[br]->size(0),
                    "inkling2_message_gate_mix_qkv: gain_w shape");
        if (dw_in[br]->size(0) != R64) return fallback_3();
    }

    at::Tensor h_use[3], m_use[3], dw_use[3], fw_use[3], gw_use[3];
    int T_eff = (int) N64;
    if (h_q.dim() == 3) T_eff = (int) h_q.size(1);
    else if (h_q.dim() == 2) T_eff = (int) h_q.size(0);

    MsgGateQkvP1Args p1_args{};
    MsgGateQkvP2Args p2_args{};

    int dw_tag_common = -1;
    int fg_tag_common = -1;
    bool p1_aligned_all = (H64 % 4 == 0);
    bool vec8_ok_all = (R64 % 8 == 0);

    for (int br = 0; br < 3; ++br)
    {
        h_use[br] = *h_in[br];
        m_use[br] = *m_in[br];

        int64_t hs0 = 0, hs1 = H64;
        int64_t ms0 = 0, ms1 = H64;
        if (h_use[br].dim() == 3 && h_use[br].stride(2) == 1)
        {
            hs0 = h_use[br].stride(0); hs1 = h_use[br].stride(1);
        }
        else if (h_use[br].dim() == 2 && h_use[br].stride(1) == 1)
        {
            hs0 = 0; hs1 = h_use[br].stride(0);
        }
        else
        {
            if (!h_use[br].is_contiguous()) h_use[br] = h_use[br].contiguous();
            hs0 = (h_use[br].dim() == 3) ? h_use[br].stride(0) : 0;
            hs1 = H64;
        }

        if (m_use[br].dim() == 3 && m_use[br].stride(2) == 1)
        {
            ms0 = m_use[br].stride(0); ms1 = m_use[br].stride(1);
        }
        else if (m_use[br].dim() == 2 && m_use[br].stride(1) == 1)
        {
            ms0 = 0; ms1 = m_use[br].stride(0);
        }
        else
        {
            if (!m_use[br].is_contiguous()) m_use[br] = m_use[br].contiguous();
            ms0 = (m_use[br].dim() == 3) ? m_use[br].stride(0) : 0;
            ms1 = H64;
        }

        dw_use[br] = dw_in[br]->is_contiguous() ? *dw_in[br] : dw_in[br]->contiguous();
        fw_use[br] = fw_in[br]->is_contiguous() ? *fw_in[br] : fw_in[br]->contiguous();
        gw_use[br] = gw_in[br]->is_contiguous() ? *gw_in[br] : gw_in[br]->contiguous();
        if (gw_use[br].scalar_type() != fw_use[br].scalar_type())
            gw_use[br] = gw_use[br].to(fw_use[br].scalar_type()).contiguous();

        int ht = dtype_tag(h_use[br].scalar_type(), "inkling2_message_gate_mix_qkv h");
        int mt = dtype_tag(m_use[br].scalar_type(), "inkling2_message_gate_mix_qkv m");
        int dwt = dtype_tag(dw_use[br].scalar_type(), "inkling2_message_gate_mix_qkv down_w");
        int fgt = dtype_tag(fw_use[br].scalar_type(), "inkling2_message_gate_mix_qkv forget_w");

        if (br == 0) { dw_tag_common = dwt; fg_tag_common = fgt; }
        else if (dwt != dw_tag_common || fgt != fg_tag_common) return fallback_3();

        if ((hs0 % 4 != 0) || (hs1 % 4 != 0) || (ms0 % 4 != 0) || (ms1 % 4 != 0) ||
            (reinterpret_cast<uintptr_t>(h_use[br].data_ptr()) % (4 * dtype_elem_size(ht)) != 0) ||
            (reinterpret_cast<uintptr_t>(m_use[br].data_ptr()) % (4 * dtype_elem_size(mt)) != 0) ||
            (reinterpret_cast<uintptr_t>(dw_use[br].data_ptr()) % (4 * dtype_elem_size(dwt)) != 0))
        {
            p1_aligned_all = false;
        }

        if ((reinterpret_cast<uintptr_t>(fw_use[br].data_ptr()) % 16 != 0) ||
            (reinterpret_cast<uintptr_t>(gw_use[br].data_ptr()) % 16 != 0))
        {
            vec8_ok_all = false;
        }

        p1_args.h_ptr[br] = h_use[br].data_ptr();
        p1_args.m_ptr[br] = m_use[br].data_ptr();
        p1_args.down_w[br] = dw_use[br].data_ptr();
        p1_args.h_tag[br] = ht;
        p1_args.m_tag[br] = mt;
        p1_args.h_s0[br] = hs0;
        p1_args.h_s1[br] = hs1;
        p1_args.m_s0[br] = ms0;
        p1_args.m_s1[br] = ms1;

        p2_args.h_ptr[br] = h_use[br].data_ptr();
        p2_args.m_ptr[br] = m_use[br].data_ptr();
        p2_args.forget_w[br] = fw_use[br].data_ptr();
        p2_args.gain_w[br] = gw_use[br].data_ptr();
        p2_args.h_tag[br] = ht;
        p2_args.m_tag[br] = mt;
        p2_args.h_s0[br] = hs0;
        p2_args.h_s1[br] = hs1;
        p2_args.m_s0[br] = ms0;
        p2_args.m_s1[br] = ms1;
    }

    if (!p1_aligned_all) return fallback_3();

    const int N = (int) N64;
    const int H = (int) H64;
    const int R = (int) R64;

    // Batched Phase 1: 1 launch for Q, K, V (grid.z = 3)
    at::Tensor g_all = at::empty({3, N64, R64}, h_q.options().dtype(at::kFloat));
    #define LAUNCH_QKV_P1(BN, WT) \
        inkling2_msg_gate_qkv_phase1_kernel<BN, WT><<<dim3(R, CEIL_DIVIDE(N, BN), 3), 256, 0, stream>>>( \
            p1_args, g_all.data_ptr<float>(), N, T_eff, H, R, eps)
    if (N == 1)
    {
        if (dw_tag_common == DT_BF16) LAUNCH_QKV_P1(1, DT_BF16);
        else if (dw_tag_common == DT_F16) LAUNCH_QKV_P1(1, DT_F16);
        else LAUNCH_QKV_P1(1, DT_F32);
    }
    else
    {
        if (dw_tag_common == DT_BF16) LAUNCH_QKV_P1(8, DT_BF16);
        else if (dw_tag_common == DT_F16) LAUNCH_QKV_P1(8, DT_F16);
        else LAUNCH_QKV_P1(8, DT_F32);
    }
    #undef LAUNCH_QKV_P1
    cuda_check(cudaPeekAtLastError());

    // Batched Phase 2: 1 launch for Q, K, V (grid.z = 3)
    std::vector<int64_t> out_all_sizes;
    out_all_sizes.reserve(h_q.dim() + 1);
    out_all_sizes.push_back(3);
    for (int64_t s : h_q.sizes()) out_all_sizes.push_back(s);

    at::Tensor out_f32_all = at::empty(out_all_sizes, h_q.options().dtype(at::kFloat));
    at::Tensor out_f32[3] = {out_f32_all[0], out_f32_all[1], out_f32_all[2]};
    for (int br = 0; br < 3; ++br) p2_args.out_f32[br] = out_f32[br].data_ptr<float>();

    #define LAUNCH_QKV_P2(BN, WT) \
        inkling2_msg_gate_qkv_phase2_kernel<BN, WT><<<dim3(CEIL_DIVIDE(H, 32), CEIL_DIVIDE(N, BN), 3), 256, 0, stream>>>( \
            p2_args, g_all.data_ptr<float>(), N, T_eff, H, R, vec8_ok_all ? 1 : 0)
    if (N == 1)
    {
        if (fg_tag_common == DT_BF16) LAUNCH_QKV_P2(1, DT_BF16);
        else if (fg_tag_common == DT_F16) LAUNCH_QKV_P2(1, DT_F16);
        else LAUNCH_QKV_P2(1, DT_F32);
    }
    else
    {
        if (fg_tag_common == DT_BF16) LAUNCH_QKV_P2(8, DT_BF16);
        else if (fg_tag_common == DT_F16) LAUNCH_QKV_P2(8, DT_F16);
        else LAUNCH_QKV_P2(8, DT_F32);
    }
    #undef LAUNCH_QKV_P2
    cuda_check(cudaPeekAtLastError());

    if (!has_norm)
        return std::make_tuple(out_f32[0], out_f32[1], out_f32[2]);

    // Batched trailing RMSNorm -> FP16: 1 launch for Q, K, V (grid.y = 3)
    at::Tensor out_f16_all = at::empty(out_all_sizes, h_q.options().dtype(at::kHalf));
    at::Tensor out_f16[3] = {out_f16_all[0], out_f16_all[1], out_f16_all[2]};
    MsgGateQkvNormArgs norm_args{};
    bool rn_vec4 = (H % 4 == 0);
    const size_t nw_align = 4 * dtype_elem_size(nw_tag);
    for (int br = 0; br < 3; ++br)
    {
        norm_args.x_ptr[br] = out_f32[br].data_ptr<float>();
        norm_args.w_ptr[br] = nw_per_branch
            ? static_cast<const uint8_t*>(nw_use.data_ptr()) + (size_t) br * H * dtype_elem_size(nw_tag)
            : nw_use.data_ptr();
        norm_args.y_ptr[br] = static_cast<half*>(out_f16[br].data_ptr());
        if ((reinterpret_cast<uintptr_t>(norm_args.x_ptr[br]) % 16 != 0) ||
            (reinterpret_cast<uintptr_t>(norm_args.w_ptr[br]) % nw_align != 0) ||
            (reinterpret_cast<uintptr_t>(norm_args.y_ptr[br]) % 8 != 0))
        {
            rn_vec4 = false;
        }
    }
    const int threads = rn_vec4 ? MIN(1024, MAX(32, CEIL_DIVIDE(H / 4, 32) * 32)) : 256;
    inkling2_rmsnorm_qkv_f32_to_f16_kernel<<<dim3(N, 3), threads, 0, stream>>>(
        norm_args, H, nw_tag, rn_vec4 ? 1 : 0, eps
    );
    cuda_check(cudaPeekAtLastError());
    return std::make_tuple(out_f16[0], out_f16[1], out_f16[2]);
}

at::Tensor inkling2_static_sconv(
    const at::Tensor& x,
    const at::Tensor& weight_c_k,
    const c10::optional<at::Tensor>& conv_buf,
    const c10::optional<at::Tensor>& slots,
    bool save_history,
    float inv_scale,
    bool out_fp16,
    const c10::optional<at::Tensor>& residual_add
)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 3, "inkling2_static_sconv: x must be 3D CUDA/HIP tensor (B, T, C)");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int B = (int) x.size(0);
    const int T = (int) x.size(1);
    const int C = (int) x.size(2);
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(out_fp16 ? at::kHalf : at::kFloat));
    if (B == 0 || T == 0 || C == 0) return out;

    at::Tensor x_use = x.is_contiguous() ? x : x.contiguous();
    at::Tensor w_use = (weight_c_k.scalar_type() == at::kFloat) ? weight_c_k : weight_c_k.to(at::kFloat);
    if (!w_use.is_contiguous()) w_use = w_use.contiguous();
    TORCH_CHECK(w_use.dim() == 2 && w_use.size(0) == C, "inkling2_static_sconv: weight_c_k must be (C, K)");
    const int K = (int) w_use.size(1);
    TORCH_CHECK(K >= 1 && K <= SCONV_MAX_K, "inkling2_static_sconv: K must be in 1..8");

    const int x_tag = dtype_tag(x_use.scalar_type(), "inkling2_static_sconv x");

    at::Tensor res_use;
    const void* res_ptr = nullptr;
    int res_tag = DT_F32;
    if (residual_add.has_value() && residual_add.value().defined())
    {
        res_use = residual_add.value().is_contiguous() ? residual_add.value() : residual_add.value().contiguous();
        TORCH_CHECK(res_use.is_cuda() && res_use.device() == x.device() && res_use.sizes() == x.sizes(),
                    "inkling2_static_sconv: residual_add must match x device and shape");
        res_tag = dtype_tag(res_use.scalar_type(), "inkling2_static_sconv residual_add");
        res_ptr = res_use.data_ptr();
    }

    float* buf_ptr = nullptr;
    const void* slots_ptr = nullptr;
    int slots_i64 = 1;
    int hist_len = 0;
    at::Tensor slots_use;
    if (conv_buf.has_value() && conv_buf.value().defined() && slots.has_value() && slots.value().defined())
    {
        const at::Tensor& cb = conv_buf.value();
        TORCH_CHECK(cb.is_cuda() && cb.is_contiguous() && cb.scalar_type() == at::kFloat,
                    "inkling2_static_sconv: conv_buf must be contiguous float32 on GPU");
        TORCH_CHECK(cb.dim() == 3 && cb.size(1) == C && cb.size(2) >= K - 1,
                    "inkling2_static_sconv: conv_buf shape mismatch");
        slots_use = slots.value().is_contiguous() ? slots.value() : slots.value().contiguous();
        TORCH_CHECK(slots_use.is_cuda() && slots_use.numel() >= B,
                    "inkling2_static_sconv: slots must be on GPU with >= B entries");
        if (slots_use.scalar_type() == at::kLong) slots_i64 = 1;
        else if (slots_use.scalar_type() == at::kInt) slots_i64 = 0;
        else TORCH_CHECK(false, "inkling2_static_sconv: slots must be int64 or int32");
        buf_ptr = cb.data_ptr<float>();
        slots_ptr = slots_use.data_ptr();
        hist_len = (int) cb.size(2);
    }

    if (T <= 32)
    {
        dim3 grid(CEIL_DIVIDE(C, 64), B);
        inkling2_static_sconv_fused_kernel<<<grid, 64, 0, stream>>>(
            x_use.data_ptr(), w_use.data_ptr<float>(), buf_ptr, slots_ptr, res_ptr, out.data_ptr(),
            x_tag, res_tag, out_fp16 ? 1 : 0, slots_i64, B, T, C, K, hist_len, save_history ? 1 : 0, inv_scale
        );
    }
    else
    {
        dim3 grid_c(CEIL_DIVIDE(C, 64), CEIL_DIVIDE(T, 16), B);
        inkling2_static_sconv_tiled_kernel<<<grid_c, 64, 0, stream>>>(
            x_use.data_ptr(), w_use.data_ptr<float>(), buf_ptr, slots_ptr, res_ptr, out.data_ptr(),
            x_tag, res_tag, out_fp16 ? 1 : 0, slots_i64, B, T, C, K, hist_len, inv_scale
        );
        if (buf_ptr != nullptr)
        {
            dim3 grid_u(CEIL_DIVIDE(C, 64), B);
            inkling2_sconv_state_update_kernel<<<grid_u, 64, 0, stream>>>(
                x_use.data_ptr(), buf_ptr, slots_ptr,
                x_tag, slots_i64, B, T, C, K - 1, hist_len, save_history ? 1 : 0
            );
        }
    }

    cuda_check(cudaPeekAtLastError());
    return out;
}

std::tuple<at::Tensor, at::Tensor> inkling2_local_kv_sconv_norm(
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_weight_c_k,
    const at::Tensor& v_weight_c_k,
    const c10::optional<at::Tensor>& conv_k,
    const c10::optional<at::Tensor>& conv_v,
    const c10::optional<at::Tensor>& slots,
    bool save_history,
    float inv_scale,
    int num_kv_heads,
    int head_dim,
    float qk_l2_clip,
    float rms_eps
)
{
    TORCH_CHECK(k.is_cuda() && v.is_cuda() && k.device() == v.device(),
                "inkling2_local_kv_sconv_norm: k and v must be CUDA/HIP tensors on same device");
    TORCH_CHECK(num_kv_heads > 0 && head_dim > 0, "inkling2_local_kv_sconv_norm: invalid head geometry");
    const int C = num_kv_heads * head_dim;

    int B = 0, T = 0;
    if (k.dim() == 3)
    {
        B = (int) k.size(0); T = (int) k.size(1);
        TORCH_CHECK(k.size(2) == C, "inkling2_local_kv_sconv_norm: k last dim mismatch");
    }
    else if (k.dim() == 4)
    {
        B = (int) k.size(0); T = (int) k.size(1);
        TORCH_CHECK(k.size(2) == num_kv_heads && k.size(3) == head_dim,
                    "inkling2_local_kv_sconv_norm: k 4D shape mismatch");
    }
    else
    {
        TORCH_CHECK(false, "inkling2_local_kv_sconv_norm: k must be 3D or 4D");
    }
    TORCH_CHECK(v.sizes() == k.sizes(), "inkling2_local_kv_sconv_norm: v shape must match k");

    const at::cuda::OptionalCUDAGuard device_guard(k.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor k_out = at::empty({(int64_t) B, (int64_t) T, (int64_t) num_kv_heads, (int64_t) head_dim}, k.options().dtype(at::kHalf));
    at::Tensor v_out = at::empty({(int64_t) B, (int64_t) T, (int64_t) num_kv_heads, (int64_t) head_dim}, v.options().dtype(at::kHalf));
    if (B == 0 || T == 0) return std::make_tuple(k_out, v_out);

    // Support zero-copy strided (B, T, C) or (B, T, H, D) views when innermost dims are contiguous
    auto prep_kv_strided = [&](const at::Tensor& src, at::Tensor& dst, int64_t& s0, int64_t& s1) {
        if (src.dim() == 3 && src.stride(2) == 1)
        {
            dst = src;
            s0 = src.stride(0);
            s1 = src.stride(1);
        }
        else if (src.dim() == 4 && src.stride(3) == 1 && src.stride(2) == head_dim)
        {
            dst = src;
            s0 = src.stride(0);
            s1 = src.stride(1);
        }
        else
        {
            dst = src.is_contiguous() ? src : src.contiguous();
            s0 = (int64_t) T * C;
            s1 = (int64_t) C;
        }
    };
    at::Tensor k_use, v_use;
    int64_t k_s0 = 0, k_s1 = 0, v_s0 = 0, v_s1 = 0;
    prep_kv_strided(k, k_use, k_s0, k_s1);
    prep_kv_strided(v, v_use, v_s0, v_s1);

    at::Tensor kw_use = (k_weight_c_k.scalar_type() == at::kFloat) ? k_weight_c_k : k_weight_c_k.to(at::kFloat);
    if (!kw_use.is_contiguous()) kw_use = kw_use.contiguous();
    at::Tensor vw_use = (v_weight_c_k.scalar_type() == at::kFloat) ? v_weight_c_k : v_weight_c_k.to(at::kFloat);
    if (!vw_use.is_contiguous()) vw_use = vw_use.contiguous();
    TORCH_CHECK(kw_use.dim() == 2 && kw_use.size(0) == C && vw_use.sizes() == kw_use.sizes(),
                "inkling2_local_kv_sconv_norm: k_weight/v_weight must be matching (C, K)");
    const int K = (int) kw_use.size(1);
    TORCH_CHECK(K >= 1 && K <= SCONV_MAX_K, "inkling2_local_kv_sconv_norm: K must be in 1..8");

    if (head_dim > 256)
    {
        at::Tensor k_3d = (k_use.is_contiguous() ? k_use : k_use.contiguous()).view({(int64_t) B, (int64_t) T, (int64_t) C});
        at::Tensor v_3d = (v_use.is_contiguous() ? v_use : v_use.contiguous()).view({(int64_t) B, (int64_t) T, (int64_t) C});
        at::Tensor ks = inkling2_static_sconv(k_3d, kw_use, conv_k, slots, save_history, inv_scale, false, c10::nullopt);
        at::Tensor vs = inkling2_static_sconv(v_3d, vw_use, conv_v, slots, save_history, inv_scale, false, c10::nullopt);
        at::Tensor ko = inkling2_l2_clip(ks.view({(int64_t) B, (int64_t) T, (int64_t) num_kv_heads, (int64_t) head_dim}), qk_l2_clip, c10::nullopt, c10::nullopt);
        at::Tensor vv = vs.view({(int64_t) B, (int64_t) T, (int64_t) num_kv_heads, (int64_t) head_dim});
        at::Tensor vo = (vv * at::rsqrt(vv.square().mean({-1}, true) + rms_eps)).to(at::kHalf);
        return std::make_tuple(ko, vo);
    }

    const int k_tag = dtype_tag(k_use.scalar_type(), "inkling2_local_kv_sconv_norm k");
    const int v_tag = dtype_tag(v_use.scalar_type(), "inkling2_local_kv_sconv_norm v");

    float* ck_ptr = nullptr;
    float* cv_ptr = nullptr;
    int hist_len_k = 0;
    int hist_len_v = 0;
    const void* slots_ptr = nullptr;
    int slots_i64 = 1;
    at::Tensor slots_use;

    const bool has_slots = slots.has_value() && slots.value().defined();
    if (has_slots && ((conv_k.has_value() && conv_k.value().defined()) ||
                      (conv_v.has_value() && conv_v.value().defined())))
    {
        slots_use = slots.value().is_contiguous() ? slots.value() : slots.value().contiguous();
        TORCH_CHECK(slots_use.is_cuda() && slots_use.numel() >= B,
                    "inkling2_local_kv_sconv_norm: slots must be on GPU with >= B entries");
        if (slots_use.scalar_type() == at::kLong) slots_i64 = 1;
        else if (slots_use.scalar_type() == at::kInt) slots_i64 = 0;
        else TORCH_CHECK(false, "inkling2_local_kv_sconv_norm: slots must be int64 or int32");
        slots_ptr = slots_use.data_ptr();

        if (conv_k.has_value() && conv_k.value().defined())
        {
            const at::Tensor& cb = conv_k.value();
            TORCH_CHECK(cb.is_cuda() && cb.is_contiguous() && cb.scalar_type() == at::kFloat &&
                        cb.dim() == 3 && cb.size(1) == C && cb.size(2) >= K - 1,
                        "inkling2_local_kv_sconv_norm: conv_k shape/dtype mismatch");
            ck_ptr = cb.data_ptr<float>();
            hist_len_k = (int) cb.size(2);
        }
        if (conv_v.has_value() && conv_v.value().defined())
        {
            const at::Tensor& cb = conv_v.value();
            TORCH_CHECK(cb.is_cuda() && cb.is_contiguous() && cb.scalar_type() == at::kFloat &&
                        cb.dim() == 3 && cb.size(1) == C && cb.size(2) >= K - 1,
                        "inkling2_local_kv_sconv_norm: conv_v shape/dtype mismatch");
            cv_ptr = cb.data_ptr<float>();
            hist_len_v = (int) cb.size(2);
        }
    }

    const bool fast_d128_k4 = (head_dim <= 128 && K <= 4);
    if (T <= 32)
    {
        dim3 grid(num_kv_heads * 2, B);
        if (fast_d128_k4)
        {
            inkling2_local_kv_sconv_norm_fused_kernel<4, 4><<<grid, 32, 0, stream>>>(
                k_use.data_ptr(), v_use.data_ptr(),
                kw_use.data_ptr<float>(), vw_use.data_ptr<float>(),
                ck_ptr, cv_ptr, slots_ptr,
                static_cast<half*>(k_out.data_ptr()), static_cast<half*>(v_out.data_ptr()),
                k_tag, v_tag, slots_i64, B, T, num_kv_heads, head_dim, K,
                hist_len_k, hist_len_v, save_history ? 1 : 0, inv_scale, qk_l2_clip, rms_eps,
                k_s0, k_s1, v_s0, v_s1
            );
        }
        else
        {
            inkling2_local_kv_sconv_norm_fused_kernel<8, 8><<<grid, 32, 0, stream>>>(
                k_use.data_ptr(), v_use.data_ptr(),
                kw_use.data_ptr<float>(), vw_use.data_ptr<float>(),
                ck_ptr, cv_ptr, slots_ptr,
                static_cast<half*>(k_out.data_ptr()), static_cast<half*>(v_out.data_ptr()),
                k_tag, v_tag, slots_i64, B, T, num_kv_heads, head_dim, K,
                hist_len_k, hist_len_v, save_history ? 1 : 0, inv_scale, qk_l2_clip, rms_eps,
                k_s0, k_s1, v_s0, v_s1
            );
        }
    }
    else
    {
        dim3 grid_c(num_kv_heads * 2, CEIL_DIVIDE(T, 16), B);
        if (fast_d128_k4)
        {
            inkling2_local_kv_sconv_norm_tiled_kernel<4, 4><<<grid_c, 32, 0, stream>>>(
                k_use.data_ptr(), v_use.data_ptr(),
                kw_use.data_ptr<float>(), vw_use.data_ptr<float>(),
                ck_ptr, cv_ptr, slots_ptr,
                static_cast<half*>(k_out.data_ptr()), static_cast<half*>(v_out.data_ptr()),
                k_tag, v_tag, slots_i64, B, T, num_kv_heads, head_dim, K,
                hist_len_k, hist_len_v, inv_scale, qk_l2_clip, rms_eps,
                k_s0, k_s1, v_s0, v_s1
            );
        }
        else
        {
            inkling2_local_kv_sconv_norm_tiled_kernel<8, 8><<<grid_c, 32, 0, stream>>>(
                k_use.data_ptr(), v_use.data_ptr(),
                kw_use.data_ptr<float>(), vw_use.data_ptr<float>(),
                ck_ptr, cv_ptr, slots_ptr,
                static_cast<half*>(k_out.data_ptr()), static_cast<half*>(v_out.data_ptr()),
                k_tag, v_tag, slots_i64, B, T, num_kv_heads, head_dim, K,
                hist_len_k, hist_len_v, inv_scale, qk_l2_clip, rms_eps,
                k_s0, k_s1, v_s0, v_s1
            );
        }
        if (ck_ptr != nullptr || cv_ptr != nullptr)
        {
            dim3 grid_u(CEIL_DIVIDE(C, 64), 2, B);
            inkling2_sconv_kv_state_update_kernel<<<grid_u, 64, 0, stream>>>(
                k_use.data_ptr(), v_use.data_ptr(),
                ck_ptr, cv_ptr, slots_ptr,
                k_tag, v_tag, slots_i64, B, T, C, K - 1,
                hist_len_k, hist_len_v, save_history ? 1 : 0,
                k_s0, k_s1, v_s0, v_s1
            );
        }
    }

    cuda_check(cudaPeekAtLastError());
    return std::make_tuple(k_out, v_out);
}

at::Tensor inkling2_dynamic_sconv(
    const at::Tensor& x,
    const at::Tensor& dyn_w,
    const at::Tensor& static_w_hdk,
    const c10::optional<at::Tensor>& conv_buf,
    const c10::optional<at::Tensor>& slots,
    bool save_history,
    float inv_scale,
    bool out_fp16
)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 3, "inkling2_dynamic_sconv: x must be 3D CUDA/HIP tensor (B, T, C)");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int B = (int) x.size(0);
    const int T = (int) x.size(1);
    const int C = (int) x.size(2);
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(out_fp16 ? at::kHalf : at::kFloat));
    if (B == 0 || T == 0 || C == 0) return out;

    at::Tensor x_use = x.is_contiguous() ? x : x.contiguous();
    at::Tensor sw_use = (static_w_hdk.scalar_type() == at::kFloat) ? static_w_hdk : static_w_hdk.to(at::kFloat);
    if (!sw_use.is_contiguous()) sw_use = sw_use.contiguous();
    TORCH_CHECK(sw_use.dim() == 3, "inkling2_dynamic_sconv: static_w_hdk must be (H, D, K)");
    const int num_heads = (int) sw_use.size(0);
    const int head_dim = (int) sw_use.size(1);
    const int K = (int) sw_use.size(2);
    TORCH_CHECK(num_heads * head_dim == C, "inkling2_dynamic_sconv: H * D must equal C");
    TORCH_CHECK(K >= 1 && K <= SCONV_MAX_K, "inkling2_dynamic_sconv: K must be in 1..8");

    at::Tensor dw_use = (dyn_w.scalar_type() == at::kFloat) ? dyn_w : dyn_w.to(at::kFloat);
    if (!dw_use.is_contiguous()) dw_use = dw_use.contiguous();
    TORCH_CHECK(dw_use.numel() == (int64_t) B * T * num_heads * K,
                "inkling2_dynamic_sconv: dyn_w numel mismatch");

    const int x_tag = dtype_tag(x_use.scalar_type(), "inkling2_dynamic_sconv x");

    float* buf_ptr = nullptr;
    const void* slots_ptr = nullptr;
    int slots_i64 = 1;
    int hist_len = 0;
    at::Tensor slots_use;
    if (conv_buf.has_value() && conv_buf.value().defined() && slots.has_value() && slots.value().defined())
    {
        const at::Tensor& cb = conv_buf.value();
        TORCH_CHECK(cb.is_cuda() && cb.is_contiguous() && cb.scalar_type() == at::kFloat,
                    "inkling2_dynamic_sconv: conv_buf must be contiguous float32 on GPU");
        TORCH_CHECK(cb.dim() == 3 && cb.size(1) == C && cb.size(2) >= K - 1,
                    "inkling2_dynamic_sconv: conv_buf shape mismatch");
        slots_use = slots.value().is_contiguous() ? slots.value() : slots.value().contiguous();
        TORCH_CHECK(slots_use.is_cuda() && slots_use.numel() >= B,
                    "inkling2_dynamic_sconv: slots must be on GPU with >= B entries");
        if (slots_use.scalar_type() == at::kLong) slots_i64 = 1;
        else if (slots_use.scalar_type() == at::kInt) slots_i64 = 0;
        else TORCH_CHECK(false, "inkling2_dynamic_sconv: slots must be int64 or int32");
        buf_ptr = cb.data_ptr<float>();
        slots_ptr = slots_use.data_ptr();
        hist_len = (int) cb.size(2);
    }

    if (T <= 32)
    {
        dim3 grid(CEIL_DIVIDE(C, 64), B);
        inkling2_dynamic_sconv_fused_kernel<<<grid, 64, 0, stream>>>(
            x_use.data_ptr(), dw_use.data_ptr<float>(), sw_use.data_ptr<float>(),
            buf_ptr, slots_ptr, out.data_ptr(),
            x_tag, out_fp16 ? 1 : 0, slots_i64, B, T, C, num_heads, head_dim, K, hist_len,
            save_history ? 1 : 0, inv_scale
        );
    }
    else
    {
        dim3 grid_c(CEIL_DIVIDE(C, 64), CEIL_DIVIDE(T, 16), B);
        inkling2_dynamic_sconv_tiled_kernel<<<grid_c, 64, 0, stream>>>(
            x_use.data_ptr(), dw_use.data_ptr<float>(), sw_use.data_ptr<float>(),
            buf_ptr, slots_ptr, out.data_ptr(),
            x_tag, out_fp16 ? 1 : 0, slots_i64, B, T, C, num_heads, head_dim, K, hist_len, inv_scale
        );
        if (buf_ptr != nullptr)
        {
            dim3 grid_u(CEIL_DIVIDE(C, 64), B);
            inkling2_sconv_state_update_kernel<<<grid_u, 64, 0, stream>>>(
                x_use.data_ptr(), buf_ptr, slots_ptr,
                x_tag, slots_i64, B, T, C, K - 1, hist_len, save_history ? 1 : 0
            );
        }
    }

    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_small_linear_f32(
    const at::Tensor& x,
    const at::Tensor& weight
)
{
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && weight.dim() == 2,
                "inkling2_small_linear_f32: invalid tensors");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t K64 = x.size(-1);
    const int64_t N64 = weight.size(0);
    TORCH_CHECK(weight.size(1) == K64, "inkling2_small_linear_f32: K mismatch");
    const int64_t M64 = x.numel() / K64;

    std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end() - 1);
    out_sizes.push_back(N64);
    if (M64 == 0) return at::empty(out_sizes, x.options().dtype(at::kFloat));

    at::Tensor x_use = x.is_contiguous() ? x : x.contiguous();
    at::Tensor w_use = weight.is_contiguous() ? weight : weight.contiguous();
    const int x_tag = dtype_tag(x_use.scalar_type(), "inkling2_small_linear_f32 x");
    const int w_tag = dtype_tag(w_use.scalar_type(), "inkling2_small_linear_f32 weight");

    const bool fast_ok =
        (M64 <= 16) && (K64 % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(x_use.data_ptr()) % (4 * dtype_elem_size(x_tag)) == 0) &&
        (reinterpret_cast<uintptr_t>(w_use.data_ptr()) % (4 * dtype_elem_size(w_tag)) == 0);

    if (!fast_ok)
    {
        at::Tensor xc = (x_use.scalar_type() == w_use.scalar_type()) ? x_use : x_use.to(w_use.scalar_type());
        at::Tensor y = at::linear(xc, w_use);
        return (y.scalar_type() == at::kFloat) ? y : y.to(at::kFloat);
    }

    at::Tensor out = at::empty(out_sizes, x.options().dtype(at::kFloat));
    const int M = (int) M64;
    const int N = (int) N64;
    const int K = (int) K64;

    #define LAUNCH_SL(BM, WT) \
        inkling2_small_linear_f32_kernel<BM, WT><<<dim3(N, CEIL_DIVIDE(M, BM)), 256, 0, stream>>>( \
            x_use.data_ptr(), w_use.data_ptr(), out.data_ptr<float>(), x_tag, M, N, K)
    if (M == 1)
    {
        if (w_tag == DT_BF16) LAUNCH_SL(1, DT_BF16);
        else if (w_tag == DT_F16) LAUNCH_SL(1, DT_F16);
        else LAUNCH_SL(1, DT_F32);
    }
    else
    {
        if (w_tag == DT_BF16) LAUNCH_SL(8, DT_BF16);
        else if (w_tag == DT_F16) LAUNCH_SL(8, DT_F16);
        else LAUNCH_SL(8, DT_F32);
    }
    #undef LAUNCH_SL
    cuda_check(cudaPeekAtLastError());
    return out;
}

static void parse_l2_clip_scale(
    const c10::optional<at::Tensor>& scale,
    const c10::Device& dev,
    int H,
    int D,
    const char* name,
    at::Tensor& s_use,
    const void*& scale_ptr,
    int& scale_mode,
    int& scale_tag
)
{
    scale_ptr = nullptr;
    scale_mode = 0;
    scale_tag = DT_F32;
    if (scale.has_value() && scale.value().defined())
    {
        s_use = scale.value().is_contiguous() ? scale.value() : scale.value().contiguous();
        TORCH_CHECK(s_use.device() == dev, name, ": scale device mismatch");
        scale_tag = dtype_tag(s_use.scalar_type(), name);
        scale_ptr = s_use.data_ptr();
        const int64_t sn = s_use.numel();
        if (sn == 1)
            scale_mode = 1;
        else if (sn == (int64_t) H * D)
            scale_mode = 4;
        else if (sn == H && s_use.dim() >= 2 && s_use.size(-1) == 1 && s_use.size(-2) == H)
            scale_mode = 3;
        else if (sn == D && s_use.size(-1) == D)
            scale_mode = 2;
        else
            TORCH_CHECK(false, name, ": unsupported scale shape for (B, T, H, D)");
    }
}

at::Tensor inkling2_l2_clip(
    const at::Tensor& x,
    float threshold,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& tau
)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 4, "inkling2_l2_clip: x must be 4D CUDA/HIP tensor (B, T, H, D)");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int B = (int) x.size(0);
    const int T = (int) x.size(1);
    const int H = (int) x.size(2);
    const int D = (int) x.size(3);
    at::Tensor out = at::empty(x.sizes(), x.options().dtype(at::kHalf));
    const int R_tot = B * T * H;
    if (R_tot == 0 || D == 0) return out;

    at::Tensor x_use = x.is_contiguous() ? x : x.contiguous();
    const int x_tag = dtype_tag(x_use.scalar_type(), "inkling2_l2_clip x");

    at::Tensor s_use;
    const void* scale_ptr = nullptr;
    int scale_mode = 0;
    int scale_tag = DT_F32;
    parse_l2_clip_scale(scale, x.device(), H, D, "inkling2_l2_clip", s_use, scale_ptr, scale_mode, scale_tag);

    at::Tensor t_use;
    const void* tau_ptr = nullptr;
    int tau_tag = DT_F32;
    if (tau.has_value() && tau.value().defined())
    {
        t_use = tau.value().is_contiguous() ? tau.value() : tau.value().contiguous();
        TORCH_CHECK(t_use.device() == x.device() && t_use.numel() == (int64_t) B * T,
                    "inkling2_l2_clip: tau must have B * T elements on same device");
        tau_tag = dtype_tag(t_use.scalar_type(), "inkling2_l2_clip tau");
        tau_ptr = t_use.data_ptr();
    }

    if (R_tot <= 64)
    {
        inkling2_l2_clip_kernel<1><<<R_tot, 32, 0, stream>>>(
            x_use.data_ptr(), scale_ptr, tau_ptr, static_cast<half*>(out.data_ptr()),
            x_tag, scale_mode, scale_tag, tau_tag, R_tot, H, D, threshold
        );
    }
    else
    {
        inkling2_l2_clip_kernel<4><<<CEIL_DIVIDE(R_tot, 4), 128, 0, stream>>>(
            x_use.data_ptr(), scale_ptr, tau_ptr, static_cast<half*>(out.data_ptr()),
            x_tag, scale_mode, scale_tag, tau_tag, R_tot, H, D, threshold
        );
    }

    cuda_check(cudaPeekAtLastError());
    return out;
}

std::tuple<at::Tensor, at::Tensor> inkling2_qr_l2_clip(
    const at::Tensor& q,
    const at::Tensor& r,
    float q_threshold,
    float r_threshold,
    const c10::optional<at::Tensor>& q_scale,
    const c10::optional<at::Tensor>& r_scale,
    const c10::optional<at::Tensor>& tau
)
{
    TORCH_CHECK(q.is_cuda() && r.is_cuda() && q.device() == r.device(),
                "inkling2_qr_l2_clip: q and r must be CUDA/HIP tensors on same device");
    TORCH_CHECK(q.dim() == 4 && r.dim() == 4 &&
                q.size(0) == r.size(0) && q.size(1) == r.size(1) && q.size(2) == r.size(2),
                "inkling2_qr_l2_clip: q and r must be 4D with matching (B, T, H)");

    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int B = (int) q.size(0);
    const int T = (int) q.size(1);
    const int H = (int) q.size(2);
    const int Dq = (int) q.size(3);
    const int Dr = (int) r.size(3);
    at::Tensor q_out = at::empty(q.sizes(), q.options().dtype(at::kHalf));
    at::Tensor r_out = at::empty(r.sizes(), r.options().dtype(at::kHalf));
    const int R_tot = B * T * H;
    if (R_tot == 0 || (Dq == 0 && Dr == 0)) return std::make_tuple(q_out, r_out);

    auto prep_qr_strided = [&](const at::Tensor& src, int D, at::Tensor& dst, int64_t& s0, int64_t& s1) {
        if (src.stride(3) == 1 && src.stride(2) == D)
        {
            dst = src;
            s0 = src.stride(0);
            s1 = src.stride(1);
        }
        else
        {
            dst = src.is_contiguous() ? src : src.contiguous();
            s0 = (int64_t) T * H * D;
            s1 = (int64_t) H * D;
        }
    };
    at::Tensor q_use, r_use;
    int64_t q_s0 = 0, q_s1 = 0, r_s0 = 0, r_s1 = 0;
    prep_qr_strided(q, Dq, q_use, q_s0, q_s1);
    prep_qr_strided(r, Dr, r_use, r_s0, r_s1);
    const int q_tag = dtype_tag(q_use.scalar_type(), "inkling2_qr_l2_clip q");
    const int r_tag = dtype_tag(r_use.scalar_type(), "inkling2_qr_l2_clip r");

    at::Tensor qs_use, rs_use;
    const void* q_scale_ptr = nullptr;
    const void* r_scale_ptr = nullptr;
    int q_scale_mode = 0, q_scale_tag = DT_F32;
    int r_scale_mode = 0, r_scale_tag = DT_F32;
    parse_l2_clip_scale(q_scale, q.device(), H, Dq, "inkling2_qr_l2_clip q_scale", qs_use, q_scale_ptr, q_scale_mode, q_scale_tag);
    parse_l2_clip_scale(r_scale, r.device(), H, Dr, "inkling2_qr_l2_clip r_scale", rs_use, r_scale_ptr, r_scale_mode, r_scale_tag);

    at::Tensor t_use;
    const void* tau_ptr = nullptr;
    int tau_tag = DT_F32;
    if (tau.has_value() && tau.value().defined())
    {
        t_use = tau.value().is_contiguous() ? tau.value() : tau.value().contiguous();
        TORCH_CHECK(t_use.device() == q.device() && t_use.numel() == (int64_t) B * T,
                    "inkling2_qr_l2_clip: tau must have B * T elements on same device");
        tau_tag = dtype_tag(t_use.scalar_type(), "inkling2_qr_l2_clip tau");
        tau_ptr = t_use.data_ptr();
    }

    if (R_tot <= 64)
    {
        inkling2_qr_l2_clip_kernel<1><<<R_tot, 32, 0, stream>>>(
            q_use.data_ptr(), r_use.data_ptr(), q_scale_ptr, r_scale_ptr, tau_ptr,
            static_cast<half*>(q_out.data_ptr()), static_cast<half*>(r_out.data_ptr()),
            q_tag, r_tag, q_scale_mode, q_scale_tag, r_scale_mode, r_scale_tag, tau_tag,
            R_tot, T, H, Dq, Dr, q_s0, q_s1, r_s0, r_s1, q_threshold, r_threshold
        );
    }
    else
    {
        inkling2_qr_l2_clip_kernel<4><<<CEIL_DIVIDE(R_tot, 4), 128, 0, stream>>>(
            q_use.data_ptr(), r_use.data_ptr(), q_scale_ptr, r_scale_ptr, tau_ptr,
            static_cast<half*>(q_out.data_ptr()), static_cast<half*>(r_out.data_ptr()),
            q_tag, r_tag, q_scale_mode, q_scale_tag, r_scale_mode, r_scale_tag, tau_tag,
            R_tot, T, H, Dq, Dr, q_s0, q_s1, r_s0, r_s1, q_threshold, r_threshold
        );
    }

    cuda_check(cudaPeekAtLastError());
    return std::make_tuple(q_out, r_out);
}

at::Tensor inkling2_markov_bias_argmax(
    const at::Tensor& base_logits_step,
    const at::Tensor& latent,
    const at::Tensor& folded_w,
    const at::Tensor& folded_b
)
{
    TORCH_CHECK(base_logits_step.is_cuda() && latent.is_cuda() && folded_w.is_cuda() && folded_b.is_cuda(),
                "inkling2_markov_bias_argmax: all inputs must be CUDA/HIP tensors");
    TORCH_CHECK(base_logits_step.dim() == 2 && latent.dim() == 2 && folded_w.dim() == 2 && folded_b.dim() == 1,
                "inkling2_markov_bias_argmax: expected (B, V), (B, R), (V, R), (V,)");

    const int64_t B64 = base_logits_step.size(0);
    const int64_t V64 = base_logits_step.size(1);
    const int64_t R64 = latent.size(1);
    TORCH_CHECK(latent.size(0) == B64, "inkling2_markov_bias_argmax: batch mismatch");
    TORCH_CHECK(folded_w.size(0) == V64 && folded_w.size(1) == R64, "inkling2_markov_bias_argmax: folded_w shape");
    TORCH_CHECK(folded_b.size(0) == V64 && V64 > 0, "inkling2_markov_bias_argmax: folded_b shape");

    const at::cuda::OptionalCUDAGuard device_guard(base_logits_step.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor out = at::empty({B64}, base_logits_step.options().dtype(at::kLong));
    if (B64 == 0) return out;

    at::Tensor bl_use = base_logits_step.is_contiguous() ? base_logits_step : base_logits_step.contiguous();
    at::Tensor lat_use = latent.is_contiguous() ? latent : latent.contiguous();
    at::Tensor fw_use = folded_w.is_contiguous() ? folded_w : folded_w.contiguous();
    at::Tensor fb_use = folded_b.is_contiguous() ? folded_b : folded_b.contiguous();

    const int base_tag = dtype_tag(bl_use.scalar_type(), "inkling2_markov_bias_argmax base_logits");
    const int lat_tag = dtype_tag(lat_use.scalar_type(), "inkling2_markov_bias_argmax latent");
    const int w_tag = dtype_tag(fw_use.scalar_type(), "inkling2_markov_bias_argmax folded_w");
    const int bias_tag = dtype_tag(fb_use.scalar_type(), "inkling2_markov_bias_argmax folded_b");

    const int B = (int) B64;
    const int V = (int) V64;
    const int R = (int) R64;

    const bool fast_r256_f16 =
        (R == 256) && (w_tag == DT_F16) &&
        (reinterpret_cast<uintptr_t>(fw_use.data_ptr()) % 16 == 0);

    const int rows_per_block = fast_r256_f16 ? 256 : 128;
    const int num_blocks = CEIL_DIVIDE(V, rows_per_block);

    at::Tensor part_val = at::empty({B64, (int64_t) num_blocks}, base_logits_step.options().dtype(at::kFloat));
    at::Tensor part_idx = at::empty({B64, (int64_t) num_blocks}, base_logits_step.options().dtype(at::kInt));

    if (fast_r256_f16)
    {
        if (B == 1)
        {
            inkling2_markov_bias_argmax_s1_r256_f16_kernel<1><<<dim3(num_blocks, 1), 256, 0, stream>>>(
                bl_use.data_ptr(), lat_use.data_ptr(),
                static_cast<const uint4*>(fw_use.data_ptr()), fb_use.data_ptr(),
                part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
                base_tag, lat_tag, bias_tag, B, V, num_blocks
            );
        }
        else
        {
            inkling2_markov_bias_argmax_s1_r256_f16_kernel<4><<<dim3(num_blocks, CEIL_DIVIDE(B, 4)), 256, 0, stream>>>(
                bl_use.data_ptr(), lat_use.data_ptr(),
                static_cast<const uint4*>(fw_use.data_ptr()), fb_use.data_ptr(),
                part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
                base_tag, lat_tag, bias_tag, B, V, num_blocks
            );
        }
    }
    else
    {
        inkling2_markov_bias_argmax_s1_generic_kernel<<<dim3(num_blocks, B), 256, 0, stream>>>(
            bl_use.data_ptr(), lat_use.data_ptr(), fw_use.data_ptr(), fb_use.data_ptr(),
            part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
            base_tag, lat_tag, w_tag, bias_tag, V, R, num_blocks
        );
    }
    cuda_check(cudaPeekAtLastError());

    inkling2_markov_bias_argmax_s2_kernel<<<B, 256, 0, stream>>>(
        part_val.data_ptr<float>(), part_idx.data_ptr<int32_t>(),
        out.data_ptr<int64_t>(), num_blocks
    );
    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_reconstruct_had_multi(
    const std::vector<at::Tensor>& trellises,
    const std::vector<at::Tensor>& suhs,
    const std::vector<at::Tensor>& svhs,
    int K,
    bool mcg,
    bool mul1
)
{
    const int num_mats = (int) trellises.size();
    TORCH_CHECK(num_mats >= 1 && num_mats <= MAX_RECON_MATS,
                "inkling2_reconstruct_had_multi: expected 1..5 matrices");
    TORCH_CHECK((int) suhs.size() == num_mats && (int) svhs.size() == num_mats,
                "inkling2_reconstruct_had_multi: trellises/suhs/svhs length mismatch");
    TORCH_CHECK(K >= 1 && K <= 8, "inkling2_reconstruct_had_multi: K must be 1..8");
    TORCH_CHECK(!(mcg && mul1), "inkling2_reconstruct_had_multi: cannot set both mcg and mul1");

    const at::Tensor& t0 = trellises[0];
    TORCH_CHECK(t0.is_cuda() && t0.dim() == 3, "inkling2_reconstruct_had_multi: trellis must be 3D CUDA/HIP tensor");
    const at::cuda::OptionalCUDAGuard device_guard(t0.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t k_blocks16 = t0.size(0);
    const int64_t total_K = k_blocks16 * 16;
    TORCH_CHECK(total_K > 0 && (total_K % 128) == 0, "inkling2_reconstruct_had_multi: K dim must be positive multiple of 128");
    const int64_t expected_pack = 256 * K / 16;

    ReconHadMultiArgs args{};
    args.num_mats = num_mats;
    args.n_tiles_prefix[0] = 0;

    std::vector<at::Tensor> owned;
    owned.reserve(num_mats * 3);

    int total_n_tiles = 0;
    for (int m = 0; m < num_mats; ++m)
    {
        at::Tensor tr = trellises[m].is_contiguous() ? trellises[m] : trellises[m].contiguous();
        at::Tensor su = suhs[m].is_contiguous() ? suhs[m] : suhs[m].contiguous();
        at::Tensor sv = svhs[m].is_contiguous() ? svhs[m] : svhs[m].contiguous();
        TORCH_CHECK(tr.device() == t0.device() && su.device() == t0.device() && sv.device() == t0.device(),
                    "inkling2_reconstruct_had_multi: device mismatch");
        TORCH_CHECK(tr.dim() == 3 && tr.size(0) == k_blocks16 && tr.size(2) == expected_pack,
                    "inkling2_reconstruct_had_multi: trellis shape mismatch");
        TORCH_CHECK(tr.scalar_type() == at::kShort && su.scalar_type() == at::kHalf && sv.scalar_type() == at::kHalf,
                    "inkling2_reconstruct_had_multi: expected int16 trellis, fp16 suh/svh");
        const int64_t n_dim = tr.size(1) * 16;
        TORCH_CHECK(n_dim > 0 && (n_dim % 128) == 0, "inkling2_reconstruct_had_multi: N dim must be multiple of 128");
        TORCH_CHECK(su.numel() >= total_K && sv.numel() >= n_dim, "inkling2_reconstruct_had_multi: suh/svh size");

        args.packed[m] = reinterpret_cast<const uint16_t*>(tr.data_ptr());
        args.suh[m] = reinterpret_cast<const half*>(su.data_ptr());
        args.svh[m] = reinterpret_cast<const half*>(sv.data_ptr());
        args.packed_blocks_n[m] = (int) tr.size(1);
        total_n_tiles += (int)(n_dim / 128);
        args.n_tiles_prefix[m + 1] = total_n_tiles;
        owned.push_back(std::move(tr));
        owned.push_back(std::move(su));
        owned.push_back(std::move(sv));
    }

    const int64_t total_N = (int64_t) total_n_tiles * 128;
    at::Tensor out = at::empty({total_K, total_N}, t0.options().dtype(at::kHalf));

    int cbi = K - 1;
    if (mcg) cbi += 8;
    else if (mul1) cbi += 16;

    dim3 grid(total_n_tiles, (int)(total_K / 128));
    inkling2_recon_had_multi_instances[cbi]<<<grid, 256, 0, stream>>>(
        static_cast<half*>(out.data_ptr()),
        args
    );
    cuda_check(cudaPeekAtLastError());
    return out;
}

void inkling2_hgemm_f32_wmma(
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& c
)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda(), "inkling2_hgemm_f32_wmma: CUDA/HIP tensors required");
    TORCH_CHECK(a.device() == b.device() && a.device() == c.device(), "inkling2_hgemm_f32_wmma: device mismatch");
    TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf && c.scalar_type() == at::kFloat,
                "inkling2_hgemm_f32_wmma: expected fp16 a, fp16 b, fp32 c");
    TORCH_CHECK(a.dim() >= 2 && b.dim() == 2 && c.dim() >= 2, "inkling2_hgemm_f32_wmma: invalid dims");

    const int64_t K64 = a.size(-1);
    const int64_t N64 = b.size(1);
    TORCH_CHECK(b.size(0) == K64 && c.size(-1) == N64, "inkling2_hgemm_f32_wmma: shape mismatch");
    const int64_t M64 = a.numel() / K64;
    TORCH_CHECK(c.numel() / N64 == M64, "inkling2_hgemm_f32_wmma: M mismatch");
    TORCH_CHECK(K64 > 0 && (K64 % 32) == 0 && N64 > 0 && (N64 % 128) == 0,
                "inkling2_hgemm_f32_wmma: requires K % 32 == 0 and N % 128 == 0");
    if (M64 == 0) return;

    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor a_use = a.is_contiguous() ? a : a.contiguous();
    at::Tensor b_use = b.is_contiguous() ? b : b.contiguous();
    TORCH_CHECK(c.stride(-1) == 1, "inkling2_hgemm_f32_wmma: c must have contiguous columns");
    TORCH_CHECK(c.is_contiguous() || c.dim() == 2, "inkling2_hgemm_f32_wmma: batched c must be contiguous");
    const int ldc = (int) c.stride(-2);
    TORCH_CHECK(ldc >= N64, "inkling2_hgemm_f32_wmma: c row stride too small");

    TORCH_CHECK((reinterpret_cast<uintptr_t>(a_use.data_ptr()) % 16) == 0 &&
                (reinterpret_cast<uintptr_t>(b_use.data_ptr()) % 8) == 0,
                "inkling2_hgemm_f32_wmma: alignment requirement (A 16B, B 8B)");

    dim3 grid((int)(N64 / 128), CEIL_DIVIDE((int) M64, 64));
    inkling2_hgemm_f32_wmma_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const half*>(a_use.data_ptr()),
        static_cast<const half*>(b_use.data_ptr()),
        c.data_ptr<float>(),
        (int) M64, (int) N64, (int) K64, ldc
    );
    cuda_check(cudaPeekAtLastError());
}

void inkling2_mul_sigmoid_strided_(
    at::Tensor& x,
    const at::Tensor& gate
)
{
    TORCH_CHECK(x.is_cuda() && gate.is_cuda() && x.device() == gate.device(),
                "inkling2_mul_sigmoid_strided_: tensors must be on same CUDA/HIP device");
    TORCH_CHECK(x.scalar_type() == at::kHalf && gate.scalar_type() == at::kHalf,
                "inkling2_mul_sigmoid_strided_: expected fp16 x and gate");
    TORCH_CHECK(x.is_contiguous() && x.dim() == 3 && gate.sizes() == x.sizes(),
                "inkling2_mul_sigmoid_strided_: expected contiguous 3D x and matching gate");

    const int B = (int) x.size(0);
    const int T = (int) x.size(1);
    const int C = (int) x.size(2);
    if (B == 0 || T == 0 || C == 0) return;

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor g_use = (gate.stride(2) == 1) ? gate : gate.contiguous();
    const int64_t g_s0 = g_use.stride(0);
    const int64_t g_s1 = g_use.stride(1);

    const bool vec4_ok =
        (C % 4 == 0) && (g_s0 % 4 == 0) && (g_s1 % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(g_use.data_ptr()) % 8 == 0);

    const int cols = vec4_ok ? (C >> 2) : C;
    dim3 grid(CEIL_DIVIDE(cols, 256), B * T);
    inkling2_mul_sigmoid_strided_kernel<<<grid, 256, 0, stream>>>(
        static_cast<half*>(x.data_ptr()),
        static_cast<const half*>(g_use.data_ptr()),
        B, T, C, g_s0, g_s1, vec4_ok ? 1 : 0
    );
    cuda_check(cudaPeekAtLastError());
}
