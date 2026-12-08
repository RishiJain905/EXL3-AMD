// =============================================================================
// Native RDNA3 ROCm/HIP Wave32 WMMA FlashAttention for Inkling-2-Mini
// =============================================================================
//
// Targets AMD RX 7800 XT (gfx1101, RDNA3 wave32, 64 KB LDS/WG, 30 WGPs).
// Zero cooperative launches; all kernels obey <= 32 KB LDS for 2 WGs/WGP.
//
// Key techniques:
//   1. GQA-grouped 12-wave (384-thread) 64x64 WMMA tile for Inkling-2-Mini
//      (GQA_GROUP=3: 3 sibling Q heads share one KV head in LDS -> 3x less
//      KV bandwidth and 3x less quantized cache dequantization), plus a
//      generic 8-wave (256-thread) 128x64 GQA_GROUP=1 fallback.
//   2. 32.0 KB XOR-swizzled LDS (16 KB sh_k[64][128] + 16 KB sh_vt[128][64])
//      giving 0-bank-conflict 2x ds_load_b128 reads for both K^T and V, while
//      fitting 2 resident WGs/WGP (24 waves/WGP, 6 waves/SIMD) to overlap
//      WMMA compute with HBM fetches.
//   3. Zero-LDS Wave32 online softmax (log2 exp2f) and zero-LDS WmmaFragC ->
//      WmmaFragA P-tile packing via 4 __shfl_xor(..., 16, 32) per 16x16 subtile,
//      consuming one 16x16 P subtile at a time to keep VGPRs well below 240.
//   4. Zero-LDS in-register Sylvester H32 rotation on Q (before KV loop) and
//      O (after normalization) so Q4, Aster5, Turbo4, and Turbo4+QJL pages are
//      dequantized directly from packed int32 pages into LDS with zero FP16
//      HBM staging and zero partial_o chunk thrashing.
//   5. Optional on-the-fly r @ rel_proj_t (32 KB L1-resident table) eliminating
//      materialized rel_logits VRAM at T=2048/4096.
//   6. Opt-in Track B.3a Quest-style INT8 [k_min, k_max] page bounding-box
//      summary + Sink/Top-K/Recent sparse page selector.
// =============================================================================

#include "inkling2_attn_wmma.hip.h"
#include "rdna_wmma.hip.h"
#include "turbo4_kv_rdna.hip.h"

#include <ATen/ATen.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "util.h"
#include "util.cuh"

extern "C" __attribute__((visibility("default"))) int quantlab_exl3_inkling2_attn_wmma_abi()
{
    return 1;
}

namespace {

static constexpr int HEAD_DIM = 128;
static constexpr int BLOCK_N = 64;
static constexpr float LOG2E = 1.4426950408889634074f;
static constexpr float INV_SQRT32 = 0.17677669529663688110f;
static constexpr float NEG_INF_GUARD = -1e30f;

// =============================================================================
// Device primitives: XOR-swizzled LDS, zero-LDS softmax/P-pack, in-reg H32
// =============================================================================

__device__ __forceinline__ void load_kb_swiz(
    WmmaFragB& frag,
    const half (&sh_k)[BLOCK_N][HEAD_DIM],
    int n_sub,
    int k_sub,
    int lane
)
{
    const int r = (n_sub << 4) + (lane & 15);
    const int r7 = r & 7;
    const int c0 = ((k_sub << 1) ^ r7) << 3;
    const int c1 = (((k_sub << 1) + 1) ^ r7) << 3;
    uint4* dst = reinterpret_cast<uint4*>(&frag.data);
    dst[0] = *reinterpret_cast<const uint4*>(&sh_k[r][c0]);
    dst[1] = *reinterpret_cast<const uint4*>(&sh_k[r][c1]);
}

__device__ __forceinline__ void load_vb_swiz(
    WmmaFragB& frag,
    const half (&sh_vt)[HEAD_DIM][BLOCK_N],
    int d_sub,
    int n_sub,
    int lane
)
{
    const int d = (d_sub << 4) + (lane & 15);
    const int d7 = (d ^ (d >> 3)) & 7;
    const int c0 = ((n_sub << 1) ^ d7) << 3;
    const int c1 = (((n_sub << 1) + 1) ^ d7) << 3;
    uint4* dst = reinterpret_cast<uint4*>(&frag.data);
    dst[0] = *reinterpret_cast<const uint4*>(&sh_vt[d][c0]);
    dst[1] = *reinterpret_cast<const uint4*>(&sh_vt[d][c1]);
}

__device__ __forceinline__ void store_vt_pair_swiz(
    half (&sh_vt)[HEAD_DIM][BLOCK_N],
    int d,
    int t,
    __half2 val
)
{
    const int n_even = t << 1;
    const int chunk = n_even >> 3;
    const int in_chunk = n_even & 7;
    const int d7 = (d ^ (d >> 3)) & 7;
    const int col = ((chunk ^ d7) << 3) | in_chunk;
    *reinterpret_cast<__half2*>(&sh_vt[d][col]) = val;
}

__device__ __forceinline__ void pack_eo_h2(
    uint32_t e_pair,
    uint32_t o_pair,
    __half2& p0,
    __half2& p1
)
{
    const uint32_t u0 = (e_pair & 0xFFFFu) | ((o_pair & 0xFFFFu) << 16);
    const uint32_t u1 = (e_pair >> 16) | (o_pair & 0xFFFF0000u);
    p0 = *reinterpret_cast<const __half2*>(&u0);
    p1 = *reinterpret_cast<const __half2*>(&u1);
}

// Convert one 16x16 score fragment S into exponentiated P in WmmaFragA (zero LDS)
// and accumulate row sum into l_loc.
__device__ __forceinline__ void exp2_and_pack_p_frag(
    const WmmaFragC& s_frag,
    float m_exp,
    float& l_loc,
    WmmaFragA& p_a,
    int lane
)
{
    unsigned short h[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const float sv = s_frag[i];
        const float pv = (sv > NEG_INF_GUARD) ? exp2f(sv - m_exp) : 0.0f;
        l_loc += pv;
        h[i] = __half_as_ushort(__float2half(pv));
    }

    const bool lane_hi = (lane >= 16);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&p_a.data);

    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        const uint32_t u = (uint32_t) h[2 * k] | ((uint32_t) h[2 * k + 1] << 16);
        const uint32_t v = __shfl_xor(u, 16, 32);
        const uint32_t even_u = lane_hi ? v : u;
        const uint32_t odd_u = lane_hi ? u : v;
        dst[2 * k]     = (even_u & 0xFFFFu) | ((odd_u & 0xFFFFu) << 16);
        dst[2 * k + 1] = (even_u >> 16) | (odd_u & 0xFFFF0000u);
    }
}

// In-register normalized Sylvester H32 on Q fragments (head_dim=128 = 4 groups of 32).
// Zero shuffles, zero LDS: all 32 elements of each group live in one thread's WmmaFragA pair.
__device__ __forceinline__ void apply_h32_q_frags(WmmaFragA q_frag[8])
{
    #pragma unroll
    for (int g = 0; g < 4; ++g)
    {
        float v[32];
        const _Float16* src0 = reinterpret_cast<const _Float16*>(&q_frag[2 * g].data);
        const _Float16* src1 = reinterpret_cast<const _Float16*>(&q_frag[2 * g + 1].data);
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            v[i] = (float) src0[i];
            v[i + 16] = (float) src1[i];
        }
        // 5 Sylvester butterfly stages: stride = 1, 2, 4, 8, 16
        #pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1)
        {
            const int step = stride << 1;
            #pragma unroll
            for (int base = 0; base < 32; base += step)
            {
                #pragma unroll
                for (int i = 0; i < stride; ++i)
                {
                    const float a = v[base + i];
                    const float b = v[base + i + stride];
                    v[base + i] = a + b;
                    v[base + i + stride] = a - b;
                }
            }
        }
        _Float16* dst0 = reinterpret_cast<_Float16*>(&q_frag[2 * g].data);
        _Float16* dst1 = reinterpret_cast<_Float16*>(&q_frag[2 * g + 1].data);
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            dst0[i] = (_Float16) (v[i] * INV_SQRT32);
            dst1[i] = (_Float16) (v[i + 16] * INV_SQRT32);
        }
    }
}

// In-register normalized Sylvester H32 on O fragments (head_dim=128 = 4 groups of 32).
// Stage 0 (bit 0) crosses lane r <-> lane r+16 via __shfl_xor(..., 16, 32); stages 1..4
// are 100% thread-local. Zero LDS.
__device__ __forceinline__ void apply_h32_o_frags(WmmaFragC o[8], int lane)
{
    const bool lane_hi = (lane >= 16);
    #pragma unroll
    for (int g = 0; g < 4; ++g)
    {
        float v[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            v[i] = o[2 * g][i];
            v[i + 8] = o[2 * g + 1][i];
        }
        // Stage 0 (bit 0, XOR 1 across lane r and lane r+16)
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            const float peer = __shfl_xor(v[i], 16, 32);
            v[i] = lane_hi ? (peer - v[i]) : (v[i] + peer);
        }
        // Stages 1..4 (bits 1..4 -> local strides 1, 2, 4, 8 in v[0..15])
        #pragma unroll
        for (int stride = 1; stride < 16; stride <<= 1)
        {
            const int step = stride << 1;
            #pragma unroll
            for (int base = 0; base < 16; base += step)
            {
                #pragma unroll
                for (int i = 0; i < stride; ++i)
                {
                    const float a = v[base + i];
                    const float b = v[base + i + stride];
                    v[base + i] = a + b;
                    v[base + i + stride] = a - b;
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            o[2 * g][i] = v[i] * INV_SQRT32;
            o[2 * g + 1][i] = v[i + 8] * INV_SQRT32;
        }
    }
}

// On-the-fly FP32 dot product for d_rel = 16: dot(r_h2[0..7], rel_proj_t[dist, 0..15]).
__device__ __forceinline__ float dot16_h2_f32(
    const __half2 r_h2[8],
    const half* __restrict__ rp_row
)
{
    const uint4* rp_u4 = reinterpret_cast<const uint4*>(rp_row);
    const uint4 v0 = rp_u4[0];
    const uint4 v1 = rp_u4[1];
    const __half2* p0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* p1 = reinterpret_cast<const __half2*>(&v1);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        const float2 ra = __half22float2(r_h2[k]);
        const float2 rb = __half22float2(p0[k]);
        acc = fmaf(ra.x, rb.x, acc);
        acc = fmaf(ra.y, rb.y, acc);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        const float2 ra = __half22float2(r_h2[k + 4]);
        const float2 rb = __half22float2(p1[k]);
        acc = fmaf(ra.x, rb.x, acc);
        acc = fmaf(ra.y, rb.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float load_sink_val(
    const void* __restrict__ sinks_ptr,
    bool sinks_fp16,
    int64_t idx
)
{
    if (sinks_fp16)
        return __half2float(reinterpret_cast<const half*>(sinks_ptr)[idx]);
    return reinterpret_cast<const float*>(sinks_ptr)[idx];
}

// =============================================================================
// Cooperative KV tile loaders (FP16 ring, FP16 paged, Q4, Aster5, Turbo4/QJL)
// =============================================================================

template <int NTHREADS>
__device__ __forceinline__ void load_swa_ring_kv_tile(
    half (&sh_k)[BLOCK_N][HEAD_DIM],
    half (&sh_vt)[HEAD_DIM][BLOCK_N],
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    int slot,
    int ring_size,
    int ring_mask,
    int n_kv_heads,
    int kv_head,
    int n0,
    int n_limit,
    int tid
)
{
    const int64_t slot_base = (int64_t) slot * ring_size;
    // Load K into sh_k[64][128] (16-byte coalesced loads, 1024 uint4s total)
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += NTHREADS)
    {
        const int n_local = idx >> 4;
        const int chunk8 = idx & 15;
        const int n_pos = n0 + n_local;
        uint4 val;
        if (n_pos < n_limit)
        {
            const int ring_pos = n_pos & ring_mask;
            const int64_t off = ((slot_base + ring_pos) * n_kv_heads + kv_head) * HEAD_DIM + (chunk8 << 3);
            val = *reinterpret_cast<const uint4*>(k_ring + off);
        }
        else
        {
            val = make_uint4(0u, 0u, 0u, 0u);
        }
        const int swiz_col = (chunk8 ^ (n_local & 7)) << 3;
        *reinterpret_cast<uint4*>(&sh_k[n_local][swiz_col]) = val;
    }

    // Load V transposed into sh_vt[128][64] (half-wave per token, 2 shuffles per pair)
    constexpr int NUM_WAVES = NTHREADS >> 5;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int is_odd = lane >> 4;
    const int d_base = (sub_lane << 3) + (is_odd << 2);

    #pragma unroll
    for (int t = wave_id; t < 32; t += NUM_WAVES)
    {
        const int n_local = (t << 1) + is_odd;
        const int n_pos = n0 + n_local;
        uint4 raw;
        if (n_pos < n_limit)
        {
            const int ring_pos = n_pos & ring_mask;
            const int64_t off = ((slot_base + ring_pos) * n_kv_heads + kv_head) * HEAD_DIM + (sub_lane << 3);
            raw = *reinterpret_cast<const uint4*>(v_ring + off);
        }
        else
        {
            raw = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t send0 = is_odd ? raw.x : raw.z;
        const uint32_t send1 = is_odd ? raw.y : raw.w;
        const uint32_t recv0 = __shfl_xor(send0, 16, 32);
        const uint32_t recv1 = __shfl_xor(send1, 16, 32);
        const uint32_t e0 = is_odd ? recv0 : raw.x;
        const uint32_t e1 = is_odd ? recv1 : raw.y;
        const uint32_t o0 = is_odd ? raw.z : recv0;
        const uint32_t o1 = is_odd ? raw.w : recv1;

        __half2 p0, p1, p2, p3;
        pack_eo_h2(e0, o0, p0, p1);
        pack_eo_h2(e1, o1, p2, p3);
        store_vt_pair_swiz(sh_vt, d_base + 0, t, p0);
        store_vt_pair_swiz(sh_vt, d_base + 1, t, p1);
        store_vt_pair_swiz(sh_vt, d_base + 2, t, p2);
        store_vt_pair_swiz(sh_vt, d_base + 3, t, p3);
    }
}

template <int NTHREADS>
__device__ __forceinline__ void load_paged_fp16_kv_tile(
    half (&sh_k)[BLOCK_N][HEAD_DIM],
    half (&sh_vt)[HEAD_DIM][BLOCK_N],
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    int phys_page,
    int page_size,
    int page_off_base,
    int n_kv_heads,
    int kv_head,
    int n0,
    int n_limit,
    int tid
)
{
    const int64_t page_tok_base = (int64_t) phys_page * page_size + page_off_base;
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += NTHREADS)
    {
        const int n_local = idx >> 4;
        const int chunk8 = idx & 15;
        uint4 val;
        if (n0 + n_local < n_limit)
        {
            const int64_t off = ((page_tok_base + n_local) * n_kv_heads + kv_head) * HEAD_DIM + (chunk8 << 3);
            val = *reinterpret_cast<const uint4*>(k_cache + off);
        }
        else
        {
            val = make_uint4(0u, 0u, 0u, 0u);
        }
        const int swiz_col = (chunk8 ^ (n_local & 7)) << 3;
        *reinterpret_cast<uint4*>(&sh_k[n_local][swiz_col]) = val;
    }

    constexpr int NUM_WAVES = NTHREADS >> 5;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub_lane = lane & 15;
    const int is_odd = lane >> 4;
    const int d_base = (sub_lane << 3) + (is_odd << 2);

    #pragma unroll
    for (int t = wave_id; t < 32; t += NUM_WAVES)
    {
        const int n_local = (t << 1) + is_odd;
        uint4 raw;
        if (n0 + n_local < n_limit)
        {
            const int64_t off = ((page_tok_base + n_local) * n_kv_heads + kv_head) * HEAD_DIM + (sub_lane << 3);
            raw = *reinterpret_cast<const uint4*>(v_cache + off);
        }
        else
        {
            raw = make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t send0 = is_odd ? raw.x : raw.z;
        const uint32_t send1 = is_odd ? raw.y : raw.w;
        const uint32_t recv0 = __shfl_xor(send0, 16, 32);
        const uint32_t recv1 = __shfl_xor(send1, 16, 32);
        const uint32_t e0 = is_odd ? recv0 : raw.x;
        const uint32_t e1 = is_odd ? recv1 : raw.y;
        const uint32_t o0 = is_odd ? raw.z : recv0;
        const uint32_t o1 = is_odd ? raw.w : recv1;

        __half2 p0, p1, p2, p3;
        pack_eo_h2(e0, o0, p0, p1);
        pack_eo_h2(e1, o1, p2, p3);
        store_vt_pair_swiz(sh_vt, d_base + 0, t, p0);
        store_vt_pair_swiz(sh_vt, d_base + 1, t, p1);
        store_vt_pair_swiz(sh_vt, d_base + 2, t, p2);
        store_vt_pair_swiz(sh_vt, d_base + 3, t, p3);
    }
}

// Helper: decode 8 consecutive H32-rotated elements for one (tok_row, grp, w) into 4x half2.
template <int KV_MODE, bool IS_KEY>
__device__ __forceinline__ void dequant_word8_mode(
    const int32_t* __restrict__ q_cache,
    const half* __restrict__ scales,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ k_qjl,
    const half* __restrict__ k_qjl_scales,
    int64_t tok_row,
    int gpt,
    int grp,
    int w,
    float poly_c0,
    float poly_c1,
    __half2& h0,
    __half2& h1,
    __half2& h2,
    __half2& h3
)
{
    const float sc = __half2float(scales[tok_row * gpt + grp]);
    if constexpr (KV_MODE == 1)
    {
        // Uniform Q4: 4 words/group, val = (nib - 7.5f) * (sc * 0.125f)
        const uint32_t word = (uint32_t) q_cache[tok_row * (gpt * 4) + grp * 4 + w];
        const float s8 = sc * 0.125f;
        h0 = __floats2half2_rn(((float)(word & 0xFu) - 7.5f) * s8, ((float)((word >> 4) & 0xFu) - 7.5f) * s8);
        h1 = __floats2half2_rn(((float)((word >> 8) & 0xFu) - 7.5f) * s8, ((float)((word >> 12) & 0xFu) - 7.5f) * s8);
        h2 = __floats2half2_rn(((float)((word >> 16) & 0xFu) - 7.5f) * s8, ((float)((word >> 20) & 0xFu) - 7.5f) * s8);
        h3 = __floats2half2_rn(((float)((word >> 24) & 0xFu) - 7.5f) * s8, ((float)((word >> 28) & 0xFu) - 7.5f) * s8);
    }
    else if constexpr (KV_MODE == 2)
    {
        // Aster5 cubic polynomial: 5 words/group (words 0..3 high 4 bits, word 4 low 1 bit)
        const int64_t gbase = tok_row * (gpt * 5) + grp * 5;
        const uint32_t word = (uint32_t) q_cache[gbase + w];
        const uint32_t lo_byte = ((uint32_t) q_cache[gbase + 4] >> (w << 3)) & 0xFFu;
        float vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const uint32_t q = (((word >> (j << 2)) & 0xFu) << 1) | ((lo_byte >> j) & 1u);
            const float x = (float) q * (2.0f / 31.0f) - 1.0f;
            vals[j] = x * fmaf(poly_c1, x * x, poly_c0) * sc;
        }
        h0 = __floats2half2_rn(vals[0], vals[1]);
        h1 = __floats2half2_rn(vals[2], vals[3]);
        h2 = __floats2half2_rn(vals[4], vals[5]);
        h3 = __floats2half2_rn(vals[6], vals[7]);
    }
    else if constexpr (KV_MODE == 3)
    {
        // Aster5 custom 32-entry codebook
        const int64_t gbase = tok_row * (gpt * 5) + grp * 5;
        const uint32_t word = (uint32_t) q_cache[gbase + w];
        const uint32_t lo_byte = ((uint32_t) q_cache[gbase + 4] >> (w << 3)) & 0xFFu;
        float vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const uint32_t q = (((word >> (j << 2)) & 0xFu) << 1) | ((lo_byte >> j) & 1u);
            vals[j] = codebook[q] * sc;
        }
        h0 = __floats2half2_rn(vals[0], vals[1]);
        h1 = __floats2half2_rn(vals[2], vals[3]);
        h2 = __floats2half2_rn(vals[4], vals[5]);
        h3 = __floats2half2_rn(vals[6], vals[7]);
    }
    else if constexpr (KV_MODE == 4)
    {
        // Turbo4 (4 words/group, register-resident 16-entry Lloyd-Max Gaussian centroids)
        const uint32_t word = (uint32_t) q_cache[tok_row * (gpt * 4) + grp * 4 + w];
        exl3_turbo4::dequant_word8_h2_rot(word, sc, h0, h1, h2, h3);
    }
    else if constexpr (KV_MODE == 5)
    {
        // Turbo4 + 1-bit QJL Key residual (Values stay pure Turbo4)
        const uint32_t word = (uint32_t) q_cache[tok_row * (gpt * 4) + grp * 4 + w];
        if constexpr (IS_KEY)
        {
            const uint32_t kq_word = (uint32_t) k_qjl[tok_row * gpt + grp];
            const uint32_t kq_byte8 = (kq_word >> (w << 3)) & 0xFFu;
            const float kr_sc = __half2float(k_qjl_scales[tok_row * gpt + grp]);
            exl3_turbo4::qjl_dequant_k_word8_h2_rot(word, sc, kq_byte8, kr_sc, h0, h1, h2, h3);
        }
        else
        {
            exl3_turbo4::dequant_word8_h2_rot(word, sc, h0, h1, h2, h3);
        }
    }
}

template <int NTHREADS, int KV_MODE>
__device__ __forceinline__ void load_paged_quant_kv_tile(
    half (&sh_k)[BLOCK_N][HEAD_DIM],
    half (&sh_vt)[HEAD_DIM][BLOCK_N],
    const int32_t* __restrict__ k_cache,
    const half* __restrict__ k_scales,
    const int32_t* __restrict__ v_cache,
    const half* __restrict__ v_scales,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ k_qjl,
    const half* __restrict__ k_qjl_scales,
    int phys_page,
    int page_size,
    int page_off_base,
    int n_kv_heads,
    int kv_head,
    int n0,
    int n_limit,
    float poly_c0,
    float poly_c1,
    int tid
)
{
    const int gpt = n_kv_heads * (HEAD_DIM / 32);
    const int64_t page_tok_base = (int64_t) phys_page * page_size + page_off_base;
    const __half2 zero_h2 = __float2half2_rn(0.0f);

    // 512 items = 32 token pairs (t = idx & 31) x 16 word slots (gw = idx >> 5).
    // All 32 lanes of a wave process the SAME gw across 32 distinct token pairs ->
    // 0-bank-conflict coalesced ds_store_b32 writes into sh_vt[d][2*t].
    #pragma unroll
    for (int idx = tid; idx < 512; idx += NTHREADS)
    {
        const int t = idx & 31;
        const int gw = idx >> 5;
        const int g = gw >> 2;
        const int w = gw & 3;
        const int grp = (kv_head << 2) + g;
        const int d0 = gw << 3;
        const int n_e = t << 1;
        const int n_o = n_e + 1;
        const bool valid_e = (n0 + n_e) < n_limit;
        const bool valid_o = (n0 + n_o) < n_limit;
        const int64_t tok_e = page_tok_base + n_e;
        const int64_t tok_o = page_tok_base + n_o;

        // K even & odd -> sh_k[n][swiz(gw)]
        __half2 ke0 = zero_h2, ke1 = zero_h2, ke2 = zero_h2, ke3 = zero_h2;
        __half2 ko0 = zero_h2, ko1 = zero_h2, ko2 = zero_h2, ko3 = zero_h2;
        if (valid_e)
        {
            dequant_word8_mode<KV_MODE, true>(
                k_cache, k_scales, codebook, k_qjl, k_qjl_scales,
                tok_e, gpt, grp, w, poly_c0, poly_c1, ke0, ke1, ke2, ke3
            );
        }
        if (valid_o)
        {
            dequant_word8_mode<KV_MODE, true>(
                k_cache, k_scales, codebook, k_qjl, k_qjl_scales,
                tok_o, gpt, grp, w, poly_c0, poly_c1, ko0, ko1, ko2, ko3
            );
        }
        {
            uint4 pack_e;
            pack_e.x = *reinterpret_cast<const uint32_t*>(&ke0);
            pack_e.y = *reinterpret_cast<const uint32_t*>(&ke1);
            pack_e.z = *reinterpret_cast<const uint32_t*>(&ke2);
            pack_e.w = *reinterpret_cast<const uint32_t*>(&ke3);
            const int col_e = (gw ^ (n_e & 7)) << 3;
            *reinterpret_cast<uint4*>(&sh_k[n_e][col_e]) = pack_e;

            uint4 pack_o;
            pack_o.x = *reinterpret_cast<const uint32_t*>(&ko0);
            pack_o.y = *reinterpret_cast<const uint32_t*>(&ko1);
            pack_o.z = *reinterpret_cast<const uint32_t*>(&ko2);
            pack_o.w = *reinterpret_cast<const uint32_t*>(&ko3);
            const int col_o = (gw ^ (n_o & 7)) << 3;
            *reinterpret_cast<uint4*>(&sh_k[n_o][col_o]) = pack_o;
        }

        // V even & odd -> transposed sh_vt[d0 + 0..7][swiz(2*t)]
        __half2 ve0 = zero_h2, ve1 = zero_h2, ve2 = zero_h2, ve3 = zero_h2;
        __half2 vo0 = zero_h2, vo1 = zero_h2, vo2 = zero_h2, vo3 = zero_h2;
        if (valid_e)
        {
            dequant_word8_mode<KV_MODE, false>(
                v_cache, v_scales, codebook, nullptr, nullptr,
                tok_e, gpt, grp, w, poly_c0, poly_c1, ve0, ve1, ve2, ve3
            );
        }
        if (valid_o)
        {
            dequant_word8_mode<KV_MODE, false>(
                v_cache, v_scales, codebook, nullptr, nullptr,
                tok_o, gpt, grp, w, poly_c0, poly_c1, vo0, vo1, vo2, vo3
            );
        }
        __half2 p0, p1;
        pack_eo_h2(*reinterpret_cast<const uint32_t*>(&ve0), *reinterpret_cast<const uint32_t*>(&vo0), p0, p1);
        store_vt_pair_swiz(sh_vt, d0 + 0, t, p0);
        store_vt_pair_swiz(sh_vt, d0 + 1, t, p1);
        pack_eo_h2(*reinterpret_cast<const uint32_t*>(&ve1), *reinterpret_cast<const uint32_t*>(&vo1), p0, p1);
        store_vt_pair_swiz(sh_vt, d0 + 2, t, p0);
        store_vt_pair_swiz(sh_vt, d0 + 3, t, p1);
        pack_eo_h2(*reinterpret_cast<const uint32_t*>(&ve2), *reinterpret_cast<const uint32_t*>(&vo2), p0, p1);
        store_vt_pair_swiz(sh_vt, d0 + 4, t, p0);
        store_vt_pair_swiz(sh_vt, d0 + 5, t, p1);
        pack_eo_h2(*reinterpret_cast<const uint32_t*>(&ve3), *reinterpret_cast<const uint32_t*>(&vo3), p0, p1);
        store_vt_pair_swiz(sh_vt, d0 + 6, t, p0);
        store_vt_pair_swiz(sh_vt, d0 + 7, t, p1);
    }
}

// =============================================================================
// Shared WMMA tile compute body: Q @ K^T -> rel + mask -> online softmax -> P @ V
// =============================================================================

template <bool CHECK_MASK, bool ADD_REL, bool FUSED_REL, bool CHECK_WINDOW>
__device__ __forceinline__ void compute_wmma_attn_tile(
    const WmmaFragA q_frag[8],
    WmmaFragC o[8],
    float& m_cur,
    float& l_cur,
    const half (&sh_k)[BLOCK_N][HEAD_DIM],
    const half (&sh_vt)[HEAD_DIM][BLOCK_N],
    const half* __restrict__ rel_row_ptr,
    const __half2 r_h2[8],
    const half* __restrict__ rel_proj_t,
    float qk_scale_log2e,
    int n0,
    int n_limit,
    int q_idx,
    int q_len,
    int q_abs,
    int window_left,
    int rel_extent,
    int lane
)
{
    WmmaFragC s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        s[j].clear();

    // 1. S = Q @ K^T (8 K-subtiles x 4 N-subtiles = 32 WMMAs)
    #pragma unroll
    for (int k_sub = 0; k_sub < 8; ++k_sub)
    {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            WmmaFragB k_b;
            load_kb_swiz(k_b, sh_k, j, k_sub, lane);
            rdna_wmma::mma_sync(s[j], q_frag[k_sub], k_b);
        }
    }

    // 2. Scale, optional relative position bias, optional causal/window mask, local max
    const int col_base = (lane >= 16) ? 1 : 0;
    const bool valid_m = (q_idx < q_len);
    float m_loc = -INFINITY;

    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int n_sub_base = n0 + (j << 4) + col_base;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            float val = s[j][i] * qk_scale_log2e;
            if constexpr (CHECK_MASK || ADD_REL)
            {
                const int n_pos = n_sub_base + (i << 1);
                const int dist = q_abs - n_pos;
                bool valid = true;
                if constexpr (CHECK_MASK)
                {
                    valid = valid_m && (n_pos < n_limit) && (dist >= 0);
                    if constexpr (CHECK_WINDOW)
                        valid = valid && (dist <= window_left);
                }
                if constexpr (ADD_REL)
                {
                    const bool in_rel = valid && (dist >= 0) && (dist < rel_extent);
                    if (in_rel)
                    {
                        float rel_v;
                        if constexpr (FUSED_REL)
                            rel_v = dot16_h2_f32(r_h2, rel_proj_t + (int64_t) dist * 16);
                        else
                            rel_v = __half2float(rel_row_ptr[dist]);
                        val = fmaf(rel_v, LOG2E, val);
                    }
                }
                if constexpr (CHECK_MASK)
                {
                    if (!valid)
                        val = -INFINITY;
                }
            }
            s[j][i] = val;
            m_loc = fmaxf(m_loc, val);
        }
    }

    // 3. Zero-LDS Wave32 online softmax rescale
    const float m_tile = fmaxf(m_loc, __shfl_xor(m_loc, 16, 32));
    const float m_new = fmaxf(m_cur, m_tile);
    const bool any_valid = (m_new > NEG_INF_GUARD);
    const float m_exp = any_valid ? m_new : 0.0f;
    const float alpha = (m_cur > NEG_INF_GUARD && any_valid) ? exp2f(m_cur - m_exp) : 0.0f;

    #pragma unroll
    for (int d = 0; d < 8; ++d)
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            o[d][i] *= alpha;
    }

    // 4. Consume one 16x16 P subtile at a time into O += P @ V (keeps VGPRs < 200)
    float l_loc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        WmmaFragA p_j;
        exp2_and_pack_p_frag(s[j], m_exp, l_loc, p_j, lane);
        #pragma unroll
        for (int d = 0; d < 8; ++d)
        {
            WmmaFragB v_b;
            load_vb_swiz(v_b, sh_vt, d, j, lane);
            rdna_wmma::mma_sync(o[d], p_j, v_b);
        }
    }

    const float l_tile = l_loc + __shfl_xor(l_loc, 16, 32);
    l_cur = fmaf(l_cur, alpha, l_tile);
    m_cur = m_new;
}

// =============================================================================
// Kernel 0: Fast vectorized ring KV update (half8 = 16 bytes/thread)
// =============================================================================

__device__ __forceinline__ int load_slot_i32(const void* __restrict__ slots, bool slots_i64, int b)
{
    return slots_i64 ? (int) reinterpret_cast<const int64_t*>(slots)[b]
                     : (int) reinterpret_cast<const int32_t*>(slots)[b];
}

__global__ void inkling2_ring_kv_update_kernel(
    const half* __restrict__ k_new,
    const half* __restrict__ v_new,
    half* __restrict__ k_ring,
    half* __restrict__ v_ring,
    const void* __restrict__ slots,
    bool slots_i64,
    const int32_t* __restrict__ cache_seqlens,
    int kv_len,
    int n_kv_heads,
    int ring_size,
    int ring_mask,
    int cache_seqlen_offset
)
{
    // 16 threads handle 128 halves (1 head); 128 threads/block handle 8 (token, head) rows
    const int row = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 4);
    const int chunk8 = (int) (threadIdx.x & 15);
    const int total_rows = kv_len * n_kv_heads;
    const int b = (int) blockIdx.y;
    if (row >= total_rows)
        return;

    const int t = row / n_kv_heads;
    const int kv_head = row - t * n_kv_heads;
    const int slot = load_slot_i32(slots, slots_i64, b);
    const int pos = (cache_seqlens[b] + cache_seqlen_offset + t) & ring_mask;

    const int64_t src_off = (((int64_t) b * kv_len + t) * n_kv_heads + kv_head) * HEAD_DIM + (chunk8 << 3);
    const int64_t dst_off = (((int64_t) slot * ring_size + pos) * n_kv_heads + kv_head) * HEAD_DIM + (chunk8 << 3);

    *reinterpret_cast<uint4*>(k_ring + dst_off) = *reinterpret_cast<const uint4*>(k_new + src_off);
    *reinterpret_cast<uint4*>(v_ring + dst_off) = *reinterpret_cast<const uint4*>(v_new + src_off);
}

// =============================================================================
// Kernel 1: Native Wave32 WMMA SWA Ring Prefill Attention
// =============================================================================

template <int GQA_GROUP, bool FUSED_REL>
__launch_bounds__(GQA_GROUP == 3 ? 384 : 256, 1)
__global__ void inkling2_swa_ring_prefill_wmma_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_ring,
    const half* __restrict__ v_ring,
    const half* __restrict__ rel_logits,
    const half* __restrict__ rel_q,
    const half* __restrict__ rel_proj_t,
    const void* __restrict__ sinks_ptr,
    bool sinks_fp16,
    const void* __restrict__ slots,
    bool slots_i64,
    const int32_t* __restrict__ cache_seqlens,
    half* __restrict__ out,
    int q_len,
    int kv_append_len,
    int cache_seqlen_offset,
    int n_q_heads,
    int n_kv_heads,
    int ring_size,
    int ring_mask,
    float scale,
    int window_left,
    int rel_extent
)
{
    constexpr int BLOCK_M = (GQA_GROUP == 3) ? 64 : 128;
    constexpr int NTHREADS = (GQA_GROUP == 3) ? 384 : 256;

    __shared__ half sh_k[BLOCK_N][HEAD_DIM];
    __shared__ half sh_vt[HEAD_DIM][BLOCK_N];

    const int tid = (int) threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row_in_tile = lane & 15;

    const int q_block = (int) blockIdx.x;
    const int pid_bh = (int) blockIdx.y;

    int b, kv_head, q_head, w_m;
    if constexpr (GQA_GROUP == 3)
    {
        b = pid_bh / n_kv_heads;
        kv_head = pid_bh - b * n_kv_heads;
        const int w_head = wave_id >> 2;
        w_m = wave_id & 3;
        q_head = kv_head * 3 + w_head;
    }
    else
    {
        b = pid_bh / n_q_heads;
        q_head = pid_bh - b * n_q_heads;
        kv_head = q_head / (n_q_heads / n_kv_heads);
        w_m = wave_id;
    }

    const int slot = load_slot_i32(slots, slots_i64, b);
    const int total_k_len = cache_seqlens[b] + cache_seqlen_offset + kv_append_len;
    const int q_m0 = q_block * BLOCK_M;
    const int q_idx = q_m0 + (w_m << 4) + row_in_tile;
    const int q_abs_0 = total_k_len - q_len + q_m0;
    const int q_abs = total_k_len - q_len + q_idx;

    // Load Q into registers once (8 WmmaFragA = 64 VGPRs)
    WmmaFragA q_frag[8];
    if (q_idx < q_len)
    {
        const int64_t q_row = (((int64_t) b * q_len + q_idx) * n_q_heads + q_head) * HEAD_DIM;
        const half* q_ptr = q + q_row;
        #pragma unroll
        for (int k_sub = 0; k_sub < 8; ++k_sub)
            q_frag[k_sub].data = *reinterpret_cast<const half16_t*>(q_ptr + (k_sub << 4));
    }
    else
    {
        #pragma unroll
        for (int k_sub = 0; k_sub < 8; ++k_sub)
            q_frag[k_sub].clear();
    }

    // Load R (16 halves = 4 VGPRs) or compute rel_logits row pointer once
    __half2 r_h2[8];
    const half* rel_row_ptr = nullptr;
    if constexpr (FUSED_REL)
    {
        if (q_idx < q_len)
        {
            const int64_t r_off = (((int64_t) b * q_len + q_idx) * n_q_heads + q_head) * 16;
            const uint4* r_src = reinterpret_cast<const uint4*>(rel_q + r_off);
            uint4* r_dst = reinterpret_cast<uint4*>(r_h2);
            r_dst[0] = r_src[0];
            r_dst[1] = r_src[1];
        }
        else
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) r_h2[k] = __float2half2_rn(0.0f);
        }
    }
    else
    {
        if (q_idx < q_len)
            rel_row_ptr = rel_logits + (((int64_t) b * q_len + q_idx) * n_q_heads + q_head) * rel_extent;
    }

    WmmaFragC o[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) o[d].clear();
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const float qk_scale_log2e = scale * LOG2E;
    const int n_start = max(0, q_abs_0 - window_left);
    const int n_end = max(0, min(total_k_len, q_abs_0 + BLOCK_M));

    // 3-zone boundaries:
    //   Zone 1 [n_start, int_lo): left sliding-window boundary (masked)
    //   Zone 2 [int_lo,  int_hi): interior (fully valid: 0 <= dist <= window_left)
    //   Zone 3 [int_hi,  n_end):  right causal boundary (masked)
    const bool full_m_valid = (q_m0 + BLOCK_M <= q_len);
    int int_lo = n_end;
    int int_hi = n_end;
    if (full_m_valid && n_start < n_end)
    {
        const int left_need = max(0, (q_abs_0 + BLOCK_M - 1 - window_left) - n_start);
        const int left_tiles = (left_need + BLOCK_N - 1) / BLOCK_N;
        int_lo = min(n_end, n_start + left_tiles * BLOCK_N);
        const int int_limit = min(n_end, q_abs_0 + 1);
        const int int_span = max(0, int_limit - int_lo);
        int_hi = int_lo + (int_span / BLOCK_N) * BLOCK_N;
    }

    // Zone 1: Left boundary (masked)
    for (int n0 = n_start; n0 < int_lo; n0 += BLOCK_N)
    {
        load_swa_ring_kv_tile<NTHREADS>(
            sh_k, sh_vt, k_ring, v_ring, slot, ring_size, ring_mask,
            n_kv_heads, kv_head, n0, n_end, tid
        );
        __syncthreads();
        compute_wmma_attn_tile<true, true, FUSED_REL, true>(
            q_frag, o, m_cur, l_cur, sh_k, sh_vt,
            rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
            n0, n_end, q_idx, q_len, q_abs, window_left, rel_extent, lane
        );
        __syncthreads();
    }

    // Zone 2: Interior (unmasked!)
    for (int n0 = int_lo; n0 < int_hi; n0 += BLOCK_N)
    {
        load_swa_ring_kv_tile<NTHREADS>(
            sh_k, sh_vt, k_ring, v_ring, slot, ring_size, ring_mask,
            n_kv_heads, kv_head, n0, n_end, tid
        );
        __syncthreads();
        compute_wmma_attn_tile<false, true, FUSED_REL, false>(
            q_frag, o, m_cur, l_cur, sh_k, sh_vt,
            rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
            n0, n_end, q_idx, q_len, q_abs, window_left, rel_extent, lane
        );
        __syncthreads();
    }

    // Zone 3: Right causal boundary (masked)
    for (int n0 = int_hi; n0 < n_end; n0 += BLOCK_N)
    {
        load_swa_ring_kv_tile<NTHREADS>(
            sh_k, sh_vt, k_ring, v_ring, slot, ring_size, ring_mask,
            n_kv_heads, kv_head, n0, n_end, tid
        );
        __syncthreads();
        compute_wmma_attn_tile<true, true, FUSED_REL, true>(
            q_frag, o, m_cur, l_cur, sh_k, sh_vt,
            rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
            n0, n_end, q_idx, q_len, q_abs, window_left, rel_extent, lane
        );
        __syncthreads();
    }

    // Apply per-token attention sink and write FP16 output
    if (q_idx < q_len)
    {
        const int64_t sink_idx = ((int64_t) b * q_len + q_idx) * n_q_heads + q_head;
        const float sink_log2 = load_sink_val(sinks_ptr, sinks_fp16, sink_idx) * LOG2E;
        const float m_top = fmaxf(m_cur, sink_log2);
        const float alpha_s = (m_cur > NEG_INF_GUARD) ? exp2f(m_cur - m_top) : 0.0f;
        const float l_tot = fmaf(l_cur, alpha_s, exp2f(sink_log2 - m_top));
        const float scale_out = (l_tot > 0.0f) ? (alpha_s / l_tot) : 0.0f;

        const int col_base = (lane >= 16) ? 1 : 0;
        half* out_row = out + sink_idx * HEAD_DIM;
        #pragma unroll
        for (int d = 0; d < 8; ++d)
        {
            const int d_base = (d << 4) + col_base;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                out_row[d_base + (i << 1)] = __float2half(o[d][i] * scale_out);
        }
    }
}

// =============================================================================
// Kernel 2: Native Direct-Dequant Wave32 WMMA Paged Global Prefill Attention
// =============================================================================

template <int GQA_GROUP, int KV_MODE, bool FUSED_REL, bool SPLIT_KV, bool SPARSE_PAGES>
__launch_bounds__(GQA_GROUP == 3 ? 384 : 256, 1)
__global__ void inkling2_paged_global_prefill_wmma_kernel(
    const half* __restrict__ q,
    const void* __restrict__ k_cache_ptr,
    const void* __restrict__ v_cache_ptr,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    const float* __restrict__ codebook,
    const int32_t* __restrict__ k_qjl,
    const half* __restrict__ k_qjl_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ page_indices,
    const half* __restrict__ rel_logits,
    const half* __restrict__ rel_q,
    const half* __restrict__ rel_proj_t,
    const void* __restrict__ sinks_ptr,
    bool sinks_fp16,
    half* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int q_len,
    int total_q_len,
    int q_pos_offset,
    int kv_append_len,
    int num_pages_per_seq,
    int max_sel_pages,
    int num_splits,
    int n_q_heads,
    int n_kv_heads,
    int page_size,
    float scale,
    int rel_extent,
    float poly_c0,
    float poly_c1
)
{
    constexpr int BLOCK_M = (GQA_GROUP == 3) ? 64 : 128;
    constexpr int NTHREADS = (GQA_GROUP == 3) ? 384 : 256;
    constexpr bool USE_H32 = (KV_MODE >= 1);

    __shared__ half sh_k[BLOCK_N][HEAD_DIM];
    __shared__ half sh_vt[HEAD_DIM][BLOCK_N];

    const int tid = (int) threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row_in_tile = lane & 15;

    const int q_block = (int) blockIdx.x;
    const int pid_bh = (int) blockIdx.y;
    const int split = SPLIT_KV ? (int) blockIdx.z : 0;

    int b, kv_head, q_head, w_m;
    if constexpr (GQA_GROUP == 3)
    {
        b = pid_bh / n_kv_heads;
        kv_head = pid_bh - b * n_kv_heads;
        const int w_head = wave_id >> 2;
        w_m = wave_id & 3;
        q_head = kv_head * 3 + w_head;
    }
    else
    {
        b = pid_bh / n_q_heads;
        q_head = pid_bh - b * n_q_heads;
        kv_head = q_head / (n_q_heads / n_kv_heads);
        w_m = wave_id;
    }

    const int total_k_len = cache_seqlens[b] + kv_append_len;
    const int q_m0 = q_block * BLOCK_M;
    const int q_idx = q_m0 + (w_m << 4) + row_in_tile;
    const int q_abs_base = total_k_len - total_q_len + q_pos_offset;
    const int q_abs_0 = q_abs_base + q_m0;
    const int q_abs = q_abs_base + q_idx;
    const int n_end_all = max(0, min(min(total_k_len, num_pages_per_seq * page_size), q_abs_0 + BLOCK_M));

    // Determine split range BEFORE loading Q so empty splits exit immediately
    int s_start = 0;
    int s_end = n_end_all;
    int p_start = 0;
    int p_end = max_sel_pages;
    const int32_t* sel_ptr = nullptr;

    if constexpr (SPARSE_PAGES)
    {
        const int q_blocks = (q_len + BLOCK_M - 1) / BLOCK_M;
        sel_ptr = page_indices + (((int64_t) b * n_kv_heads + kv_head) * q_blocks + q_block) * max_sel_pages;
        if constexpr (SPLIT_KV)
        {
            const int per_split = (max_sel_pages + num_splits - 1) / num_splits;
            p_start = split * per_split;
            p_end = min(max_sel_pages, p_start + per_split);
        }
    }
    else if constexpr (SPLIT_KV)
    {
        const int total_tiles = (n_end_all + BLOCK_N - 1) / BLOCK_N;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        s_start = split * tiles_per_split * BLOCK_N;
        s_end = min(n_end_all, s_start + tiles_per_split * BLOCK_N);
    }

    const bool empty_split = SPARSE_PAGES ? (p_start >= p_end) : (s_start >= s_end);
    if constexpr (SPLIT_KV)
    {
        if (empty_split)
        {
            if (q_idx < q_len && lane < 16)
            {
                const int64_t row_id = ((int64_t) b * q_len + q_idx) * n_q_heads + q_head;
                const int64_t ml_off = (row_id * num_splits + split) * 2;
                partial_ml[ml_off + 0] = -INFINITY;
                partial_ml[ml_off + 1] = 0.0f;
            }
            return;
        }
    }

    // Load Q into registers once; apply in-register H32 when KV cache is H32-rotated
    WmmaFragA q_frag[8];
    if (q_idx < q_len)
    {
        const int64_t q_row = (((int64_t) b * q_len + q_idx) * n_q_heads + q_head) * HEAD_DIM;
        const half* q_ptr = q + q_row;
        #pragma unroll
        for (int k_sub = 0; k_sub < 8; ++k_sub)
            q_frag[k_sub].data = *reinterpret_cast<const half16_t*>(q_ptr + (k_sub << 4));
        if constexpr (USE_H32)
            apply_h32_q_frags(q_frag);
    }
    else
    {
        #pragma unroll
        for (int k_sub = 0; k_sub < 8; ++k_sub)
            q_frag[k_sub].clear();
    }

    __half2 r_h2[8];
    const half* rel_row_ptr = nullptr;
    if constexpr (FUSED_REL)
    {
        if (q_idx < q_len)
        {
            const int64_t r_off = (((int64_t) b * q_len + q_idx) * n_q_heads + q_head) * 16;
            const uint4* r_src = reinterpret_cast<const uint4*>(rel_q + r_off);
            uint4* r_dst = reinterpret_cast<uint4*>(r_h2);
            r_dst[0] = r_src[0];
            r_dst[1] = r_src[1];
        }
        else
        {
            #pragma unroll
            for (int k = 0; k < 8; ++k) r_h2[k] = __float2half2_rn(0.0f);
        }
    }
    else
    {
        if (q_idx < q_len)
            rel_row_ptr = rel_logits + (((int64_t) b * q_len + q_idx) * n_q_heads + q_head) * rel_extent;
    }

    WmmaFragC o[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) o[d].clear();
    float m_cur = -INFINITY;
    float l_cur = 0.0f;

    const float qk_scale_log2e = scale * LOG2E;
    const int32_t* bt_row = block_table + (int64_t) b * num_pages_per_seq;
    const bool full_m_valid = (q_m0 + BLOCK_M <= q_len);
    const int rel_min_n = q_abs_0 - rel_extent + 1;

    #define LOAD_PAGED_TILE(PHYS_P, P_OFF, N0_ARG, NLIM_ARG) \
        do { \
            if constexpr (KV_MODE == 0) \
            { \
                load_paged_fp16_kv_tile<NTHREADS>( \
                    sh_k, sh_vt, \
                    reinterpret_cast<const half*>(k_cache_ptr), \
                    reinterpret_cast<const half*>(v_cache_ptr), \
                    (PHYS_P), page_size, (P_OFF), \
                    n_kv_heads, kv_head, (N0_ARG), (NLIM_ARG), tid \
                ); \
            } \
            else \
            { \
                load_paged_quant_kv_tile<NTHREADS, KV_MODE>( \
                    sh_k, sh_vt, \
                    reinterpret_cast<const int32_t*>(k_cache_ptr), k_scales, \
                    reinterpret_cast<const int32_t*>(v_cache_ptr), v_scales, \
                    codebook, k_qjl, k_qjl_scales, \
                    (PHYS_P), page_size, (P_OFF), \
                    n_kv_heads, kv_head, (N0_ARG), (NLIM_ARG), poly_c0, poly_c1, tid \
                ); \
            } \
        } while (0)

    if constexpr (SPARSE_PAGES)
    {
        const int tiles_per_page = page_size / BLOCK_N;
        for (int idx_p = p_start; idx_p < p_end; ++idx_p)
        {
            const int log_page = sel_ptr[idx_p];
            if (log_page < 0 || log_page >= num_pages_per_seq)
                break;
            const int page_base_n = log_page * page_size;
            if (page_base_n >= n_end_all)
                break;
            const int phys_page = bt_row[log_page];

            for (int sub = 0; sub < tiles_per_page; ++sub)
            {
                const int page_off = sub * BLOCK_N;
                const int n0 = page_base_n + page_off;
                if (n0 >= n_end_all)
                    break;
                LOAD_PAGED_TILE(phys_page, page_off, n0, n_end_all);
                __syncthreads();
                const bool fast_interior = full_m_valid && (n0 + BLOCK_N <= n_end_all) &&
                                           (n0 + BLOCK_N <= rel_min_n) && (n0 + BLOCK_N <= q_abs_0 + 1);
                if (fast_interior)
                {
                    compute_wmma_attn_tile<false, false, FUSED_REL, false>(
                        q_frag, o, m_cur, l_cur, sh_k, sh_vt,
                        rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
                        n0, n_end_all, q_idx, q_len, q_abs, 0, rel_extent, lane
                    );
                }
                else
                {
                    compute_wmma_attn_tile<true, true, FUSED_REL, false>(
                        q_frag, o, m_cur, l_cur, sh_k, sh_vt,
                        rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
                        n0, n_end_all, q_idx, q_len, q_abs, 0, rel_extent, lane
                    );
                }
                __syncthreads();
            }
        }
    }
    else
    {
        // Dense two-loop interior / tail split
        int int_hi = s_start;
        if (full_m_valid && s_start < s_end)
        {
            const int hi_lim = min(s_end, min(max(0, rel_min_n), q_abs_0 + 1));
            if (hi_lim > s_start)
                int_hi = s_start + ((hi_lim - s_start) / BLOCK_N) * BLOCK_N;
        }

        // Loop 1: Unmasked interior (zero rel_logits, zero causal mask — 99%+ of 120K..256K)
        for (int n0 = s_start; n0 < int_hi; n0 += BLOCK_N)
        {
            const int log_page = n0 / page_size;
            const int page_off = n0 - log_page * page_size;
            const int phys_page = bt_row[log_page];
            LOAD_PAGED_TILE(phys_page, page_off, n0, s_end);
            __syncthreads();
            compute_wmma_attn_tile<false, false, FUSED_REL, false>(
                q_frag, o, m_cur, l_cur, sh_k, sh_vt,
                rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
                n0, s_end, q_idx, q_len, q_abs, 0, rel_extent, lane
            );
            __syncthreads();
        }

        // Loop 2: Rel + causal tail (~17 tiles)
        for (int n0 = int_hi; n0 < s_end; n0 += BLOCK_N)
        {
            const int log_page = n0 / page_size;
            const int page_off = n0 - log_page * page_size;
            const int phys_page = bt_row[log_page];
            LOAD_PAGED_TILE(phys_page, page_off, n0, s_end);
            __syncthreads();
            compute_wmma_attn_tile<true, true, FUSED_REL, false>(
                q_frag, o, m_cur, l_cur, sh_k, sh_vt,
                rel_row_ptr, r_h2, rel_proj_t, qk_scale_log2e,
                n0, s_end, q_idx, q_len, q_abs, 0, rel_extent, lane
            );
            __syncthreads();
        }
    }
    #undef LOAD_PAGED_TILE

    if constexpr (SPLIT_KV)
    {
        // Write unnormalized partial_o and (m_cur, l_cur) for split-combine kernel
        if (q_idx < q_len)
        {
            const int64_t row_id = ((int64_t) b * q_len + q_idx) * n_q_heads + q_head;
            const int64_t po_base = (row_id * num_splits + split) * HEAD_DIM;
            const int col_base = (lane >= 16) ? 1 : 0;
            #pragma unroll
            for (int d = 0; d < 8; ++d)
            {
                const int d_base = (d << 4) + col_base;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial_o[po_base + d_base + (i << 1)] = o[d][i];
            }
            if (lane < 16)
            {
                const int64_t ml_off = (row_id * num_splits + split) * 2;
                partial_ml[ml_off + 0] = m_cur;
                partial_ml[ml_off + 1] = l_cur;
            }
        }
    }
    else
    {
        // Finalize directly: apply sink, normalize, optional inverse H32, store FP16
        float scale_out = 0.0f;
        if (q_idx < q_len)
        {
            const int64_t sink_idx = ((int64_t) b * q_len + q_idx) * n_q_heads + q_head;
            const float sink_log2 = load_sink_val(sinks_ptr, sinks_fp16, sink_idx) * LOG2E;
            const float m_top = fmaxf(m_cur, sink_log2);
            const float alpha_s = (m_cur > NEG_INF_GUARD) ? exp2f(m_cur - m_top) : 0.0f;
            const float l_tot = fmaf(l_cur, alpha_s, exp2f(sink_log2 - m_top));
            scale_out = (l_tot > 0.0f) ? (alpha_s / l_tot) : 0.0f;
        }

        #pragma unroll
        for (int d = 0; d < 8; ++d)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                o[d][i] *= scale_out;
        }

        // All 32 lanes stay converged for H32 shuffle even on tail rows
        if constexpr (USE_H32)
            apply_h32_o_frags(o, lane);

        if (q_idx < q_len)
        {
            const int64_t out_row_idx = ((int64_t) b * q_len + q_idx) * n_q_heads + q_head;
            const int col_base = (lane >= 16) ? 1 : 0;
            half* out_row = out + out_row_idx * HEAD_DIM;
            #pragma unroll
            for (int d = 0; d < 8; ++d)
            {
                const int d_base = (d << 4) + col_base;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    out_row[d_base + (i << 1)] = __float2half(o[d][i]);
            }
        }
    }
}

// =============================================================================
// Kernel 2b: Split-KV Combine (1 wave32 per (b, q_idx, q_head), optional H32)
// =============================================================================

template <bool USE_H32>
__global__ void inkling2_attn_split_combine_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    const void* __restrict__ sinks_ptr,
    bool sinks_fp16,
    half* __restrict__ out,
    int64_t total_rows,
    int num_splits
)
{
    // 4 waves (128 threads) per block, 1 wave per row -> 4 consecutive dims per lane
    const int wave_in_blk = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int64_t row_id = (int64_t) blockIdx.x * 4 + wave_in_blk;
    if (row_id >= total_rows)
        return;

    const float sink_log2 = load_sink_val(sinks_ptr, sinks_fp16, row_id) * LOG2E;
    const float* ml_row = partial_ml + row_id * num_splits * 2;

    float m_top = sink_log2;
    for (int s = 0; s < num_splits; ++s)
    {
        const float ms = ml_row[s * 2];
        m_top = fmaxf(m_top, ms);
    }

    float l_tot = exp2f(sink_log2 - m_top);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const int d0 = lane << 2;
    const float* po_row = partial_o + row_id * num_splits * HEAD_DIM;

    for (int s = 0; s < num_splits; ++s)
    {
        const float ms = ml_row[s * 2];
        const float ls = ml_row[s * 2 + 1];
        if (ms > NEG_INF_GUARD && ls > 0.0f)
        {
            const float w = exp2f(ms - m_top);
            l_tot = fmaf(ls, w, l_tot);
            const float4 v = *reinterpret_cast<const float4*>(po_row + (int64_t) s * HEAD_DIM + d0);
            o0 = fmaf(v.x, w, o0);
            o1 = fmaf(v.y, w, o1);
            o2 = fmaf(v.z, w, o2);
            o3 = fmaf(v.w, w, o3);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;
    o2 *= inv_l;
    o3 *= inv_l;

    // 32 lanes x 4 consecutive dims = 4 independent 8-lane subgroups of 32 dims -> exact H32
    if constexpr (USE_H32)
        exl3_turbo4::had32_subgroup_norm(o0, o1, o2, o3, lane);

    half* out_row = out + row_id * HEAD_DIM + d0;
    const __half2 h01 = __floats2half2_rn(o0, o1);
    const __half2 h23 = __floats2half2_rn(o2, o3);
    *reinterpret_cast<__half2*>(out_row + 0) = h01;
    *reinterpret_cast<__half2*>(out_row + 2) = h23;
}

// =============================================================================
// Kernel 3a: Track B.3a Conservative INT8 [k_min, k_max] Page Bounding Box
// =============================================================================

__global__ void inkling2_update_page_k_summary_kernel(
    const half* __restrict__ k_new,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cache_seqlens,
    int8_t* __restrict__ k_min_i8,
    int8_t* __restrict__ k_max_i8,
    half* __restrict__ k_sum_scale,
    int kv_len,
    int n_kv_heads,
    int num_pages_per_seq,
    int page_size
)
{
    __shared__ float sh_wave_max[4];

    const int d = (int) threadIdx.x;  // 0..127
    const int p_rel = (int) blockIdx.x;
    const int pid_bh = (int) blockIdx.y;
    const int b = pid_bh / n_kv_heads;
    const int kv_head = pid_bh - b * n_kv_heads;

    const int seq0 = cache_seqlens[b];
    const int seq_end = seq0 + kv_len;
    const int p0 = seq0 / page_size;
    const int p1 = (seq_end - 1) / page_size;
    const int log_p = p0 + p_rel;
    if (log_p > p1 || log_p >= num_pages_per_seq)
        return;

    const int tok_start = max(seq0, log_p * page_size);
    const int tok_end = min(seq_end, (log_p + 1) * page_size);
    const int phys_p = block_table[(int64_t) b * num_pages_per_seq + log_p];
    const int64_t sum_head_idx = (int64_t) phys_p * n_kv_heads + kv_head;
    const int64_t sum_elem_idx = sum_head_idx * HEAD_DIM + d;

    float lo, hi;
    if (tok_start == log_p * page_size)
    {
        lo = 1e30f;
        hi = -1e30f;
    }
    else
    {
        const float old_sc = __half2float(k_sum_scale[sum_head_idx]);
        lo = (float) k_min_i8[sum_elem_idx] * old_sc;
        hi = (float) k_max_i8[sum_elem_idx] * old_sc;
    }

    for (int pos = tok_start; pos < tok_end; ++pos)
    {
        const int t = pos - seq0;
        const int64_t k_off = (((int64_t) b * kv_len + t) * n_kv_heads + kv_head) * HEAD_DIM + d;
        const float v = __half2float(k_new[k_off]);
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }

    // Reduce absmax across 128 threads (4 waves)
    float amax = fmaxf(fabsf(lo), fabsf(hi));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
    if ((d & 31) == 0)
        sh_wave_max[d >> 5] = amax;
    __syncthreads();

    float g_amax = fmaxf(fmaxf(sh_wave_max[0], sh_wave_max[1]), fmaxf(sh_wave_max[2], sh_wave_max[3]));
    // Use g_amax / 126.0f rounded to FP16 so 127 * sc strictly covers g_amax even after
    // FP16 round-to-nearest-even, and quantize against the exact stored FP16 scale.
    const half sc_h = __float2half(fmaxf(g_amax / 126.0f, 1e-5f));
    const float sc = __half2float(sc_h);
    const float inv_sc = 1.0f / sc;

    // Conservative outer rounding (floor for min, ceil for max) preserves true bounding box
    const int q_lo = max(-127, min(127, (int) floorf(lo * inv_sc)));
    const int q_hi = max(-127, min(127, (int) ceilf(hi * inv_sc)));
    k_min_i8[sum_elem_idx] = (int8_t) q_lo;
    k_max_i8[sum_elem_idx] = (int8_t) q_hi;
    if (d == 0)
        k_sum_scale[sum_head_idx] = sc_h;
}

// =============================================================================
// Kernel 3b: Track B.3a Quest Bounding-Box Sparse Page Selector
// =============================================================================

static constexpr int SPARSE_MAX_MID_PAGES = 4096;  // Up to 1M+ context at PAGE_SIZE=256
static constexpr int SPARSE_MAX_GQA = 8;

__global__ void inkling2_select_sparse_pages_kernel(
    const half* __restrict__ q,
    const int8_t* __restrict__ k_min_i8,
    const int8_t* __restrict__ k_max_i8,
    const half* __restrict__ k_sum_scale,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ cache_seqlens,
    int32_t* __restrict__ page_indices,
    int q_len,
    int kv_append_len,
    int n_q_heads,
    int n_kv_heads,
    int num_pages_per_seq,
    int page_size,
    int block_m,
    int sink_pages,
    int recent_pages,
    int topk_pages
)
{
    __shared__ float sh_qlo[SPARSE_MAX_GQA][HEAD_DIM];
    __shared__ float sh_qhi[SPARSE_MAX_GQA][HEAD_DIM];
    __shared__ float sh_scores[SPARSE_MAX_MID_PAGES];
    __shared__ float sh_red_val[8];
    __shared__ int sh_red_idx[8];
    __shared__ int sh_sel_mid[256];  // up to 256 top-K middle pages

    const int tid = (int) threadIdx.x;  // 0..255 (8 waves)
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int q_block = (int) blockIdx.x;
    const int q_blocks = (int) gridDim.x;
    const int pid_bh = (int) blockIdx.y;
    const int b = pid_bh / n_kv_heads;
    const int kv_head = pid_bh - b * n_kv_heads;
    const int group_size = n_q_heads / n_kv_heads;
    const int max_sel = sink_pages + recent_pages + topk_pages;

    const int total_k_len = cache_seqlens[b] + kv_append_len;
    const int q_m0 = q_block * block_m;
    const int q_m1 = min(q_len, q_m0 + block_m);
    const int q_abs_max = total_k_len - q_len + max(q_m0, q_m1 - 1);
    const int n_valid_pages = min(num_pages_per_seq, max(0, (q_abs_max >= 0) ? (q_abs_max / page_size + 1) : 0));

    int32_t* out_row = page_indices + (((int64_t) b * n_kv_heads + kv_head) * q_blocks + q_block) * max_sel;

    // Fast dense path when total valid pages <= max_sel
    if (n_valid_pages <= max_sel)
    {
        for (int i = tid; i < max_sel; i += 256)
            out_row[i] = (i < n_valid_pages) ? i : -1;
        return;
    }

    const int mid_lo = sink_pages;
    const int mid_hi = n_valid_pages - recent_pages;
    const int n_mid = mid_hi - mid_lo;
    if (n_mid <= 0 || n_mid > SPARSE_MAX_MID_PAGES || topk_pages > 256)
    {
        // Defensive fallback: attend to first sink + last (max_sel - sink) pages
        for (int i = tid; i < max_sel; i += 256)
        {
            if (i < sink_pages)
                out_row[i] = i;
            else
                out_row[i] = n_valid_pages - (max_sel - i);
        }
        return;
    }

    // Step 1: Build tight per-Q-head bounding boxes [q_lo, q_hi] across q_block rows
    const int d = tid & 127;
    const int half_id = tid >> 7;  // 0 or 1
    const int q_mid = q_m0 + ((q_m1 - q_m0) >> 1);
    const int r_lo = (half_id == 0) ? q_m0 : q_mid;
    const int r_hi = (half_id == 0) ? q_mid : q_m1;

    for (int h = 0; h < group_size; ++h)
    {
        const int q_head = kv_head * group_size + h;
        float lo = 1e30f;
        float hi = -1e30f;
        for (int r = r_lo; r < r_hi; ++r)
        {
            const int64_t q_off = (((int64_t) b * q_len + r) * n_q_heads + q_head) * HEAD_DIM + d;
            const float v = __half2float(q[q_off]);
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        if (half_id == 0)
        {
            sh_qlo[h][d] = lo;
            sh_qhi[h][d] = hi;
        }
        __syncthreads();
        if (half_id == 1)
        {
            sh_qlo[h][d] = fminf(sh_qlo[h][d], lo);
            sh_qhi[h][d] = fmaxf(sh_qhi[h][d], hi);
        }
        __syncthreads();
    }

    // Step 2: Score every middle page using Quest upper bound across sibling Q heads
    const int32_t* bt_row = block_table + (int64_t) b * num_pages_per_seq;
    const int d0 = lane << 2;

    for (int m_idx = wave_id; m_idx < n_mid; m_idx += 8)
    {
        const int log_p = mid_lo + m_idx;
        const int phys_p = bt_row[log_p];
        const int64_t sum_head = (int64_t) phys_p * n_kv_heads + kv_head;
        const float sc = __half2float(k_sum_scale[sum_head]);
        const int64_t elem_base = sum_head * HEAD_DIM + d0;

        float klo[4], khi[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            klo[k] = (float) k_min_i8[elem_base + k] * sc;
            khi[k] = (float) k_max_i8[elem_base + k] * sc;
        }

        float best_h = -1e30f;
        for (int h = 0; h < group_size; ++h)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const float ql = sh_qlo[h][d0 + k];
                const float qh = sh_qhi[h][d0 + k];
                const float p0 = fmaxf(ql * klo[k], ql * khi[k]);
                const float p1 = fmaxf(qh * klo[k], qh * khi[k]);
                sum += fmaxf(p0, p1);
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1)
                sum += __shfl_xor(sum, mask, 32);
            best_h = fmaxf(best_h, sum);
        }

        if (lane == 0)
            sh_scores[m_idx] = best_h;
    }
    __syncthreads();

    // Step 3: Parallel Top-K selection over sh_scores[0..n_mid-1]
    for (int k = 0; k < topk_pages; ++k)
    {
        float best_v = -INFINITY;
        int best_i = -1;
        for (int i = tid; i < n_mid; i += 256)
        {
            const float v = sh_scores[i];
            if (v > best_v || (v == best_v && (best_i < 0 || i < best_i)))
            {
                best_v = v;
                best_i = i;
            }
        }
        // Wave32 argmax
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
        {
            const float pv = __shfl_xor(best_v, mask, 32);
            const int pi = __shfl_xor(best_i, mask, 32);
            if (pv > best_v || (pv == best_v && pi >= 0 && (best_i < 0 || pi < best_i)))
            {
                best_v = pv;
                best_i = pi;
            }
        }
        if (lane == 0)
        {
            sh_red_val[wave_id] = best_v;
            sh_red_idx[wave_id] = best_i;
        }
        __syncthreads();

        if (tid == 0)
        {
            float gv = -INFINITY;
            int gi = 0;
            for (int w = 0; w < 8; ++w)
            {
                const float wv = sh_red_val[w];
                const int wi = sh_red_idx[w];
                if (wi >= 0 && (wv > gv || (wv == gv && wi < gi)))
                {
                    gv = wv;
                    gi = wi;
                }
            }
            sh_sel_mid[k] = mid_lo + gi;
            sh_scores[gi] = -INFINITY;
        }
        __syncthreads();
    }

    // Step 4: Sort selected middle page indices ascending (tiny insertion sort on <= 256 ints)
    if (tid == 0)
    {
        for (int i = 1; i < topk_pages; ++i)
        {
            const int key = sh_sel_mid[i];
            int j = i - 1;
            while (j >= 0 && sh_sel_mid[j] > key)
            {
                sh_sel_mid[j + 1] = sh_sel_mid[j];
                --j;
            }
            sh_sel_mid[j + 1] = key;
        }
    }
    __syncthreads();

    // Step 5: Write ascending [0..sink-1, topk_sorted..., mid_hi..n_valid_pages-1]
    for (int i = tid; i < max_sel; i += 256)
    {
        if (i < sink_pages)
            out_row[i] = i;
        else if (i < sink_pages + topk_pages)
            out_row[i] = sh_sel_mid[i - sink_pages];
        else
            out_row[i] = mid_hi + (i - sink_pages - topk_pages);
    }
}

// =============================================================================
// Dispatch helpers
// =============================================================================

static int choose_global_prefill_splits(
    int bsz,
    int q_len,
    int n_q_heads,
    int n_kv_heads,
    int max_k_len,
    int block_m,
    bool gqa3,
    int device_index
)
{
    const int q_blocks = (q_len + block_m - 1) / block_m;
    const int base_wgs = q_blocks * bsz * (gqa3 ? n_kv_heads : n_q_heads);
    if (max_k_len < 4096)
        return 1;

    // RX 7800 XT has 60 CUs (30 WGPs x 2 WGs/WGP = 60 concurrent WGs).
    int cu_count = 60;
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, device_index) == hipSuccess && prop.multiProcessorCount > 0)
        cu_count = prop.multiProcessorCount;

    if (base_wgs >= cu_count)
        return 1;

    int want = (cu_count + base_wgs - 1) / std::max(base_wgs, 1);
    int max_by_k = std::max(1, max_k_len / (8 * BLOCK_N));
    // Cap partial_o scratch at <= 32 MiB
    const int64_t row_bytes = (int64_t) bsz * q_len * n_q_heads * HEAD_DIM * (int64_t) sizeof(float);
    int max_by_vram = (row_bytes > 0) ? (int) std::max<int64_t>(1, (32LL * 1024 * 1024) / row_bytes) : 1;

    int sp = std::min({want, max_by_k, max_by_vram, 16});
    return std::max(1, sp);
}

template <int GQA_GROUP, int KV_MODE, bool FUSED_REL, bool SPLIT_KV, bool SPARSE_PAGES>
static void launch_paged_global_impl(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const half* k_scales_ptr,
    const half* v_scales_ptr,
    const float* codebook_ptr,
    const int32_t* k_qjl_ptr,
    const half* k_qjl_scales_ptr,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const int32_t* page_indices_ptr,
    const half* rel_logits_ptr,
    const half* rel_q_ptr,
    const half* rel_proj_t_ptr,
    const void* sinks_ptr,
    bool sinks_fp16,
    at::Tensor& out,
    float* partial_o_ptr,
    float* partial_ml_ptr,
    int bsz,
    int q_len,
    int total_q_len,
    int q_pos_offset,
    int kv_append_len,
    int num_pages_per_seq,
    int max_sel_pages,
    int num_splits,
    int n_q_heads,
    int n_kv_heads,
    int page_size,
    float scale,
    int rel_extent,
    float poly_c0,
    float poly_c1,
    hipStream_t stream
)
{
    constexpr int BLOCK_M = (GQA_GROUP == 3) ? 64 : 128;
    constexpr int NTHREADS = (GQA_GROUP == 3) ? 384 : 256;
    const int q_blocks = (q_len + BLOCK_M - 1) / BLOCK_M;
    const int grid_y = bsz * ((GQA_GROUP == 3) ? n_kv_heads : n_q_heads);
    const dim3 grid(q_blocks, grid_y, SPLIT_KV ? num_splits : 1);
    const dim3 block(NTHREADS);

    hipLaunchKernelGGL(
        (inkling2_paged_global_prefill_wmma_kernel<GQA_GROUP, KV_MODE, FUSED_REL, SPLIT_KV, SPARSE_PAGES>),
        grid, block, 0, stream,
        reinterpret_cast<const half*>(q.data_ptr()),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        k_scales_ptr,
        v_scales_ptr,
        codebook_ptr,
        k_qjl_ptr,
        k_qjl_scales_ptr,
        block_table.data_ptr<int32_t>(),
        cache_seqlens.data_ptr<int32_t>(),
        page_indices_ptr,
        rel_logits_ptr,
        rel_q_ptr,
        rel_proj_t_ptr,
        sinks_ptr,
        sinks_fp16,
        reinterpret_cast<half*>(out.data_ptr()),
        partial_o_ptr,
        partial_ml_ptr,
        q_len,
        total_q_len,
        q_pos_offset,
        kv_append_len,
        num_pages_per_seq,
        max_sel_pages,
        num_splits,
        n_q_heads,
        n_kv_heads,
        page_size,
        scale,
        rel_extent,
        poly_c0,
        poly_c1
    );
}

template <int GQA_GROUP, int KV_MODE>
static void dispatch_paged_global_flags(
    bool fused_rel,
    bool split_kv,
    bool sparse_pages,
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const half* k_scales_ptr,
    const half* v_scales_ptr,
    const float* codebook_ptr,
    const int32_t* k_qjl_ptr,
    const half* k_qjl_scales_ptr,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const int32_t* page_indices_ptr,
    const half* rel_logits_ptr,
    const half* rel_q_ptr,
    const half* rel_proj_t_ptr,
    const void* sinks_ptr,
    bool sinks_fp16,
    at::Tensor& out,
    float* partial_o_ptr,
    float* partial_ml_ptr,
    int bsz,
    int q_len,
    int total_q_len,
    int q_pos_offset,
    int kv_append_len,
    int num_pages_per_seq,
    int max_sel_pages,
    int num_splits,
    int n_q_heads,
    int n_kv_heads,
    int page_size,
    float scale,
    int rel_extent,
    float poly_c0,
    float poly_c1,
    hipStream_t stream
)
{
    #define CALL_IMPL(FR, SP, SG) \
        launch_paged_global_impl<GQA_GROUP, KV_MODE, FR, SP, SG>( \
            q, k_cache, v_cache, k_scales_ptr, v_scales_ptr, codebook_ptr, \
            k_qjl_ptr, k_qjl_scales_ptr, block_table, cache_seqlens, page_indices_ptr, \
            rel_logits_ptr, rel_q_ptr, rel_proj_t_ptr, sinks_ptr, sinks_fp16, \
            out, partial_o_ptr, partial_ml_ptr, bsz, q_len, total_q_len, q_pos_offset, \
            kv_append_len, num_pages_per_seq, max_sel_pages, num_splits, \
            n_q_heads, n_kv_heads, page_size, scale, rel_extent, poly_c0, poly_c1, stream)

    const int key = (fused_rel ? 4 : 0) | (split_kv ? 2 : 0) | (sparse_pages ? 1 : 0);
    switch (key)
    {
        case 0: CALL_IMPL(false, false, false); break;
        case 1: CALL_IMPL(false, false, true);  break;
        case 2: CALL_IMPL(false, true,  false); break;
        case 3: CALL_IMPL(false, true,  true);  break;
        case 4: CALL_IMPL(true,  false, false); break;
        case 5: CALL_IMPL(true,  false, true);  break;
        case 6: CALL_IMPL(true,  true,  false); break;
        case 7: CALL_IMPL(true,  true,  true);  break;
    }
    #undef CALL_IMPL
}

}  // namespace

// =============================================================================
// Public C++ Entry Points
// =============================================================================

at::Tensor inkling2_swa_ring_prefill_wmma(
    const at::Tensor& q,
    const c10::optional<at::Tensor>& k_new,
    const c10::optional<at::Tensor>& v_new,
    at::Tensor& k_ring,
    at::Tensor& v_ring,
    const c10::optional<at::Tensor>& rel_logits,
    const c10::optional<at::Tensor>& rel_q,
    const c10::optional<at::Tensor>& rel_proj_t,
    const at::Tensor& sinks,
    const at::Tensor& slots,
    const at::Tensor& cache_seqlens,
    float scale,
    int window_left,
    int rel_extent,
    int cache_seqlen_offset
)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 4,
                "inkling2_swa_ring_prefill_wmma: q must be 4D CUDA FP16");
    TORCH_CHECK(q.size(3) == HEAD_DIM, "inkling2_swa_ring_prefill_wmma: head_dim must be 128");
    TORCH_CHECK(k_ring.is_cuda() && v_ring.is_cuda() && k_ring.scalar_type() == at::kHalf && v_ring.scalar_type() == at::kHalf,
                "inkling2_swa_ring_prefill_wmma: k_ring/v_ring must be CUDA FP16");
    TORCH_CHECK(k_ring.is_contiguous() && v_ring.is_contiguous(),
                "inkling2_swa_ring_prefill_wmma: k_ring/v_ring must be contiguous");
    TORCH_CHECK(slots.is_cuda() && (slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong),
                "inkling2_swa_ring_prefill_wmma: slots must be int32 or int64 CUDA tensor");
    const at::Tensor slots_c = slots.is_contiguous() ? slots : slots.contiguous();
    const bool slots_i64 = (slots_c.scalar_type() == at::kLong);
    TORCH_CHECK(cache_seqlens.is_cuda() && cache_seqlens.scalar_type() == at::kInt && cache_seqlens.is_contiguous(),
                "inkling2_swa_ring_prefill_wmma: cache_seqlens must be contiguous int32");

    const at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    const at::Tensor sinks_c = sinks.is_contiguous() ? sinks : sinks.contiguous();
    const bool sinks_fp16 = (sinks_c.scalar_type() == at::kHalf);
    TORCH_CHECK(sinks_fp16 || sinks_c.scalar_type() == at::kFloat,
                "inkling2_swa_ring_prefill_wmma: sinks must be FP16 or FP32");

    const int bsz = (int) q_c.size(0);
    const int q_len = (int) q_c.size(1);
    const int n_q_heads = (int) q_c.size(2);
    const int ring_size = (int) k_ring.size(1);
    const int n_kv_heads = (int) k_ring.size(2);
    TORCH_CHECK(ring_size > 0 && (ring_size & (ring_size - 1)) == 0,
                "inkling2_swa_ring_prefill_wmma: ring_size must be a power of 2");
    TORCH_CHECK(n_q_heads % n_kv_heads == 0,
                "inkling2_swa_ring_prefill_wmma: n_q_heads must be divisible by n_kv_heads");

    const at::cuda::OptionalCUDAGuard device_guard(q_c.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    int kv_len = 0;
    if (k_new.has_value() && v_new.has_value() && k_new->size(1) > 0)
    {
        const at::Tensor k_c = k_new->is_contiguous() ? *k_new : k_new->contiguous();
        const at::Tensor v_c = v_new->is_contiguous() ? *v_new : v_new->contiguous();
        kv_len = (int) k_c.size(1);
        TORCH_CHECK(k_c.scalar_type() == at::kHalf && v_c.scalar_type() == at::kHalf,
                    "inkling2_swa_ring_prefill_wmma: k_new/v_new must be FP16");
        const int total_rows = kv_len * n_kv_heads;
        const dim3 upd_grid((total_rows + 7) / 8, bsz);
        hipLaunchKernelGGL(
            inkling2_ring_kv_update_kernel,
            upd_grid, dim3(128), 0, stream,
            reinterpret_cast<const half*>(k_c.data_ptr()),
            reinterpret_cast<const half*>(v_c.data_ptr()),
            reinterpret_cast<half*>(k_ring.data_ptr()),
            reinterpret_cast<half*>(v_ring.data_ptr()),
            slots_c.data_ptr(),
            slots_i64,
            cache_seqlens.data_ptr<int32_t>(),
            kv_len,
            n_kv_heads,
            ring_size,
            ring_size - 1,
            cache_seqlen_offset
        );
    }

    at::Tensor out = at::empty_like(q_c);
    if (q_len == 0)
        return out;

    const bool fused_rel = !rel_logits.has_value();
    at::Tensor rl_c, rq_c, rp_c;
    const half* rel_logits_ptr = nullptr;
    const half* rel_q_ptr = nullptr;
    const half* rel_proj_t_ptr = nullptr;
    if (fused_rel)
    {
        TORCH_CHECK(rel_q.has_value() && rel_proj_t.has_value(),
                    "inkling2_swa_ring_prefill_wmma: provide rel_logits or (rel_q, rel_proj_t)");
        rq_c = rel_q->is_contiguous() ? *rel_q : rel_q->contiguous();
        rp_c = rel_proj_t->is_contiguous() ? *rel_proj_t : rel_proj_t->contiguous();
        TORCH_CHECK(rq_c.scalar_type() == at::kHalf && rp_c.scalar_type() == at::kHalf,
                    "inkling2_swa_ring_prefill_wmma: rel_q/rel_proj_t must be FP16");
        TORCH_CHECK(rq_c.size(3) == 16 && rp_c.size(1) == 16 && rp_c.size(0) == rel_extent,
                    "inkling2_swa_ring_prefill_wmma: fused_rel requires d_rel=16 and rel_proj_t (rel_extent, 16)");
        rel_q_ptr = reinterpret_cast<const half*>(rq_c.data_ptr());
        rel_proj_t_ptr = reinterpret_cast<const half*>(rp_c.data_ptr());
    }
    else
    {
        rl_c = rel_logits->is_contiguous() ? *rel_logits : rel_logits->contiguous();
        TORCH_CHECK(rl_c.scalar_type() == at::kHalf && rl_c.size(3) == rel_extent,
                    "inkling2_swa_ring_prefill_wmma: rel_logits must be FP16 with last dim == rel_extent");
        rel_logits_ptr = reinterpret_cast<const half*>(rl_c.data_ptr());
    }

    const bool use_gqa3 = ((n_q_heads / n_kv_heads) == 3);
    if (use_gqa3)
    {
        const dim3 grid((q_len + 63) / 64, bsz * n_kv_heads);
        if (fused_rel)
        {
            hipLaunchKernelGGL(
                (inkling2_swa_ring_prefill_wmma_kernel<3, true>),
                grid, dim3(384), 0, stream,
                reinterpret_cast<const half*>(q_c.data_ptr()),
                reinterpret_cast<const half*>(k_ring.data_ptr()),
                reinterpret_cast<const half*>(v_ring.data_ptr()),
                rel_logits_ptr, rel_q_ptr, rel_proj_t_ptr,
                sinks_c.data_ptr(), sinks_fp16,
                slots_c.data_ptr(), slots_i64, cache_seqlens.data_ptr<int32_t>(),
                reinterpret_cast<half*>(out.data_ptr()),
                q_len, kv_len, cache_seqlen_offset,
                n_q_heads, n_kv_heads, ring_size, ring_size - 1,
                scale, window_left, rel_extent
            );
        }
        else
        {
            hipLaunchKernelGGL(
                (inkling2_swa_ring_prefill_wmma_kernel<3, false>),
                grid, dim3(384), 0, stream,
                reinterpret_cast<const half*>(q_c.data_ptr()),
                reinterpret_cast<const half*>(k_ring.data_ptr()),
                reinterpret_cast<const half*>(v_ring.data_ptr()),
                rel_logits_ptr, rel_q_ptr, rel_proj_t_ptr,
                sinks_c.data_ptr(), sinks_fp16,
                slots_c.data_ptr(), slots_i64, cache_seqlens.data_ptr<int32_t>(),
                reinterpret_cast<half*>(out.data_ptr()),
                q_len, kv_len, cache_seqlen_offset,
                n_q_heads, n_kv_heads, ring_size, ring_size - 1,
                scale, window_left, rel_extent
            );
        }
    }
    else
    {
        const dim3 grid((q_len + 127) / 128, bsz * n_q_heads);
        if (fused_rel)
        {
            hipLaunchKernelGGL(
                (inkling2_swa_ring_prefill_wmma_kernel<1, true>),
                grid, dim3(256), 0, stream,
                reinterpret_cast<const half*>(q_c.data_ptr()),
                reinterpret_cast<const half*>(k_ring.data_ptr()),
                reinterpret_cast<const half*>(v_ring.data_ptr()),
                rel_logits_ptr, rel_q_ptr, rel_proj_t_ptr,
                sinks_c.data_ptr(), sinks_fp16,
                slots_c.data_ptr(), slots_i64, cache_seqlens.data_ptr<int32_t>(),
                reinterpret_cast<half*>(out.data_ptr()),
                q_len, kv_len, cache_seqlen_offset,
                n_q_heads, n_kv_heads, ring_size, ring_size - 1,
                scale, window_left, rel_extent
            );
        }
        else
        {
            hipLaunchKernelGGL(
                (inkling2_swa_ring_prefill_wmma_kernel<1, false>),
                grid, dim3(256), 0, stream,
                reinterpret_cast<const half*>(q_c.data_ptr()),
                reinterpret_cast<const half*>(k_ring.data_ptr()),
                reinterpret_cast<const half*>(v_ring.data_ptr()),
                rel_logits_ptr, rel_q_ptr, rel_proj_t_ptr,
                sinks_c.data_ptr(), sinks_fp16,
                slots_c.data_ptr(), slots_i64, cache_seqlens.data_ptr<int32_t>(),
                reinterpret_cast<half*>(out.data_ptr()),
                q_len, kv_len, cache_seqlen_offset,
                n_q_heads, n_kv_heads, ring_size, ring_size - 1,
                scale, window_left, rel_extent
            );
        }
    }

    cuda_check(cudaPeekAtLastError());
    return out;
}

at::Tensor inkling2_paged_global_prefill_wmma(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    int kv_append_len,
    const c10::optional<at::Tensor>& rel_logits,
    const c10::optional<at::Tensor>& rel_q,
    const c10::optional<at::Tensor>& rel_proj_t,
    const at::Tensor& sinks,
    const c10::optional<at::Tensor>& k_scales,
    const c10::optional<at::Tensor>& v_scales,
    const c10::optional<at::Tensor>& codebook,
    const c10::optional<at::Tensor>& k_qjl,
    const c10::optional<at::Tensor>& k_qjl_scales,
    const c10::optional<at::Tensor>& page_indices,
    int kv_mode,
    int page_size,
    float scale,
    int rel_extent,
    float poly_c0,
    float poly_c1,
    int num_splits_override,
    int q_pos_offset,
    int total_q_len
)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 4,
                "inkling2_paged_global_prefill_wmma: q must be 4D CUDA FP16");
    TORCH_CHECK(q.size(3) == HEAD_DIM, "inkling2_paged_global_prefill_wmma: head_dim must be 128");
    TORCH_CHECK(kv_mode >= 0 && kv_mode <= 5, "inkling2_paged_global_prefill_wmma: invalid kv_mode");
    TORCH_CHECK(page_size >= BLOCK_N && (page_size % BLOCK_N) == 0,
                "inkling2_paged_global_prefill_wmma: page_size must be a positive multiple of 64");
    TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() && k_cache.is_contiguous() && v_cache.is_contiguous(),
                "inkling2_paged_global_prefill_wmma: k_cache/v_cache must be contiguous CUDA tensors");
    TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == at::kInt && block_table.is_contiguous(),
                "inkling2_paged_global_prefill_wmma: block_table must be contiguous int32");
    TORCH_CHECK(cache_seqlens.is_cuda() && cache_seqlens.scalar_type() == at::kInt && cache_seqlens.is_contiguous(),
                "inkling2_paged_global_prefill_wmma: cache_seqlens must be contiguous int32");

    const at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();
    const at::Tensor sinks_c = sinks.is_contiguous() ? sinks : sinks.contiguous();
    const bool sinks_fp16 = (sinks_c.scalar_type() == at::kHalf);
    TORCH_CHECK(sinks_fp16 || sinks_c.scalar_type() == at::kFloat,
                "inkling2_paged_global_prefill_wmma: sinks must be FP16 or FP32");

    const int bsz = (int) q_c.size(0);
    const int q_len = (int) q_c.size(1);
    const int n_q_heads = (int) q_c.size(2);
    const int num_pages_per_seq = (int) block_table.size(1);

    int n_kv_heads = 0;
    const half* k_scales_ptr = nullptr;
    const half* v_scales_ptr = nullptr;
    const float* codebook_ptr = nullptr;
    const int32_t* k_qjl_ptr = nullptr;
    const half* k_qjl_scales_ptr = nullptr;

    if (kv_mode == 0)
    {
        TORCH_CHECK(k_cache.scalar_type() == at::kHalf && v_cache.scalar_type() == at::kHalf && k_cache.dim() == 4,
                    "inkling2_paged_global_prefill_wmma: kv_mode=0 requires 4D FP16 k_cache/v_cache");
        n_kv_heads = (int) k_cache.size(2);
    }
    else
    {
        TORCH_CHECK(k_cache.scalar_type() == at::kInt && v_cache.scalar_type() == at::kInt,
                    "inkling2_paged_global_prefill_wmma: quantized kv_mode requires int32 packed caches");
        TORCH_CHECK(k_scales.has_value() && v_scales.has_value(),
                    "inkling2_paged_global_prefill_wmma: quantized kv_mode requires k_scales/v_scales");
        TORCH_CHECK(k_scales->is_contiguous() && v_scales->is_contiguous() &&
                    k_scales->scalar_type() == at::kHalf && v_scales->scalar_type() == at::kHalf,
                    "inkling2_paged_global_prefill_wmma: k_scales/v_scales must be contiguous FP16");
        const int gpt = (int) k_scales->size(2);
        TORCH_CHECK(gpt % (HEAD_DIM / 32) == 0, "inkling2_paged_global_prefill_wmma: invalid scale groups");
        n_kv_heads = gpt / (HEAD_DIM / 32);
        k_scales_ptr = reinterpret_cast<const half*>(k_scales->data_ptr());
        v_scales_ptr = reinterpret_cast<const half*>(v_scales->data_ptr());

        if (kv_mode == 3)
        {
            TORCH_CHECK(codebook.has_value() && codebook->is_contiguous() &&
                        codebook->scalar_type() == at::kFloat && codebook->numel() == 32,
                        "inkling2_paged_global_prefill_wmma: kv_mode=3 requires 32-entry FP32 codebook");
            codebook_ptr = codebook->data_ptr<float>();
        }
        if (kv_mode == 5)
        {
            TORCH_CHECK(k_qjl.has_value() && k_qjl_scales.has_value() &&
                        k_qjl->is_contiguous() && k_qjl_scales->is_contiguous() &&
                        k_qjl->scalar_type() == at::kInt && k_qjl_scales->scalar_type() == at::kHalf,
                        "inkling2_paged_global_prefill_wmma: kv_mode=5 requires contiguous int32 k_qjl and FP16 k_qjl_scales");
            k_qjl_ptr = k_qjl->data_ptr<int32_t>();
            k_qjl_scales_ptr = reinterpret_cast<const half*>(k_qjl_scales->data_ptr());
        }
    }
    TORCH_CHECK(n_q_heads % n_kv_heads == 0,
                "inkling2_paged_global_prefill_wmma: n_q_heads must be divisible by n_kv_heads");

    at::Tensor out = at::empty_like(q_c);
    if (q_len == 0)
        return out;

    const bool fused_rel = !rel_logits.has_value();
    at::Tensor rl_c, rq_c, rp_c;
    const half* rel_logits_ptr = nullptr;
    const half* rel_q_ptr = nullptr;
    const half* rel_proj_t_ptr = nullptr;
    if (fused_rel)
    {
        TORCH_CHECK(rel_q.has_value() && rel_proj_t.has_value(),
                    "inkling2_paged_global_prefill_wmma: provide rel_logits or (rel_q, rel_proj_t)");
        rq_c = rel_q->is_contiguous() ? *rel_q : rel_q->contiguous();
        rp_c = rel_proj_t->is_contiguous() ? *rel_proj_t : rel_proj_t->contiguous();
        TORCH_CHECK(rq_c.scalar_type() == at::kHalf && rp_c.scalar_type() == at::kHalf,
                    "inkling2_paged_global_prefill_wmma: rel_q/rel_proj_t must be FP16");
        TORCH_CHECK(rq_c.size(3) == 16 && rp_c.size(1) == 16 && rp_c.size(0) == rel_extent,
                    "inkling2_paged_global_prefill_wmma: fused_rel requires d_rel=16 and rel_proj_t (rel_extent, 16)");
        rel_q_ptr = reinterpret_cast<const half*>(rq_c.data_ptr());
        rel_proj_t_ptr = reinterpret_cast<const half*>(rp_c.data_ptr());
    }
    else
    {
        rl_c = rel_logits->is_contiguous() ? *rel_logits : rel_logits->contiguous();
        TORCH_CHECK(rl_c.scalar_type() == at::kHalf && rl_c.size(3) == rel_extent,
                    "inkling2_paged_global_prefill_wmma: rel_logits must be FP16 with last dim == rel_extent");
        rel_logits_ptr = reinterpret_cast<const half*>(rl_c.data_ptr());
    }

    const bool sparse_pages = page_indices.has_value();
    at::Tensor pi_c;
    const int32_t* page_indices_ptr = nullptr;
    int max_sel_pages = 0;
    const bool use_gqa3 = ((n_q_heads / n_kv_heads) == 3);
    const int block_m = use_gqa3 ? 64 : 128;

    if (sparse_pages)
    {
        pi_c = page_indices->is_contiguous() ? *page_indices : page_indices->contiguous();
        const int q_blocks = (q_len + block_m - 1) / block_m;
        TORCH_CHECK(pi_c.is_cuda() && pi_c.scalar_type() == at::kInt && pi_c.dim() == 4 &&
                    pi_c.size(0) == bsz && pi_c.size(1) == n_kv_heads && pi_c.size(2) == q_blocks,
                    "inkling2_paged_global_prefill_wmma: page_indices shape must be (B, n_kv_heads, q_blocks, max_sel_pages)");
        max_sel_pages = (int) pi_c.size(3);
        page_indices_ptr = pi_c.data_ptr<int32_t>();
    }

    const int eff_total_q_len = (total_q_len > 0) ? total_q_len : q_len;
    const int max_k_len = sparse_pages ? (max_sel_pages * page_size) : (num_pages_per_seq * page_size);
    const int num_splits = (num_splits_override > 0)
        ? num_splits_override
        : choose_global_prefill_splits(bsz, q_len, n_q_heads, n_kv_heads, max_k_len, block_m, use_gqa3, q_c.device().index());
    const bool split_kv = (num_splits > 1);

    const at::cuda::OptionalCUDAGuard device_guard(q_c.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    at::Tensor partial_o, partial_ml;
    float* partial_o_ptr = nullptr;
    float* partial_ml_ptr = nullptr;
    const int64_t total_rows = (int64_t) bsz * q_len * n_q_heads;
    if (split_kv)
    {
        auto f32_opts = q_c.options().dtype(at::kFloat);
        partial_o = at::empty({total_rows, (int64_t) num_splits, (int64_t) HEAD_DIM}, f32_opts);
        partial_ml = at::empty({total_rows, (int64_t) num_splits, (int64_t) 2}, f32_opts);
        partial_o_ptr = partial_o.data_ptr<float>();
        partial_ml_ptr = partial_ml.data_ptr<float>();
    }

    #define DISPATCH_MODE(GQA, MODE) \
        dispatch_paged_global_flags<GQA, MODE>( \
            fused_rel, split_kv, sparse_pages, \
            q_c, k_cache, v_cache, k_scales_ptr, v_scales_ptr, codebook_ptr, \
            k_qjl_ptr, k_qjl_scales_ptr, block_table, cache_seqlens, page_indices_ptr, \
            rel_logits_ptr, rel_q_ptr, rel_proj_t_ptr, sinks_c.data_ptr(), sinks_fp16, \
            out, partial_o_ptr, partial_ml_ptr, bsz, q_len, eff_total_q_len, q_pos_offset, \
            kv_append_len, num_pages_per_seq, max_sel_pages, num_splits, \
            n_q_heads, n_kv_heads, page_size, scale, rel_extent, poly_c0, poly_c1, stream)

    if (use_gqa3)
    {
        switch (kv_mode)
        {
            case 0: DISPATCH_MODE(3, 0); break;
            case 1: DISPATCH_MODE(3, 1); break;
            case 2: DISPATCH_MODE(3, 2); break;
            case 3: DISPATCH_MODE(3, 3); break;
            case 4: DISPATCH_MODE(3, 4); break;
            case 5: DISPATCH_MODE(3, 5); break;
        }
    }
    else
    {
        switch (kv_mode)
        {
            case 0: DISPATCH_MODE(1, 0); break;
            case 1: DISPATCH_MODE(1, 1); break;
            case 2: DISPATCH_MODE(1, 2); break;
            case 3: DISPATCH_MODE(1, 3); break;
            case 4: DISPATCH_MODE(1, 4); break;
            case 5: DISPATCH_MODE(1, 5); break;
        }
    }
    #undef DISPATCH_MODE

    if (split_kv)
    {
        const dim3 comb_grid((unsigned int) ((total_rows + 3) / 4));
        if (kv_mode >= 1)
        {
            hipLaunchKernelGGL(
                (inkling2_attn_split_combine_kernel<true>),
                comb_grid, dim3(128), 0, stream,
                partial_o_ptr, partial_ml_ptr, sinks_c.data_ptr(), sinks_fp16,
                reinterpret_cast<half*>(out.data_ptr()),
                total_rows, num_splits
            );
        }
        else
        {
            hipLaunchKernelGGL(
                (inkling2_attn_split_combine_kernel<false>),
                comb_grid, dim3(128), 0, stream,
                partial_o_ptr, partial_ml_ptr, sinks_c.data_ptr(), sinks_fp16,
                reinterpret_cast<half*>(out.data_ptr()),
                total_rows, num_splits
            );
        }
    }

    cuda_check(cudaPeekAtLastError());
    return out;
}

void inkling2_update_page_k_summary(
    const at::Tensor& k_new,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& k_min_i8,
    at::Tensor& k_max_i8,
    at::Tensor& k_sum_scale,
    int page_size
)
{
    TORCH_CHECK(k_new.is_cuda() && k_new.scalar_type() == at::kHalf && k_new.dim() == 4,
                "inkling2_update_page_k_summary: k_new must be 4D CUDA FP16");
    TORCH_CHECK(k_new.size(3) == HEAD_DIM, "inkling2_update_page_k_summary: head_dim must be 128");
    const int bsz = (int) k_new.size(0);
    const int kv_len = (int) k_new.size(1);
    const int n_kv_heads = (int) k_new.size(2);
    if (kv_len <= 0)
        return;

    const at::Tensor k_c = k_new.is_contiguous() ? k_new : k_new.contiguous();
    TORCH_CHECK(block_table.is_contiguous() && block_table.scalar_type() == at::kInt,
                "inkling2_update_page_k_summary: block_table must be contiguous int32");
    TORCH_CHECK(cache_seqlens.is_contiguous() && cache_seqlens.scalar_type() == at::kInt,
                "inkling2_update_page_k_summary: cache_seqlens must be contiguous int32");
    TORCH_CHECK(k_min_i8.is_contiguous() && k_min_i8.scalar_type() == at::kChar &&
                k_max_i8.is_contiguous() && k_max_i8.scalar_type() == at::kChar &&
                k_sum_scale.is_contiguous() && k_sum_scale.scalar_type() == at::kHalf,
                "inkling2_update_page_k_summary: invalid summary buffer dtypes/contiguity");

    const int num_pages_per_seq = (int) block_table.size(1);
    const int max_touched = (kv_len + page_size - 1) / page_size + 1;

    const at::cuda::OptionalCUDAGuard device_guard(k_c.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    hipLaunchKernelGGL(
        inkling2_update_page_k_summary_kernel,
        dim3(max_touched, bsz * n_kv_heads), dim3(128), 0, stream,
        reinterpret_cast<const half*>(k_c.data_ptr()),
        block_table.data_ptr<int32_t>(),
        cache_seqlens.data_ptr<int32_t>(),
        k_min_i8.data_ptr<int8_t>(),
        k_max_i8.data_ptr<int8_t>(),
        reinterpret_cast<half*>(k_sum_scale.data_ptr()),
        kv_len,
        n_kv_heads,
        num_pages_per_seq,
        page_size
    );
    cuda_check(cudaPeekAtLastError());
}

at::Tensor inkling2_select_sparse_pages(
    const at::Tensor& q,
    const at::Tensor& k_min_i8,
    const at::Tensor& k_max_i8,
    const at::Tensor& k_sum_scale,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    int kv_append_len,
    int page_size,
    int block_m,
    int sink_pages,
    int recent_pages,
    int topk_pages
)
{
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 4,
                "inkling2_select_sparse_pages: q must be 4D CUDA FP16");
    TORCH_CHECK(q.size(3) == HEAD_DIM, "inkling2_select_sparse_pages: head_dim must be 128");
    const at::Tensor q_c = q.is_contiguous() ? q : q.contiguous();

    const int bsz = (int) q_c.size(0);
    const int q_len = (int) q_c.size(1);
    const int n_q_heads = (int) q_c.size(2);
    const int n_kv_heads = (int) k_min_i8.size(1);
    const int num_pages_per_seq = (int) block_table.size(1);
    TORCH_CHECK(n_q_heads % n_kv_heads == 0 && (n_q_heads / n_kv_heads) <= SPARSE_MAX_GQA,
                "inkling2_select_sparse_pages: unsupported GQA group size");
    TORCH_CHECK(block_m > 0 && sink_pages >= 0 && recent_pages >= 0 && topk_pages >= 0,
                "inkling2_select_sparse_pages: invalid block_m/sink/recent/topk");

    const int q_blocks = (q_len + block_m - 1) / block_m;
    const int max_sel = sink_pages + recent_pages + topk_pages;
    at::Tensor page_indices = at::empty(
        {(int64_t) bsz, (int64_t) n_kv_heads, (int64_t) q_blocks, (int64_t) max_sel},
        q_c.options().dtype(at::kInt)
    );
    if (q_len == 0 || max_sel == 0)
        return page_indices;

    const at::cuda::OptionalCUDAGuard device_guard(q_c.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    hipLaunchKernelGGL(
        inkling2_select_sparse_pages_kernel,
        dim3(q_blocks, bsz * n_kv_heads), dim3(256), 0, stream,
        reinterpret_cast<const half*>(q_c.data_ptr()),
        k_min_i8.data_ptr<int8_t>(),
        k_max_i8.data_ptr<int8_t>(),
        reinterpret_cast<const half*>(k_sum_scale.data_ptr()),
        block_table.data_ptr<int32_t>(),
        cache_seqlens.data_ptr<int32_t>(),
        page_indices.data_ptr<int32_t>(),
        q_len,
        kv_append_len,
        n_q_heads,
        n_kv_heads,
        num_pages_per_seq,
        page_size,
        block_m,
        sink_pages,
        recent_pages,
        topk_pages
    );

    cuda_check(cudaPeekAtLastError());
    return page_indices;
}
