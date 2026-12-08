#pragma once
//
// Native RDNA3 ROCm/HIP Turbo4 KV cache quantize/dequantize kernels and
// device-inline packed page dequant helpers (wave32, 0 LDS, 0 cooperative launches).
//
// Format specification ("turbo4" / "turbo4_qjl", inspired by TurboQuant arXiv:2504.19874):
//   - Group size: 32 along token_dim = num_kv_heads * head_dim (head_dim % 32 == 0).
//   - Orthogonal rotation: normalized Sylvester Walsh-Hadamard H32 (1 / sqrt(32)),
//     identical to ExLlamaV3 q4 / aster5 (zero rotation matrix storage, exact inner-product
//     invariance <H32 q, H32 k> == <q, k>).
//   - Codebook: 16-entry symmetric Absmax-32 Lloyd-Max Gaussian centroids in [-1, 1],
//     refined with 1-step least-squares scale per group (4.5 bpe incl. FP16 scale).
//   - Packed page tensors (PAGE_SIZE = 256, G = token_dim / 32):
//       qk, qv : [num_pages, 256, G * 4] int32 (uint32 bits).
//                Per group g, words w = 0..3 hold values j = 8*w .. 8*w+7 as 4-bit nibbles:
//                nibble (j % 8) lives at bits [(j % 8) * 4 .. (j % 8) * 4 + 3].
//       sk, sv : [num_pages, 256, G]     float16 (one FP16 scale per 32-element group).
//   - Optional 1-bit QJL residual on Keys ("turbo4_qjl", 5.25 bpe avg K+V):
//       kq     : [num_pages, 256, G]     int32 (uint32 bits).
//                Bit j (0..31) is 1 iff H32-domain residual r[j] = y[j] - c[q[j]] * sk >= 0.
//       kr     : [num_pages, 256, G]     float16 (L1 residual scale mean(|r|) per group).
//       Values stay pure 4-bit turbo4 (no v_qjl tensors).
//
// Device-inline helpers below (under #if defined(__HIPCC__)) allow native HIP WMMA
// attention kernels (e.g. rocm/inkling2_attn_wmma.hip) to consume turbo4 and turbo4_qjl
// pages directly in registers/LDS without FP16 staging or extra Hadamard transforms.
//

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cstdint>

namespace exl3_turbo4 {

static constexpr int PAGE_SIZE = 256;
static constexpr int GROUP_SIZE = 32;
static constexpr int WORDS_PER_GROUP = 4;
static constexpr float INV_SQRT32 = 0.17677669529663688110f;

// Exact symmetric 16-entry Absmax-32 Lloyd-Max Gaussian centroids for y_i / max_j |y_j|,
// y ~ N(0, I_32). Positive half (q = 8..15); negative half is mirrored (q = 0..7).
static constexpr float POS_CENTROIDS[8] = {
    0.05011724f, 0.15135414f, 0.25571429f, 0.36585817f,
    0.48523481f, 0.61882360f, 0.77482690f, 0.96893118f
};

static constexpr float CENTROIDS[16] = {
    -0.96893118f, -0.77482690f, -0.61882360f, -0.48523481f,
    -0.36585817f, -0.25571429f, -0.15135414f, -0.05011724f,
     0.05011724f,  0.15135414f,  0.25571429f,  0.36585817f,
     0.48523481f,  0.61882360f,  0.77482690f,  0.96893118f
};

// Exact midpoint thresholds between adjacent positive centroids (for symmetric binary search).
static constexpr float POS_THRESHOLDS[7] = {
    0.5f * (POS_CENTROIDS[0] + POS_CENTROIDS[1]),
    0.5f * (POS_CENTROIDS[1] + POS_CENTROIDS[2]),
    0.5f * (POS_CENTROIDS[2] + POS_CENTROIDS[3]),
    0.5f * (POS_CENTROIDS[3] + POS_CENTROIDS[4]),
    0.5f * (POS_CENTROIDS[4] + POS_CENTROIDS[5]),
    0.5f * (POS_CENTROIDS[5] + POS_CENTROIDS[6]),
    0.5f * (POS_CENTROIDS[6] + POS_CENTROIDS[7])
};

#if defined(__HIPCC__)

// Register-resident branchless 4-bit centroid decode (zero LDS / constant-cache loads).
// Maps q in [0..15] -> CENTROIDS[q] using pure VALU selects + sign XOR.
__device__ __forceinline__ float decode_centroid(uint32_t q)
{
    const uint32_t is_pos = (q >> 3) & 1u;
    const uint32_t mag = is_pos ? (q & 7u) : (7u - (q & 7u));
    const float c01 = (mag & 1u) ? POS_CENTROIDS[1] : POS_CENTROIDS[0];
    const float c23 = (mag & 1u) ? POS_CENTROIDS[3] : POS_CENTROIDS[2];
    const float c45 = (mag & 1u) ? POS_CENTROIDS[5] : POS_CENTROIDS[4];
    const float c67 = (mag & 1u) ? POS_CENTROIDS[7] : POS_CENTROIDS[6];
    const float c03 = (mag & 2u) ? c23 : c01;
    const float c47 = (mag & 2u) ? c67 : c45;
    const float val = (mag & 4u) ? c47 : c03;
    return is_pos ? val : -val;
}

// Register-resident branchless 4-bit midpoint encoder (ties fall to lower index,
// bit-identical to np.searchsorted(midpoints, xn, side="left")).
__device__ __forceinline__ uint32_t encode_scalar(float xn)
{
    if (xn > 0.0f)
    {
        int b = (xn > POS_THRESHOLDS[3]) ? 4 : 0;
        const float t2 = (b == 4) ? POS_THRESHOLDS[5] : POS_THRESHOLDS[1];
        b += (xn > t2) ? 2 : 0;
        const float t1 =
            (b == 0) ? POS_THRESHOLDS[0] :
            (b == 2) ? POS_THRESHOLDS[2] :
            (b == 4) ? POS_THRESHOLDS[4] : POS_THRESHOLDS[6];
        b += (xn > t1) ? 1 : 0;
        return (uint32_t) (8 + b);
    }
    else
    {
        const float ax = -xn;
        int b = (ax >= POS_THRESHOLDS[3]) ? 4 : 0;
        const float t2 = (b == 4) ? POS_THRESHOLDS[5] : POS_THRESHOLDS[1];
        b += (ax >= t2) ? 2 : 0;
        const float t1 =
            (b == 0) ? POS_THRESHOLDS[0] :
            (b == 2) ? POS_THRESHOLDS[2] :
            (b == 4) ? POS_THRESHOLDS[4] : POS_THRESHOLDS[6];
        b += (ax >= t1) ? 1 : 0;
        return (uint32_t) (7 - b);
    }
}

// Extract 4-bit nibble nib_idx (0..7) from one packed uint32 word.
__device__ __forceinline__ uint32_t unpack_nibble(uint32_t word, int nib_idx)
{
    return (word >> (nib_idx << 2)) & 0xFu;
}

// Dequantize one H32-rotated Turbo4 value (Keys or Values).
__device__ __forceinline__ float dequant_val_rot(uint32_t q_nib, float scale)
{
    return decode_centroid(q_nib) * scale;
}

// Dequantize one H32-rotated Turbo4+QJL Key value (elem_in_grp in 0..31).
__device__ __forceinline__ float qjl_dequant_k_val_rot(
    uint32_t q_nib,
    float scale,
    uint32_t kq_word,
    int elem_in_grp,
    float res_scale
)
{
    const float base = decode_centroid(q_nib) * scale;
    const float corr = ((kq_word >> elem_in_grp) & 1u) ? res_scale : -res_scale;
    return base + corr;
}

// Unpack one packed uint32 word (8 consecutive H32-rotated values) -> 4x half2 (for WMMA tiles).
__device__ __forceinline__ void dequant_word8_h2_rot(
    uint32_t word,
    float scale,
    __half2& o0,
    __half2& o1,
    __half2& o2,
    __half2& o3
)
{
    o0 = __floats2half2_rn(
        decode_centroid(word & 0xFu) * scale,
        decode_centroid((word >> 4) & 0xFu) * scale
    );
    o1 = __floats2half2_rn(
        decode_centroid((word >> 8) & 0xFu) * scale,
        decode_centroid((word >> 12) & 0xFu) * scale
    );
    o2 = __floats2half2_rn(
        decode_centroid((word >> 16) & 0xFu) * scale,
        decode_centroid((word >> 20) & 0xFu) * scale
    );
    o3 = __floats2half2_rn(
        decode_centroid((word >> 24) & 0xFu) * scale,
        decode_centroid((word >> 28) & 0xFu) * scale
    );
}

// Unpack one packed uint32 Key word + its 8 QJL sign bits (kq_byte8 = (kq_word >> (w*8)) & 0xFFu)
// -> 4x half2 in the H32-rotated domain (zero extra WHT needed in rotated-Q WMMA attention).
__device__ __forceinline__ void qjl_dequant_k_word8_h2_rot(
    uint32_t word,
    float scale,
    uint32_t kq_byte8,
    float res_scale,
    __half2& o0,
    __half2& o1,
    __half2& o2,
    __half2& o3
)
{
    o0 = __floats2half2_rn(
        decode_centroid(word & 0xFu) * scale + ((kq_byte8 & 0x01u) ? res_scale : -res_scale),
        decode_centroid((word >> 4) & 0xFu) * scale + ((kq_byte8 & 0x02u) ? res_scale : -res_scale)
    );
    o1 = __floats2half2_rn(
        decode_centroid((word >> 8) & 0xFu) * scale + ((kq_byte8 & 0x04u) ? res_scale : -res_scale),
        decode_centroid((word >> 12) & 0xFu) * scale + ((kq_byte8 & 0x08u) ? res_scale : -res_scale)
    );
    o2 = __floats2half2_rn(
        decode_centroid((word >> 16) & 0xFu) * scale + ((kq_byte8 & 0x10u) ? res_scale : -res_scale),
        decode_centroid((word >> 20) & 0xFu) * scale + ((kq_byte8 & 0x20u) ? res_scale : -res_scale)
    );
    o3 = __floats2half2_rn(
        decode_centroid((word >> 24) & 0xFu) * scale + ((kq_byte8 & 0x40u) ? res_scale : -res_scale),
        decode_centroid((word >> 28) & 0xFu) * scale + ((kq_byte8 & 0x80u) ? res_scale : -res_scale)
    );
}

// Unpack one packed uint32 word -> 8 FP32 H32-rotated values.
__device__ __forceinline__ void dequant_word8_f32_rot(
    uint32_t word,
    float scale,
    float dst[8]
)
{
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        dst[i] = decode_centroid((word >> (i << 2)) & 0xFu) * scale;
}

// Unpack one packed uint32 Key word + 8 QJL sign bits -> 8 FP32 H32-rotated values.
__device__ __forceinline__ void qjl_dequant_k_word8_f32_rot(
    uint32_t word,
    float scale,
    uint32_t kq_byte8,
    float res_scale,
    float dst[8]
)
{
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const float base = decode_centroid((word >> (i << 2)) & 0xFu) * scale;
        dst[i] = base + (((kq_byte8 >> i) & 1u) ? res_scale : -res_scale);
    }
}

// In-register 4-point Sylvester Walsh-Hadamard transform (unnormalized).
__device__ __forceinline__ void had4_inreg(float& v0, float& v1, float& v2, float& v3)
{
    const float s0 = v0 + v1;
    const float d0 = v0 - v1;
    const float s1 = v2 + v3;
    const float d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
}

// 8-lane subgroup H8 butterfly (4 consecutive values per lane -> 32 values per subgroup).
// All 32 lanes of the wave32 wavefront must be converged.
__device__ __forceinline__ void had8_subgroup(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    int lane
)
{
    #pragma unroll
    for (int i = 1; i < 8; i <<= 1)
    {
        uint64_t p01 = ((uint64_t) __float_as_uint(v0)) | (((uint64_t) __float_as_uint(v1)) << 32);
        uint64_t p23 = ((uint64_t) __float_as_uint(v2)) | (((uint64_t) __float_as_uint(v3)) << 32);
        p01 = __shfl_xor_sync(0xffffffff, p01, i);
        p23 = __shfl_xor_sync(0xffffffff, p23, i);
        const uint32_t sfm = (uint32_t) (-(int32_t) (lane & i) >> 31) & 0x80000000u;
        v0 = __uint_as_float(__float_as_uint(v0) ^ sfm) + __uint_as_float((uint32_t) p01);
        v1 = __uint_as_float(__float_as_uint(v1) ^ sfm) + __uint_as_float((uint32_t) (p01 >> 32));
        v2 = __uint_as_float(__float_as_uint(v2) ^ sfm) + __uint_as_float((uint32_t) p23);
        v3 = __uint_as_float(__float_as_uint(v3) ^ sfm) + __uint_as_float((uint32_t) (p23 >> 32));
    }
}

// Orthogonal self-inverse normalized H32 over an 8-lane subgroup (4 consecutive values/lane).
__device__ __forceinline__ void had32_subgroup_norm(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    int lane
)
{
    had4_inreg(v0, v1, v2, v3);
    had8_subgroup(v0, v1, v2, v3, lane);
    v0 *= INV_SQRT32;
    v1 *= INV_SQRT32;
    v2 *= INV_SQRT32;
    v3 *= INV_SQRT32;
}

// Orthogonal self-inverse normalized H32 over 1 full wave32 warp (1 element per lane).
// Useful for rotating Q rows before dot-product and inverse-rotating O rows after P @ V_rot.
__device__ __forceinline__ float had32_warp32_norm(float v, int lane)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float peer = __shfl_xor_sync(0xffffffff, v, i);
        const uint32_t sfm = (uint32_t) (-(int32_t) (lane & i) >> 31) & 0x80000000u;
        v = __uint_as_float(__float_as_uint(v) ^ sfm) + peer;
    }
    return v * INV_SQRT32;
}

#endif  // defined(__HIPCC__)

}  // namespace exl3_turbo4

// Host entry points (bound in bindings.cpp under USE_ROCM / __HIP_PLATFORM_AMD__).

void turbo4_quant_cont(
    const at::Tensor& in,
    const at::Tensor& out,
    const at::Tensor& out_scales,
    const c10::optional<at::Tensor>& qjl_out = c10::nullopt,
    const c10::optional<at::Tensor>& qjl_scales = c10::nullopt,
    int ls_steps = 1
);

void turbo4_dequant_cont(
    const at::Tensor& in,
    const at::Tensor& in_scales,
    const at::Tensor& out,
    const c10::optional<at::Tensor>& qjl_in = c10::nullopt,
    const c10::optional<at::Tensor>& qjl_scales = c10::nullopt
);

void turbo4_quant_paged(
    const at::Tensor& k_in,
    const at::Tensor& k_out,
    const at::Tensor& k_out_scales,
    const at::Tensor& v_in,
    const at::Tensor& v_out,
    const at::Tensor& v_out_scales,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int seq_len,
    bool in_contiguous,
    const c10::optional<at::Tensor>& k_qjl_out = c10::nullopt,
    const c10::optional<at::Tensor>& k_qjl_scales = c10::nullopt,
    int ls_steps = 1
);

void turbo4_dequant_paged(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int sliding_window = -1,
    const c10::optional<at::Tensor>& k_qjl_in = c10::nullopt,
    const c10::optional<at::Tensor>& k_qjl_scales = c10::nullopt
);

void turbo4_dequant_paged_window(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int bonus_len = 0,
    const c10::optional<at::Tensor>& k_qjl_in = c10::nullopt,
    const c10::optional<at::Tensor>& k_qjl_scales = c10::nullopt
);
