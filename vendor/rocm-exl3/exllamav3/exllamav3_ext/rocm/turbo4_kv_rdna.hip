// Native RDNA3 ROCm/HIP kernels for Turbo4 / Turbo4-QJL KV cache quantization
// and dequantization (gfx1101, wave32, 0 bytes LDS, 0 cooperative launches).
//
// See rocm/turbo4_kv_rdna.hip.h for the exact packed page tensor layout and
// device-inline dequant helpers consumed by native HIP WMMA attention.

#include "turbo4_kv_rdna.hip.h"

#include <ATen/ATen.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "util.h"
#include "util.cuh"

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_turbo4_kv_abi() { return 1; }

namespace {

static constexpr int TURBO4_MAX_WARPS = 8;

template <bool WITH_QJL>
__device__ __forceinline__ void turbo4_quant_block_x4(
    const half* __restrict__ in,
    uint32_t* __restrict__ out,
    half* __restrict__ out_scales,
    uint32_t* __restrict__ qjl_out,
    half* __restrict__ qjl_scales,
    int active_groups,
    int ls_steps
)
{
    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const bool active = sg < active_groups;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active)
    {
        const half2 x01 = reinterpret_cast<const half2*>(in)[lane * 2];
        const half2 x23 = reinterpret_cast<const half2*>(in)[lane * 2 + 1];
        v0 = __half2float(__low2half(x01));
        v1 = __half2float(__high2half(x01));
        v2 = __half2float(__low2half(x23));
        v3 = __half2float(__high2half(x23));
    }

    // Orthogonal normalized H32 rotation across the 8-lane subgroup (32 elements).
    exl3_turbo4::had32_subgroup_norm(v0, v1, v2, v3, lane);

    // Initial absmax scale across the 8-lane subgroup.
    float s0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))) + 1e-10f;
    #pragma unroll
    for (int i = 1; i < 8; i <<= 1)
        s0 = fmaxf(s0, __shfl_xor_sync(0xffffffff, s0, i));

    const float inv_s0 = 1.0f / s0;
    uint32_t q0 = exl3_turbo4::encode_scalar(v0 * inv_s0);
    uint32_t q1 = exl3_turbo4::encode_scalar(v1 * inv_s0);
    uint32_t q2 = exl3_turbo4::encode_scalar(v2 * inv_s0);
    uint32_t q3 = exl3_turbo4::encode_scalar(v3 * inv_s0);

    // Optional least-squares scale refinement (default ls_steps == 1).
    float s_cur = s0;
    for (int step = 0; step < ls_steps; ++step)
    {
        const float c0 = exl3_turbo4::decode_centroid(q0);
        const float c1 = exl3_turbo4::decode_centroid(q1);
        const float c2 = exl3_turbo4::decode_centroid(q2);
        const float c3 = exl3_turbo4::decode_centroid(q3);
        float num = v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3;
        float den = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
        #pragma unroll
        for (int i = 1; i < 8; i <<= 1)
        {
            num += __shfl_xor_sync(0xffffffff, num, i);
            den += __shfl_xor_sync(0xffffffff, den, i);
        }
        s_cur = (den > 1e-20f) ? fmaxf(num / den, 1e-10f) : s0;
        s_cur = fminf(s_cur, 65504.0f);
        if (step + 1 < ls_steps)
        {
            const float inv_s = 1.0f / s_cur;
            q0 = exl3_turbo4::encode_scalar(v0 * inv_s);
            q1 = exl3_turbo4::encode_scalar(v1 * inv_s);
            q2 = exl3_turbo4::encode_scalar(v2 * inv_s);
            q3 = exl3_turbo4::encode_scalar(v3 * inv_s);
        }
    }

    // Round scale to FP16 first, then re-quantize against the exact stored scale.
    const half s_h = __float2half_rn(fminf(s_cur, 65504.0f));
    const float s_eff = __half2float(s_h);
    if (ls_steps > 0)
    {
        const float inv_eff = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
        q0 = exl3_turbo4::encode_scalar(v0 * inv_eff);
        q1 = exl3_turbo4::encode_scalar(v1 * inv_eff);
        q2 = exl3_turbo4::encode_scalar(v2 * inv_eff);
        q3 = exl3_turbo4::encode_scalar(v3 * inv_eff);
    }

    // Pack 4-bit nibbles into 4 uint32 words per group via 1 warp shuffle (0 LDS, 0 atomics).
    const uint32_t nib4 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t peer_nib4 = __shfl_xor_sync(0xffffffff, nib4, 1);
    if (active && ((sl & 1) == 0))
    {
        out[sg * 4 + (sl >> 1)] = nib4 | (peer_nib4 << 16);
    }
    if (active && (sl == 0))
    {
        out_scales[sg] = s_h;
    }

    if constexpr (WITH_QJL)
    {
        // H32-domain 1-bit sign residual + L1 residual scale mean(|r|).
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
            kq_word |= __shfl_xor_sync(0xffffffff, kq_word, i);
            l1 += __shfl_xor_sync(0xffffffff, l1, i);
        }
        if (active && (sl == 0))
        {
            qjl_out[sg] = kq_word;
            qjl_scales[sg] = __float2half_rn(fminf(l1 * (1.0f / 32.0f), 65504.0f));
        }
    }
}

template <bool WITH_QJL>
__device__ __forceinline__ void turbo4_dequant_block_x4(
    const uint32_t* __restrict__ in,
    const half* __restrict__ in_scales,
    half* __restrict__ out,
    const uint32_t* __restrict__ qjl_in,
    const half* __restrict__ qjl_scales,
    int active_groups
)
{
    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const bool active = sg < active_groups;

    const uint32_t word = active ? in[sg * 4 + (sl >> 1)] : 0u;
    const uint32_t nib4 = word >> ((sl & 1) << 4);
    const uint32_t q0 = nib4 & 0xFu;
    const uint32_t q1 = (nib4 >> 4) & 0xFu;
    const uint32_t q2 = (nib4 >> 8) & 0xFu;
    const uint32_t q3 = (nib4 >> 12) & 0xFu;

    const float s = active ? __half2float(in_scales[sg]) : 0.0f;
    float v0 = exl3_turbo4::decode_centroid(q0) * s;
    float v1 = exl3_turbo4::decode_centroid(q1) * s;
    float v2 = exl3_turbo4::decode_centroid(q2) * s;
    float v3 = exl3_turbo4::decode_centroid(q3) * s;

    if constexpr (WITH_QJL)
    {
        const uint32_t kq = active ? qjl_in[sg] : 0u;
        const float kr = active ? __half2float(qjl_scales[sg]) : 0.0f;
        const uint32_t b4 = kq >> (sl * 4);
        v0 += (b4 & 1u) ? kr : -kr;
        v1 += (b4 & 2u) ? kr : -kr;
        v2 += (b4 & 4u) ? kr : -kr;
        v3 += (b4 & 8u) ? kr : -kr;
    }

    exl3_turbo4::had32_subgroup_norm(v0, v1, v2, v3, lane);

    if (active)
    {
        reinterpret_cast<half2*>(out)[lane * 2]     = __floats2half2_rn(v0, v1);
        reinterpret_cast<half2*>(out)[lane * 2 + 1] = __floats2half2_rn(v2, v3);
    }
}

template <bool WITH_QJL>
__global__ __launch_bounds__(TURBO4_MAX_WARPS * 32)
void turbo4_quant_cont_kernel(
    const half* __restrict__ in,
    uint32_t* __restrict__ out,
    half* __restrict__ out_scales,
    uint32_t* __restrict__ qjl_out,
    half* __restrict__ qjl_scales,
    int64_t num_groups,
    int ls_steps
)
{
    const int64_t warp_idx = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t g0 = warp_idx * 4;
    if (g0 >= num_groups)
        return;
    const int active = (int) min((int64_t) 4, num_groups - g0);
    turbo4_quant_block_x4<WITH_QJL>(
        in + g0 * 32,
        out + g0 * 4,
        out_scales + g0,
        WITH_QJL ? (qjl_out + g0) : nullptr,
        WITH_QJL ? (qjl_scales + g0) : nullptr,
        active,
        ls_steps
    );
}

template <bool WITH_QJL>
__global__ __launch_bounds__(TURBO4_MAX_WARPS * 32)
void turbo4_dequant_cont_kernel(
    const uint32_t* __restrict__ in,
    const half* __restrict__ in_scales,
    half* __restrict__ out,
    const uint32_t* __restrict__ qjl_in,
    const half* __restrict__ qjl_scales,
    int64_t num_groups
)
{
    const int64_t warp_idx = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    const int64_t g0 = warp_idx * 4;
    if (g0 >= num_groups)
        return;
    const int active = (int) min((int64_t) 4, num_groups - g0);
    turbo4_dequant_block_x4<WITH_QJL>(
        in + g0 * 4,
        in_scales + g0,
        out + g0 * 32,
        WITH_QJL ? (qjl_in + g0) : nullptr,
        WITH_QJL ? (qjl_scales + g0) : nullptr,
        active
    );
}

template <bool K_WITH_QJL>
__global__ __launch_bounds__(TURBO4_MAX_WARPS * 32)
void turbo4_quant_paged_kernel(
    const half* __restrict__ k_in,
    uint32_t* __restrict__ k_out,
    half* __restrict__ k_out_scales,
    const half* __restrict__ v_in,
    uint32_t* __restrict__ v_out,
    half* __restrict__ v_out_scales,
    uint32_t* __restrict__ k_qjl_out,
    half* __restrict__ k_qjl_scales,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ block_table,
    int blocks_per_seq,
    int groups_per_token,
    int tb_per_token,
    int seq_len,
    int64_t in_seq_stride,
    int in_contiguous,
    int ls_steps
)
{
    const int64_t lin_block = (int64_t) blockIdx.x;
    const int tb_idx = (int) (lin_block % tb_per_token);
    const int64_t tok_lin = lin_block / tb_per_token;
    const int b = (int) (tok_lin / seq_len);
    const int t = (int) (tok_lin % seq_len);
    const bool is_k = (blockIdx.y == 0);

    const int warp_in_tb = threadIdx.x >> 5;
    const int warps_per_tb = blockDim.x >> 5;
    const int g0 = (tb_idx * warps_per_tb + warp_in_tb) * 4;
    if (g0 >= groups_per_token)
        return;
    const int active = min(4, groups_per_token - g0);

    const int64_t logic = (int64_t) cache_seqlens[b] + (int64_t) t;
    const int64_t page_idx = logic >> 8;  // PAGE_SIZE == 256
    if (page_idx < 0 || page_idx >= blocks_per_seq)
        return;
    const int64_t slot = logic & 255;
    const int64_t phys_page = (int64_t) block_table[(int64_t) b * blocks_per_seq + page_idx];
    const int64_t phys_tok = phys_page * 256 + slot;
    const int64_t in_tok = in_contiguous ? ((int64_t) b * in_seq_stride + (int64_t) t) : phys_tok;

    const int64_t in_off = in_tok * ((int64_t) groups_per_token * 32) + (int64_t) g0 * 32;
    const int64_t q_off  = phys_tok * ((int64_t) groups_per_token * 4) + (int64_t) g0 * 4;
    const int64_t sc_off = phys_tok * (int64_t) groups_per_token + (int64_t) g0;

    if (is_k)
    {
        turbo4_quant_block_x4<K_WITH_QJL>(
            k_in + in_off,
            k_out + q_off,
            k_out_scales + sc_off,
            K_WITH_QJL ? (k_qjl_out + sc_off) : nullptr,
            K_WITH_QJL ? (k_qjl_scales + sc_off) : nullptr,
            active,
            ls_steps
        );
    }
    else
    {
        turbo4_quant_block_x4<false>(
            v_in + in_off,
            v_out + q_off,
            v_out_scales + sc_off,
            nullptr,
            nullptr,
            active,
            ls_steps
        );
    }
}

template <bool K_WITH_QJL, bool COMPACT_OUT>
__global__ __launch_bounds__(TURBO4_MAX_WARPS * 32)
void turbo4_dequant_paged_kernel(
    const uint32_t* __restrict__ k_in,
    const half* __restrict__ k_in_scales,
    half* __restrict__ k_out,
    const uint32_t* __restrict__ v_in,
    const half* __restrict__ v_in_scales,
    half* __restrict__ v_out,
    const uint32_t* __restrict__ k_qjl_in,
    const half* __restrict__ k_qjl_scales,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ block_table,
    int pages_per_seq,
    int groups_per_token,
    int tb_per_token,
    int toks_per_seq,
    int sliding_window,
    int bonus_len
)
{
    const int64_t lin_block = (int64_t) blockIdx.x;
    const int tb_idx = (int) (lin_block % tb_per_token);
    const int64_t tok_lin = lin_block / tb_per_token;
    const int b = (int) (tok_lin / toks_per_seq);
    const int t = (int) (tok_lin % toks_per_seq);
    const bool is_k = (blockIdx.y == 0);

    const int seq = cache_seqlens[b] + bonus_len;
    if (t >= seq)
        return;
    if (sliding_window > 0 && t < seq - sliding_window)
        return;

    const int warp_in_tb = threadIdx.x >> 5;
    const int warps_per_tb = blockDim.x >> 5;
    const int g0 = (tb_idx * warps_per_tb + warp_in_tb) * 4;
    if (g0 >= groups_per_token)
        return;
    const int active = min(4, groups_per_token - g0);

    const int64_t page_idx = (int64_t) t >> 8;
    const int64_t slot = (int64_t) t & 255;
    const int64_t phys_page = (int64_t) block_table[(int64_t) b * pages_per_seq + page_idx];
    const int64_t src_tok = phys_page * 256 + slot;
    const int64_t dst_tok = COMPACT_OUT
        ? (((int64_t) b * pages_per_seq + page_idx) * 256 + slot)
        : src_tok;

    const int64_t q_off   = src_tok * ((int64_t) groups_per_token * 4) + (int64_t) g0 * 4;
    const int64_t sc_off  = src_tok * (int64_t) groups_per_token + (int64_t) g0;
    const int64_t out_off = dst_tok * ((int64_t) groups_per_token * 32) + (int64_t) g0 * 32;

    if (is_k)
    {
        turbo4_dequant_block_x4<K_WITH_QJL>(
            k_in + q_off,
            k_in_scales + sc_off,
            k_out + out_off,
            K_WITH_QJL ? (k_qjl_in + sc_off) : nullptr,
            K_WITH_QJL ? (k_qjl_scales + sc_off) : nullptr,
            active
        );
    }
    else
    {
        turbo4_dequant_block_x4<false>(
            v_in + q_off,
            v_in_scales + sc_off,
            v_out + out_off,
            nullptr,
            nullptr,
            active
        );
    }
}

inline int extract_token_dim(const at::Tensor& t, const char* name)
{
    if (t.dim() == 4)
        return (int) (t.size(2) * t.size(3));
    if (t.dim() == 3)
        return (int) t.size(2);
    TORCH_CHECK(false, name, " must be 3D or 4D");
}

}  // namespace

void turbo4_quant_cont(
    const at::Tensor& in,
    const at::Tensor& out,
    const at::Tensor& out_scales,
    const c10::optional<at::Tensor>& qjl_out,
    const c10::optional<at::Tensor>& qjl_scales,
    int ls_steps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(in.is_contiguous() && out.is_contiguous() && out_scales.is_contiguous(),
                "turbo4_quant_cont inputs/outputs must be contiguous");
    TORCH_CHECK(in.scalar_type() == at::kHalf, "turbo4_quant_cont: in must be float16");
    TORCH_CHECK(out.scalar_type() == at::kInt, "turbo4_quant_cont: out must be int32");
    TORCH_CHECK(out_scales.scalar_type() == at::kHalf, "turbo4_quant_cont: out_scales must be float16");
    TORCH_CHECK(in.size(-1) % 32 == 0, "turbo4_quant_cont: last dim must be a multiple of 32");
    TORCH_CHECK(ls_steps >= 0 && ls_steps <= 4, "turbo4_quant_cont: ls_steps must be in [0, 4]");

    if (in.numel() == 0)
        return;

    const int64_t num_groups = in.numel() / 32;
    TORCH_CHECK(out.numel() == num_groups * 4, "turbo4_quant_cont: out numel mismatch");
    TORCH_CHECK(out_scales.numel() == num_groups, "turbo4_quant_cont: out_scales numel mismatch");

    const bool has_qjl = qjl_out.has_value() || qjl_scales.has_value();
    TORCH_CHECK(qjl_out.has_value() == qjl_scales.has_value(),
                "turbo4_quant_cont: qjl_out and qjl_scales must both be set or both be nullopt");

    uint32_t* qjl_out_ptr = nullptr;
    half* qjl_scales_ptr = nullptr;
    if (has_qjl)
    {
        TORCH_CHECK(qjl_out->is_contiguous() && qjl_scales->is_contiguous(),
                    "turbo4_quant_cont: qjl tensors must be contiguous");
        TORCH_CHECK(qjl_out->scalar_type() == at::kInt, "turbo4_quant_cont: qjl_out must be int32");
        TORCH_CHECK(qjl_scales->scalar_type() == at::kHalf, "turbo4_quant_cont: qjl_scales must be float16");
        TORCH_CHECK(qjl_out->numel() == num_groups && qjl_scales->numel() == num_groups,
                    "turbo4_quant_cont: qjl tensor numel mismatch");
        qjl_out_ptr = reinterpret_cast<uint32_t*>(qjl_out->data_ptr());
        qjl_scales_ptr = reinterpret_cast<half*>(qjl_scales->data_ptr());
    }

    const int64_t total_warps = (num_groups + 3) / 4;
    const int warps_per_tb = (int) std::min((int64_t) TURBO4_MAX_WARPS, total_warps);
    const int64_t num_blocks = (total_warps + warps_per_tb - 1) / warps_per_tb;

    if (has_qjl)
    {
        turbo4_quant_cont_kernel<true><<<(uint32_t) num_blocks, warps_per_tb * 32, 0, stream>>>(
            reinterpret_cast<const half*>(in.data_ptr()),
            reinterpret_cast<uint32_t*>(out.data_ptr()),
            reinterpret_cast<half*>(out_scales.data_ptr()),
            qjl_out_ptr,
            qjl_scales_ptr,
            num_groups,
            ls_steps
        );
    }
    else
    {
        turbo4_quant_cont_kernel<false><<<(uint32_t) num_blocks, warps_per_tb * 32, 0, stream>>>(
            reinterpret_cast<const half*>(in.data_ptr()),
            reinterpret_cast<uint32_t*>(out.data_ptr()),
            reinterpret_cast<half*>(out_scales.data_ptr()),
            nullptr,
            nullptr,
            num_groups,
            ls_steps
        );
    }
    cuda_check(cudaPeekAtLastError());
}

void turbo4_dequant_cont(
    const at::Tensor& in,
    const at::Tensor& in_scales,
    const at::Tensor& out,
    const c10::optional<at::Tensor>& qjl_in,
    const c10::optional<at::Tensor>& qjl_scales
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(in.is_contiguous() && in_scales.is_contiguous() && out.is_contiguous(),
                "turbo4_dequant_cont inputs/outputs must be contiguous");
    TORCH_CHECK(in.scalar_type() == at::kInt, "turbo4_dequant_cont: in must be int32");
    TORCH_CHECK(in_scales.scalar_type() == at::kHalf, "turbo4_dequant_cont: in_scales must be float16");
    TORCH_CHECK(out.scalar_type() == at::kHalf, "turbo4_dequant_cont: out must be float16");
    TORCH_CHECK(out.size(-1) % 32 == 0, "turbo4_dequant_cont: out last dim must be a multiple of 32");

    if (out.numel() == 0)
        return;

    const int64_t num_groups = out.numel() / 32;
    TORCH_CHECK(in.numel() == num_groups * 4, "turbo4_dequant_cont: in numel mismatch");
    TORCH_CHECK(in_scales.numel() == num_groups, "turbo4_dequant_cont: in_scales numel mismatch");

    const bool has_qjl = qjl_in.has_value() || qjl_scales.has_value();
    TORCH_CHECK(qjl_in.has_value() == qjl_scales.has_value(),
                "turbo4_dequant_cont: qjl_in and qjl_scales must both be set or both be nullopt");

    const uint32_t* qjl_in_ptr = nullptr;
    const half* qjl_scales_ptr = nullptr;
    if (has_qjl)
    {
        TORCH_CHECK(qjl_in->is_contiguous() && qjl_scales->is_contiguous(),
                    "turbo4_dequant_cont: qjl tensors must be contiguous");
        TORCH_CHECK(qjl_in->scalar_type() == at::kInt, "turbo4_dequant_cont: qjl_in must be int32");
        TORCH_CHECK(qjl_scales->scalar_type() == at::kHalf, "turbo4_dequant_cont: qjl_scales must be float16");
        TORCH_CHECK(qjl_in->numel() == num_groups && qjl_scales->numel() == num_groups,
                    "turbo4_dequant_cont: qjl tensor numel mismatch");
        qjl_in_ptr = reinterpret_cast<const uint32_t*>(qjl_in->data_ptr());
        qjl_scales_ptr = reinterpret_cast<const half*>(qjl_scales->data_ptr());
    }

    const int64_t total_warps = (num_groups + 3) / 4;
    const int warps_per_tb = (int) std::min((int64_t) TURBO4_MAX_WARPS, total_warps);
    const int64_t num_blocks = (total_warps + warps_per_tb - 1) / warps_per_tb;

    if (has_qjl)
    {
        turbo4_dequant_cont_kernel<true><<<(uint32_t) num_blocks, warps_per_tb * 32, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(in.data_ptr()),
            reinterpret_cast<const half*>(in_scales.data_ptr()),
            reinterpret_cast<half*>(out.data_ptr()),
            qjl_in_ptr,
            qjl_scales_ptr,
            num_groups
        );
    }
    else
    {
        turbo4_dequant_cont_kernel<false><<<(uint32_t) num_blocks, warps_per_tb * 32, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(in.data_ptr()),
            reinterpret_cast<const half*>(in_scales.data_ptr()),
            reinterpret_cast<half*>(out.data_ptr()),
            nullptr,
            nullptr,
            num_groups
        );
    }
    cuda_check(cudaPeekAtLastError());
}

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
    const c10::optional<at::Tensor>& k_qjl_out,
    const c10::optional<at::Tensor>& k_qjl_scales,
    int ls_steps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(k_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(page_size == exl3_turbo4::PAGE_SIZE, "turbo4_quant_paged: page_size must be 256");
    TORCH_CHECK(seq_len >= 0, "turbo4_quant_paged: seq_len must be >= 0");
    TORCH_CHECK(ls_steps >= 0 && ls_steps <= 4, "turbo4_quant_paged: ls_steps must be in [0, 4]");
    TORCH_CHECK(k_in.is_contiguous() && v_in.is_contiguous(), "turbo4_quant_paged: k_in/v_in must be contiguous");
    TORCH_CHECK(k_out.is_contiguous() && v_out.is_contiguous(), "turbo4_quant_paged: k_out/v_out must be contiguous");
    TORCH_CHECK(k_out_scales.is_contiguous() && v_out_scales.is_contiguous(),
                "turbo4_quant_paged: k_out_scales/v_out_scales must be contiguous");
    TORCH_CHECK(cache_seqlens.is_contiguous() && block_table.is_contiguous(),
                "turbo4_quant_paged: cache_seqlens/block_table must be contiguous");
    TORCH_CHECK(k_in.scalar_type() == at::kHalf && v_in.scalar_type() == at::kHalf,
                "turbo4_quant_paged: k_in/v_in must be float16");
    TORCH_CHECK(k_out.scalar_type() == at::kInt && v_out.scalar_type() == at::kInt,
                "turbo4_quant_paged: k_out/v_out must be int32");
    TORCH_CHECK(k_out_scales.scalar_type() == at::kHalf && v_out_scales.scalar_type() == at::kHalf,
                "turbo4_quant_paged: scales must be float16");
    TORCH_CHECK(cache_seqlens.scalar_type() == at::kInt && block_table.scalar_type() == at::kInt,
                "turbo4_quant_paged: cache_seqlens/block_table must be int32");
    TORCH_CHECK(k_in.sizes() == v_in.sizes(), "turbo4_quant_paged: k_in/v_in shape mismatch");
    TORCH_CHECK(k_out.sizes() == v_out.sizes(), "turbo4_quant_paged: k_out/v_out shape mismatch");
    TORCH_CHECK(k_out_scales.sizes() == v_out_scales.sizes(),
                "turbo4_quant_paged: k_out_scales/v_out_scales shape mismatch");

    const int bsz = (int) block_table.size(0);
    const int blocks_per_seq = (int) block_table.size(1);
    if (seq_len == 0 || bsz == 0)
        return;

    const int dim = extract_token_dim(k_in, "k_in");
    TORCH_CHECK(dim % 32 == 0, "turbo4_quant_paged: dim must be a multiple of 32");
    const int groups_per_token = dim / 32;
    TORCH_CHECK(k_out.dim() == 3 && k_out.size(1) == page_size && k_out.size(2) == groups_per_token * 4,
                "turbo4_quant_paged: k_out shape must be (num_pages, 256, groups_per_token * 4)");
    TORCH_CHECK(k_out_scales.dim() == 3 && k_out_scales.size(0) == k_out.size(0) &&
                k_out_scales.size(1) == page_size && k_out_scales.size(2) == groups_per_token,
                "turbo4_quant_paged: k_out_scales shape mismatch");

    const bool has_qjl = k_qjl_out.has_value() || k_qjl_scales.has_value();
    TORCH_CHECK(k_qjl_out.has_value() == k_qjl_scales.has_value(),
                "turbo4_quant_paged: k_qjl_out and k_qjl_scales must both be set or both be nullopt");

    uint32_t* k_qjl_out_ptr = nullptr;
    half* k_qjl_scales_ptr = nullptr;
    if (has_qjl)
    {
        TORCH_CHECK(k_qjl_out->is_contiguous() && k_qjl_scales->is_contiguous(),
                    "turbo4_quant_paged: k_qjl tensors must be contiguous");
        TORCH_CHECK(k_qjl_out->scalar_type() == at::kInt && k_qjl_scales->scalar_type() == at::kHalf,
                    "turbo4_quant_paged: k_qjl_out must be int32 and k_qjl_scales must be float16");
        TORCH_CHECK(k_qjl_out->sizes() == k_out_scales.sizes() && k_qjl_scales->sizes() == k_out_scales.sizes(),
                    "turbo4_quant_paged: k_qjl tensor shapes must match k_out_scales");
        k_qjl_out_ptr = reinterpret_cast<uint32_t*>(k_qjl_out->data_ptr());
        k_qjl_scales_ptr = reinterpret_cast<half*>(k_qjl_scales->data_ptr());
    }

    const int chunks_per_token = (groups_per_token + 3) / 4;
    const int warps_per_tb = std::min(TURBO4_MAX_WARPS, chunks_per_token);
    const int tb_per_token = (chunks_per_token + warps_per_tb - 1) / warps_per_tb;
    const int64_t total_blocks_x = (int64_t) bsz * seq_len * tb_per_token;
    const int64_t in_seq_stride = k_in.size(1);

    dim3 grid((uint32_t) total_blocks_x, 2, 1);
    dim3 block(warps_per_tb * 32, 1, 1);

    if (has_qjl)
    {
        turbo4_quant_paged_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const half*>(k_in.data_ptr()),
            reinterpret_cast<uint32_t*>(k_out.data_ptr()),
            reinterpret_cast<half*>(k_out_scales.data_ptr()),
            reinterpret_cast<const half*>(v_in.data_ptr()),
            reinterpret_cast<uint32_t*>(v_out.data_ptr()),
            reinterpret_cast<half*>(v_out_scales.data_ptr()),
            k_qjl_out_ptr,
            k_qjl_scales_ptr,
            reinterpret_cast<const int32_t*>(cache_seqlens.data_ptr()),
            reinterpret_cast<const int32_t*>(block_table.data_ptr()),
            blocks_per_seq,
            groups_per_token,
            tb_per_token,
            seq_len,
            in_seq_stride,
            in_contiguous ? 1 : 0,
            ls_steps
        );
    }
    else
    {
        turbo4_quant_paged_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const half*>(k_in.data_ptr()),
            reinterpret_cast<uint32_t*>(k_out.data_ptr()),
            reinterpret_cast<half*>(k_out_scales.data_ptr()),
            reinterpret_cast<const half*>(v_in.data_ptr()),
            reinterpret_cast<uint32_t*>(v_out.data_ptr()),
            reinterpret_cast<half*>(v_out_scales.data_ptr()),
            nullptr,
            nullptr,
            reinterpret_cast<const int32_t*>(cache_seqlens.data_ptr()),
            reinterpret_cast<const int32_t*>(block_table.data_ptr()),
            blocks_per_seq,
            groups_per_token,
            tb_per_token,
            seq_len,
            in_seq_stride,
            in_contiguous ? 1 : 0,
            ls_steps
        );
    }
    cuda_check(cudaPeekAtLastError());
}

namespace {

void turbo4_dequant_paged_impl(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int sliding_window,
    int bonus_len,
    bool compact_out,
    const c10::optional<at::Tensor>& k_qjl_in,
    const c10::optional<at::Tensor>& k_qjl_scales
)
{
    const at::cuda::OptionalCUDAGuard device_guard(k_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(page_size == exl3_turbo4::PAGE_SIZE, "turbo4_dequant_paged: page_size must be 256");
    TORCH_CHECK(k_in.is_contiguous() && v_in.is_contiguous(), "turbo4_dequant_paged: k_in/v_in must be contiguous");
    TORCH_CHECK(k_in_scales.is_contiguous() && v_in_scales.is_contiguous(),
                "turbo4_dequant_paged: scales must be contiguous");
    TORCH_CHECK(k_out.is_contiguous() && v_out.is_contiguous(), "turbo4_dequant_paged: k_out/v_out must be contiguous");
    TORCH_CHECK(cache_seqlens.is_contiguous() && block_table.is_contiguous(),
                "turbo4_dequant_paged: cache_seqlens/block_table must be contiguous");
    TORCH_CHECK(k_in.scalar_type() == at::kInt && v_in.scalar_type() == at::kInt,
                "turbo4_dequant_paged: k_in/v_in must be int32");
    TORCH_CHECK(k_in_scales.scalar_type() == at::kHalf && v_in_scales.scalar_type() == at::kHalf,
                "turbo4_dequant_paged: scales must be float16");
    TORCH_CHECK(k_out.scalar_type() == at::kHalf && v_out.scalar_type() == at::kHalf,
                "turbo4_dequant_paged: k_out/v_out must be float16");
    TORCH_CHECK(cache_seqlens.scalar_type() == at::kInt && block_table.scalar_type() == at::kInt,
                "turbo4_dequant_paged: cache_seqlens/block_table must be int32");
    TORCH_CHECK(k_in.sizes() == v_in.sizes(), "turbo4_dequant_paged: k_in/v_in shape mismatch");
    TORCH_CHECK(k_in_scales.sizes() == v_in_scales.sizes(), "turbo4_dequant_paged: scale shape mismatch");
    TORCH_CHECK(k_out.sizes() == v_out.sizes(), "turbo4_dequant_paged: k_out/v_out shape mismatch");

    const int bsz = (int) block_table.size(0);
    const int pages_per_seq = (int) block_table.size(1);
    if (bsz == 0 || pages_per_seq == 0)
        return;

    const int dim = extract_token_dim(k_out, "k_out");
    TORCH_CHECK(dim % 32 == 0, "turbo4_dequant_paged: dim must be a multiple of 32");
    const int groups_per_token = dim / 32;
    TORCH_CHECK(k_in.dim() == 3 && k_in.size(1) == page_size && k_in.size(2) == groups_per_token * 4,
                "turbo4_dequant_paged: k_in shape must be (num_pages, 256, groups_per_token * 4)");
    TORCH_CHECK(k_in_scales.dim() == 3 && k_in_scales.size(0) == k_in.size(0) &&
                k_in_scales.size(1) == page_size && k_in_scales.size(2) == groups_per_token,
                "turbo4_dequant_paged: k_in_scales shape mismatch");
    if (compact_out)
    {
        TORCH_CHECK(k_out.size(0) >= (int64_t) bsz * pages_per_seq,
                    "turbo4_dequant_paged_window: output scratch too small for block table span");
    }

    const bool has_qjl = k_qjl_in.has_value() || k_qjl_scales.has_value();
    TORCH_CHECK(k_qjl_in.has_value() == k_qjl_scales.has_value(),
                "turbo4_dequant_paged: k_qjl_in and k_qjl_scales must both be set or both be nullopt");

    const uint32_t* k_qjl_in_ptr = nullptr;
    const half* k_qjl_scales_ptr = nullptr;
    if (has_qjl)
    {
        TORCH_CHECK(k_qjl_in->is_contiguous() && k_qjl_scales->is_contiguous(),
                    "turbo4_dequant_paged: k_qjl tensors must be contiguous");
        TORCH_CHECK(k_qjl_in->scalar_type() == at::kInt && k_qjl_scales->scalar_type() == at::kHalf,
                    "turbo4_dequant_paged: k_qjl_in must be int32 and k_qjl_scales must be float16");
        TORCH_CHECK(k_qjl_in->sizes() == k_in_scales.sizes() && k_qjl_scales->sizes() == k_in_scales.sizes(),
                    "turbo4_dequant_paged: k_qjl tensor shapes must match k_in_scales");
        k_qjl_in_ptr = reinterpret_cast<const uint32_t*>(k_qjl_in->data_ptr());
        k_qjl_scales_ptr = reinterpret_cast<const half*>(k_qjl_scales->data_ptr());
    }

    const int chunks_per_token = (groups_per_token + 3) / 4;
    const int warps_per_tb = std::min(TURBO4_MAX_WARPS, chunks_per_token);
    const int tb_per_token = (chunks_per_token + warps_per_tb - 1) / warps_per_tb;
    const int toks_per_seq = pages_per_seq * page_size;
    const int64_t total_blocks_x = (int64_t) bsz * toks_per_seq * tb_per_token;

    dim3 grid((uint32_t) total_blocks_x, 2, 1);
    dim3 block(warps_per_tb * 32, 1, 1);

    auto launch = [&](auto with_qjl_tag, auto compact_tag) {
        constexpr bool QJL = decltype(with_qjl_tag)::value;
        constexpr bool COMPACT = decltype(compact_tag)::value;
        turbo4_dequant_paged_kernel<QJL, COMPACT><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(k_in.data_ptr()),
            reinterpret_cast<const half*>(k_in_scales.data_ptr()),
            reinterpret_cast<half*>(k_out.data_ptr()),
            reinterpret_cast<const uint32_t*>(v_in.data_ptr()),
            reinterpret_cast<const half*>(v_in_scales.data_ptr()),
            reinterpret_cast<half*>(v_out.data_ptr()),
            QJL ? k_qjl_in_ptr : nullptr,
            QJL ? k_qjl_scales_ptr : nullptr,
            reinterpret_cast<const int32_t*>(cache_seqlens.data_ptr()),
            reinterpret_cast<const int32_t*>(block_table.data_ptr()),
            pages_per_seq,
            groups_per_token,
            tb_per_token,
            toks_per_seq,
            sliding_window,
            bonus_len
        );
    };

    if (has_qjl)
    {
        if (compact_out)
            launch(std::true_type{}, std::true_type{});
        else
            launch(std::true_type{}, std::false_type{});
    }
    else
    {
        if (compact_out)
            launch(std::false_type{}, std::true_type{});
        else
            launch(std::false_type{}, std::false_type{});
    }
    cuda_check(cudaPeekAtLastError());
}

}  // namespace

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
    int sliding_window,
    const c10::optional<at::Tensor>& k_qjl_in,
    const c10::optional<at::Tensor>& k_qjl_scales
)
{
    turbo4_dequant_paged_impl(
        k_in, k_in_scales, k_out,
        v_in, v_in_scales, v_out,
        cache_seqlens, block_table,
        page_size, sliding_window, 0, false,
        k_qjl_in, k_qjl_scales
    );
}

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
    int bonus_len,
    const c10::optional<at::Tensor>& k_qjl_in,
    const c10::optional<at::Tensor>& k_qjl_scales
)
{
    turbo4_dequant_paged_impl(
        k_in, k_in_scales, k_out,
        v_in, v_in_scales, v_out,
        cache_seqlens, block_table,
        page_size, -1, bonus_len, true,
        k_qjl_in, k_qjl_scales
    );
}
