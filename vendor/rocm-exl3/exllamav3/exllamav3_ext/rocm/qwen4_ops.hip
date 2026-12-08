//
// Fused Qwen4 hyper-connection kernels (see qwen4_ops.hip.h). Validated against a float64 CPU
// reference by kernels/exl3/check_qwen4_hc.py (scripts/check_exl3_kernels.py --checks qwen4-hc).
//

#include "qwen4_ops.hip.h"

#include <ATen/ATen.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include "util.h"
#include "util.cuh"

extern "C" int quantlab_exl3_qwen4_hc_abi() { return 1; }

namespace {

constexpr int kThreads = 256;

// Sum over the block; every thread gets the total. __shfl_xor leaves the full warp sum in every
// lane, so the per-warp slot is written by lane 0 only and read back after the barrier.
__device__ __forceinline__ float block_sum_all(float v, float* sh)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float t = 0.0f;
    const int warps = (blockDim.x + 31) >> 5;
    for (int i = 0; i < warps; ++i) t += sh[i];
    __syncthreads();
    return t;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// One block per (row, stream): rs = rsqrt(mean(x^2) + eps); xn = x * rs * w1p (FP16)
__global__ __launch_bounds__(kThreads)
void hc_norm_kernel(const float* __restrict__ x, const float* __restrict__ w1p, half* __restrict__ xn,
                    float* __restrict__ rs, int H, int D, float eps)
{
    __shared__ float sh[kThreads / 32];
    const int mh = blockIdx.x;
    const int h = mh % H;
    const float* xr = x + (size_t) mh * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) { const float v = xr[d]; ss += v * v; }
    ss = block_sum_all(ss, sh);
    const float r = rsqrtf(ss / (float) D + eps);
    if (threadIdx.x == 0) rs[mh] = r;
    const float* wr = w1p + (size_t) h * D;
    half* out = xn + (size_t) mh * D;
    for (int d = threadIdx.x; d < D; d += kThreads) out[d] = __float2half_rn(xr[d] * r * wr[d]);
}

__global__ __launch_bounds__(kThreads)
void hc_silu_kernel(const float* __restrict__ r, half* __restrict__ out, size_t n, float scale)
{
    const size_t i = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const float v = r[i] * scale;
    out[i] = __float2half_rn(v * sigmoid_f(v));
}

// One block per row: mixed[d] = mean_h sigmoid(u[h, d]) * x[h, d] * rs[h] * w1p[h, d]
__global__ __launch_bounds__(kThreads)
void hc_mix_kernel(const float* __restrict__ u, const float* __restrict__ x, const float* __restrict__ rs,
                   const float* __restrict__ w1p, float* __restrict__ mixed, int H, int D)
{
    const int m = blockIdx.x;
    const float* ur = u + (size_t) m * H * D;
    const float* xr = x + (size_t) m * H * D;
    const float* rr = rs + (size_t) m * H;
    const float inv_h = 1.0f / (float) H;
    for (int d = threadIdx.x; d < D; d += kThreads)
    {
        float acc = 0.0f;
        for (int h = 0; h < H; ++h)
        {
            const size_t i = (size_t) h * D + d;
            acc += sigmoid_f(ur[i]) * (xr[i] * rr[h] * w1p[i]);
        }
        mixed[(size_t) m * D + d] = acc * inv_h;
    }
}

template <typename y_t>
__global__ __launch_bounds__(kThreads)
void hc_apply_kernel(const float* __restrict__ x, const y_t* __restrict__ y, const float* __restrict__ z,
                     float* __restrict__ out, int H, int D, int ldz)
{
    const int mh = blockIdx.x;
    const int m = mh / H;
    const int h = mh % H;
    const float inj = 2.0f * sigmoid_f(z[(size_t) m * ldz + h] / (float) H);
    const float* xr = x + (size_t) mh * D;
    const y_t* yr = y + (size_t) m * D;
    float* o = out + (size_t) mh * D;
    for (int d = threadIdx.x; d < D; d += kThreads)
    {
        float yv;
        if constexpr (std::is_same_v<y_t, half>) yv = __half2float(yr[d]);
        else yv = yr[d];
        o[d] = xr[d] + inj * yv;
    }
}

void check_streams(const at::Tensor& x, const char* name)
{
    TORCH_CHECK(x.is_cuda() && x.dim() >= 2 && x.scalar_type() == at::kFloat && x.is_contiguous(),
                name, ": x must be a contiguous FP32 (..., H, D) tensor");
}

}  // namespace

void qwen4_hc_norm(const at::Tensor& x, const at::Tensor& w1p, at::Tensor& xn, at::Tensor& rs, float eps)
{
    check_streams(x, "qwen4_hc_norm");
    const int D = x.size(-1), H = x.size(-2);
    const int64_t MH = x.numel() / D;
    TORCH_CHECK(w1p.scalar_type() == at::kFloat && w1p.is_contiguous() && w1p.numel() == (int64_t) H * D,
                "qwen4_hc_norm: w1p must be a contiguous FP32 (H, D) tensor");
    TORCH_CHECK(xn.scalar_type() == at::kHalf && xn.is_contiguous() && xn.numel() == x.numel(),
                "qwen4_hc_norm: xn must be a contiguous FP16 tensor with x's element count");
    TORCH_CHECK(rs.scalar_type() == at::kFloat && rs.is_contiguous() && rs.numel() == MH,
                "qwen4_hc_norm: rs must be a contiguous FP32 (M, H) tensor");
    if (MH == 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    hc_norm_kernel<<<(unsigned) MH, kThreads, 0, stream>>>(
        (const float*) x.data_ptr(), (const float*) w1p.data_ptr(), (half*) xn.data_ptr(),
        (float*) rs.data_ptr(), H, D, eps);
    cuda_check(cudaPeekAtLastError());
}

void qwen4_hc_silu(const at::Tensor& r, at::Tensor& out, float scale)
{
    TORCH_CHECK(r.is_cuda() && r.scalar_type() == at::kFloat && r.is_contiguous(),
                "qwen4_hc_silu: r must be a contiguous FP32 tensor");
    TORCH_CHECK(out.scalar_type() == at::kHalf && out.is_contiguous() && out.numel() == r.numel(),
                "qwen4_hc_silu: out must be a contiguous FP16 tensor with r's element count");
    const size_t n = r.numel();
    if (n == 0) return;
    const at::cuda::OptionalCUDAGuard guard(r.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    hc_silu_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        (const float*) r.data_ptr(), (half*) out.data_ptr(), n, scale);
    cuda_check(cudaPeekAtLastError());
}

void qwen4_hc_mix(const at::Tensor& u, const at::Tensor& x, const at::Tensor& rs,
                  const at::Tensor& w1p, at::Tensor& mixed)
{
    check_streams(x, "qwen4_hc_mix");
    const int D = x.size(-1), H = x.size(-2);
    const int64_t M = x.numel() / ((int64_t) H * D);
    TORCH_CHECK(u.scalar_type() == at::kFloat && u.is_contiguous() && u.numel() == x.numel(),
                "qwen4_hc_mix: u must be a contiguous FP32 tensor with x's element count");
    TORCH_CHECK(rs.scalar_type() == at::kFloat && rs.is_contiguous() && rs.numel() == M * H,
                "qwen4_hc_mix: rs must be a contiguous FP32 (M, H) tensor");
    TORCH_CHECK(w1p.scalar_type() == at::kFloat && w1p.is_contiguous() && w1p.numel() == (int64_t) H * D,
                "qwen4_hc_mix: w1p must be a contiguous FP32 (H, D) tensor");
    TORCH_CHECK(mixed.scalar_type() == at::kFloat && mixed.is_contiguous() && mixed.numel() == M * D,
                "qwen4_hc_mix: mixed must be a contiguous FP32 (M, D) tensor");
    if (M == 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    hc_mix_kernel<<<(unsigned) M, kThreads, 0, stream>>>(
        (const float*) u.data_ptr(), (const float*) x.data_ptr(), (const float*) rs.data_ptr(),
        (const float*) w1p.data_ptr(), (float*) mixed.data_ptr(), H, D);
    cuda_check(cudaPeekAtLastError());
}

void qwen4_hc_apply(const at::Tensor& x, const at::Tensor& y, const at::Tensor& z, at::Tensor& out)
{
    check_streams(x, "qwen4_hc_apply");
    const int D = x.size(-1), H = x.size(-2);
    const int64_t MH = x.numel() / D;
    const int64_t M = MH / H;
    TORCH_CHECK(y.is_contiguous() && y.numel() == M * D &&
                (y.scalar_type() == at::kHalf || y.scalar_type() == at::kFloat),
                "qwen4_hc_apply: y must be a contiguous FP16/FP32 (M, D) tensor");
    TORCH_CHECK(z.scalar_type() == at::kFloat && z.dim() == 2 && z.size(0) == M && z.size(1) >= H && z.stride(1) == 1,
                "qwen4_hc_apply: z must be an FP32 (M, >= H) tensor with unit column stride");
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous() && out.numel() == x.numel(),
                "qwen4_hc_apply: out must be a contiguous FP32 tensor with x's element count");
    if (MH == 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int ldz = (int) z.stride(0);
    if (y.scalar_type() == at::kHalf)
        hc_apply_kernel<half><<<(unsigned) MH, kThreads, 0, stream>>>(
            (const float*) x.data_ptr(), (const half*) y.data_ptr(), (const float*) z.data_ptr(),
            (float*) out.data_ptr(), H, D, ldz);
    else
        hc_apply_kernel<float><<<(unsigned) MH, kThreads, 0, stream>>>(
            (const float*) x.data_ptr(), (const float*) y.data_ptr(), (const float*) z.data_ptr(),
            (float*) out.data_ptr(), H, D, ldz);
    cuda_check(cudaPeekAtLastError());
}
