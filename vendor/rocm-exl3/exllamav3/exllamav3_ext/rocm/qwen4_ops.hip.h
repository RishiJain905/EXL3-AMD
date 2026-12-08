#pragma once
//
// Fused ROCm/HIP kernels for Qwen4 MoE hyper-connections (decode and prefill).
//
// Declarations only; implementations live in the ROCm-only translation unit
// rocm/qwen4_ops.hip. Included from bindings.cpp under
// `#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)`. The Python side uses them only
// when the verified binary exports quantlab_exl3_qwen4_hc_abi (EXL3_QWEN4_HC_NATIVE=1).
//
// One gated-residual site (modules/arch_specific/qwen4.py, Qwen4GatedResidual), x the
// (M, H, D) FP32 streams and w1p the (H, D) FP32 (1 + w) norm weight:
//   xn    = x * rsqrt(mean_d(x^2) + eps) * w1p              qwen4_hc_norm    -> xn (FP16), rs
//   r     = silu(down(xn) / H)                               qwen4_hc_silu    -> FP16
//   mixed = mean_h(sigmoid(up(r)) * xn)                      qwen4_hc_mix     -> (M, D) FP32
//   x'    = x + 2 * sigmoid(inject(xn) / H) * y              qwen4_hc_apply   -> (M, H, D) FP32
//

#include <ATen/Tensor.h>

// x (M, H, D) FP32 contiguous, w1p (H, D) FP32 -> xn (M, H*D) FP16, rs (M, H) FP32 (the per-stream
// rsqrt(mean(x^2) + eps)).
void qwen4_hc_norm(const at::Tensor& x, const at::Tensor& w1p, at::Tensor& xn, at::Tensor& rs, float eps);

// r (M, L) FP32 -> out (M, L) FP16 = silu(r * scale).
void qwen4_hc_silu(const at::Tensor& r, at::Tensor& out, float scale);

// u (M, H*D) FP32 up-projection output, x (M, H, D) FP32, rs (M, H) FP32, w1p (H, D) FP32
// -> mixed (M, D) FP32 = mean_h(sigmoid(u) * x * rs * w1p).
void qwen4_hc_mix(const at::Tensor& u, const at::Tensor& x, const at::Tensor& rs,
                  const at::Tensor& w1p, at::Tensor& mixed);

// x (M, H, D) FP32, y (M, D) FP16 or FP32, z (M, >= H) FP32 raw inject logits with row stride
// z.stride(0) -> out (M, H, D) FP32 = x + 2 * sigmoid(z[:, h] / H) * y. out may alias x.
void qwen4_hc_apply(const at::Tensor& x, const at::Tensor& y, const at::Tensor& z, at::Tensor& out);
