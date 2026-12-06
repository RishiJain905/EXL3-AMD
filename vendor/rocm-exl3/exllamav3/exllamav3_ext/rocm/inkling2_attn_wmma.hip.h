#pragma once
//
// Native RDNA3 ROCm/HIP Wave32 WMMA FlashAttention kernels for Inkling-2-Mini.
//
// Provides:
//   1. inkling2_swa_ring_prefill_wmma:
//        Fused ring KV update + 3-zone GQA-grouped Wave32 WMMA sliding-window
//        ring-buffer prefill attention (32 KB XOR-swizzled LDS -> 2 WGs/WGP,
//        zero-LDS online softmax & P packing, optional on-the-fly r @ rel_proj_t).
//   2. inkling2_paged_global_prefill_wmma:
//        Single-pass direct-dequant GQA-grouped Wave32 WMMA paged global prefill
//        attention over FP16 (mode 0), uniform Q4 (mode 1), Aster5 cubic (mode 2),
//        Aster5 codebook (mode 3), Turbo4 (mode 4), and Turbo4+QJL (mode 5) pages
//        with zero-LDS in-register Sylvester H32 rotation on Q and O, optional
//        split-KV combine, and optional B.3a block-sparse page_indices.
//   3. inkling2_update_page_k_summary / inkling2_select_sparse_pages:
//        Opt-in Track B.3a Quest-style INT8 [k_min, k_max] page bounding-box
//        summary + Sink/Recent/Top-K page selector.
//
// Declarations only; implementations live in rocm/inkling2_attn_wmma.hip.
// Included from bindings.cpp under `#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)`.
//

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

// Fused ring KV append + Wave32 WMMA sliding-window ring-buffer prefill attention.
// Supports cache_seqlen_offset for B.2c sub-chunking (T > 1024) without overwriting
// live sliding-window history in a 2048-entry ring buffer.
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
    int cache_seqlen_offset = 0
);

// Single-pass direct-dequant Wave32 WMMA paged global prefill attention.
// kv_mode:
//   0 = FP16 paged cache
//   1 = uniform Q4 (H32 rotated, 4 words/group + fp16 scales)
//   2 = Aster5 cubic polynomial (H32 rotated, 5 words/group + fp16 scales + poly_c0/c1)
//   3 = Aster5 custom 32-entry codebook (H32 rotated, 5 words/group + fp16 scales + codebook)
//   4 = Turbo4 (H32 rotated, 4 words/group + fp16 scales, register-resident Lloyd-Max centroids)
//   5 = Turbo4 + 1-bit QJL key residual (mode 4 + k_qjl + k_qjl_scales)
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
    float poly_c0 = 0.0f,
    float poly_c1 = 0.0f,
    int num_splits_override = 0,
    int q_pos_offset = 0,
    int total_q_len = 0
);

// Track B.3a: Update conservative INT8 [k_min, k_max] + FP16 scale page bounding boxes
// from newly appended unrotated FP16 keys k_new (B, kv_len, n_kv_heads, head_dim).
void inkling2_update_page_k_summary(
    const at::Tensor& k_new,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& k_min_i8,
    at::Tensor& k_max_i8,
    at::Tensor& k_sum_scale,
    int page_size
);

// Track B.3a: Select ascending Sink + Top-K + Recent logical page indices
// (B, n_kv_heads, q_blocks, max_sel_pages) int32 (-1 padded) via per-Q-head
// Quest bounding-box upper-bound scores.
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
);
