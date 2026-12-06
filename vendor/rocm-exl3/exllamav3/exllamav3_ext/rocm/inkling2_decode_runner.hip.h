#pragma once
//
// Track A.1: Zero-alloc, HIP-Graph-capturable C++ 48-Visit Decode Runner for
// Inkling-2-Mini (Inkling2Loop) on AMD RDNA3 (gfx1101, wave32, 64 KB LDS).
//
// Features:
//   - Single static scratch arena (~11.5 MiB) allocated once; 0 at::empty(),
//     0 Python crossings, 0 Triton launches, 0 rocBLAS launches across
//     embed_norm + 48 visits + final_norm + DSpark taps (5, 23, 41, 48).
//   - Native RDNA3 wave32 fused 5-matrix EXL3 QKV+Gate+R & split-K wo + sconv,
//     direct calls to exl3_moe_decode_routed_raw, native HIP split-KV SWA ring
//     and Global paged attention over all 6 KV modes (FP16, Q4, Aster5 cubic,
//     Aster5 codebook, Turbo4, Turbo4+QJL) with on-the-fly r @ rel_proj_t.
//   - Native linear (M=1..12) and read-only DSparkDraftTree (M=1..12) verify
//     with exact tree_attn_mask, tree_depths, tree_sconv_parents, and
//     commit_tree_path() (0 target re-runs, 0 rollback).
//   - Static-shape HIP Graph capture over fixed arena addresses (0 pointer
//     patching, single capture valid from occ=0 to 512K).
//
// Host-safe declarations only; implementation lives in rocm/inkling2_decode_runner.hip.
// Included from bindings.cpp under `#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)`.
//

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

extern "C" __attribute__((visibility("default")))
int quantlab_exl3_inkling2_decode_runner_abi();

class Inkling2DecodeRunner
{
public:
    Inkling2DecodeRunner(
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
    );

    ~Inkling2DecodeRunner();

    Inkling2DecodeRunner(const Inkling2DecodeRunner&) = delete;
    Inkling2DecodeRunner& operator=(const Inkling2DecodeRunner&) = delete;

    void register_layer(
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
    );

    void bind_visit_cache(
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
        const c10::optional<at::Tensor>& k_min_i8 = c10::nullopt,
        const c10::optional<at::Tensor>& k_max_i8 = c10::nullopt,
        const c10::optional<at::Tensor>& k_sum_scale = c10::nullopt
    );

    void clear_graphs();
    void clear_cache_bindings();

    std::tuple<at::Tensor, std::vector<at::Tensor>> forward(
        const at::Tensor& x_in,
        const at::Tensor& slots,
        const at::Tensor& cache_seqlens,
        const at::Tensor& block_table,
        bool save_history,
        uint64_t export_mask,
        bool use_graph,
        const c10::optional<at::Tensor>& tree_depths = c10::nullopt,
        const c10::optional<at::Tensor>& tree_attn_mask = c10::nullopt,
        const c10::optional<at::Tensor>& tree_sconv_parents = c10::nullopt,
        bool save_tree_staging = false
    );

    std::vector<at::Tensor> commit_tree_path(
        const at::Tensor& slots,
        const at::Tensor& cache_seqlens,
        const at::Tensor& block_table,
        const at::Tensor& accepted_nodes
    );

    std::tuple<int64_t, int64_t, int64_t> stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
