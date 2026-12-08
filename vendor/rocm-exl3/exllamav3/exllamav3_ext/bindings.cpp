#include <cuda_fp16.h>

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "stloader.h"
#include "cuda_host.h"
#include "hadamard.h"

#include "norm.cuh"
#include "hgemm.cuh"
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
#include "rocm/narrow_gemm.hip.h"
#include "rocm/inkling2_ops.hip.h"
#include "rocm/qwen4_ops.hip.h"
#include "rocm/inkling2_dspark_ops.hip.h"
#include "rocm/quant/exl3_moe_prefill_rdna.hip.h"
#include "rocm/turbo4_kv_rdna.hip.h"
#include "rocm/inkling2_attn_wmma.hip.h"
#include "rocm/inkling2_decode_runner.hip.h"
#endif
#include "rope.cuh"
#include "activation.cuh"
#include "softcap.cuh"
#include "routing.cuh"
#include "gdn.cuh"
#include "add.cuh"

#include "quant/quantize.cuh"
#include "quant/pack.cuh"
#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/exl3_gemm.cuh"
#include "quant/exl3_gemv.cuh"
#include "quant/exl3_gemv_int8.cuh"
#include "cpu/moe_mul1.h"
#include "cpu/moe_handoff.h"
#include "quant/exl3_kernel_map.cuh"
#include "quant/util.cuh"
#include "quant/exl3_devctx.cuh"
#include "quant/exl3_moe.cuh"

#include "generator/strings.h"
#include "generator/sampling_basic.cuh"
#include "generator/sampling_extra.cuh"
#include "generator/gumbel.cuh"
#include "generator/sampling_fused.cuh"
#include "generator/rep_pen.cuh"
#include "generator/cache.cuh"

#include "cache/q_cache.cuh"

#include "histogram.cuh"

#include "parallel/context.cuh"
#include "parallel/broadcast.cuh"
#include "parallel/barrier.cuh"
#include "parallel/gather.cuh"
#include "parallel/all_reduce.cuh"

#include "libtorch/gated_delta_net.h"
#include "libtorch/attention.h"
#include "libtorch/mla_attention.h"
#include "libtorch/linear.h"
#include "libtorch/gated_rmsnorm.h"
#include "libtorch/mlp.h"
#include "libtorch/blocksparse_mlp.h"
#include "libtorch/dsv4_compressor.h"
#include "libtorch/dsv4_attn.h"
#include "dsv4_compress.cuh"
#include "dsa_topk.cuh"
#include "hc_mix.cuh"

#include "attention.cuh"

#include "sam.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("stloader_read", &stloader_read, "stloader_read");
    m.def("stloader_open_file", &stloader_open_file, "stloader_open_file");
    m.def("stloader_close_file", &stloader_close_file, "stloader_close_file");
    py::class_<TensorLoadJob>(m, "TensorLoadJob")
        .def(py::init<std::vector<uintptr_t>, size_t, size_t, uintptr_t, size_t, bool, bool, bool, int>());
    m.def("stloader_deferred_cpu", &stloader_deferred_cpu, py::arg("jobs"));
    m.def("stloader_deferred_cuda", &stloader_deferred_cuda, py::arg("jobs"), py::arg("max_chunk_size"));

    m.def("cuda_host_register", &cuda_host_register, py::arg("ptr"), py::arg("nbytes"), py::arg("flags"));
    m.def("cuda_host_unregister", &cuda_host_unregister, py::arg("ptr"));
    m.def("cuda_host_get_device_pointer", &cuda_host_get_device_pointer, py::arg("ptr"));
    m.def("cuda_device_get_attribute", &cuda_device_get_attribute, py::arg("attr"), py::arg("device"));
    m.def("pinned_cuda_view", &pinned_cuda_view, py::arg("t"), py::arg("device"));

    m.def("rms_norm", &rms_norm, "rms_norm");
    m.def("rms_norm_res_in", &rms_norm_res_in, "rms_norm_res_in");
    // 8-argument form kept for existing callers (silu gate); gated_rms_norm_act adds gate_act
    m.def("gated_rms_norm", [](at::Tensor x, at::Tensor w, at::Tensor y, at::Tensor g, float eps,
                               float constant_bias, int w_groups, bool gate_first)
        { gated_rms_norm(x, w, y, g, eps, constant_bias, w_groups, gate_first, 0); }, "gated_rms_norm");
    m.def("gated_rms_norm_act", &gated_rms_norm, "gated_rms_norm with gate_act (0 silu, 1 sigmoid)");
    m.def("softcap", &softcap, "softcap");

    m.def("routing_ds3_nogroup", &routing_ds3_nogroup, "routing_ds3_nogroup");
    m.def("routing_ds3_nogroup_logits", &routing_ds3_nogroup_logits, "routing_ds3_nogroup_logits");
    m.def("routing_sel_norm", &routing_sel_norm, "routing_sel_norm");
    m.def("moe_split_map", &moe_split_map, "moe_split_map");
    m.def("moe_split_issue", &moe_split_issue, "moe_split_issue");
    m.def("moe_split_collect_add", &moe_split_collect_add, "moe_split_collect_add");
    m.def("dsv4_compress", &dsv4_compress, "dsv4_compress");
    m.def("dsv4_ring_append", &dsv4_ring_append, "dsv4_ring_append");
    m.def("dsa_topk", &dsa_topk, "dsa_topk");
    m.def("hc_mix", &hc_mix, "hc_mix");
    m.def("hc_head", &hc_head, "hc_head");
    m.def("hc_mix_num_chunks", &hc_mix_num_chunks, "hc_mix_num_chunks");
    m.def("hc_apply", &hc_apply, "hc_apply");
    m.def("routing_std", &routing_std, "routing_std");
    m.def("routing_std_logits", &routing_std_logits, "routing_std_logits");

    m.def("had_paley", &had_paley, "had_paley");
    m.def("had_paley2", &had_paley2, "had_paley2");

    m.def("pg_init_context", &pg_init_context, "pg_init_context");
    m.def("pg_broadcast", &pg_broadcast, "pg_broadcast");
    m.def("pg_broadcast_ll", &pg_broadcast_ll, "pg_broadcast_ll");
    m.def("pg_barrier", &pg_barrier, "pg_barrier");
    m.def("pg_gather", &pg_gather, "pg_gather");
    m.def("pg_gather_small", &pg_gather_small, "pg_gather_small");
    m.def("pg_all_reduce", &pg_all_reduce, "pg_all_reduce");
    m.def("pg_all_reduce_cpu", &pg_all_reduce_cpu, "pg_all_reduce_cpu");
    m.def("run_cpu_reduce_jobs", &run_cpu_reduce_jobs, "run_cpu_reduce_jobs");
    m.def("end_cpu_reduce_jobs", &end_cpu_reduce_jobs, "end_cpu_reduce_jobs");

    m.def("quantize_tiles", &quantize_tiles, "quantize_tiles");
    m.def("test_distribution", &test_distribution, "test_distribution");
    m.def("decode", &decode, "decode");
    m.def("pack_trellis", &pack_trellis, "pack_trellis");
    m.def("unpack_trellis", &unpack_trellis, "unpack_trellis");
    m.def("pack_signs", &pack_signs, "pack_signs");
    m.def("reconstruct", &reconstruct, "reconstruct");
    m.def("reconstruct_had_slice", &reconstruct_had_slice, "reconstruct_had_slice");
    m.def("reconstruct_slice", &reconstruct_slice, "reconstruct_slice");
    m.def("had_r_128", &had_r_128, "had_r_128");
    m.def("exl3_gemm", &exl3_gemm, "exl3_gemm");
    m.def("exl3_gemv", &exl3_gemv, "exl3_gemv");
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
    m.def("exl3_mlp_gate_up", &exl3_mlp_gate_up,
        py::arg("x"), py::arg("gate_trellis"), py::arg("up_trellis"),
        py::arg("gate_suh"), py::arg("up_suh"), py::arg("gate_svh"),
        py::arg("up_svh"), py::arg("input_scratch"),
        py::arg("projection_scratch"), py::arg("output"), py::arg("bits"),
        py::arg("mul1"));
    m.def("exl3_head_repacked", &exl3_head_repacked,
        py::arg("x"), py::arg("packed"), py::arg("suh"),
        py::arg("input_scratch"), py::arg("svh"), py::arg("output"),
        py::arg("bits"), py::arg("codebook"));
    m.def("narrow_gemm_bf16", &narrow_gemm_bf16, py::arg("a"), py::arg("b"), py::arg("c"));
    m.def("qwen4_hc_norm", &qwen4_hc_norm, py::arg("x"), py::arg("w1p"), py::arg("xn"), py::arg("rs"), py::arg("eps"));
    m.def("qwen4_hc_silu", &qwen4_hc_silu, py::arg("r"), py::arg("out"), py::arg("scale"));
    m.def("qwen4_hc_mix", &qwen4_hc_mix, py::arg("u"), py::arg("x"), py::arg("rs"), py::arg("w1p"), py::arg("mixed"));
    m.def("qwen4_hc_apply", &qwen4_hc_apply, py::arg("x"), py::arg("y"), py::arg("z"), py::arg("out"));
    m.def("inkling2_block_attn_res", &inkling2_block_attn_res,
        py::arg("blocks"), py::arg("partial"), py::arg("query"),
        py::arg("eps") = 1e-6f, py::arg("norm_w") = py::none());
    m.def("inkling2_message_gate_mix", &inkling2_message_gate_mix,
        py::arg("h"), py::arg("m"), py::arg("down_w"),
        py::arg("forget_w"), py::arg("gain_w"),
        py::arg("eps") = 1e-6f, py::arg("norm_w") = py::none());
    m.def("inkling2_static_sconv", &inkling2_static_sconv,
        py::arg("x"), py::arg("weight_c_k"),
        py::arg("conv_buf") = py::none(), py::arg("slots") = py::none(),
        py::arg("save_history") = false, py::arg("inv_scale") = 1.0f,
        py::arg("out_fp16") = false, py::arg("residual_add") = py::none());
    m.def("inkling2_local_kv_sconv_norm", &inkling2_local_kv_sconv_norm,
        py::arg("k"), py::arg("v"), py::arg("k_weight_c_k"), py::arg("v_weight_c_k"),
        py::arg("conv_k") = py::none(), py::arg("conv_v") = py::none(),
        py::arg("slots") = py::none(), py::arg("save_history") = false,
        py::arg("inv_scale") = 1.0f, py::arg("num_kv_heads") = 8,
        py::arg("head_dim") = 128, py::arg("qk_l2_clip") = 1.0f,
        py::arg("rms_eps") = 1e-6f);
    m.def("inkling2_qr_l2_clip", &inkling2_qr_l2_clip,
        py::arg("q"), py::arg("r"), py::arg("q_threshold"), py::arg("r_threshold"),
        py::arg("q_scale") = py::none(), py::arg("r_scale") = py::none(),
        py::arg("tau") = py::none());
    m.def("inkling2_message_gate_mix_qkv", &inkling2_message_gate_mix_qkv,
        py::arg("h_q"), py::arg("h_k"), py::arg("h_v"),
        py::arg("m_q"), py::arg("m_k"), py::arg("m_v"),
        py::arg("q_down_w"), py::arg("q_forget_w"), py::arg("q_gain_w"),
        py::arg("k_down_w"), py::arg("k_forget_w"), py::arg("k_gain_w"),
        py::arg("v_down_w"), py::arg("v_forget_w"), py::arg("v_gain_w"),
        py::arg("eps") = 1e-6f, py::arg("norm_w") = py::none());
    m.def("inkling2_dynamic_sconv", &inkling2_dynamic_sconv,
        py::arg("x"), py::arg("dyn_w"), py::arg("static_w_hdk"),
        py::arg("conv_buf") = py::none(), py::arg("slots") = py::none(),
        py::arg("save_history") = false, py::arg("inv_scale") = 1.0f,
        py::arg("out_fp16") = false);
    m.def("inkling2_small_linear_f32", &inkling2_small_linear_f32,
        py::arg("x"), py::arg("weight"));
    m.def("inkling2_l2_clip", &inkling2_l2_clip,
        py::arg("x"), py::arg("threshold"),
        py::arg("scale") = py::none(), py::arg("tau") = py::none());
    m.def("inkling2_markov_bias_argmax", &inkling2_markov_bias_argmax,
        py::arg("base_logits_step"), py::arg("latent"),
        py::arg("folded_w"), py::arg("folded_b"));
    m.def("inkling2_dspark_q4_quantize", &inkling2_dspark_q4_quantize,
        py::arg("weight"), py::arg("group_size") = 32, py::arg("clip") = true);
    m.def("inkling2_dspark_q4_dequant", &inkling2_dspark_q4_dequant,
        py::arg("qweight"), py::arg("scale_zero"), py::arg("group_size") = 32);
    m.def("inkling2_dspark_q4_linear", &inkling2_dspark_q4_linear,
        py::arg("x"), py::arg("qweight"), py::arg("scale_zero"),
        py::arg("group_size") = 32, py::arg("residual") = py::none());
    m.def("inkling2_dspark_q4_gate_up_silu", &inkling2_dspark_q4_gate_up_silu,
        py::arg("x"), py::arg("gate_q"), py::arg("gate_sz"),
        py::arg("up_q"), py::arg("up_sz"), py::arg("group_size") = 32);
    m.def("inkling2_dspark_mix_rmsnorm", &inkling2_dspark_mix_rmsnorm,
        py::arg("taps"), py::arg("alpha"), py::arg("weight"),
        py::arg("eps") = 1e-6f);
    m.def("inkling2_dspark_markov_rnn_step_i8", &inkling2_dspark_markov_rnn_step_i8,
        py::arg("prev_emb_or_w1"), py::arg("prev_tok"), py::arg("rnn_state"),
        py::arg("step_hidden"), py::arg("f_rnn"), py::arg("w_i8"),
        py::arg("w_scale"), py::arg("bias"));
    m.def("inkling2_markov_bias_argmax_i8", &inkling2_markov_bias_argmax_i8,
        py::arg("base_logits_step"), py::arg("latent"), py::arg("folded_w_i8"),
        py::arg("folded_w_scale"), py::arg("folded_b"));
    m.def("exl3_moe_grouped_prefill", &exl3_moe_grouped_prefill,
        py::arg("hidden_state"), py::arg("output_state"),
        py::arg("selected_experts"), py::arg("routing_weights"),
        py::arg("hidden_dim"), py::arg("intermediate_dim"), py::arg("routing_first"),
        py::arg("act_function"), py::arg("K_gate"), py::arg("K_up"), py::arg("K_down"),
        py::arg("gate_ptrs_trellis"), py::arg("gate_ptrs_suh"), py::arg("gate_ptrs_svh"),
        py::arg("up_ptrs_trellis"), py::arg("up_ptrs_suh"), py::arg("up_ptrs_svh"),
        py::arg("down_ptrs_trellis"), py::arg("down_ptrs_suh"), py::arg("down_ptrs_svh"),
        py::arg("gate_mcg"), py::arg("gate_mul1"), py::arg("up_mcg"), py::arg("up_mul1"),
        py::arg("down_mcg"), py::arg("down_mul1"),
        py::arg("act_limit"), py::arg("act_up_limit") = 0.0f);
    m.def("exl3_moe_grouped_decode_smallm", &exl3_moe_grouped_decode_smallm,
        py::arg("hidden_state"), py::arg("output_state"),
        py::arg("selected_experts"), py::arg("routing_weights"),
        py::arg("hidden_dim"), py::arg("intermediate_dim"), py::arg("routing_first"),
        py::arg("act_function"), py::arg("K_gate"), py::arg("K_up"), py::arg("K_down"),
        py::arg("gate_ptrs_trellis"), py::arg("gate_ptrs_suh"), py::arg("gate_ptrs_svh"),
        py::arg("up_ptrs_trellis"), py::arg("up_ptrs_suh"), py::arg("up_ptrs_svh"),
        py::arg("down_ptrs_trellis"), py::arg("down_ptrs_suh"), py::arg("down_ptrs_svh"),
        py::arg("gate_mcg"), py::arg("gate_mul1"), py::arg("up_mcg"), py::arg("up_mul1"),
        py::arg("down_mcg"), py::arg("down_mul1"),
        py::arg("act_limit"), py::arg("act_up_limit") = 0.0f);
    m.def("exl3_moe_grouped_decode_routed", &exl3_moe_grouped_decode_routed,
        py::arg("hidden_state"), py::arg("output_state"),
        py::arg("router_gate_t"), py::arg("router_bias"),
        py::arg("routed_scaling_factor"), py::arg("routing_act"), py::arg("top_k"),
        py::arg("hidden_dim"), py::arg("intermediate_dim"), py::arg("routing_first"),
        py::arg("act_function"), py::arg("K_gate"), py::arg("K_up"), py::arg("K_down"),
        py::arg("gate_ptrs_trellis"), py::arg("gate_ptrs_suh"), py::arg("gate_ptrs_svh"),
        py::arg("up_ptrs_trellis"), py::arg("up_ptrs_suh"), py::arg("up_ptrs_svh"),
        py::arg("down_ptrs_trellis"), py::arg("down_ptrs_suh"), py::arg("down_ptrs_svh"),
        py::arg("gate_mcg"), py::arg("gate_mul1"), py::arg("up_mcg"), py::arg("up_mul1"),
        py::arg("down_mcg"), py::arg("down_mul1"),
        py::arg("act_limit"), py::arg("act_up_limit") = 0.0f,
        py::arg("workspace") = py::none(),
        py::arg("out_selected_experts") = py::none(),
        py::arg("out_routing_weights") = py::none());
    m.def("turbo4_quant_cont", &turbo4_quant_cont,
        py::arg("in"), py::arg("out"), py::arg("out_scales"),
        py::arg("qjl_out") = py::none(), py::arg("qjl_scales") = py::none(),
        py::arg("ls_steps") = 1);
    m.def("turbo4_dequant_cont", &turbo4_dequant_cont,
        py::arg("in"), py::arg("in_scales"), py::arg("out"),
        py::arg("qjl_in") = py::none(), py::arg("qjl_scales") = py::none());
    m.def("turbo4_quant_paged", &turbo4_quant_paged,
        py::arg("k_in"), py::arg("k_out"), py::arg("k_out_scales"),
        py::arg("v_in"), py::arg("v_out"), py::arg("v_out_scales"),
        py::arg("cache_seqlens"), py::arg("block_table"),
        py::arg("page_size"), py::arg("seq_len"), py::arg("in_contiguous"),
        py::arg("k_qjl_out") = py::none(), py::arg("k_qjl_scales") = py::none(),
        py::arg("ls_steps") = 1);
    m.def("turbo4_dequant_paged", &turbo4_dequant_paged,
        py::arg("k_in"), py::arg("k_in_scales"), py::arg("k_out"),
        py::arg("v_in"), py::arg("v_in_scales"), py::arg("v_out"),
        py::arg("cache_seqlens"), py::arg("block_table"),
        py::arg("page_size"), py::arg("sliding_window") = -1,
        py::arg("k_qjl_in") = py::none(), py::arg("k_qjl_scales") = py::none());
    m.def("turbo4_dequant_paged_window", &turbo4_dequant_paged_window,
        py::arg("k_in"), py::arg("k_in_scales"), py::arg("k_out"),
        py::arg("v_in"), py::arg("v_in_scales"), py::arg("v_out"),
        py::arg("cache_seqlens"), py::arg("block_table"),
        py::arg("page_size"), py::arg("bonus_len") = 0,
        py::arg("k_qjl_in") = py::none(), py::arg("k_qjl_scales") = py::none());
    m.def("inkling2_reconstruct_had_multi", &inkling2_reconstruct_had_multi,
        py::arg("trellises"), py::arg("suhs"), py::arg("svhs"),
        py::arg("K"), py::arg("mcg"), py::arg("mul1"));
    m.def("inkling2_hgemm_f32_wmma", &inkling2_hgemm_f32_wmma,
        py::arg("a"), py::arg("b"), py::arg("c"));
    m.def("inkling2_mul_sigmoid_strided_", &inkling2_mul_sigmoid_strided_,
        py::arg("x"), py::arg("gate"));
    m.def("inkling2_swa_ring_prefill_wmma", &inkling2_swa_ring_prefill_wmma,
        py::arg("q"), py::arg("k_new"), py::arg("v_new"),
        py::arg("k_ring"), py::arg("v_ring"),
        py::arg("rel_logits"), py::arg("rel_q"), py::arg("rel_proj_t"),
        py::arg("sinks"), py::arg("slots"), py::arg("cache_seqlens"),
        py::arg("scale"), py::arg("window_left"), py::arg("rel_extent"),
        py::arg("cache_seqlen_offset") = 0);
    m.def("inkling2_paged_global_prefill_wmma", &inkling2_paged_global_prefill_wmma,
        py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
        py::arg("block_table"), py::arg("cache_seqlens"), py::arg("kv_append_len"),
        py::arg("rel_logits"), py::arg("rel_q"), py::arg("rel_proj_t"),
        py::arg("sinks"), py::arg("k_scales"), py::arg("v_scales"),
        py::arg("codebook"), py::arg("k_qjl"), py::arg("k_qjl_scales"),
        py::arg("page_indices"), py::arg("kv_mode"), py::arg("page_size"),
        py::arg("scale"), py::arg("rel_extent"),
        py::arg("poly_c0") = 0.0f, py::arg("poly_c1") = 0.0f,
        py::arg("num_splits_override") = 0, py::arg("q_pos_offset") = 0,
        py::arg("total_q_len") = 0);
    m.def("inkling2_update_page_k_summary", &inkling2_update_page_k_summary,
        py::arg("k_new"), py::arg("block_table"), py::arg("cache_seqlens"),
        py::arg("k_min_i8"), py::arg("k_max_i8"), py::arg("k_sum_scale"),
        py::arg("page_size"));
    m.def("inkling2_select_sparse_pages", &inkling2_select_sparse_pages,
        py::arg("q"), py::arg("k_min_i8"), py::arg("k_max_i8"), py::arg("k_sum_scale"),
        py::arg("block_table"), py::arg("cache_seqlens"), py::arg("kv_append_len"),
        py::arg("page_size"), py::arg("block_m"),
        py::arg("sink_pages"), py::arg("recent_pages"), py::arg("topk_pages"));
    m.def("inkling2_dspark_q4_qkv_split", &inkling2_dspark_q4_qkv_split,
        py::arg("x"), py::arg("qkv_q"), py::arg("qkv_sz"),
        py::arg("q_dim"), py::arg("kv_dim"), py::arg("group_size") = 64);
    m.def("inkling2_dspark_q4_kv_split", &inkling2_dspark_q4_kv_split,
        py::arg("x"), py::arg("kv_q"), py::arg("kv_sz"),
        py::arg("kv_dim"), py::arg("group_size") = 64);
    m.def("inkling2_dspark_ring_kv_update", &inkling2_dspark_ring_kv_update,
        py::arg("k_new"), py::arg("v_new"),
        py::arg("k_ring"), py::arg("v_ring"), py::arg("cache_seqlens"));
    m.def("inkling2_dspark_swa_block_attn", &inkling2_dspark_swa_block_attn,
        py::arg("q"), py::arg("k_ring"), py::arg("v_ring"),
        py::arg("k_blk"), py::arg("v_blk"), py::arg("cache_seqlens"),
        py::arg("sliding_window"), py::arg("sm_scale"));
    m.def("inkling2_dspark_markov_sample_i8", &inkling2_dspark_markov_sample_i8,
        py::arg("anchor_ids"), py::arg("sample_hidden"), py::arg("base_logits"),
        py::arg("f_rnn"), py::arg("markov_w1"),
        py::arg("rnn_w_i8"), py::arg("rnn_w_scale"), py::arg("rnn_bias"),
        py::arg("folded_w_i8"), py::arg("folded_w_scale"), py::arg("folded_b"),
        py::arg("block_len"), py::arg("softcap") = 30.0f);
    m.def("inkling2_dspark_markov_branch_rollout_i8", &inkling2_dspark_markov_branch_rollout_i8,
        py::arg("branch_init_toks"), py::arg("branch_init_states"),
        py::arg("branch_start_steps"), py::arg("branch_ext_lens"),
        py::arg("sample_hidden"), py::arg("base_logits"),
        py::arg("f_rnn"), py::arg("markov_w1"),
        py::arg("rnn_w_i8"), py::arg("rnn_w_scale"), py::arg("rnn_bias"),
        py::arg("folded_w_i8"), py::arg("folded_w_scale"), py::arg("folded_b"),
        py::arg("softcap") = 30.0f);
    py::class_<Inkling2DecodeRunner>(m, "Inkling2DecodeRunner")
        .def(py::init<
            int, int, int, int, int, int, int, int, int, int,
            int, int, int, int,
            float, float, float, int, float, float,
            const std::vector<int>&,
            const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&>())
        .def("register_layer", &Inkling2DecodeRunner::register_layer)
        .def("bind_visit_cache", &Inkling2DecodeRunner::bind_visit_cache,
            py::arg("visit_idx"),
            py::arg("conv_k"), py::arg("conv_v"), py::arg("conv_attn"), py::arg("conv_mlp"),
            py::arg("k_ring"), py::arg("v_ring"),
            py::arg("kv_mode"), py::arg("page_size"), py::arg("poly_c0"), py::arg("poly_c1"),
            py::arg("k_cache"), py::arg("v_cache"),
            py::arg("k_scales"), py::arg("v_scales"),
            py::arg("codebook"), py::arg("k_qjl"), py::arg("k_qjl_scales"),
            py::arg("k_min_i8") = py::none(),
            py::arg("k_max_i8") = py::none(),
            py::arg("k_sum_scale") = py::none())
        .def("clear_graphs", &Inkling2DecodeRunner::clear_graphs)
        .def("clear_cache_bindings", &Inkling2DecodeRunner::clear_cache_bindings)
        .def("forward", &Inkling2DecodeRunner::forward,
            py::arg("x_in"), py::arg("slots"), py::arg("cache_seqlens"), py::arg("block_table"),
            py::arg("save_history"), py::arg("export_mask"), py::arg("use_graph"),
            py::arg("tree_depths") = py::none(),
            py::arg("tree_attn_mask") = py::none(),
            py::arg("tree_sconv_parents") = py::none(),
            py::arg("save_tree_staging") = false)
        .def("commit_tree_path", &Inkling2DecodeRunner::commit_tree_path,
            py::arg("slots"), py::arg("cache_seqlens"), py::arg("block_table"), py::arg("accepted_nodes"))
        .def("stats", &Inkling2DecodeRunner::stats);
#endif
    m.def("exl3_gemm_num_kernel_shapes", &exl3_gemm_num_kernel_shapes, "exl3_gemm_num_kernel_shapes");
    m.def("exl3_gemm_shape_compat", &exl3_gemm_shape_compat, "exl3_gemm_shape_compat");
    m.def("g_get_cc", &g_get_cc, "g_get_cc");
    m.def("g_get_num_sms", &g_get_num_sms, "g_get_num_sms");
    m.def("exl3_gemv_int8_max_k", &exl3_gemv_int8_max_k, "exl3_gemv_int8_max_k");
    m.def("exl3_moe_cpu_make_layer",
          [](const std::vector<at::Tensor>& gt, const std::vector<at::Tensor>& gs, const std::vector<at::Tensor>& gv,
             const std::vector<at::Tensor>& ut, const std::vector<at::Tensor>& us, const std::vector<at::Tensor>& uv,
             const std::vector<at::Tensor>& dt, const std::vector<at::Tensor>& ds, const std::vector<at::Tensor>& dv,
             const std::vector<at::Tensor>& gb, const std::vector<at::Tensor>& ub, const std::vector<at::Tensor>& db,
             int64_t activation, double act_limit, int64_t swizzled, double act_up_limit) {
              return exl3_moe_cpu_make_layer(gt, gs, gv, ut, us, uv, dt, ds, dv, gb, ub, db,
                                             activation, act_limit, swizzled, act_up_limit);
          },
          py::arg("gate_trellis"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_trellis"), py::arg("up_suh"), py::arg("up_svh"),
          py::arg("down_trellis"), py::arg("down_suh"), py::arg("down_svh"),
          py::arg("gate_bias"), py::arg("up_bias"), py::arg("down_bias"),
          py::arg("activation"), py::arg("act_limit"), py::arg("swizzled"),
          py::arg("act_up_limit") = 0.0);
    m.def("exl3_moe_cpu_free_layer", &exl3_moe_cpu_free_layer, "exl3_moe_cpu_free_layer");
    m.def("exl3_moe_cpu_forward", &exl3_moe_cpu_forward, "exl3_moe_cpu_forward",
          py::call_guard<py::gil_scoped_release>());
    m.def("exl3_moe_cpu_has_avx2", &exl3_moe_cpu_has_avx2, "exl3_moe_cpu_has_avx2");
    m.def("exl3_moe_flag_write", &exl3_moe_flag_write, "exl3_moe_flag_write");
    m.def("exl3_moe_flag_wait", &exl3_moe_flag_wait, "exl3_moe_flag_wait");
    m.def("exl3_moe_cpu_set_memops", &exl3_moe_cpu_set_memops, "exl3_moe_cpu_set_memops");
    m.def("exl3_moe_cpu_set_prof", &exl3_moe_cpu_set_prof, "exl3_moe_cpu_set_prof");
    m.def("exl3_moe_cpu_worker_run", &exl3_moe_cpu_worker_run, "exl3_moe_cpu_worker_run",
          py::call_guard<py::gil_scoped_release>());
    m.def("exl3_moe_cpu_has_avx512_vnni", &exl3_moe_cpu_has_avx512_vnni, "exl3_moe_cpu_has_avx512_vnni");
    m.def("exl3_moe_cpu_has_avx512_vbmi", &exl3_moe_cpu_has_avx512_vbmi, "exl3_moe_cpu_has_avx512_vbmi");
    m.def("exl3_mgemm", &exl3_mgemm, "exl3_mgemm");
    m.def("hgemm", &hgemm, "hgemm");
    m.def("rope", &rope, "rope");
    m.def("gen_mrope_pos_ids", &gen_mrope_pos_ids, "gen_mrope_pos_ids");
    m.def("silu_mul", &silu_mul, "silu_mul");
    m.def("silu_oai_mul", &silu_oai_mul, "silu_oai_mul");
    m.def("silu_softcap_mul", &silu_softcap_mul, "silu_softcap_mul");
    m.def("gelu_mul", &gelu_mul, "gelu_mul");
    m.def("relu2_mul", &relu2_mul, "relu2_mul");
    m.def("relu_mul", &relu_mul, "relu_mul");
    m.def("xielu", &xielu, "xielu");
    m.def("add_sigmoid_gate", &add_sigmoid_gate, "add_sigmoid_gate");
    m.def("mul_sigmoid_", &mul_sigmoid_, "mul_sigmoid_");
    m.def("deinterleave_qg", &deinterleave_qg, "deinterleave_qg");
    m.def("mul_sigmoid_broadcast_", &mul_sigmoid_broadcast_, "mul_sigmoid_broadcast_");
    m.def("mul_softplus_broadcast_", &mul_softplus_broadcast_, "mul_softplus_broadcast_");
    m.def("add_sigmoid_gate_proj", &add_sigmoid_gate_proj, "add_sigmoid_gate_proj");
    m.def("add", &add, "add");

    m.def("gated_delta_net_fused_op", &gated_delta_net_fused_op, "gated_delta_net_fused_op");
    m.def("gated_delta_net_fused_op_2", &gated_delta_net_fused_op_2, "gated_delta_net_fused_op_2");
    m.def("cuda_recurrent_gated_delta_rule", &cuda_recurrent_gated_delta_rule, "cuda_recurrent_gated_delta_rule");
    m.def("mamba2_dt_op", &mamba2_dt_op, "mamba2_dt_op");
    m.def("cuda_recurrent_mamba2", &cuda_recurrent_mamba2, "cuda_recurrent_mamba2");
    m.def("cuda_causal_conv1d_update", &cuda_causal_conv1d_update, "cuda_causal_conv1d_update");
    m.def("gdn_ba_gemv", &gdn_ba_gemv, "gdn_ba_gemv");

    py::class_<ConvRewindJob>(m, "ConvRewindJob")
        .def(py::init<uintptr_t, uintptr_t, int, int, int>());
    py::class_<StateRewindJob>(m, "StateRewindJob")
        .def(py::init<uintptr_t, uintptr_t, int64_t>());
    m.def("batched_conv_rewind", &batched_conv_rewind, py::arg("jobs"), py::arg("device_index"));
    m.def("batched_state_rewind", &batched_state_rewind, py::arg("jobs"), py::arg("device_index"));

    m.def("argmax_sample", &argmax_sample, "argmax_sample");
    m.def("gumbel_sample", &gumbel_sample, "gumbel_sample");
    m.def("gumbel_noise_f16", &gumbel_noise_f16, "gumbel_noise_f16");
    m.def("gumbel_noise_f32", &gumbel_noise_f32, "gumbel_noise_f32");
    m.def("gumbel_noise_log", &gumbel_noise_log, "gumbel_noise_log");
    m.def("fused_sampler", &fused_sampler, "fused_sampler");
    m.def("apply_logit_bitmask", &apply_logit_bitmask, "apply_logit_bitmask");
    m.attr("FUSED_SAMPLER_MAX_BLOCKS") = FUSED_SAMPLER_MAX_BLOCKS;
    m.attr("FUSED_SAMPLER_HIST_STRIDE") = FUSED_SAMPLER_HIST_STRIDE;
    m.def("apply_rep_pens", &apply_rep_pens, "apply_rep_pens");
    m.def("apply_pres_freq_pens", &apply_pres_freq_pens, "apply_pres_freq_pens");
    m.def("adaptivep_gumbel_noise_f32", &adaptivep_gumbel_noise_f32, "adaptivep_gumbel_noise_f32");

    m.def("cache_rotate", &cache_rotate, "cache_rotate");
    m.def("dspark_write_rows", &dspark_write_rows, "dspark_write_rows");
    m.def("paged_kv_cache_update", &paged_kv_cache_update, "paged_kv_cache_update");

    m.def("partial_strings_match", &partial_strings_match, "partial_strings_match");
    m.def("count_match_tensor", &count_match_tensor, "count_match_tensor");

    m.def("quant_cache_cont", &quant_cache_cont, "quant_cache_cont");
    m.def("dequant_cache_cont", &dequant_cache_cont, "dequant_cache_cont");
    m.def("quant_cache_paged", &quant_cache_paged, "quant_cache_paged");
    m.def("dequant_cache_paged", &dequant_cache_paged, "dequant_cache_paged");
    m.def("dequant_cache_paged_window", &dequant_cache_paged_window, "dequant_cache_paged_window");

    m.def("count_inf_nan", &count_inf_nan, "count_inf_nan");
    m.def("histogram", &histogram, "histogram");

    m.def("blocksparse_mlp_routing", &blocksparse_mlp_routing, "blocksparse_mlp_routing");
    m.def("exl3_moe_max_concurrency", &exl3_moe_max_concurrency, "exl3_moe_max_concurrency");
    m.def("exl3_moe",
          [](const at::Tensor& hidden_state, const at::Tensor& output_state,
             const at::Tensor& expert_count, const at::Tensor& token_sorted, const at::Tensor& weight_sorted,
             const at::Tensor& temp_state_g, const at::Tensor& temp_state_u,
             const at::Tensor& temp_intermediate_g, const at::Tensor& temp_intermediate_u,
             int act_function, int K_gate, int K_up, int K_down,
             const at::Tensor& gate_ptrs_trellis, const at::Tensor& gate_ptrs_suh, const at::Tensor& gate_ptrs_svh,
             const at::Tensor& up_ptrs_trellis, const at::Tensor& up_ptrs_suh, const at::Tensor& up_ptrs_svh,
             const at::Tensor& down_ptrs_trellis, const at::Tensor& down_ptrs_suh, const at::Tensor& down_ptrs_svh,
             bool gate_mcg, bool gate_mul1, bool up_mcg, bool up_mul1, bool down_mcg, bool down_mul1,
             float act_limit, int num_active, float act_up_limit) {
              exl3_moe(hidden_state, output_state, expert_count, token_sorted, weight_sorted,
                       temp_state_g, temp_state_u, temp_intermediate_g, temp_intermediate_u,
                       act_function, K_gate, K_up, K_down,
                       gate_ptrs_trellis, gate_ptrs_suh, gate_ptrs_svh,
                       up_ptrs_trellis, up_ptrs_suh, up_ptrs_svh,
                       down_ptrs_trellis, down_ptrs_suh, down_ptrs_svh,
                       gate_mcg, gate_mul1, up_mcg, up_mul1, down_mcg, down_mul1,
                       act_limit, num_active, act_up_limit);
          },
          py::arg("hidden_state"), py::arg("output_state"),
          py::arg("expert_count"), py::arg("token_sorted"), py::arg("weight_sorted"),
          py::arg("temp_state_g"), py::arg("temp_state_u"),
          py::arg("temp_intermediate_g"), py::arg("temp_intermediate_u"),
          py::arg("act_function"), py::arg("K_gate"), py::arg("K_up"), py::arg("K_down"),
          py::arg("gate_ptrs_trellis"), py::arg("gate_ptrs_suh"), py::arg("gate_ptrs_svh"),
          py::arg("up_ptrs_trellis"), py::arg("up_ptrs_suh"), py::arg("up_ptrs_svh"),
          py::arg("down_ptrs_trellis"), py::arg("down_ptrs_suh"), py::arg("down_ptrs_svh"),
          py::arg("gate_mcg"), py::arg("gate_mul1"), py::arg("up_mcg"), py::arg("up_mul1"),
          py::arg("down_mcg"), py::arg("down_mul1"),
          py::arg("act_limit"), py::arg("num_active"), py::arg("act_up_limit") = 0.0f);

    m.def("bighead_attn", &bighead_attn, "bighead_attn");
    m.def("bighead_attn_paged", &bighead_attn_paged, "bighead_attn_paged");
    m.def("bighead_attn_workspace_size", &bighead_attn_workspace_size, "bighead_attn_workspace_size");

    #include "libtorch/linear_bc.h"
    #include "libtorch/gated_delta_net_bc.h"
    #include "libtorch/attention_bc.h"
    #include "libtorch/mla_attention_bc.h"
    #include "libtorch/gated_rmsnorm_bc.h"
    #include "libtorch/mlp_bc.h"
    #include "libtorch/blocksparse_mlp_bc.h"
    #include "libtorch/dsv4_compressor_bc.h"
    #include "libtorch/dsv4_attn_bc.h"
    #include "sam_bc.h"
}
