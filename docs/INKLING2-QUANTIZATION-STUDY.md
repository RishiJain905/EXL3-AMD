# Inkling-2-Mini EXL3 Quantization & Runtime Study (RX 7800 XT / gfx1101)

Living technical record of the EXL3-AMD implementation, 3-profile EXL3 quantization study, KLD fidelity measurements, DSpark speculative decoding, 120K–256K long-context KV quantization (Q8/Q6/Q4/AsterKV-5), and AVX-512 VBMI RAM MoE offload evaluation for **Thinking Machines Lab's Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`).

## Hardware & Environment

- **GPU:** AMD Radeon RX 7800 XT (`gfx1101`, 15.80 GiB VRAM, 64 KB LDS)
- **CPU / Host RAM:** AMD Ryzen 7 7700X (8C/16T, AVX-512F + AVX-512 VNNI + AVX-512 VBMI + AVX-512 BF16), 31.12 GiB host RAM (23 GiB WSL `EXL3-Runtime`)
- **Native extension (promoted):** `.runtime/gpu-tuning/inkling2-opt-v3/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so`
  - SHA-256: `e9f60fbfbd1b3e12c398b7447c872b78e09622b2360aee948d65d90ab61bc849`
  - Previous promoted extensions (preserved on disk for rollback):
    - `.runtime/gpu-tuning/inkling2-opt-v2/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` (`29f066a6fa3c902358065f59596249aba60236d767dcfc043ae9b5b5fe890060`)
    - `.runtime/gpu-tuning/inkling2-opt-v1/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` (`edb96010cf4f56077a57e7d33f5b4e11f1306bfad56c18e96ef47893c9a91c58`)
    - `.runtime/gpu-tuning/inkling2-softcap-v1/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` (`60cfe4cda95444a2325b4b848c2816fc42892c06fd7078d4a9664b8c197854cc`)
  - Base Inkling-2 support (`inkling2-softcap-v1`): `silu_softcap_mul` (ABI `quantlab_exl3_softcap_swiglu_abi = 1`), `MOE_ACT_SILU_SOFTCAP` in fused GPU `exl3_moe` + `BC_BlockSparseMLP` graphs + AVX-512 VBMI CPU `moe_mul1.cpp`, 64 KB LDS `cudaLaunchKernel` fix in `exl3_moe_rdna.hip`, per-shape SMEM clamp in `coop_autotune` / `exl3_gemm_rdna`, and WSL non-cooperative MoE fallback.
  - Promoted runtime & kernel optimizations (`inkling2-opt-v1`, carried forward into `v2`):
    - **Host-driven overlapped CPU-MoE handoff & visit-prioritized offload:** replaces WSL2/WDDM GPU-flag spin/wait (`9–16 ms/layer`) with pooled CUDA-event host handoff (`EXL3_MOE_HOST_HANDOFF=0` to disable), host-side empty-job skip, physical-core-aware default thread cap (`max(1, phys_cores - 1) = 6`), Linux `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE_PRIVATE`, AVX2/FMA vectorized CPU softcap SwiGLU (`case 4`), and visit-count + byte-size prioritized `moe_cpu_offload` layer placement (`L23, L22, ...`; `EXL3_MOE_CPU_OFFLOAD_ORDER=sequential` to revert).
    - **Fused Inkling-2 HIP ops (`quantlab_exl3_inkling2_ops_abi = 1`):** 7 fused ops, fused trailing RMSNorm, removed duplicate FP32 controller weights (~57 MB saved), lazy post-deferred-load `qkv_input_norm_w`, and zero-copy Triton local SWA ring attention in DSpark (`EXL3_INKLING2_FUSED_OPS=0` to disable).
    - **K=8 packed projections (`quantlab_exl3_smallm_k8_abi = 1`) & sharded multi-token `mgemv`:** byte-aligned `dq8_aligned_8bits<cb>` across `smallm`/`packed_mid`/`packed_prefill`/`head_repacked` (`EXL3_HEAD_TILED` kept OFF by default); position-preserving sharded multi-token `exl3_mgemv` (`EXL3_ROCM_SHARDED_MGEMV=0` to disable).
    - **Triton Inkling-2 attention optimizations:** log2 softmax (`tl.exp2`), split-KV FlashDecoding for SWA ring decode, tuned SWA prefill `(32,32,4,1)`, and staged quantized global prefill (`EXL3_INKLING2_ATTN_OPT=0`, `EXL3_QC_STAGING=0` to disable).
  - **Promoted `inkling2-opt-v2` kernel & runtime upgrades (active by default with diagnostic overrides):**
    - **Grouped EXL3 MoE prefill & small-M decode (`quantlab_exl3_grouped_moe_abi = 1`):** RDNA3 WMMA grouped prefill kernel (`exl3_moe_grouped_prefill`, 1-pass sorted token grouping + fused gate/up softcap SwiGLU + weighted scatter-add, **7.22×** on `K=4, M=1024`) and Wave32 grouped small-M decode kernel (`exl3_moe_grouped_decode_smallm`, **1.70×–1.81×** on DSpark `M=6..8` verify) (`EXL3_MOE_GROUPED_PREFILL=0`, `EXL3_MOE_GROUPED_DECODE=0` to disable).
    - **Inkling-2 prefill & decode macro-fusions (`quantlab_exl3_inkling2_msg_gate_fast_abi = 1`, `quantlab_exl3_inkling2_macro_fusions_abi = 1`):** fast `message_gate_mix` (**3.20×** prefill), fused `message_gate_mix_qkv`, `local_kv_sconv_norm`, `qr_l2_clip`, `static_sconv(..., residual_add)`, batched `attn_sink_proj` (**4.91×**), and Triton `num_stages=2` tuning (`EXL3_INKLING2_MSG_GATE_FAST=0`, `EXL3_INKLING2_MACRO_FUSIONS=0` to disable).
    - **DSpark Q4A + INT8 compaction (`quantlab_exl3_inkling2_dspark_ops_abi = 1`):** fused Q4A (`g=64`) DSpark linear & gate/up+SiLU (**2.02×** DRAM-resident 3-layer `M=8`), per-row INT8 `_folded_w` + `markov_bias_argmax_i8` (**2.37×**, `623 GB/s`), fused `markov_rnn_step_i8`, zero-copy pinned `markov_w1`, `DSPARK_RING_SIZE=1024`, reclaiming **`518.5 MiB`** permanent GPU VRAM (`720.4 → 201.9 MiB` non-KV DSpark) (`EXL3_DSPARK_COMPACT=0` to disable; `EXL3_DSPARK_Q4_GROUP=32|64`).
    - **ROCm allocator fragmentation guard:** `scripts/launch_runtime.py` defaults `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when unset by the caller, cutting 256K HIP caching-allocator fragmentation from `505 → 36 MiB`.
  - **Promoted `inkling2-opt-v3` kernel & runtime upgrades (active by default with diagnostic overrides):**
    - **C++ 48-Visit Decode Runner + Zero-Spill WMMA Split-KV + Static HIP Graph (`quantlab_exl3_inkling2_decode_runner_abi = 1`):** executes all 48 Inkling-2 visits natively in C++ (`11.86 MB` arena + MoE workspace) with static HIP Graph replay (`EXL3_INKLING2_DECODE_RUNNER=0` / `EXL3_INKLING2_DECODE_GRAPH=0` to disable), lifting pure-GPU `M=1` target-only decode by **+23.6% to +24.4%** (`54.1 → 66.9 tok/s` Profile B, `53.7 → 66.8 tok/s` Profile A) with **10/10 bit-exact** graph vs eager parity.
    - **MoE Prefill v3 + Zero-Alloc Routed Decode v4 (`quantlab_exl3_grouped_moe_v3_abi = 1`, `quantlab_exl3_grouped_moe_decode_v4_abi = 1`):** zero-spill `s128`/`f64` grouped prefill (`+6–13%` standalone; `EXL3_ROCM_GROUPED_MOE_PREFILL_V3=0` to disable) and graph-capturable routed split-K/fused decode v4 (`1.27×` @ `M=1` up to `2.46×` @ `M=12`; `EXL3_MOE_DECODE_V4=0` to disable).
    - **TurboQuant-4 (`turbo4`, 4.5 bpe) & TurboQuant-4 + QJL (`turbo4_qjl`, 5.25 bpe) KV Cache + Serving Prefix Cache (`quantlab_exl3_turbo4_kv_abi = 1`):** H32 Walsh-Hadamard + Lloyd-Max 4-bit KV quantization (`2.88×` faster dequant than `aster5`, beats `q4` on every metric at identical 4.5 bpe; `turbo4_qjl` beats `aster5` on attention L1 at lower VRAM) plus Inkling-2 multi-turn serving prefix cache with recurrent SWA/sconv/DSpark state checkpointing (`EXL3_TURBO4_HIP=0` to force Triton fallback).
    - **Inkling-2 Fused QKV/WO-UD v3 & Ring-Safe Large Chunks (`quantlab_exl3_inkling2_qkv_v3_abi = 1`, `quantlab_exl3_inkling2_attn_wmma_abi = 1`):** fused QKV + `wo_ud` prefill (`+5.9%` combined with `moe_v3` at 16K `chunk=1024`; `EXL3_INKLING2_FUSED_QKV=0` to disable) and ring-safe `chunk=2048` (`1,742.6 tok/s` @ 120K `turbo4`). Opt-in sparse global prefill (`EXL3_INKLING2_SPARSE_PREFILL=1`) and dense HIP WMMA prefill (`EXL3_INKLING2_HIP_ATTN=1`) stay **off** by default.
    - **DSpark v3 Fused Ops + Opt-In Native Draft Tree (`quantlab_exl3_inkling2_dspark_v3_abi = 1`):** fused `q4_qkv_split` (`1.42×`), `ring_kv_update` (`4.20×`), `markov_branch_rollout_i8` (`2.07×`), plus opt-in single-forward `DSparkDraftTree` (`EXL3_DSPARK_TREE=1`, `EXL3_DSPARK_TREE_NODES=8|10|12`, kept off by default as `linear_v3_n5` wins aggregate `78.04` vs `75.26 tok/s`; `EXL3_DSPARK_V3_OPS=0` to disable v3 ops).
- **Storage layout (`D:\LOCAL-MODELS`):**
  - Source checkpoint (official mixed NVFP4/MXFP8/BF16 + `mtp.safetensors`): `D:\LOCAL-MODELS\Inkling-2-Mini-source` (18.78 GiB)
  - Dequantized sharded BF16: `D:\LOCAL-MODELS\Inkling-2-Mini-BF16` (48.56 GiB, 24 layer shards + base + `mtp.safetensors`)
  - Profile A (Balanced High-Fidelity Looped Core): `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-A-Balanced`
  - Profile B (Pure-GPU 256K Speed-First): `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Speed256K`
  - Profile C (Maximum Intelligence / Near-Lossless): `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-C-MaxQual`

## Architecture & Sensitivity Notes

- **24 physical decoder layers -> 48 logical visits** (`L0–5` once, `L6–17` three times, `L18–23` once), 128 routed experts (top-8, `route_scale=8.0`), softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`), block attention residuals (`6 layers/block`), rank-64 cross-pass message controllers (`L6–17`), static & dynamic short causal convolutions (`kernel=4`), L2-clip + log-scaling, data-dependent relative position bias (`rel_extent=1024`), and per-token sinks.
- **Native training precision (Thinking Machines Lab):**
  - Layers `0–19` experts: natively trained and deployed in **NVFP4**.
  - Layers `20–23` experts: natively trained and deployed in **MXFP8** (high quantization sensitivity).
- **Sensitivity protection invariant across ALL 3 EXL3 profiles:**
  - **100% unquantized (BF16 / FP32):** all 24 MoE routers (`mlp.gate.weight` + `mlp.gate.bias`), all 12×4 rank-64 loop controllers, all `attn_res` & cross-pass message queries, all static/dynamic short convolutions, all attention sinks, `rel_logits_proj`, token embeddings (CPU-resident, 0 VRAM), and the entire 3-layer BF16 DSpark drafter (`mtp.safetensors`, 0.59 GiB).
  - **3-pass loop-aware Hessian capture:** `convert_inkling2_exl3.py` replays passes 0 & 1 and accumulates Hessians across all 3 passes simultaneously for layers `6–17` with `activate_all_experts=True`.
  - **Calibration corpus:** `24 rows × 512 tokens` = 12,288 tokens on 1× layers (**36,864 tokens** on 3× looped layers), covering Python/C++/TypeScript/SQL coding, math proofs, systems architecture, JSON tool-calling, technical docs, and Inkling-2 chat templates.

## Pre-Quantization Hardware Verification (Completed)

- **HIP & CPU MoE kernel parity:** `silu_softcap_mul` max err `0.00000` (FP32) / `0.00195` (FP16); GPU fused `exl3_moe(act=3)` vs CPU AVX-512 VBMI `exl3_moe_cpu(act=4)` `mean_diff = 0.00001`, `max_diff = 0.00008`.
- **Triton Inkling2 attention parity:** uncached, SWA ring (`window=1024`), and paged global (`FP16/Q8/Q6/Q4/AsterKV-5`) validated against exact PyTorch FP32 reference.
- **Full 48-visit BF16 model parity** vs exact HF `modeling_inkling2_loop.py` equations:
  - Final logits cosine similarity: **`0.999989`**, **5/5 top logits in exact order** (`<|message_model|>`).
  - DSpark target taps `[5, 23, 41, 48]`: `cos = 0.999992 / 0.999786 / 0.999535 / 0.998229`.
- **DSpark drafter (`mtp.safetensors`) BF16 smoke check:** 7/7 coherent proposed tokens on first try (`<|message_model|><|content_thinking|>The user asks: What is`).

## KV Cache Budget (Only 8 Global Layers + 1 Global DSpark Layer)

| Context | SWA Rings (40L target + 2L draft) | Q8 KV (8L + 1L) | Q6 KV (8L + 1L) | AsterKV-5 / TurboQuant (8L + 1L) | Q4 KV (8L + 1L) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 0.34 GiB | 0.16 GiB | 0.12 GiB | 0.10 GiB | 0.08 GiB |
| **120K (122,880)** | 0.34 GiB | 2.40 GiB | 1.92 GiB | 1.60 GiB | 1.28 GiB |
| **256K (262,144)** | 0.34 GiB | 5.12 GiB | 4.10 GiB | 3.41 GiB | 2.73 GiB |

## Three EXL3 Quantization Profiles

| Parameter | Profile A (`Balanced`) | Profile B (`Speed256K`) | Profile C (`MaxQual`) |
| --- | --- | --- | --- |
| Output directory | `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-A-Balanced` | `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Speed256K` | `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-C-MaxQual` |
| Work directory | `D:\LOCAL-MODELS\Inkling-2-Mini-work-A` | `D:\LOCAL-MODELS\Inkling-2-Mini-work-B` (reuses `L0–5` from A) | `D:\LOCAL-MODELS\Inkling-2-Mini-work-C` |
| Codebook | `mul1` | `mul1` | `mul1` |
| Attention (24 layers) | **8 bpw `mul1`** (0.61 GiB) | **8 bpw `mul1`** (0.61 GiB) | **16-bit FP16** (1.22 GiB) |
| `lm_head` | **8 bpw `mul1`** (0.44 GiB) | **8 bpw `mul1`** (0.44 GiB) | **8 bpw `mul1`** (0.44 GiB) |
| Pre-loop `L0–5` experts (1×, NVFP4) | **3 bpw** (2.14 GiB) | **3 bpw** (2.14 GiB, reused from A) | **4 bpw** (2.85 GiB) |
| **Looped core `L6–11` experts (3×, NVFP4)** | **4 bpw** (2.85 GiB) | **3 bpw** (2.14 GiB) | **4 bpw** (2.85 GiB) |
| **Looped core `L12–17` experts (3×, NVFP4)** | **4 bpw** (2.85 GiB) | **4 bpw** (2.85 GiB) | **4 bpw** (2.85 GiB) |
| Post-loop `L18–19` experts (1×, NVFP4) | **3 bpw** (0.71 GiB) | **3 bpw** (0.71 GiB) | **4 bpw** (0.95 GiB) |
| **MXFP8 tail `L20–23` experts (1×, MXFP8)** | **5 bpw** (2.37 GiB) | **5 bpw** (2.37 GiB) | **6 bpw** (2.85 GiB) |
| Routers / controllers / sconv / DSpark | 100% BF16/FP32 (0.67 GiB) | 100% BF16/FP32 (0.67 GiB) | 100% BF16/FP32 (0.67 GiB) |
| Est. GPU weights (incl. DSpark, excl. CPU embed) | **~12.64 GiB** | **~11.93 GiB** | **~14.68 GiB** |
| Build status | **`DONE`** | **`DONE`** | `QUEUED` |

## Reference Unsloth GGUF KLD Table (for Comparison)

| Unsloth GGUF | Size (GB) | Mean KLD vs UD-Q8_K_XL | Same top-1 token |
| --- | ---: | ---: | ---: |
| `UD-IQ3_XXS` | 11.66 | 0.0269 | 94.7% |
| `UD-Q3_K_XL` | 13.63 | 0.0174 | 96.3% |
| `UD-IQ4_XS` | 15.73 | 0.0109 | 97.7% |
| `UD-Q4_K_M` | 16.61 | 0.0108 | 97.9% |
| `UD-Q4_K_XL` | 17.63 | 0.0107 | 98.0% |

## Measured Results (Updated Live as Each Profile Completes)

### 1. Quantization Quality (Mean KLD & Top-1 Agreement vs BF16 Reference)

All KLD measurements compare against the same 662-token BF16 reference (`.runtime/inkling2_kld_ref.pt`).

| Profile | Runtime | Realized BPW | EXL3 Weights (GiB) | Peak VRAM @ 8K (DSpark) | Mean KLD vs BF16 | Same Top-1 Token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Profile A (`Balanced`) | `softcap-v1` (baseline) | **3.94** | **12.94** | 13.59 GiB | 0.04546 | 95.62% |
| Profile A (`Balanced`) | `inkling2-opt-v1` | **3.94** | **12.94** | 13.54 GiB | 0.04001 | 95.62% |
| Profile A (`Balanced`) | **`inkling2-opt-v2`** | **3.94** | **12.94** | **12.84 GiB** | **0.04063** | **96.22%** |
| Profile B (`Speed256K`) | `inkling2-opt-v1` | **3.70** (`3.697`) | **12.23** | 12.83 GiB | 0.02560 | 95.92% |
| Profile B (`Speed256K`) | **`inkling2-opt-v2`** | **3.70** (`3.697`) | **12.23** | **12.15 GiB** | **0.02525** | **95.92%** |
| Profile C (`MaxQual`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

**Per-domain KLD (`inkling2-opt-v2`, 662 tokens vs BF16):**

| Domain | Tokens | Profile A Mean KLD / Top-1 (`kld_profile_A_opt_v2.json`) | Profile B Mean KLD / Top-1 (`kld_profile_B_opt_v2.json`) |
| --- | ---: | ---: | ---: |
| coding | 230 | 0.01687 / **97.83%** | **0.01406** / **97.39%** |
| math | 132 | 0.07073 / 93.94% | **0.02216** / **96.21%** |
| systems | 122 | 0.02984 / **95.90%** | **0.01887** / **96.72%** |
| json_tool | 178 | 0.05643 / **96.07%** | **0.04628** / 93.26% |

Kernel suites (`inkling2-opt-v2`): `scripts/check_exl3_kernels.py` **2,429/2,429 PASS** (all 13 suites); `scripts/check_inkling2_moe_prefill.py` **120/120 PASS**; `scripts/check_inkling2_attn_ops.py` **6/6 PASS**; `scripts/check_inkling2_dspark_opt.py --kernels-only` **12/12 PASS**.

### 2. Decode & Prefill Throughput (RX 7800 XT — Pure GPU 8K `aster5`)

| Profile | Runtime | Target-Only M=1 (tok/s) | DSpark n=3 (tok/s / accept) | DSpark n=5 (tok/s / accept) | DSpark n=7 (tok/s / accept) | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Profile A (`Balanced`) | `softcap-v1` (baseline) | 15.52 | 22.05 / 0.537 | 21.50 / 0.391 | 19.51 / 0.295 | 13.59 GiB |
| Profile A (`Balanced`) | `inkling2-opt-v1` | 49.94 | 66.51 / 0.537 | 59.87 / 0.400 | 54.65 / 0.335 | 13.54 GiB |
| Profile A (`Balanced`) | **`inkling2-opt-v2`** | **58.03** (**3.74×**) | **84.42 / 0.525** (**3.83×**) | **86.85 / 0.431** (**4.04×**) | **76.58 / 0.303** (**3.93×**) | **12.84 GiB** |
| Profile B (`Speed256K`) | `inkling2-opt-v1` | 48.78 | 61.24 / 0.450 | 54.14 / 0.331 | 53.10 / 0.310 | 12.83 GiB |
| Profile B (`Speed256K`) | **`inkling2-opt-v2`** | **54.11** (**+10.9%**) | **72.94 / 0.440** (**+19.1%**) | **66.62 / 0.290** (**+23.1%**) | **78.31 / 0.310** (**+47.5%**) | **12.15 GiB** |
| Profile C (`MaxQual`) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

- **Short prompt prefill (`T=49`, target-only, 8K pure GPU):**
  - Profile A: `163.4 tok/s (300 ms)` (`opt-v1`) → **`486.9 tok/s (101 ms)` (`opt-v2`, 2.98×)**.
  - Profile B: `167.9 tok/s (292 ms)` (`opt-v1`) → **`437.1 tok/s (112 ms)` (`opt-v2`, 2.60×)**.
- **Quality spot checks (DSpark `n=5`, coherent CoT + exact answers — 3/3 PASS on both profiles):**
  - Profile A (`inkling2-opt-v2`): capital → Paris @ **100.75 tok/s**; math → `497` @ **92.65 tok/s**; coding (`merge_intervals`) @ **91.65 tok/s**.
  - Profile B (`inkling2-opt-v2`): capital → Paris @ **86.08 tok/s**; math → `497` @ **88.89 tok/s**; coding (`merge_intervals`) @ **92.43 tok/s**.
- **`EXL3_HEAD_TILED` A/B (Profile A):** `M=1 49.94 → 47.70 tok/s (0.955×)`, `n=5 59.87 → 55.72 tok/s (0.931×)` — slower than existing repacked `lm_head`, kept OFF by default.

### 3. Long-Context (120K & 256K) + KV Cache (`AsterKV-5` / `Q4`) & RAM MoE Offload

#### Profile A (`Balanced`) — Baseline (`softcap-v1`) vs Promoted (`inkling2-opt-v1`)

| Context | KV Type | MoE Offload | Baseline Prefill -> `opt-v1` (tok/s) | Baseline Decode -> `opt-v1` (DSpark n=5, tok/s) | `opt-v1` Accept | `opt-v1` Peak VRAM | Needle Pass |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 8K | aster5 | `cpu_split_16` | 5.87 -> **107.94** (**18.39×**) | 14.63 -> **32.89** (**2.25×**) | 0.478 | 12.24 GiB | n/a |
| 8K | aster5 | `cpu_split_32` | 4.61 -> **77.33** (**16.77×**) | 4.98 -> **27.41** (**5.50×**) | 0.497 | 10.89 GiB | n/a |
| 8K | aster5 | `cpu_split_48` | 3.47 -> **69.12** (**19.92×**) | 1.41 -> **16.81** (**11.92×**) | 0.460 | 9.52 GiB | n/a |
| 8K | aster5 | `cpu_layers_4` (`L20..23`) | 32.15 -> **110.75** (**3.44×**) | 6.97 -> **46.66** (**6.69×**) | 0.497 | 11.23 GiB | n/a |
| **120K** | aster5 | `cpu_split_24` | 142.03 -> **596.36** (**4.20×**, 201 s) | 6.71 -> **15.99** (**2.38×**) | 0.400 | 12.95 GiB | **PASS** (`COBALT-7492-FALCON`) |
| **120K** | aster5 | **`cpu_layers_3` (`L23..21`)** | 142.03 -> **763.81** (**5.38×**, 157 s) | 6.71 -> **35.21** (**5.25×**) | 0.400 | 13.21 GiB | **PASS** (`COBALT-7492-FALCON`) |
| **256K** | q4 | `cpu_split_48` | 135.41 -> **513.76** (**3.79×**, 487 s) | 1.11 -> **10.52** (**9.48×**) | 0.312 | 11.97 GiB | **PASS** (`OBSIDIAN-9183-AURORA`) |
| **256K** | q4 | **`cpu_layers_6` (`L23..18`)** | 135.41 -> **659.21** (**4.87×**, 379 s) | 1.11 -> **26.23** (**23.63×**) | 0.370 | 12.97 GiB | **PASS** (`OBSIDIAN-9183-AURORA`) |

#### Promoted `inkling2-opt-v2` Long-Context Results (Profiles A & B, RX 7800 XT 15.80 GiB)

| Profile | Context | KV Type | MoE Offload | Prefill `opt-v1` → **`opt-v2`** (tok/s / time) | Decode `opt-v1` → **`opt-v2`** (DSpark n=5, tok/s) | Accept | Peak / Reserved VRAM | Needle Pass |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Profile A** | **120K** | aster5 | **`split=0` (100% Pure GPU)** *(was `-ncmoe 3`)* | `763.8` (157.1 s) → **`1,451.8` (82.7 s, 1.90×)** | `35.21` → **`56.32` (+60.0%)** | 0.419 | **14.35 / 14.39 GiB** | **PASS** (`COBALT-7492-FALCON`) |
| **Profile A** | **256K** | q4 | **`-ncmoe 2` (`L23, L22`)** *(was `-ncmoe 6`)* | `659.2` (379.2 s) → **`1,206.8` (207.1 s, 1.83×)** | `26.23` → **`33.93` (+29.4%)** | 0.344 | **14.33 / 14.37 GiB** | **PASS** (`OBSIDIAN-9183-AURORA`) |
| **Profile B** | **120K** | aster5 | **`split=0` (100% Pure GPU)** | `826.4` (145.2 s) → **`1,634.3` (73.4 s, 1.98×)** | `56.10` → **`69.01` (+23.0%)** | 0.592 | **13.67 / 13.69 GiB** | **PASS** (`COBALT-7492-FALCON`) |
| **Profile B** | **256K** | q4 | **`split=0` (100% Pure GPU)** *(was `-ncmoe 2`)* | `698.8` (357.7 s) → **`1,306.0` (191.4 s, 1.87×)** | `32.71` → **`37.86` (+15.7%)** | 0.330 | **14.75 / 14.78 GiB** | **PASS** (`OBSIDIAN-9183-AURORA`) |

#### Promoted `inkling2-opt-v3` Results (Profiles A & B, RX 7800 XT 15.80 GiB)

**Core 8K & BF16 KLD (`DECODE_RUNNER=1` + `DECODE_GRAPH=1` default):**

| Profile | KLD / Top-1 (662 toks) | 8K Target-Only `M=1` (`v2 → v3`) | 8K DSpark `n=3` (`v2 → v3`) | 8K DSpark `n=5` (`v2 → v3`) | Quality Prompts (`n=5`, tok/s) | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Profile A** (`turbo4`) | `0.04074` / `95.77%` | `53.69` → **`66.81`** (**+24.4%**) | `84.42` → **`89.14`** (**+5.6%**) | `79.31` (`n=7: 77.89`) | `capital 94.5` / `math 104.3` / `coding 85.8` | `12.84 GiB` |
| **Profile B** (`aster5`/`turbo4`) | **`0.02359` / `96.07%`** | `54.11` → **`66.88`** (**+23.6%**) | `72.94` → **`88.03`** (**+20.7%**) | `66.62` → **`77.29`** (**+16.0%**, `n=7: 83.17`) | `capital 100.3` / `math 98.8` / `coding 70.0` | `12.14 GiB` |

**Long-Context 120K & 256K (`Turbo4` / `Turbo4-QJL` / `Q4`, RX 7800 XT 15.80 GiB):**

| Profile | Context | KV Type / Chunk | MoE Offload | Prefill (tok/s / time) | Decode (DSpark n=5, tok/s) | Peak / Reserved VRAM | Needle Pass |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| **Profile A** | **120K** | **`turbo4` / 1024** | **`split=0` (Pure GPU)** | **`1,737.5`** (`69.1 s`, **+19.7%** vs v2 `1,451.8`) | `55.31` (`tok/iter=3.20`) | **`14.09 GiB`** *(fits default 0.90 cap!)* | **PASS** (`COBALT-7492-FALCON`) |
| **Profile A** | **256K** | **`turbo4` / 1024** | **`-ncmoe 2` (`L23, L22`)** | `1,188.8` (`210.3 s`) | `26.06` (`tok/iter=2.59`) | `14.34 / 14.38 GiB` | **PASS** (`OBSIDIAN-9183-AURORA`) |
| **Profile B** | **120K** | **`turbo4` / 1024** | **`split=0` (Pure GPU)** | `1,675.7` (`71.6 s`) | `58.89` (`tok/iter=3.39`) | **`13.38 / 13.42 GiB`** | **PASS** (`COBALT-7492-FALCON`) |
| **Profile B** | **120K** | **`turbo4` / 2048** | **`split=0` (Pure GPU)** | **`1,742.6`** (`68.9 s`, **+4.0%** vs c1024) | `58.79` (`tok/iter=3.52`) | **`13.58 / 13.62 GiB`** | **PASS** (`COBALT-7492-FALCON`) |
| **Profile B** | **120K** | **`turbo4_qjl` / 1024** | **`split=0` (Pure GPU)** | `1,381.8` (`86.8 s`) | `53.96` (`tok/iter=3.14`) | `13.54 GiB` | **PASS** (`COBALT-7492-FALCON`) |
| **Profile B** | **256K** | **`turbo4` / 1024** | **`split=0` (Pure GPU)** | `1,155.5` (`216.3 s`) | `35.65` (`tok/iter=2.85`) | `14.72 GiB` | **PASS** (`OBSIDIAN-9183-AURORA`) |
| **Profile B** | **256K** | **`q4` / 1024** | **`split=0` (Pure GPU)** | `1,253.0` (`199.5 s`) | **`41.78`** (**+10.4%** vs v2 `37.86`) | `14.72 / 14.77 GiB` | **PASS** (`OBSIDIAN-9183-AURORA`) |

*16K prefill ablation (`turbo4`, `chunk=1024`, Profile B):* `v3_default` (`moe_v3=1, fqkv=1`) = **`2,077.0 tok/s` (7.87 s)** vs `moe_v3_off` `2,053.8 tok/s` vs `fqkv_off` `2,046.6 tok/s` vs `both_off` `1,960.9 tok/s` (**+5.9%** combined).

**Notes & Remaining Limits:**
- On Inkling-2-Mini's looped topology (`L0–5` 1×, `L6–17` 3×, `L18–23` 1× with 5 bpw `L20–23`), visit-prioritized whole-layer offload (`moe_cpu_offload`) beats uniform `moe_cpu_split` by **2.2×–2.5×** on long-context decode.
- With `inkling2-opt-v3` (Decode Runner + HIP Graph, `turbo4`/`turbo4_qjl` KV, DSpark v3, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):
  - **Profile B fits BOTH 120K `turbo4` (`13.38–13.58 GiB` peak, up to `1,742.6 tok/s` prefill @ `chunk=2048`) and 256K `turbo4`/`q4` (`14.72 GiB` peak, up to `41.78 tok/s` decode) 100% on GPU (`-ncmoe 0`).**
  - **Profile A fits 120K `turbo4` 100% on GPU under the default `0.90` VRAM cap (`14.09 GiB` peak, `1,737.5 tok/s` prefill, `55.3 tok/s` decode)** and runs 256K `turbo4` with `-ncmoe 2` (`14.34 GiB` peak).
  - Opt-in `EXL3_INKLING2_SPARSE_PREFILL=1` is kept OFF by default (on 120K `turbo4` dense staged Triton was faster and used 1.55 GiB less VRAM: `1,675.7` @ `13.38 GiB` vs `1,268.6 tok/s` @ `14.93 GiB`).
- Hardware validation covers AMD Radeon RX 7800 XT (`gfx1101`, ROCm 7.2.4, WSL2 `EXL3-Runtime`) for Profiles A and B. Profile C remains queued; broader GPU architectures have not been hardware-tested.
- Artifacts: `artifacts/inkling2-study/bench_profile_A.json`, `bench_profile_A_opt_v1.json`, `bench_profile_A_opt_v2.json`, `bench_profile_A_opt_v3.json`, `bench_profile_B_opt_v1.json`, `bench_profile_B_opt_v2.json`, `bench_profile_B_opt_v3.json`, `bench_profile_B_v3_ab.json`, `kld_profile_A.json`, `kld_profile_A_opt_v2.json`, `kld_profile_A_opt_v3.json`, `kld_profile_B.json`, `kld_profile_B_opt_v2.json`, `kld_profile_B_opt_v3.json`.
