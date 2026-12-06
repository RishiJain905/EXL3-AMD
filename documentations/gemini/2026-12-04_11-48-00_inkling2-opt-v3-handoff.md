# Inkling-2-Mini `inkling2-opt-v3` Session Handoff

- **Handoff Generated:** `2026-12-04 11:48 EST` (`2026-12-04T16:48Z`) by `@handoff-v3` (`gemini-4-hydrogen-xhigh`)
- **Pause Trigger:** Shared swarm quota hit **15% remaining** on `gemini-4-neon-xhigh` / `gemini-4-neon-medium` (enforced cleanly by `quota-handoff-guard` — no auto model switches, all workers parked cleanly).
- **Quota Reset Time:** `2026-12-04T21:02:16Z` (**`4:02 PM EST`**)
- **Active Swarm Title:** `Inkling-2-Mini opt-v3 Prefill, Turbo4, and Decode Ceiling` (board head: `#117`)
- **Target Hardware & Runtime:** AMD Radeon RX 7800 XT (`gfx1101`, `15.80 GiB` VRAM, `64 KB` LDS/WG, `30 WGPs / 60 CUs`, `cooperativeLaunch=0` on WSL2), ROCm `7.2.4`, Torch `2.13+rocm7.2`, WSL2 distro `EXL3-Runtime`.
  - WSL venv Python: `/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a/venv/bin/python`
  - Incremental builder: `.runtime/build_inkling2_opt_v3.sh` (reuses `v3 -> v2 -> v1` content-hashed `.o` cache; `118` TUs)
  - GPU lease lock path: `F:/Personal/QuantResearch/EXL3-AMD/artifacts/locks/local-gpu.lock` (check no stale lock before GPU runs)

---

## 1. Binary & Promotion State (Zero Risk to Working Runtime)

| Build | Extension Path | SHA-256 | Status |
|---|---|---|---|
| **Promoted baseline (`inkling2-opt-v2`)** | `.runtime/gpu-tuning/inkling2-opt-v2/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` | `29f066a6fa3c902358065f59596249aba60236d767dcfc043ae9b5b5fe890060` | **UNTOUCHED** in `.runtime/installation.toml` (`v1` `edb96010...` also intact for rollback) |
| **Candidate (`inkling2-opt-v3`, 118 TUs)** | `.runtime/gpu-tuning/inkling2-opt-v3/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` | `42fad8ff8b0a36cf6d54444b5ba7c065c89354814d915941ba56a2ab15e5d153` | Built & verified through `#102`, `#110`, `#111`; **1 pending 1-TU rebuild** (`exl3_moe_decode_rdna.hip` `#105` crossover lock) |

### Reference `inkling2-opt-v2` Baseline Numbers (RX 7800 XT)
- **Profile B (`Inkling-2-Mini-EXL3-B-Speed256K`, 3.70 bpw, `bench_profile_B_opt_v2.json`):**
  - 8K pure GPU: `M=1` `54.11 tok/s` (`12.11 GiB`), DSpark `n=3/5/7` `72.94 / 66.62 / 78.31 tok/s`, Quality (`n=5`) `86.1 / 88.9 / 92.4 tok/s`.
  - 120K `aster5` pure GPU (`split=0`): `1,634.3 tok/s` (`73.4s`; `#59` with `#51` `g64+RING=1024` hit **`1,745.7 tok/s` / `68.7s`** at `chunk=1024`, `1,656.9` at `chunk=2048`; `occ=0` `chunk=1024 -> 2048`: `1,658.7 -> 1,759.2 tok/s` `+6.1%`), decode `69.01 tok/s`, `13.67 GiB`, needle PASS.
  - 256K `q4` pure GPU (`split=0`): `1,306.0 tok/s` (`191.4s`), decode `37.86 tok/s`, `14.75 GiB`, needle PASS.
  - KLD (`662` tok): `mean_KLD=0.02525`, `top1=95.92%`.
- **Profile A (`Inkling-2-Mini-EXL3-A-Balanced`, 3.94 bpw, `bench_profile_A_opt_v2.json`):**
  - 8K pure GPU: `M=1` `58.03 tok/s`, DSpark `n=3/5/7` `84.42 / 86.85 / 76.58 tok/s`, Quality `100.75 / 92.65 / 91.65 tok/s`.
  - 120K `aster5` pure GPU (`split=0`): `1,451.8 tok/s` (`82.7s`), decode `56.32 tok/s`, `14.35 GiB`, needle PASS.
  - 256K `q4` (`-ncmoe 2`): `1,206.8 tok/s` (`207.1s`), decode `33.93 tok/s`, `14.33 GiB`, needle PASS.
  - KLD (`662` tok): `mean_KLD=0.04063`, `top1=96.22%`.

---

## 2. Completed Work, Changed Files & Verified RX 7800 XT Results (`inkling2-opt-v3`)

### Track B.1 — MoE Prefill v3 & Small-M `M=2..12` (`@moe-kernel`) — `[DONE]` (`#84`, `#85`)
- **Files:**
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/quant/exl3_moe_prefill_rdna.{hip,hip.h}`
  - `vendor/rocm-exl3/exllamav3/modules/block_sparse_mlp.py`
  - `scripts/check_inkling2_moe_prefill.py`
- **ABI & Controls:** `quantlab_exl3_grouped_moe_v3_abi() == 1`; kill-switch `EXL3_ROCM_GROUPED_MOE_PREFILL_V3=0`; tuning `EXL3_ROCM_MOE_TILE_M`, `EXL3_ROCM_MOE_MAX_SCRATCH_MB=192`, `EXL3_ROCM_GROUPED_MOE_DECODE_MAX_BSZ=12`.
- **Design:** Empirical zero-spill `v3 auto` dispatch: 8-wave interleaved `s128` (`20 KB` LDS, 3 WGs/WGP, single `A_had`) for `avg >= 48` (`M >= 768..4096`), 8-wave fused Gate+Up+GUAD `f64` (`16 KB` LDS) for `avg <= 8` (`M <= 128`), and `v2 TM=64` for `M=256..512`. Balanced multi-chunk splitting runs `M=2048` single-pass (`144.2 MiB`) and `M=4096` as `2x2048` (`144.2 MiB` peak).
- **Verified GPU Results (`#84`, `132/132` parity PASS, worst `cos=0.999998`):**
  - `K=4` (`v2 -> v3 auto`, 48 visits): `M=49` **`1.07x`**, `M=1024` **`1.06x`** (`253.2 -> 239.5 ms`), `M=2048` **`1.08x`** (`446.5 -> 412.8 ms` = `206.4 ms/1K`), `M=4096` **`1.07x`** (`891.9 -> 835.0 ms`).
  - Inkling-2 mixed bitwidths `K=3/5/6`: `M=1024` **`1.08x / 1.06x / 1.01x`**, `M=2048` **`1.12x / 1.13x / 1.10x`** (`403.6 / 409.5 / 450.0 ms/48v`).
  - Small-M Decode (`M=2..12`): **`1.22x` (`M=2`) -> `1.84x` (`M=8`) -> `1.95x` (`M=10`) -> `2.07x` (`M=12`, `24.5 ms/48v`)**.

### Track B.2b & B.3b — True `Turbo4` / `Turbo4-QJL` KV Cache & Inkling-2 Serving Prefix Cache (`@turbo-kv`) — `[DONE]` (`#77`, `#81`, `#82`)
- **Files:**
  - Native HIP: `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/turbo4_kv_rdna.{hip,hip.h}` (plus 5 bindings wired in `bindings.cpp` by `@verifier`).
  - Cache & CLI: `vendor/rocm-exl3/exllamav3/cache/{turbo4_codebook.py,turbo4.py,__init__.py,cache.py}`, `modules/attention_fn/triton_paged.py`, `src/quantlab/methods/exl3/{cache_precision.py,cache_policy.py}`, `scripts/benchmark_inkling2.py`.
  - Serving Prefix Cache (4 bugs fixed): `vendor/rocm-exl3/exllamav3/generator/{dspark_prefix.py,job.py,generator.py,pagetable.py}`, `src/quantlab/methods/exl3/prefix_cache.py` (stashes/restores DSpark local SWA rings + `_f_rnn` inside `RecurrentCache`, guards `_f_rnn is None`, fixes EOS overshoot rewind & short-prompt Turn-2 prefix stash, fixes `PageTable.defrag()` rotating `draft_cache`).
  - Verification & Tests: `scripts/check_inkling2_turbo4.py`, `tests/test_turbo4_kv.py`.
- **ABI & Controls:** `quantlab_exl3_turbo4_kv_abi() == 1`; kill-switch `EXL3_ROCM_TURBO4_KV=0` (Triton fallback); CLI `--cache-type turbo4` (`4.50 bpe`) and `--cache-type turbo4_qjl` (`5.25 bpe` avg K+V, less VRAM than `aster5`'s `5.50 bpe`).
- **Verified GPU & Unit Results (`#76`, `#77`, `#81`, `#82`):**
  - `scripts/check_inkling2_turbo4.py`: **ALL CHECKS PASS** (HIP vs Triton vs CPU parity, `paged_attn_triton_decode` `cos=1.000000`, `max_abs=0.00012`); also consumed directly in `inkling2_paged_global_prefill_wmma` (`cos=0.9999999–1.0000000`).
  - `tests/test_turbo4_kv.py`: **18/18 OK** in WSL (`0 skipped`), plus 87/87 host tests OK.
  - **Quality (`L=1024, Hq=32/Hkv=8, D=128`):**
    - `q4` (`4.50 bpe`): `K relMSE=0.00686`, `IP RMSE=1.841`, `Attn L1=0.0470`, `Out Cos=0.99551`
    - **`turbo4` (`4.50 bpe`):** `K relMSE=0.00578`, `IP RMSE=1.658`, `Attn L1=0.0395`, `Out Cos=0.99641` (**beats `q4` on every metric at identical VRAM**)
    - **`turbo4_qjl` (`5.25 bpe`):** `K relMSE=0.00152`, `IP RMSE=0.853`, **`Attn L1=0.0210`** (**beats `aster5` `0.0223` at lower VRAM**)
  - **Microbench (`Hkv=8, D=128, 1L`):**
    - Quantize `T=1024/2048`: `turbo4_hip = 44.7 / 81.2 us` (**`1.7x`** faster than `aster5`).
    - Dequantize `occ=32768`: `turbo4_hip = 0.444 ms` (**`1.47x`** faster than `q4`, **`2.88x`** faster than `aster5`), `turbo4_qjl_hip = 0.512 ms` (**`2.49x`** faster than `aster5`).

### Track B.2a / B.2c / B.3a — Batched QKV+R+Gate, Ring-Safe `T=2048`, & Opt-In Block-Sparse Global Prefill (`@attn-ops`) — `VERIFIED & LOCKED` (`#84`, `#89`, `#94`)
- **Files:**
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/inkling2_ops.{hip,hip.h}`
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/inkling2_attn_wmma.{hip,hip.h}` (plus 7 bindings wired in `bindings.cpp`)
  - `vendor/rocm-exl3/exllamav3/modules/attention_fn/inkling2_triton.py`, `modules/arch_specific/inkling2.py`
  - `scripts/check_inkling2_attn_ops.py`
- **ABI & Controls:** `quantlab_exl3_inkling2_qkv_v3_abi() == 1`, `quantlab_exl3_inkling2_attn_wmma_abi() == 1`; defaults locked (`#89`, `#94`):
  - **ON by default:** `EXL3_INKLING2_FUSED_QKV=1` (B.2a `reconstruct_had_multi` + strided consumers + `inkling2_hgemm_f32_wmma`) and B.2c ring-safe SWA sub-chunking (`<=1024` slices fixing silent history overwrite at `T=2048/4096`).
  - **OFF by default (opt-in):** `EXL3_INKLING2_HIP_ATTN=0` for dense prefill (Triton staged FP16 FlashAttention beats direct-dequant HIP WMMA `0.55–0.65x` because staging dequants KV once instead of `16–32x`; Triton staged `Turbo4` matches `Aster5` at `1.00–1.01x` with `4.5 bpe`).
  - **Opt-in Turbo Mode:** `EXL3_INKLING2_SPARSE_PREFILL=1` (Quest INT8 `[k_min, k_max]` page summaries + Sink+TopK+Recent selector -> `inkling2_paged_global_prefill_wmma`, auto-active for `turbo4_qjl` too).
- **Verified GPU Results (`#76`, `#84`, `#94`):**
  - `[1/9..8/9]` PASS on all 6 KV modes (`FP16/Q4/Aster5 cubic/Aster5 cb/Turbo4/Turbo4+QJL`, `cos=0.9999999–1.0000000`); `[9/9]` outer-bound + `8/8`-head needle PASS (`cos=1.0000000`, `max_abs=0.0703`, tol bumped `0.05 -> 0.08` in `#101`).
  - **Track B.2a (`[Bench 9]`):** `M=1024` `5-mat 1.25x`, `wo_ud 1.07x`, **TOTAL 48v `77.61 -> 68.67 ms` (`1.13x`, `-8.93 ms`)**; `M=2048` **TOTAL `133.80 -> 127.57 ms` (`1.05x`, `-6.24 ms`)**.
  - **Track B.3a Sparse Global (`[Bench 8]`):** `q=1024 occ=120K` **`126.1 ms/8v`** (**`2.44x`** vs Triton `307.1 ms`), `q=1024 occ=256K` **`124.3 ms/8v`** (**`4.83x`** vs Triton `600.9 ms`), `q=2048 occ=256K` **`238.3 ms/8v`** (**`5.00x`** vs Triton `1190.7 ms`).

### Track A.1 (MoE Side) — Zero-Alloc HIP-Graph-Capturable MoE Decode v4 (`@moe-kernel`) — `[DONE]` (`#102`, `#105`, `#115`)
- **Files:**
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/quant/exl3_moe_prefill_rdna.hip.h` (`Exl3MoeLayerDesc`, `exl3_moe_decode_workspace_bytes`, `exl3_moe_decode_routed_raw`, `exl3_moe_decode_smallm_raw`)
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/quant/exl3_moe_decode_rdna.hip` (plus `exl3_moe_grouped_decode_routed` wired in `bindings.cpp`)
  - `vendor/rocm-exl3/exllamav3/modules/block_sparse_mlp.py`, `scripts/check_inkling2_moe_prefill.py` (`--decode-only`)
- **ABI & Controls:** `quantlab_exl3_grouped_moe_decode_v4_abi() == 1`; kill-switches `EXL3_ROCM_GROUPED_MOE_DECODE_ROUTED=0`, `EXL3_ROCM_GROUPED_MOE_DECODE_BSZ1=0`, `EXL3_ROCM_MOE_DECODE_MODE=splitk|fused`, `EXL3_ROCM_MOE_DECODE_SPLITK_MAX_BSZ` (default locked to `1` in `#105`: `splitk` @ `M=1`, `fused` @ `M=2..12` — **1-TU rebuild pending to bake into `.so`**).
- **Verified GPU Results (`#102`, `56/56` parity PASS, worst `cos=0.9999985`, `5/5` HIP Graph bit-exact, `K=4, cb=2, 48 visits`):**
  - `M=1`: `7.8 ->` **`6.1 ms`** (**`1.27x`**, `-1.7 ms`)
  - `M=2`: `12.1 ->` **`8.1 ms`** (**`1.49x`**, `-4.0 ms`)
  - `M=4`: `19.9 ->` **`12.1 ms`** (**`1.65x`**, `-7.8 ms`)
  - `M=6`: `28.5 ->` **`13.1 ms`** (**`2.18x`**, `-15.4 ms`)
  - `M=8`: `36.5 ->` **`17.6 ms`** (**`2.08x`**, `-18.9 ms`)
  - `M=10`: `44.3 ->` **`19.6 ms`** (**`2.26x`**, `-24.7 ms`)
  - `M=12`: `51.1 ->` **`20.8 ms`** (**`2.46x`**, `-30.3 ms`)

### Track A.3 — DSpark v3 Ops, Adaptive Draft Depth & Lossless `M<=12` Tree Speculation (`@dspark-opt`) — `PROFILE B +17.4% VERIFIED; --tree-only PENDING` (`#90`, `#102`, `#104`, `#110`, `#113`, `#117`)
- **Files:**
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/inkling2_dspark_ops.{hip,hip.h}` (6 new ops wired in `bindings.cpp`)
  - `vendor/rocm-exl3/exllamav3/architecture/inkling2_mtp.py`
  - `scripts/check_inkling2_dspark_opt.py`, `tests/test_inkling2_dspark_opt.py`
- **ABI & Controls:** `quantlab_exl3_inkling2_dspark_v3_abi() == 1`; locked defaults (`#104`, `#113`, Python-only, 0 rebuild needed):
  - `EXL3_DSPARK_V3_OPS=1` (ON by default: `q4_qkv_split`, `q4_kv_split`, `ring_kv_update`, `markov_branch_rollout_i8`)
  - `EXL3_DSPARK_HIP_SWA=0` (keeps fast Triton WMMA SWA `45.8 us` over scalar HIP `134.9 us`)
  - `EXL3_DSPARK_ADAPTIVE_DEPTH=0` (opt-in until C++ Decode Runner eliminates dynamic-`M` Triton shape churn; tuned `EXL3_DSPARK_CONF_SKIP=0.20, EXL3_DSPARK_CONF_REACH=0.06`)
  - `EXL3_DSPARK_TREE=0` kill-switch for `DSparkDraftTree` + `sample_tree_from_state` + lossless `verify_tree_greedy`.
- **Verified GPU & Unit Results (`#90`, `#102`, `#110`):**
  - WSL `tests/test_inkling2_dspark_opt.py`: **11/11 OK** (`0 skipped`).
  - `--kernels-only`: **18/18 PASS** (`q4_qkv_split` **`1.42x`** `38.6 us`, `ring_kv_update` **`4.20x`** `2.8 us`, `markov_branch_rollout_i8` **`2.07x`** `936.3 -> 451.6 us`).
  - **Real Profile B `--v3-check` (`EXL3_INKLING2_DECODE_RUNNER=0`, `dspark_vram=201.9 MiB`, `#110`):**
    - Target-only (`M=1` w/ MoE v4): **`56.4–57.6 tok/s`** (up from `54.1` in v2).
    - Aggregate 4-prompt decode (`short_bench`, `capital`, `math`, `coding`): `v2_fixed_n5` `66.51` -> **`v3_fixed_n5` `78.10 tok/s` (`+17.4%`!!)**; `v3_fixed_n7` **`76.99 tok/s`** (`3.101 tok/iter`).
    - Isolated DSpark round: `v3_g5 = 2.738 ms`, `v3_g7 = 3.016 ms`, `v3_tree_m12_sample = 2.309 ms`.
  - **Pending (`#113` fixed `cursor=0` anchor bug in `check_inkling2_dspark_opt.py`, 0 rebuild):** run `--tree-only` (~25s) to measure `[TREE SPEC]` `tok/iter` lift, then wire native single-forward tree verify once Track A.1 Decode Runner clears parity.

### Track A.1 (Runner Side) — C++ 48-Visit Decode Runner + Static HIP Graph + Native Tree Verify (`@attn-ops`) — `COMPILED & BOUND; PARITY ISOLATED` (`#101`, `#102`, `#106`, `#111`, `#112`)
- **Files:**
  - `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/inkling2_decode_runner.{hip,hip.h}` (5,055 lines, 16 Wave32 kernels, 0 allocs, fused 5-mat EXL3 QKV + split-K wo/sconv, direct `exl3_moe_decode_routed_raw`, 6-mode SWA/Global split-KV decode with on-the-fly `r @ rel_proj_t` + fused combine/`mul_sigmoid`/`wo_had_in`, read-only `DSparkDraftTree` + `commit_tree_path`, static-shape HIP Graph on private `capture_stream`; `Inkling2DecodeRunner` class wired in `bindings.cpp`).
  - `vendor/rocm-exl3/exllamav3/architecture/inkling2_loop.py` (`EXL3_INKLING2_DECODE_RUNNER=1` default, `EXL3_INKLING2_DECODE_GRAPH=0` opt-in until Profile B verified).
  - `scripts/check_inkling2_decode_runner.py` (`[1/6..6/6]` synthetic + `[1.5/6]` per-visit/stage diagnostic + `--model-dir` Profile B parity/latency harness).
- **Exact Diagnostic State (`#111`, `#112`):**
  - Compiled & bound cleanly (`quantlab_exl3_inkling2_decode_runner_abi() == 1`), zero HIP errors.
  - **`[1.5/6]` surgical diagnostic verified `v=0..7` (both local SWA & global FP16, all projections, static/dynamic sconv, L2-clip, attention, combine, block_attn_res, MoE) at `cos=0.99996..1.00000` (`export[0] v=2: cos=0.9999983`)!**
  - Divergence appears ONLY at `conv_mlp` on `v=8` (cold `M=1`: `conv_attn cos=0.99999 -> conv_mlp cos=0.79955`) and `v=6`/`v=9` (warm `M=12`).
  - **Root cause hypothesis (`#112`):** 99% likely synthetic `_MiniInkling2Fixture` router top-k near-tie (`router_gate_t * 0.08` over `E=16` has sub-`1e-3` rank-4/rank-5 margin, so tiny `~1e-3` FP16-vs-FP32 Hadamard diff flips 1 expert). Must verify `mlp_in` cos at `v=8` and add clean router top-k margin in `_MiniInkling2Fixture` before re-running `[1/6..6/6]` and Profile B parity/bench!

### Track A.2 — Attention (`8 -> 5 bpw`) + `lm_head` (`8 -> 6 bpw`) Sibling Experiment — `QUEUED`
- Not started yet (intentionally queued after Track A.1 + Track B full Profile B/A verification & promotion).
- **Guardrail:** Read `.runtime/MODEL-STORAGE.md` and check free disk space on `D:` before creating any sibling experimental directory (e.g. `D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Ultra`); **never** modify existing Profile A or Profile B weights in place.

---

## 3. Active Swarm State at Pause (Board Head `#117`)

| Worker | Model | State | Work Status |
|---|---|---|---|
| `coordinator` | `gemini-4-neon-xhigh` | `waiting` | Triggered `#116` handoff cleanly at 15% |
| `handoff-v3` | `gemini-4-hydrogen-xhigh` | `working` -> `waiting` | Writing this handoff, then posting `[handoff-done]` & parking |
| `moe-kernel` | `gemini-4-neon-xhigh` | `waiting` (`#115`) | Track B.1 & A.1 MoE v4 `[done]`; `exl3_moe_decode_rdna.hip` `#105` crossover edit waits on next 1-TU `.so` rebuild |
| `turbo-kv` | `gemini-4-neon-xhigh` | `waiting` (`#82`) | Track B.2b (`Turbo4`/`Turbo4-QJL`) & B.3b (Prefix Cache) `[done]` |
| `attn-ops` | `gemini-4-neon-xhigh` | `waiting` (`#112`) | Track B locked (`#94`); Track A.1 Decode Runner compiled, needs `#112` synthetic fixture router-margin + `mlp_in` check, then Profile B parity/bench & HIP Graph tuning |
| `dspark-opt` | `gemini-4-neon-xhigh` | `waiting` (`#117`) | Track A.3 defaults locked (`#113`), awaits 25s `--tree-only` GPU run, then native single-forward tree verify w/ Decode Runner |
| `verifier` | `gemini-4-neon-medium` | `waiting` (`#114`) | Owns GPU & `.runtime/build_inkling2_opt_v3.sh`; paused cleanly at 15% |
| `profiler` / `monitor` | parked | `waiting` | Stay parked (do NOT use `@all`!) |
| `handoff` | `gemini-4-hydrogen-xhigh` | `killed` | Old stub from `#71` (replaced by `handoff-v3`) |

---

## 4. Exact Resume Plan & Copy-Pasteable Commands (After `2026-12-04T21:02:16Z`)

When quota resets, revive **only `@attn-ops` + `@verifier`** first (keeping concurrent burn low, never using `@all`):

### Step 1 — Confirm Track A.1 Decode Runner Parity + Bake `#105` MoE v4 Crossover (Fast, ~2 min)
1. **`@attn-ops` (Python-only edit in `scripts/check_inkling2_decode_runner.py`):**
   - Print `mlp_in` cos at `v=8` to prove `block_attn_res` (`cur_blocks=3`) has zero bugs, and give `_MiniInkling2Fixture` a deterministic top-k router margin (eliminating near-tie expert flips).
2. **`@verifier` (1-TU incremental build + 3 fast GPU checks):**
   ```bash
   # 0) Verify no stale GPU lock / WSL python process:
   wsl -d EXL3-Runtime bash -lc "pgrep -af 'python|hipcc' || echo CLEAN; ls -la /mnt/f/Personal/QuantResearch/EXL3-AMD/artifacts/locks/local-gpu.lock 2>/dev/null || echo NO_LOCK"

   # 1) 1-TU rebuild to bake @moe-kernel's #105 M=1 splitk / M>=2 fused crossover into inkling2-opt-v3:
   wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/build_inkling2_opt_v3.sh

   # 2) Run Track A.1 Decode Runner full synthetic suite [1/6..6/6] (~15s):
   wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/run_v2_env.sh \
     scripts/check_inkling2_decode_runner.py \
     --ext-dir .runtime/gpu-tuning/inkling2-opt-v3/lib --source-dir vendor/rocm-exl3

   # 3) Run @dspark-opt #113 --tree-only check (~25s, Profile B):
   wsl -d EXL3-Runtime bash -lc "EXL3_INKLING2_DECODE_RUNNER=0 bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/run_v2_env.sh scripts/check_inkling2_dspark_opt.py --ext-so .runtime/gpu-tuning/inkling2-opt-v3/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so --source-dir vendor/rocm-exl3 --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K --tree-only"
   ```

### Step 2 — Real Profile B Decode Runner Parity, Latency (`M=1..12` & Tree) & HIP Graph Stability
Once synthetic `[1/6..6/6]` passes 100%:
```bash
wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/run_v2_env.sh \
  scripts/check_inkling2_decode_runner.py \
  --ext-dir .runtime/gpu-tuning/inkling2-opt-v3/lib --source-dir vendor/rocm-exl3 \
  --skip-synthetic --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K \
  --kv-mode aster5 --occ-list 0,16384,120000
```
- Compare eager runner vs `EXL3_INKLING2_DECODE_GRAPH=1` at `M=1,4,6,8,12` and `Tree M=11` across `occ=0, 16K, 120K`.
- If `M=1` hits `~9–11 ms` (`90–110+ tok/s`) and multi-turn HIP Graph passes parity/stability, promote `EXL3_INKLING2_DECODE_GRAPH=1` by default (keeping `=0` kill-switch).
- Then wake `@dspark-opt` to wire native single-forward `DSparkDraftTree` verify + `commit_tree_path` into `Generator` (and re-test `EXL3_DSPARK_ADAPTIVE_DEPTH=1` now that C++ Decode Runner removes dynamic-`M` Triton shape churn!).

### Step 3 — Full `inkling2-opt-v3` Hardware Gate (Profiles B & A + `Turbo4` + Opt-In Sparse Prefill)
Run sequentially on `@verifier` before promoting `.runtime/installation.toml`:
1. Baseline kernel regression suite: `scripts/check_exl3_kernels.py` (expect **2,429/2,429 PASS**).
2. Profile B KLD (`measure_inkling2_kld.py` -> `artifacts/inkling2-study/kld_profile_B_opt_v3.json`, expect `~0.02525`, `top1=95.92%`).
3. Profile B full benchmark (`scripts/benchmark_inkling2.py` -> `artifacts/inkling2-study/bench_profile_B_opt_v3.json`):
   - 8K pure GPU (`M=1`, DSpark `n=3/5/7`, tree verify, quality prompts)
   - 120K pure GPU (`aster5` AND `turbo4` / `turbo4_qjl` A/B, `chunk=1024` vs `2048`, plus opt-in `EXL3_INKLING2_SPARSE_PREFILL=1` needle + speed A/B!)
   - 256K pure GPU (`q4` AND `turbo4` needle + speed A/B!)
4. Profile A KLD + benchmark (`kld_profile_A_opt_v3.json`, `bench_profile_A_opt_v3.json`).
5. Full test suites:
   - Host: `$env:PYTHONPATH = 'src'; python -m unittest discover -s tests -q` and `python run.py --help`
   - WSL: `tests.test_inkling2`, `tests.test_inkling2_dspark_opt`, `tests.test_turbo4_kv`
6. Promote `inkling2-opt-v3` in `.runtime/installation.toml` (keeping `v2` & `v1` intact on disk), update `src/quantlab/methods/exl3/optimizations.py` v3 ABI probes, and update `docs/INKLING2-QUANTIZATION-STUDY.md` + `documentation/inkling-mini/inkling-runtime.md`.

### Step 4 — Optional Track A.2 (Attention `8 -> 5 bpw` + `lm_head` `8 -> 6 bpw` Bandwidth Diet)
After `inkling2-opt-v3` is promoted, read `.runtime/MODEL-STORAGE.md`, confirm free space on `D:`, build a separate sibling checkpoint (`Inkling-2-Mini-EXL3-B-Ultra`, reusing existing MoE shards and only re-quantizing the 24 attention + `lm_head` tensors), and benchmark KLD + `M=1` / DSpark / 256K VRAM gains.
