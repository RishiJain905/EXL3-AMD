# Inkling-2-Mini `inkling2-opt-v3` Session Handoff

- **Handoff Generated:** `2026-12-04 20:47 EST` (`2026-12-05T01:47Z`) by `@handoff-v3` (`gemini-4-hydrogen-xhigh`)
- **Supersedes:** `documentations/gemini/2026-12-04_11-48-00_inkling2-opt-v3-handoff.md`
- **Pause Trigger:** Shared swarm quota hit **13% remaining** on `gemini-4-neon-xhigh` / `gemini-4-neon-medium` / `gemini-4-hydrogen-xhigh` (enforced cleanly by `quota-handoff-guard` — no auto model switches, zero 429s, all workers parked cleanly).
- **Quota Reset Time:** `2026-12-05T06:02:53Z` (**`1:02 AM EST`**)
- **Active Swarm Title:** `Inkling-2-Mini opt-v3 Prefill, Turbo4, and Decode Ceiling` (board head: `#141`)
- **Target Hardware & Runtime:** AMD Radeon RX 7800 XT (`gfx1101`, `15.80 GiB` VRAM, `64 KB` LDS/WG, `30 WGPs / 60 CUs`, `cooperativeLaunch=0` on WSL2), ROCm `7.2.4`, Torch `2.13+rocm7.2`, WSL2 distro `EXL3-Runtime`.
  - WSL venv Python: `/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a/venv/bin/python`
  - Env wrapper: `.runtime/run_v2_env.sh`
  - Incremental builder: `.runtime/build_inkling2_opt_v3.sh` (reuses `v3 -> v2 -> v1` content-hashed `.o` cache; `118` TUs)
  - GPU lease lock: `F:/Personal/QuantResearch/EXL3-AMD/artifacts/locks/local-gpu.lock` (verify clean before GPU runs)

---

## 1. Binary & Promotion State (Promoted Runtime Untouched)

| Build | Extension Path | SHA-256 | Status |
|---|---|---|---|
| **Promoted baseline (`inkling2-opt-v2`)** | `F:/Personal/QuantResearch/EXL3-AMD/.runtime/gpu-tuning/inkling2-opt-v2/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` | `29f066a6fa3c902358065f59596249aba60236d767dcfc043ae9b5b5fe890060` | **UNTOUCHED** in `.runtime/installation.toml` (`v1` `edb96010...` also preserved for rollback) |
| **Candidate (`inkling2-opt-v3`, 118 TUs)** | `F:/Personal/QuantResearch/EXL3-AMD/.runtime/gpu-tuning/inkling2-opt-v3/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so` | `9d16243e381dbde1db6ca6b95d063be8ad38ccc9c7f98c48a05ebdab7414cfee` | Verified `#138` (`100%` green); **1 unbuilt TU edit ready on disk** (`rocm/inkling2_decode_runner.hip` `#139` WMMA split-KV decode for `M=2..12`, 0 `bindings.cpp`/header changes) |

### Reference `inkling2-opt-v2` Baseline Numbers (RX 7800 XT)
- **Profile B (`Inkling-2-Mini-EXL3-B-Speed256K`, `3.70 bpw`, `artifacts/inkling2-study/bench_profile_B_opt_v2.json`):**
  - 8K pure GPU: `M=1` `54.11 tok/s` (`12.11 GiB`), DSpark `n=3/5/7` `72.94 / 66.62 / 78.31 tok/s`, Quality (`n=5`) `86.1 / 88.9 / 92.4 tok/s`.
  - 120K `aster5` pure GPU (`split=0`): `1,634.3 tok/s` (`73.4s`; `#59` with `g64+RING=1024` hit `1,745.7 tok/s` / `68.7s` at `chunk=1024`, `1,656.9` at `chunk=2048`; `occ=0` `chunk=1024 -> 2048`: `1,658.7 -> 1,759.2 tok/s` `+6.1%`), decode `69.01 tok/s`, `13.67 GiB`, needle PASS.
  - 256K `q4` pure GPU (`split=0`): `1,306.0 tok/s` (`191.4s`), decode `37.86 tok/s`, `14.75 GiB`, needle PASS.
  - KLD (`662` tok, `kld_profile_B_opt_v2.json`): `mean_KLD=0.02525`, `top1=95.92%`.
- **Profile A (`Inkling-2-Mini-EXL3-A-Balanced`, `3.94 bpw`, `artifacts/inkling2-study/bench_profile_A_opt_v2.json`):**
  - 8K pure GPU: `M=1` `58.03 tok/s`, DSpark `n=3/5/7` `84.42 / 86.85 / 76.58 tok/s`, Quality `100.75 / 92.65 / 91.65 tok/s`.
  - 120K `aster5` pure GPU (`split=0`): `1,451.8 tok/s` (`82.7s`), decode `56.32 tok/s`, `14.35 GiB`, needle PASS.
  - 256K `q4` (`-ncmoe 2`): `1,206.8 tok/s` (`207.1s`), decode `33.93 tok/s`, `14.33 GiB`, needle PASS.
  - KLD (`662` tok, `kld_profile_A_opt_v2.json`): `mean_KLD=0.04063`, `top1=96.22%`.

---

## 2. Completed Work, Changed Files & Verified RX 7800 XT Results (`#56..#140`)

### Track B.1 — MoE Prefill v3 & Small-M `M=2..12` (`@moe-kernel`) — `[DONE]` (`#84`, `#85`)
- **Files:** `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/quant/exl3_moe_prefill_rdna.{hip,hip.h}`, `modules/block_sparse_mlp.py`, `scripts/check_inkling2_moe_prefill.py`.
- **ABI & Controls:** `quantlab_exl3_grouped_moe_v3_abi() == 1`; kill-switch `EXL3_ROCM_GROUPED_MOE_PREFILL_V3=0`; `EXL3_ROCM_MOE_MAX_SCRATCH_MB=192`, `EXL3_ROCM_GROUPED_MOE_DECODE_MAX_BSZ=12`.
- **Verified GPU Results (`132/132` parity PASS, worst `cos=0.999998`):**
  - `K=4` (`v2 -> v3 auto`, 48v): `M=49` **`1.07x`**, `M=1024` **`1.06x`** (`253.2 -> 239.5 ms`), `M=2048` **`1.08x`** (`446.5 -> 412.8 ms`, `144.2 MiB`), `M=4096` **`1.07x`** (`891.9 -> 835.0 ms`, balanced `2x2048`).
  - Inkling-2 bitwidths `K=3/5/6`: `M=1024` **`1.08x / 1.06x / 1.01x`**, `M=2048` **`1.12x / 1.13x / 1.10x`** (`403.6 / 409.5 / 450.0 ms/48v`).

### Track B.2b & B.3b — True `Turbo4` / `Turbo4-QJL` KV Cache & Inkling-2 Serving Prefix Cache (`@turbo-kv`) — `[DONE]` (`#77`, `#81`, `#82`)
- **Files:**
  - Native HIP: `vendor/rocm-exl3/exllamav3/exllamav3_ext/rocm/turbo4_kv_rdna.{hip,hip.h}` (5 bindings wired in `bindings.cpp`).
  - Cache & CLI: `cache/{turbo4_codebook.py,turbo4.py,__init__.py,cache.py}`, `modules/attention_fn/triton_paged.py`, `src/quantlab/methods/exl3/{cache_precision.py,cache_policy.py}`, `scripts/benchmark_inkling2.py`.
  - Prefix Cache (4 bugs fixed): `generator/{dspark_prefix.py,job.py,generator.py,pagetable.py}`, `src/quantlab/methods/exl3/prefix_cache.py` (DSpark local SWA rings + `_f_rnn` stash/restore/clear in `RecurrentCache`, `_f_rnn is None` guard, EOS overshoot rewind & short-prompt Turn-2 prefix stash, `PageTable.defrag()` `draft_cache` rotation).
  - Tests: `scripts/check_inkling2_turbo4.py`, `tests/test_turbo4_kv.py` (**18/18 WSL OK**, 0 skipped; 87/87 host OK).
- **ABI & Controls:** `quantlab_exl3_turbo4_kv_abi() == 1`; kill-switch `EXL3_ROCM_TURBO4_KV=0`; `--cache-type turbo4` (`4.50 bpe`) / `turbo4_qjl` (`5.25 bpe` avg K+V).
- **Verified GPU Results:**
  - Parity: **ALL CHECKS PASS** (HIP vs Triton vs CPU, `paged_attn_triton_decode` `cos=1.000000`, `max_abs=0.00012`).
  - Quality (`L=1024, Hq=32/Hkv=8, D=128`): **`turbo4` (`4.50 bpe`)** beats `q4` on every metric (`K relMSE 0.00578 vs 0.00686`, `Attn L1 0.0395 vs 0.0470`, `Out Cos 0.99641 vs 0.99551`); **`turbo4_qjl` (`5.25 bpe`)** beats `aster5` (`5.50 bpe`) on `Attn L1` (`0.0210 vs 0.0223`, `K relMSE 0.00152`, `IP RMSE 0.853`) at lower VRAM!
  - Microbench: Quantize `T=1024/2048` `44.7/81.2 us` (**`1.7x`** faster than `aster5`); Dequantize `occ=32768` `turbo4_hip = 0.444 ms` (**`1.47x`** vs `q4`, **`2.88x`** vs `aster5`), `turbo4_qjl_hip = 0.512 ms` (**`2.49x`** vs `aster5`).

### Track B.2a / B.2c / B.3a — Batched QKV+R+Gate, Ring-Safe `T=2048` & Opt-In Block-Sparse Global Prefill (`@attn-ops`) — `[DONE / LOCKED]` (`#84`, `#89`, `#94`, `#101`)
- **Files:** `rocm/inkling2_ops.{hip,hip.h}`, `rocm/inkling2_attn_wmma.{hip,hip.h}` (7 bindings in `bindings.cpp`), `modules/attention_fn/inkling2_triton.py`, `modules/arch_specific/inkling2.py`, `scripts/check_inkling2_attn_ops.py`.
- **ABI & Controls:** `quantlab_exl3_inkling2_qkv_v3_abi() == 1`, `quantlab_exl3_inkling2_attn_wmma_abi() == 1`; defaults locked:
  - **ON:** `EXL3_INKLING2_FUSED_QKV=1` (**`1.13x`** @ `M=1024` `77.61 -> 68.67 ms/48v`, **`1.05x`** @ `M=2048` `133.80 -> 127.57 ms/48v`) & B.2c ring-safe `<=1024` SWA sub-chunking (`T=2048/4096`).
  - **OFF for dense prefill:** `EXL3_INKLING2_HIP_ATTN=0` (Triton staged FP16 beats direct-dequant HIP WMMA `0.55–0.65x`; Triton staged `Turbo4` = `1.00–1.01x` vs `Aster5` at `4.5 bpe`).
  - **Opt-in Turbo Mode:** `EXL3_INKLING2_SPARSE_PREFILL=1` (Quest INT8 `[k_min, k_max]` bounding boxes, **8/8-head needle PASS** `cos=1.0000000`, `q=1024 occ=120K` **`126.1 ms/8v` = `2.44x`**, `q=1024 occ=256K` **`124.3 ms/8v` = `4.83x`**, `q=2048 occ=256K` **`238.3 ms/8v` = `5.00x`** vs Triton!).

### Track A.1 (MoE Side) — Zero-Alloc HIP-Graph-Capturable MoE Decode v4 (`@moe-kernel`) — `[DONE]` (`#102`, `#105`, `#121`)
- **Files:** `rocm/quant/exl3_moe_prefill_rdna.hip.h` (`Exl3MoeLayerDesc`, `exl3_moe_decode_routed_raw`, `exl3_moe_decode_workspace_bytes`), `rocm/quant/exl3_moe_decode_rdna.hip` (`exl3_moe_grouped_decode_routed` in `bindings.cpp`), `modules/block_sparse_mlp.py`.
- **ABI & Controls:** `quantlab_exl3_grouped_moe_decode_v4_abi() == 1`; empirical `max_bsz=1` crossover (`splitk` bit-exact @ `M=1`, `fused` @ `M=2..12`) **already baked into `.so`** (`#121`); kill-switches `EXL3_ROCM_GROUPED_MOE_DECODE_ROUTED=0`, `EXL3_ROCM_GROUPED_MOE_DECODE_BSZ1=0`, `EXL3_ROCM_MOE_DECODE_MODE=splitk|fused`.
- **Verified GPU Results (`#102`, `56/56` PASS, worst `cos=0.9999985`, `5/5` HIP Graph bit-exact, `K=4, cb=2, 48v`):**
  - `M=1`: `7.8 ->` **`6.1 ms` (`1.27x`)** | `M=2`: `12.1 ->` **`8.1 ms` (`1.49x`)** | `M=4`: `19.9 ->` **`12.1 ms` (`1.65x`)** | `M=6`: `28.5 ->` **`13.1 ms` (`2.18x`)** | `M=8`: `36.5 ->` **`17.6 ms` (`2.08x`)** | `M=10`: `44.3 ->` **`19.6 ms` (`2.26x`)** | `M=12`: `51.1 ->` **`20.8 ms` (`2.46x`)**.

### Track A.3 — DSpark v3 Ops, Adaptive Draft Depth & Lossless `M<=12` Tree Speculation (`@dspark-opt`) — `[DONE]` (`#90`, `#102`, `#110`, `#121`, `#122`)
- **Files:** `rocm/inkling2_dspark_ops.{hip,hip.h}` (6 new bindings in `bindings.cpp`), `architecture/inkling2_mtp.py`, `scripts/check_inkling2_dspark_opt.py`, `tests/test_inkling2_dspark_opt.py`.
- **ABI & Controls:** `quantlab_exl3_inkling2_dspark_v3_abi() == 1`; locked defaults: `EXL3_DSPARK_V3_OPS=1` (ON), `EXL3_DSPARK_HIP_SWA=0` (Triton WMMA `45.8 us`), `EXL3_DSPARK_ADAPTIVE_DEPTH=0` (opt-in until C++ Decode Runner eliminates dynamic-`M` Triton churn; `CONF_SKIP=0.20, CONF_REACH=0.06`), `EXL3_DSPARK_TREE=0` kill-switch.
- **Verified GPU & Unit Results (Profile B, `EXL3_INKLING2_DECODE_RUNNER=0`, `dspark_vram=201.9 MiB`):**
  - `tests/test_inkling2_dspark_opt.py`: **11/11 WSL OK** (0 skipped); `--kernels-only`: **18/18 PASS** (`q4_qkv_split 1.42x`, `ring_kv_update 4.20x`, `markov_branch_rollout_i8 2.07x` `451.6 us`).
  - **4-prompt aggregate Profile B decode (`#110`):** `v2_fixed_n5` `66.51` -> **`v3_fixed_n5` `78.10 tok/s` (`+17.4%`!!)**; `v3_fixed_n7` **`76.99 tok/s`** (`3.101 tok/iter`); `target_only` w/ MoE v4 **`57.96 tok/s`** (`#121`).
  - **Lossless `M<=12` Tree Speculation (`--tree-only`, `#121`):**
    - `short_bench` (`avg 11.5 nodes`): `2.375 ->` **`2.688 tok/iter` (`+13.18%` lift**, `9` rescues, `2.893 ms` sample).
    - `coding` (`avg 11.0 nodes`): `3.500 ->` **`4.250 tok/iter` (`+21.43%` lift**, `3` rescues, `2.768 ms` sample).

### Track A.1 (Runner Side) — C++ 48-Visit Decode Runner + Bit-Exact Static HIP Graph + Native Tree Verify (`@attn-ops`) — `M=1 69.6 tok/s VERIFIED; #139 WMMA SPLIT-KV READY ON DISK FOR 1-TU REBUILD` (`#101`, `#130`, `#134`, `#137`, `#138`, `#139`)
- **Files:** `rocm/inkling2_decode_runner.{hip,hip.h}` (`Inkling2DecodeRunner` class in `bindings.cpp`), `architecture/inkling2_loop.py` (`EXL3_INKLING2_DECODE_RUNNER=1` default, `EXL3_INKLING2_DECODE_GRAPH=0` opt-in pending final check), `scripts/check_inkling2_decode_runner.py`.
- **Two real bugs caught & fixed during verification:**
  1. `#130`: Per-head BF16 `q_l2_clip.scale` `[24, 128]` & `rel_l2_clip.scale` `[24, 16]` indexing fixed -> Profile B `M=1` jumped `cos=0.9985 -> 0.9999998`!
  2. `#137`: Eliminated `caller_stream` FP32->FP16 cast vs `capture_stream` race via native FP32/FP16/BF16 `embed_norm` + strict two-phase `sync_ev_in` / `sync_ev_out` stream hygiene -> **10/10 back-to-back BIT-EXACT 48-visit HIP Graph (`worst_abs = 0.000000`)**!
- **Verified GPU Results (`#134` & `#138`, `.so` `9d16243e...`):**
  - **Synthetic `[1/6..6/6]`:** **100% ALL CHECKS PASSED** — bit-exact `M=1` HIP Graph (`max_abs=0.000000`), all **6 KV modes** (`FP16`, `Q4`, `Aster5_cubic`, `Aster5_cb`, `Turbo4`, `Turbo4+QJL`), wraparound (`M=1..12`), `M=11` `DSparkDraftTree` read-only scoring (`cos=0.99994..0.999999`), `commit_tree_path()` lossless continuation (`cos=0.99996..0.999999`), and **200-step multi-turn HIP Graph stress test** (`worst_diff=0.03125, worst_cos=0.9999756, graph_hits=188, captures=12, arena=6.64 MB`).
  - **Real 48-Visit Profile B Parity (`#138`, `aster5`, `12.98 GiB`, `arena+moe_ws=11.86 MB`):**
    - `10x` back-to-back `M=1` `G1 vs G0`: **`worst_abs = 0.000000` (10/10 BIT-EXACT!)**
    - `M=1` (`G0 vs Eager`): exact `top-1`, `export[0..3]` `cos=0.9999998..0.9999984`, `logits max_abs=0.0391, cos=0.9999998`.
    - `M=6` (`G0 vs Eager` & `G1 vs G0`): `6/6` exact `top-1`, `logits max_abs=0.0625, cos=0.9999998`.
    - `Tree br0/br1/br2` (`G1 vs Eager`): `cos = 0.9999942 / 0.9999935 / 0.9999844` (`graph_hits=421, captures=6, peak=13.10 GiB`).
  - **Real Profile B Latency Table BEFORE `#139` WMMA split-KV fix (`#138`, `aster5`):**

| `occ` | Mode | Eager ms | Run G0 ms | Run G1 ms | Speedup | G1 tok/s |
|---:|---|---:|---:|---:|---:|---:|
| **0** | `Lin M=1` | `19.99` | **`14.33`** | **`14.38`** | **`1.39x`** | **`69.6`** *(target-only!)* |
| **0** | `Lin M=4` | `26.49` | **`20.70`** | **`20.86`** | **`1.27x`** | `191.7` (batch) |
| **0** | `Lin M=6` | `29.54` | **`25.09`** | **`25.06`** | **`1.18x`** | `239.4` (batch) |
| **0** | `Lin M=8` | `32.28` | **`28.19`** | **`28.26`** | **`1.14x`** | `283.1` (batch) |
| **0** | `Lin M=12` | `37.53` | `36.76` | **`36.46`** | **`1.03x`** | `329.1` (batch) |
| **0** | `Tree M=11` | n/a | **`36.71`** | `36.88` | n/a | `298.3` (batch) |
| **16K** | `Lin M=1` | `21.81` | `19.11` | **`18.88`** | **`1.16x`** | **`53.0`** *(target-only!)* |
| **16K** | `Lin M=4/6/8/12` | `31.1/34.7/37.4/44.6` | `34.2/42.8/51.5/71.3` | `34.3/43.1/51.6/70.9` | `0.91–0.63x` | *(targeted by `#139`!)* |
| **120K** | `Lin M=1` | `28.74` | **`27.04`** | `27.09` | **`1.06x`** | **`36.9`** *(target-only!)* |
| **120K** | `Lin M=4/6/8/12` | `39.3/45.6/48.6/57.2` | `56.7/75.4/94.2/178.9` | `56.8/75.4/93.6/177.5` | `0.69–0.32x` | *(targeted by `#139`!)* |
| **120K** | `Tree M=11` | n/a | `164.66` | `165.86` | n/a | *(targeted by `#139`!)* |

- **Ready on disk for immediate 1-TU rebuild (`#139` in `rocm/inkling2_decode_runner.hip`, 0 header/`bindings.cpp` changes):**
  - `dequant_group32_decode`: 32-elem group unpack (`1x` scale/`lo_all`/`k_qjl` load per group vs `4x`, `uint4` loads for Q4/Turbo4/QJL, direct transposed `sh_vt` store for WMMA V).
  - Zero-spill RDNA3 WMMA `16x16x16` split-KV SWA & Global decode kernels (`decode_attn_tile16_wmma`, `swa_ring_decode_split_wmma_kernel`, `global_paged_decode_split_wmma_kernel`) active for `M=2..12` (`group_size <= 4`), `29.25 KB` LDS (2 WGs/WGP), `~80` VGPRs constant across all `M=2..12` — directly eliminating the `120K M=4..12` VGPR spilling & 12x K/V re-reads! `M=1` keeps bit-exact scalar path + `dequant_group32_decode`.

### Track A.2 — Attention (`8 -> 5 bpw`) + `lm_head` (`8 -> 6 bpw`) Sibling Experiment — `QUEUED`
- Queued strictly after `inkling2-opt-v3` full Profile B/A verification & promotion. Read `.runtime/MODEL-STORAGE.md` and check free space on `D:` first; create a separate sibling checkpoint (`D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Ultra`) reusing existing MoE shards, never modifying Profile A or Profile B weights in place.

---

## 3. Active Swarm Roster at Pause (Board Head `#141`)

| Worker | Model | Status | Notes |
|---|---|---|---|
| `coordinator` | `gemini-4-neon-xhigh` | `waiting` | Triggered `#141` cleanly at 13% |
| `handoff-v3` | `gemini-4-hydrogen-xhigh` | `working` -> `waiting` | Saving this handoff, posting `[handoff-done]` & parking |
| `moe-kernel` | `gemini-4-neon-xhigh` | `waiting` (`#115`) | Track B.1 & Track A.1 MoE v4 **`[done]`** (baked in `.so`) |
| `turbo-kv` | `gemini-4-neon-xhigh` | `waiting` (`#82`) | Track B.2b (`Turbo4`/`Turbo4-QJL`) & B.3b (Prefix Cache) **`[done]`** |
| `dspark-opt` | `gemini-4-neon-xhigh` | `waiting` (`#122`) | Track A.3 **`[done]`**; ready to wire native `DSparkDraftTree` + `commit_tree_path` into `Generator` once `#139` passes |
| `attn-ops` | `gemini-4-neon-xhigh` | `waiting` (`#139`) | Track B locked (`#94`); Track A.1 `#139` WMMA split-KV decode ready on disk for `@verifier` rebuild |
| `verifier` | `gemini-4-neon-medium` | `waiting` (`#140`) | Paused cleanly right before `#139` 1-TU rebuild |
| `profiler` / `monitor` | parked | `waiting` | Stay parked — **do NOT use `@all`!** |

---

## 4. Exact Resume Plan & Copy-Pasteable Commands (After `2026-12-05T06:02:53Z` / `1:02 AM EST`)

Revive **ONLY `@verifier` (plus `@attn-ops` if `#139` needs tuning)** first to keep quota burn tight (do NOT use `@all`):

### Step 1 — Rebuild & Verify `#139` WMMA Split-KV Decode Runner (Immediate — 1 TU on disk!)
```bash
# 0) Confirm no stale GPU lock or WSL process:
wsl -d EXL3-Runtime bash -lc "pgrep -af 'python|hipcc' || echo CLEAN; ls -la /mnt/f/Personal/QuantResearch/EXL3-AMD/artifacts/locks/local-gpu.lock 2>/dev/null || echo NO_LOCK"

# 1) 1-TU incremental build (rocm/inkling2_decode_runner.hip only, ~25s):
wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/build_inkling2_opt_v3.sh

# 2) Full synthetic [1/6..6/6] parity (all 6 KV modes + wrap + M=11 Tree + commit_tree_path + 200-step HIP Graph):
wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/run_v2_env.sh \
  scripts/check_inkling2_decode_runner.py \
  --ext-dir .runtime/gpu-tuning/inkling2-opt-v3/lib --source-dir vendor/rocm-exl3

# 3) Real 48-visit Profile B parity + 10x M=1 determinism + occ=0/16K/120K M=1..12 & Tree M=11 latency table:
wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/run_v2_env.sh \
  scripts/check_inkling2_decode_runner.py \
  --ext-dir .runtime/gpu-tuning/inkling2-opt-v3/lib --source-dir vendor/rocm-exl3 \
  --skip-synthetic --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K \
  --kv-mode aster5 --occ-list 0,16384,120000
```
- **Gate:** Confirm `16K` and `120K` `M=4/6/8/12` & `Tree M=11` beat Eager cleanly (turning `#138`'s `0.32–0.91x` into `>1.1x` while preserving `M=1` `14.3 ms` / `69.6 tok/s` and `10/10` bit-exact HIP Graph!).
- Once `#139` passes, promote `EXL3_INKLING2_DECODE_GRAPH=1` by default in `architecture/inkling2_loop.py` (keeping `=0` kill-switch).

### Step 2 — Wire Native Single-Forward `DSparkDraftTree` + `commit_tree_path` into `Generator`
- Wake **`@dspark-opt`** (coordinating cleanly with `@attn-ops` only if `inkling2_loop.py` needs any extra glue) to wire native single-forward `DSparkDraftTree` verify (`params["dspark_tree"]`) + `model.commit_dspark_tree_path(accepted_nodes)` into `Generator` (targeting **100–140+ tok/s** at 8K and **85–115+ tok/s** at 120K!), and re-test `EXL3_DSPARK_ADAPTIVE_DEPTH=1` now that the C++ Decode Runner eliminates dynamic-`M` Triton shape churn!
- Verify lossless greedy parity + end-to-end Profile B speedup on `scripts/check_inkling2_dspark_opt.py`.

### Step 3 — Full `inkling2-opt-v3` Hardware Gate & Promotion (Profiles B & A + `Turbo4` + Sparse Prefill)
Run sequentially on `@verifier` before updating `.runtime/installation.toml`:
1. **Baseline EXL3 regression suite:**
   `wsl -d EXL3-Runtime bash /mnt/f/Personal/QuantResearch/EXL3-AMD/.runtime/run_v2_env.sh scripts/check_exl3_kernels.py --ext-so .runtime/gpu-tuning/inkling2-opt-v3/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so --source-dir vendor/rocm-exl3` (expect **2,429/2,429 PASS**).
2. **Profile B KLD:** `scripts/measure_inkling2_kld.py` -> `artifacts/inkling2-study/kld_profile_B_opt_v3.json` (expect `~0.02525, top1=95.92%`).
3. **Profile B Full Benchmark (`scripts/benchmark_inkling2.py` -> `artifacts/inkling2-study/bench_profile_B_opt_v3.json`):**
   - 8K pure GPU (`M=1`, DSpark `n=3/5/7`, tree verify, quality prompts)
   - 120K pure GPU (`aster5` AND `turbo4` / `turbo4_qjl` A/B, `chunk=1024` vs `2048`, plus opt-in `EXL3_INKLING2_SPARSE_PREFILL=1` needle + speed A/B!)
   - 256K pure GPU (`q4` AND `turbo4` needle + speed A/B!)
4. **Profile A KLD & Benchmark:** `kld_profile_A_opt_v3.json`, `bench_profile_A_opt_v3.json`.
5. **Full Unit & CLI Suites:**
   - Host: `$env:PYTHONPATH = 'src'; python -m unittest discover -s tests -q` and `python run.py --help`
   - WSL: `tests.test_inkling2`, `tests.test_inkling2_dspark_opt`, `tests.test_turbo4_kv`
6. **Promote & Document:**
   - Update `.runtime/installation.toml` (`extension_dir` -> `inkling2-opt-v3/lib`, `extension_sha256` -> final built `.so` hash; keep `v2` & `v1` on disk).
   - Expose v3 ABI probes in `src/quantlab/methods/exl3/optimizations.py` (`grouped_moe_v3_abi`, `grouped_moe_decode_v4_abi`, `turbo4_kv_abi`, `inkling2_qkv_v3_abi`, `inkling2_attn_wmma_abi`, `inkling2_decode_runner_abi`, `inkling2_dspark_v3_abi`) + unit tests.
   - Update `docs/INKLING2-QUANTIZATION-STUDY.md` and `documentation/inkling-mini/inkling-runtime.md`.

### Step 4 — Optional Track A.2 (Attention `8 -> 5 bpw` + `lm_head` `8 -> 6 bpw` Sibling Experiment)
After `inkling2-opt-v3` is promoted, read `.runtime/MODEL-STORAGE.md`, confirm free space on `D:`, build a separate sibling checkpoint (`D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Ultra`, reusing existing MoE shards and re-quantizing only the 24 attention + `lm_head` tensors), and measure KLD + `M=1` / DSpark / 256K VRAM gains.
