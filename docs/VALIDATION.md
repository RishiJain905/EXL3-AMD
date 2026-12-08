# Release validation

## Qwen4 EXL3 vs Unsloth GGUF at matched size: 2026-12-07

RX 7800 XT (gfx1101), WSL ROCm 7.2, build `qwen4-ops-v2`.

**Method.** All models are scored on the six Phase 0 prompts (4,929 tokens) against the same BF16
reference logits, with the IQ4_NL engram and `EXL3_QWEN4_DETERMINISTIC=1`.
- **EXL3:** `eval_qwen4_kld.py --chunk 128`.
- **GGUF:** `scripts/gguf_to_hf_qwen4.py` dequantizes Unsloth's UD quant (shard 1; shard 2 is the shared engram) to an HF checkpoint. `verify_qwen4_real_parity.py` then scores it on the engine's unquantized path. The converter's check: every F32/F16/BF16 tensor equals the BF16 checkpoint exactly; quantized types show their expected relative error (IQ2_XS 0.32, IQ2_S 0.26-0.28, IQ3_XXS 0.19, IQ3_S 0.14, Q4_K 0.085, Q5_K 0.046, Q6_K 0.027, Q8_0 0.009). MTP tensors are copied from BF16 (Unsloth packs the MTP input fusion differently); scoring does not use them.
- **Bias toward GGUF:** llama.cpp also quantizes activations to Q8 in its matmuls, which this path does not do.
- **GPU size:** all weights except the token embedding (both runtimes keep it on the host), MTP included.
- **KLD:** token-weighted over all positions (long_code dominates); assistant-only is the mean over the six prompts.
- **Unsloth's published numbers** (11 private sets, llama.cpp) are on a different scale: their UD-IQ2_XS mean KLD is 0.16, while ours is 1.10 on the same weights. The ratio IQ2_M / IQ2_XS agrees: 0.67 for theirs, 0.71 all-position and 0.58 assistant-only for ours.

| Model | GPU GB | KLD all | top-1 all | KLD asst | top-1 asst |
|---|---|---|---|---|---|
| BF16 weights (engine floor) | - | 0.385 | 88.4% | 0.018 | 98.3% |
| GGUF UD-IQ2_XS | 12.66 | 1.105 | 76.7% | 0.117 | 89.3% |
| EXL3 p2 (experts 2 bit L0-14, 3 bit L15-39) | 12.83 | **0.865** | **79.2%** | **0.104** | **89.7%** |
| EXL3 p2s (p2 + 3-bit down_proj L0-14, spliced from p1) | 13.34 | 0.749 | 80.4% | 0.082 | 91.6% |
| EXL3 p1 (experts 3 bit) | 14.34 | **0.655** | **83.0%** | **0.053** | **93.1%** |
| GGUF UD-IQ2_M | 14.80 | 0.787 | 80.5% | 0.068 | 92.6% |

- **EXL3 vs GGUF at matched size:** EXL3 wins both pairs on every aggregate.
  - p2 vs UD-IQ2_XS: 22% lower all-position KLD at +1.3% size.
  - p1 vs UD-IQ2_M: 17% lower all-position KLD and 22% lower assistant KLD, at 3% smaller.
  - Per prompt, GGUF is better on the assistant turns of the short coding and math prompts (p2 vs IQ2_XS) and on long_code's assistant turn (p1 vs IQ2_M).
  - These are six prompts, so differences under about 10% are within noise.
- **Allocation:** within a layer, Unsloth gives `down_proj` one step more than gate/up (IQ2_XS: L0-23 IQ2_XS/IQ2_S, L24-39 IQ2_S/IQ3_XXS; IQ2_M: L0-7 IQ2_S/IQ3_XXS, L8-39 IQ3_XXS/IQ3_S).
  - p2s tests that: the existing p1 down_proj tensors replace p2's in layers 0-14. The grouped MoE kernels take per-projection bit widths.
  - It spends 34% of the p2-to-p1 bytes and recovers 55% of the all-position and 43% of the assistant KLD gap. Down_proj bits are worth about 1.3-1.6x the average expert bit, and about 2.5x an early gate/up bit.
  - p2s also beats UD-IQ2_M on all-position KLD at 1.46 GB less (assistant KLD 0.082 vs 0.068).
  - A spliced tensor was quantized with Hessians from p1's 3-bit upstream, so p2s approximates a direct conversion.
- **Converter:** `convert_qwen4_exl3.py --expert-down-bits` now sets down_proj bits per layer.

**Serving check with a 2.9k-token prefix** (`scripts/check_qwen4_serving.py`, p1-mtp-out, `serve -c 8192
--mtp 2`, desktop holding 0.96 GB of VRAM). Nothing runtime-related has changed since Phase 6.
- **Default `--gpu-memory-fraction 0.90`** (15.27 GB allocator limit): the 2,925-token prompt fails with `OutOfMemoryError`, with or without the prefix cache. After load the allocator holds 14.89 GB, and warmup already peaks at the limit, which leaves about 0.4 GB for prefill working memory. The monitor guard (`--max-gpu-memory-fraction 0.95`) also stopped one start during warmup.
- **`--gpu-memory-fraction 0.95 --max-gpu-memory-fraction 0.98`:** all checks PASS. The second request reuses 2,816 cached tokens, and time to first token drops from 1.81 s to 0.19 s. Decode is 56-58 tok/s.
- **Effect:** at defaults, p1 with MTP serves only short prompts. The lower-bit recipe, a quantized QSA cache, and a bounded QSA prefill are the fixes (long-context plan).

## Qwen4 Phase 6: memory fallbacks and serving: 2026-12-07

Model `.runtime/qwen4-convert/p1-mtp-out`, RX 7800 XT (gfx1101), WSL ROCm 7.2, build
`qwen4-ops-v2` (SHA-256 `699f5a3d...cdae`).

**Per-architecture native build.** `[runtime.architectures."<architecture>"]` in the
installation names an `extension_dir` / `extension_sha256` used when the model's `config.json`
lists that architecture (`launch_runtime.select_extension`; registration validates and carries
the tables). The local installation maps `Qwen4MoeForConditionalGeneration` to `qwen4-ops-v2`.
The default build (opt-v3, Inkling2 and every other model) is unchanged. `run.py generate` on
Qwen4: 40.6 tok/s on the default build, 55.8 on `qwen4-ops-v2`.

**MTP in the generator and server.** The MTP draft now returns its own pre-mixer residual (the
mixer is a pass-through in `forward`), which the generator feeds back as the next draft's
`target_hidden`. `Qwen4MTPModel.head_input` applies the MTP mixer before the target's head
(`sample_from_state`, and `spec_sampling.SpecRound` for drafts that define it). `run.py
generate --mtp 2`: 74.9 tok/s (55.8 without MTP).

**Serving** (`scripts/check_qwen4_serving.py` against `run.py serve -c 8192 --mtp 2
--prefix-cache on`): all checks PASS.
- `reasoning_effort` `off` gives "391" with no reasoning.
- `low` splits `reasoning_content` and gives the same answer.
- `medium`, which the Qwen4 template rejects, returns 400.
- A sampled stream (temperature 0.7, top-k 20, top-p 0.95) completes.
- Prefix reuse: the second request sharing a 684-token prefix reports 512 cached tokens. Time to first token drops from 0.57 to 0.23 s; decode is 73 tok/s.
- With the prefix cache off, the answers are equivalent but not identical, as uncached runs already vary from run to run (multi-row MoE).
- The PLE state stash now copies (`to("cpu", copy = True)`): on a CPU state, `.cpu()` aliased the slot. The new unit test `test_ple_state_stash_round_trip` covers it.

**Context capacity** (load-time allocation, `generate`, `--gpu-memory-fraction 0.94`):

| Context | MTP | Allocated after load | Outcome |
| --- | --- | --- | --- |
| 32768 | 2 | 15.53 GB | short prompt PASS (98.9 tok/s) |
| 40960 | 2 | 15.77 GB | stopped by the adapter guard (`--max-gpu-memory-fraction 0.98`) |
| 40960 | 0 | 15.07 GB | PASS, 59.1 tok/s |
| 49152 | 0 | 15.29 GB | PASS, 53.5 tok/s |

- Cache cost is 29.6 KB per token. Each of the 10 QSA layers and the MTP layer holds FP16 K/V (2,048 B), FP32 raw indexer keys (512 B) and FP32 pooled keys (128 B).
- The MTP layer adds about 0.7 GB.
- The binding limit is the whole adapter, not PyTorch's cap. Of 16.96 GB dedicated, the desktop used 0.42 GB and the HIP runtime about 0.6 GB on top of PyTorch's reserve.
- A 30,731-token prompt at `-c 32768 --mtp 2` was stopped by the adapter guard during prefill (16.74 GB in use).
- Near-full prompts at the defaults (0.90 / 0.95) fail too. A 15,104-token prompt at `-c 16384 --mtp 2` runs out of memory at PyTorch's 14.22 GiB cap during prefill. A 37,114-token prompt at `-c 40960 --mtp 0` is stopped by the adapter guard.
- The load-time numbers above leave out prefill working memory. The torch QSA prefill builds `(heads, chunk, context)` score and mask tensors, so it grows with context.
- Usable context at the defaults is therefore well under 16k with MTP and under 37k without it. The exact ceiling was not bisected.
- Quantized KV is not implemented for the QSA layers. `--cache-type q8` and similar are now refused with a clear error instead of silently storing FP16.

**CPU expert offload.** `--moe-cpu-split K` (tail K experts per layer on the CPU worker, with dynamic hot/cold placement) failed through `run.py` (observed on Qwen4; Inkling2 loads with it after the fix). The spawned worker takes the parent's `sys.path`, which lacked the build directory, so it tried a JIT build. The backend scripts now put the extension directory on `sys.path`. Qwen4 output stays coherent.

| `--moe-cpu-split` | MTP | Allocated (4k ctx) | Decode (400 tokens) |
| --- | --- | --- | --- |
| 0 | 0 | 14.08 GB | 56.5 tok/s |
| 16 | 0 | 13.32 GB | 31.4 tok/s |
| 32 | 0 | 12.57 GB | 28.7 tok/s |
| 64 | 0 | 11.06 GB | 26.4 tok/s |
| 32 | 2 | 13.12 GB | 21.9 tok/s |

The cost is mostly fixed, not per offloaded expert: even 16 experts costs about 45%. A split layer leaves the fused routed-MoE decode path (`BlockSparseMLP` requires `cpu_split_first is None` for it) and waits on the CPU worker every layer. The scope expected a VRAM hot set to recover most of the offload cost, and this does not meet that. Offload is a memory fallback for longer contexts or smaller cards, not a speedup. MTP does not help on top of it. Recovering the cost needs the fused kernel to skip CPU-resident experts.

**Tests.** Host unit suite: 934 tests OK (89 skipped). Qwen4 unit tests in WSL: 20 OK.

**Limits.**
- Context limits are environment-dependent: other GPU users on the Windows desktop lower them.
- Offload at long context: a 30,731-token prompt at `-c 32768 --mtp 0 --moe-cpu-split 64` used 12.4 GB of VRAM, but the host-memory guard stopped it during prefill (12.6 GB process-group RSS). The CPU expert worker's RAM comes on top of the memory-mapped engram.
- Inkling2 (`Inkling-2-Mini-EXL3-A-Balanced`) through `run.py generate` fails its warmup logits-shape check, with or without `--moe-cpu-split`. It fails identically on `dev-latest` (fe2e29f), so it predates the Qwen4 branch. It is not diagnosed here.
- The serving check was extended to a ~3k-token shared prefix (past the index budget). It is not yet re-run: the GPU is busy with a conversion.
- The prefix-cache comparison is a single prompt pair.
- Offload speed was measured at 4k context on one prompt.

## Qwen4 Phase 5: MTP speculative decoding: 2026-12-07

**MTP weights.** The checkpoint carries the MTP layer (31 `mtp.*` tensors, 0.859 B parameters,
in shards 31-33). It is one QSA decoder layer with gated-residual sites and MoE, plus input
fusion (`fc_embedding`, `fc_hidden`, grouped `pre_fc_norm_*`) and its own mixer, as
transformers' `MtpLayerHC`. `scripts/convert_qwen4_exl3.py --resume --add-mtp` adds its tensors
to the finished job's strategy (MTP routed experts 4 bits via `--mtp-expert-bits`, other roles
as the trunk) and runs the converter's side-model path, which quantizes the MTP layer without
calibration and compiles to a new directory, `.runtime/qwen4-convert/p1-mtp-out` (15 GB; MTP
0.40 GiB). The resume re-quantized the trunk's final mixer and head (the job checkpoint
preceded them). New trunk, KLD against BF16 at 128-token prefill: coding 0.028, math 0.010,
systems 0.077, tool_call 0.037, multilingual 0.076, long_code 0.106 (the top of its range);
key check PASS; VRAM 13.14 GiB, 13.58 GiB with the MTP layer and its cache loaded.

**Engine.**
- `Qwen4MTPModel` (`architecture/qwen4.py`, the config's `mtp` component): `Qwen4MTPInput`
  (e = e_proj(enorm(embed(t))), h = h_proj(hnorm(R)) per 2048-wide stream, h + e), one QSA
  block from the trunk's block builder (`_qwen4_block`, now shared), and the MTP mixer; the
  target's embedding and lm_head are borrowed (`attach_to`).
- The target's final mixer exports its input (the 8192-wide pre-mixer residual) when asked
  (`export_state_norm_keys`).
- PLE rollback: a forward with `recurrent_history` records its window and token history, and
  `Qwen4PLELayerState.rewind(n)` restores the state n tokens before its end (unit test).
- `scripts/qwen4_engine.py`: `load(..., max_history = K)` sizes the recurrent history.

**Draft quality** (`scripts/check_qwen4_mtp.py`, teacher forced: the draft at position p takes
token p and the target's residual at p - 1, and its prediction is compared with the target's at
p, the acceptance of one draft per round). Assistant positions, draft vs quantized target:
coding 94%, math 98%, systems 75%, tool_call 99%, multilingual 79%, long_code 69% (all
positions, including user turns: 45-77%).

**Speculative decoding** (`scripts/qwen4_spec_decode.py`, standalone loop; the draft takes the
tokens confirmed since its last round with the target's residuals, chains K - 1 drafts on its
own pre-mixer residual; the target verifies K + 1 tokens with recurrent history, rewinds GDN
and PLE by the rejected count). 160 tokens, interleaved plain then speculative per process:

| Prompt | Plain tok/s | K = 1 | K = 2 | K = 3 | K = 4 |
|---|---:|---:|---:|---:|---:|
| coding | 50-54 | 76.4 (1.45x, 1.85 tok/round) | 76.7 (1.54x, 2.24) | 32.9 | 55.7 (2.09) |
| math | 53-54 | 70.0 (1.30x, 1.73) | 78.6 (1.49x, 2.30) | 42.7 | |
| systems | 52-54 | 74.0 (1.37x, 1.83) | 72.6 (1.40x, 2.12) | 39.6 | 57.0 (2.15) |
| multilingual | 53-58 | 79.0 (1.37x, 1.85) | 72.2 (1.35x, 2.09) | 44.1 | |

Draft acceptance: K = 1 73-86%, K = 2 56-65% per draft, K = 4 27-29%. K = 3 verifies 4 rows,
which the small-M kernels for 5/6-bit projections do not take (they cover 2, 3 and 5 rows), so
every such linear falls back to one call per row. K = 2 is the best greedy setting (mean
1.45x).

Sampling (temperature 0.7, top-k 20, top-p 0.95; exact speculative sampling with the repo's
`spec_sampling.filtered_probs` / `speculative_verify`: accept with min(1, p/q), resample from
max(0, p - q), bonus from p): coding K = 1 1.45-1.54x over four seeds (acceptance 80-90%),
K = 2 1.37-1.53x; systems K = 1 1.48x, K = 2 1.22x. Plain sampling runs at 40-45 tok/s here
because this reference sampler filters the full vocabulary in PyTorch each step.

**Output quality.** Greedy speculative output is not token-identical to single-row greedy
decoding: verification runs K + 1 rows, and multi-row numerics (GDN's multi-token kernels,
amplified by MoE routing near-ties; per-module trace in `.runtime/debug_verify_mod.py`)
resolve some tokens differently, as prefill does run to run. Both continuations score alike
under the target (teacher forced): mean log-probability per token, plain vs speculative,
coding -0.157 / -0.165, math -0.249 / -0.473 and -0.372 / -0.322, systems -0.336 / -0.314,
multilingual -0.293 / -0.178, with differences in both directions; both pick the target's
argmax 92-99% of the time. Sampled coding continuations over four seeds at K = 2: mean -0.52
plain, -0.51 speculative.

**Limits.** The loop is standalone; generator and serving integration is Phase 6. The MTP layer
is quantized without calibration. Speculative output is equivalent in quality, not identical,
to single-row decoding.

## Qwen4 Phase 4 exit: 2026-12-07

- **Fused norm + RoPE verified on real weights.** `check_qwen4_qsa_sparse.py --compare rope`
  runs every QSA layer through both paths on the same input during decode and counts the
  `ext.rope` calls: active in all 10 layers, worst output difference 1.46e-3 (FP16 rounding),
  on the coding prompt (dense path) and on long_code. Applying the same fusion to the sparse
  path (past the budget) measured no gain (43.2 / 42.3 tok/s off, 42.7 / 41.0 on) and was not
  kept.
- **GEMV split-K warps.** The heuristic is already the best setting for Qwen4 decode (default
  54.6 / 54.0 tok/s; 16 warps the same; 8 warps 52.2 / 53.1; 4 warps 49.2 / 48.4; LDS core
  44.2 / 44.7).
- **Operations per decode step** (`scripts/count_qwen4_dispatches.py`, coding prompt): 413
  quantized-linear calls (one-row EXL3 GEMV: input rotation, split-K dot, output rotation, so
  about 1,240 kernels), 685 other native calls, and 720 PyTorch ops on GPU tensors (303 dtype
  conversions, 251 reshape/slice ops, many of which launch no kernel). Roughly 2,000-2,600
  operations, so with 2-3 us per dispatch about half of the ~17 ms step is per-kernel cost.
- **Decode** (greedy, host sync per token): 57.2-57.5 tok/s at 166 tokens (Phase 3 exit:
  49.6-49.8), 40.1-42.2 tok/s at 4k (Phase 3 exit: 40.9-42.1; the dense-path change does not
  apply there).
- **Host gap.** Eager decode is GPU-bound: a captured step replays in 17.4 ms against 18.0 ms
  eager, so the host adds about 0.6 ms (3%) per token.

**Deferred, with the measured reasons.**
- Whole-step graph capture: about 3%; blockers are the CPU token embedding, the PLE's host
  hashing and host-indexed conv state, and host-derived positions in QSA.
- The fixed cost of one-row EXL3 linears (three kernels per call, ~413 calls per token): folding
  the input rotation into the split-K dot kernel would remove one kernel per call, but changes
  the inherited GEMV that every model uses at one row.

## Qwen4 Phase 4, step 2: fused QSA norm + RoPE below the index budget: 2026-12-07

On the dense QSA path (sequence within the 2048-token budget) the q/k RMSNorms and the partial
NeoX RoPE were about ten PyTorch ops per layer, and the indexer query's norm and RoPE were
computed although dense attention does not use them. Now:

- `ext.rope` (the fused norm + RoPE kernel of standard Attention layers) normalises q and k with
  the raw BF16 norm weights plus `norm_constant_bias` 1 (the stored FP32 weights are used as BF16
  only when that conversion is exact, checked per tensor at load), rotates the first 64 of 256
  dims, and reads positions from the device sequence lengths. Its inputs are FP16, so q/k are
  rounded before the norm rather than after it. `EXL3_QWEN4_QSA_FUSED_ROPE=0` restores the
  PyTorch ops.
- The indexer query is computed only on the sparse path.

Checks: cache checks pass (tiny checkpoint and its EXL3 conversion; per-layer comparison against
the uncached PyTorch path); `check_qwen4_qsa_sparse.py` identical selections, worst 3.4e-4.
35B KLD against BF16, assistant positions, 128-token prefill: coding 0.025, math 0.011, systems
0.071, tool_call 0.029, multilingual 0.071, long_code 0.082. Token-by-token decode: systems
0.077, coding 0.027 (against the previous decode: assistant KLD 0.008-0.011, the rounding
change). QSA 5.6-5.8 -> 4.0 ms per token (profiled). Decode at 166 tokens, interleaved
off/on/off/on: 49.6, 54.9, 50.1, 55.0 tok/s.

A first version of the change never ran (the projections emit FP32 and the dtype guard fell
back; the stored norm weights are FP32), which a call count and the unchanged decode logits
showed; the numbers above are from the active path.

## Qwen4 Phase 4, step 1: decode-graph ceiling and where the GPU time goes: 2026-12-07

Phase 4 was scoped as capturing the decode step in a HIP graph, on the premise that eager
decode is launch-bound. Measured on the Phase 3 exit build (`qwen4-ops-v2`, 166-token context,
one decode position; experiment scripts in `.runtime/exp_graph_*.py`, `exp_block_split.py`,
`exp_qsa_split.py`):

- **Ceiling.** Modules after the CPU-resident token embedding, captured unchanged and
  replayed: 17.4 ms per step against 18.0 ms eager (PLE left out of both; the PLE's host
  hashing and its host-indexed conv state are the only capture blockers, besides the CPU
  embedding). A full graph would save about 3%.
- **Dispatch cost.** A trivial kernel costs 2.1-3.0 us on the GPU, eager or replayed, so the
  ~17 ms is kernel execution, not launch overhead. An empty graph replays in 0.7 us, but a
  graph holding a few small kernels pays a fixed submission latency of roughly 20-30 us per
  replay, so small pieces were timed with 20 copies per graph.
- **GPU time per call** (net):

| Part | GPU time | Calls per token |
|---|---:|---:|
| GDN block (2 HC sites, GDN, MoE) | 333 us | 30 |
| QSA block (2 HC sites, QSA, MoE) | 551 us | 10 |
| QSA attention, short context | 318 us (projections 121; four norms ~80, three RoPEs ~86, cos/sin 16, cache write 19, paged attention 25) | 10 |
| GDN attention | 100 us (projections 74) | 30 |
| MoE | 104 us (shared expert 35) | 40 |
| HC mix (norm, down, silu, up, mix, inject) | 52 us (down 20, up 12) | 81 |
| HC residual write | 4.4 us | 80 |

  The weight read per token is about 1.9 GB, about 3 ms at the card's bandwidth, so the
  remaining time is kernel efficiency: unfused PyTorch glue in QSA, and EXL3 GEMVs on narrow
  shapes (the HC down projection, 8192 -> 256 at 6 bits, reads 1.6 MB in 20 us).

The capture refactor is deferred: about 3% does not justify making every module
capture-safe now. Phase 4 instead targets the measured GPU time, starting with QSA's glue.

## Qwen4 Phase 3 exit: 2026-12-07

Sweep on Qwen4's default library `qwen4-ops-v2` (SHA-256 `699f5a3d...cdae`), converted profile-1
model, RX 7800 XT / gfx1101, WSL.

- **Kernel validators** (`scripts/check_exl3_kernels.py`): gated-norm-act 72, qwen4-hc 15,
  sigmoid-gate 27, gdn-recurrent 75, gdn-conv 60, smallm 408, hgemm 56, narrow-gemm 119: all
  pass. (packed-prefill, mlp-pair, head-tiled, attention-schedule and kv-cache cannot run in
  this environment on any build; see the shared-gate fix section.)
- **Real-weight module checks:** `check_qwen4_moe_routed.py` (40 layers, median relative
  difference 0.0, max 1.3e-4) and `check_qwen4_qsa_sparse.py` (identical selections in 10
  layers x 8 steps, worst 3.2e-4): pass.
- **Tiny replay** (worst layer p95 1.17%, same top-1 100%, n-gram rows exact, controls
  detected) and **cache checks** on the tiny checkpoint and its EXL3 conversion: pass.
- **KLD against BF16**, assistant positions, prefill in 128-token chunks / token by token:

| Prompt | Prefill KLD | Prefill top-1 | Decode KLD | Decode top-1 | Phase 2 range (KLD) |
|---|---:|---:|---:|---:|---|
| coding | 0.026 | 95.0% | 0.025 | 94.1% | 0.027-0.029 |
| math | 0.011 | 100% | 0.007 | 100% | 0.011-0.012 |
| systems | 0.068 | 91.4% | 0.075 | 92.6% | 0.069-0.088 |
| tool_call | 0.031 | 96.8% | 0.034 | 96.8% | 0.033-0.040 |
| multilingual | 0.082 | 93.8% | 0.083 | 92.6% | 0.070-0.079 |
| long_code | 0.090 | 85.7% | 0.087 | 87.0% | 0.074-0.106 |

  Multilingual sits 0.003 above its Phase 2 range, inside the 0.015-0.019 floor between two
  identical prefill runs; the decode figures are exact (decode is reproducible).
- **Decode speed** (greedy, one token per forward, host sync per token):

| Context | Start of Phase 3 | Phase 3 exit |
|---|---:|---:|
| 166 tokens (coding) | 23-25 tok/s | 49.6-49.8 tok/s |
| 3996 tokens (long_code) | 16.5 tok/s (profiled) | 40.9-42.1 tok/s |

  By step: HC inject narrow GEMM (+40%), QSA without K/V copies, QSA host sync, dense native
  QSA, native sigmoid gated norm + fused HC kernels (+25-35%), PLE host path and engram
  prewarm, softmax routed MoE decode (+1%), QSA pooled-key plane and gathered decode (+14% at
  4k).

**Other models.** `.runtime/installation.toml` (Inkling2 and every non-Qwen4 model) still names
opt-v3; the Qwen4 builds are selected only by the Qwen4 scripts. Shared source changes are
opt-in or behaviour-preserving: the gated-norm silu path is unchanged (Qwenseek greedy output
identical on both libraries), `fused_shared_gate` and `softmax_routed_decode` default to the
old behaviour, and the new `configure_native` environment variables are read only by Qwen4
code. The lane-0 reduction fix changes `add_sigmoid_gate_proj` output for Qwen3.5-MoE /
Qwen3-Next only on a build that has it (a correctness fix; not registered).

**Limits.** QSA past the budget uses PyTorch gathers and matmuls, not a native sparse attention
kernel; QSA still costs 9.5 ms per token at 4k. The HC inject is not folded into the out_proj /
MoE epilogues. Decode is still launch-bound eager PyTorch (Phase 4 captures the step). Speeds
beyond 4k context are not measured. The engram prewarm holds about 12 GB of WSL page cache
(reclaimable inside WSL; Windows sees the VM holding it).

## Qwen4 Phase 3 step 8: reproducibility and the deterministic mode: 2026-12-07

- **Single-token decode is reproducible.** Two separate processes decoding systems (134
  tokens) and coding (166) token by token give bitwise-identical logits (max difference 0.0).
- **Multi-row MoE is not.** One MoE layer of the 35B model, same input forwarded three times in
  one process: identical at 1 row; differences of 3e-8 to 6e-8 at 2, 4, 8, 12, 13, 16, 32, 128
  and 512 rows, with the grouped prefill kernel on and off. Every multi-row expert path
  (routed decode at 2-12 rows, grouped prefill, fallback) accumulates with atomics. This is
  the source of the prefill run-to-run variation recorded under Phase 2.
- **`EXL3_QWEN4_DETERMINISTIC=1`** (Phase 3 item 7) runs Qwen4's multi-row MoE forwards one row
  at a time through the reproducible single-row path; no shared kernel changes. Two separate
  128-chunk prefill runs: systems, coding and long_code (3996 tokens) logits bitwise identical;
  KLD against BF16 in range (assistant: systems 0.071, coding 0.027, long_code 0.099). Cost:
  101.5 s against 73.2 s for the three prompts including a ~40 s load, so prefill about 1.8x
  slower. Off by default; for validation and reproducible runs.

## Qwen4 Phase 3 decode, step 7: QSA past the index budget (pooled-key plane, gathered decode): 2026-12-07

Past the 2048-token index budget, every QSA decode step re-pooled all N / 4 groups of raw
indexer keys (gather, mean, norm, RoPE) and attended over all N tokens with a mask. Now:

- **Pooled-key plane.** `Qwen4QSACacheLayer` holds a third fp32 plane, one pooled, normed,
  RoPE'd indexer key per complete group, written by `Qwen4QSA._write_cache` when a group's
  last token is written (native dense path and PyTorch path alike; copied with pages; a
  rewritten group is re-pooled when its last token is rewritten). Groups never straddle pages
  (asserted: PAGE_SIZE % compress_ratio == 0).
- **Selection** (`_select_groups`) scores the query's indexer heads against the plane: same
  candidate count (ceil(N / 4), unfinished group masked) and `torch.topk`, so ties break as
  before.
- **Gathered single-token decode.** Attention runs over the 512 selected groups' rows plus
  the unfinished tail group (2052 gathered rows, rows past the query masked) instead of all N
  rows; index built from `top_i`, no host sync. Multi-row chunks keep the mask path.
  `EXL3_QWEN4_QSA_POOL=0` restores the mask path for decode (the plane is always maintained).

Checks:
- `scripts/check_qwen4_qsa_sparse.py`: long_code (3996 tokens) prefilled, 8 decode steps,
  each of the 10 QSA layers run through both paths on the same input: selected token sets
  identical in all 80 layer-steps, worst output difference 5.3e-4 (relative norm).
- Tiny replay passes; cache checks pass on the tiny checkpoint and its EXL3 conversion (budget
  16, so the token-by-token chunk runs the gathered path).
- 35B long_code decoded token by token (chunk 1, so positions past 2048 use the gathered path):
  assistant KLD 0.087 / top-1 87.0%; mask path 0.103 / 85.7%; both inside the earlier range.
- long_code (4k) decode, interleaved off/on/off/on: 36.1, 41.6, 36.8, 41.7 tok/s; QSA 12.7 ->
  9.5 ms per token. 166-token decode unchanged (48.7 tok/s).

## Qwen4 Phase 3 decode, step 6: softmax routing in the fused routed MoE decode (`qwen4-ops-v2`): 2026-12-07

Build `.runtime/gpu-tuning/qwen4-ops-v2`, SHA-256
`699f5a3d54aabc7793607047ce403a987565dc5dab8584577ce80d2ae096cdae` (`qwen4-ops-v1` plus 4
recompiled units; `inkling2_decode_runner.hip` recompiles only because it includes the MoE
header that gained a constant).

The fused routed decode (`exl3_moe_grouped_decode_routed`: router GEMV, top-k, deduplicated
experts in one call) accepted sigmoid and SqrtSP routing only. It now also takes
`EXL3_MOE_ROUTING_ACT_SOFTMAX` (2): top-k on the raw logits, weights exp(l - l_max)
normalised over the top-k, the arithmetic of `routing_std_topk_kernel`; no score bias. ABI
`quantlab_exl3_moe_routing_softmax_abi` -> `EXL3_MOE_ROUTING_SOFTMAX`. `BlockSparseMLP` uses it
for a std router only when the module opts in (`softmax_routed_decode`, set by Qwen4;
`EXL3_QWEN4_MOE_ROUTED=0` opts out), so other std-router models keep their path on any build.

- `scripts/check_qwen4_moe_routed.py`: all 40 MoE layers of the 35B model, 16 single-token
  inputs each, fused routed path against the existing one: median relative difference 0.0 in
  every layer, max 1.3e-4.
- Quantized tiny cache check passes. 35B single-token decode KLD: systems 0.075, coding 0.025.
- Decode at 166 tokens, interleaved off/on/off/on: 51.0, 51.6, 51.0, 51.6 tok/s.

Qwen4's default library is now `qwen4-ops-v2`; `.runtime/installation.toml` unchanged.

## Qwen4 Phase 3 decode, step 5: PLE host path: 2026-12-07

The PLE spent 3.5 of its 4.3 ms per decode token on the host. Measured per step
(`.runtime` microbenchmark): hash 87 us with CPU tensor ops, `np.unique` 5 us, engram gather +
IQ4_NL dequant 12 us from the page cache but 4.2 ms for 16 rows not yet cached, then the upload.

- **NumPy hash.** `Qwen4NgramHash.rows` is now NumPy (29 us); the tensor version stays as
  `rows_torch`. Bit-exact: unit test against the reference on segments with EOS breaks and
  history, tiny replay "ngram rows ok", 35B single-token decode KLD unchanged to every digit
  (systems 0.07557).
- **Pinned upload.** The rows went to the GPU with a pageable copy, which blocks the host
  until the queued GPU work has run. Now `pin_memory()` + `non_blocking` (the caching host
  allocator reuses a pinned block only after its copy has completed). PLE 4.07 -> 2.70 ms per
  token.
- **Engram prewarm.** Loading the engram starts a background thread that reads the whole 11.5
  GB file once, so the page cache holds it (reclaimable; WSL showed 12 GB buff/cache and 22 GB
  still available afterwards). `EXL3_QWEN4_ENGRAM_PREWARM=0` skips it. PLE 0.94 ms per token,
  host part 0.19 ms. Decode at 166 tokens: 43.8 tok/s with a cold page cache, 49-51 tok/s with
  the prewarm (or a warm cache); 38.7 tok/s at 4k.

## Qwen4 Phase 3 decode, step 4: native sigmoid gated norm and fused HC kernels (`qwen4-ops-v1`): 2026-12-07

Build `.runtime/gpu-tuning/qwen4-ops-v1`, SHA-256
`9b88b6dc376a5bddacc64058fdee1a10c317deb892acd35b11f450bb74b065c1`: `qwen4-sgfix-v1` plus
8 recompiled translation units (111 objects reused).

- **Gated RMSNorm gate activation (Phase 3 item 3).** `gated_rms_norm_kernel`, its launcher,
  `BC_GatedRMSNorm` and a new `gated_rms_norm_act` binding take `gate_act` (0 silu, the
  default and the old behaviour; 1 sigmoid). The 8-argument `gated_rms_norm` binding is kept
  for existing callers. ABI `quantlab_exl3_gated_norm_act_abi`; `configure_native` sets
  `EXL3_GATED_NORM_ACT`, and `GatedRMSNorm.native_gate` is then true for the sigmoid gate, which
  puts Qwen4's GDN layers on the native norm and the split quantized GDN path (Qwen4 has split
  projections, so no BC GDN object). `EXL3_GATED_NORM_SIGMOID_NATIVE=0` restores the PyTorch
  norm. Validator `--checks gated-norm-act` (float64 reference; both gates, gate before and
  after the norm, FP32/BF16 weights and gates, FP16/FP32 outputs, the 8-argument form equal to
  gate_act 0, the BC wrapper equal to the function): 72 pass.
- **Fused hyper-connection kernels (Phase 3 item 2).** `rocm/qwen4_ops.hip`: `qwen4_hc_norm`
  (per-stream norm to FP16 plus the rsqrt scale), `qwen4_hc_silu`, `qwen4_hc_mix` (sigmoid gate,
  mean over streams) and `qwen4_hc_apply` (2 sigmoid(z / H) inject and residual write,
  out of place). About 16 PyTorch ops per site become 4 kernels plus the 3 projections. ABI
  `quantlab_exl3_qwen4_hc_abi` -> `EXL3_QWEN4_HC_NATIVE`; `EXL3_QWEN4_HC_FUSED=0` restores the
  PyTorch path. Validator `--checks qwen4-hc` (float64 reference, 1-33 rows, D 256 and 2048,
  FP16/FP32 block outputs, strided inject logits, canaries): 15 pass.
- Also on this build: sigmoid-gate 27, gdn-recurrent 75, gdn-conv 60, smallm 408, hgemm 56,
  narrow-gemm 119 pass.
- Qwen4: tiny replay with both native paths forced on passes (worst layer p95 1.48%, same
  top-1 100%, controls detected); cache checks pass on the tiny checkpoint and its EXL3
  conversion. 35B KLD against BF16, 128-token prefill: coding 0.028, math 0.007, systems 0.067,
  tool_call 0.035, multilingual 0.083, long_code 0.089 / 0.088 / 0.122 over three runs (the
  0.122 sample is above the earlier range; the other two and runs with either path switched
  off, 0.092-0.103, are inside it). Single-token decode: systems 0.076, coding 0.025.
- Decode at 166 tokens, interleaved (two rounds): both off 35.1 / 38.6, fused HC only
  44.2 / 43.6, native norm only 38.0 / 38.4, both on 48.8 / 47.8 tok/s. long_code (4k) 35.9.

- Existing models with the working tree, opt-v3 .so vs `qwen4-ops-v1`, old/new/old/new:
  Qwenseek 27B (whose GDN layers use the silu gated norm changed here) is identical in all four
  runs. Inkling-2-Mini (which does not use the gated norm) differs between every pair, the two
  opt-v3 runs included; one candidate run took a near-tie token early ("wants" for "asks") and
  stays coherent. No difference attributable to the build; Inkling2 keeps running on opt-v3.

Qwen4's default library is now `qwen4-ops-v1` (`scripts/run_qwen4_exl3.sh`,
`scripts/qwen4_engine.py`); `.runtime/installation.toml` still names opt-v3.

## Qwen4 Phase 3 decode, step 3: QSA host sync and dense native attention: 2026-12-07

- **Host sync.** QSA read the sequence lengths with `.tolist()` on their device copy, a host
  sync in every QSA layer (10 per token). It now reads the host copy in `params`. Decode KLD is
  bit-identical (systems, chunk 1: 0.08058). Decode 32.1 -> 33.5-34.8 tok/s at 166 tokens,
  28.1 -> 29.7-29.8 at 4k.
- **Dense native attention.** While every sequence fits the index budget (2048 tokens) the
  selection is plain causal attention, so QSA hands RoPE'd q/k/v to `attn_dispatch`, the
  paged cache write + attention used by standard Attention layers; the raw indexer keys still
  go to the `k_idx` plane, and longer sequences keep the PyTorch sparse path.
  `EXL3_QWEN4_QSA_NATIVE_DENSE=0` restores the PyTorch path. Cache checks pass on the tiny
  checkpoint and its EXL3 conversion (budget 16, so steps cross from the native dense path to
  the sparse path that reads K/V the native path wrote). 35B KLD against BF16, 128-token
  prefill: coding 0.024, math 0.012, systems 0.076, tool_call 0.032, multilingual 0.083,
  long_code 0.084 (multilingual is 0.004 above its earlier range, inside the run-to-run
  floor); single-token decode: systems 0.073, coding 0.024. QSA time at 166 tokens,
  interleaved off/on/off/on: 7.03, 6.71, 7.04, 6.59 ms per token (about -5%); total decode
  time stays within run noise (35-38 tok/s). Kept because it is measured and puts dense QSA on
  the native paged kernels, which the Phase 4 decode graph needs. The remaining QSA time at
  short context is about 25 small PyTorch ops per layer (RoPE, norms, casts).

## Qwen4 Phase 3 decode, step 2: QSA grouped-query attention without K/V copies: 2026-12-07

The PyTorch QSA path repeated the gathered K/V history 8 times in FP32
(`repeat_interleave`) for the 16 query heads that share 2 KV heads, about 64 MB per tensor
per layer per token at 4k context. The query heads are now stacked per KV head and attend in
one batched matmul per KV head: the same FP32 arithmetic in a different matmul shape.

- Tiny replay (QSA budget 16, so sparse selection is exercised) passes: worst layer p95 1.17%,
  same top-1 100%, controls detected. Cache checks pass on the tiny checkpoint and its EXL3
  conversion.
- 35B KLD against BF16, 128-token prefill: long_code assistant 0.102 / 84.4% top-1, systems
  0.081 / 91.4%, inside the Phase 2 ranges.
- QSA time at 4k context (long_code): 25.0 -> 14.4 ms per token. Decode: 32.1 tok/s at 166
  tokens, 28.1 tok/s at 4k (16.5 profiled before both steps). Remaining at 4k, ms per token
  (profiled): QSA 14.4, HC mix incl. inject 6.0, GDN 6.0, MoE 5.4, PLE 3.2, HC down/up 4.0,
  rest 3.8.

## Qwen4 Phase 3 decode, step 1: baseline profile and HC inject: 2026-12-07

Converted profile-1 model (Phase 2), `qwen4-sgfix-v1`, RX 7800 XT / gfx1101, WSL. Decode is
greedy, one token per forward with a host sync per token (`scripts/bench_qwen4_decode.py`, 96
warm tokens after 16 warm-up tokens, coding prompt unless stated).

**Baseline.** 23-25 tok/s at 166 tokens of context (39.6-43.6 ms per token). Per-module time
from HIP events around each forward (`--profile`; includes launch time, so it reads as time
spent per module rather than pure kernel time), ms per token:

| Part | 166-token context | 4k context (long_code) |
|---|---:|---:|
| HC inject projection (80 sites, 8192 -> 4) | 12.3 | 12.3 |
| QSA attention (10 layers) | 8.2 | 25.0 |
| HC mix glue (norm, casts, silu, sigmoid, mean) | 5.8 | 5.9 |
| GDN (30 layers) | 5.7 | 5.7 |
| MoE (40 layers) | 5.2 | 5.3 |
| PLE | 4.9 | 3.3 |
| HC down + up projections | 4.0 | 4.0 |
| Rest of block, HC residual writes, head, mixer | 3.8 | 3.8 |

**HC inject.** The 8192 -> 4 projection (FP16 in, FP32 out) went through `ext.hgemm`, whose
WMMA tile path costs 142 us per call at N = 4 (rocBLAS: 57 us). The narrow dense GEMM
(narrow-gemm ABI) needs N a multiple of 8, so each site now keeps a copy of the inject weight
padded to 8 columns (64 KB per site; stored tensors unchanged) and uses it for 1-8 rows:
5.4 us per call, and closer to a float64 reference (abs error 1.5e-6 against 8.5e-6). More
rows keep the original projection. The copy is built on first use: a copy taken in `load()`
was all zeros because tensor loads are deferred, which turned every decode step into garbage
(KLD 12-16 against BF16) until the first-use build replaced it. `EXL3_QWEN4_INJECT_NARROW=0`
restores the original projection.

- Tiny replay and the quantized tiny cache check pass.
- 35B KLD against BF16, 128-token prefill: every prompt inside its Phase 2 range (assistant
  KLD coding 0.027, math 0.008, systems 0.078, tool_call 0.040, multilingual 0.069, long_code
  0.085). Single-token decode (chunk 1): systems 0.081, coding 0.024, against 0.081 and 0.025
  with the override off.
- Decode speed, interleaved off/on/off/on: 22.6, 32.9, 23.6, 32.3 tok/s (about +40%).

## Shared-expert gate fix, candidate build `qwen4-sgfix-v1`: 2026-12-06

`block_reduce_sum_broadcast_f` (`reduction.cuh`) now writes the broadcast slot from lane 0
only; before, every lane of warp 0 wrote its partial sum and `add_sigmoid_gate_proj` was wrong
on gfx1101 (docs/QWEN4-PORT-SCOPE.md, Phase 3 item 5). Builds with the fix export
`quantlab_exl3_sigmoid_proj_reduce_abi`. RX 7800 XT / gfx1101, WSL `EXL3-Runtime`.

- **Build.** `.runtime/gpu-tuning/qwen4-sgfix-v1`, SHA-256
  `1a2c04e9c86a07f6e23e7961f7c743de3895af534e429fb212c6eb6f337de877`, 160 s. 5 of 118
  translation units recompiled (`activation.cu` and the four that include `reduction.cuh`:
  `routing.cu`, `rope_rdna.hip`, `sampling_basic.cu`, `sampling_fused.cu`); the other 113
  objects are reused unchanged from `inkling2-opt-v3`, so the rest of the source matches the
  registered build. No exported symbol of opt-v3 is missing.
- **Kernel check** (`scripts/check_exl3_kernels.py --checks sigmoid-gate`, float64 reference,
  widths 128-5120, 1-32 rows, saturated and near-zero gate logits, repeat determinism,
  canaries): 27/27 pass, worst case at 5% of its tolerance (max abs error 4.8e-7). The same
  check on the registered opt-v3 build fails on its first case (error 0.16 against a 1.4e-4
  tolerance).
- **Other model-free suites on the candidate:** smallm 408, highbit-smallm 60, packed-mid 929,
  hgemm 56, gdn-recurrent 75, gdn-conv 60, narrow-gemm 119, asterkv 25 pass. packed-prefill,
  mlp-pair, head-tiled, attention-schedule and kv-cache stop with `torch.AcceleratorError: CUDA
  error: out of memory` (HIP/HSA allocation, e.g. at `torch.empty_like` in check_mlp_pair.py)
  on the candidate, on the registered opt-v3 build, and on opt-v3 with the pre-port Python of
  commit 1d0e3b7 (mlp-pair), although 15.25 GiB of VRAM can be allocated in the same
  environment. So the failure is environmental and not caused by this change or the port's
  Python; mlp-pair passed (143) when DECODE-PROFILING.md was written. Those suites give no
  evidence either way about the candidate.
- **Existing models** (`scripts/check_generation_regression.py`, working source tree, opt-v3
  .so vs candidate .so, order old/new/old/new with persistent Triton autotuning): Qwenseek
  27B greedy text identical in all four runs. Inkling-2-Mini (128 tokens): old2 and new2 are
  identical; old1 and new1 each differ from every other run (old1 vs old2 at character 469,
  new1 vs old2 at 590). Runs of the same build differ too, so Inkling2's greedy output is not
  reproducible run to run on this setup (it shares the MoE paths described under Phase 2); the
  comparison shows no difference attributable to the candidate, not token identity.
- **Qwen4 with the fused gate:** tiny-checkpoint single-layer replay passes with the fused gate
  on the candidate and fails on opt-v3 (negative control: same-top-1 0% and 16% on two prompts);
  the unfused gate passes on the candidate with identical end-to-end numbers. The cache check
  (one-shot, 5-, 4- and 1-token chunks, so single-token decode) passes on the tiny checkpoint
  and its EXL3 conversion with the fused gate selected by the capability probe. On the converted
  35B model at 32-token chunks (fused path), one run differs from an unfused run by about as
  much as two unfused runs differ from each other (Phase 2 below): long_code assistant KLD
  0.021 against 0.015-0.019, systems 0.015 against 0.018-0.019. One sample; the deterministic
  checks above carry the correctness claim. Single-token decode (chunk 1) on the systems
  prompt: assistant KLD 0.072 (opt-v3, unfused) and 0.081 (candidate, fused), both inside the
  0.069-0.088 range of the other runs.
- **Selection:** `configure_native` sets `EXL3_FUSED_SIGMOID_GATE=1` only for a binary
  exporting the ABI; Qwen4 fuses its shared gate only then. Other models' code is unchanged
  (they already used the fused kernel, so a registered fixed build corrects them too).

Qwen4's default library (`scripts/run_qwen4_exl3.sh`, `scripts/qwen4_engine.py`), approved
2026-12-07; `EXL3_EXT_DIR` selects another build. `.runtime/installation.toml`, which the
runtime uses for Inkling2 and the other models, still names opt-v3.

## Qwen4 Phase 2 EXL3 conversion, profile 1: 2026-12-06

First EXL3 conversion of Qwen4-35B-A3B with the generic converter
(`scripts/convert_qwen4_exl3.py`), on the RX 7800 XT / gfx1101 in WSL `EXL3-Runtime`, registered
extension `inkling2-opt-v3` (unchanged). Branch `qwen4-port`.

**Recipe (profile 1).** mul1 codebook. Routed experts 3 bits in all 40 layers (32,212M params),
GDN 5 (1,007M), QSA attention 5 (273M), shared expert 5 (126M), hyper-connection projections 6
(340M), head 6. 31,132 quantized tensors at 3.113 bits per weight, 12.31 GiB plus a 0.36 GiB
head. Not quantized: embeddings, norms, the gated-residual inject projections (fp32 output),
the router, the shared-expert gate, and the PLE n-gram module, whose rows come from the engram at runtime
(`qwen4_ngram_source.txt` sidecar in the output).

**Calibration.** 64 rows x 1024 tokens (`scripts/build_qwen4_calibration.py`): ExLlamaV3's
standard calibration texts (upstream commit f2b83490b42b99575df9937913784d1cc762fbbe), mixed per
64 rows as wiki 18, c4 8, code 9, multilingual 5, technical 5, tiny stories 2, Qwen4 chat-format
10, random tokens 7, documents separated by EOS. No Phase 0 evaluation prompt is used. The PLE
reads its rows from the IQ4_NL engram on the ext4 filesystem during conversion, as at runtime.

**Conversion.** About 490 s per decoder layer, host RSS about 4.8 GB (a 14.8 GB peak while the
PLE maps the engram). The run was paused overnight and resumed from the converter checkpoint;
layer 4 was quantized again after the resume. That repeat agreed with the first layer-4 pass to
about 0.1% (rfn 0.02043 against 0.02045). Per-layer quantization error over all 40 layers: rfn
0.010-0.066, SQNR 34.9-68.1 dB, the converter's `cos` metric at most 0.0015; head rfn 0.011,
SQNR 39.1 dB. Output: 14.9 GB in two safetensors files. Exit 0.

**Key check** (`scripts/check_qwen4_exl3_keys.py`): PASS. 125,010 tensors, 31,133 quantized
linears (the recipe's 31,132 plus the head), 172 FP16 linears, all six PLE tensors, the n-gram
sidecar naming the engram, and tokenizer.json.

**KLD and same-top-1** (`scripts/eval_qwen4_kld.py`, Phase 0 prompts through the paged cache,
32- or 128-token prefill chunks). "vs BF16" compares with the transformers BF16 reference;
"engine floor" is the unquantized engine with the same engram against BF16 (Phase 1). Each
range covers every run made (3 for most prompts, 9 for systems and long_code), because the
quantized path is not deterministic between runs (next paragraph).

| Prompt | Tokens | Assistant KLD vs BF16 | Assistant top-1 vs BF16 | Engine floor KLD | All-position KLD vs BF16 |
|---|---:|---:|---:|---:|---:|
| coding | 166 | 0.027-0.029 | 95.0-95.8% | 0.0047 | 0.13 |
| math | 169 | 0.011-0.012 | 99.1-100% | 0.0037 | 0.10-0.11 |
| systems | 134 | 0.069-0.088 | 88.9-93.8% | 0.022 | 0.12-0.15 |
| tool_call | 339 | 0.033-0.040 | 96.8% | 0.031 | 0.60-0.63 |
| multilingual | 125 | 0.070-0.079 | 93.8-95.1% | 0.020 | 0.13-0.15 |
| long_code | 3,996 | 0.074-0.106 | 83.1-88.3% | 0.023 | 0.70-0.77 |

All-position KLD includes the masked prompt spans (Phase 0), so it is high for the prompts with
long user turns. VRAM: 13.12 GiB after load, 13.3-13.4 GiB peak; load about 40 s. The scoring
runs on the CPU: at 512-token chunks the model's own logits plus a GPU scoring buffer ran out of
memory on the 16 GB card.

**Run-to-run nondeterminism.** Two runs with the same build, settings and inputs differ: assistant
KLD 0.015-0.019 between them and 93.5-96% same top-1 (all positions on long_code: KLD 0.31-0.33,
89-90% same top-1). Persistent Triton autotuning (`TRITON_CACHE_AUTOTUNING=1` after a warm-up
run) does not change this. Within one process, the first difference is the layer-0 MoE output
(relative 1e-8 to 2e-8) while its separately called children (shared expert, gates) match
exactly, so it comes from the routed-expert computation inside the fused MoE kernels. The
grouped prefill kernel (`exl3_moe_prefill_rdna.hip`) accumulates experts into FP32 with
`atomicAdd`, but turning it off (`EXL3_ROCM_GROUPED_MOE_PREFILL=0`) leaves a difference of the
same size, so the fallback path is not deterministic either; the exact kernel is not pinned
down. fp16 rounding of the next layer's input spreads the
difference to about 1e-4 by layer 2, MoE routing near-ties take it to 0.5% by layer 5, and it
reaches 6.6% at the logits. These MoE paths are inherited and shared with Inkling2; the port
did not change them. So differences between runs below about 0.02 assistant KLD are not meaningful, and
the coding and math quantization cost (0.011-0.029 against a floor of 0.004-0.005) is at or
near that resolution. A deterministic accumulation option for the grouped MoE kernels is a
Phase 3 item.

**CPU checks.** `tests/test_qwen4_port.py` covers the recipe helpers, checkpoint staging, the
GPU lease, calibration packing and n-gram source resolution: 16 tests pass in the runtime venv
(7 skip on Windows host Python without torch). The full unit suite passes on the host: 925
tests, 86 skipped.

**Remaining limits.** One profile and one calibration set; the Phase 0 prompts are a small
evaluation set (about 400 assistant tokens outside long_code), not enough to rank profiles.
long_code (83-88% top-1) is the weakest result. About 2.4 GiB of VRAM is left for KV cache and
activations at this size. Speed is not measured here (Phase 3-4). Prefill of the quantized
model is not reproducible run to run (see above); single-token decode is, and
`EXL3_QWEN4_DETERMINISTIC=1` makes prefill reproducible too (Phase 3 step 8).

## Qwen4 Phase 1 PyTorch architecture: 2026-12-06

Qwen4-35B-A3B in the engine as a PyTorch reference path (`architecture/qwen4.py`,
`modules/arch_specific/qwen4.py`), unquantized: BF16 weights as fp16 linears, fp16
activations inside fp32 hyper-connection streams. RX 7800 XT / gfx1101, WSL `EXL3-Runtime`,
registered extension `inkling2-opt-v3` (unchanged). Branch `qwen4-port`.

- **Tiny checkpoint** (`scripts/make_qwen4_tiny_checkpoint.py`, real key layout and head
  sizes, QSA budget 16, split n-gram shards; `scripts/verify_qwen4_tiny_parity.py`):
  single-layer replay against transformers' full model, worst layer p95 per-token error
  1.2%, max 19% (one MoE routing near-tie); final mixer + lm_head 0.04%, same top-1 100%;
  n-gram rows exact. Controls detected: silu GDN gate (p95 153%), rolled n-gram rows (45%).
- **Real weights** (`scripts/verify_qwen4_real_parity.py`, BF16 checkpoint streamed layer by
  layer, against the Phase 0 cache, 1,664 s): single-layer replay on the five short prompts,
  every one of the 40 layers p95 ≤ 0.43% (layer 0; most 0.002–0.1%), max 2.4%. N-gram rows
  exact on all six prompts. End to end, KLD(BF16 ‖ engine) / same top-1 on trained
  (assistant) tokens: coding 0.0037 / 99.2%, math 0.0013 / 100%, tool_call 0.0117 / 100%,
  systems 0.021 / 93.8%, multilingual 0.018 / 93.8%, long_code (3,996 tokens; answer past
  the 2,051-token sparse boundary) 0.015 / 97.4%. Over all positions: 0.015–0.049 on the
  short chat prompts, tool_call 0.23 and long_code 0.41, driven by the loss-masked
  system/user/tool spans (their argmax is often a confident `<|endoftext|>`, where a small
  shift costs many nats). These are the unquantized engine's floor for the Phase 2 KLD table.
- **Cache** (`scripts/verify_qwen4_cache.py`, tiny checkpoint, 83 tokens crossing groups of
  4, the QSA budget and an EOS): one-shot cached forward bit-identical to uncached; chunks of
  5, 4 and 1 with each layer fed its uncached input stay at fp16 noise (per-layer p95 ≤ 1.2%,
  PLE carry 3e-8, QSA layers ≤ 3.4e-4). Controls detected: PLE state dropped between chunks
  (PLE p95 9%), QSA cache wiped (layers 3/7 p95 50%/34%).
- **Engram reader** (`scripts/check_qwen4_engram_reader.py`): the engine's own GGUF parser and
  IQ4_NL dequantizer are bit-identical to gguf-py on 4,100 rows of the runtime copy.
- **Shared-code regression.** Changes are opt-in with the old default: `GatedRMSNorm`
  `activation` (default silu; other gates use the torch path and build no BC), GDN builds its
  fused BC paths only for a silu gate, `BlockSparseMLP` `fused_shared_gate` (default True).
  Unit suite 908 OK (79 skipped), as before. Greedy generation, last commit vs working tree
  (`scripts/check_generation_regression.py`, 127 tokens, f16 cache, persistent Triton
  autotuning): Qwenseek-3.8-27B Mul1 identical in all four runs; Inkling-2-Mini A-Balanced
  differs between two runs of the *old* code (process-to-process nondeterminism), and the
  working tree matches the old code once autotuning has settled.
- **Engine bug found:** `add_sigmoid_gate_proj` (fused shared-expert gate) is wrong on
  gfx1101, 2–60% relative error by width, from a block reduction in which every lane writes
  `shared[0]`. Used only by MoE blocks with a sigmoid shared-expert gate (Qwen3.5-MoE,
  Qwen3-Next, Qwen4); Inkling2, Qwenseek 27B and MiMo do not reach it. Qwen4 uses the exact
  unfused gate until the Phase 3 fix (`docs/QWEN4-PORT-SCOPE.md`).
- Not validated: sparse-regime single-layer replay on real weights (the Phase 0 cache keeps
  only 128 positions of `long_code`; covered by the tiny model's sparse replay and the real
  end-to-end run); generation on the real model (unquantized it does not fit in VRAM;
  Phase 2); speculative-decoding rollback for QSA/PLE (Phase 5); MTP, vision.

## Qwen4 Phase 0 BF16 reference: 2026-12-06

Qwen4-35B-A3B, RX 7800 XT / gfx1101, WSL `EXL3-Runtime`, branch `qwen4-port`.
transformers 5.27.0.dev0 (git `fbdb715c41`) in the side folder
`~/.local/share/quantlab/qwen4-tf-main`, torch 2.13.0+rocm7.2, fp32 compute on
BF16 weights, eager attention and experts, torch GDN. No EXL3-AMD Qwen4 code
exists yet; this is the reference the port and its quants are checked against.
Plan and design: [QWEN4-PORT-SCOPE.md](QWEN4-PORT-SCOPE.md).

- **Checkpoint integrity:** all 33 BF16 shards of `Qwen/Qwen4-35B-A3B`
  (revision `849378c8db`, 113.7 GB, on D:) match the Hub's LFS SHA-256
  (`scripts/check_qwen4_shard_hashes.py`).
- **Harness equivalence** (`scripts/check_qwen4_ref_harness.py`): the
  layer-streamed harness reproduces a tiny random `Qwen4MoeTextModel` exactly
  (worst relative difference 0.0 on CPU and GPU; 7/37/83-token prompts with
  mid-sequence EOS, sparse path exercised). A rolled n-gram table is detected
  (layer-1 difference ≈3.2).
- **Device check** (`scripts/check_qwen4_ref_device.py`, first 1,040 tokens of
  the long prompt): the GPU reproduces the saved logits (relative difference
  1.6e-5), so the run is deterministic; CPU and GPU give the same next-token
  losses (ppl 34.798 vs 34.800, the same high-loss positions). The residuals
  themselves drift apart, as MoE routing near-ties flip between devices: per-
  layer relative difference ≈2e-6 through layer 9, then rising to a median of
  4.9% (max 47%) by layer 39; final logits differ by up to 21% of their max.
  Two correct fp32 runs therefore agree only statistically past layer 10, so
  real-weight per-layer parity has to replay single layers from the saved
  inputs, not compare end-to-end residuals.
- **Engram** (`scripts/check_qwen4_engram.py`): Unsloth's
  `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` holds one IQ4_NL tensor of
  160,003,584 × 128 (72-byte rows, data at byte 192, no trailing bytes). Against
  the BF16 table on 2,383 rows (uniform samples plus every shard boundary):
  cosine median 0.9971, minimum 0.9952; shuffled-row control 0.0014. The
  runtime copy lives in the EXL3-Runtime ext4 filesystem on F: NVMe
  (`~/.local/share/quantlab/models/qwen4/`), SHA-256 `da740466…87ba2b`,
  identical to the D: original; see `.runtime/MODEL-STORAGE.md`.
- **Tokenizer:** reproduces the README ids; the tiktoken tokenizer and
  `tokenizer-compat/tokenizer.json` give identical ids on every prompt.
- **Reference build** (`scripts/build_qwen4_reference.py`, 3,606 s,
  `.runtime/qwen4-ref/`): six chat prompts (coding, math, systems, tool_call,
  multilingual, and a 3,996-token code-reading prompt past the 2,051-token
  sparse boundary). Saved fp32 logits at every position, the 8192-wide
  pre-mixer residual (MTP input), per-layer residuals, n-gram row ids and an
  EOS-reset synthetic sequence.
- **Sanity, on trained tokens only.** Qwen4 post-training puts loss only on
  assistant bodies, reasoning, tool calls and the closing `<|im_end|>`
  (`encoding_qwen4.py`), so system, user, tool and header tokens are not
  scored. Assistant-span ppl / top-1 against the prompt text: coding 2.22 /
  82.4%, math 1.53 / 88.1%, tool_call 1.84 / 87.1%, multilingual 3.07 / 71.6%,
  systems 6.53 / 58.0%, long_code 9.06 / 54.5% (a hand-written summary; misses
  are synonyms). No assistant position predicts `<|endoftext|>`. Whole-
  transcript numbers (e.g. long_code 55.0, with 905 `<|endoftext|>` argmaxes
  inside the user turn) come from the untrained spans and stay in `meta.json`
  only as diagnostics.
- **Raw-text probes** (`scripts/probe_qwen4_ref.py`): a ~300-token code block
  given twice is predicted at top-1 99.7% / ppl 1.02 on the second copy;
  counting to 80 is 100% on the second half; "Reason" → "ing" costs 2.35 nats
  as raw text versus 16.4 inside the masked chat system turn. Swapping every
  expert's gate/up halves drops the copy to 85.7% and collapses the raw
  sentence, so the gate-first fused layout is the right one.
- **Comparisons against this reference** (Phase 1 parity, Phase 2 KLD and
  same-top-1) use the BF16 logits at every position, masked spans included:
  they measure agreement with BF16, not text accuracy.
- Not validated: an independent runtime on the same weights (vLLM, SGLang
  and qwengine do not run on this card). The Phase 1 EXL3-AMD torch path will
  be the second implementation.

## Decode profiling and narrow dense GEMM: 2026-09-28

RX 7800 XT / gfx1101, WSL `EXL3-Runtime`. Details in
[DECODE-PROFILING.md](DECODE-PROFILING.md).

- rocprofv3 1.1.0: kernel/HSA tracing unavailable on this WSL stack (no KFD
  topology; the WSL HSA runtime does not register with rocprofiler-sdk). HIP API
  tracing works after forcing one rocprofiler-sdk instance. Per-kernel time
  comes from `scripts/profile_decode_round.py` (event-based, GPU pre-queued).
- New build `narrow-v2`, SHA-256
  `f3c131266a3f8461bdd0b7f9bec36c0c986225b9e072fb1eeeb19923d9370047`: native
  suites narrow-gemm 119, hgemm 56, smallm 408, highbit-smallm 60, mlp-pair 143,
  packed-mid 929, packed-prefill 232, head-tiled 185, gdn-recurrent 75 and
  attention-schedule 116, all passed.
- MiMo 9B K5/H6 mul1, BF16 MTP 2, Q6/Q6, 131072 context, greedy, bracketed
  baseline/candidate/baseline: decode 77.6–78.1 → 90.7 tokens/s short and
  64.9–65.3 → 76.1 at 16K occupied (+16%). Unroll-only +0.8%.
- Greedy outputs: identical to baseline at short, 4K and 32K occupied for 256
  tokens; at 16K they diverge at a near-tie (token 114 without MTP, 40 with MTP)
  into equivalent text. The narrow GEMM changes accumulation order; unroll is
  bit-identical.
- Qwenseek 27B (GDN decode fusions, quantized MTP 2, Q6): within control drift,
  identical outputs.
- Serving smoke with the candidate (sampled 0.6/0.95/20 with speculative
  sampling, and greedy): 4 requests completed, repeated greedy outputs identical,
  clean shutdown (`RUN-20260928T205830Z-0726dd0b`).
- Unit suite: Windows 863 tests OK (66 dependency/platform skips); Linux
  runtime 863 OK (12 skips).
- Not validated: other GPUs, sampled-decode throughput, other models with
  narrow dense projections.

## Ideas 4–6 combined on the promoted binary: 2026-09-28

One MiMo 9B serving process with every default (`narrow-v2`, SHA-256
`f3c131266a3f8461bdd0b7f9bec36c0c986225b9e072fb1eeeb19923d9370047`; BF16 MTP
2, Q6/Q6, 131072 context, prefix cache on; `RUN-20260928T210253Z-0ac321a6`):

- **Startup:** warm-up 5.3 s, with 111 attention variants and 221 Triton
  specializations cached.
- **Decode:** 84.3 tokens/s with the serving sampler (8 × 512-token chat
  requests) and 87.4 greedy.
- **Prefill:** staged, 1757 tokens/s at 8.8K and 1088 tokens/s over 69K →
  128K occupied.
- **Correctness:** speculative sampling ran 1800 rounds with no fallbacks;
  `jit_after_ready = 0`; no failed requests.
- **Unit suites:**
  - Windows: 863 tests OK, 66 skips.
  - Linux runtime interpreter: 863 OK, 12 skips, with the server-deps path
    on `PYTHONPATH`. Without it, the 4 HTTP test modules cannot import
    `fastapi` and the other 761 pass.

## Long-context prefill: staged quantized KV and gfx1101 tiles: 2026-09-28

RX 7800 XT / gfx1101, MiMo 9B K5/H6 mul1, BF16 MTP 2, Q6/Q6, 131072 context,
chunk 1024, prefix cache on; extension SHA-256
`0ad3db65fcda9a59629a81d3a93b85f2af7dd40013207ced7088b19a6b0c132a`.
Details in [PREFILL-ATTENTION.md](PREFILL-ATTENTION.md).

- **Operator** (`benchmark_exl3_prefill_attention.py`, head_dim 256, 16/4
  heads):
  - The new tiles are 2.0–2.5× faster than the inherited tile at 17–2048
    query rows and 8K–128K context.
  - Relative L2 against FP32 is 2.8–3.0 × 10⁻⁴ for both, the FP16 output
    floor.
- **Full model** (prefix-hit spans of about 17K tokens):
  - 1008 against 463 tokens/s at 122K occupied context.
  - 1614 against 1126 at 35K.
  - 1742 against 1578 at 8.8K.
  - Chunk 2048: +1–2% for +248 MiB, so it was not adopted.
- **Greedy output:**
  - The first token after nine prefixes (8.8K–128K) was identical.
  - A 64-token continuation was identical at 77K. At 26K it diverged at a
    wording near-tie after about 45 tokens.
- **Memory:** reserved 9170 against 8658 MiB (the scratch).
  `jit_after_ready = 0` (111 warmed attention variants).
- **Not validated:** other GPUs, head sizes other than 256, Qwenseek 27B,
  quantized-cache queries under 256 rows (unchanged direct path), and cache
  formats other than Q6 end to end.

## Speculative sampling for MTP drafts: 2026-09-28

Same GPU, model and configuration. Details in
[SPECULATIVE-SAMPLING.md](SPECULATIVE-SAMPLING.md).

- **Unit coverage:** `tests/test_spec_sampling.py`, 20 tests. The WSL
  runtime interpreter runs them all, including the GPU Triton-against-reference
  test.
- **Distribution:** seeded 1500-request comparisons against MTP-off sampling
  (permutation χ²):
  - T=1.0 / top-k 50, fixed version: p = 0.22–0.93 at positions 1–6.
  - Spec off matches MTP off token for token.
  - A first version with whole-round tie fallback showed p = 0.002; it was
    fixed by the per-position handoff.
- **Speed (same session):**
  - Serving sampling: 73.1 against 72.8 t/s (neutral).
  - T=1.0 / top-k 50: 68.7 against 62.4 t/s (+10%).
  - Greedy output: token-identical with spec on and off.
- **Draft depth:** re-sweep under sampling keeps depth 2. Depth 3 runs at
  74.6 ms/round without native 4-row kernels; depth 4 at 39.1 ms/round for
  2.67 tokens.
- **Not validated:** batched sampled MTP, `--draft-confidence`, n-gram,
  DFlash or separate draft models, and models other than MiMo 9B.

## Cold start: autotune cache, warm-up and NVMe runtime: 2026-09-28

Validated on RX 7800 XT / gfx1101 with MiMo 9B K5/H6 mul1 (BF16 MTP 2, Q6/Q6,
131072 context, chunk 1024, prefix cache on); extension SHA-256
`0ad3db65fcda9a59629a81d3a93b85f2af7dd40013207ced7088b19a6b0c132a` unchanged.
Details in [COLD-START.md](COLD-START.md).

- Windows unit suite: 830 tests successful, 46 dependency/platform skips.
  New coverage: `tests/test_warmup.py`, `--warmup` forwarding/rejection and
  `TRITON_CACHE_AUTOTUNING` in `tests/test_launcher.py`.
- Warm-up on: `jit_after_ready = 0` in every run, including prefix-hit
  growth to 72K occupied context. Warm-up off: 33 late specializations
  (two runs).
- Greedy outputs: identical across warm-up-on processes and across
  warm-up-off processes. On vs off matched except on an off process's first
  request, which matched once preceded by a short request (per-process prefill
  `num_stages` timing pick).
- Cold-VM startup to ready: 143.9/146.5 s on the HDD-hosted distro and
  39.8/37.6 s on the NVMe `EXL3-Runtime` distro, including warm-up.
- Not validated: vision and native-attention/BC graph warm-up coverage,
  Qwenseek 27B, other cache formats and contexts. The first launch after a
  new extension or configuration still compiles its variants during warm-up.

## Native kernel integration into main: 2026-09-27

The three qualified native-kernel stages and their public validators, reports
and launch guidance were checked together before publication:

- Windows: 807 tests successful, with 46 dependency/platform skips.
- Linux inference environment with the registered HTTP dependency overlay:
  807 tests successful, with 10 Windows-only skips. An initial run without
  that overlay could not import four HTTP test modules because FastAPI was
  unavailable; using the existing configured overlay resolved those errors.
  No packages were installed.
- CLI help, native-checker help, syntax parsing of all six changed Python
  files, diff whitespace and 125 local Markdown links passed.
- The public-file audit found no model weights, compiled binaries, private
  installation records, workstation paths or credential-pattern matches.
- All 332 recorded native-build source fingerprints match both the working
  files and the staged Git contents. The registered binary's SHA-256 remains
  `0ad3db65fcda9a59629a81d3a93b85f2af7dd40013207ced7088b19a6b0c132a`.

The integration also fixes Chat Completions clients that explicitly send
`store: false`. JSON and SSE regressions pass; unsupported persistence values
are rejected before the engine runs, and model/unknown-field validation stays
strict. Installed OpenCode 2.0.18 received a streamed response using its actual
`store: false` payload against an isolated CPU fake engine. Its auxiliary
`reasoning_effort` request remains unsupported; the client's default fallback
succeeded. This checks request/stream interoperability, not live model output.
The running inference server was not restarted.

The GPU correctness and model-performance evidence below applies to this
unchanged native source. Publication did not rebuild the extension or repeat
those GPU benchmarks. Other installations must build and register a compatible
extension to use the new kernels; pulling source does not replace a registered
binary. Raw integration evidence stays in ignored
`artifacts/main-native-integration-20260927/`.

## Native kernel follow-up: 2026-09-27

Stage one is qualified and primary on the local RX 7800 XT / gfx1101 runtime:
specialized K5/K6 unpackers and conservative format-qualified narrow-row loop
unrolling. Both the initial and refined binaries passed 2,013 native checks.
The Windows unit suite completed 804 tests with 46 dependency/platform skips.
The highbit validator adds an independent packed-bit boundary regression.

The refined build preserved all 13,824 measured output tokens and exact MTP
draft windows across bracketed 9B and 27B comparisons. MiMo decode improved
4.8–8.8% against the faster control; the 27B result stayed within control
variation and is not a claimed speedup. The lower-bit loop regression from
the initial candidate was removed before promotion. The stage-one binary
had SHA-256 `8e9120b06a67d095b59851f066b3094a7409eea40c0c07678aec34ab9283cab9`.

Stage two is also qualified and primary: next-tile register staging in packed
prefill, selected automatically by format and geometry. The slower dense-tile
experiment was reverted. The refined and final builds each passed 288 native
GPU checks; all 216 real-weight operator cases per model were byte-identical
across the candidate and both controls. All eight 9B and seven original 27B
complete-model cases matched inputs, tokens and MTP windows exactly: 135
measured continuations / 17,280 tokens.

The original 27B 256-token case diverged between two unchanged-baseline
processes; the candidate matched the first control. It is excluded from speed
claims. A separate baseline/candidate/baseline diagnostic matched all nine
continuations / 1,152 tokens and draft windows. The original discrepancy's
cause is unresolved and remains a reproducibility limitation.

Short-prompt prefill improved 9.4–11.5% on MiMo and 10.0–12.1% on Qwenseek
against the faster control. Long-prompt prefill was largely unchanged; this
is not a new decode-speed claim. Small decode and total-time regressions in
individual cases are retained in the detailed report. Final line-ending cleanup
preserved GPU instructions/constants and host instructions/relocations exactly;
compiler-generated internal identifiers changed. The stage-two source-matched
primary included both stages and had SHA-256
`b286d3fbe4752425868a7c363893e19777e90d40d7560236fe913a065444e6c2`.
CLI help and diff whitespace checks passed.

Stage three is also qualified and primary: compact 128-thread GDN recurrence
for ROCm, batch one, 128-by-128 heads, at most 64 value heads and more than one
token. Its 75 recurrent and 60 convolution checks passed against independent
CPU references, including state/history, rewind, graph replay and rounding.
The final 9B/27B comparisons preserved all 108 measured continuations / 13,824
tokens and exact MTP draft windows. This total includes a reused preceding 27B
control, followed by a new candidate and a fresh control.

Qualifying MTP decode cases improved 0.86–1.32% on MiMo and 2.68–2.89% on
Qwenseek against the faster controls. Other cases were effectively unchanged
or within control variation; 27B 16K does not establish a gain. Small total-time
regressions and all case results are retained in the report. This stage does
not claim a general prefill speedup. Broader single-token replacement,
cross-token state retention and width-four convolution were rejected after
model regressions despite favorable isolated timings.

The current source-matched primary includes all three stages and has SHA-256
`0ad3db65fcda9a59629a81d3a93b85f2af7dd40013207ced7088b19a6b0c132a`.
All 14 preserved GDN kernel instruction bodies match the previous primary;
none of the 1,574 inspected selected specializations spills to private memory.
A fresh check through the promoted default registration passed all 75 recurrent
tests. Four focused validator CPU tests, CLI/checker help and diff whitespace
checks also passed. The full 804-test suite was not repeated for stage three.
See the [native kernel report](NATIVE-KERNEL-PERFORMANCE.md) for exact shapes,
model settings, measurements and limits. These results do not establish
other-GPU compatibility or hardware bandwidth saturation.

## Residual fusion and larger MTP graphs: 2026-09-26

Fresh profiles on the optimized MiMo 9B BF16-MTP/F16-cache and Qwenseek 27B
quantized-MTP/Q6-cache configurations preceded the next fusion and dispatch
experiments. Both ran on RX 7800 XT / gfx1101 using the existing verified
head/attention ABI-3 binary. No native rebuild was needed.

- The native residual/RMSNorm qualification passed 324 bit-exact comparisons.
  FP32 normalized output and FP16-residual/FP32-update combinations remain
  outside the new fusion's qualified envelope.
- Six completed comparison suites preserved all 28,672 output tokens across
  224 measured continuations, including exact MTP draft windows. Warmups and
  early trials that failed to activate the candidates are excluded.
- Residual fusion and batched readback did not establish useful repeatable
  gains. The wider graph improved warmed 9B decode by 0.41–0.79%, but fresh
  captures added first-token latency without a consistent total-request win.
  The 27B graph results were neutral or slower. No candidate was promoted.
- The final focused Linux suite passed 36 tests. After archiving and removing
  the experimental hooks, the primary runtime passed 804 tests on Windows
  (46 dependency/platform skips) and 804 on Linux (10 Windows-only skips).
  CLI help and diff whitespace checks passed.

The runtime source and registered binary remain unchanged by this round;
the retained repository changes are documentation. GPU profiling returned
inclusive event intervals but no usable kernel self-time or bandwidth
counters. These results do not establish memory-bandwidth saturation, broad
model compatibility, or a benefit from a persistent scheduler. Full tables,
capture costs, numerical limits and private evidence locations are in the
[investigation report](FUSION-DECODE-PERFORMANCE.md).

## Consolidated runtime integration: 2026-09-26

The pending packed-kernel/cache changes and the complete MiMo branch chain
were combined in one checkout, including conversion and packaging tools,
BF16 MTP, rowwise verification, optional vision, and their tests and reports.
Merge resolution preserves the qualified native extension sources exactly;
the registered head/attention ABI-3 binary was reused without rebuilding.
Validated packed kernels and attention schedules remain automatic, with
unsupported cases retaining their guarded fallbacks.

- Windows: 804 tests successful, with 46 dependency/platform skips.
- Linux inference environment: 804 tests successful, with 10 Windows-only skips.
- CLI help, syntax parsing of all 91 changed Python files, diff whitespace,
  and public-file credential/workstation-path checks passed.
- Ordinary MiMo CLI generation with BF16 MTP depth 2, rowwise verification,
  F16 cache and context 4096 preserved all 64 output IDs against diagnostic
  kernel controls. The primary recorded 128 packed-head calls; the control
  recorded zero. Both exercised 336 rowwise attention windows.
- The MiMo BF16-MTP vision server passed image JSON/SSE output agreement,
  text requests before/after the image, and remote-image URL rejection.
  Health recorded four completed requests, zero failures/cancellations,
  and 52 packed-head calls.
- The 27B Q6/MTP-depth-2 server processed the same 14333-token prompt through
  JSON and SSE, producing matching 32-token responses. Health recorded two
  completed requests, zero failures/cancellations, 108 packed-head calls,
  and 438 automatic attention calls.
- Both servers shut down cleanly through their stop files; every inference
  launcher exited zero. The temporary WSL keepalive was stopped afterward.

These are integration checks, not new throughput or broad-quality benchmarks.
The earlier 2117 native checks and 716 attention-oracle comparisons remain
documented in [the head/attention report](HEAD-ATTENTION-PERFORMANCE.md).
The image check used one synthetic color fixture. Existing model, cache-policy,
vision, precision and GPU compatibility limits still apply. Portable source
and reports are committed; raw evidence stays in ignored
`artifacts/main-integration-20260926/`.

## Vocabulary head and occupied-context attention: 2026-09-26

The next two roadmap items have native and model coverage on RX 7800 XT /
gfx1101. Repacked-head ABI 3 preserves FP16/FP32 arithmetic, shares its bounded
compressed view with MTP and selects supported rows automatically. Attention
uses cache format, query/KV geometry and occupied page-table bounds to choose
its schedule. Unsupported cases retain inherited dispatch.

The fresh 110-unit build passed 2117 GPU checks: 185 head, 116 attention graph/
stream checks and 1816 existing projection/prefill/MLP checks. All 332 native/
build fingerprints matched. Attention sweeps passed another 716 independent
FP32-oracle comparisons. Windows and Linux each ran 567 unit tests without
failures, with 25 Windows dependency/platform skips and 10 Linux Windows-only
skips. Four supervised OMP implementation packages completed successfully.

Corrected FP16 head trials preserved all 6912 measured output tokens and MTP
acceptance windows across the 9B and 27B models. The candidates recorded 1932
and 1776 packed-head calls, respectively. Decode gains were 0.44–1.94% for
MiMo BF16-MTP and 0.96–1.97% for the 27B quantized MTP model. Earlier FP32-only
full-model head trials never dispatched and are explicitly invalidated in the
report; their apparent model gains are withdrawn.

At 32K occupied tokens, Q8 attention improved target-only decode by 11.20%
on 9B and 10.80% on 27B. The 9B continuation changed after 84 common tokens;
both inspected binary-search functions passed 10801 examples, and timing the
shared prefix retained an 11.24% gain. This is a narrow functional check,
not proof of unchanged broad model quality. A warmed 27B Q6/MTP comparison
at 32K improved from 28.93 to 37.56 tok/s (29.82%), preserving all 768 measured
tokens and draft acceptance windows. Other attention comparisons and
the final public-interface checks are recorded in the
[complete report](HEAD-ATTENTION-PERFORMANCE.md). Extra future-model geometries
have operator coverage only; no additional GPU family is validated.

The qualified binary is registered locally as primary. Normal MiMo target-only
CLI generation matched 64 tokens against diagnostic controls and reported
96 packed-head calls plus 512 automatic attention calls. The normal 27B MTP2
server returned matching 64-token streaming/non-streaming responses and a
sampled response. Health reported three completed requests, zero failures,
175 packed-head calls and 748 automatic attention calls. Monitor-controlled
shutdown was clean and the launcher exited zero. The 9B BF16-MTP numbers use
the frozen Step4 evaluator; main-CLI MiMo coverage is target-only.

## MiMo tiled prefill and paired MLP: 2026-09-26

The next two roadmap items are implemented and the measured shape policy is
primary. Generation and serving automatically select verified packed prefill,
paired gate/up plus SwiGLU, and dense WMMA fallback. The new gfx1101 extension
passed 1,816 GPU checks; all 331 native/build source fingerprints matched.
Both CPU suites passed 542 tests (25 skips on Windows, 10 on Linux).

The final policy preserved all 8,640 output tokens across 108 measured
BF16-MTP requests with 256- and 1024-token prefill chunks. With 256-token
chunks, 1244/2924-token prompts improved from 865.74/882.83 to
1386.28/1401.85 prefill tok/s versus the original BLAS baseline. Improvements
over the faster WMMA controls are smaller, and decode gains remain modest.
The broader packed policy was rejected for both performance and changed
long-prompt token sequences; its losing shapes retain dense fallback.

The normal public CLI, using the newly registered binary with no config or
optimization flags, selected all three native capabilities and matched 125
target-only output tokens against disabled-control paths. Live loopback HTTP
streaming and non-streaming matched 112 tokens; monitor-controlled shutdown
completed with launcher exit zero. See the
[complete report](PREFILL-MLP-FUSION.md) for exact dispatch bounds, accepted and
rejected measurements, public-interface checks, binary identity and limits.
This does not establish new 27B, RDNA4 or broad model-quality coverage.

## MiMo packed projections: 2026-09-26

The requested MiMo 9B baseline, packed MLP scheduling sweep and packed
10–64-row implementation are complete on gfx1101. A fresh 110-unit native
build passed 1,441 GPU checks; all 329 source/build fingerprints matched.
Windows ran 520 unit tests (25 skips), and the Linux runtime ran the same 520
(10 Windows-only skips), with no failures in the correctly configured runs.

Repeated BF16-MTP model comparisons show about 1.98 times faster prefill on a
41-token prompt with exact output-token agreement. Longer prompts and decode
show no consistent gain. MLP warp overrides were not promoted: four warps
regressed decode, and a separate MLP-only 16-warp diagnostic changed one SQL
completion. Default MLP scheduling remains unchanged. The verified ABI-1 build
was subsequently promoted to the local primary registration; generation and
serving automatically select its packed 10–64-row path. Older binaries retain
fallback, and `--no-packed-mid` is available for diagnosis.

After promotion, both unit suites ran 531 tests successfully (25 Windows
dependency/platform skips; 10 Linux Windows-only skips). A normal MiMo launch
with no config or kernel flag selected packed-mid ABI 1 and matched all 64
output tokens from the earlier explicit packed run. Process and monitor exited
zero. The tested native binary did not change.

The actual main public CLI also passed a held-out target-only comparison with
64 identical generated tokens. See [PACKED-MLP-PERFORMANCE.md](PACKED-MLP-PERFORMANCE.md)
for baseline rates, both successful and rejected experiments, commands, binary
identity, OMP assistance, raw-evidence locations and limits. This is not a new
27B, RDNA4, broad-quality or saturated-memory-bandwidth validation.

## Checkpoint rename retry: 2026-09-24

Two MiMo conversion launches on WSL's Windows-mounted model drive completed
their module writes but failed with `PermissionError` at `ckpt_new -> ckpt`.
Checkpoint saving now retries only permission failures, rechecking sibling
paths and an absent destination before each attempt. Each rename is bounded
to 11 attempts and 7.5 seconds of requested sleep; existing process deadlines
remain in force. Persistent errors still stop conversion. The helper does not
copy/delete payloads or change quantization calculations, calibration or seeds.
The shared ownership contract remains necessary: path checks are not an
OS-level atomic no-replace primitive against arbitrary external writers.

- 16 targeted WSL unit tests passed; Windows passed 13 and skipped three
  unavailable symlink cases. Tests cover retry exhaustion, unrelated errors,
  changed paths during backoff, preserved bytes and preexisting destinations.
- Eight CPU filesystem cases with 64-MiB synthetic payloads did not reproduce
  the error. A 4,294,978,644-byte synthetic payload did: two permission failures
  were followed by success after 0.1/0.2-second sleeps. Independent readback
  matched SHA-256 `8818012e4c68c8ad2ea9bac4bdaea91c7fd6fb10a9afc7431b46aaf1b5fb9cc8`.
- This demonstrates a recoverable permission failure on the tested filesystem;
  it does not establish the underlying OS/handle cause or a universal size
  threshold. Full-model conversion with this helper is still pending.

Source: `vendor/rocm-exl3/exllamav3/conversion/checkpoint_io.py`;
tests: `tests/test_checkpoint_io.py`. Detailed MiMo provenance and retained
failed attempts are recorded in the research repository's step-3 report.

## mul1 and RDNA4 update: 2026-09-16

Implementation proceeded in two stages with bounded OMP assistance: mul1
small-M support first, then the shared RDNA4 WMMA adapter. Native builds used
the existing ROCm 7.2.4 environment and fresh output directories. CPU test
results and cross-compilation are not RDNA4 hardware validation.

- Linux: 452 tests, 442 passed and 10 Windows-only skips. Windows: all 67
  launcher tests and four new validator contract tests passed. CLI help and
  whitespace checks passed. The Linux suite includes model storage/codebook
  audit checks, legacy-binary decode-fusion fallback regressions and bounded
  conversion-error metrics against the original full-tensor formulas.
- The mul1-stage gfx1101 build passed 408 packed projection/graph cases and
  56 prefill GEMM checks. Coverage includes cb0/mul1, bits 2/3/4, rows 1–9,
  FP16/FP32 output, all three small-M variants, split-K, non-default streams,
  canaries, external capture and native MLP graph pointer patching. Packed
  decode matched the independent CPU reader exactly; worst projection/MLP
  relative L2 error was 0.000927 (gates 0.005/0.01).
- Standalone WMMA probes compiled for gfx1101, gfx1200 and gfx1201. Extracted
  RDNA4 code objects contain native FP16, BF16 and INT8 WMMA instructions.
  On gfx1101, all scalar-reference primitive checks and 2,304 checks of the
  actual RDNA4 input/accumulator adapters passed. Each conversion direction
  is checked independently, including integers above FP32's exact range.
- A fresh full extension compiled and linked all 110 source units for gfx1101,
  gfx1200 and gfx1201. All three code objects were extracted and confirmed;
  all 327 recorded native source/build fingerprints matched the final build.
  The final multi-target binary passed the same 408 packed/graph and 56
  prefill checks plus the primitive suite through the public guarded validator
  on gfx1101. Both validator and monitor exited successfully.
- The local dense Qwen-family 27B model matched the previously registered
  binary's input hashes and all 160 output tokens across a 32-token warmup
  and 128-token generation case. Settings: context 4096, Q8 K/V, MTP depth 4,
  WMMA register-B small-M and WMMA prefill. This is a bounded cb0 model
  regression, not a mul1 model test or throughput study. The accepted binary
  was registered locally with the previous registration retained as a backup.

- A complete BF16-source 27B mul1 model was converted to 9.402 decimal GB,
  including MTP and metadata. All 409 mul1 markers were verified. Large-head
  error reporting completed with bounded memory, and its packed head matched
  the pre-fix weights byte for byte. All 14 comparison processes and their
  monitors exited successfully; repeated speed-run output tokens matched.
- With the same mul1 weights, fused versus older fallback decode measured
  31.90 versus 12.37 tokens/s on SQL and 58.15 versus 17.72 on binary search,
  with exact output-token agreement. Both models recovered all three values
  from 119,808 occupied input tokens. Fixed 128-token coding decode at that
  occupancy measured 25.51 / 31.56 tokens/s for baseline/candidate.
- The candidate failed the first-occurrence coding task on duplicate inputs;
  the baseline passed. Target-only and older-binary controls reproduce the
  candidate's incorrect answer. Its head uses 3 bits versus the baseline's 4,
  and calibration is only 4 x 512 tokens. This is not a quality-equivalent
  replacement or a BF16-fidelity claim. See [MUL1-VALIDATION.md](MUL1-VALIDATION.md)
  for the complete protocol, quality review, memory measurements and limits.

The existing ROCm `SharedSignalPool` teardown warning remains reproducible
with baseline and candidate tests. No RDNA4 device was available. RDNA4
numerical inference, performance, sustained serving, clean installation and
broader model/MoE validation remain outstanding.
See [GPU-COMPATIBILITY.md](GPU-COMPATIBILITY.md) for the exact envelope,
implementation references and tester commands.

## Full CLI follow-up: 2026-09-14–15

The decode-first follow-up retained a small MTP host-readback reduction and
revised the guarded WMMA prefill kernel. OMP's default model assisted bounded
implementation and investigation; no new security-agent review was performed.

- Linux inference environment: 426 tests, 416 passed, 10 Windows-only skips.
- Windows: all 67 launcher tests passed. The earlier broad Windows test attempt
  had four dependency import errors (NumPy/FastAPI unavailable) and 18 skips;
  it is not reported as a passing full suite.
- Revised native binary: all 56 GPU operator checks passed, including both
  sides of the new 512-row dispatch boundary, partial tiles, long reductions,
  subnormals, strided canaries, invalid inputs, streams and graph replay.
- Full CLI at capacity 120064, Q8, long attention, chunk 1024, MTP 6/0.6 and
  prefix reuse: all 11 baseline/revised input hashes and raw output sequences
  matched. Warm prefill was approximately 556 / 531 / 473 tok/s at occupied
  prompt lengths 3874 / 15391 / 30706. A same-session 15K control confirmed
  a modest 3.3% prefill gain; decode was effectively unchanged.
- Chunk 512/2048 each matched all five shared request outputs. A combined
  decode-flag test matched all 10 outputs but offered no aggregate speed gain.
- The revised binary passed 11 separate HTTP reasoning, streaming, tool and
  lifecycle checks. Health ended with 18 completions, one deliberate
  cancellation and zero engine failures, followed by clean shutdown.
- Exact fresh-versus-cache-repeat output **failed at 30K on both kernels**
  after 241 matching generated tokens. Verification-round traces differ near
  token 15; numerical causality remains unproven. The original client assertion
  failed despite a clean server exit. This limit is retained in the report and
  does not count as a passing exact-reuse check.
- Final source fingerprints matched the built native extension, the registered
  binary hash matched, and the public-file path/credential-pattern scan was
  clean. Benchmark servers stopped and released the GPU lease.

See [RUNTIME-PERFORMANCE.md](RUNTIME-PERFORMANCE.md) for the full CLI protocol,
flag comparisons, recommended command and remaining limits. This does not
validate a fully occupied 120K prompt, broad answer quality, clean installation
on another machine or the absence of every security issue. The pre-existing
native probe `SharedSignalPool` teardown warning remains unresolved.

## Native prefill update: 2026-09-13

The optional `--prefill-gemm wmma` path was built and exercised on gfx1101 in
the existing ROCm environment. A full native build was followed by incremental
candidate builds that checked source/header, compiler-setting and reused-object
fingerprints. The final binary was hash-verified before inference. This does
not establish a clean package installation or compatibility with other GPUs.

- Linux inference environment: 419 tests run, 409 passed, 10 Windows-only skips.
- Windows: 64 launcher tests and 11 native optimization contract tests passed.
- Final native binary: all 39 GPU operator checks passed, including numerical
  references, long reductions, exact subnormals, strided-output canaries,
  fallbacks, malformed arguments, aliases, non-default streams and graph replay.
- Controlled BLAS/WMMA model comparison: all 11 input hashes and output token
  sequences agreed. Warm prefill improved 1.86x at 4K and 1.79x at 16K without
  prefix reuse. The same final binary was used for both implementations.
- Runtime flags: 112 requests across 12 configurations at capacity 32768,
  followed by 33 requests across three configurations at capacity 120064.
  All 33 larger-capacity outputs agreed with the control. The selected command
  uses chunk 1024, WMMA prefill, MTP depth 6/confidence 0.6 and Q8 K/V.
- Final production HTTP: 11 reasoning/SSE/tool/lifecycle checks, nine code and
  prefix-reuse requests, three browser-boundary rejection checks and a seeded
  sampling/reuse check passed. Health ended with 18 completions, one deliberate
  cancellation and zero engine failures. Explicit shutdown was confirmed clean.
- Live socket snapshots showed a loopback listener and the incoming local test
  connection, then only the listener at idle. No outbound connection was observed.
  Public-file scans found no personal workstation paths or credential patterns;
  private models, binaries, installation records and artifacts remain ignored.
- The security-engineer review found no confirmed reportable vulnerability in
  the native dispatch, runtime propagation or HTTP/prefix boundaries. This is
  a bounded review, not proof of universal memory safety or absence of leaks.

See [GPU-PERFORMANCE.md](GPU-PERFORMANCE.md) for the profile, flag sweep,
serving acceptance and limitations. The existing ROCm `SharedSignalPool`
teardown warning remains reproducible with both BLAS and WMMA.

## Storage and prefill update: 2026-09-13

Validated weight placement, chunk sizing, and opt-in process-local prefix reuse
on the same dense 27B Qwen-family EXL3 model and gfx1101 environment. The native
extension stayed unchanged and hash-verified. No native build was performed.

- Linux inference environment: 415 tests run, 405 passed, 10 Windows-only skips.
- Windows: all 63 launcher and 32 resource-limit tests passed. CLI help exposes
  the mode-specific chunk defaults and prefix-reuse option.
- GPU chunk matrix: 32 requests across 1K/4K/8K/16K prompts and chunks
  256/512/1024/2048, with no engine failures. Identical input hashes and eight
  output token IDs agreed across configurations and repeats.
- GPU prefix checks: all 12 cases passed with MTP enabled and all 12 passed
  with MTP disabled. Coverage includes cache-off references, identical/appended
  reuse, early-prefix misses, cancellation recovery, and seeded output agreement.
- Production HTTP at 120064 context: all 11 reasoning/SSE/tool/lifecycle checks
  and all nine code-workload requests passed. Four repeated code prompts gave
  identical greedy output; a follow-up chat turn reused the shared prefix.
  Final health reported 16 completed requests, one deliberate cancellation,
  zero engine failures, and bounded live checkpoint memory.

Serve defaults to chunk 1024; other modes retain 256. Prefix reuse defaults to
off and was explicitly enabled for the HTTP acceptance. Measured fresh prefill
improved about 9% in the chunk sweep; reused prompts showed much larger latency
reductions without inflating compute throughput. See the full
[storage and prefill measurements](PREFILL-PERFORMANCE.md) for timings and limits.

The configured 120064 capacity was exercised with prompts up to 14992 tokens;
this is not validation of a fully occupied 120K context. Generated outputs were
short and do not establish broad quality or sampling equivalence. The native
runtime emitted a `SharedSignalPool` teardown warning on the completed study
processes; native resource-lifetime investigation remains separate work.

The final security-engineer review found no reportable vulnerabilities in this
bounded change. Live Host/Origin/content-type rejection probes passed. The exact
runtime process owned one loopback listener and no established or other network
sockets at observation. This is not a guarantee against all data leakage. Prefix
reuse is intended for trusted local clients: cache timing and token counts can
reveal whether a guessed prefix was seen earlier, and logical invalidation is
not secure memory erasure. Keep reuse off across mixed-trust local clients.

## Runtime update: 2026-09-13

Validated the updated launcher, HTTP adapter, reasoning channels, sampling, and
console telemetry using the existing compatible ROCm environment and verified
native extension. No package installation or native rebuild was performed.

### Automated checks

- Linux inference environment: 399 tests run, 389 passed, 10 Windows-only skips.
- Windows: all 61 launcher and 32 resource-limit tests passed, including the
  Windows-specific cases skipped on Linux. Six serving-engine fixture tests also
  passed without loading a GPU model.
- CLI help passed; the removed `--execute` flag is rejected. Installation execution
  permissions, extension verification, resource limits, and the shared GPU lease
  remain enforced.
- Eight targeted security regressions passed, included in the Linux total.
- The full suite could not run in the default Windows Python because its NumPy
  and FastAPI dependencies were unavailable; the complete suite ran in WSL instead.

### Real GPU acceptance

A local dense 27B Qwen-family EXL3 model ran on an AMD Radeon RX 7800 XT
(gfx1101), with Q8 K/V cache and integrated MTP depth 6, confidence 0.6.

| Configuration | Result |
| --- | --- |
| 4096 context, default attention, allocator fraction 0.85 | 11 acceptance checks passed; 9 completed requests, one deliberate cancellation, zero engine failures; explicit clean shutdown |
| Seeded sampling on the 4096 server | Two requests with temperature, top-k, top-p, min-p, and penalties produced identical output with the same per-job seed |
| 120064 context, long attention, allocator fraction 0.90 | Loaded successfully; three short requests passed nonstream reasoning, SSE reasoning, and thinking-off checks; healthy afterward |
| 120064-context load | 145.93 seconds; 12568 MiB Torch reserved memory |

The 4096-context checks also covered truncated reasoning, rejected template
options, raw completions, structured tool calls, reasoning history on a tool-result
turn, and cancellation recovery. All tool results were synthetic, fixed data;
no generated command was executed. A warmed short request on the larger-context
server reported 71 prefill tokens in 0.484 seconds and 135 decode tokens in
2.536 seconds. Decode accounting excludes the first emitting MTP iteration.
These observations are smoke-test measurements, not a throughput benchmark.

The local llama.cpp build also loaded the corresponding 27B IQ3_M GGUF and
completed normal and streamed chat requests. Both exposed separate
`reasoning_content`; its terminal reported prompt and decode timings. It was
stopped after comparison. Different quantizations and decode configurations
prevent an apples-to-apples performance comparison.

### Security and privacy

The final security-engineer review led to two fixes: reject foreign Host/Origin
headers and non-JSON browser POSTs before request admission, and keep engine
exception details out of public HTTP/SSE errors. Live probes after inference
confirmed health 200, foreign Host 400, foreign Origin 403, and text/plain POST
415. The runtime process had one loopback listener and no established sockets
at the final observation. Offline loading and data-only generated tool calls
remain in place; routine serving status contains no prompt or completion text.

This is a bounded review and point-in-time network observation, not proof of
absence of every possible data leak. Other local processes remain unauthenticated
by design. Private artifacts inherit the volume's existing multi-user ACLs;
ignored files are not an access-control boundary. Raw evidence stays in ignored
local artifacts.

### Limits

The 120064 setting validates allocation and short requests, not a fully occupied
120K prompt or long-context answer quality. CPU MoE flags are wired to the existing
backend and reject incompatible dense models, but actual MoE execution was not
validated: this EXL3 model is dense. Other models, templates, GPU architectures,
broad sampling quality, fresh builds, and prolonged serving require separate
validation. OpenCode's reasoning settings were updated and the compatible API
was verified; the OpenCode UI itself was not exercised.

## Earlier source-export validation: 2026-09-11

The following records the earlier existing-environment source export smoke test,
not a clean-install or broad compatibility certification.

## CPU checks

- Windows: 355 tests, successful, 14 skipped.
- Linux inference environment: 355 tests, successful, 10 skipped.
- CLI help works without model loading or installation metadata.

Coverage includes launcher boundaries, model-free registration, resource limits, telemetry selection, cache/tool protocols, timing, HTTP behavior and socket lifecycle. Platform/dependency skips remain explicit. New checks exercise different detected GPU/RAM totals, configurable stop thresholds, missing/ambiguous adapter handling, allocator forwarding, and persistent-server timeout behavior. OMP's default model assisted implementation; final review and acceptance used the actual exported files.

## GPU server smoke

The public source loaded a local 27B Qwen-family EXL3 model on gfx1101 through an existing compatible ROCm environment and a previously verified native extension. No weights or binary are distributed.

| Setting / observation | Result |
| --- | --- |
| Context / cache | 4096 / Q8 K and V |
| Integrated MTP | Maximum 6, adaptive confidence 0.6 |
| Attention profile | Default |
| Torch allocator fraction | 0.85 for this bounded smoke |
| Model loads | 1 |
| Generation requests completed | 14 of 14 |
| GPU engine failures | 0 |
| Readiness | 58.93 seconds |
| Entire acceptance including shutdown | 95.33 seconds |
| Shutdown | Explicit stop; clean shutdown confirmed |

Checks covered basic generation, four repeated raw completions, multi-turn chat, named/required function calls, SSE, tool-result turns, multiple/reordered results, deliberate truncation errors and subsequent recovery. The two deliberately invalid tool outputs produced the expected protocol errors while the engine stayed healthy. No model-generated commands were executed.

The worker recorded `timeout: null` for serving. Resource guards stayed active; the smoke's external supervisor imposed its own bounded acceptance deadline and stopped the server explicitly. This does not reintroduce a server lifetime cap.

## Export review

The public tree excludes models, compiled binaries, private installation/configuration and build records, raw logs, reference/calibration corpora, developer jobs and research handoffs. Public documentation links were checked. A file-content scan checked for local identifiers/paths and credential patterns. Source files and recorded local configuration in the original runtime were fingerprinted before and after export and matched.

Raw acceptance logs, responses, environment details and fingerprints remain private. They are not required to launch the source release.

## Remaining limits

No new native build, package installation, throughput optimization, full 98K/120K run or BF16 comparison was performed for this export. The smoke reused an existing compatible binary; it does not establish that a fresh full build reproduces it. Other GPU architectures, other models/templates, broad quality and prolonged serving need separate validation. Q4/MTP exact equivalence remains unresolved. No 60/80 tok/s or universal harness/model claim follows from this acceptance.
