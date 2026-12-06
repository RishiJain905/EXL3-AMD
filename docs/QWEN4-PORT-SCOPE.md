# Qwen4-35B-A3B port: scope

Written 2026-12-05. This is a plan; nothing in it is implemented. The full
forward-pass specification, with source citations, is in
[QWEN4-ARCHITECTURE.md](QWEN4-ARCHITECTURE.md).

Target: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on the
RX 7800 XT (gfx1101, 15.80 GiB usable VRAM, ~495 GB/s sustained), with 31 GiB
host RAM (23–24 GiB in WSL) and the EXL3-Runtime WSL disk on the F: NVMe.

Design references:
- `satellitedown/qwengine` (CUDA/Blackwell-only; cloned to
  `F:/Personal/AI/Qwen-Engine/qwengine`). Read it for algorithms only; its
  kernels are sm_120a PTX.
- transformers `models/qwen4_moe` and llama.cpp `src/models/qwen4exp.cpp`,
  the two references used for correctness.

## What is new compared with Qwen3.5-MoE

| Component | Qwen4 | Existing precedent in this repo |
| --- | --- | --- |
| Gated DeltaNet (30 layers) | Same as Qwen3.5 except the output gate: `sigmoid(z)` instead of `silu(z)` | `GatedDeltaNet` and its native kernels; validated on gfx1101 with the 27B |
| MoE (40 layers) | 256 experts, softmax top-8 renormalised, I=512, shared expert with sigmoid gate | `BlockSparseMLP` grouped prefill and small-M decode; shapes pass eligibility; validated only through Inkling2 |
| QSA sparse attention (10 layers) | 16Q/2KV × 256 GQA, gated output, partial RoPE 64. Indexer: 4×128 queries, mean-pooled raw keys over 4-token blocks, ReLU score, top-512 blocks plus a 0–3 token tail. Exactly dense when the context is ≤ 2051 | DSV4 CSA (compress rate 4, top-512) for the indexer design; `ext.dsa_topk`; `CacheLayer_MLA_fp16` `k_idx` plane. **No gathered-GQA attention kernel exists.** |
| Gated residual (hyper-connections) | 4 FP32 streams. Per sublayer: per-stream norm, rank-256 down + silu/4, up + sigmoid, mean mix; inject `2σ(Wi·x/4)` scales the residual write. A final mixer replaces `model.norm` | Stream scaffolding in `hyperconnections.py` (`ExpandStreams`, `HyperHead`). The native `hc_mix` is the DeepSeek Sinkhorn form, not this. The rank-64 `Inkling2MessageGate` HIP kernel is the closest fused precedent |
| Per-layer n-gram embedding (PLE) | Layer 1 only. 16 hashed lookups per token (8 bigram, 8 trigram) into a 160M × 128 table, a key/value gate per stream, then a dilation-3 depthwise conv over 8192 channels | **None.** No file-backed mmap loader, no hashing, no token-history state |
| MTP | One QSA layer with HC and MoE. Inputs are the pre-mixer 8192-wide residual plus the next token embedding. Its own KV/indexer cache; no PLE | `Qwen3_5MTPModel` plus the draft-step graph. Project optimizations match `type(draft) is Qwen3_5MTPModel` exactly and would skip a subclass |
| lm_head | Untied, 248320 × 2048 | Packed head / shortlist |

## Memory budget

Parameter counts come from the checkpoint shapes:
- routed experts: 32.21B
- GDN: 1.01B
- QSA: 0.29B
- shared experts: 0.13B
- HC: 0.34B
- lm_head: 0.51B
- routers and PLE projections: 0.04B
- MTP: 0.86B

The 0.51B token embedding stays on the CPU, as it does today. The n-gram table
stays on disk.

The table assumes these widths for everything except the experts:
- GDN, QSA and shared experts: 5 bpw
- HC: 8 bpw
- lm_head: 6 bpw
- routers and PLE projections: FP16

| Routed experts | Target weights | MTP | Weights read per token | Bandwidth floor |
| ---: | ---: | ---: | ---: | ---: |
| 2.75 bpw | 11.90 GiB | +0.31 GB | 2.05 GB | 4.1 ms |
| **3.0 bpw** | **12.83 GiB** | **+0.33 GB** | **2.08 GB** | **4.2 ms** |
| 3.25 bpw | 13.77 GiB | +0.36 GB | 2.11 GB | 4.3 ms |
| 3.5 bpw | 14.71 GiB | +0.39 GB | 2.14 GB | 4.3 ms |

Add these on top of the weights:
- KV and indexer cache: about 21 KB per token at FP16 (10 layers × (2×2×256×2 B + 64 B)), so 0.69 GB at 32K and 2.8 GB at 128K.
- GDN state: about 63 MB.
- Runtime workspace: about 0.7–1.0 GiB (Inkling2 measurements).

The ceiling is set by the runtime's guards, not by the card's 15.80 GiB:
- Torch is allowed 0.90 of detected memory by default (`--gpu-memory-fraction`).
- The Windows monitor stops the run at 0.95 of dedicated memory
  (`--max-gpu-memory-fraction`), and that figure includes the display.
- Inkling2 Profile B peaked at 14.75 GiB, so about 14.5–15.0 GiB is usable in
  practice.

The budget leads to three conclusions:

- **3.0 bpw experts fit in VRAM only at about 32K context.** That assumes MTP
  and FP16 KV: 12.83 + 0.31 + 0.64 + ~0.7–1.0 GiB comes to about 14.5–14.8 GiB.
  - 64K needs either quantized KV on the QSA layers (later work) or 2.75 bpw
    experts.
  - 3.25 bpw fits only at short context without MTP.
  - 3.5 bpw needs CPU offload.
- **Expert bit width barely changes decode speed.** Only 8 of 256 experts are
  read per token. About 1.7 GB of each token's ~2.1 GB read comes from the
  always-active weights: GDN/QSA/shared projections, HC and lm_head.
  - Speed comes from the widths of the always-active weights.
  - VRAM fit comes from the expert width.
  - Treat these as two separate dials in conversion profiles.
- The bandwidth floor of about 4.2 ms per target token is a lower bound, not
  a forecast. The measured anchor on this card is Inkling2 on this engine
  (similar MoE, about 48 layer visits): 54–58 tok/s with no drafting.

## Model inputs and storage

- **BF16 checkpoint:** download all of `Qwen/Qwen4-35B-A3B`, about 113.6 GB, to
  the D: HDD (819 GB free), next to the existing work directories.
  - It is conversion input and the BF16 reference source.
  - The 128 `ple_embedding.ngram_embedding.shard_*` tensors (~41 GB) are
    included only so the reference forward can read exact BF16 n-gram rows;
    conversion skips them, and the vision tower.
  - The reference reads 16 rows per token, so random reads from the HDD are
    acceptable offline.
- **n-gram table:** do not convert it. Read the Unsloth engram GGUF directly.
  - [`engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram)
    is 11.52 GB. Rows are 72 B (four IQ4_NL blocks of 32 values).
  - The Q8_0 variant is 21.76 GB with 136 B rows.
  - Both file sizes equal rows × row size plus 192 bytes. That means one
    contiguous row-major tensor that can be mmap'd in place.
  - Unsloth measured that the engram precision moves mean KLD from 0.0352
    (BF16 table) to 0.0375 (IQ4_NL table) at UD-Q4_K_XL. IQ4_NL is the default.
- **Where the table lives at runtime:** inside the EXL3-Runtime ext4 disk
  (F: NVMe), never on `/mnt/*` and never on the D: HDD (about 35 ms per
  random read). Each token reads 16 rows, about 1.2 KB.
- **Disk space:** F: has about 51 GB free and must hold the 11.5 GB table plus
  the ~14 GB EXL3 output if it moves off D:.

## Phases

Each phase ends with the stated exit check. Record dated results in
`VALIDATION.md`, as for the other models.

### Phase 0: references and baseline

- Build current upstream llama.cpp (the TQ-Optimizer forks predate Qwen4
  support, PR #33626) and run one Unsloth GGUF. This is a working baseline and
  gives same-card tok/s numbers.
- Write `scripts/measure_qwen4_kld.py`, modelled on `measure_inkling2_kld.py`.
  - That script is a standalone, hand-written BF16 forward. It streams one
    layer's shard at a time onto the GPU in a single pass over all evaluation
    prompts, and it does not use the EXL3 architecture module.
  - The Qwen4 version computes the BF16 reference logits on a fixed
    multi-domain prompt set. It also saves per-layer hidden states, which
    become the Phase 1 oracle.
  - n-gram rows are read straight from the BF16 shards.
  - Running all of transformers is not possible here: about 72 GB of core
    weights against the 24 GiB WSL limit.
- Sanity-check the reference itself against llama.cpp running UD-Q8_K_XL on
  the same prompts. Mean KLD should land near Unsloth's 0.017.
- Measure the relevant Unsloth GGUFs on the same prompt set, so the EXL3 and
  GGUF numbers come from one method.
- Check engram GGUF row order and dequantization: parse the GGUF header, then
  compare about 1,000 random rows against the BF16 shards.

Exit:
- baseline numbers recorded;
- the BF16 streaming reference agrees with llama.cpp Q8 at the expected KLD;
- reference logits and hidden states saved;
- engram rows checked.

### Phase 1: PyTorch reference architecture

Add `architecture/qwen4.py` and register it. It contains:
- **Config:** from config.json; ignore the class defaults, which differ.
- **GDN:** a `sigmoid` output-gate option on `GatedDeltaNet`.
- **QSA:** a module with an indexer, a pooled-key plane and boolean block
  selection, in torch.
- **HC:** a mixer module built on `ExpandStreams`/`HyperHead`.
- **PLE:** a module with a host-side n-gram store (mmap of the engram GGUF,
  CPU dequant, `MADV_RANDOM`) and hashing. Token history and conv state live
  in a new recurrent-state type next to `GDNState`.
- **MTP:** a `Qwen4MTPModel`. Widen the project's exact
  `Qwen3_5MTPModel` type checks to cover it.

Exit:
- Hidden states after each layer match the Phase 0 BF16 streaming reference,
  both in the dense regime (≤ 2051 tokens) and past it (sparse).
- The n-gram row ids match the reference hash exactly, including EOS
  resets.

### Phase 2: conversion

- Write a Qwen4 conversion path modelled on `convert_inkling2_exl3.py`:
  - skip the PLE shards and the vision tower;
  - keep routers, indexer `index_qk_proj` and PLE projections in BF16/FP16;
  - calibrate with all experts active.
- Use the `mul1` codebook for experts so CPU offload (which requires mul1,
  K ≤ 8) stays possible.
- Build profiles along the two dials above. Use integer-K mixes per layer
  group, as in the Inkling2 profiles:
  - experts at K3 everywhere (3.0), or a K2/K3 or K3/K4 layer-group mix for
    roughly 2.75 or 3.25;
  - always-active weights at K4–K6;
  - HC at K6 and K8.

Exit: a mean KLD and same-top-1 table vs BF16, on the Phase 0 set, next to
the GGUF rows. For orientation, Unsloth's own numbers are UD-IQ3_XXS
0.076 / 90.0%, UD-Q3_K_XL 0.057 / 91.4% and UD-Q4_K_XL 0.0375 / 93.2%.

### Phase 3: native decode kernels (gfx1101)

Each kernel follows the repo pattern: an ABI symbol, a capability probe with
fallback, a `--no-<feature>` override, and a `kernels/exl3/check_*.py`
validator against the CPU reference.

1. **QSA:**
   - a pooled-key update when a block completes;
   - a few-query indexer score kernel (4 heads × 128, ReLU sum);
   - top-512 selection via `ext.dsa_topk`;
   - a gathered-GQA sparse attention kernel (16Q/2KV × 256, up to 2051 keys, sigmoid output gate);
   - a page-major cache layer type with a `k_idx` plane.

   At ≤ 2051 tokens the existing dense attention path is exact. KV starts at
   FP16; quantized KV on this layer type is later work.
2. **HC:**
   - fused per-stream norm + down + silu/4;
   - up + sigmoid + mean mix;
   - inject.

   Later, fold the inject-scaled residual write into the out_proj / MoE
   combine epilogues.
3. **GDN:** a sigmoid output-gate variant of the gated-norm kernel.
4. **MoE:** add softmax-renormalised routing to the fused routed decode,
   which accepts only `dots` and `sqrtsp` today. Optional; the grouped path
   already works.
5. **PLE:**
   - hashing on the host;
   - row gather into pinned staging;
   - small GPU kernels for key/value/gate and the dilation-3 conv.

Exit: every new validator passes; greedy output is token-identical to the
Phase 1 torch path on the validation prompts.

### Phase 4: decode step graph

- Capture the full target step (Inkling2DecodeRunner precedent). The generic
  `graph_rdna` path is off on ROCm because of capture hangs on 7.2.x.
- qwengine's hand-fused op list comes to about 715 launches per token; an
  unfused PyTorch path will have more.
  - At this engine's ~2 µs per launch, eager execution costs at least 1.4 ms
    on top of the ~4.2 ms floor.
  - It also pays the separate 1.5–1.8 ms host gap per round seen in
    `DECODE-PROFILING.md`.
- The n-gram gather runs between steps, after sampling. It cannot be
  prefetched, but page-cache prewarm keeps it at memory speed.

Exit: counterbalanced target-only M=1 tok/s (the card throttles up to 33%;
see the TQ bench notes); launch count and host gap from
`profile_decode_round.py`.

### Phase 5: speculative decoding

- **MTP first.** Verification at T ≤ 8 needs rollback of the indexer pooled
  keys and raw-key ring, the PLE token history and conv state, and the GDN
  state (which already exists).
- **DFlash2 next:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
  395M parameters (about 0.2 GB at 4 bit). It shares the DFlash2 port planned
  in [SPEED-TARGETS-PLAN.md](SPEED-TARGETS-PLAN.md).
- No DSpark drafter exists for Qwen4.

Exit: tok/s and tokens per round at greedy and at the serving sampler.

### Prefill (runs alongside Phases 3–5)

Prompt processing needs batch versions of the new parts:
- QSA past 2,051 tokens: indexer scoring over all blocks for many queries, and
  sparse gathered attention (precedent: DSV4 sparse prefill);
- HC and PLE at prompt batch sizes;
- GDN through the existing FLA chunk path.

Until these exist, Phase 1 torch code covers prefill. Speed work on prefill
comes after decode.

### Phase 6: memory fallbacks and serving

- Per-expert hot-set placement for CPU offload, extending the current
  per-layer visit ordering. Routing over 256 experts is skewed, so a VRAM
  hot set should recover most of the offload cost; Unsloth reports 70 → 127
  tok/s on a 16 GB card with an expert cache.
- Prefix cache support for the new state types.
- Chat template support, including `reasoning_effort` (xhigh/high/low/off).

## Open risks

- **Quality.** EXL3 quality at 2.75–3.25 bpw on Qwen4 is unmeasured. It
  decides whether everything fits in VRAM.
- **Graph capture.** Full-step HIP graph capture on gfx1101 under WSL has only
  the Inkling2 precedent.
- **Conversion memory.** Expert layers are 1.6 GB BF16 each. Inkling2 (which
  is a 128-expert MoE) converted on this machine, but the all-expert
  calibration time for 256 experts is unknown.
- **Engram file layout.** The 192-byte header layout must be confirmed by
  parsing, not assumed.
- **MTP details.** The MTP position ids and the single 8192-wide hidden norm
  come only from llama.cpp (qwengine agrees on the norm).
- **Branch state.** `dev-latest` has uncommitted work. Start the port on its
  own branch once that work is committed.
