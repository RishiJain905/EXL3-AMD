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
- transformers `models/qwen4_moe`: the executable reference (Phase 0).
- llama.cpp `src/models/qwen4exp.cpp`: source read for the spec only (MTP
  pairing, GGUF transforms); not built or run.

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
- **Disk space:** F: had 225 GiB free on 2026-12-05 after the user cleared
  space. It holds the 11.5 GB table (copied into the EXL3-Runtime disk after
  download) and the ~14 GB EXL3 output.

## Phases

Each phase ends with the stated exit check. Record dated results in
`VALIDATION.md`, as for the other models.

### Phase 0: BF16 reference

Decided 2026-12-05: no llama.cpp baseline or GGUF measurements; the work
targets EXL3-AMD only. The trusted reference is transformers' own Qwen4 code.

- **Environment.** transformers main (which has `qwen4_moe`; the runtime venv
  has 5.16.1, which does not) plus a newer `huggingface_hub` and `gguf` live
  in a side directory, `~/.local/share/quantlab/qwen4-tf-main` inside
  EXL3-Runtime. Only the reference scripts put it on `PYTHONPATH`; the
  runtime venv is unchanged.
- **`scripts/build_qwen4_reference.py`** streams transformers'
  `Qwen4MoeTextDecoderLayer` one layer at a time:
  - Build the config from `config.json`; reuse the model's own preamble
    (rotary, compression and recurrent masks, the 4-stream repeat).
  - Construct each layer on the meta device and load only that layer's
    tensors with `assign=True`. Missing or unexpected keys other than the
    n-gram table are an error.
  - Run every prompt through it, then free it.
  - Layer 1's 160M-row n-gram `nn.Embedding` is never allocated. A
    substitute gathers the rows from the BF16 shards on D: (sorted reads).
  - Compute in fp32 with BF16 weights. A full model in transformers does not
    fit: about 72 GB of core weights against the 24 GiB WSL limit.
- **Prompts.** Short multi-domain chat prompts, plus one of about 4K tokens
  so the sparse QSA path (past 2,051 tokens) is exercised.
- **Saved** (under `.runtime/qwen4-ref/`, not in git):
  - token ids, fp32 logits and n-gram row ids;
  - row ids for a synthetic sequence with an EOS mid-window;
  - fp32 hidden states after every layer for the short prompts, and a slice
    around the 2,052 boundary of the long one;
  - the final pre-mixer 8192-wide residual at every position, so MTP work
    never needs another pass over the checkpoint.
- **Checks that replace the llama.cpp cross-check:**
  - *Harness equivalence:* on a tiny random config, the streamed harness
    must match transformers' full `Qwen4MoeTextModel` exactly, including the
    n-gram substitute. This needs no weights.
  - *Real-weight sanity:* teacher-forced next-token accuracy and perplexity on
    the prompts must look like a working model.
- **Engram check:** parse the IQ4_NL engram GGUF with gguf-py (its reader and
  dequantizer, not a hand-typed codebook). Compare rows sampled uniformly
  over all 160M rows, plus shard boundaries, against the BF16 shards by
  per-row cosine, with a shuffled-row control.

Exit:
- harness equivalence passes on the tiny config;
- reference logits, row ids and hidden states saved; sanity numbers recorded;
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
- **Tiny checkpoint (exact, fast):** a random tiny `Qwen4MoeTextModel` saved
  in the real key layout (prefix, `lm_head`, split n-gram shards) loads
  through the EXL3 config, and every layer matches transformers' full model
  within the fp16-activation tolerance. The prompts cross the sparse
  boundary and include EOS resets. Negative controls (a silu gate, rolled
  n-gram rows) must fail.
- **Real weights, single-layer replay:** each layer fed the saved layer i−1
  residual matches the saved layer i residual. End-to-end residuals cannot
  be the criterion: two correct fp32 runs drift apart after layer ~10 from
  MoE routing near-ties (VALIDATION.md, Phase 0 device check). Past 2,051
  tokens this needs full-position residuals for `long_code`, which the
  Phase 0 cache does not keep; add them in a rebuild before claiming sparse
  per-layer parity.
- **Real weights, end-to-end:** KLD and same-top-1 of the final logits
  against the Phase 0 logits at every position.
- The n-gram row ids match the reference hash exactly, including EOS
  resets.
- Cached generation (one-shot, chunked and token-by-token prefill across a
  group-of-4 boundary, the 2,051 boundary and an EOS) matches the uncached
  forward.
- Shared-code changes are opt-in with the old default, and the existing
  unit suite plus Inkling2 parity still pass (user requirement 2026-12-06:
  nothing other models use may break).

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

Exit: a mean KLD and same-top-1 table vs BF16 on the Phase 0 set. With no
GGUF measured here, the only comparison is Unsloth's published numbers,
which use a different prompt set, so treat them as orientation, not a
like-for-like ranking: UD-IQ3_XXS 0.076 / 90.0%, UD-Q3_K_XL 0.057 / 91.4%,
UD-Q4_K_XL 0.0375 / 93.2%.

### Phase 3: native decode kernels (gfx1101)

**Status: done 2026-12-07** (docs/VALIDATION.md, Phase 3 steps 1-8 and exit). Decode 23-25 ->
~50 tok/s at 166 tokens, ~16.5 -> ~41 tok/s at 4k, KLD within the Phase 2 ranges. Left for
later: a native QSA sparse attention kernel and folding the HC inject into epilogues.

Each kernel follows the repo pattern: an ABI symbol, a capability probe with
fallback, a `--no-<feature>` override, and a `kernels/exl3/check_*.py`
validator against the CPU reference.

1. **QSA:**
   - a pooled-key update when a block completes;
   - a few-query indexer score kernel (4 heads × 128, ReLU sum);
   - top-512 selection via `ext.dsa_topk`;
   - a gathered-GQA sparse attention kernel (16Q/2KV × 256, up to 2051 keys, sigmoid output gate);
   - a page-major cache layer type with a `k_idx` plane.

   Status 2026-12-07: pooled-key plane in the cache, selection from it, gathered
   single-token decode past the budget, and the native paged kernels below the
   budget (PyTorch ops; no new attention kernel yet). long_code decode 36 -> 42 tok/s.
   At ≤ 2051 tokens the existing dense attention path is exact. KV starts at
   FP16; quantized KV on this layer type is later work.
2. **HC:**
   - fused per-stream norm + down + silu/4;
   - up + sigmoid + mean mix;
   - inject.

   Done 2026-12-07 as four kernels in `rocm/qwen4_ops.hip` (norm, silu, mix,
   inject + residual write) around the three projections; the inject uses
   the narrow dense GEMM at decode. Later, fold the inject-scaled residual
   write into the out_proj / MoE combine epilogues.
3. **GDN:** a sigmoid output-gate variant of the gated-norm kernel. Done 2026-12-07 (`gate_act`, build `qwen4-ops-v1`).
4. **MoE:** add softmax-renormalised routing to the fused routed decode,
   which accepts only `dots` and `sqrtsp` today. Optional; the grouped path
   already works.
   Done 2026-12-07 (`EXL3_MOE_ROUTING_ACT_SOFTMAX`, build `qwen4-ops-v2`; +1% decode).
5. **Shared-expert gate fix (found 2026-12-06):** `add_sigmoid_proj_kernel_f`
   (`exllamav3_ext/activation_kernels.cuh`) is wrong on gfx1101: 2% relative
   error at width 128 and 40–60% at width 1024 and above (`scripts/check_sigmoid_gate_proj.py`).
   The cause is `block_reduce_sum_broadcast_f` (`reduction.cuh`): `warp_reduce_sum_f`
   leaves the total only in lane 0, but every lane of warp 0 writes its own
   partial value to `shared[0]`, and which write wins is undefined. Only that kernel
   uses the function; only MoE blocks with a sigmoid shared-expert gate call
   the kernel (Qwen3.5-MoE, Qwen3-Next, Qwen4), in the BC graphs and in the
   non-BC path at 32 tokens or fewer. Inkling2, Qwenseek 27B and MiMo do not
   reach it. Fix: write `shared[0]` from lane 0 only, add a
   `kernels/exl3/check_*` validator, rebuild and register the extension.
   Status: the source fix is in `reduction.cuh`, builds with it export
   `quantlab_exl3_sigmoid_proj_reduce_abi`, and `kernels/exl3/check_sigmoid_gate_proj.py`
   (`scripts/check_exl3_kernels.py --checks sigmoid-gate`) checks it against a float64
   reference. Built as `qwen4-sgfix-v1` and validated on gfx1101 on 2026-12-06
   (docs/VALIDATION.md). `configure_native` probes the ABI and sets
   `EXL3_FUSED_SIGMOID_GATE`; Qwen4 fuses its shared gate only when it is 1. On older builds Qwen4 passes `fused_shared_gate = False` to `BlockSparseMLP`
   (opt-in; other models keep the fused path), which uses the separate gate
   projection and the exact `add_sigmoid_gate` kernel.
6. **PLE:** (2026-12-07: NumPy hash, pinned non-blocking upload and an engram
   page-cache prewarm took it from 4.3 to 0.9 ms per decode token; the remaining
   GPU ops are small)
   - hashing on the host;
   - row gather into pinned staging;
   - small GPU kernels for key/value/gate and the dilation-3 conv.

7. **Deterministic MoE accumulation (found 2026-12-06):** the routed-expert
   part of the MoE block is not deterministic (the grouped prefill kernel uses
   FP32 `atomicAdd`, and its fallback also varies), so two identical runs differ
   at about 1e-8 after layer 0; Qwen4's routing near-ties
   grow that to assistant KLD 0.015-0.019 between runs (docs/VALIDATION.md,
   Phase 2). An opt-in ordered accumulation (Qwen4 only; Inkling2 keeps its path)
   would make runs reproducible and the validation numbers sharper.
   Done 2026-12-07 as `EXL3_QWEN4_DETERMINISTIC=1`: multi-row MoE forwards run row by row
   through the single-row path, which is bitwise reproducible (prefill ~1.8x slower).
   Single-token decode is reproducible without it.

Exit: every new validator passes; greedy output is token-identical to the
Phase 1 torch path on the validation prompts. While MoE accumulation is
atomic (item 7), compare by layer replay and KLD floors instead of token
identity.

### Phase 4: decode step graph

**Status: closed 2026-12-07** (docs/VALIDATION.md, Phase 4 steps 1-2 and exit). Decode
49.7 -> ~57 tok/s at 166 tokens (fused QSA norm + RoPE); whole-step capture deferred (~3%
measured); the one-row EXL3 linear fixed cost is the next lever.

**Measured 2026-12-07** (docs/VALIDATION.md, Phase 4 step 1): after Phase 3 the eager step
is no longer launch-bound. A captured step replays in 17.4 ms against 18.0 ms eager (~3%), and
a dispatch costs 2-3 us on the GPU. The work below is kept for later; Phase 4 targets GPU
time first (fused QSA norm + RoPE, narrow-shape EXL3 GEMVs for the HC projections).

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

**Status: done 2026-12-07** (docs/VALIDATION.md, Phase 5): MTP layer quantized (side model,
`p1-mtp-out`), `Qwen4MTPModel` in the engine, PLE rollback, standalone speculative loop.
Greedy 1.30-1.54x (K = 2 best, ~73-79 tok/s at short context), sampling 1.22-1.54x. Generator
integration is part of Phase 6.

- **MTP only** (decided 2026-12-05; no external drafter is downloaded).
  Verification at T ≤ 8 needs rollback of the indexer pooled keys and raw-key
  ring, the PLE token history and conv state, and the GDN state (which
  already exists).
- MTP now has an executable oracle (checked 2026-12-06): transformers main
  (`fbdb715c41`, "Add mtp" #51701) has `MtpModel` / `MtpLayerHC` in
  `modeling_layers.py`, and `conversion_mapping.py` maps the checkpoint's
  `mtp.fc_embedding` / `fc_hidden` / `pre_fc_norm_*` /
  `hyper_connection_mixer` to `e_proj` / `h_proj` / `enorm` / `hnorm` /
  the mixer. The form is
  `e = e_proj(enorm(embed(tok)))`; `h = h_proj(hnorm(R))` per 2048 stream,
  where `R` is the 8192-wide pre-mixer residual and `hnorm` is the grouped
  (per-stream) `(1 + w)` RMSNorm; `h + e` broadcast over the streams feeds
  one decoder layer and then the MTP mixer. Confirm position ids and which
  `R` (position t) pairs with which token against `MtpModel`'s forward and
  its generation path, and check the draft top-1 on the saved pre-mixer
  residuals. An open upstream PR (#51733) skips the Qwen4-MoE MTP generate
  test, so treat its generation glue with care.
- No DSpark drafter exists for Qwen4. The RadixArk DFlash2 drafter is out of
  scope.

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

**Status: done 2026-12-07** (docs/VALIDATION.md, Phase 6).
- Qwen4 picks its own build per architecture.
- MTP runs in the generator and server: `--mtp 2` is about 75 tok/s.
- `reasoning_effort` is supported.
- The prefix cache covers PLE/GDN state.
- Per-expert CPU offload with dynamic hot/cold placement works for Qwen4 (after a worker import fix), but costs 45-55% decode speed.
- Usable context at the default memory fractions is under 16k tokens with MTP and under 37k without; prefill working memory, not the cache, is the limit at those sizes.

Open: quantized or narrower QSA cache planes for long context, and the per-layer overhead of the CPU split.

- Per-expert hot-set placement for CPU offload, extending the current
  per-layer visit ordering. Routing over 256 experts is skewed, so a VRAM
  hot set should recover most of the offload cost; Unsloth reports 70 → 127
  tok/s on a 16 GB card with an expert cache.
- Prefix cache support for the new state types.
- Chat template support, including `reasoning_effort` (xhigh/high/low/off).

## Open risks

- **Quality.** Measured 2026-12-07 (docs/VALIDATION.md, EXL3 vs Unsloth GGUF): at
  matched size, EXL3 at 2.79 and 3.11 bpw has lower KLD than UD-IQ2_XS and UD-IQ2_M.
  Bit allocation (down_proj above gate/up) is the open lever.
- **Graph capture.** Full-step HIP graph capture on gfx1101 under WSL has only
  the Inkling2 precedent.
- **Conversion memory.** Expert layers are 1.6 GB BF16 each. Inkling2 (which
  is a 128-expert MoE) converted on this machine, but the all-expert
  calibration time for 256 experts is unknown.
- **Engram file layout.** The 192-byte header layout must be confirmed by
  parsing, not assumed.
- **MTP details.** transformers main now implements the Qwen4 MTP layer
  (Phase 5); position ids and the generation pairing still need checking.
- **No external cross-check.** With llama.cpp dropped, the reference rests
  on transformers' code plus the harness equivalence test. A bug in
  transformers' Qwen4 port itself would go undetected.
- **Branch.** The port lives on `qwen4-port`, branched from `dev-latest` at
  fe2e29f.
