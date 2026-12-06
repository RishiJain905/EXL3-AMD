# Inkling-2-Mini EXL3 Runtime Guide (RX 7800 XT / `gfx1101`)

Practical runtime selection and `run.py serve` flag reference for **Thinking Machines Lab's Inkling 2 Mini** (`Inkling2LoopForConditionalGeneration`) on an AMD Radeon RX 7800 XT (`15.80 GiB` VRAM, ROCm 7.2.4, WSL2 `EXL3-Runtime`) using the promoted `inkling2-opt-v3` native extension (`SHA-256: e9f60fbfbd1b3e12c398b7447c872b78e09622b2360aee948d65d90ab61bc849`).

For full quantization methodology, per-profile recipes, and `v1`/`v2`/`v3` progression tables, see [INKLING2-QUANTIZATION-STUDY.md](../../docs/INKLING2-QUANTIZATION-STUDY.md).

---

## Profile A vs Profile B: Which to Use on 16 GiB VRAM (`inkling2-opt-v3`)

| Metric | Profile A (`Balanced`, 3.94 bpw, 12.94 GiB) | Profile B (`Speed256K`, 3.70 bpw, 12.23 GiB) | Best Choice |
| --- | ---: | ---: | --- |
| **Overall KLD / Top-1** vs BF16 (662 toks) | `0.04074` / `95.77%` | **`0.02359`** / **`96.07%`** | **Profile B** |
| Coding / Math / Systems Top-1 | **`97.83%`** / `93.18%` / `93.44%` | `97.39%` / **`96.21%`** / **`96.72%`** | Profile B (math/sys) |
| JSON Tool-Call Top-1 / KLD | **`96.63%`** / `0.05722` | `93.82%` / **`0.03595`** | Split (A top-1 / B KLD) |
| **8K Pure GPU** (`M=1` target-only) | **`66.81 tok/s`** (`12.79 GiB`) | **`66.88 tok/s`** (`12.10 GiB`) | Tie (+24% vs v2!) |
| **8K Pure GPU** (DSpark `n=3` / `n=5`) | **`89.14`** / **`79.31 tok/s`** (`math 104.3`, `12.84 GiB`) | `88.03` / `77.29 tok/s` (`n=7: 83.17`, `capital 100.3`, `12.14 GiB`) | Tie (A slight edge) |
| **120K (`turbo4`, DSpark `n=5`)** | `55.31` dec / **`1,737.5`** pref (**pure GPU**, `14.09 GiB`) | **`58.89`** dec / **`1,742.6`** pref (`-b 2048`, **pure GPU**, **`13.58 GiB`**) | **Profile B (more headroom)** |
| **256K (`turbo4` / `q4`, DSpark `n=5`)** | `26.06` dec / `1,188.8` pref (`turbo4 -ncmoe 2`, `14.34 GiB`) | **`35.65` (`turbo4`) / `41.78` (`q4`)** dec (**pure GPU**, `14.72 GiB`) | **Profile B (100% pure GPU!)** |
| Long-context needle retrieval | **PASS** (120K & 256K) | **PASS** (120K & 256K) | Tie |

### Recommendation

- **120K & 256K (Recommended): Profile B (`Inkling-2-Mini-EXL3-B-Speed256K`).**
  - Fits **120K `turbo4` 100% on GPU** comfortably under the default `0.90` VRAM cap (`1,675.7 tok/s` @ `-b 1024` / **`1,742.6 tok/s` @ `-b 2048`**, `58.9 tok/s` decode, `13.38–13.58 GiB` peak).
  - Fits **256K `turbo4` or `q4` 100% on GPU (`-ncmoe 0`)** (`14.72 GiB` peak — zero CPU offload; `q4` reaches `41.78 tok/s` decode, `turbo4` delivers higher KV quality at identical 4.5 bpe).
  - Delivers lower measured mean KLD (`0.02359` vs `0.04074`) and higher Top-1 (`96.07%` vs `95.77%`) on the 662-token BF16 probe.
- **Short context (≤ 32K) or Profile A preference: Profile A (`Inkling-2-Mini-EXL3-A-Balanced`).**
  - Hits **`89.14 tok/s`** at 8K pure GPU (`n=3`) and **`104.3 tok/s`** on math quality prompts.
  - With `turbo4`, **120K pure GPU (`14.09 GiB` peak, `1,737.5 tok/s` prefill)** now fits under the default `0.90` VRAM cap; **256K `turbo4`** runs with `-ncmoe 2` (`14.34 GiB` peak).

---

## Launch Commands (`python run.py serve`)

Run from the repository root in PowerShell. Replace model directories if stored elsewhere.

> **VRAM allocator cap (`--gpu-memory-fraction`):** `scripts/launch_runtime.py` automatically defaults `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (unless overridden), cutting ROCm allocator fragmentation to ~30–40 MiB. `run.py serve` defaults to `--gpu-memory-fraction 0.90` (~14.22 GiB reserved cap on a 15.80 GiB RX 7800 XT). Both Profile B 120K `turbo4` (`13.62 GiB` reserved) and Profile A 120K `turbo4` (`14.09 GiB` peak) fit under the default `0.90` cap; Profile B 256K pure GPU (`14.77 GiB` reserved) and Profile A 256K `-ncmoe 2` (`14.38 GiB` reserved) use `--gpu-memory-fraction 0.95 --max-gpu-memory-fraction 0.97` when the GPU is free (or add `+1` to `-ncmoe` to stay under `0.90`).

### 1. Best 120K Setup — Profile B, 100% Pure GPU (`turbo4` KV, Fits Default `0.90` Cap)

Measured: **`1,742.6 tok/s` prefill** (`68.9 s` for 120K tokens at `-b 2048`), **`58.8 tok/s` decode**, `13.58 GiB` peak (`13.62 GiB` reserved). Use `--cache-type turbo4_qjl` if you want maximum 120K KV attention fidelity (`13.54 GiB` peak, beats `aster5` on attention L1).

```powershell
python run.py serve `
  -m "D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Speed256K" `
  -c 122880 -b 2048 `
  --cache-type turbo4 `
  --spec-type draft-dspark --mtp 5 `
  --decode-fusions off `
  --alias inkling2-120k --port 8000
```

### 2. Best 256K Setup — Profile B, 100% Pure GPU (`turbo4` or `q4` KV)

Measured: **`35.65 tok/s` (`turbo4`) / `41.78 tok/s` (`q4`) decode**, `1,155.5–1,253.0 tok/s` prefill, `14.72 GiB` peak (`14.77 GiB` reserved).

```powershell
python run.py serve `
  -m "D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-B-Speed256K" `
  -c 262144 -b 1024 `
  --cache-type turbo4 `
  --spec-type draft-dspark --mtp 5 `
  --decode-fusions off `
  --gpu-memory-fraction 0.95 --max-gpu-memory-fraction 0.97 `
  --alias inkling2-256k --port 8000
```

*Multitasking / default `0.90` cap variant:* omit `--gpu-memory-fraction` / `--max-gpu-memory-fraction` and add `-ncmoe 1` (offloads single-visit `L23`, freeing ~0.6 GiB).

### 3. Profile A Long-Context Setups

**Profile A @ 120K Pure GPU (`turbo4`, Fits Default `0.90` Cap)** (`1,737.5 tok/s` prefill, `55.31 tok/s` decode, `14.09 GiB` peak):

```powershell
python run.py serve `
  -m "D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-A-Balanced" `
  -c 122880 -b 1024 `
  --cache-type turbo4 `
  --spec-type draft-dspark --mtp 5 `
  --decode-fusions off `
  --alias inkling2-a-120k --port 8000
```

**Profile A @ 256K (`turbo4`, `-ncmoe 2`)** (`1,188.8 tok/s` prefill, `26.06 tok/s` decode, `14.34 GiB` peak / `14.38 GiB` reserved):

```powershell
python run.py serve `
  -m "D:\LOCAL-MODELS\Inkling-2-Mini-EXL3-A-Balanced" `
  -c 262144 -b 1024 `
  --cache-type turbo4 `
  --spec-type draft-dspark --mtp 5 `
  -ncmoe 2 `
  --decode-fusions off `
  --gpu-memory-fraction 0.95 --max-gpu-memory-fraction 0.97 `
  --alias inkling2-a-256k --port 8000
```

---

## Flag Reference & Automatic Runtime Behavior

- **Prefer `-ncmoe N` over `--moe-cpu-split K`:** Inkling-2-Mini loops layers `L6–17` 3× per token while `L20–23` run 1× and are 5 bpw (~530–636 MiB each). `-ncmoe` automatically ranks layers by `(visit_count ASC, -expert_bytes ASC, -layer_idx ASC)` so single-visit tail layers (`L23, L22, L21, ...`) offload first — **2.2×–2.5× faster** than `--moe-cpu-split` at comparable VRAM.
- **KV cache (`--cache-type`):**
  - `turbo4` (recommended default, 4.5 bpe): beats `q4` on every metric at identical VRAM (`1.28 GiB` @ 120K, `2.73 GiB` @ 256K global KV + `0.34 GiB` SWA rings).
  - `turbo4_qjl` (5.25 bpe): beats `aster5` on attention L1 at lower VRAM (`1.50 GiB` @ 120K global KV).
  - `q4` / `q8` / `aster5` remain supported (`q4` gives highest 256K decode tok/s at `41.78 tok/s`).
- **Multi-turn serving prefix cache:** Inkling-2-Mini automatically checkpoints paged global KV + SWA/sconv/DSpark recurrent state across multi-turn serving requests on matching prompt prefixes (zero-copy stash/restore with desync guard).
- **DSpark drafting (`--spec-type draft-dspark --mtp N`):**
  - `--mtp 3` is fastest on short prompts (`88.0–89.1 tok/s`).
  - `--mtp 5` is the validated long-context setting (`55.3–58.9 tok/s` @ 120K, `35.7–41.8 tok/s` @ 256K).
- **Prefill chunk (`-b 1024` or `-b 2048`):** `-b 1024` is the default; `-b 2048` is ring-safe in `v3` and adds `+4.0%` 120K `turbo4` prefill speed (`1,742.6 tok/s`, `+0.20 GiB` scratch).
- **Sampling:** Commands above default to greedy (`--temperature 0`). Add `--temperature`, `--top-p`, etc. for sampled serving (`--spec-sampling on` stays active automatically).
- **Automatic optimizations (no env vars required) & diagnostic kill-switches:**
  - **C++ 48-Visit Decode Runner + Static HIP Graph:** active by default on `inkling2-opt-v3` (`EXL3_INKLING2_DECODE_RUNNER=0` / `EXL3_INKLING2_DECODE_GRAPH=0` to disable)
  - **MoE Prefill v3 & Zero-Alloc Routed Decode v4:** (`EXL3_ROCM_GROUPED_MOE_PREFILL_V3=0`, `EXL3_MOE_DECODE_V4=0`, `EXL3_MOE_GROUPED_PREFILL=0`, `EXL3_MOE_GROUPED_DECODE=0` to disable)
  - **Turbo4 / Turbo4-QJL HIP KV kernels:** (`EXL3_TURBO4_HIP=0` to force Triton fallback)
  - **Inkling-2 Fused QKV/WO-UD v3 & Macro-Fusions:** (`EXL3_INKLING2_FUSED_QKV=0`, `EXL3_INKLING2_FUSED_OPS=0`, `EXL3_INKLING2_MSG_GATE_FAST=0`, `EXL3_INKLING2_MACRO_FUSIONS=0` to disable)
  - **DSpark v3 Fused Ops & Q4A/INT8 Compaction:** (`EXL3_DSPARK_V3_OPS=0`, `EXL3_DSPARK_COMPACT=0` to disable; `EXL3_DSPARK_Q4_GROUP=32|64`)
  - **Opt-in experimental flags (OFF by default):** `EXL3_DSPARK_TREE=1` (`EXL3_DSPARK_TREE_NODES=8|10|12`, native single-forward draft tree), `EXL3_DSPARK_ADAPTIVE_DEPTH=1`, `EXL3_INKLING2_SPARSE_PREFILL=1`, `EXL3_INKLING2_HIP_ATTN=1`, `EXL3_HEAD_TILED=1`.
  - **ROCm expandable-segments allocator:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` default in `scripts/launch_runtime.py` (caller-overridable).
  - **Other automatic runtime paths:** Triton SWA split-KV + staged quantized prefill (`EXL3_INKLING2_ATTN_OPT=0`, `EXL3_QC_STAGING=0`), K=8 packed projections (`native_smallm_k8`), host-driven overlapped CPU-MoE handoff (`EXL3_MOE_HOST_HANDOFF=0`, `--moe-cpu-threads`), sharded multi-token `mgemv` (`EXL3_ROCM_SHARDED_MGEMV=0`), visit-prioritized whole-layer offload (`EXL3_MOE_CPU_OFFLOAD_ORDER=sequential`).

---

## Validation Scope

- Hardware-validated on AMD Radeon RX 7800 XT (`gfx1101`, ROCm 7.2.4, WSL2 `EXL3-Runtime`) with Inkling-2-Mini Profiles A and B on promoted `inkling2-opt-v3`.
- `check_exl3_kernels.py` (default PASS), MoE prefill v3 (132/132) & decode v4 (56/56 + 5/5 HIP Graph bit-exact), Turbo4/QJL parity, Decode Runner synthetic (6/6) & real-model HIP Graph (10/10 bit-exact), DSpark v3 kernels (18/18) & native tree A/B, Profile A & B KLD, 6/6 quality checks, long-context 120K & 256K needle tests (`turbo4`, `turbo4_qjl`, `q4`), host unit suite, and WSL unit tests (`37/37 OK`) all pass.
- Broader GPU architectures and Profile C have not yet been hardware-validated.
