#!/usr/bin/env bash
set -euo pipefail

EXL3_REPO=/mnt/f/Personal/QuantResearch/EXL3-AMD
EXL3_PYTHON=/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a/venv/bin/python
EXL3_SDK=/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a/sdk
EXL3_TORCH_LIB=/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a/venv/lib/python3.12/site-packages/torch/lib
EXT_SO="$EXL3_REPO/.runtime/gpu-tuning/inkling2-softcap-v1/lib/exllamav3_ext.cpython-312-x86_64-linux-gnu.so"
SRC_DIR="$EXL3_REPO/vendor/rocm-exl3"
BF16_DIR=/mnt/d/LOCAL-MODELS/Inkling-2-Mini-BF16
CAL_FILE=/mnt/d/LOCAL-MODELS/Inkling-2-Mini-cal-24x512.safetensors
KLD_REF="$EXL3_REPO/.runtime/inkling2_kld_ref.pt"
ART_DIR="$EXL3_REPO/artifacts/inkling2-study"

export LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1
export LD_LIBRARY_PATH="$EXL3_TORCH_LIB:$EXL3_SDK/lib"
export PYTHONPATH="$(dirname "$EXT_SO"):$SRC_DIR:$EXL3_REPO/scripts:$EXL3_REPO/src"

mkdir -p "$ART_DIR"

echo "=================================================================="
echo "STEP 0: Build BF16 KLD reference cache (multi-domain eval suite)"
echo "=================================================================="
"$EXL3_PYTHON" "$EXL3_REPO/scripts/measure_inkling2_kld.py" \
  --bf16-dir "$BF16_DIR" \
  --ref-cache "$KLD_REF" \
  --source-dir "$SRC_DIR" \
  --ext-so "$EXT_SO"

echo "=================================================================="
echo "STEP 1: Quantize Profile A (Balanced High-Fidelity Looped Core)"
echo "  Attn=8b, Head=8b, L0-5=3b, L6-17=4b, L18-19=3b, L20-23=5b"
echo "=================================================================="
if [ ! -f /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-A-Balanced/model.safetensors.index.json ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/convert_inkling2_exl3.py" \
    --in-dir "$BF16_DIR" \
    --work-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-work-A \
    --out-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-A-Balanced \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --layer-expert-bits "0-5:3,6-17:4,18-19:3,20-23:5" \
    --attn-bits 8 \
    --head-bits 8 \
    --codebook mul1 \
    --cal-rows 24 --cal-cols 512 \
    --cal-file "$CAL_FILE" \
    --resume
fi

echo "--- Measuring Profile A KLD vs BF16 ---"
if [ ! -f "$ART_DIR/kld_profile_A.json" ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/measure_inkling2_kld.py" \
    --bf16-dir "$BF16_DIR" \
    --ref-cache "$KLD_REF" \
    --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-A-Balanced \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --output-json "$ART_DIR/kld_profile_A.json"
fi

echo "--- Benchmarking Profile A (8K / Offload / 120K aster5 split=24 / 256K Q4 split=48) ---"
if [ ! -f "$ART_DIR/bench_profile_A.done" ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/benchmark_inkling2.py" \
    --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-A-Balanced \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --base-moe-split 0 \
    --ctx120k-moe-split 24 \
    --ctx256k-moe-split 48 \
    --output-json "$ART_DIR/bench_profile_A.json"
  touch "$ART_DIR/bench_profile_A.done"
fi

echo "=================================================================="
echo "STEP 2: Quantize Profile B (Pure-GPU 256K Speed-First)"
echo "  Attn=8b, Head=8b, L0-5=3b (reused from A), L6-11=3b, L12-17=4b, L18-19=3b, L20-23=5b"
echo "=================================================================="
if [ ! -f /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K/model.safetensors.index.json ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/convert_inkling2_exl3.py" \
    --in-dir "$BF16_DIR" \
    --work-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-work-B \
    --out-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --layer-expert-bits "0-5:3,6-11:3,12-17:4,18-19:3,20-23:5" \
    --attn-bits 8 \
    --head-bits 8 \
    --codebook mul1 \
    --cal-rows 24 --cal-cols 512 \
    --cal-file "$CAL_FILE" \
    --seed-work-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-work-A \
    --seed-up-to 8 \
    --resume
fi

echo "--- Measuring Profile B KLD vs BF16 ---"
if [ ! -f "$ART_DIR/kld_profile_B.json" ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/measure_inkling2_kld.py" \
    --bf16-dir "$BF16_DIR" \
    --ref-cache "$KLD_REF" \
    --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --output-json "$ART_DIR/kld_profile_B.json"
fi

echo "--- Benchmarking Profile B (100% Pure GPU 8K / Offload / 120K aster5 / 256K Q4) ---"
if [ ! -f "$ART_DIR/bench_profile_B.done" ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/benchmark_inkling2.py" \
    --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-B-Speed256K \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --base-moe-split 0 \
    --ctx120k-moe-split 0 \
    --ctx256k-moe-split 0 \
    --output-json "$ART_DIR/bench_profile_B.json"
  touch "$ART_DIR/bench_profile_B.done"
fi

echo "=================================================================="
echo "STEP 3: Quantize Profile C (Maximum Intelligence / Near-Lossless)"
echo "  Attn=FP16 (16b), Head=8b, L0-19=4b, L20-23=6b"
echo "=================================================================="
if [ ! -f /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-C-MaxQual/model.safetensors.index.json ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/convert_inkling2_exl3.py" \
    --in-dir "$BF16_DIR" \
    --work-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-work-C \
    --out-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-C-MaxQual \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --layer-expert-bits "0-19:4,20-23:6" \
    --attn-bits 16 \
    --head-bits 8 \
    --codebook mul1 \
    --cal-rows 24 --cal-cols 512 \
    --cal-file "$CAL_FILE" \
    --resume
fi

echo "--- Measuring Profile C KLD vs BF16 ---"
if [ ! -f "$ART_DIR/kld_profile_C.json" ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/measure_inkling2_kld.py" \
    --bf16-dir "$BF16_DIR" \
    --ref-cache "$KLD_REF" \
    --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-C-MaxQual \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --moe-cpu-split 24 \
    --output-json "$ART_DIR/kld_profile_C.json"
fi

echo "--- Benchmarking Profile C (Split-MoE 8K / Offload / 120K aster5 / 256K Q4) ---"
if [ ! -f "$ART_DIR/bench_profile_C.done" ]; then
  "$EXL3_PYTHON" "$EXL3_REPO/scripts/benchmark_inkling2.py" \
    --model-dir /mnt/d/LOCAL-MODELS/Inkling-2-Mini-EXL3-C-MaxQual \
    --source-dir "$SRC_DIR" \
    --ext-so "$EXT_SO" \
    --base-moe-split 16 \
    --ctx120k-moe-split 24 \
    --ctx256k-moe-split 32 \
    --output-json "$ART_DIR/bench_profile_C.json"
  touch "$ART_DIR/bench_profile_C.done"
fi

echo "=================================================================="
echo "ALL 3 PROFILES QUANTIZED, KLD-EVALUATED, AND BENCHMARKED!"
echo "=================================================================="
