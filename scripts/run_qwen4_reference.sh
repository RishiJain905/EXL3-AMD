#!/usr/bin/env bash
# Run a Qwen4 reference script inside EXL3-Runtime with transformers main.
#   wsl -d EXL3-Runtime -- bash scripts/run_qwen4_reference.sh build_qwen4_reference.py [args]
#   wsl -d EXL3-Runtime -- bash scripts/run_qwen4_reference.sh check_qwen4_ref_harness.py
# transformers main (with models/qwen4_moe), tiktoken and gguf live in a side
# directory so the runtime venv keeps its own transformers; see
# docs/QWEN4-PORT-SCOPE.md, Phase 0.
set -euo pipefail
EXL3_REPO=/mnt/f/Personal/QuantResearch/EXL3-AMD
EXL3_PYTHON=/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a/venv/bin/python
QWEN4_TF=${QWEN4_TF:-/home/ytrjx/.local/share/quantlab/qwen4-tf-main}
script=$1; shift
export LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1
export PYTHONPATH="$QWEN4_TF:$EXL3_REPO/scripts"
cd "$EXL3_REPO"
exec "$EXL3_PYTHON" "scripts/$script" "$@"
