#!/usr/bin/env bash
# Run a Qwen4 EXL3-engine script in the EXL3-Runtime distro with the registered native
# extension and the vendored exllamav3 source (no transformers side folder: engine code
# must not depend on it).
#   wsl -d EXL3-Runtime -- bash scripts/run_qwen4_exl3.sh <script.py> [args...]
set -euo pipefail
EXL3_REPO=/mnt/f/Personal/QuantResearch/EXL3-AMD
RT=/home/ytrjx/.local/share/quantlab/runtimes/EXP-006-20260906T210743Z-agent-runtime-a11a0d8a
# Qwen4 default: opt-v3 plus the shared-gate fix, sigmoid gated norm, fused HC and softmax routed MoE (docs/VALIDATION.md,
# qwen4-ops-v2); .runtime/installation.toml (other models) still names opt-v3.
# EXL3_EXT_DIR selects another build.
EXT_DIR="${EXL3_EXT_DIR:-$EXL3_REPO/.runtime/gpu-tuning/qwen4-ops-v2/lib}"
EXT_SO=("$EXT_DIR"/exllamav3_ext*.so)
export EXL3_EXT_SO="${EXT_SO[0]}"  # scripts/qwen4_engine.py loads and probes this file

export LD_PRELOAD=/opt/rocm/lib/libhsa-runtime64.so.1
export LD_LIBRARY_PATH="$RT/venv/lib/python3.12/site-packages/torch/lib:$RT/sdk/lib"
export PYTHONPATH="$EXT_DIR:$EXL3_REPO/vendor/rocm-exl3:$EXL3_REPO/scripts:$EXL3_REPO/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1

script="$1"; shift
cd "$EXL3_REPO"
exec "$RT/venv/bin/python" "scripts/$script" "$@"
