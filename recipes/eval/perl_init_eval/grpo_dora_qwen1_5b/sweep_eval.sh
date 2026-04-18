#!/usr/bin/env bash
# Sweep evaluation for grpo_dora_qwen1_5b across all merged checkpoints.
#
# Prerequisites:
#   1. Run merge_adapters.sh first to merge LoRA adapters
#   2. Ensure Ray cluster is running
#
# Usage:
#   bash recipes/eval/runs/grpo_dora_qwen1_5b/sweep_eval.sh
set -euo pipefail
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export FLASHINFER_DISABLE_VERSION_CHECK=1

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"

# Load env (wandb credentials, etc.) — unset proxy for internal network
set -a; source "${REPO_ROOT}/.env"; set +a
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
TIMESTAMP=$(date +%Y%m%d%H%M%S)

MERGED_CKPT_DIR="/mnt/llm-train-5p/shenzhennan/PeRL/outputs/grpo_dora_qwen1_5b_8gpu_20260417_093730_merged"
WORKDIR="${REPO_ROOT}/outputs/grpo_dora_qwen1_5b_sweep_${TIMESTAMP}"
mkdir -p "${WORKDIR}"

python "${REPO_ROOT}/recipes/eval/run_sweep.py" \
  --ckpt-dir "${MERGED_CKPT_DIR}" \
  --ckpt-pattern "checkpoint-*" \
  --wandb-project "Perl_Init_Eval" \
  --wandb-run-name "grpo_dora_qwen1_5b_sweep" \
  --tasks "gpqa_diamond@4,hmmt2025@4,aime2024@32,aime2025@32,math500@4,minerva@4,amc23@32" \
  --task-dir "${NANOEVAL_TASK_DIR}" \
  --output-dir "${WORKDIR}" \
  --backend offline \
  --tp-size "${TP_SIZE:-1}" \
  --dp-size "${DP_SIZE:-8}" \
  --temperature 1.0 \
  --top-p 0.95 \
  --enable-thinking true \
  --max-tokens 30000 \
  --n-proc 32 \
  --num-actors "${NUM_ACTORS:-1}" \
  --ray-address "${RAY_ADDRESS:-auto}" 2>&1 | tee "${WORKDIR}/sweep.log"
