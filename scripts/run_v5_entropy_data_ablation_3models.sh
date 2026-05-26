#!/usr/bin/env bash
# Montezuma entropy-data ablation: exp-only + patch, bootstrap v5 baseline.
# For each synthesizer: entropy-selected vs first-N consecutive (N=266).
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] export DEEPINFRA_API_KEY first" >&2
  exit 1
fi

RUN_TS="$(date '+%Y%m%d_%H%M%S')"
LOG="planning_exec_logs/v5_entropy_data_ablation_3models_${RUN_TS}.log"
mkdir -p planning_exec_logs

run_one() {
  local model="$1"
  local mode="$2"
  local version="$3"
  local tag="$4"
  echo "" | tee -a "$LOG"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG"
  echo "[$(date '+%H:%M:%S')] ${tag}  model=${model}  mode=${mode}  version=${version}" | tee -a "$LOG"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG"
  PLANNER_MODEL="$model" SELECTION_MODE="$mode" VERSION_SUFFIX="$version" LLM_TIMEOUT="${LLM_TIMEOUT:-900}" \
    python3 -W ignore scripts/run_v5_first_n_montezuma_minimal.py 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [[ $rc -ne 0 ]]; then
    echo "[WARN] exit_code=$rc for ${tag}" | tee -a "$LOG"
  fi
  return 0
}

echo "[$(date '+%H:%M:%S')] v5 entropy-data ablation (3 models × 2 modes)" | tee "$LOG"

# Qwen Max
run_one "Qwen/Qwen3-Max-Thinking" "entropy" "v5qm_es" "Qwen-Max entropy"
run_one "Qwen/Qwen3-Max-Thinking" "first_n" "v5qm_fn" "Qwen-Max first-N"

# DeepSeek V4-Pro
run_one "deepseek-ai/DeepSeek-V4-Pro" "entropy" "v5ds_es" "DeepSeek-V4 entropy"
run_one "deepseek-ai/DeepSeek-V4-Pro" "first_n" "v5ds_fn" "DeepSeek-V4 first-N"

# Llama 4 Scout 17B
run_one "meta-llama/Llama-4-Scout-17B-16E-Instruct" "entropy" "v5ll_es" "Llama-Scout entropy"
run_one "meta-llama/Llama-4-Scout-17B-16E-Instruct" "first_n" "v5ll_fn" "Llama-Scout first-N"

echo "" | tee -a "$LOG"
echo "[$(date '+%H:%M:%S')] all done — log: $LOG" | tee -a "$LOG"
echo "$LOG" > planning_exec_logs/v5_entropy_data_ablation_3models_latest.logpath
