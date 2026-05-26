#!/usr/bin/env bash
# v5 ablation: two-step (synth → patch) vs direct-patch synthesis on same v5 data.
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] export DEEPINFRA_API_KEY first" >&2
  exit 1
fi

MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
TIMEOUT="${LLM_TIMEOUT:-900}"
GAMES="${GAMES:-skiing assault alien montezumarevenge}"
RUN_TS="$(date '+%Y%m%d_%H%M%S')"
REPORT="planning_exec_logs/v5_ablation_direct_patch_${RUN_TS}.md"
LOG="planning_exec_logs/v5_ablation_direct_patch_${RUN_TS}.log"

mkdir -p planning_exec_logs logs
echo "[$(date '+%H:%M:%S')] direct-patch ablation games=${GAMES} model=${MODEL}" | tee "$LOG"

python3 -W ignore scripts/run_v5_direct_patch_ablation.py \
  --games ${GAMES} \
  --llm-model "$MODEL" \
  --llm-timeout "$TIMEOUT" \
  --report "$REPORT" \
  2>&1 | tee -a "$LOG"

echo "[$(date '+%H:%M:%S')] report: $REPORT" | tee -a "$LOG"
