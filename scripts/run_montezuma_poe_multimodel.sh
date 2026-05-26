#!/usr/bin/env bash
# Montezuma poe_wm only — player+skull PoE checkpoint, all planner LLMs.
#
# Usage:
#   cd /data/ydongbl/mind-studio/mindstudio
#   export DEEPINFRA_API_KEY=<key>
#   bash scripts/run_montezuma_poe_multimodel.sh
#
# Optional:
#   MODELS_CSV   comma-separated DeepInfra model ids (default: 4 non-Qwen models)
#   PARALLEL_MODELS=1  run models concurrently (default 1)
#
# Output: planning_exec_logs/<ModelBasename>/montezumarevenge/mode_4_poe_wm/
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY not set" >&2
  exit 1
fi

POE_CK_DIR="${POE_CK_DIR:-/data/ydongbl/poe-world/saved_checkpoints_MontezumaRevenge_basic17_player_skull}"
POE_OBJ_TYPE="${POE_OBJ_TYPE:-player,skull}"
MAX_STEPS="${MAX_STEPS:-300}"
SEED="${SEED:-0}"

DEFAULT_MODELS=(
  "deepseek-ai/DeepSeek-V4-Flash"
  "meta-llama/Llama-4-Scout-17B-16E-Instruct"
  "google/gemini-2.5-flash"
  "anthropic/claude-4-sonnet"
)

if [[ -n "${MODELS_CSV:-}" ]]; then
  IFS=',' read -ra MODELS <<< "$MODELS_CSV"
else
  MODELS=("${DEFAULT_MODELS[@]}")
fi
PARALLEL_MODELS="${PARALLEL_MODELS:-1}"

RUN_TS="$(date '+%Y%m%d_%H%M%S')"
ROOT_LOG="planning_exec_logs/montezuma_poe_multimodel_${RUN_TS}"
mkdir -p "$ROOT_LOG"
PIPELINE_LOG="$ROOT_LOG/pipeline.log"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$PIPELINE_LOG"; }

model_basename() { echo "${1##*/}"; }

run_one() {
  local model="$1"
  local mb; mb="$(model_basename "$model")"
  local out_dir="planning_exec_logs/${mb}/montezumarevenge"
  mkdir -p "$out_dir"

  log "[${mb}] start poe_wm → $out_dir"
  env LOG_BASE="$out_dir" \
    PLANNER_MODEL="$model" \
    WM_MODEL="$model" \
    POE_CK_DIR="$POE_CK_DIR" \
    POE_OBJ_TYPE="$POE_OBJ_TYPE" \
    MODES="poe_wm" \
    MAX_STEPS="$MAX_STEPS" \
    SEED="$SEED" \
    bash scripts/run_montezuma_wm_comparison.sh >> "$out_dir/_poe_wm_rerun.log" 2>&1
  local ec=$?
  echo "$ec" > "$out_dir/_poe_wm_rerun.exit"
  log "[${mb}] done exit=$ec"
}

log "=== Montezuma PoE multi-model (player+skull) ==="
log "  POE_CK_DIR=$POE_CK_DIR"
log "  POE_OBJ_TYPE=$POE_OBJ_TYPE"
log "  Models: ${MODELS[*]}"
log "  PARALLEL_MODELS=$PARALLEL_MODELS"

if [[ "$PARALLEL_MODELS" == "1" && ${#MODELS[@]} -gt 1 ]]; then
  pids=()
  for m in "${MODELS[@]}"; do
    run_one "$m" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || true
  done
else
  for m in "${MODELS[@]}"; do
    run_one "$m"
  done
fi

log "=== ALL DONE ==="
