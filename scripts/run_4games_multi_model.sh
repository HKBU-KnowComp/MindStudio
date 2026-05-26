#!/usr/bin/env bash
# =============================================================================
# Multi-model 4-game 5-mode benchmark.
#
# Re-runs the same 5-mode lookahead comparison (none / real / mindstudio_wm /
# poe_wm / llm_wm) used for Qwen, swapping in additional planner LLMs.
#
# WM .py files are reused from the previous Qwen v5 runs (see paths below);
# only the planner / LLM-as-WM model changes per outer iteration.
#
# Output layout (per user request):
#   planning_exec_logs/<model_basename>/<game>/mode_<N>_<name>/
#
# Usage:
#   cd /data/ydongbl/mind-studio/mindstudio
#   export DEEPINFRA_API_KEY=<key>
#   bash scripts/run_4games_multi_model.sh
#
# Optional env overrides:
#   MODELS_CSV   comma-separated list of DeepInfra model ids (default: 4 below)
#   GAMES_CSV    comma-separated game list (default: skiing,assault,alien,montezumarevenge)
#   PARALLEL_GAMES  if 1, run all 4 games of a model concurrently (default 1)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY not set" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
DEFAULT_MODELS=(
  "deepseek-ai/DeepSeek-V4-Flash"
  "meta-llama/Llama-4-Scout-17B-16E-Instruct"
  "google/gemini-2.5-flash"
  "anthropic/claude-4-sonnet"
)
DEFAULT_GAMES=(skiing assault alien montezumarevenge)

# Reuse Qwen-synthesized WMs (do NOT re-synthesize per model)
declare -A WM_PY_PATH=(
  [skiing]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/skiing_v5_predefined/runs/20260523_122358_3a107c6a/artifacts/wm/selected.py"
  [assault]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/assault_v5_predefined/runs/20260523_160504_bf7798b9/artifacts/wm/selected.py"
  [alien]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/alien_v5_predefined/runs/20260523_161552_5d80c8a3/artifacts/wm/selected.py"
  [montezumarevenge]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/montezumarevenge_v5_predefined/runs/20260523_162556_c70306c3/artifacts/wm/selected.py"
)
declare -A POE_CK=(
  [alien]="/data/ydongbl/poe-world/saved_checkpoints_Alien_basic2"
  [assault]="/data/ydongbl/poe-world/saved_checkpoints_Assault_basic2"
  [skiing]="/data/ydongbl/poe-world/saved_checkpoints_Skiing_basic2"
  [montezumarevenge]="/data/ydongbl/poe-world/saved_checkpoints_MontezumaRevenge_basic17_player_skull"
)
declare -A POE_OBJ_TYPE=(
  [montezumarevenge]="player,skull"
)
declare -A MAX_STEPS_PER_GAME=(
  [alien]=300
  [assault]=300
  [skiing]=200
  [montezumarevenge]=300
)
declare -A FIRE_K=(
  [alien]=8
  [assault]=8
  [skiing]=16
  [montezumarevenge]=8
)

if [[ -n "${MODELS_CSV:-}" ]]; then
  IFS=',' read -ra MODELS <<< "$MODELS_CSV"
else
  MODELS=("${DEFAULT_MODELS[@]}")
fi
if [[ -n "${GAMES_CSV:-}" ]]; then
  IFS=',' read -ra GAMES <<< "$GAMES_CSV"
else
  GAMES=("${DEFAULT_GAMES[@]}")
fi
PARALLEL_GAMES="${PARALLEL_GAMES:-1}"
PARALLEL_MODELS="${PARALLEL_MODELS:-0}"

RUN_TS="$(date '+%Y%m%d_%H%M%S')"
ROOT_LOG="planning_exec_logs/multi_model_${RUN_TS}"
mkdir -p "$ROOT_LOG"
PIPELINE_LOG="$ROOT_LOG/pipeline.log"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$PIPELINE_LOG"; }

model_basename() {
  # Take the substring after the last '/', so e.g.
  # "deepseek-ai/DeepSeek-V4-Flash" -> "DeepSeek-V4-Flash".
  echo "${1##*/}"
}

run_game_for_model() {
  local model="$1"; local game="$2"
  local mb; mb="$(model_basename "$model")"
  local out_dir="planning_exec_logs/${mb}/${game}"
  mkdir -p "$out_dir"

  local wm="${WM_PY_PATH[$game]:-}"
  if [[ -z "$wm" || ! -f "$wm" ]]; then
    log "  [${mb}/${game}] SKIP — no WM at $wm"
    echo "no_wm" > "$out_dir/_skip_reason.txt"
    return 0
  fi
  local ck="${POE_CK[$game]:-}"
  local modes
  if [[ "$game" == "montezumarevenge" ]]; then
    if [[ -n "${POE_CK[$game]:-}" && -d "${POE_CK[$game]}" ]]; then
      modes="none real mindstudio_wm poe_wm llm_wm"
    else
      modes="none real mindstudio_wm llm_wm"
    fi
  else
    modes="none real mindstudio_wm poe_wm llm_wm"
  fi

  local comp_script
  case "$game" in
    montezumarevenge) comp_script="scripts/run_montezuma_wm_comparison.sh" ;;
    *)                comp_script="scripts/run_${game}_wm_comparison.sh" ;;
  esac

  log "  [${mb}/${game}] start — modes='${modes}' steps=${MAX_STEPS_PER_GAME[$game]} K=${FIRE_K[$game]} → $out_dir"

  env LOG_BASE="$out_dir" \
      PLANNER_MODEL="$model" \
      WM_MODEL="$model" \
      WM_PY_PATH="$wm" \
      POE_CK_DIR="${ck:-}" \
      POE_OBJ_TYPE="${POE_OBJ_TYPE[$game]:-all}" \
      MODES="$modes" \
      MAX_STEPS="${MAX_STEPS_PER_GAME[$game]}" \
      SEED=0 \
      FIRE_COMMIT_CHAIN_LEN="${FIRE_K[$game]}" \
      bash "$comp_script" >> "$out_dir/_comparison.log" 2>&1
  local ec=$?
  echo "$ec" > "$out_dir/_comparison.exit"
  log "  [${mb}/${game}] done — exit=$ec"
}

run_model_all_games() {
  local model="$1"
  local mb; mb="$(model_basename "$model")"
  log "===== MODEL: $model (out: planning_exec_logs/${mb}/) ====="

  if [[ "$PARALLEL_GAMES" == "1" ]]; then
    local pids=()
    for g in "${GAMES[@]}"; do
      run_game_for_model "$model" "$g" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "$pid" || true
    done
  else
    for g in "${GAMES[@]}"; do
      run_game_for_model "$model" "$g"
    done
  fi
}

log "=== Multi-model benchmark start ==="
log "  Models : ${MODELS[*]}"
log "  Games  : ${GAMES[*]}"
log "  Parallel-games-per-model : ${PARALLEL_GAMES}"
log "  Parallel-models          : ${PARALLEL_MODELS}"
log "  Root log : $ROOT_LOG"

if [[ "$PARALLEL_MODELS" == "1" && ${#MODELS[@]} -gt 1 ]]; then
  pids=()
  for m in "${MODELS[@]}"; do
    run_model_all_games "$m" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || true
  done
else
  for m in "${MODELS[@]}"; do
    run_model_all_games "$m"
  done
fi

log "=== ALL DONE ==="
log "Per-model results:"
for m in "${MODELS[@]}"; do
  mb="$(model_basename "$m")"
  log "  $m -> planning_exec_logs/${mb}/"
done
