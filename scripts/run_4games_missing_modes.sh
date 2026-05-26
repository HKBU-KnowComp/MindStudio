#!/usr/bin/env bash
# =============================================================================
# 4-game v5 补跑脚本：仅 none + llm_wm 两种模式
#
# 前置：run_4games_v5_pipeline.sh 已跑完 real + mindstudio_wm + poe_wm。
# 复用同样的 WM_PY_PATH 与 PoE 配置，只新增 none/llm_wm 两列。
#
# 用法：
#   cd /data/ydongbl/mind-studio/mindstudio
#   export DEEPINFRA_API_KEY=<key>
#   bash scripts/run_4games_missing_modes.sh
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY not set" >&2
  exit 1
fi

RUN_TS="${RUN_TS:-$(date '+%Y%m%d_%H%M%S')}"
MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
MODES="${MODES:-none llm_wm}"

OUT_DIR="planning_exec_logs/4games_missing_${RUN_TS}"
mkdir -p "$OUT_DIR" logs

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$OUT_DIR/pipeline.log"; }

declare -A WM_PATH=(
  [skiing]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/skiing_v5_predefined/runs/20260523_122358_3a107c6a/artifacts/wm/selected.py"
  [assault]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/assault_v5_predefined/runs/20260523_160504_bf7798b9/artifacts/wm/selected.py"
  [alien]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/alien_v5_predefined/runs/20260523_161552_5d80c8a3/artifacts/wm/selected.py"
  [montezumarevenge]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/montezumarevenge_v5_predefined/runs/20260523_162556_c70306c3/artifacts/wm/selected.py"
)
declare -A POE_CK=(
  [alien]="/data/ydongbl/poe-world/saved_checkpoints_Alien_basic2"
  [assault]="/data/ydongbl/poe-world/saved_checkpoints_Assault_basic2"
  [skiing]="/data/ydongbl/poe-world/saved_checkpoints_Skiing_basic2"
  [montezumarevenge]=""
)
declare -A MAX_STEPS=(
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

GAMES=(skiing assault alien montezumarevenge)

compare_game() {
  local g="$1"
  local wm="${WM_PATH[$g]}"
  if [[ ! -f "$wm" ]]; then
    log "compare ${g}: SKIP — no WM at $wm"
    return 0
  fi
  local ck="${POE_CK[$g]}"
  local comp_script
  case "$g" in
    montezumarevenge) comp_script="scripts/run_montezuma_wm_comparison.sh" ;;
    *)                comp_script="scripts/run_${g}_wm_comparison.sh" ;;
  esac
  log "compare ${g}: modes='${MODES}'  steps=${MAX_STEPS[$g]} K=${FIRE_K[$g]}"
  env PLANNER_MODEL="$MODEL" \
    WM_MODEL="$MODEL" \
    WM_PY_PATH="$wm" \
    POE_CK_DIR="${ck:-}" \
    MODES="$MODES" \
    MAX_STEPS="${MAX_STEPS[$g]}" \
    SEED=0 \
    FIRE_COMMIT_CHAIN_LEN="${FIRE_K[$g]}" \
    bash "$comp_script" >>"$OUT_DIR/compare_${g}.log" 2>&1
  echo $? > "$OUT_DIR/compare_${g}.exit"
  log "compare ${g}: exit=$(cat "$OUT_DIR/compare_${g}.exit")"
}

log "=== Start补跑 missing modes ==="
log "  Model : $MODEL"
log "  Modes : $MODES"
log "  OutDir: $OUT_DIR"

for g in "${GAMES[@]}"; do
  log "----- ${g} -----"
  compare_game "$g"
done

log "=== All games done ==="
log "Last 5 comparison dirs:"
for g in "${GAMES[@]}"; do
  d=$(ls -1dt "planning_exec_logs/${g/montezumarevenge/montezuma}_comparison_"* 2>/dev/null | head -1)
  log "  ${g}: ${d}"
done
