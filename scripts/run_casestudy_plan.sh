#!/usr/bin/env bash
# Case-study planning runs for readme-5-25.md selected v5 WMs.
# Planner: Qwen3-Coder-480B. Output: experiments/casestudy/<game>/{real,mindstudio_wm}/
#
# Usage:
#   cd /data/ydongbl/mind-studio/mindstudio
#   export DEEPINFRA_API_KEY=<key>
#   bash scripts/run_casestudy_plan.sh
#
# Optional env:
#   PLANNER_MODEL   (default Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo)
#   GAMES_CSV       comma list: skiing,alien,assault,montezumarevenge
#   MODES_CSV       comma list: real,mindstudio_wm (default both)
#   PARALLEL        1 = run games concurrently (default 1)
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY not set" >&2
  exit 1
fi

EXP_BASE="${EXP_BASE:-experiments/casestudy}"
PLANNER_MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
RUN_TS="$(date '+%Y%m%d_%H%M%S')"
ROOT="${EXP_BASE}/${RUN_TS}"
PIPELINE_LOG="${ROOT}/pipeline.log"
mkdir -p "$ROOT"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$PIPELINE_LOG"; }

declare -A WM_PY=(
  [skiing]="${REPO_ROOT}/experiments/mindstudio/skiing_v5_predefined/runs/20260523_210556_6f6a9310/artifacts/wm/selected.py"
  [alien]="${REPO_ROOT}/experiments/mindstudio/alien_v5_momentum_exp/runs/20260524_171637_c2507e05/artifacts/wm/selected.py"
  [assault]="${REPO_ROOT}/experiments/mindstudio/assault_v5_predefined/runs/20260523_210652_33ab3a9f/artifacts/wm/selected.py"
  [montezumarevenge]="${REPO_ROOT}/experiments/mindstudio/montezumarevenge_v5cla_es/runs/20260524_145514_3f33d843/artifacts/wm/selected.py"
)
declare -A MAX_STEPS=(
  [skiing]=200 [alien]=300 [assault]=300 [montezumarevenge]=300
)
declare -A FIRE_K=(
  [skiing]=16 [alien]=8 [assault]=8 [montezumarevenge]=8
)

if [[ -n "${GAMES_CSV:-}" ]]; then
  IFS=',' read -ra GAMES <<< "$GAMES_CSV"
else
  GAMES=(skiing alien assault montezumarevenge)
fi
if [[ -n "${MODES_CSV:-}" ]]; then
  IFS=',' read -ra MODES <<< "$MODES_CSV"
else
  MODES=(real mindstudio_wm)
fi
PARALLEL="${PARALLEL:-1}"

preflight_wm_png() {
  local wm="$1"
  python3 -W ignore -c "
import sys, importlib.util, logging
sys.path.insert(0, '${REPO_ROOT}')
log = logging.getLogger('preflight')
spec = importlib.util.spec_from_file_location('wm_mod', '${wm}')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ns = mod.__dict__
from mindstudio.subgoal_montezuma.wm_exec_py_compat import patch_wm_namespace
patch_wm_namespace(ns, log)
if not any(callable(ns.get(k)) for k in ('render_wm_png', 'render_state_png', 'draw')):
    raise SystemExit('WM lacks render_wm_png/draw — skip (lookahead PNG unsupported)')
print('ok')
" 2>/dev/null
}

run_mode() {
  local game="$1" mode="$2"
  local out="${ROOT}/${game}/${mode}"
  mkdir -p "$out"
  local steps="${MAX_STEPS[$game]}"
  local k="${FIRE_K[$game]}"
  local game_arg="$game"

  local extra=()
  case "$mode" in
    real)
      extra+=(--lookahead-mode real --save-wm-preview-frames)
      ;;
    mindstudio_wm)
      local wm="${WM_PY[$game]}"
      if [[ ! -f "$wm" ]]; then
        log "  [SKIP ${game}/${mode}] WM missing: $wm"
        echo "no_wm" > "${out}/_skip_reason.txt"
        return 1
      fi
      if ! preflight_wm_png "$wm"; then
        log "  [SKIP ${game}/${mode}] WM cannot save lookahead PNG: $wm"
        echo "no_lookahead_png" > "${out}/_skip_reason.txt"
        return 1
      fi
      extra+=(
        --lookahead-mode wm
        --wm-backend exec_py
        --wm-path "$wm"
        --wm-lookahead-source current_real_state
        --compared-to-real
        --wm-real-branch-compare
        --save-wm-preview-frames
      )
      ;;
    *)
      log "  [SKIP ${game}/${mode}] unknown mode"
      return 1
      ;;
  esac

  log "  [START ${game}/${mode}] steps=${steps} K=${k} → $out"
  python3 -W ignore -c "
import sys
sys.path.insert(0, '${REPO_ROOT}')
from mindstudio.subgoal_montezuma import run as _r
sys.exit(_r.main())
" \
    --game "$game_arg" \
    --max-real-steps "$steps" \
    --seed 0 \
    --language en \
    --llm-model "$PLANNER_MODEL" \
    --fire-commit-chain-len "$k" \
    --save-llm-prompts \
    --log-dir "$out" \
    "${extra[@]}" \
    > "${out}/run.log" 2>&1
  local ec=$?
  echo "$ec" > "${out}/_exit_code.txt"

  local preview_dir
  preview_dir="$(find "$out" -maxdepth 1 -type d \( -name 'wm_preview_*' -o -name 'real_lookahead_preview_*' \) 2>/dev/null | head -1 || true)"
  if [[ -z "$preview_dir" || -z "$(find "$preview_dir" -name '*.png' 2>/dev/null | head -1)" ]]; then
    log "  [WARN ${game}/${mode}] no lookahead PNGs saved (exit=$ec)"
    echo "no_preview_png" > "${out}/_skip_reason.txt"
  else
    local n; n="$(find "$preview_dir" -name '*.png' | wc -l)"
    log "  [DONE ${game}/${mode}] exit=$ec preview_pngs=$n dir=$preview_dir"
  fi
  return "$ec"
}

run_game() {
  local game="$1"
  log "===== GAME: $game ====="
  for mode in "${MODES[@]}"; do
    run_mode "$game" "$mode" || true
  done
}

log "=== casestudy plan ==="
log "  planner : $PLANNER_MODEL"
log "  root    : $ROOT"
log "  games   : ${GAMES[*]}"
log "  modes   : ${MODES[*]}"

if [[ "$PARALLEL" == "1" && ${#GAMES[@]} -gt 1 ]]; then
  pids=()
  for g in "${GAMES[@]}"; do
    run_game "$g" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || true; done
else
  for g in "${GAMES[@]}"; do run_game "$g"; done
fi

log "=== ALL DONE → $ROOT ==="
find "$ROOT" -name 'subgoal_exec_*.json' 2>/dev/null | while read -r j; do log "  json: $j"; done
