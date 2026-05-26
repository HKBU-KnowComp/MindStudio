#!/usr/bin/env bash
# Re-attempt alien v5 WM + comparison after _set_position bug fix.
set -uo pipefail
cd "$(dirname "$0")/.."

REPORT_DIR="planning_exec_logs/4games_v5_20260523_133000"
MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"

mkdir -p "$REPORT_DIR"

echo "[$(date '+%H:%M:%S')] alien rescue: WM gen (resume into existing run)" | tee -a "$REPORT_DIR/pipeline.log"

# Try to resume the last alien v5 run (it failed at single-step eval after candidates were generated).
LAST=$(ls -1t experiments/mindstudio/alien_v5_predefined/runs/ 2>/dev/null | head -1)
if [[ -z "$LAST" ]]; then
  echo "no alien v5 run to resume — starting fresh" | tee -a "$REPORT_DIR/pipeline.log"
  python3 -W ignore scripts/run_mindstudio_alien.py \
    --agent --data-source predefined --level default --version v5 \
    --wm-patch --wm-refine --physics-spec --prompt-language en \
    --holdout-source random1000 \
    --llm-model "$MODEL" --llm-timeout 900 \
    >>"$REPORT_DIR/wm_alien.log" 2>&1
else
  python3 -W ignore scripts/run_mindstudio_alien.py \
    --agent --data-source predefined --level default --version v5 \
    --wm-patch --wm-refine --physics-spec --prompt-language en \
    --holdout-source random1000 \
    --llm-model "$MODEL" --llm-timeout 900 \
    --resume-run "$LAST" \
    >>"$REPORT_DIR/wm_alien.log" 2>&1
fi
EC=$?
echo "$EC" > "$REPORT_DIR/wm_alien.exit"
echo "[$(date '+%H:%M:%S')] alien WM exit=$EC" | tee -a "$REPORT_DIR/pipeline.log"

WM=$(python3 scripts/resolve_wm_selected_path.py --game alien --experiment-version v5 2>/dev/null || true)
echo "$WM" > "$REPORT_DIR/wm_path_alien.txt"
echo "[$(date '+%H:%M:%S')] alien WM path: $WM" | tee -a "$REPORT_DIR/pipeline.log"

if [[ -z "$WM" || ! -f "$WM" ]]; then
  echo "alien WM not resolvable; abort comparison" | tee -a "$REPORT_DIR/pipeline.log"
  exit 1
fi

echo "[$(date '+%H:%M:%S')] alien comparison" | tee -a "$REPORT_DIR/pipeline.log"
env PLANNER_MODEL="$MODEL" \
  WM_PY_PATH="$WM" \
  POE_CK_DIR="/data/ydongbl/poe-world/saved_checkpoints_Alien_basic2" \
  MODES="real mindstudio_wm poe_wm" \
  MAX_STEPS=300 SEED=0 FIRE_COMMIT_CHAIN_LEN=8 \
  bash scripts/run_alien_wm_comparison.sh >>"$REPORT_DIR/compare_alien.log" 2>&1
echo $? > "$REPORT_DIR/compare_alien.exit"
echo "[$(date '+%H:%M:%S')] alien rescue DONE" | tee -a "$REPORT_DIR/pipeline.log"
