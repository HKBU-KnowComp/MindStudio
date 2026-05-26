#!/usr/bin/env bash
# Skiing v5 pipeline: re-collect (optional) → WM v5 → planner comparison
set -uo pipefail
cd "$(dirname "$0")/.."

RUN_TS="${RUN_TS:-$(date '+%Y%m%d_%H%M%S')}"
MD_OUT="planning_exec_logs/skiing_v5_pipeline_${RUN_TS}.md"
LOG_DIR="logs"
mkdir -p "$LOG_DIR" planning_exec_logs

MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
VERSION="v5"
SESSION_JSON="games/skiing/datasets/predefined_sessions/default/session_20260523_122258_000/session_20260523_122258_000.json"

exec > >(tee -a "$LOG_DIR/skiing_v5_pipeline_${RUN_TS}.log") 2>&1

{
  echo "# Skiing v5 Pipeline — ${RUN_TS}"
  echo
  echo "Working directory: \`$(pwd)\`"
  echo "Planner/WM model: \`${MODEL}\`"
  echo "Experiment version: \`${VERSION}\`"
  echo "Session JSON: \`${SESSION_JSON}\`"
  echo
} >> "$MD_OUT"

run_step() {
  local title="$1"
  shift
  echo "## ${title}" >> "$MD_OUT"
  echo >> "$MD_OUT"
  echo '```bash' >> "$MD_OUT"
  printf '%s\n' "$*" >> "$MD_OUT"
  echo '```' >> "$MD_OUT"
  echo >> "$MD_OUT"
  echo "### Output" >> "$MD_OUT"
  echo >> "$MD_OUT"
  echo '```' >> "$MD_OUT"
  "$@" 2>&1 | tee -a "$MD_OUT"
  local ec=${PIPESTATUS[0]}
  echo '```' >> "$MD_OUT"
  echo >> "$MD_OUT"
  echo "**exit_code:** ${ec}" >> "$MD_OUT"
  echo >> "$MD_OUT"
  return "$ec"
}

# Step 0: verify session scalars (already collected)
run_step "Step 0 — Verify session RAM scalars" \
  python3 -c "
import json
p='${SESSION_JSON}'
with open(p) as f: s=json.load(f)
st=s['steps'][0]['state']
print('state scalar keys:', sorted(k for k in st if k not in ('game','objects')))
print('gates_passed_ram@0:', st.get('gates_passed_ram'), 'downhill_speed:', st.get('downhill_speed'))
print('reward@0:', s['steps'][0].get('reward'))
print('steps:', len(s['steps']))
"

# Step 1: WM v5 generation
WM_LOG="$LOG_DIR/skiing_${VERSION}_${RUN_TS}.log"
echo "## Step 1 — WM generation (${VERSION})" >> "$MD_OUT"
echo >> "$MD_OUT"
WM_CMD=(python3 -W ignore scripts/run_mindstudio_skiing.py
  --agent
  --data-source predefined
  --level default
  --version "$VERSION"
  --wm-patch
  --wm-refine
  --physics-spec
  --prompt-language en
  --holdout-source random1000
  --llm-model "$MODEL")
echo '```bash' >> "$MD_OUT"
printf '%q ' "${WM_CMD[@]}" >> "$MD_OUT"
echo '2>&1 | tee "'"$WM_LOG"'"' >> "$MD_OUT"
echo '```' >> "$MD_OUT"
echo >> "$MD_OUT"
echo "### Output" >> "$MD_OUT"
echo >> "$MD_OUT"
echo '```' >> "$MD_OUT"
"${WM_CMD[@]}" 2>&1 | tee -a "$MD_OUT" "$WM_LOG"
WM_EC=${PIPESTATUS[0]}
echo '```' >> "$MD_OUT"
echo >> "$MD_OUT"
echo "**exit_code:** ${WM_EC}" >> "$MD_OUT"
echo >> "$MD_OUT"

if [[ "$WM_EC" -ne 0 ]]; then
  echo "WM generation failed (exit ${WM_EC}); aborting comparison." >> "$MD_OUT"
  exit "$WM_EC"
fi

# Resolve WM path
WM_PY=$(python3 scripts/resolve_wm_selected_path.py --game skiing --experiment-version "$VERSION" 2>/dev/null || true)
echo "**WM_PY_PATH:** \`${WM_PY:-NOT_FOUND}\`" >> "$MD_OUT"
echo >> "$MD_OUT"

if [[ -z "$WM_PY" || ! -f "$WM_PY" ]]; then
  echo "Could not resolve selected WM for ${VERSION}; aborting comparison." >> "$MD_OUT"
  exit 1
fi

# Step 2: planner comparison (real + mindstudio_wm + poe_wm)
COMP_LOG_BASE="planning_exec_logs/skiing_v5_comparison_${RUN_TS}"
echo "## Step 2 — Planner comparison" >> "$MD_OUT"
echo >> "$MD_OUT"
COMP_CMD=(env
  PLANNER_MODEL="$MODEL"
  WM_PY_PATH="$WM_PY"
  MODES="real mindstudio_wm poe_wm"
  MAX_STEPS=200
  SEED=0
  FIRE_COMMIT_CHAIN_LEN=16
  bash scripts/run_skiing_wm_comparison.sh)
echo '```bash' >> "$MD_OUT"
printf '%q ' "${COMP_CMD[@]}" >> "$MD_OUT"
echo '```' >> "$MD_OUT"
echo >> "$MD_OUT"
echo "**comparison log base:** \`${COMP_LOG_BASE}\`" >> "$MD_OUT"
echo >> "$MD_OUT"
echo "### Output" >> "$MD_OUT"
echo >> "$MD_OUT"
echo '```' >> "$MD_OUT"
PLANNER_MODEL="$MODEL" WM_PY_PATH="$WM_PY" MODES="real mindstudio_wm poe_wm" \
  MAX_STEPS=200 SEED=0 FIRE_COMMIT_CHAIN_LEN=16 \
  bash scripts/run_skiing_wm_comparison.sh 2>&1 | tee -a "$MD_OUT"
COMP_EC=${PIPESTATUS[0]}
echo '```' >> "$MD_OUT"
echo >> "$MD_OUT"
echo "**exit_code:** ${COMP_EC}" >> "$MD_OUT"
echo >> "$MD_OUT"

# Step 3: summarize metrics from result JSONs
echo "## Step 3 — Success metrics summary" >> "$MD_OUT"
echo >> "$MD_OUT"
python3 - <<PY >> "$MD_OUT" 2>&1
import glob, json, os
candidates = sorted(glob.glob("planning_exec_logs/skiing_comparison_*"), key=os.path.getmtime)
if not candidates:
    print("(no comparison log directories found)")
else:
    base = candidates[-1]
    print(f"Comparison dir: \`{base}\`")
    print()
    for mode_dir in sorted(glob.glob(base + "/mode_*")):
        name = os.path.basename(mode_dir)
        jfiles = sorted(glob.glob(os.path.join(mode_dir, "subgoal_exec_*.json")))
        if not jfiles:
            print(f"- **{name}**: no subgoal_exec JSON")
            continue
        with open(jfiles[-1]) as f:
            data = json.load(f)
        sm = data.get("success_metrics") or {}
        print(f"- **{name}**")
        print(f"  - metric_name: {sm.get('metric_name')}")
        print(f"  - metric_value: {sm.get('metric_value')}")
        print(f"  - total_reward: {sm.get('total_reward')}")
        print(f"  - committed_steps: {sm.get('committed_steps')}")
        extra = data.get("episode_metrics") or data.get("episode_metrics_extra") or sm.get("extra") or {}
        if isinstance(extra, dict):
            for k in ("gates_passed_ram", "gates_remaining", "downhill_speed", "obstacles_passed_cum"):
                if k in extra:
                    print(f"  - {k}: {extra[k]}")
PY

echo >> "$MD_OUT"
echo "---" >> "$MD_OUT"
echo "Pipeline finished at $(date -Iseconds)" >> "$MD_OUT"
echo "Full shell log: \`$LOG_DIR/skiing_v5_pipeline_${RUN_TS}.log\`" >> "$MD_OUT"

exit "$COMP_EC"
