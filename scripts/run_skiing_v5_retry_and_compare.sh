#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."

MD="planning_exec_logs/skiing_v5_pipeline_20260523_122500.md"
MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
RUN_ID="20260523_122358_3a107c6a"

append_section() {
  echo "$1" >> "$MD"
}

run_cmd_to_md() {
  local title="$1"
  shift
  append_section ""
  append_section "## ${title}"
  append_section ""
  append_section '```bash'
  printf '%s\n' "$*" >> "$MD"
  append_section '```'
  append_section ""
  append_section "### Output"
  append_section ""
  append_section '```'
  "$@" 2>&1 | tee -a "$MD"
  local ec=${PIPESTATUS[0]}
  append_section '```'
  append_section "**exit_code:** ${ec}"
  append_section ""
  return "$ec"
}

run_cmd_to_md "Step 1b — WM retry (resume + llm-timeout 900)" \
  python3 -W ignore scripts/run_mindstudio_skiing.py \
    --agent --data-source predefined --level default --version v5 \
    --wm-patch --wm-refine --physics-spec --prompt-language en \
    --holdout-source random1000 --llm-model "$MODEL" \
    --llm-timeout 900 --resume-run "$RUN_ID"
WM_EC=$?
if [[ "$WM_EC" -ne 0 ]]; then
  append_section "WM retry failed (exit ${WM_EC})."
  exit "$WM_EC"
fi

WM_PY=$(python3 scripts/resolve_wm_selected_path.py --game skiing --experiment-version v5 2>/dev/null || true)
append_section "**WM_PY_PATH:** \`${WM_PY:-NOT_FOUND}\`"
append_section ""

if [[ -z "$WM_PY" || ! -f "$WM_PY" ]]; then
  append_section "Could not resolve WM path; aborting comparison."
  exit 1
fi

run_cmd_to_md "Step 2 — Planner comparison (real + mindstudio_wm + poe_wm)" \
  env PLANNER_MODEL="$MODEL" WM_PY_PATH="$WM_PY" MODES="real mindstudio_wm poe_wm" \
    MAX_STEPS=200 SEED=0 FIRE_COMMIT_CHAIN_LEN=16 \
    bash scripts/run_skiing_wm_comparison.sh
COMP_EC=$?

append_section "## Step 3 — Success metrics summary"
append_section ""
python3 <<'PY' >> "$MD"
import glob, json, os
candidates = sorted(glob.glob("planning_exec_logs/skiing_comparison_*"), key=os.path.getmtime)
if not candidates:
    print("(no comparison directories)")
else:
    base = candidates[-1]
    print(f"Comparison dir: `{base}`")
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
        extra = data.get("episode_metrics") or {}
        if isinstance(extra, dict):
            for k in ("gates_passed_ram", "gates_remaining", "downhill_speed", "obstacles_passed_cum"):
                if k in extra:
                    print(f"  - {k}: {extra[k]}")
PY

append_section ""
append_section "---"
append_section "Pipeline finished at $(date -Iseconds)"
exit "$COMP_EC"
