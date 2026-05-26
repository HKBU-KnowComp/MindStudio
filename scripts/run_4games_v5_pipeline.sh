#!/usr/bin/env bash
# =============================================================================
# 4-game v5 pipeline: re-collect → WM v5 → planner comparison → unified report
#
# Skiing already has a v5 WM (run 20260523_122358_3a107c6a); we reuse it.
# Other 3 games (assault, alien, montezumarevenge) re-collected from scratch.
#
# Modes used: real + mindstudio_wm + poe_wm
# (skip "none" / "llm_wm" to save time).
#
# Required: export DEEPINFRA_API_KEY=...
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY not set" >&2
  exit 1
fi

RUN_TS="${RUN_TS:-$(date '+%Y%m%d_%H%M%S')}"
MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
VERSION="${VERSION:-v5}"
MODES="${MODES:-real mindstudio_wm poe_wm}"
LLM_TIMEOUT="${LLM_TIMEOUT:-900}"

REPORT_DIR="planning_exec_logs/4games_v5_${RUN_TS}"
mkdir -p "$REPORT_DIR" logs
REPORT_MD="${REPORT_DIR}/4games_v5_report.md"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "${REPORT_DIR}/pipeline.log"; }

# ---------------------------------------------------------------------------
declare -A SEQ_FILE=(
  [alien]="games/action_lists/actions_list_alien.py"
  [assault]="games/action_lists/actions_list_assault.py"
  [skiing]="games/action_lists/actions_list_skiing.py"
  [montezumarevenge]="games/action_lists/actions_list_montezuma.py"
)
declare -A SEQ_NAME=(
  [alien]="alien_actions_basic2"
  [assault]="assault_actions_basic2"
  [skiing]="skiing_actions_basic2"
  [montezumarevenge]="montezuma_actions_basic17"
)
declare -A POE_CK=(
  [alien]="/data/ydongbl/poe-world/saved_checkpoints_Alien_basic2"
  [assault]="/data/ydongbl/poe-world/saved_checkpoints_Assault_basic2"
  [skiing]="/data/ydongbl/poe-world/saved_checkpoints_Skiing_basic2"
  [montezumarevenge]=""   # no MR checkpoint locally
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

# Skiing v5 已生成 — 直接复用
declare -A WM_PY_OVERRIDE=(
  [skiing]="/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/skiing_v5_predefined/runs/20260523_122358_3a107c6a/artifacts/wm/selected.py"
)

GAMES=(skiing assault alien montezumarevenge)

# ---------------------------------------------------------------------------
{
  echo "# 4-Game v5 Pipeline — ${RUN_TS}"
  echo
  echo "**Model:** \`${MODEL}\`  **Version:** \`${VERSION}\`  **Modes:** \`${MODES}\`  **LLM timeout:** ${LLM_TIMEOUT}s"
  echo
} > "$REPORT_MD"

# ---------------------------------------------------------------------------
# Step 1 — Re-collect predefined session (with RAM scalars)
# ---------------------------------------------------------------------------
collect_game() {
  local g="$1"
  log "Re-collect ${g}..."
  local cmd=(python3 -W ignore scripts/collect_sessions.py
    --game "$g"
    --action-policy predefined
    --dataset predefined_sessions
    --sequence-file "${SEQ_FILE[$g]}"
    --sequence-name "${SEQ_NAME[$g]}"
    --save-images
    --level default
    --seed 0
    --num-sessions 1)
  "${cmd[@]}" >>"${REPORT_DIR}/collect_${g}.log" 2>&1
  echo $? > "${REPORT_DIR}/collect_${g}.exit"
}

# ---------------------------------------------------------------------------
# Step 2 — Generate WM v5
# ---------------------------------------------------------------------------
gen_wm() {
  local g="$1"
  if [[ -n "${WM_PY_OVERRIDE[$g]:-}" ]]; then
    log "WM ${g}: reuse existing $(basename "${WM_PY_OVERRIDE[$g]}")"
    echo "${WM_PY_OVERRIDE[$g]}" > "${REPORT_DIR}/wm_path_${g}.txt"
    return 0
  fi

  log "WM ${g}: generating v${VERSION#v} via ${MODEL}..."
  local script="scripts/run_mindstudio_${g}.py"
  local cmd=(python3 -W ignore "$script"
    --agent --data-source predefined --level default --version "$VERSION"
    --wm-patch --wm-refine --physics-spec --prompt-language en
    --holdout-source random1000
    --llm-model "$MODEL"
    --llm-timeout "$LLM_TIMEOUT")
  "${cmd[@]}" >>"${REPORT_DIR}/wm_${g}.log" 2>&1
  local ec=$?
  echo $ec > "${REPORT_DIR}/wm_${g}.exit"

  if [[ $ec -ne 0 ]]; then
    log "WM ${g}: first attempt failed (exit $ec), trying resume..."
    local run_id
    run_id=$(ls -1t "experiments/mindstudio/${g}_${VERSION}_predefined/runs/" 2>/dev/null | head -1)
    if [[ -n "$run_id" ]]; then
      cmd+=(--resume-run "$run_id")
      "${cmd[@]}" >>"${REPORT_DIR}/wm_${g}.log" 2>&1
      ec=$?
      echo $ec > "${REPORT_DIR}/wm_${g}.exit"
    fi
  fi

  local resolved
  resolved=$(python3 scripts/resolve_wm_selected_path.py --game "$g" --experiment-version "$VERSION" 2>/dev/null || true)
  echo "$resolved" > "${REPORT_DIR}/wm_path_${g}.txt"
  log "WM ${g}: path=${resolved:-NOT_FOUND} (exit $ec)"
}

# ---------------------------------------------------------------------------
# Step 3 — Planner comparison
# ---------------------------------------------------------------------------
compare_game() {
  local g="$1"
  local wm_path
  wm_path=$(cat "${REPORT_DIR}/wm_path_${g}.txt" 2>/dev/null || true)
  if [[ -z "$wm_path" || ! -f "$wm_path" ]]; then
    log "compare ${g}: SKIP — no WM path"
    return 0
  fi

  local ck="${POE_CK[$g]}"
  local game_modes="$MODES"
  if [[ -z "$ck" || ! -d "$ck" ]]; then
    game_modes=$(echo "$MODES" | sed 's/poe_wm//')
    log "compare ${g}: no PoE checkpoint, modes=${game_modes}"
  fi

  local comp_script
  case "$g" in
    montezumarevenge) comp_script="scripts/run_montezuma_wm_comparison.sh" ;;
    *)                comp_script="scripts/run_${g}_wm_comparison.sh" ;;
  esac

  log "compare ${g}: K=${FIRE_K[$g]} steps=${MAX_STEPS_PER_GAME[$g]} modes='${game_modes}'"
  env PLANNER_MODEL="$MODEL" \
    WM_PY_PATH="$wm_path" \
    POE_CK_DIR="${ck:-}" \
    MODES="$game_modes" \
    MAX_STEPS="${MAX_STEPS_PER_GAME[$g]}" \
    SEED=0 \
    FIRE_COMMIT_CHAIN_LEN="${FIRE_K[$g]}" \
    bash "$comp_script" >>"${REPORT_DIR}/compare_${g}.log" 2>&1
  echo $? > "${REPORT_DIR}/compare_${g}.exit"
}

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
for g in "${GAMES[@]}"; do
  log "===== GAME ${g} ====="
  if [[ -z "${WM_PY_OVERRIDE[$g]:-}" ]]; then
    collect_game "$g"
  else
    log "skip re-collect for ${g} (already done)"
  fi
  gen_wm "$g"
  compare_game "$g"
done

# ---------------------------------------------------------------------------
# Step 4 — Aggregate results
# ---------------------------------------------------------------------------
log "Aggregating results..."

python3 - "$REPORT_DIR" "$REPORT_MD" "${GAMES[@]}" <<'PY'
import glob, json, os, sys

report_dir = sys.argv[1]
report_md  = sys.argv[2]
games      = sys.argv[3:]

GAME_TO_COMP_PREFIX = {
    "skiing": "skiing_comparison_",
    "assault": "assault_comparison_",
    "alien": "alien_comparison_",
    "montezumarevenge": "montezuma_comparison_",
}

def latest_comp_dir(game):
    pref = GAME_TO_COMP_PREFIX[game]
    cands = sorted(
        glob.glob(os.path.join("planning_exec_logs", pref + "*")),
        key=os.path.getmtime,
    )
    return cands[-1] if cands else None

def load_metrics(json_path):
    try:
        with open(json_path) as f:
            d = json.load(f)
    except Exception as e:
        return {"error": str(e)}
    sm = d.get("success_metrics") or {}
    em = d.get("episode_metrics") or {}
    wm = d.get("wm_eval_summary") or {}
    return {
        "metric_name": sm.get("metric_name"),
        "metric_value": sm.get("metric_value"),
        "total_reward": sm.get("total_reward"),
        "committed_steps": sm.get("committed_steps"),
        "exit": d.get("execution_exit_reason"),
        "gates_passed_ram": em.get("gates_passed_ram"),
        "downhill_speed": em.get("downhill_speed"),
        "obstacles_passed_cum": em.get("obstacles_passed_cum"),
        "branch_xy_hit": (wm.get("branch_player_xy_hit_rate")
                          if isinstance(wm, dict) else None),
    }

def load_wm_nsp(game):
    """Read player_selected_hit_rate from latest v5 evaluation_singlestep.json."""
    runs_dir = f"experiments/mindstudio/{game}_v5_predefined/runs"
    if not os.path.isdir(runs_dir):
        return None
    runs = sorted(os.listdir(runs_dir))
    if not runs:
        return None
    p = os.path.join(runs_dir, runs[-1], "data", "evaluation_singlestep.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as f:
            d = json.load(f)
    except Exception:
        return None
    selected = d.get("scores") or d.get("ranked") or []
    if not isinstance(selected, list) or not selected:
        return None
    top = selected[0]
    return top.get("player_selected_hit_rate")

lines = []
lines.append("\n## Aggregated results table\n")
header = ("| game | mode | metric | value | total_reward | steps | exit |"
         "\n|------|------|--------|-------|--------------|-------|------|")
lines.append(header)
for g in games:
    base = latest_comp_dir(g)
    if not base:
        lines.append(f"| {g} | - | - | (no comparison dir) | - | - | - |")
        continue
    for mode_dir in sorted(glob.glob(os.path.join(base, "mode_*"))):
        name = os.path.basename(mode_dir).replace("mode_", "")
        jfiles = sorted(glob.glob(os.path.join(mode_dir, "subgoal_exec_*.json")))
        if not jfiles:
            lines.append(f"| {g} | {name} | - | (no JSON) | - | - | - |")
            continue
        m = load_metrics(jfiles[-1])
        lines.append(
            f"| {g} | {name} | {m.get('metric_name')} | {m.get('metric_value')} | "
            f"{m.get('total_reward')} | {m.get('committed_steps')} | {m.get('exit')} |"
        )

lines.append("\n## WM single-step NSP (Player) v5\n")
for g in games:
    nsp = load_wm_nsp(g)
    lines.append(f"- **{g}**: player_selected_hit_rate = {nsp}")

lines.append("\n## Comparison directories\n")
for g in games:
    base = latest_comp_dir(g)
    lines.append(f"- {g}: `{base}`")

lines.append("\n## WM run dirs\n")
for g in games:
    p = open(os.path.join(report_dir, f"wm_path_{g}.txt")).read().strip() if os.path.exists(os.path.join(report_dir, f"wm_path_{g}.txt")) else ""
    lines.append(f"- {g}: `{p}`")

with open(report_md, "a") as f:
    f.write("\n".join(lines) + "\n")
print("Aggregation done.")
PY

log "===== ALL DONE ====="
log "Report: $REPORT_MD"
log "Logs:   $REPORT_DIR/"
