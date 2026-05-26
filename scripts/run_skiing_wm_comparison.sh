#!/usr/bin/env bash
# =============================================================================
# Skiing WM 对比实验：5 种 lookahead 模式逐一运行
#
# 用法：
#   cd /data/ydongbl/mind-studio/mindstudio
#   bash scripts/run_skiing_wm_comparison.sh [OPTIONS]
#
# 可覆盖的变量（环境变量或修改下方 defaults）：
#   PLANNER_MODEL   规划 LLM（默认 Qwen3-Max-Thinking）
#   WM_MODEL        LLM-as-WM 使用的 LLM（默认同 PLANNER_MODEL）
#   WM_PY_PATH      MindStudio WM .py 文件路径（exec_py 模式必须）
#   POE_CK_DIR      PoE checkpoint 目录（poe 模式必须）
#   POE_CONDA_ENV   PoE 模式使用的 conda 环境名（默认 poeworld）
#   MAX_STEPS       真机最大步数（默认 200）
#   SEED            随机种子（默认 0）
#   MODES           要跑的模式列表（默认全部）
#
# 示例（只跑 llm_wm 和 real 两种）：
#   MODES="llm_wm real" bash scripts/run_skiing_wm_comparison.sh
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."

# ---------------------------------------------------------------------------
# 配置（可被环境变量覆盖）
# ---------------------------------------------------------------------------
PLANNER_MODEL="${PLANNER_MODEL:-Qwen/Qwen3-Max-Thinking}"
WM_MODEL="${WM_MODEL:-$PLANNER_MODEL}"

# MindStudio WM .py 路径（exec_py 模式需要）
if [[ -z "${WM_PY_PATH+x}" ]]; then
  WM_PY_PATH="$(python3 scripts/resolve_wm_selected_path.py --game skiing 2>/dev/null)" || WM_PY_PATH=""
fi

# PoE checkpoint 目录（poe 模式需要）
POE_CK_DIR="${POE_CK_DIR:-/data/ydongbl/poe-world/saved_checkpoints_Skiing_basic2}"
POE_ROOT="${POE_ROOT:-/data/ydongbl/poe-world}"
POE_KEY="${POE_KEY:-Skiing_basic2}"

MAX_STEPS="${MAX_STEPS:-200}"
SEED="${SEED:-0}"
LANGUAGE="${LANGUAGE:-en}"
# Skiing 需要长按方向键才能换向（orientation RAM 缓慢变化）。
# K=16 给每次决策一个明显的横向位移，避免 K=8 时几乎没有横向变化。
FIRE_COMMIT_CHAIN_LEN="${FIRE_COMMIT_CHAIN_LEN:-16}"

# 要跑的模式：all = none real mindstudio_wm poe_wm llm_wm
MODES="${MODES:-none real mindstudio_wm poe_wm llm_wm}"

LOG_BASE="${LOG_BASE:-planning_exec_logs/skiing_comparison_$(date '+%Y%m%d_%H%M%S')}"
mkdir -p "$LOG_BASE"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

# shellcheck source=wm_comparison_poe_env.sh
source "$(dirname "$0")/wm_comparison_poe_env.sh"

BASE_ARGS=(
  --game skiing
  --max-real-steps "$MAX_STEPS"
  --seed "$SEED"
  --language "$LANGUAGE"
  --llm-model "$PLANNER_MODEL"
  --fire-commit-chain-len "$FIRE_COMMIT_CHAIN_LEN"
  --save-llm-prompts
)

# ---------------------------------------------------------------------------
# 模式 1：No WM — 直接 plan（无前瞻）
# ---------------------------------------------------------------------------
run_none() {
  log "=== [1/5] No WM (direct plan, no lookahead) ==="
  local outdir="$LOG_BASE/mode_1_none"
  python3 -W ignore -c "
import os, sys
sys.path.insert(0, '$(pwd)')
from mindstudio.subgoal_montezuma import run as _r
sys.exit(_r.main())
" \
    "${BASE_ARGS[@]}" \
    --log-dir "$outdir" \
    2>&1 | tee "$LOG_BASE/mode_1_none.log" || true
  log "  → 结果写入 $outdir"
}

# ---------------------------------------------------------------------------
# 模式 2：Real state WM — ALE 快照前瞻
# ---------------------------------------------------------------------------
run_real() {
  log "=== [2/5] Real state WM (ALE snapshot lookahead) ==="
  local outdir="$LOG_BASE/mode_2_real"
  python3 -W ignore -c "
import os, sys
sys.path.insert(0, '$(pwd)')
from mindstudio.subgoal_montezuma import run as _r
sys.exit(_r.main())
" \
    "${BASE_ARGS[@]}" \
    --lookahead-mode real \
    --save-wm-preview-frames \
    --log-dir "$outdir" \
    2>&1 | tee "$LOG_BASE/mode_2_real.log" || true
  log "  → 结果写入 $outdir"
}

# ---------------------------------------------------------------------------
# 模式 3：MindStudio WM — exec_py 沙箱
# ---------------------------------------------------------------------------
run_mindstudio_wm() {
  log "=== [3/5] MindStudio WM (exec_py: $WM_PY_PATH) ==="
  if [ ! -f "$WM_PY_PATH" ]; then
    log "  [SKIP] 未找到 selected WM（先跑 agent 或设置 WM_PY_PATH / WM_RUN_DIR）"
    return
  fi
  local outdir="$LOG_BASE/mode_3_mindstudio_wm"
  python3 -W ignore -c "
import os, sys
sys.path.insert(0, '$(pwd)')
from mindstudio.subgoal_montezuma import run as _r
sys.exit(_r.main())
" \
    "${BASE_ARGS[@]}" \
    --lookahead-mode wm \
    --wm-backend exec_py \
    --wm-path "$WM_PY_PATH" \
    --wm-lookahead-source current_real_state \
    --log-dir "$outdir" \
    2>&1 | tee "$LOG_BASE/mode_3_mindstudio_wm.log" || true
  log "  → 结果写入 $outdir"
}

# ---------------------------------------------------------------------------
# 模式 4：PoE WM — PoEWorld checkpoint
# ---------------------------------------------------------------------------
run_poe_wm() {
  log "=== [4/5] PoE WM (poe checkpoint: $POE_CK_DIR) ==="
  if [ ! -d "$POE_CK_DIR" ]; then
    log "  [SKIP] POE_CK_DIR 不存在: $POE_CK_DIR  （请设置 POE_CK_DIR 环境变量）"
    return
  fi
  init_poeworld_python || true
  local outdir="$LOG_BASE/mode_4_poe_wm"
  run_poe_wm_python -W ignore -c "
import os, sys
sys.path.insert(0, '$(pwd)')
from mindstudio.subgoal_montezuma import run as _r
sys.exit(_r.main())
" \
    "${BASE_ARGS[@]}" \
    --lookahead-mode wm \
    --wm-backend poe \
    --poe-root "$POE_ROOT" \
    --poe-checkpoint-dir "$POE_CK_DIR" \
    --poe-obs-dataset-key "$POE_KEY" \
    --log-dir "$outdir" \
    2>&1 | tee "$LOG_BASE/mode_4_poe_wm.log" || true
  log "  → 结果写入 $outdir"
}

# ---------------------------------------------------------------------------
# 模式 5：LLM as WM — LLM 预测下一帧
# ---------------------------------------------------------------------------
run_llm_wm() {
  log "=== [5/5] LLM as WM (llm: $WM_MODEL) ==="
  local outdir="$LOG_BASE/mode_5_llm_wm"
  python3 -W ignore scripts/run_wm_llm_wm_plan_skiing.py \
    "${BASE_ARGS[@]}" \
    --llm-wm-model "$WM_MODEL" \
    --log-dir "$outdir" \
    2>&1 | tee "$LOG_BASE/mode_5_llm_wm.log" || true
  log "  → 结果写入 $outdir"
}

# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
log "Skiing WM 对比实验"
log "  Planner model : $PLANNER_MODEL"
log "  WM model      : $WM_MODEL"
log "  Max steps     : $MAX_STEPS  |  Seed: $SEED  |  Language: $LANGUAGE"
log "  K hold len    : $FIRE_COMMIT_CHAIN_LEN (Skiing 默认 16)"
log "  Modes         : $MODES"
log "  Log base      : $LOG_BASE"
echo

for mode in $MODES; do
  case "$mode" in
    none)           run_none ;;
    real)           run_real ;;
    mindstudio_wm)  run_mindstudio_wm ;;
    poe_wm)         run_poe_wm ;;
    llm_wm)         run_llm_wm ;;
    *) log "[WARN] 未知模式: $mode，跳过" ;;
  esac
  echo
done

log "=== 全部模式完成 ==="
log "结果目录: $(realpath "$LOG_BASE")"
log ""
log "查看各模式最终 JSON："
for d in "$LOG_BASE"/mode_*/; do
  jf=$(ls "$d"*.json 2>/dev/null | head -1 || true)
  [ -n "$jf" ] && echo "  $jf"
done
