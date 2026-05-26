#!/usr/bin/env bash
# =============================================================================
# 全流程 benchmark：random holdout 采集 → 多模型 WM 生成 → 评估报告
# 用法：bash scripts/run_all_games_benchmark.sh [VERSION] [STEP]
#   VERSION  实验版本号，默认 v3
#   STEP     要执行的步骤：1a | 1b | 2 | 3 | 4 | 5 | 6 | 8 | all（默认 all）
#            1a   = 仅采集 random holdout
#            1b  = 仅采集 predefined 数据
#            2   = 2a：WM 生成 predefined + compact（默认）
#            2a  = 同 2
#            2b  = WM 生成 random + compact
#            2c  = WM 生成 predefined + full state
#            3   = 单步 WM 评估报告
#            4   = 预生成 REAL K 帧 branch lookahead 缓存（step 5/6/8 复用）
#            5   = MindStudio WM offline planning NSP（chosen + branch，无 LLM planner）
#            6   = PoE World offline planning NSP（已有 checkpoint，limit=50）
#            8   = LLM-as-WM offline planning NSP（Qwen Coder，limit=50）
#            all = 全部步骤
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${1:-v6}"
STEP="${2:-all}"
OFFLINE_NSP_LIMIT="${OFFLINE_NSP_LIMIT:-50}"
LLM_WM_MODEL="${LLM_WM_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo}"
POE_ROOT="${POE_WORLD_ROOT:-/data/ydongbl/poe-world}"

GAMES=(alien assault skiing montezumarevenge)

MODELS=(
  #"deepseek-ai/DeepSeek-V4-Flash"
  #"Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo"
  "Qwen/Qwen3-Max-Thinking"
  #"meta-llama/Llama-4-Scout-17B-16E-Instruct"
  #"google/gemini-2.5-flash"
  #"anthropic/claude-4-sonnet"
  #"deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
)

log() { echo "[$(date '+%H:%M:%S')] $*"; }
mkdir -p logs

_run_step2() {
  local mode="$1"
  STEP2_MODELS=""
  for _m in "${MODELS[@]}"; do
    STEP2_MODELS+="${_m}"$'\n'
  done
  export STEP2_MODELS
  bash scripts/run_wm_step2.sh "$mode" "$VERSION"
}

# ---------------------------------------------------------------------------
# 步骤 1：采集 random 1000 步 holdout（每个游戏只跑一次）
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "1a" ]]; then
log "=== 步骤 1：采集 random holdout 数据 ==="
for game in "${GAMES[@]}"; do
  log "  采集 ${game} random 1000 步..."
  python3 -W ignore scripts/collect_sessions.py \
    --game "$game" \
    --action-policy random \
    --steps 1000 \
    --num-sessions 1 \
    --dataset random1000_sessions \
    --save-images \
    --level default
  log "  [done] ${game} holdout"
done
fi

# 所有游戏使用 predefined 动作序列采集
if [[ "$STEP" == "all" || "$STEP" == "1b" ]]; then
log "=== 步骤 1b：采集 predefined 数据（所有游戏）==="

declare -A PREDEFINED_SEQUENCE_NAME=(
  [alien]="alien_actions_basic2"
  [assault]="assault_actions_basic2"
  [skiing]="skiing_actions_basic2"
  [montezumarevenge]="montezuma_actions_basic17"
)
# 动作序列文件名中 montezumarevenge 对应 montezuma
declare -A PREDEFINED_SEQUENCE_FILE_STEM=(
  [alien]="alien"
  [assault]="assault"
  [skiing]="skiing"
  [montezumarevenge]="montezuma"
)

for game in "${GAMES[@]}"; do
  log "  采集 ${game} predefined 数据..."
  stem="${PREDEFINED_SEQUENCE_FILE_STEM[$game]}"
  python3 -W ignore scripts/collect_sessions.py \
    --game "$game" \
    --action-policy predefined \
    --dataset predefined_sessions \
    --sequence-file "games/action_lists/actions_list_${stem}.py" \
    --sequence-name "${PREDEFINED_SEQUENCE_NAME[$game]}" \
    --save-images \
    --level default
  log "  [done] ${game} predefined 数据"
done
fi

# ---------------------------------------------------------------------------
# 步骤 2a/2b/2c：各模型 × 各游戏 → WM 生成
#   2a (2)  predefined + compact  →  {game}_{VERSION}_predefined
#   2b       random + compact      →  {game}_{VERSION}_random
#   2c       predefined + full      →  {game}_{VERSION}_predefined_full
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "2" || "$STEP" == "2a" ]]; then
  _run_step2 2a
fi

if [[ "$STEP" == "2b" ]]; then
  _run_step2 2b
fi

if [[ "$STEP" == "2c" ]]; then
  _run_step2 2c
fi

# ---------------------------------------------------------------------------
# 步骤 3：生成评估报告（默认 2a 目录；2b/2c 需单独指定 runs_dir）
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "3" ]]; then
log "=== 步骤 3：生成评估报告 ==="
mkdir -p logs
for game in "${GAMES[@]}"; do
  runs_dir="experiments/mindstudio/${game}_${VERSION}_predefined/runs"
  holdout_path="games/${game}/datasets/random1000_sessions/default/last_session.json"
  if [ ! -f "$holdout_path" ]; then
    # fallback: 取 random1000 下最新 session json
    holdout_path=$(python3 - <<PY
import os, sys
sys.path.insert(0, ".")
from scripts.dataset_resolve import resolve_dataset_paths
p, _ = resolve_dataset_paths(f"games/${game}", "random1000", "default", use_frames=False)
print(p)
PY
)
  fi
  if [ ! -d "$runs_dir" ]; then
    log "  [skip] ${runs_dir} 不存在"
    continue
  fi
  log "  生成 ${game} 报告..."
  python3 scripts/eval_wm_runs_report.py \
    "$runs_dir" \
    --holdout-path "$holdout_path" \
    --game "$game"
  log "  [done] ${game} 报告已保存到 experiments/mindstudio/${game}_${VERSION}_predefined/wm_eval_reports/"
done
fi

# ---------------------------------------------------------------------------
# 步骤 4：预生成 REAL branch lookahead 缓存（montezuma 200 步，其余 100 步；predefined + random1000）
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "4" ]]; then
log "=== 步骤 4：生成 REAL lookahead 缓存 ==="
python3 -W ignore scripts/generate_real_lookahead_cache.py \
  || log "  [WARN] REAL lookahead 缓存生成失败"
log "  [done] 缓存目录 games/<game>/datasets/lookahead_cache_real/"
fi

# ---------------------------------------------------------------------------
# 步骤 5：offline planning NSP（chosen-action + branch，K 与 online 一致，无 LLM planner）
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "5" ]]; then
log "=== 步骤 5：offline planning NSP 报告（chosen + branch exact）==="
for game in "${GAMES[@]}"; do
  runs_dir="experiments/mindstudio/${game}_${VERSION}_predefined/runs"
  if [ ! -d "$runs_dir" ]; then
    log "  [skip] ${runs_dir} 不存在"
    continue
  fi
  log "  评估 ${game} offline NSP..."
  python3 -W ignore scripts/eval_offline_planning_nsp_report.py \
    "$runs_dir" \
    --game "$game" \
    --limit "$OFFLINE_NSP_LIMIT" \
    --use-predefined-cache \
    || log "  [WARN] ${game} offline NSP 失败，继续下一个"
  log "  [done] ${game} 报告已保存到 experiments/mindstudio/${game}_${VERSION}_predefined/offline_planning_nsp_reports/"
done
fi

# ---------------------------------------------------------------------------
# 步骤 6：PoE World offline planning NSP（仅加载已有 checkpoint，limit=50）
# 结果：experiments/mindstudio/poeworld_${VERSION}/offline_planning_nsp_reports/poe-offline-nsp.{json,md}
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "6" ]]; then
log "=== 步骤 6：PoE World offline planning NSP（limit=${OFFLINE_NSP_LIMIT}，不重新训练）==="
# shellcheck source=scripts/wm_comparison_poe_env.sh
source scripts/wm_comparison_poe_env.sh
init_poeworld_python || log "  [WARN] poeworld conda 未就绪，PoE 可能失败"
run_poe_wm_python -W ignore scripts/eval_offline_planning_nsp_external_report.py \
  --backend poe \
  --version "$VERSION" \
  --limit "$OFFLINE_NSP_LIMIT" \
  --poe-root "$POE_ROOT" \
  2>&1 | tee -a "logs/poeworld_offline_nsp_${VERSION}.log" || \
  log "  [WARN] PoE offline NSP 失败"
log "  [done] 报告: experiments/mindstudio/poeworld_${VERSION}/offline_planning_nsp_reports/poe-offline-nsp.{json,md}"
fi

# ---------------------------------------------------------------------------
# 步骤 8：LLM-as-WM offline planning NSP（Qwen Coder，limit=50）
# 结果：experiments/mindstudio/llmasawm_${VERSION}/offline_planning_nsp_reports/llmasawm-offline-nsp.{json,md}
# ---------------------------------------------------------------------------
if [[ "$STEP" == "all" || "$STEP" == "8" ]]; then
if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  export DEEPINFRA_API_KEY="$(grep -m1 '^export DEEPINFRA_API_KEY=' "$HOME/.bash_history" 2>/dev/null | cut -d= -f2- | tr -d '"' | tr -d "'" || true)"
fi
if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  log "  [WARN] DEEPINFRA_API_KEY 未设置，跳过步骤 8"
else
  log "=== 步骤 8：LLM-as-WM offline planning NSP（${LLM_WM_MODEL}，limit=${OFFLINE_NSP_LIMIT}）==="
  python3 -W ignore scripts/eval_offline_planning_nsp_external_report.py \
    --backend llm_wm \
    --version "$VERSION" \
    --limit "$OFFLINE_NSP_LIMIT" \
    --llm-model "$LLM_WM_MODEL" \
    2>&1 | tee -a "logs/llmasawm_offline_nsp_${VERSION}.log" || \
    log "  [WARN] LLM-as-WM offline NSP 失败"
  log "  [done] 报告: experiments/mindstudio/llmasawm_${VERSION}/offline_planning_nsp_reports/llmasawm-offline-nsp.{json,md}"
fi
fi

log "=== 全部完成 ==="
