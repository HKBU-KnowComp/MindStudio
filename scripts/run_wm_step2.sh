#!/usr/bin/env bash
# =============================================================================
# Step 2 变体：WM 生成（四游戏 × 多模型）
#
#   2a  predefined + compact  →  {game}_{VERSION}_predefined
#   2b  random + compact      →  {game}_{VERSION}_random
#   2c  predefined + full     →  {game}_{VERSION}_predefined_full
#
# 用法（通常由 run_all_games_benchmark.sh 调用）：
#   bash scripts/run_wm_step2.sh 2a [VERSION]
#   bash scripts/run_wm_step2.sh 2b [VERSION]
#   bash scripts/run_wm_step2.sh 2c [VERSION]
#   bash scripts/run_wm_step2.sh 2d [VERSION]   # predefined + compact, no game setting
#
# 环境变量：MODELS 为空时使用 LLM_MODEL 单模型；SKIP_RANDOM_COLLECT=1 跳过 2b 采集
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:?usage: run_wm_step2.sh 2a|2b|2c|2d [VERSION]}"
VERSION="${2:-v6}"

GAMES=(alien assault skiing montezumarevenge)
if [[ -n "${STEP2_GAMES:-}" ]]; then
  # shellcheck disable=SC2206
  GAMES=(${STEP2_GAMES})
fi

# 与 predefined session 步数对齐（random 采集用）
declare -A TRAIN_STEPS=(
  [alien]=500
  [assault]=600
  [skiing]=500
  [montezumarevenge]=924
)

if [[ -n "${STEP2_MODELS:-}" ]]; then
  MODEL_LIST=()
  while IFS= read -r _m; do
    [[ -n "$_m" ]] && MODEL_LIST+=("$_m")
  done <<< "$STEP2_MODELS"
elif [[ -n "${MODELS:-}" ]]; then
  # shellcheck disable=SC2206
  MODEL_LIST=(${MODELS})
else
  MODEL_LIST=("${LLM_MODEL:-deepseek-ai/DeepSeek-V4-Flash}")
fi

log() { echo "[$(date '+%H:%M:%S')] $*"; }

NO_GAME_SETTING=0

case "$MODE" in
  2a)
    DATA_SOURCE="predefined"
    EXP_FORMAT="compact"
    COLLECT_RANDOM=0
    LABEL="2a predefined+compact"
    ;;
  2b)
    DATA_SOURCE="random"
    EXP_FORMAT="compact"
    COLLECT_RANDOM=1
    LABEL="2b random+compact"
    ;;
  2c)
    DATA_SOURCE="predefined"
    EXP_FORMAT="full"
    COLLECT_RANDOM=0
    LABEL="2c predefined+full"
    NO_GAME_SETTING=0
    ;;
  2d)
    DATA_SOURCE="predefined"
    EXP_FORMAT="compact"
    COLLECT_RANDOM=0
    LABEL="2d predefined+compact-no-game-setting"
    NO_GAME_SETTING=1
    ;;
  *)
    echo "未知 MODE: $MODE（应为 2a | 2b | 2c | 2d）" >&2
    exit 2
    ;;
esac

if [[ "$EXP_FORMAT" == "full" ]]; then
  SUFFIX="${VERSION}_${DATA_SOURCE}_full"
else
  SUFFIX="${VERSION}_${DATA_SOURCE}"
fi
if [[ "${NO_GAME_SETTING:-0}" == "1" ]]; then
  SUFFIX="${SUFFIX}_no_setting"
fi

log "=== Step ${LABEL}（${#MODEL_LIST[@]} 模型 × ${#GAMES[@]} 游戏）==="
log "实验目录后缀: ${SUFFIX}"

for game in "${GAMES[@]}"; do
  if [[ "$COLLECT_RANDOM" == "1" && "${SKIP_RANDOM_COLLECT:-0}" != "1" ]]; then
    steps="${TRAIN_STEPS[$game]}"
    log "  采集 ${game} random session（${steps} 步）..."
    python3 -W ignore scripts/collect_sessions.py \
      --game "$game" \
      --action-policy random \
      --steps "$steps" \
      --num-sessions 1 \
      --dataset random_sessions \
      --level default \
      || log "  [WARN] ${game} random 采集失败，继续"
  fi
done

for model in "${MODEL_LIST[@]}"; do
  model_tag="${model##*/}"
  log "--- 模型：${model_tag} ---"
  for game in "${GAMES[@]}"; do
    log "  ${game} WM (${DATA_SOURCE}, format=${EXP_FORMAT})..."
    extra=()
    if [[ "$EXP_FORMAT" == "full" ]]; then
      extra+=(--wm-experience-format full)
    fi
    if [[ "${NO_GAME_SETTING:-0}" == "1" ]]; then
      extra+=(--no-game-setting)
    fi
    python3 -W ignore "scripts/run_mindstudio_${game}.py" \
      --agent \
      --data-source "$DATA_SOURCE" \
      --level default \
      --version "$VERSION" \
      --wm-patch \
      --prompt-language en \
      --holdout-source random1000 \
      --llm-model "$model" \
      "${extra[@]}" \
      2>&1 | tee -a "logs/${game}_${model_tag}_${SUFFIX}.log" || \
      log "  [WARN] ${game} + ${model_tag} 失败，继续"
  done
done

log "=== Step ${MODE} 完成 → experiments/mindstudio/{game}_${SUFFIX}/ ==="
