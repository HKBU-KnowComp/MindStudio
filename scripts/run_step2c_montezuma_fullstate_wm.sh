#!/usr/bin/env bash
# =============================================================================
# Step 2c：predefined session + 完整 state/action/next_state 经验（无 changed_objects 压缩）
#
# 与 2a 使用同一 predefined session，但喂给 LLM 的是 collect 原始逐步状态；
# 按上下文窗口取从 t=0 开始的连续前缀（步数通常远少于 compact+熵选）。
#
# 实验目录：experiments/mindstudio/montezumarevenge_{VERSION}_predefined_full/
#
# 用法：
#   bash scripts/run_step2c_montezuma_fullstate_wm.sh
#   LLM_MODEL=deepseek-ai/DeepSeek-V4-Flash VERSION=v6 bash scripts/run_step2c_montezuma_fullstate_wm.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

GAME="montezumarevenge"
VERSION="${VERSION:-v6}"
LEVEL="${LEVEL:-default}"
MODEL="${LLM_MODEL:-deepseek-ai/DeepSeek-V4-Flash}"

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/step2c_${GAME}_predefined_full_${VERSION}_${TS}.log"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "=== Step 2c: ${GAME} predefined + full-state WM (version=${VERSION}, model=${MODEL}) ==="
log "实验目录: experiments/mindstudio/${GAME}_${VERSION}_predefined_full/"
log "经验格式: 完整 state → action → next_state（连续前缀，无 changed_objects 压缩）"
log "日志: ${LOG_FILE}"

log "--- WM 生成（full 经验 + predefined 数据）---"
python3 -W ignore scripts/run_mindstudio_montezumarevenge.py \
  --agent \
  --data-source predefined \
  --level "$LEVEL" \
  --version "$VERSION" \
  --wm-experience-format full \
  --wm-patch \
  --prompt-language en \
  --holdout-source random1000 \
  --llm-model "$MODEL" \
  2>&1 | tee -a "$LOG_FILE"

log "=== Step 2c 完成 ==="
log "下一步评估："
log "  python3 scripts/eval_wm_runs_report.py \\"
log "    experiments/mindstudio/${GAME}_${VERSION}_predefined_full/runs \\"
log "    --game ${GAME} --holdout-path games/${GAME}/datasets/random1000_sessions/${LEVEL}/last_session.json"
