#!/usr/bin/env bash
# =============================================================================
# Step 2b：随机动作 session → WM 生成（Montezuma 试点）
#
# 与 2a（predefined + compact）对照，验证 pipeline 在 random 采集数据上同样有效。
# 实验目录：experiments/mindstudio/montezumarevenge_{VERSION}_random/
#
# 用法：
#   bash scripts/run_step2b_montezuma_random_wm.sh
#   LLM_MODEL=deepseek-ai/DeepSeek-V4-Flash VERSION=v6 bash scripts/run_step2b_montezuma_random_wm.sh
#   SKIP_COLLECT=1 bash scripts/run_step2b_montezuma_random_wm.sh   # 已有 random session 时跳过采集
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

GAME="montezumarevenge"
VERSION="${VERSION:-v6}"
LEVEL="${LEVEL:-default}"
MODEL="${LLM_MODEL:-deepseek-ai/DeepSeek-V4-Flash}"
COLLECT_STEPS="${COLLECT_STEPS:-924}"   # 与 predefined session 步数对齐，便于对比
SKIP_COLLECT="${SKIP_COLLECT:-0}"

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y%m%d_%H%M%S')"
LOG_FILE="${LOG_DIR}/step2b_${GAME}_random_${VERSION}_${TS}.log"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

log "=== Step 2b: ${GAME} random WM (version=${VERSION}, model=${MODEL}) ==="
log "实验目录: experiments/mindstudio/${GAME}_${VERSION}_random/"
log "日志: ${LOG_FILE}"

if [[ "$SKIP_COLLECT" != "1" ]]; then
  log "--- 采集 random session（${COLLECT_STEPS} 步）---"
  python3 -W ignore scripts/collect_sessions.py \
    --game "$GAME" \
    --action-policy random \
    --steps "$COLLECT_STEPS" \
    --num-sessions 1 \
    --dataset random_sessions \
    --level "$LEVEL" \
    2>&1 | tee -a "$LOG_FILE"
  log "[done] random session → games/${GAME}/datasets/random_sessions/${LEVEL}/"
else
  log "[skip] SKIP_COLLECT=1，使用已有 random_sessions"
fi

log "--- WM 生成（compact 经验 + random 数据）---"
python3 -W ignore scripts/run_mindstudio_montezumarevenge.py \
  --agent \
  --data-source random \
  --level "$LEVEL" \
  --version "$VERSION" \
  --wm-experience-format compact \
  --wm-patch \
  --prompt-language en \
  --holdout-source random1000 \
  --llm-model "$MODEL" \
  2>&1 | tee -a "$LOG_FILE"

log "=== Step 2b 完成 ==="
log "下一步评估："
log "  python3 scripts/eval_wm_runs_report.py \\"
log "    experiments/mindstudio/${GAME}_${VERSION}_random/runs \\"
log "    --game ${GAME} --holdout-path games/${GAME}/datasets/random1000_sessions/${LEVEL}/last_session.json"
