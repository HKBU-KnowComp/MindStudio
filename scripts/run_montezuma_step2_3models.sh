#!/usr/bin/env bash
# Montezuma Step 2 消融：2a/2b/2c × 三模型（DeepSeek / Qwen Coder / Qwen Max Thinking）
#
# DeepSeek 三变体已有结果；本脚本补跑 Qwen Coder（2b/2c）与 Qwen Max Thinking（2a/2b/2c）。
#
# 用法：
#   export DEEPINFRA_API_KEY=...
#   bash scripts/run_montezuma_step2_3models.sh          # 只跑缺失项
#   bash scripts/run_montezuma_step2_3models.sh --all    # 强制重跑全部 9 格
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  export DEEPINFRA_API_KEY="$(
    grep -m1 '^export DEEPINFRA_API_KEY=' "$HOME/.bash_history" 2>/dev/null \
      | cut -d= -f2- | tr -d '"' | tr -d "'" || true
  )"
fi
if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY 未设置" >&2
  exit 1
fi

VERSION="${VERSION:-v6}"
FORCE_ALL=0
[[ "${1:-}" == "--all" ]] && FORCE_ALL=1

export STEP2_GAMES=montezumarevenge
export SKIP_RANDOM_COLLECT=1

CODER="Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo"
MAX_THINK="Qwen/Qwen3-Max-Thinking"
DEEPSEEK="deepseek-ai/DeepSeek-V4-Flash"

log() { echo "[$(date '+%H:%M:%S')] $*"; }

_run_one() {
  local mode="$1" model="$2"
  export STEP2_MODELS="${model}"
  log ">>> montezuma ${mode} model=${model}"
  bash scripts/run_wm_step2.sh "$mode" "$VERSION"
}

# 2a: 补 Qwen Max（DeepSeek + Qwen Coder 已有）
if [[ "$FORCE_ALL" == "1" ]]; then
  _run_one 2a "$DEEPSEEK"
  _run_one 2a "$CODER"
fi
_run_one 2a "$MAX_THINK"

# 2b: 补 Qwen Coder + Qwen Max（DeepSeek 已有）
if [[ "$FORCE_ALL" == "1" ]]; then
  _run_one 2b "$DEEPSEEK"
fi
_run_one 2b "$CODER"
_run_one 2b "$MAX_THINK"

# 2c: 补 Qwen Coder + Qwen Max（DeepSeek 已有）
if [[ "$FORCE_ALL" == "1" ]]; then
  _run_one 2c "$DEEPSEEK"
fi
_run_one 2c "$CODER"
_run_one 2c "$MAX_THINK"

log "=== Montezuma 2a/2b/2c 三模型批次完成 ==="
