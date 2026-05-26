#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ -z "${DEEPINFRA_API_KEY:-}" ]]; then
  echo "[ERROR] DEEPINFRA_API_KEY not set" >&2
  exit 1
fi

WM="${WM_PY_PATH:-/data/ydongbl/mind-studio/mindstudio/experiments/mindstudio/alien_v5_momentum_exp/runs/20260524_171637_c2507e05/artifacts/wm/selected.py}"
if [[ ! -f "$WM" ]]; then
  echo "[ERROR] WM not found: $WM" >&2
  exit 1
fi

TS="$(date '+%Y%m%d_%H%M%S')"
ROOT="planning_exec_logs/alien_momentum_exp_crossplanner_${TS}"
mkdir -p "$ROOT"
echo "$ROOT" > /tmp/alien_momentum_crossplanner_root.txt

run_one() {
  local model="$1" slug="$2"
  local out="$ROOT/${slug}"
  mkdir -p "$out"
  echo "[start] $slug model=$model"
  python3 -W ignore -c "import sys; sys.path.insert(0, '.'); from mindstudio.subgoal_montezuma import run as _r; sys.exit(_r.main())" \
    --game alien --max-real-steps 300 --seed 0 --language en \
    --llm-model "$model" \
    --lookahead-mode wm --wm-backend exec_py --wm-path "$WM" \
    --wm-lookahead-source current_real_state \
    --compared-to-real --wm-real-branch-compare \
    --save-llm-prompts --log-dir "$out" \
    > "$out/run.log" 2>&1
  local ec=$?
  echo "$ec $slug" >> "$ROOT/status.txt"
  echo "[done] $slug exit=$ec"
}

export WM ROOT
export -f run_one

run_one "deepseek-ai/DeepSeek-V4-Flash" "DeepSeek-V4-Flash" &
run_one "meta-llama/Llama-4-Scout-17B-16E-Instruct" "Llama-4-Scout-17B-16E-Instruct" &
run_one "anthropic/claude-4-sonnet" "claude-4-sonnet" &
run_one "google/gemini-2.5-flash" "gemini-2.5-flash" &
wait

echo "ROOT=$ROOT"
cat "$ROOT/status.txt" 2>/dev/null || true
