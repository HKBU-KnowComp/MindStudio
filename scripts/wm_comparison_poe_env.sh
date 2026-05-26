#!/usr/bin/env bash
# PoE WM 模式（mode_4）专用：在 conda poeworld 环境中运行 Python。
# 由 run_*_wm_comparison.sh source；也可单独测试：
#   source scripts/wm_comparison_poe_env.sh && init_poeworld_python && run_poe_wm_python -V

POE_CONDA_ENV="${POE_CONDA_ENV:-poeworld}"

_POE_WM_PYTHON=(python3)

init_poeworld_python() {
  _POE_WM_PYTHON=(python3)
  if ! command -v conda >/dev/null 2>&1; then
    echo "[$(date '+%H:%M:%S')] [WARN] 未找到 conda；PoE 模式使用当前 python3（可能缺 tiktoken/torch）" >&2
    return 1
  fi
  if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -qx "$POE_CONDA_ENV"; then
    _POE_WM_PYTHON=(conda run -n "$POE_CONDA_ENV" --no-capture-output python)
    echo "[$(date '+%H:%M:%S')] [PoE] 使用 conda 环境: $POE_CONDA_ENV" >&2
    return 0
  fi
  echo "[$(date '+%H:%M:%S')] [WARN] conda 环境不存在: $POE_CONDA_ENV；PoE 模式使用当前 python3" >&2
  echo "[$(date '+%H:%M:%S')] [hint] 请先: conda create -n poeworld python=3.10 && conda activate poeworld && pip install -r requirements-poeworld.txt tiktoken torch" >&2
  return 1
}

run_poe_wm_python() {
  "${_POE_WM_PYTHON[@]}" "$@"
}
