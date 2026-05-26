#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Assault planning variant: LLM as World Model.

对每个候选动作，向 LLM 发送「当前状态 + 动作 → 预测下一帧」请求，
将预测结果作为候选分支表，再由 planner LLM 基于分支表选动作。

快捷用法：
  python scripts/run_wm_llm_wm_plan_assault.py \\
    --llm-model "Qwen/Qwen3-Max-Thinking" \\
    [--llm-wm-model "Qwen/Qwen3-Max"]  # WM 预测可用更小/更快的模型

等价于在 subgoal_montezuma 中加上：
  --game assault --lookahead-mode wm --wm-backend llm
"""
from __future__ import annotations

import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from mindstudio.subgoal_montezuma import run as _base


def main() -> int:
    if "--game" not in sys.argv:
        sys.argv.extend(["--game", "assault"])
    if "--lookahead-mode" not in sys.argv:
        sys.argv.extend(["--lookahead-mode", "wm"])
    if "--wm-backend" not in sys.argv:
        sys.argv.extend(["--wm-backend", "llm"])
    return _base.main()


if __name__ == "__main__":
    raise SystemExit(main())
