#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Montezuma 子目标 planner 快捷入口：`python scripts/run.py …` 等价于 ``run_wm_plan_subgoal_execute_montezuma.py``。"""
from __future__ import annotations

import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
for _path in (_repo_root, _script_dir):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from mindstudio.subgoal_montezuma import main


if __name__ == "__main__":
    raise SystemExit(main())
