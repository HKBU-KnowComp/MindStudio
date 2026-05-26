"""Montezuma subgoal planner + WM/REAL 一步前瞻的可复用逻辑与 CLI `main()`。"""

from ._bootstrap import ensure_repo_scripts_on_syspath

ensure_repo_scripts_on_syspath()

from .run import main

__all__ = ["main"]
