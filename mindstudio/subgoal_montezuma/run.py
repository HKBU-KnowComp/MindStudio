"""Montezuma 子目标 WM/REAL planner — 薄入口。

流程：load_run_config → setup_run_session → run_planner_loop → finalize_run
"""
from __future__ import annotations

from mindstudio.subgoal_montezuma.cli import load_run_config
from mindstudio.subgoal_montezuma.planner_loop import run_planner_loop
from mindstudio.subgoal_montezuma.run_finalize import finalize_run
from mindstudio.subgoal_montezuma.session_setup import setup_run_session


def main() -> int:
    cfg, cfg_err = load_run_config()
    if cfg_err is not None:
        return cfg_err

    session, setup_err = setup_run_session(cfg)
    if setup_err is not None:
        return setup_err
    assert session is not None

    run_planner_loop(session)
    return finalize_run(session)


if __name__ == "__main__":
    raise SystemExit(main())
