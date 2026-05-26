#!/usr/bin/env python3
"""Print absolute path to latest (or specified) run ``artifacts/wm/selected.py`` for planning."""
from __future__ import annotations

import argparse
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from mindstudio.subgoal_montezuma.wm_run_resolver import resolve_latest_selected_wm_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", required=True, help="assault | alien | skiing | montezuma …")
    p.add_argument(
        "--run-dir",
        default=os.environ.get("WM_RUN_DIR", "").strip() or None,
        help="固定某一 run 目录（默认扫最新 predefined 实验）",
    )
    p.add_argument(
        "--experiment-version",
        default=os.environ.get("WM_EXPERIMENT_VERSION", "").strip() or None,
        help="只在该版本实验目录下查找，如 v3",
    )
    p.add_argument("--quiet-meta", action="store_true", help="仅打印路径，元数据写到 stderr")
    args = p.parse_args()

    path, meta = resolve_latest_selected_wm_path(
        args.game,
        root=_REPO,
        run_dir=args.run_dir,
        experiment_version=args.experiment_version,
    )
    if not args.quiet_meta:
        for k, v in meta.items():
            print(f"[resolve_wm] {k}={v}", file=sys.stderr)
    if not path:
        print(meta.get("error", "not found"), file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
