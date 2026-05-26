#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Montezuma WM planning/execution variant that builds each WM lookahead from the
current REAL object state instead of replaying the full action history.
"""
from __future__ import annotations

import os
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
_repo_root = os.path.dirname(_script_dir)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from scripts import run_wm_plan_execute_montezuma as base


def main() -> int:
    if "--wm-lookahead-source" not in sys.argv:
        sys.argv.extend(["--wm-lookahead-source", "current_real_state"])
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
