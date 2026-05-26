from __future__ import annotations

import sys
from pathlib import Path


def repo_root() -> str:
    """仓库根：<repo>/ ，含 mindstudio/ 与 scripts/。"""
    return str(Path(__file__).resolve().parent.parent.parent)


def scripts_directory() -> str:
    return str(Path(repo_root()) / "scripts")


def ensure_repo_scripts_on_syspath() -> None:
    for p in (repo_root(), scripts_directory()):
        if p not in sys.path:
            sys.path.insert(0, p)
