"""Resolve MindStudio agent run ``artifacts/wm/selected.py`` for exec_py planning."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from mindstudio.subgoal_montezuma._bootstrap import repo_root
from mindstudio.subgoal_montezuma.game_metrics import is_montezuma_game, normalize_game_key

_RUN_ID_RE = re.compile(r"^\d{8}_\d{6}_[0-9a-f]+$", re.I)


def experiment_game_slug(game: str) -> str:
    gk = normalize_game_key(game)
    if is_montezuma_game(gk):
        return "montezumarevenge"
    return gk


def list_predefined_experiment_dirs(
    game: str,
    *,
    root: Optional[str] = None,
    version: Optional[str] = None,
) -> List[str]:
    """``experiments/mindstudio/{game}_v{N}_predefined``，按 N 降序。"""
    base = os.path.join(root or repo_root(), "experiments", "mindstudio")
    if not os.path.isdir(base):
        return []
    slug = experiment_game_slug(game)
    ver_filter = None
    if version:
        m = re.search(r"v?(\d+)", str(version), re.I)
        ver_filter = int(m.group(1)) if m else None
    found: List[Tuple[int, str]] = []
    pat = re.compile(rf"^{re.escape(slug)}_v(\d+)_predefined$", re.I)
    for name in os.listdir(base):
        m = pat.match(name)
        if not m:
            continue
        vn = int(m.group(1))
        if ver_filter is not None and vn != ver_filter:
            continue
        path = os.path.join(base, name)
        if os.path.isdir(path):
            found.append((vn, path))
    found.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in found]


def _run_sort_key(name: str, full_path: str) -> Tuple[int, float, str]:
    if _RUN_ID_RE.match(name):
        return (1, os.path.getmtime(full_path), name)
    return (0, os.path.getmtime(full_path), name)


def list_run_dirs(experiment_dir: str) -> List[str]:
    runs_root = os.path.join(experiment_dir, "runs")
    if not os.path.isdir(runs_root):
        return []
    names = [n for n in os.listdir(runs_root) if os.path.isdir(os.path.join(runs_root, n))]
    names.sort(
        key=lambda n: _run_sort_key(n, os.path.join(runs_root, n)),
        reverse=True,
    )
    return [os.path.join(runs_root, n) for n in names]


def _branch_wm_candidates(wm_dir: str, branch: str) -> List[str]:
    """selection.json 的 best 分支名 → 可能文件名（patch/refine 优先）。"""
    b = str(branch or "").strip()
    if not b:
        return []
    return [
        os.path.join(wm_dir, "selected.py"),
        os.path.join(wm_dir, f"{b}_refined_iter2.py"),
        os.path.join(wm_dir, f"{b}_refined_iter1.py"),
        os.path.join(wm_dir, f"{b}_refined_iter0.py"),
        os.path.join(wm_dir, f"{b}_refined.py"),
        os.path.join(wm_dir, f"{b}_patched.py"),
        os.path.join(wm_dir, f"{b}.py"),
    ]


def resolve_wm_py_in_run_dir(run_dir: str) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    优先 ``artifacts/wm/selected.py``（agent patch 后带 render_wm_png 的版本），
    否则读 ``data/selection.json`` 的 ``best`` 字段。
    """
    meta: Dict[str, Any] = {"run_dir": os.path.abspath(run_dir)}
    wm_dir = os.path.join(run_dir, "artifacts", "wm")
    selected = os.path.join(wm_dir, "selected.py")
    if os.path.isfile(selected):
        meta["source"] = "artifacts/wm/selected.py"
        return os.path.abspath(selected), meta

    sel_json = os.path.join(run_dir, "data", "selection.json")
    branch = ""
    if os.path.isfile(sel_json):
        try:
            with open(sel_json, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                branch = str(data.get("best") or "")
                meta["selection_best"] = branch
        except Exception as ex:
            meta["selection_json_error"] = str(ex)

    for cand in _branch_wm_candidates(wm_dir, branch):
        if os.path.isfile(cand):
            meta["source"] = os.path.relpath(cand, run_dir)
            return os.path.abspath(cand), meta

    meta["error"] = "no selected.py or branch wm file in run"
    return None, meta


def resolve_latest_selected_wm_path(
    game: str,
    *,
    root: Optional[str] = None,
    run_dir: Optional[str] = None,
    experiment_version: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    解析用于 plan 的 WM .py 绝对路径。

    - ``run_dir`` 显式指定时只查该 run；
    - 否则在 ``experiments/mindstudio/{game}_v*_predefined/runs/*`` 中取最新含 selected 的 run。
    """
    info: Dict[str, Any] = {"game": normalize_game_key(game)}

    if run_dir:
        run_dir = os.path.abspath(run_dir)
        path, sub = resolve_wm_py_in_run_dir(run_dir)
        info.update(sub)
        return path, info

    for exp_dir in list_predefined_experiment_dirs(
        game, root=root, version=experiment_version
    ):
        info["experiment_dir"] = exp_dir
        for rd in list_run_dirs(exp_dir):
            path, sub = resolve_wm_py_in_run_dir(rd)
            if path:
                info.update(sub)
                info["resolved_run_id"] = os.path.basename(rd)
                return path, info
        info.setdefault("skipped_experiment_dirs", []).append(exp_dir)

    info["error"] = "no run with artifacts/wm/selected.py found"
    return None, info
