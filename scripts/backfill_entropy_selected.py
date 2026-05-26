#!/usr/bin/env python3
"""从已有 run 的 debug_generate_wm_exp_input.json 回填 entropy_selected.json。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_debug_exp(run_dir: str) -> Optional[Dict[str, Any]]:
    for name in ("debug_generate_wm_exp_input.json", "debug_generate_wm_all_input.json"):
        path = os.path.join(run_dir, "data", name)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows = (data.get("payload") or {}).get("dynamic_records")
        if isinstance(rows, list) and rows:
            return {"path": path, "rows": rows, "used_rows": data.get("used_rows")}
    return None


def _session_from_trace(run_dir: str) -> Optional[str]:
    from mindstudio.agent.entropy_selection_store import _parse_session_path_from_trace

    return _parse_session_path_from_trace(os.path.join(run_dir, "trace.jsonl"))


def _game_level_from_trace(run_dir: str) -> tuple[Optional[str], str]:
    trace = os.path.join(run_dir, "trace.jsonl")
    if not os.path.isfile(trace):
        return None, "default"
    try:
        with open(trace, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line.strip())
                if rec.get("kind") != "run_start":
                    continue
                cfg = (rec.get("payload") or {}).get("config") or {}
                return cfg.get("game"), str(cfg.get("level") or "default")
    except (OSError, json.JSONDecodeError):
        pass
    return None, "default"


def backfill_run(run_dir: str, *, dry_run: bool = False) -> bool:
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    from mindstudio.agent.entropy_selection_store import (
        build_entropy_selected_payload,
        game_entropy_selected_path,
        save_entropy_selected,
    )

    run_dir = os.path.abspath(run_dir)
    dbg = _load_debug_exp(run_dir)
    if not dbg:
        print(f"[skip] no debug exp/all input: {run_dir}", file=sys.stderr)
        return False

    out_path = os.path.join(run_dir, "data", "entropy_selected.json")
    if os.path.isfile(out_path):
        print(f"[skip] already exists: {out_path}", file=sys.stderr)
        return False

    game, level = _game_level_from_trace(run_dir)
    if not game:
        print(f"[skip] cannot resolve game from trace: {run_dir}", file=sys.stderr)
        return False

    session_path = _session_from_trace(run_dir)
    if not session_path:
        print(f"[skip] cannot resolve session_path from trace: {run_dir}", file=sys.stderr)
        return False

    rows: List[Dict[str, Any]] = dbg["rows"]
    run_id = os.path.basename(run_dir)
    payload = build_entropy_selected_payload(
        game=str(game),
        level=level,
        session_path=session_path,
        run_id=run_id,
        total_transitions=len(rows),
        wm_experience_json_max_chars=0,
        sampled_rows=rows,
        source="backfill_from_debug_exp_input",
    )

    game_dir = os.path.join(root, "games", game)
    game_path = game_entropy_selected_path(game_dir, level, session_path)

    if dry_run:
        print(f"[dry-run] would write {out_path} ({len(rows)} steps) and {game_path}")
        return True

    save_entropy_selected(
        payload,
        run_data_dir=os.path.join(run_dir, "data"),
        game_dataset_path=game_path,
    )
    print(f"[ok] {run_id}: {len(rows)} steps -> {out_path}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="回填 entropy_selected.json（从 debug_generate_wm_exp_input.json）")
    parser.add_argument("runs_path", help=".../runs 或单个 run 目录")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    p = os.path.abspath(args.runs_path)
    run_dirs: List[str] = []
    if os.path.isfile(os.path.join(p, "data", "transitions.jsonl")):
        run_dirs = [p]
    elif os.path.isdir(p):
        for name in sorted(os.listdir(p)):
            rd = os.path.join(p, name)
            if os.path.isfile(os.path.join(rd, "data", "transitions.jsonl")):
                run_dirs.append(rd)

    if not run_dirs:
        print(f"[error] no runs under {p}", file=sys.stderr)
        return 2

    n = sum(1 for rd in run_dirs if backfill_run(rd, dry_run=args.dry_run))
    print(f"done: {n}/{len(run_dirs)} runs backfilled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
