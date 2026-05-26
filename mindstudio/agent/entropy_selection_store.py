"""
持久化 WM 生成时喂给 LLM 的信息熵筛选结果，供后续 eval 复用同一批 timesteps。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def session_folder_name(session_path: str) -> str:
    """.../session_20260519_185804_000/session_xxx.json -> session_20260519_185804_000"""
    p = os.path.abspath(session_path)
    return os.path.basename(os.path.dirname(p)) or os.path.splitext(os.path.basename(p))[0]


def game_entropy_selected_path(game_dir: str, level: str, session_path: str) -> str:
    folder = session_folder_name(session_path)
    return os.path.join(
        game_dir,
        "datasets",
        "entropy_selected_sessions",
        level,
        folder,
        "entropy_selected.json",
    )


def build_entropy_selected_payload(
    *,
    game: str,
    level: str,
    session_path: str,
    run_id: Optional[str],
    total_transitions: int,
    wm_experience_json_max_chars: int,
    sampled_rows: List[Dict[str, Any]],
    source: str = "llm_wm_generation",
) -> Dict[str, Any]:
    timesteps = sorted(
        {int(r["t"]) for r in sampled_rows if isinstance(r.get("t"), int)}
    )
    return {
        "source": source,
        "created_at": _utc_now_iso(),
        "game": game,
        "level": level,
        "session_path": os.path.abspath(session_path),
        "run_id": run_id,
        "selection_method": "_select_high_entropy_rows",
        "budget_type": "wm_experience_json_max_chars",
        "wm_experience_json_max_chars": int(wm_experience_json_max_chars),
        "total_transitions": int(total_transitions),
        "selected_count": len(timesteps),
        "timesteps_chronological": timesteps,
        "dynamic_records": sampled_rows,
    }


def save_entropy_selected(
    payload: Dict[str, Any],
    *,
    run_data_dir: Optional[str] = None,
    game_dataset_path: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """写入 run/data 与 games/.../datasets/entropy_selected_sessions/。"""
    run_path = game_path = None
    text = json.dumps(payload, ensure_ascii=False, indent=2)

    if run_data_dir:
        os.makedirs(run_data_dir, exist_ok=True)
        run_path = os.path.join(run_data_dir, "entropy_selected.json")
        with open(run_path, "w", encoding="utf-8") as f:
            f.write(text)

    if game_dataset_path:
        os.makedirs(os.path.dirname(game_dataset_path), exist_ok=True)
        with open(game_dataset_path, "w", encoding="utf-8") as f:
            f.write(text)
        game_path = game_dataset_path

    return run_path, game_path


def load_entropy_selected(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def timesteps_from_entropy_selected(data: Optional[Dict[str, Any]]) -> Set[int]:
    if not data:
        return set()
    ts = data.get("timesteps_chronological")
    if isinstance(ts, list):
        return {int(t) for t in ts if isinstance(t, int) or str(t).isdigit()}
    rows = data.get("dynamic_records")
    if isinstance(rows, list):
        return {int(r["t"]) for r in rows if isinstance(r, dict) and isinstance(r.get("t"), int)}
    return set()


def resolve_run_entropy_selected_paths(run_dir: str) -> List[str]:
    """按优先级返回可能存在的 entropy_selected 文件路径。"""
    run_dir = os.path.abspath(run_dir)
    candidates = [
        os.path.join(run_dir, "data", "entropy_selected.json"),
    ]
    dbg = os.path.join(run_dir, "data", "debug_generate_wm_all_input.json")
    if os.path.isfile(dbg):
        candidates.append(dbg)
    exp_dbg = os.path.join(run_dir, "data", "debug_generate_wm_exp_input.json")
    if os.path.isfile(exp_dbg):
        candidates.append(exp_dbg)
    return candidates


def load_selected_timesteps_for_run(
    run_dir: str,
    *,
    game_dir: Optional[str] = None,
    level: str = "default",
) -> Tuple[Set[int], str]:
    """
    加载 run 用于 eval 的熵选 timesteps。
    返回 (timesteps, source_description)。
    """
    for path in resolve_run_entropy_selected_paths(run_dir):
        if path.endswith("entropy_selected.json"):
            data = load_entropy_selected(path)
            ts = timesteps_from_entropy_selected(data)
            if ts:
                return ts, path

        if path.endswith("debug_generate_wm_all_input.json") or path.endswith(
            "debug_generate_wm_exp_input.json"
        ):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            rows = data.get("payload", {}).get("dynamic_records")
            if isinstance(rows, list):
                ts = {int(r["t"]) for r in rows if isinstance(r, dict) and isinstance(r.get("t"), int)}
                if ts:
                    return ts, path

    if game_dir:
        trace_path = os.path.join(run_dir, "trace.jsonl")
        session_path = _parse_session_path_from_trace(trace_path)
        if session_path:
            gp = game_entropy_selected_path(game_dir, level, session_path)
            data = load_entropy_selected(gp)
            ts = timesteps_from_entropy_selected(data)
            if ts:
                return ts, gp

    return set(), ""


def _parse_session_path_from_trace(trace_path: str) -> Optional[str]:
    if not os.path.isfile(trace_path):
        return None
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("kind") != "run_start":
                    continue
                cfg = (rec.get("payload") or {}).get("config") or {}
                sp = cfg.get("session_path")
                if sp and os.path.isfile(str(sp)):
                    return str(sp)
    except (OSError, json.JSONDecodeError):
        return None
    return None
