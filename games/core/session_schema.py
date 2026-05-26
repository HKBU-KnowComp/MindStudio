from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Optional

from .interface import GameId, LevelId, State, StepTransition


SCHEMA_ID = "wm.session.v1"


_COMMON_STATE_KEYS = (
    # grid-style common
    "player",
    "walls",
    "grid_size",
    # sokoban-ish
    "boxes",
    "boxes_meta",
    "targets",
    "targets_color",
    "teleports",
    "conveyors",
    "pass_walls",
    # simple goals/objects
    "goal",
    "exit",
    "coins",
)


def _step_as_legacy_friendly_dict(t: StepTransition) -> Dict[str, Any]:
    """
    为了让旧代码更容易迁移：
    - steps[i]['action'] 仍然存在
    - 把 next_state 的常见字段“扁平化”到 step 顶层（如 player/boxes/targets...）
      这样像 WorldCoder 的 Sokoban 旧解析器只要换读取目录，很多情况下也能直接工作。
    """
    d = asdict(t)
    ns = t.next_state or {}
    for k in _COMMON_STATE_KEYS:
        if k in ns and k not in d:
            d[k] = ns[k]
    # 兼容老字段名 events：以前有人用 string，这里强制 list
    if isinstance(d.get("events"), str):
        d["events"] = [d["events"]]
    return d


def build_session(
    *,
    game: GameId,
    level_id: Optional[LevelId],
    seed: Optional[int],
    init_state: State,
    transitions: List[StepTransition],
    meta: Optional[Dict[str, Any]] = None,
    static: Optional[Dict[str, Any]] = None,
    done_reason: Optional[str] = None,
    death_count: int = 0,
    lock_count: int = 0,
) -> Dict[str, Any]:
    """
    统一 session 文件结构（JSON）：
    - 兼容 “generator.py 直接把 JSON 丢给 LLM”的用法
    - 也便于后续 world-model / evaluator 程序化读取
    """

    return {
        "schema": SCHEMA_ID,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "game": game,
        "level_id": level_id,
        "seed": seed,
        "meta": meta or {},
        "static": static or {},
        "init_state": init_state,
        "steps": [_step_as_legacy_friendly_dict(t) for t in transitions],
        "done_reason": done_reason,
        "death_count": death_count,
        "lock_count": lock_count,
    }


def save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

