"""
在 mindstudio 生成的 Montezuma WM（init_state + step）上做 BFS，目标默认可选：玩家拿到钥匙 has_key。

实现方式：队列里只存动作序列；扩展时对整段序列从 init_state() 重放，避免 pygame 状态难以 deep-copy。
"""

from __future__ import annotations

import json
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class WmPlanResult:
    success: bool
    actions: List[str]
    num_nodes_expanded: int
    error: Optional[str] = None


def _default_state_key(state: Any) -> str:
    """从常见 WM GameState（player.rect、has_key、skull）构造可哈希签名。"""
    parts: List[Any] = []
    player = getattr(state, "player", None)
    if player is not None and hasattr(player, "rect"):
        r = player.rect
        parts.extend([int(r.x), int(r.y), bool(getattr(player, "has_key", False))])
    skull = getattr(state, "skull", None)
    if skull is not None and hasattr(skull, "rect"):
        r = skull.rect
        parts.extend([int(r.x), int(r.y)])
    # Key 物体位置（若仍可见）
    objects = getattr(state, "objects", None)
    if isinstance(objects, list):
        for o in objects:
            if getattr(o, "type", None) == "Key" and hasattr(o, "rect"):
                r = o.rect
                parts.extend(["Key", int(r.x), int(r.y)])
                break
    return json.dumps(parts, separators=(",", ":"))


def make_goal_has_key() -> Callable[[Any], bool]:
    def _goal(state: Any) -> bool:
        p = getattr(state, "player", None)
        return bool(p is not None and getattr(p, "has_key", False))

    return _goal


def bfs_plan_wm(
    *,
    init_fn: Callable[[], Any],
    step_fn: Callable[[Any, str], Any],
    action_space: Sequence[str],
    is_goal: Callable[[Any], bool],
    max_depth: int = 80,
    max_nodes: int = 50000,
    state_key_fn: Optional[Callable[[Any], str]] = None,
    action_order: Optional[Sequence[str]] = None,
    progress_every: int = 0,
    log: Optional[Callable[[str], None]] = None,
) -> WmPlanResult:
    """
    在 WM 上 BFS 找一条到达 is_goal 的动作序列。
    action_order：若给定，则按该顺序扩展子结点（用于同一状态下得到不同路径）。
    """
    key_fn = state_key_fn or _default_state_key
    actions_list = list(action_order) if action_order is not None else list(action_space)

    def replay(path: List[str]) -> Any:
        st = init_fn()
        for a in path:
            step_fn(st, a)
        return st

    visited: Set[str] = set()
    q: Deque[List[str]] = deque([[]])
    nodes = 0

    while q and nodes < max_nodes:
        path = q.popleft()
        if len(path) > max_depth:
            continue
        nodes += 1
        if progress_every > 0 and log and nodes % progress_every == 0:
            log(f"bfs nodes={nodes} queue={len(q)} depth={len(path)}")
        st = replay(path)
        try:
            if is_goal(st):
                return WmPlanResult(True, path, nodes, None)
        except Exception as e:
            return WmPlanResult(False, [], nodes, f"goal check failed: {e}")

        k = key_fn(st)
        if k in visited:
            continue
        visited.add(k)

        for a in actions_list:
            if a not in action_space:
                continue
            q.append(path + [a])

    return WmPlanResult(False, [], nodes, "BFS exhausted or max_nodes")


def find_distinct_plans_shuffle(
    *,
    init_fn: Callable[[], Any],
    step_fn: Callable[[Any, str], Any],
    action_space: Sequence[str],
    is_goal: Callable[[Any], bool],
    num_plans: int,
    max_depth: int,
    max_nodes: int,
    base_seed: int,
    max_search_attempts: int = 0,
    progress_every: int = 0,
    state_key_fn: Optional[Callable[[Any], str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> List[WmPlanResult]:
    """
    多次 BFS，每次打乱动作扩展顺序，收集至多 num_plans 条**不同**的成功路径（动作元组去重）。
    max_search_attempts：最多尝试多少轮 BFS；0 表示 min(80, num_plans * 4)。
    """
    base = list(action_space)
    seen: Set[Tuple[str, ...]] = set()
    out: List[WmPlanResult] = []
    cap = max_search_attempts if max_search_attempts > 0 else min(80, max(20, num_plans * 4))
    for i in range(cap):
        if len(out) >= num_plans:
            break
        if log:
            log(f"shuffle BFS 尝试 {i + 1}/{cap}（已找到不同路径 {len(out)}/{num_plans}）…")
        rng = random.Random(base_seed + i)
        order = base[:]
        rng.shuffle(order)
        t0 = time.perf_counter()
        r = bfs_plan_wm(
            init_fn=init_fn,
            step_fn=step_fn,
            action_space=action_space,
            is_goal=is_goal,
            max_depth=max_depth,
            max_nodes=max_nodes,
            state_key_fn=state_key_fn,
            action_order=order,
            progress_every=progress_every,
            log=log,
        )
        if log:
            dt = time.perf_counter() - t0
            log(
                f"  → 本轮结束: success={r.success} nodes={r.num_nodes_expanded} "
                f"time={dt:.2f}s err={r.error!r}"
            )
        if not r.success or not r.actions:
            continue
        t = tuple(r.actions)
        if t in seen:
            continue
        seen.add(t)
        out.append(r)
    return out
