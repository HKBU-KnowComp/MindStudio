"""
Single-step (closed-loop) evaluation for world model candidates.

For each transition, re-initializes the WM, injects the real current state
(object positions from transition.state), executes one action via step(),
and compares the output with transition.next_state.
Errors do NOT accumulate across steps.
"""
from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .evaluation import (
    CandidateScore,
    DataEvalResult,
    ImageEvalResult,
    _extract_objects_from_state,
    _objects_match,
    _safe_exec_wm,
    evaluate_images_placeholder,
)
from .schemas import Transition, WorldModelBranch, WorldModelCandidate


def _get_real_objects(transition: Transition) -> List[Dict[str, Any]]:
    """Extract the full object list from a transition's current state."""
    state = transition.state
    if hasattr(state, "elements") and state.elements:
        return list(state.elements.get("objects", []))
    # Fall back to raw dict (state itself when no to_dict method)
    raw = state.to_dict() if hasattr(state, "to_dict") else state
    if isinstance(raw, dict):
        return list(raw.get("elements", {}).get("objects", []))
    return []


def _first_xy_by_type(objs: List[Dict[str, Any]], obj_type: str) -> Optional[Tuple[int, int]]:
    for o in objs:
        if o.get("type") != obj_type:
            continue
        x, y = o.get("x"), o.get("y")
        if x is not None and y is not None:
            return int(x), int(y)
    return None


def _delta_between_state_starts(
    transitions: List[Transition], step_index: int, obj_type: str
) -> Optional[Tuple[int, int]]:
    """本帧 state 起点相对上一帧 state 起点的位移（约等于上一帧结束后的速度在像素上的效果）。"""
    if step_index <= 0:
        return None
    prev = _get_real_objects(transitions[step_index - 1])
    cur = _get_real_objects(transitions[step_index])
    a = _first_xy_by_type(prev, obj_type)
    b = _first_xy_by_type(cur, obj_type)
    if not a or not b:
        return None
    return (b[0] - a[0], b[1] - a[1])


def _enrich_objects_with_motion(
    transitions: List[Transition],
    step_index: int,
    real_objects: List[Dict[str, Any]],
    use_inferred: bool,
) -> List[Dict[str, Any]]:
    """
    为所有对象补全 dx/dy：优先用采集数据中的字段；
    否则用相邻两条 transition 的 state 起点差推断。
    dx/dy 表示 current→next 的期望位移，注入时非 Player 对象会预先叠加以补偿直通误差。
    """
    # 计算每种 type 的 delta（从前后两帧第一个同类对象推断），然后对该类型所有对象复用
    type_delta: Dict[str, Optional[Tuple[int, int]]] = {}

    out: List[Dict[str, Any]] = []
    for o in real_objects:
        d = dict(o)
        tp = d.get("type")
        if use_inferred and tp:
            if tp not in type_delta:
                type_delta[tp] = _delta_between_state_starts(transitions, step_index, tp)
            delta = type_delta[tp]
            if delta is not None:
                if "dx" not in d:
                    d["dx"] = delta[0]
                if "dy" not in d:
                    d["dy"] = delta[1]
        out.append(d)
    return out


def _inject_state_into_wm(wm_state, real_objects: List[Dict[str, Any]]) -> bool:
    """
    Inject real object positions into a freshly-init'd WM state.
    Handles pygame-based WM structures where objects have .rect attributes.
    Returns True if at least one object was injected.
    """
    real_by_type: Dict[str, List[Dict[str, Any]]] = {}
    for o in real_objects:
        tp = o.get("type")
        if tp:
            real_by_type.setdefault(tp, []).append(dict(o))

    injected = False

    if isinstance(wm_state, dict):
        return False

    for attr_name in dir(wm_state):
        if attr_name.startswith("_"):
            continue
        try:
            attr = getattr(wm_state, attr_name, None)
        except Exception:
            continue
        if attr is None or callable(attr) and not hasattr(attr, "rect"):
            continue

        obj_type = _guess_obj_type(attr, attr_name)

        # Single object path: only when attr is NOT a list/tuple
        if obj_type and obj_type in real_by_type and real_by_type[obj_type] \
                and not isinstance(attr, (list, tuple)):
            real = real_by_type[obj_type].pop(0)
            if _set_position(attr, real):
                _apply_physics_from_track(attr, real)
                injected = True
            continue

        # List/tuple path: inject into each item individually
        if isinstance(attr, (list, tuple)):
            # Update positions of existing items
            for item in attr:
                item_type = _guess_obj_type(item, "")
                if item_type and item_type in real_by_type and real_by_type[item_type]:
                    real = real_by_type[item_type].pop(0)
                    if _set_position(item, real):
                        _apply_physics_from_track(item, real)
                        injected = True

            # Infer the type this list is expected to hold from attr_name or first-item type
            list_type: Optional[str] = None
            for item in attr:
                list_type = _guess_obj_type(item, "")
                if list_type:
                    break
            if list_type is None:
                # Guess from attr_name (e.g. "Enemy" → "Enemy", "enemies" → "Enemy")
                name_lower = attr_name.lower().rstrip("s")
                for tp in real_by_type:
                    if tp.lower() == name_lower or tp.lower() == attr_name.lower():
                        list_type = tp
                        break

            # Append remaining real objects of this type that weren't matched
            if list_type and list_type in real_by_type and isinstance(attr, list):
                for real in real_by_type[list_type]:
                    x = int(real.get("x", 0))
                    y = int(real.get("y", 0))
                    dx = real.get("dx")
                    dy = real.get("dy")
                    if dx is not None:
                        x += int(dx)
                    if dy is not None:
                        y += int(dy)
                    new_obj = _InjectedObj(list_type, x, y,
                                           int(real.get("w", 0)), int(real.get("h", 0)))
                    attr.append(new_obj)
                    injected = True
                real_by_type[list_type].clear()

    return injected


def _guess_obj_type(obj, attr_name: str) -> Optional[str]:
    """Guess the object type from attributes or class name."""
    tp = getattr(obj, "type", None)
    if isinstance(tp, str):
        return tp
    cls_name = type(obj).__name__
    if cls_name in ("Player", "Skull", "Key", "GameObject"):
        return cls_name
    if attr_name.lower() in ("player", "skull", "key"):
        return attr_name.capitalize()
    return None


def _resolve_rect_for_injection(obj: Any) -> Optional[Any]:
    """
    WM code may expose either `obj.rect` (pygame.Rect) or `obj.rect` as a zero-arg method
    returning the rect. Calling a method and mutating the returned Rect must match the game's
    internal reference (common with `def rect(self): return self._rect`).
    """
    r = getattr(obj, "rect", None)
    if r is None:
        return None
    if callable(r):
        try:
            r = r()
        except TypeError:
            return None
    if r is None:
        return None
    if hasattr(r, "x") and hasattr(r, "y"):
        return r
    return None


def _set_position(obj, real: Dict[str, Any]) -> bool:
    """Set x,y position on a WM object from real data. Returns True on success."""
    rx, ry = real.get("x"), real.get("y")
    if rx is None or ry is None:
        return False

    rx, ry = int(rx), int(ry)
    ok = False

    r = _resolve_rect_for_injection(obj)
    if r is not None:
        try:
            r.x = rx
            r.y = ry
            ok = True
        except (AttributeError, TypeError):
            pass

    if hasattr(obj, "x") and not callable(getattr(obj, "x", None)):
        try:
            obj.x = rx
            ok = True
        except (AttributeError, TypeError):
            pass
    if hasattr(obj, "y") and not callable(getattr(obj, "y", None)):
        try:
            obj.y = ry
            ok = True
        except (AttributeError, TypeError):
            pass

    return ok


class _FakeRect:
    """
    Duck-typed rect compatible with both attribute access (obj.rect.x) and pygame's
    colliderect / collidepoint, which requires __getitem__ + __len__ sequence protocol
    returning (left, top, width, height).
    """
    __slots__ = ("x", "y", "w", "h", "left", "top", "width", "height", "_seq")

    def __init__(self, x: int, y: int, w: int, h: int) -> None:
        self.x = self.left = x
        self.y = self.top = y
        self.w = self.width = w
        self.h = self.height = h
        self._seq = (x, y, w, h)

    def __getitem__(self, i):
        return self._seq[i]

    def __len__(self) -> int:
        return 4

    def __repr__(self) -> str:
        return f"_FakeRect({self.x}, {self.y}, {self.w}, {self.h})"


class _InjectedObj:
    """Minimal duck-typed game object used to populate empty WM state lists from real data."""
    def __init__(self, type_str: str, x: int, y: int, w: int = 0, h: int = 0):
        self.type = type_str
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.rect = _FakeRect(x, y, w, h)

    def __iter__(self):
        """Support unpacking as (x, y) so that `ex, ey = obj` and `for ex, ey in objs:` work."""
        return iter((self.x, self.y))

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int):
        return (self.x, self.y)[i]

    def __repr__(self):
        return f"_InjectedObj(type={self.type}, x={self.x}, y={self.y})"


def _apply_physics_from_track(obj, real: Dict[str, Any]) -> None:
    """
    根据轨迹中的 dx/dy 更新 WM 内对象的预测位置或物理属性。
    - Player：水平速度由 step() 内动作处理，只注入竖直分量；Skull：修正 patrol 方向。
    - 其余对象（Enemy、MotherShip 等）：将 dx/dy 叠加到注入位置，使直通 WM 能预测下一帧。
    """
    if hasattr(obj, "dead"):
        obj.dead = False

    cls_name = type(obj).__name__
    tp = getattr(obj, "type", cls_name)
    dx = real.get("dx")
    dy = real.get("dy")

    if tp == "Player" or cls_name == "Player":
        if hasattr(obj, "velocity_x"):
            obj.velocity_x = 0.0
        if hasattr(obj, "velocity_y"):
            obj.velocity_y = float(dy) if dy is not None else 0.0
        if hasattr(obj, "on_ladder"):
            obj.on_ladder = False
        if hasattr(obj, "on_ground"):
            if dy is None:
                obj.on_ground = True
            else:
                obj.on_ground = abs(int(dy)) <= 1
    elif tp == "Skull" or cls_name == "Skull":
        if hasattr(obj, "velocity_x") and dx is not None:
            ix = int(dx)
            if ix != 0:
                obj.velocity_x = float(ix)
    else:
        # 非 Player 对象：将速度预先叠加到位置（补偿直通 WM 的一步滞后）
        if dx is not None or dy is not None:
            rect = getattr(obj, "rect", None)
            if rect is not None and hasattr(rect, "x") and hasattr(rect, "y"):
                if dx is not None:
                    rect.x = int(rect.x) + int(dx)
                    obj.x = rect.x
                    if hasattr(obj, "w") and hasattr(rect, "x"):
                        pass  # x already set
                if dy is not None:
                    rect.y = int(rect.y) + int(dy)
                    obj.y = rect.y
            else:
                if dx is not None and hasattr(obj, "x"):
                    obj.x = int(obj.x) + int(dx)
                if dy is not None and hasattr(obj, "y"):
                    obj.y = int(obj.y) + int(dy)


def _get_expected_objects(transition: Transition) -> List[Dict[str, Any]]:
    """Extract expected object list from a transition's next_state."""
    ns = transition.next_state
    if hasattr(ns, "elements") and ns.elements:
        return list(ns.elements.get("objects", []))
    raw = ns.to_dict() if hasattr(ns, "to_dict") else ns
    if isinstance(raw, dict):
        return list(raw.get("elements", {}).get("objects", []))
    return []


def evaluate_singlestep(
    transitions: List[Transition],
    wm: WorldModelCandidate,
    tracked_types: Sequence[str] = ("Player", "Skull", "Key"),
    tolerance: float = 3.0,
    selected_indices: Optional[Set[int]] = None,
    random_sample_count: int = 100,
    use_inferred_motion: bool = True,
) -> DataEvalResult:
    """
    Single-step closed-loop evaluation.

    For each evaluated transition:
      1. Re-init the WM state via init_state()
      2. Inject real object positions from transition.state
      3. Call step(state, action)
      4. Compare output with transition.next_state

    use_inferred_motion:
        若 transition 里物体缺少 dx/dy，则用「当前帧 state 起点 − 上一帧 state 起点」推断；
        重新采集时也可在 env 导出 OCAtari 的 dx/dy（见 games/montezumarevenge/env.py）。
    """
    namespace = _safe_exec_wm(wm.code)
    if namespace is None:
        return DataEvalResult(
            static_diff=None, transition_hit_rate=0.0, misses=[],
            error="WM code failed to execute",
        )

    init_fn = namespace.get("init_state")
    step_fn = namespace.get("step")

    if not callable(init_fn) or not callable(step_fn):
        return DataEvalResult(
            static_diff=None, transition_hit_rate=0.0, misses=[],
            error="WM code missing init_state() or step() functions",
        )

    total_steps = len(transitions)

    selected_set = selected_indices or set()
    remaining_indices = [i for i in range(total_steps) if i not in selected_set]
    random_set: Set[int] = set()
    if remaining_indices and random_sample_count > 0:
        sample_n = min(random_sample_count, len(remaining_indices))
        random_set = set(random.sample(remaining_indices, sample_n))

    eval_indices = selected_set | random_set
    if not eval_indices:
        eval_indices = set(range(total_steps))

    hits = 0
    misses: List[Dict[str, Any]] = []
    per_step_hit: Dict[int, bool] = {}
    per_type_step_hit: Dict[str, Dict[int, bool]] = {t: {} for t in tracked_types}
    inject_failures = 0

    # 全量 train 步都跑单步评估（Player 全 train 命中率需要；选优子集从中取）
    for i in range(total_steps):
        t = transitions[i]
        action = t.action
        real_objects = _enrich_objects_with_motion(
            transitions, i, _get_real_objects(t), use_inferred_motion
        )

        try:
            state = init_fn()
        except Exception as e:
            per_step_hit[i] = False
            for t_name in tracked_types:
                per_type_step_hit[t_name][i] = False
            if len(misses) < 30:
                misses.append({"step": i, "action": action, "error": f"init_state failed: {e}"})
            continue

        if real_objects:
            ok = _inject_state_into_wm(state, real_objects)
            if not ok:
                inject_failures += 1

        try:
            result = step_fn(state, action)
        except Exception as e:
            per_step_hit[i] = False
            for t_name in tracked_types:
                per_type_step_hit[t_name][i] = False
            if len(misses) < 30:
                misses.append({"step": i, "action": action, "error": f"step failed: {e}"})
            continue

        actual_objects = _extract_objects_from_state(result)
        expected_objects = _get_expected_objects(t)

        all_match, type_match = _objects_match(
            expected_objects, actual_objects, tracked_types, tolerance
        )

        for t_name, matched in type_match.items():
            per_type_step_hit[t_name][i] = matched

        if i in eval_indices:
            per_step_hit[i] = all_match
            if all_match:
                hits += 1
            elif len(misses) < 30:
                misses.append({"step": i, "action": action, "type_match": type_match})

    total_evaluated = len(per_step_hit)
    hit_rate = hits / total_evaluated if total_evaluated > 0 else 0.0

    sel_hits = sum(1 for i in selected_set if per_step_hit.get(i, False))
    sel_total = sum(1 for i in selected_set if i in per_step_hit)
    sel_rate = sel_hits / sel_total if sel_total > 0 else None

    rnd_hits = sum(1 for i in random_set if per_step_hit.get(i, False))
    rnd_total = sum(1 for i in random_set if i in per_step_hit)
    rnd_rate = rnd_hits / rnd_total if rnd_total > 0 else None

    # 计算每种对象类型的总命中率（供参考）
    per_type_hit_rates: Dict[str, Optional[float]] = {}
    for t_name, step_hits in per_type_step_hit.items():
        t_all = sum(1 for v in step_hits.values() if v)
        t_total = len(step_hits)
        per_type_hit_rates[t_name] = t_all / t_total if t_total > 0 else None

    # Player 在熵选子集 / 全量 train 上的命中率（选优与展示主指标）
    player_step_hits = per_type_step_hit.get("Player", {})
    player_sel_hits = sum(1 for i in selected_set if player_step_hits.get(i, False))
    player_sel_total = sum(1 for i in selected_set if i in player_step_hits)
    player_selected_rate = player_sel_hits / player_sel_total if player_sel_total > 0 else None

    player_train_hits = sum(1 for v in player_step_hits.values() if v)
    player_train_total = len(player_step_hits)
    player_train_rate = player_train_hits / player_train_total if player_train_total > 0 else None

    error_msg = None
    if inject_failures > 0 and inject_failures == total_evaluated:
        error_msg = f"State injection failed for all {inject_failures} steps"
    elif inject_failures > 0:
        error_msg = f"State injection failed for {inject_failures}/{total_evaluated} steps"

    return DataEvalResult(
        static_diff=None,
        transition_hit_rate=hit_rate,
        misses=misses,
        error=error_msg,
        selected_hit_rate=sel_rate,
        random_hit_rate=rnd_rate,
        selected_steps=sel_total,
        random_steps=rnd_total,
        per_type_hit_rates=per_type_hit_rates,
        player_selected_hit_rate=player_selected_rate,
        player_train_hit_rate=player_train_rate,
    )


def select_best_candidate_singlestep(
    candidates: List[WorldModelCandidate],
    transitions: List[Transition],
    selected_indices: Optional[Set[int]] = None,
    random_sample_count: int = 0,
) -> Tuple[WorldModelCandidate, List[CandidateScore]]:
    """
    单步闭环评估各候选 WM，按 Player 在熵选子集上的命中率选优。
    仅记录 Player 在「熵选子集」与「全量 train」上的命中率。
    """
    scores: List[CandidateScore] = []
    selected_set = selected_indices or set()
    train_steps = len(transitions)

    for c in candidates:
        data = evaluate_singlestep(
            transitions,
            c,
            tracked_types=("Player",),
            selected_indices=selected_indices,
            random_sample_count=random_sample_count,
            use_inferred_motion=True,
        )

        player_sel_score = data.player_selected_hit_rate if data.player_selected_hit_rate is not None else 0.0
        player_train_score = data.player_train_hit_rate if data.player_train_hit_rate is not None else 0.0

        scores.append(
            CandidateScore(
                branch=c.branch.value,
                image_score=0.0,
                data_score=player_train_score,
                total_score=player_sel_score,
                details={
                    "eval_method": "single_step_closed_loop",
                    "selection_criterion": "player_selected_hit_rate",
                    "player_selected_hit_rate": data.player_selected_hit_rate,
                    "player_train_hit_rate": data.player_train_hit_rate,
                    "selected_steps": len(selected_set),
                    "train_steps": train_steps,
                    "error": data.error,
                },
            )
        )

    best = None
    if any(s.total_score > 0 for s in scores):
        best_branch = max(scores, key=lambda x: x.total_score).branch
        best = next(c for c in candidates if c.branch.value == best_branch)
    else:
        for c in candidates:
            if c.branch.value == "generate_wm_all":
                best = c
                break
        best = best or candidates[0]

    return best, scores


def format_selection_json(best: WorldModelCandidate, scores: List[CandidateScore]) -> Dict[str, Any]:
    """selection.json 只展示 Player 在熵选子集与全量 train 上的命中率。"""
    return {
        "best": best.branch.value,
        "selection_criterion": "player_selected_hit_rate",
        "scores": [
            {
                "branch": s.branch,
                "player_selected_hit_rate": (s.details or {}).get("player_selected_hit_rate"),
                "player_train_hit_rate": (s.details or {}).get("player_train_hit_rate"),
                "selected_steps": (s.details or {}).get("selected_steps"),
                "train_steps": (s.details or {}).get("train_steps"),
                **({"error": (s.details or {}).get("error")} if (s.details or {}).get("error") else {}),
            }
            for s in scores
        ],
    }


_MULTIACTION_ACTIONS: Tuple[str, ...] = (
    "NOOP", "UP", "DOWN", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE",
)


def _load_patch_actions(game: str, repo_root: Optional[str] = None) -> Optional[Tuple[str, ...]]:
    """
    从 games/<game>/prompt_settings_en.txt 的 [patch_actions] 段读动作列表。
    格式示例：  "NOOP", "FIRE", "UP", "RIGHT", "LEFT", "DOWN"
    找不到或解析失败时返回 None。
    """
    import ast as _ast
    import os as _os
    if repo_root is None:
        # 从本文件位置推算 repo root（mindstudio/agent/evaluation_singlestep.py → ../../..）
        repo_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    path = _os.path.join(repo_root, "games", game, "prompt_settings_en.txt")
    if not _os.path.isfile(path):
        return None
    sections: dict = {}
    current = None
    lines: list = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.rstrip("\n")
            if stripped.startswith("[") and stripped.endswith("]") and len(stripped) > 2:
                if current is not None:
                    sections[current] = "\n".join(lines).strip()
                current = stripped[1:-1]
                lines = []
            else:
                lines.append(stripped)
    if current is not None:
        sections[current] = "\n".join(lines).strip()
    raw = sections.get("patch_actions", "").strip()
    if not raw:
        return None
    try:
        parsed = _ast.literal_eval(f"({raw},)")
        return tuple(str(a) for a in parsed if str(a).strip())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Generic ALE helpers (work for any OCAtari-based Atari game)
# ---------------------------------------------------------------------------

def _ale_from_env(env: Any) -> Optional[Any]:
    """Locate ALE object inside any OCAtari game env wrapper."""
    oc = getattr(env, "_oc", None)
    if oc is None:
        return None
    gym_env = getattr(oc, "_env", None)
    if gym_env is None:
        return None
    root = getattr(gym_env, "unwrapped", gym_env)
    ale = getattr(root, "ale", None)
    if ale is not None:
        return ale
    inner = getattr(gym_env, "env", None)
    if inner is not None:
        inner2 = getattr(inner, "env", None)
        if inner2 is not None:
            return getattr(inner2, "ale", None)
    return None


def _ale_clone(ale: Any) -> Tuple[str, Any]:
    if callable(getattr(ale, "cloneSystemState", None)):
        return "system", ale.cloneSystemState()
    if callable(getattr(ale, "cloneState", None)):
        return "ram", ale.cloneState()
    raise RuntimeError("ALE does not support cloneSystemState/cloneState")


def _ale_restore(ale: Any, mode: str, snap: Any) -> None:
    if mode == "system":
        ale.restoreSystemState(snap)
    elif mode == "ram":
        ale.restoreState(snap)
    else:
        raise RuntimeError(f"Unknown ALE snapshot mode: {mode}")


def _player_xy_from_env(env: Any) -> Optional[Tuple[float, float]]:
    """Extract player (x, y) from any OCAtari game env after stepping."""
    gs = getattr(env, "get_state", None)
    if not callable(gs):
        return None
    try:
        st = gs()
    except Exception:
        return None
    if not isinstance(st, dict):
        return None
    for o in (st.get("objects") or []):
        if not isinstance(o, dict):
            continue
        if "PLAYER" in str(o.get("type") or o.get("category") or "").upper():
            try:
                return float(o["x"]), float(o["y"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def _player_xy_from_wm_result(result: Any) -> Optional[Tuple[float, float]]:
    """Extract player (x, y) from WM step() output using generic object extraction."""
    objs = _extract_objects_from_state(result)
    for o in objs:
        if str(o.get("type") or "").upper() == "PLAYER":
            try:
                return float(o["x"]), float(o["y"])
            except (KeyError, TypeError, ValueError):
                return None
    return None


def _save_rgb_png(rgb: Any, path: str) -> None:
    try:
        import numpy as np
        from PIL import Image
        Image.fromarray(np.array(rgb, dtype="uint8")).save(path)
    except Exception:
        pass


def _run_player_multiaction_eval(
    wm_code: str,
    transitions: List[Transition],
    selected_indices: Set[int],
    game: str,
    level: str,
    out_dir: str,
    *,
    visuals: bool = True,
    seed: int = 0,
    tolerance: float = 3.0,
    eval_actions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    通用 all-action 单步 lookahead 评估：对 selected_indices 里每一步，用 ALE state clone
    对每个可行 action 各跑一步 real env 和 WM，比较 player xy 的 L2 距离（非像素级对比），
    并保存单步 lookahead PNG（real/ 与 wm/ 各一份）。适用于任何 OCAtari/ALE Atari 游戏。
    """
    import logging
    import math
    import os as _os
    _log = logging.getLogger(__name__)

    try:
        from mindstudio.subgoal_montezuma.wm_preview_png import save_exec_py_wm_state_to_png
    except Exception:
        save_exec_py_wm_state_to_png = None  # type: ignore[assignment,misc]

    try:
        from games.registry import make as _make_env
    except Exception as exc:
        return {"skipped_reason": f"import_games_registry_failed: {exc}"}

    wm_ns = _safe_exec_wm(wm_code)
    if wm_ns is None:
        return {"skipped_reason": "wm_parse_failed"}
    init_fn = wm_ns.get("init_state")
    step_fn = wm_ns.get("step")
    if not callable(init_fn) or not callable(step_fn):
        return {"skipped_reason": "wm_missing_interface"}

    env = _make_env(game, render_mode="rgb_array" if visuals else "none")
    rows: List[Dict[str, Any]] = []
    all_l2s: List[float] = []
    wm_png_saved = 0
    wm_png_failed = 0

    try:
        env.reset(level_id=level, seed=seed)

        # 优先级：参数传入 > prompt_settings_en.txt [patch_actions] > 兜底默认 8 个
        if eval_actions:
            actions: Sequence[str] = tuple(str(a) for a in eval_actions)
        else:
            from_settings = _load_patch_actions(game)
            if from_settings:
                actions = from_settings
            else:
                actions = _MULTIACTION_ACTIONS

        ale = _ale_from_env(env)
        if ale is None:
            return {"skipped_reason": "ale_not_found_in_env"}

        replay_pos = 0
        for t in sorted(selected_indices):
            if t >= len(transitions):
                continue
            # 把 env 顺序推进到步骤 t
            while replay_pos < t:
                env.step(transitions[replay_pos].action)
                replay_pos += 1

            # 真机 ALE 快照（可还原）
            try:
                snap_mode, snap = _ale_clone(ale)
            except Exception as ex:
                _log.warning("ALE clone failed at t=%s: %s", t, ex)
                continue

            real_objects = _get_real_objects(transitions[t])

            per_act: Dict[str, Any] = {}
            step_l2s: List[float] = []
            if visuals:
                _os.makedirs(_os.path.join(out_dir, f"t{t:05d}", "real"), exist_ok=True)
                _os.makedirs(_os.path.join(out_dir, f"t{t:05d}", "wm"), exist_ok=True)

            for act in actions:
                act_str = str(act)

                # ---- real env: 还原快照，走一步，取 player xy ----
                try:
                    _ale_restore(ale, snap_mode, snap)
                    env.step(act_str)
                    r_xy = _player_xy_from_env(env)
                    if visuals:
                        try:
                            rgb = env.render()
                            real_png = _os.path.join(out_dir, f"t{t:05d}", "real")
                            _os.makedirs(real_png, exist_ok=True)
                            _save_rgb_png(rgb, _os.path.join(real_png, f"{act_str}.png"))
                        except Exception:
                            pass
                except Exception as ex:
                    _log.debug("real step t=%s act=%s failed: %s", t, act_str, ex)
                    r_xy = None

                # ---- WM: init + inject real state + step(action) ----
                w_xy: Optional[Tuple[float, float]] = None
                wm_png_path: Optional[str] = None
                try:
                    wm_state = init_fn()
                    if real_objects:
                        _inject_state_into_wm(wm_state, real_objects)
                    wm_result = step_fn(wm_state, act_str)
                    w_xy = _player_xy_from_wm_result(wm_result)
                    if visuals and save_exec_py_wm_state_to_png is not None:
                        wm_png = _os.path.join(out_dir, f"t{t:05d}", "wm", f"{act_str}.png")
                        if save_exec_py_wm_state_to_png(
                            wm_ns=wm_ns,
                            state=wm_state,
                            path=wm_png,
                            prog=_log,
                        ):
                            wm_png_saved += 1
                            wm_png_path = wm_png
                        else:
                            wm_png_failed += 1
                except Exception as ex:
                    _log.debug("wm step t=%s act=%s failed: %s", t, act_str, ex)

                # ---- L2 & hit ----
                delta = None
                hit = None
                if r_xy is not None and w_xy is not None:
                    try:
                        delta = round(math.hypot(
                            r_xy[0] - w_xy[0],
                            r_xy[1] - w_xy[1],
                        ), 3)
                        hit = delta <= tolerance
                        step_l2s.append(delta)
                        all_l2s.append(delta)
                    except (TypeError, ValueError):
                        pass

                per_act[act_str] = {
                    "real_player_xy": list(r_xy) if r_xy is not None else None,
                    "wm_player_xy": list(w_xy) if w_xy is not None else None,
                    "l2_px": delta,
                    "hit": hit,
                    "wm_png": wm_png_path,
                }

            # 还原 ALE 快照，保证 replay 继续正确
            try:
                _ale_restore(ale, snap_mode, snap)
            except Exception:
                pass

            rows.append({
                "t": t,
                "session_action": transitions[t].action,
                "per_action": per_act,
                "mean_l2_px": round(sum(step_l2s) / len(step_l2s), 3) if step_l2s else None,
            })
    finally:
        try:
            env.close()
        except Exception:
            pass

    mean_all = round(sum(all_l2s) / len(all_l2s), 3) if all_l2s else None

    # 汇总每个 action 的命中率和平均 L2
    per_action_l2s: Dict[str, List[float]] = {}
    per_action_hits: Dict[str, List[bool]] = {}
    for row in rows:
        for act, det in (row.get("per_action") or {}).items():
            if det.get("l2_px") is not None:
                per_action_l2s.setdefault(act, []).append(float(det["l2_px"]))
            if det.get("hit") is not None:
                per_action_hits.setdefault(act, []).append(bool(det["hit"]))

    per_action_summary: Dict[str, Any] = {}
    all_acts = sorted(set(list(per_action_l2s.keys()) + list(per_action_hits.keys())))
    for act in all_acts:
        l2s = per_action_l2s.get(act, [])
        hits = per_action_hits.get(act, [])
        per_action_summary[act] = {
            "hit_rate": round(sum(hits) / len(hits), 4) if hits else None,
            "mean_l2_px": round(sum(l2s) / len(l2s), 3) if l2s else None,
            "n": len(hits) or len(l2s),
        }

    return {
        "mean_player_l2_px": mean_all,
        "steps_evaluated": len(rows),
        "per_action": per_action_summary,
        "per_step": rows,
        "visual_root": out_dir if visuals else None,
        "lookahead_images": {
            "real_dir": "real",
            "wm_dir": "wm",
            "wm_png_saved": wm_png_saved,
            "wm_png_failed": wm_png_failed,
        },
    }


def evaluate_wm_directory_singlestep(
    wm_dir: str,
    transitions: List[Transition],
    tracked_types: Sequence[str] = ("Player",),
    tolerance: float = 3.0,
    selected_indices: Optional[Set[int]] = None,
    random_sample_count: int = 0,
    use_inferred_motion: bool = True,
    *,
    all_steps_prefix: Optional[int] = None,
    holdout_transitions: Optional[List[Transition]] = None,
    holdout_session_path: Optional[str] = None,
    game: Optional[str] = None,
    level: str = "default",
) -> Dict[str, Any]:
    """
    对 wm_dir 下每个 *.py 做单步闭环评估。

    主指标：Player 在「熵选子集」与「全量 train」上的命中率（与 selected 选优一致）。
    可选：holdout_transitions 上逐条全评 → player_holdout_hit_rate。
    """
    wm_dir = os.path.abspath(wm_dir)
    selected_set = selected_indices or set()
    train_steps = len(transitions)
    report: Dict[str, Any] = {
        "eval_method": "single_step_closed_loop",
        "selection_criterion": "player_selected_hit_rate",
        "wm_dir": wm_dir,
        "selected_indices_count": len(selected_set),
        "train_steps": train_steps,
        "metrics_legend": {
            "player_selected_hit_rate": "Player 在熵选子集上的单步命中率（选优主指标）",
            "player_train_hit_rate": "Player 在全量 train 轨迹上的单步命中率",
            "player_holdout_hit_rate": "Player 在 holdout（如 random1000）全部步上的单步命中率",
        },
        "files": [],
    }
    if holdout_transitions is not None:
        report["holdout_transition_count"] = len(holdout_transitions)
        if holdout_session_path:
            report["holdout_session_path"] = os.path.abspath(holdout_session_path)

    if not os.path.isdir(wm_dir):
        report["error"] = "wm_dir is not a directory"
        return report

    py_files = sorted(
        f for f in os.listdir(wm_dir) if f.endswith(".py") and not f.startswith(".")
    )
    for fname in py_files:
        fpath = os.path.join(wm_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as fp:
                code = fp.read()
        except OSError as e:
            report["files"].append({"file": fname, "error": str(e)})
            continue

        cand = WorldModelCandidate(
            branch=WorldModelBranch.ALL,
            code=code,
            prompt_id="wm_file_eval",
            version=fname,
            artifacts={"path": fname},
        )
        data = evaluate_singlestep(
            transitions,
            cand,
            tracked_types=tracked_types,
            tolerance=tolerance,
            selected_indices=selected_indices,
            random_sample_count=random_sample_count,
            use_inferred_motion=use_inferred_motion,
        )
        entry: Dict[str, Any] = {
            "file": fname,
            "player_selected_hit_rate": data.player_selected_hit_rate,
            "player_train_hit_rate": data.player_train_hit_rate,
            "selected_steps": len(selected_set),
            "train_steps": train_steps,
        }
        if data.error:
            entry["error"] = data.error

        if holdout_transitions is not None and len(holdout_transitions) > 0:
            data_h = evaluate_singlestep(
                holdout_transitions,
                cand,
                tracked_types=tracked_types,
                tolerance=tolerance,
                selected_indices=set(),
                random_sample_count=0,
                use_inferred_motion=use_inferred_motion,
            )
            entry["player_holdout_hit_rate"] = data_h.player_train_hit_rate
            entry["holdout_steps"] = len(holdout_transitions)
            if len(holdout_transitions) == 1000:
                entry["player_holdout_1000_hit_rate"] = data_h.player_train_hit_rate
            if data_h.error and not entry.get("error"):
                entry["error_holdout"] = data_h.error

        report["files"].append(entry)

    ranked = sorted(
        report["files"],
        key=lambda x: float(x.get("player_selected_hit_rate") or -1.0),
        reverse=True,
    )
    report["files_by_player_selected"] = [e["file"] for e in ranked]
    return report
