from __future__ import annotations

import ast
import json
import os
import random
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .schemas import Transition, WorldModelCandidate


@dataclass
class ImageEvalResult:
    per_frame: List[Dict[str, Any]]
    mean_score: Optional[float]


@dataclass
class DataEvalResult:
    static_diff: Optional[Dict[str, Any]]
    transition_hit_rate: Optional[float]
    misses: List[Dict[str, Any]]
    error: Optional[str] = None
    selected_hit_rate: Optional[float] = None
    random_hit_rate: Optional[float] = None
    selected_steps: int = 0
    random_steps: int = 0
    per_type_hit_rates: Dict[str, Optional[float]] = field(default_factory=dict)
    player_selected_hit_rate: Optional[float] = None
    player_train_hit_rate: Optional[float] = None


@dataclass
class CandidateScore:
    branch: str
    image_score: float
    data_score: float
    total_score: float
    details: Dict[str, Any]


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare):
        return False
    if not isinstance(test.left, ast.Name) or test.left.id != "__name__":
        return False
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    if len(test.comparators) != 1:
        return False
    comp = test.comparators[0]
    return isinstance(comp, ast.Constant) and comp.value == "__main__"


def _is_quit_or_exit_expr(node: ast.stmt) -> bool:
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    func = node.value.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return (func.value.id, func.attr) in {("pygame", "quit"), ("sys", "exit")}
    if isinstance(func, ast.Name):
        return func.id == "exit"
    return False


def _safe_exec_wm(code: str) -> Optional[Dict[str, Any]]:
    """Safely execute WM code and return the namespace, stripping main loops."""
    import sys as _sys
    import types as _types

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    _WM_EVAL_MODULE = "__wm_eval__"

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        print(f"[_safe_exec_wm] SyntaxError: {e}", file=_sys.stderr)
        return None

    filtered_body: List[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.While):
            continue
        if _is_main_guard(node):
            continue
        if _is_quit_or_exit_expr(node):
            continue
        filtered_body.append(node)

    tree.body = filtered_body
    ast.fix_missing_locations(tree)

    namespace: Dict[str, Any] = {
        "__name__": _WM_EVAL_MODULE,
        "__file__": "<wm_eval>",
    }
    # @dataclass (Py3.10+) looks up sys.modules[cls.__module__] while decorating.
    mod = _types.ModuleType(_WM_EVAL_MODULE)
    mod.__dict__.update(namespace)
    _sys.modules[_WM_EVAL_MODULE] = mod
    try:
        exec(compile(tree, "<wm_eval>", "exec"), namespace, namespace)
        mod.__dict__.update(namespace)
    except Exception as e:
        print(f"[_safe_exec_wm] exec failed: {type(e).__name__}: {e}", file=_sys.stderr)
        import traceback as _tb

        _tb.print_exc(file=_sys.stderr)
        return None
    finally:
        _sys.modules.pop(_WM_EVAL_MODULE, None)
    return namespace


def _obj_to_dict(obj) -> Dict[str, Any]:
    """Convert an arbitrary object (dict, class instance, etc.) to a plain dict."""
    if isinstance(obj, dict):
        return obj
    d: Dict[str, Any] = {}
    for key in ("type", "x", "y", "w", "h"):
        val = getattr(obj, key, None)
        if val is not None:
            d[key] = val
    if hasattr(obj, "obj_type") and "type" not in d:
        d["type"] = obj.obj_type
    if hasattr(obj, "__dict__"):
        for k, v in obj.__dict__.items():
            if k not in d and not k.startswith("_"):
                d[k] = v
    return d


def _extract_object_to_dict(obj) -> Optional[Dict[str, Any]]:
    """Convert a single game object (class instance or dict) to a flat dict with type/x/y/w/h."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj if "type" in obj else None
    d: Dict[str, Any] = {}
    tp = getattr(obj, "type", None)
    if not isinstance(tp, str):
        cls = type(obj).__name__
        if cls not in ("object", "NoneType"):
            tp = cls
    if not tp:
        return None
    d["type"] = tp
    # Try .rect first, then direct .x/.y
    rect = getattr(obj, "rect", None)
    if rect is not None and hasattr(rect, "x") and hasattr(rect, "y"):
        d["x"] = int(rect.x)
        d["y"] = int(rect.y)
        if hasattr(rect, "w"):
            d["w"] = int(rect.w)
        if hasattr(rect, "h"):
            d["h"] = int(rect.h)
    else:
        x = getattr(obj, "x", None)
        y = getattr(obj, "y", None)
        if x is not None:
            d["x"] = int(x)
        if y is not None:
            d["y"] = int(y)
        w = getattr(obj, "w", None) or getattr(obj, "width", None)
        h = getattr(obj, "h", None) or getattr(obj, "height", None)
        if w is not None:
            d["w"] = int(w)
        if h is not None:
            d["h"] = int(h)
    return d if "x" in d else None


def _extract_objects_from_state(state) -> List[Dict[str, Any]]:
    """Extract objects list from dict state or class-instance state."""
    if state is None:
        return []

    # --- dict format: {"objects": [...], "player": {...}} ---
    if isinstance(state, dict):
        raw_objects = state.get("objects", [])
        objects = [_obj_to_dict(o) for o in raw_objects]
        player = state.get("player")
        if player and not any(o.get("type") == "Player" for o in objects):
            p = _obj_to_dict(player) if not isinstance(player, dict) else dict(player)
            p.setdefault("type", "Player")
            objects = [p] + objects
        return objects

    # --- class-instance format: walk attributes for GameObjects ---
    # Handles GameState with .Player / .Enemy / .EnemyMissile etc.
    objects: List[Dict[str, Any]] = []
    seen_types: Dict[str, int] = {}
    for attr_name in dir(state):
        if attr_name.startswith("_"):
            continue
        try:
            val = getattr(state, attr_name, None)
        except Exception:
            continue
        if val is None or callable(val) and not isinstance(val, (list, tuple)):
            continue
        if isinstance(val, (int, float, bool, str)):
            continue
        if isinstance(val, (list, tuple)):
            for item in val:
                d = _extract_object_to_dict(item)
                if d and "type" in d:
                    objects.append(d)
        else:
            d = _extract_object_to_dict(val)
            if d and "type" in d:
                objects.append(d)
    return objects


def _find_object(objects: List[Dict], obj_type: str) -> Optional[Dict]:
    for obj in objects:
        if obj.get("type") == obj_type:
            return obj
    return None


def _objects_match(
    expected: List[Dict[str, Any]],
    actual: List[Dict[str, Any]],
    tracked_types: Sequence[str],
    tolerance: float,
) -> Tuple[bool, Dict[str, bool]]:
    """Compare expected vs actual states for tracked object types."""
    type_match: Dict[str, bool] = {}
    all_match = True

    for obj_type in tracked_types:
        exp_objs = sorted(
            [o for o in expected if o.get("type") == obj_type],
            key=lambda o: (o.get("x", 0), o.get("y", 0)),
        )
        act_objs = sorted(
            [o for o in actual if o.get("type") == obj_type],
            key=lambda o: (o.get("x", 0), o.get("y", 0)),
        )

        if len(exp_objs) != len(act_objs):
            type_match[obj_type] = False
            all_match = False
            continue

        matched = True
        for exp_o, act_o in zip(exp_objs, act_objs):
            for key in ("x", "y"):
                ev = exp_o.get(key, 0)
                av = act_o.get(key, 0)
                if ev is None or av is None:
                    matched = False
                    break
                if abs(float(ev) - float(av)) > tolerance:
                    matched = False
                    break
            if not matched:
                break

        type_match[obj_type] = matched
        if not matched:
            all_match = False

    return all_match, type_match


def evaluate_data_execution(
    transitions: List[Transition],
    wm: WorldModelCandidate,
    tracked_types: Sequence[str] = ("Player", "Skull", "Key"),
    tolerance: float = 3.0,
    max_steps: int = 0,
    selected_indices: Optional[Set[int]] = None,
    random_sample_count: int = 100,
) -> DataEvalResult:
    """
    Execute the WM code against real transitions to compute hit rate.

    Runs the WM sequentially through ALL transitions (or up to max_steps if >0).
    If selected_indices is provided, also computes separate hit rates for:
      - selected group: steps in selected_indices
      - random group: random_sample_count steps from the remaining
    """
    namespace = _safe_exec_wm(wm.code)
    if namespace is None:
        return DataEvalResult(
            static_diff=None,
            transition_hit_rate=0.0,
            misses=[],
            error="WM code failed to execute",
        )

    init_fn = namespace.get("init_state")
    step_fn = namespace.get("step")

    if not callable(init_fn) or not callable(step_fn):
        return DataEvalResult(
            static_diff=None,
            transition_hit_rate=0.0,
            misses=[],
            error="WM code missing init_state() or step() functions",
        )

    try:
        state = init_fn()
    except Exception as e:
        return DataEvalResult(
            static_diff=None,
            transition_hit_rate=0.0,
            misses=[],
            error=f"init_state() failed: {e}",
        )

    steps_to_eval = len(transitions) if max_steps <= 0 else min(len(transitions), max_steps)

    selected_set = selected_indices or set()
    remaining_indices = [i for i in range(steps_to_eval) if i not in selected_set]
    random_set: Set[int] = set()
    if remaining_indices and random_sample_count > 0:
        sample_n = min(random_sample_count, len(remaining_indices))
        random_set = set(random.sample(remaining_indices, sample_n))

    eval_indices = selected_set | random_set
    if not eval_indices:
        eval_indices = set(range(steps_to_eval))

    hits = 0
    misses: List[Dict[str, Any]] = []
    per_step_hit: Dict[int, bool] = {}

    for i in range(steps_to_eval):
        t = transitions[i]
        action = t.action

        try:
            result = step_fn(state, action)
        except Exception as e:
            if i in eval_indices:
                per_step_hit[i] = False
                if len(misses) < 30:
                    misses.append({"step": i, "action": action, "error": str(e)})
            continue

        if i not in eval_indices:
            continue

        actual_objects = _extract_objects_from_state(result)

        expected_state = t.next_state
        expected_objects = []
        if hasattr(expected_state, "elements") and expected_state.elements:
            for obj in expected_state.elements.get("objects", []):
                expected_objects.append(obj)
        if hasattr(expected_state, "player") and expected_state.player:
            expected_objects.append({
                "type": "Player",
                "x": expected_state.player[0] if isinstance(expected_state.player, list) else expected_state.player,
            })

        if not expected_objects:
            raw = expected_state.to_dict() if hasattr(expected_state, "to_dict") else expected_state
            if isinstance(raw, dict):
                for obj in raw.get("elements", {}).get("objects", []):
                    expected_objects.append(obj)

        all_match, type_match = _objects_match(
            expected_objects, actual_objects, tracked_types, tolerance
        )

        per_step_hit[i] = all_match
        if all_match:
            hits += 1
        else:
            if len(misses) < 30:
                misses.append({"step": i, "action": action, "type_match": type_match})

    total_evaluated = len(per_step_hit)
    hit_rate = hits / total_evaluated if total_evaluated > 0 else 0.0

    sel_hits = sum(1 for i in selected_set if per_step_hit.get(i, False))
    sel_total = sum(1 for i in selected_set if i in per_step_hit)
    sel_rate = sel_hits / sel_total if sel_total > 0 else None

    rnd_hits = sum(1 for i in random_set if per_step_hit.get(i, False))
    rnd_total = sum(1 for i in random_set if i in per_step_hit)
    rnd_rate = rnd_hits / rnd_total if rnd_total > 0 else None

    return DataEvalResult(
        static_diff=None,
        transition_hit_rate=hit_rate,
        misses=misses,
        selected_hit_rate=sel_rate,
        random_hit_rate=rnd_rate,
        selected_steps=sel_total,
        random_steps=rnd_total,
    )


def evaluate_images_placeholder(transitions: List[Transition]) -> ImageEvalResult:
    return ImageEvalResult(per_frame=[], mean_score=None)


def select_best_candidate(
    candidates: List[WorldModelCandidate],
    transitions: List[Transition],
    tracked_types: Sequence[str] = ("Player", "Skull", "Key"),
    selected_indices: Optional[Set[int]] = None,
    random_sample_count: int = 100,
) -> Tuple[WorldModelCandidate, List[CandidateScore]]:
    """
    Execute each candidate WM against transitions and select the best.
    Falls back to ALL branch if execution fails for all.

    If selected_indices is provided, evaluation runs through ALL transitions
    and reports separate hit rates for the selected group and a random sample.
    """
    scores: List[CandidateScore] = []

    for c in candidates:
        img = evaluate_images_placeholder(transitions)
        data = evaluate_data_execution(
            transitions, c,
            tracked_types=tracked_types,
            selected_indices=selected_indices,
            random_sample_count=random_sample_count,
        )

        image_score = img.mean_score if img.mean_score is not None else 0.0
        data_score = data.transition_hit_rate if data.transition_hit_rate is not None else 0.0
        total = 0.3 * image_score + 0.7 * data_score

        scores.append(
            CandidateScore(
                branch=c.branch.value,
                image_score=image_score,
                data_score=data_score,
                total_score=total,
                details={
                    "image": {"mean": img.mean_score, "per_frame": img.per_frame},
                    "data": {
                        "static_diff": data.static_diff,
                        "hit_rate": data.transition_hit_rate,
                        "selected_hit_rate": data.selected_hit_rate,
                        "random_hit_rate": data.random_hit_rate,
                        "selected_steps": data.selected_steps,
                        "random_steps": data.random_steps,
                        "misses": data.misses[:30],
                        "error": data.error,
                    },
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
