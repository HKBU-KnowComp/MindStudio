"""
Refinement module: iteratively run WM code against real trajectories,
diagnose prediction errors, and use LLM to fix bugs.

Inspired by WorldCoder (https://github.com/haotang1995/WorldCoder).
"""
from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .evaluation import _safe_exec_wm, _extract_objects_from_state, _objects_match
from .evaluation_singlestep import (
    _enrich_objects_with_motion,
    _get_real_objects,
    _inject_state_into_wm,
)
from .schemas import AgentRunConfig, Transition, WorldModelCandidate
from .refinement_lookahead import prepare_refinement_eval_indices


@dataclass
class DiagnosisResult:
    """Structured diagnosis from running WM against reference transitions."""
    total_steps: int
    hit_count: int
    hit_rate: float
    error_categories: Dict[str, int]
    error_examples: List[Dict[str, Any]]
    execution_error: Optional[str] = None

    def to_report(self) -> str:
        lines = [
            f"总步数: {self.total_steps}",
            f"命中步数: {self.hit_count}",
            f"命中率: {self.hit_rate:.2%}",
        ]
        if self.execution_error:
            lines.append(f"执行错误: {self.execution_error}")

        if self.error_categories:
            lines.append("\n错误类别统计:")
            for cat, count in sorted(self.error_categories.items(), key=lambda x: -x[1]):
                lines.append(f"  - {cat}: {count}次")

        if self.error_examples:
            lines.append(f"\n错误实例（前{len(self.error_examples)}个）:")
            for ex in self.error_examples:
                lines.append(f"  步骤 {ex['step']}, 动作={ex['action']}:")
                if ex.get('runtime_error'):
                    lines.append(f"    运行时错误: {ex['runtime_error']}")
                for obj_type, detail in ex.get('type_diffs', {}).items():
                    lines.append(f"    {obj_type}: 预期={detail['expected']} 实际={detail['actual']}")

        return "\n".join(lines)


def _classify_error(
    expected_objects: List[Dict],
    actual_objects: List[Dict],
    action: str,
) -> List[str]:
    """Classify the type of prediction error."""
    categories = []

    exp_player = None
    act_player = None
    for o in expected_objects:
        if o.get("type") == "Player":
            exp_player = o
            break
    for o in actual_objects:
        if o.get("type") == "Player":
            act_player = o
            break

    if exp_player and act_player:
        exp_y = float(exp_player.get("y", 0))
        act_y = float(act_player.get("y", 0))
        exp_x = float(exp_player.get("x", 0))
        act_x = float(act_player.get("x", 0))

        if act_y > exp_y + 20:
            categories.append("player_falls_too_far")
        if act_y >= 180 and exp_y < 160:
            categories.append("player_fell_through_platform")
        if action in ("FIRE", "LEFTFIRE", "RIGHTFIRE") and act_y >= exp_y:
            categories.append("jump_not_working")
        if abs(act_x - exp_x) > 10 and abs(act_y - exp_y) <= 3:
            categories.append("horizontal_movement_wrong")

    if exp_player and not act_player:
        categories.append("player_missing_in_output")

    for o in expected_objects:
        if o.get("type") == "Skull":
            exp_skull = o
            act_skulls = [a for a in actual_objects if a.get("type") == "Skull"]
            if not act_skulls:
                categories.append("skull_missing")
            elif act_skulls:
                act_skull = act_skulls[0]
                if abs(float(act_skull.get("x", 0)) - float(exp_skull.get("x", 0))) > 5:
                    categories.append("skull_position_wrong")

    if not categories:
        categories.append("position_drift")

    return categories


def diagnose_wm(
    code: str,
    transitions: List[Transition],
    tracked_types: Sequence[str] = ("Player", "Skull", "Key"),
    tolerance: float = 3.0,
    max_steps: Optional[int] = None,
    max_examples: int = 10,
    eval_indices: Optional[Sequence[int]] = None,
) -> DiagnosisResult:
    """
    Run WM code against real transitions and produce a structured diagnosis.

    This uses the same single-step objective as evaluation_singlestep:
    initialize a fresh WM state, inject the real current state, run one action,
    and compare the predicted next state with the real next state.
    """
    namespace = _safe_exec_wm(code)
    if namespace is None:
        return DiagnosisResult(
            total_steps=0, hit_count=0, hit_rate=0.0,
            error_categories={"code_execution_failed": 1},
            error_examples=[],
            execution_error="WM code failed to parse/execute",
        )

    init_fn = namespace.get("init_state")
    step_fn = namespace.get("step")

    if not callable(init_fn) or not callable(step_fn):
        return DiagnosisResult(
            total_steps=0, hit_count=0, hit_rate=0.0,
            error_categories={"missing_interface": 1},
            error_examples=[],
            execution_error="Missing init_state() or step() function",
        )

    if eval_indices is None:
        cap = max_steps if max_steps is not None else len(transitions)
        indices = list(range(min(len(transitions), cap)))
    else:
        seen = set()
        indices = []
        for raw_i in eval_indices:
            i = int(raw_i)
            if 0 <= i < len(transitions) and i not in seen:
                seen.add(i)
                indices.append(i)
            if max_steps is not None and len(indices) >= max_steps:
                break
    steps_to_eval = len(indices)
    hits = 0
    error_cats: Dict[str, int] = {}
    error_examples: List[Dict[str, Any]] = []

    for i in indices:
        t = transitions[i]
        action = t.action

        try:
            state = init_fn()
        except Exception as e:
            if len(error_examples) < max_examples:
                error_examples.append({
                    "step": i,
                    "action": action,
                    "runtime_error": f"init_state failed: {e}",
                    "type_diffs": {},
                })
            error_cats["init_failed"] = error_cats.get("init_failed", 0) + 1
            continue

        real_objects = _enrich_objects_with_motion(
            transitions, i, _get_real_objects(t), use_inferred=True
        )
        if real_objects and not _inject_state_into_wm(state, real_objects):
            error_cats["state_injection_failed"] = error_cats.get("state_injection_failed", 0) + 1

        try:
            result = step_fn(state, action)
        except Exception as e:
            if len(error_examples) < max_examples:
                error_examples.append({
                    "step": i,
                    "action": action,
                    "runtime_error": str(e),
                    "type_diffs": {},
                })
            error_cats["runtime_error"] = error_cats.get("runtime_error", 0) + 1
            continue

        actual_objects = _extract_objects_from_state(result)

        expected_objects = _get_expected_objects(t.next_state)

        all_match, type_match = _objects_match(
            expected_objects, actual_objects, tracked_types, tolerance
        )

        if all_match:
            hits += 1
        else:
            cats = _classify_error(expected_objects, actual_objects, action)
            for cat in cats:
                error_cats[cat] = error_cats.get(cat, 0) + 1

            if len(error_examples) < max_examples:
                type_diffs = {}
                for obj_type in tracked_types:
                    if not type_match.get(obj_type, True):
                        exp_of_type = [o for o in expected_objects if o.get("type") == obj_type]
                        act_of_type = [o for o in actual_objects if o.get("type") == obj_type]
                        type_diffs[obj_type] = {
                            "expected": _brief_objs(exp_of_type),
                            "actual": _brief_objs(act_of_type),
                        }
                error_examples.append({
                    "step": i,
                    "action": action,
                    "type_diffs": type_diffs,
                })

    hit_rate = hits / steps_to_eval if steps_to_eval > 0 else 0.0

    return DiagnosisResult(
        total_steps=steps_to_eval,
        hit_count=hits,
        hit_rate=hit_rate,
        error_categories=error_cats,
        error_examples=error_examples,
    )


def _get_expected_objects(next_state) -> List[Dict[str, Any]]:
    """Extract expected objects from a Transition's next_state."""
    objects = []
    if hasattr(next_state, "elements") and isinstance(next_state.elements, dict):
        for obj in next_state.elements.get("objects", []):
            objects.append(obj)
    if hasattr(next_state, "to_dict"):
        raw = next_state.to_dict()
        if isinstance(raw, dict):
            for obj in raw.get("elements", {}).get("objects", []):
                if obj not in objects:
                    objects.append(obj)
    return objects


def _brief_objs(objs: List[Dict]) -> List[str]:
    return [f"{o.get('type')}({o.get('x')},{o.get('y')})" for o in objs]


def _format_reference_transitions(
    transitions: List[Transition],
    limit: int = 15,
    indices: Optional[Sequence[int]] = None,
) -> str:
    """Format transitions with all tracked objects and deltas for LLM reference."""
    tracked = ("Player", "Skull", "Key")
    lines = []
    if indices is None:
        chosen = list(range(min(len(transitions), limit)))
    else:
        chosen = []
        seen = set()
        for raw_i in indices:
            i = int(raw_i)
            if 0 <= i < len(transitions) and i not in seen:
                seen.add(i)
                chosen.append(i)
            if len(chosen) >= limit:
                break
    for i in chosen:
        t = transitions[i]
        before_objs = _get_expected_objects(t.state) if hasattr(t, 'state') else []
        after_objs = _get_expected_objects(t.next_state)

        obj_parts = []
        delta_parts = []
        vel_parts = []
        for otype in tracked:
            after_obj = next((o for o in after_objs if o.get("type") == otype), None)
            before_obj = next((o for o in before_objs if o.get("type") == otype), None)
            if after_obj:
                obj_parts.append(f"{otype}({after_obj.get('x')},{after_obj.get('y')})")
            if before_obj:
                vdx, vdy = before_obj.get("dx"), before_obj.get("dy")
                if vdx is not None and vdy is not None:
                    vel_parts.append(f"v{otype}=({int(vdx)},{int(vdy)})")
            if before_obj and after_obj:
                bx, by = before_obj.get("x"), before_obj.get("y")
                ax, ay = after_obj.get("x"), after_obj.get("y")
                if all(v is not None for v in (bx, by, ax, ay)):
                    dx = int(ax) - int(bx)
                    dy = int(ay) - int(by)
                    delta_parts.append(f"d{otype}=({dx},{dy})")

        after_str = " ".join(obj_parts) if obj_parts else "N/A"
        vel_str = (" ".join(vel_parts) + " ") if vel_parts else ""
        delta_str = " ".join(delta_parts) if delta_parts else ""
        lines.append(f"  t={i} action={t.action} {vel_str}-> {after_str} {delta_str}".rstrip())
    return "\n".join(lines)


def _write_refinement_prompt(store, branch: str, iteration: int, rendered: str) -> str:
    """Persist refinement prompts alongside other prompt_debug artifacts."""
    out_dir = Path(str(store.data_dir)) / "prompt_debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_branch = branch.replace("/", "_")
    out_path = out_dir / f"30_refine_{safe_branch}_iter{iteration}_refine_wm_v1.txt"
    out_path.write_text(rendered, encoding="utf-8")
    return str(out_path)


def refine_world_model(
    candidate: WorldModelCandidate,
    transitions: List[Transition],
    llm,
    prompts,
    store,
    max_iterations: int = 3,
    target_hit_rate: float = 0.95,
    tracked_types: Sequence[str] = ("Player", "Skull", "Key"),
    tolerance: float = 3.0,
    eval_indices: Optional[Sequence[int]] = None,
    entropy_row_dicts: Optional[List[Dict[str, Any]]] = None,
    agent_cfg: Optional[AgentRunConfig] = None,
    game_prompt_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[WorldModelCandidate, List[DiagnosisResult]]:
    """
    Iteratively refine a WM candidate by:
    1. Running it against real transitions
    2. Diagnosing errors
    3. Asking LLM to fix the code
    4. Repeat until hit rate is acceptable or max iterations reached

    Returns the refined candidate and history of diagnoses.
    """
    current_code = candidate.code
    diagnosis_history: List[DiagnosisResult] = []
    best_code = current_code
    best_hit_rate = -1.0
    best_iteration = -1
    last_diagnosed_code: Optional[str] = None

    for iteration in range(max_iterations):
        eval_use: Optional[Sequence[int]] = eval_indices
        lookahead_digest = ""
        lookahead_meta: Dict[str, Any] = {}
        if agent_cfg is not None and entropy_row_dicts:
            _lk_indices, digest, lookahead_meta = prepare_refinement_eval_indices(
                current_code,
                transitions,
                entropy_row_dicts=entropy_row_dicts,
                store=store,
                cfg=agent_cfg,
                refinement_iteration=iteration,
            )
            # Lookahead 分歧块仅用于 prompt；diagnose 仍用 eval_indices（与 entropy_selected.json 一致）
            lookahead_digest = digest or ""
            if lookahead_meta:
                store.log_event("refinement_lookahead_meta", {
                    "iteration": iteration,
                    "branch": candidate.branch.value,
                    **lookahead_meta,
                })

        diagnosis = diagnose_wm(
            current_code, transitions,
            tracked_types=tracked_types,
            tolerance=tolerance,
            eval_indices=eval_use,
            max_steps=None,
        )
        last_diagnosed_code = current_code
        diagnosis_history.append(diagnosis)

        if diagnosis.hit_rate > best_hit_rate:
            best_hit_rate = diagnosis.hit_rate
            best_code = current_code
            best_iteration = iteration

        store.log_event("refinement_diagnosis", {
            "iteration": iteration,
            "branch": candidate.branch.value,
            "hit_rate": diagnosis.hit_rate,
            "error_categories": diagnosis.error_categories,
            "num_examples": len(diagnosis.error_examples),
            "objective": "single_step_injected_plus_lookahead_digest",
            "eval_timesteps": list(eval_use) if eval_use is not None else None,
        })

        if diagnosis.hit_rate >= target_hit_rate:
            store.log_event("refinement_converged", {
                "iteration": iteration,
                "hit_rate": diagnosis.hit_rate,
            })
            break

        if diagnosis.execution_error and "failed to parse" in diagnosis.execution_error:
            store.log_event("refinement_abort", {
                "reason": "code_unparseable",
                "iteration": iteration,
            })
            break

        report = diagnosis.to_report()
        ref_transitions = _format_reference_transitions(transitions, limit=20, indices=eval_use)

        pid = "refine_wm_v1"
        div_block = lookahead_digest or "（未生成 lookahead 分叉表：非 Montezuma、关闭 refinement_use_lookahead_divergence、或导入/运行失败。）"
        rendered = prompts.render(
            pid,
            code=current_code,
            diagnosis=report,
            reference_transitions=ref_transitions,
            lookahead_divergence=div_block,
            **(game_prompt_kwargs or {}),
        )
        store.log_event("refinement_prompt", {
            "iteration": iteration,
            "prompt_length": len(rendered),
            "path": _write_refinement_prompt(store, candidate.branch.value, iteration, rendered),
        })

        resp = llm.call_code(rendered)
        new_code = resp.cleaned_text

        if not new_code or len(new_code) < 50:
            store.log_event("refinement_abort", {
                "reason": "empty_response",
                "iteration": iteration,
            })
            break

        current_code = new_code
        store.write_wm_code(
            f"{candidate.branch.value}_refined_iter{iteration}",
            current_code,
        )

    if current_code != last_diagnosed_code:
        eval_final: Optional[Sequence[int]] = eval_indices
        diagnosis = diagnose_wm(
            current_code, transitions,
            tracked_types=tracked_types,
            tolerance=tolerance,
            eval_indices=eval_final,
            max_steps=None,
        )
        diagnosis_history.append(diagnosis)
        if diagnosis.hit_rate > best_hit_rate:
            best_hit_rate = diagnosis.hit_rate
            best_code = current_code
            best_iteration = max_iterations
        store.log_event("refinement_diagnosis", {
            "iteration": max_iterations,
            "branch": candidate.branch.value,
            "hit_rate": diagnosis.hit_rate,
            "error_categories": diagnosis.error_categories,
            "num_examples": len(diagnosis.error_examples),
            "objective": "single_step_injected_plus_lookahead_digest",
            "final_generated_code": True,
        })

    refined = WorldModelCandidate(
        branch=candidate.branch,
        code=best_code,
        prompt_id="refine_wm_v1",
        version="v1",
        artifacts={
            "refinement_iterations": len(diagnosis_history),
            "final_hit_rate": diagnosis_history[-1].hit_rate if diagnosis_history else 0.0,
            "best_hit_rate": best_hit_rate if best_hit_rate >= 0 else 0.0,
            "best_iteration": best_iteration,
        },
    )

    return refined, diagnosis_history
