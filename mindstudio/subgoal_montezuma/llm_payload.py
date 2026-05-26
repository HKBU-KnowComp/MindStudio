from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

# Payload may still carry Chinese placeholders from run.py; skip injecting experience preamble for these only.
_EXPERIENCE_DISABLED_PREFIXES = (
    "（未启用 --experience-file",
    "(Experience file disabled",
    "`--experience-file` not enabled",
)


def geometry_checkpoint_key_points(geometry_checkpoint: Any) -> List[str]:
    """Short bullets for the `geometry_checkpoint_key_points` JSON array (same timestep as full `geometry_checkpoint`)."""
    if not isinstance(geometry_checkpoint, dict):
        return ["(No geometry_checkpoint object.)"]
    out: List[str] = []
    if not geometry_checkpoint.get("enabled"):
        out.append("Geometry register is disabled or unavailable; rely on visuals and other JSON fields.")
        return out
    vmax = geometry_checkpoint.get("verified_max_subgoal_index")
    try:
        vi = int(vmax)  # type: ignore[arg-type]
    except Exception:
        vi = None
    if vi is None:
        out.append(
            f"verified_max_subgoal_index={vmax}: could not parse as an integer; follow `directive_zh`."
        )
    elif vi <= 0:
        out.append(
            f"verified_max_subgoal_index={vmax}: register has verified no subgoals yet; "
            "do not emit subgoal_2 or higher."
        )
    else:
        out.append(
            f"verified_max_subgoal_index={vmax} (register has verified subgoal_1 through subgoal_{vi})."
        )
    if vi is None:
        out.append("`subgoal` must match `directive_zh` exactly; do not skip ahead to later indices.")
    else:
        nxt = max(1, vi + 1)
        out.append(
            f"Emit `subgoal_{nxt}` until verified; before that, do not output `subgoal_{nxt + 1}` or higher."
        )
    dzh = str(geometry_checkpoint.get("directive_zh") or "").strip()
    if dzh:
        cap = 480
        tail = "..." if len(dzh) > cap else ""
        out.append(f"directive_zh excerpt: {dzh[:cap]}{tail}")
    cm = geometry_checkpoint.get("committed_action_count_when_each_subgoal_verified")
    if isinstance(cm, dict) and cm:
        out.append(
            f"committed_env_steps when each subgoal was verified: {json.dumps(cm, ensure_ascii=False)}"
        )
    return out


def subgoal_execution_failures_key_points(failure_blocks: Any) -> List[str]:
    """One failure blob -> one line (newlines flattened to "|"); truncate if too long."""
    if not isinstance(failure_blocks, list) or not failure_blocks:
        return []
    out: List[str] = []
    for i, blk in enumerate(failure_blocks):
        s = str(blk).strip().replace("\n", " | ")
        if not s:
            continue
        max_len = 900
        if len(s) > max_len:
            s = s[: max_len - 1] + "..."
        out.append(f"#{i + 1} {s}")
    return out


def format_llm_real_lookahead_user_markdown(p: Dict[str, Any]) -> str:
    traj = p.get("full_REAL_trajectory_so_far") or []
    traj_blob = json.dumps(traj if isinstance(traj, list) else [], ensure_ascii=False, indent=2, default=str)

    current_json = json.dumps(
        {
            "goal": p.get("goal"),
            "current_plan": p.get("current_plan"),
            "subgoal_completion_spec": p.get("subgoal_completion_spec"),
            "real_step_index": p.get("real_step_index"),
            "executed_action_history_length": p.get("executed_action_history_length"),
            "executed_action_history": p.get("executed_action_history"),
            "history_tail_actions_only": p.get("history_tail_actions_only"),
            "current_subgoal_hint": p.get("current_subgoal_hint"),
            "geometry_checkpoint": p.get("geometry_checkpoint"),
            "engine_hints": p.get("engine_hints"),
            "fire_commit_chain_len": p.get("fire_commit_chain_len"),
            "REAL_trajectory_summary": p.get("REAL_trajectory_summary"),
            "CURRENT_REAL_all_objects": p.get("CURRENT_REAL_all_objects"),
            "REAL_env_compact_at_plan_time": p.get("REAL_env_compact_at_plan_time"),
            "last_step_REAL_env_feedback": p.get("last_step_REAL_env_feedback"),
        },
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    gkp_blob = json.dumps(
        geometry_checkpoint_key_points(p.get("geometry_checkpoint")),
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    fkp_blob = json.dumps(
        subgoal_execution_failures_key_points(p.get("subgoal_execution_failures_recent")),
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    _def_note = (
        "Each candidate below is the compact hypothetical outcome after a WM rollout from the synced state "
        "(not committed to REAL; counts WM steps)."
        if p.get("lookahead_predictions_are_wm")
        else (
            "Each candidate below is the compact hypothetical outcome of one emulator step from the current frame "
            "(state restored afterward; not yet applied to REAL trajectory)."
        )
    )
    cand_inner: Dict[str, Any] = {
        "lookahead_engine": p.get("lookahead_engine"),
        "fire_commit_chain_len": p.get("fire_commit_chain_len"),
        "wm_lookahead_source": p.get("wm_lookahead_source"),
        "lookahead_note": p.get("lookahead_note") or _def_note,
        "allowed_actions_in_order": p.get("allowed_actions_in_order") or [],
        "action_semantics": p.get("action_semantics") or {},
        "candidate_actions_one_step_REAL_predictions": p.get("candidate_actions_one_step_REAL_predictions") or {},
        "candidate_actions_one_step_REAL_full_predictions": p.get("candidate_actions_one_step_REAL_full_predictions")
        or {},
    }
    if p.get("candidate_actions_one_step_WM_predictions") is not None:
        cand_inner["candidate_actions_one_step_WM_predictions"] = p.get("candidate_actions_one_step_WM_predictions")
    if p.get("candidate_actions_one_step_WM_full_predictions") is not None:
        cand_inner["candidate_actions_one_step_WM_full_predictions"] = p.get("candidate_actions_one_step_WM_full_predictions")
    candidates_blob = json.dumps(cand_inner, ensure_ascii=False, indent=2, default=str)

    s3_hdr = (
        "## 3. Candidate actions (pick strings from allowed_actions_in_order; **WM hypothetical** previews, not live ALE)\n"
        if p.get("lookahead_predictions_are_wm")
        else "## 3. Candidate actions (pick strings from allowed_actions_in_order; REAL hypothetical previews)\n"
    )

    return (
        "## 1. Full REAL trajectory so far (plan from this first)\n"
        "```json\n"
        f"{traj_blob}\n"
        "```\n\n"
        "## 2. CURRENT REAL snapshot (full geometry_checkpoint here; skim bullets in §2b/§2c same timestep)\n"
        "```json\n"
        f"{current_json}\n"
        "```\n\n"
        "## 2b. Geometry checkpoint key points (JSON array; snapshot matches geometry_checkpoint above)\n"
        "```json\n"
        f"{gkp_blob}\n"
        "```\n\n"
        "## 2c. Recent subgoal execution failure key points (JSON array; raw blobs in payload.subgoal_execution_failures_recent;"
        " up to **10** committed REAL steps at end of each)\n"
        "```json\n"
        f"{fkp_blob}\n"
        "```\n\n"
        f"{s3_hdr}"
        "Controls: LEFT/RIGHT walk; UP/DOWN ladder/rope climb; FIRE jump; LEFTFIRE/RIGHTFIRE directional jump.\n"
        "```json\n"
        f"{candidates_blob}\n"
        "```\n\n"
        "## 4. Reply format\n"
        "Answer with JSON only. One-step planner: {\"action\":\"ACTION_NAME\"}; or {\"subgoal\":\"...\",\"actions\":[\"A1\"]}.\n"
    )


def fit_llm_real_lookahead_user_markdown(structured: Dict[str, Any], *, max_body_chars: int) -> Tuple[str, Dict[str, Any]]:
    payload = json.loads(json.dumps(structured, ensure_ascii=False, default=str))
    traj = payload.get("full_REAL_trajectory_so_far")
    if not isinstance(traj, list):
        traj = []

    dropped_trajectory = 0

    def _render() -> str:
        cur = dict(payload)
        cur["full_REAL_trajectory_so_far"] = traj
        return format_llm_real_lookahead_user_markdown(cur)

    md = _render()
    while len(md) > max_body_chars and len(traj) > 8:
        chunk = max(1, min(32, len(traj) // 4))
        traj = traj[chunk:]
        dropped_trajectory += chunk
        md = _render()

    payload["full_REAL_trajectory_so_far"] = traj
    notes: Dict[str, Any] = {}
    if dropped_trajectory:
        notes["full_REAL_trajectory_steps_dropped_oldest"] = dropped_trajectory

    objs_holder = payload.get("CURRENT_REAL_all_objects")
    olist: Optional[List[Any]] = None
    if isinstance(objs_holder, dict):
        olist = objs_holder.get("objects")  # type: ignore[assignment]

    md = _render()
    trim_tail = 0
    while len(md) > max_body_chars and isinstance(olist, list) and len(olist) > 16:
        cut = max(1, len(olist) // 10)
        del olist[-cut:]
        trim_tail += cut
        if isinstance(objs_holder, dict):
            objs_holder["objects_tail_removed_for_budget"] = trim_tail
        md = _render()

    if trim_tail:
        notes["objects_tail_removed_for_budget"] = trim_tail

    full_preds = payload.get("candidate_actions_one_step_REAL_full_predictions")
    if len(md) > max_body_chars and full_preds:
        payload["candidate_actions_one_step_REAL_full_predictions"] = {
            "omitted_for_prompt_budget": True,
            "note": "Compact previews remain in candidate_actions_one_step_REAL_predictions.",
        }
        notes["candidate_actions_one_step_REAL_full_predictions_omitted_for_budget"] = True
        md = _render()

    if len(md) > max_body_chars:
        md = md[:max_body_chars]
        notes["markdown_hard_truncated"] = True

    if notes:
        payload["prompt_budget_notes"] = notes
    return md, payload


def v3_candidate_actions_one_step_real_world(
    full_preds: Any,
    compact_preds: Any,
) -> Any:
    """
    v3 templates use `{candidate_actions_one_step_real_world}`.
    Budget trimming swaps REAL_full for a sentinel dict that is truthy—do not `full or compact`,
    otherwise §3 may lose per-action previews.
    """
    if isinstance(full_preds, dict) and full_preds.get("omitted_for_prompt_budget"):
        return compact_preds or {}
    return full_preds or compact_preds or {}


def build_llm_user_message_real_lookahead(
    user_payload: Dict[str, Any],
    *,
    max_json_chars: int,
    prompt_template: Optional[str] = None,
    plan_chunk_steps: int = 1,
) -> Tuple[str, Dict[str, Any]]:
    body, trimmed = fit_llm_real_lookahead_user_markdown(user_payload, max_body_chars=max(4096, max_json_chars))
    if prompt_template:
        # montezuma_llm_one_step_plan_v3.txt template placeholders
        trimmed["CURRENT_REAL_state"] = {
            "REAL_env_compact_at_plan_time": trimmed.get("REAL_env_compact_at_plan_time"),
            "CURRENT_REAL_all_objects": trimmed.get("CURRENT_REAL_all_objects"),
            "allowed_actions_in_order": trimmed.get("allowed_actions_in_order"),
            "goal": trimmed.get("goal"),
            "current_plan": trimmed.get("current_plan"),
            "current_subgoal_hint": trimmed.get("current_subgoal_hint"),
            "geometry_checkpoint": trimmed.get("geometry_checkpoint"),
            "engine_hints": trimmed.get("engine_hints"),
            "last_step_REAL_env_feedback": trimmed.get("last_step_REAL_env_feedback"),
        }
        trimmed["geometry_checkpoint_key_points"] = geometry_checkpoint_key_points(trimmed.get("geometry_checkpoint"))
        trimmed["subgoal_execution_failures_key_points"] = subgoal_execution_failures_key_points(
            trimmed.get("subgoal_execution_failures_recent") or []
        )
        trimmed["candidate_actions_one_step_real_world"] = v3_candidate_actions_one_step_real_world(
            trimmed.get("candidate_actions_one_step_REAL_full_predictions"),
            trimmed.get("candidate_actions_one_step_REAL_predictions"),
        )
        trimmed["subgoal_completion_spec"] = trimmed.get("subgoal_completion_spec") or {}
        trimmed["accumulated_experience_md"] = (
            str(trimmed.get("accumulated_experience_md") or "").strip() or "(No accumulated experience notes yet.)"
        )
        trimmed["game_plan_block"] = str(
            trimmed.get("game_plan_block") or trimmed.get("current_plan") or ""
        ).strip() or "(No game plan block.)"
        trimmed["patch_actions_hint"] = str(trimmed.get("patch_actions_hint") or "").strip() or "(see allowed_actions_in_order)"
        user_only = rpe._format_prompt_template(prompt_template, trimmed)
        return user_only, trimmed

    if plan_chunk_steps > 1:
        task_line = (
            f"Pick up to {plan_chunk_steps} next REAL env actions toward a short subgoal inferred from §1–§3.\n"
        )
        reply_line = (
            f'Reply ONLY JSON: {{"subgoal":"SHORT_SUBGOAL","actions":["ACTION_1"]}} '
            f"with 1..{plan_chunk_steps} exact action strings from §3.\n\n"
        )
    else:
        task_line = "Pick exactly one next REAL env action.\n"
        reply_line = 'Reply ONLY JSON: {"action":"ACTION_NAME"}.\n\n'
    exp_txt = str(trimmed.get("accumulated_experience_md") or "").strip()
    exp_prefix = ""
    if exp_txt and not exp_txt.startswith(_EXPERIENCE_DISABLED_PREFIXES):
        cap = min(len(exp_txt), max(8000, max(4096, max_json_chars) // 2))
        exp_prefix = "## [0] Experience notes\n" + exp_txt[:cap] + "\n\n---\n\n"
    hdr = "## Task\n" + task_line + reply_line
    return exp_prefix + hdr + body, trimmed

