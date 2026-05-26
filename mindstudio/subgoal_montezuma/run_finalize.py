"""规划 run 收尾：成功模式修正、WM 精度汇总、写 subgoal_exec JSON、关闭环境。"""
from __future__ import annotations

import collections
import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from mindstudio.subgoal_montezuma.llm_wm import LLMWorldModel
from mindstudio.subgoal_montezuma.lookahead_tables import build_llm_wm_one_step_branch_table as _build_llm_wm_one_step_branch_table
# poeworld_wm 延迟导入，避免与 poeworld_wm/branch_table.py → subgoal_montezuma → run.py 的循环引用

from mindstudio.subgoal_montezuma._bootstrap import ensure_repo_scripts_on_syspath, repo_root
from mindstudio.subgoal_montezuma.cli import load_run_config
from mindstudio.subgoal_montezuma.failure_trace import (
    SUBGOAL_FAILURE_EVENTS_CAP,
    failure_trace_lines_from_trajectory,
)
from mindstudio.subgoal_montezuma.game_metrics import (
    GameEpisodeMetrics,
    check_episode_win,
    compute_success_metrics,
    init_episode_metrics,
    normalize_game_key,
    update_episode_metrics_from_env,
    uses_object_win_metrics,
)
from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

try:
    from mindstudio.montezuma_subgoal_is_done_registry import (
        advance_geometry_checkpoint,
        build_mindstu_history_from_trajectory_rows,
        build_runner_state,
        field_level_key_from_objects_snapshot,
    )
except Exception:
    advance_geometry_checkpoint = None  # type: ignore[misc, assignment]
    build_mindstu_history_from_trajectory_rows = None  # type: ignore[misc, assignment]
    build_runner_state = None  # type: ignore[misc, assignment]
    field_level_key_from_objects_snapshot = None  # type: ignore[misc, assignment]

from mindstudio.subgoal_montezuma.constants import (
    FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE,
    FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN,
    SUBGOAL_SPEC_SYSTEM_EN,
    SUBGOAL_SPEC_SYSTEM_ZH,
)
from mindstudio.subgoal_montezuma.experience import (
    default_experience_state as _default_experience_state,
    experience_merge_via_llm as _experience_merge_via_llm,
    experience_sidecar_json_path as _experience_sidecar_json_path,
    load_experience_state_json as _load_experience_state_json,
    render_experience_state_for_prompt as _render_experience_state_for_prompt,
    save_experience_state_json as _save_experience_state_json,
    write_experience_md_mirror as _write_experience_md_mirror,
)
from mindstudio.subgoal_montezuma.lookahead_tables import (
    build_real_one_step_branch_table as _build_real_one_step_branch_table,
    build_wm_one_step_branch_table as _build_wm_one_step_branch_table,
    finalize_wm_next_state_precision_report as _finalize_wm_next_state_precision_report,
    finalize_wm_real_branch_compare_report as _finalize_wm_real_branch_compare_report,
    micro_actions_for_fire_commit as _micro_actions_for_fire_commit,
    normalize_player_xy_tuple as _normalize_player_xy_tuple,
)
from mindstudio.subgoal_montezuma.llm_payload import (
    build_llm_user_message_real_lookahead as _build_llm_user_message_real_lookahead,
)
from mindstudio.subgoal_montezuma.objects_bundle import (
    bundle_initial_real_for_subgoal_spec as _bundle_initial_real_for_subgoal_spec,
)
from mindstudio.subgoal_montezuma.prompt_paths import (
    default_one_step_prompt_template_path,
    default_subgoal_spec_prompt_template_path,
    prompts_assets_directory,
)
from mindstudio.subgoal_montezuma.subgoal_completion_llm import llm_infer_subgoal_completion_spec
from mindstudio.subgoal_montezuma.subgoal_planning_utils import (
    montezuma_subgoal1_platform_heuristic as _montezuma_subgoal1_platform_heuristic,
    normalize_llm_subgoal_id as _normalize_llm_subgoal_id,
    read_subgoal_semantic_block_from_plan_template as _read_subgoal_semantic_block_from_plan_template,
    replay_prefix_in_env as _replay_prefix_in_env,
    subgoal_index_from_id as _subgoal_index_from_id,
    write_subgoal_planning_failure_log as _write_subgoal_planning_failure_log,
)


from mindstudio.subgoal_montezuma.run_session import RunSession


def finalize_run(session: RunSession) -> int:
    """汇总指标、写 JSON、关闭环境。"""
    session.step_error = session.step_error or session.planning_final_error

    if (
        session.cfg.real_success_mode == "episode_total_reward_positive"
        and not session.execution_success
        and session.total_reward > 0
        and not uses_object_win_metrics(session.game_key_run)
    ):
        session.execution_success = True
        session.execution_exit_reason = session.execution_exit_reason or "episode_total_reward_positive_mode"

    wm_prec_summary: Optional[Dict[str, Any]] = None
    if bool(session.cfg.compared_to_real) and session.cfg.lookahead_mode == "wm":
        wm_prec_summary = _finalize_wm_next_state_precision_report(
            session.wm_next_state_precision_buckets,
            skips=dict(session.wm_next_state_precision_skips),
            fire_commit_chain_len=max(1, int(session.cfg.fire_commit_chain_len)),
        )

    wm_br_summary: Optional[Dict[str, Any]] = None
    if bool(session.cfg.wm_real_branch_compare) and session.cfg.lookahead_mode == "wm":
        wm_br_summary = _finalize_wm_real_branch_compare_report(
            session.wm_real_branch_buckets,
            skips=dict(session.wm_real_branch_skips),
            fire_commit_chain_len=max(1, int(session.cfg.fire_commit_chain_len)),
            rounds_all_eight_exact=session.wm_real_branch_rounds_all_eight_exact,
            rounds_full_eight_pairs=session.wm_real_branch_rounds_full_eight_pairs,
        )

    committed = len(session.real_history)
    summary: Dict[str, Any] = {
        "lookahead_mode": session.cfg.lookahead_mode,
        "plan_mode": (
            "llm_subgoal_wm_one_step_branch"
            if session.cfg.lookahead_mode == "wm"
            else "llm_subgoal_real_one_step_branch"
        ),
        "game": session.cfg.game,
        "level": session.cfg.level,
        "seed": session.cfg.seed,
        "bootstrap_actions_len": len(getattr(session, "bootstrap_actions", None) or []),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "log_dir": session.log_dir,
        "progress_log": os.path.abspath(session.progress_log_path),
        "saved_frames_dir": os.path.abspath(session.frames_dir) if session.frames_dir else None,
        "saved_wm_preview_frames_dir": (
            os.path.abspath(session.wm_preview_dir)
            if session.wm_preview_dir and session.cfg.lookahead_mode == "wm" and session.cfg.wm_backend == "exec_py"
            else None
        ),
        "saved_real_lookahead_preview_frames_dir": (
            os.path.abspath(session.wm_preview_dir) if session.wm_preview_dir and session.cfg.lookahead_mode == "real" else None
        ),
        "saved_llm_prompts_dir": os.path.abspath(session.llm_prompt_dir) if session.llm_prompt_dir else None,
        "llm_user_prompt_template_path": session.template_resolved if session.llm_user_prompt_template else None,
        "prompt_language": str(session.cfg.language).lower(),
        "prompt_assets_directory": prompts_assets_directory(session.cfg.language),
        "llm_model": session.cfg.llm_model,
        "llm_plan_chunk_steps": session.cfg.llm_plan_chunk_steps,
        "fire_commit_chain_len": max(1, int(session.cfg.fire_commit_chain_len)),
        "compared_to_real_wm_precision": bool(session.cfg.compared_to_real)
        and (session.cfg.lookahead_mode == "wm"),
        "wm_next_state_prediction_precision_vs_real": wm_prec_summary,
        "wm_real_branch_compare_enabled": bool(session.cfg.wm_real_branch_compare)
        and (session.cfg.lookahead_mode == "wm"),
        "wm_vs_real_parallel_branch_prediction": wm_br_summary,
        "subgoal_completion_spec_phase0": session.subgoal_completion_rubric,
        "subgoal_completion_spec_phase0_meta": session.subgoal_spec_phase0_meta,
        "experience_mirror_md_path": os.path.abspath(session.experience_file_path) if session.experience_enabled else None,
        "experience_state_json_path": os.path.abspath(session.experience_json_path) if session.experience_enabled else None,
        "experience_mode": ("merged_single_entry_per_transition" if session.experience_enabled else "off"),
        "real_success_mode": session.cfg.real_success_mode,
        "max_real_steps": session.cfg.max_real_steps,
        "max_planning_outer_loop_cap": session.max_iterations,
        "lookahead_always": bool(session.cfg.lookahead_always),
        "total_committed_env_steps": committed,
        "total_speculative_env_steps": session.total_speculative,
        "speculative_rollout_wall_time_seconds": round(session.total_speculative_time_s, 6),
        "max_plan_attempts_per_subgoal": session.cfg.max_plan_attempts_per_subgoal,
        "max_subgoal_recovery_cycles": session.cfg.max_subgoal_recovery_cycles,
        "max_deaths_per_subgoal": session.cfg.max_deaths_per_subgoal,
        "subgoal_death_counts": dict(session.subgoal_death_counts),
        "subgoal_recovery_events": session.subgoal_recovery_events,
        "comparison_note": (
            (
                "lookahead_mode=wm：每决策点的 speculative 为在 WM 上消耗的 step() 次数（含 FIRE 宏展开）；"
                "真机 ALE 不执行这些预览步；total_committed_env_steps 仅为真机提交步。"
                + (
                    " 若启用 --wm-real-branch-compare，另计入每拍「整表 ALE 快照 REAL」步数（约为 |A|×FIRE 宏长）。"
                    if bool(session.cfg.wm_real_branch_compare)
                    else ""
                )
            )
            if session.cfg.lookahead_mode == "wm"
            else (
                "WM 版 llm_one_step_wm 在同一决策点仅用 WM 走一步×|A| 次近似前向；"
                "本脚本 lookahead_mode=real 时每决策点 speculative≈|A|·(均含 FIRE 族多步宏分摊) 的 ALE 预览（不计入 committed）。"
                "比值 session.total_speculative / total_committed 可粗略衡量为多付的预览交互。"
            )
        ),
        "death_count": session.death_count,
        "geom_subgoal_checkpoint_enabled": session.geom_ckpt_enabled,
        "geom_subgoal_completed_max_verified_index": session.geom_completed_max,
        "geom_checkpoint_hist_len_after_subgoal_index": dict(session.checkpoint_hist_len_after_geom),
        "execution_success_count": 1 if session.execution_success else 0,
        "execution_exit_reason": session.execution_exit_reason,
        "success_on_field_key_vanish_enabled": session.key_vanish_success_enabled,
        "success_metrics": compute_success_metrics(
            game=session.cfg.game,
            geom_subgoal_completed_max=session.geom_completed_max,
            total_reward=session.total_reward,
            death_count=session.death_count,
            committed_steps=committed,
            episode=session.episode_metrics,
            execution_success=session.execution_success,
        ),
        "episode_metrics": session.episode_metrics.to_extra_dict() if session.episode_metrics else None,
        "results": [
            {
                "plan_id": 0,
                "planning_success": session.step_error is None,
                "plan_length": committed,
                "actions": list(session.real_history),
                "execution_success": session.execution_success,
                "execution_exit_reason": session.execution_exit_reason,
                "steps_taken": committed,
                "total_reward": session.total_reward,
                "terminated": session.last_term,
                "death_like_terminated": session.death_like,
                "llm_steps": session.llm_steps,
                "error": session.step_error,
            }
        ],
    }

    if session.cfg.lookahead_mode == "wm":
        summary["wm_path"] = session.wm_path_abs
        summary["wm_lookahead_source"] = session.cfg.wm_lookahead_source
        summary["wm_backend"] = session.cfg.wm_backend
        if session.cfg.wm_backend == "poe":
            summary["poe_obs_dataset_key"] = session.cfg.poe_obs_dataset_key
            summary["poe_det_world_model"] = not bool(session.cfg.no_poe_det_world_model)

    if session.step_error and summary["results"] and summary["results"][0].get("error") is None:
        summary["results"][0]["error"] = session.step_error

    try:
        session.env.close()
    except Exception:
        pass

    if wm_prec_summary is not None:
        session.prog.info("wm_vs_real_next_xy FINAL_SUMMARY=%s", json.dumps(wm_prec_summary, ensure_ascii=False))
        if not session.cfg.quiet:
            print(
                "\n[wm_vs_real_next_xy] WM 末端坐标完全命中率汇总（详见 JSON wm_next_state_prediction_precision_vs_real）",
                file=sys.stderr,
            )
            print(json.dumps(wm_prec_summary, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)

    if wm_br_summary is not None:
        session.prog.info(
            "wm_real_branch_compare FINAL_SUMMARY=%s", json.dumps(wm_br_summary, ensure_ascii=False)
        )
        if not session.cfg.quiet:
            print(
                "\n[wm_real_branch_compare] WM 全候选 vs ALE 快照 REAL 逐动作坐标命中率（详见 wm_vs_real_parallel_branch_prediction）",
                file=sys.stderr,
            )
            print(json.dumps(wm_br_summary, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)

    out_path = session.cfg.out_json or os.path.join(session.log_dir, f"subgoal_exec_{session.ts}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    session.prog.info("done json=%s", os.path.abspath(out_path))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[ok] JSON: {out_path}", file=sys.stderr)
    print(f"[ok] log_dir: {session.log_dir}", file=sys.stderr)

    return 0
