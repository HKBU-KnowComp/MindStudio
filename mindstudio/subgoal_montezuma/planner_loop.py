"""规划主循环：每轮 observe → lookahead → LLM plan → 真机执行 → 退出判定。"""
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
    micro_actions_for_real_commit as _micro_actions_for_real_commit,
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


from mindstudio.subgoal_montezuma.game_start_warmup import replay_prefix_for_session
from mindstudio.subgoal_montezuma.run_session import RunSession, is_montezuma


def _replay_prefix_for_session(session: RunSession) -> List[str]:
    return replay_prefix_for_session(session.bootstrap_actions, session.real_history)


def _replay_prime_noop_for_session(session: RunSession) -> bool:
    if session.bootstrap_actions:
        return False
    return not bool(session.cfg.no_prime_noop_before_save_frames)


def run_planner_loop(session: RunSession) -> None:
    """主规划外循环（观察 → 前瞻 → LLM → 真机执行 → 退出判定）。"""
    t = -1
    while True:
        t += 1
        if len(session.real_history) >= session.cfg.max_real_steps:
            session.append_subgoal_execution_failure(
                "max_real_steps_reached",
                focus=session.active_declared_subgoal_tracking or session.current_llm_subgoal,
                extra=f"planner_outer_i={t} cap={session.cfg.max_real_steps} committed={len(session.real_history)}",
            )
            break
        if t >= session.max_iterations:
            session.planning_final_error = session.planning_final_error or "max_planning_loop_iterations_hit"
            session.append_subgoal_execution_failure(
                "max_planning_loop_iterations_hit",
                focus=session.active_declared_subgoal_tracking or session.current_llm_subgoal,
                extra=f"planner_outer_i={t} cap={session.max_iterations} committed={len(session.real_history)}",
            )
            break

        # --- round_observe ---
        snap_start = rpe._compact_real_env_state(session.env)
        all_objects_snap = rpe._real_env_all_objects_snapshot(session.env)

        last_step_real: Optional[Dict[str, Any]] = None
        if t > 0 and session.last_snap_start is not None:
            px0 = session.last_snap_start.get("player_xy")
            px1 = snap_start.get("player_xy")
            last_step_real = {
                "last_executed_action": session.real_history[-1],
                "last_reward": float(session.last_reward),
                "last_terminated": bool(session.last_term_flag),
                "last_truncated": bool(session.last_trunc_flag),
                "player_xy_immediately_before_that_action": px0,
                "player_xy_now_after_that_action": px1,
                "real_player_position_changed": px0 != px1,
            }

        traj_note: Dict[str, Any] = {}
        real_traj = list(session.full_real_trajectory_so_far)
        prog_lines = list(session.episode_progress_lines)
        if session.cfg.llm_max_trajectory_steps > 0:
            cap_lines = max(2, session.cfg.llm_max_trajectory_steps * 2)
            if len(prog_lines) > cap_lines:
                omitted = len(prog_lines) - cap_lines
                prog_lines = prog_lines[-cap_lines:]
                traj_note["prior_steps_progress_lines_omitted_oldest"] = omitted
            if len(real_traj) > session.cfg.llm_max_trajectory_steps:
                omitted = len(real_traj) - session.cfg.llm_max_trajectory_steps
                real_traj = real_traj[-session.cfg.llm_max_trajectory_steps :]
                traj_note["full_REAL_trajectory_steps_omitted_oldest"] = omitted

        had_queue = bool(session.llm_plan_queue)
        had_death_wait = bool(session.awaiting_death_reset)
        should_run_lookahead = (not had_death_wait) and (
            bool(session.cfg.lookahead_always) or (not had_queue)
        )

        # --- round_lookahead ---
        t0_roll = time.perf_counter()
        branch_compact: Dict[str, Any] = {}
        branch_full: Dict[str, Any] = {}
        snapshot_mode = ""
        branch_err = "skipped_queued_action"
        speculative_this_round = 0
        wm_branch_compare_row: Optional[Dict[str, Any]] = None
        if should_run_lookahead:
            if session.cfg.lookahead_mode == "wm":
                if session.cfg.wm_backend == "poe":
                    from mindstudio.poeworld_wm.branch_table import build_poe_wm_one_step_branch_table
                    assert session.poe_world_model is not None
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        build_poe_wm_one_step_branch_table(
                            session.poe_world_model,
                            actions=session.actions,
                            real_objects_snapshot=all_objects_snap,
                            noop_action=session.noop_action,
                            fire_commit_chain_len=session.effective_fire_commit_chain_len,
                            lives_from_compact=snap_start,
                            det=not bool(session.cfg.no_poe_det_world_model),
                            prog=session.prog,
                        )
                    )
                elif session.cfg.wm_backend == "llm":
                    assert session.llm_world_model is not None
                    _llm_wm_model = str(session.cfg.llm_wm_model or session.cfg.llm_model or "").strip()
                    _llm_wm_base_url = str(session.cfg.llm_wm_base_url or session.cfg.llm_base_url or "").strip()
                    _llm_wm_api_key = str(
                        session.cfg.llm_wm_api_key
                        or os.environ.get("DEEPINFRA_API_KEY", "")
                        or ""
                    ).strip()
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        _build_llm_wm_one_step_branch_table(
                            llm_wm=session.llm_world_model,
                            current_state_dict=all_objects_snap,
                            actions=session.actions,
                            lives_fallback=snap_start.get("lives"),
                            model=_llm_wm_model,
                            api_key=_llm_wm_api_key,
                            base_url=_llm_wm_base_url,
                            temperature=float(session.cfg.llm_wm_temperature),
                            max_tokens=int(session.cfg.llm_wm_max_tokens),
                            prog=session.prog,
                        )
                    )
                else:
                    assert session.wm_ns is not None and session.init_fn is not None and session.step_fn is not None
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        _build_wm_one_step_branch_table(
                            init_fn=session.init_fn,
                            step_fn=session.step_fn,
                            wm_ns=session.wm_ns,
                            actions=session.actions,
                            real_history=session.real_history,
                            real_objects_snapshot=all_objects_snap,
                            noop_action=session.noop_action,
                            fire_commit_chain_len=session.effective_fire_commit_chain_len,
                            wm_lookahead_source=str(session.cfg.wm_lookahead_source),
                            lives_from_compact=snap_start,
                            prog=session.prog,
                            wm_preview_frame_dir=session.wm_preview_dir,
                            wm_preview_basename=(
                                f"planner_{t:04d}_committed_{len(session.real_history):04d}"
                                if session.wm_preview_dir
                                else ""
                            ),
                        )
                    )
            else:
                branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                    _build_real_one_step_branch_table(
                        session.env,
                        session.actions,
                        session.prog,
                        noop_action=session.noop_action,
                        fire_commit_chain_len=session.effective_fire_commit_chain_len,
                        real_preview_frame_dir=session.wm_preview_dir,
                        real_preview_basename=(
                            f"planner_{t:04d}_committed_{len(session.real_history):04d}"
                            if session.wm_preview_dir
                            else ""
                        ),
                        replay_seed=session.cfg.seed,
                        replay_level_id=session.cfg.level,
                        replay_prefix_actions=_replay_prefix_for_session(session),
                        replay_prime_noop=_replay_prime_noop_for_session(session),
                        branch_env=session.preview_env,
                    )
                )
            session.total_speculative += speculative_this_round
        roll_dt = time.perf_counter() - t0_roll
        if should_run_lookahead:
            session.total_speculative_time_s += roll_dt

        if (
            should_run_lookahead
            and session.cfg.lookahead_mode == "wm"
            and branch_err == ""
            and branch_compact
        ):
            wm_xy_log: Dict[str, Any] = {}
            for ak, av in branch_compact.items():
                if isinstance(av, dict):
                    if av.get("player_xy") is not None:
                        wm_xy_log[ak] = av.get("player_xy")
                    elif av.get("rollout_error"):
                        wm_xy_log[ak] = {"error": av.get("rollout_error")}
                    else:
                        wm_xy_log[ak] = av
                else:
                    wm_xy_log[ak] = av
            _src_tag = (
                "poe_checkpoint+current_real_objects"
                if session.cfg.wm_backend == "poe"
                else str(session.cfg.wm_lookahead_source)
            )
            session.prog.info(
                "wm_lookahead parallel_branch_end_xy planner_i=%s committed=%s source=%s real_player_xy=%s "
                "wm_steps=%s per_action=%s "
                "（各键=从本拍同一 WM 起点独立 rollout 一条候选含宏后的终点；不是先 NOOP 再串其它动作。）",
                t,
                len(session.real_history),
                _src_tag,
                snap_start.get("player_xy"),
                speculative_this_round,
                json.dumps(wm_xy_log, ensure_ascii=False),
            )

        if (
            bool(session.cfg.wm_real_branch_compare)
            and should_run_lookahead
            and session.cfg.lookahead_mode == "wm"
        ):
            if branch_err or not branch_compact:
                session.wm_real_branch_skips["skipped_wm_branch_error_or_empty"] += 1
                wm_branch_compare_row = {
                    "counted": False,
                    "reason": "wm_branch_error_or_empty",
                    "branch_error": branch_err,
                }
            else:
                real_cmp: Dict[str, Any]
                _real_full_unused: Dict[str, Any]
                real_branch_err: str
                real_spec_steps = 0
                real_cmp, _real_full_unused, _rmode_unused, real_branch_err, real_spec_steps = (
                    _build_real_one_step_branch_table(
                        session.env,
                        session.actions,
                        session.prog,
                        noop_action=session.noop_action,
                        fire_commit_chain_len=session.effective_fire_commit_chain_len,
                        replay_seed=session.cfg.seed,
                        replay_level_id=session.cfg.level,
                        replay_prefix_actions=_replay_prefix_for_session(session),
                        replay_prime_noop=_replay_prime_noop_for_session(session),
                        branch_env=session.preview_env,
                    )
                )
                session.total_speculative += real_spec_steps
                if real_branch_err:
                    session.wm_real_branch_skips["real_branch_error"] += 1
                    wm_branch_compare_row = {
                        "counted": False,
                        "reason": "real_branch_error",
                        "error": real_branch_err,
                    }
                else:
                    def _br_bump(act_key: str, hit: bool) -> None:
                        b = session.wm_real_branch_buckets.setdefault(
                            act_key, {"n": 0, "exact_hits": 0}
                        )
                        b["n"] += 1
                        if hit:
                            b["exact_hits"] += 1

                    per_hit: Dict[str, Any] = {}
                    comparable: Dict[str, bool] = {}
                    for act_k in session.actions:
                        wm_ent = branch_compact.get(act_k)
                        r_ent = real_cmp.get(act_k)
                        skip_wm = isinstance(wm_ent, dict) and wm_ent.get("rollout_error")
                        skip_r = isinstance(r_ent, dict) and r_ent.get("rollout_error")
                        wm_xy = (
                            None
                            if skip_wm
                            else _normalize_player_xy_tuple(
                                wm_ent.get("player_xy") if isinstance(wm_ent, dict) else None  # type: ignore[union-attr]
                            )
                        )
                        re_xy = (
                            None
                            if skip_r
                            else _normalize_player_xy_tuple(
                                r_ent.get("player_xy") if isinstance(r_ent, dict) else None  # type: ignore[union-attr]
                            )
                        )
                        if wm_xy is None or re_xy is None:
                            per_hit[act_k] = {
                                "hit": None,
                                "wm_xy": list(wm_xy) if wm_xy else None,
                                "real_xy": list(re_xy) if re_xy else None,
                                "skip_wm_error": bool(skip_wm),
                                "skip_real_error": bool(skip_r),
                            }
                            continue
                        hit = wm_xy == re_xy
                        comparable[act_k] = bool(hit)
                        per_hit[act_k] = {
                            "hit": bool(hit),
                            "wm_xy": [wm_xy[0], wm_xy[1]],
                            "real_xy": [re_xy[0], re_xy[1]],
                        }
                        _br_bump(act_k, hit)
                        _br_bump("__ALL__", hit)
                    nf = len(session.actions)
                    if len(comparable) == nf and comparable and all(comparable.values()):
                        session.wm_real_branch_rounds_all_eight_exact += 1
                    if len(comparable) == nf:
                        session.wm_real_branch_rounds_full_eight_pairs += 1
                    wm_branch_compare_row = {
                        "counted": True,
                        "pairwise_hits": sum(1 for v in comparable.values() if v),
                        "pairwise_total": len(comparable),
                        "all_actions_exact": bool(
                            len(comparable) == nf and comparable and all(comparable.values())
                        ),
                        "per_action": per_hit,
                        "ale_speculative_steps_this_compare": real_spec_steps,
                    }
                    session.prog.info(
                        "wm_real_branch_compare planner_i=%s committed=%s pairwise=%s/%s all_eight_exact=%s per_action_hit=%s",
                        t,
                        len(session.real_history),
                        wm_branch_compare_row["pairwise_hits"],
                        wm_branch_compare_row["pairwise_total"],
                        wm_branch_compare_row["all_actions_exact"],
                        json.dumps({a: comparable.get(a) for a in session.actions}, ensure_ascii=False),
                    )

        sg1_done_h = False
        sg1_diag: Dict[str, Any] = {}
        if is_montezuma(session):
            if session.geom_ckpt_enabled and session.geom_completed_max <= 0:
                _geom_directive_zh = (
                    "几何检查点：`verified_max_subgoal_index`=0（寄存器尚未验证通过任何子目标）。"
                    "**输出 JSON 的 `subgoal` 不得抢跑**：在索引未递增前勿写 `subgoal_2` 及更后。"
                    "可依画面规划，但序号须与真实几何进度一致；仅凭「感觉」不算完成。"
                )
            elif session.geom_ckpt_enabled and session.geom_completed_max >= 8:
                _geom_directive_zh = (
                    "几何检查点：已寄存器验证 subgoal_1..subgoal_8；请聚焦夺取钥匙或终局。"
                    "未满足终局几何时勿主观宣告通关。"
                )
            elif session.geom_ckpt_enabled:
                _geom_directive_zh = (
                    f"几何检查点：**寄存器已确认完成** subgoal_1..subgoal_{session.geom_completed_max}（硬性事实）。"
                    f"下一轮 **`subgoal` 必须对齐** subgoal_{session.geom_completed_max + 1}（或与该进度相容的语义），"
                    "在寄存器把 subgoal_{session.geom_completed_max + 1} 验证通过之前，**禁止**把 `subgoal` 写成 "
                    f"`subgoal_{session.geom_completed_max + 2}` 或更后编号——「快完成了」不等于已完成。"
                    "若与文字子目标描述矛盾，以本几何进度为准。"
                )
            else:
                _geom_directive_zh = "几何检查点：未启用或模块未载入；仅以启发式与其它字段为准。"

            sg1_done_h, sg1_diag = _montezuma_subgoal1_platform_heuristic(snap_start, branch_compact or {})
            engine_hints = {
                "montezuma_heuristic_subgoal_1_platform_likely_done": sg1_done_h,
                "montezuma_heuristic_subgoal_1_detail": sg1_diag,
                "declared_tracking_subgoal_id": session.active_declared_subgoal_tracking,
                "plan_attempt_counts_by_subgoal": dict(session.plan_attempt_counts),
                "subgoal_death_counts_by_subgoal": dict(session.subgoal_death_counts),
                "max_plan_attempts_per_subgoal_cfg": session.cfg.max_plan_attempts_per_subgoal,
                "subgoal_recovery_cycles_so_far": len(session.subgoal_recovery_events),
                "hint": (
                    "若 heuristic_subgoal_1_platform_likely_done=true，通常应切换到 subgoal_2；"
                    "若仍宣称 subgoal_1 则可能少/多步走错（常见多按一次 DOWN 或未到平台却已切目标）。"
                ),
                "geometry_checkpoint_enabled": session.geom_ckpt_enabled,
                "geom_verified_subgoal_max_index": session.geom_completed_max,
                "geom_committed_lens_when_verified_by_subgoal_index": dict(
                    session.checkpoint_hist_len_after_geom
                ),
                "geometry_checkpoint_directive_zh": _geom_directive_zh,
            }
        else:
            _geom_directive_zh = ""
            engine_hints = {"game": session.game_key_run, "montezuma_subgoal_planner": False}

        fc_len_cfg = session.effective_fire_commit_chain_len
        if not should_run_lookahead:
            if had_death_wait:
                lookahead_note_zh = "本步未运行候选动作分支表（死亡后强制单步/等待恢复）。"
            elif had_queue:
                lookahead_note_zh = (
                    "本步未运行候选动作分支表（上一规划队列仍待执行）。"
                    "可加 --lookahead-always 在队列非空时仍跑 WM/REAL 前瞻。"
                )
            else:
                lookahead_note_zh = "本步未运行候选动作分支表。"
        elif session.cfg.lookahead_mode == "wm":
            if session.cfg.wm_backend == "poe":
                _poe_intro = (
                    "下列后果为从**当前真机物体列表快照**构造 PoE ObjList 后，"
                    f"在 PoEWorld 组合 WorldModel（checkpoint：`{session.wm_path_abs}`）上 hypothetical rollout；"
                    "非 exec_py 沙箱，也未在 ALE 上做快照分支。\n"
                )
                if fc_len_cfg > 1:
                    lookahead_note_zh = _poe_intro + (
                        f"- **每个候选**：连续 **{fc_len_cfg}** 步按住同一动作（hold）；"
                        "§3 为微序列**末尾**状态。\n"
                        f"- 初始化合成用观测键：`{session.cfg.poe_obs_dataset_key}`（与 poe-world `data/atari.py` 一致）。"
                        "\n提示：本节 PoE K 帧与真机提交均采用 hold 语义。"
                    )
                else:
                    lookahead_note_zh = _poe_intro + (
                        f"- 初始化合成用观测键：`{session.cfg.poe_obs_dataset_key}`。"
                    )
            elif fc_len_cfg > 1:
                lookahead_note_zh = (
                    "下列后果为从当前同步状态起在**世界模型 WM** 上 hypothetical 执行的结果（未写入真机 trajectory；"
                    "统计口径计作 WM step 次数）。\n"
                    f"- **每个候选动作**：连续 **{fc_len_cfg}** 步按住同一动作（hold）；§3 compact 为该微序列**最后一帧**。\n"
                    "**注意：**真机提交与 WM 预览采用同一 hold 语义，便于直接对齐比较。\n"
                    f"- WM 起点：`--wm-lookahead-source={session.cfg.wm_lookahead_source}`。"
                )
            else:
                lookahead_note_zh = (
                    "下列每个候选动作为：在 WM 上对当前同步状态做单步 hypothetical step 后的紧凑结果；"
                    f"未写入真机。WM 起点 `--wm-lookahead-source={session.cfg.wm_lookahead_source}`。"
                )
        elif fc_len_cfg > 1:
            lookahead_note_zh = (
                "下列后果为从当前帧起在真实仿真器中 hypothetical 执行后的结果（仿真完毕已恢复原状态，未写入真实 trajectory）。\n"
                f"- **每个候选**：**连续 {fc_len_cfg} 步**按住同一动作（hold）；§3 compact 为该序列**最后一帧**状态。\n"
                "**注意：**真机提交同样使用 hold K 帧，与本节预览语义一致。\n"
            )
        else:
            lookahead_note_zh = (
                "下列每个候选动作为：从当前帧起在真实仿真器上做一步 hypothetical step 后的结果；"
                "仿真后已恢复原状态，尚未在真实 trajectory 上执行。"
            )

        _lookahead_engine_tag = (
            "none_queued_or_death_wait"
            if not should_run_lookahead
            else (
                "poe_wm_branch"
                if session.cfg.lookahead_mode == "wm" and session.cfg.wm_backend == "poe"
                else (
                    "llm_wm_branch"
                    if session.cfg.lookahead_mode == "wm" and session.cfg.wm_backend == "llm"
                    else ("wm_branch" if session.cfg.lookahead_mode == "wm" else "ale_snapshot_branch")
                )
            )
        )

        # --- round_llm_plan ---
        user_payload: Dict[str, Any] = {
            "goal": session.goal_txt,
            "current_plan": session.effective_current_plan or session.cfg.llm_current_plan_text,
            "game_plan_block": session.effective_current_plan or session.cfg.llm_current_plan_text,
            "patch_actions_hint": str(session.game_prompt_settings.get("patch_actions") or "").strip(),
            "subgoal_completion_spec": session.subgoal_completion_rubric,
            "planner_iteration_index": t,
            "real_step_index": t,
            "plan_chunk_steps": max(1, session.cfg.llm_plan_chunk_steps),
            "fire_commit_chain_len": fc_len_cfg,
            "lookahead_note": lookahead_note_zh,
            "lookahead_engine": _lookahead_engine_tag,
            "lookahead_snapshot_mode": snapshot_mode if snapshot_mode else None,
            "lookahead_branch_error": branch_err if branch_err and branch_err != "skipped_queued_action" else None,
            "death_count": session.death_count,
            "awaiting_death_reset": session.awaiting_death_reset,
            "initial_player_xy": session.initial_player_xy,
            "geometry_checkpoint": (
                {
                    "enabled": session.geom_ckpt_enabled,
                    "verified_max_subgoal_index": session.geom_completed_max,
                    "committed_action_count_when_each_subgoal_verified": dict(
                        session.checkpoint_hist_len_after_geom
                    ),
                    "directive_zh": _geom_directive_zh,
                }
                if is_montezuma(session)
                else {"enabled": False}
            ),
            "executed_action_history_length": len(session.real_history),
            "executed_action_history": list(session.real_history),
            "history_tail_actions_only": list(session.real_history[-16:]),
            "queued_actions_from_previous_llm_plan": list(session.llm_plan_queue),
            "lookahead_always": bool(session.cfg.lookahead_always),
            "current_llm_subgoal": session.current_llm_subgoal,
            "current_subgoal_hint": (
                rpe._infer_montezuma_subgoal_hint(snap_start, all_objects_snap)
                if is_montezuma(session)
                else "根据 current_plan 与 CURRENT_REAL_all_objects 规划下一步；无需 Montezuma 子目标编号。"
            ),
            "REAL_trajectory_summary": rpe._summarize_real_trajectory_for_prompt(session.full_real_trajectory_so_far),
            "full_REAL_trajectory_so_far": real_traj,
            "CURRENT_REAL_all_objects": all_objects_snap,
            "REAL_env_compact_at_plan_time": snap_start,
            "allowed_actions_in_order": list(session.actions),
            "action_semantics": (
                {a: rpe._montezuma_action_semantics().get(a, "") for a in session.actions}
                if is_montezuma(session)
                else {}
            ),
            "candidate_actions_one_step_REAL_predictions": branch_compact,
            "candidate_actions_one_step_REAL_full_predictions": branch_full,
            "lookahead_predictions_are_wm": session.cfg.lookahead_mode == "wm",
            "wm_backend": session.cfg.wm_backend if session.cfg.lookahead_mode == "wm" else None,
            "poe_obs_dataset_key": (
                session.cfg.poe_obs_dataset_key if session.cfg.lookahead_mode == "wm" and session.cfg.wm_backend == "poe" else None
            ),
            "lookahead_preview_disclaimer_zh_raw": (
                " **注意：【3】中键名 candidate_actions_one_step_REAL_* 沿用 v3 模板；当 lookahead_engine=wm_branch 时其内为 WM 预测，可能与真机不一致；请以【2】真机状态为准。**"
                if session.cfg.lookahead_mode == "wm"
                else ""
            ),
            "wm_lookahead_source": session.cfg.wm_lookahead_source if session.cfg.lookahead_mode == "wm" else None,
            "wm_path": session.wm_path_abs if session.cfg.lookahead_mode == "wm" else None,
            "candidate_actions_one_step_WM_predictions": (
                branch_compact if session.cfg.lookahead_mode == "wm" else None
            ),
            "candidate_actions_one_step_WM_full_predictions": (
                branch_full if session.cfg.lookahead_mode == "wm" else None
            ),
            "lookahead_wall_time_seconds_last_round": float(roll_dt),
            "lookahead_speculative_env_steps_last_round": speculative_this_round,
            **traj_note,
            "last_step_REAL_env_feedback": last_step_real,
            "engine_hints": engine_hints,
            "accumulated_experience_md": (
                _render_experience_state_for_prompt(
                    session.experience_state,
                    max_chars=max(4096, int(session.cfg.experience_inject_max_chars)),
                )
                if session.experience_enabled
                else "（未启用 --experience-file。）"
            ),
            "subgoal_execution_failures_recent": list(session.subgoal_execution_failures),
        }

        user_text, payload_as_sent = _build_llm_user_message_real_lookahead(
            user_payload,
            max_json_chars=max(4096, session.cfg.llm_context_max_chars),
            prompt_template=session.llm_user_prompt_template,
            plan_chunk_steps=max(1, session.cfg.llm_plan_chunk_steps),
        )

        raw = ""
        session.plan_generated_this_step = False
        session.llm_plan_actions_this_call = []
        prompt_paths: Optional[Dict[str, str]] = None
        current_frame_image_path: Optional[str] = None
        waiting_after_death = False
        forced_action_reason: Optional[str] = None
        next_action: Optional[str] = None

        if session.awaiting_death_reset and rpe._xy_near(snap_start.get("player_xy"), session.initial_player_xy):
            session.awaiting_death_reset = False
            session.current_llm_subgoal = None

        if session.awaiting_death_reset:
            waiting_after_death = True
            next_action = session.noop_action
        elif session.llm_plan_queue:
            next_action = session.llm_plan_queue.pop(0)
        elif branch_err not in ("", "skipped_queued_action"):
            session.prog.error("lookahead failed: %s", branch_err)
            session.step_error = branch_err
            session.llm_steps.append({"real_step": t, "error": branch_err, "lookahead_predictions": branch_compact})
            break
        else:
            if session.llm_frame_image_dir:
                frame_path = os.path.join(session.llm_frame_image_dir, f"step_{t:04d}.png")
                if rpe._save_frame_png(session.env, frame_path, session.prog):
                    current_frame_image_path = frame_path

            if session.llm_prompt_dir:
                prompt_paths = rpe._save_llm_turn_prompt_files(
                    session.llm_prompt_dir,
                    planner_loop_index=t,
                    system=session.sys_m,
                    user_message=user_text,
                    context_payload=payload_as_sent,
                    context_before_budget=json.loads(json.dumps(user_payload, ensure_ascii=False, default=str)),
                    model=session.cfg.llm_model,
                    temperature=session.cfg.llm_temperature,
                    current_frame_image_path=current_frame_image_path,
                )

            try:
                raw = rpe._llm_chat_openai_compatible(
                    system=session.sys_m,
                    user=user_text,
                    model=session.cfg.llm_model,
                    temperature=session.cfg.llm_temperature,
                    max_tokens=session.cfg.llm_max_tokens,
                    base_url=session.cfg.llm_base_url,
                    api_key=session.api_key,
                    image_path=current_frame_image_path,
                )
            except Exception as ex:
                session.step_error = f"llm call failed: {ex}"
                session.prog.error("llm t=%s %s", t, ex)
                session.llm_steps.append({"real_step": t, "error": session.step_error})
                break

            parsed_subgoal, parsed_actions = rpe._extract_llm_action_plan(
                raw,
                session.actions,
                max_actions=max(1, session.cfg.llm_plan_chunk_steps),
            )
            if parsed_actions:
                if is_montezuma(session):
                    new_sg = _normalize_llm_subgoal_id(parsed_subgoal, raw)
                    old_tr = session.active_declared_subgoal_tracking
                if is_montezuma(session) and old_tr is not None and new_sg != old_tr:
                    session.checkpoint_after_subgoal[old_tr] = len(session.real_history)
                    if session.experience_enabled:
                        seg = session.full_real_trajectory_so_far[session.experience_traj_anchor_list[0] :]
                        seg_json = json.dumps(seg, ensure_ascii=False, default=str)
                        if len(seg_json) > 12000:
                            seg_json = seg_json[-12000:]
                        plog = "\n".join(session.progress_human_mirror[-42:])
                        session.merge_experience_transition(
                            old_tr,
                            new_sg,
                            (
                                f"事件=declared_shift {old_tr}->{new_sg}; planner_t={t}; "
                                f"player_xy_plan≈{snap_start.get('player_xy')}; committed_len={len(session.real_history)}。\n"
                                f"progress_mirror:\n{plog}\n"
                                f"REAL_traj_segment_json:\n{seg_json}\n"
                                "请将本段压成**单段**更新到该转移键；若先前笔记与坐标事实矛盾请直接改正。"
                            ),
                        )
                        session.experience_traj_anchor_list[0] = len(session.full_real_trajectory_so_far)

                    session.active_declared_subgoal_tracking = new_sg
                    session.plan_attempt_counts[new_sg] = session.plan_attempt_counts.get(new_sg, 0) + 1
                    violating_cnt = session.plan_attempt_counts[new_sg]

                    if violating_cnt > max(1, session.cfg.max_plan_attempts_per_subgoal):
                        fk = _subgoal_index_from_id(new_sg) or 1
                        replay_actions: List[str] = []
                        if fk > 1:
                            prev_k = fk - 1
                            pk = f"subgoal_{prev_k}"
                            end_idx = session.checkpoint_after_subgoal.get(pk)
                            if end_idx is None:
                                session.prog.warning(
                                    "recovery_missing_checkpoint_after=%s replay_empty subgoal_recovery",
                                    pk,
                                )
                                replay_actions = []
                            else:
                                replay_actions = list(session.real_history[: int(end_idx)])
                        recover_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        failure_log_path = os.path.join(
                            session.log_dir, f"subgoal_plan_fail_{new_sg}_{recover_tag}.log"
                        )
                        tail_llm_steps = session.llm_steps[-40:] if len(session.llm_steps) > 40 else list(session.llm_steps)
                        analytic = [
                            f"规划 LLM 在 {session.cfg.max_plan_attempts_per_subgoal} 轮内仍将焦点放在 {new_sg}。",
                            f"快照时 player_xy={snap_start.get('player_xy')} heuristic_sg1_platform_done={sg1_done_h} detail={sg1_diag}",
                            "建议：若在平台带(y>=114)且 DOWN 预览 y 不降，应考虑 subgoal_2；常为少走/多做一步 DOWN。",
                        ]
                        replay_summary = {
                            "replay_action_count": len(replay_actions),
                            "replay_tail_actions_preview": replay_actions[-24:] if replay_actions else [],
                            "checkpoint_table": dict(session.checkpoint_after_subgoal),
                        }
                        plan_fail_trace = failure_trace_lines_from_trajectory(session.full_real_trajectory_so_far)
                        _write_subgoal_planning_failure_log(
                            path=failure_log_path,
                            failed_sg=new_sg,
                            attempts_used=violating_cnt,
                            max_attempts=session.cfg.max_plan_attempts_per_subgoal,
                            replay_prefix_summary=replay_summary,
                            analytic_lines=analytic,
                            llm_tail=tail_llm_steps,
                            committed_action_trace_text=plan_fail_trace,
                        )

                        if len(session.subgoal_recovery_events) >= max(1, session.cfg.max_subgoal_recovery_cycles):
                            session.planning_final_error = (
                                f"SUBGOAL_PLANNING_EXHAUSTED:{new_sg}:max_recovery_cycles="
                                f"{session.cfg.max_subgoal_recovery_cycles}:see {failure_log_path}"
                            )
                            session.step_error = session.planning_final_error
                            session.prog.error(session.planning_final_error)
                            session.llm_steps.append(
                                {
                                    "real_step": t,
                                    "subgoal_recovery_cap": True,
                                    "failed_subgoal": new_sg,
                                    "failure_log": failure_log_path,
                                }
                            )
                            break

                        session.prog.warning(
                            "subgoal_recovery subgoal=%s replay_len=%s log=%s",
                            new_sg,
                            len(replay_actions),
                            failure_log_path,
                        )
                        _replay_prefix_in_env(session.env, replay_actions, level=session.cfg.level, seed=session.cfg.seed)

                        old_hist = len(session.real_history)
                        session.real_history = list(replay_actions)
                        session.llm_plan_queue.clear()
                        session.current_llm_subgoal = None
                        session.active_declared_subgoal_tracking = None
                        session.plan_attempt_counts.clear()
                        ck_snap_before_recovery_clear = dict(session.checkpoint_after_subgoal)
                        session.checkpoint_after_subgoal.clear()
                        session.last_snap_start = None
                        session.last_reward = 0.0
                        session.last_term_flag = False
                        session.last_trunc_flag = False
                        session.awaiting_death_reset = False
                        session.episode_progress_lines.append(
                            f"RECOVERY t={t} failed_focus={new_sg} replay={len(session.real_history)} log={failure_log_path} "
                            f"(cleared traj prompt tail; abandoned pre-replay hist_len={old_hist})"
                        )
                        session.full_real_trajectory_so_far.clear()
                        if session.experience_enabled:
                            session.experience_traj_anchor_list[0] = 0
                            session.progress_human_mirror.clear()
                            session.merge_experience_recovery(
                                json.dumps(
                                    {
                                        "explanation_zh": (
                                            "规划 recovery：session.real_history 截断并重放；replay 静默，progress log 无缺行。"
                                        ),
                                        "recovery_ev": {
                                            "planner_iteration": t,
                                            "failed_subgoal": new_sg,
                                            "plan_llm_attempts_when_triggered": violating_cnt,
                                            "replay_action_count": len(replay_actions),
                                            "failure_log_path": failure_log_path,
                                            "abandoned_history_len": old_hist,
                                        },
                                        "replay_tail_actions": replay_actions[-40:] if replay_actions else [],
                                        "checkpoint_snap": ck_snap_before_recovery_clear,
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                    default=str,
                                )
                            )
                        recovery_ev = {
                            "planner_iteration": t,
                            "failed_subgoal": new_sg,
                            "plan_llm_attempts_when_triggered": violating_cnt,
                            "replay_action_count": len(replay_actions),
                            "failure_log_path": failure_log_path,
                            "recovery_index": len(session.subgoal_recovery_events) + 1,
                        }
                        session.subgoal_recovery_events.append(recovery_ev)
                        session.llm_steps.append(
                            {
                                "real_step": t,
                                "recovery_event": True,
                                "recovery_detail": recovery_ev,
                            }
                        )
                        continue

                session.llm_plan_id += 1
                session.current_llm_subgoal = parsed_subgoal if is_montezuma(session) else None
                session.llm_plan_queue = list(parsed_actions)
                session.llm_plan_actions_this_call = list(parsed_actions)
                session.plan_generated_this_step = True
                next_action = session.llm_plan_queue.pop(0)
            else:
                session.prog.warning("llm parse fail t=%s raw_head=%s", t, raw[:400])
                if session.cfg.single_step_fallback == "noop":
                    next_action = session.noop_action
                elif session.cfg.single_step_fallback == "random":
                    next_action = session.rng.choice(list(session.actions))
                else:
                    session.llm_steps.append({"real_step": t, "fallback": "stop", "llm_raw": raw[:2000]})
                    break

        assert next_action is not None
        if is_montezuma(session):
            forced_action, forced_reason = rpe._forced_action_for_real_state(snap_start, session.actions)
            if forced_action and next_action != forced_action:
                forced_action_reason = forced_reason
                session.llm_plan_queue.clear()
                session.current_llm_subgoal = "下梯子到平台"
                next_action = forced_action

        # --- round_execute_on_env ---
        fc_live = session.effective_fire_commit_chain_len
        micro_plan_exec = _micro_actions_for_real_commit(
            next_action,
            session.noop_action,
            fc_live,
            montezuma_style=is_montezuma(session),
        )

        accumulated_reward_iter = 0.0
        iteration_micro_actions_done: List[str] = []
        micro_step_exc_break = False

        iteration_snap_after: Optional[Dict[str, Any]] = None

        death_event_final = False
        subgoal_death_cap_hit = False

        last_mic_reward = 0.0
        last_mic_terminated = False
        last_mic_truncated = False
        lives_here_before_PRIMARY: Any = snap_start.get("lives")
        lives_after_FINAL: Any = snap_start.get("lives")

        replay_snap_fixed = False

        for mic_i, mic_action in enumerate(micro_plan_exec):
            if len(session.real_history) >= session.cfg.max_real_steps:
                break

            snap_before_mic = rpe._compact_real_env_state(session.env)
            lives_here_before = snap_before_mic.get("lives")
            if mic_i == 0:
                lives_here_before_PRIMARY = lives_here_before

            try:
                _st, reward, terminated, truncated, _info = session.env.step(mic_action)
            except Exception as ex:
                session.step_error = f"env.step failed: {ex}"
                session.llm_steps.append({"real_step": t, "action": mic_action, "error": session.step_error})
                micro_step_exc_break = True
                break

            session.real_history.append(mic_action)
            iteration_micro_actions_done.append(mic_action)
            snap_after_real = rpe._compact_real_env_state(session.env)
            iteration_snap_after = snap_after_real
            lives_here_after = snap_after_real.get("lives")

            accumulated_reward_iter += float(reward)
            last_mic_reward = float(reward)
            last_mic_terminated = bool(terminated)
            last_mic_truncated = bool(truncated)
            lives_after_FINAL = lives_here_after

            _committed = len(session.real_history)
            _sg_ix = (
                _subgoal_index_from_id(session.active_declared_subgoal_tracking)
                if session.active_declared_subgoal_tracking
                else None
            )
            if _sg_ix is not None:
                _sg_prog: Any = _sg_ix
            elif session.active_declared_subgoal_tracking:
                _sg_prog = session.active_declared_subgoal_tracking
            elif session.current_llm_subgoal:
                _sg_prog = session.current_llm_subgoal
            else:
                _sg_prog = "-"
            session.prog.info(
                "committed=%s planner_i=%s subgoal=%s action=%s player=%s lives=%s",
                _committed,
                t,
                _sg_prog,
                mic_action,
                snap_after_real.get("player_xy"),
                lives_here_after,
            )
            death_focus_snap = session.active_declared_subgoal_tracking or session.current_llm_subgoal
            if session.experience_enabled:
                session.progress_human_mirror.append(
                    f"committed={_committed} planner_i={t} subgoal={_sg_prog} action={mic_action} "
                    f"player={snap_after_real.get('player_xy')} lives={lives_here_after}"
                )
                if len(session.progress_human_mirror) > 240:
                    del session.progress_human_mirror[:-240]

            is_death_micro = bool(terminated and float(reward) <= 0)
            if isinstance(lives_here_before, int) and isinstance(lives_here_after, int):
                if lives_here_after < lives_here_before:
                    is_death_micro = True

            fr_row = forced_action_reason if mic_i == 0 else None
            session.full_real_trajectory_so_far.append(
                {
                    "after_step": len(session.real_history),
                    "planner_loop_index": t,
                    "action": mic_action,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "llm_subgoal": session.current_llm_subgoal,
                    "forced_action_reason": fr_row,
                    "death": bool(is_death_micro),
                    "lookahead_speculative_env_steps_this_round": speculative_this_round,
                    "REAL_player_xy_before": snap_before_mic.get("player_xy"),
                    "REAL_player_xy_after": snap_after_real.get("player_xy"),
                }
            )

            if is_montezuma(session) and session.geom_ckpt_enabled and not is_death_micro:
                objs_after_geom = rpe._real_env_all_objects_snapshot(session.env)
                geom_state = build_runner_state(  # type: ignore[misc]
                    compact=snap_after_real,
                    all_objects_snap=objs_after_geom,
                )
                mind_hist_geom = build_mindstu_history_from_trajectory_rows(  # type: ignore[misc]
                    session.full_real_trajectory_so_far
                )
                while True:
                    new_geom_max, session.checkpoint_hist_len_after_geom = advance_geometry_checkpoint(  # type: ignore[misc]
                        geom_completed_max=session.geom_completed_max,
                        checkpoint_hist_len_after=session.checkpoint_hist_len_after_geom,
                        state=geom_state,
                        mindstu_history=mind_hist_geom,
                        committed_len=len(session.real_history),
                    )
                    if new_geom_max == session.geom_completed_max:
                        break
                    session.geom_completed_max = new_geom_max
                    session.prog.info(
                        "geom_subgoal_completed verified_sg=%s committed_len=%s checkpoint_hist_lens=%s",
                        session.geom_completed_max,
                        len(session.real_history),
                        dict(session.checkpoint_hist_len_after_geom),
                    )

            session.episode_progress_lines.append(
                f"subgoal_real planner_i={t} committed={len(session.real_history)} action={mic_action} "
                f"after={snap_after_real} rew={reward} speculative_table_keys={len(branch_compact)} micro_i={mic_i}"
            )

            session.total_reward += float(reward)

            if session.experience_enabled and is_death_micro:
                tail = session.full_real_trajectory_so_far[-36:]
                tail_txt = json.dumps(tail, ensure_ascii=False, default=str)
                if len(tail_txt) > 14000:
                    tail_txt = tail_txt[-14000:]
                mirror = "\n".join(session.progress_human_mirror[-48:])
                session.merge_experience_death(
                    (
                        f"death_event terminated={terminated} reward={reward} "
                        f"lives {lives_here_before}->{lives_here_after}; "
                        f"focus_tracking={death_focus_snap} executed={mic_action}。\n"
                        f"mirror:\n{mirror}\n"
                        f"traj_tail:\n{tail_txt}\n"
                        "请将教训合并进唯一字段：指出与坠落相关的坐标模式和须禁止的动作节律。"
                    )
                )
                session.experience_traj_anchor_list[0] = len(session.full_real_trajectory_so_far)

            if is_death_micro:
                death_event_final = True
                session.death_count += 1
                sg_for_death = str(death_focus_snap or session.current_llm_subgoal or "").strip() or "unknown"
                session.subgoal_death_counts[sg_for_death] = (
                    session.subgoal_death_counts.get(sg_for_death, 0) + 1
                )
                deaths_at_sg = int(session.subgoal_death_counts[sg_for_death])
                session.append_subgoal_execution_failure(
                    "death_or_life_loss",
                    focus=death_focus_snap,
                    extra=(
                        f"terminated={terminated} reward={reward} "
                        f"lives={lives_here_before}->{lives_here_after} micro_action={mic_action} "
                        f"deaths_at_subgoal={deaths_at_sg}/{session.cfg.max_deaths_per_subgoal}"
                    ),
                )
                max_deaths_sg = max(1, int(session.cfg.max_deaths_per_subgoal))
                if deaths_at_sg >= max_deaths_sg:
                    subgoal_death_cap_hit = True
                    session.planning_final_error = (
                        f"SUBGOAL_DEATH_CAP:{sg_for_death}:deaths={deaths_at_sg}:"
                        f"max={max_deaths_sg}"
                    )
                    session.execution_exit_reason = "subgoal_death_cap"
                    session.death_like = True
                    session.prog.warning(
                        "SUBGOAL_DEATH_CAP subgoal=%s deaths=%s max=%s — stop episode",
                        sg_for_death,
                        deaths_at_sg,
                        max_deaths_sg,
                    )
                    session.episode_progress_lines.append(
                        f"SUBGOAL_DEATH_CAP subgoal={sg_for_death} deaths={deaths_at_sg} "
                        f"committed={len(session.real_history)}"
                    )
                geom_replay_kept_prefix = 0
                candidate_keep = (
                    session.checkpoint_hist_len_after_geom.get(session.geom_completed_max, 0)
                    if session.geom_ckpt_enabled
                    else 0
                )
                if subgoal_death_cap_hit:
                    pass
                elif (
                    is_montezuma(session)
                    and session.geom_ckpt_enabled
                    and candidate_keep > 0
                    and candidate_keep <= len(session.real_history)
                    and not terminated
                ):
                    replay_prefix = session.real_history[: int(candidate_keep)]
                    hist_before_truncate = len(session.real_history)
                    try:
                        _replay_prefix_in_env(session.env, replay_prefix, level=session.cfg.level, seed=session.cfg.seed)
                        session.real_history[:] = replay_prefix
                        session.full_real_trajectory_so_far.clear()
                        session.episode_progress_lines.clear()
                        session.experience_traj_anchor_list[0] = 0
                        session.llm_plan_queue.clear()
                        session.current_llm_subgoal = None
                        session.active_declared_subgoal_tracking = None
                        session.checkpoint_after_subgoal.clear()
                        session.plan_attempt_counts.clear()
                        session.awaiting_death_reset = False
                        session.last_snap_start = rpe._compact_real_env_state(session.env)
                        replay_snap_fixed = True
                        geom_replay_kept_prefix = int(candidate_keep)
                        session.episode_progress_lines.append(
                            f"GEOM_DEATH_REPLAY kept_actions={geom_replay_kept_prefix} "
                            f"geom_verified_max_sg={session.geom_completed_max} dropped_fatal_tail"
                        )
                        session.prog.warning(
                            "GEOM_DEATH_REPLAY kept_prefix_len=%s geom_verified_sg_max=%s "
                            "(hist_len_before_drop=%s dropped=%s)",
                            geom_replay_kept_prefix,
                            session.geom_completed_max,
                            hist_before_truncate,
                            max(0, hist_before_truncate - geom_replay_kept_prefix),
                        )
                    except Exception as ex:
                        session.prog.warning("GEOM_DEATH_REPLAY failed, falling back to normal death wait: %s", ex)
                        geom_replay_kept_prefix = 0

                if geom_replay_kept_prefix == 0 and not subgoal_death_cap_hit:
                    session.llm_plan_queue.clear()
                    session.current_llm_subgoal = None
                    session.active_declared_subgoal_tracking = None
                    session.checkpoint_after_subgoal.clear()
                    session.plan_attempt_counts.clear()
                    if not terminated:
                        session.awaiting_death_reset = True

            if session.frames_dir:
                rpe._save_frame_png(
                    session.env,
                    os.path.join(
                        session.frames_dir,
                        f"step_{len(session.real_history):04d}_{rpe._safe_frame_token(mic_action)}.png",
                    ),
                    session.prog,
                )

            if is_death_micro:
                break
            if terminated or truncated:
                break

        if micro_step_exc_break:
            break
        if subgoal_death_cap_hit:
            break

        # --- round_check_exit ---
        if not replay_snap_fixed:
            session.last_snap_start = snap_start

        reward = accumulated_reward_iter
        session.last_reward = float(last_mic_reward)
        session.last_term_flag = bool(last_mic_terminated)
        session.last_trunc_flag = bool(last_mic_truncated)
        terminated = bool(last_mic_terminated)
        truncated = bool(last_mic_truncated)
        lives_before = lives_here_before_PRIMARY
        lives_after = lives_after_FINAL
        is_death_event = bool(death_event_final)
        session.last_term = session.last_term_flag
        snap_after_real = iteration_snap_after or rpe._compact_real_env_state(session.env)

        wm_precision_row: Optional[Dict[str, Any]] = None
        if bool(session.cfg.compared_to_real) and session.cfg.lookahead_mode == "wm":
            if not should_run_lookahead:
                session.wm_next_state_precision_skips["skipped_no_wm_lookahead_round"] += 1
                wm_precision_row = {"counted": False, "reason": "no_wm_lookahead_this_round"}
            elif branch_err:
                session.wm_next_state_precision_skips["skipped_branch_error"] += 1
                wm_precision_row = {
                    "counted": False,
                    "reason": "lookahead_branch_error",
                    "branch_error": branch_err,
                }
            elif not iteration_micro_actions_done:
                session.wm_next_state_precision_skips["skipped_no_micro_commit"] += 1
                wm_precision_row = {"counted": False, "reason": "no_micro_commit"}
            elif micro_step_exc_break:
                session.wm_next_state_precision_skips["skipped_micro_step_exception"] += 1
                wm_precision_row = {"counted": False, "reason": "micro_step_exception_break"}
            else:
                primary = iteration_micro_actions_done[0]
                pred_ent = (
                    branch_compact.get(primary) if isinstance(branch_compact, dict) else None
                )
                skip_bad_pred = isinstance(pred_ent, dict) and pred_ent.get("rollout_error")
                pred_xy = None if skip_bad_pred else _normalize_player_xy_tuple(
                    pred_ent.get("player_xy") if isinstance(pred_ent, dict) else None
                )
                act_xy = _normalize_player_xy_tuple(
                    snap_after_real.get("player_xy") if isinstance(snap_after_real, dict) else None
                )
                if pred_xy is None or act_xy is None:
                    session.wm_next_state_precision_skips["skipped_missing_xy_or_wm_error"] += 1
                    wm_precision_row = {
                        "counted": False,
                        "primary_action": primary,
                        "reason": (
                            "wm_rollout_error"
                            if skip_bad_pred
                            else ("missing_coordinates" if act_xy is None else "missing_wm_xy")
                        ),
                        "wm_prediction_entry": pred_ent if isinstance(pred_ent, dict) else None,
                        "real_xy_after_macro": list(act_xy) if act_xy else None,
                    }
                else:
                    exact_hit = pred_xy == act_xy

                    def _prec_bucket_bump(act_key: str, hit: bool) -> None:
                        b = session.wm_next_state_precision_buckets.setdefault(
                            act_key, {"n": 0, "exact_hits": 0}
                        )
                        b["n"] += 1
                        if hit:
                            b["exact_hits"] += 1

                    _prec_bucket_bump(primary, exact_hit)
                    _prec_bucket_bump("__ALL__", exact_hit)
                    wm_precision_row = {
                        "counted": True,
                        "primary_action": primary,
                        "wm_predicted_xy": [pred_xy[0], pred_xy[1]],
                        "real_xy_after_macro": [act_xy[0], act_xy[1]],
                        "exact_hit": bool(exact_hit),
                    }
                    session.prog.info(
                        "wm_vs_real_next_xy planner_i=%s committed=%s action=%s wm_xy=%s real_xy=%s exact_hit=%s",
                        t,
                        len(session.real_history),
                        primary,
                        wm_precision_row["wm_predicted_xy"],
                        wm_precision_row["real_xy_after_macro"],
                        exact_hit,
                    )

        _llm_step_entry = {
                "planner_iteration": t,
                "committed_env_steps_after_macro": len(session.real_history),
                "real_step": t,
                "action": iteration_micro_actions_done[0] if iteration_micro_actions_done else next_action,
                "micro_commit_actions": list(iteration_micro_actions_done),
                "fire_commit_chain_len": fc_live,
                "reward": float(reward),
                "llm_subgoal": session.current_llm_subgoal,
                "plan_generated_this_step": session.plan_generated_this_step,
                "llm_plan_actions_generated_this_call": session.llm_plan_actions_this_call,
                "lookahead_predictions_compact": branch_compact,
                "lookahead_predictions_full_meta": {
                    "snapshot_mode": snapshot_mode,
                    "branch_error": branch_err,
                    **(
                        {
                            "wm_lookahead_source": session.cfg.wm_lookahead_source,
                            "wm_path": session.wm_path_abs,
                            "wm_backend": session.cfg.wm_backend,
                            **(
                                {
                                    "poe_obs_dataset_key": session.cfg.poe_obs_dataset_key,
                                }
                                if session.cfg.wm_backend == "poe"
                                else {}
                            ),
                        }
                        if session.cfg.lookahead_mode == "wm"
                        else {}
                    ),
                },
                "llm_raw_head": raw[:1500],
                "forced_action_reason": forced_action_reason,
                "waiting_after_death": waiting_after_death,
                "saved_llm_prompt_files": prompt_paths,
                "wm_next_state_prediction_precision_vs_real_round": wm_precision_row,
                "wm_real_branch_compare_vs_ale_snapshot_round": wm_branch_compare_row,
            }

        session.llm_steps.append(_llm_step_entry)

        if session.episode_metrics is not None:
            update_episode_metrics_from_env(
                session.episode_metrics, rpe._real_env_all_objects_snapshot(session.env)
            )
            win_reason = check_episode_win(session.episode_metrics)
            if win_reason:
                session.execution_success = True
                session.execution_exit_reason = win_reason
                session.prog.info(
                    "execution_success: %s committed_len=%s eggs=%s enemies=%s",
                    session.execution_exit_reason,
                    len(session.real_history),
                    (
                        f"{session.episode_metrics.eggs_destroyed}/{session.episode_metrics.initial_egg_count}"
                        if session.episode_metrics.game_key == "alien"
                        else "-"
                    ),
                    (
                        f"{session.episode_metrics.enemies_destroyed}/{session.episode_metrics.initial_enemy_count}"
                        if session.episode_metrics.game_key == "assault"
                        else "-"
                    ),
                )
                session.episode_progress_lines.append(
                    f"GAME_WIN success_exit={session.execution_exit_reason} committed={len(session.real_history)}"
                )
                session.llm_steps[-1]["execution_exit_reason"] = session.execution_exit_reason
                session.llm_steps[-1]["episode_metrics"] = session.episode_metrics.to_extra_dict()
                break

        if session.key_vanish_success_enabled and not is_death_event:
            objs_key = rpe._real_env_all_objects_snapshot(session.env)
            k_now = field_level_key_from_objects_snapshot(objs_key)  # type: ignore[misc]
            if k_now is not None:
                session.saw_field_key_on_objects = True
            elif session.saw_field_key_on_objects:
                session.execution_success = True
                session.execution_exit_reason = "field_key_vanished_from_objects_snapshot"
                session.prog.info(
                    "execution_success: %s committed_len=%s action=%s",
                    session.execution_exit_reason,
                    len(session.real_history),
                    next_action,
                )
                session.episode_progress_lines.append(
                    f"FIELD_KEY_VANISH success_exit={session.execution_exit_reason} committed={len(session.real_history)}"
                )
                session.llm_steps[-1]["execution_exit_reason"] = session.execution_exit_reason
                break

        if uses_object_win_metrics(session.game_key_run) or session.game_key_run == "skiing":
            if is_death_event:
                if session.execution_exit_reason is None:
                    session.execution_exit_reason = "death_or_life_loss"
                session.death_like = True
                session.llm_steps[-1]["execution_exit_reason"] = session.execution_exit_reason
                if session.episode_metrics is not None:
                    session.llm_steps[-1]["episode_metrics"] = session.episode_metrics.to_extra_dict()
                break
        else:
            if session.last_term_flag and float(session.last_reward) > 0:
                session.execution_success = True
                if session.execution_exit_reason is None:
                    session.execution_exit_reason = "ale_terminated_positive_reward"
                    session.llm_steps[-1]["execution_exit_reason"] = session.execution_exit_reason
                break
            if session.last_term_flag and float(session.last_reward) <= 0:
                session.death_like = True
                break
        if session.last_trunc_flag:
            session.append_subgoal_execution_failure(
                "env_truncated",
                focus=session.active_declared_subgoal_tracking or session.current_llm_subgoal,
                extra=f"planner_outer_i={t} committed={len(session.real_history)} reward={reward}",
            )
            break

        if len(session.real_history) >= session.cfg.max_real_steps:
            session.append_subgoal_execution_failure(
                "max_real_steps_reached",
                focus=session.active_declared_subgoal_tracking or session.current_llm_subgoal,
                extra=f"planner_outer_i={t} cap={session.cfg.max_real_steps} committed={len(session.real_history)}",
            )
            break
