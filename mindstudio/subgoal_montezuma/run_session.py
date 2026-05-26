"""Planner 运行时状态与经验库/失败记录辅助函数。"""
from __future__ import annotations

import collections
import logging
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from mindstudio.subgoal_montezuma.cli import RunConfig
from mindstudio.subgoal_montezuma.game_metrics import GameEpisodeMetrics, is_montezuma_game

if TYPE_CHECKING:
    from mindstudio.subgoal_montezuma.llm_wm import LLMWorldModel


@dataclass
class RunSession:
    """一次 planner run 的全部可变状态与环境句柄。"""

    cfg: RunConfig
    api_key: str
    ts: str
    log_dir: str
    env: Any
    actions: List[str]
    noop_action: str
    prog: logging.Logger
    progress_log_path: str

    frames_dir: Optional[str] = None
    preview_env: Any = None
    wm_preview_dir: Optional[str] = None
    llm_prompt_dir: Optional[str] = None
    template_resolved: Optional[str] = None
    llm_user_prompt_template: Optional[str] = None
    llm_frame_image_dir: Optional[str] = None
    goal_txt: str = ""
    sys_m: str = ""
    game_key_run: str = ""
    game_prompt_settings: Dict[str, str] = field(default_factory=dict)
    effective_current_plan: str = ""
    init_fn: Any = None
    step_fn: Any = None
    wm_ns: Optional[Dict[str, Any]] = None
    wm_code_raw: str = ""
    wm_path_abs: str = ""
    poe_world_model: Any = None
    poe_learner: Any = None
    poe_cfg: Any = None
    llm_world_model: Optional["LLMWorldModel"] = None
    bootstrap_actions: List[str] = field(default_factory=list)
    real_history: List[str] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)
    execution_success: bool = False
    execution_exit_reason: Optional[str] = None
    death_like: bool = False
    total_reward: float = 0.0
    last_term: bool = False
    step_error: Optional[str] = None
    llm_steps: List[Dict[str, Any]] = field(default_factory=list)
    llm_plan_queue: List[str] = field(default_factory=list)
    llm_plan_id: int = 0
    current_llm_subgoal: Optional[str] = None
    total_speculative: int = 0
    total_speculative_time_s: float = 0.0
    wm_next_state_precision_buckets: Dict[str, Dict[str, int]] = field(default_factory=dict)
    wm_next_state_precision_skips: collections.Counter = field(default_factory=collections.Counter)
    wm_real_branch_buckets: Dict[str, Dict[str, int]] = field(default_factory=dict)
    wm_real_branch_skips: collections.Counter = field(default_factory=collections.Counter)
    wm_real_branch_rounds_all_eight_exact: int = 0
    wm_real_branch_rounds_full_eight_pairs: int = 0
    last_snap_start: Optional[Dict[str, Any]] = None
    last_reward: float = 0.0
    last_term_flag: bool = False
    last_trunc_flag: bool = False
    episode_progress_lines: List[str] = field(default_factory=list)
    subgoal_execution_failures: List[str] = field(default_factory=list)
    full_real_trajectory_so_far: List[Dict[str, Any]] = field(default_factory=list)
    initial_real_snapshot: Dict[str, Any] = field(default_factory=dict)
    initial_player_xy: Any = None
    initial_all_objects_snap: Dict[str, Any] = field(default_factory=dict)
    episode_metrics: Optional[GameEpisodeMetrics] = None
    key_vanish_success_enabled: bool = False
    saw_field_key_on_objects: bool = False
    subgoal_chain_text: str = ""
    subgoal_completion_rubric: Dict[str, Any] = field(default_factory=dict)
    subgoal_spec_phase0_meta: Dict[str, Any] = field(default_factory=dict)
    awaiting_death_reset: bool = False
    death_count: int = 0
    geom_completed_max: int = 0
    checkpoint_hist_len_after_geom: Dict[int, int] = field(default_factory=dict)
    geom_ckpt_enabled: bool = False
    checkpoint_after_subgoal: Dict[str, int] = field(default_factory=dict)
    active_declared_subgoal_tracking: Optional[str] = None
    plan_attempt_counts: Dict[str, int] = field(default_factory=dict)
    subgoal_death_counts: Dict[str, int] = field(default_factory=dict)
    subgoal_recovery_events: List[Dict[str, Any]] = field(default_factory=list)
    experience_file_path: str = ""
    experience_enabled: bool = False
    experience_traj_anchor_list: List[int] = field(default_factory=lambda: [0])
    progress_human_mirror: List[str] = field(default_factory=list)
    experience_json_path: str = ""
    experience_state: Dict[str, Any] = field(default_factory=dict)
    planning_final_error: Optional[str] = None
    max_iterations: int = 0
    plan_generated_this_step: bool = False
    effective_fire_commit_chain_len: int = 8

    def log(self, msg: str) -> None:
        if not self.cfg.quiet:
            print(msg, file=sys.stderr, flush=True)


def is_montezuma(session: RunSession) -> bool:
    return is_montezuma_game(session.game_key_run)


def append_subgoal_execution_failure(
    session: RunSession, reason: str, *, focus: Any = None, extra: str = ""
) -> None:
    from mindstudio.subgoal_montezuma.failure_trace import (
        SUBGOAL_FAILURE_EVENTS_CAP,
        failure_trace_lines_from_trajectory,
    )

    trace = failure_trace_lines_from_trajectory(session.full_real_trajectory_so_far)
    focus_s = focus if focus is not None else "-"
    block = f"{reason} | focus_subgoal={focus_s}\n{trace}"
    if str(extra).strip():
        block += f"\n{str(extra).strip()}"
    session.subgoal_execution_failures.append(block)
    cap = SUBGOAL_FAILURE_EVENTS_CAP
    if len(session.subgoal_execution_failures) > cap:
        del session.subgoal_execution_failures[:-cap]


def persist_experience_artifacts(session: RunSession) -> None:
    if not session.experience_enabled:
        return
    from mindstudio.subgoal_montezuma.experience import (
        save_experience_state_json,
        write_experience_md_mirror,
    )

    save_experience_state_json(session.experience_json_path, session.experience_state)
    write_experience_md_mirror(
        session.experience_file_path, session.experience_state, log_dir_note=session.log_dir
    )


def merge_experience_transition(session: RunSession, old_tr: str, new_sg: str, observation: str) -> None:
    if not session.experience_enabled:
        return
    from mindstudio.subgoal_montezuma.experience import experience_merge_via_llm
    from mindstudio.subgoal_montezuma.subgoal_planning_utils import subgoal_index_from_id

    io = subgoal_index_from_id(old_tr)
    ni = subgoal_index_from_id(new_sg)
    if io is None or ni is None:
        session.prog.info("experience merge skip transition: non-numeric id %s->%s", old_tr, new_sg)
        return
    tkey = f"{io}_{ni}"
    tr_dict = session.experience_state.setdefault("transitions", {})
    prev = str(tr_dict.get(tkey, ""))
    merged, err = experience_merge_via_llm(
        task="transition_merge",
        transition_key=tkey,
        previous_text=prev,
        observation=observation,
        game_axioms_zh=str(session.experience_state.get("game_axioms_zh", "")),
        api_key=session.api_key,
        model=session.cfg.llm_model,
        base_url=session.cfg.llm_base_url,
        temperature=max(0.0, float(session.cfg.experience_llm_temperature)),
        max_tokens=max(128, int(session.cfg.experience_llm_max_tokens)),
        prog=session.prog,
    )
    if err or not merged:
        session.prog.warning("experience transition merge failed key=%s err=%s", tkey, err)
        return
    tr_dict[tkey] = merged[:2000]
    persist_experience_artifacts(session)


def merge_experience_death(session: RunSession, observation: str) -> None:
    if not session.experience_enabled:
        return
    from mindstudio.subgoal_montezuma.experience import experience_merge_via_llm

    prev = str(session.experience_state.get("death_and_falls_zh", ""))
    merged, err = experience_merge_via_llm(
        task="death_merge",
        transition_key=None,
        previous_text=prev,
        observation=observation,
        game_axioms_zh=str(session.experience_state.get("game_axioms_zh", "")),
        api_key=session.api_key,
        model=session.cfg.llm_model,
        base_url=session.cfg.llm_base_url,
        temperature=max(0.0, float(session.cfg.experience_llm_temperature)),
        max_tokens=max(128, int(session.cfg.experience_llm_max_tokens)),
        prog=session.prog,
    )
    if err or not merged:
        session.prog.warning("experience death merge failed err=%s", err)
        return
    session.experience_state["death_and_falls_zh"] = merged[:2000]
    persist_experience_artifacts(session)


def merge_experience_recovery(session: RunSession, observation: str) -> None:
    if not session.experience_enabled:
        return
    from mindstudio.subgoal_montezuma.experience import experience_merge_via_llm

    prev = str(session.experience_state.get("recovery_zh", ""))
    merged, err = experience_merge_via_llm(
        task="recovery_merge",
        transition_key=None,
        previous_text=prev,
        observation=observation,
        game_axioms_zh=str(session.experience_state.get("game_axioms_zh", "")),
        api_key=session.api_key,
        model=session.cfg.llm_model,
        base_url=session.cfg.llm_base_url,
        temperature=max(0.0, float(session.cfg.experience_llm_temperature)),
        max_tokens=max(128, int(session.cfg.experience_llm_max_tokens)),
        prog=session.prog,
    )
    if err or not merged:
        session.prog.warning("experience recovery merge failed err=%s", err)
        return
    session.experience_state["recovery_zh"] = merged[:2000]
    persist_experience_artifacts(session)


RunSession.append_subgoal_execution_failure = append_subgoal_execution_failure  # type: ignore[method-assign]
RunSession.persist_experience_artifacts = lambda self: persist_experience_artifacts(self)  # type: ignore[method-assign,assignment]
RunSession.merge_experience_transition = merge_experience_transition  # type: ignore[method-assign]
RunSession.merge_experience_death = merge_experience_death  # type: ignore[method-assign]
RunSession.merge_experience_recovery = merge_experience_recovery  # type: ignore[method-assign]
