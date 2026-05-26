"""规划 run 初始化：环境、WM、日志、Phase0 subgoal spec、episode 指标与经验库。"""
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
    is_montezuma_game,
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
    build_game_plan_prompt_block,
    default_one_step_prompt_template_path_for_game,
    default_subgoal_spec_prompt_template_path,
    load_game_prompt_settings,
    parse_patch_actions_list,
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


from typing import Any, Optional, Tuple

from mindstudio.subgoal_montezuma.cli import DEFAULT_LLM_CURRENT_PLAN_TEXT, RunConfig
from mindstudio.subgoal_montezuma.run_session import (
    RunSession,
    merge_experience_death,
    merge_experience_recovery,
    merge_experience_transition,
    persist_experience_artifacts,
)


def setup_run_session(cfg: RunConfig) -> Tuple[Optional[RunSession], Optional[int]]:
    """初始化环境、WM、日志、Phase0 spec；返回 (session, exit_code)。"""
    session = RunSession(
        cfg=cfg,
        api_key="",
        ts="",
        log_dir="",
        env=None,
        actions=[],
        noop_action="NOOP",
        prog=logging.getLogger("wm_plan_progress_uninit"),
        progress_log_path="",
    )
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from games.registry import make

    session.api_key = os.environ.get(session.cfg.llm_api_key_env, "").strip()
    if not session.api_key:
        print(f"[error] 需要环境变量 {session.cfg.llm_api_key_env}", file=sys.stderr)
        return None, 2

    session.ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if session.cfg.log_dir:
        session.log_dir = os.path.abspath(session.cfg.log_dir)
    else:
        session.log_dir = os.path.join(repo_root(), "planning_exec_logs", f"subgoal_montezuma_{session.ts}")
    os.makedirs(session.log_dir, exist_ok=True)

    if session.cfg.save_frames_dir:
        session.frames_dir = os.path.abspath(session.cfg.save_frames_dir)
        os.makedirs(session.frames_dir, exist_ok=True)
    elif session.cfg.save_frames:
        session.frames_dir = os.path.join(session.log_dir, f"frames_{session.ts}")
        os.makedirs(session.frames_dir, exist_ok=True)
    else:
        session.frames_dir = None

    session.wm_preview_dir = None
    if session.cfg.save_wm_preview_frames:
        want_real_png = session.cfg.lookahead_mode == "real"
        want_wm_exec_png = session.cfg.lookahead_mode == "wm" and session.cfg.wm_backend == "exec_py"
        if not want_real_png and not want_wm_exec_png:
            if not session.cfg.quiet:
                print(
                    "[lookahead_preview] --save-wm-preview-frames：当前组合下不导出预览图"
                    "（REAL 前瞻 / exec_py WM 以外已忽略；PoE WM 暂未实现 PNG）。",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            if session.cfg.wm_preview_frames_dir:
                session.wm_preview_dir = os.path.abspath(session.cfg.wm_preview_frames_dir)
            elif want_real_png:
                session.wm_preview_dir = os.path.join(session.log_dir, f"real_lookahead_preview_{session.ts}")
            else:
                session.wm_preview_dir = os.path.join(session.log_dir, f"wm_preview_{session.ts}")
            os.makedirs(session.wm_preview_dir, exist_ok=True)
            if not session.cfg.quiet:
                _kind = (
                    "ALE REAL §3 各候选 rollout 末帧"
                    if want_real_png
                    else "exec_py WM pygame"
                )
                print(
                    f"[lookahead_preview] {_kind} PNG → {session.wm_preview_dir}",
                    file=sys.stderr,
                    flush=True,
                )

    if session.frames_dir and not session.cfg.quiet:
        print(f"[frames] 将 PNG 帧保存到目录: {os.path.abspath(session.frames_dir)}", file=sys.stderr, flush=True)
        print(
            "[frames] 命名：step_0000_INITIAL.png 为开局首帧（默认已前置一步 NOOP 避免黑屏），"
            "之后每提交一步为 step_<0001…>_<动作>.png；在文件浏览器中按文件名排序即可浏览全流程。",
            file=sys.stderr,
            flush=True,
        )

    env_render_mode = "rgb_array" if session.frames_dir or (
        session.cfg.save_wm_preview_frames and session.cfg.lookahead_mode == "real"
    ) else "none"
    session.env = make(session.cfg.game, render_mode=env_render_mode)  # type: ignore[arg-type]
    session.game_prompt_settings = load_game_prompt_settings(session.cfg.game, session.cfg.language)
    try:
        session.env.reset(level_id=session.cfg.level, seed=session.cfg.seed)
        env_actions = list(session.env.action_space())
        patch_actions = parse_patch_actions_list(session.game_prompt_settings)
        if patch_actions:
            session.actions = [a for a in patch_actions if a in env_actions]
            if len(session.actions) < len(patch_actions):
                missing = [a for a in patch_actions if a not in env_actions]
                print(f"[warn] patch_actions 中有 env 不支持的动作: {missing}", file=sys.stderr)
        else:
            preferred = ["NOOP", "UP", "DOWN", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE"]
            session.actions = [a for a in preferred if a in env_actions]
        if not session.actions:
            print("[error] 空动作空间", file=sys.stderr)
            return None, 2
    except Exception as e:
        print(f"[error] 无法创建环境: {e}", file=sys.stderr)
        return None, 2

    session.noop_action = "NOOP" if "NOOP" in env_actions else session.actions[0]

    session.preview_env = None
    if session.cfg.lookahead_mode == "real":
        from mindstudio.subgoal_montezuma.lookahead_tables import (
            ale_snapshot_restore_reliable,
            montezuma_ale,
        )

        _ale_probe = montezuma_ale(session.env)
        if _ale_probe is None or not ale_snapshot_restore_reliable(_ale_probe):
            session.preview_env = make(session.cfg.game, render_mode=env_render_mode)  # type: ignore[arg-type]
            session.prog.info(
                "real_lookahead: 独立 preview_env 用于 REAL 分支预览；主 env 只做 committed step，"
                "不再在前瞻阶段 reset 真机。"
            )

    session.init_fn = None
    session.step_fn = None
    session.wm_ns = None
    session.wm_code_raw = ""
    session.wm_path_abs = ""
    session.poe_world_model = None
    session.poe_learner = None
    session.poe_cfg = None
    session.llm_world_model = None
    if session.cfg.lookahead_mode == "wm":
        if session.cfg.wm_backend == "exec_py":
            from mindstudio.agent.evaluation import _safe_exec_wm

            session.wm_path_abs = os.path.abspath(str(session.cfg.wm_path).strip())
            if not os.path.isfile(session.wm_path_abs):
                print(f"[error] 找不到 WM 文件: {session.wm_path_abs}", file=sys.stderr)
                return None, 2
            with open(session.wm_path_abs, "r", encoding="utf-8") as fh:
                session.wm_code_raw = fh.read()
            session.wm_ns = _safe_exec_wm(session.wm_code_raw)
            if session.wm_ns is None:
                print("[error] WM 代码无法执行（语法/运行错误）", file=sys.stderr)
                return None, 2
            from mindstudio.subgoal_montezuma.wm_exec_py_compat import patch_wm_namespace

            patch_wm_namespace(session.wm_ns, session.prog)
            session.init_fn = session.wm_ns.get("init_state")
            session.step_fn = session.wm_ns.get("step")
            if not callable(session.init_fn) or not callable(session.step_fn):
                print("[error] WM 缺少 init_state() 或 step()", file=sys.stderr)
                return None, 2
        elif session.cfg.wm_backend == "llm":
            session.llm_world_model = LLMWorldModel()
            session.wm_path_abs = "(llm_wm)"
        else:
            poe_root = str(session.cfg.poe_root or os.environ.get("POE_WORLD_ROOT", "")).strip()
            if not poe_root:
                poe_root = "/data/ydongbl/poe-world"
            poe_ck = str(session.cfg.poe_checkpoint_dir).strip()
            if not poe_ck:
                poe_ck = os.path.join(poe_root, "saved_checkpoints_MontezumaRevenge_basic17")
            if poe_root not in sys.path:
                sys.path.insert(0, poe_root)
            session.wm_path_abs = os.path.abspath(poe_ck)
            try:
                from mindstudio.poeworld_wm.loader import load_poe_world_model

                session.poe_world_model, session.poe_cfg, session.poe_learner = load_poe_world_model(
                    poe_root=poe_root,
                    checkpoint_folder=poe_ck,
                    obs_dataset_key=str(session.cfg.poe_obs_dataset_key),
                    det_world_model=not bool(session.cfg.no_poe_det_world_model),
                    provider=str(session.cfg.poe_provider),
                    obj_type=str(getattr(session.cfg, "poe_obj_type", "all") or "all"),
                )
            except Exception as ex:
                print(f"[error] 加载 PoE WorldModel 失败: {ex}", file=sys.stderr)
                print(
                    "[hint] PoE 模式需 poe-world 在 PYTHONPATH，并安装："
                    " pip install -r requirements-poeworld.txt sqlalchemy openai torch",
                    file=sys.stderr,
                )
                return None, 2

    session.progress_log_path = session.cfg.progress_log or os.path.join(session.log_dir, f"subgoal_progress_{session.ts}.log")
    session.prog = rpe._setup_progress_logger(session.progress_log_path)

    session.llm_prompt_dir = None
    if session.cfg.save_llm_prompts_dir:
        session.llm_prompt_dir = os.path.abspath(session.cfg.save_llm_prompts_dir)
        os.makedirs(session.llm_prompt_dir, exist_ok=True)
    elif session.cfg.save_llm_prompts:
        session.llm_prompt_dir = os.path.join(session.log_dir, f"llm_prompts_{session.ts}")
        os.makedirs(session.llm_prompt_dir, exist_ok=True)

    _plan_from_game = build_game_plan_prompt_block(session.game_prompt_settings)
    _mz_early = is_montezuma_game(normalize_game_key(session.cfg.game))
    _cli_plan = (session.cfg.llm_current_plan_text or "").strip()
    _cli_plan_is_override = bool(_cli_plan) and _cli_plan != DEFAULT_LLM_CURRENT_PLAN_TEXT.strip()
    if not _mz_early and _plan_from_game:
        if _cli_plan_is_override:
            session.effective_current_plan = (
                "[Operator route override — HIGH PRIORITY, follow this before any other planner heuristic]\n"
                + _cli_plan
                + "\n\n"
                + _plan_from_game
            )
        else:
            session.effective_current_plan = _plan_from_game
    elif _cli_plan:
        session.effective_current_plan = _cli_plan
    else:
        session.effective_current_plan = _plan_from_game or _cli_plan
    if session.game_prompt_settings:
        session.prog.info(
            "game_prompt_settings_loaded game=%s sections=%s plan_chars=%s",
            session.cfg.game,
            sorted(session.game_prompt_settings.keys()),
            len(session.effective_current_plan),
        )
    else:
        session.prog.warning(
            "game_prompt_settings missing for game=%s (expected games/<id>/prompt_settings_en.txt)",
            session.cfg.game,
        )

    session.llm_user_prompt_template = None
    session.template_resolved = None
    if session.cfg.llm_user_prompt_template_path is None:
        session.template_resolved = os.path.abspath(
            default_one_step_prompt_template_path_for_game(session.cfg.game, session.cfg.language)
        )
    elif str(session.cfg.llm_user_prompt_template_path).strip() == "":
        session.template_resolved = None
    else:
        session.template_resolved = os.path.abspath(session.cfg.llm_user_prompt_template_path)

    if session.template_resolved and os.path.isfile(session.template_resolved):
        with open(session.template_resolved, "r", encoding="utf-8") as f:
            session.llm_user_prompt_template = f.read()
        session.prog.info("llm_user_prompt_template_path=%s", session.template_resolved)
    elif session.template_resolved:
        session.prog.warning("找不到 prompt 模板文件，改用内置英文用户消息: %s", session.template_resolved)
        session.template_resolved = None

    session.llm_frame_image_dir = None
    if session.cfg.llm_include_current_frame_image:
        session.llm_frame_image_dir = os.path.join(session.llm_prompt_dir or session.log_dir, f"llm_frames_{session.ts}")
        os.makedirs(session.llm_frame_image_dir, exist_ok=True)

    _lang = str(session.cfg.language).lower()
    _game_display = str(session.cfg.game).strip() or "Atari"
    if (session.cfg.llm_goal_text or "").strip():
        session.goal_txt = session.cfg.llm_goal_text.strip()
    elif _plan_from_game:
        session.goal_txt = _plan_from_game.split("\n", 1)[0].strip()[:800]
    elif _mz_early:
        session.goal_txt = (
            "Advance toward the key in Montezuma's Revenge; mitigate obvious hazards; "
            "choose actions using §3 WM candidate previews."
            if _lang == "en"
            else "在 Montezuma's Revenge 中向钥匙推进并规避明显危险；结合 §3 候选预览（WM）选动作。"
        ) if session.cfg.lookahead_mode == "wm" else (
            "Advance toward the key in Montezuma's Revenge; choose actions using REAL branch previews."
            if _lang == "en"
            else "在 Montezuma's Revenge 中向钥匙推进并规避明显危险；结合 REAL 分支表选动作。"
        )
    else:
        session.goal_txt = (
            f"Play {_game_display} toward the objective in current_plan; use §3 branch previews."
            if _lang == "en"
            else f"在 {_game_display} 中按 current_plan 推进；结合 §3 候选预览选动作。"
        )

    _gk_log = normalize_game_key(session.cfg.game)

    if session.cfg.lookahead_mode == "wm":
        if session.cfg.wm_backend == "poe":
            session.log(
                "[plan] lookahead-mode=wm backend=poe：每轮用**当前真机物体快照**构造 PoE ObjList，"
                "再对各候选在 checkpoint WorldModel 上并行 rollout（忽略 --wm-lookahead-source 的 history 语义）。"
            )
            session.prog.info(
                "subgoal poe wm lookahead session.log_dir=%s checkpoint_dir=%s obs_dataset_key=%s",
                session.log_dir,
                session.wm_path_abs,
                session.cfg.poe_obs_dataset_key,
            )
        elif session.cfg.wm_backend == "llm":
            _llm_wm_model_display = str(session.cfg.llm_wm_model or session.cfg.llm_model or "").strip()
            session.log(
                f"[plan] lookahead-mode=wm backend=llm：每轮对各候选动作调 LLM 预测下一帧状态"
                f"（model={_llm_wm_model_display}）。"
            )
            session.prog.info("subgoal llm_wm lookahead session.log_dir=%s llm_wm_model=%s", session.log_dir, _llm_wm_model_display)
        else:
            session.log(
                f"[plan] lookahead-mode=wm backend=exec_py：每轮 LLM 前在 exec WM 上作候选 rollout"
                f"（--wm-lookahead-source={session.cfg.wm_lookahead_source}）。"
            )
            session.prog.info("subgoal wm lookahead session.log_dir=%s wm_path=%s", session.log_dir, session.wm_path_abs)
    else:
        _commit_note = "真机当拍与 §3 预览一致，均为同一动作 hold K 帧。"
        session.log(
            f"[plan] lookahead-mode=real：§3 依 --fire-commit-chain-len={session.cfg.fire_commit_chain_len}；"
            f"K>1 时各候选 hypothetical 为同一动作连续 hold K 帧，末帧写入 compact；{_commit_note}"
        )
        session.prog.info("subgoal real lookahead session.log_dir=%s", session.log_dir)

    session.prog.info(
        "prompt_assets language=%s dir=%s",
        str(session.cfg.language).lower(),
        prompts_assets_directory(str(session.cfg.language)),
    )

    if bool(session.cfg.compared_to_real):
        _wm_commit_note = "真机当拍与 §3 WM 分支均按同动作 hold K 帧提交，坐标命中率对所有动作统一统计。"
        session.prog.info(
            "wm_vs_real_next_xy: enabled (--compared-to-real)；§3 WM 分支在 K=%s 时对**各候选**均为同动作 hold K 帧。%s",
            max(1, int(session.cfg.fire_commit_chain_len)),
            _wm_commit_note,
        )

    if bool(session.cfg.wm_real_branch_compare):
        session.prog.info(
            "wm_real_branch_compare: enabled (--wm-real-branch-compare)；WM 成功后追加整表 ALE 快照 REAL "
            "并逐候选比 player_xy（额外计入 total_speculative_env_steps）。"
        )

    session.real_history = []
    session.rng = random.Random(session.cfg.seed + 31)

    session.execution_success = False
    session.execution_exit_reason = None
    session.death_like = False
    session.total_reward = 0.0
    session.last_term = False
    session.step_error = None
    session.llm_steps = []
    session.llm_plan_queue = []
    session.llm_plan_id = 0
    session.current_llm_subgoal = None

    session.total_speculative = 0
    session.total_speculative_time_s = 0.0

    session.wm_next_state_precision_buckets = {}
    session.wm_next_state_precision_skips = collections.Counter()

    session.wm_real_branch_buckets = {}
    session.wm_real_branch_skips = collections.Counter()
    session.wm_real_branch_rounds_all_eight_exact = 0
    session.wm_real_branch_rounds_full_eight_pairs = 0

    _reply_json = (
        ' Reply with ONLY JSON: {"subgoal":"...","actions":["ACTION"]}.'
        if _mz_early
        else ' Reply with ONLY JSON: {"actions":["ACTION"]}.'
    )
    if session.cfg.lookahead_mode == "wm":
        if session.cfg.wm_backend == "poe":
            session.sys_m = (
                f"You are a short-horizon planner for {_game_display}. "
                "§3 uses **PoEWorld checkpoint predictions** from the current REAL object snapshot "
                "(not pygame WM). Prefer REAL §2 when PoE disagrees."
                + _reply_json
            )
        else:
            session.sys_m = (
                f"You are a short-horizon planner for {_game_display}. "
                "The USER message includes (§2) current REAL state and "
                "(§3) each candidate action's hypothetical outcome from the **world model** (not ALE speculative steps). "
                "When WM §3 disagrees with REAL §2, trust REAL observations for safety. "
                + _reply_json
            )
    else:
        session.sys_m = (
            f"You are a short-horizon planner for {_game_display}. "
            "The USER message includes (§2) current REAL state and "
            "(§3) REAL emulator hypothetical branch previews (compact is the terminal frame of the rollout in lookahead_note/K). "
            "Follow current_plan and REAL observations. "
            + _reply_json
        )
    if session.llm_user_prompt_template and str(session.cfg.language).lower() == "zh":
        if session.cfg.lookahead_mode == "wm":
            if session.cfg.wm_backend == "poe":
                session.sys_m = (
                    f"你是 {_game_display} 的规划模型。§3 为 **PoEWorld checkpoint** 候选预览；以【2】真机为准。只输出一行 JSON。"
                )
            else:
                session.sys_m = (
                    f"你是 {_game_display} 的规划模型。§3 为 WM 候选预览；以【2】真机为主。只输出一行 JSON，不要 Markdown 围栏。"
                )
        else:
            session.sys_m = (
                f"你是 {_game_display} 的规划模型。§3 为 REAL 快照分支预览；按 current_plan 与【2】选动作。只输出一行 JSON。"
            )

    session.last_snap_start = None
    session.last_reward = 0.0
    session.last_term_flag = False
    session.last_trunc_flag = False
    session.episode_progress_lines = []
    session.subgoal_execution_failures = []
    session.full_real_trajectory_so_far = []
    session.bootstrap_actions = []
    session.game_key_run = normalize_game_key(session.cfg.game)

    from mindstudio.subgoal_montezuma.game_start_warmup import run_game_start_warmup

    session.bootstrap_actions = run_game_start_warmup(
        session.env,
        session.game_key_run,
        session.noop_action,
        session.prog,
    )

    # save-frames：Assault 暖机已含多步 NOOP；其它游戏仍默认 1× NOOP 刷新像素缓冲。
    if (
        not session.bootstrap_actions
        and session.frames_dir
        and not bool(session.cfg.no_prime_noop_before_save_frames)
    ):
        try:
            session.env.step(session.noop_action)
            session.prog.info(
                "save_frames: primed 1× %s before initial snapshot / step_0000_INITIAL.png",
                session.noop_action,
            )
        except Exception as ex:
            session.prog.warning("save_frames: prime noop failed: %s", ex)

    session.initial_real_snapshot = rpe._compact_real_env_state(session.env)
    session.initial_player_xy = session.initial_real_snapshot.get("player_xy")
    session.initial_all_objects_snap = rpe._real_env_all_objects_snapshot(session.env)
    _mz_run = is_montezuma_game(session.game_key_run)
    session.episode_metrics = None
    if session.game_key_run in ("alien", "assault", "skiing"):
        session.episode_metrics = init_episode_metrics(session.cfg.game, session.initial_all_objects_snap)
        session.prog.info("episode_metrics_init %s", session.episode_metrics.to_extra_dict())
    if not _mz_run:
        session.prog.info(
            "non_montezuma_defaults game=%s: skip phase0 subgoal_completion_spec LLM, "
            "disable geom_ckpt and field_key_vanish win (override with CLI flags / --subgoal-completion-spec-json)",
            session.cfg.game,
        )
    session.effective_fire_commit_chain_len = max(1, int(session.cfg.fire_commit_chain_len))
    session.key_vanish_success_enabled = bool(
        _mz_run
        and not session.cfg.no_success_on_field_key_vanish
        and field_level_key_from_objects_snapshot is not None
    )
    session.saw_field_key_on_objects = False
    if session.key_vanish_success_enabled:
        fk0 = field_level_key_from_objects_snapshot(session.initial_all_objects_snap)
        if fk0 is not None:
            session.saw_field_key_on_objects = True

    if session.frames_dir:
        reset_png = os.path.join(session.frames_dir, "step_0000_INITIAL.png")
        if not rpe._save_frame_png(session.env, reset_png, session.prog):
            msg = (
                f"[frames] 警告：未能写入首帧 {reset_png}。"
                "见进度日志中含 save_frame 的 WARNING；常见原因：缺 pillow/numpy、取不到 RGB。"
                "若 PNG 仍为全黑，请确认已从 reset 后对 session.env 渲染过帧；默认已在此处前插一步 NOOP，"
                "否则不要传 --no-prime-noop-before-save-frames。"
            )
            if not session.cfg.quiet:
                print(msg, file=sys.stderr, flush=True)
            session.prog.warning(msg)

    session.init_bundle_for_subgoal_spec_llm = _bundle_initial_real_for_subgoal_spec(
        session.initial_real_snapshot, session.initial_all_objects_snap
    )

    if _mz_run and session.cfg.llm_user_prompt_template_path is None:
        chain_template_file = os.path.abspath(
            default_one_step_prompt_template_path_for_game(session.cfg.game, session.cfg.language)
        )
    elif session.cfg.llm_user_prompt_template_path is None:
        chain_template_file = ""
    elif str(session.cfg.llm_user_prompt_template_path).strip() == "":
        chain_template_file = ""
    else:
        chain_template_file = os.path.abspath(session.cfg.llm_user_prompt_template_path)

    if chain_template_file and os.path.isfile(chain_template_file):
        session.subgoal_chain_text = _read_subgoal_semantic_block_from_plan_template(chain_template_file)
        if len(session.subgoal_chain_text) < 120:
            session.subgoal_chain_text = session.effective_current_plan or session.cfg.llm_current_plan_text
            session.prog.info("subgoal_semantic_block_short_using_current_plan_text chain_file=%s", chain_template_file)
        elif _mz_run and len(session.subgoal_chain_text) >= 120:
            session.effective_current_plan = session.subgoal_chain_text
    else:
        session.subgoal_chain_text = session.effective_current_plan or session.cfg.llm_current_plan_text

    session.subgoal_completion_rubric = {}
    session.subgoal_spec_phase0_meta = {}

    spec_json_arg = (session.cfg.subgoal_completion_spec_json or "").strip()
    if spec_json_arg:
        sj = os.path.abspath(spec_json_arg)
        if not os.path.isfile(sj):
            print(f"[error] 找不到 --subgoal-completion-spec-json: {sj}", file=sys.stderr)
            return None, 2
        with open(sj, "r", encoding="utf-8") as fj:
            session.subgoal_completion_rubric = json.load(fj)
        if not isinstance(session.subgoal_completion_rubric, dict):
            print("[error] --subgoal-completion-spec-json 顶层须为 JSON object", file=sys.stderr)
            return None, 2
        session.subgoal_spec_phase0_meta = {"mode": "loaded_json", "path": sj}
        session.prog.info("subgoal_completion_spec loaded from %s", sj)
    elif session.cfg.no_subgoal_completion_spec_llm or not _mz_run:
        session.subgoal_completion_rubric = {}
        session.subgoal_spec_phase0_meta = {
            "mode": (
                "disabled_flag"
                if session.cfg.no_subgoal_completion_spec_llm
                else "disabled_non_montezuma_default"
            )
        }
        if session.cfg.no_subgoal_completion_spec_llm:
            session.prog.info("subgoal_completion_spec_llm skipped (--no-subgoal-completion-spec-llm)")
        else:
            session.prog.info("subgoal_completion_spec_llm skipped (non-Montezuma game default)")
    else:
        if session.cfg.subgoal_spec_prompt_path is None:
            spec_pf = os.path.abspath(default_subgoal_spec_prompt_template_path(session.cfg.language))
        elif str(session.cfg.subgoal_spec_prompt_path).strip() == "":
            spec_pf = ""
        else:
            spec_pf = os.path.abspath(session.cfg.subgoal_spec_prompt_path)

        if spec_pf and os.path.isfile(spec_pf):
            with open(spec_pf, "r", encoding="utf-8") as sf:
                body_tmpl_spec = sf.read()
            session.subgoal_spec_phase0_meta["prompt_template_path"] = spec_pf
        else:
            if spec_pf:
                session.prog.warning("subgoal_spec_prompt_path missing=%s — using fallback builtin body", spec_pf)
            _lang_sg = str(session.cfg.language).lower()
            if _lang_sg == "en":
                body_tmpl_spec = FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN
                session.subgoal_spec_phase0_meta["prompt_template_path"] = "FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN"
            else:
                body_tmpl_spec = FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE
                session.subgoal_spec_phase0_meta["prompt_template_path"] = "FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE"

        _spec_sys = SUBGOAL_SPEC_SYSTEM_EN if str(session.cfg.language).lower() == "en" else SUBGOAL_SPEC_SYSTEM_ZH
        session.subgoal_completion_rubric, raw_spec_out, spec_err = llm_infer_subgoal_completion_spec(
            goal_text=session.goal_txt,
            subgoal_chain_text=session.subgoal_chain_text,
            initial_bundle=session.init_bundle_for_subgoal_spec_llm,
            api_key=session.api_key,
            llm_model=session.cfg.llm_model,
            llm_base_url=session.cfg.llm_base_url,
            llm_temperature=session.cfg.llm_subgoal_spec_temperature,
            max_tokens=max(2048, int(session.cfg.llm_subgoal_spec_max_tokens)),
            prompt_body_template=body_tmpl_spec,
            system_prompt=_spec_sys,
            prog=session.prog,
        )
        session.subgoal_spec_phase0_meta.update(
            {
                "mode": "llm_phase0",
                "spec_llm_parse_error": spec_err,
                "spec_llm_raw_head": raw_spec_out[:2400],
            }
        )
        session.prog.info(
            "subgoal_completion_spec phase0 llm_done err=%s n_sub=%s",
            spec_err,
            len(session.subgoal_completion_rubric.get("subgoals", []))
            if isinstance(session.subgoal_completion_rubric.get("subgoals"), list)
            else "n/a",
        )

        if session.llm_prompt_dir:
            p0_json = os.path.join(session.llm_prompt_dir, "subgoal_completion_spec_phase0.json")
            with open(p0_json, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "phase0_user_template_path": session.subgoal_spec_phase0_meta.get("prompt_template_path"),
                        "parsed_spec": session.subgoal_completion_rubric,
                        "raw_model_text": raw_spec_out,
                        "bundle_sent": session.init_bundle_for_subgoal_spec_llm,
                    },
                    fh,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            session.prog.info("wrote phase0 subgoal_completion_spec dump=%s", p0_json)

    session.awaiting_death_reset = False
    session.death_count = 0

    session.geom_completed_max = 0
    session.checkpoint_hist_len_after_geom = {}
    session.geom_ckpt_enabled = (
        _mz_run
        and bool(not session.cfg.no_geom_subgoal_checkpoints)
        and advance_geometry_checkpoint is not None
        and build_mindstu_history_from_trajectory_rows is not None
        and build_runner_state is not None
    )
    if not session.cfg.no_geom_subgoal_checkpoints and not session.geom_ckpt_enabled:
        session.prog.warning("几何 subgoal is_done 检查点不可用（导入 montezuma_subgoal_is_done_registry 失败）；已等价于关闭。")

    session.checkpoint_after_subgoal = {}
    session.active_declared_subgoal_tracking = None
    session.plan_attempt_counts = {}
    session.subgoal_death_counts = {}
    session.subgoal_recovery_events = []

    session.experience_file_path = (session.cfg.experience_file or "").strip()
    session.experience_enabled = bool(session.experience_file_path)
    session.experience_traj_anchor_list = [0]
    session.progress_human_mirror = []

    session.experience_json_path = _experience_sidecar_json_path(session.experience_file_path) if session.experience_enabled else ""
    session.experience_state = _default_experience_state()

    session.planning_final_error = None
    session.max_iterations = (
        session.cfg.max_planning_loop_iterations
        if session.cfg.max_planning_loop_iterations > 0
        else int(session.cfg.max_real_steps)
    )
    session.prog.info(
        "planning_outer_loop_cap planner_i_max=%s (from --max-planning-loop-iterations or --max-real-steps) "
        "max_real_steps=%s",
        session.max_iterations,
        int(session.cfg.max_real_steps),
    )

    return session, None
