"""Montezuma 子目标 WM/REAL planner — `main()` 实现（由原 scripts/run_wm_plan_subgoal_execute_montezuma.py 迁入）。"""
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

def main() -> int:
    cfg, cfg_err = load_run_config()
    if cfg_err is not None:
        return cfg_err

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    from games.registry import make

    api_key = os.environ.get(cfg.llm_api_key_env, "").strip()
    if not api_key:
        print(f"[error] 需要环境变量 {cfg.llm_api_key_env}", file=sys.stderr)
        return 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if cfg.log_dir:
        log_dir = os.path.abspath(cfg.log_dir)
    else:
        log_dir = os.path.join(repo_root(), "planning_exec_logs", f"subgoal_montezuma_{ts}")
    os.makedirs(log_dir, exist_ok=True)

    if cfg.save_frames_dir:
        frames_dir = os.path.abspath(cfg.save_frames_dir)
        os.makedirs(frames_dir, exist_ok=True)
    elif cfg.save_frames:
        frames_dir = os.path.join(log_dir, f"frames_{ts}")
        os.makedirs(frames_dir, exist_ok=True)
    else:
        frames_dir = None

    wm_preview_dir: Optional[str] = None
    if cfg.save_wm_preview_frames:
        want_real_png = cfg.lookahead_mode == "real"
        want_wm_exec_png = cfg.lookahead_mode == "wm" and cfg.wm_backend == "exec_py"
        if not want_real_png and not want_wm_exec_png:
            if not cfg.quiet:
                print(
                    "[lookahead_preview] --save-wm-preview-frames：当前组合下不导出预览图"
                    "（REAL 前瞻 / exec_py WM 以外已忽略；PoE WM 暂未实现 PNG）。",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            if cfg.wm_preview_frames_dir:
                wm_preview_dir = os.path.abspath(cfg.wm_preview_frames_dir)
            elif want_real_png:
                wm_preview_dir = os.path.join(log_dir, f"real_lookahead_preview_{ts}")
            else:
                wm_preview_dir = os.path.join(log_dir, f"wm_preview_{ts}")
            os.makedirs(wm_preview_dir, exist_ok=True)
            if not cfg.quiet:
                _kind = (
                    "ALE REAL §3 各候选 rollout 末帧"
                    if want_real_png
                    else "exec_py WM pygame"
                )
                print(
                    f"[lookahead_preview] {_kind} PNG → {wm_preview_dir}",
                    file=sys.stderr,
                    flush=True,
                )

    if frames_dir and not cfg.quiet:
        print(f"[frames] 将 PNG 帧保存到目录: {os.path.abspath(frames_dir)}", file=sys.stderr, flush=True)
        print(
            "[frames] 命名：step_0000_INITIAL.png 为开局首帧（默认已前置一步 NOOP 避免黑屏），"
            "之后每提交一步为 step_<0001…>_<动作>.png；在文件浏览器中按文件名排序即可浏览全流程。",
            file=sys.stderr,
            flush=True,
        )

    env_render_mode = "rgb_array" if frames_dir or (
        cfg.save_wm_preview_frames and cfg.lookahead_mode == "real"
    ) else "none"
    env = make(cfg.game, render_mode=env_render_mode)  # type: ignore[arg-type]
    try:
        env.reset(level_id=cfg.level, seed=cfg.seed)
        env_actions = list(env.action_space())
        preferred = ["NOOP", "UP", "DOWN", "LEFT", "RIGHT", "FIRE", "LEFTFIRE", "RIGHTFIRE"]
        actions = [a for a in preferred if a in env_actions]
        if not actions:
            print("[error] 空动作空间", file=sys.stderr)
            return 2
    except Exception as e:
        print(f"[error] 无法创建环境: {e}", file=sys.stderr)
        return 2

    noop_action = "NOOP" if "NOOP" in actions else actions[0]

    init_fn: Any = None
    step_fn: Any = None
    wm_ns: Optional[Dict[str, Any]] = None
    wm_code_raw = ""
    wm_path_abs = ""
    poe_world_model: Any = None
    poe_learner: Any = None
    poe_cfg: Any = None
    llm_world_model: Optional[LLMWorldModel] = None
    if cfg.lookahead_mode == "wm":
        if cfg.wm_backend == "exec_py":
            from mindstudio.agent.evaluation import _safe_exec_wm

            wm_path_abs = os.path.abspath(str(cfg.wm_path).strip())
            if not os.path.isfile(wm_path_abs):
                print(f"[error] 找不到 WM 文件: {wm_path_abs}", file=sys.stderr)
                return 2
            with open(wm_path_abs, "r", encoding="utf-8") as fh:
                wm_code_raw = fh.read()
            wm_ns = _safe_exec_wm(wm_code_raw)
            if wm_ns is None:
                print("[error] WM 代码无法执行（语法/运行错误）", file=sys.stderr)
                return 2
            init_fn = wm_ns.get("init_state")
            step_fn = wm_ns.get("step")
            if not callable(init_fn) or not callable(step_fn):
                print("[error] WM 缺少 init_state() 或 step()", file=sys.stderr)
                return 2
        elif cfg.wm_backend == "llm":
            llm_world_model = LLMWorldModel()
            wm_path_abs = "(llm_wm)"
        else:
            poe_root = str(cfg.poe_root or os.environ.get("POE_WORLD_ROOT", "")).strip()
            if not poe_root:
                poe_root = "/data/ydongbl/poe-world"
            poe_ck = str(cfg.poe_checkpoint_dir).strip()
            if not poe_ck:
                poe_ck = os.path.join(poe_root, "saved_checkpoints_MontezumaRevenge_basic17")
            if poe_root not in sys.path:
                sys.path.insert(0, poe_root)
            wm_path_abs = os.path.abspath(poe_ck)
            try:
                from mindstudio.poeworld_wm.loader import load_poe_world_model

                poe_world_model, poe_cfg, poe_learner = load_poe_world_model(
                    poe_root=poe_root,
                    checkpoint_folder=poe_ck,
                    obs_dataset_key=str(cfg.poe_obs_dataset_key),
                    det_world_model=not bool(cfg.no_poe_det_world_model),
                    provider=str(cfg.poe_provider),
                )
            except Exception as ex:
                print(f"[error] 加载 PoE WorldModel 失败: {ex}", file=sys.stderr)
                return 2

    def _log(msg: str) -> None:
        if not cfg.quiet:
            print(msg, file=sys.stderr, flush=True)

    progress_log_path = cfg.progress_log or os.path.join(log_dir, f"subgoal_progress_{ts}.log")
    prog = rpe._setup_progress_logger(progress_log_path)

    llm_prompt_dir: Optional[str] = None
    if cfg.save_llm_prompts_dir:
        llm_prompt_dir = os.path.abspath(cfg.save_llm_prompts_dir)
        os.makedirs(llm_prompt_dir, exist_ok=True)
    elif cfg.save_llm_prompts:
        llm_prompt_dir = os.path.join(log_dir, f"llm_prompts_{ts}")
        os.makedirs(llm_prompt_dir, exist_ok=True)

    llm_user_prompt_template: Optional[str] = None
    template_resolved: Optional[str] = None
    if cfg.llm_user_prompt_template_path is None:
        template_resolved = os.path.abspath(default_one_step_prompt_template_path(cfg.language))
    elif str(cfg.llm_user_prompt_template_path).strip() == "":
        template_resolved = None
    else:
        template_resolved = os.path.abspath(cfg.llm_user_prompt_template_path)

    if template_resolved and os.path.isfile(template_resolved):
        with open(template_resolved, "r", encoding="utf-8") as f:
            llm_user_prompt_template = f.read()
        prog.info("llm_user_prompt_template_path=%s", template_resolved)
    elif template_resolved:
        prog.warning("找不到 prompt 模板文件，改用内置英文用户消息: %s", template_resolved)
        template_resolved = None

    llm_frame_image_dir: Optional[str] = None
    if cfg.llm_include_current_frame_image:
        llm_frame_image_dir = os.path.join(llm_prompt_dir or log_dir, f"llm_frames_{ts}")
        os.makedirs(llm_frame_image_dir, exist_ok=True)

    _lang = str(cfg.language).lower()
    goal_txt = (cfg.llm_goal_text or "").strip() or (
        (
            "Advance toward the key in Montezuma's Revenge; mitigate obvious hazards; "
            "choose actions using §3 WM candidate previews."
            if _lang == "en"
            else "在 Montezuma's Revenge 中向钥匙推进并规避明显危险；结合 §3 候选预览（WM）选动作。"
        )
        if cfg.lookahead_mode == "wm"
        else (
            "Advance toward the key in Montezuma's Revenge; choose actions using REAL branch previews."
            if _lang == "en"
            else "在 Montezuma's Revenge 中向钥匙推进并规避明显危险；结合 REAL 分支表选动作。"
        )
    )

    if cfg.lookahead_mode == "wm":
        if cfg.wm_backend == "poe":
            _log(
                "[plan] lookahead-mode=wm backend=poe：每轮用**当前真机物体快照**构造 PoE ObjList，"
                "再对各候选在 checkpoint WorldModel 上并行 rollout（忽略 --wm-lookahead-source 的 history 语义）。"
            )
            prog.info(
                "subgoal poe wm lookahead log_dir=%s checkpoint_dir=%s obs_dataset_key=%s",
                log_dir,
                wm_path_abs,
                cfg.poe_obs_dataset_key,
            )
        elif cfg.wm_backend == "llm":
            _llm_wm_model_display = str(cfg.llm_wm_model or cfg.llm_model or "").strip()
            _log(
                f"[plan] lookahead-mode=wm backend=llm：每轮对各候选动作调 LLM 预测下一帧状态"
                f"（model={_llm_wm_model_display}）。"
            )
            prog.info("subgoal llm_wm lookahead log_dir=%s llm_wm_model=%s", log_dir, _llm_wm_model_display)
        else:
            _log(
                f"[plan] lookahead-mode=wm backend=exec_py：每轮 LLM 前在 exec WM 上作候选 rollout"
                f"（--wm-lookahead-source={cfg.wm_lookahead_source}）。"
            )
            prog.info("subgoal wm lookahead log_dir=%s wm_path=%s", log_dir, wm_path_abs)
    else:
        _log(
            f"[plan] lookahead-mode=real：§3 依 --fire-commit-chain-len={cfg.fire_commit_chain_len}；"
            "K>1 时各候选 hypothetical 为首键+(K−1)×NOOP，末帧写入 compact；真机当拍仍仅 FIRE 族 K 帧宏。"
        )
        prog.info("subgoal real lookahead log_dir=%s", log_dir)

    prog.info(
        "prompt_assets language=%s dir=%s",
        str(cfg.language).lower(),
        prompts_assets_directory(str(cfg.language)),
    )

    if bool(cfg.compared_to_real):
        prog.info(
            "wm_vs_real_next_xy: enabled (--compared-to-real)；§3 WM 分支在 K=%s 时对**各候选**皆含首步 + (K−1)×%s。"
            "真机当拍仍仅对 FIRE 族提交 K 帧宏；**坐标命中率统计**仅计入 FIRE 族（非 FIRE 会因「预览 K 帧 vs 真机 1 步」不对齐而跳过）。",
            max(1, int(cfg.fire_commit_chain_len)),
            noop_action,
        )

    if bool(cfg.wm_real_branch_compare):
        prog.info(
            "wm_real_branch_compare: enabled (--wm-real-branch-compare)；WM 成功后追加整表 ALE 快照 REAL "
            "并逐候选比 player_xy（额外计入 total_speculative_env_steps）。"
        )

    real_history: List[str] = []
    rng = random.Random(cfg.seed + 31)

    execution_success = False
    execution_exit_reason: Optional[str] = None
    death_like = False
    total_reward = 0.0
    last_term = False
    step_error: Optional[str] = None
    llm_steps: List[Dict[str, Any]] = []
    llm_plan_queue: List[str] = []
    llm_plan_id = 0
    current_llm_subgoal: Optional[str] = None

    total_speculative = 0
    total_speculative_time_s = 0.0

    wm_next_state_precision_buckets: Dict[str, Dict[str, int]] = {}
    wm_next_state_precision_skips: collections.Counter[str] = collections.Counter()

    wm_real_branch_buckets: Dict[str, Dict[str, int]] = {}
    wm_real_branch_skips: collections.Counter[str] = collections.Counter()
    wm_real_branch_rounds_all_eight_exact = 0
    wm_real_branch_rounds_full_eight_pairs = 0

    if cfg.lookahead_mode == "wm":
        if cfg.wm_backend == "poe":
            sys_m = (
                "You are a short-horizon planner for Montezuma's Revenge. "
                "§3 uses **PoEWorld checkpoint predictions** from the current REAL object snapshot "
                "(not pygame WM). Prefer REAL §2 when PoE disagrees."
                ' Reply with ONLY JSON: {"subgoal":"...","actions":["ACTION"]}.'
            )
        else:
            sys_m = (
                "You are a short-horizon planner for Montezuma's Revenge. "
                "The USER Markdown includes (§1) REAL trajectory, (§2) current REAL state, "
                "(§3) each candidate action's hypothetical outcome from the **world model** (not ALE speculative steps), "
                "(§4) JSON output contract. "
                "When WM §3 disagrees with REAL §2, trust REAL observations for safety and subgoal alignment. "
                'Reply with ONLY JSON, preferably {"subgoal":"...","actions":["ACTION"]}.'
            )
    else:
        sys_m = (
            "You are a short-horizon planner for Montezuma's Revenge. "
            "The USER Markdown includes (§1) REAL trajectory, (§2) current REAL state, "
            "(§3) REAL emulator hypothetical branch previews (compact is the terminal frame of the rollout described in lookahead_note/K), "
            "(§4) JSON output contract. "
            "Infer the active subgoal from current_plan and REAL geometry. "
            "Prefer previews that advance the subgoal safely when lives or geometry imply danger. "
            'Reply with ONLY JSON, preferably {"subgoal":"...","actions":["ACTION"]}.'
        )
    if llm_user_prompt_template and str(cfg.language).lower() == "zh":
        if cfg.lookahead_mode == "wm":
            if cfg.wm_backend == "poe":
                sys_m = (
                    "你是 Montezuma's Revenge 的规划模型。§3 为 **PoEWorld 组合 WorldModel（checkpoint）**"
                    "在当前真机物体快照上的候选后果预览；非 exec_py 沙箱 WM。以【2】真机为准。只输出一行 JSON。"
                )
            else:
                sys_m = (
                    "你是 Montezuma's Revenge 的规划模型。§3 为世界模型 WM 上的候选后果预览（未在真机 ALE 上逐步试分支）；"
                    "以【2】真机状态与【1】轨迹为主做安全与子目标判断，WM 仅作参考。只输出一行 JSON，不要 Markdown 围栏。"
                )
        else:
            sys_m = (
                "你是 Montezuma's Revenge 的规划模型。§3：各候选在 `lookahead_note` 与 `--fire-commit-chain-len K` "
                "下一般为「首帧该键 + (K−1)×NOOP」后的紧凑状态（末尾帧）；**真机当拍仅 FIRE 族执行 K 帧跳跃宏**。只输出一行 JSON。"
            )

    last_snap_start: Optional[Dict[str, Any]] = None
    last_reward = 0.0
    last_term_flag = False
    last_trunc_flag = False
    episode_progress_lines: List[str] = []
    subgoal_execution_failures: List[str] = []
    full_real_trajectory_so_far: List[Dict[str, Any]] = []
    # save-frames 时默认先走一步 NOOP：ALE/Gymnasium 在 reset() 后直接抓 RGB 常为全零黑屏；
    # 放在 initial_* 之前，以便开局 bundle 与首帧规划看到的画面一致。
    if frames_dir and not bool(cfg.no_prime_noop_before_save_frames):
        try:
            env.step(noop_action)
            prog.info(
                "save_frames: primed 1× %s before initial snapshot / step_0000_INITIAL.png",
                noop_action,
            )
        except Exception as ex:
            prog.warning("save_frames: prime noop failed: %s", ex)

    initial_real_snapshot = rpe._compact_real_env_state(env)
    initial_player_xy = initial_real_snapshot.get("player_xy")
    initial_all_objects_snap = rpe._real_env_all_objects_snapshot(env)
    _game_key_run = normalize_game_key(cfg.game)
    episode_metrics: Optional[GameEpisodeMetrics] = None
    if _game_key_run in ("alien", "assault", "skiing"):
        episode_metrics = init_episode_metrics(cfg.game, initial_all_objects_snap)
        prog.info("episode_metrics_init %s", episode_metrics.to_extra_dict())
    key_vanish_success_enabled = bool(
        not cfg.no_success_on_field_key_vanish and field_level_key_from_objects_snapshot is not None
    )
    saw_field_key_on_objects = False
    if key_vanish_success_enabled:
        fk0 = field_level_key_from_objects_snapshot(initial_all_objects_snap)
        if fk0 is not None:
            saw_field_key_on_objects = True

    if frames_dir:
        reset_png = os.path.join(frames_dir, "step_0000_INITIAL.png")
        if not rpe._save_frame_png(env, reset_png, prog):
            msg = (
                f"[frames] 警告：未能写入首帧 {reset_png}。"
                "见进度日志中含 save_frame 的 WARNING；常见原因：缺 pillow/numpy、取不到 RGB。"
                "若 PNG 仍为全黑，请确认已从 reset 后对 env 渲染过帧；默认已在此处前插一步 NOOP，"
                "否则不要传 --no-prime-noop-before-save-frames。"
            )
            if not cfg.quiet:
                print(msg, file=sys.stderr, flush=True)
            prog.warning(msg)

    init_bundle_for_subgoal_spec_llm = _bundle_initial_real_for_subgoal_spec(
        initial_real_snapshot, initial_all_objects_snap
    )

    if cfg.llm_user_prompt_template_path is None:
        chain_template_file = os.path.abspath(default_one_step_prompt_template_path(cfg.language))
    elif str(cfg.llm_user_prompt_template_path).strip() == "":
        chain_template_file = os.path.abspath(default_one_step_prompt_template_path(cfg.language))
    else:
        chain_template_file = os.path.abspath(cfg.llm_user_prompt_template_path)

    subgoal_chain_text = _read_subgoal_semantic_block_from_plan_template(chain_template_file)
    if len(subgoal_chain_text) < 120:
        subgoal_chain_text = cfg.llm_current_plan_text
        prog.info("subgoal_semantic_block_short_using_current_plan_text chain_file=%s", chain_template_file)

    subgoal_completion_rubric: Dict[str, Any] = {}
    subgoal_spec_phase0_meta: Dict[str, Any] = {}

    spec_json_arg = (cfg.subgoal_completion_spec_json or "").strip()
    if spec_json_arg:
        sj = os.path.abspath(spec_json_arg)
        if not os.path.isfile(sj):
            print(f"[error] 找不到 --subgoal-completion-spec-json: {sj}", file=sys.stderr)
            return 2
        with open(sj, "r", encoding="utf-8") as fj:
            subgoal_completion_rubric = json.load(fj)
        if not isinstance(subgoal_completion_rubric, dict):
            print("[error] --subgoal-completion-spec-json 顶层须为 JSON object", file=sys.stderr)
            return 2
        subgoal_spec_phase0_meta = {"mode": "loaded_json", "path": sj}
        prog.info("subgoal_completion_spec loaded from %s", sj)
    elif cfg.no_subgoal_completion_spec_llm:
        subgoal_completion_rubric = {}
        subgoal_spec_phase0_meta = {"mode": "disabled_flag"}
        prog.info("subgoal_completion_spec_llm skipped (--no-subgoal-completion-spec-llm)")
    else:
        if cfg.subgoal_spec_prompt_path is None:
            spec_pf = os.path.abspath(default_subgoal_spec_prompt_template_path(cfg.language))
        elif str(cfg.subgoal_spec_prompt_path).strip() == "":
            spec_pf = ""
        else:
            spec_pf = os.path.abspath(cfg.subgoal_spec_prompt_path)

        if spec_pf and os.path.isfile(spec_pf):
            with open(spec_pf, "r", encoding="utf-8") as sf:
                body_tmpl_spec = sf.read()
            subgoal_spec_phase0_meta["prompt_template_path"] = spec_pf
        else:
            if spec_pf:
                prog.warning("subgoal_spec_prompt_path missing=%s — using fallback builtin body", spec_pf)
            _lang_sg = str(cfg.language).lower()
            if _lang_sg == "en":
                body_tmpl_spec = FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN
                subgoal_spec_phase0_meta["prompt_template_path"] = "FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN"
            else:
                body_tmpl_spec = FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE
                subgoal_spec_phase0_meta["prompt_template_path"] = "FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE"

        _spec_sys = SUBGOAL_SPEC_SYSTEM_EN if str(cfg.language).lower() == "en" else SUBGOAL_SPEC_SYSTEM_ZH
        subgoal_completion_rubric, raw_spec_out, spec_err = llm_infer_subgoal_completion_spec(
            goal_text=goal_txt,
            subgoal_chain_text=subgoal_chain_text,
            initial_bundle=init_bundle_for_subgoal_spec_llm,
            api_key=api_key,
            llm_model=cfg.llm_model,
            llm_base_url=cfg.llm_base_url,
            llm_temperature=cfg.llm_subgoal_spec_temperature,
            max_tokens=max(2048, int(cfg.llm_subgoal_spec_max_tokens)),
            prompt_body_template=body_tmpl_spec,
            system_prompt=_spec_sys,
            prog=prog,
        )
        subgoal_spec_phase0_meta.update(
            {
                "mode": "llm_phase0",
                "spec_llm_parse_error": spec_err,
                "spec_llm_raw_head": raw_spec_out[:2400],
            }
        )
        prog.info(
            "subgoal_completion_spec phase0 llm_done err=%s n_sub=%s",
            spec_err,
            len(subgoal_completion_rubric.get("subgoals", []))
            if isinstance(subgoal_completion_rubric.get("subgoals"), list)
            else "n/a",
        )

        if llm_prompt_dir:
            p0_json = os.path.join(llm_prompt_dir, "subgoal_completion_spec_phase0.json")
            with open(p0_json, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "phase0_user_template_path": subgoal_spec_phase0_meta.get("prompt_template_path"),
                        "parsed_spec": subgoal_completion_rubric,
                        "raw_model_text": raw_spec_out,
                        "bundle_sent": init_bundle_for_subgoal_spec_llm,
                    },
                    fh,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            prog.info("wrote phase0 subgoal_completion_spec dump=%s", p0_json)

    awaiting_death_reset = False
    death_count = 0

    geom_completed_max = 0
    checkpoint_hist_len_after_geom: Dict[int, int] = {}
    geom_ckpt_enabled = (
        bool(not cfg.no_geom_subgoal_checkpoints)
        and advance_geometry_checkpoint is not None
        and build_mindstu_history_from_trajectory_rows is not None
        and build_runner_state is not None
    )
    if not cfg.no_geom_subgoal_checkpoints and not geom_ckpt_enabled:
        prog.warning("几何 subgoal is_done 检查点不可用（导入 montezuma_subgoal_is_done_registry 失败）；已等价于关闭。")

    checkpoint_after_subgoal: Dict[str, int] = {}
    active_declared_subgoal_tracking: Optional[str] = None
    plan_attempt_counts: Dict[str, int] = {}
    subgoal_recovery_events: List[Dict[str, Any]] = []

    experience_file_path = (cfg.experience_file or "").strip()
    experience_enabled = bool(experience_file_path)
    experience_traj_anchor_list = [0]
    progress_human_mirror: List[str] = []

    experience_json_path = _experience_sidecar_json_path(experience_file_path) if experience_enabled else ""
    experience_state: Dict[str, Any] = _default_experience_state()

    def persist_experience_artifacts() -> None:
        if not experience_enabled:
            return
        _save_experience_state_json(experience_json_path, experience_state)
        _write_experience_md_mirror(experience_file_path, experience_state, log_dir_note=log_dir)

    if experience_enabled:
        d = os.path.dirname(os.path.abspath(experience_file_path))
        if d:
            os.makedirs(d, exist_ok=True)
        experience_state = _load_experience_state_json(experience_json_path)
        persist_experience_artifacts()

    def merge_experience_transition(old_tr: str, new_sg: str, observation: str) -> None:
        if not experience_enabled:
            return
        io = _subgoal_index_from_id(old_tr)
        ni = _subgoal_index_from_id(new_sg)
        if io is None or ni is None:
            prog.info("experience merge skip transition: non-numeric id %s->%s", old_tr, new_sg)
            return
        tkey = f"{io}_{ni}"
        tr_dict = experience_state.setdefault("transitions", {})
        prev = str(tr_dict.get(tkey, ""))
        merged, err = _experience_merge_via_llm(
            task="transition_merge",
            transition_key=tkey,
            previous_text=prev,
            observation=observation,
            game_axioms_zh=str(experience_state.get("game_axioms_zh", "")),
            api_key=api_key,
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            temperature=max(0.0, float(cfg.experience_llm_temperature)),
            max_tokens=max(128, int(cfg.experience_llm_max_tokens)),
            prog=prog,
        )
        if err or not merged:
            prog.warning("experience transition merge failed key=%s err=%s", tkey, err)
            return
        tr_dict[tkey] = merged[:2000]
        persist_experience_artifacts()

    def merge_experience_death(observation: str) -> None:
        if not experience_enabled:
            return
        prev = str(experience_state.get("death_and_falls_zh", ""))
        merged, err = _experience_merge_via_llm(
            task="death_merge",
            transition_key=None,
            previous_text=prev,
            observation=observation,
            game_axioms_zh=str(experience_state.get("game_axioms_zh", "")),
            api_key=api_key,
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            temperature=max(0.0, float(cfg.experience_llm_temperature)),
            max_tokens=max(128, int(cfg.experience_llm_max_tokens)),
            prog=prog,
        )
        if err or not merged:
            prog.warning("experience death merge failed err=%s", err)
            return
        experience_state["death_and_falls_zh"] = merged[:2000]
        persist_experience_artifacts()

    def merge_experience_recovery(observation: str) -> None:
        if not experience_enabled:
            return
        prev = str(experience_state.get("recovery_zh", ""))
        merged, err = _experience_merge_via_llm(
            task="recovery_merge",
            transition_key=None,
            previous_text=prev,
            observation=observation,
            game_axioms_zh=str(experience_state.get("game_axioms_zh", "")),
            api_key=api_key,
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            temperature=max(0.0, float(cfg.experience_llm_temperature)),
            max_tokens=max(128, int(cfg.experience_llm_max_tokens)),
            prog=prog,
        )
        if err or not merged:
            prog.warning("experience recovery merge failed err=%s", err)
            return
        experience_state["recovery_zh"] = merged[:2000]
        persist_experience_artifacts()

    planning_final_error: Optional[str] = None
    max_iterations = (
        cfg.max_planning_loop_iterations
        if cfg.max_planning_loop_iterations > 0
        else int(cfg.max_real_steps)
    )
    prog.info(
        "planning_outer_loop_cap planner_i_max=%s (from --max-planning-loop-iterations or --max-real-steps) "
        "max_real_steps=%s",
        max_iterations,
        int(cfg.max_real_steps),
    )

    def append_subgoal_execution_failure(reason: str, *, focus: Any = None, extra: str = "") -> None:
        trace = failure_trace_lines_from_trajectory(full_real_trajectory_so_far)
        focus_s = focus if focus is not None else "-"
        block = f"{reason} | focus_subgoal={focus_s}\n{trace}"
        if str(extra).strip():
            block += f"\n{str(extra).strip()}"
        subgoal_execution_failures.append(block)
        cap = _SUBGOAL_FAILURE_EVENTS_CAP
        if len(subgoal_execution_failures) > cap:
            del subgoal_execution_failures[:-cap]

    t = -1
    while True:
        t += 1
        if len(real_history) >= cfg.max_real_steps:
            append_subgoal_execution_failure(
                "max_real_steps_reached",
                focus=active_declared_subgoal_tracking or current_llm_subgoal,
                extra=f"planner_outer_i={t} cap={cfg.max_real_steps} committed={len(real_history)}",
            )
            break
        if t >= max_iterations:
            planning_final_error = planning_final_error or "max_planning_loop_iterations_hit"
            append_subgoal_execution_failure(
                "max_planning_loop_iterations_hit",
                focus=active_declared_subgoal_tracking or current_llm_subgoal,
                extra=f"planner_outer_i={t} cap={max_iterations} committed={len(real_history)}",
            )
            break

        snap_start = rpe._compact_real_env_state(env)
        all_objects_snap = rpe._real_env_all_objects_snapshot(env)

        last_step_real: Optional[Dict[str, Any]] = None
        if t > 0 and last_snap_start is not None:
            px0 = last_snap_start.get("player_xy")
            px1 = snap_start.get("player_xy")
            last_step_real = {
                "last_executed_action": real_history[-1],
                "last_reward": float(last_reward),
                "last_terminated": bool(last_term_flag),
                "last_truncated": bool(last_trunc_flag),
                "player_xy_immediately_before_that_action": px0,
                "player_xy_now_after_that_action": px1,
                "real_player_position_changed": px0 != px1,
            }

        traj_note: Dict[str, Any] = {}
        real_traj = list(full_real_trajectory_so_far)
        prog_lines = list(episode_progress_lines)
        if cfg.llm_max_trajectory_steps > 0:
            cap_lines = max(2, cfg.llm_max_trajectory_steps * 2)
            if len(prog_lines) > cap_lines:
                omitted = len(prog_lines) - cap_lines
                prog_lines = prog_lines[-cap_lines:]
                traj_note["prior_steps_progress_lines_omitted_oldest"] = omitted
            if len(real_traj) > cfg.llm_max_trajectory_steps:
                omitted = len(real_traj) - cfg.llm_max_trajectory_steps
                real_traj = real_traj[-cfg.llm_max_trajectory_steps :]
                traj_note["full_REAL_trajectory_steps_omitted_oldest"] = omitted

        had_queue = bool(llm_plan_queue)
        had_death_wait = bool(awaiting_death_reset)
        should_run_lookahead = (not had_death_wait) and (
            bool(cfg.lookahead_always) or (not had_queue)
        )

        t0_roll = time.perf_counter()
        branch_compact: Dict[str, Any] = {}
        branch_full: Dict[str, Any] = {}
        snapshot_mode = ""
        branch_err = "skipped_queued_action"
        speculative_this_round = 0
        wm_branch_compare_row: Optional[Dict[str, Any]] = None
        if should_run_lookahead:
            if cfg.lookahead_mode == "wm":
                if cfg.wm_backend == "poe":
                    from mindstudio.poeworld_wm.branch_table import build_poe_wm_one_step_branch_table
                    assert poe_world_model is not None
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        build_poe_wm_one_step_branch_table(
                            poe_world_model,
                            actions=actions,
                            real_objects_snapshot=all_objects_snap,
                            noop_action=noop_action,
                            fire_commit_chain_len=max(1, int(cfg.fire_commit_chain_len)),
                            lives_from_compact=snap_start,
                            det=not bool(cfg.no_poe_det_world_model),
                            prog=prog,
                        )
                    )
                elif cfg.wm_backend == "llm":
                    assert llm_world_model is not None
                    _llm_wm_model = str(cfg.llm_wm_model or cfg.llm_model or "").strip()
                    _llm_wm_base_url = str(cfg.llm_wm_base_url or cfg.llm_base_url or "").strip()
                    _llm_wm_api_key = str(
                        cfg.llm_wm_api_key
                        or os.environ.get("DEEPINFRA_API_KEY", "")
                        or ""
                    ).strip()
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        _build_llm_wm_one_step_branch_table(
                            llm_wm=llm_world_model,
                            current_state_dict=all_objects_snap,
                            actions=actions,
                            lives_fallback=snap_start.get("lives"),
                            model=_llm_wm_model,
                            api_key=_llm_wm_api_key,
                            base_url=_llm_wm_base_url,
                            temperature=float(cfg.llm_wm_temperature),
                            max_tokens=int(cfg.llm_wm_max_tokens),
                            prog=prog,
                        )
                    )
                else:
                    assert wm_ns is not None and init_fn is not None and step_fn is not None
                    branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                        _build_wm_one_step_branch_table(
                            init_fn=init_fn,
                            step_fn=step_fn,
                            wm_ns=wm_ns,
                            actions=actions,
                            real_history=real_history,
                            real_objects_snapshot=all_objects_snap,
                            noop_action=noop_action,
                            fire_commit_chain_len=max(1, int(cfg.fire_commit_chain_len)),
                            wm_lookahead_source=str(cfg.wm_lookahead_source),
                            lives_from_compact=snap_start,
                            prog=prog,
                            wm_preview_frame_dir=wm_preview_dir,
                            wm_preview_basename=(
                                f"planner_{t:04d}_committed_{len(real_history):04d}"
                                if wm_preview_dir
                                else ""
                            ),
                        )
                    )
            else:
                branch_compact, branch_full, snapshot_mode, branch_err, speculative_this_round = (
                    _build_real_one_step_branch_table(
                        env,
                        actions,
                        prog,
                        noop_action=noop_action,
                        fire_commit_chain_len=max(1, int(cfg.fire_commit_chain_len)),
                        real_preview_frame_dir=wm_preview_dir,
                        real_preview_basename=(
                            f"planner_{t:04d}_committed_{len(real_history):04d}"
                            if wm_preview_dir
                            else ""
                        ),
                    )
                )
            total_speculative += speculative_this_round
        roll_dt = time.perf_counter() - t0_roll
        if should_run_lookahead:
            total_speculative_time_s += roll_dt

        if (
            should_run_lookahead
            and cfg.lookahead_mode == "wm"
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
                if cfg.wm_backend == "poe"
                else str(cfg.wm_lookahead_source)
            )
            prog.info(
                "wm_lookahead parallel_branch_end_xy planner_i=%s committed=%s source=%s real_player_xy=%s "
                "wm_steps=%s per_action=%s "
                "（各键=从本拍同一 WM 起点独立 rollout 一条候选含宏后的终点；不是先 NOOP 再串其它动作。）",
                t,
                len(real_history),
                _src_tag,
                snap_start.get("player_xy"),
                speculative_this_round,
                json.dumps(wm_xy_log, ensure_ascii=False),
            )

        if (
            bool(cfg.wm_real_branch_compare)
            and should_run_lookahead
            and cfg.lookahead_mode == "wm"
        ):
            if branch_err or not branch_compact:
                wm_real_branch_skips["skipped_wm_branch_error_or_empty"] += 1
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
                        env,
                        actions,
                        prog,
                        noop_action=noop_action,
                        fire_commit_chain_len=max(1, int(cfg.fire_commit_chain_len)),
                    )
                )
                total_speculative += real_spec_steps
                if real_branch_err:
                    wm_real_branch_skips["real_branch_error"] += 1
                    wm_branch_compare_row = {
                        "counted": False,
                        "reason": "real_branch_error",
                        "error": real_branch_err,
                    }
                else:
                    def _br_bump(act_key: str, hit: bool) -> None:
                        b = wm_real_branch_buckets.setdefault(
                            act_key, {"n": 0, "exact_hits": 0}
                        )
                        b["n"] += 1
                        if hit:
                            b["exact_hits"] += 1

                    per_hit: Dict[str, Any] = {}
                    comparable: Dict[str, bool] = {}
                    for act_k in actions:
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
                    nf = len(actions)
                    if len(comparable) == nf and comparable and all(comparable.values()):
                        wm_real_branch_rounds_all_eight_exact += 1
                    if len(comparable) == nf:
                        wm_real_branch_rounds_full_eight_pairs += 1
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
                    prog.info(
                        "wm_real_branch_compare planner_i=%s committed=%s pairwise=%s/%s all_eight_exact=%s per_action_hit=%s",
                        t,
                        len(real_history),
                        wm_branch_compare_row["pairwise_hits"],
                        wm_branch_compare_row["pairwise_total"],
                        wm_branch_compare_row["all_actions_exact"],
                        json.dumps({a: comparable.get(a) for a in actions}, ensure_ascii=False),
                    )

        if geom_ckpt_enabled and geom_completed_max <= 0:
            _geom_directive_zh = (
                "几何检查点：`verified_max_subgoal_index`=0（寄存器尚未验证通过任何子目标）。"
                "**输出 JSON 的 `subgoal` 不得抢跑**：在索引未递增前勿写 `subgoal_2` 及更后。"
                "可依画面规划，但序号须与真实几何进度一致；仅凭「感觉」不算完成。"
            )
        elif geom_ckpt_enabled and geom_completed_max >= 8:
            _geom_directive_zh = (
                "几何检查点：已寄存器验证 subgoal_1..subgoal_8；请聚焦夺取钥匙或终局。"
                "未满足终局几何时勿主观宣告通关。"
            )
        elif geom_ckpt_enabled:
            _geom_directive_zh = (
                f"几何检查点：**寄存器已确认完成** subgoal_1..subgoal_{geom_completed_max}（硬性事实）。"
                f"下一轮 **`subgoal` 必须对齐** subgoal_{geom_completed_max + 1}（或与该进度相容的语义），"
                "在寄存器把 subgoal_{geom_completed_max + 1} 验证通过之前，**禁止**把 `subgoal` 写成 "
                f"`subgoal_{geom_completed_max + 2}` 或更后编号——「快完成了」不等于已完成。"
                "若与文字子目标描述矛盾，以本几何进度为准。"
            )
        else:
            _geom_directive_zh = "几何检查点：未启用或模块未载入；仅以启发式与其它字段为准。"

        sg1_done_h, sg1_diag = _montezuma_subgoal1_platform_heuristic(snap_start, branch_compact or {})
        engine_hints: Dict[str, Any] = {
            "montezuma_heuristic_subgoal_1_platform_likely_done": sg1_done_h,
            "montezuma_heuristic_subgoal_1_detail": sg1_diag,
            "declared_tracking_subgoal_id": active_declared_subgoal_tracking,
            "plan_attempt_counts_by_subgoal": dict(plan_attempt_counts),
            "max_plan_attempts_per_subgoal_cfg": cfg.max_plan_attempts_per_subgoal,
            "subgoal_recovery_cycles_so_far": len(subgoal_recovery_events),
            "hint": (
                "若 heuristic_subgoal_1_platform_likely_done=true，通常应切换到 subgoal_2；"
                "若仍宣称 subgoal_1 则可能少/多步走错（常见多按一次 DOWN 或未到平台却已切目标）。"
            ),
            "geometry_checkpoint_enabled": geom_ckpt_enabled,
            "geom_verified_subgoal_max_index": geom_completed_max,
            "geom_committed_lens_when_verified_by_subgoal_index": dict(checkpoint_hist_len_after_geom),
            "geometry_checkpoint_directive_zh": _geom_directive_zh,
        }

        fc_len_cfg = max(1, int(cfg.fire_commit_chain_len))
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
        elif cfg.lookahead_mode == "wm":
            if cfg.wm_backend == "poe":
                _poe_intro = (
                    "下列后果为从**当前真机物体列表快照**构造 PoE ObjList 后，"
                    f"在 PoEWorld 组合 WorldModel（checkpoint：`{wm_path_abs}`）上 hypothetical rollout；"
                    "非 exec_py 沙箱，也未在 ALE 上做快照分支。\n"
                )
                if fc_len_cfg > 1:
                    lookahead_note_zh = _poe_intro + (
                        f"- **每个候选**：连续 **{fc_len_cfg}** 步——首帧该按键，其后 **{fc_len_cfg - 1}** 步为 {noop_action}；"
                        "§3 为微序列**末尾**状态。\n"
                        f"- 初始化合成用观测键：`{cfg.poe_obs_dataset_key}`（与 poe-world `data/atari.py` 一致）。"
                        "\n提示：Ale 单拍只对 FIRE 族执行多步宏；本节 PoE K 帧仅为各候选等量 horizon 预览。"
                    )
                else:
                    lookahead_note_zh = _poe_intro + (
                        f"- 初始化合成用观测键：`{cfg.poe_obs_dataset_key}`。"
                    )
            elif fc_len_cfg > 1:
                lookahead_note_zh = (
                    "下列后果为从当前同步状态起在**世界模型 WM** 上 hypothetical 执行的结果（未写入真机 trajectory；"
                    "统计口径计作 WM step 次数）。\n"
                    f"- **每个候选动作**：连续 **{fc_len_cfg}** 步——首帧为该候选按键，其后 **{fc_len_cfg - 1}** "
                    f"步固定为 {noop_action}；§3 compact 为该微序列**最后一帧**。\n"
                    "**注意：**真机在同一 planner 节拍内仍以 FIRE 跳跃宏为多步对齐；LEFT/RIGHT/UP/DOWN 本节仅为等量 K 帧只读预览。\n"
                    f"- WM 起点：`--wm-lookahead-source={cfg.wm_lookahead_source}`。"
                )
            else:
                lookahead_note_zh = (
                    "下列每个候选动作为：在 WM 上对当前同步状态做单步 hypothetical step 后的紧凑结果；"
                    f"未写入真机。WM 起点 `--wm-lookahead-source={cfg.wm_lookahead_source}`。"
                )
        elif fc_len_cfg > 1:
            lookahead_note_zh = (
                "下列后果为从当前帧起在真实仿真器中 hypothetical 执行后的结果（仿真完毕已恢复原状态，未写入真实 trajectory）。\n"
                f"- **每个候选**：**连续 {fc_len_cfg} 步**——第 **1** 步为该动作，其后 **{fc_len_cfg - 1}** 步固定为 "
                f"{noop_action}；§3 compact 为该序列**最后一帧**状态。\n"
                "**注意：**真机单拍只对 FIRE / LEFTFIRE / RIGHTFIRE 提交等价宏；左/右/上/下一节为 K 帧后果预览。\n"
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
                if cfg.lookahead_mode == "wm" and cfg.wm_backend == "poe"
                else (
                    "llm_wm_branch"
                    if cfg.lookahead_mode == "wm" and cfg.wm_backend == "llm"
                    else ("wm_branch" if cfg.lookahead_mode == "wm" else "ale_snapshot_branch")
                )
            )
        )

        user_payload: Dict[str, Any] = {
            "goal": goal_txt,
            "current_plan": cfg.llm_current_plan_text,
            "subgoal_completion_spec": subgoal_completion_rubric,
            "planner_iteration_index": t,
            "real_step_index": t,
            "plan_chunk_steps": max(1, cfg.llm_plan_chunk_steps),
            "fire_commit_chain_len": fc_len_cfg,
            "lookahead_note": lookahead_note_zh,
            "lookahead_engine": _lookahead_engine_tag,
            "lookahead_snapshot_mode": snapshot_mode if snapshot_mode else None,
            "lookahead_branch_error": branch_err if branch_err and branch_err != "skipped_queued_action" else None,
            "death_count": death_count,
            "awaiting_death_reset": awaiting_death_reset,
            "initial_player_xy": initial_player_xy,
            "geometry_checkpoint": {
                "enabled": geom_ckpt_enabled,
                "verified_max_subgoal_index": geom_completed_max,
                "committed_action_count_when_each_subgoal_verified": dict(
                    checkpoint_hist_len_after_geom
                ),
                "directive_zh": _geom_directive_zh,
            },
            "executed_action_history_length": len(real_history),
            "executed_action_history": list(real_history),
            "history_tail_actions_only": list(real_history[-16:]),
            "queued_actions_from_previous_llm_plan": list(llm_plan_queue),
            "lookahead_always": bool(cfg.lookahead_always),
            "current_llm_subgoal": current_llm_subgoal,
            "current_subgoal_hint": rpe._infer_montezuma_subgoal_hint(snap_start, all_objects_snap),
            "REAL_trajectory_summary": rpe._summarize_real_trajectory_for_prompt(full_real_trajectory_so_far),
            "full_REAL_trajectory_so_far": real_traj,
            "CURRENT_REAL_all_objects": all_objects_snap,
            "REAL_env_compact_at_plan_time": snap_start,
            "allowed_actions_in_order": list(actions),
            "action_semantics": {a: rpe._montezuma_action_semantics().get(a, "") for a in actions},
            "candidate_actions_one_step_REAL_predictions": branch_compact,
            "candidate_actions_one_step_REAL_full_predictions": branch_full,
            "lookahead_predictions_are_wm": cfg.lookahead_mode == "wm",
            "wm_backend": cfg.wm_backend if cfg.lookahead_mode == "wm" else None,
            "poe_obs_dataset_key": (
                cfg.poe_obs_dataset_key if cfg.lookahead_mode == "wm" and cfg.wm_backend == "poe" else None
            ),
            "lookahead_preview_disclaimer_zh_raw": (
                " **注意：【3】中键名 candidate_actions_one_step_REAL_* 沿用 v3 模板；当 lookahead_engine=wm_branch 时其内为 WM 预测，可能与真机不一致；请以【2】真机状态为准。**"
                if cfg.lookahead_mode == "wm"
                else ""
            ),
            "wm_lookahead_source": cfg.wm_lookahead_source if cfg.lookahead_mode == "wm" else None,
            "wm_path": wm_path_abs if cfg.lookahead_mode == "wm" else None,
            "candidate_actions_one_step_WM_predictions": (
                branch_compact if cfg.lookahead_mode == "wm" else None
            ),
            "candidate_actions_one_step_WM_full_predictions": (
                branch_full if cfg.lookahead_mode == "wm" else None
            ),
            "lookahead_wall_time_seconds_last_round": float(roll_dt),
            "lookahead_speculative_env_steps_last_round": speculative_this_round,
            **traj_note,
            "last_step_REAL_env_feedback": last_step_real,
            "engine_hints": engine_hints,
            "accumulated_experience_md": (
                _render_experience_state_for_prompt(
                    experience_state,
                    max_chars=max(4096, int(cfg.experience_inject_max_chars)),
                )
                if experience_enabled
                else "（未启用 --experience-file。）"
            ),
            "subgoal_execution_failures_recent": list(subgoal_execution_failures),
        }

        user_text, payload_as_sent = _build_llm_user_message_real_lookahead(
            user_payload,
            max_json_chars=max(4096, cfg.llm_context_max_chars),
            prompt_template=llm_user_prompt_template,
            plan_chunk_steps=max(1, cfg.llm_plan_chunk_steps),
        )

        raw = ""
        plan_generated_this_step = False
        llm_plan_actions_this_call: List[str] = []
        prompt_paths: Optional[Dict[str, str]] = None
        current_frame_image_path: Optional[str] = None
        waiting_after_death = False
        forced_action_reason: Optional[str] = None
        next_action: Optional[str] = None

        if awaiting_death_reset and rpe._xy_near(snap_start.get("player_xy"), initial_player_xy):
            awaiting_death_reset = False
            current_llm_subgoal = None

        if awaiting_death_reset:
            waiting_after_death = True
            next_action = noop_action
        elif llm_plan_queue:
            next_action = llm_plan_queue.pop(0)
        elif branch_err not in ("", "skipped_queued_action"):
            prog.error("lookahead failed: %s", branch_err)
            step_error = branch_err
            llm_steps.append({"real_step": t, "error": branch_err, "lookahead_predictions": branch_compact})
            break
        else:
            if llm_frame_image_dir:
                frame_path = os.path.join(llm_frame_image_dir, f"step_{t:04d}.png")
                if rpe._save_frame_png(env, frame_path, prog):
                    current_frame_image_path = frame_path

            if llm_prompt_dir:
                prompt_paths = rpe._save_llm_turn_prompt_files(
                    llm_prompt_dir,
                    planner_loop_index=t,
                    system=sys_m,
                    user_message=user_text,
                    context_payload=payload_as_sent,
                    context_before_budget=json.loads(json.dumps(user_payload, ensure_ascii=False, default=str)),
                    model=cfg.llm_model,
                    temperature=cfg.llm_temperature,
                    current_frame_image_path=current_frame_image_path,
                )

            try:
                raw = rpe._llm_chat_openai_compatible(
                    system=sys_m,
                    user=user_text,
                    model=cfg.llm_model,
                    temperature=cfg.llm_temperature,
                    max_tokens=cfg.llm_max_tokens,
                    base_url=cfg.llm_base_url,
                    api_key=api_key,
                    image_path=current_frame_image_path,
                )
            except Exception as ex:
                step_error = f"llm call failed: {ex}"
                prog.error("llm t=%s %s", t, ex)
                llm_steps.append({"real_step": t, "error": step_error})
                break

            parsed_subgoal, parsed_actions = rpe._extract_llm_action_plan(
                raw,
                actions,
                max_actions=max(1, cfg.llm_plan_chunk_steps),
            )
            if parsed_actions:
                new_sg = _normalize_llm_subgoal_id(parsed_subgoal, raw)
                old_tr = active_declared_subgoal_tracking
                if old_tr is not None and new_sg != old_tr:
                    checkpoint_after_subgoal[old_tr] = len(real_history)
                    if experience_enabled:
                        seg = full_real_trajectory_so_far[experience_traj_anchor_list[0] :]
                        seg_json = json.dumps(seg, ensure_ascii=False, default=str)
                        if len(seg_json) > 12000:
                            seg_json = seg_json[-12000:]
                        plog = "\n".join(progress_human_mirror[-42:])
                        merge_experience_transition(
                            old_tr,
                            new_sg,
                            (
                                f"事件=declared_shift {old_tr}->{new_sg}; planner_t={t}; "
                                f"player_xy_plan≈{snap_start.get('player_xy')}; committed_len={len(real_history)}。\n"
                                f"progress_mirror:\n{plog}\n"
                                f"REAL_traj_segment_json:\n{seg_json}\n"
                                "请将本段压成**单段**更新到该转移键；若先前笔记与坐标事实矛盾请直接改正。"
                            ),
                        )
                        experience_traj_anchor_list[0] = len(full_real_trajectory_so_far)

                active_declared_subgoal_tracking = new_sg
                plan_attempt_counts[new_sg] = plan_attempt_counts.get(new_sg, 0) + 1
                violating_cnt = plan_attempt_counts[new_sg]

                if violating_cnt > max(1, cfg.max_plan_attempts_per_subgoal):
                    fk = _subgoal_index_from_id(new_sg) or 1
                    replay_actions: List[str] = []
                    if fk > 1:
                        prev_k = fk - 1
                        pk = f"subgoal_{prev_k}"
                        end_idx = checkpoint_after_subgoal.get(pk)
                        if end_idx is None:
                            prog.warning(
                                "recovery_missing_checkpoint_after=%s replay_empty subgoal_recovery",
                                pk,
                            )
                            replay_actions = []
                        else:
                            replay_actions = list(real_history[: int(end_idx)])
                    recover_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    failure_log_path = os.path.join(
                        log_dir, f"subgoal_plan_fail_{new_sg}_{recover_tag}.log"
                    )
                    tail_llm_steps = llm_steps[-40:] if len(llm_steps) > 40 else list(llm_steps)
                    analytic = [
                        f"规划 LLM 在 {cfg.max_plan_attempts_per_subgoal} 轮内仍将焦点放在 {new_sg}。",
                        f"快照时 player_xy={snap_start.get('player_xy')} heuristic_sg1_platform_done={sg1_done_h} detail={sg1_diag}",
                        "建议：若在平台带(y>=114)且 DOWN 预览 y 不降，应考虑 subgoal_2；常为少走/多做一步 DOWN。",
                    ]
                    replay_summary = {
                        "replay_action_count": len(replay_actions),
                        "replay_tail_actions_preview": replay_actions[-24:] if replay_actions else [],
                        "checkpoint_table": dict(checkpoint_after_subgoal),
                    }
                    plan_fail_trace = failure_trace_lines_from_trajectory(full_real_trajectory_so_far)
                    _write_subgoal_planning_failure_log(
                        path=failure_log_path,
                        failed_sg=new_sg,
                        attempts_used=violating_cnt,
                        max_attempts=cfg.max_plan_attempts_per_subgoal,
                        replay_prefix_summary=replay_summary,
                        analytic_lines=analytic,
                        llm_tail=tail_llm_steps,
                        committed_action_trace_text=plan_fail_trace,
                    )

                    if len(subgoal_recovery_events) >= max(1, cfg.max_subgoal_recovery_cycles):
                        planning_final_error = (
                            f"SUBGOAL_PLANNING_EXHAUSTED:{new_sg}:max_recovery_cycles="
                            f"{cfg.max_subgoal_recovery_cycles}:see {failure_log_path}"
                        )
                        step_error = planning_final_error
                        prog.error(planning_final_error)
                        llm_steps.append(
                            {
                                "real_step": t,
                                "subgoal_recovery_cap": True,
                                "failed_subgoal": new_sg,
                                "failure_log": failure_log_path,
                            }
                        )
                        break

                    prog.warning(
                        "subgoal_recovery subgoal=%s replay_len=%s log=%s",
                        new_sg,
                        len(replay_actions),
                        failure_log_path,
                    )
                    _replay_prefix_in_env(env, replay_actions, level=cfg.level, seed=cfg.seed)

                    old_hist = len(real_history)
                    real_history = list(replay_actions)
                    llm_plan_queue.clear()
                    current_llm_subgoal = None
                    active_declared_subgoal_tracking = None
                    plan_attempt_counts.clear()
                    ck_snap_before_recovery_clear = dict(checkpoint_after_subgoal)
                    checkpoint_after_subgoal.clear()
                    last_snap_start = None
                    last_reward = 0.0
                    last_term_flag = False
                    last_trunc_flag = False
                    awaiting_death_reset = False
                    episode_progress_lines.append(
                        f"RECOVERY t={t} failed_focus={new_sg} replay={len(real_history)} log={failure_log_path} "
                        f"(cleared traj prompt tail; abandoned pre-replay hist_len={old_hist})"
                    )
                    full_real_trajectory_so_far.clear()
                    if experience_enabled:
                        experience_traj_anchor_list[0] = 0
                        progress_human_mirror.clear()
                        merge_experience_recovery(
                            json.dumps(
                                {
                                    "explanation_zh": (
                                        "规划 recovery：real_history 截断并重放；replay 静默，progress log 无缺行。"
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
                        "recovery_index": len(subgoal_recovery_events) + 1,
                    }
                    subgoal_recovery_events.append(recovery_ev)
                    llm_steps.append(
                        {
                            "real_step": t,
                            "recovery_event": True,
                            "recovery_detail": recovery_ev,
                        }
                    )
                    continue

                llm_plan_id += 1
                current_llm_subgoal = parsed_subgoal
                llm_plan_queue = list(parsed_actions)
                llm_plan_actions_this_call = list(parsed_actions)
                plan_generated_this_step = True
                next_action = llm_plan_queue.pop(0)
            else:
                prog.warning("llm parse fail t=%s raw_head=%s", t, raw[:400])
                if cfg.single_step_fallback == "noop":
                    next_action = noop_action
                elif cfg.single_step_fallback == "random":
                    next_action = rng.choice(list(actions))
                else:
                    llm_steps.append({"real_step": t, "fallback": "stop", "llm_raw": raw[:2000]})
                    break

        assert next_action is not None
        forced_action, forced_reason = rpe._forced_action_for_real_state(snap_start, actions)
        if forced_action and next_action != forced_action:
            forced_action_reason = forced_reason
            llm_plan_queue.clear()
            current_llm_subgoal = "下梯子到平台"
            next_action = forced_action

        fc_live = max(1, int(cfg.fire_commit_chain_len))
        micro_plan_exec = _micro_actions_for_fire_commit(next_action, noop_action, fc_live)

        accumulated_reward_iter = 0.0
        iteration_micro_actions_done: List[str] = []
        micro_step_exc_break = False

        iteration_snap_after: Optional[Dict[str, Any]] = None

        death_event_final = False

        last_mic_reward = 0.0
        last_mic_terminated = False
        last_mic_truncated = False
        lives_here_before_PRIMARY: Any = snap_start.get("lives")
        lives_after_FINAL: Any = snap_start.get("lives")

        replay_snap_fixed = False

        for mic_i, mic_action in enumerate(micro_plan_exec):
            if len(real_history) >= cfg.max_real_steps:
                break

            snap_before_mic = rpe._compact_real_env_state(env)
            lives_here_before = snap_before_mic.get("lives")
            if mic_i == 0:
                lives_here_before_PRIMARY = lives_here_before

            try:
                _st, reward, terminated, truncated, _info = env.step(mic_action)
            except Exception as ex:
                step_error = f"env.step failed: {ex}"
                llm_steps.append({"real_step": t, "action": mic_action, "error": step_error})
                micro_step_exc_break = True
                break

            real_history.append(mic_action)
            iteration_micro_actions_done.append(mic_action)
            snap_after_real = rpe._compact_real_env_state(env)
            iteration_snap_after = snap_after_real
            lives_here_after = snap_after_real.get("lives")

            accumulated_reward_iter += float(reward)
            last_mic_reward = float(reward)
            last_mic_terminated = bool(terminated)
            last_mic_truncated = bool(truncated)
            lives_after_FINAL = lives_here_after

            _committed = len(real_history)
            _sg_ix = (
                _subgoal_index_from_id(active_declared_subgoal_tracking)
                if active_declared_subgoal_tracking
                else None
            )
            if _sg_ix is not None:
                _sg_prog: Any = _sg_ix
            elif active_declared_subgoal_tracking:
                _sg_prog = active_declared_subgoal_tracking
            elif current_llm_subgoal:
                _sg_prog = current_llm_subgoal
            else:
                _sg_prog = "-"
            prog.info(
                "committed=%s planner_i=%s subgoal=%s action=%s player=%s lives=%s",
                _committed,
                t,
                _sg_prog,
                mic_action,
                snap_after_real.get("player_xy"),
                lives_here_after,
            )
            death_focus_snap = active_declared_subgoal_tracking or current_llm_subgoal
            if experience_enabled:
                progress_human_mirror.append(
                    f"committed={_committed} planner_i={t} subgoal={_sg_prog} action={mic_action} "
                    f"player={snap_after_real.get('player_xy')} lives={lives_here_after}"
                )
                if len(progress_human_mirror) > 240:
                    del progress_human_mirror[:-240]

            is_death_micro = bool(terminated and float(reward) <= 0)
            if isinstance(lives_here_before, int) and isinstance(lives_here_after, int):
                if lives_here_after < lives_here_before:
                    is_death_micro = True

            fr_row = forced_action_reason if mic_i == 0 else None
            full_real_trajectory_so_far.append(
                {
                    "after_step": len(real_history),
                    "planner_loop_index": t,
                    "action": mic_action,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "llm_subgoal": current_llm_subgoal,
                    "forced_action_reason": fr_row,
                    "death": bool(is_death_micro),
                    "lookahead_speculative_env_steps_this_round": speculative_this_round,
                    "REAL_player_xy_before": snap_before_mic.get("player_xy"),
                    "REAL_player_xy_after": snap_after_real.get("player_xy"),
                }
            )

            if geom_ckpt_enabled and not is_death_micro:
                objs_after_geom = rpe._real_env_all_objects_snapshot(env)
                geom_state = build_runner_state(  # type: ignore[misc]
                    compact=snap_after_real,
                    all_objects_snap=objs_after_geom,
                )
                mind_hist_geom = build_mindstu_history_from_trajectory_rows(  # type: ignore[misc]
                    full_real_trajectory_so_far
                )
                while True:
                    new_geom_max, checkpoint_hist_len_after_geom = advance_geometry_checkpoint(  # type: ignore[misc]
                        geom_completed_max=geom_completed_max,
                        checkpoint_hist_len_after=checkpoint_hist_len_after_geom,
                        state=geom_state,
                        mindstu_history=mind_hist_geom,
                        committed_len=len(real_history),
                    )
                    if new_geom_max == geom_completed_max:
                        break
                    geom_completed_max = new_geom_max
                    prog.info(
                        "geom_subgoal_completed verified_sg=%s committed_len=%s checkpoint_hist_lens=%s",
                        geom_completed_max,
                        len(real_history),
                        dict(checkpoint_hist_len_after_geom),
                    )

            episode_progress_lines.append(
                f"subgoal_real planner_i={t} committed={len(real_history)} action={mic_action} "
                f"after={snap_after_real} rew={reward} speculative_table_keys={len(branch_compact)} micro_i={mic_i}"
            )

            total_reward += float(reward)

            if experience_enabled and is_death_micro:
                tail = full_real_trajectory_so_far[-36:]
                tail_txt = json.dumps(tail, ensure_ascii=False, default=str)
                if len(tail_txt) > 14000:
                    tail_txt = tail_txt[-14000:]
                mirror = "\n".join(progress_human_mirror[-48:])
                merge_experience_death(
                    (
                        f"death_event terminated={terminated} reward={reward} "
                        f"lives {lives_here_before}->{lives_here_after}; "
                        f"focus_tracking={death_focus_snap} executed={mic_action}。\n"
                        f"mirror:\n{mirror}\n"
                        f"traj_tail:\n{tail_txt}\n"
                        "请将教训合并进唯一字段：指出与坠落相关的坐标模式和须禁止的动作节律。"
                    )
                )
                experience_traj_anchor_list[0] = len(full_real_trajectory_so_far)

            if is_death_micro:
                death_event_final = True
                death_count += 1
                append_subgoal_execution_failure(
                    "death_or_life_loss",
                    focus=death_focus_snap,
                    extra=(
                        f"terminated={terminated} reward={reward} "
                        f"lives={lives_here_before}->{lives_here_after} micro_action={mic_action}"
                    ),
                )
                geom_replay_kept_prefix = 0
                candidate_keep = checkpoint_hist_len_after_geom.get(geom_completed_max, 0) if geom_ckpt_enabled else 0
                if (
                    geom_ckpt_enabled
                    and candidate_keep > 0
                    and candidate_keep <= len(real_history)
                    and not terminated
                ):
                    replay_prefix = real_history[: int(candidate_keep)]
                    hist_before_truncate = len(real_history)
                    try:
                        _replay_prefix_in_env(env, replay_prefix, level=cfg.level, seed=cfg.seed)
                        real_history[:] = replay_prefix
                        full_real_trajectory_so_far.clear()
                        episode_progress_lines.clear()
                        experience_traj_anchor_list[0] = 0
                        llm_plan_queue.clear()
                        current_llm_subgoal = None
                        active_declared_subgoal_tracking = None
                        checkpoint_after_subgoal.clear()
                        plan_attempt_counts.clear()
                        awaiting_death_reset = False
                        last_snap_start = rpe._compact_real_env_state(env)
                        replay_snap_fixed = True
                        geom_replay_kept_prefix = int(candidate_keep)
                        episode_progress_lines.append(
                            f"GEOM_DEATH_REPLAY kept_actions={geom_replay_kept_prefix} "
                            f"geom_verified_max_sg={geom_completed_max} dropped_fatal_tail"
                        )
                        prog.warning(
                            "GEOM_DEATH_REPLAY kept_prefix_len=%s geom_verified_sg_max=%s "
                            "(hist_len_before_drop=%s dropped=%s)",
                            geom_replay_kept_prefix,
                            geom_completed_max,
                            hist_before_truncate,
                            max(0, hist_before_truncate - geom_replay_kept_prefix),
                        )
                    except Exception as ex:
                        prog.warning("GEOM_DEATH_REPLAY failed, falling back to normal death wait: %s", ex)
                        geom_replay_kept_prefix = 0

                if geom_replay_kept_prefix == 0:
                    llm_plan_queue.clear()
                    current_llm_subgoal = None
                    active_declared_subgoal_tracking = None
                    checkpoint_after_subgoal.clear()
                    plan_attempt_counts.clear()
                    if not terminated:
                        awaiting_death_reset = True

            if frames_dir:
                rpe._save_frame_png(
                    env,
                    os.path.join(
                        frames_dir,
                        f"step_{len(real_history):04d}_{rpe._safe_frame_token(mic_action)}.png",
                    ),
                    prog,
                )

            if is_death_micro:
                break
            if terminated or truncated:
                break

        if micro_step_exc_break:
            break

        if not replay_snap_fixed:
            last_snap_start = snap_start

        reward = accumulated_reward_iter
        last_reward = float(last_mic_reward)
        last_term_flag = bool(last_mic_terminated)
        last_trunc_flag = bool(last_mic_truncated)
        terminated = bool(last_mic_terminated)
        truncated = bool(last_mic_truncated)
        lives_before = lives_here_before_PRIMARY
        lives_after = lives_after_FINAL
        is_death_event = bool(death_event_final)
        last_term = last_term_flag
        snap_after_real = iteration_snap_after or rpe._compact_real_env_state(env)

        wm_precision_row: Optional[Dict[str, Any]] = None
        if bool(cfg.compared_to_real) and cfg.lookahead_mode == "wm":
            if not should_run_lookahead:
                wm_next_state_precision_skips["skipped_no_wm_lookahead_round"] += 1
                wm_precision_row = {"counted": False, "reason": "no_wm_lookahead_this_round"}
            elif branch_err:
                wm_next_state_precision_skips["skipped_branch_error"] += 1
                wm_precision_row = {
                    "counted": False,
                    "reason": "lookahead_branch_error",
                    "branch_error": branch_err,
                }
            elif not iteration_micro_actions_done:
                wm_next_state_precision_skips["skipped_no_micro_commit"] += 1
                wm_precision_row = {"counted": False, "reason": "no_micro_commit"}
            elif micro_step_exc_break:
                wm_next_state_precision_skips["skipped_micro_step_exception"] += 1
                wm_precision_row = {"counted": False, "reason": "micro_step_exception_break"}
            else:
                primary = iteration_micro_actions_done[0]
                _fcc = max(1, int(cfg.fire_commit_chain_len))
                if _fcc > 1 and primary not in ("FIRE", "LEFTFIRE", "RIGHTFIRE"):
                    wm_next_state_precision_skips["skipped_non_fire_k_preview_vs_commit_1_step"] += 1
                    wm_precision_row = {
                        "counted": False,
                        "primary_action": primary,
                        "reason": "wm_branch_preview_k_horizon_real_executes_one_micro_step",
                        "fire_commit_chain_len_cfg": _fcc,
                    }
                else:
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
                        wm_next_state_precision_skips["skipped_missing_xy_or_wm_error"] += 1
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
                            b = wm_next_state_precision_buckets.setdefault(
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
                        prog.info(
                            "wm_vs_real_next_xy planner_i=%s committed=%s action=%s wm_xy=%s real_xy=%s exact_hit=%s",
                            t,
                            len(real_history),
                            primary,
                            wm_precision_row["wm_predicted_xy"],
                            wm_precision_row["real_xy_after_macro"],
                            exact_hit,
                        )

        _llm_step_entry = {
                "planner_iteration": t,
                "committed_env_steps_after_macro": len(real_history),
                "real_step": t,
                "action": iteration_micro_actions_done[0] if iteration_micro_actions_done else next_action,
                "micro_commit_actions": list(iteration_micro_actions_done),
                "fire_commit_chain_len": fc_live,
                "reward": float(reward),
                "llm_subgoal": current_llm_subgoal,
                "plan_generated_this_step": plan_generated_this_step,
                "llm_plan_actions_generated_this_call": llm_plan_actions_this_call,
                "lookahead_predictions_compact": branch_compact,
                "lookahead_predictions_full_meta": {
                    "snapshot_mode": snapshot_mode,
                    "branch_error": branch_err,
                    **(
                        {
                            "wm_lookahead_source": cfg.wm_lookahead_source,
                            "wm_path": wm_path_abs,
                            "wm_backend": cfg.wm_backend,
                            **(
                                {
                                    "poe_obs_dataset_key": cfg.poe_obs_dataset_key,
                                }
                                if cfg.wm_backend == "poe"
                                else {}
                            ),
                        }
                        if cfg.lookahead_mode == "wm"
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

        llm_steps.append(_llm_step_entry)

        if episode_metrics is not None:
            update_episode_metrics_from_env(
                episode_metrics, rpe._real_env_all_objects_snapshot(env)
            )
            win_reason = check_episode_win(episode_metrics)
            if win_reason:
                execution_success = True
                execution_exit_reason = win_reason
                prog.info(
                    "execution_success: %s committed_len=%s eggs=%s enemies=%s",
                    execution_exit_reason,
                    len(real_history),
                    (
                        f"{episode_metrics.eggs_destroyed}/{episode_metrics.initial_egg_count}"
                        if episode_metrics.game_key == "alien"
                        else "-"
                    ),
                    (
                        f"{episode_metrics.enemies_destroyed}/{episode_metrics.initial_enemy_count}"
                        if episode_metrics.game_key == "assault"
                        else "-"
                    ),
                )
                episode_progress_lines.append(
                    f"GAME_WIN success_exit={execution_exit_reason} committed={len(real_history)}"
                )
                llm_steps[-1]["execution_exit_reason"] = execution_exit_reason
                llm_steps[-1]["episode_metrics"] = episode_metrics.to_extra_dict()
                break

        if key_vanish_success_enabled and not is_death_event:
            objs_key = rpe._real_env_all_objects_snapshot(env)
            k_now = field_level_key_from_objects_snapshot(objs_key)  # type: ignore[misc]
            if k_now is not None:
                saw_field_key_on_objects = True
            elif saw_field_key_on_objects:
                execution_success = True
                execution_exit_reason = "field_key_vanished_from_objects_snapshot"
                prog.info(
                    "execution_success: %s committed_len=%s action=%s",
                    execution_exit_reason,
                    len(real_history),
                    next_action,
                )
                episode_progress_lines.append(
                    f"FIELD_KEY_VANISH success_exit={execution_exit_reason} committed={len(real_history)}"
                )
                llm_steps[-1]["execution_exit_reason"] = execution_exit_reason
                break

        if uses_object_win_metrics(_game_key_run) or _game_key_run == "skiing":
            if is_death_event:
                if execution_exit_reason is None:
                    execution_exit_reason = "death_or_life_loss"
                death_like = True
                llm_steps[-1]["execution_exit_reason"] = execution_exit_reason
                if episode_metrics is not None:
                    llm_steps[-1]["episode_metrics"] = episode_metrics.to_extra_dict()
                break
        else:
            if last_term_flag and float(last_reward) > 0:
                execution_success = True
                if execution_exit_reason is None:
                    execution_exit_reason = "ale_terminated_positive_reward"
                    llm_steps[-1]["execution_exit_reason"] = execution_exit_reason
                break
            if last_term_flag and float(last_reward) <= 0:
                death_like = True
                break
        if last_trunc_flag:
            append_subgoal_execution_failure(
                "env_truncated",
                focus=active_declared_subgoal_tracking or current_llm_subgoal,
                extra=f"planner_outer_i={t} committed={len(real_history)} reward={reward}",
            )
            break

        if len(real_history) >= cfg.max_real_steps:
            append_subgoal_execution_failure(
                "max_real_steps_reached",
                focus=active_declared_subgoal_tracking or current_llm_subgoal,
                extra=f"planner_outer_i={t} cap={cfg.max_real_steps} committed={len(real_history)}",
            )
            break

    if planning_final_error:
        step_error = step_error or planning_final_error

    if (
        cfg.real_success_mode == "episode_total_reward_positive"
        and not execution_success
        and total_reward > 0
        and not uses_object_win_metrics(_game_key_run)
    ):
        execution_success = True
        execution_exit_reason = execution_exit_reason or "episode_total_reward_positive_mode"

    wm_prec_summary: Optional[Dict[str, Any]] = None
    if bool(cfg.compared_to_real) and cfg.lookahead_mode == "wm":
        wm_prec_summary = _finalize_wm_next_state_precision_report(
            wm_next_state_precision_buckets,
            skips=dict(wm_next_state_precision_skips),
            fire_commit_chain_len=max(1, int(cfg.fire_commit_chain_len)),
        )

    wm_br_summary: Optional[Dict[str, Any]] = None
    if bool(cfg.wm_real_branch_compare) and cfg.lookahead_mode == "wm":
        wm_br_summary = _finalize_wm_real_branch_compare_report(
            wm_real_branch_buckets,
            skips=dict(wm_real_branch_skips),
            fire_commit_chain_len=max(1, int(cfg.fire_commit_chain_len)),
            rounds_all_eight_exact=wm_real_branch_rounds_all_eight_exact,
            rounds_full_eight_pairs=wm_real_branch_rounds_full_eight_pairs,
        )

    committed = len(real_history)
    summary: Dict[str, Any] = {
        "lookahead_mode": cfg.lookahead_mode,
        "plan_mode": (
            "llm_subgoal_wm_one_step_branch"
            if cfg.lookahead_mode == "wm"
            else "llm_subgoal_real_one_step_branch"
        ),
        "game": cfg.game,
        "level": cfg.level,
        "seed": cfg.seed,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "log_dir": log_dir,
        "progress_log": os.path.abspath(progress_log_path),
        "saved_frames_dir": os.path.abspath(frames_dir) if frames_dir else None,
        "saved_wm_preview_frames_dir": (
            os.path.abspath(wm_preview_dir)
            if wm_preview_dir and cfg.lookahead_mode == "wm" and cfg.wm_backend == "exec_py"
            else None
        ),
        "saved_real_lookahead_preview_frames_dir": (
            os.path.abspath(wm_preview_dir) if wm_preview_dir and cfg.lookahead_mode == "real" else None
        ),
        "saved_llm_prompts_dir": os.path.abspath(llm_prompt_dir) if llm_prompt_dir else None,
        "llm_user_prompt_template_path": template_resolved if llm_user_prompt_template else None,
        "prompt_language": str(cfg.language).lower(),
        "prompt_assets_directory": prompts_assets_directory(cfg.language),
        "llm_model": cfg.llm_model,
        "llm_plan_chunk_steps": cfg.llm_plan_chunk_steps,
        "fire_commit_chain_len": max(1, int(cfg.fire_commit_chain_len)),
        "compared_to_real_wm_precision": bool(cfg.compared_to_real)
        and (cfg.lookahead_mode == "wm"),
        "wm_next_state_prediction_precision_vs_real": wm_prec_summary,
        "wm_real_branch_compare_enabled": bool(cfg.wm_real_branch_compare)
        and (cfg.lookahead_mode == "wm"),
        "wm_vs_real_parallel_branch_prediction": wm_br_summary,
        "subgoal_completion_spec_phase0": subgoal_completion_rubric,
        "subgoal_completion_spec_phase0_meta": subgoal_spec_phase0_meta,
        "experience_mirror_md_path": os.path.abspath(experience_file_path) if experience_enabled else None,
        "experience_state_json_path": os.path.abspath(experience_json_path) if experience_enabled else None,
        "experience_mode": ("merged_single_entry_per_transition" if experience_enabled else "off"),
        "real_success_mode": cfg.real_success_mode,
        "max_real_steps": cfg.max_real_steps,
        "max_planning_outer_loop_cap": max_iterations,
        "lookahead_always": bool(cfg.lookahead_always),
        "total_committed_env_steps": committed,
        "total_speculative_env_steps": total_speculative,
        "speculative_rollout_wall_time_seconds": round(total_speculative_time_s, 6),
        "max_plan_attempts_per_subgoal": cfg.max_plan_attempts_per_subgoal,
        "max_subgoal_recovery_cycles": cfg.max_subgoal_recovery_cycles,
        "subgoal_recovery_events": subgoal_recovery_events,
        "comparison_note": (
            (
                "lookahead_mode=wm：每决策点的 speculative 为在 WM 上消耗的 step() 次数（含 FIRE 宏展开）；"
                "真机 ALE 不执行这些预览步；total_committed_env_steps 仅为真机提交步。"
                + (
                    " 若启用 --wm-real-branch-compare，另计入每拍「整表 ALE 快照 REAL」步数（约为 |A|×FIRE 宏长）。"
                    if bool(cfg.wm_real_branch_compare)
                    else ""
                )
            )
            if cfg.lookahead_mode == "wm"
            else (
                "WM 版 llm_one_step_wm 在同一决策点仅用 WM 走一步×|A| 次近似前向；"
                "本脚本 lookahead_mode=real 时每决策点 speculative≈|A|·(均含 FIRE 族多步宏分摊) 的 ALE 预览（不计入 committed）。"
                "比值 total_speculative / total_committed 可粗略衡量为多付的预览交互。"
            )
        ),
        "death_count": death_count,
        "geom_subgoal_checkpoint_enabled": geom_ckpt_enabled,
        "geom_subgoal_completed_max_verified_index": geom_completed_max,
        "geom_checkpoint_hist_len_after_subgoal_index": dict(checkpoint_hist_len_after_geom),
        "execution_success_count": 1 if execution_success else 0,
        "execution_exit_reason": execution_exit_reason,
        "success_on_field_key_vanish_enabled": key_vanish_success_enabled,
        "success_metrics": compute_success_metrics(
            game=cfg.game,
            geom_subgoal_completed_max=geom_completed_max,
            total_reward=total_reward,
            death_count=death_count,
            committed_steps=committed,
            episode=episode_metrics,
            execution_success=execution_success,
        ),
        "episode_metrics": episode_metrics.to_extra_dict() if episode_metrics else None,
        "results": [
            {
                "plan_id": 0,
                "planning_success": step_error is None,
                "plan_length": committed,
                "actions": list(real_history),
                "execution_success": execution_success,
                "execution_exit_reason": execution_exit_reason,
                "steps_taken": committed,
                "total_reward": total_reward,
                "terminated": last_term,
                "death_like_terminated": death_like,
                "llm_steps": llm_steps,
                "error": step_error,
            }
        ],
    }

    if cfg.lookahead_mode == "wm":
        summary["wm_path"] = wm_path_abs
        summary["wm_lookahead_source"] = cfg.wm_lookahead_source
        summary["wm_backend"] = cfg.wm_backend
        if cfg.wm_backend == "poe":
            summary["poe_obs_dataset_key"] = cfg.poe_obs_dataset_key
            summary["poe_det_world_model"] = not bool(cfg.no_poe_det_world_model)

    if step_error and summary["results"] and summary["results"][0].get("error") is None:
        summary["results"][0]["error"] = step_error

    try:
        env.close()
    except Exception:
        pass

    if wm_prec_summary is not None:
        prog.info("wm_vs_real_next_xy FINAL_SUMMARY=%s", json.dumps(wm_prec_summary, ensure_ascii=False))
        if not cfg.quiet:
            print(
                "\n[wm_vs_real_next_xy] WM 末端坐标完全命中率汇总（详见 JSON wm_next_state_prediction_precision_vs_real）",
                file=sys.stderr,
            )
            print(json.dumps(wm_prec_summary, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)

    if wm_br_summary is not None:
        prog.info(
            "wm_real_branch_compare FINAL_SUMMARY=%s", json.dumps(wm_br_summary, ensure_ascii=False)
        )
        if not cfg.quiet:
            print(
                "\n[wm_real_branch_compare] WM 全候选 vs ALE 快照 REAL 逐动作坐标命中率（详见 wm_vs_real_parallel_branch_prediction）",
                file=sys.stderr,
            )
            print(json.dumps(wm_br_summary, ensure_ascii=False, indent=2), file=sys.stderr, flush=True)

    out_path = cfg.out_json or os.path.join(log_dir, f"subgoal_exec_{ts}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    prog.info("done json=%s", os.path.abspath(out_path))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[ok] JSON: {out_path}", file=sys.stderr)
    print(f"[ok] log_dir: {log_dir}", file=sys.stderr)
