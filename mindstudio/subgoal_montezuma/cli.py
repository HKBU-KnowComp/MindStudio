"""CLI: argparse 与 RunConfig（subgoal planner 阶段 1 抽出）。"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, fields
from typing import List, Optional, Tuple


DEFAULT_LLM_CURRENT_PLAN_TEXT = (
    "大目标：拿钥匙等高阶任务。根据当前场面在 current_plan 链中自取当前 subgoal。"
)


@dataclass
class RunConfig:
    """Planner 运行配置（由 argparse Namespace 规范化而来）。"""

    lookahead_mode: str
    wm_path: str
    wm_backend: str
    llm_wm_model: str
    llm_wm_base_url: str
    llm_wm_api_key: str
    llm_wm_temperature: float
    llm_wm_max_tokens: int
    poe_root: str
    poe_checkpoint_dir: str
    poe_obs_dataset_key: str
    no_poe_det_world_model: bool
    poe_provider: str
    poe_obj_type: str
    wm_lookahead_source: str
    game: str
    level: str
    max_real_steps: int
    seed: int
    real_success_mode: str
    single_step_fallback: str
    quiet: bool
    language: str
    llm_model: str
    llm_temperature: float
    llm_max_tokens: int
    llm_plan_chunk_steps: int
    fire_commit_chain_len: int
    compared_to_real: bool
    lookahead_always: bool
    wm_real_branch_compare: bool
    llm_base_url: str
    llm_api_key_env: str
    llm_goal_text: str
    llm_current_plan_text: str
    llm_user_prompt_template_path: Optional[str]
    llm_include_current_frame_image: bool
    llm_context_max_chars: int
    llm_max_trajectory_steps: int
    save_frames: bool
    save_frames_dir: Optional[str]
    save_wm_preview_frames: bool
    wm_preview_frames_dir: Optional[str]
    no_prime_noop_before_save_frames: bool
    save_llm_prompts: bool
    save_llm_prompts_dir: Optional[str]
    progress_log: Optional[str]
    log_dir: str
    out_json: Optional[str]
    no_subgoal_completion_spec_llm: bool
    subgoal_completion_spec_json: str
    subgoal_spec_prompt_path: Optional[str]
    llm_subgoal_spec_max_tokens: int
    llm_subgoal_spec_temperature: float
    max_plan_attempts_per_subgoal: int
    max_subgoal_recovery_cycles: int
    max_deaths_per_subgoal: int
    max_planning_loop_iterations: int
    experience_file: str
    experience_inject_max_chars: int
    experience_llm_max_tokens: int
    experience_llm_temperature: float
    no_geom_subgoal_checkpoints: bool
    no_success_on_field_key_vanish: bool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM subgoal planner：REAL/Wm 候选一步预览（REAL 已实现）")
    parser.add_argument(
        "--lookahead-mode",
        choices=["real", "wm"],
        default="real",
        help="real：ALE 快照候选 rollout；wm：世界模型前瞻（--wm-backend exec_py 需 --wm-path；poe 需 --poe-checkpoint-dir）",
    )
    parser.add_argument(
        "--wm-path",
        type=str,
        default="",
        help="--lookahead-mode wm 且 --wm-backend exec_py：沙箱执行 WM 的 .py（需 init_state、step）",
    )
    parser.add_argument(
        "--wm-backend",
        type=str,
        choices=["exec_py", "poe", "llm"],
        default="exec_py",
        help="wm：exec_py=执行 --wm-path；poe=加载 PoEWorld saved_checkpoints_*；llm=用 LLM 预测下一帧",
    )
    parser.add_argument(
        "--llm-wm-model",
        type=str,
        default="",
        help="wm+llm：用于 world model 预测的 LLM 模型 id（默认与 --llm-model 相同）",
    )
    parser.add_argument(
        "--llm-wm-base-url",
        type=str,
        default="",
        help="wm+llm：LLM WM 的 API base_url（默认与 --llm-base-url 相同）",
    )
    parser.add_argument(
        "--llm-wm-api-key",
        type=str,
        default="",
        help="wm+llm：LLM WM 的 API key（默认与主 LLM 相同；也可用环境变量 DEEPINFRA_API_KEY）",
    )
    parser.add_argument(
        "--llm-wm-temperature",
        type=float,
        default=0.0,
        help="wm+llm：LLM WM 采样温度（默认 0.0 确定性预测）",
    )
    parser.add_argument(
        "--llm-wm-max-tokens",
        type=int,
        default=4096,
        help="wm+llm：LLM WM 单次预测最大 tokens（默认 4096）",
    )
    parser.add_argument(
        "--poe-root",
        type=str,
        default="",
        help="wm+poe：poe-world 仓库根目录；默认可用环境变量 POE_WORLD_ROOT",
    )
    parser.add_argument(
        "--poe-checkpoint-dir",
        type=str,
        default="",
        help="wm+poe：含 player/skull/.../final.pickle 的目录（通常即 saved_checkpoints_MontezumaRevenge_basic17）",
    )
    parser.add_argument(
        "--poe-obs-dataset-key",
        type=str,
        default="MontezumaRevenge_basic17",
        help="wm+poe：data/atari.py 的 obs 标识，用于 init ObjModelLearner（与 checkpoint 的 obs_suffix 一致）",
    )
    parser.add_argument(
        "--no-poe-det-world-model",
        action="store_true",
        help="wm+poe：PoE sample_next_scene 使用随机采样（默认 det=True）",
    )
    parser.add_argument(
        "--poe-provider",
        type=str,
        default="deepinfra",
        help="wm+poe：openai_hf_interface.choose_provider（仅初始化 LLM cache 时用）",
    )
    parser.add_argument(
        "--poe-obj-type",
        type=str,
        default="all",
        help="wm+poe：传给 PoEWorldLearner.world_model_learner.obj_type。"
             "'all'（默认）= 加载/合成 obs 中全部对象的 ObjTypeModel；"
             "'player' = 仅加载 player/final.pickle（其余类型在 step() 时从输入 ObjList 原样保留，"
             "省去其它对象的合成开销）。",
    )
    parser.add_argument(
        "--wm-lookahead-source",
        type=str,
        choices=["history_replay", "current_real_state"],
        default="current_real_state",
        help=(
            "wm：每轮分支起点。默认 current_real_state：用当前真机物体快照对齐 WM 后再试各候选（与真机坐标可比）。"
            "history_replay：init_state 后在 WM 内逐步重放 real_history（WM≠ALE 时易严重漂移，一般仅调试 WM 动力学）。"
        ),
    )
    parser.add_argument("--game", type=str, default="montezumarevenge")
    parser.add_argument("--level", type=str, default="default")
    parser.add_argument("--max-real-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--real-success-mode",
        type=str,
        choices=["reward_on_terminated_step", "episode_total_reward_positive"],
        default="reward_on_terminated_step",
    )
    parser.add_argument(
        "--single-step-fallback",
        type=str,
        choices=["noop", "random", "stop"],
        default="noop",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--language",
        choices=["zh", "en"],
        default="en",
        help=(
            "Prompt pack language: zh → mindstudio/prompts；en → mindstudio/prompts-en。"
            "--llm-user-prompt-template-path / --subgoal-spec-prompt-path 显式传入时仍可覆盖。"
        ),
    )
    
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen3-Next-80B-A3B-Instruct")
    parser.add_argument("--llm-temperature", type=float, default=0.2)
    parser.add_argument("--llm-max-tokens", type=int, default=4092)
    parser.add_argument(
        "--llm-plan-chunk-steps",
        type=int,
        default=1,
        help="每次 LLM 调用最多输出的连续动作数（v3 prompt 约定为 1）",
    )
    parser.add_argument(
        "--fire-commit-chain-len",
        type=int,
        default=8,
        help=(
            "K 步 hold horizon（默认 8=同一动作连续按住 8 帧）。"
            "（1）**WM / REAL §3 候选预览**：K>1 时每个候选均以同动作 roll K 帧。"
            "（2）**真机提交**：与预览一致，所选动作同样提交 K 帧 hold。"
            "设为 1 则预览与提交均为单步。"
        ),
    )
    parser.add_argument(
        "--compared-to-real",
        dest="compared_to_real",
        action="store_true",
        help=(
            "仅 --lookahead-mode wm：每决策点在真机按同一 FIRE 宏提交后，比较末尾 REAL player_xy 与该拍 WM 对"
            "所选主动作的预测；结束时输出 next state 坐标完全命中率（按动作分桶 + 合计）。默认开启（wm 模式）；"
            "real 模式无效；可用 --no-compared-to-real 关闭。"
        ),
    )
    parser.add_argument(
        "--no-compared-to-real",
        dest="compared_to_real",
        action="store_false",
        help="关闭 --compared-to-real（仅影响 wm 模式）。",
    )
    parser.add_argument(
        "--lookahead-always",
        action="store_true",
        help=(
            "默认可lookahead时若上一拍 LLM 队列仍有待执行动作则跳过前瞻；"
            "加此选项后只要不是死亡等待就每拍都跑前瞻（仍会多耗 WM/快照算力）。"
        ),
    )
    parser.add_argument(
        "--wm-real-branch-compare",
        dest="wm_real_branch_compare",
        action="store_true",
        help=(
            "仅 --lookahead-mode wm：WM 候选表成功后，再对当前真机状态跑一次 ALE 快照 REAL 分支表，"
            "逐候选比较 WM vs REAL 的 player_xy（与 FIRE 宏一致）；并入 total_speculative 与 JSON 汇总。"
            "默认开启（wm 模式）；real 模式无效；可用 --no-wm-real-branch-compare 关闭。"
        ),
    )
    parser.add_argument(
        "--no-wm-real-branch-compare",
        dest="wm_real_branch_compare",
        action="store_false",
        help="关闭 --wm-real-branch-compare（仅影响 wm 模式）。",
    )
    parser.add_argument("--llm-base-url", type=str, default="https://api.deepinfra.com/v1/openai")
    parser.add_argument("--llm-api-key-env", type=str, default="DEEPINFRA_API_KEY")
    parser.add_argument(
        "--llm-goal-text",
        type=str,
        default="",
    )
    parser.add_argument(
        "--llm-current-plan-text",
        type=str,
        default=DEFAULT_LLM_CURRENT_PLAN_TEXT,
        help=(
            "Operator-provided current plan / route. For non-Montezuma games this string is "
            "prepended as a HIGH-PRIORITY override section ABOVE the game's planner_guidance "
            "block (when different from the built-in default). Useful for hand-steered laps."
        ),
    )
    parser.add_argument(
        "--llm-user-prompt-template-path",
        type=str,
        default=None,
        help=(
            f"默认使用仓库内 v3 one-step prompt；传空字符串 '' 则改用内置英文 Task+Markdown 用户消息。"
            " 默认：<repo>/mindstudio/prompts/ 或 prompts-en/ 下 montezuma_llm_one_step_plan_v3.txt（随 --language）"
        ),
    )
    parser.add_argument("--llm-include-current-frame-image", action="store_true")
    parser.add_argument("--llm-context-max-chars", type=int, default=26000)
    parser.add_argument("--llm-max-trajectory-steps", type=int, default=0)
    
    parser.add_argument("--save-frames", dest="save_frames", action="store_true", help="保存每步真机帧 PNG（默认开启；--no-save-frames 关闭）。")
    parser.add_argument("--no-save-frames", dest="save_frames", action="store_false", help="不保存每步真机帧 PNG。")
    parser.add_argument("--save-frames-dir", type=str, default=None)
    parser.add_argument(
        "--save-wm-preview-frames",
        dest="save_wm_preview_frames",
        action="store_true",
        help=(
            "保存 §3 hypothetical 预览末帧 PNG：exec_py WM 时为 pygame WM 渲染；lookahead-mode=real 时为 ALE 快照分支每条候选的微序列最后一帧。"
            "（PoE WM 暂不导出 PNG。默认关闭）。"
        ),
    )
    parser.add_argument(
        "--no-save-wm-preview-frames",
        dest="save_wm_preview_frames",
        action="store_false",
        help="不写 §3 hypothetical 预览 PNG（REAL ALE / exec_py WM）。",
    )
    parser.add_argument(
        "--wm-preview-frames-dir",
        type=str,
        default=None,
        help="§3 hypothetical 预览 PNG 输出目录（WM exec_py / REAL lookahead 共用；默认分别在 log_dir 下 real_lookahead_preview_* / wm_preview_*）",
    )
    parser.add_argument(
        "--no-prime-noop-before-save-frames",
        action="store_true",
        help=(
            "使用 --save-frames 写入 step_0000_INITIAL.png 前默认先执行一步 NOOP 刷新 ALE 像素缓冲 "
            "(否则首张图常为全黑/「无画面」)；本开关禁用该预处理。"
        ),
    )
    parser.add_argument(
        "--save-llm-prompts",
        dest="save_llm_prompts",
        action="store_true",
        help="落盘规划与 spec 等 LLM 请求（默认开启；--no-save-llm-prompts 关闭）。",
    )
    parser.add_argument("--no-save-llm-prompts", dest="save_llm_prompts", action="store_false", help="不落盘 LLM 请求。")
    parser.add_argument("--save-llm-prompts-dir", type=str, default=None)
    parser.add_argument("--progress-log", type=str, default=None)
    parser.add_argument(
        "--log-dir",
        type=str,
        default="",
        help="默认：<repo>/planning_exec_logs/subgoal_montezuma_<时间戳>/",
    )
    parser.add_argument("--out-json", type=str, default=None)
    
    parser.add_argument(
        "--no-subgoal-completion-spec-llm",
        action="store_true",
        help="跳过开局生成 subgoal 完成条件的 LLM；不在 prompt 注入 spec（或使用 --subgoal-completion-spec-json）",
    )
    parser.add_argument(
        "--subgoal-completion-spec-json",
        type=str,
        default="",
        help="直接从 JSON 文件加载开局 subgoal_completion_spec，跳过该局 spec LLM",
    )
    parser.add_argument(
        "--subgoal-spec-prompt-path",
        type=str,
        default=None,
        help=(
            "开局 spec LLM 的 USER 模板（占位符 goal_text/subgoal_chain_text/initial_snapshot_json）；"
            "默认 <repo>/mindstudio/prompts/ 或 prompts-en/montezuma_subgoal_completion_spec_init_v1.txt（随 --language）；传 '' 使用内置兜底模板"
        ),
    )
    parser.add_argument(
        "--llm-subgoal-spec-max-tokens",
        type=int,
        default=6144,
        help="开局 subgoal-completion-spec LLM 的 max_tokens",
    )
    parser.add_argument(
        "--llm-subgoal-spec-temperature",
        type=float,
        default=0.1,
        help="开局 spec LLM temperature",
    )
    parser.add_argument(
        "--max-plan-attempts-per-subgoal",
        type=int,
        default=30,
        help="对同一 normalized subgoal_* 的规划 LLM 最大调用次数，超过则记规划失败并重放检查点恢复",
    )
    parser.add_argument(
        "--max-subgoal-recovery-cycles",
        type=int,
        default=3,
        help="单局内允许对上述失败执行「回放 + 再规划」的次数，超过则结束并报错",
    )
    parser.add_argument(
        "--max-deaths-per-subgoal",
        type=int,
        default=3,
        help=(
            "Montezuma 等：同一 subgoal 上累计死亡（含 GEOM_DEATH_REPLAY 前的掉命）达到此次数后"
            "直接结束本局，不再 replay 重试"
        ),
    )
    parser.add_argument(
        "--max-planning-loop-iterations",
        type=int,
        default=300,
        help=(
            "主规划循环外层迭代上限（日志里 planner_i / parallel_branch_end_xy 与此对齐；"
            "默认 300。0=与 --max-real-steps 相同。需要更大兜底请显式传正整数（旧版曾为 max(5000,25×max-real-steps)）。"
        ),
    )
    
    parser.add_argument(
        "--experience-file",
        type=str,
        default="",
        help=(
            "若非空（建议 xxx.md）：在旁生成 **xxx.experience_state.json**。"
            "每次宣称 subgoal 切换 / 死亡掉命 / recovery 触发一次合并式 LLM：**每个转移键、死亡、recovery 各自只保留一段**"
            "（新观测会纠错旧文）；镜像 md 自动生成。跨局可共用同一路径。"
        ),
    )
    parser.add_argument(
        "--experience-inject-max-chars",
        type=int,
        default=14000,
        help="将状态渲染为注入 Planner 的正文上限（非原始 JSON）。",
    )
    parser.add_argument(
        "--experience-llm-max-tokens",
        type=int,
        default=704,
        help="经验合并 LLM 的 max_tokens（输出仅限 {\"merged_text_zh\":...}）。",
    )
    parser.add_argument(
        "--experience-llm-temperature",
        type=float,
        default=0.15,
        help="经验总结 LLM temperature。",
    )
    
    parser.add_argument(
        "--no-geom-subgoal-checkpoints",
        action="store_true",
        help="禁用 v5 prompt 同源的几何 subgoal is_done 检查点（掉命时不按已通过子目标前缀重放到 env）",
    )
    parser.add_argument(
        "--no-success-on-field-key-vanish",
        action="store_true",
        help="关闭启发式：场上 Key（非 HUD）曾出现在物体列表后又消失时，仍将本 execution_success 视作通关并退出",
    )
    
    parser.set_defaults(
        compared_to_real=True,
        wm_real_branch_compare=True,
        save_frames=True,
        save_llm_prompts=True,
        save_wm_preview_frames=False,
    )
    return parser

def config_from_namespace(ns: argparse.Namespace) -> RunConfig:
    data = {f.name: getattr(ns, f.name) for f in fields(RunConfig)}
    return RunConfig(**data)


def finalize_config(cfg: RunConfig) -> RunConfig:
    if cfg.lookahead_mode != "wm":
        cfg.compared_to_real = False
        cfg.wm_real_branch_compare = False
    return cfg


def validate_config(cfg: RunConfig) -> Optional[int]:
    """返回非 None 时表示应以此码退出 main。"""
    if cfg.lookahead_mode != "wm":
        return None
    if cfg.wm_backend == "exec_py" and not str(cfg.wm_path).strip():
        from mindstudio.subgoal_montezuma.wm_run_resolver import resolve_latest_selected_wm_path

        run_dir = str(os.environ.get("WM_RUN_DIR", "") or "").strip() or None
        exp_ver = str(os.environ.get("WM_EXPERIMENT_VERSION", "") or "").strip() or None
        resolved, meta = resolve_latest_selected_wm_path(
            cfg.game, run_dir=run_dir, experiment_version=exp_ver
        )
        if resolved:
            cfg.wm_path = resolved
            print(
                f"[info] exec_py WM 自动选用最新 selected: {resolved} "
                f"(run={meta.get('resolved_run_id', meta.get('run_dir', '?'))})",
                file=sys.stderr,
            )
        else:
            print(
                "[error] --wm-backend exec_py 需要 --wm-path，或存在 "
                f"experiments/mindstudio/<game>_v*_predefined/runs/*/artifacts/wm/selected.py；"
                f"{meta.get('error', '')}",
                file=sys.stderr,
            )
            return 2
    if cfg.wm_backend == "llm":
        _llm_wm_model = str(cfg.llm_wm_model or cfg.llm_model or "").strip()
        if not _llm_wm_model:
            print("[error] --wm-backend llm 需要 --llm-wm-model 或 --llm-model", file=sys.stderr)
            return 2
    if cfg.wm_backend == "poe":
        _proot = str(cfg.poe_root or os.environ.get("POE_WORLD_ROOT", "")).strip()
        default_poe = "/data/ydongbl/poe-world"
        if not _proot:
            _proot = default_poe if os.path.isdir(default_poe) else ""
        if not _proot or not os.path.isdir(_proot):
            print(
                "[error] --wm-backend poe 需要 --poe-root 或环境变量 POE_WORLD_ROOT 指向 poe-world 目录",
                file=sys.stderr,
            )
            return 2
        _pck = str(cfg.poe_checkpoint_dir).strip()
        if not _pck:
            _pck = os.path.join(_proot, "saved_checkpoints_MontezumaRevenge_basic17")
        if not os.path.isdir(_pck):
            print(
                f"[error] PoE checkpoint 目录不存在: {_pck}（请传 --poe-checkpoint-dir）",
                file=sys.stderr,
            )
            return 2
    return None


def load_run_config(argv: Optional[List[str]] = None) -> Tuple[RunConfig, Optional[int]]:
    ns = build_parser().parse_args(argv)
    cfg = finalize_config(config_from_namespace(ns))
    return cfg, validate_config(cfg)
