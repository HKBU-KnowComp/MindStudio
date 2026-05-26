#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
用 mindstudio baseline 跑 MontezumaRevenge（OCAtari object state）。

示例：
1) dry-run（不调 LLM）：
python "scripts/run_mindstudio_montezumarevenge.py" --agent --dry-run --data-source predefined --level default --version v1

2) 真实 LLM：
set DEEPINFRA_API_KEY=... （for windows）

python "scripts/run_mindstudio_montezumarevenge.py" --agent --data-source predefined --level default --version v1

3) 多模型顺序各跑一遍（逗号分隔或 --models-file 每行一个）；单个模型全流程报错会打印堆栈并**自动跳过，继续下一个**：
python "scripts/run_mindstudio_montezumarevenge.py" --agent --data-source predefined --level default --version v1 \\
  --llm-models "deepseek-ai/DeepSeek-R1-0528-Turbo,Qwen/Qwen3-14B"

3b) **默认英文 prompt pack**（`mindstudio/prompts-en`）。若要中文：追加 `--prompt-language zh`

4) 默认已简化：只生成 exp + all，不 patch、不 refine。恢复旧版三分支+patch+refine 时追加：
   --wm-static-rules-branch --wm-patch --wm-refine
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def game_dir(game_name: str) -> str:
    return os.path.join(repo_root(), "games", game_name)


def exp_dir(baseline: str, game: str, version: str) -> str:
    return os.path.join(repo_root(), "experiments", baseline, f"{game}_{version}")


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def normalize_run_id(run_ref: str) -> str:
    return os.path.basename(os.path.normpath(run_ref))


def main() -> int:
    game_id = "montezumarevenge"
    root = repo_root()
    sys.path.insert(0, root)
    from mindstudio.agent.game_specs import get_game_spec

    game_spec = get_game_spec(game_id)

    parser = argparse.ArgumentParser(description="Run mindstudio baseline on MontezumaRevenge")
    parser.add_argument("--level", type=str, default="default", help="level id (Atari uses default)")
    parser.add_argument("--version", type=str, default="v1", help="experiment version suffix, e.g. v1/v2")
    parser.add_argument(
        "--data-source",
        type=str,
        choices=list(game_spec.data_source_choices),
        default=None,
        help="数据产生方式：从 games/montezumarevenge/datasets/<source>_sessions/ 取最新 session 子文件夹下 json",
    )
    parser.add_argument(
        "--use-frames",
        action="store_true",
        help="仅当使用 --data-source 时有效：使用该 session 文件夹下 frames/ 图像（取编号最大的一帧）",
    )
    parser.add_argument(
        "--sessions-dir",
        type=str,
        default=os.path.join("datasets", "wm_session_v1"),
        help="session directory under games/montezumarevenge（当未指定 --data-source 时使用）",
    ) ##这里写错了 这里应该是只当了收集方式之后指定的session文件夹
    parser.add_argument("--session-file", type=str, default="last_session.json", help="session json filename（当未指定 --data-source 时使用）")
    parser.add_argument("--agent", action="store_true", help="run MindStudioAgent pipeline")
    parser.add_argument("--dry-run", action="store_true", help="run agent without calling external LLM")
    parser.add_argument(
        "--resume-run",
        type=str,
        default=None,
        help="从已有 runs/<run_id> 目录断点续跑；可传 run_id 或该目录路径",
    )
    parser.add_argument(
        "--wm-static-rules-branch",
        action="store_true",
        help="额外生成 generate_wm_static_rules 世界模型分支（默认只生成 exp + all）",
    )
    parser.add_argument(
        "--wm-patch",
        action="store_true",
        help="对生成的 WM 执行 patch（补标准接口）；默认关闭",
    )
    parser.add_argument(
        "--wm-refine",
        action="store_true",
        help="在 patch 之后执行 refinement（需同时 patch 或代码已含接口）；默认关闭",
    )
    parser.add_argument(
        "--wm-exp-only",
        action="store_true",
        help="只生成 exp 分支（不跑 all/static+rules 分支）",
    )
    parser.add_argument(
        "--refinement-target-hit-rate",
        type=float,
        default=0.95,
        help="refine 早停阈值：diagnose 命中率 >= 此值则跳过 LLM 修复（默认 0.95）",
    )
    parser.add_argument(
        "--skip-wm-singlestep-eval",
        action="store_true",
        help="跳过对 artifacts/wm 下每个 .py 的单步闭环评估（默认会跑并写入 evaluation_singlestep.json）",
    )
    parser.add_argument(
        "--physics-spec",
        "--physicspec",
        action="store_true",
        dest="use_physics_spec",
        help="在世界模型生成 prompt 中注入 transition 统计的物理参数块（默认关闭）",
    )
    parser.add_argument(
        "--prompt-language",
        type=str,
        choices=["zh", "en"],
        default=game_spec.prompt_language_default,
        help="Prompt 目录：en → mindstudio/prompts-en（默认）；zh → mindstudio/prompts；并影响 --physics-spec 注入块语言",
    )
    llm_g = parser.add_mutually_exclusive_group()
    llm_g.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="单个 DeepInfra 模型 id（与 --llm-models / --models-file 互斥）",
    )
    llm_g.add_argument(
        "--llm-models",
        type=str,
        default=None,
        help="逗号分隔的多个模型 id，将按顺序各跑一遍完整 pipeline",
    )
    llm_g.add_argument(
        "--models-file",
        type=str,
        default=None,
        help="每行一个模型 id（# 开头行为注释）；将按顺序各跑一遍",
    )
    parser.add_argument(
        "--llm-timeout",
        type=int,
        default=300,
        help="每个 DeepInfra 请求的超时秒数（默认 300）",
    )
    parser.add_argument(
        "--eval-prefix-steps",
        type=int,
        default=924,
        help="单步评估 JSON 中增加 hit_rate_all_first_N（前 N 条 transition 逐条全评）；0 关闭",
    )
    parser.add_argument(
        "--llm-context-tokens",
        type=int,
        default=None,
        help="模型上下文窗口 token 数（AgentRunConfig.llm_context_window_tokens）；不设则按模型自动推导",
    )
    parser.add_argument(
        "--llm-reserved-output-tokens",
        type=int,
        default=32_768,
        help="为模型生成长输出预留的 token（从上下文中扣除后再算经验 JSON 预算）",
    )
    parser.add_argument(
        "--wm-experience-max-chars",
        type=int,
        default=None,
        help="强制经验 JSON（dynamic_records）字符上限；不设则按上下文自动推导",
    )
    parser.add_argument(
        "--entropy-row-budget",
        type=int,
        default=None,
        help="refinement 熵选池与结尾 eval 熵选子集步数上限；不设则按上下文自动推导",
    )
    parser.add_argument(
        "--holdout-source",
        type=str,
        default=None,
        help="holdout 测试集：datasets 映射名（如 random1000 → random1000_sessions），与 collect_sessions --dataset 一致",
    )
    parser.add_argument(
        "--holdout-session-path",
        type=str,
        default=None,
        help="直接指定 holdout 的 session json（优先于 --holdout-source）",
    )
    parser.add_argument(
        "--holdout-level",
        type=str,
        default=None,
        help="解析 --holdout-source 时用的 level，默认与 --level 相同",
    )
    parser.add_argument(
        "--wm-experience-format",
        type=str,
        choices=["compact", "full"],
        default="compact",
        help="WM 经验编码：compact=changed_objects+熵选（默认）；full=完整 state/action/next_state 连续前缀",
    )
    parser.add_argument(
        "--no-game-setting",
        action="store_true",
        help="ablation：不注入 games/<game>/prompt_settings_en.txt 的 game_setting / wm guidance / maze walls",
    )
    args = parser.parse_args()

    if not args.agent:
        print("当前脚本仅支持 --agent。请添加 --agent 运行。")
        return 2

    from scripts.dataset_resolve import resolve_dataset_paths
    from scripts.wm_exp_version_suffix import wm_exp_version_suffix
    from mindstudio.agent.cli_models import EXAMPLE_MODEL_IDS, resolve_llm_model_list, infer_context_window
    from mindstudio.agent.mindstudio_agent import MindStudioAgent, build_default_config
    from mindstudio.agent.prompt_registry import PromptRegistry

    try:
        models = resolve_llm_model_list(
            llm_model=args.llm_model,
            llm_models_csv=args.llm_models,
            models_file=args.models_file,
        )
    except ValueError as e:
        print(f"[run_mindstudio_montezumarevenge] 模型参数错误: {e}")
        print("常用模型 id 示例（DeepInfra）：")
        for mid in EXAMPLE_MODEL_IDS:
            print(f"  - {mid}")
        return 2

    if args.resume_run and len(models) > 1:
        print("[run_mindstudio_montezumarevenge] 断点续跑 (--resume-run) 不能与多模型列表同时使用。")
        return 2

    gdir = game_dir(game_id)
    version_suffix = wm_exp_version_suffix(
        args.version,
        args.data_source,
        experience_format=args.wm_experience_format,
        no_game_setting=bool(args.no_game_setting),
    )
    edir = exp_dir("mindstudio", game_id, version_suffix)
    ensure_dirs(edir)

    if args.data_source is not None:
        session_path, frame_path = resolve_dataset_paths(
            gdir, args.data_source, args.level, use_frames=args.use_frames
        )
        print(
            "[run_mindstudio_montezumarevenge] 使用数据集: "
            f"data_source={args.data_source}, session={session_path}, "
            f"use_frames={args.use_frames}, frame={frame_path}, "
            f"wm_experience_format={args.wm_experience_format}, exp_dir={edir}"
        )
    else:
        session_path = os.path.join(gdir, args.sessions_dir, args.level, args.session_file)
        frame_path = None

    holdout_session_path = args.holdout_session_path
    if not holdout_session_path and args.holdout_source:
        hl = args.holdout_level or args.level
        holdout_session_path, _ = resolve_dataset_paths(gdir, args.holdout_source, hl, use_frames=False)
        print(
            "[run_mindstudio_montezumarevenge] holdout 数据集: "
            f"source={args.holdout_source}, session={holdout_session_path}"
        )

    prompt_reg = PromptRegistry.default(root, language=args.prompt_language)
    print(
        f"[run_mindstudio_montezumarevenge] prompt pack: {args.prompt_language} → {prompt_reg.root_dir}"
    )
    agent = MindStudioAgent(repo_root=root, prompt_registry=prompt_reg)
    all_results: list = []
    for i, model_id in enumerate(models):
        if len(models) > 1:
            print(f"\n[mindstudio-agent] === 模型 {i + 1}/{len(models)}: {model_id} ===\n")

        cfg = build_default_config(
            root,
            game=game_id,
            level=args.level,
            version=version_suffix,
            dry_run=args.dry_run,
        )
        cfg.deepinfra_model = model_id
        cfg.deepinfra_timeout = args.llm_timeout
        ctx_tokens = args.llm_context_tokens if args.llm_context_tokens is not None else infer_context_window(model_id)
        print(f"[run_mindstudio_montezumarevenge] context_window={ctx_tokens} (model={model_id})")
        cfg.llm_context_window_tokens = ctx_tokens
        cfg.llm_reserved_output_tokens = int(args.llm_reserved_output_tokens)

        if args.resume_run:
            cfg.run_id = normalize_run_id(args.resume_run)
            cfg.resume = True
            resume_dir = os.path.join(edir, "runs", cfg.run_id)
            if not os.path.isdir(resume_dir):
                print(f"未找到可续跑目录: {resume_dir}")
                return 2
            print(f"[run_mindstudio_montezumarevenge] 断点续跑: run_id={cfg.run_id}")

        cfg.session_path = session_path
        cfg.frame_path = frame_path
        cfg.prompt_language = args.prompt_language
        cfg.generate_wm_static_rules_branch = bool(args.wm_static_rules_branch)
        cfg.generate_wm_all_branch = not bool(args.wm_exp_only)
        cfg.run_wm_patch = bool(args.wm_patch)
        cfg.run_wm_refinement = bool(args.wm_refine)
        cfg.refinement_target_hit_rate = float(args.refinement_target_hit_rate)
        cfg.run_wm_directory_singlestep_eval = not bool(args.skip_wm_singlestep_eval)
        cfg.use_physics_spec = bool(getattr(args, "use_physics_spec", False))
        cfg.disable_game_setting = bool(args.no_game_setting)
        cfg.eval_prefix_steps = int(args.eval_prefix_steps)
        cfg.holdout_session_path = holdout_session_path
        cfg.tracked_types = list(game_spec.tracked_types)
        cfg.wm_experience_format = str(args.wm_experience_format)

        if args.wm_experience_format == "full":
            cfg.entropy_row_budget_chars_per_row_estimate = 8000.0

        if args.wm_experience_max_chars is not None:
            cfg.wm_experience_json_max_chars = int(args.wm_experience_max_chars)
        if args.entropy_row_budget is not None:
            cfg.refinement_entropy_budget = int(args.entropy_row_budget)

        try:
            result = agent.run(cfg)
        except Exception as e:
            print(
                f"\n[run_mindstudio_montezumarevenge] 模型失败，已跳过，继续下一个: {model_id}\n{e}",
                file=sys.stderr,
            )
            traceback.print_exc()
            all_results.append(
                {
                    "deepinfra_model": model_id,
                    "run_id": getattr(cfg, "run_id", None),
                    "ok": False,
                    "error": str(e),
                    "result": None,
                }
            )
            continue

        all_results.append(
            {
                "deepinfra_model": model_id,
                "run_id": cfg.run_id,
                "ok": True,
                "result": result,
            }
        )

    n_ok = sum(1 for r in all_results if r.get("ok", True))
    n_fail = len(all_results) - n_ok
    if len(models) > 1:
        print(f"\n[run_mindstudio_montezumarevenge] 多模型结束: 成功 {n_ok}/{len(models)}，失败 {n_fail}", file=sys.stderr)

    print("\n[mindstudio-agent] result:")
    if len(all_results) == 1:
        only = all_results[0]
        if only.get("ok", True):
            print(json.dumps(only["result"], ensure_ascii=False, indent=2))
        else:
            print(json.dumps(only, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"models_runs": all_results}, ensure_ascii=False, indent=2))

    if n_fail == len(all_results):
        return 2
    if n_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

