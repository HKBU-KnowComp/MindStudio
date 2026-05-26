#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
用 mindstudio baseline 跑 Assault（OCAtari object state）。

示例：
1) dry-run（不调 LLM）：
python "scripts/run_mindstudio_assault.py" --agent --dry-run --data-source predefined --level default --version v1

2) 真实 LLM：
python "scripts/run_mindstudio_assault.py" --agent --data-source predefined --level default --version v1

3) 多模型：
python "scripts/run_mindstudio_assault.py" --agent --data-source predefined --level default --version v1 \
  --llm-models "deepseek-ai/DeepSeek-R1-0528-Turbo,Qwen/Qwen3-14B"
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
    game_id = "assault"
    root = repo_root()
    sys.path.insert(0, root)
    from mindstudio.agent.game_specs import get_game_spec

    game_spec = get_game_spec(game_id)

    parser = argparse.ArgumentParser(description="Run mindstudio baseline on Assault")
    parser.add_argument("--level", type=str, default="default", help="level id (Atari uses default)")
    parser.add_argument("--version", type=str, default="v1", help="experiment version suffix, e.g. v1/v2")
    parser.add_argument(
        "--data-source",
        type=str,
        choices=list(game_spec.data_source_choices),
        default=None,
        help="数据产生方式：从 games/assault/datasets/<source>_sessions/ 取 session json",
    )
    parser.add_argument(
        "--use-frames",
        action="store_true",
        help="仅当使用 --data-source 时有效：使用该 session 文件夹下 frames/ 图像",
    )
    parser.add_argument(
        "--sessions-dir",
        type=str,
        default=os.path.join("datasets", "wm_session_v1"),
        help="session directory under games/assault（当未指定 --data-source 时使用）",
    )
    parser.add_argument("--session-file", type=str, default="last_session.json", help="session json filename")
    parser.add_argument("--agent", action="store_true", help="run MindStudioAgent pipeline")
    parser.add_argument("--dry-run", action="store_true", help="run agent without calling external LLM")
    parser.add_argument("--resume-run", type=str, default=None, help="断点续跑：传 run_id 或目录路径")
    parser.add_argument("--wm-static-rules-branch", action="store_true", help="额外生成 static_rules WM 分支")
    parser.add_argument("--wm-patch", action="store_true", help="对生成的 WM 执行 patch")
    parser.add_argument("--wm-refine", action="store_true", help="在 patch 之后执行 refinement")
    parser.add_argument("--skip-wm-singlestep-eval", action="store_true", help="跳过单步闭环评估")
    parser.add_argument("--physics-spec", "--physicspec", action="store_true", dest="use_physics_spec",
                        help="在 WM 生成 prompt 中注入物理参数块")
    parser.add_argument("--prompt-language", type=str, choices=["zh", "en"],
                        default=game_spec.prompt_language_default,
                        help="Prompt 目录语言：en（默认）或 zh")
    llm_g = parser.add_mutually_exclusive_group()
    llm_g.add_argument("--llm-model", type=str, default=None, help="单个 DeepInfra 模型 id")
    llm_g.add_argument("--llm-models", type=str, default=None, help="逗号分隔的多个模型 id")
    llm_g.add_argument("--models-file", type=str, default=None, help="每行一个模型 id 的文件")
    parser.add_argument("--llm-timeout", type=int, default=300, help="每个请求超时秒数（默认 300）")
    parser.add_argument("--eval-prefix-steps", type=int, default=924, help="单步评估前 N 条 transition")
    parser.add_argument("--llm-context-tokens", type=int, default=None, help="模型上下文窗口 token 数")
    parser.add_argument("--llm-reserved-output-tokens", type=int, default=32_768, help="预留输出 token")
    parser.add_argument("--wm-experience-max-chars", type=int, default=None, help="经验 JSON 字符上限")
    parser.add_argument("--entropy-row-budget", type=int, default=None, help="refinement 熵选步数上限")
    parser.add_argument("--holdout-source", type=str, default=None, help="holdout 测试集数据集名")
    parser.add_argument("--holdout-session-path", type=str, default=None, help="直接指定 holdout session json")
    parser.add_argument("--holdout-level", type=str, default=None, help="holdout level")
    parser.add_argument(
        "--wm-experience-format",
        type=str,
        choices=["compact", "full"],
        default="compact",
        help="WM 经验编码：compact=changed_objects+熵选；full=完整 state/action/next_state 连续前缀",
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
        print(f"[run_mindstudio_assault] 模型参数错误: {e}")
        for mid in EXAMPLE_MODEL_IDS:
            print(f"  - {mid}")
        return 2

    if args.resume_run and len(models) > 1:
        print("[run_mindstudio_assault] 断点续跑不能与多模型列表同时使用。")
        return 2

    gdir = game_dir(game_id)
    version_suffix = wm_exp_version_suffix(
        args.version, args.data_source, experience_format=args.wm_experience_format
    )
    edir = exp_dir("mindstudio", game_id, version_suffix)
    ensure_dirs(edir)

    if args.data_source is not None:
        session_path, frame_path = resolve_dataset_paths(
            gdir, args.data_source, args.level, use_frames=args.use_frames
        )
        print(f"[run_mindstudio_assault] 数据集: data_source={args.data_source}, session={session_path}")
    else:
        session_path = os.path.join(gdir, args.sessions_dir, args.level, args.session_file)
        frame_path = None

    holdout_session_path = args.holdout_session_path
    if not holdout_session_path and args.holdout_source:
        hl = args.holdout_level or args.level
        holdout_session_path, _ = resolve_dataset_paths(gdir, args.holdout_source, hl, use_frames=False)

    prompt_reg = PromptRegistry.default(root, language=args.prompt_language)
    print(f"[run_mindstudio_assault] prompt pack: {args.prompt_language} → {prompt_reg.root_dir}")
    agent = MindStudioAgent(repo_root=root, prompt_registry=prompt_reg)
    all_results: list = []

    for i, model_id in enumerate(models):
        if len(models) > 1:
            print(f"\n[mindstudio-agent] === 模型 {i + 1}/{len(models)}: {model_id} ===\n")

        cfg = build_default_config(root, game=game_id, level=args.level,
                                   version=version_suffix, dry_run=args.dry_run)
        cfg.deepinfra_model = model_id
        cfg.deepinfra_timeout = args.llm_timeout
        ctx_tokens = args.llm_context_tokens if args.llm_context_tokens is not None else infer_context_window(model_id)
        print(f"[run_mindstudio_assault] context_window={ctx_tokens} (model={model_id})")
        cfg.llm_context_window_tokens = ctx_tokens
        cfg.llm_reserved_output_tokens = int(args.llm_reserved_output_tokens)

        if args.resume_run:
            cfg.run_id = normalize_run_id(args.resume_run)
            cfg.resume = True
            resume_dir = os.path.join(edir, "runs", cfg.run_id)
            if not os.path.isdir(resume_dir):
                print(f"未找到可续跑目录: {resume_dir}")
                return 2

        cfg.session_path = session_path
        cfg.frame_path = frame_path
        cfg.prompt_language = args.prompt_language
        cfg.generate_wm_static_rules_branch = bool(args.wm_static_rules_branch)
        cfg.run_wm_patch = bool(args.wm_patch)
        cfg.run_wm_refinement = bool(args.wm_refine)
        cfg.run_wm_directory_singlestep_eval = not bool(args.skip_wm_singlestep_eval)
        cfg.use_physics_spec = bool(getattr(args, "use_physics_spec", False))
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
            print(f"\n[run_mindstudio_assault] 模型失败，已跳过: {model_id}\n{e}", file=sys.stderr)
            traceback.print_exc()
            all_results.append({"deepinfra_model": model_id, "run_id": getattr(cfg, "run_id", None),
                                 "ok": False, "error": str(e), "result": None})
            continue

        all_results.append({"deepinfra_model": model_id, "run_id": cfg.run_id, "ok": True, "result": result})

    n_ok = sum(1 for r in all_results if r.get("ok", True))
    n_fail = len(all_results) - n_ok
    if len(models) > 1:
        print(f"\n[run_mindstudio_assault] 多模型结束: 成功 {n_ok}/{len(models)}，失败 {n_fail}", file=sys.stderr)

    print("\n[mindstudio-agent] result:")
    if len(all_results) == 1:
        only = all_results[0]
        print(json.dumps(only["result"] if only.get("ok", True) else only, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"models_runs": all_results}, ensure_ascii=False, indent=2))

    if n_fail == len(all_results):
        return 2
    if n_fail:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
