#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
用 mindstudio baseline 跑 Sokoban（符合存档点9新结构）：
- baselines: 放 baseline 可执行代码（mindstudio 代码在 /mindstudio，脚本负责调度）
- games: 放游戏源程序与采集数据（levels/sessions）
- experiments: 放 baseline+game 的产物（最后 _vN 作为版本号）

要运行该文件
1）无LLM：
python "scripts\run_mindstudio_sokoban.py" --agent --dry-run --level level2 --version v1
2）有LLM：
set DEEPINFRA_API_KEY=...
python "scripts\run_mindstudio_sokoban.py" --agent --level level2 --version v1
3）使用 datasets 下按产生方式选取的最新 session（可选是否用 frames 图像）：
python "scripts\run_mindstudio_sokoban.py" --agent --data-source llm --level level2 --use-frames
python "scripts\run_mindstudio_sokoban.py" --generate-sim --data-source random --level level2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def game_dir(game_name: str) -> str:
    return os.path.join(repo_root(), "games", game_name)


def exp_dir(baseline: str, game: str, version: str) -> str:
    # 约定：experiments/<baseline>/<game>_<version>/
    return os.path.join(repo_root(), "experiments", baseline, f"{game}_{version}")


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mindstudio baseline on Sokoban")
    parser.add_argument("--level", type=str, default="level2", help="level file name without .txt")
    parser.add_argument("--version", type=str, default="v1", help="experiment version suffix, e.g. v1/v2")
    parser.add_argument(
        "--data-source",
        type=str,
        choices=["llm", "random", "predefined"],
        default=None,
        help="数据产生方式：从 games/sokoban/datasets/<source>_sessions/ 取最新 session 子文件夹下的 json（排除 lastsession）",
    )
    parser.add_argument(
        "--use-frames",
        action="store_true",
        help="仅当使用 --data-source 时有效：使用该 session 文件夹下 frames/ 中的图像（取编号最大的一帧）",
    )
    parser.add_argument(
        "--sessions-dir",
        type=str,
        default="sessions",
        help="session directory under games/sokoban（当未指定 --data-source 时使用）",
    )
    parser.add_argument("--session-file", type=str, default="last_session.json", help="session json filename（当未指定 --data-source 时使用）")
    parser.add_argument("--frame-file", type=str, default="last_frame.png", help="frame image filename（当未指定 --data-source 时使用）")
    parser.add_argument("--generate-sim", action="store_true", help="generate simulator_env.py into experiment dir")
    parser.add_argument("--evaluate", action="store_true", help="run evaluator on existing session")
    parser.add_argument("--agent", action="store_true", help="run new MindStudioAgent pipeline (collect→induce→generate→select)")
    parser.add_argument("--dry-run", action="store_true", help="run agent without calling external LLM (skeleton only)")
    parser.add_argument(
        "--physics-spec",
        "--physicspec",
        action="store_true",
        dest="use_physics_spec",
        help="在世界模型生成 prompt 中注入 transition 统计的物理参数块（默认关闭）",
    )
    args = parser.parse_args()

    root = repo_root()
    sys.path.insert(0, root)
    from scripts.dataset_resolve import resolve_dataset_paths

    gdir = game_dir("sokoban")
    version_suffix = f"{args.version}_{args.data_source}" if args.data_source else args.version
    edir = exp_dir("mindstudio", "sokoban", version_suffix)

    level_path = os.path.join(gdir, "levels", f"{args.level}.txt")
    if args.data_source is not None:
        session_path, frame_path = resolve_dataset_paths(
            gdir, args.data_source, args.level, use_frames=args.use_frames
        )
        frame_path = frame_path  # 可能为 None（未用 frames）
        print(f"[run_mindstudio_sokoban] 使用数据集: data_source={args.data_source}, session={session_path}, use_frames={args.use_frames}, frame={frame_path}")
    else:
        session_path = os.path.join(gdir, args.sessions_dir, args.level, args.session_file)
        frame_path = os.path.join(gdir, args.sessions_dir, args.level, args.frame_file)

    ensure_dirs(edir, os.path.join(edir, "simulator"))

    # 让 mindstudio 模块按指定 experiments 目录加载 simulator/*
    os.environ["MINDSTUDIO_EXP_DIR"] = edir

    if args.generate_sim:
        from mindstudio.generator import generate_simulator_from_session

        out_path = os.path.join(edir, "simulator", "simulator_env.py")
        generate_simulator_from_session(level_path, frame_path, session_path, out_path=out_path)
        print(f"[mindstudio] simulator generated at: {out_path}")

    if args.evaluate:
        # mindstudio.evaluator 内部会 import simulator.*（来自 MINDSTUDIO_EXP_DIR）
        from mindstudio.evaluator import SimulatorEvaluator

        if not os.path.exists(level_path):
            raise FileNotFoundError(level_path)
        if not os.path.exists(session_path):
            raise FileNotFoundError(session_path)

        level_data = load_text(level_path)
        session = load_json(session_path)
        evaluator = SimulatorEvaluator(level_data, session)
        report = evaluator.full_evaluation(verbose=True)
        print("\n[mindstudio] report:")
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))

    if args.agent:
        from mindstudio.agent.mindstudio_agent import MindStudioAgent, build_default_config

        cfg = build_default_config(root, game="sokoban", level=args.level, version=args.version, dry_run=args.dry_run)
        cfg.session_path = session_path
        cfg.frame_path = frame_path  # 使用脚本解析出的 frame 路径（可能为 None）
        cfg.use_physics_spec = bool(getattr(args, "use_physics_spec", False))
        agent = MindStudioAgent(repo_root=root)
        result = agent.run(cfg)
        print("\n[mindstudio-agent] result:")
        print(json.dumps(result, ensure_ascii=False, indent=2))

    if not args.generate_sim and not args.evaluate and not args.agent:
        print("未指定动作：请加 --generate-sim 或 --evaluate 或 --agent")
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

