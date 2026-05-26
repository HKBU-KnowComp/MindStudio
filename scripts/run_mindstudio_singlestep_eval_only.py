#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
仅运行单步闭环评估，不写 LLM、不生成 WM。结果写入**一个** data/evaluation_singlestep.json。

每个 WM 文件包含：
  - selected_hit_rate / random_hit_rate：熵选步数 + 其余随机 100（与主 Agent 的 context_budget_resolve 一致，默认由 trace 中 run_start.config 推导）
  - hit_rate_all_first_N：训练轨迹前 N 条（默认 924）**逐条全评**
  - hit_rate_holdout_all：holdout（如随机 1000 步 session）**逐条全评**

示例：

  python scripts/run_mindstudio_singlestep_eval_only.py \\
    --run-dir experiments/mindstudio/montezumarevenge_5_predefined/runs/<RUN_ID> \\
    --holdout-source random1000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_trace_session_path(run_dir: Path) -> str:
    trace = run_dir / "trace.jsonl"
    if not trace.is_file():
        raise FileNotFoundError(f"未找到 trace: {trace}")
    with trace.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("kind") == "run_start":
                cfg = (rec.get("payload") or {}).get("config") or {}
                sp = cfg.get("session_path")
                if sp:
                    return str(sp)
    raise ValueError(f"未在 {trace} 中找到 run_start.session_path")


def _read_run_start_config_namespace(run_dir: Path) -> Any:
    """供 context_budgets 使用；旧 run 无新字段时依赖 resolve_* 的 getattr 默认值。"""
    from types import SimpleNamespace

    trace = run_dir / "trace.jsonl"
    if not trace.is_file():
        return SimpleNamespace()
    with trace.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("kind") == "run_start":
                cfg = (rec.get("payload") or {}).get("config") or {}
                if isinstance(cfg, dict):
                    return SimpleNamespace(**cfg)
                break
    return SimpleNamespace()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="单独跑 WM 单步评估（熵选+100、前 N 全评、holdout全评 → 单文件）"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="已有 run 目录（含 artifacts/wm/，最好含 data/transitions.jsonl）",
    )
    parser.add_argument("--wm-dir", type=str, default=None, help="覆盖 run_dir/artifacts/wm")
    parser.add_argument(
        "--session-path",
        type=str,
        default=None,
        help="训练用 session json（默认：优先 data/transitions.jsonl，否则从 trace 读）",
    )
    parser.add_argument(
        "--eval-prefix-steps",
        type=int,
        default=924,
        help="前 N 条 transition 上逐条全评 hit_rate_all_first_N；0 关闭",
    )
    parser.add_argument(
        "--holdout-source",
        type=str,
        default=None,
        help="holdout：如 random1000 → random1000_sessions",
    )
    parser.add_argument("--holdout-session-path", type=str, default=None, help="holdout json 路径（优先于 source）")
    parser.add_argument("--holdout-level", type=str, default=None, help="解析 source 时的 level，默认 default")
    parser.add_argument("--game", type=str, default=None, help="游戏 id（用于 holdout-source 路径解析，默认从 run_dir 推断）")
    parser.add_argument("--no-write", action="store_true", help="不落盘，只打印 JSON")
    args = parser.parse_args()

    root = _repo_root()
    sys.path.insert(0, str(root))

    from scripts.dataset_resolve import resolve_dataset_paths
    from mindstudio.agent.context_budgets import resolve_entropy_row_budget
    from mindstudio.agent.evaluation_singlestep import evaluate_wm_directory_singlestep
    from mindstudio.agent.game_specs import get_game_spec
    from mindstudio.agent.mindstudio_agent import (
        MindStudioAgent,
        _load_session_transitions,
        _load_transitions_jsonl,
        enrich_transition_velocities,
    )

    run_dir = Path(args.run_dir).resolve()
    data_dir = run_dir / "data"
    wm_dir = Path(args.wm_dir).resolve() if args.wm_dir else (run_dir / "artifacts" / "wm")
    if not wm_dir.is_dir():
        print(f"[error] wm_dir 不存在: {wm_dir}", file=sys.stderr)
        return 2

    if args.session_path:
        sp = Path(args.session_path).resolve()
        if not sp.is_file():
            print(f"[error] --session-path 不是文件: {sp}", file=sys.stderr)
            return 2
        transitions = _load_session_transitions(str(sp))
        enrich_transition_velocities(transitions)
        train_source = str(sp)
    else:
        tjsonl = data_dir / "transitions.jsonl"
        if tjsonl.is_file():
            transitions = _load_transitions_jsonl(str(tjsonl))
            enrich_transition_velocities(transitions)
            train_source = str(tjsonl)
        else:
            sp = _read_trace_session_path(run_dir)
            transitions = _load_session_transitions(sp)
            enrich_transition_velocities(transitions)
            train_source = sp

    agent = MindStudioAgent(repo_root=str(root))
    dynamic_rows = agent._build_dynamic_records(transitions)
    budget_cfg = _read_run_start_config_namespace(run_dir)
    entropy_budget = resolve_entropy_row_budget(budget_cfg, len(transitions))
    entropy_budget = max(8, entropy_budget) if entropy_budget > 0 else 8
    selected_rows = agent._select_high_entropy_rows(dynamic_rows, budget=entropy_budget)
    selected_step_indices = {r["t"] for r in selected_rows if "t" in r}

    prefix_opt = int(args.eval_prefix_steps)
    all_steps_prefix = prefix_opt if prefix_opt > 0 else None

    holdout_path: Optional[str] = args.holdout_session_path
    if not holdout_path and args.holdout_source:
        # 推断 game id：优先 --game，否则从 run_dir 路径中提取
        game_id = args.game
        if not game_id:
            for part in run_dir.parts:
                candidate = part.split("_")[0]
                if (root / "games" / candidate).is_dir():
                    game_id = candidate
                    break
        if not game_id:
            print("[error] 无法推断 game id，请用 --game 指定", file=sys.stderr)
            return 2
        gdir = root / "games" / game_id
        level = args.holdout_level or "default"
        holdout_path, _ = resolve_dataset_paths(str(gdir), args.holdout_source, level, use_frames=False)

    holdout_transitions = None
    holdout_abs: Optional[str] = None
    if holdout_path:
        if not os.path.isfile(holdout_path):
            print(f"[error] holdout session 不存在: {holdout_path}", file=sys.stderr)
            return 2
        holdout_transitions = _load_session_transitions(holdout_path)
        enrich_transition_velocities(holdout_transitions)
        holdout_abs = os.path.abspath(holdout_path)
    else:
        print(f"[info] 未指定 holdout，仅输出 熵选{entropy_budget}+100 与前 N 全评", file=sys.stderr)

    # 根据 --game 参数确定 tracked_types，避免使用默认的 Montezuma ("Player","Skull","Key")
    tracked_types = ("Player", "Skull", "Key")  # 默认回退
    game_id = args.game
    if not game_id:
        for part in run_dir.parts:
            candidate = part.split("_")[0]
            if (root / "games" / candidate).is_dir():
                game_id = candidate
                break
    if game_id:
        try:
            spec = get_game_spec(game_id)
            tracked_types = tuple(spec.tracked_types)
            print(f"[info] game={game_id}, tracked_types={tracked_types}", file=sys.stderr)
        except Exception:
            print(f"[warn] 无法读取 game_spec for {game_id}，使用默认 tracked_types", file=sys.stderr)

    rep = evaluate_wm_directory_singlestep(
        str(wm_dir),
        transitions,
        tracked_types=tracked_types,
        selected_indices=selected_step_indices,
        random_sample_count=100,
        use_inferred_motion=True,
        all_steps_prefix=all_steps_prefix,
        holdout_transitions=holdout_transitions,
        holdout_session_path=holdout_abs,
    )
    rep["train_transition_source"] = train_source
    rep["train_transition_count"] = len(transitions)

    if not args.no_write:
        data_dir.mkdir(parents=True, exist_ok=True)
        out_path = data_dir / "evaluation_singlestep.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print(f"[ok] 写入 {out_path}")

    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
