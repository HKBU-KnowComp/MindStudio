#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
对某个 experiments/.../runs 目录（或单个子 run）下各 run 的 artifacts/wm/*.py
做单步闭环评估，输出表格/JSON：LLM、WM 友好名、Player 在熵选子集与全量 train 上的命中率。

优先复用 run 内保存的 LLM 熵选 timesteps（entropy_selected.json 或 debug_generate_wm_*_input.json fallback）。
仅在找不到已保存结果时，才按 trace 上下文窗口推导 row budget 重新熵选。

示例：
  python scripts/eval_wm_runs_report.py \\
    experiments/mindstudio/montezumarevenge_v7_predefined/runs
  # 默认写入 montezumarevenge_v7_predefined/wm_eval_reports/wm_eval_<时间戳>.{json,csv}

  python scripts/eval_wm_runs_report.py \\
    experiments/mindstudio/montezumarevenge_v7_predefined/runs/20260512_203337_a5aea376 \\
    --out-json /tmp/wm_eval_report.json

  仅打印、不落地：加 --stdout-only
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

TOLERANCE = 3.0


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_trace_llm(trace_path: str) -> Optional[str]:
    if not os.path.isfile(trace_path):
        return None
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("kind") == "run_start":
                    cfg = (rec.get("payload") or {}).get("config") or {}
                    m = cfg.get("deepinfra_model")
                    if m:
                        return str(m)
    except (json.JSONDecodeError, OSError):
        return None
    return None


def _parse_trace_context_window(trace_path: str) -> Optional[int]:
    if not os.path.isfile(trace_path):
        return None
    try:
        with open(trace_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                kind = rec.get("kind")
                payload = rec.get("payload") or {}
                if kind == "run_start":
                    cfg = payload.get("config") or {}
                    v = cfg.get("llm_context_window_tokens")
                    if v is not None:
                        return int(v)
                if kind == "context_budget_resolve":
                    v = payload.get("llm_context_window_tokens")
                    if v is not None:
                        return int(v)
    except (json.JSONDecodeError, OSError, ValueError, TypeError):
        return None
    return None


def _wm_display_name(fname: str) -> str:
    base = fname[:-3] if fname.endswith(".py") else fname
    if base == "selected":
        return "selected"
    if base == "generate_wm_all":
        return "all"
    if base.startswith("generate_wm_all_"):
        return "all " + base[len("generate_wm_all_") :].replace("_", " ")
    if base.startswith("generate_wm_exp_"):
        return "exp " + base[len("generate_wm_exp_") :].replace("_", " ")
    return base.replace("_", " ")


def _experiment_root_from_runs_path(runs_path: str) -> str:
    """.../<exp>/runs 或 .../runs/<run_id> -> .../<exp>（含 <exp>=montezumarevenge_v7_predefined）。"""
    p = os.path.abspath(runs_path)
    if os.path.basename(p) == "runs":
        return os.path.dirname(p)
    parent = os.path.dirname(p)
    if os.path.basename(parent) == "runs":
        return os.path.dirname(parent)
    return parent


def _default_report_paths(experiment_root: str) -> Tuple[str, str]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(experiment_root, "wm_eval_reports")
    base = os.path.join(out_dir, f"wm_eval_{stamp}")
    return base + ".json", base + ".csv"


def _list_run_dirs(runs_root: str) -> List[str]:
    if not os.path.isdir(runs_root):
        return []
    # 单个子目录且内含 artifacts/wm，则只评这一局
    wm = os.path.join(runs_root, "artifacts", "wm")
    if os.path.isdir(wm):
        return [os.path.abspath(runs_root)]
    out: List[str] = []
    for name in sorted(os.listdir(runs_root)):
        p = os.path.join(runs_root, name)
        if os.path.isdir(p) and os.path.isdir(os.path.join(p, "artifacts", "wm")):
            out.append(os.path.abspath(p))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate all WM .py under runs/*/artifacts/wm")
    parser.add_argument(
        "runs_path",
        type=str,
        help=".../runs 或 .../runs/<run_id>（含 artifacts/wm）",
    )
    parser.add_argument("--entropy-budget", type=int, default=None, help="仅在找不到已保存熵选结果时 fallback 使用；默认 None=从 trace 推导或复用 run 内保存文件")
    parser.add_argument("--prefix-924", type=int, default=924, help="全评前 N 条 transition（默认 924）")
    parser.add_argument("--random-100", type=int, default=100)
    parser.add_argument("--random-1000", type=int, default=1000)
    parser.add_argument(
        "--out-json",
        type=str,
        default="",
        help="汇总 JSON；若与 --out-csv 都未指定且未加 --stdout-only，则写入 <实验目录>/wm_eval_reports/",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="",
        help="CSV；未指定时若自动生成报告则与 JSON 同时间戳",
    )
    parser.add_argument(
        "--stdout-only",
        action="store_true",
        help="不写文件（默认会在实验目录 wm_eval_reports 下生成 json+csv）",
    )
    parser.add_argument(
        "--holdout-path",
        type=str,
        default=None,
        help="holdout session JSON 路径（如 games/alien/datasets/random1000_sessions/default/session_xxx/last_session.json）；"
             "指定后会额外输出 holdout_hit_rate_all",
    )
    parser.add_argument(
        "--game",
        type=str,
        default=None,
        help="游戏名（如 alien / montezumarevenge）；指定后对 selected 步骤跑全动作 player L2 前瞻评估",
    )
    parser.add_argument(
        "--level",
        type=str,
        default="default",
        help="level id（默认 default）",
    )
    args = parser.parse_args()

    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    from mindstudio.agent.evaluation_singlestep import evaluate_singlestep
    from mindstudio.agent.mindstudio_agent import (
        MindStudioAgent,
        _load_session_transitions,
        _load_transitions_jsonl,
    )
    from mindstudio.agent.entropy_selection_store import load_selected_timesteps_for_run
    from mindstudio.agent.context_budgets import resolve_entropy_row_budget
    from mindstudio.agent.schemas import WorldModelBranch, WorldModelCandidate

    runs_path = os.path.abspath(args.runs_path)
    if not os.path.isdir(runs_path):
        print(f"[error] not a directory: {runs_path}", file=sys.stderr)
        return 2

    run_dirs = _list_run_dirs(runs_path)
    if not run_dirs:
        print(f"[error] no run with artifacts/wm under {runs_path}", file=sys.stderr)
        return 2

    experiment_root = _experiment_root_from_runs_path(runs_path)
    out_json = args.out_json.strip()
    out_csv = args.out_csv.strip()
    if not args.stdout_only and not out_json and not out_csv:
        out_json, out_csv = _default_report_paths(experiment_root)

    agent = MindStudioAgent(repo_root=root)
    rows_out: List[Dict[str, Any]] = []

    holdout_transitions = None
    holdout_abs: Optional[str] = None
    if args.holdout_path:
        hp = os.path.abspath(args.holdout_path)
        if os.path.isfile(hp):
            holdout_transitions = _load_session_transitions(hp)
            holdout_abs = hp
        else:
            print(f"[warn] holdout session 不存在，跳过 holdout 评估: {hp}", file=sys.stderr)

    for run_dir in run_dirs:
        run_id = os.path.basename(run_dir)
        trace = os.path.join(run_dir, "trace.jsonl")
        llm = _parse_trace_llm(trace)

        tpath = os.path.join(run_dir, "data", "transitions.jsonl")
        if not os.path.isfile(tpath):
            print(f"[skip] no transitions: {tpath}", file=sys.stderr)
            continue

        transitions = _load_transitions_jsonl(tpath)
        n = len(transitions)

        # 优先复用 run 内保存的 LLM 熵选 timesteps（与 agent WM 生成输入一致）
        game_dir = os.path.join(root, "games", args.game) if args.game else None
        selected_set, entropy_source = load_selected_timesteps_for_run(
            run_dir,
            game_dir=game_dir,
            level=args.level,
        )
        if not selected_set:
            dynamic_rows = agent._build_dynamic_records(transitions)
            budget = args.entropy_budget
            if budget is None:
                # 从 trace 读取上下文窗口，推导与 agent 一致的 row budget
                ctx = _parse_trace_context_window(trace)
                class _BudgetCfg:
                    llm_context_window_tokens = ctx or 131072
                    llm_reserved_output_tokens = 32768
                    llm_prompt_fixed_overhead_tokens = 8192
                    refinement_entropy_budget = None
                budget = resolve_entropy_row_budget(_BudgetCfg(), n)
            budget = max(1, min(int(budget), len(dynamic_rows) if dynamic_rows else 1))
            selected_rows = agent._select_high_entropy_rows(dynamic_rows, budget=budget) if dynamic_rows else []
            selected_set = {int(r["t"]) for r in selected_rows if "t" in r}
            entropy_source = f"recomputed_budget={budget}"
        else:
            entropy_source = f"saved:{entropy_source}"

        wm_dir = os.path.join(run_dir, "artifacts", "wm")
        py_files = sorted(
            f for f in os.listdir(wm_dir) if f.endswith(".py") and not f.startswith(".")
        )

        for fname in py_files:
            fpath = os.path.join(wm_dir, fname)
            try:
                code = open(fpath, "r", encoding="utf-8").read()
            except OSError as e:
                rows_out.append(
                    {
                        "run_id": run_id,
                        "llm": llm,
                        "wm_file": fname,
                        "wm_label": _wm_display_name(fname),
                        "error": str(e),
                    }
                )
                continue

            cand = WorldModelCandidate(
                branch=WorldModelBranch.ALL,
                code=code,
                prompt_id="eval_report",
                version=fname,
                artifacts={"path": fname},
            )

            data = evaluate_singlestep(
                transitions,
                cand,
                tracked_types=("Player",),
                selected_indices=selected_set,
                random_sample_count=0,
                use_inferred_motion=True,
                tolerance=TOLERANCE,
            )

            row: Dict[str, Any] = {
                "run_id": run_id,
                "llm": llm,
                "wm_file": fname,
                "wm_label": _wm_display_name(fname),
                "entropy_selected_count": len(selected_set),
                "entropy_selected_source": entropy_source,
                "transitions_total": n,
                "player_selected_hit_rate": data.player_selected_hit_rate,
                "player_train_hit_rate": data.player_train_hit_rate,
                "selected_steps": len(selected_set),
                "train_steps": n,
                "error": data.error,
            }
            if holdout_transitions:
                data_h = evaluate_singlestep(
                    holdout_transitions,
                    cand,
                    tracked_types=("Player",),
                    selected_indices=set(),
                    random_sample_count=0,
                    use_inferred_motion=True,
                    tolerance=TOLERANCE,
                )
                row["player_holdout_hit_rate"] = data_h.player_train_hit_rate
                row["holdout_steps"] = len(holdout_transitions)
                if holdout_abs:
                    row["holdout_session_path"] = holdout_abs
                if len(holdout_transitions) == 1000:
                    row["player_holdout_1000_hit_rate"] = data_h.player_train_hit_rate
                if data_h.error and not row.get("error"):
                    row["error_holdout"] = data_h.error
            rows_out.append(row)

    # stdout JSON
    print(json.dumps(rows_out, ensure_ascii=False, indent=2))

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rows_out, f, ensure_ascii=False, indent=2)
        print(f"[saved] {out_json}", file=sys.stderr)

    if out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
        # CSV 列：先固定列，再动态追加 type_* 列
        fixed_fields = [
            "run_id",
            "llm",
            "wm_file",
            "wm_label",
            "entropy_selected_count",
            "entropy_selected_source",
            "transitions_total",
            "player_selected_hit_rate",
            "player_train_hit_rate",
            "player_holdout_hit_rate",
            "player_holdout_1000_hit_rate",
            "holdout_steps",
            "holdout_session_path",
            "selected_steps",
            "train_steps",
            "error",
            "error_holdout",
        ]
        fieldnames = fixed_fields
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for row in rows_out:
                w.writerow({k: row.get(k) for k in fieldnames})
        print(f"[saved] {out_csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
