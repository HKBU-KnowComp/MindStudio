#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate v5 ablation: baseline (two-step) + direct-patch runs → one markdown report."""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V5_BASELINE_RUNS: Dict[str, str] = {
    "skiing": "20260523_122358_3a107c6a",
    "assault": "20260523_160504_bf7798b9",
    "alien": "20260523_161552_5d80c8a3",
    "montezumarevenge": "20260523_162556_c70306c3",
}


def run_dir(game: str, run_id: str) -> str:
    return os.path.join(
        REPO, "experiments", "mindstudio", f"{game}_v5_predefined", "runs", run_id
    )


def load_eval(path: str) -> Dict[str, Any]:
    p = os.path.join(path, "data", "evaluation_singlestep.json")
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rate(files: list, name: str) -> Optional[float]:
    for row in files or []:
        if row.get("file") == name:
            v = row.get("player_selected_hit_rate")
            if v is None:
                return None
            return float(v)
    return None


def train_rate(files: list, name: str) -> Optional[float]:
    for row in files or []:
        if row.get("file") == name:
            v = row.get("player_train_hit_rate")
            if v is None:
                return None
            return float(v)
    return None


def err_note(files: list, name: str) -> str:
    for row in files or []:
        if row.get("file") == name and row.get("error"):
            return str(row["error"])[:60]
    return ""


def find_latest_direct_run(game: str, after_baseline: str) -> Optional[str]:
    runs_root = os.path.join(
        REPO, "experiments", "mindstudio", f"{game}_v5_predefined", "runs"
    )
    if not os.path.isdir(runs_root):
        return None
    cands = []
    for rid in os.listdir(runs_root):
        if rid == after_baseline or rid.startswith("20260523_210403"):
            pass
        rd = os.path.join(runs_root, rid)
        trace = os.path.join(rd, "trace.jsonl")
        if not os.path.isfile(trace):
            continue
        direct_wm = os.path.join(rd, "artifacts", "wm", "generate_wm_exp_direct.py")
        if not os.path.isfile(direct_wm):
            continue
        cands.append((os.path.getmtime(rd), rid))
    if not cands:
        return None
    cands.sort()
    return cands[-1][1]


def fmt(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v:.4f}"


def delta(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "—"
    d = b - a
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--direct-runs",
        nargs="*",
        default=[],
        help="game:run_id pairs, e.g. alien:20260523_xxx",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(REPO, "planning_exec_logs", "V5_ABLATION_REPORT.md"),
    )
    args = parser.parse_args()

    direct_map: Dict[str, str] = {}
    for item in args.direct_runs:
        if ":" in item:
            g, rid = item.split(":", 1)
            direct_map[g] = rid

    rows: List[Dict[str, Any]] = []
    for game, baseline_id in V5_BASELINE_RUNS.items():
        bdir = run_dir(game, baseline_id)
        bf = (load_eval(bdir).get("files") or [])

        direct_id = direct_map.get(game) or find_latest_direct_run(game, baseline_id)
        ddir = run_dir(game, direct_id) if direct_id else ""
        df = (load_eval(ddir).get("files") or []) if ddir else []

        row = {
            "game": game,
            "baseline_run": baseline_id,
            "direct_run": direct_id or "",
            "exp_raw": rate(bf, "generate_wm_exp.py"),
            "exp_patched": rate(bf, "generate_wm_exp_patched.py"),
            "exp_refined": rate(bf, "generate_wm_exp_refined.py"),
            "all_raw": rate(bf, "generate_wm_all.py"),
            "all_patched": rate(bf, "generate_wm_all_patched.py"),
            "all_refined": rate(bf, "generate_wm_all_refined.py"),
            "baseline_selected": rate(bf, "selected.py"),
            "exp_direct": rate(df, "generate_wm_exp_direct.py"),
            "all_direct": rate(df, "generate_wm_all_direct.py"),
            "direct_selected": rate(df, "selected.py"),
            "exp_direct_train": train_rate(df, "generate_wm_exp_direct.py"),
            "exp_patched_train": train_rate(bf, "generate_wm_exp_patched.py"),
        }
        rows.append(row)

    lines = [
        "# MindStudio v5 — Ablation Study Report",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "**Model:** `Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo`",
        "",
        "Four Atari games, predefined sessions, entropy-selected single-step NSP (`player_selected_hit_rate`).",
        "",
        "---",
        "",
        "## TL;DR",
        "",
    ]

    # auto TL;DR bullets
    refine_help = []
    all_vs_exp = []
    direct_vs_two = []
    for r in rows:
        g = r["game"]
        if r["exp_patched"] is not None and r["exp_refined"] is not None:
            if abs((r["exp_refined"] or 0) - (r["exp_patched"] or 0)) < 1e-6:
                refine_help.append(f"{g}: refine = no change")
            elif (r["exp_refined"] or 0) > (r["exp_patched"] or 0):
                refine_help.append(f"{g}: refine helps exp")
            else:
                refine_help.append(f"{g}: refine hurts exp")
        if r["exp_patched"] is not None and r["all_patched"] is not None:
            if abs(r["exp_patched"] - r["all_patched"]) < 1e-6:
                all_vs_exp.append(f"{g}: tie")
            elif r["exp_patched"] > r["all_patched"]:
                all_vs_exp.append(f"{g}: **exp wins** ({r['exp_patched']:.3f} vs {r['all_patched']:.3f})")
            else:
                all_vs_exp.append(f"{g}: all wins")
        if r["exp_patched"] is not None and r["exp_direct"] is not None:
            d = (r["exp_direct"] or 0) - (r["exp_patched"] or 0)
            if abs(d) < 0.005:
                direct_vs_two.append(f"{g} exp: tie ({r['exp_direct']:.3f})")
            elif d > 0:
                direct_vs_two.append(f"{g} exp: **direct better** (+{d:.3f})")
            else:
                direct_vs_two.append(f"{g} exp: **two-step better** ({d:.3f})")

    lines.append("**Refine:** " + "; ".join(refine_help) + ".")
    lines.append("")
    lines.append("**exp vs all (patched):** " + "; ".join(all_vs_exp) + ".")
    lines.append("")
    lines.append("**Direct vs two-step (exp):** " + "; ".join(direct_vs_two) + ".")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Table 1 — Pipeline components (v5 baseline: synth → patch → refine)")
    lines.append("")
    lines.append(
        "| Game | exp raw | exp+patch | exp+refine | all raw | all+patch | all+refine | selected |"
    )
    lines.append(
        "|------|---------|-----------|------------|---------|-----------|------------|----------|"
    )
    for r in rows:
        lines.append(
            f"| {r['game']} | {fmt(r['exp_raw'])} | {fmt(r['exp_patched'])} | {fmt(r['exp_refined'])} | "
            f"{fmt(r['all_raw'])} | {fmt(r['all_patched'])} | {fmt(r['all_refined'])} | {fmt(r['baseline_selected'])} |"
        )

    lines.extend([
        "",
        "> **Patch** is essential on complex games (Alien/Montezuma raw missing API or injection failures).",
        "> **Refine** never beats patched on selected NSP in this run set.",
        "> **all** loses to **exp** on Alien/Montezuma; ties on Skiing/Assault.",
        "",
        "---",
        "",
        "## Table 2 — Two-step vs direct-patch synthesis (new ablation)",
        "",
        "Same session + bootstrapped static/rules from baseline run. Direct mode inlines `patch_wm_utils` API",
        "requirements into `generate_wm_*_direct_v1` prompts (one LLM call, no separate patch/refine).",
        "",
        "| Game | exp two-step (patch) | exp direct | Δ | all two-step | all direct | Δ | selected two-step | selected direct |",
        "|------|---------------------|------------|---|--------------|------------|---|-------------------|-----------------|",
    ])
    for r in rows:
        lines.append(
            f"| {r['game']} | {fmt(r['exp_patched'])} | {fmt(r['exp_direct'])} | "
            f"{delta(r['exp_patched'], r['exp_direct'])} | {fmt(r['all_patched'])} | {fmt(r['all_direct'])} | "
            f"{delta(r['all_patched'], r['all_direct'])} | {fmt(r['baseline_selected'])} | {fmt(r['direct_selected'])} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Run artifacts",
        "",
    ])
    for r in rows:
        lines.append(f"### {r['game']}")
        lines.append(f"- Baseline: `experiments/mindstudio/{r['game']}_v5_predefined/runs/{r['baseline_run']}`")
        if r["direct_run"]:
            lines.append(f"- Direct:   `experiments/mindstudio/{r['game']}_v5_predefined/runs/{r['direct_run']}`")
        else:
            lines.append("- Direct:   *(not run yet)*")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## Recommended ablation claims (paper)",
        "",
        "1. **Patch stage:** required for deployable WM API; two-step patch preserves physics better than hoping raw synthesis includes `init_state/step`.",
        "2. **Refine stage:** disable by default — diagnosis metric misaligned with held-out NSP; no gains on 4/4 games.",
        "3. **exp vs all:** use exp-only on complex multi-object games; static+rules prompt encourages full pygame simulators that break state injection.",
        "4. **Direct-patch synthesis:** compare Table 2 — if ≈ two-step, merge prompts to save one LLM call; if worse, keep two-stage design.",
        "",
    ])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
