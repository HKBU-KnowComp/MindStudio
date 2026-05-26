#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render markdown tables from v5 K-step NSP eval JSON (planner-style by_action)."""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List


def fmt_rate(entry: Dict[str, Any] | None) -> str:
    if not entry:
        return "—"
    n = entry.get("n_rounds_compared") or entry.get("n") or 0
    if not n:
        return "—"
    hits = entry.get("exact_hits")
    if hits is None and "exact" in entry:
        hits = round(float(entry["exact"]) * n)
    rate = entry.get("exact_hit_rate")
    if rate is None and hits is not None:
        rate = hits / n
    elif rate is None and "exact" in entry:
        rate = entry["exact"]
    return f"{rate:.3f} ({int(hits)}/{n})"


def collect_actions(results: List[Dict[str, Any]]) -> List[str]:
    actions: set[str] = set()
    for row in results:
        for wm in (row.get("wms") or {}).values():
            planner = wm.get("wm_next_state_prediction_precision_vs_real") or {}
            for act in (planner.get("by_primary_action") or {}):
                actions.add(act)
            for act in (wm.get("by_action") or {}):
                actions.add(act)
    return sorted(actions)


def render_markdown(results: List[Dict[str, Any]], *, title: str) -> str:
    lines: List[str] = [
        f"# {title}",
        "",
        "K-step WM vs REAL exact `player_xy` match (same metric as planner `wm_next_state_prediction_precision_vs_real`).",
        "",
        "## Overall",
        "",
        "| Game | K | WM | exact hit rate |",
        "|------|---|----|----------------|",
    ]
    for row in results:
        game = row["game"]
        k = row.get("K", "?")
        for wm_name, wm in (row.get("wms") or {}).items():
            planner = wm.get("wm_next_state_prediction_precision_vs_real") or {}
            ov = planner.get("overall_all_chosen_actions") or {}
            if not ov:
                ov = {"n_rounds_compared": wm.get("n"), "exact_hits": None, "exact_hit_rate": wm.get("exact")}
                if wm.get("n") and wm.get("exact") is not None:
                    ov["exact_hits"] = round(float(wm["exact"]) * wm["n"])
            lines.append(f"| {game} | {k} | {wm_name} | {fmt_rate(ov)} |")

    actions = collect_actions(results)
    for wm_name in ("entropy_wm", "firstN_wm"):
        lines.extend(["", f"## By primary action — {wm_name}", ""])
        header = "| Game | " + " | ".join(actions) + " |"
        sep = "|------|" + "|".join(["---"] * len(actions)) + "|"
        lines.extend([header, sep])
        for row in results:
            game = row["game"]
            wm = (row.get("wms") or {}).get(wm_name) or {}
            planner = wm.get("wm_next_state_prediction_precision_vs_real") or {}
            by_act = planner.get("by_primary_action") or wm.get("by_action") or {}
            cells = [fmt_rate(by_act.get(a)) for a in actions]
            lines.append("| " + game + " | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--title", default="v5 K-step NSP on train")
    args = ap.parse_args()
    with open(args.json, encoding="utf-8") as f:
        results = json.load(f)
    md = render_markdown(results, title=args.title)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[ok] {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
