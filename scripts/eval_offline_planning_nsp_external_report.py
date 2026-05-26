#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline planning NSP for external WM backends (PoE checkpoint / LLM-as-WM).

Does **not** train or re-run PoE / LLM synthesis — only loads existing PoE
checkpoints under poe-world, or calls DeepInfra for LLM-as-WM branch previews.

Outputs fixed-name reports under:
  experiments/mindstudio/poeworld_<VERSION>/offline_planning_nsp_reports/poe-offline-nsp.{json,md}
  experiments/mindstudio/llmasawm_<VERSION>/offline_planning_nsp_reports/llmasawm-offline-nsp.{json,md}

Usage:
  python3 scripts/eval_offline_planning_nsp_external_report.py --backend poe --version v6 --limit 50
  python3 scripts/eval_offline_planning_nsp_external_report.py --backend llm_wm --version v6 --limit 50 \\
    --llm-model Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_GAMES = ("alien", "assault", "skiing", "montezumarevenge")

POE_ROOT_DEFAULT = os.environ.get("POE_WORLD_ROOT", "/data/ydongbl/poe-world")

POE_CHECKPOINTS: Dict[str, str] = {
    "alien": "saved_checkpoints_Alien_basic2",
    "assault": "saved_checkpoints_Assault_basic2",
    "skiing": "saved_checkpoints_Skiing_basic2",
    "montezumarevenge": "saved_checkpoints_MontezumaRevenge_basic17_player_skull",
}

POE_OBS_KEYS: Dict[str, str] = {
    "alien": "Alien_basic2",
    "assault": "Assault_basic2",
    "skiing": "Skiing_basic2",
    "montezumarevenge": "MontezumaRevenge_basic17",
}

POE_OBJ_TYPES: Dict[str, str] = {
    "montezumarevenge": "player,skull",
}

DEFAULT_LLM_WM_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo"


def repo_root() -> str:
    return REPO


def experiment_out_dir(backend: str, version: str) -> str:
    folder = "poeworld" if backend == "poe" else "llmasawm"
    return os.path.join(repo_root(), "experiments", "mindstudio", f"{folder}_{version}")


def report_paths(backend: str, version: str, data_source: str = "predefined") -> Tuple[str, str]:
    name = "poe-offline-nsp" if backend == "poe" else "llmasawm-offline-nsp"
    if data_source == "random1000":
        name += "-random"
    out_dir = os.path.join(experiment_out_dir(backend, version), "offline_planning_nsp_reports")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, name)
    return base + ".json", base + ".md"


def load_predefined_transitions(game: str, level_id: str = "default"):
    from scripts.eval_offline_planning_nsp_report import load_session_transitions

    return load_session_transitions(game, "predefined", level_id)


def load_real_cache(
    game: str,
    k: int,
    limit: Optional[int],
    data_source: str = "predefined",
) -> Optional[Dict[str, Any]]:
    from scripts.eval_offline_planning_nsp_report import load_real_cache_for_data_source

    return load_real_cache_for_data_source(game, k, limit, data_source)


def make_poe_branch_builder(
    *,
    poe_root: str,
    checkpoint_dir: str,
    obs_key: str,
    obj_type: str,
) -> Any:
    from mindstudio.poeworld_wm.branch_table import build_poe_wm_one_step_branch_table
    from mindstudio.poeworld_wm.loader import load_poe_world_model

    world_model, _, _ = load_poe_world_model(
        poe_root=poe_root,
        checkpoint_folder=checkpoint_dir,
        obs_dataset_key=obs_key,
        det_world_model=True,
        obj_type=obj_type,
    )

    def _builder(
        table_actions: List[str],
        real_snap: Dict[str, Any],
        lives_fb: Dict[str, Any],
        k: int,
        prog: logging.Logger,
    ) -> Tuple[Dict[str, Any], str]:
        compact, _, _, err, _ = build_poe_wm_one_step_branch_table(
            world_model,
            actions=table_actions,
            real_objects_snapshot=real_snap,
            noop_action="NOOP",
            fire_commit_chain_len=k,
            lives_from_compact=lives_fb,
            det=True,
            prog=prog,
        )
        return compact, err or ""

    return _builder


def make_llm_wm_branch_builder(
    *,
    llm_model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
) -> Any:
    from mindstudio.subgoal_montezuma.llm_wm import LLMWorldModel
    from mindstudio.subgoal_montezuma.lookahead_tables import build_llm_wm_one_step_branch_table

    llm_wm = LLMWorldModel()

    def _builder(
        table_actions: List[str],
        real_snap: Dict[str, Any],
        lives_fb: Dict[str, Any],
        k: int,
        prog: logging.Logger,
    ) -> Tuple[Dict[str, Any], str]:
        state_dict = {
            "game": real_snap.get("game"),
            "lives": lives_fb.get("lives"),
            "objects": list(real_snap.get("objects") or []),
        }
        compact, _, _, err, _ = build_llm_wm_one_step_branch_table(
            llm_wm=llm_wm,
            current_state_dict=state_dict,
            actions=table_actions,
            lives_fallback=lives_fb.get("lives"),
            model=llm_model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            prog=prog,
        )
        return compact, err or ""

    return _builder


def eval_game(
    game: str,
    *,
    backend: str,
    version: str,
    limit: Optional[int],
    data_source: str,
    poe_root: str,
    llm_model: str,
    llm_base_url: str,
    llm_api_key: str,
    prog: logging.Logger,
) -> Dict[str, Any]:
    from scripts.eval_offline_planning_nsp_report import (
        FIRE_COMMIT_K,
        eval_offline_planning_nsp,
        load_branch_actions,
        load_session_transitions,
        session_seed_level,
    )

    sys.path.insert(0, os.path.join(repo_root(), "games"))
    from games.registry import make

    k = FIRE_COMMIT_K[game]
    transitions, session_path = load_session_transitions(game, data_source)
    seed, level_id = session_seed_level(session_path)

    real_cache = load_real_cache(game, k, limit, data_source)

    env_probe = make(game, render_mode="none")
    try:
        branch_actions = load_branch_actions(game, env_probe)
    finally:
        try:
            env_probe.close()
        except Exception:
            pass

    model_label: str
    if backend == "poe":
        ck_rel = POE_CHECKPOINTS[game]
        ck_dir = os.path.join(poe_root, ck_rel)
        if not os.path.isdir(ck_dir):
            return {
                "game": game,
                "backend": backend,
                "model": ck_rel,
                "error": f"missing checkpoint: {ck_dir}",
            }
        obj_type = POE_OBJ_TYPES.get(game, "all")
        obs_key = POE_OBS_KEYS[game]
        builder = make_poe_branch_builder(
            poe_root=poe_root,
            checkpoint_dir=ck_dir,
            obs_key=obs_key,
            obj_type=obj_type,
        )
        model_label = f"PoE/{ck_rel}"
    else:
        if not llm_api_key:
            return {
                "game": game,
                "backend": backend,
                "model": llm_model,
                "error": "DEEPINFRA_API_KEY / OPENAI_API_KEY not set",
            }
        builder = make_llm_wm_branch_builder(
            llm_model=llm_model,
            api_key=llm_api_key,
            base_url=llm_base_url,
            temperature=0.0,
            max_tokens=2048,
        )
        model_label = llm_model

    print(
        f"\n=== {game} backend={backend} model={model_label} K={k} "
        f"data_source={data_source} limit={limit} ===",
        file=sys.stderr,
    )
    metrics = eval_offline_planning_nsp(
        game,
        transitions,
        branch_actions=branch_actions,
        k=k,
        seed=seed,
        level_id=level_id,
        prog=prog,
        limit=limit,
        real_cache=real_cache,
        wm_branch_builder=builder,
    )

    chosen = metrics["wm_next_state_prediction_precision_vs_real"]["overall_all_chosen_actions"]
    branch = metrics["wm_vs_real_parallel_branch_prediction"]["overall_pairwise_across_actions"]
    print(
        f"  chosen exact={chosen.get('exact_hit_rate')} ({chosen.get('exact_hits')}/{chosen.get('n_rounds_compared')})",
        file=sys.stderr,
    )
    print(
        f"  branch exact={branch.get('exact_hit_rate')} ({branch.get('exact_hits')}/{branch.get('n_pairwise_compared')})",
        file=sys.stderr,
    )

    row = {
        "game": game,
        "backend": backend,
        "version": version,
        "data_source": data_source,
        "llm": model_label,
        "session_path": session_path,
        **metrics,
    }
    if backend == "poe":
        row["poe_checkpoint"] = POE_CHECKPOINTS[game]
        row["poe_obs_dataset_key"] = POE_OBS_KEYS[game]
        row["poe_obj_type"] = POE_OBJ_TYPES.get(game, "all")
    else:
        row["llm_wm_model"] = llm_model
        row["llm_wm_note"] = (
            "LLM-as-WM branch preview is single-step (same as online llm_wm mode); "
            "REAL branch uses K-frame hold from cache."
        )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline planning NSP for PoE / LLM-as-WM backends")
    parser.add_argument("--backend", required=True, choices=("poe", "llm_wm"))
    parser.add_argument("--version", default="v6")
    parser.add_argument("--games", nargs="+", default=list(DEFAULT_GAMES))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--data-source",
        default="predefined",
        choices=("predefined", "random1000"),
        help="predefined_sessions or random1000_sessions holdout replay",
    )
    parser.add_argument("--poe-root", default=POE_ROOT_DEFAULT)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_WM_MODEL)
    parser.add_argument(
        "--llm-base-url",
        default=os.environ.get("DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai"),
    )
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    sys.path.insert(0, repo_root())
    from scripts.eval_offline_planning_nsp_report import write_markdown

    out_json = args.out_json.strip() or report_paths(args.backend, args.version, args.data_source)[0]
    out_md = args.out_md.strip() or report_paths(args.backend, args.version, args.data_source)[1]

    llm_api_key = (
        os.environ.get("DEEPINFRA_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip()

    prog = logging.getLogger("offline_nsp_external")
    prog.setLevel(logging.ERROR)

    rows: List[Dict[str, Any]] = []
    for game in args.games:
        game = game.strip().lower()
        try:
            rows.append(
                eval_game(
                    game,
                    backend=args.backend,
                    version=args.version,
                    limit=args.limit,
                    data_source=args.data_source,
                    poe_root=os.path.abspath(args.poe_root),
                    llm_model=args.llm_model,
                    llm_base_url=args.llm_base_url.strip(),
                    llm_api_key=llm_api_key,
                    prog=prog,
                )
            )
        except Exception as ex:
            rows.append({"game": game, "backend": args.backend, "error": str(ex)})
            print(f"  [error] {game}: {ex}", file=sys.stderr)

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

    if args.backend == "poe":
        title = "PoE World offline planning NSP"
        subtitle = (
            "Loads existing poe-world checkpoints only (no retraining). "
            f"REAL K-frame hold cache ({args.data_source}). PoE branch uses same K."
        )
    else:
        title = "LLM-as-WM offline planning NSP"
        subtitle = (
            f"LLM-as-WM model={args.llm_model}. "
            f"REAL K-frame hold from {args.data_source} cache; "
            "LLM branch is single-step (online llm_wm semantics)."
        )

    write_markdown(rows, out_md, title=title, subtitle=subtitle)
    print(f"\n[ok] JSON: {out_json}")
    print(f"[ok] report: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
