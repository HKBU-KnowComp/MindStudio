#!/usr/bin/env python3
"""
Export Montezuma subgoal_4 rope-jump case study (K=8 positive example):
REAL / MindStudio exec_py WM / PoE WM / LLM-as-WM branch predictions at one checkpoint.

Writes paper-ready PNGs + predictions.json under e.g.
  _EMNLP_2026__Mind_Studio/latex/figures/lookahead/subgoal4_rope_k8/

Example:
  cd /data/ydongbl/mind-studio/mindstudio
  PYTHONPATH=. python scripts/export_subgoal4_rope_case_study.py \\
    --json planning_exec_logs/montezuma_real_k8_death5_20260524_223205/mode_2_real/subgoal_exec_20260524_223205.json \\
    --real-preview-dir planning_exec_logs/montezuma_real_k8_death5_20260524_223205/mode_2_real/real_lookahead_preview_20260524_223205 \\
    --frames-dir planning_exec_logs/montezuma_real_k8_death5_20260524_223205/mode_2_real/frames_20260524_223205
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

DEFAULT_OUT = (
    "/data/ydongbl/mind-studio/_EMNLP_2026__Mind_Studio/latex/figures/lookahead/subgoal4_rope_k8"
)
FOCUS_ACTIONS = ["NOOP", "DOWN", "RIGHTFIRE", "LEFTFIRE", "RIGHT", "LEFT", "UP", "FIRE"]

_WM_COLORS = {
    "player": (255, 255, 255),
    "platform": (66, 158, 130),
    "ladder": (66, 158, 130),
    "wall": (66, 158, 130),
    "rope": (232, 204, 99),
    "key": (232, 204, 99),
    "skull": (228, 111, 111),
    "life": (228, 111, 111),
    "score": (232, 204, 99),
    "default": (180, 180, 180),
}


def _render_wm_symbolic_png(
    *,
    wm_ns: Dict[str, Any],
    state: Any,
    path: str,
    lives: Any,
    width: int = 152,
    height: int = 180,
) -> bool:
    """Fallback renderer when selected.py has no draw(); matches appendix symbolic style."""
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return False

    elems = rpe._wm_full_elements(wm_ns, state)
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((4, 2), f"Lives: {lives if lives is not None else '?'}", fill=(255, 255, 255))

    rows: List[Dict[str, Any]] = []
    if isinstance(elems, dict):
        player = elems.get("player")
        if isinstance(player, dict):
            rows.append({**player, "type": "Player"})
        raw = elems.get("objects")
        if isinstance(raw, list):
            rows.extend([r for r in raw if isinstance(r, dict)])

    for row in rows:
        typ = str(row.get("type") or "").lower()
        x = int(row.get("x") or 0)
        y = int(row.get("y") or 0)
        w = max(1, int(row.get("width") or row.get("w") or 1))
        h = max(1, int(row.get("height") or row.get("h") or 1))
        color = _WM_COLORS["default"]
        for key, rgb in _WM_COLORS.items():
            if key in typ:
                color = rgb
                break
        if "rope" in typ and w < 3:
            w = max(w, 1)
        draw.rectangle([x, y, x + w - 1, y + h - 1], fill=color)

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    img.save(path)
    return True


def _safe_token(action: str) -> str:
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

    return rpe._safe_frame_token(action)


def _copy_if_exists(src: str, dst: str) -> bool:
    if not os.path.isfile(src):
        return False
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copy2(src, dst)
    print(dst)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Export subgoal_4 rope K=8 case-study figures.")
    ap.add_argument("--json", required=True, help="subgoal_exec_*.json (REAL K=8 run)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--committed-len", type=int, default=48)
    ap.add_argument("--planner-iter", type=int, default=6)
    ap.add_argument("--fire-commit-chain-len", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", default="default")
    ap.add_argument(
        "--real-preview-dir",
        default="",
        help="Existing real_lookahead_preview_* (copy PNGs if present)",
    )
    ap.add_argument(
        "--frames-dir",
        default="",
        help="frames_* dir (copy state_before PNG)",
    )
    ap.add_argument("--wm-path", default="", help="MindStudio WM selected.py")
    ap.add_argument("--poe-root", default="/data/ydongbl/poe-world")
    ap.add_argument(
        "--poe-checkpoint-dir",
        default="/data/ydongbl/poe-world/saved_checkpoints_MontezumaRevenge_basic17",
    )
    ap.add_argument("--skip-poe", action="store_true")
    ap.add_argument("--skip-mindstudio-wm", action="store_true")
    ap.add_argument("--skip-llm-wm", action="store_true")
    ap.add_argument("--llm-wm-model", default="Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo")
    ap.add_argument(
        "--branch-actions",
        default=",".join(FOCUS_ACTIONS),
        help="Comma-separated candidate actions",
    )
    args = ap.parse_args()

    prog = logging.getLogger("export_subgoal4")
    prog.handlers.clear()
    prog.setLevel(logging.INFO)
    prog.addHandler(logging.StreamHandler(sys.stderr))

    with open(args.json, "r", encoding="utf-8") as f:
        d = json.load(f)
    full_actions: List[str] = list(d["results"][0]["actions"])
    committed_len = int(args.committed_len)
    if committed_len > len(full_actions):
        print(f"[error] need {committed_len} actions, json has {len(full_actions)}", file=sys.stderr)
        return 2
    prefix = full_actions[:committed_len]
    branch_actions = [x.strip() for x in args.branch_actions.split(",") if x.strip()]

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    from games.registry import make
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        build_llm_wm_one_step_branch_table,
        build_real_one_step_branch_table,
        build_wm_one_step_branch_table,
        replay_real_env_checkpoint,
    )

    env = make("montezumarevenge", render_mode="rgb_array")
    noop = "NOOP"
    replay_real_env_checkpoint(
        env,
        seed=args.seed,
        level_id=args.level,
        noop_action=noop,
        prefix_actions=prefix,
        prime_noop=True,
        prog=prog,
    )
    all_objects_snap = rpe._real_env_all_objects_snapshot(env)
    snap_start = rpe._compact_real_env_state(env)
    lives_fb = snap_start.get("lives")

    meta: Dict[str, Any] = {
        "case": "subgoal_4_rope_jump_k8_positive",
        "source_json": os.path.abspath(args.json),
        "planner_iteration": int(args.planner_iter),
        "committed_len_before_decision": committed_len,
        "fire_commit_chain_len": int(args.fire_commit_chain_len),
        "state_before": {
            "player_xy": snap_start.get("player_xy"),
            "lives": lives_fb,
            "num_objects": snap_start.get("num_objects"),
        },
        "llm_chose_at_run": "RIGHTFIRE",
        "real_lookahead_at_run": {},
        "exports": {},
    }

    # Pull stored REAL compact from JSON round (for reference)
    for row in d["results"][0].get("llm_steps", []):
        if int(row.get("planner_iteration", -1)) == int(args.planner_iter):
            meta["real_lookahead_at_run"] = row.get("lookahead_predictions_compact") or {}
            break

    basename = f"planner_{args.planner_iter:04d}_committed_{committed_len:04d}"
    preview_src_prefix = ""
    if args.real_preview_dir.strip():
        preview_src_prefix = os.path.join(
            os.path.abspath(args.real_preview_dir.strip()),
            f"{basename}_pred_",
        )

    # --- state before decision ---
    state_before_dst = os.path.join(out_dir, "state_before_rope.png")
    copied_state = False
    if args.frames_dir.strip():
        frames_dir = os.path.abspath(args.frames_dir.strip())
        copied_state = _copy_if_exists(
            os.path.join(frames_dir, f"step_{committed_len:04d}_DOWN.png"),
            state_before_dst,
        )
    if not copied_state:
        import numpy as np
        from PIL import Image

        rgb = env.render()
        if rgb is not None:
            Image.fromarray(np.asarray(rgb)).save(state_before_dst)
            print(state_before_dst)

    results: Dict[str, Any] = {"real": {}, "mindstudio_wm": {}, "poe_wm": {}, "llm_wm": {}}

    # --- REAL (re-export or copy existing preview PNGs) ---
    real_png_dir = os.path.join(out_dir, "_real_export_tmp")
    os.makedirs(real_png_dir, exist_ok=True)
    real_compact, _, real_mode, real_err, _ = build_real_one_step_branch_table(
        env,
        branch_actions,
        prog,
        noop_action=noop,
        fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
        real_preview_frame_dir=real_png_dir,
        real_preview_basename=basename,
        replay_seed=args.seed,
        replay_level_id=args.level,
        replay_prefix_actions=prefix,
        replay_prime_noop=True,
    )
    results["real"] = real_compact
    meta["real_snapshot_mode"] = real_mode
    if real_err:
        meta["real_error"] = real_err
    for act in branch_actions:
        short = f"real_{act}.png"
        dst = os.path.join(out_dir, short)
        if preview_src_prefix and _copy_if_exists(f"{preview_src_prefix}{act}.png", dst):
            continue
        src = os.path.join(real_png_dir, f"{basename}_pred_{_safe_token(act)}.png")
        _copy_if_exists(src, dst)
    shutil.rmtree(real_png_dir, ignore_errors=True)

    # --- MindStudio exec_py WM (+ PNG) ---
    if not args.skip_mindstudio_wm:
        wm_path = args.wm_path.strip()
        if not wm_path:
            import subprocess

            try:
                wm_path = subprocess.check_output(
                    ["python3", "scripts/resolve_wm_selected_path.py", "--game", "montezuma"],
                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            except Exception:
                wm_path = ""
        if wm_path and os.path.isfile(wm_path):
            from mindstudio.agent.evaluation import _safe_exec_wm

            # selected.py calls pygame.display.setmode at import time; stub for headless export.
            try:
                import pygame

                os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
                pygame.init()
                _stub_surf = pygame.Surface((152, 180))

                def _stub_setmode(size, flags=0):  # type: ignore[no-untyped-def]
                    return _stub_surf

                if not hasattr(pygame.display, "setmode"):
                    pygame.display.setmode = _stub_setmode  # type: ignore[attr-defined]
                if not hasattr(pygame.display, "get_surface"):
                    pygame.display.get_surface = lambda: _stub_surf  # type: ignore[attr-defined]
            except Exception as ex:
                prog.warning("pygame headless stub failed: %s", ex)

            with open(wm_path, "r", encoding="utf-8") as fh:
                wm_code = fh.read()
            wm_ns = _safe_exec_wm(wm_code)
            init_fn = wm_ns.get("init_state") if wm_ns else None
            step_fn = wm_ns.get("step") if wm_ns else None
            if callable(init_fn) and callable(step_fn):
                from mindstudio.subgoal_montezuma.lookahead_tables import micro_actions_for_branch_preview
                from mindstudio.subgoal_montezuma.wm_preview_png import save_exec_py_wm_state_to_png

                wm_compact, wm_full, wm_mode, wm_err, _ = build_wm_one_step_branch_table(
                    init_fn=init_fn,
                    step_fn=step_fn,
                    wm_ns=wm_ns,
                    actions=branch_actions,
                    real_history=prefix,
                    real_objects_snapshot=all_objects_snap,
                    noop_action=noop,
                    fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
                    wm_lookahead_source="current_real_state",
                    lives_from_compact=snap_start,
                    prog=prog,
                    wm_preview_frame_dir=out_dir,
                    wm_preview_basename=f"mindstudio_wm",
                )
                results["mindstudio_wm"] = wm_compact
                meta["mindstudio_wm_path"] = os.path.abspath(wm_path)
                meta["mindstudio_wm_snapshot_mode"] = wm_mode
                if wm_err:
                    meta["mindstudio_wm_error"] = wm_err
                fc_len = max(1, int(args.fire_commit_chain_len))
                for act in branch_actions:
                    src = os.path.join(out_dir, f"mindstudio_wm_pred_{_safe_token(act)}.png")
                    dst = os.path.join(out_dir, f"mindstudio_wm_{act}.png")
                    if os.path.isfile(src) and src != dst:
                        os.replace(src, dst)
                        print(dst)
                        continue
                    try:
                        st = rpe._build_wm_state_from_real_snapshot(init_fn, all_objects_snap, wm_ns)
                        for ma in micro_actions_for_branch_preview(act, noop, fc_len):
                            step_fn(st, ma)
                        if not save_exec_py_wm_state_to_png(
                            wm_ns=wm_ns, state=st, path=dst, prog=prog
                        ):
                            _render_wm_symbolic_png(
                                wm_ns=wm_ns, state=st, path=dst, lives=lives_fb
                            )
                        print(dst)
                    except Exception as ex:
                        prog.warning("mindstudio_wm PNG %s failed: %s", act, ex)
            else:
                meta["mindstudio_wm_error"] = "WM missing init_state/step"
        else:
            meta["mindstudio_wm_error"] = f"WM file not found: {wm_path!r}"

    # --- PoE WM ---
    if not args.skip_poe:
        try:
            from mindstudio.poeworld_wm.loader import load_poe_world_model
            from mindstudio.poeworld_wm.branch_table import build_poe_wm_one_step_branch_table

            world_model, _, _ = load_poe_world_model(
                poe_root=args.poe_root,
                checkpoint_folder=args.poe_checkpoint_dir,
                obs_dataset_key="MontezumaRevenge_basic17",
                det_world_model=True,
            )
            poe_compact, _, poe_mode, poe_err, _ = build_poe_wm_one_step_branch_table(
                world_model,
                actions=branch_actions,
                real_objects_snapshot=all_objects_snap,
                noop_action=noop,
                fire_commit_chain_len=max(1, int(args.fire_commit_chain_len)),
                lives_from_compact=snap_start,
                det=True,
                prog=prog,
            )
            results["poe_wm"] = poe_compact
            meta["poe_snapshot_mode"] = poe_mode
            if poe_err:
                meta["poe_wm_error"] = poe_err
        except Exception as ex:
            meta["poe_wm_error"] = str(ex)
            prog.warning("PoE export skipped: %s", ex)

    # --- LLM-as-WM ---
    if not args.skip_llm_wm:
        api_key = (
            os.environ.get("DEEPINFRA_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        base_url = os.environ.get("DEEPINFRA_BASE_URL", "https://api.deepinfra.com/v1/openai").strip()
        if not api_key:
            meta["llm_wm_error"] = "DEEPINFRA_API_KEY / OPENAI_API_KEY not set"
        else:
            from mindstudio.subgoal_montezuma.llm_wm import LLMWorldModel

            llm_wm = LLMWorldModel()
            llm_compact, _, llm_mode, llm_err, _ = build_llm_wm_one_step_branch_table(
                llm_wm=llm_wm,
                current_state_dict=all_objects_snap,
                actions=branch_actions,
                lives_fallback=lives_fb,
                model=args.llm_wm_model,
                api_key=api_key,
                base_url=base_url,
                temperature=0.0,
                max_tokens=2048,
                prog=prog,
            )
            results["llm_wm"] = llm_compact
            meta["llm_wm_model"] = args.llm_wm_model
            meta["llm_wm_snapshot_mode"] = llm_mode
            if llm_err:
                meta["llm_wm_error"] = llm_err

    meta["branch_predictions"] = results
    pred_path = os.path.join(out_dir, "predictions.json")
    if os.path.isfile(pred_path):
        try:
            with open(pred_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for backend in ("poe_wm", "llm_wm", "mindstudio_wm"):
                if not results.get(backend) and prev.get("branch_predictions", {}).get(backend):
                    results[backend] = prev["branch_predictions"][backend]
            for key in ("poe_snapshot_mode", "poe_wm_error", "llm_wm_model", "llm_wm_snapshot_mode", "llm_wm_error", "mindstudio_wm_path", "mindstudio_wm_snapshot_mode", "mindstudio_wm_error"):
                if key not in meta or meta.get(key) in (None, "", {}):
                    if prev.get(key):
                        meta[key] = prev[key]
        except Exception:
            pass
    meta["branch_predictions"] = results
    meta["exports"]["png_naming"] = {
        "state_before": "state_before_rope.png",
        "real": "real_{ACTION}.png",
        "mindstudio_wm": "mindstudio_wm_{ACTION}.png",
    }
    meta["exports"]["focus_actions_for_paper"] = ["NOOP", "DOWN", "RIGHTFIRE"]

    pred_path = os.path.join(out_dir, "predictions.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(pred_path, file=sys.stderr)
    print(f"[ok] case study exported -> {out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
