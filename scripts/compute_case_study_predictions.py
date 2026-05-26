#!/usr/bin/env python3
"""
Compute MS WM / PoE WM / LLM-as-WM K=8 branch predictions at specific
refinement_lookahead transition indices, for the WM accuracy case study.

Outputs JSON to stdout summarizing predictions for each backend at the given
state, focusing on the configured focus_action.
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_pygame_stub():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    try:
        import pygame  # noqa
        pygame.init()
        surf = pygame.Surface((160, 210))
        if not hasattr(pygame.display, "setmode"):
            pygame.display.setmode = lambda *a, **k: surf  # type: ignore
        if not hasattr(pygame.display, "get_surface"):
            pygame.display.get_surface = lambda: surf  # type: ignore
    except Exception:
        pass


def load_transition_snapshot(transitions_path: str, t: int):
    """Return (real_objects_snapshot, baseline_player_xy, lives) at transition index t."""
    with open(transitions_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx != t:
                continue
            row = json.loads(line)
            objs = ((row.get("state") or {}).get("elements") or {}).get("objects") or []
            player = next((o for o in objs if isinstance(o, dict) and o.get("type") == "Player"), {})
            lives = (((row.get("state") or {}).get("elements") or {}).get("scalars") or {}).get("lives_ram")
            return ({"objects": list(objs)}, (player.get("x"), player.get("y")), lives, row.get("action"))
    raise ValueError(f"t={t} not found in {transitions_path}")


def render_ms_wm_image(wm_path: str, real_snap: dict, primary_action: str, fc_len: int,
                       out_png_path: str, prog: logging.Logger) -> bool:
    """Re-render MS WM image at the given state + K-frame hold of primary_action.

    Wrapper around build_wm_one_step_branch_table with preview frame dir.
    """
    from mindstudio.agent.evaluation import _safe_exec_wm
    from mindstudio.subgoal_montezuma.lookahead_tables import (
        build_wm_one_step_branch_table,
        micro_actions_for_branch_preview,
    )
    from mindstudio.subgoal_montezuma.wm_preview_png import save_exec_py_wm_state_to_png
    from mindstudio.subgoal_montezuma import plan_execute_helpers as rpe

    with open(wm_path) as f:
        wm_code = f.read()
    wm_ns = _safe_exec_wm(wm_code)
    if wm_ns is None:
        prog.error("bad WM exec for %s", wm_path)
        return False
    init_fn = wm_ns.get("init_state")
    step_fn = wm_ns.get("step")
    if not (callable(init_fn) and callable(step_fn)):
        prog.error("WM missing init_state/step")
        return False

    lives_fb = {}
    for ob in real_snap.get("objects") or []:
        if isinstance(ob, dict) and ob.get("type") == "Player" and ob.get("lives") is not None:
            lives_fb["lives"] = ob.get("lives")
            break

    out_dir = os.path.dirname(os.path.abspath(out_png_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(out_png_path))[0]
    wm_compact, _, _, wm_err, _ = build_wm_one_step_branch_table(
        init_fn=init_fn,
        step_fn=step_fn,
        wm_ns=wm_ns,
        actions=[primary_action],
        real_history=[],
        real_objects_snapshot=real_snap,
        noop_action="NOOP",
        fire_commit_chain_len=fc_len,
        wm_lookahead_source="current_real_state",
        lives_from_compact=lives_fb,
        prog=prog,
        wm_preview_frame_dir=out_dir,
        wm_preview_basename=base_name,
    )
    if wm_err:
        prog.warning("ms wm error: %s", wm_err)

    src = os.path.join(out_dir, f"{base_name}_pred_{primary_action}.png")
    if not os.path.isfile(src):
        try:
            st = rpe._build_wm_state_from_real_snapshot(init_fn, real_snap, wm_ns)
            for ma in micro_actions_for_branch_preview(primary_action, "NOOP", fc_len):
                step_fn(st, ma)
            save_exec_py_wm_state_to_png(wm_ns=wm_ns, state=st, path=src, prog=prog)
        except Exception as ex:
            prog.warning("fallback rendering failed: %s", ex)
    if src != out_png_path and os.path.isfile(src):
        os.replace(src, out_png_path)

    player_xy = None
    pc = wm_compact.get(primary_action) if isinstance(wm_compact, dict) else None
    if isinstance(pc, dict):
        # compact may have player_xy at top-level or under players list
        if "player_xy" in pc:
            player_xy = pc["player_xy"]
        else:
            players = pc.get("players") if isinstance(pc.get("players"), list) else None
            if players:
                player_xy = [players[0].get("x"), players[0].get("y")]
    return {"player_xy": player_xy, "wm_err": wm_err}


def compute_poe_prediction(real_snap: dict, primary_action: str, fc_len: int,
                           poe_root: str, poe_ckpt: str, dataset_key: str,
                           prog: logging.Logger):
    from mindstudio.poeworld_wm.loader import load_poe_world_model
    from mindstudio.poeworld_wm.branch_table import build_poe_wm_one_step_branch_table

    lives_fb = {}
    for ob in real_snap.get("objects") or []:
        if isinstance(ob, dict) and ob.get("type") == "Player" and ob.get("lives") is not None:
            lives_fb["lives"] = ob.get("lives")
            break

    wm, _, _ = load_poe_world_model(
        poe_root=poe_root,
        checkpoint_folder=poe_ckpt,
        obs_dataset_key=dataset_key,
        det_world_model=True,
    )
    compact, _, mode, err, _ = build_poe_wm_one_step_branch_table(
        wm,
        actions=[primary_action],
        real_objects_snapshot=real_snap,
        noop_action="NOOP",
        fire_commit_chain_len=fc_len,
        lives_from_compact=lives_fb,
        det=True,
        prog=prog,
    )
    player_xy = None
    pc = compact.get(primary_action) if isinstance(compact, dict) else None
    if isinstance(pc, dict):
        if "player_xy" in pc:
            player_xy = pc["player_xy"]
        else:
            players = pc.get("players") if isinstance(pc.get("players"), list) else None
            if players:
                player_xy = [players[0].get("x"), players[0].get("y")]
    return {"player_xy": player_xy, "snap_mode": mode, "err": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", required=True)
    ap.add_argument("--t", type=int, required=True)
    ap.add_argument("--action", default="DOWN")
    ap.add_argument("--fc-len", type=int, default=8)
    ap.add_argument("--ms-wm", required=True, help="path to MS WM selected.py")
    ap.add_argument("--out-wm-png", default="")
    ap.add_argument("--run-poe", action="store_true")
    ap.add_argument("--poe-root", default="/data/ydongbl/poe-world")
    ap.add_argument("--poe-ckpt", default="/data/ydongbl/poe-world/saved_checkpoints_MontezumaRevenge_basic17")
    ap.add_argument("--poe-dataset-key", default="MontezumaRevenge_basic17")
    args = ap.parse_args()

    sys.path.insert(0, REPO)
    setup_pygame_stub()

    prog = logging.getLogger("case_study")
    prog.setLevel(logging.INFO)
    if not prog.handlers:
        prog.addHandler(logging.StreamHandler(sys.stderr))

    real_snap, baseline_xy, lives, session_action = load_transition_snapshot(args.transitions, args.t)
    result = {
        "transition_t": args.t,
        "session_action_at_t": session_action,
        "baseline_player_xy": baseline_xy,
        "lives": lives,
        "focus_action": args.action,
        "K": args.fc_len,
    }

    if args.out_wm_png:
        ms_res = render_ms_wm_image(args.ms_wm, real_snap, args.action, args.fc_len, args.out_wm_png, prog)
        result["mindstudio_wm"] = ms_res

    if args.run_poe:
        try:
            poe_res = compute_poe_prediction(
                real_snap, args.action, args.fc_len,
                args.poe_root, args.poe_ckpt, args.poe_dataset_key, prog,
            )
            result["poe_wm"] = poe_res
        except Exception as ex:
            result["poe_wm_error"] = str(ex)

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
