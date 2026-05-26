#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
自动生成 Sokoban 的 session 数据（随机动作）。
会写入 games/sokoban/sessions/<level>/：
- session_YYYYmmdd_HHMMSS_XXX.json
- last_session.json
- last_frame.png
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
import json
from typing import List, Optional


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def list_levels(levels_dir: str) -> List[str]:
    levels = []
    for name in os.listdir(levels_dir):
        if not name.endswith(".txt"):
            continue
        if name == "level_des.txt":
            continue
        levels.append(os.path.splitext(name)[0])
    return sorted(levels)

def _state_to_dict(game) -> dict:
    boxes = [b["pos"] if isinstance(b, dict) else b for b in getattr(game, "boxes", [])]
    boxes_meta = []
    for b in getattr(game, "boxes", []):
        if isinstance(b, dict):
            boxes_meta.append({"pos": b["pos"], "color": b["color"], "sticky": b["sticky"]})
    return {
        "player": list(game.player),
        "boxes": [list(b) for b in boxes],
        "boxes_meta": boxes_meta,
        "targets": [list(t) for t in game.targets],
        "targets_color": {
            "A": [list(p) for p in getattr(game, "targets_color", {}).get("A", set())],
            "B": [list(p) for p in getattr(game, "targets_color", {}).get("B", set())],
        },
        "teleports": {k: list(v) for k, v in getattr(game, "teleports", {}).items()},
        "conveyors": {f"{k[0]},{k[1]}": v for k, v in getattr(game, "conveyors", {}).items()},
        "pass_walls": [list(p) for p in getattr(game, "pass_walls", set())],
        "grid_size": [game.rows, game.cols],
    }

def _grid_to_text(game) -> str:
    try:
        return "\n".join("".join(row) for row in game.grid)
    except Exception:
        return ""

def _strip_think(text: str) -> str:
    if not text:
        return ""
    # Remove <think>...</think> blocks (DeepSeek-R1)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def _extract_action(text: str) -> Optional[str]:
    if not text:
        return None
    # Prefer JSON-like {"action": "..."}
    m = re.search(r'"action"\s*:\s*"([A-Z]+)"', text)
    if m:
        return m.group(1).upper()
    # Fallback: first standalone action token
    m = re.search(r"\b(UP|DOWN|LEFT|RIGHT|NONE)\b", text.upper())
    if m:
        return m.group(1).upper()
    return None


def _classify_transition(prev_state: dict, next_state: dict) -> dict:
    prev_player = tuple(prev_state["player"])
    next_player = tuple(next_state["player"])
    prev_boxes = set(tuple(b) for b in prev_state["boxes"])
    next_boxes = set(tuple(b) for b in next_state["boxes"])
    return {
        "player_moved": prev_player != next_player,
        "box_moved": prev_boxes != next_boxes,
        "blocked": prev_player == next_player and prev_boxes == next_boxes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect random sessions for Sokoban")
    parser.add_argument("--levels", type=str, default="all", help="comma separated level names or 'all'")
    parser.add_argument("--num-sessions", type=int, default=1, help="sessions per level")
    parser.add_argument("--steps", type=int, default=200, help="max steps per session")
    parser.add_argument("--seed", type=int, default=0, help="random seed")

    #这三个重复了吧
    parser.add_argument("--headless", action="store_true", help="use SDL dummy driver (no window)")
    parser.add_argument("--render", action="store_true", help="render each step (slower)")
    parser.add_argument("--save-frames", action="store_true", help="save step frames into sessions/<level>/frames/")
    parser.add_argument("--save-frames-every", type=int, default=1, help="save one frame every N steps")
    parser.add_argument("--render-delay", type=float, default=0.0, help="sleep seconds after each rendered step")
    
    parser.add_argument("--mode", type=str, default="random", choices=["random", "llm", "predef"], help="action mode")
    parser.add_argument("--actions", type=str, default="", help="predefined actions, e.g. UP,LEFT,RIGHT")
    
    #"Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo
    parser.add_argument("--llm-model", type=str, default="anthropic/claude-3-7-sonnet-latest", help="LLM model name")
    parser.add_argument("--llm-temperature", type=float, default=0.2, help="LLM temperature")
    parser.add_argument("--llm-history", type=int, default=5, help="steps of history to include in LLM prompt")
    parser.add_argument("--llm-batch", type=int, default=0, help="actions per LLM call (sequence length). Set 0 to let LLM decide.")
    parser.add_argument("--llm-goal-steps", type=int, default=100, help="steps using goal-seeking prompt")
    parser.add_argument("--llm-explore-steps", type=int, default=10, help="steps using rule-exploration prompt")
    
    parser.add_argument("--save-modules", action="store_true", help="save module samples (goal/explore) as separate JSON")
    parser.add_argument("--debug-llm", action="store_true", help="print LLM prompt/response for debugging")
    
    args = parser.parse_args()

    if args.headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    root = repo_root()
    sys.path.insert(0, root)

    from games.sokoban.game.main import SokobanGame, _sokoban_dir
    from games.core.interface import StepTransition
    from games.core.session_schema import build_session, save_json
    from baselines.worldcoder.llm_utils import LLM
    import pygame

    levels_dir = os.path.join(root, "games", "sokoban", "levels")
    all_levels = list_levels(levels_dir)

    if args.levels == "all":
        target_levels = all_levels
    else:
        target_levels = [lv.strip() for lv in args.levels.split(",") if lv.strip()]

    rng = random.Random(args.seed)

    #这个actions定义在这里干什么
    actions = ["UP", "DOWN", "LEFT", "RIGHT"]
    predef_actions = [a.strip().upper() for a in args.actions.split(",") if a.strip()]

    llm = None
    if args.mode == "llm":
        llm = LLM(default_args={"model": args.llm_model, "temperature": args.llm_temperature}, seed=args.seed)
        if not os.environ.get("DEEPINFRA_API_KEY"):
            print("[collect] WARNING: DEEPINFRA_API_KEY not set; LLM mode may fail.")

    for level in target_levels:
        if level not in all_levels:
            print(f"[collect] skip unknown level: {level}")
            continue
        level_path = os.path.join(levels_dir, f"{level}.txt")
        for i in range(args.num_sessions):
            base_sessions = _sokoban_dir()
            if args.mode == "llm":
                session_dir = os.path.join(base_sessions, "llm_sessions", level)
            elif args.mode == "predef":
                session_dir = os.path.join(base_sessions, "predef_sessions", level)
            else:
                session_dir = os.path.join(base_sessions, "random_sessions", level)
            os.makedirs(session_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")

            phases = ["goal", "explore"] if args.mode == "llm" else [None]
            for phase in phases:
                # 每个 phase 重新启动环境，保证 goal/探索数据独立
                game = SokobanGame(level_path)
                if args.render or args.save_frames:
                    game.render()

                suffix = f"_{phase}" if phase else ""
                session_name = f"session_{ts}_{i:03d}{suffix}.json"
                session_path = os.path.join(session_dir, session_name)

                # 同时写一份统一 schema（wm.session.v1），放到 datasets/wm_session_v1 下
                wm_dir = os.path.join(base_sessions, "datasets", "wm_session_v1", level)
                os.makedirs(wm_dir, exist_ok=True)
                wm_session_path = os.path.join(wm_dir, session_name)
                wm_last_name = "last_session_explore.json" if phase == "explore" else "last_session.json"
                wm_last_path = os.path.join(wm_dir, wm_last_name)

                if args.save_frames:
                    frames_dir = os.path.join(session_dir, "frames", os.path.splitext(session_name)[0])
                    os.makedirs(frames_dir, exist_ok=True)
                    frame_idx = 0
                if args.debug_llm:
                    logs_dir = os.path.join(session_dir, "logs")
                    os.makedirs(logs_dir, exist_ok=True)
                    llm_log_path = os.path.join(logs_dir, f"llm_{session_name.replace('.json','')}.log")
                    llm_log = open(llm_log_path, "a", encoding="utf-8")

                module_samples = {"goal": [], "explore": []}
                recent = []
                llm_action_buffer: List[str] = []

                wm_init_state = _state_to_dict(game)
                wm_transitions: List[StepTransition] = []
                wm_done_reason = None

                steps_limit = args.steps
                if args.mode == "predef" and predef_actions:
                    if steps_limit <= 0 or steps_limit > len(predef_actions):
                        steps_limit = len(predef_actions)
                        print(f"[collect] predef mode: steps set to {steps_limit} (actions length)")
                if phase == "goal":
                    steps_limit = args.llm_goal_steps
                elif phase == "explore":
                    steps_limit = args.llm_explore_steps

                for _ in range(steps_limit):
                    if args.mode == "predef":
                        if not predef_actions:
                            print("[collect] predef mode requires --actions, fallback to random")
                            action = rng.choice(actions)
                        else:
                            action = predef_actions[len(recent) % len(predef_actions)]
                    elif args.mode == "llm":
                        state = _state_to_dict(game)
                        history = recent[-args.llm_history :]
                        module_name = phase or "goal"
                        level_desc = getattr(game, "level_desc", "") or ""
                        level_map = _grid_to_text(game)
                        has_color_targets = (
                            getattr(game, "targets_color", {}).get("A")
                            or getattr(game, "targets_color", {}).get("B")
                        )
                        color_rule = ""
                        if has_color_targets:
                            color_rule = (
                                "Winning requires pushing colored boxes onto matching colored targets: "
                                "box A -> target 1, box B -> target 2. "
                                "A box on the wrong color target does NOT satisfy the goal."
                            )
                        if not llm_action_buffer:
                            if phase == "explore":
                                system_text = (
                                    "You are controlling a Sokoban agent to collect rule-revealing transitions. "
                                    "Prioritize actions that test: pushing boxes in 4 directions, blocked pushes by walls, "
                                    "and pushing boxes on targets. Return a JSON array of actions of length N."
                                )
                            else:
                                system_text = (
                                    "You are controlling a Sokoban agent to solve the level. "
                                    "Return a JSON array of actions of length N, each in {UP,DOWN,LEFT,RIGHT,NONE}. "
                                    "Prefer progress toward winning."
                                )
                            if color_rule:
                                system_text = system_text + " " + color_rule
                            max_len = max(1, steps_limit - len(recent))
                            if args.llm_batch <= 0:
                                system_text = system_text.replace("length N", "a suitable length (1 to max_len)")
                            content = (
                                (f"N={args.llm_batch}\n" if args.llm_batch > 0 else f"max_len={max_len}\n")
                                + f"level_map=\n{level_map}\n"
                                + f"state={state}\n"
                                + f"recent={history}\n"
                                + f"level_desc={level_desc}\n"
                                + "Respond with JSON array, e.g. [\"UP\",\"LEFT\",...]."
                            )
                            prompt = [
                                {"role": "system", "content": system_text},
                                {"role": "user", "content": content},
                            ]
                            if args.debug_llm:
                                print("\n[LLM prompt system]")
                                print(system_text)
                                print("\n[LLM prompt user]")
                                print(prompt[1]["content"])
                                llm_log.write("\n[LLM prompt system]\n")
                                llm_log.write(system_text + "\n")
                                llm_log.write("\n[LLM prompt user]\n")
                                llm_log.write(prompt[1]["content"] + "\n")
                            try:
                                resp = llm(prompt)
                                raw_text = resp.choices[0].message.content if resp.choices else ""
                                text = _strip_think(raw_text)
                                if args.debug_llm:
                                    print("\n[LLM response]")
                                    print(raw_text)
                                    print("\n[LLM response cleaned]")
                                    print(text)
                                    llm_log.write("\n[LLM response]\n")
                                    llm_log.write(raw_text + "\n")
                                    llm_log.write("\n[LLM response cleaned]\n")
                                    llm_log.write(text + "\n")
                                actions_found = re.findall(r"\b(UP|DOWN|LEFT|RIGHT|NONE)\b", text.upper())
                                if actions_found:
                                    if args.llm_batch > 0:
                                        llm_action_buffer = actions_found[: args.llm_batch]
                                    else:
                                        llm_action_buffer = actions_found[: max_len]
                                else:
                                    fallback_len = args.llm_batch if args.llm_batch > 0 else 1
                                    llm_action_buffer = [rng.choice(actions) for _ in range(fallback_len)]
                            except Exception as e:
                                print(f"[collect] LLM error, fallback to random batch: {e}")
                                llm_action_buffer = [rng.choice(actions) for _ in range(args.llm_batch)]
                        action = llm_action_buffer.pop(0) if llm_action_buffer else rng.choice(actions)
                    else:
                        action = rng.choice(actions)

                    prev_state = _state_to_dict(game)
                    events = game.step(action)
                    next_state = _state_to_dict(game)
                    recent.append({"state": next_state, "action": action})

                    is_win = False
                    if isinstance(events, list) and events:
                        is_win = bool(events[-1] == "win")
                    elif isinstance(events, str):
                        is_win = bool(events == "win")

                    wm_transitions.append(
                        StepTransition(
                            t=len(wm_transitions),
                            action=action,
                            state=prev_state,
                            next_state=next_state,
                            reward=1.0 if is_win else 0.0,
                            terminated=is_win,
                            truncated=False,
                            events=["win"] if is_win else [],
                            info={"phase": phase, "mode": args.mode},
                        )
                    )

                    if args.mode == "llm" and args.save_modules:
                        tags = _classify_transition(prev_state, next_state)
                        sample = {
                            "state": prev_state,
                            "action": action,
                            "next_state": next_state,
                            "tags": tags,
                        }
                        module_samples[module_name].append(sample)
                    if args.render or args.save_frames:
                        game.render()
                        pygame.event.pump()
                        if args.render_delay > 0:
                            time.sleep(args.render_delay)
                    if args.save_frames:
                        if frame_idx % max(1, args.save_frames_every) == 0:
                            pygame.image.save(game.screen, os.path.join(frames_dir, f"{frame_idx:06d}.png"))
                        frame_idx += 1
                    if phase != "explore" and events and events[-1] == "win":
                        wm_done_reason = "win"
                        break
                    if phase != "explore" and args.mode == "llm" and "success_flag" in events:
                        if events.get("success_flag") is True:
                            break

                game.logger.export(session_path)
                # 仅 goal 更新 last_session.json，探索单独保存
                if phase == "explore":
                    game.logger.export(os.path.join(session_dir, "last_session_explore.json"))
                else:
                    game.logger.export(os.path.join(session_dir, "last_session.json"))

                # 保存统一 schema（供跨游戏采集/模拟器生成复用）
                level_desc = getattr(game, "level_desc", "") or ""
                level_map = _grid_to_text(game)
                session_obj = build_session(
                    game="sokoban",
                    level_id=level,
                    seed=args.seed,
                    init_state=wm_init_state,
                    transitions=wm_transitions,
                    meta={
                        "collector": "scripts/collect_sokoban_sessions.py",
                        "mode": args.mode,
                        "phase": phase,
                        "steps_limit": steps_limit,
                    },
                    static={"level_desc": level_desc, "level_map": level_map},
                    done_reason=wm_done_reason,
                )
                save_json(wm_session_path, session_obj)
                save_json(wm_last_path, session_obj)

                if args.mode == "llm" and args.save_modules:
                    modules_dir = os.path.join(session_dir, "modules")
                    os.makedirs(modules_dir, exist_ok=True)
                    mod_path = os.path.join(modules_dir, f"module_{module_name}_{ts}_{i:03d}.json")
                    with open(mod_path, "w", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "meta": {
                                        "level": level,
                                        "module": module_name,
                                        "seed": args.seed,
                                        "llm_model": args.llm_model,
                                        "llm_temperature": args.llm_temperature,
                                    },
                                    "samples": module_samples[module_name],
                                },
                                ensure_ascii=False,
                                indent=2,
                            )
                        )
                    print(f"[collect] saved module: {mod_path}")

                if args.render or args.save_frames:
                    game.render()
                if phase == "explore":
                    pygame.image.save(game.screen, os.path.join(session_dir, "last_frame_explore.png"))
                else:
                    pygame.image.save(game.screen, os.path.join(session_dir, "last_frame.png"))
                pygame.quit()
                if args.debug_llm:
                    llm_log.close()

                print(f"[collect] saved: {session_path}")
                print(f"[collect] saved (wm.session.v1): {wm_session_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
