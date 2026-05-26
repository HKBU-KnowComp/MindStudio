#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
运行 EchoRunner 的便捷脚本。

支持三种模式：
1. manual: 手动控制
2. random: 随机动作自动运行
3. predef: 使用 `games/echorunner/action_lists/actions_list.py` 里的预定义动作序列

示例：
  python "scripts\\run_echorunner.py"
  python "scripts\\run_echorunner.py" --mode random --steps 300
  python "scripts\\run_echorunner.py" --mode predef --predef-name echorunner_actions_basic3
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import Dict, List


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EchoRunner interactively or automatically")
    parser.add_argument("--level", type=str, default="default", help="level id")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--mode", type=str, default="manual", choices=["manual", "random", "predef"], help="run mode")
    parser.add_argument("--steps", type=int, default=500, help="max steps for auto modes")
    parser.add_argument("--delay", type=float, default=0.08, help="step delay seconds for auto modes")
    parser.add_argument(
        "--predef-name",
        type=str,
        default="echorunner_actions_basic1",
        help="predefined action list name in games/echorunner/action_lists/actions_list.py",
    )
    parser.add_argument("--grid-width", type=int, default=40, help="grid width")
    parser.add_argument("--grid-height", type=int, default=30, help="grid height")
    parser.add_argument("--echo-delay-steps", type=int, default=25, help="echo delay steps")
    parser.add_argument("--max-echos", type=int, default=5, help="maximum simultaneous echoes")
    parser.add_argument("--target-count", type=int, default=5, help="number of targets")
    parser.add_argument("--score-to-win", type=int, default=10, help="score needed to win")
    parser.add_argument("--echo-start-step", type=int, default=0, help="echo replay starting history step")
    parser.add_argument(
        "--termination-mode",
        type=str,
        default="wall",
        choices=["wall", "clamp_only"],
        help="termination behavior on boundary contact",
    )
    return parser.parse_args()


def build_env(args: argparse.Namespace):
    root = repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    from games.registry import make

    env = make(
        "echorunner",
        render_mode="human",
        grid_width=args.grid_width,
        grid_height=args.grid_height,
        echo_delay_steps=args.echo_delay_steps,
        max_echos=args.max_echos,
        target_count=args.target_count,
        score_to_win=args.score_to_win,
        echo_start_step=args.echo_start_step,
        termination_mode=args.termination_mode,
    )
    return env


def print_manual_help() -> None:
    print("[EchoRunner] 手动模式键位：")
    print("  方向键: 移动")
    print("  空格: NONE / 原地等待")
    print("  P: 暂停/继续")
    print("  R: 重开")
    print("  Q 或 Esc: 退出")


def print_state(info: Dict, obs: Dict) -> None:
    done_reason = info.get("done_reason")
    score = obs.get("score")
    step_t = obs.get("t")
    player = obs.get("player")
    echoes = len(obs.get("echoes", []))
    print(
        f"[state] t={step_t} score={score} player={player} "
        f"echoes={echoes} done_reason={done_reason}"
    )


def run_manual(env, level: str, seed: int) -> int:
    import pygame

    obs, info = env.reset(level_id=level, seed=seed)
    paused = False
    running = True

    print_manual_help()
    print_state(info, obs)

    while running:
        env.render("human")

        action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break
            if event.type != pygame.KEYDOWN:
                continue

            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False
                break
            if event.key == pygame.K_p:
                paused = not paused
                print("[EchoRunner] paused" if paused else "[EchoRunner] resumed")
                continue
            if event.key == pygame.K_r:
                obs, info = env.reset(level_id=level, seed=seed)
                paused = False
                print("[EchoRunner] reset")
                print_state(info, obs)
                continue
            if paused:
                continue

            key_to_action = {
                pygame.K_UP: "UP",
                pygame.K_DOWN: "DOWN",
                pygame.K_LEFT: "LEFT",
                pygame.K_RIGHT: "RIGHT",
                pygame.K_SPACE: "NONE",
            }
            action = key_to_action.get(event.key)

        if not running:
            break

        if paused or action is None:
            time.sleep(0.01)
            continue

        obs, reward, terminated, truncated, info = env.step(action)
        print_state(info, obs)
        if reward > 0:
            print(f"[EchoRunner] reward={reward}")
        if terminated or truncated:
            print(f"[EchoRunner] game over: {info.get('done_reason')}")
            paused = True

    return 0


def run_random(env, level: str, seed: int, steps: int, delay: float) -> int:
    rng = random.Random(seed)
    obs, info = env.reset(level_id=level, seed=seed)
    actions = list(env.action_space())
    print_state(info, obs)

    for i in range(steps):
        env.render("human")
        action = rng.choice(actions)
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"[random] step={i} action={action}")
        print_state(info, obs)
        if reward > 0:
            print(f"[EchoRunner] reward={reward}")
        if terminated or truncated:
            print(f"[EchoRunner] game over: {info.get('done_reason')}")
            break
        time.sleep(delay)
    return 0


def run_predef(env, level: str, seed: int, predef_name: str, delay: float) -> int:
    from games.echorunner.action_lists.actions_list import __dict__ as action_lists

    if predef_name not in action_lists:
        available = sorted(k for k, v in action_lists.items() if k.startswith("echorunner_actions_"))
        print(f"[error] 未找到预定义动作序列: {predef_name}")
        print(f"可用序列: {available}")
        return 2

    actions: List[str] = list(action_lists[predef_name])
    obs, info = env.reset(level_id=level, seed=seed)
    print(f"[predef] name={predef_name} steps={len(actions)}")
    print_state(info, obs)

    for i, action in enumerate(actions):
        env.render("human")
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"[predef] step={i} action={action}")
        print_state(info, obs)
        if reward > 0:
            print(f"[EchoRunner] reward={reward}")
        if terminated or truncated:
            print(f"[EchoRunner] game over: {info.get('done_reason')}")
            break
        time.sleep(delay)
    return 0


def main() -> int:
    args = parse_args()
    env = build_env(args)
    try:
        if args.mode == "manual":
            return run_manual(env, args.level, args.seed)
        if args.mode == "random":
            return run_random(env, args.level, args.seed, args.steps, args.delay)
        return run_predef(env, args.level, args.seed, args.predef_name, args.delay)
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
