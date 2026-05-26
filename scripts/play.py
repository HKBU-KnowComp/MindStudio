#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
人类用键盘玩 Montezuma（OCAtari / ALE），并保存 session，格式与 collect_sessions.py 一致。

键位（与常见 ALE 语义对齐）：
  方向键     → LEFT / RIGHT / UP / DOWN
  斜向       → 同时按两个方向（如 上+左 → UPLEFT，若动作空间中存在）
  空格 / Z   → FIRE；可与方向组合为 *FIRE（如 LEFTFIRE）
  ESC        → 结束本局并保存 session（写入 games/<game>/datasets/human_sessions/...）

远程 SSH 上要「看得见窗口 + 键盘操作」，必须让进程连到一个图形显示，任选其一即可：

  1) X11 转发：本机有 X Server，连接时用 ``ssh -Y user@host``（或 ``-X``）。
     Linux 桌面一般自带；macOS 装 XQuartz 并允许网络连接；Windows 可用 VcXsrv 等。
     登录后 ``echo $DISPLAY`` 应非空（常为 localhost:10.0）。
  2) 远程桌面：在服务器上装轻量桌面 + TigerVNC / x11vnc / NoMachine，用 VNC 客户端进桌面，
     在桌面里开终端运行本脚本（此时 DISPLAY 指向该桌面，如 ``:1``）。
  3) 本地玩、再同步数据：在本机 clone 仓库、配好 ROM，运行本脚本生成 session，用 ``scp/rsync``
     把 ``games/.../datasets/human_sessions/`` 拷到服务器。

仅 ``xvfb-run`` 虚拟屏没有接 VNC 时，你仍然看不到画面，不适合人类操作；若配合 x11vnc 把虚拟屏
  播出来，则与方案 2 类似。

**macOS + ssh -Y**：窗口画在 **XQuartz** 里，不会出现在普通 Mac 桌面最前台。请先点开 Dock 里的
  **XQuartz（熊猫图标）**，在 XQuartz 菜单 **Window** 里找名为游戏名的窗口，或用 Cmd+Tab 切到 XQuartz。

依赖：与 collect_sessions 相同（gymnasium、ale-py、pygame、Pillow 等）。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 必须在 import pygame 之前：远程 Linux + X11 转发时强制走 x11，否则 SDL 可能不建窗口
if sys.platform.startswith("linux"):
    os.environ.setdefault("SDL_VIDEODRIVER", "x11")

import pygame


def repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ensure_display_for_gui() -> None:
    """
    人玩必须有 DISPLAY。Cursor/VSCode 集成终端里的 SSH 往往**没有** X11 转发，DISPLAY 为空。
    """
    if sys.platform == "win32":
        return
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    raise SystemExit(
        "未设置 DISPLAY，无法打开游戏窗口。\n\n"
        "常见原因：你在 **Cursor / VS Code 的集成终端** 里运行，该 SSH 会话通常**不带** X11 转发。\n\n"
        "请任选其一：\n"
        "  1) 用 Mac「终端.app」或 iTerm：ssh -Y 用户@服务器，在同一窗口里 echo $DISPLAY，再运行本脚本。\n"
        "  2) 在当前终端先执行（数字以你 ssh 里 echo 为准）：\n"
        "       export DISPLAY=localhost:10.0\n"
        "  3) 传参：\n"
        "       python scripts/play_human_montezuma.py --display localhost:10.0\n"
    )


def _pick_action_from_keys(action_meanings: Sequence[str]) -> str:
    """
    将当前键盘映射为合法动作名（必须在 action_meanings 中）。
    优先顺序：带 FIRE 的组合 → 斜向 → 单边 → FIRE → NOOP。
    """
    act = set(action_meanings)
    pygame.event.pump()
    p = pygame.key.get_pressed()

    left = p[pygame.K_LEFT]
    right = p[pygame.K_RIGHT]
    up = p[pygame.K_UP]
    down = p[pygame.K_DOWN]
    fire = p[pygame.K_SPACE] or p[pygame.K_z]

    def ok(name: str) -> bool:
        return name in act

    horiz = "LEFT" if left and not right else ("RIGHT" if right and not left else None)
    vert = "UP" if up and not down else ("DOWN" if down and not up else None)

    if fire:
        if vert == "UP" and horiz == "LEFT" and ok("UPLEFTFIRE"):
            return "UPLEFTFIRE"
        if vert == "UP" and horiz == "RIGHT" and ok("UPRIGHTFIRE"):
            return "UPRIGHTFIRE"
        if vert == "DOWN" and horiz == "LEFT" and ok("DOWNLEFTFIRE"):
            return "DOWNLEFTFIRE"
        if vert == "DOWN" and horiz == "RIGHT" and ok("DOWNRIGHTFIRE"):
            return "DOWNRIGHTFIRE"
        if vert == "UP" and ok("UPFIRE"):
            return "UPFIRE"
        if vert == "DOWN" and ok("DOWNFIRE"):
            return "DOWNFIRE"
        if horiz == "LEFT" and ok("LEFTFIRE"):
            return "LEFTFIRE"
        if horiz == "RIGHT" and ok("RIGHTFIRE"):
            return "RIGHTFIRE"
        if ok("FIRE"):
            return "FIRE"

    if vert == "UP" and horiz == "LEFT" and ok("UPLEFT"):
        return "UPLEFT"
    if vert == "UP" and horiz == "RIGHT" and ok("UPRIGHT"):
        return "UPRIGHT"
    if vert == "DOWN" and horiz == "LEFT" and ok("DOWNLEFT"):
        return "DOWNLEFT"
    if vert == "DOWN" and horiz == "RIGHT" and ok("DOWNRIGHT"):
        return "DOWNRIGHT"
    if horiz == "LEFT" and ok("LEFT"):
        return "LEFT"
    if horiz == "RIGHT" and ok("RIGHT"):
        return "RIGHT"
    if vert == "UP" and ok("UP"):
        return "UP"
    if vert == "DOWN" and ok("DOWN"):
        return "DOWN"
    if ok("NOOP"):
        return "NOOP"
    return action_meanings[0]


def _enrich_info_with_ram(env: Any, info: Dict[str, Any]) -> Dict[str, Any]:
    info = dict(info or {})
    try:
        oc = getattr(env, "_oc", None)
        if oc is not None:
            ram = oc.get_ram()
            if ram is not None and len(ram) > 57:
                info["ram_room"] = int(ram[3])
                info["ram_level"] = int(ram[57])
    except Exception:
        pass
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="人类键盘玩 Montezuma 并保存 session（同 collect_sessions 格式）")
    parser.add_argument("--game", type=str, default="montezumarevenge", help="默认 montezumarevenge")
    parser.add_argument("--level", type=str, default="default", help="level_id，与 collect_sessions 一致")
    parser.add_argument("--steps", type=int, default=100_000, help="单局最大步数（防无限）")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="poe-world 对齐：seed Python/numpy，reset 不传 ALE seed",
    )
    parser.add_argument("--save-images", action="store_true", help="保存帧图到 session/frames/")
    parser.add_argument("--save-all-frames", action="store_true", help="每步存一帧（文件很多）")
    parser.add_argument("--frame-interval", type=int, default=10, help="与 collect 一致：隔 N 步存一帧（非 all 时）")
    parser.add_argument("--env-name", type=str, default=None, help="覆盖 env 短名（Alien / MontezumaRevenge 等，对齐 poe-world）")
    parser.add_argument(
        "--frameskip",
        type=int,
        default=None,
        help="覆盖 games/<game>/env.py 默认 frameskip（poe-world：alien/montezuma=3，assault/skiing=1）",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="覆盖 datasets 子目录名（默认 human_sessions）",
    )
    parser.add_argument(
        "--display",
        type=str,
        default=None,
        metavar="HOST:N",
        help=(
            "手动设置 DISPLAY（当集成终端里 echo $DISPLAY 为空时使用）。"
            "在带 ssh -Y 的外置终端里执行 echo $DISPLAY，把结果填在这里，例如 localhost:10.0"
        ),
    )
    args = parser.parse_args()
    if args.display:
        os.environ["DISPLAY"] = args.display.strip()
    _ensure_display_for_gui()

    root = repo_root()
    sys.path.insert(0, root)

    from games.core.interface import StepTransition
    from games.core.session_schema import build_session, save_json
    from games.registry import available_games, make

    if args.game not in available_games():
        raise SystemExit(f"unknown --game {args.game}. available={sorted(available_games().keys())}")

    make_kwargs: Dict[str, Any] = {}
    if args.env_name:
        make_kwargs["env_name"] = args.env_name
    if args.frameskip is not None:
        make_kwargs["frameskip"] = int(args.frameskip)

    # OCAtari 默认 render_oc_overlay=False 时不在 pygame 里 set_mode，event.get() 会崩；
    # 人玩必须开 overlay，由 OCAtari 自建窗口（底层 gym 用 rgb_array）。
    make_human_kwargs = dict(make_kwargs)
    if args.game == "montezumarevenge":
        make_human_kwargs["render_oc_overlay"] = True
    env = make(args.game, render_mode="human", **make_human_kwargs)

    import numpy as np

    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    obs, info0 = env.reset(level_id="default")
    init_state = env.get_state()
    actions = list(env.action_space())
    if not actions:
        raise RuntimeError("empty action_space")

    # OCAtari 在首次 render(human) 时才创建 pygame 窗口；在此之前调用 event.get() 会报
    # pygame.error: video system not initialized
    try:
        env.render("human")
    except Exception as e:
        raise SystemExit(
            "无法打开游戏窗口：需要可用的图形显示（本地桌面或正确设置 DISPLAY）。"
            "无头环境可试：xvfb-run -a python scripts/play_human_montezuma.py ...\n"
            f"原始错误: {e}"
        ) from e

    try:
        surf = pygame.display.get_surface()
        wsize = None
        if surf is not None:
            wsize = getattr(pygame.display, "get_window_size", lambda: surf.get_size())()
        print(
            f"[play_human] pygame 显示: DISPLAY={os.environ.get('DISPLAY')} "
            f"surface_ok={surf is not None} window_size={wsize}"
        )
        if surf is None:
            raise SystemExit(
                "[play_human] pygame 未创建窗口（surface_ok=False）。请确认 DISPLAY 已设置且在外置终端 ssh -Y 下运行，"
                "或使用 --display=localhost:10.0；并向上滚动查看 MontezumaRevengeEnv.render 的警告。"
            )
        print(
            "[play_human] 若 Mac 上「桌面没看到」：窗口在 XQuartz 里 → 点开 Dock 的熊猫图标，"
            "菜单 Window 里找游戏窗口。"
        )
    except SystemExit:
        raise
    except Exception as ex:
        print(f"[play_human] 窗口诊断异常: {ex}")

    dataset_name = args.dataset or "human_sessions"
    base_out = os.path.join(root, "games", args.game, "datasets", dataset_name)
    level_id = args.level
    os.makedirs(os.path.join(base_out, level_id), exist_ok=True)

    print(
        "[play_human] 窗口应已打开。操作：方向键移动，空格/Z 开火(跳跃)，ESC 保存并退出。"
        f" 合法动作数={len(actions)}"
    )

    ts = time.strftime("%Y%m%d_%H%M%S")
    session_name = f"session_{ts}_000"
    session_dir = os.path.join(base_out, level_id, session_name)
    os.makedirs(session_dir, exist_ok=True)
    frames_dir = os.path.join(session_dir, "frames")
    if args.save_images or args.save_all_frames:
        os.makedirs(frames_dir, exist_ok=True)

    transitions: List[StepTransition] = []
    death_count = 0
    done_reason: Optional[str] = None
    rng_step = 0
    last_frame: Optional[Any] = None
    first_frame: Optional[Any] = None

    # 首帧
    if args.save_images or args.save_all_frames:
        try:
            if hasattr(env, "_oc") and env._oc is not None:
                fr = env._oc.unwrapped.ale.getScreenRGB()
                if fr is not None and len(fr.shape) == 3 and fr.shape[0] < fr.shape[1]:
                    fr = fr.transpose(1, 0, 2)
                first_frame = fr
        except Exception:
            pass

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                done_reason = done_reason or "user_quit"
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                    done_reason = done_reason or "user_esc_save"

        if not running:
            break

        if rng_step >= args.steps:
            done_reason = "truncated"
            break

        action = _pick_action_from_keys(tuple(actions))
        prev = env.get_state()
        obs, reward, terminated, truncated, info = env.step(action)
        next_state = env.get_state()
        env.render("human")

        info = _enrich_info_with_ram(env, dict(info or {}))
        info.pop("prev_state", None)

        transitions.append(
            StepTransition(
                t=rng_step,
                action=action,
                state=prev,
                next_state=next_state,
                reward=float(reward),
                terminated=bool(terminated),
                truncated=bool(truncated),
                events=[],
                info=info,
            )
        )
        rng_step += 1

        if args.save_images or args.save_all_frames:
            try:
                import numpy as np
                from PIL import Image

                frame = None
                if hasattr(env, "_oc") and env._oc is not None:
                    frame = env._oc.unwrapped.ale.getScreenRGB()
                    if frame is not None and len(frame.shape) == 3 and frame.shape[0] < frame.shape[1]:
                        frame = frame.transpose(1, 0, 2)
                if frame is not None:
                    last_frame = frame
                    save_now = bool(args.save_all_frames) or bool(terminated or truncated)
                    if not save_now and args.save_images and rng_step % args.frame_interval == 0:
                        save_now = True
                    if terminated or truncated:
                        save_now = True
                    if save_now:
                        import numpy as np

                        fp = os.path.join(frames_dir, f"frame_{rng_step:05d}.png")
                        arr = np.asarray(frame).copy()
                        if arr.dtype != np.uint8:
                            arr = np.clip(arr, 0, 255).astype(np.uint8)
                        Image.fromarray(arr).save(fp)
            except Exception as e:
                print(f"[warning] frame save: {e}")

        if terminated:
            if reward > 0:
                done_reason = "win"
            else:
                done_reason = "death"
                death_count += 1
            break
        if truncated:
            done_reason = "truncated"
            break

        if rng_step % 30 == 0:
            print(f"[play_human] steps={rng_step} last_action={action}")

    session_json_path = os.path.join(session_dir, f"{session_name}.json")
    last_path = os.path.join(base_out, level_id, "last_session.json")

    session_obj = build_session(
        game=args.game,
        level_id=level_id,
        seed=args.seed,
        init_state=init_state,
        transitions=transitions,
        meta={
            "collector": "scripts/play_human_montezuma.py",
            "action_policy": "human",
            "steps_limit": args.steps,
        },
        static={},
        done_reason=done_reason,
        death_count=death_count,
        lock_count=0,
    )
    save_json(session_json_path, session_obj)
    save_json(last_path, session_obj)
    print(f"[play_human] saved: {session_json_path} (steps={len(transitions)}, done_reason={done_reason})")

    if (args.save_images or args.save_all_frames) and first_frame is not None:
        try:
            import numpy as np
            from PIL import Image

            fp0 = os.path.join(frames_dir, "frame_00000.png")
            a = first_frame.copy()
            if a.dtype != np.uint8:
                a = np.clip(a, 0, 255).astype(np.uint8)
            Image.fromarray(a).save(fp0)
        except Exception as e:
            print(f"[warning] first frame: {e}")

    try:
        env.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
