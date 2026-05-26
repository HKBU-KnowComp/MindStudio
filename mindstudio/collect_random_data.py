#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
收集随机动作序列的数据。

用于收集三种类型的数据：
1. random数据（本脚本）
2. 预定义的动作序列（后续实现）
3. LLM驱动的动作序列（后续实现）

数据保存到：games/<game>/datasets/random_data/<level_id>/
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import List, Optional

def repo_root() -> str:
    """获取仓库根目录"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_levels_arg(levels_arg: str) -> Optional[List[str]]:
    """解析关卡参数"""
    if levels_arg.strip().lower() == "all":
        return None
    return [x.strip() for x in levels_arg.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="收集随机动作序列的数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 收集sokoban的所有关卡的随机数据，每个关卡10个session
  python mindstudio/collect_random_data.py --game sokoban --levels all --num-sessions 10

  # 收集coinworld的level1，20个session，每个session最多200步
  python mindstudio/collect_random_data.py --game coinworld --levels level1 --num-sessions 20 --steps 200

  # 收集多个游戏的随机数据
  python mindstudio/collect_random_data.py --game sokoban,coinworld,echorunner --levels all --num-sessions 5
        """
    )
    parser.add_argument("--game", type=str, required=True, 
                       help="游戏ID，如 sokoban/coinworld/echorunner，或用逗号分隔多个游戏")
    parser.add_argument("--levels", type=str, default="all", 
                       help="关卡ID，逗号分隔或'all'表示所有关卡")
    parser.add_argument("--num-sessions", type=int, default=10, 
                       help="每个关卡收集的session数量")
    parser.add_argument("--steps", type=int, default=200, 
                       help="每个session的最大步数")
    parser.add_argument("--seed", type=int, default=0, 
                       help="随机种子")
    parser.add_argument("--dataset", type=str, default="random_data", 
                       help="数据集文件夹名称，保存到 games/<game>/datasets/<dataset>/")
    parser.add_argument("--save-images", action="store_true", 
                       help="保存帧图像（首帧和末帧）")
    parser.add_argument("--render", action="store_true", 
                       help="显示游戏窗口（human模式）")
    
    args = parser.parse_args()

    root = repo_root()
    sys.path.insert(0, root)

    from games.core.interface import StepTransition
    from games.core.session_schema import build_session, save_json
    from games.registry import available_games, make

    # 解析游戏列表
    game_ids = [g.strip() for g in args.game.split(",")]
    
    # 检查游戏是否可用
    available = available_games()
    for game_id in game_ids:
        if game_id not in available:
            print(f"[错误] 未知游戏: {game_id}")
            print(f"可用游戏: {sorted(available.keys())}")
            return 1

    # 渲染模式
    if args.render:
        render_mode = "human"
    elif args.save_images:
        render_mode = "rgb_array"
    else:
        render_mode = "none"

    # 为每个游戏收集数据
    for game_id in game_ids:
        print(f"\n{'='*60}")
        print(f"开始收集游戏: {game_id}")
        print(f"{'='*60}")
        
        try:
            env = make(game_id, render_mode=render_mode)
        except Exception as e:
            print(f"[错误] 无法创建游戏环境 {game_id}: {e}")
            continue

        try:
            all_levels = list(env.list_levels())
            target_levels = _parse_levels_arg(args.levels)
            if target_levels is None:
                target_levels = all_levels
            elif not all_levels:
                print(f"[警告] 游戏 {game_id} 没有可用关卡")
                continue

            # 过滤出存在的关卡
            target_levels = [l for l in target_levels if l in all_levels]
            if not target_levels:
                print(f"[警告] 游戏 {game_id} 没有匹配的关卡")
                continue

            print(f"目标关卡: {target_levels}")
            print(f"每个关卡收集 {args.num_sessions} 个session")

            rng = random.Random(args.seed)
            actions = list(env.action_space())
            if not actions:
                print(f"[错误] 游戏 {game_id} 没有可用动作")
                continue

            base_out = os.path.join(root, "games", game_id, "datasets", args.dataset)
            os.makedirs(base_out, exist_ok=True)

            total_sessions = 0
            total_steps = 0

            for level_id in target_levels:
                print(f"\n[关卡: {level_id}]")
                
                for i in range(args.num_sessions):
                    # 准备输出目录和文件名
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    out_dir = os.path.join(base_out, level_id)
                    os.makedirs(out_dir, exist_ok=True)
                    session_name = f"session_{ts}_{i:03d}"
                    
                    # 重置环境
                    obs, info0 = env.reset(level_id=level_id, seed=args.seed + i)
                    init_state = env.get_state()
                    transitions: List[StepTransition] = []
                    done_reason = None

                    # 保存首帧
                    first_frame = None
                    if args.save_images:
                        try:
                            frame = env.render("rgb_array")
                            if frame is not None:
                                first_frame = frame
                        except Exception as e:
                            print(f"[警告] 无法渲染首帧: {e}")

                    death_count = 0
                    lock_count = 0
                    last_frame = None

                    # 执行随机动作序列
                    for t in range(args.steps):
                        state = env.get_state()
                        
                        # 随机选择动作
                        action = rng.choice(actions)
                        
                        _, reward, terminated, truncated, info = env.step(action)
                        next_state = env.get_state()
                        
                        # 渲染（显示窗口）
                        if args.render and render_mode == "human":
                            env.render("human")
                        
                        # 保存图像
                        frame_to_save = None
                        if args.save_images:
                            try:
                                frame = env.render("rgb_array")
                                if frame is not None:
                                    last_frame = frame
                                    # 保存末帧
                                    if terminated or truncated:
                                        frame_to_save = frame
                            except Exception as e:
                                pass

                        info = dict(info or {})
                        info.pop("prev_state", None)

                        # 检测死亡/失败
                        is_death = False
                        is_lock = False
                        if terminated:
                            if reward <= 0 and info.get("result") != "win":
                                is_death = True
                                death_count += 1
                        if info.get("result") == "lock" or (terminated and reward == 0 and not is_death):
                            is_lock = True
                            lock_count += 1

                        transitions.append(
                            StepTransition(
                                t=t,
                                action=action,
                                state=state,
                                next_state=next_state,
                                reward=float(reward),
                                terminated=bool(terminated),
                                truncated=bool(truncated),
                                events=[],
                                info=info,
                            )
                        )
                        
                        # 保存中间帧（如果需要）
                        if frame_to_save is not None:
                            try:
                                import numpy as np
                                from PIL import Image
                                frame_idx = t + 1
                                frame_path = os.path.join(out_dir, f"{session_name}_frame_{frame_idx}.png")
                                if isinstance(frame_to_save, np.ndarray):
                                    img_array = frame_to_save
                                    if len(img_array.shape) == 3 and img_array.shape[0] < img_array.shape[1]:
                                        img_array = img_array.transpose(1, 0, 2)
                                    if img_array.dtype != np.uint8:
                                        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                    Image.fromarray(img_array).save(frame_path)
                            except Exception:
                                pass
                        
                        if terminated:
                            if reward > 0 or info.get("result") == "win":
                                done_reason = "win"
                            else:
                                done_reason = "death"
                            break
                        if truncated:
                            done_reason = "truncated"
                            break

                    # 保存session数据
                    session_path = os.path.join(out_dir, f"{session_name}.json")
                    last_path = os.path.join(out_dir, "last_session.json")

                    session_obj = build_session(
                        game=game_id,
                        level_id=level_id,
                        seed=args.seed + i,
                        init_state=init_state,
                        transitions=transitions,
                        meta={
                            "collector": "mindstudio/collect_random_data.py",
                            "action_policy": "random",
                            "steps_limit": args.steps,
                        },
                        static={},
                        done_reason=done_reason,
                        death_count=death_count,
                        lock_count=lock_count,
                    )
                    save_json(session_path, session_obj)
                    save_json(last_path, session_obj)
                    
                    total_sessions += 1
                    total_steps += len(transitions)
                    
                    print(f"  [{i+1}/{args.num_sessions}] {session_name}: "
                          f"steps={len(transitions)}, "
                          f"done={done_reason}, "
                          f"deaths={death_count}, "
                          f"locks={lock_count}")
                    
                    # 保存首帧和末帧
                    if args.save_images:
                        try:
                            import numpy as np
                            from PIL import Image
                            
                            # 保存首帧
                            if first_frame is not None:
                                first_frame_path = os.path.join(out_dir, f"{session_name}_frame_0.png")
                                if isinstance(first_frame, np.ndarray):
                                    img_array = first_frame
                                    if len(img_array.shape) == 3 and img_array.shape[0] < img_array.shape[1]:
                                        img_array = img_array.transpose(1, 0, 2)
                                    if img_array.dtype != np.uint8:
                                        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                    Image.fromarray(img_array).save(first_frame_path)
                            
                            # 保存末帧
                            if last_frame is not None:
                                final_step = len(transitions)
                                last_frame_path = os.path.join(out_dir, f"{session_name}_frame_{final_step}.png")
                                if isinstance(last_frame, np.ndarray):
                                    img_array = last_frame
                                    if len(img_array.shape) == 3 and img_array.shape[0] < img_array.shape[1]:
                                        img_array = img_array.transpose(1, 0, 2)
                                    if img_array.dtype != np.uint8:
                                        img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                                    Image.fromarray(img_array).save(last_frame_path)
                        except ImportError:
                            print("[警告] PIL/Pillow 未安装，无法保存图像。安装命令: pip install Pillow")
                        except Exception as e:
                            print(f"[警告] 保存图像失败: {e}")

            print(f"\n[游戏 {game_id} 完成]")
            print(f"  总session数: {total_sessions}")
            print(f"  总步数: {total_steps}")
            print(f"  数据保存到: {base_out}")

        except Exception as e:
            print(f"[错误] 收集游戏 {game_id} 数据时出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            try:
                env.close()
            except Exception:
                pass

    print(f"\n{'='*60}")
    print("数据收集完成！")
    print(f"{'='*60}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
