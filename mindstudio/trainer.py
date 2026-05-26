# trainer.py
"""
Trainer 模块：用于训练和优化模拟器，以及使用模拟器进行规划。

主要功能:
1. 离线拟合：通过随机搜索找到最优的模拟器参数
2. 在线规划：使用 BFS/DFS 在模拟器中搜索最优动作序列
3. 计划执行：将规划好的动作序列应用到真实游戏中

参考 WorldCoder 的设计思路，但简化了实现。
"""

import json
import random
import copy
from collections import deque

# 导入模拟器
import sys
import os

# mindstudio 的模拟器代码位于 experiments/mindstudio_sokoban/simulator 下
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXP_DIR = os.environ.get("MINDSTUDIO_EXP_DIR") or os.path.join(_REPO_ROOT, "experiments", "mindstudio_sokoban")
sys.path.insert(0, _EXP_DIR)

# 优先使用生成器产物 simulator_env.py；否则回退到 simulator_env_4.py
try:
    from simulator.simulator_env import SimulatorEnv  # type: ignore
except Exception:
    from simulator.simulator_env_4 import SimulatorEnv  # type: ignore


def load_session(path):
    """加载游戏会话记录"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_level(path):
    """加载关卡数据"""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


class Trainer:
    """
    训练器类，负责模拟器拟合和动作规划。
    
    Attributes:
        level_data: 关卡字符串数据
        logs: 真实游戏的交互日志 (session['steps'])
    """
    
    def __init__(self, level_data: str, logs: list):
        """
        初始化训练器。
        
        Args:
            level_data: 关卡字符串，用于初始化模拟器
            logs: 真实游戏的交互日志列表，每条记录包含 action, player, boxes, events 等
        """
        self.level_data = level_data
        self.logs = logs
    
    def _create_fresh_env(self, render=False):
        """创建一个新的模拟器实例（相当于 reset）"""
        return SimulatorEnv(self.level_data, render=render)
    
    def state_distance(self, sim_states, real_logs):
        """
        计算模拟器状态序列与真实日志之间的距离。
        
        距离越小表示模拟器越准确。
        
        Args:
            sim_states: 模拟器产生的状态列表
            real_logs: 真实游戏日志
            
        Returns:
            float: 平均距离分数，0 表示完全匹配
        """
        total = 0
        count = 0
        
        for i, rec in enumerate(real_logs[:len(sim_states)]):
            s = sim_states[i]
            
            # 玩家位置距离（曼哈顿距离）
            player_dist = abs(rec["player"][0] - s["player"][0]) + abs(rec["player"][1] - s["player"][1])
            total += player_dist
            
            # 箱子位置对称差集（不匹配的箱子数量）
            real_boxes = set(tuple(b) for b in rec["boxes"])
            sim_boxes = set(tuple(b) for b in s["boxes"])
            boxes_diff = len(real_boxes.symmetric_difference(sim_boxes))
            total += boxes_diff
            
            count += 2  # 两个指标
            
        return total / max(1, count)
    
    def replay_actions(self, actions: list):
        """
        在模拟器中重放动作序列。
        
        Args:
            actions: 动作列表，如 ['UP', 'LEFT', 'DOWN', ...]
            
        Returns:
            tuple: (状态列表, 最终结果 'win'/'continue'/'done')
        """
        env = self._create_fresh_env()
        states = []
        final_result = 'continue'
        
        for action in actions:
            state, result = env.step(action)
            states.append(state)
            final_result = result
            if result in ('win', 'done'):
                break
                
        return states, final_result
    
    def validate_trajectory(self, verbose=False):
        """
        验证模拟器是否能正确复现真实游戏的轨迹。
        
        Args:
            verbose: 是否打印详细信息
            
        Returns:
            tuple: (匹配率, 状态距离分数)
        """
        actions = [rec["action"] for rec in self.logs]
        sim_states, final_result = self.replay_actions(actions)
        
        # 计算匹配情况
        matches = 0
        for i, (sim_s, real_rec) in enumerate(zip(sim_states, self.logs)):
            sim_player = tuple(sim_s["player"])
            real_player = tuple(real_rec["player"])
            
            if sim_player == real_player:
                matches += 1
            elif verbose:
                print(f"Step {i}: 位置不匹配 - 模拟器={sim_player}, 真实={real_player}")
        
        match_rate = matches / len(self.logs) if self.logs else 0
        distance = self.state_distance(sim_states, self.logs)
        
        if verbose:
            print(f"\n轨迹验证结果:")
            print(f"  匹配率: {match_rate:.2%} ({matches}/{len(self.logs)})")
            print(f"  状态距离: {distance:.4f}")
            print(f"  最终结果: {final_result}")
            
            # 检查事件是否匹配
            if self.logs and self.logs[-1].get("events") == "win":
                print(f"  真实游戏: 胜利")
                print(f"  模拟器: {'胜利' if final_result == 'win' else '未胜利'}")
        
        return match_rate, distance
    
    # ==================== 规划相关方法 ====================
    
    def plan_bfs(self, max_depth=50, max_nodes=10000, verbose=False):
        """
        使用广度优先搜索在模拟器中寻找获胜路径。
        
        Args:
            max_depth: 最大搜索深度
            max_nodes: 最大探索节点数
            verbose: 是否打印搜索过程
            
        Returns:
            tuple: (动作序列, 是否成功找到获胜路径)
        """
        ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        
        # 初始状态
        env = self._create_fresh_env()
        init_state = env._get_state("INIT")
        init_key = self._state_to_key(init_state)
        
        # BFS 队列: (状态键, 动作序列, 环境快照)
        queue = deque([(init_key, [], self._snapshot_env(env))])
        visited = {init_key}
        nodes_explored = 0
        
        while queue and nodes_explored < max_nodes:
            current_key, actions, env_snapshot = queue.popleft()
            nodes_explored += 1
            
            if len(actions) >= max_depth:
                continue
            
            for action in ACTIONS:
                # 恢复环境状态
                env = self._restore_env(env_snapshot)
                state, result = env.step(action)
                
                if result == 'win':
                    if verbose:
                        print(f"找到获胜路径! 步数={len(actions)+1}, 探索节点={nodes_explored}")
                    return actions + [action], True
                
                state_key = self._state_to_key(state)
                if state_key not in visited and result == 'continue':
                    visited.add(state_key)
                    queue.append((state_key, actions + [action], self._snapshot_env(env)))
        
        if verbose:
            print(f"BFS 搜索完成，未找到获胜路径。探索节点={nodes_explored}")
        
        # 返回探索过程中走得最远的路径
        return [], False
    
    def plan_dfs(self, max_depth=100, verbose=False):
        """
        使用深度优先搜索在模拟器中寻找获胜路径。
        
        Args:
            max_depth: 最大搜索深度
            verbose: 是否打印搜索过程
            
        Returns:
            tuple: (动作序列, 是否成功找到获胜路径)
        """
        ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        
        best_plan = []
        found = False
        nodes_explored = [0]  # 用列表以便在嵌套函数中修改
        
        def dfs(env_snapshot, actions, visited):
            nonlocal best_plan, found
            
            if found or len(actions) >= max_depth:
                return
            
            nodes_explored[0] += 1
            
            for action in ACTIONS:
                if found:
                    return
                    
                env = self._restore_env(env_snapshot)
                state, result = env.step(action)
                
                if result == 'win':
                    best_plan = actions + [action]
                    found = True
                    if verbose:
                        print(f"找到获胜路径! 步数={len(best_plan)}, 探索节点={nodes_explored[0]}")
                    return
                
                state_key = self._state_to_key(state)
                if state_key not in visited and result == 'continue':
                    visited.add(state_key)
                    dfs(self._snapshot_env(env), actions + [action], visited)
        
        env = self._create_fresh_env()
        init_state = env._get_state("INIT")
        init_key = self._state_to_key(init_state)
        
        dfs(self._snapshot_env(env), [], {init_key})
        
        if verbose and not found:
            print(f"DFS 搜索完成，未找到获胜路径。探索节点={nodes_explored[0]}")
        
        return best_plan, found
    
    def plan_random(self, num_attempts=1000, max_steps=200, verbose=False):
        """
        使用随机搜索寻找获胜路径。
        
        Args:
            num_attempts: 尝试次数
            max_steps: 每次尝试的最大步数
            verbose: 是否打印搜索过程
            
        Returns:
            tuple: (动作序列, 是否成功找到获胜路径)
        """
        ACTIONS = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        
        for attempt in range(num_attempts):
            env = self._create_fresh_env()
            actions = []
            
            for _ in range(max_steps):
                action = random.choice(ACTIONS)
                state, result = env.step(action)
                actions.append(action)
                
                if result == 'win':
                    if verbose:
                        print(f"随机搜索找到获胜路径! 尝试次数={attempt+1}, 步数={len(actions)}")
                    return actions, True
                    
                if result == 'done':
                    break
        
        if verbose:
            print(f"随机搜索完成，未找到获胜路径。尝试次数={num_attempts}")
        
        return [], False
    
    # ==================== 辅助方法 ====================
    
    def _state_to_key(self, state):
        """将状态转换为可哈希的键，用于去重"""
        player = tuple(state["player"])
        boxes = tuple(sorted(tuple(b) for b in state["boxes"]))
        return (player, boxes)
    
    def _snapshot_env(self, env):
        """保存环境状态快照"""
        return {
            'player_pos': env.player_pos,
            'boxes': list(env.boxes),
            'step_count': env.step_count,
            'done': env.done,
            'win': env.win,
        }
    
    def _restore_env(self, snapshot):
        """从快照恢复环境状态"""
        env = self._create_fresh_env()
        env.player_pos = snapshot['player_pos']
        env.boxes = list(snapshot['boxes'])
        env.step_count = snapshot['step_count']
        env.done = snapshot['done']
        env.win = snapshot['win']
        return env
    
    # ==================== 在线执行 ====================
    
    def execute_plan_in_simulator(self, plan, visualize=False, delay=0.3):
        """
        在模拟器中执行规划好的动作序列。
        
        Args:
            plan: 动作列表
            visualize: 是否可视化（需要 pygame 窗口）
            delay: 可视化时每步之间的延迟（秒）
            
        Returns:
            tuple: (状态列表, 最终结果)
        """
        env = self._create_fresh_env()
        
        if visualize:
            return env.replay(plan, delay=delay)
        else:
            return self.replay_actions(plan)
    
    def online_apply_plan(self, real_game_callable, plan):
        """
        将规划好的动作序列应用到真实游戏中。
        
        Args:
            real_game_callable: 真实游戏的 step 函数，接受 action 返回 state
            plan: 动作列表
            
        Returns:
            bool: 是否成功获胜
        """
        for action in plan:
            real_state = real_game_callable(action)
            
            # 检查是否获胜
            events = real_state.get("events", "")
            if events == "win" or "win" in str(events):
                return True
                
        return False


# ==================== 主函数示例 ====================

def main():
    """演示如何使用 Trainer"""
    import os
    
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    game_dir = os.path.join(repo_root, "games", "sokoban")
    
    # 加载关卡和会话数据 (修改这里的 level1/level2 来测试不同关卡)
    level_name = "level2"  # <-- 改这里切换关卡
    level_path = os.path.join(game_dir, "levels", f"{level_name}.txt")
    session_path = os.path.join(game_dir, "sessions", level_name, "last_session.json")
    
    # 检查文件是否存在
    if not os.path.exists(level_path):
        print(f"关卡文件不存在: {level_path}")
        print("使用默认关卡...")
        level_data = "#######\n#     #\n#.$ @ #\n#  .  #\n#######"
    else:
        level_data = load_level(level_path)
    
    if not os.path.exists(session_path):
        print(f"会话文件不存在: {session_path}")
        logs = []
    else:
        session = load_session(session_path)
        logs = session.get("steps", [])
    
    print("=" * 60)
    print("Trainer 演示")
    print("=" * 60)
    
    # 创建训练器
    trainer = Trainer(level_data, logs)
    
    # 1. 验证轨迹
    if logs:
        print("\n[1] 轨迹验证")
        match_rate, distance = trainer.validate_trajectory(verbose=True)
    
    # 2. BFS 规划 (增大搜索空间)
    print("\n[2] BFS 规划搜索")
    plan, success = trainer.plan_bfs(max_depth=50, max_nodes=50000, verbose=True)
    if success:
        print(f"    找到的路径: {plan}")
    
    # 3. 在模拟器中验证规划
    if success:
        print("\n[3] 在模拟器中验证规划")
        states, result = trainer.replay_actions(plan)
        print(f"    执行结果: {result}")
        print(f"    最终玩家位置: {states[-1]['player'] if states else 'N/A'}")
        
        # 4. 可视化演示（用 pygame 窗口展示）
        print("\n[4] 可视化演示")
        print("    按任意键开始可视化回放...")
        input()
        env = SimulatorEnv(level_data, render=True)  # 开启渲染
        env.replay(plan, delay=0.3)
        print("    演示完成！")


if __name__ == "__main__":
    main()
