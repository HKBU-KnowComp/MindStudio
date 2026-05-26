# evaluator.py
"""
Evaluator 模块：用于评估模拟器的质量。

参考 WorldCoder 的评估思路，实现三个核心指标:
1. Static Alignment (静态对齐): 检测到的元素位置与真实位置的匹配度
2. Rule Accuracy (规则准确性): 模拟器事件判定与真实游戏的一致性
3. Overall Fidelity (整体保真度): 多条轨迹上的状态预测准确率

这些指标用于衡量 LLM 生成的模拟器代码质量。
"""

import json
import os
import sys

# 导入模拟器（mindstudio 的输出位于 experiments/mindstudio_sokoban/simulator）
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


# ==================== 核心评估指标 ====================

def static_alignment(detected: list, ground_truth: list) -> float:
    """
    计算静态对齐分数：检测到的元素与真实元素的匹配度。
    
    用于评估模拟器初始化时元素位置的准确性。
    
    Args:
        detected: 检测到的位置列表，如 [[x1,y1], [x2,y2], ...]
        ground_truth: 真实位置列表
        
    Returns:
        float: 匹配度分数 [0, 1]，1 表示完全匹配
    """
    gt = set((g[0], g[1]) for g in ground_truth)
    det = set((d[0], d[1]) for d in detected)
    
    if not gt:
        return 1.0 if not det else 0.0
    
    intersection = len(gt & det)
    return intersection / len(gt)


def rule_accuracy(level_data: str, logs: list) -> float:
    """
    计算规则准确性：模拟器的事件判定与真实游戏的一致性。
    
    主要检查:
    - 胜利条件判定是否一致
    - 游戏结束条件判定是否一致
    
    Args:
        level_data: 关卡字符串，用于初始化模拟器
        logs: 真实游戏日志 (session['steps'])
        
    Returns:
        float: 规则准确率 [0, 1]
    """
    if not logs:
        return 1.0
    
    # 创建模拟器
    env = SimulatorEnv(level_data)
    
    total = 0
    correct = 0
    
    for rec in logs:
        total += 1
        
        # 执行动作
        state, result = env.step(rec["action"])
        
        # 获取真实事件
        real_events = rec.get("events", "continue")
        
        # 比较事件判定
        # 真实游戏胜利 vs 模拟器胜利
        real_win = (real_events == "win" or "win" in str(real_events))
        sim_win = (result == "win" or env.win)
        
        if real_win == sim_win:
            correct += 1
        
        # 如果模拟器已结束，停止
        if env.done:
            break
    
    return correct / total if total > 0 else 0.0


def trajectory_fidelity(level_data: str, logs: list) -> dict:
    """
    计算单条轨迹的保真度：状态预测的准确性。
    
    Args:
        level_data: 关卡字符串
        logs: 单条轨迹日志
        
    Returns:
        dict: 包含各项指标的字典
    """
    if not logs:
        return {
            'player_accuracy': 1.0,
            'boxes_accuracy': 1.0,
            'overall_accuracy': 1.0,
            'steps_compared': 0,
        }
    
    env = SimulatorEnv(level_data)
    
    player_matches = 0
    boxes_matches = 0
    total = 0
    
    for rec in logs:
        # 执行动作
        state, result = env.step(rec["action"])
        total += 1
        
        # 比较玩家位置
        sim_player = tuple(state["player"])
        real_player = tuple(rec["player"])
        if sim_player == real_player:
            player_matches += 1
        
        # 比较箱子位置
        sim_boxes = set(tuple(b) for b in state["boxes"])
        real_boxes = set(tuple(b) for b in rec["boxes"])
        if sim_boxes == real_boxes:
            boxes_matches += 1
        
        # 如果模拟器结束，停止
        if env.done:
            break
    
    return {
        'player_accuracy': player_matches / total if total > 0 else 0.0,
        'boxes_accuracy': boxes_matches / total if total > 0 else 0.0,
        'overall_accuracy': (player_matches + boxes_matches) / (2 * total) if total > 0 else 0.0,
        'steps_compared': total,
    }


def overall_fidelity(level_data: str, trajectories: list) -> float:
    """
    计算多条轨迹的整体保真度。
    
    Args:
        level_data: 关卡字符串
        trajectories: 多条轨迹的列表，每条轨迹是一个日志列表
        
    Returns:
        float: 平均保真度分数 [0, 1]
    """
    if not trajectories:
        return 0.0
    
    scores = []
    for logs in trajectories:
        result = trajectory_fidelity(level_data, logs)
        scores.append(result['overall_accuracy'])
    
    return sum(scores) / len(scores)


# ==================== 综合评估类 ====================

class SimulatorEvaluator:
    """
    模拟器综合评估器。
    
    提供完整的评估报告，包括所有指标和详细分析。
    """
    
    def __init__(self, level_data: str, session: dict = None):
        """
        初始化评估器。
        
        Args:
            level_data: 关卡字符串
            session: 游戏会话数据（可选）
        """
        self.level_data = level_data
        self.session = session
        self.logs = session.get("steps", []) if session else []
        self.meta = session.get("meta", {}) if session else {}
    
    def evaluate_initial_state(self, verbose=False):
        """
        评估模拟器初始状态的准确性。
        
        Returns:
            dict: 初始状态评估结果
        """
        env = SimulatorEnv(self.level_data)
        init_state = env._get_state("INIT")
        
        result = {
            'player_position': init_state['player'],
            'boxes_count': len(init_state['boxes']),
            'targets_count': len(init_state['targets']),
        }
        
        # 如果有真实数据，比较初始状态
        if self.logs:
            first_log = self.logs[0]
            # 注意：第一条日志是执行第一个动作后的状态
            # 真正的初始状态需要从关卡数据推断
            result['has_reference'] = True
        else:
            result['has_reference'] = False
        
        if verbose:
            print("初始状态评估:")
            print(f"  玩家位置: {result['player_position']}")
            print(f"  箱子数量: {result['boxes_count']}")
            print(f"  目标数量: {result['targets_count']}")
        
        return result
    
    def evaluate_rules(self, verbose=False):
        """
        评估模拟器规则的准确性。
        
        Returns:
            dict: 规则评估结果
        """
        accuracy = rule_accuracy(self.level_data, self.logs)
        
        result = {
            'rule_accuracy': accuracy,
            'logs_count': len(self.logs),
        }
        
        if verbose:
            print("规则准确性评估:")
            print(f"  准确率: {accuracy:.2%}")
            print(f"  评估步数: {len(self.logs)}")
        
        return result
    
    def evaluate_trajectory(self, verbose=False):
        """
        评估轨迹保真度。
        
        Returns:
            dict: 轨迹评估结果
        """
        fidelity = trajectory_fidelity(self.level_data, self.logs)
        
        if verbose:
            print("轨迹保真度评估:")
            print(f"  玩家位置准确率: {fidelity['player_accuracy']:.2%}")
            print(f"  箱子位置准确率: {fidelity['boxes_accuracy']:.2%}")
            print(f"  整体准确率: {fidelity['overall_accuracy']:.2%}")
            print(f"  比较步数: {fidelity['steps_compared']}")
        
        return fidelity
    
    def evaluate_planning(self, max_depth=30, verbose=False):
        """
        评估模拟器是否能找到获胜路径。
        
        Returns:
            dict: 规划评估结果
        """
        from trainer import Trainer
        
        trainer = Trainer(self.level_data, self.logs)
        plan, success = trainer.plan_bfs(max_depth=max_depth, max_nodes=5000, verbose=False)
        
        result = {
            'can_find_solution': success,
            'solution_length': len(plan) if success else None,
            'solution': plan if success else None,
        }
        
        if verbose:
            print("规划能力评估:")
            print(f"  能否找到解: {'是' if success else '否'}")
            if success:
                print(f"  解的长度: {len(plan)}")
                print(f"  解: {plan[:10]}..." if len(plan) > 10 else f"  解: {plan}")
        
        return result
    
    def full_evaluation(self, verbose=True):
        """
        执行完整评估。
        
        Returns:
            dict: 完整评估报告
        """
        if verbose:
            print("=" * 60)
            print("模拟器完整评估报告")
            print("=" * 60)
        
        report = {
            'initial_state': self.evaluate_initial_state(verbose),
            'rules': self.evaluate_rules(verbose),
            'trajectory': self.evaluate_trajectory(verbose),
        }
        
        # 只在没有日志或需要验证时进行规划评估
        try:
            report['planning'] = self.evaluate_planning(verbose=verbose)
        except Exception as e:
            report['planning'] = {'error': str(e)}
            if verbose:
                print(f"规划评估出错: {e}")
        
        # 计算综合分数
        scores = []
        if 'rule_accuracy' in report['rules']:
            scores.append(report['rules']['rule_accuracy'])
        if 'overall_accuracy' in report['trajectory']:
            scores.append(report['trajectory']['overall_accuracy'])
        
        report['overall_score'] = sum(scores) / len(scores) if scores else 0.0
        
        if verbose:
            print("-" * 60)
            print(f"综合评分: {report['overall_score']:.2%}")
            print("=" * 60)
        
        return report


# ==================== 批量评估 ====================

def batch_evaluate(levels_dir: str, sessions_dir: str, verbose=False):
    """
    批量评估多个关卡的模拟器。
    
    Args:
        levels_dir: 关卡文件目录
        sessions_dir: 会话文件目录
        verbose: 是否打印详细信息
        
    Returns:
        dict: 批量评估结果
    """
    results = {}
    
    # 遍历关卡目录
    for level_file in os.listdir(levels_dir):
        if not level_file.endswith('.txt'):
            continue
        
        level_name = level_file.replace('.txt', '')
        level_path = os.path.join(levels_dir, level_file)
        session_dir = os.path.join(sessions_dir, level_name)
        session_path = os.path.join(session_dir, 'last_session.json')
        
        if verbose:
            print(f"\n评估关卡: {level_name}")
        
        # 加载数据
        level_data = load_level(level_path)
        
        if os.path.exists(session_path):
            session = load_session(session_path)
        else:
            session = None
            if verbose:
                print(f"  警告: 未找到会话文件 {session_path}")
        
        # 评估
        evaluator = SimulatorEvaluator(level_data, session)
        results[level_name] = evaluator.full_evaluation(verbose=verbose)
    
    return results


# ==================== 主函数 ====================

def main():
    """演示如何使用 Evaluator"""
    
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    game_dir = os.path.join(repo_root, "games", "sokoban")
    
    # 加载关卡和会话数据（从 games/sokoban）
    level_path = os.path.join(game_dir, "levels", "level1.txt")
    session_path = os.path.join(game_dir, "sessions", "level1", "last_session.json")
    
    # 检查文件是否存在
    if not os.path.exists(level_path):
        print(f"关卡文件不存在: {level_path}")
        print("使用默认关卡...")
        level_data = "#######\n#     #\n#.$ @ #\n#  .  #\n#######"
        session = None
    else:
        level_data = load_level(level_path)
        
        if os.path.exists(session_path):
            session = load_session(session_path)
        else:
            print(f"会话文件不存在: {session_path}")
            session = None
    
    # 创建评估器并执行完整评估
    evaluator = SimulatorEvaluator(level_data, session)
    report = evaluator.full_evaluation(verbose=True)
    
    print("\n评估报告 JSON:")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
