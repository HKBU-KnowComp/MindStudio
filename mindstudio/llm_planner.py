# llm_planner.py
"""
LLM 规划器：使用大语言模型来规划推箱子游戏的获胜路径。

工作流程：
1. 将当前游戏状态发送给 LLM
2. LLM 返回建议的动作序列
3. 在模拟器中执行并验证
4. 如果失败，将失败信息反馈给 LLM，让它重新规划
5. 循环直到获胜或达到最大尝试次数
"""

import json
import os
import sys
import re

# 导入模拟器（mindstudio 的输出位于 experiments/mindstudio_sokoban/simulator）
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXP_DIR = os.environ.get("MINDSTUDIO_EXP_DIR") or os.path.join(_REPO_ROOT, "experiments", "mindstudio_sokoban")
sys.path.insert(0, _EXP_DIR)
# 优先使用生成器产物 simulator_env.py；否则回退到 simulator_env_4.py
try:
    from simulator.simulator_env import SimulatorEnv  # type: ignore
except Exception:
    from simulator.simulator_env_4 import SimulatorEnv  # type: ignore

# trainer 在 mindstudio 目录下；兼容“作为包导入”和“直接运行脚本”两种方式
try:
    from .trainer import load_level, load_session  # type: ignore
except Exception:
    from trainer import load_level, load_session


def call_llm(prompt: str, api_key: str = None, timeout: int = 120) -> str:
    """
    调用 DeepInfra LLM API
    
    Args:
        prompt: 提示词
        api_key: API 密钥（可选，默认使用环境变量）
        timeout: 超时时间（秒）
        
    Returns:
        str: LLM 的回复
    """
    from openai import OpenAI
    
    if api_key is None:
        api_key = os.environ.get("DEEPINFRA_API_KEY")
    if not api_key:
        raise RuntimeError("Please set DEEPINFRA_API_KEY before calling DeepInfra.")
    
    print(f"  正在连接 DeepInfra API (超时: {timeout}秒)...")
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepinfra.com/v1/openai",
        timeout=timeout,
    )
    
    print("  等待 LLM 响应中...")
    
    # ========== 模型选择 ==========
    # 可选模型（按速度排序）：
    #   1. "meta-llama/Meta-Llama-3.1-8B-Instruct" - 最快，但能力较弱
    #   2. "Qwen/Qwen2.5-72B-Instruct" - 中等速度，能力强
    #   3. "deepseek-ai/DeepSeek-R1-0528-Turbo" - 最慢，推理能力最强
    # 
    # 注意：DeepSeek-R1 会输出 <think>思考过程</think> 然后才是答案
    #      parse_actions_from_llm() 已经处理了这种格式，两种模型都兼容
    # ==============================
    
    model = "Qwen/Qwen2.5-72B-Instruct"  # 推荐：速度快，能力强
    
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    
    print("  收到响应!")
    return response.choices[0].message.content


def format_game_state(env: SimulatorEnv) -> str:
    """
    将游戏状态格式化为文本描述
    """
    state = env._get_state("current")
    
    # 构建可视化地图
    grid_visual = []
    for r in range(env.rows):
        row = []
        for c in range(env.cols):
            if env.grid[r][c] == '#':
                row.append('#')
            elif (r, c) == env.player_pos:
                if (c, r) in [(t[0], t[1]) for t in env.targets]:
                    row.append('+')  # 玩家在目标上
                else:
                    row.append('@')
            elif (r, c) in env.boxes:
                if (c, r) in [(t[0], t[1]) for t in env.targets]:
                    row.append('*')  # 箱子在目标上
                else:
                    row.append('$')
            elif env.grid[r][c] == '.':
                row.append('.')
            else:
                row.append(' ')
        grid_visual.append(''.join(row))
    
    return '\n'.join(grid_visual)


def parse_actions_from_llm(response: str) -> list:
    """
    从 LLM 回复中解析动作序列
    
    支持处理 DeepSeek-R1 的 <think>...</think> 思考标签
    
    Args:
        response: LLM 的回复文本
        
    Returns:
        list: 动作列表 ['UP', 'DOWN', 'LEFT', 'RIGHT']
    """
    # ===== 处理 DeepSeek-R1 的 <think> 标签 =====
    # DeepSeek-R1 输出格式: <think>思考过程</think>实际回答
    # 必须移除 think 部分，否则会错误解析思考过程中的方向词
    cleaned_response = re.sub(r'<think>[\s\S]*?</think>', '', response, flags=re.IGNORECASE)
    if not cleaned_response.strip():
        cleaned_response = response  # fallback
    
    # 查找动作序列
    actions = []
    valid_actions = {'UP', 'DOWN', 'LEFT', 'RIGHT'}
    
    # 尝试多种格式解析
    # 格式1: ["UP", "LEFT", "DOWN"] - JSON 数组格式
    list_pattern = r'\[[\s\S]*?\]'
    matches = re.findall(list_pattern, cleaned_response)
    
    for match in matches:
        try:
            # 尝试解析为 JSON
            parsed = json.loads(match.replace("'", '"'))
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str) and item.upper() in valid_actions:
                        actions.append(item.upper())
                if actions:
                    return actions
        except:
            pass
    
    # 格式2: 逐词查找（fallback）
    words = cleaned_response.upper().replace(',', ' ').replace('\n', ' ').split()
    for word in words:
        word = word.strip('[]"\',.')
        if word in valid_actions:
            actions.append(word)
    
    return actions


class LLMPlanner:
    """
    使用 LLM 进行游戏规划的类
    """
    
    def __init__(self, level_data: str, api_key: str = None):
        """
        初始化 LLM 规划器
        
        Args:
            level_data: 关卡字符串
            api_key: LLM API 密钥
        """
        self.level_data = level_data
        self.api_key = api_key
        self.history = []
        self.last_error = ""
    
    def _create_fresh_env(self, render=False):
        """创建新的模拟器实例"""
        return SimulatorEnv(self.level_data, render=render)
    
    def _build_initial_prompt(self) -> str:
        """构建初始提示词 - 大幅改进版"""
        env = self._create_fresh_env()
        
        # 获取游戏状态的详细信息
        state = env._get_state("current")
        player_pos = state["player"]
        boxes = state["boxes"]
        targets = state["targets"]
        
        prompt = f"""你是一个推箱子(Sokoban)游戏的专家。请帮我解决以下关卡。

## 游戏规则（非常重要！）
1. **符号说明**：
   - `@` = 玩家
   - `$` = 箱子
   - `.` = 目标位置（红点）
   - `#` = 墙壁（不可通过）
   - 空格 = 空地（可移动）

2. **游戏目标**：把所有箱子 `$` 推到目标位置 `.` 上。

3. **移动规则**：
   - 玩家可以向 UP(上), DOWN(下), LEFT(左), RIGHT(右) 移动
   - 玩家只能**推**箱子，不能**拉**箱子
   - 玩家需要站在箱子的反方向才能推动它（比如要把箱子向右推，玩家需要在箱子的左边）
   - 箱子后面必须是空地才能被推动（不能推进墙壁或另一个箱子）
   - 注意：坐标系统中 UP 是 Y 减小（向上移动），DOWN 是 Y 增大（向下移动）

4. **常见陷阱**：
   - 箱子推到角落就无法再移动了（死局）
   - 箱子贴着墙且没有目标位置时可能导致死局
   - 需要合理规划推箱顺序

## 当前关卡
```
{self.level_data.strip()}
```

## 状态信息
- 玩家位置: 列{player_pos[0]}, 行{player_pos[1]}
- 箱子位置: {boxes}
- 目标位置: {targets}

## 输出格式
请**只返回** JSON 数组格式的动作序列，例如：
["RIGHT", "UP", "LEFT", "LEFT", "DOWN"]

不要包含任何解释文字，只要 JSON 数组。"""
        
        return prompt
    
    def _build_retry_prompt(self, actions: list, error_info: str) -> str:
        """构建重试提示词 - 改进版"""
        env = self._create_fresh_env()
        
        # 执行已有动作，获取当前状态
        for action in actions:
            env.step(action)
        
        state = env._get_state("current")
        current_state = format_game_state(env)
        
        # 检查箱子和目标的匹配情况
        boxes_set = set(tuple(b) for b in state["boxes"])
        targets_set = set(tuple(t) for t in state["targets"])
        boxes_on_target = boxes_set & targets_set
        boxes_off_target = boxes_set - targets_set
        
        prompt = f"""## 上次尝试失败

### 已执行的动作（共 {len(actions)} 步）:
{actions}

### 当前状态：
```
{current_state}
```

### 状态分析：
- 玩家位置: 列{state["player"][0]}, 行{state["player"][1]}
- 箱子已在目标上: {len(boxes_on_target)} 个
- 箱子未在目标上: {len(boxes_off_target)} 个 - 位置: {list(boxes_off_target)}
- 目标位置: {state["targets"]}

### 问题: {error_info}

### 提示
记住推箱子规则：
1. 你只能**推**箱子，不能拉
2. 要把箱子向右推，你需要站在箱子的**左边**
3. 箱子后面必须是空地
4. 注意不要把箱子推到死角

请从**当前状态**继续，给出能够获胜的动作序列。
**只返回 JSON 数组**，不要解释：["UP", "LEFT", "DOWN", ...]"""
        
        return prompt
    
    def plan_with_llm(self, max_attempts: int = 5, verbose: bool = True) -> tuple:
        """
        使用 LLM 规划获胜路径
        
        Args:
            max_attempts: 最大尝试次数（从 3 次增加到 5 次）
            verbose: 是否打印详细信息
            
        Returns:
            tuple: (动作序列, 是否成功)
        """
        all_actions = []
        
        for attempt in range(max_attempts):
            if verbose:
                print(f"\n--- LLM 规划尝试 {attempt + 1}/{max_attempts} ---")
            
            # 构建提示词
            if attempt == 0:
                prompt = self._build_initial_prompt()
            else:
                prompt = self._build_retry_prompt(all_actions, self.last_error)
            
            if verbose:
                print("发送请求到 LLM...")
            
            # 调用 LLM
            try:
                response = call_llm(prompt, self.api_key)
                if verbose:
                    print(f"LLM 回复:\n{response[:500]}..." if len(response) > 500 else f"LLM 回复:\n{response}")
            except Exception as e:
                if verbose:
                    print(f"LLM 调用失败: {e}")
                self.last_error = str(e)
                continue
            
            # 解析动作
            new_actions = parse_actions_from_llm(response)
            if not new_actions:
                if verbose:
                    print("无法从 LLM 回复中解析出动作")
                self.last_error = "无法解析动作序列"
                continue
            
            if verbose:
                print(f"解析出的动作: {new_actions}")
            
            # 在模拟器中验证
            env = self._create_fresh_env()
            
            # 先执行之前的动作
            for action in all_actions:
                env.step(action)
            
            # 执行新动作
            for i, action in enumerate(new_actions):
                state, result = env.step(action)
                
                if result == 'win':
                    all_actions.extend(new_actions[:i+1])
                    if verbose:
                        print(f"成功！总步数: {len(all_actions)}")
                    return all_actions, True
            
            # 没有获胜，记录当前进度
            all_actions.extend(new_actions)
            self.last_error = f"执行了 {len(new_actions)} 步但未获胜，当前总步数 {len(all_actions)}"
            
            if verbose:
                print(f"未获胜，继续尝试... (总步数: {len(all_actions)})")
        
        if verbose:
            print(f"\n达到最大尝试次数 {max_attempts}，规划失败")
        
        return all_actions, False
    
    def plan_step_by_step(self, max_steps: int = 100, verbose: bool = True) -> tuple:
        """
        逐步规划：每次只让 LLM 返回几步，然后根据结果继续
        
        Args:
            max_steps: 最大步数（从 50 步增加到 100 步）
            verbose: 是否打印详细信息
            
        Returns:
            tuple: (动作序列, 是否成功)
        """
        env = self._create_fresh_env()
        all_actions = []
        
        while len(all_actions) < max_steps:
            current_state = format_game_state(env)
            
            prompt = f"""推箱子游戏当前状态：
```
{current_state}
```

游戏规则：@ 是玩家，$ 是箱子，. 是目标，# 是墙，* 是箱子在目标上。
目标：把所有 $ 推到 . 上。

请给出接下来的 5-10 步动作。以 JSON 数组格式返回：["UP", "LEFT", ...]
只返回动作，不要解释。"""
            
            if verbose:
                print(f"\n步数: {len(all_actions)}, 请求 LLM...")
            
            try:
                response = call_llm(prompt, self.api_key)
            except Exception as e:
                if verbose:
                    print(f"LLM 调用失败: {e}")
                continue
            
            actions = parse_actions_from_llm(response)
            if not actions:
                if verbose:
                    print("无法解析动作")
                continue
            
            if verbose:
                print(f"LLM 建议: {actions}")
            
            # 执行动作
            for action in actions:
                state, result = env.step(action)
                all_actions.append(action)
                
                if result == 'win':
                    if verbose:
                        print(f"成功！总步数: {len(all_actions)}")
                    return all_actions, True
                
                if len(all_actions) >= max_steps:
                    break
        
        if verbose:
            print(f"达到最大步数 {max_steps}，未能获胜")
        
        return all_actions, False


# ==================== 主函数 ====================

def main():
    """演示 LLM 规划器"""
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    game_dir = os.path.join(repo_root, "games", "sokoban")
    
    # 选择关卡
    level_name = "level2"
    level_path = os.path.join(game_dir, "levels", f"{level_name}.txt")
    
    if not os.path.exists(level_path):
        print(f"关卡文件不存在: {level_path}")
        return
    
    level_data = load_level(level_path)
    
    print("=" * 60)
    print(f"LLM 规划器 - {level_name}")
    print("=" * 60)
    print(f"\n关卡:\n{level_data}")
    
    # 创建规划器
    planner = LLMPlanner(level_data)
    
    # 方式1: 一次性规划（5 次尝试）
    print("\n" + "=" * 60)
    print("方式1: 一次性 LLM 规划")
    print("=" * 60)
    
    plan, success = planner.plan_with_llm(max_attempts=5, verbose=True)
    
    if success:
        print(f"\n成功！完整路径 ({len(plan)} 步):")
        print(plan)
        
        # 验证
        print("\n验证规划...")
        env = SimulatorEnv(level_data, render=False)
        for action in plan:
            state, result = env.step(action)
        print(f"最终结果: {result}")
        
        # 可视化演示
        print("\n按 Enter 开始可视化演示...")
        input()
        env_vis = SimulatorEnv(level_data, render=True)
        env_vis.replay(plan, delay=0.3)
    else:
        print("\n一次性规划失败，尝试逐步规划...")
        
        # 方式2: 逐步规划（100 步上限）
        print("\n" + "=" * 60)
        print("方式2: 逐步 LLM 规划")
        print("=" * 60)
        
        plan, success = planner.plan_step_by_step(max_steps=100, verbose=True)
        
        if success:
            print(f"\n成功！完整路径 ({len(plan)} 步):")
            print(plan)
            
            # 可视化演示
            print("\n按 Enter 开始可视化演示...")
            input()
            env_vis = SimulatorEnv(level_data, render=True)
            env_vis.replay(plan, delay=0.3)
        else:
            print(f"\n规划失败，已执行 {len(plan)} 步")
            print("\n提示: LLM 对推箱子这类空间推理任务的能力有限")
            print("BFS 等搜索算法更适合这类问题")


if __name__ == "__main__":
    main()
