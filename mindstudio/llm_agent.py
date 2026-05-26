# llm_agent.py
import os, requests, json, time
import openai
import json
import ast
import sys

# simulator 位于 experiments/mindstudio_sokoban/simulator
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXP_DIR = os.environ.get("MINDSTUDIO_EXP_DIR") or os.path.join(_REPO_ROOT, "experiments", "mindstudio_sokoban")
sys.path.insert(0, _EXP_DIR)
from simulator.simulator_env_2_2 import SimulatorEnv


def call_deepinfra_generate(prompt):
    from openai import OpenAI

    api_key = os.environ.get("DEEPINFRA_API_KEY")
    if not api_key:
        raise RuntimeError("Please set DEEPINFRA_API_KEY before calling DeepInfra.")

    openai = OpenAI(
        api_key=api_key,
        base_url="https://api.deepinfra.com/v1/openai",
    )

    stream = False # or False 如果设置为true 则逐token生成

    chat_completion = openai.chat.completions.create(
        model="deepseek-ai/DeepSeek-R1-0528-Turbo",
        messages=[{"role": "user", "content": prompt}],
        stream=stream,
    )

    if stream:
        for event in chat_completion:
            if event.choices[0].finish_reason:
                print(event.choices[0].finish_reason,
                    event.usage['prompt_tokens'],
                    event.usage['completion_tokens'])
            else:
                print(event.choices[0].delta.content)
    else:
        print(chat_completion.choices[0].message.content)
        print(chat_completion.usage.prompt_tokens, chat_completion.usage.completion_tokens)

    return chat_completion.choices[0].message.content

def build_base_prompt(level, extra_feedback=None):
    prompt = f"""You are a Sokoban planner.
Given this level: {level}
@ is the player, $ is box, . is target, # is wall, ' ' is free space.

Your task:
Propose a action sequence that moves the boxs to all the targets.
- You can move using 4 actions: 'UP','DOWN','LEFT','RIGHT'.

Output:
Return ONLY a JSON list of actions, e.g. ["UP","LEFT","LEFT","DOWN"].
Do NOT add explanations, comments, or extra text.
"""
    if extra_feedback:
        prompt += f"\nPrevious attempt failed. Here is feedback:\n{extra_feedback}\nPlease propose a better plan.\n"
    return prompt


def parse_actions_from_llm_answer(ans: str):
    # 去掉 <think> 段
    if "</think>" in ans:
        ans = ans.split("</think>")[-1].strip()

    # 先尝试当成 JSON / Python list 解析
    try:
        actions = json.loads(ans)
        if isinstance(actions, list):
            return actions
    except Exception:
        pass

    try:
        actions = ast.literal_eval(ans)
        if isinstance(actions, list):
            return actions
    except Exception:
        pass

    # fallback：从文本中提取合法 token
    tokens = ans.replace(",", " ").replace("[", " ").replace("]", " ").split()
    actions = [t.upper() for t in tokens if t.upper() in ("UP", "DOWN", "LEFT", "RIGHT")]
    return actions


def run_plan_in_simulator(level, actions):
    env = SimulatorEnv(level)
    results = env.run(actions)  # 假设返回的是一个 step 列表，每个元素是 dict
    last = results[-1]
    return last, results

def load_level(path):
    with open(path, 'r', encoding='utf-8') as f:
        lines = [l.rstrip('\n') for l in f]
    grid = [list(line) for line in lines]
    print(grid)
    return grid

def plan_with_llm_loop(level_path, max_rounds=2, max_steps=20):
    """
    循环：
    1. 用当前 level + 失败反馈构造 prompt
    2. LLM 生成动作序列
    3. 在模拟器中执行
    4. 如果 win → 返回动作序列
       否则 → 构造反馈，进入下一轮
    """
    level = load_level(level_path)    
    
    feedback = None

    for round_idx in range(max_rounds):
        print(f"\n=== LLM Planning Round {round_idx+1} ===")

        prompt = build_base_prompt(level, extra_feedback=feedback)
        print("Prompt:\n", prompt)

        ans = call_deepinfra_generate(prompt)
        print("LLM raw answer:", ans)

        actions = parse_actions_from_llm_answer(ans)
        print("Parsed actions:", actions)

        if not actions:
            feedback = "The model did not return any valid actions."
            continue

        last, results = run_plan_in_simulator(level, actions)
        print("Simulator last result:", last)

        if last.get("event") == "win":
            print("LLM successfully solved the level!")
            return actions, results

        # 构造反馈：失败原因 + 最终状态

        feedback = f"""
        Previous plan failed.
        Final state: last
        Previous actions tried: {actions}
        Previous sessions: {results}
        """

    print("LLM failed to solve the level within max_rounds.")
    return None, None


if __name__ == "__main__":
    game_dir = os.path.join(_REPO_ROOT, "games", "sokoban")
    LEVEL_PATH = os.path.join(game_dir, "levels", "level2.txt")

    actions, results = plan_with_llm_loop(LEVEL_PATH, max_rounds=8, max_steps=20)
    print("Planned actions:", actions)
    
    #actions = ['LEFT', 'LEFT']
    if actions:
        print("Final action sequence:", actions)
        # 真实游戏源程序位于 games/sokoban/game
        sys.path.insert(0, game_dir)
        from game.main import SokobanGame
        g = SokobanGame(LEVEL_PATH)
        g.replay(actions)

