# simulator/generator.py
#generator.py 将截图与 session meta 发送给 DeepInfra，DeepInfra 返回一个 simulator_code 字符串（env.reset()/env.step() 实现），写入 simulator_env.py。
#请把 DEEPINFRA_API_KEY 设置为环境变量，并把 DEEPINFRA_URL 替换为真实 API 地址

import os
import json
import base64
import requests
from pathlib import Path
import re
#from llm_agent import call_deepinfra_generate
#from llm_agent import parse_actions_from_llm_answer

def load_screenshot(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_prompt(screenshot_b64, level_data, session):
    screenshot_section = ""
    if screenshot_b64:
        screenshot_section = f"""
    这是游戏结束时的截图，可以以此为参考绘制游戏界面:
    {screenshot_b64}
"""
    else:
        screenshot_section = """
    注意：本次没有提供截图。请根据关卡数据与会话记录推断界面与规则，生成可运行的模拟器。
"""

    return f"""
    你现在要用pygame帮我生成一个游戏，我将给你提供游戏截图和关卡数据，以及一些游戏会话记录作为参考。
    请根据这些信息生成完整的游戏代码。需要包含Python类SimulatorEnv，该类需要包含run() 、step(action)、replay(actions) 等方法。
    还需要包含一个main函数来运行这个模拟器。

    这是关卡数据，包含游戏开始时各元素的具体位置:
    {level_data}

    这是游戏的会话记录，包含玩家每次交互的结果:
    {session}
    {screenshot_section}

    仅返回可执行的python代码，不要包含任何解释或注释。
    """

def build_prompt_1(screenshot_b64, level_data, session): 
    #注意我们有两类数据，一类是关卡数据，一类是会话数据。两个数据中位置坐标的含义不同。
    #会话数据中展示的是元素坐标，必须配合图像进行使用。关卡数据只需要和action数据共同使用即可。
    #在实际情况中，应该是只有图像数据和交互坐标数据的。这个问题在推箱子中还不存在，因为关卡数据和交互数据中的位置坐标是相同的。
    return f"""
    你现在要用pygame帮我模拟一个游戏，我将给你提供游戏截图和关卡数据，以及一些游戏会话记录。
    请根据这些信息生成一个 Python 类 SimulatorEnv，需要包含run() 和 step() 等方法。以及一个main函数来运行这个模拟器。

    这是关卡数据，包含游戏开始时各元素的具体位置:
    {level_data}

    这是游戏的会话记录，包含玩家每次交互的结果:
    {session}

    这是游戏结束时的截图，可以以此为参考绘制游戏界面:
    {screenshot_b64}

    仅返回可执行的python代码，不要包含任何解释或注释。
    """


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
        #"Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo", 
        #"meta-llama/Meta-Llama-3-8B-Instruct",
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


def _strip_deepseek_think(text: str) -> str:
    """
    DeepSeek-R1 往往会返回：
      <think>...思考过程...</think> + 真实回答
    这里必须移除 think 部分，避免写入 simulator_env.py。
    """
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


def _extract_code_block(text: str) -> str:
    """
    从 LLM 回复中提取代码：
    - 优先提取第一个 ```python ... ``` 代码块
    - 否则提取第一个 ``` ... ``` 代码块
    - 如果没有 fenced code block，则直接返回文本
    """
    m = re.search(r"```\s*python\s*\n([\s\S]*?)\n```", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    m = re.search(r"```\s*\n([\s\S]*?)\n```", text)
    if m:
        return m.group(1).strip()

    return text.strip()


def _clean_llm_code(raw: str) -> str:
    """
    清洗 LLM 输出，只保留可执行 python 代码：
    - 去掉 <think>...</think>
    - 提取 fenced code block（如果存在）
    - 去掉可能的多余反引号
    """
    no_think = _strip_deepseek_think(raw)
    code = _extract_code_block(no_think)
    return code.strip().strip("`").strip()


def generate_simulator_from_session(
    level_path,
    screenshot_path,
    session_json_path,
    out_path="simulator/simulator_env.py",
):
    with open(session_json_path, "r", encoding="utf-8") as f:
        session = json.load(f)

    with open(level_path, "r", encoding="utf-8") as f:
        level_data = f.read()

    #params = session.get("meta", {})
    screenshot_b64 = ""
    try:
        if screenshot_path and os.path.exists(screenshot_path):
            screenshot_b64 = load_screenshot(screenshot_path)
    except Exception:
        screenshot_b64 = ""

    print("Calling DeepInfra to generate simulator...")
    prompt = build_prompt(screenshot_b64, level_data, session)
    # 避免在控制台打印超长 base64（会刷屏）
    print("[generator] prompt prepared (level+session+image b64)")

    raw = call_deepinfra_generate(prompt)
    code = _clean_llm_code(raw)

    if not code.strip():
        raise RuntimeError("DeepInfra returned empty code after cleaning (think removed?)")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(code)

    print(f"Simulator written to {out_path}")
    return out_path


def _repo_root() -> str:
    # mindstudio/ 位于仓库根目录下
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _game_dir(game_name: str) -> str:
    return os.path.join(_repo_root(), "games", game_name)


def _exp_dir(name: str) -> str:
    return os.path.join(_repo_root(), "experiments", name)


if __name__ == "__main__":
    # 约定：games 下放源程序与采集数据；experiments/<baseline>/<game>_vN 下放产物
    game_dir = _game_dir("sokoban")
    exp_dir = os.path.join(_repo_root(), "experiments", "mindstudio", "sokoban_v1")

    level_path = os.path.join(game_dir, "levels", "level2.txt")
    screenshot_path = os.path.join(game_dir, "sessions", "level2", "last_frame.png")
    session_path = os.path.join(game_dir, "sessions", "level2", "last_session.json")

    out_path = os.path.join(exp_dir, "simulator", "simulator_env.py")
    generate_simulator_from_session(level_path, screenshot_path, session_path, out_path=out_path)


#自动化 swe agent
