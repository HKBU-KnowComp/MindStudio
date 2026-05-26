### 前置准备

**系统与依赖**  
- Python 3.8+ 安装并可用。  
- 推荐在虚拟环境中运行。  
- 需要的 Python 包：`pygame opencv-python requests scipy numpy`。  
- 设置 DeepInfra 权限环境变量：`DEEPINFRA_API_KEY` 和 `DEEPINFRA_SIM_URL` / `DEEPINFRA_LLM_URL`（你已有权限，按实际端点填入）。

**快速安装命令**
```bash
python -m venv venv
source venv/bin/activate      # macOS / Linux
# venv\Scripts\activate       # Windows PowerShell
pip install --upgrade pip
pip install pygame opencv-python requests scipy numpy
```

---

### 第一步 运行游戏并采集会话数据

**目的**  
启动 `game/main.py` 玩一局，程序会导出交互日志和截图，供后续生成模拟器使用。

**运行命令**
```bash
python game/main.py
```

**运行后你会得到**  
- `sessions/last_session.json` 包含逐帧日志（step, action, player, boxes, targets, events）。  
- `sessions/last_frame.png` 为最后一帧截图。  

**注意**  
- 玩一局时尽量做几种典型动作（推动、卡位、胜利），以便生成器能看到多样交互。  
- 如果想多条轨迹，多运行几次并保存不同文件名（手动复制或修改 logger 导出路径）。

---

### 第二步 生成模拟器代码

**目的**  
把截图和会话 meta 发给 DeepInfra，生成 `simulator/simulator_env.py`（包含 `SimulatorEnv` 类）。

**运行命令**
```bash
python simulator/generator.py
# 或显式调用函数
python -c "from simulator.generator import generate_simulator_from_session; generate_simulator_from_session('game/sessions/last_frame.png','game/sessions/last_session.json')"
```

**成功后你会得到**  
- `simulator/simulator_env.py` 文件（DeepInfra 返回的代码）。  

**安全检查**  
在导入并运行之前，**务必打开并审查** `simulator/simulator_env.py`，确认没有不安全或不必要的外部调用。建议在容器或受限环境中首次执行。

---

### 第三步 本地 smoke test 验证模拟器

**目的**  
确认生成的模拟器实现了 `reset()` 和 `step(action)`，并返回兼容的 state。

**测试脚本**
```python
#在simulator文件中添加main函数，如simulator_env_2_2中
def main():
    level = [
        "#######",
        "#     #",
        "#.$ @ #",
        "#  .  #",
        "#######"
    ]

    actions = ["LEFT", "LEFT"]

    env = SimulatorEnv(level)
    #env.run(actions)

    print(env.step("LEFT"))
if __name__ == "__main__":
    main()
#输出：{'event': 'countinue', 'player': (3, 2), 'boxes': [(2, 2)]}

#或者simulator_env_4中
def main():
    env = SimulatorEnv()
    #env.run()
    replay_events, result = env.replay(["UP"," UP", "LEFT", "DOWN", "RIGHT", "RIGHT", "DOWN", "LEFT", "UP"])
    
    print(f"replay_events:{replay_events}")
    print(f"result:{result}")

if __name__ == "__main__":
    main()
#输出：这里是一个游戏未完成的示例
"""
replay_events:[({'step': 0, 'action': '', 'player': [2, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 1, 'action': '', 'player': [2, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 2, 'action': '', 'player': [1, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 2, 'action': '', 'player': [1, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 3, 'action': '', 'player': [2, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 4, 'action': '', 'player': [3, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 4, 'action': '', 'player': [3, 5], 
'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 5, 'action': '', 'player': [2, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue'), ({'step': 5, 'action': '', 'player': [2, 5], 'boxes': [[3, 2], [9, 2], [3, 3]], 'targets': [[2, 2], [10, 2], [9, 3]], 'events': 'continue'}, 'continue')]
result:continue
"""
```

**期望结果**  
- `replay_events` 打印包含 `player`, `boxes`, `targets` 等字段。  
- `step` 返回执行该action之后的event。  

---

### 第四步 在模拟器中用 LLM 生成并验证动作序列

**目的**  
用 `llm_agent.py` 向 DeepInfra LLM 请求动作计划，在模拟器中先验证计划是否可行，再在真实游戏中复用。

**运行命令**
```bash
# 仅供参考 具体请看llm_agent主函数
python -c "from llm_agent import plan_with_llm; from simulator.simulator_env_2_2 import SimulatorEnv; sim=SimulatorEnv({'rows':15,'cols':20}); print(plan_with_llm(sim, horizon=12))"
```

**验证计划**
- 在模拟器中回放 LLM 返回的动作序列，检查是否导致胜利或死锁。  
- 仅把在模拟器中通过的高置信度序列回放到真实游戏。

**回放到真实游戏**  
- 将动作序列逐步调用 `SokobanGame.step(action)` 或在真实运行时注入按键（小心同步与时序）。

---

### 第五步 离线拟合与评估

**目的**  
用 `trainer.py` 对生成的模拟器做离线拟合（若需要），并用 `evaluator.py` 计算三项指标。

**示例流程**
```bash
# 1. 生成 trainer 实例并拟合（示例脚本）
python - <<'PY'
from trainer import Trainer, load_session
from simulator.simulator_env import SimulatorEnv
sess = load_session("game/sessions/last_session.json")
# 构造初始 params 或从 sess['meta'] 读取
params = {"rows": sess['meta']['rows'], "cols": sess['meta']['cols'], "boxes": [], "targets": []}
sim = SimulatorEnv(params)
t = Trainer(sim, sess['steps'])
best, score = t.fit_offline_random_search({'rows':[15],'cols':[20]}, iters=100)
print("best params", best, "score", score)
PY

# 2. 评估
python - <<'PY'
from simulator.simulator_env import SimulatorEnv
from evaluator import static_alignment, rule_accuracy, overall_fidelity
# load sim and logs, then call evaluator functions
PY
```

**输出文件与指标**  
- `evaluator` 会返回 **Static Alignment**, **Rule Accuracy**, **Overall Fidelity**。  
- 根据指标调整视觉检测、损失权重或 LLM prompt。

---

### 常见问题与调试建议

**DeepInfra 接口调试**  
- 第一次调用后打印完整响应 JSON，确认 `simulator_code` 或 `choices` 等字段位置，然后修改 `simulator/generator.py` 与 `llm_agent.py` 的解析逻辑。  
- 若返回代码未包含 `SimulatorEnv`，联系 DeepInfra 或调整 prompt/参数。

**模拟器行为与真实游戏不一致**  
- 检查时间语义：日志中 `player` 是动作前还是动作后的位置，确保模拟器 `step` 的更新顺序一致。  
- 把损失函数扩展为同时比较 `player`, `boxes`, `targets`, `events`，优先拟合事件触发逻辑。  

**安全与审计**  
- 生成的 `simulator_env.py` 必须审查后再运行。建议在容器或受限虚拟环境中执行首次测试。

---

### 下一步建议

- 先按上面顺序完成一次端到端流程（运行游戏 → 生成模拟器 → smoke test → LLM 计划 → 在模拟器验证）。  
- 把 DeepInfra 的一次真实响应（去敏感字段）贴给我，我会帮你把解析器改成“开箱即用”的版本并给出更精确的 prompt。  
- 如果你希望，我可以把常用命令写成 `scripts/run_demo.sh` 和 `scripts/debug_deepinfra.py`，一键化流程。

如果你现在在本地，我可以把你下一步要运行的具体命令列成一条清单（例如你想先生成模拟器还是先运行游戏），我会把对应命令和预期输出精确列出。你想先做哪一步。