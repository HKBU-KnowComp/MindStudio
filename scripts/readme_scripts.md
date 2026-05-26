## 脚本与运行说明（存档点9）

本文件说明 `存档点9/scripts/` 下的统一采集、统一 baseline 入口（WorldCoder / MindStudio / PoEWorld），以及新增游戏（含 OCAtari/Atari 游戏）的用法与约定。

### 0. 推荐先做的两步（Windows）

```bat
chcp 65001
cd /d E:\Users_new\Users\administrator\Desktop\WM\存档点9
```

说明：
- **`chcp 65001`**：避免中文路径在某些终端中变成 `?` 导致脚本找不到文件。
- 后续所有 `python scripts\...` 命令都建议在 `存档点9` 目录下执行。

---

### 1. 目录约定（统一结构）

- **游戏代码与数据**：`games/<game_id>/...`
- **基线方法代码**：`baselines/<method>/...`
- **实验产物**：`experiments/<method>/<game>_<level>_<version>/...`

统一数据集（跨游戏一致）：
- `games/<game_id>/datasets/wm_session_v1/<level_id>/last_session.json`

说明：
- Atari/OCAtari 游戏没有关卡文件概念，所以统一用 `level_id=default`。

---

### 2. 统一游戏接口（供采集器/runner 复用）

统一接口定义在：
- `games/core/interface.py`：`GameEnv`（reset/step/get_state/set_state/render/close）
- `games/registry.py`：注册表 + `make(game_id, **kwargs)` 创建环境

新增游戏时：
- 在 `games/<game_id>/env.py` 实现 `GameEnv`
- 文件末尾 `register(<game_id>, <EnvClass>)`
- 在 `games/registry.py` 的 `_auto_import_games()` 确保能 import 到该 env

---

### 3. 统一采集脚本（跨游戏）

脚本：
- `scripts/collect_sessions.py`

用法示例：

```bat
python scripts\collect_sessions.py --game gridworld --levels level1 --steps 200
python scripts\collect_sessions.py --game coinworld --levels level1 --steps 200
```

输出：
- `games/<game>/datasets/wm_session_v1/<level>/session_*.json`
- `games/<game>/datasets/wm_session_v1/<level>/last_session.json`

#### 3.1 Sokoban 采集（保留旧格式 + 额外写统一格式）

脚本：
- `scripts/collect_sokoban_sessions.py`

说明：
- 该脚本仍会写入旧目录（random_sessions/llm_sessions 等）。
- 同时会额外写入统一数据：`games/sokoban/datasets/wm_session_v1/<level>/...`

---

### 4. WorldCoder 统一 runner（按游戏区分脚本名）

命名约定：
- `scripts/run_worldcoder_<game_id>.py`

已提供（部分）：
- `run_worldcoder_sokoban.py`
- `run_worldcoder_gridworld.py`
- `run_worldcoder_coinworld.py`
- `run_worldcoder_pong.py`
- `run_worldcoder_pongalt.py`
- `run_worldcoder_montezumarevenge.py`
- `run_worldcoder_montezumarevengealt.py`

通用参数：
- `--level <level_id>`（Atari 用 `default`）
- `--sessions-dir <path>`（默认读 `datasets/wm_session_v1`）
- `--dry-run`：只检查“读取 session -> 构造 experiences”，不调用 LLM
- `--budget/--version/--save`：同现有 sokoban runner 风格

示例（不调 LLM）：

```bat
python scripts\run_worldcoder_gridworld.py --level level1 --dry-run
python scripts\run_worldcoder_coinworld.py --level level1 --dry-run
python scripts\run_worldcoder_pong.py --level default --dry-run
python scripts\run_worldcoder_pongalt.py --level default --dry-run
```

---

### 5. MindStudio runner（按游戏区分脚本名）

命名约定：
- `scripts/run_mindstudio_<game_id>.py`

已提供（部分）：
- `run_mindstudio_sokoban.py`
- `run_mindstudio_gridworld.py`
- `run_mindstudio_coinworld.py`

说明：
- `mindstudio/generator.py` 已支持**无截图模式**（grid/coin 没有 last_frame.png 也可生成）。
- 目前 Atari/OCAtari 的 mindstudio runner 未统一补齐；如需要，可按现有脚本模板新增 `run_mindstudio_pong.py` 等。

#### 5.1 `--agent` 运行后在做啥、分数在哪看

执行 `python scripts\run_mindstudio_sokoban.py --agent --data-source random --level level2` 等命令后，agent 会依次做：

1. **collect**：从你指定的 session JSON 加载 transitions（经验）。
2. **induce static / induce rules**：用 LLM 从经验归纳静态地图与动态规则。
3. **decide_ready**：判断是否可进入生成阶段。
4. **generate**：生成 3 个分支的世界模型代码（exp_only / static_rules / all）。
5. **patch**：对每个分支做一次 LLM 修补。
6. **evaluate + select**：对候选打分并选出最佳分支，写入 `selection.json` 和 `artifacts/wm/selected.py`。

**分数与结果查看方式：**

- **终端**：跑完后会打印 `[mindstudio-agent] result:`，其中包含 `scores`（各分支的 image_score、data_score、total_score）和 `run_dir`（本次运行的目录）。
- **落盘文件**（推荐）：
  - 分数与选中分支：`experiments/mindstudio/sokoban_<version>/runs/<run_id>/data/selection.json`  
    其中 `run_id` 形如 `20260224_143052_abc12345`（时间 + 短 hash），每次 `--agent` 一次会新建一个 run。
  - 选中后的世界模型代码：`experiments/mindstudio/sokoban_<version>/runs/<run_id>/artifacts/wm/selected.py`
  - 完整流水日志：`experiments/mindstudio/sokoban_<version>/runs/<run_id>/trace.jsonl`

当前评估为占位实现（image/data 分数多为 0），选分支策略是“无分数时优先 ALL 分支”；后续可在此处接入真实评估逻辑。

---

### 6. PoEWorld baseline（轻量复现版）与 runner

baseline 位置：
- `baselines/poeworld/poeworld.py`

核心思想：
- 把 transition 拆成多个专家 `expert_<name>(state, action)->partial`，再组合成 `transition`。

命名约定：
- `scripts/run_poeworld_<game_id>.py`

已提供（部分）：
- `run_poeworld_sokoban.py`
- `run_poeworld_gridworld.py`
- `run_poeworld_coinworld.py`
- `run_poeworld_pong.py`
- `run_poeworld_pongalt.py`
- `run_poeworld_montezumarevenge.py`
- `run_poeworld_montezumarevengealt.py`

通用参数：
- `--level <level_id>`（Atari 用 `default`）
- `--sessions-dir <path>`（默认读 `datasets/wm_session_v1`）
- `--dry-run`：只检查读取与样本构造，不调 LLM

---

### 7. Atari/OCAtari 游戏（Pong/MontezumaRevenge + Alt）

新增的 game_id：
- `pong`
- `pongalt`（PoE-World 定义的多实例任务）
- `montezumarevenge`
- `montezumarevengealt`（PoE-World 定义的多实例任务）

这些环境底层依赖 OCAtari（位于 `WM/poe/poe-world/OC_Atari/ocatari`），需要你安装依赖后才能采集：

```bat
pip install gymnasium
pip install "gymnasium[atari,accept-rom-license]" ale-py
pip install opencv-python termcolor
REM 如需 human 渲染：
pip install pygame
```

#### 7.1 可配置终止条件（termination_mode）

在以下 env 中已加入 `termination_mode` 参数：
- `games/pong/env.py`
- `games/montezumarevenge/env.py`
- `games/pongalt/env.py`
- `games/montezumarevengealt/env.py`

取值：
- `termination_mode="gym"`（默认）：使用 OCAtari/gymnasium 返回的 terminated/truncated
- `termination_mode="poeworld"`：尽量对齐 poe-world 的 RAM 规则（读不到 RAM 时会回退到 gym）

每一步 `info` 会包含：
- `termination_mode`
- `gym_terminated`, `gym_truncated`
- `poe_terminated`（True/False/None）

> 备注：`collect_sessions.py` 当前默认不会传 `termination_mode`。如果你需要用 poe-world 终止口径采集数据，建议给采集器加一个参数并透传到 `make(game_id, termination_mode=...)`。

