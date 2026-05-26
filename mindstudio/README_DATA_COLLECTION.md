# 数据收集说明

本目录包含用于收集游戏数据的脚本。

## 收集随机数据

使用 `collect_random_data.py` 脚本收集随机动作序列的数据。

### 基本用法

```bash
# 收集sokoban的所有关卡的随机数据，每个关卡10个session
python mindstudio/collect_random_data.py --game sokoban --levels all --num-sessions 10

# 收集coinworld的level1，20个session，每个session最多200步
python mindstudio/collect_random_data.py --game coinworld --levels level1 --num-sessions 20 --steps 200

# 收集多个游戏的随机数据
python mindstudio/collect_random_data.py --game sokoban,coinworld,echorunner --levels all --num-sessions 5
```

### 参数说明

- `--game`: 游戏ID，如 `sokoban`、`coinworld`、`echorunner`，或用逗号分隔多个游戏
- `--levels`: 关卡ID，逗号分隔或 `all` 表示所有关卡
- `--num-sessions`: 每个关卡收集的session数量（默认10）
- `--steps`: 每个session的最大步数（默认200）
- `--seed`: 随机种子（默认0）
- `--dataset`: 数据集文件夹名称，保存到 `games/<game>/datasets/<dataset>/`（默认 `random_data`）
- `--save-images`: 保存帧图像（首帧和末帧）
- `--render`: 显示游戏窗口（human模式）

### 数据保存位置

数据保存到：`games/<game>/datasets/random_data/<level_id>/`

每个session包含：
- `session_YYYYmmdd_HHMMSS_XXX.json`: session数据文件
- `last_session.json`: 最后一个session的副本
- `session_YYYYmmdd_HHMMSS_XXX_frame_0.png`: 首帧图像（如果启用 `--save-images`）
- `session_YYYYmmdd_HHMMSS_XXX_frame_N.png`: 末帧图像（如果启用 `--save-images`）

### 依赖要求

某些游戏可能需要额外的依赖：

- **sokoban**: 需要 `pygame`
  ```bash
  pip install pygame
  ```

- **保存图像**: 需要 `Pillow`
  ```bash
  pip install Pillow
  ```

### 数据格式

每个session JSON文件包含：
- `schema`: 数据模式版本
- `game`: 游戏ID
- `level_id`: 关卡ID
- `seed`: 随机种子
- `init_state`: 初始状态
- `steps`: 状态转移列表，每个包含：
  - `t`: 时间步
  - `action`: 动作
  - `state`: 当前状态
  - `next_state`: 下一状态
  - `reward`: 奖励
  - `terminated`: 是否终止
  - `truncated`: 是否截断
  - `events`: 事件列表
  - `info`: 额外信息

### 示例

```bash
# 快速测试：收集sokoban level1的2个session，每个50步
python mindstudio/collect_random_data.py --game sokoban --levels level1 --num-sessions 2 --steps 50

# 完整收集：收集所有游戏的随机数据，每个关卡20个session
python mindstudio/collect_random_data.py --game sokoban,coinworld,echorunner --levels all --num-sessions 20 --steps 200 --save-images
```

## 后续计划

1. ✅ 随机数据收集（已完成）
2. ⏳ 预定义动作序列数据收集（待实现）
3. ⏳ LLM驱动动作序列数据收集（待实现）
