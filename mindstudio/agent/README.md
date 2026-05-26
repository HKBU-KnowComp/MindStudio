# MindStudio Agent 配置说明（上下文预算与 WM / Refinement）

本文说明 `AgentRunConfig` 中与 **模型上下文窗口**、**经验 JSON 截断**、**熵选步数（refinement / eval）** 相关的字段，以及 `context_budgets.py` 的推导逻辑与 CLI 映射。

---

## 1. 设计目标

- 用 **`llm_context_window_tokens`** 作为主旋钮（可缩小以模拟窄窗口），自动推导 **`dynamic_records` 嵌入 LLM 的字符上限**，避免手写 `45000 / 30000` 等与模型不符的常量。
- **`induce_rules`、`generate_wm_exp`、`generate_wm_all` 三部分对 `dynamic_records` 使用同一 `max_chars`**（经验段等长）。
- **`refinement` 熵选池、`refinement_lookahead` prompt 条目上限、流水线末尾 eval 熵选子集** 默认与推导出的预算联动，不再写死 `48`。若需要固定步数可显式设 `refinement_entropy_budget`。

---

## 2. `context_budgets.py`（推导入口）

| 函数 | 作用 |
|------|------|
| `resolve_wm_experience_json_max_chars(cfg)` | `_serialize_with_budget` 裁剪 `dynamic_records` 时使用的字符上限 |
| `resolve_entropy_row_budget(cfg, n_transitions)` | refinement 池、末尾 `eval_split` 等与「高信息量行数」相关的 budget |
| `resolve_refinement_lookahead_prompt_max_steps(cfg, n_transitions)` | refine prompt 里 lookahead 分歧块最多写多少个时间步；未显式配置时等于 `resolve_entropy_row_budget` |

### 经验 JSON 上限（无显式覆盖时）

1. `usable_tokens = max(4096, llm_context_window_tokens - llm_reserved_output_tokens - llm_prompt_fixed_overhead_tokens)`
2. `wm_experience_json_max_chars = max(8000, int(usable_tokens * llm_chars_per_token_estimate * wm_experience_input_token_fraction))`

若 `wm_experience_json_max_chars` 配置了正整数，则 **直接使用该值**，跳过上述换算。

### 熵选步数（无显式 `refinement_entropy_budget` 时）

1. `mc = resolve_wm_experience_json_max_chars(cfg)`
2. `derived = mc / entropy_row_budget_chars_per_row_estimate`（默认每条动态行约 `550` 字符）
3. `entropy_row_budget = min(n_transitions, max(32, int(derived)))`

若配置了 `refinement_entropy_budget > 0`，则为 `min(n_transitions, max(8, 该值))`。

---

## 3. `AgentRunConfig` 字段一览

### 3.1 上下文与经验 JSON

| 字段 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `llm_context_window_tokens` | `int` | `128000` | 假定模型上下文长度（token），调小可作「同模型、窄窗口」对比实验 |
| `llm_reserved_output_tokens` | `int` | `32768` | 为生成回答预留的 token，从可用输入中扣除 |
| `llm_prompt_fixed_overhead_tokens` | `int` | `8192` | 模板、指令等非 JSON 部分的保守估计 |
| `llm_chars_per_token_estimate` | `float` | `3.0` | token→字符的粗换算（中英文/JSON 混合下仅近似） |
| `wm_experience_input_token_fraction` | `float` | `0.40` | 可用输入 token 折合字符后，分给「整块经验 JSON（含 static_seed）」的比例 |
| `wm_experience_json_max_chars` | `Optional[int]` | `None` | 非空则 **强制** 经验序列化上限（字符），忽略上面的推导 |

### 3.2 Refinement / Lookahead / 熵选

| 字段 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `refinement_entropy_budget` | `Optional[int]` | `None` | `None` 时按上下文自动推导；设为正值则固定熵选步数上限 |
| `refinement_lookahead_prompt_max_steps` | `Optional[int]` | `None` | `None` 时与 `resolve_entropy_row_budget` 一致；可单独收窄 lookahead 写入条数 |
| `entropy_row_budget_chars_per_row_estimate` | `float` | `550.0` | 仅自动推导熵选步数时使用 |
| `refinement_use_lookahead_divergence` | `bool` | `True` | Montezuma 下是否用 REAL vs WM lookahead 细化诊断步 |
| `refinement_lookahead_horizon` | `int` | `8` | K 帧 lookahead，与 planner §3 / `fire_commit_chain_len` 语义对齐 |
| `refinement_lookahead_min_l2_gap` | `float` | `14.0` | 优先列出「分差大」时刻的像素阈值（px） |
| `refinement_save_lookahead_visuals` | `bool` | `True` | 是否落盘 REAL/WM 配对 PNG |
| `refinement_montezuma_seed` | `int` | `0` | ALE 重放 seed，**应与采集 session 一致**，否则分叉表对不齐 |
| `refinement_noop_action` | `str` | `"NOOP"` | K 帧微序列里填缝动作名 |

### 3.3 Prompt 与物理参数块

| 字段 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `use_physics_spec` | `bool` | `False` | 是否注入 transition 物理统计块 |
| `prompt_language` | `str` | **`en`** | `en`→`mindstudio/prompts-en`，`zh`→`mindstudio/prompts`（与物理块语言一致） |

其余字段（`eval_prefix_steps`、`run_wm_patch` 等）见 `schemas.py` 内注释。

---

## 4. 运行时可观测日志

在一次 `MindStudioAgent.run` 装入轨迹后，会向 `trace.jsonl` 写入 **`context_budget_resolve`**，包含解析后的：

- `wm_experience_json_max_chars`
- `entropy_row_budget`
- `refinement_lookahead_prompt_max_steps_resolved`
- `llm_context_window_tokens`

`rules_input` / `exp_payload` / `all_payload` 事件中会附带 **`wm_experience_json_max_chars`** 与 `used_rows`。`eval_split` 中会记录 **`entropy_row_budget`**。

---

## 5. CLI 映射（`scripts/run_mindstudio_montezumarevenge.py`）

| CLI 参数 | 对应 Config 字段 |
|----------|------------------|
| `--llm-context-tokens` | `llm_context_window_tokens` |
| `--llm-reserved-output-tokens` | `llm_reserved_output_tokens` |
| `--wm-experience-max-chars` | `wm_experience_json_max_chars` |
| `--entropy-row-budget` | `refinement_entropy_budget` |
| `--prompt-language` | `prompt_language`（默认 **`en`**，中文用 `zh`） |

未传的字段使用 `AgentRunConfig` 默认值；熵选与 lookahead 条目在 `refinement_entropy_budget` 为空时仍由 `context_budgets` 推导。

---

## 6. 注意：`generate_wm_all` 的总输入更长

经验段 **`experiences_json` 与 exp 分支同上限**，但 **`generate_wm_all`** 的同一条 prompt 还包含 **`static_json`、`rules_json`**（及可选 physics 块）。总 token 仍可能逼近或超过真实模型上限；若出现这种情况，可适当：

- 降低 `wm_experience_input_token_fraction`，或  
- 显式设定更小的 `wm_experience_json_max_chars`，或  
- 提高 `llm_reserved_output_tokens` 的预估（若在长代码生成时被截断）。

---

## 7. 相关文件

| 路径 | 内容 |
|------|------|
| `mindstudio/agent/schemas.py` | `AgentRunConfig` 字段定义 |
| `mindstudio/agent/context_budgets.py` | `resolve_*` 推导实现 |
| `mindstudio/agent/mindstudio_agent.py` | `_serialize_with_budget`、`generate_world_models`、refinement、eval_split |
| `mindstudio/agent/refinement_lookahead.py` | Montezuma lookahead，`prepare_refinement_eval_indices` 使用上述预算 |
| `scripts/run_mindstudio_montezumarevenge.py` | 常用 CLI 覆盖项 |
| `scripts/run_mindstudio_singlestep_eval_only.py` | 从既有 run 的 `trace.jsonl` → `run_start.config` 读配置，熵选步数与主流程对齐 |
