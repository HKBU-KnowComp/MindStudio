from __future__ import annotations

from dataclasses import dataclass, asdict, field
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple


Action = str  # 统一：动作用字符串表示（如 "UP"/"DOWN"/"LEFT"/"RIGHT"）

# 与 AgentRunConfig.deepinfra_model 默认值保持一致（供 CLI 等复用）
DEFAULT_DEEPINFRA_MODEL = "deepseek-ai/DeepSeek-R1-0528-Turbo"


@dataclass(frozen=True)
class ImageRef:
    """
    统一的图像引用结构：支持索引与回溯。

    - `uri`：可以是本地路径（相对 run_dir）或其它 scheme
    - `sha256`：可选，用于校验与去重
    - `frame_id`：可选，便于对齐序列
    """

    uri: str
    sha256: Optional[str] = None
    frame_id: Optional[str] = None


@dataclass
class State:
    """
    统一状态表示（尽量与 games 下真实日志对齐）：

    Sokoban 示例字段：
    - player: [x, y]
    - boxes: [[x, y], ...]
    - targets: [[x, y], ...]

    其它游戏可扩展 elements / meta。
    """

    player: Optional[List[int]] = None
    boxes: List[List[int]] = field(default_factory=list)
    targets: List[List[int]] = field(default_factory=list)

    # 可扩展字段（例如：ladder/rope/key/door 等对象）
    elements: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    # 与该 state 对应的图像（可为空）
    image: Optional[ImageRef] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Transition:
    """
    统一经验三元组：{state, action, next_state}，并可挂载对应图像索引。
    """

    state: State
    action: Action
    next_state: State

    # 可选：奖励/事件/终止
    event: Optional[str] = None
    done: Optional[bool] = None
    reward: Optional[float] = None

    # 可选：原始记录索引（便于回溯到 sessions）
    source: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "action": self.action,
            "next_state": self.next_state.to_dict(),
            "event": self.event,
            "done": self.done,
            "reward": self.reward,
            "source": self.source,
        }


@dataclass
class StaticMap:
    """
    静态位置数据：如 {梯子1: (x,y), 梯子2: (x,y)}。
    统一用 dict[str, Any] 存储，坐标建议用 [x, y] 或 {x,y}。
    """

    items: Dict[str, Any]
    prompt_id: str
    version: str


@dataclass
class DynamicRules:
    """
    动态规则集合：以自然语言/半结构化描述为主。
    """

    rules: List[str]
    prompt_id: str
    version: str


class WorldModelBranch(str, Enum):
    EXP_ONLY = "generate_wm_exp"
    STATIC_RULES = "generate_wm_static_rules"
    ALL = "generate_wm_all"
    EXP_DIRECT = "generate_wm_exp_direct"
    ALL_DIRECT = "generate_wm_all_direct"


@dataclass
class WorldModelCandidate:
    """
    一个候选世界模型（一个分支的产物）。
    `code`：以 python 代码字符串为主（可执行/可补强）
    """

    branch: WorldModelBranch
    code: str
    prompt_id: str
    version: str
    artifacts: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentRunConfig:
    """
    一次 Agent 运行的配置。
    """

    game: str
    level: str
    exp_dir: str  # experiments/<baseline>/<game>_vN
    run_id: str

    # LLM 配置
    deepinfra_model: str = DEFAULT_DEEPINFRA_MODEL
    deepinfra_base_url: str = "https://api.deepinfra.com/v1/openai"
    deepinfra_api_key_env: str = "DEEPINFRA_API_KEY"
    deepinfra_timeout: int = 300
    deepinfra_temperature: float = 0.0
    deepinfra_top_p: float = 1.0

    # 模型上下文与经验 JSON 上限（rules / generate_wm_exp / generate_wm_all 的 dynamic_records 共用同一 max_chars）
    llm_context_window_tokens: int = 128_000
    llm_reserved_output_tokens: int = 32_768
    llm_prompt_fixed_overhead_tokens: int = 8_192
    llm_chars_per_token_estimate: float = 3.0
    wm_experience_input_token_fraction: float = 0.40
    wm_experience_json_max_chars: Optional[int] = None
    # compact：changed_objects + 熵选（默认）；full：逐步完整 state/action/next_state 连续前缀
    wm_experience_format: str = "compact"

    # 行为配置
    max_collect_steps: int = 50
    decide_ready_every: int = 20

    # 允许 dry-run（不真正调用 LLM）
    dry_run: bool = False
    resume: bool = False

    # 可选：由脚本指定 session/json 与帧图像路径（不指定则用默认 games/.../sessions/<level>/last_session.json）
    session_path: Optional[str] = None
    frame_path: Optional[str] = None

    # World model：默认 exp + all；关闭 all 则只跑 exp（不证明显式 rules/static 分支）
    generate_wm_all_branch: bool = True
    # 可选：额外 generate_wm_static_rules 分支
    generate_wm_static_rules_branch: bool = False
    # patch / refinement 默认关闭（无 patch 时 LLM 代码需自带 init_state/step 等才可评估）
    run_wm_patch: bool = False
    run_wm_refinement: bool = False
    # 一次性合成带 planning API 的 WM（patch prompt 并入 generate_wm prompt；通常配合 run_wm_patch=False）
    wm_direct_patch_synthesis: bool = False
    # ablation：从已有 run 复制 transitions/static/rules 等，保证与 baseline 同一数据
    bootstrap_from_run: Optional[str] = None
    # refinement：Montezuma 下按熵选帧 + REAL/WM K 帧 lookahead 分叉差异优先（并落盘配对 PNG）
    # None 时由 context_budgets.resolve_* 按上下文与 wm 经验预算自动推导
    refinement_entropy_budget: Optional[int] = None
    refinement_use_lookahead_divergence: bool = True
    refinement_lookahead_horizon: int = 8  # FIRE 预览族 K；与 planner --fire-commit-chain-len 语义一致
    refinement_lookahead_min_l2_gap: float = 14.0  # px；用于在熵池中优先挑出「多分岔差异大」的时刻
    refinement_lookahead_prompt_max_steps: Optional[int] = None
    # 推导熵选步数时：每条 dynamic_record 约多少字符（仅当 refinement_entropy_budget 为 None 时使用）
    entropy_row_budget_chars_per_row_estimate: float = 550.0
    refinement_save_lookahead_visuals: bool = True  # PNG 保存在 runs/<run_id>/artifacts/refinement_lookahead/
    refinement_montezuma_seed: int = 0  # 与采集 session 不一致时对齐：请改为 session 一致的 seed / level reset
    refinement_noop_action: str = "NOOP"
    # refine 循环早停阈值；仅当 diagnose 命中率 >= 此值时跳过 LLM 修复（默认 0.95，避免 0.5 过早 converged）
    refinement_target_hit_rate: float = 0.95

    # run 结束时对 artifacts/wm下每个 .py 做单步闭环评估并落盘
    run_wm_directory_singlestep_eval: bool = True

    # 单步评估：在 evaluation_singlestep.json 中增加 hit_rate_all_first_N（前 N 条逐条全评）；0 关闭
    eval_prefix_steps: int = 924
    # 可选：另一段 session（如随机 1000 步 holdout）上做单步评估，不写则跳过
    holdout_session_path: Optional[str] = None
    # 单步评估 / refinement 对齐比较的对象类型；不设时使用模块内默认值
    tracked_types: Optional[List[str]] = None

    # 世界模型 prompt 是否注入 transition 统计的物理参数块（默认关闭；见 CLI --physics-spec）
    use_physics_spec: bool = False
    # ablation：不注入 games/<game>/prompt_settings_en.txt 中的 game_setting / wm guidance / maze walls
    disable_game_setting: bool = False
    # 物理参数块语言：zh 中文、en 英文（与 CLI --prompt-language 一致）；默认英文
    prompt_language: str = "en"

