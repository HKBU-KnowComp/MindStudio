"""
MindStudio Agent：实现“收集经验→归纳静态→归纳规则→判断是否生成→三路生成→补强→评估选择”的流水线。

该子包专注于：
- **统一数据结构**（schemas）
- **Prompt 资产版本化**（prompt_registry）
- **产物/日志落盘**（storage）
- **LLM 调用与清洗**（llm）
- **端到端 Agent 编排**（mindstudio_agent）
"""

from .mindstudio_agent import MindStudioAgent
from .prompt_registry import PromptRegistry, PromptSpec
from .schemas import (
    Action,
    ImageRef,
    State,
    Transition,
    StaticMap,
    DynamicRules,
    WorldModelBranch,
    WorldModelCandidate,
    AgentRunConfig,
)

__all__ = [
    "MindStudioAgent",
    "PromptRegistry",
    "PromptSpec",
    "Action",
    "ImageRef",
    "State",
    "Transition",
    "StaticMap",
    "DynamicRules",
    "WorldModelBranch",
    "WorldModelCandidate",
    "AgentRunConfig",
]

