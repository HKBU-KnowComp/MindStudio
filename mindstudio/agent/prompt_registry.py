from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class PromptSpec:
    """
    Prompt 资产说明（版本化管理）。

    - id: 例如 "collect_action_v1"
    - template_path: 指向 prompts 目录下的模板文件（.txt/.md）
    - description: 说明用途/输入/输出
    """

    id: str
    template_path: str
    description: str = ""

    @property
    def version(self) -> str:
        # 约定：最后一个 "_vN" 或 "_vNN" 为版本
        parts = self.id.split("_")
        return parts[-1] if parts else ""


class PromptRegistry:
    """
    PromptRegistry = {
      "collect_action_v1": PromptSpec,
      "induce_static_v2": PromptSpec,
      ...
    }
    """

    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self._specs: Dict[str, PromptSpec] = {}

    def register(self, spec: PromptSpec) -> None:
        self._specs[spec.id] = spec

    def get(self, prompt_id: str) -> PromptSpec:
        if prompt_id not in self._specs:
            raise KeyError(f"Prompt not found: {prompt_id}")
        return self._specs[prompt_id]

    def render(self, prompt_id: str, **kwargs) -> str:
        import collections
        spec = self.get(prompt_id)
        template = (self.root_dir / spec.template_path).read_text(encoding="utf-8")
        return template.format_map(collections.defaultdict(str, **kwargs))

    @classmethod
    def default(cls, repo_root: str, language: str = "zh") -> "PromptRegistry":
        """
        默认 registry：mindstudio/prompts（zh）或 mindstudio/prompts-en（en）。
        """
        lang = str(language).strip().lower()
        subdir = "prompts-en" if lang == "en" else "prompts"
        root = Path(repo_root) / "mindstudio" / subdir
        reg = cls(str(root))

        # 你在需求里点名的 key（先提供 v1/v2/v3 的默认模板；后续可迭代）
        reg.register(
            PromptSpec(
                id="collect_action_v1",
                template_path="collect_action_v1.txt",
                description="基于当前界面与 action space 选择探索动作，返回 JSON: {action, reason(optional)}",
            )
        )
        reg.register(
            PromptSpec(
                id="induce_static_v2",
                template_path="induce_static_v2.txt",
                description="基于经验+图像归纳静态元素位置，返回 JSON dict",
            )
        )
        reg.register(
            PromptSpec(
                id="induce_rules_v3",
                template_path="induce_rules_v3.txt",
                description="基于经验+图像归纳动态规则，返回 JSON list[str] 或 dict",
            )
        )
        reg.register(
            PromptSpec(
                id="decide_ready_v1",
                template_path="decide_ready_v1.txt",
                description="判断是否经验已覆盖规则：只回答 是/否",
            )
        )
        reg.register(
            PromptSpec(
                id="generate_wm_exp_v1",
                template_path="generate_wm_exp_v1.txt",
                description="仅基于交互数据生成世界模型代码",
            )
        )
        reg.register(
            PromptSpec(
                id="generate_wm_static_rules_v1",
                template_path="generate_wm_static_rules_v1.txt",
                description="仅基于静态位置+动态规则生成世界模型代码",
            )
        )
        reg.register(
            PromptSpec(
                id="generate_wm_all_v1",
                template_path="generate_wm_all_v1.txt",
                description="基于交互数据+静态位置+动态规则生成世界模型代码",
            )
        )
        reg.register(
            PromptSpec(
                id="wm_synthesis_api_patch_v1",
                template_path="wm_synthesis_api_patch_v1.txt",
                description="WM 合成时内联的 planning API 要求（原 patch_wm_utils 主体）",
            )
        )
        reg.register(
            PromptSpec(
                id="generate_wm_exp_direct_v1",
                template_path="generate_wm_exp_direct_v1.txt",
                description="经验-only 一次性合成带 planning API 的 WM",
            )
        )
        reg.register(
            PromptSpec(
                id="generate_wm_all_direct_v1",
                template_path="generate_wm_all_direct_v1.txt",
                description="全量信息一次性合成带 planning API 的 WM",
            )
        )
        reg.register(
            PromptSpec(
                id="patch_wm_utils_v1",
                template_path="patch_wm_utils_v1.txt",
                description="对生成代码做功能补强：添加常用函数，不改变规则/位置",
            )
        )
        reg.register(
            PromptSpec(
                id="refine_wm_v1",
                template_path="refine_wm_v1.txt",
                description="基于执行诊断报告修复世界模型代码 bug",
            )
        )

        return reg

