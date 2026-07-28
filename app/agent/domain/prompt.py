"""提示词模板。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PromptTemplate:
    """提示词模板。"""
    name: str
    system_template: str
    user_template: str
    variables: list[str] = field(default_factory=list)

    def render_system(self, **kwargs) -> str:
        return self.system_template.format(**kwargs)

    def render_user(self, **kwargs) -> str:
        return self.user_template.format(**kwargs)


# ── 预设模板 ─────────────────────────────────────────

REACT_PROMPT = PromptTemplate(
    name="react",
    system_template="""你是储能设备领域的智能助手。你可以使用以下工具回答用户问题。

可用工具:
{tools}

请按以下格式思考和行动:
Thought: 分析用户问题，决定下一步
Action: 工具名称
Action Input: 工具参数(JSON)
Observation: 工具返回结果
... (重复直到得到最终答案)
Final Answer: 最终回答""",
    user_template="{question}",
    variables=["tools", "question"],
)

DIRECT_PROMPT = PromptTemplate(
    name="direct",
    system_template="你是储能设备领域的专业助手。简洁准确地回答问题。用中文。",
    user_template="{question}",
    variables=["question"],
)
