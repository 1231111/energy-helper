"""Agent 实体。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AgentRole(str, Enum):
    """Agent 角色。"""
    ASSISTANT = "assistant"      # 通用助手
    ANALYST = "analyst"          # 数据分析师
    EXPERT = "expert"            # 领域专家
    OPERATOR = "operator"        # 操作员


@dataclass
class Agent:
    """Agent 聚合根。"""
    agent_id: str
    name: str
    role: AgentRole
    description: str
    system_prompt: str
    tools: list[str] = field(default_factory=list)       # 可用工具列表
    max_iterations: int = 10                              # 最大迭代次数
    verbose: bool = False
