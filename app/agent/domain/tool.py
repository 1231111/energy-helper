"""工具/Skill 接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolResult:
    """工具执行结果。"""
    success: bool
    output: str
    data: Any = None
    error: str = ""


class Tool(ABC):
    """工具接口 — Agent 可调用的能力。"""

    name: str
    description: str
    parameters: dict = {}

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """执行工具。"""
        pass

    def to_schema(self) -> dict:
        """转为 OpenAI Function Calling 格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }
