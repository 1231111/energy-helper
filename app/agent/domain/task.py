"""任务定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


class TaskType(str, Enum):
    DIRECT = "direct"          # 直接回答
    REACT = "react"            # ReAct 推理
    PLAN_EXECUTE = "plan"      # 规划执行


@dataclass
class TaskStep:
    """任务步骤。"""
    thought: str = ""
    action: str = ""
    action_input: dict = field(default_factory=dict)
    observation: str = ""


@dataclass
class Task:
    """任务实体。"""
    task_id: str
    task_type: TaskType
    query: str
    status: TaskStatus = TaskStatus.PENDING
    steps: list[TaskStep] = field(default_factory=list)
    final_answer: str = ""
    error: str = ""

    def add_step(self, step: TaskStep):
        self.steps.append(step)

    def get_trajectory(self) -> str:
        parts = []
        for i, step in enumerate(self.steps):
            if step.thought:
                parts.append(f"Thought: {step.thought}")
            if step.action:
                parts.append(f"Action: {step.action}")
                parts.append(f"Action Input: {step.action_input}")
            if step.observation:
                parts.append(f"Observation: {step.observation}")
        return "\n".join(parts)
