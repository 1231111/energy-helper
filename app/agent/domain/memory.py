"""记忆系统。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class MemoryType(str, Enum):
    SHORT_TERM = "short_term"    # 短期记忆（当前对话）
    LONG_TERM = "long_term"      # 长期记忆（持久化）
    WORKING = "working"          # 工作记忆（当前任务上下文）


@dataclass
class Memory:
    """记忆单元。"""
    content: str
    memory_type: MemoryType
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
    importance: float = 0.5      # 重要性评分 0-1


@dataclass
class ConversationMemory:
    """对话记忆 — 支持滑动窗口 + 早期轮次摘要压缩。"""
    messages: list[dict] = field(default_factory=list)
    max_length: int = 50
    _summary: str = ""

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content, "timestamp": datetime.now().isoformat()})
        if len(self.messages) > self.max_length:
            self.messages = self.messages[-self.max_length:]

    def get_context(self, last_n: int = 10) -> str:
        recent = self.messages[-last_n:]
        return "\n".join([f"{m['role']}: {m['content']}" for m in recent])

    def build_chat_messages(self, keep_recent: int = 3) -> list[dict]:
        """构建注入 LLM 的对话历史。

        最近 keep_recent 轮（一问一答算一轮）保留原文，
        更早的内容压缩成一条 system 摘要。
        """
        recent_count = keep_recent * 2
        recent = self.messages[-recent_count:] if len(self.messages) > recent_count else list(self.messages)
        older = self.messages[:-recent_count] if len(self.messages) > recent_count else []

        result: list[dict] = []
        if older or self._summary:
            summary = self._compress_older(older)
            if summary:
                result.append({"role": "system", "content": f"[对话摘要] {summary}"})

        for m in recent:
            result.append({"role": m["role"], "content": m["content"]})
        return result

    def _compress_older(self, older: list[dict]) -> str:
        """将更早的对话轮次压缩成简短摘要。

        策略：不调 LLM（避免额外延迟），用规则提取关键信息。
        每轮只保留 user 问题的前 30 字 + assistant 回答的前 40 字。
        """
        if not older and not self._summary:
            return ""

        new_parts: list[str] = []
        for i in range(0, len(older) - 1, 2):
            q = older[i].get("content", "")[:30]
            a = older[i + 1].get("content", "")[:40] if i + 1 < len(older) else ""
            new_parts.append(f"问:{q} 答:{a}")

        if self._summary and new_parts:
            self._summary = self._summary[-200:] + "；" + "；".join(new_parts)
        elif new_parts:
            self._summary = "；".join(new_parts)

        if len(self._summary) > 400:
            self._summary = self._summary[-400:]

        return self._summary

    def last_user_message(self) -> str | None:
        """返回最近一条 user 消息的内容，用于指代消解。"""
        for m in reversed(self.messages):
            if m.get("role") == "user":
                return m.get("content", "")
        return None

    def clear(self):
        self.messages.clear()
        self._summary = ""


@dataclass
class WorkingMemory:
    """工作记忆（当前任务上下文）。"""
    task: str = ""
    plan: list[str] = field(default_factory=list)
    current_step: int = 0
    observations: list[str] = field(default_factory=list)
    intermediate_results: dict = field(default_factory=dict)

    def add_observation(self, obs: str):
        self.observations.append(obs)

    def get_context(self) -> str:
        parts = [f"任务: {self.task}"]
        if self.plan:
            parts.append(f"计划: {' -> '.join(self.plan)}")
            parts.append(f"当前步骤: {self.current_step + 1}/{len(self.plan)}")
        if self.observations:
            parts.append("观察:\n" + "\n".join([f"  - {o}" for o in self.observations[-5:]]))
        return "\n".join(parts)
