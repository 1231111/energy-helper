"""记忆存储实现。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.agent.domain.memory import Memory, MemoryType

logger = logging.getLogger(__name__)


class MemoryStore:
    """记忆存储 — 文件实现。"""

    def __init__(self, persist_dir: str = "memory"):
        self._dir = Path(persist_dir)
        self._dir.mkdir(exist_ok=True)

    def save(self, agent_id: str, memory: Memory):
        """保存长期记忆。"""
        path = self._dir / f"{agent_id}_long_term.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "content": memory.content,
                "type": memory.memory_type.value,
                "importance": memory.importance,
                "metadata": memory.metadata,
                "timestamp": memory.timestamp.isoformat(),
            }, ensure_ascii=False) + "\n")

    def load(self, agent_id: str, limit: int = 5) -> list[Memory]:
        """加载长期记忆（默认只取最近/高重要度少量条目，避免 prompt 膨胀）。"""
        path = self._dir / f"{agent_id}_long_term.jsonl"
        if not path.exists():
            return []

        memories = []
        for line in path.read_text(encoding="utf-8").strip().split("\n"):
            if line:
                data = json.loads(line)
                memories.append(Memory(
                    content=data["content"][:160],
                    memory_type=MemoryType(data["type"]),
                    importance=data.get("importance", 0.5),
                ))
        # 优先最近写入的记录，再按重要度截断
        recent = memories[-limit * 2 :]
        return sorted(recent, key=lambda m: m.importance, reverse=True)[:limit]

    def get_context(self, agent_id: str) -> str:
        """获取记忆上下文。"""
        memories = self.load(agent_id)
        if not memories:
            return ""
        return "相关记忆:\n" + "\n".join([f"- {m.content}" for m in memories])


memory_store = MemoryStore()
