"""文档实体。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    """文档。"""
    doc_id: str
    content: str
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """文本块。"""
    chunk_id: str
    content: str
    doc_id: str
    metadata: dict = field(default_factory=dict)
    embedding: Optional[list[float]] = None
