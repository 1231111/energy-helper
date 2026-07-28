"""检索接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class RetrievalResult:
    """检索结果。"""
    content: str
    source: str
    score: float
    metadata: dict = field(default_factory=dict)


class Retriever(ABC):
    """检索器接口。"""

    @abstractmethod
    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        pass


class Reranker(ABC):
    """重排序接口。"""

    @abstractmethod
    def rerank(self, query: str, results: list[RetrievalResult], top_k: int = 3) -> list[RetrievalResult]:
        pass
