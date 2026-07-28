"""数据 ETL — 提取器。"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class DocumentExtractor:
    """文档提取器。"""

    def extract(self, path: str) -> list[dict]:
        """从文件提取文档。"""
        p = Path(path)
        if not p.exists():
            return []

        suffix = p.suffix.lower()
        if suffix in (".txt", ".md"):
            return self._extract_text(p)
        elif suffix == ".json":
            return self._extract_json(p)
        else:
            logger.warning("不支持的文件格式: %s", suffix)
            return []

    def _extract_text(self, path: Path) -> list[dict]:
        content = path.read_text(encoding="utf-8")
        return [{"content": content, "source": path.name}]

    def _extract_json(self, path: Path) -> list[dict]:
        import json
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [{"content": item.get("content", ""), "source": path.name} for item in data if isinstance(item, dict)]
        return []


class TextTransformer:
    """文本转换器。"""

    def clean(self, text: str) -> str:
        """清洗文本。"""
        text = text.strip()
        text = "\n".join(line.strip() for line in text.split("\n"))
        return text


class DataLoader:
    """数据加载器。"""

    def load_to_vectordb(self, chunks: list[dict], collection):
        """加载到向量库。"""
        if not chunks:
            return

        collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            documents=[c["content"] for c in chunks],
            metadatas=[{"source": c.get("source", "")} for c in chunks],
        )
        logger.info("已加载 %d 个文档块", len(chunks))
