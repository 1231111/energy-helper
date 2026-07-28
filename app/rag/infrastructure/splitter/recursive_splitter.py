"""递归文本分割器 — 优先按 Markdown 标题切分，确保独立概念不混杂。"""

from __future__ import annotations

import logging
import re

from app.rag.domain.document import Chunk

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"(?m)^(#{1,6})\s+(.+)$")


class RecursiveSplitter:
    """Markdown-aware 递归分割器。

    1. 先按 ## / ### 标题拆成独立 section（每段保留标题作上下文）
    2. 单 section 仍超 chunk_size 时，回退字符级递归分割
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = ["\n\n", "\n", "。", "！", "？", ".", " ", ""]

    def split(self, text: str, doc_id: str = "") -> list[Chunk]:
        sections = self._split_by_heading(text)

        chunks: list[Chunk] = []
        for section in sections:
            section = section.strip()
            if not section:
                continue
            if len(section) <= self._chunk_size:
                chunks.append(Chunk(
                    chunk_id=f"{doc_id}_c{len(chunks)}",
                    content=section,
                    doc_id=doc_id,
                ))
            else:
                for part in self._recursive_char_split(section):
                    if part.strip():
                        chunks.append(Chunk(
                            chunk_id=f"{doc_id}_c{len(chunks)}",
                            content=part.strip(),
                            doc_id=doc_id,
                        ))
        return chunks

    def _split_by_heading(self, text: str) -> list[str]:
        """按 markdown heading 拆分；每段包含自己的标题行。"""
        lines = text.split("\n")
        sections: list[str] = []
        current: list[str] = []

        for line in lines:
            if _HEADING_RE.match(line) and current:
                sections.append("\n".join(current))
                current = [line]
            else:
                current.append(line)

        if current:
            sections.append("\n".join(current))

        # 过短的 section（如只有标题没正文）合并到下一段
        merged: list[str] = []
        for s in sections:
            content_only = _HEADING_RE.sub("", s).strip()
            if len(content_only) < 20 and merged:
                merged[-1] = merged[-1] + "\n\n" + s
            elif len(content_only) < 20 and not merged:
                merged.append(s)
            else:
                merged.append(s)

        return merged

    def _recursive_char_split(self, text: str) -> list[str]:
        return self._do_split(text, self._separators)

    def _do_split(self, text: str, separators: list[str]) -> list[str]:
        if not separators or len(text) <= self._chunk_size:
            return [text]

        sep = separators[0]
        rest_seps = separators[1:]

        if not sep:
            return [text[i:i + self._chunk_size]
                    for i in range(0, len(text), self._chunk_size)]

        parts = text.split(sep)
        result: list[str] = []
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= self._chunk_size:
                current = candidate
            else:
                if current.strip():
                    result.append(current)
                if len(part) <= self._chunk_size:
                    current = part
                else:
                    result.extend(self._do_split(part, rest_seps))
                    current = ""
        if current.strip():
            result.append(current)

        return result
