"""Chroma 知识检索 — 向量查询 + 可选文档包含加权。"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from app.rag.domain.retriever import RetrievalResult, Retriever

logger = logging.getLogger(__name__)

_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class ChromaKnowledgeRetriever(Retriever):
    """基于 Chroma 的知识检索。"""

    def __init__(self, primary_weight: float = 0.7, secondary_weight: float = 0.3):
        self._primary_weight = primary_weight
        self._secondary_weight = secondary_weight
        self._collection = None
        self._loaded = False

    _SPLITTER_VERSION = 2  # bump when chunk strategy changes

    def load(self) -> None:
        try:
            import chromadb
            from app.core.config import get_settings
            from app.rag.infrastructure.etl.ingest_pipeline import ingest_pipeline

            settings = get_settings()
            client = chromadb.PersistentClient(path=settings.chroma_persist_dir)

            if self._need_rebuild(settings.chroma_persist_dir):
                try:
                    client.delete_collection("energy_knowledge")
                    logger.info("知识检索器: 分块策略已升级(v%d)，重建 collection", self._SPLITTER_VERSION)
                except Exception:
                    pass
                self._write_version(settings.chroma_persist_dir)

            self._collection = client.get_or_create_collection("energy_knowledge")

            ingest_pipeline.bind_collection(self._collection)
            self._loaded = True
            logger.info(
                "知识检索器已加载 (Chroma) | collection=energy_knowledge | chunks=%d | embed=%s",
                self._collection.count(),
                _EMBEDDING_MODEL,
            )
        except ImportError:
            logger.warning("chromadb 未安装")

    def _need_rebuild(self, chroma_dir: str) -> bool:
        ver_file = Path(chroma_dir) / ".splitter_version"
        if not ver_file.exists():
            return True
        try:
            data = json.loads(ver_file.read_text(encoding="utf-8"))
            return data.get("version", 0) < self._SPLITTER_VERSION
        except Exception:
            return True

    def _write_version(self, chroma_dir: str) -> None:
        ver_file = Path(chroma_dir) / ".splitter_version"
        ver_file.parent.mkdir(parents=True, exist_ok=True)
        ver_file.write_text(
            json.dumps({"version": self._SPLITTER_VERSION}),
            encoding="utf-8",
        )

    def search(self, query: str, top_k: int = 3) -> list[RetrievalResult]:
        if not self._loaded or not self._collection:
            logger.warning("[RAG][检索] 跳过：检索器未加载")
            return []

        t0 = time.time()
        logger.info(
            "[RAG][检索] 开始 | query=%s | top_k=%d | embed=%s | chunks_in_db=%d",
            query[:80],
            top_k,
            _EMBEDDING_MODEL,
            self._collection.count(),
        )

        # 专有名词优先：中文短问 + 英文 MiniLM 容易检错，先按关键词命中
        keyword_hits = self._keyword_hits(query, top_k=top_k)
        if keyword_hits:
            logger.info(
                "[RAG][检索] 关键词命中 | hits=%d | %.1fms | top=%s",
                len(keyword_hits),
                (time.time() - t0) * 1000,
                [(round(r.score, 3), (r.source or "")[:24], r.content[:28]) for r in keyword_hits],
            )
            return keyword_hits

        primary = self._query(query, top_k * 2, weight=self._primary_weight)
        # 用短词做 contains，避免整句「PCS是什么」匹配失败
        tokens = self._query_tokens(query)
        secondary: list[RetrievalResult] = []
        for tok in tokens[:3]:
            secondary.extend(
                self._query(query, top_k * 2, weight=self._secondary_weight, contains_filter=tok)
            )
        merged = self._merge(primary, secondary)[:top_k]
        logger.info(
            "[RAG][检索] 完成 | hits=%d | primary=%d secondary=%d | %.1fms | top=%s",
            len(merged),
            len(primary),
            len(secondary),
            (time.time() - t0) * 1000,
            [(round(r.score, 3), (r.source or "")[:24], r.content[:28]) for r in merged],
        )
        return merged

    def _query_tokens(self, query: str) -> list[str]:
        """抽取检索关键词：英文缩写优先，其次较长中文片段。"""
        import re

        tokens: list[str] = []
        for m in re.finditer(r"[A-Za-z]{2,}\d*", query):
            tokens.append(m.group(0))
        for m in re.finditer(r"[\u4e00-\u9fff]{2,}", query):
            w = m.group(0)
            # 去掉疑问尾巴
            for noise in ("是什么", "是啥", "什么意思", "怎么样", "如何", "怎么"):
                w = w.replace(noise, "")
            if len(w) >= 2:
                tokens.append(w)
        # 去重保序
        seen: set[str] = set()
        out: list[str] = []
        for t in tokens:
            key = t.upper()
            if key not in seen:
                seen.add(key)
                out.append(t)
        return out

    def _keyword_hits(self, query: str, top_k: int) -> list[RetrievalResult]:
        tokens = self._query_tokens(query)
        if not tokens or not self._collection:
            return []
        try:
            raw = self._collection.get(include=["documents", "metadatas"])
            docs = raw.get("documents") or []
            metas = raw.get("metadatas") or []
            scored: list[RetrievalResult] = []
            for i, doc in enumerate(docs):
                if not doc:
                    continue
                text_u = doc.upper()
                hit = 0
                for tok in tokens:
                    tok_u = tok.upper()
                    if tok_u in text_u:
                        count = text_u.count(tok_u)
                        weight = 3 if tok.isascii() else 1
                        hit += weight * count
                if hit <= 0:
                    continue
                # keyword density: shorter chunk with same hits = more relevant
                density = hit / max(len(doc), 1) * 1000
                meta = metas[i] if i < len(metas) and isinstance(metas[i], dict) else {}
                scored.append(
                    RetrievalResult(
                        content=doc,
                        source=str(meta.get("source", "")),
                        score=float(hit) + density,
                    )
                )
            scored.sort(key=lambda r: r.score, reverse=True)
            return scored[:top_k]
        except Exception as exc:
            logger.warning("[RAG][检索] 关键词扫描失败: %s", exc)
            return []

    def _query(
        self,
        query: str,
        top_k: int,
        weight: float,
        contains_filter: str | None = None,
    ) -> list[RetrievalResult]:
        try:
            kwargs: dict = {"query_texts": [query], "n_results": max(top_k, 1)}
            if contains_filter:
                kwargs["where_document"] = {"$contains": contains_filter}
            # query_texts 会触发 DefaultEmbeddingFunction 对查询做 embedding
            results = self._collection.query(**kwargs)
            items: list[RetrievalResult] = []
            if not results or not results["documents"] or not results["documents"][0]:
                return items
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results.get("metadatas") else {}
                source = meta.get("source", "") if isinstance(meta, dict) else ""
                if contains_filter:
                    match_count = sum(1 for ch in query if ch in doc)
                    score = min(match_count / max(len(query), 1), 1.0) * weight
                else:
                    dist = results["distances"][0][i] if results.get("distances") else 0.0
                    score = (1.0 - float(dist)) * weight
                items.append(RetrievalResult(content=doc, source=source, score=score))
            return items
        except Exception as exc:
            logger.error("[RAG][检索] 失败: %s", exc)
            return []

    def _merge(
        self,
        primary: list[RetrievalResult],
        secondary: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        merged: dict[str, RetrievalResult] = {}
        for i, r in enumerate(primary):
            key = r.content[:100]
            merged[key] = RetrievalResult(
                content=r.content,
                source=r.source,
                score=r.score + 1.0 / (i + 60),
            )
        for i, r in enumerate(secondary):
            key = r.content[:100]
            if key in merged:
                merged[key].score += r.score + 1.0 / (i + 60)
            else:
                merged[key] = RetrievalResult(
                    content=r.content,
                    source=r.source,
                    score=r.score + 1.0 / (i + 60),
                )
        return sorted(merged.values(), key=lambda x: x.score, reverse=True)

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# 兼容旧名
HybridRetriever = ChromaKnowledgeRetriever
retriever = ChromaKnowledgeRetriever()
