"""RAG 知识入库闭环：扫描 → 清洗 → 切分 → Embedding 入库 → 状态可查。"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.core.config import get_settings
from app.rag.infrastructure.etl.extractor import DocumentExtractor, TextTransformer
from app.rag.infrastructure.splitter.recursive_splitter import RecursiveSplitter

logger = logging.getLogger(__name__)

_SUPPORTED = {".md", ".txt", ".json"}
_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Chroma DefaultEmbeddingFunction / ONNX


@dataclass
class FileIngestResult:
    source: str
    status: str  # added | updated | skipped | failed
    chunks: int = 0
    file_hash: str = ""
    error: str = ""


@dataclass
class IngestReport:
    ok: bool
    embedding_model: str = _EMBEDDING_MODEL
    knowledge_dir: str = ""
    files_scanned: int = 0
    files_added: int = 0
    files_updated: int = 0
    files_skipped: int = 0
    files_removed: int = 0
    chunks_total: int = 0
    elapsed_ms: float = 0.0
    details: list[FileIngestResult] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class KnowledgeIngestPipeline:
    """知识文档入库流水线（增量：按文件内容 hash）。"""

    def __init__(self, collection=None, knowledge_dir: str | None = None):
        self._collection = collection
        self._knowledge_dir = Path(knowledge_dir or get_settings().knowledge_docs_dir)
        self._manifest_path = Path(get_settings().chroma_persist_dir) / "ingest_manifest.json"
        self._extractor = DocumentExtractor()
        self._cleaner = TextTransformer()
        self._splitter = RecursiveSplitter(chunk_size=250, chunk_overlap=30)
        self._manifest: dict[str, dict] = {}

    def bind_collection(self, collection) -> None:
        self._collection = collection

    def sync(self, force: bool = False) -> IngestReport:
        """闭环同步：目录文件 ↔ 向量库。"""
        t0 = time.time()
        report = IngestReport(
            ok=True,
            knowledge_dir=str(self._knowledge_dir.resolve()),
        )

        if self._collection is None:
            report.ok = False
            report.message = "向量集合未绑定"
            logger.error("[RAG][入库] %s", report.message)
            return report

        if not self._knowledge_dir.exists():
            self._knowledge_dir.mkdir(parents=True, exist_ok=True)
            report.message = f"知识目录不存在，已创建空目录: {self._knowledge_dir}"
            logger.warning("[RAG][入库] %s", report.message)
            report.elapsed_ms = (time.time() - t0) * 1000
            return report

        self._manifest = self._load_manifest()
        files = sorted(
            p for p in self._knowledge_dir.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED
        )
        report.files_scanned = len(files)
        logger.info(
            "[RAG][入库] 开始同步 | dir=%s | files=%d | force=%s | embed=%s",
            self._knowledge_dir,
            len(files),
            force,
            _EMBEDDING_MODEL,
        )

        seen_sources: set[str] = set()
        for path in files:
            rel = str(path.relative_to(self._knowledge_dir)).replace("\\", "/")
            seen_sources.add(rel)
            detail = self._ingest_file(path, rel, force=force)
            report.details.append(detail)
            if detail.status == "added":
                report.files_added += 1
                report.chunks_total += detail.chunks
            elif detail.status == "updated":
                report.files_updated += 1
                report.chunks_total += detail.chunks
            elif detail.status == "skipped":
                report.files_skipped += 1
                report.chunks_total += detail.chunks
            elif detail.status == "failed":
                report.ok = False

        # 删除源目录已不存在的旧文档
        stale = [src for src in list(self._manifest.keys()) if src not in seen_sources]
        for src in stale:
            removed = self._delete_source(src)
            self._manifest.pop(src, None)
            report.files_removed += 1
            report.details.append(
                FileIngestResult(source=src, status="removed", chunks=removed)
            )
            logger.info("[RAG][入库] 移除过期文档 | source=%s | deleted_chunks=%d", src, removed)

        self._save_manifest()
        try:
            report.chunks_total = int(self._collection.count())
        except Exception:
            pass

        report.elapsed_ms = (time.time() - t0) * 1000
        report.message = (
            f"同步完成: scanned={report.files_scanned} "
            f"added={report.files_added} updated={report.files_updated} "
            f"skipped={report.files_skipped} removed={report.files_removed} "
            f"chunks={report.chunks_total}"
        )
        logger.info("[RAG][入库] %s | %.1fms", report.message, report.elapsed_ms)
        return report

    def ingest_bytes(
        self,
        filename: str,
        raw: bytes,
        force: bool = True,
    ) -> FileIngestResult:
        """上传文件入库：写入知识目录后走同一套切分/embedding。"""
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in _SUPPORTED:
            return FileIngestResult(
                source=safe_name,
                status="failed",
                error=f"不支持的格式，仅支持: {', '.join(sorted(_SUPPORTED))}",
            )
        self._knowledge_dir.mkdir(parents=True, exist_ok=True)
        dest = self._knowledge_dir / safe_name
        dest.write_bytes(raw)
        logger.info("[RAG][入库] 收到上传文件 | %s | %d bytes", safe_name, len(raw))
        self._manifest = self._load_manifest()
        detail = self._ingest_file(dest, safe_name, force=force)
        if detail.status != "failed":
            self._save_manifest()
        return detail

    def status(self) -> dict:
        """闭环可观测：目录、向量数、embedding、manifest。"""
        self._manifest = self._load_manifest()
        count = 0
        if self._collection is not None:
            try:
                count = int(self._collection.count())
            except Exception:
                count = -1
        files = []
        if self._knowledge_dir.exists():
            files = sorted(
                str(p.relative_to(self._knowledge_dir)).replace("\\", "/")
                for p in self._knowledge_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in _SUPPORTED
            )
        return {
            "embedding_model": _EMBEDDING_MODEL,
            "embedding_provider": "chromadb.DefaultEmbeddingFunction / ONNXMiniLM_L6_V2",
            "knowledge_dir": str(self._knowledge_dir.resolve()),
            "source_files": files,
            "source_file_count": len(files),
            "vector_chunks": count,
            "manifest_files": list(self._manifest.keys()),
            "manifest": self._manifest,
        }

    def _ingest_file(self, path: Path, rel: str, force: bool) -> FileIngestResult:
        try:
            raw = path.read_bytes()
            file_hash = hashlib.sha256(raw).hexdigest()
            prev = self._manifest.get(rel) or {}
            if not force and prev.get("hash") == file_hash and prev.get("chunks", 0) > 0:
                logger.info("[RAG][入库] 跳过未变更 | %s | hash=%s...", rel, file_hash[:8])
                return FileIngestResult(
                    source=rel,
                    status="skipped",
                    chunks=int(prev.get("chunks", 0)),
                    file_hash=file_hash,
                )

            docs = self._extractor.extract(str(path))
            if not docs:
                return FileIngestResult(
                    source=rel, status="failed", file_hash=file_hash, error="提取结果为空"
                )

            chunks_payload: list[dict] = []
            for doc in docs:
                content = self._cleaner.clean(doc.get("content") or "")
                if not content:
                    continue
                doc_id = hashlib.md5(rel.encode("utf-8")).hexdigest()[:10]
                for i, chunk in enumerate(self._splitter.split(content, doc_id=doc_id)):
                    chunk_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()[:16]
                    chunks_payload.append(
                        {
                            "id": f"{doc_id}_{i}_{chunk_hash}",
                            "document": chunk.content,
                            "metadata": {
                                "source": rel,
                                "doc_id": doc_id,
                                "chunk_index": i,
                                "file_hash": file_hash,
                            },
                        }
                    )

            # 先删旧块再写入，保证同文件闭环一致
            self._delete_source(rel)

            if not chunks_payload:
                self._manifest[rel] = {"hash": file_hash, "chunks": 0}
                return FileIngestResult(
                    source=rel, status="failed", file_hash=file_hash, error="切分后无有效块"
                )

            logger.info(
                "[RAG][入库] Embedding写入 | source=%s | chunks=%d | model=%s",
                rel,
                len(chunks_payload),
                _EMBEDDING_MODEL,
            )
            self._collection.add(
                ids=[c["id"] for c in chunks_payload],
                documents=[c["document"] for c in chunks_payload],
                metadatas=[c["metadata"] for c in chunks_payload],
            )

            status = "updated" if prev else "added"
            self._manifest[rel] = {
                "hash": file_hash,
                "chunks": len(chunks_payload),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            logger.info(
                "[RAG][入库] %s | source=%s | chunks=%d | hash=%s...",
                status,
                rel,
                len(chunks_payload),
                file_hash[:8],
            )
            return FileIngestResult(
                source=rel,
                status=status,
                chunks=len(chunks_payload),
                file_hash=file_hash,
            )
        except Exception as exc:
            logger.exception("[RAG][入库] 失败 | %s | %s", rel, exc)
            return FileIngestResult(source=rel, status="failed", error=str(exc))

    def _delete_source(self, source: str) -> int:
        if self._collection is None:
            return 0
        try:
            existing = self._collection.get(where={"source": source})
            ids = existing.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
                return len(ids)
        except Exception as exc:
            logger.warning("[RAG][入库] 删除旧块失败 source=%s | %s", source, exc)
        return 0

    def _load_manifest(self) -> dict:
        if not self._manifest_path.exists():
            return {}
        try:
            return json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_manifest(self) -> None:
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self._manifest_path.write_text(
            json.dumps(self._manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


# 单例：与 retriever 共享 collection
ingest_pipeline = KnowledgeIngestPipeline()
