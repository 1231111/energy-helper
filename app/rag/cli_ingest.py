"""RAG 入库 CLI：python -m app.rag.cli_ingest [--force]。"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from app.logging_config import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 知识文档入库闭环")
    parser.add_argument("--force", action="store_true", help="强制全量重建（忽略 hash）")
    parser.add_argument("--status", action="store_true", help="只查看状态，不入库")
    args = parser.parse_args(argv)

    setup_logging()
    logging.getLogger(__name__).info("RAG CLI 启动")

    from app.rag.infrastructure.retriever.hybrid_retriever import retriever
    from app.rag.infrastructure.etl.ingest_pipeline import ingest_pipeline

    retriever.load()
    if args.status:
        print(json.dumps(ingest_pipeline.status(), ensure_ascii=False, indent=2))
        return 0

    report = ingest_pipeline.sync(force=args.force)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
