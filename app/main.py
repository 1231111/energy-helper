"""储能设备边缘智能体 — FastAPI 入口。"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import router as api_router
from app.core.config import get_settings
from app.logging_config import ensure_utf8_stdio, get_uvicorn_log_config, setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("=== 储能设备边缘智能体启动 ===")

    from app.core.database import init_db
    init_db()  # 失败时内部只打一行精确原因，不中断启动

    from app.core.llm_client import llm_client
    llm_client.warm()

    from app.agent.infrastructure.classifier import classifier
    classifier.load()

    from app.voice.infrastructure.asr import asr
    asr.load()
    from app.voice.infrastructure.edge_tts import tts
    tts.load()

    from app.rag.infrastructure.retriever.hybrid_retriever import retriever
    from app.rag.infrastructure.etl.ingest_pipeline import ingest_pipeline

    retriever.load()
    # RAG 闭环：启动时把知识目录同步进向量库（增量 hash）
    ingest_report = ingest_pipeline.sync(force=False)
    logger.info(
        "[RAG] 启动同步 | ok=%s | chunks=%s | %s",
        ingest_report.ok,
        ingest_report.chunks_total,
        ingest_report.message,
    )

    # 自学习调度器：每小时从历史对话中提炼 SOP
    from app.agent.infrastructure.self_learning import learning_scheduler, sop_library
    learning_scheduler.start()
    logger.info("[自学习] 已启动 | sop_count=%d | interval=1h", sop_library.count)

    logger.info("=== 启动完成 ===")
    yield

    learning_scheduler.stop()


app = FastAPI(title="储能设备边缘智能体", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(api_router)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.middleware("http")
async def auth_and_log(request: Request, call_next):
    """认证中间件 + 请求日志 + 审计。"""
    from app.core.auth import _required_role, _role_level, audit, get_auth_info

    start = time.time()
    path = request.url.path
    method = request.method

    # 静态资源直接放行
    if path.startswith("/static") or path in ("/favicon.ico",):
        return await call_next(request)

    settings = get_settings()
    auth_info = await get_auth_info(request)

    if settings.auth_enabled:
        required = _required_role(path, method)
        if required is not None:
            if auth_info is None:
                audit(request, None, "DENIED:no_token")
                return JSONResponse(
                    status_code=401,
                    content={"detail": "需要登录，请先 POST /api/auth/login 获取 token"},
                )
            if _role_level(auth_info.role) < _role_level(required):
                audit(request, auth_info, f"DENIED:insufficient_role(need={required})")
                return JSONResponse(
                    status_code=403,
                    content={"detail": f"权限不足，需要角色: {required}"},
                )

    response = await call_next(request)
    cost_ms = (time.time() - start) * 1000

    if path not in ("/health", "/health/deep"):
        logger.info(
            "[REQ] %s %s -> %s | %.1fms",
            method,
            path,
            response.status_code,
            cost_ms,
        )
        if settings.auth_enabled and auth_info:
            audit(request, auth_info, f"OK:{response.status_code}")

    return response


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/health/deep")
async def health_deep():
    """深度健康检查：逐项检查各子系统，供 watchdog 使用。"""
    import time

    checks: dict[str, dict] = {}
    overall = True

    # LLM
    try:
        from app.core.llm_client import llm_client
        t0 = time.time()
        llm_client._get_client()
        checks["llm"] = {"ok": True, "ms": round((time.time() - t0) * 1000)}
    except Exception as exc:
        checks["llm"] = {"ok": False, "error": str(exc)}
        overall = False

    # TTS
    try:
        from app.voice.infrastructure.edge_tts import tts
        checks["tts"] = {"ok": tts.is_loaded}
        if not tts.is_loaded:
            overall = False
    except Exception as exc:
        checks["tts"] = {"ok": False, "error": str(exc)}
        overall = False

    # ASR
    try:
        from app.voice.infrastructure.asr import asr
        checks["asr"] = {"ok": asr.is_loaded}
    except Exception as exc:
        checks["asr"] = {"ok": False, "error": str(exc)}

    # 数据库
    try:
        from app.core.database import get_engine
        import sqlalchemy
        eng = get_engine()
        if eng:
            with eng.connect() as conn:
                conn.execute(sqlalchemy.text("SELECT 1"))
            checks["database"] = {"ok": True}
        else:
            checks["database"] = {"ok": False, "error": "engine not initialized"}
    except Exception as exc:
        checks["database"] = {"ok": False, "error": str(exc)}

    # 意图分类器
    try:
        from app.agent.infrastructure.classifier import classifier
        checks["classifier"] = {"ok": classifier.is_ready}
    except Exception as exc:
        checks["classifier"] = {"ok": False, "error": str(exc)}

    return {
        "status": "ok" if overall else "degraded",
        "checks": checks,
    }


def main():
    import uvicorn

    ensure_utf8_stdio()
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_config=get_uvicorn_log_config(),
        access_log=True,
    )


if __name__ == "__main__":
    main()
