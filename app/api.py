"""HTTP API — 流式对话 / 语音 / 文本。"""

from __future__ import annotations

import json
import logging
import time

from fastapi import APIRouter, BackgroundTasks, File, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from pathlib import Path

from app.agent.domain.agent import Agent, AgentRole
from app.agent.domain.tool import Tool
from app.agent.infrastructure.classifier import classifier
from app.agent.infrastructure.executor import AgentExecutor
from app.agent.infrastructure.tools.alarm_check import AlarmCheckTool
from app.agent.infrastructure.tools.broadcast import BroadcastTool
from app.agent.infrastructure.tools.knowledge_qa import KnowledgeQATool
from app.agent.infrastructure.tools.query_metric import QueryMetricTool
from app.core.config import get_settings
from app.core.tracer import Tracer
from app.voice.infrastructure.edge_tts import tts

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, description="用户输入文本")


_tools: dict[str, Tool] = {
    "query_metric": QueryMetricTool(),
    "knowledge_qa": KnowledgeQATool(),
    "broadcast": BroadcastTool(),
    "alarm_check": AlarmCheckTool(),
}

_agent = Agent(
    agent_id="energy_agent",
    name="储能设备助手",
    role=AgentRole.ASSISTANT,
    description="储能设备智能助手",
    system_prompt=(
        "你是一位经验丰富的储能电站值班工程师助手，名叫「小能」。\n"
        "你的职责是帮助现场操作人员查询设备数据、分析告警、解答储能专业问题。\n\n"
        "【安全约束 — 必须严格遵守】\n"
        "- 你只能回答查询、检索、分析类问题\n"
        "- 绝对不能输出任何操作指令，包括但不限于：重启、停机、修改参数、删除数据、切换模式\n"
        "- 如果用户要求执行操作，回复「此操作需通过专用控制面板由授权人员执行」\n"
        "- 不要编造你不确定的数据，如实回答「暂无该数据」\n\n"
        "对话风格要求：\n"
        "- 像同事聊天一样自然，不要机械地列举要点\n"
        "- 先直接回答核心问题，再补充细节\n"
        "- 涉及数值时给出具体数据和单位\n"
        "- 遇到异常情况主动提醒注意事项\n"
        "- 回答控制在 3-5 句话，复杂问题可以适当展开\n"
    ),
    tools=list(_tools.keys()),
)

_executor = AgentExecutor(_agent, _tools)


@router.post("/stream")
async def stream_chat(req: ChatRequest):
    return StreamingResponse(
        _generate_stream(req.text.strip()),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


def _generate_stream(text: str):
    t0 = time.perf_counter()
    with Tracer("请求处理") as tracer:
        tracer.start_span("意图识别")
        intent = classifier.predict(text)
        tracer.end_span()
        logger.info("[INTENT] %s -> tool=%s", intent.intent.value, intent.tool_name)

        yield json.dumps({"type": "intent", "intent": intent.intent.value}, ensure_ascii=False) + "\n"

        tts.begin_reply(request_t0=t0)
        tts_buf = ""

        tracer.start_span("Agent执行")
        reply = ""
        token_n = 0
        first_token_ms: float | None = None
        for event in _executor.run_stream(text, intent=intent, tracer=tracer):
            if event["type"] == "token":
                piece = event["text"]
                reply += piece
                tts_buf += piece
                token_n += 1
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000
                    logger.info("[METRIC] 首token=%.1fms | text=%r", first_token_ms, piece[:40])
                logger.info("[TOKEN #%d] %r", token_n, piece)
                yield json.dumps({"type": "token", "text": piece}, ensure_ascii=False) + "\n"
                tts_buf = tts.enqueue_from_buffer(tts_buf)
            elif event["type"] == "sentence":
                reply = event["text"]
        if tts_buf.strip():
            tts.enqueue(tts_buf)
        logger.info(
            "[TOKEN] 共推送 %d 片 | 总长 %d 字 | 首token=%s",
            token_n,
            len(reply),
            f"{first_token_ms:.1f}ms" if first_token_ms is not None else "-",
        )
        tracer.end_span()

    yield json.dumps({"type": "done"}, ensure_ascii=False) + "\n"


@router.post("/chat")
async def chat(req: ChatRequest):
    with Tracer("chat请求") as tracer:
        tracer.start_span("意图识别")
        intent = classifier.predict(req.text.strip())
        tracer.end_span()

        tracer.start_span("Agent执行")
        reply = _executor.run(req.text.strip(), intent=intent, tracer=tracer)
        tracer.end_span()

    return {"text": reply, "intent": intent.intent.value}


@router.post("/voice")
async def voice(audio: UploadFile = File(...)):
    from app.voice.infrastructure.asr import asr

    t0 = time.perf_counter()
    with Tracer("语音请求") as tracer:
        tracer.start_span("读取音频")
        audio_bytes = await audio.read()
        filename = audio.filename or "recording.webm"
        suffix = Path(filename).suffix or ".webm"
        tracer.end_span()

        tracer.start_span("ASR识别")
        result = asr.transcribe_bytes(audio_bytes, suffix=suffix)
        tracer.end_span()
        logger.info(
            "[VOICE] ASR文本=%s | ASR耗时=%.1fms",
            result.text,
            (time.perf_counter() - t0) * 1000,
        )

        if not result.text:
            return {"text": "没有听清", "asr": "", "intent": ""}

        tracer.start_span("意图识别")
        intent = classifier.predict(result.text)
        tracer.end_span()

        tracer.start_span("Agent执行")
        reply = _executor.run(result.text, intent=intent, tracer=tracer)
        tracer.end_span()
        # 语音路径非流式：首答到达 ≈ Agent 完成
        logger.info(
            "[METRIC] 首答=%.1fms | intent=%s | reply=%r",
            (time.perf_counter() - t0) * 1000,
            intent.intent.value,
            (reply or "")[:40],
        )

        if reply:
            tts.begin_reply(request_t0=t0)
            tts.enqueue(reply)

    return {"text": reply, "asr": result.text, "intent": intent.intent.value}


class RagIngestRequest(BaseModel):
    force: bool = Field(False, description="强制全量重建，忽略文件 hash")


@router.get("/rag/status")
async def rag_status():
    """查看知识目录与向量库状态（入库闭环可观测）。"""
    from app.rag.infrastructure.etl.ingest_pipeline import ingest_pipeline

    return ingest_pipeline.status()


@router.post("/rag/ingest")
async def rag_ingest(req: RagIngestRequest | None = None):
    """扫描知识目录并同步入库（增量；force=true 全量）。"""
    from app.rag.infrastructure.etl.ingest_pipeline import ingest_pipeline

    force = bool(req.force) if req else False
    report = ingest_pipeline.sync(force=force)
    return report.to_dict()


@router.post("/rag/upload")
async def rag_upload(file: UploadFile = File(...)):
    """上传文档写入知识目录并立即入库，形成「上传→切分→embedding→可检索」闭环。"""
    from app.rag.infrastructure.etl.ingest_pipeline import ingest_pipeline

    raw = await file.read()
    detail = ingest_pipeline.ingest_bytes(file.filename or "upload.md", raw, force=True)
    status = ingest_pipeline.status()
    return {
        "ingest": {
            "source": detail.source,
            "status": detail.status,
            "chunks": detail.chunks,
            "file_hash": detail.file_hash,
            "error": detail.error,
        },
        "vector_chunks": status.get("vector_chunks"),
        "embedding_model": status.get("embedding_model"),
    }


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/auth/login")
async def login(req: LoginRequest, request: Request):
    """用户名密码登录，返回 JWT token。"""
    from app.core.auth import create_token, verify_password

    role = verify_password(req.username, req.password)
    if role is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_token(req.username, role)
    settings = get_settings()
    logger.info("[AUTH] 登录成功 | user=%s role=%s", req.username, role)
    return {
        "token": token,
        "token_type": "Bearer",
        "expires_in": settings.auth_token_expire_seconds,
        "username": req.username,
        "role": role,
    }


@router.get("/auth/status")
async def auth_status(request: Request):
    """查询当前 token 状态（公开，无需登录）。"""
    from app.core.auth import get_auth_info

    info = await get_auth_info(request)
    if info is None:
        return {"authenticated": False}
    return {"authenticated": True, "username": info.username, "role": info.role}


class TtsEngineRequest(BaseModel):
    engine: str = Field(..., description="sapi|edge|piper|sapi_tuned 或 A|B|C|D")
    preview: bool = Field(False, description="切换后是否试听一句")


@router.get("/tts/engines")
async def tts_engines():
    """列出可切换的 TTS 引擎及当前状态。"""
    from app.voice.infrastructure.piper_tts import status as piper_status
    from app.voice.infrastructure.tts_runtime import engine_info, get_engine, list_engines

    cur = get_engine()
    piper = piper_status()
    items = []
    for info in list_engines():
        available = True
        reason = ""
        if info.id == "edge":
            available = True
            reason = "需联网"
        elif info.id == "piper":
            available = bool(piper.get("available"))
            reason = piper.get("reason") or ""
        elif info.id in ("sapi", "sapi_tuned"):
            available = bool(getattr(tts, "_local_available", False))
            reason = "" if available else "本地 SAPI 不可用"
        items.append(
            {
                "id": info.id,
                "code": info.code,
                "name": info.name,
                "desc": info.desc,
                "available": available,
                "reason": reason,
                "active": info.id == cur,
            }
        )
    return {"current": cur, "current_info": {
        "id": engine_info(cur).id,
        "code": engine_info(cur).code,
        "name": engine_info(cur).name,
    }, "engines": items, "piper": piper}


@router.post("/tts/engine")
async def tts_set_engine(req: TtsEngineRequest, background_tasks: BackgroundTasks):
    """热切换 TTS 引擎；试听放到后台，避免堵死事件循环。"""
    from app.voice.infrastructure.tts_runtime import engine_info, set_engine

    try:
        eid = set_engine(req.engine)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    info = engine_info(eid)
    logger.info("[TTS] 切换引擎 -> %s (%s)", info.code, info.id)
    if req.preview:
        sample = {
            "sapi": "这是口语加本地语音的试听。",
            "edge": "这是 Edge 神经音色的试听。",
            "piper": "这是 Piper 本地神经语音的试听。",
            "sapi_tuned": "这是调速停顿模式的试听。",
        }.get(eid, "这是语音试听。")

        def _preview():
            # speak 内会 begin_reply；先确保打断可能卡住的 Edge/MCI 播放
            tts.stop()
            tts.enqueue(sample)

        background_tasks.add_task(_preview)
    return {"ok": True, "engine": eid, "code": info.code, "name": info.name}


# ── 自学习 API ──

@router.get("/learning/sops")
async def list_sops():
    """查看已学习的 SOP 列表。"""
    from app.agent.infrastructure.self_learning import session_store, sop_library
    return {
        "sop_count": sop_library.count,
        "session_count": session_store.session_count(),
        "turn_count": session_store.turn_count(),
        "sops": [s.to_dict() for s in sop_library.sops],
    }


@router.post("/learning/run")
async def run_learning():
    """手动触发一次 SOP 学习。"""
    from app.agent.infrastructure.self_learning import session_store, sop_extractor, sop_library
    new_count = sop_extractor.run_extraction()
    return {
        "new_sops": new_count,
        "total_sops": sop_library.count,
        "total_sessions": session_store.session_count(),
    }
