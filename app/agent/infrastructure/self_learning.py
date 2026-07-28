"""自学习系统 — PostgreSQL 持久化 + 定时 SOP 提炼 + 意图关联注入。

数据流：
1. 每轮对话保存到 PostgreSQL（chat_sessions / chat_turns 表）
2. 自动检测纠正信号，标记 session
3. 定时线程（1h）扫描纠正型 session → 提炼 SOP → 写入 learned_sops 表
4. 查询时按意图+关键词检索 SOP → 注入 system prompt
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from sqlmodel import Field, SQLModel, select

logger = logging.getLogger(__name__)

# 用户纠正信号词
_CORRECTION_RE = re.compile(
    r"(不对|不是这样|错了|不准确|不正确|说错|回答错|答错|"
    r"应该是|正确的是|其实是|实际上|我说的是|我的意思是|"
    r"重新|再来|换一个|你搞错|你理解错|不是我要的|"
    r"补充一下|另外|还有|而且|不够|太笼统|不具体|再详细)",
)

_POSITIVE_RE = re.compile(
    r"(对了?$|对的|没错|正确|可以|好的|谢谢|感谢|明白了|懂了|这就对了|很好|不错)",
)


# ── SQLModel 表定义 ──

class ChatSession(SQLModel, table=True):
    __tablename__ = "chat_sessions"
    session_id: str = Field(primary_key=True, max_length=32)
    intent: str = Field(default="", max_length=64)
    topic: str = Field(default="", max_length=200)
    has_corrections: bool = Field(default=False)
    correction_count: int = Field(default=0)
    resolved: bool = Field(default=False)
    sop_extracted: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class ChatTurn(SQLModel, table=True):
    __tablename__ = "chat_turns"
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: str = Field(max_length=32, index=True)
    role: str = Field(max_length=16)
    content: str
    is_correction: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.now)


class LearnedSOP(SQLModel, table=True):
    __tablename__ = "learned_sops"
    sop_id: str = Field(primary_key=True, max_length=64)
    trigger_desc: str = Field(max_length=200)
    intent: str = Field(default="", max_length=64, index=True)
    keywords: str = Field(default="[]")  # JSON array
    steps: str = Field(default="")
    prompt: str = Field(default="")
    source_sessions: str = Field(default="[]")  # JSON array
    confidence: float = Field(default=0.5)
    use_count: int = Field(default=0)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


# ── 运行时数据结构 ──

@dataclass
class SOPResult:
    sop_id: str
    trigger: str
    intent: str = ""
    keywords: list[str] = field(default_factory=list)
    steps: str = ""
    prompt: str = ""
    confidence: float = 0.5
    use_count: int = 0

    def to_dict(self) -> dict:
        return {
            "sop_id": self.sop_id, "trigger": self.trigger,
            "intent": self.intent, "keywords": self.keywords,
            "steps": self.steps, "prompt": self.prompt,
            "confidence": self.confidence, "use_count": self.use_count,
        }


# ── 存储层 ──

class SessionStore:
    """会话存储 — PostgreSQL 持久化。"""

    def add_turn(self, session_id: str, role: str, content: str, intent: str = ""):
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return

        now = datetime.now()
        try:
            with get_session() as db:
                session = db.get(ChatSession, session_id)
                if not session:
                    session = ChatSession(
                        session_id=session_id,
                        intent=intent,
                        topic=content[:200] if role == "user" else "",
                        created_at=now, updated_at=now,
                    )
                    db.add(session)
                    db.flush()

                is_correction = False
                if role == "user":
                    existing_turns = db.exec(
                        select(ChatTurn).where(ChatTurn.session_id == session_id)
                    ).first()
                    if existing_turns:
                        is_correction = bool(_CORRECTION_RE.search(content))
                        if is_correction:
                            session.has_corrections = True
                            session.correction_count += 1
                        if _POSITIVE_RE.search(content):
                            session.resolved = True
                    if intent and not session.intent:
                        session.intent = intent

                db.add(ChatTurn(
                    session_id=session_id, role=role, content=content,
                    is_correction=is_correction, created_at=now,
                ))
                session.updated_at = now
                db.add(session)
                db.commit()
        except Exception as exc:
            logger.debug("[自学习] session 写入失败: %s", exc)

    def get_corrective_sessions(self) -> list[dict]:
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return []

        try:
            with get_session() as db:
                sessions = db.exec(
                    select(ChatSession).where(
                        ChatSession.has_corrections == True,  # noqa: E712
                        ChatSession.sop_extracted == False,  # noqa: E712
                    )
                ).all()

                results = []
                for s in sessions:
                    turns = db.exec(
                        select(ChatTurn).where(ChatTurn.session_id == s.session_id).order_by(ChatTurn.id)
                    ).all()
                    results.append({
                        "session_id": s.session_id,
                        "intent": s.intent,
                        "topic": s.topic,
                        "correction_count": s.correction_count,
                        "resolved": s.resolved,
                        "turns": [
                            {"role": t.role, "content": t.content, "is_correction": t.is_correction}
                            for t in turns
                        ],
                    })
                return results
        except Exception as exc:
            logger.debug("[自学习] 查询纠正 session 失败: %s", exc)
            return []

    def mark_sop_extracted(self, session_id: str):
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return
        try:
            with get_session() as db:
                session = db.get(ChatSession, session_id)
                if session:
                    session.sop_extracted = True
                    db.add(session)
                    db.commit()
        except Exception as exc:
            logger.debug("[自学习] 标记 sop_extracted 失败: %s", exc)

    def session_count(self) -> int:
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return 0
        try:
            with get_session() as db:
                from sqlmodel import func
                return db.exec(select(func.count()).select_from(ChatSession)).one()
        except Exception:
            return 0

    def turn_count(self) -> int:
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return 0
        try:
            with get_session() as db:
                from sqlmodel import func
                return db.exec(select(func.count()).select_from(ChatTurn)).one()
        except Exception:
            return 0


class SOPLibrary:
    """SOP 知识库 — PostgreSQL 持久化 + 按意图/关键词检索。"""

    def add_or_update(self, sop_id: str, trigger: str, intent: str,
                      keywords: list[str], steps: str, prompt: str,
                      source_sessions: list[str], confidence: float):
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return
        now = datetime.now()
        try:
            with get_session() as db:
                existing = db.get(LearnedSOP, sop_id)
                if existing:
                    existing.trigger_desc = trigger
                    existing.intent = intent
                    existing.keywords = json.dumps(keywords, ensure_ascii=False)
                    existing.steps = steps
                    existing.prompt = prompt
                    existing.source_sessions = json.dumps(source_sessions, ensure_ascii=False)
                    existing.confidence = confidence
                    existing.updated_at = now
                    db.add(existing)
                    logger.info("[自学习] SOP 更新 | id=%s | trigger=%s", sop_id, trigger[:40])
                else:
                    db.add(LearnedSOP(
                        sop_id=sop_id, trigger_desc=trigger, intent=intent,
                        keywords=json.dumps(keywords, ensure_ascii=False),
                        steps=steps, prompt=prompt,
                        source_sessions=json.dumps(source_sessions, ensure_ascii=False),
                        confidence=confidence, created_at=now, updated_at=now,
                    ))
                    logger.info("[自学习] SOP 新增 | id=%s | trigger=%s", sop_id, trigger[:40])
                db.commit()
        except Exception as exc:
            logger.warning("[自学习] SOP 写入失败: %s", exc)

    def search(self, query: str, intent: str = "", top_k: int = 2) -> list[SOPResult]:
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return []

        try:
            with get_session() as db:
                rows = db.exec(select(LearnedSOP)).all()

            query_upper = query.upper()
            scored: list[tuple[float, SOPResult]] = []

            for row in rows:
                kws = json.loads(row.keywords or "[]")
                sr = SOPResult(
                    sop_id=row.sop_id, trigger=row.trigger_desc,
                    intent=row.intent or "", keywords=kws,
                    steps=row.steps, prompt=row.prompt or "",
                    confidence=row.confidence, use_count=row.use_count,
                )
                score = 0.0
                if intent and sr.intent and sr.intent == intent:
                    score += 5.0
                for kw in kws:
                    if kw.upper() in query_upper:
                        score += 3.0
                trigger_words = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{2,}", sr.trigger)
                for tw in trigger_words:
                    if tw.upper() in query_upper:
                        score += 1.0
                score += sr.confidence * 0.5
                score += min(sr.use_count * 0.1, 1.0)
                if score > 1.0:
                    scored.append((score, sr))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [s for _, s in scored[:top_k]]
        except Exception as exc:
            logger.debug("[自学习] SOP 检索失败: %s", exc)
            return []

    def record_use(self, sop_id: str):
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return
        try:
            with get_session() as db:
                row = db.get(LearnedSOP, sop_id)
                if row:
                    row.use_count += 1
                    db.add(row)
                    db.commit()
        except Exception:
            pass

    @property
    def count(self) -> int:
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return 0
        try:
            with get_session() as db:
                from sqlmodel import func
                return db.exec(select(func.count()).select_from(LearnedSOP)).one()
        except Exception:
            return 0

    @property
    def sops(self) -> list[SOPResult]:
        from app.core.database import get_session, is_db_available
        if not is_db_available():
            return []
        try:
            with get_session() as db:
                rows = db.exec(select(LearnedSOP).order_by(LearnedSOP.updated_at.desc())).all()
            return [
                SOPResult(
                    sop_id=r.sop_id, trigger=r.trigger_desc,
                    intent=r.intent or "", keywords=json.loads(r.keywords or "[]"),
                    steps=r.steps, prompt=r.prompt or "",
                    confidence=r.confidence, use_count=r.use_count,
                )
                for r in rows
            ]
        except Exception:
            return []


# ── SOP 提取器 ──

class SOPExtractor:
    """从纠正型会话中提炼 SOP 并生成提示词。"""

    def __init__(self, session_store: SessionStore, sop_library: SOPLibrary):
        self._sessions = session_store
        self._library = sop_library

    def extract_from_session(self, session: dict) -> dict | None:
        turns = session.get("turns", [])
        if len(turns) < 4:
            return None

        first_question = ""
        corrections: list[str] = []
        final_answer = ""
        keywords: list[str] = []

        for turn in turns:
            if turn["role"] == "user":
                if not first_question:
                    first_question = turn["content"]
                if turn.get("is_correction"):
                    corrections.append(turn["content"])
                for m in re.finditer(r"[A-Za-z]{2,}\d*", turn["content"]):
                    kw = m.group(0).upper()
                    if kw not in keywords:
                        keywords.append(kw)
                for m in re.finditer(r"[\u4e00-\u9fff]{2,4}", turn["content"]):
                    w = m.group(0)
                    for noise in ("是什么", "什么", "怎么", "如何", "请问", "帮我", "我要", "不对", "应该"):
                        w = w.replace(noise, "")
                    if len(w) >= 2 and w not in keywords:
                        keywords.append(w)

        for turn in reversed(turns):
            if turn["role"] == "assistant" and turn["content"]:
                final_answer = turn["content"]
                break

        if not first_question or not final_answer or not corrections:
            return None

        steps_parts = [f"问题类型：{first_question[:60]}"]
        steps_parts.append("纠正要点：")
        for i, c in enumerate(corrections[:5], 1):
            steps_parts.append(f"  {i}. {c[:100]}")
        steps_parts.append(f"正确回答：{final_answer[:300]}")

        prompt = (
            f"【经验规则】当用户问到「{first_question[:30]}」相关问题时，"
            f"注意以下要点：{'；'.join(c[:40] for c in corrections[:3])}。"
            f"参考回答：{final_answer[:150]}"
        )

        return {
            "trigger": first_question[:60],
            "intent": session.get("intent", ""),
            "keywords": keywords[:10],
            "steps": "\n".join(steps_parts),
            "prompt": prompt,
            "source_sessions": [session["session_id"]],
            "confidence": min(0.5 + session.get("correction_count", 1) * 0.1, 0.95),
        }

    def run_extraction(self) -> int:
        t0 = time.time()
        sessions = self._sessions.get_corrective_sessions()
        new_count = 0

        for session in sessions:
            result = self.extract_from_session(session)
            if result:
                sid = session["session_id"]
                sop_id = f"sop_{sid[:8]}_{int(time.time()) % 10000}"
                self._library.add_or_update(
                    sop_id=sop_id, **result,
                )
                new_count += 1
            self._sessions.mark_sop_extracted(session["session_id"])

        elapsed = (time.time() - t0) * 1000
        logger.info(
            "[自学习] SOP 提取完成 | 待处理=%d | 新增=%d | 总计=%d | %.1fms",
            len(sessions), new_count, self._library.count, elapsed,
        )
        return new_count


# ── 定时调度 ──

class SelfLearningScheduler:
    def __init__(self, extractor: SOPExtractor, interval_s: int = 3600):
        self._extractor = extractor
        self._interval = interval_s
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="self-learning")
        self._thread.start()
        logger.info("[自学习] 调度器已启动 | interval=%ds", self._interval)

    def stop(self):
        self._running = False

    def _loop(self):
        time.sleep(60)
        while self._running:
            try:
                self._extractor.run_extraction()
            except Exception as exc:
                logger.error("[自学习] 提取异常: %s", exc)
            time.sleep(self._interval)

    def run_once(self) -> int:
        return self._extractor.run_extraction()


# ── 单例 ──
session_store = SessionStore()
sop_library = SOPLibrary()
sop_extractor = SOPExtractor(session_store, sop_library)
learning_scheduler = SelfLearningScheduler(sop_extractor, interval_s=3600)
