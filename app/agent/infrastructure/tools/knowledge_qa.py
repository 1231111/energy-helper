"""知识问答工具 — 智能路由：检索质量高直出，质量低走 LLM 改写。"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass

from app.agent.domain.tool import Tool, ToolResult
from app.core.config import get_settings
from app.core.llm_client import llm_client
from app.rag.infrastructure.retriever.hybrid_retriever import retriever

logger = logging.getLogger(__name__)

_MD_NOISE = re.compile(r"[#*`>|]+")
_BULLET = re.compile(r"(?m)^\s*[-*•]\s+")
_MULTI_SPACE = re.compile(r"\s+")
_EN_ABBR = re.compile(r"\b([A-Z]{2,})\b")
_HEADING = re.compile(r"(?m)^#{1,6}\s+(.+)$")
_BARE_TERM = re.compile(r"^[\w\u4e00-\u9fff]{2,15}$")

_HOW_PATTERN = re.compile(
    r"(如何|怎么|怎样|怎么办|怎么处理|步骤|流程|方法|区别|对比|比较|优缺点|原因|为什么)",
)


def _extract_query_keywords(question: str) -> list[str]:
    """从问题中提取核心关键词（英文缩写 + 中文实词）。"""
    kws: list[str] = []
    for m in re.finditer(r"[A-Za-z]{2,}\d*", question):
        kws.append(m.group(0).upper())
    for m in re.finditer(r"[\u4e00-\u9fff]{2,}", question):
        w = m.group(0)
        for noise in ("是什么", "是啥", "什么意思", "怎么样", "如何", "怎么", "什么", "请问", "请教"):
            w = w.replace(noise, "")
        if len(w) >= 2:
            kws.append(w)
    return kws


def _speakable(text: str, limit: int) -> str:
    """把知识库 Markdown 整理成流畅的口语化文本。"""
    t = text.replace("\r\n", "\n")

    t = _HEADING.sub(r"关于\1，", t)

    t = _BULLET.sub("", t)
    t = _MD_NOISE.sub("", t)

    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]

    result_parts: list[str] = []
    pending_terms: list[str] = []

    for line in lines:
        if _BARE_TERM.match(line) and len(line) <= 15:
            pending_terms.append(line)
            continue

        if pending_terms:
            result_parts.append("、".join(pending_terms))
            pending_terms.clear()

        line = line.rstrip("，,、 ")
        if line and not line[-1] in "。！？!?；;，,、：:）)":
            line += "。"
        result_parts.append(line)

    if pending_terms:
        result_parts.append("、".join(pending_terms) + "。")

    t = "".join(result_parts)

    # 括号展开：SOH（State of Health，健康状态）→ SOH，即健康状态，
    # 先处理"英文全称，中文释义"模式，只保留中文释义
    t = re.sub(r"[（(]\s*[A-Za-z\s]+[,，]\s*([^)）]+?)\s*[)）]", r"，即\1，", t)
    # 其余括号内容直接展开
    t = t.replace("（", "，即").replace("）", "，")
    t = t.replace("(", "，即").replace(")", "，")
    t = re.sub(r"，{2,}", "，", t)
    t = re.sub(r"。{2,}", "。", t)
    t = re.sub(r"，。", "。", t)
    t = _MULTI_SPACE.sub("", t).strip()

    if limit > 0 and len(t) > limit:
        cut = t[:limit]
        last_punct = max(cut.rfind("。"), cut.rfind("，"), cut.rfind("；"))
        if last_punct > limit * 0.5:
            t = cut[:last_punct + 1]
        else:
            t = cut.rstrip("，,、；; ") + "。"

    return t


# ---------------------------------------------------------------------------
#  智能路由：判断检索结果能否直出
# ---------------------------------------------------------------------------

@dataclass
class _RouteDecision:
    use_llm: bool
    reason: str
    confidence: float  # 0~1, higher = more confident about the decision


def _should_use_llm(question: str, chunk_content: str, retrieval_score: float) -> _RouteDecision:
    """根据多维信号判断是直出还是走 LLM。

    直出条件（全部满足才直出）:
      1. chunk 较短（<200字）—— 说明精准命中了独立段落
      2. 关键词密度高 —— chunk 确实在讲用户问的东西
      3. 问题是简单定义型（"什么是X"）而非复杂推理型（"如何处理X"）
      4. chunk 内概念数少 —— 不是多概念混杂

    否则走 LLM 改写。
    """
    keywords = _extract_query_keywords(question)
    content_upper = chunk_content.upper()
    chunk_len = len(chunk_content)

    # --- 信号 1: chunk 长度 ---
    # 短 chunk = 精准命中单一概念
    len_score = 1.0 if chunk_len < 150 else (0.7 if chunk_len < 250 else 0.3)

    # --- 信号 2: 关键词密度 ---
    if keywords:
        hit_count = sum(content_upper.count(kw.upper()) for kw in keywords)
        density = hit_count / max(chunk_len, 1) * 100
        density_score = min(density * 5, 1.0)  # density ~0.2 = 1.0
    else:
        density_score = 0.3

    # --- 信号 3: 问题复杂度 ---
    is_definition = bool(re.search(r"(什么是|是什么|是啥|什么意思|含义)", question))
    is_complex = bool(_HOW_PATTERN.search(question))
    complexity_score = 1.0 if is_definition else (0.3 if is_complex else 0.6)

    # --- 信号 4: chunk 内概念数（markdown heading 数量）---
    heading_count = len(_HEADING.findall(chunk_content))
    concept_score = 1.0 if heading_count <= 1 else (0.5 if heading_count == 2 else 0.2)

    # --- 综合决策 ---
    # 加权平均：长度 30% + 密度 30% + 复杂度 20% + 概念数 20%
    confidence = (
        len_score * 0.30
        + density_score * 0.30
        + complexity_score * 0.20
        + concept_score * 0.20
    )

    # 阈值：>0.65 直出，否则走 LLM
    use_llm = confidence < 0.65

    reason_parts = []
    if chunk_len >= 250:
        reason_parts.append(f"chunk较长({chunk_len}字)")
    if density_score < 0.5:
        reason_parts.append("关键词密度低")
    if is_complex:
        reason_parts.append("复杂问题")
    if heading_count > 1:
        reason_parts.append(f"多概念混杂({heading_count}个标题)")

    if use_llm:
        reason = "需LLM改写: " + "、".join(reason_parts) if reason_parts else "需LLM改写: 综合评分偏低"
    else:
        reason = "直出: 精准命中"

    return _RouteDecision(use_llm=use_llm, reason=reason, confidence=confidence)


class KnowledgeQATool(Tool):
    name = "knowledge_qa"
    description = "回答储能设备相关的专业知识问题"
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "用户的知识问题"},
        },
        "required": ["question"],
    }

    def _retrieve(self, question: str):
        """检索并返回 (best_doc, all_docs, retrieval_score)。"""
        settings = get_settings()
        top_k = settings.knowledge_qa_top_k
        docs = retriever.search(question, top_k=top_k)
        logger.info(
            "[RAG][问答] question=%s | retrieved=%d | top_k=%d",
            question[:80],
            len(docs),
            top_k,
        )
        if not docs:
            return None, [], 0.0

        best = self._pick_best_chunk(question, docs)
        score = max(d.score for d in docs) if docs else 0.0
        return best, docs, score

    @staticmethod
    def _pick_best_chunk(question: str, docs) -> str:
        if len(docs) == 1:
            return docs[0].content or ""

        keywords = _extract_query_keywords(question)
        if not keywords:
            return docs[0].content or ""

        best_doc = docs[0]
        best_score = -1.0

        for doc in docs:
            content = doc.content or ""
            upper = content.upper()
            hits = sum(1 for kw in keywords if kw.upper() in upper)
            density = hits / max(len(content), 1) * 1000
            score = hits * 10 + density
            if score > best_score:
                best_score = score
                best_doc = doc

        return best_doc.content or ""

    @staticmethod
    def _wrap_direct_answer(question: str, answer: str) -> str:
        """direct 模式加自然引导语，避免重复"关于"。"""
        if answer.startswith("关于"):
            return answer
        q = question.strip().rstrip("？?。！!")
        if len(q) > 20:
            q = q[:20]
        return f"关于{q}，{answer}"

    def _build_messages(self, question: str, context: str) -> list[dict]:
        return [
            {
                "role": "system",
                "content": "你是储能设备专业助手。根据参考资料用2-3句话简洁回答用户问题，不要编造信息。",
            },
            {
                "role": "user",
                "content": f"参考资料:\n{context}\n\n问题: {question}",
            },
        ]

    def _resolve_mode(self, question: str, chunk_content: str, score: float) -> _RouteDecision:
        """根据配置和检索质量决定走 direct 还是 LLM。"""
        settings = get_settings()
        mode = settings.knowledge_qa_mode

        if mode == "llm":
            return _RouteDecision(use_llm=True, reason="配置强制LLM", confidence=1.0)
        if mode == "direct":
            return _RouteDecision(use_llm=False, reason="配置强制直出", confidence=1.0)

        # mode == "auto" (default): 智能判断
        return _should_use_llm(question, chunk_content, score)

    def execute(self, question: str = "", **kwargs) -> ToolResult:
        try:
            best_content, docs, score = self._retrieve(question)
            if not best_content:
                return ToolResult(success=True, output="知识库中暂无相关信息")

            settings = get_settings()
            truncate = settings.knowledge_qa_truncate
            decision = self._resolve_mode(question, best_content, score)

            logger.info(
                "[RAG][路由] %s | conf=%.2f | chunk=%d字 | question=%s",
                decision.reason, decision.confidence, len(best_content), question[:40],
            )

            if decision.use_llm:
                messages = self._build_messages(question, best_content)
                reply = llm_client.chat(messages, max_tokens=settings.knowledge_qa_max_tokens, fast=True)
                return ToolResult(success=True, output=reply)

            spoken = _speakable(best_content, truncate)
            out = self._wrap_direct_answer(question, spoken)
            return ToolResult(success=True, output=out)
        except Exception as exc:
            return ToolResult(success=False, output="", error=str(exc))

    def execute_stream(self, question: str = "", **kwargs) -> Iterator[str]:
        best_content, docs, score = self._retrieve(question)
        if not best_content:
            yield "知识库中暂无相关信息"
            return

        settings = get_settings()
        truncate = settings.knowledge_qa_truncate
        decision = self._resolve_mode(question, best_content, score)

        logger.info(
            "[RAG][路由] %s | conf=%.2f | chunk=%d字 | question=%s",
            decision.reason, decision.confidence, len(best_content), question[:40],
        )

        if decision.use_llm:
            messages = self._build_messages(question, best_content)
            yield from llm_client.chat_stream(messages, max_tokens=settings.knowledge_qa_max_tokens, fast=True)
            return

        spoken = _speakable(best_content, truncate)
        out = self._wrap_direct_answer(question, spoken)
        yield out
