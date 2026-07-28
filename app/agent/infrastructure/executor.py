"""对话执行器 — 按意图路由到工具或 LLM，支持流式输出 + 多轮对话历史。"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator

from app.agent.domain.agent import Agent
from app.agent.domain.intent import IntentResult, IntentType
from app.agent.domain.memory import ConversationMemory, Memory, MemoryType
from app.agent.domain.tool import Tool
from app.agent.infrastructure.memory_store import memory_store
from app.core.config import get_settings
from app.core.llm_client import llm_client
from app.core.tracer import Tracer

logger = logging.getLogger(__name__)

_ANAPHORA_RE = re.compile(
    r"(我让你|你帮我|你去|你再|再帮|继续|接着|然后呢|"
    r"这个|那个|上面|刚才|前面|上一个|"
    r"为什么不|为啥不|你不是|不是说)",
)

_QUICK_GREETINGS: dict[str, str] = {
    "你好": "你好！我是小能，储能电站的值班助手。有什么可以帮你的？",
    "您好": "您好！我是小能，随时为您服务。",
    "hello": "你好！我是小能，有什么可以帮你的？",
    "hi": "嗨，我在呢，有什么需要？",
    "再见": "再见，设备运行顺利！",
    "拜拜": "拜拜，有事随时叫我。",
    "bye": "Bye! 设备有状况随时找我。",
}


class AgentExecutor:
    """按 IntentResult 执行：闲聊模板 / 工具 / LLM + 自学习 SOP 注入。"""

    def __init__(self, agent: Agent, tools: dict[str, Tool]):
        self._agent = agent
        self._tools = tools
        self._conversation = ConversationMemory()
        self._session_id: str = ""

        from app.agent.infrastructure.self_learning import session_store, sop_library
        self._session_store = session_store
        self._sop_library = sop_library

    def _resolve_anaphora(self, query: str) -> str:
        """指代消解：极短句含指代词/省略动词时，拼接上一轮问题作上下文。

        只对 ≤10 字的短句生效（"我让你查询""继续""然后呢"），
        避免完整句子（"帮我查询下天气"）被错误拼接。
        """
        q = query.strip()
        if len(q) > 10:
            return query
        if not _ANAPHORA_RE.search(q):
            return query

        last_user_msg = self._conversation.last_user_message()
        if not last_user_msg:
            return query

        resolved = f"{last_user_msg}（追问：{q}）"
        logger.info("[指代消解] %r -> %r", q, resolved[:60])
        return resolved

    def run(self, query: str, intent: IntentResult | None = None, tracer: Tracer | None = None) -> str:
        answer = ""
        for event in self.run_stream(query, intent=intent, tracer=tracer):
            if event.get("type") == "token":
                answer += event.get("text", "")
            elif event.get("type") == "sentence":
                answer = event.get("text", "") or answer
        return answer

    def run_stream(
        self,
        query: str,
        intent: IntentResult | None = None,
        tracer: Tracer | None = None,
    ) -> Iterator[dict]:
        if tracer is None:
            tracer = Tracer("Agent.run")

        # ── 指代消解：短句追问时补全上一轮上下文 ──
        resolved_query = self._resolve_anaphora(query)

        # ── 输入安全检查：拦截操作/修改/删除类指令 ──
        from app.core.guardrail import check_input
        input_check = check_input(resolved_query)
        if not input_check.safe:
            reject_msg = (
                f"抱歉，我只能执行查询和检索任务，无法执行「{input_check.reason}」。"
                "如需操作设备，请通过专用控制面板由授权人员执行。"
            )
            logger.warning("[SAFETY] 拒绝用户指令 | %s | text=%r", input_check.reason, query[:60])
            yield {"type": "token", "text": reject_msg}
            yield {"type": "sentence", "text": reject_msg}
            return

        if intent is None:
            from app.agent.infrastructure.classifier import classifier
            intent = classifier.predict(resolved_query)

        # ── 槽位提取：从查询中提取结构化参数 ──
        from app.agent.infrastructure.slot_extractor import slot_extractor
        slot_result = slot_extractor.extract(resolved_query, intent=intent.intent.value)
        if slot_result.has_slots:
            intent.slots = slot_result.raw_slots

        tracer.start_span("加载记忆")
        memory_context = memory_store.get_context(self._agent.agent_id)
        tracer.end_span()

        # ── 非领域话题直接拒绝，不走 LLM ──
        if intent.intent == IntentType.OFF_TOPIC:
            off_msg = "抱歉，我是储能电站的值班助手「小能」，只能回答储能设备相关的问题，比如电池状态、告警排查、运维知识等。这个问题不在我的能力范围内。"
            logger.info("[OFF_TOPIC] 拒绝非领域话题 | text=%r", query[:40])
            yield {"type": "token", "text": off_msg}
            yield {"type": "sentence", "text": off_msg}
            self._conversation.add("user", query)
            self._conversation.add("assistant", off_msg)
            return

        answer = ""
        try:
            quick = self._quick_greeting(query) if intent.intent == IntentType.CHITCHAT else None
            if quick:
                tracer.start_span("快捷问候")
                answer = quick
                yield {"type": "token", "text": answer}
                tracer.end_span()
            else:
                tracer.start_span("直接回答")
                for event in self._answer_stream(resolved_query, intent, memory_context, tracer):
                    if event["type"] == "token":
                        answer += event["text"]
                    yield event
                tracer.end_span()
        except Exception as exc:
            answer = f"处理失败: {exc}"
            yield {"type": "token", "text": answer}

        tracer.start_span("保存记忆")
        self._conversation.add("user", query)  # 保存原始输入
        self._conversation.add("assistant", answer)
        memory_store.save(
            self._agent.agent_id,
            Memory(
                content=f"Q: {query[:80]} A: {answer[:120]}",
                memory_type=MemoryType.LONG_TERM,
                importance=0.6,
            ),
        )

        # 自学习：记录到 session（含纠正检测）
        try:
            if not self._session_id:
                import uuid
                self._session_id = str(uuid.uuid4())[:8]
            self._session_store.add_turn(
                self._session_id, "user", query,
                intent=intent.intent.value if intent else "",
            )
            self._session_store.add_turn(self._session_id, "assistant", answer)
            self._session_store.save_session(self._session_id)
        except Exception as exc:
            logger.debug("[自学习] session 保存失败: %s", exc)

        tracer.end_span()
        yield {"type": "sentence", "text": answer}

    @staticmethod
    def _quick_greeting(query: str) -> str | None:
        """只匹配纯问候短语（≤4字），命中返回模板，否则返回 None 交给 LLM。"""
        q = query.strip().lower().rstrip("！!。.？?")
        if len(q) > 6:
            return None
        return _QUICK_GREETINGS.get(q)

    def _get_sop_context(self, query: str, intent: str = "") -> str:
        """检索已学习的 SOP，返回提示词片段注入 system prompt。"""
        try:
            matched = self._sop_library.search(query, intent=intent, top_k=2)
            if not matched:
                return ""
            # 直接用生成好的 prompt 片段
            parts = []
            for sop in matched:
                if sop.prompt:
                    parts.append(sop.prompt)
                else:
                    parts.append(f"【经验】{sop.trigger}：{sop.steps[:100]}")
                self._sop_library.record_use(sop.sop_id)
            context = "\n".join(parts)
            logger.info("[自学习] SOP 命中 %d 条 | intent=%s | query=%s", len(matched), intent, query[:40])
            return context
        except Exception as exc:
            logger.debug("[自学习] SOP 检索失败: %s", exc)
            return ""

    def _answer_stream(
        self,
        query: str,
        intent: IntentResult,
        memory_context: str,
        tracer: Tracer,
    ) -> Iterator[dict]:
        from app.core.guardrail import check, check_tool_result

        tool_name = intent.tool_name
        tool_kwargs: dict = {"question": query}
        if intent.slots:
            tool_kwargs["slots"] = intent.slots
            # 展开已知参数名供工具直接使用
            if "device_id" in intent.slots:
                tool_kwargs["device_id"] = intent.slots["device_id"]
            if "metric" in intent.slots:
                tool_kwargs["metric"] = intent.slots["metric"]

        if tool_name and tool_name in self._tools:
            tool = self._tools[tool_name]
            if tool_name == "knowledge_qa" and hasattr(tool, "execute_stream"):
                logger.info("[TOOL] 流式调用: %s (intent=%s) slots=%s",
                            tool_name, intent.intent.value, intent.slots or "{}")
                tracer.start_span(f"工具:{tool_name}")
                t0 = time.time()
                buf = ""
                for piece in tool.execute_stream(**tool_kwargs):
                    buf += piece
                    yield {"type": "token", "text": piece}
                logger.info("[TOOL] %s 完成 | %.1fms", tool_name, (time.time() - t0) * 1000)
                tracer.end_span()
                gr = check(buf, context="knowledge_qa")
                if not gr.passed:
                    logger.warning("[GUARDRAIL] 知识QA输出被拦截: %s", gr.blocked_reason)
                    yield {"type": "token", "text": "\n" + gr.output}
                return

            logger.info("[TOOL] 调用: %s (intent=%s) slots=%s",
                        tool_name, intent.intent.value, intent.slots or "{}")
            tracer.start_span(f"工具:{tool_name}")
            t0 = time.time()
            result = tool.execute(**tool_kwargs)
            logger.info("[TOOL] %s 完成 | %.1fms", tool_name, (time.time() - t0) * 1000)
            tracer.end_span()
            if result.success and result.output:
                gr = check_tool_result(tool_name, result.output)
                output = gr.output
                yield {"type": "token", "text": output}
                return

        settings = get_settings()
        system_prompt = self._agent.system_prompt
        if memory_context:
            system_prompt += f"\n\n{memory_context}"

        # 自学习 SOP 注入：按意图+关键词检索匹配的已学习规程
        sop_context = self._get_sop_context(query, intent=intent.intent.value if intent else "")
        if sop_context:
            system_prompt += f"\n\n{sop_context}"

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        history = self._conversation.build_chat_messages(
            keep_recent=settings.chat_history_rounds,
        )
        messages.extend(history)
        messages.append({"role": "user", "content": query})

        tracer.start_span("LLM流式调用")
        t0 = time.time()
        llm_buf = ""
        for piece in llm_client.chat_stream(messages, max_tokens=settings.chat_max_tokens):
            llm_buf += piece
            yield {"type": "token", "text": piece}
        logger.info("[LLM] 流式调用 | %.1fms | history_msgs=%d", (time.time() - t0) * 1000, len(history))
        tracer.end_span()
        gr = check(llm_buf, context="general")
        if not gr.passed:
            logger.warning("[GUARDRAIL] LLM输出被拦截: %s", gr.blocked_reason)
            yield {"type": "token", "text": "\n[系统] " + gr.output}
