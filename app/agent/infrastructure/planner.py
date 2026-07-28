"""任务规划器 — 带性能追踪。"""

from __future__ import annotations

import json
import logging
import re
import time

from app.agent.domain.task import Task, TaskStep, TaskType
from app.agent.domain.tool import Tool
from app.core.llm_client import llm_client
from app.core.tracer import Tracer

logger = logging.getLogger(__name__)


class ReActPlanner:
    """ReAct 规划器。"""

    def __init__(self, tools: dict[str, Tool]):
        self._tools = tools

    def plan_and_execute(self, task: Task, tracer: Tracer = None) -> str:
        """执行 ReAct 循环。"""
        if tracer is None:
            tracer = Tracer("ReAct")

        tools_desc = "\n".join([f"- {t.name}: {t.description}" for t in self._tools.values()])
        system_prompt = f"""你是储能设备智能助手。使用以下工具回答问题:

{tools_desc}

按格式输出:
Thought: 分析问题
Action: 工具名
Action Input: {{"参数": "值"}}
Observation: 工具结果
...
Final Answer: 最终回答"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task.query},
        ]

        max_iter = 5
        for i in range(max_iter):
            # LLM 推理
            tracer.start_span(f"LLM推理(第{i+1}轮)")
            t0 = time.time()
            response = llm_client.chat(messages)
            logger.info("🤖 LLM推理 | 第%d轮 | %.1fms", i+1, (time.time() - t0) * 1000)
            tracer.end_span()

            # 解析输出
            tracer.start_span("解析输出")
            step = self._parse_step(response)
            tracer.end_span()

            if step.action and step.action in self._tools:
                # 工具调用
                tracer.start_span(f"工具调用: {step.action}")
                t0 = time.time()
                tool = self._tools[step.action]
                result = tool.execute(**step.action_input)
                step.observation = result.output if result.success else f"错误: {result.error}"
                logger.info("🔧 工具调用 | %s | %.1fms", step.action, (time.time() - t0) * 1000)
                tracer.end_span()

                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"Observation: {step.observation}"})
            else:
                return self._extract_answer(response)

            task.add_step(step)

            if "Final Answer" in response:
                return self._extract_answer(response)

        return "达到最大迭代次数，无法完成任务。"

    def _parse_step(self, response: str) -> TaskStep:
        thought = ""
        action = ""
        action_input = {}

        thought_match = re.search(r"Thought:\s*(.+?)(?=Action:|$)", response, re.DOTALL)
        if thought_match:
            thought = thought_match.group(1).strip()

        action_match = re.search(r"Action:\s*(.+?)(?=Action Input:|$)", response, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()

        input_match = re.search(r"Action Input:\s*(\{.+?\})", response, re.DOTALL)
        if input_match:
            try:
                action_input = json.loads(input_match.group(1))
            except:
                pass

        return TaskStep(thought=thought, action=action, action_input=action_input)

    def _extract_answer(self, response: str) -> str:
        match = re.search(r"Final Answer:\s*(.+)", response, re.DOTALL)
        return match.group(1).strip() if match else response
