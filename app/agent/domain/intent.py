"""意图定义 — 与工具路由一一对应。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class IntentType(str, Enum):
    DATA_QUERY = "data_query"
    ALARM_CHECK = "alarm_check"
    KNOWLEDGE_QA = "knowledge_qa"
    METRIC_BROADCAST = "metric_broadcast"
    CHITCHAT = "chitchat"
    OFF_TOPIC = "off_topic"  # 非储能领域话题，直接拒绝


# 意图 → 工具名（闲聊/越界无工具）
INTENT_TOOL: dict[IntentType, str | None] = {
    IntentType.DATA_QUERY: "query_metric",
    IntentType.ALARM_CHECK: "alarm_check",
    IntentType.KNOWLEDGE_QA: "knowledge_qa",
    IntentType.METRIC_BROADCAST: "broadcast",
    IntentType.CHITCHAT: None,
    IntentType.OFF_TOPIC: None,
}


@dataclass
class IntentResult:
    intent: IntentType
    confidence: float
    raw_text: str = ""
    slots: dict = field(default_factory=dict)  # 槽位：device_id, metric, alarm_type 等

    @property
    def tool_name(self) -> str | None:
        return INTENT_TOOL.get(self.intent)
