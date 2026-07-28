"""查询设备指标。"""

from __future__ import annotations

import logging
import time

from sqlmodel import select

from app.agent.domain.tool import Tool, ToolResult
from app.core.database import get_session
from app.core.models import MetricTable
from app.voice.infrastructure.spoken_zh import speak_all_metrics, speak_metric_value

logger = logging.getLogger(__name__)

_METRIC_ALIASES: list[tuple[str, list[str]]] = [
    ("voltage", ["电压"]),
    ("current", ["电流"]),
    ("soc", ["SOC", "soc", "电量"]),
    ("temperature", ["温度"]),
    ("power", ["功率"]),
]


class QueryMetricTool(Tool):
    name = "query_metric"
    description = "查询设备指标数据，如电压、电流、SOC、温度、功率"
    parameters = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "用户原话，用于解析指标"},
            "metric": {"type": "string", "description": "指标: voltage/current/soc/temperature/power/all"},
            "device_id": {"type": "string", "description": "设备ID，可选"},
        },
        "required": [],
    }

    def execute(
        self,
        question: str = "",
        metric: str = "",
        device_id: str | None = None,
        **kwargs,
    ) -> ToolResult:
        t0 = time.time()
        metric = metric or self._parse_metric(question) or "all"
        try:
            with get_session() as session:
                stmt = select(MetricTable).order_by(MetricTable.recorded_at.desc()).limit(1)
                if device_id:
                    stmt = stmt.where(MetricTable.device_id == device_id)
                result = session.exec(stmt).first()

                logger.info(
                    "[DB] 查询 | %.1fms | metric=%s | 设备=%s",
                    (time.time() - t0) * 1000,
                    metric,
                    device_id or "全部",
                )

                if not result:
                    return ToolResult(success=True, output="暂时查不到设备数据。")

                if metric == "all":
                    output = speak_all_metrics(
                        voltage=result.voltage,
                        current=result.current,
                        soc=result.soc,
                        temperature=result.temperature,
                        power=result.power,
                    )
                else:
                    value = getattr(result, metric, None)
                    output = speak_metric_value(metric, value) + "。"

                return ToolResult(success=True, output=output)
        except Exception as exc:
            logger.error("[DB] 失败 | %.1fms | %s", (time.time() - t0) * 1000, exc)
            return ToolResult(success=False, output="", error=str(exc))

    @staticmethod
    def _parse_metric(question: str) -> str | None:
        if not question:
            return None
        hits = [name for name, words in _METRIC_ALIASES if any(w in question for w in words)]
        if len(hits) == 1:
            return hits[0]
        return "all" if hits else None
