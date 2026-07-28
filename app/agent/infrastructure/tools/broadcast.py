"""指标播报工具。"""

from __future__ import annotations

from app.agent.domain.tool import Tool, ToolResult
from app.agent.infrastructure.tools.query_metric import QueryMetricTool
from app.voice.infrastructure.spoken_zh import speak_broadcast


class BroadcastTool(Tool):
    name = "broadcast"
    description = "语音播报当前设备运行指标"
    parameters = {}

    def execute(self, **kwargs) -> ToolResult:
        query_tool = QueryMetricTool()
        result = query_tool.execute(metric="all")
        if not result.success:
            return result

        return ToolResult(success=True, output=speak_broadcast(result.output))
