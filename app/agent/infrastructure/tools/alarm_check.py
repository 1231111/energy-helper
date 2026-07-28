"""告警检查工具。"""

from __future__ import annotations

from sqlmodel import select

from app.agent.domain.tool import Tool, ToolResult
from app.core.database import get_session
from app.core.models import AlarmTable
from app.voice.infrastructure.spoken_zh import speak_alarms


class AlarmCheckTool(Tool):
    name = "alarm_check"
    description = "检查设备是否有告警信息"
    parameters = {
        "type": "object",
        "properties": {
            "device_id": {"type": "string", "description": "设备ID，可选"},
        },
    }

    def execute(self, device_id: str = None, **kwargs) -> ToolResult:
        try:
            with get_session() as session:
                stmt = select(AlarmTable).where(AlarmTable.status == "active")
                if device_id:
                    stmt = stmt.where(AlarmTable.device_id == device_id)
                stmt = stmt.order_by(AlarmTable.occurred_at.desc()).limit(5)

                alarms = session.exec(stmt).all()
                return ToolResult(success=True, output=speak_alarms(alarms))
        except Exception as exc:
            return ToolResult(success=False, output="", error=str(exc))
