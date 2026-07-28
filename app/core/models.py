"""数据库表模型。"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlmodel import SQLModel, Field


class DeviceTable(SQLModel, table=True):
    __tablename__ = "devices"
    device_id: str = Field(primary_key=True, max_length=64)
    device_name: Optional[str] = None
    status: str = Field(default="online", max_length=32)


class MetricTable(SQLModel, table=True):
    __tablename__ = "device_metrics"
    id: Optional[int] = Field(default=None, primary_key=True)
    device_id: str = Field(foreign_key="devices.device_id", max_length=64)
    voltage: Optional[float] = None
    current: Optional[float] = None
    soc: Optional[float] = None
    temperature: Optional[float] = None
    power: Optional[float] = None
    recorded_at: datetime = Field(default_factory=datetime.now)


class AlarmTable(SQLModel, table=True):
    __tablename__ = "device_alarms"
    id: Optional[int] = Field(default=None, primary_key=True)
    device_id: str = Field(foreign_key="devices.device_id", max_length=64)
    alarm_type: Optional[str] = None
    level: Optional[str] = None
    message: Optional[str] = None
    occurred_at: datetime = Field(default_factory=datetime.now)
    status: str = Field(default="active", max_length=32)
