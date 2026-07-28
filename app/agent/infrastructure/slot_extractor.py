"""槽位提取器 — 从用户查询中提取结构化参数。

当前方案：正则规则 + 词典匹配（零训练数据即可运行）。
后续可升级为 BERT+CRF 联合建模（需 200-300 条标注数据）。

示例：
  "查下3号电池的SOC" → {device_id: "3号", device_type: "电池", metric: "SOC"}
  "1号PCS过压告警" → {device_id: "1号", device_type: "PCS", alarm_type: "过压"}
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class SlotResult:
    """槽位提取结果。"""
    device_id: str = ""       # "3号", "A柜"
    device_type: str = ""     # "电池", "PCS", "BMS"
    metric: str = ""          # "SOC", "电压", "温度"
    alarm_type: str = ""      # "过压", "过温", "通信异常"
    time_range: str = ""      # "今天", "本周", "最近1小时"
    raw_slots: dict = field(default_factory=dict)

    @property
    def has_slots(self) -> bool:
        return bool(self.device_id or self.device_type or self.metric
                     or self.alarm_type or self.time_range)


# ── 词典 ──

_DEVICE_TYPES = {
    "电池": "电池", "电池组": "电池", "电芯": "电芯", "电池簇": "电池簇",
    "pcs": "PCS", "变流器": "PCS", "逆变器": "PCS",
    "bms": "BMS", "电池管理": "BMS",
    "ems": "EMS", "能量管理": "EMS",
    "变压器": "变压器", "空调": "空调", "hvac": "HVAC",
    "储能柜": "储能柜", "储能舱": "储能舱",
}

_METRICS = {
    "soc": "SOC", "荷电状态": "SOC", "电量": "SOC",
    "soh": "SOH", "健康状态": "SOH",
    "电压": "电压", "电流": "电流", "功率": "功率",
    "温度": "温度", "频率": "频率", "容量": "容量",
    "发电量": "发电量", "充电量": "充电量", "放电量": "放电量",
    "效率": "效率", "倍率": "倍率",
}

_ALARM_TYPES = {
    "过压": "过压", "欠压": "欠压",
    "过流": "过流", "过温": "过温", "低温": "低温",
    "通信异常": "通信异常", "通信故障": "通信故障",
    "绝缘": "绝缘故障", "漏电": "漏电",
    "过充": "过充", "过放": "过放",
    "短路": "短路", "断路": "断路",
}

_TIME_RANGES = {
    "今天": "今天", "昨天": "昨天", "本周": "本周", "本月": "本月",
    "今日": "今天", "上周": "上周", "上月": "上月",
    "最近": "最近",
}

# ── 正则 ──

_DEVICE_ID_RE = re.compile(
    r"([A-Za-z]?[0-9]+\s*号|[A-Z]\s*[柜舱组]|#\s*\d+)",
)

_TIME_RANGE_DETAIL_RE = re.compile(
    r"(最近\s*\d+\s*[小时天分钟]|过去\s*\d+\s*[小时天]|近\s*\d+\s*[小时天])",
)


class SlotExtractor:
    """从查询文本中提取槽位。"""

    def extract(self, text: str, intent: str = "") -> SlotResult:
        result = SlotResult()
        text_lower = text.lower()

        # 设备编号
        m = _DEVICE_ID_RE.search(text)
        if m:
            result.device_id = m.group(1).strip()

        # 设备类型
        for key, val in _DEVICE_TYPES.items():
            if key in text_lower:
                result.device_type = val
                break

        # 指标
        for key, val in _METRICS.items():
            if key in text_lower:
                result.metric = val
                break

        # 告警类型
        for key, val in _ALARM_TYPES.items():
            if key in text_lower:
                result.alarm_type = val
                break

        # 时间范围
        m = _TIME_RANGE_DETAIL_RE.search(text)
        if m:
            result.time_range = m.group(1).strip()
        else:
            for key, val in _TIME_RANGES.items():
                if key in text:
                    result.time_range = val
                    break

        result.raw_slots = {
            k: v for k, v in {
                "device_id": result.device_id,
                "device_type": result.device_type,
                "metric": result.metric,
                "alarm_type": result.alarm_type,
                "time_range": result.time_range,
            }.items() if v
        }

        if result.has_slots:
            logger.info("[SLOT] %s | text=%r", result.raw_slots, text[:40])

        return result


slot_extractor = SlotExtractor()
