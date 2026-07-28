"""口语化播报文案 — 让 TTS 更像人说话。"""

from __future__ import annotations

import re


_LEVEL_ZH = {
    "warning": "警告",
    "warn": "警告",
    "error": "故障",
    "critical": "严重",
    "info": "提示",
    "debug": "提示",
}


def fmt_num(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return ""
    if isinstance(value, int) or (isinstance(value, float) and value == int(value)):
        return str(int(value))
    text = f"{float(value):.{digits}f}".rstrip("0").rstrip(".")
    return text


def speak_device_id(device_id: str | None) -> str:
    if not device_id:
        return "设备"
    # ESS-001 -> 设备 ESS 零零一（更顺口）
    raw = str(device_id).strip()
    m = re.match(r"^([A-Za-z]+)[-_]?0*(\d+)$", raw)
    if m:
        prefix, num = m.group(1).upper(), m.group(2)
        digit_map = "零一二三四五六七八九"
        num_zh = "".join(digit_map[int(ch)] for ch in num)
        return f"设备{prefix}{num_zh}"
    return f"设备{raw}"


def speak_metric_value(metric: str, value) -> str:
    """单项指标口语。"""
    n = fmt_num(value)
    if not n:
        return f"暂时没有{ _metric_name(metric) }数据"
    if metric == "voltage":
        return f"当前电压是{n}伏"
    if metric == "current":
        return f"当前电流是{n}安"
    if metric == "soc":
        return f"当前荷电状态是百分之{n}"
    if metric == "temperature":
        return f"当前温度是{n}摄氏度"
    if metric == "power":
        return f"当前功率是{n}千瓦"
    return f"当前{_metric_name(metric)}是{n}"


def speak_all_metrics(
    *,
    voltage=None,
    current=None,
    soc=None,
    temperature=None,
    power=None,
) -> str:
    parts = [
        f"电压{fmt_num(voltage)}伏",
        f"电流{fmt_num(current)}安",
        f"荷电状态百分之{fmt_num(soc)}",
        f"温度{fmt_num(temperature)}摄氏度",
        f"功率{fmt_num(power)}千瓦",
    ]
    return "当前运行状态如下：" + "，".join(parts) + "。"


def speak_broadcast(body: str) -> str:
    body = (body or "").strip()
    if not body:
        return "暂时没有可播报的设备数据。"
    if body.startswith("当前"):
        return body
    return f"好的，为您播报。{body}"


def speak_alarms(alarms: list) -> str:
    """alarms: objects with level/device_id/message."""
    if not alarms:
        return "当前没有活跃告警，设备运行正常。"
    if len(alarms) == 1:
        a = alarms[0]
        level = _LEVEL_ZH.get(str(getattr(a, "level", "")).lower(), "告警")
        return (
            f"目前有一条活跃告警。"
            f"{speak_device_id(getattr(a, 'device_id', None))}，"
            f"{level}：{_clean_message(getattr(a, 'message', ''))}。"
        )
    lines = [f"目前有{len(alarms)}条活跃告警。"]
    for i, a in enumerate(alarms, 1):
        level = _LEVEL_ZH.get(str(getattr(a, "level", "")).lower(), "告警")
        lines.append(
            f"第{i}条，{speak_device_id(getattr(a, 'device_id', None))}，"
            f"{level}：{_clean_message(getattr(a, 'message', ''))}。"
        )
    return "".join(lines)


def _metric_name(metric: str) -> str:
    return {
        "voltage": "电压",
        "current": "电流",
        "soc": "荷电状态",
        "temperature": "温度",
        "power": "功率",
    }.get(metric, metric)


def _clean_message(msg: str) -> str:
    text = (msg or "").strip()
    text = text.replace("°C", "摄氏度")
    text = re.sub(r"(?i)\bsoc\b", "荷电状态", text)
    text = re.sub(r"\s+", "", text)
    return text.rstrip("。；;，,")
