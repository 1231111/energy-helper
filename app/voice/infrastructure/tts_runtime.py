"""TTS 引擎运行时切换（页面可选 A/B/C/D）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TtsEngineInfo:
    id: str
    code: str  # A/B/C/D
    name: str
    desc: str


ENGINES: dict[str, TtsEngineInfo] = {
    "sapi": TtsEngineInfo(
        id="sapi",
        code="A",
        name="口语 + 本地 SAPI",
        desc="话术口语化 + Windows 雅雅，延迟最低",
    ),
    "edge": TtsEngineInfo(
        id="edge",
        code="B",
        name="Edge 神经音色",
        desc="晓晓等在线神经声线，更像人，需联网",
    ),
    "piper": TtsEngineInfo(
        id="piper",
        code="C",
        name="Piper 本地神经",
        desc="离线神经 TTS，需模型文件",
    ),
    "sapi_tuned": TtsEngineInfo(
        id="sapi_tuned",
        code="D",
        name="SAPI 调速停顿",
        desc="本地 SAPI，语速更慢、停顿更明显",
    ),
}

_DEFAULT = "sapi"
_current = _DEFAULT


def list_engines() -> list[TtsEngineInfo]:
    return list(ENGINES.values())


def get_engine() -> str:
    return _current if _current in ENGINES else _DEFAULT


def set_engine(engine_id: str) -> str:
    global _current
    key = (engine_id or "").strip().lower()
    # 允许用 A/B/C/D 切换
    for info in ENGINES.values():
        if key == info.id or key == info.code.lower():
            _current = info.id
            return _current
    raise ValueError(f"未知引擎: {engine_id}，可选: {', '.join(ENGINES)}")


def engine_info(engine_id: str | None = None) -> TtsEngineInfo:
    eid = engine_id or get_engine()
    return ENGINES.get(eid, ENGINES[_DEFAULT])
