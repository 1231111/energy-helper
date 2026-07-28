"""Piper 本地神经 TTS（可选依赖）— 含中文预处理。"""

from __future__ import annotations

import io
import logging
import re
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

_VOICE_NAME = "zh_CN-huayan-medium"
_MODEL_DIR = Path("models/tts/piper")
_voice = None
_load_error = ""

# 中文预处理：Piper 中文模型对英文缩写、数字单位、标点处理较差，需提前展开
_NUM_UNITS = [
    (re.compile(r"(\d+(?:\.\d+)?)\s*%"), r"\1百分比"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*℃"), r"\1摄氏度"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*°C", re.I), r"\1摄氏度"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*V\b"), r"\1伏"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*A\b"), r"\1安"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*kW\b", re.I), r"\1千瓦"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*kWh\b", re.I), r"\1千瓦时"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*MW\b"), r"\1兆瓦"),
    (re.compile(r"(\d+(?:\.\d+)?)\s*Hz\b", re.I), r"\1赫兹"),
]
_ABBR_MAP = {
    "PCS": "PCS功率转换系统",
    "BMS": "BMS电池管理系统",
    "EMS": "EMS能量管理系统",
    "SOC": "荷电状态",
    "SOH": "健康状态",
    "HVAC": "空调系统",
    "OTA": "远程升级",
    "SCADA": "监控系统",
}
_ABBR_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in _ABBR_MAP) + r")\b", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])")


def _preprocess_text(text: str) -> str:
    """中文 TTS 预处理：展开缩写、数字单位、清理标点。"""
    for pat, repl in _NUM_UNITS:
        text = pat.sub(repl, text)

    def _abbr_repl(m):
        return _ABBR_MAP.get(m.group(1).upper(), m.group(0))
    text = _ABBR_RE.sub(_abbr_repl, text)

    text = text.replace("（", "，").replace("）", "，")
    text = text.replace("(", "，").replace(")", "，")
    text = re.sub(r"[#*`>|_~\[\]]+", "", text)
    text = re.sub(r"，{2,}", "，", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def model_paths() -> tuple[Path, Path]:
    onnx = _MODEL_DIR / f"{_VOICE_NAME}.onnx"
    cfg = _MODEL_DIR / f"{_VOICE_NAME}.onnx.json"
    return onnx, cfg


def status() -> dict:
    onnx, cfg = model_paths()
    try:
        import piper  # noqa: F401

        pkg = True
    except Exception as exc:
        pkg = False
        return {
            "available": False,
            "package": False,
            "model": False,
            "reason": f"未安装 piper-tts: {exc}",
            "model_dir": str(_MODEL_DIR.resolve()),
            "voice": _VOICE_NAME,
        }
    ok = onnx.is_file() and cfg.is_file()
    reason = ""
    if not ok:
        reason = f"缺少模型，请放到 {onnx} 与 {cfg}"
    elif _load_error:
        reason = _load_error
    return {
        "available": bool(ok and not _load_error),
        "package": pkg,
        "model": ok,
        "reason": reason,
        "model_dir": str(_MODEL_DIR.resolve()),
        "voice": _VOICE_NAME,
    }


def ensure_loaded() -> bool:
    global _voice, _load_error
    if _voice is not None:
        return True
    st = status()
    if not st["package"] or not st["model"]:
        _load_error = st.get("reason") or "Piper 不可用"
        return False
    try:
        from piper import PiperVoice

        onnx, _ = model_paths()
        _voice = PiperVoice.load(str(onnx))
        _load_error = ""
        logger.info("[TTS][Piper] 已加载 | %s", onnx.name)
        return True
    except Exception as exc:
        _load_error = str(exc)
        logger.warning("[TTS][Piper] 加载失败: %s", exc)
        return False


def synthesize_wav(text: str) -> bytes:
    """合成 WAV 字节；失败返回空。

    对长文本分句合成再拼接，避免 Piper 长句质量下降和吞字。
    """
    if not text.strip() or not ensure_loaded():
        return b""
    assert _voice is not None

    text = _preprocess_text(text)
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return b""

    if len(sentences) == 1:
        return _synth_one(sentences[0])

    # 多句：逐句合成 → 拼接 PCM → 写 WAV
    pcm_chunks: list[bytes] = []
    params = None
    for sent in sentences:
        wav_bytes = _synth_one(sent)
        if not wav_bytes:
            continue
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as rd:
                if params is None:
                    params = rd.getparams()
                pcm_chunks.append(rd.readframes(rd.getnframes()))
        except Exception as exc:
            logger.warning("[TTS][Piper] 句级解码失败: %s", exc)

    if not pcm_chunks or params is None:
        return b""

    # 句间插入 200ms 静音
    silence = b"\x00" * int(params.framerate * params.sampwidth * 0.2)
    merged = silence.join(pcm_chunks)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(merged)
    return buf.getvalue()


def _synth_one(text: str) -> bytes:
    """合成单句 WAV。"""
    if not text or _voice is None:
        return b""
    try:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            _voice.synthesize_wav(text, wf)
        return buf.getvalue()
    except Exception as exc:
        logger.warning("[TTS][Piper] 单句合成失败: %r -> %s", text[:30], exc)
        return b""
