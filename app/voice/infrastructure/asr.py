"""ASR 工厂 — 按配置选择 Whisper / SenseVoice。"""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.voice.domain.asr_interface import ASRInterface

logger = logging.getLogger(__name__)


def create_asr() -> ASRInterface:
    settings = get_settings()
    provider = (settings.asr_provider or "whisper").strip().lower()

    if provider in ("sensevoice", "sherpa", "sherpa-onnx"):
        from app.voice.infrastructure.sensevoice_asr import SenseVoiceASRImpl

        logger.info("[ASR] 使用 SenseVoice (sherpa-onnx)")
        return SenseVoiceASRImpl()

    from app.voice.infrastructure.whisper_asr import WhisperASRImpl

    logger.info("[ASR] 使用 Whisper (faster-whisper)")
    return WhisperASRImpl()


asr: ASRInterface = create_asr()
