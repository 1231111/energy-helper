"""Whisper ASR 实现。"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from app.core.config import get_settings
from app.voice.domain.asr_interface import ASRInterface, ASRResult

logger = logging.getLogger(__name__)


class WhisperASRImpl(ASRInterface):
    """Whisper 语音识别实现。"""

    def __init__(self):
        self._model = None
        self._loaded = False

    def load(self):
        try:
            from faster_whisper import WhisperModel
            settings = get_settings()
            self._model = WhisperModel(settings.asr_model_size, device="cpu", compute_type="int8")
            self._loaded = True
            logger.info("Whisper 已加载: %s", settings.asr_model_size)
        except ImportError:
            logger.warning("faster-whisper 未安装")

    def transcribe(self, audio_path: str) -> ASRResult:
        if not self._loaded or not Path(audio_path).exists():
            return ASRResult(text="")

        try:
            segments, info = self._model.transcribe(audio_path, language="zh", beam_size=5, vad_filter=True)
            text = "".join([s.text.strip() for s in segments])
            return ASRResult(text=text, duration=info.duration if hasattr(info, "duration") else 0)
        except Exception as exc:
            logger.error("ASR 失败: %s", exc)
            return ASRResult(text="")

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> ASRResult:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            return self.transcribe(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @property
    def is_loaded(self) -> bool:
        return self._loaded


asr = WhisperASRImpl()
