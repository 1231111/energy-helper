"""SenseVoice ASR（sherpa-onnx）+ VAD 切段 + 降噪预处理。"""

from __future__ import annotations

import logging
import re
import tempfile
import time
from pathlib import Path

from app.core.config import get_settings
from app.voice.domain.asr_interface import ASRInterface, ASRResult
from app.voice.infrastructure.audio_pipeline import (
    load_audio_bytes,
    load_audio_file,
    preprocess,
)
from app.voice.infrastructure.silero_vad import SileroVadSegmenter

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<\|[^|>]+?\|>")


class SenseVoiceASRImpl(ASRInterface):
    """Sherpa-ONNX SenseVoice：预处理降噪 → Silero VAD → 识别。"""

    def __init__(self):
        self._recognizer = None
        self._vad: SileroVadSegmenter | None = None
        self._loaded = False
        self._model_dir: Path | None = None

    def load(self) -> None:
        settings = get_settings()
        model_dir = Path(settings.asr_sensevoice_model_dir).expanduser()
        if not model_dir.is_absolute():
            model_dir = Path.cwd() / model_dir

        model_path, tokens_path = self._resolve_model_files(model_dir)
        if model_path is None or tokens_path is None:
            logger.error(
                "[ASR] SenseVoice 模型未找到 | dir=%s | 请设置 ASR_SENSEVOICE_MODEL_DIR",
                model_dir,
            )
            return

        try:
            import sherpa_onnx
        except ImportError:
            logger.error("[ASR] 未安装 sherpa-onnx，请: pip install sherpa-onnx soundfile")
            return

        t0 = time.time()
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=max(1, int(settings.asr_sensevoice_threads)),
            use_itn=True,
            debug=False,
            provider="cpu",
        )
        self._model_dir = model_dir

        if settings.asr_vad_enabled:
            vad_path = self._resolve_vad_path(settings.asr_vad_model_path, model_dir)
            if vad_path:
                self._vad = SileroVadSegmenter(
                    vad_path,
                    threshold=float(settings.asr_vad_threshold),
                    num_threads=max(1, int(settings.asr_sensevoice_threads)),
                )
                if not self._vad.load():
                    self._vad = None

        self._loaded = True
        logger.info(
            "[ASR] SenseVoice 已加载 | model=%s | vad=%s | denoise=%s | %.1fms",
            model_path.name,
            bool(self._vad and self._vad.is_loaded),
            settings.asr_denoise_enabled,
            (time.time() - t0) * 1000,
        )

    def transcribe(self, audio_path: str) -> ASRResult:
        if not self._loaded or self._recognizer is None or not Path(audio_path).exists():
            return ASRResult(text="")
        try:
            audio = load_audio_file(audio_path)
            return self._recognize_tensor(audio)
        except Exception as exc:
            logger.error("[ASR] SenseVoice 失败: %s", exc)
            return ASRResult(text="")

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> ASRResult:
        if not self._loaded or self._recognizer is None:
            return ASRResult(text="")
        try:
            audio = load_audio_bytes(audio_bytes, suffix=suffix)
            return self._recognize_tensor(audio)
        except Exception as exc:
            # 浏览器 MediaRecorder 常是 webm；再兜底写临时文件
            logger.warning("[ASR] 直接解码失败(%s)，改走临时文件", exc)
            suffix = suffix if suffix.startswith(".") else f".{suffix}"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            try:
                return self.transcribe(tmp_path)
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    def _recognize_tensor(self, audio) -> ASRResult:
        settings = get_settings()
        t0 = time.time()
        raw_dur = len(audio.samples) / float(audio.sample_rate or 1)

        audio = preprocess(
            audio,
            enable_denoise=bool(settings.asr_denoise_enabled),
            enable_normalize=True,
        )
        if self._vad and self._vad.is_loaded:
            audio = self._vad.extract_speech(audio)

        if len(audio.samples) < int(0.15 * audio.sample_rate):
            logger.info("[ASR] 有效语音过短，放弃识别")
            return ASRResult(text="", duration=raw_dur)

        # 能量检查：静音/纯噪声不送模型（避免 SenseVoice 内部崩溃）
        import numpy as np
        rms = float(np.sqrt(np.mean(audio.samples ** 2)))
        if rms < 0.005:
            logger.info("[ASR] 音频能量过低(rms=%.4f)，判定为静音", rms)
            return ASRResult(text="", duration=raw_dur)

        stream = self._recognizer.create_stream()
        stream.accept_waveform(audio.sample_rate, audio.samples)
        try:
            self._recognizer.decode_streams([stream])
        except Exception as exc:
            logger.warning("[ASR] SenseVoice 解码异常: %s | rms=%.4f dur=%.1fs", exc, rms, raw_dur)
            return ASRResult(text="", duration=raw_dur)

        text = self._clean_text(getattr(stream.result, "text", "") or "")
        lang = getattr(stream.result, "lang", None) or "zh"
        logger.info(
            "[ASR] SenseVoice | %.1fms | raw=%.1fs speech=%.1fs | lang=%s | text=%s",
            (time.time() - t0) * 1000,
            raw_dur,
            len(audio.samples) / float(audio.sample_rate),
            lang,
            text[:80],
        )
        return ASRResult(text=text, language=str(lang), duration=raw_dur)

    @staticmethod
    def _clean_text(text: str) -> str:
        text = _TAG_RE.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _resolve_model_files(model_dir: Path) -> tuple[Path | None, Path | None]:
        if not model_dir.exists():
            return None, None
        tokens = model_dir / "tokens.txt"
        if not tokens.exists():
            return None, None
        int8 = model_dir / "model.int8.onnx"
        f32 = model_dir / "model.onnx"
        if int8.exists():
            return int8, tokens
        if f32.exists():
            return f32, tokens
        return None, None

    @staticmethod
    def _resolve_vad_path(configured: str, model_dir: Path) -> Path | None:
        candidates = []
        if configured:
            p = Path(configured).expanduser()
            if not p.is_absolute():
                p = Path.cwd() / p
            candidates.append(p)
        candidates.extend(
            [
                Path.cwd() / "models" / "asr" / "silero_vad.onnx",
                model_dir / "silero_vad.onnx",
            ]
        )
        for c in candidates:
            if c.exists():
                return c
        return None

    @property
    def is_loaded(self) -> bool:
        return self._loaded
