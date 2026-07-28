"""Silero VAD（sherpa-onnx）— 切出有效人声段，抑制静音/噪声段。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.voice.infrastructure.audio_pipeline import TARGET_SR, AudioTensor

logger = logging.getLogger(__name__)


class SileroVadSegmenter:
    """用 Silero VAD 提取语音片段并拼接。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        threshold: float = 0.5,
        min_silence_duration: float = 0.25,
        min_speech_duration: float = 0.25,
        max_speech_duration: float = 15.0,
        num_threads: int = 2,
    ):
        self._model_path = Path(model_path)
        self._threshold = threshold
        self._min_silence_duration = min_silence_duration
        self._min_speech_duration = min_speech_duration
        self._max_speech_duration = max_speech_duration
        self._num_threads = num_threads
        self._vad = None
        self._loaded = False

    def load(self) -> bool:
        if not self._model_path.exists():
            logger.warning("[ASR][VAD] 模型不存在: %s", self._model_path)
            return False
        try:
            import sherpa_onnx

            cfg = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(self._model_path),
                    threshold=self._threshold,
                    min_silence_duration=self._min_silence_duration,
                    min_speech_duration=self._min_speech_duration,
                    max_speech_duration=self._max_speech_duration,
                    window_size=512,
                ),
                sample_rate=TARGET_SR,
                num_threads=self._num_threads,
                provider="cpu",
            )
            self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
            self._loaded = True
            logger.info("[ASR][VAD] Silero VAD 已加载 | %s", self._model_path.name)
            return True
        except Exception as exc:
            logger.error("[ASR][VAD] 加载失败: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def extract_speech(self, audio: AudioTensor) -> AudioTensor:
        """返回拼接后的有效语音；若未检出则退回原音频。"""
        if not self._loaded or self._vad is None or len(audio.samples) == 0:
            return audio
        if audio.sample_rate != TARGET_SR:
            from app.voice.infrastructure.audio_pipeline import resample

            audio = resample(audio, TARGET_SR)

        samples = audio.samples.astype(np.float32, copy=False)
        chunk = TARGET_SR // 10  # 100ms
        segments: list[np.ndarray] = []

        # 每次新音频重建，避免跨请求污染
        try:
            import sherpa_onnx

            vad_config = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(self._model_path),
                    threshold=self._threshold,
                    min_silence_duration=self._min_silence_duration,
                    min_speech_duration=self._min_speech_duration,
                    max_speech_duration=self._max_speech_duration,
                    window_size=512,
                ),
                sample_rate=TARGET_SR,
                num_threads=self._num_threads,
                provider="cpu",
            )
            vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=60)
        except Exception as exc:
            logger.warning("[ASR][VAD] 重建失败，跳过: %s", exc)
            return audio

        for i in range(0, len(samples), chunk):
            vad.accept_waveform(samples[i : i + chunk])
            while not vad.empty():
                seg = vad.front
                segments.append(np.array(seg.samples, dtype=np.float32))
                vad.pop()
        try:
            vad.flush()
            while not vad.empty():
                seg = vad.front
                segments.append(np.array(seg.samples, dtype=np.float32))
                vad.pop()
        except Exception:
            pass

        if not segments:
            logger.info("[ASR][VAD] 未检出语音段，使用全量音频")
            return audio

        pad = np.zeros(int(0.05 * TARGET_SR), dtype=np.float32)
        parts: list[np.ndarray] = []
        for s in segments:
            parts.append(s)
            parts.append(pad)
        merged = np.concatenate(parts) if parts else samples
        logger.info(
            "[ASR][VAD] 检出 %d 段语音 | %.1fms -> %.1fms",
            len(segments),
            1000.0 * len(samples) / TARGET_SR,
            1000.0 * len(merged) / TARGET_SR,
        )
        return AudioTensor(samples=merged.astype(np.float32), sample_rate=TARGET_SR)
