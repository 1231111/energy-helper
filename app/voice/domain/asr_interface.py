"""ASR 接口定义。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ASRResult:
    text: str
    language: str = "zh"
    duration: float = 0.0


class ASRInterface(ABC):
    """语音识别接口。"""

    @abstractmethod
    def transcribe(self, audio_path: str) -> ASRResult:
        """识别音频文件。"""
        pass

    @abstractmethod
    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> ASRResult:
        """识别音频字节。"""
        pass
