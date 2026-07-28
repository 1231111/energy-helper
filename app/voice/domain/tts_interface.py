"""TTS 能力契约 — 与流式播报调度对齐。"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TTSInterface(ABC):
    """语音合成与播报。"""

    @abstractmethod
    def load(self) -> None:
        """加载引擎。"""

    @abstractmethod
    def begin_reply(self, request_t0: float | None = None) -> None:
        """开始新一轮回复：打断并清空上一轮播报。

        request_t0: 可选，请求起点 perf_counter，用于首字播放时延。
        """

    @abstractmethod
    def enqueue(self, text: str) -> None:
        """入队一句文本，异步合成后按序播放。"""

    @abstractmethod
    def enqueue_from_buffer(self, buffer: str) -> str:
        """从缓冲切出完整句子并入队，返回残余未完成文本。"""

    @abstractmethod
    def speak(self, text: str) -> None:
        """打断旧内容后播报整段文本。"""

    @abstractmethod
    def synthesize(self, text: str) -> bytes:
        """合成音频字节（不播放）。"""
