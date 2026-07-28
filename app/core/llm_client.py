"""LLM 客户端 — Provider 抽象，支持 Ollama / RKLLM / 自定义 HTTP。"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator

from app.core.config import get_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 抽象接口
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """LLM 推理后端抽象。所有 provider 必须实现流式输出。"""

    @abstractmethod
    def chat_stream(
        self, messages: list[dict], *, model: str, max_tokens: int, temperature: float
    ) -> Iterator[str]:
        """流式聊天，逐 token yield 文本片段。"""

    def warm(self) -> None:
        """可选预热。"""


# ---------------------------------------------------------------------------
# Ollama / OpenAI-compatible provider
# ---------------------------------------------------------------------------

class OllamaProvider(LLMProvider):
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx
            from openai import OpenAI

            config = get_settings().get_llm_config()
            settings = get_settings()
            http_client = None
            if settings.llm_provider == "ollama":
                http_client = httpx.Client(
                    trust_env=False,
                    timeout=httpx.Timeout(120.0, connect=5.0),
                )
            kwargs = {"base_url": config["base_url"], "api_key": config["api_key"]}
            if http_client is not None:
                kwargs["http_client"] = http_client
            self._client = OpenAI(**kwargs)
            logger.info(
                "[LLM] client ready | provider=%s | base_url=%s | proxy_bypass=%s",
                settings.llm_provider,
                config["base_url"],
                http_client is not None,
            )
        return self._client

    def chat_stream(
        self, messages: list[dict], *, model: str, max_tokens: int = 500, temperature: float = 0.3
    ) -> Iterator[str]:
        settings = get_settings()
        extra_body: dict = {}
        if settings.llm_provider == "ollama":
            if settings.ollama_keep_alive:
                extra_body["keep_alive"] = settings.ollama_keep_alive
            if settings.ollama_num_ctx > 0:
                extra_body["options"] = {"num_ctx": settings.ollama_num_ctx}

        create_kwargs: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if extra_body:
            create_kwargs["extra_body"] = extra_body

        stream = self._get_client().chat.completions.create(**create_kwargs)
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def warm(self) -> None:
        settings = get_settings()
        if settings.llm_provider != "ollama":
            return
        try:
            t0 = time.perf_counter()
            _ = list(self.chat_stream(
                [{"role": "user", "content": "你好"}],
                model=get_settings().get_llm_config()["model"],
                max_tokens=4,
            ))
            logger.info(
                "[LLM] 预热完成 | model=%s | %.1fms",
                settings.ollama_model,
                (time.perf_counter() - t0) * 1000,
            )
        except Exception as exc:
            logger.warning("[LLM] 预热失败（可稍后重试）: %s", exc)


# ---------------------------------------------------------------------------
# RKLLM provider（RK1828 NPU 推理）
# ---------------------------------------------------------------------------

class RKLLMProvider(LLMProvider):
    """RK1828 RKLLM 推理后端。

    支持两种模式：
    1. RKLLM Server HTTP API（类似 Ollama，走 OpenAI-compatible 接口）
    2. RKLLM Python SDK 直调（需 rkllm 包，低延迟）

    部署到 RK1828 时，通过 LLM_PROVIDER=rkllm 激活。
    """

    def __init__(self):
        self._sdk_model = None

    def _init_sdk(self):
        """尝试加载 RKLLM Python SDK。"""
        if self._sdk_model is not None:
            return
        settings = get_settings()
        model_path = settings.rkllm_model_path
        if not model_path:
            raise RuntimeError("RKLLM_MODEL_PATH 未配置")
        try:
            from rkllm.api import RKLLM
            self._sdk_model = RKLLM(model_path)
            logger.info("[LLM][RKLLM] SDK 模型已加载: %s", model_path)
        except ImportError:
            logger.info("[LLM][RKLLM] rkllm SDK 未安装，尝试 HTTP Server 模式")
        except Exception as exc:
            logger.warning("[LLM][RKLLM] SDK 加载失败: %s，回退 HTTP Server", exc)

    def chat_stream(
        self, messages: list[dict], *, model: str, max_tokens: int = 500, temperature: float = 0.3
    ) -> Iterator[str]:
        settings = get_settings()

        # 优先 HTTP Server 模式（兼容 OpenAI API）
        if settings.rkllm_base_url:
            yield from self._http_stream(messages, model=model, max_tokens=max_tokens, temperature=temperature)
            return

        # SDK 直调模式
        self._init_sdk()
        if self._sdk_model is None:
            raise RuntimeError("RKLLM 无可用推理后端（SDK 未加载且无 HTTP Server）")

        prompt = messages[-1].get("content", "") if messages else ""
        try:
            for token in self._sdk_model.run(prompt, max_new_tokens=max_tokens):
                if token:
                    yield token
        except Exception as exc:
            logger.error("[LLM][RKLLM] SDK 推理失败: %s", exc)
            raise

    def _http_stream(
        self, messages: list[dict], *, model: str, max_tokens: int, temperature: float
    ) -> Iterator[str]:
        """通过 RKLLM Server 的 OpenAI-compatible HTTP API 调用。"""
        import httpx
        from openai import OpenAI

        settings = get_settings()
        client = OpenAI(
            base_url=settings.rkllm_base_url,
            api_key=settings.rkllm_api_key or "rkllm",
            http_client=httpx.Client(trust_env=False, timeout=httpx.Timeout(120.0, connect=5.0)),
        )
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta


# ---------------------------------------------------------------------------
# 统一 LLMClient 入口（向后兼容）
# ---------------------------------------------------------------------------

def _create_provider() -> LLMProvider:
    provider_name = get_settings().llm_provider
    if provider_name == "rkllm":
        return RKLLMProvider()
    return OllamaProvider()


class LLMClient:
    def __init__(self):
        self._provider: LLMProvider | None = None

    def _get_provider(self) -> LLMProvider:
        if self._provider is None:
            self._provider = _create_provider()
        return self._provider

    def _get_client(self):
        """向后兼容：deep health check 调用此方法验证连接。"""
        provider = self._get_provider()
        if isinstance(provider, OllamaProvider):
            return provider._get_client()
        return provider

    def chat(self, messages: list[dict] | str, max_tokens: int = 500, *, fast: bool = False) -> str:
        return "".join(self.chat_stream(messages, max_tokens=max_tokens, fast=fast))

    def chat_stream(self, messages: list[dict] | str, max_tokens: int = 500, *, fast: bool = False) -> Iterator[str]:
        settings = get_settings()
        config = settings.get_llm_config_fast() if fast else settings.get_llm_config()

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        full: list[str] = []
        try:
            for delta in self._get_provider().chat_stream(
                messages,
                model=config["model"],
                max_tokens=max_tokens,
                temperature=0.3,
            ):
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000
                    logger.info(
                        "[METRIC] LLM_TTFT=%.1fms | model=%s | provider=%s",
                        ttft_ms,
                        config["model"],
                        settings.llm_provider,
                    )
                full.append(delta)
                yield delta

            duration_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                "[LLM] stream model=%s | chars=%d | ttft=%s | total=%.1fms",
                config["model"],
                sum(len(x) for x in full),
                f"{ttft_ms:.1f}ms" if ttft_ms is not None else "-",
                duration_ms,
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000
            logger.error("LLM流式失败 | %.1fms | %s", duration_ms, exc)
            raise

    def warm(self) -> None:
        self._get_provider().warm()


llm_client = LLMClient()
