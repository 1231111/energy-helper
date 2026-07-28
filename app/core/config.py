"""全局配置。"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8100
    debug: bool = False

    # PostgreSQL
    pg_host: str = "127.0.0.1"
    pg_port: int = 5432
    pg_user: str = "postgres"
    pg_password: str = "postgres"
    pg_database: str = "energy_storage"

    @property
    def pg_dsn(self) -> str:
        return f"postgresql://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/{self.pg_database}"

    # LLM — provider: ollama | rkllm | nange_ai
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_model_fast: str = ""
    ollama_keep_alive: str = "30m"
    ollama_num_ctx: int = 2048
    nange_ai_base_url: str = ""
    nange_ai_api_key: str = ""
    nange_ai_model: str = ""
    # RKLLM（RK1828 NPU 推理）— SDK 直调或 HTTP Server
    rkllm_model_path: str = ""
    rkllm_base_url: str = ""
    rkllm_api_key: str = ""
    rkllm_model_name: str = "qwen2.5:1.5b"

    # 知识问答：direct=检索直出；llm=模型改写（验证 GPU/TTFT 用 llm）
    knowledge_qa_mode: str = "auto"
    knowledge_qa_top_k: int = 3
    knowledge_qa_truncate: int = 300
    knowledge_qa_max_tokens: int = 300

    # TTS: sapi | edge | piper | sapi_tuned（页面可热切换）
    tts_engine: str = "sapi"
    tts_voice: str = "zh-CN-XiaoxiaoNeural"
    tts_max_chars: int = 200

    # ASR: whisper | sensevoice
    asr_provider: str = "sensevoice"
    asr_model_size: str = "base"
    asr_sensevoice_model_dir: str = "models/asr/sensevoice"
    asr_sensevoice_threads: int = 2
    asr_vad_enabled: bool = True
    asr_vad_model_path: str = "models/asr/silero_vad.onnx"
    asr_vad_threshold: float = 0.5
    asr_denoise_enabled: bool = True

    # RAG
    chroma_persist_dir: str = "chroma_db"
    knowledge_docs_dir: str = "app/data/knowledge"

    # 认证（auth_users 格式: "user1:sha256hash:role;user2:sha256hash:role"）
    # 默认: admin/admin123 (viewer), operator/op123456 (operator)
    auth_enabled: bool = True
    auth_secret: str = "energy-edge-secret-change-in-prod-2026"
    auth_token_expire_seconds: int = 28800  # 8小时
    auth_users: str = (
        "admin:240be518fabd2724ddb6f04eeb1da5967448d7e831c08c8fa822809f74c720a9:viewer;"
        "operator:8c91989366e0a771b67f9b0c032c0fcf6a53e9333f756f36574122fe60924505:operator"
    )
    # API Key 格式: "key1:role;key2:role"
    auth_api_keys: str = ""

    # 对话
    chat_max_tokens: int = 800
    chat_history_rounds: int = 3
    knowledge_qa_max_tokens_chat: int = 300

    # 意图识别：keyword（纯关键词）| ml（TF-IDF+SVM）| hybrid（ML优先，低置信度关键词兜底）
    intent_mode: str = "hybrid"
    intent_ml_threshold: float = 0.55

    model_config = {"env_file": ".env", "extra": "ignore"}

    def get_llm_config(self) -> dict[str, str]:
        if self.llm_provider == "ollama":
            return {"base_url": self.ollama_base_url, "api_key": "ollama", "model": self.ollama_model}
        if self.llm_provider == "rkllm":
            return {
                "base_url": self.rkllm_base_url or "http://127.0.0.1:8080/v1",
                "api_key": self.rkllm_api_key or "rkllm",
                "model": self.rkllm_model_name,
            }
        return {"base_url": self.nange_ai_base_url, "api_key": self.nange_ai_api_key, "model": self.nange_ai_model}

    def get_llm_config_fast(self) -> dict[str, str]:
        """轻量任务（知识问答改写等）用小模型，降低 TTFT。"""
        cfg = self.get_llm_config()
        if self.llm_provider == "ollama" and self.ollama_model_fast:
            cfg = {**cfg, "model": self.ollama_model_fast}
        return cfg


@lru_cache
def get_settings() -> Settings:
    return Settings()
