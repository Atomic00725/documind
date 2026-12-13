"""Settings loaded from environment variables / .env (prefix DOCUMIND_)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class ProviderPreset:
    base_url: str
    api_key_env: str | None  # env var holding the key; None = no key needed
    default_model: str


# Every provider speaks the OpenAI chat-completions protocol, so one client covers all.
PROVIDERS: dict[str, ProviderPreset] = {
    "groq": ProviderPreset("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "ollama": ProviderPreset("http://localhost:11434/v1", None, "llama3.2"),
    "gemini": ProviderPreset(
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "gemini-flash-latest",
    ),
    "openai_compatible": ProviderPreset("", "DOCUMIND_LLM_API_KEY", ""),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCUMIND_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    collection: str = "documind"
    qdrant_url: str | None = None  # use a Qdrant server instead of embedded local storage

    # retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "jinaai/jina-reranker-v1-turbo-en"  # best on SciFact: eval/results
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    top_k: int = 5
    candidates: int = 30  # how many fused candidates the reranker sees
    rrf_k: int = 60

    # chunking (sizes in words, ~1.3 tokens each)
    chunk_size: int = 220
    chunk_overlap: int = 40

    # generation
    llm_provider: str = "groq"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_reasoning_effort: str | None = "low"  # for reasoning models (gpt-oss); None to omit

    @property
    def preset(self) -> ProviderPreset:
        if self.llm_provider not in PROVIDERS:
            raise ValueError(
                f"Unknown provider {self.llm_provider!r}; choose one of {sorted(PROVIDERS)}"
            )
        return PROVIDERS[self.llm_provider]

    @property
    def resolved_model(self) -> str:
        model = self.llm_model or self.preset.default_model
        if not model:
            raise ValueError("Set DOCUMIND_LLM_MODEL for the openai_compatible provider")
        return model

    @property
    def resolved_base_url(self) -> str:
        url = self.llm_base_url or self.preset.base_url
        if not url:
            raise ValueError("Set DOCUMIND_LLM_BASE_URL for the openai_compatible provider")
        return url

    @property
    def resolved_api_key(self) -> str:
        env = self.preset.api_key_env
        if env is None:
            return "not-needed"  # e.g. Ollama
        key = os.environ.get(env, "")
        if not key:
            raise ValueError(f"{env} is not set. Add it to your .env file (see .env.example).")
        return key


@lru_cache
def get_settings() -> Settings:
    load_dotenv()  # make provider keys like GROQ_API_KEY visible via os.environ
    return Settings()
