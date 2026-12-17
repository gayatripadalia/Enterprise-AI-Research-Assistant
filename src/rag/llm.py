
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import httpx

from config.settings import Settings

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        raise NotImplementedError


class LocalLLMClient(LLMClient):
    """Signals services to use their deterministic grounded implementations."""

    async def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        return None


class OllamaClient(LLMClient):
    """Generates grounded answers using a locally running Ollama model."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": False,
                        "options": {"temperature": 0.1},
                    },
                )
                response.raise_for_status()
                data = response.json()
                answer = data.get("message", {}).get("content", "").strip()
                return answer or None

        except Exception:
            logger.exception("Ollama generation failed")
            raise


class OpenAIResponsesClient(LLMClient):
    def __init__(self, api_key: str, model: str):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        try:
            response = await self.client.responses.create(
                model=self.model,
                instructions=system_prompt,
                input=user_prompt,
                temperature=0,
            )
            return response.output_text.strip()
        except Exception:
            logger.exception("OpenAI generation failed")
            raise


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAIResponsesClient(settings.openai_api_key, settings.openai_model)

    if settings.llm_provider == "ollama":
        return OllamaClient(settings.ollama_base_url, settings.ollama_model)

    return LocalLLMClient()
