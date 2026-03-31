from typing import Any

import httpx

from app.core.config import Settings
from app.models.schemas import HealthResponse


class OllamaRuntimeService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def check_status(self) -> HealthResponse:
        try:
            async with httpx.AsyncClient(
                base_url=self.settings.ollama_base_url,
                timeout=self.settings.request_timeout_seconds,
            ) as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
        except httpx.HTTPError as exc:
            return HealthResponse(
                status="degraded",
                provider="ollama",
                ollama_base_url=self.settings.ollama_base_url,
                chat_model=self.settings.ollama_chat_model,
                embedding_model=self.settings.ollama_embedding_model,
                ollama_ready=False,
                knowledge_base_ready=False,
                detail=f"Unable to reach Ollama: {exc}",
            )

        payload = response.json()
        models = sorted(self._extract_model_names(payload))
        chat_ready = self.settings.ollama_chat_model in models
        embedding_ready = self.settings.ollama_embedding_model in models
        detail = None
        if not chat_ready or not embedding_ready:
            missing = []
            if not chat_ready:
                missing.append(self.settings.ollama_chat_model)
            if not embedding_ready:
                missing.append(self.settings.ollama_embedding_model)
            detail = "Missing Ollama models: " + ", ".join(missing)

        return HealthResponse(
            status="ok" if chat_ready and embedding_ready else "degraded",
            provider="ollama",
            ollama_base_url=self.settings.ollama_base_url,
            chat_model=self.settings.ollama_chat_model,
            embedding_model=self.settings.ollama_embedding_model,
            ollama_ready=chat_ready and embedding_ready,
            knowledge_base_ready=False,
            available_models=models,
            detail=detail,
        )

    async def ensure_ready(self) -> HealthResponse:
        status = await self.check_status()
        if not status.ollama_ready:
            detail = status.detail or "Ollama is not ready."
            raise RuntimeError(detail)
        return status

    @staticmethod
    def _extract_model_names(payload: dict[str, Any]) -> set[str]:
        models: set[str] = set()
        for item in payload.get("models", []):
            name = item.get("name")
            if name:
                models.add(name)
        return models
