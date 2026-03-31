from typing import Literal

from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    source: str = Field(description="Relative source path in the knowledge base.")
    chunk_index: int = Field(description="Chunk index generated during splitting.")
    content: str = Field(description="Retrieved chunk content.")


class KnowledgeSearchResult(BaseModel):
    answer: str
    sources: list[SourceDocument]


class DependencyCheckResult(BaseModel):
    package: str
    installed: bool
    version: str | None = None
    detail: str


class LogAnalysisResult(BaseModel):
    summary: str = Field(description="One paragraph summary of the issue.")
    severity: Literal["low", "medium", "high", "critical"]
    probable_cause: str
    affected_services: list[str] = Field(default_factory=list)
    anomalies: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    provider: str
    ollama_base_url: str
    chat_model: str
    embedding_model: str
    ollama_ready: bool
    knowledge_base_ready: bool
    available_models: list[str] = Field(default_factory=list)
    detail: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


class ChatResponse(BaseModel):
    answer: str
    tools_available: list[str]


class AnalyzeLogRequest(BaseModel):
    log_text: str = Field(min_length=1)


class AnalyzeLogResponse(BaseModel):
    analysis: LogAnalysisResult
