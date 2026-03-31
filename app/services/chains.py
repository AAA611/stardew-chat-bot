import asyncio

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings

from app.core.config import Settings
from app.models.schemas import LogAnalysisResult
from app.prompts.templates import (
    build_log_analysis_prompt_template,
    build_rag_prompt_template,
)


def build_chat_model(settings: Settings) -> ChatOllama:
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_chat_model,
        temperature=settings.temperature,
        num_ctx=settings.ollama_num_ctx,
        timeout=settings.request_timeout_seconds,
        keep_alive="30m",
    )


def build_embeddings(settings: Settings) -> OllamaEmbeddings:
    return OllamaEmbeddings(
        base_url=settings.ollama_base_url,
        model=settings.ollama_embedding_model,
    )


class ChainService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = build_chat_model(settings)
        self.embeddings = build_embeddings(settings)
        self.rag_parser = StrOutputParser()
        self.log_parser = JsonOutputParser(pydantic_object=LogAnalysisResult)
        self.rag_chain = build_rag_prompt_template() | self.model | self.rag_parser
        self.log_chain = (
            build_log_analysis_prompt_template(
                self.log_parser.get_format_instructions()
            )
            | self.model
            | self.log_parser
        )

    async def warmup(self) -> None:
        await asyncio.gather(
            self.model.ainvoke("Reply with READY only."),
            asyncio.to_thread(self.embeddings.embed_query, "warmup"),
        )

    async def answer_with_rag(self, question: str, context: str) -> str:
        return await self.rag_chain.ainvoke(
            {
                "question": question,
                "context": context,
            }
        )

    async def analyze_log(self, log_text: str) -> LogAnalysisResult:
        payload = await self.log_chain.ainvoke({"log_text": log_text})
        return LogAnalysisResult.model_validate(payload)
