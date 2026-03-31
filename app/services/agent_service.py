from langchain.agents import AgentExecutor, create_tool_calling_agent

from app.core.config import Settings
from app.models.schemas import HealthResponse, KnowledgeSearchResult, LogAnalysisResult
from app.prompts.templates import build_agent_prompt_template
from app.services.chains import ChainService
from app.services.knowledge_base import KnowledgeBaseService
from app.services.ollama_runtime import OllamaRuntimeService
from app.tools.registry import build_agent_tools


class AgentService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chains = ChainService(settings)
        self.runtime = OllamaRuntimeService(settings)
        self.knowledge_base = KnowledgeBaseService(settings, self.chains.embeddings)
        self.tools = build_agent_tools(self.knowledge_base, self.chains)
        self.executor = AgentExecutor(
            agent=create_tool_calling_agent(
                self.chains.model,
                self.tools,
                build_agent_prompt_template(),
            ),
            tools=self.tools,
            verbose=False,
            max_iterations=settings.agent_max_iterations,
            handle_parsing_errors=True,
        )

    async def initialize(self) -> None:
        await self.runtime.ensure_ready()
        if self.settings.warmup_enabled:
            await self.chains.warmup()
        await self.knowledge_base.initialize()

    async def get_health(self) -> HealthResponse:
        status = await self.runtime.check_status()
        status.knowledge_base_ready = self.knowledge_base.vector_store is not None
        if status.ollama_ready and status.knowledge_base_ready:
            status.status = "ok"
            status.detail = None
        elif status.ollama_ready and not status.knowledge_base_ready:
            status.status = "degraded"
            status.detail = "Ollama is ready but the FAISS knowledge base is not initialized."
        return status

    async def chat(self, question: str) -> str:
        result = await self.executor.ainvoke({"input": question})
        return result["output"]

    async def search_knowledge_base(self, question: str) -> KnowledgeSearchResult:
        context, sources = await self.knowledge_base.retrieve_context(question, top_k=3)
        answer = await self.chains.answer_with_rag(question, context)
        return KnowledgeSearchResult(answer=answer, sources=sources)

    async def analyze_log(self, log_text: str) -> LogAnalysisResult:
        return await self.chains.analyze_log(log_text)
