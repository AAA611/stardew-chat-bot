import asyncio
import importlib.metadata
import json

from langchain_core.tools import tool

from app.models.schemas import DependencyCheckResult, KnowledgeSearchResult
from app.services.chains import ChainService
from app.services.knowledge_base import KnowledgeBaseService


DEFAULT_DEPENDENCIES = ["fastapi", "langchain", "langchain-ollama", "faiss-cpu", "httpx"]


def build_agent_tools(
    knowledge_base: KnowledgeBaseService,
    chains: ChainService,
):
    @tool
    async def search_knowledge_base(query: str) -> str:
        """Search the FAISS knowledge base and answer with retrieved context."""
        context, sources = await knowledge_base.retrieve_context(query, top_k=3)
        answer = await chains.answer_with_rag(query, context)
        result = KnowledgeSearchResult(answer=answer, sources=sources)
        return json.dumps(result.model_dump(), ensure_ascii=False, indent=2)

    @tool
    async def analyze_log(log_text: str) -> str:
        """Analyze application logs and return a structured JSON report."""
        result = await chains.analyze_log(log_text)
        return json.dumps(result.model_dump(), ensure_ascii=False, indent=2)

    @tool
    async def check_dependencies(packages: str = "") -> str:
        """Check whether comma-separated Python packages are installed."""
        names = [item.strip() for item in packages.split(",") if item.strip()]
        if not names:
            names = DEFAULT_DEPENDENCIES

        results = await asyncio.gather(
            *[_check_single_package(package_name) for package_name in names]
        )
        payload = [result.model_dump() for result in results]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    return [search_knowledge_base, analyze_log, check_dependencies]


async def _check_single_package(package_name: str) -> DependencyCheckResult:
    try:
        version = await asyncio.to_thread(importlib.metadata.version, package_name)
        return DependencyCheckResult(
            package=package_name,
            installed=True,
            version=version,
            detail=f"{package_name} is installed.",
        )
    except importlib.metadata.PackageNotFoundError:
        return DependencyCheckResult(
            package=package_name,
            installed=False,
            detail=f"{package_name} is not installed.",
        )
