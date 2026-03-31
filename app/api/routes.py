from fastapi import APIRouter, Request

from app.models.schemas import (
    AnalyzeLogRequest,
    AnalyzeLogResponse,
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.services.agent_service import AgentService


router = APIRouter()


def get_agent_service(request: Request) -> AgentService:
    return request.app.state.agent_service


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    agent_service = get_agent_service(request)
    return await agent_service.get_health()


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    agent_service = get_agent_service(request)
    answer = await agent_service.chat(payload.question)
    return ChatResponse(
        answer=answer,
        tools_available=[
            "search_knowledge_base",
            "analyze_log",
            "check_dependencies",
        ],
    )


@router.post("/analyze_log", response_model=AnalyzeLogResponse)
async def analyze_log(
    payload: AnalyzeLogRequest,
    request: Request,
) -> AnalyzeLogResponse:
    agent_service = get_agent_service(request)
    analysis = await agent_service.analyze_log(payload.log_text)
    return AnalyzeLogResponse(analysis=analysis)
