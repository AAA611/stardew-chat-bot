from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.services.agent_service import AgentService


settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    agent_service = AgentService(settings)
    await agent_service.initialize()
    app.state.agent_service = agent_service
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)
app.include_router(router)
