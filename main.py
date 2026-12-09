
from fastapi import FastAPI

from app.core.config import settings
from app.api.routes import router


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Advanced RAG Agent with Context Compression and Semantic Memory",
)

# Register API routes
app.include_router(router)


@app.get("/")
async def root():
    return {
        "message": "Advanced RAG Agent is running",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
    }
