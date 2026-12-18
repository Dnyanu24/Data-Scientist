"""FastAPI Application Main Entry Point."""
import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from sqlalchemy import text
from app.api.deps import get_current_user, owned
from app.database.session import AsyncSessionLocal
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.database.session import init_db, SyncSessionLocal
from app.models.models import BackgroundTask
from app.services.seed_data import seed_all
from app.api.v1.api import api_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_datascientist")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle handler."""
    logger.info("Initializing AI Data Scientist backend...")
    init_db()
    seed_all()

    yield

    logger.info("AI Data Scientist backend shutting down...")


app = FastAPI(
    title="AI Data Scientist API",
    description="Autonomous Full-Stack AI Data Scientist Lifecycle Engine (11 Phases)",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API v1 Router
app.include_router(api_router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "app": "AI Data Scientist",
        "version": "1.0.0",
        "status": "operational",
        "docs_url": "/docs",
        "phases": 11,
    }


@app.get("/health")
async def health_check():
    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "database": "unavailable"})
    return {
        "status": "healthy",
        "environment": settings.APP_ENV,
        "database": "connected",
        "celery_enabled": getattr(settings, "USE_CELERY", False),
    }


@app.websocket("/ws/tasks/{task_id}")
async def task_websocket_endpoint(websocket: WebSocket, task_id: int):
    """Real-time task progress streaming over WebSocket."""
    scheme, _, token = websocket.headers.get("authorization", "").partition(" ")
    try:
        async with AsyncSessionLocal() as db:
            user = await get_current_user(token if scheme.lower() == "bearer" else "", db)
    except HTTPException:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        while True:
            db = SyncSessionLocal()
            try:
                task = db.scalar(owned(BackgroundTask, user).where(BackgroundTask.id == task_id))
                if task:
                    payload = {
                        "task_id": task.id,
                        "status": task.status,
                        "progress": task.progress or 0.0,
                        "message": task.message or "",
                        "result": task.result,
                        "error": task.error,
                    }
                    await websocket.send_json(payload)
                    if task.status in ["completed", "failed"]:
                        break
                else:
                    await websocket.send_json({"error": "Task not found", "status": "failed"})
                    break
            finally:
                db.close()

            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        logger.info(f"WebSocket client disconnected for task {task_id}")
    except Exception as e:
        logger.warning(f"WebSocket error for task {task_id}: {e}")
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
