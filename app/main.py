"""
ỌRỌ̀ — FastAPI Application Entry Point

The main application server. Serves:
- Translation API endpoints (/api/translate/*)
- Evaluation API endpoints (/api/evaluate/*)
- Static frontend files (frontend/*)
"""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from prometheus_fastapi_instrumentator import Instrumentator
import time
from fastapi import Request

from app.routers import webhook
from config import settings

# ── Logging Setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("oro")

# ── FastAPI App ──────────────────────────────────────────────────
app = FastAPI(
    title="ỌRỌ̀ — Yoruba-English Voice Translation",
    description=(
        "A modular, production-quality voice translation pipeline "
        "optimized for Nigerian marketplace conversations. "
        "Handles Yoruba-English code-switching, diacritic restoration, "
        "and natural-sounding TTS output."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (allow frontend to call API) ───────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Metrics (Prometheus) ────────────────────────────────────────
Instrumentator().instrument(app).expose(app)

# ── Request Logging Middleware ──────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}ms")
    return response

# ── Register Routers ────────────────────────────────────────────
app.include_router(webhook.router)

# ── Serve Frontend Static Files ─────────────────────────────────
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/")
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "ỌRỌ̀ API is running. Visit /docs for API documentation."}


# Mount static files (CSS, JS)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ── Startup / Shutdown Events ───────────────────────────────────
@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("  ỌRỌ̀ — Cloud-Native Voice Agent Webhook")
    logger.info("=" * 60)
    logger.info(f"  Device: {settings.HOST}:{settings.PORT}")
    logger.info(f"  Debug: {settings.DEBUG}")
    logger.info("=" * 60)
    logger.info("  Visit http://localhost:8000 for the web UI")
    logger.info("  Visit http://localhost:8000/docs for API docs")
    logger.info("=" * 60)


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("ỌRỌ̀ shutdown complete.")


# ── Health Check ─────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "ỌRỌ̀",
        "version": "1.0.0",
    }
