from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from app.config import get_settings
from app.routers import health, extract, analyze, rewrite, arguments, fallacy, history

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rhetoriclens")

settings = get_settings()

app = FastAPI(
    title="RhetoricLens API",
    version="0.1.0",
    description="Backend API for propaganda and manipulation analysis"
)

origins = [o.strip() for o in settings.cors_origins.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(extract.router, prefix="/api", tags=["Extract"])
app.include_router(analyze.router, prefix="/api", tags=["Analyze"])
app.include_router(rewrite.router, prefix="/api", tags=["Rewrite"])
app.include_router(arguments.router, prefix="/api/arguments", tags=["Arguments"])
app.include_router(fallacy.router, prefix="/api/fallacies", tags=["Fallacies"])
app.include_router(history.router, prefix="/api/history", tags=["History"])

@app.on_event("startup")
async def startup_event():
    logger.info("Starting RhetoricLens API backend...")
    logger.info(f"CORS origins allowed: {origins}")
    if settings.gemini_api_key:
        logger.info("Gemini API key configured — rewriting enabled.")
    else:
        logger.warning("Gemini API key NOT configured — rewriting endpoint will be unavailable.")
