"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI
from loguru import logger

from benchmind import __version__
from benchmind.config import get_settings
from benchmind.serving.middleware import (
    get_limiter,
    rate_limit_exceeded_handler,
    setup_middleware,
)
from benchmind.serving.routes import health, query, scout, xg

from slowapi.errors import RateLimitExceeded


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown logic."""
    logger.info("Starting BenchMind API...")
    settings = get_settings()

    # Load xG model if available
    try:
        model_path = settings.models_dir / "xg_model.json"
        features_path = settings.models_dir / "feature_names.txt"
        if model_path.exists() and features_path.exists():
            from benchmind.models.xg.train import load_model

            model = load_model(model_path)
            feature_names = features_path.read_text().strip().split("\n")
            xg.set_model(model, feature_names)
            logger.info(f"xG model loaded: {len(feature_names)} features")
        else:
            logger.warning("xG model not found — /xg endpoints will return 503")
    except Exception as e:
        logger.error(f"Failed to load xG model: {e}")

    yield

    logger.info("Shutting down BenchMind API...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="BenchMind API",
        description="AI-Powered Tactical Intelligence for Hockey",
        version=__version__,
        lifespan=lifespan,
    )

    # Middleware
    setup_middleware(app)

    # Rate limiting
    limiter = get_limiter()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

    # Routes
    prefix = "/api/v1"
    app.include_router(health.router, prefix=prefix)
    app.include_router(xg.router, prefix=prefix)
    app.include_router(query.router, prefix=prefix)
    app.include_router(scout.router, prefix=prefix)

    return app


def run() -> None:
    """Run the API server (for poetry scripts entrypoint)."""
    settings = get_settings()
    uvicorn.run(
        "benchmind.serving.api:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
