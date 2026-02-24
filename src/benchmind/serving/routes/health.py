"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from benchmind import __version__
from benchmind.config import get_settings
from benchmind.serving.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """System health check endpoint."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=__version__,
        model_version=settings.xg_model_version,
    )
