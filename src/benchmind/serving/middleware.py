"""API middleware: rate limiting, CORS, and optional API key authentication."""

from __future__ import annotations

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from benchmind.config import get_settings


def get_limiter() -> Limiter:
    """Create rate limiter instance."""
    return Limiter(key_func=get_remote_address)


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> Response:
    """Handle rate limit exceeded errors."""
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please try again later."},
    )


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Optional API key authentication middleware.

    If BENCHMIND_API_KEY is set, all requests (except /health) must include
    the API key in the X-API-Key header.
    """

    async def dispatch(self, request: Request, call_next: callable) -> Response:
        settings = get_settings()

        # Skip auth if no API key configured
        if not settings.api_key:
            return await call_next(request)

        # Skip auth for health endpoint
        if request.url.path.endswith("/health"):
            return await call_next(request)

        # Check API key
        api_key = request.headers.get("X-API-Key", "")
        if api_key != settings.api_key:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all incoming requests."""

    async def dispatch(self, request: Request, call_next: callable) -> Response:
        logger.info(f"{request.method} {request.url.path}")
        response = await call_next(request)
        logger.info(f"{request.method} {request.url.path} → {response.status_code}")
        return response


def setup_middleware(app: FastAPI) -> None:
    """Configure all middleware for the FastAPI application."""
    settings = get_settings()

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging
    app.add_middleware(RequestLoggingMiddleware)

    # API key auth
    app.add_middleware(APIKeyMiddleware)
