"""Key extraction + validation middleware."""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

# Paths that don't require authentication
PUBLIC_PATHS = {
    "/health",
    "/health/liveliness",
    "/health/readiness",
    "/docs",
    "/ui",
    "/openapi.json",
    "/redoc",
}


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Skip auth for public paths
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        # Extract Bearer token
        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Missing or invalid Authorization header. Expected: Bearer <api_key>",
                        "type": "authentication_error",
                        "code": "401",
                    }
                },
            )

        raw_key = auth_header[7:]  # Strip "Bearer "
        if not raw_key:
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Empty API key",
                        "type": "authentication_error",
                        "code": "401",
                    }
                },
            )

        # Store raw key in request state for downstream auth dependency
        request.state.raw_api_key = raw_key
        return await call_next(request)
