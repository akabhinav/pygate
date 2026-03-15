"""Rate limiting middleware — delegates to core rate_limiter."""

from __future__ import annotations

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Rate limiting is handled at the endpoint level (not middleware)
    because we need token estimation which requires parsing the request body.

    This middleware exists as a placeholder for global request-level
    rate limiting (e.g., max parallel requests) and for adding
    rate limit headers to responses.
    """

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        # Add rate limit headers if available
        if hasattr(request.state, "rate_limit_info"):
            info = request.state.rate_limit_info
            response.headers["X-RateLimit-Limit-RPM"] = str(info.get("rpm_limit", ""))
            response.headers["X-RateLimit-Remaining-RPM"] = str(info.get("rpm_remaining", ""))
            response.headers["X-RateLimit-Limit-TPM"] = str(info.get("tpm_limit", ""))
            response.headers["X-RateLimit-Remaining-TPM"] = str(info.get("tpm_remaining", ""))

        return response
