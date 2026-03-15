"""GET /v1/models endpoint."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request

from pygate.core.auth import KeyContext, get_key_context

router = APIRouter(tags=["models"])


@router.get("/models")
async def list_models(
    request: Request,
    key_ctx: KeyContext = Depends(get_key_context),
):
    """List available models in OpenAI-compatible format."""
    model_registry = request.app.state.model_registry
    all_models = model_registry.list_models()

    # Filter by allowed models if key has restrictions
    if key_ctx.allowed_models:
        all_models = [m for m in all_models if m in key_ctx.allowed_models]

    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "pygate",
            }
            for model_name in all_models
        ],
    }
