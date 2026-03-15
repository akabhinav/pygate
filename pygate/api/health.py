"""Health check endpoints."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health():
    return {"status": "healthy"}


@router.get("/health/liveliness")
async def liveliness():
    return {"status": "alive"}


@router.get("/health/readiness")
async def readiness():
    return {"status": "ready"}
