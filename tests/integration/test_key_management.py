"""Integration tests for key management endpoints."""
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import httpx

from pygate.core.auth import KeyContext, get_key_context


@pytest.fixture
def admin_context():
    return KeyContext(key_id="master", is_master_key=True)


@pytest.fixture
def mock_app(admin_context):
    """Build a minimal FastAPI app with key management routes."""
    from fastapi import FastAPI

    from pygate.api.v1.keys import router as keys_router

    app = FastAPI()
    app.include_router(keys_router)

    app.state.db_session = AsyncMock()
    app.state.redis = AsyncMock()

    # Override auth dependency
    app.dependency_overrides[get_key_context] = lambda: admin_context
    return app


class TestKeyGeneration:
    @pytest.mark.asyncio
    async def test_generate_returns_key_with_sk_prefix(self, mock_app):
        with patch(
            "pygate.api.v1.keys.generate_api_key", return_value="sk-test-generated-key"
        ), patch(
            "pygate.api.v1.keys.hash_key",
            return_value="abc123hash",
        ), patch(
            "pygate.db.repositories.key_repo.create_key",
            new_callable=AsyncMock,
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/key/generate",
                    json={
                        "key_name": "test-key",
                        "models": ["gpt-4o"],
                        "max_budget": 100.0,
                    },
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )
            assert resp.status_code == 200
            data = resp.json()
            assert data["key"].startswith("sk-")
            assert data["key_name"] == "test-key"
            assert data["models"] == ["gpt-4o"]
            assert data["max_budget"] == 100.0


class TestKeyInfo:
    @pytest.mark.asyncio
    async def test_key_info_retrieval(self, mock_app):
        mock_row = SimpleNamespace(
            key_name="my-key",
            key_alias="alias1",
            user_id="user1",
            team_id="team1",
            spend=Decimal("5.50"),
            max_budget=Decimal("100"),
            rpm_limit=60,
            tpm_limit=50000,
            models=["gpt-4o"],
            guardrails=[],
            blocked=False,
            expires=None,
            created_at=None,
        )
        with patch(
            "pygate.api.v1.keys.hash_key", return_value="abc123hash"
        ), patch(
            "pygate.db.repositories.key_repo.get_by_hash",
            new_callable=AsyncMock,
            return_value=mock_row,
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.get(
                    "/key/info",
                    params={"key": "sk-some-key"},
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )
            assert resp.status_code == 200
            data = resp.json()
            assert data["key_name"] == "my-key"
            assert data["spend"] == 5.5
            assert data["models"] == ["gpt-4o"]


class TestKeyUpdate:
    @pytest.mark.asyncio
    async def test_key_update(self, mock_app):
        mock_row = SimpleNamespace(key_name="updated", blocked=False)
        with patch(
            "pygate.api.v1.keys.hash_key", return_value="abc123hash"
        ), patch(
            "pygate.db.repositories.key_repo.update_key",
            new_callable=AsyncMock,
            return_value=mock_row,
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/key/update",
                    json={"key": "sk-some-key", "key_name": "updated"},
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )
            assert resp.status_code == 200
            assert resp.json()["status"] == "updated"


class TestKeyDeletion:
    @pytest.mark.asyncio
    async def test_key_deletion(self, mock_app):
        with patch(
            "pygate.api.v1.keys.hash_key", return_value="abc123hash"
        ), patch(
            "pygate.db.repositories.key_repo.delete_key",
            new_callable=AsyncMock,
            return_value=True,
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/key/delete",
                    json={"key": "sk-some-key"},
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )
            assert resp.status_code == 200
            assert resp.json()["status"] == "deleted"

    @pytest.mark.asyncio
    async def test_key_deletion_not_found(self, mock_app):
        with patch(
            "pygate.api.v1.keys.hash_key", return_value="abc123hash"
        ), patch(
            "pygate.db.repositories.key_repo.delete_key",
            new_callable=AsyncMock,
            return_value=False,
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/key/delete",
                    json={"key": "sk-nonexistent"},
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )
            assert resp.status_code == 404
