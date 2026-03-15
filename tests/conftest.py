"""Shared test fixtures."""
import os
import pytest
import pytest_asyncio

# Set test environment variables before any imports
os.environ["PYGATE_MASTER_KEY"] = "sk-test-master-key"
os.environ["PYGATE_SALT_KEY"] = "test-salt-key-for-testing"
os.environ["PYGATE_ENV"] = "dev"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///test.db"

@pytest.fixture
def master_key():
    return "sk-test-master-key"

@pytest.fixture
def sample_chat_request():
    return {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"}
        ],
        "temperature": 0.7,
        "max_tokens": 100,
    }

@pytest.fixture
def sample_openai_response():
    return {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello! How can I help?"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }

@pytest_asyncio.fixture
async def fake_redis():
    import fakeredis.aioredis
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield redis
    await redis.close()
