"""
Tests for tensor_memory.llm — OllamaLLM async chat client with mocked HTTP.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from tensor_memory.llm import OllamaLLM


def _mock_response(data: dict, status_code: int = 200) -> httpx.Response:
    """Build a fake httpx.Response with JSON body."""
    return httpx.Response(
        status_code=status_code,
        json=data,
        request=httpx.Request("GET", "http://test"),
    )


class TestListModels:
    async def test_list_models(self):
        """list_models should parse /api/tags response into a model list."""
        tags_payload = {
            "models": [
                {"name": "llama3:8b", "size": 4_000_000_000, "modified_at": "2024-01-01"},
                {"name": "gemma3:2b", "size": 1_500_000_000, "modified_at": "2024-02-01"},
            ]
        }

        llm = OllamaLLM(base_url="http://fake:11434")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.get = AsyncMock(return_value=_mock_response(tags_payload))
        llm._client = mock_client

        models = await llm.list_models()

        assert len(models) == 2
        assert models[0]["name"] == "llama3:8b"
        assert models[0]["size"] == 4_000_000_000
        assert models[1]["name"] == "gemma3:2b"


class TestDetectModel:
    async def test_detect_model_prefers_llama3(self):
        """When multiple models are available, llama3 should be selected first."""
        tags_payload = {
            "models": [
                {"name": "gemma3:2b", "size": 0, "modified_at": ""},
                {"name": "mistral:7b", "size": 0, "modified_at": ""},
                {"name": "llama3:8b", "size": 0, "modified_at": ""},
            ]
        }

        llm = OllamaLLM(base_url="http://fake:11434")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.get = AsyncMock(return_value=_mock_response(tags_payload))
        llm._client = mock_client

        detected = await llm.detect_model()
        assert detected == "llama3:8b"

    async def test_detect_model_fallback(self):
        """When no priority models match, fall back to the first non-embed model."""
        tags_payload = {
            "models": [
                {"name": "gemma3:2b", "size": 0, "modified_at": ""},
            ]
        }

        llm = OllamaLLM(base_url="http://fake:11434")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.get = AsyncMock(return_value=_mock_response(tags_payload))
        llm._client = mock_client

        detected = await llm.detect_model()
        assert detected == "gemma3:2b"


class TestChat:
    async def test_chat_returns_response(self):
        """chat() should return the assistant message content."""
        chat_payload = {
            "message": {"content": "Hello!"},
            "done": True,
        }

        llm = OllamaLLM(base_url="http://fake:11434", default_model="llama3:8b")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.post = AsyncMock(return_value=_mock_response(chat_payload))
        llm._client = mock_client

        messages = [{"role": "user", "content": "Hi"}]
        result = await llm.chat(messages)

        assert result == "Hello!"

    async def test_chat_formats_messages(self):
        """The request body sent to Ollama should have correct format."""
        chat_payload = {
            "message": {"content": "ok"},
            "done": True,
        }

        llm = OllamaLLM(base_url="http://fake:11434", default_model="testmodel")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.post = AsyncMock(return_value=_mock_response(chat_payload))
        llm._client = mock_client

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 2+2?"},
        ]
        await llm.chat(messages, model="testmodel", temperature=0.5)

        # Verify the POST call arguments
        mock_client.post.assert_called_once()
        call_args = mock_client.post.call_args
        assert call_args[0][0] == "/api/chat"

        sent_payload = call_args[1]["json"]
        assert sent_payload["model"] == "testmodel"
        assert sent_payload["messages"] == messages
        assert sent_payload["stream"] is False
        assert sent_payload["options"]["temperature"] == 0.5

    async def test_chat_uses_default_model(self):
        """When no model is specified, chat should auto-detect via detect_model."""
        tags_payload = {
            "models": [
                {"name": "llama3:8b", "size": 0, "modified_at": ""},
            ]
        }
        chat_payload = {
            "message": {"content": "response"},
            "done": True,
        }

        llm = OllamaLLM(base_url="http://fake:11434")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.get = AsyncMock(return_value=_mock_response(tags_payload))
        mock_client.post = AsyncMock(return_value=_mock_response(chat_payload))
        llm._client = mock_client

        messages = [{"role": "user", "content": "test"}]
        result = await llm.chat(messages)

        # Should have called GET /api/tags for auto-detection
        mock_client.get.assert_called_once()
        # Should have used the detected model
        sent_payload = mock_client.post.call_args[1]["json"]
        assert sent_payload["model"] == "llama3:8b"
        assert result == "response"

    async def test_chat_timeout_error(self):
        """A timeout during chat should raise ConnectionError."""
        llm = OllamaLLM(base_url="http://fake:11434", default_model="llama3:8b")
        mock_client = AsyncMock(spec=httpx.AsyncClient)
        mock_client.is_closed = False
        mock_client.post = AsyncMock(side_effect=httpx.TimeoutException("timed out"))
        llm._client = mock_client

        messages = [{"role": "user", "content": "hello"}]
        with pytest.raises(ConnectionError, match="timed out"):
            await llm.chat(messages)
