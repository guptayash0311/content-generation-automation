"""Unit tests for OpenRouterService."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from openai import APITimeoutError
from pydantic import BaseModel

from services.openrouter_service import OpenRouterService


class SampleSchema(BaseModel):
    title: str
    score: float
    tags: list[str]


class TestOpenRouterService:

    def setup_method(self):
        self.service = OpenRouterService(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            timeout=10,
            max_retries=2,
        )

    def _mock_response(self, content: str):
        """Build a mock OpenAI chat completion response."""
        choice = MagicMock()
        choice.message.content = content
        choice.finish_reason = "stop"
        response = MagicMock()
        response.choices = [choice]
        response.model = "google/gemini-2.0-flash-001"
        return response

    def test_complete_returns_content_string(self):
        expected = "Hello from the LLM"
        with patch.object(
            self.service._client.chat.completions, "create",
            return_value=self._mock_response(expected),
        ):
            result = self.service.complete(
                model="test/model",
                system_prompt="You are helpful.",
                user_message="Say hello.",
            )
        assert result == expected

    def test_complete_json_parses_valid_json(self):
        valid_json = json.dumps({
            "title": "GPT-5 Launch",
            "score": 9.0,
            "tags": ["ai", "llm"],
        })
        with patch.object(
            self.service._client.chat.completions, "create",
            return_value=self._mock_response(valid_json),
        ):
            result = self.service.complete_json(
                model="test/model",
                system_prompt="Return JSON.",
                user_message="Score this topic.",
                response_model=SampleSchema,
            )
        assert isinstance(result, SampleSchema)
        assert result.title == "GPT-5 Launch"
        assert result.score == 9.0
        assert result.tags == ["ai", "llm"]

    def test_complete_json_strips_markdown_fences(self):
        """LLM wrapped the JSON in ```json ... ``` — should be stripped."""
        fenced_json = "```json\n{\"title\": \"Test\", \"score\": 7.5, \"tags\": []}\n```"
        with patch.object(
            self.service._client.chat.completions, "create",
            return_value=self._mock_response(fenced_json),
        ):
            result = self.service.complete_json(
                model="test/model",
                system_prompt="Return JSON.",
                user_message="Score.",
                response_model=SampleSchema,
            )
        assert result.title == "Test"

    def test_complete_json_raises_on_invalid_json(self):
        with patch.object(
            self.service._client.chat.completions, "create",
            return_value=self._mock_response("This is not JSON at all"),
        ):
            with pytest.raises(ValueError, match="invalid JSON"):
                self.service.complete_json(
                    model="test/model",
                    system_prompt="Return JSON.",
                    user_message="Score.",
                    response_model=SampleSchema,
                )

    def test_complete_json_raises_on_schema_mismatch(self):
        wrong_schema = json.dumps({"wrong_field": "bad"})
        with patch.object(
            self.service._client.chat.completions, "create",
            return_value=self._mock_response(wrong_schema),
        ):
            with pytest.raises(ValueError, match="schema"):
                self.service.complete_json(
                    model="test/model",
                    system_prompt="Return JSON.",
                    user_message="Score.",
                    response_model=SampleSchema,
                )

    def test_complete_raises_on_empty_response(self):
        with patch.object(
            self.service._client.chat.completions, "create",
            return_value=self._mock_response(""),
        ):
            with pytest.raises(RuntimeError, match="Empty response"):
                self.service.complete(
                    model="test/model",
                    system_prompt="Return something.",
                    user_message="Test.",
                )
