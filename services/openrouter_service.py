"""
OpenRouter LLM client service.

Wraps the OpenAI-compatible SDK to communicate with OpenRouter's API.
All LLM calls in the platform go through this single service — agents
never import the OpenAI SDK directly.

Features:
- Per-task model routing (analysis_model, ranking_model, brief_model)
- Automatic JSON parsing with Pydantic validation
- Exponential backoff retry on transient API errors
- Configurable timeout per request
- OpenRouter-specific request headers for attribution
"""

from __future__ import annotations

import json
from typing import Type, TypeVar

from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel

from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

# OpenRouter attribution headers (optional but good practice)
_OPENROUTER_EXTRA_HEADERS = {
    "HTTP-Referer": "https://github.com/ai-content-intelligence-platform",
    "X-Title": "AI Content Intelligence Platform",
}


class OpenRouterService:
    """
    OpenRouter API client with retry, timeout, and structured JSON output.

    Args:
        api_key: Your OpenRouter API key.
        base_url: OpenRouter API base URL (default: https://openrouter.ai/api/v1).
        timeout: Per-request timeout in seconds.
        max_retries: Maximum retry attempts on transient errors.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: int = 90,
        max_retries: int = 3,
    ) -> None:
        self._max_retries = max_retries
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout),
            default_headers=_OPENROUTER_EXTRA_HEADERS,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete(
        self,
        model: str,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        """
        Send a chat completion and return the raw text response.

        Args:
            model: OpenRouter model ID (e.g. 'google/gemini-2.0-flash-001').
            system_prompt: System role content.
            user_message: User role content.
            temperature: Sampling temperature (0.0 = deterministic).
            max_tokens: Maximum output tokens.

        Returns:
            Raw assistant response string.

        Raises:
            RuntimeError: If all retry attempts fail.
        """
        return self._complete_with_retry(
            model=model,
            system_prompt=system_prompt,
            user_message=user_message,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def complete_json(
        self,
        model: str,
        system_prompt: str,
        user_message: str,
        response_model: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> T:
        """
        Send a completion and parse the JSON response into a Pydantic model.

        The system prompt is automatically augmented with a JSON-output
        instruction. Markdown code fences in the response are stripped.

        Args:
            model: OpenRouter model ID.
            system_prompt: System role content (JSON instruction is appended).
            user_message: User role content.
            response_model: Pydantic class to validate the response against.
            temperature: Sampling temperature (lower = more consistent JSON).
            max_tokens: Maximum output tokens.

        Returns:
            Validated Pydantic model instance.

        Raises:
            ValueError: If the response cannot be parsed or validated.
            RuntimeError: If all retry attempts fail.
        """
        json_instruction = (
            "\n\nCRITICAL OUTPUT REQUIREMENTS:\n"
            "- Respond with ONLY valid JSON.\n"
            "- No markdown code fences (no ```json or ```).\n"
            "- No explanation or preamble before or after the JSON.\n"
            "- The JSON must strictly match the requested schema.\n"
            "- All strings must be properly escaped.\n"
            "- All numeric fields must be numbers, not strings."
        )

        raw = self.complete(
            model=model,
            system_prompt=system_prompt + json_instruction,
            user_message=user_message,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return self._parse_and_validate(raw, response_model)

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    @with_retry(
        max_attempts=3,
        base_delay=2.0,
        max_delay=30.0,
        backoff_factor=2.0,
        exceptions=(APIError, APITimeoutError, RateLimitError, RuntimeError),
    )
    def _complete_with_retry(
        self,
        model: str,
        system_prompt: str,
        user_message: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Internal completion call — retry decorator is applied here."""
        logger.debug(
            "LLM call: model=%s, temp=%.2f, max_tokens=%d, "
            "system=%d chars, user=%d chars",
            model, temperature, max_tokens, len(system_prompt), len(user_message),
        )

        response = self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content
        if not content:
            raise RuntimeError(f"Empty response from model '{model}'")

        logger.debug(
            "LLM response: %d chars, model_used=%s, finish_reason=%s",
            len(content),
            response.model,
            response.choices[0].finish_reason,
        )
        return content

    def _parse_and_validate(self, raw: str, response_model: Type[T]) -> T:
        """
        Parse a raw string as JSON and validate against a Pydantic model.

        Handles the common case where LLMs wrap JSON in markdown code fences
        despite explicit instructions not to.
        """
        cleaned = raw.strip()

        # Strip markdown code fences if the model included them anyway
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove opening fence line (```json or ```)
            lines = lines[1:] if lines[0].startswith("```") else lines
            # Remove closing fence line
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error(
                "JSON parse failure. raw_length=%d, preview=%.300s",
                len(raw), raw,
            )
            raise ValueError(
                f"LLM returned invalid JSON ({exc}). "
                f"First 200 chars: {raw[:200]!r}"
            ) from exc

        try:
            return response_model.model_validate(data)
        except Exception as exc:
            logger.error(
                "Pydantic validation failure for %s: %s. data_preview=%s",
                response_model.__name__, exc, str(data)[:300],
            )
            raise ValueError(
                f"LLM response did not match {response_model.__name__} schema: {exc}"
            ) from exc
