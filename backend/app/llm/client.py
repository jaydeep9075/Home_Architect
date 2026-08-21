"""Provider-agnostic LLM clients for requirement extraction.

This module returns raw text responses only. JSON parsing and schema validation
stay in caller code.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from json import JSONDecodeError
from typing import Any

import httpx

try:
    from anthropic import Anthropic
    from anthropic import APIConnectionError as AnthropicAPIConnectionError
    from anthropic import APIStatusError as AnthropicAPIStatusError
    from anthropic import APITimeoutError as AnthropicAPITimeoutError
    from anthropic import RateLimitError as AnthropicRateLimitError
except ImportError:  # pragma: no cover - depends on optional runtime install.
    Anthropic = None
    AnthropicAPIConnectionError = Exception
    AnthropicAPIStatusError = Exception
    AnthropicAPITimeoutError = Exception
    AnthropicRateLimitError = Exception


DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5"
DEFAULT_GEMINI_MODEL = "gemini-3.1-pro"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class LLMClientError(RuntimeError):
    """Raised when an LLM provider call fails or returns invalid data."""


class LLMClient(ABC):
    """Abstract interface for text-in, raw-text-out LLM extraction calls."""

    @abstractmethod
    def extract_json(self, prompt: str) -> str:
        """Return the provider's raw text response."""


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise LLMClientError(f"Missing required environment variable: {name}")
    return value


def _timeout_seconds() -> float:
    raw = os.getenv("LLM_TIMEOUT_SECONDS", "30")
    try:
        return float(raw)
    except ValueError as exc:
        raise LLMClientError("LLM_TIMEOUT_SECONDS must be a valid number") from exc


class AnthropicClient(LLMClient):
    """LLM client implementation backed by Anthropic Claude."""

    def __init__(self) -> None:
        if Anthropic is None:
            raise LLMClientError(
                "Anthropic SDK is not installed. Install `anthropic` to use AnthropicClient."
            )
        api_key = _require_env("ANTHROPIC_API_KEY")
        self._model = os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self._client = Anthropic(api_key=api_key)

    def extract_json(self, prompt: str) -> str:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            text_blocks = [block.text for block in response.content if hasattr(block, "text")]
            if not text_blocks:
                raise LLMClientError("Anthropic response did not contain text content")
            return "\n".join(text_blocks)
        except AnthropicRateLimitError as exc:
            raise LLMClientError("Anthropic rate limit reached") from exc
        except AnthropicAPITimeoutError as exc:
            raise LLMClientError("Anthropic request timed out") from exc
        except AnthropicAPIConnectionError as exc:
            raise LLMClientError("Anthropic connection error") from exc
        except AnthropicAPIStatusError as exc:
            raise LLMClientError(f"Anthropic API error: status={exc.status_code}") from exc
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError("Unexpected Anthropic client error") from exc


class GeminiClient(LLMClient):
    """LLM client implementation backed by Google Gemini."""

    def __init__(self) -> None:
        self._api_key = _require_env("GEMINI_API_KEY")
        self._model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self._timeout = _timeout_seconds()

    def extract_json(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0},
        }
        try:
            response = httpx.post(
                url,
                params={"key": self._api_key},
                json=payload,
                timeout=self._timeout,
            )
            if response.status_code == 429:
                raise LLMClientError("Gemini rate limit reached")
            response.raise_for_status()
            data = response.json()
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except LLMClientError:
            raise
        except httpx.TimeoutException as exc:
            raise LLMClientError("Gemini request timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMClientError(
                f"Gemini API error: status={exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMClientError("Gemini network error") from exc
        except (JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMClientError("Malformed Gemini response") from exc


class OpenAIClient(LLMClient):
    """LLM client implementation backed by OpenAI GPT models."""

    def __init__(self) -> None:
        self._api_key = _require_env("OPENAI_API_KEY")
        self._model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        self._timeout = _timeout_seconds()

    def extract_json(self, prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=self._timeout)
            if response.status_code == 429:
                raise LLMClientError("OpenAI rate limit reached")
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except LLMClientError:
            raise
        except httpx.TimeoutException as exc:
            raise LLMClientError("OpenAI request timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMClientError(
                f"OpenAI API error: status={exc.response.status_code}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMClientError("OpenAI network error") from exc
        except (JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LLMClientError("Malformed OpenAI response") from exc


def _anthropic_builder() -> LLMClient:
    return AnthropicClient()


def _gemini_builder() -> LLMClient:
    return GeminiClient()


def _openai_builder() -> LLMClient:
    return OpenAIClient()


DEFAULT_CLIENT_BUILDERS: Mapping[str, Callable[[], LLMClient]] = {
    "anthropic": _anthropic_builder,
    "gemini": _gemini_builder,
    "openai": _openai_builder,
}


def get_llm_client(
    client_builders: Mapping[str, Callable[[], LLMClient]] | None = None,
) -> LLMClient:
    """Return the configured provider implementation from LLM_PROVIDER."""

    builders = client_builders or DEFAULT_CLIENT_BUILDERS
    provider_raw = os.getenv("LLM_PROVIDER")
    provider = "anthropic" if provider_raw is None else provider_raw.strip().lower()

    if provider not in builders:
        supported = ", ".join(sorted(builders))
        raise ValueError(
            f"Unrecognized LLM_PROVIDER '{provider_raw}'. Expected one of: {supported}"
        )

    return builders[provider]()
