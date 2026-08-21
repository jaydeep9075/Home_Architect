"""Tests for LLM client provider selection."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from app.llm.client import LLMClient, get_llm_client


class FakeLLMClient(LLMClient):
    """Test double used to assert provider selection."""

    def __init__(self, provider: str) -> None:
        self.provider = provider

    def extract_json(self, prompt: str) -> str:
        return f"{self.provider}:{prompt}"


def _builders() -> dict[str, Callable[[], LLMClient]]:
    return {
        "anthropic": lambda: FakeLLMClient("anthropic"),
        "gemini": lambda: FakeLLMClient("gemini"),
        "openai": lambda: FakeLLMClient("openai"),
    }


def test_factory_defaults_to_anthropic_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    client = get_llm_client(client_builders=_builders())

    assert isinstance(client, FakeLLMClient)
    assert client.provider == "anthropic"


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("anthropic", "anthropic"),
        ("gemini", "gemini"),
        ("openai", "openai"),
        ("GEMINI", "gemini"),
    ],
)
def test_factory_selects_provider_from_env(
    monkeypatch: pytest.MonkeyPatch, provider: str, expected: str
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", provider)

    client = get_llm_client(client_builders=_builders())

    assert isinstance(client, FakeLLMClient)
    assert client.provider == expected


def test_factory_raises_on_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    with pytest.raises(ValueError, match="Unrecognized LLM_PROVIDER"):
        get_llm_client(client_builders=_builders())
