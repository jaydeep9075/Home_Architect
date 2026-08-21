"""Tests for parser LLM wrapper behavior."""

from __future__ import annotations

import pytest

from app.llm.client import LLMClient, LLMClientError
from app.parser import llm_client as parser_llm_client


class _FakeLLMClient(LLMClient):
    def __init__(self, response: str = "{}") -> None:
        self.response = response
        self.prompts: list[str] = []

    def extract_json(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


class _CrashLLMClient(LLMClient):
    def extract_json(self, prompt: str) -> str:
        raise RuntimeError("boom")


def test_extract_json_delegates_to_injected_client() -> None:
    fake = _FakeLLMClient('{"ok": true}')

    result = parser_llm_client.extract_json("extract rooms", client=fake)

    assert result == '{"ok": true}'
    assert fake.prompts == ["extract rooms"]


def test_extract_json_uses_factory_when_client_not_provided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeLLMClient('{"provider": "factory"}')

    monkeypatch.setattr(parser_llm_client, "get_llm_client", lambda: fake)

    result = parser_llm_client.extract_json("extract plot")

    assert result == '{"provider": "factory"}'
    assert fake.prompts == ["extract plot"]


def test_extract_json_rejects_blank_prompt() -> None:
    with pytest.raises(LLMClientError, match="non-empty"):
        parser_llm_client.extract_json("   ", client=_FakeLLMClient())


def test_extract_json_wraps_unexpected_error() -> None:
    with pytest.raises(LLMClientError, match="Unexpected parser LLM client error"):
        parser_llm_client.extract_json("extract", client=_CrashLLMClient())
