"""Parser-facing LLM wrapper for requirement extraction.

Delegates to the configured provider client and returns raw text responses.
JSON parsing and schema validation stay in caller code.
"""

from __future__ import annotations

from app.llm.client import LLMClient, LLMClientError, get_llm_client


def extract_json(prompt: str, client: LLMClient | None = None) -> str:
	"""Return raw text from the configured LLM provider for a parser prompt."""

	if prompt.strip() == "":
		raise LLMClientError("Prompt must be a non-empty string")

	active_client = client or get_llm_client()
	try:
		return active_client.extract_json(prompt)
	except LLMClientError:
		raise
	except Exception as exc:
		raise LLMClientError("Unexpected parser LLM client error") from exc
