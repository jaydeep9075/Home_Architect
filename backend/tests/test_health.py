"""Smoke tests for the hello-world surface."""

from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_root(client: TestClient) -> None:
    body = client.get("/").json()
    assert body["message"] == "Hello, world"
