"""FastAPI dependency providers.

Request-scoped resources -- database sessions, the knowledge-base registry,
the LLM client -- injected into route handlers so they stay substitutable in
tests.

Everything the API needs from the outside world is reached through exactly one
of these callables. That is what makes :mod:`app.api.routes` testable: a test
overrides the standards knowledge base with a synthetic one, or the solver with
a fixed candidate set, and the wiring under test is unchanged.

The knowledge bases are process-cached by their loaders, so the dependency is a
lookup rather than a re-read of the YAML on every request.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db import get_engine, get_session_factory
from app.feedback.schema import create_feedback_schema
from app.kb.standards_loader import StandardsKnowledgeBase, get_standards_kb
from app.kb.vaastu_loader import VaastuKnowledgeBase, get_vaastu_kb
from app.llm.client import LLMClient, get_llm_client
from app.solver.layout_solver import solve_top_candidates
from app.solver.models import SolverResult

__all__ = [
    "LayoutSolver",
    "get_feedback_session",
    "get_layout_solver",
    "get_llm_client_dependency",
    "get_standards_kb_dependency",
    "get_vaastu_kb_dependency",
    "kb_fingerprint",
]

#: The one call the API makes into Phase 4. Typed as a callable so a test can
#: substitute a deterministic candidate set for a 30-second CP-SAT solve.
LayoutSolver = Callable[..., SolverResult]


def get_vaastu_kb_dependency() -> VaastuKnowledgeBase:
    """The process-wide Vaastu knowledge base (Phase 1)."""
    return get_vaastu_kb()


def get_standards_kb_dependency() -> StandardsKnowledgeBase:
    """The process-wide building-standards knowledge base (Phase 2)."""
    return get_standards_kb()


def get_layout_solver() -> LayoutSolver:
    """The layout solver entry point (Phase 4.6)."""
    return solve_top_candidates


def get_llm_client_dependency() -> LLMClient | None:
    """The configured LLM provider, or ``None`` when none is configured.

    ``None`` rather than an exception, because the two callers want opposite
    things from a missing provider: requirement parsing cannot happen at all
    without one (the route answers 503), while the plain-language summary is an
    optional garnish on an already-computed report and must never take a
    generated layout down with it.
    """
    try:
        return get_llm_client()
    except Exception:  # noqa: BLE001 - provider construction failure is not fatal here
        return None


_SCHEMA_READY: set[str] = set()


def _ensure_feedback_schema() -> None:
    """Create the feedback tables once per engine, if they are not there yet."""
    engine = get_engine()
    key = str(engine.url)
    if key in _SCHEMA_READY:
        return
    create_feedback_schema(engine)
    _SCHEMA_READY.add(key)


def get_feedback_session() -> Iterator[Session]:
    """A database session for the feedback log (Phase 8).

    The feedback store is a hard dependency of every write endpoint, not a
    nice-to-have: a generation nobody recorded cannot be tied to the edit or the
    export that followed it, and the whole point of Phase 8 is that those three
    events line up afterwards. So an unreachable database is a 503 rather than a
    silently unlogged success.
    """
    try:
        _ensure_feedback_schema()
        factory = get_session_factory()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"feedback store is unavailable: {exc}",
        ) from exc

    session = factory()
    try:
        yield session
    finally:
        session.close()


@lru_cache(maxsize=8)
def kb_fingerprint(root: Path) -> tuple[str, str]:
    """``(version, sha256)`` identifying the exact rule files that were loaded.

    Phase 8 records this on every generation event so a layout logged today can
    still be explained after the knowledge base has moved on: the version is the
    ``version:`` key the YAML files declare, and the hash pins the bytes behind
    it, because an edited-but-unversioned rule file is the failure mode that
    would otherwise make the whole corpus unreliable.
    """
    import yaml  # local import: only the fingerprint path needs the parser

    digest = hashlib.sha256()
    versions: list[int] = []
    for path in sorted(Path(root).glob("*.yaml")):
        digest.update(path.name.encode("utf-8"))
        payload = path.read_bytes()
        digest.update(payload)
        try:
            document: Any = yaml.safe_load(payload.decode("utf-8"))
        except yaml.YAMLError:  # pragma: no cover - the loaders reject these first
            continue
        if isinstance(document, dict) and isinstance(document.get("version"), int):
            versions.append(int(document["version"]))

    version = f"{Path(root).name}-v{max(versions)}" if versions else f"{Path(root).name}-v0"
    return version, digest.hexdigest()
