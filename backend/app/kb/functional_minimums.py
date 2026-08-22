"""Functional planning floors for spaces the building code does not govern.

Kept deliberately apart from :mod:`app.kb.standards_loader`. That module answers
"what does the code require here"; this one answers a different question --
"the code requires nothing, so how small can this room get before it stops being
the room" -- and the two answers must never be substitutable for one another.

A value from here is non-statutory by construction. It never reaches the code
validator and never appears in a compliance verdict; only the solver reads it,
and only for a room whose ``room_minimums.yaml`` entry is explicitly marked
``applicability: not_applicable``. Anything else is a lookup bug, not a
fallback, so :func:`functional_minimum` returns ``None`` rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from app.config import get_settings
from app.kb.room_types import canonical_room_types

SCHEMA = "standards.functional_minimums/v1"
FILENAME = "functional_minimums.yaml"


class FunctionalMinimumsError(RuntimeError):
    """Raised when the functional-minimums file is missing or malformed."""


@dataclass(frozen=True)
class FunctionalMinimum:
    """The smallest usable size of a space, with the reasoning that sets it."""

    room_type: str
    min_area_sqft: float
    min_width_ft: float
    rationale: str

    @property
    def is_statutory(self) -> bool:
        """Always false. Present so callers cannot forget to ask."""
        return False


def default_path() -> Path:
    """Where the file lives.

    Prefers the configured ``KNOWLEDGE_BASE_PATH`` (``/knowledge-base`` inside
    the container) and falls back to the repository checkout, so the same code
    loads under Docker and under a bare ``pytest`` on the host. This mirrors
    :func:`app.kb.vaastu_loader.default_kb_path` deliberately -- two knowledge
    files that resolve their locations differently is a trap.
    """
    configured = Path(get_settings().knowledge_base_path) / "standards" / FILENAME
    if configured.is_file():
        return configured
    repo_local = Path(__file__).resolve().parents[3] / "knowledge-base" / "standards" / FILENAME
    if repo_local.is_file():
        return repo_local
    return configured


def _fail(path: Path, message: str) -> FunctionalMinimumsError:
    return FunctionalMinimumsError(f"{path}: {message}")


def load_functional_minimums(path: Path | None = None) -> dict[str, FunctionalMinimum]:
    """Parse the file into ``{room_type: FunctionalMinimum}``.

    Validation is strict for the same reason the standards loader's is: a typo
    in a room type here is a room that silently keeps no floor at all, which
    shows up as a 6-inch pooja room in a delivered drawing rather than as an
    error anyone sees.
    """
    resolved = path or default_path()
    if not resolved.is_file():
        raise _fail(resolved, "required knowledge-base file is missing")

    try:
        document = yaml.safe_load(resolved.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise _fail(resolved, f"is not valid YAML: {exc}") from exc

    if not isinstance(document, dict):
        raise _fail(resolved, "top level must be a mapping")
    if document.get("schema") != SCHEMA:
        raise _fail(resolved, f"schema must be {SCHEMA!r}, found {document.get('schema')!r}")

    entries = document.get("rooms")
    if not isinstance(entries, list):
        raise _fail(resolved, "'rooms' must be a list")

    vocabulary = canonical_room_types()
    table: dict[str, FunctionalMinimum] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise _fail(resolved, f"rooms[{index}] must be a mapping")

        room_type = entry.get("room_type")
        if not isinstance(room_type, str) or room_type not in vocabulary:
            raise _fail(
                resolved,
                f"rooms[{index}] has room_type {room_type!r}, which is not in the "
                f"canonical vocabulary (app/kb/room_types.py)",
            )
        if room_type in table:
            raise _fail(resolved, f"rooms[{index}] repeats room_type {room_type!r}")

        area = entry.get("min_area_sqft")
        width = entry.get("min_width_ft")
        rationale = entry.get("rationale")
        for name, value in (("min_area_sqft", area), ("min_width_ft", width)):
            if not isinstance(value, int | float) or isinstance(value, bool) or value <= 0:
                raise _fail(
                    resolved,
                    f"rooms[{index}] ({room_type}) needs a positive number for {name}; "
                    f"found {value!r}. A functional floor of zero is not a floor",
                )
        if not isinstance(rationale, str) or not rationale.strip():
            raise _fail(
                resolved,
                f"rooms[{index}] ({room_type}) must state a rationale. A dimension "
                f"nobody can justify is exactly the kind that gets copied forward",
            )

        table[room_type] = FunctionalMinimum(
            room_type=room_type,
            min_area_sqft=float(area),
            min_width_ft=float(width),
            rationale=rationale.strip(),
        )

    return table


@lru_cache(maxsize=4)
def _cached(path: Path) -> tuple[tuple[str, FunctionalMinimum], ...]:
    return tuple(load_functional_minimums(path).items())


def get_functional_minimums(path: Path | None = None) -> dict[str, FunctionalMinimum]:
    """Process-cached view of the file."""
    return dict(_cached(path or default_path()))


def functional_minimum(room_type: str, path: Path | None = None) -> FunctionalMinimum | None:
    """The functional floor for ``room_type``, or ``None`` if none is authored.

    ``None`` is a legitimate answer and means "leave this room unconstrained
    below" -- it must not be turned into a default by the caller.
    """
    try:
        return get_functional_minimums(path).get(room_type)
    except FunctionalMinimumsError:
        return None
