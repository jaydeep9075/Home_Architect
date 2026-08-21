"""Insert-only feedback event logger."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.feedback.schema import EditEvent, FinalLayoutEvent, GenerationEvent, SelectionEvent

_ALLOWED_EDIT_FIELDS = {"position", "width", "height"}


def _require(value: object, field_name: str) -> None:
    if value is None:
        raise ValueError(f"{field_name} is required")


def _normalize_json(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def log_generation(
    session: Session,
    *,
    requirement_spec: dict[str, Any],
    candidates: list[dict[str, Any]],
    vaastu_kb_version: str,
    vaastu_kb_hash: str,
    standards_kb_version: str,
    standards_kb_hash: str,
    timestamp: datetime | None = None,
) -> GenerationEvent:
    """Persist one generation event row."""
    _require(session, "session")
    _require(requirement_spec, "requirement_spec")
    _require(candidates, "candidates")
    _require(vaastu_kb_version, "vaastu_kb_version")
    _require(vaastu_kb_hash, "vaastu_kb_hash")
    _require(standards_kb_version, "standards_kb_version")
    _require(standards_kb_hash, "standards_kb_hash")

    required_candidate_fields = {
        "candidate_id",
        "rank",
        "rooms",
        "vaastu_score",
        "code_compliance_pass",
        "optimality_proven",
    }
    normalized_candidates: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        missing = sorted(required_candidate_fields - set(candidate.keys()))
        if missing:
            raise ValueError(
                f"candidates[{index}] is missing required fields: {', '.join(missing)}"
            )
        normalized_candidates.append(_normalize_json(candidate))

    event = GenerationEvent(
        requirement_spec=_normalize_json(requirement_spec),
        candidates=normalized_candidates,
        candidate_count=len(normalized_candidates),
        vaastu_kb_version=vaastu_kb_version,
        vaastu_kb_hash=vaastu_kb_hash,
        standards_kb_version=standards_kb_version,
        standards_kb_hash=standards_kb_hash,
    )
    if timestamp is not None:
        event.created_at = timestamp

    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def log_selection(
    session: Session,
    *,
    generation_event_id: int,
    selected_candidate_id: int | None,
    selected_candidate_rank: int | None,
    timestamp: datetime | None = None,
) -> SelectionEvent:
    """Persist one selection event row."""
    _require(session, "session")
    _require(generation_event_id, "generation_event_id")

    if (selected_candidate_id is None) != (selected_candidate_rank is None):
        raise ValueError(
            "selected_candidate_id and selected_candidate_rank must both be set or both be null"
        )

    event = SelectionEvent(
        generation_event_id=generation_event_id,
        selected_candidate_id=selected_candidate_id,
        selected_candidate_rank=selected_candidate_rank,
    )
    if timestamp is not None:
        event.created_at = timestamp

    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def log_edit(
    session: Session,
    *,
    selection_event_id: int,
    room_type: str,
    field_changed: str,
    old_value: dict[str, Any] | float | int,
    new_value: dict[str, Any] | float | int,
    timestamp: datetime | None = None,
) -> EditEvent:
    """Persist one edit event row."""
    _require(session, "session")
    _require(selection_event_id, "selection_event_id")
    _require(room_type, "room_type")
    _require(field_changed, "field_changed")
    _require(old_value, "old_value")
    _require(new_value, "new_value")

    if field_changed not in _ALLOWED_EDIT_FIELDS:
        raise ValueError("field_changed must be one of: position, width, height")

    event = EditEvent(
        selection_event_id=selection_event_id,
        room_type=room_type,
        field_changed=field_changed,
        old_value=_normalize_json(old_value),
        new_value=_normalize_json(new_value),
    )
    if timestamp is not None:
        event.created_at = timestamp

    session.add(event)
    session.commit()
    session.refresh(event)
    return event


def log_final_layout(
    session: Session,
    *,
    selection_event_id: int,
    rooms: list[dict[str, Any]],
    timestamp: datetime | None = None,
) -> FinalLayoutEvent:
    """Persist one final-layout event row."""
    _require(session, "session")
    _require(selection_event_id, "selection_event_id")
    _require(rooms, "rooms")

    event = FinalLayoutEvent(
        selection_event_id=selection_event_id,
        rooms=[_normalize_json(room) for room in rooms],
    )
    if timestamp is not None:
        event.created_at = timestamp

    session.add(event)
    session.commit()
    session.refresh(event)
    return event
