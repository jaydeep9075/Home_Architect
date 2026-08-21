"""Tests for feedback event logging and analytics queries."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.feedback.analytics_queries import (
    average_edits_per_accepted_layout,
    candidate_rank_selection_fractions,
    room_type_manual_adjustment_stats,
)
from app.feedback.logger import (
    log_edit,
    log_final_layout,
    log_generation,
    log_selection,
)
from app.feedback.schema import create_feedback_schema


@pytest.fixture
def session() -> Session:
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    create_feedback_schema(engine)
    SessionFactory = sessionmaker(bind=engine, autoflush=False, future=True)
    db = SessionFactory()
    try:
        yield db
    finally:
        db.close()


def _candidate(candidate_id: int, rank: int) -> dict:
    return {
        "candidate_id": candidate_id,
        "rank": rank,
        "rooms": [
            {
                "room_type": "kitchen",
                "x_ft": 0.0,
                "y_ft": 0.0,
                "width_ft": 10.0,
                "height_ft": 8.0,
            }
        ],
        "vaastu_score": 90.0 - rank,
        "code_compliance_pass": True,
        "optimality_proven": rank == 1,
    }


def _seed_events(session: Session) -> tuple[int, int, int]:
    g1 = log_generation(
        session,
        requirement_spec={"plot": {"width_ft": 30.0, "depth_ft": 40.0}},
        candidates=[_candidate(101, 1), _candidate(102, 2), _candidate(103, 3)],
        vaastu_kb_version="v1",
        vaastu_kb_hash="vh1",
        standards_kb_version="s1",
        standards_kb_hash="sh1",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )
    g2 = log_generation(
        session,
        requirement_spec={"plot": {"width_ft": 32.0, "depth_ft": 44.0}},
        candidates=[_candidate(201, 1), _candidate(202, 2)],
        vaastu_kb_version="v1",
        vaastu_kb_hash="vh1",
        standards_kb_version="s1",
        standards_kb_hash="sh1",
    )
    g3 = log_generation(
        session,
        requirement_spec={"plot": {"width_ft": 28.0, "depth_ft": 36.0}},
        candidates=[_candidate(301, 1)],
        vaastu_kb_version="v2",
        vaastu_kb_hash="vh2",
        standards_kb_version="s2",
        standards_kb_hash="sh2",
    )

    s1 = log_selection(
        session,
        generation_event_id=g1.id,
        selected_candidate_id=102,
        selected_candidate_rank=2,
    )
    _ = log_selection(
        session,
        generation_event_id=g2.id,
        selected_candidate_id=None,
        selected_candidate_rank=None,
    )
    s3 = log_selection(
        session,
        generation_event_id=g3.id,
        selected_candidate_id=301,
        selected_candidate_rank=1,
    )

    log_edit(
        session,
        selection_event_id=s1.id,
        room_type="kitchen",
        field_changed="width",
        old_value=10.0,
        new_value=12.0,
    )
    log_edit(
        session,
        selection_event_id=s1.id,
        room_type="kitchen",
        field_changed="position",
        old_value={"x_ft": 0.0, "y_ft": 0.0},
        new_value={"x_ft": 3.0, "y_ft": 4.0},
    )
    log_edit(
        session,
        selection_event_id=s1.id,
        room_type="bedroom",
        field_changed="height",
        old_value=10.0,
        new_value=9.0,
    )
    log_edit(
        session,
        selection_event_id=s3.id,
        room_type="kitchen",
        field_changed="width",
        old_value=12.0,
        new_value=11.0,
    )

    log_final_layout(
        session,
        selection_event_id=s1.id,
        rooms=[{"room_type": "kitchen", "x_ft": 3.0, "y_ft": 4.0, "width_ft": 12.0, "height_ft": 8.0}],
    )
    log_final_layout(
        session,
        selection_event_id=s3.id,
        rooms=[{"room_type": "kitchen", "x_ft": 0.0, "y_ft": 0.0, "width_ft": 11.0, "height_ft": 8.0}],
    )

    return g1.id, s1.id, s3.id


def test_log_generation_requires_candidate_fields(session: Session) -> None:
    with pytest.raises(ValueError, match="missing required fields"):
        log_generation(
            session,
            requirement_spec={"plot": {"width_ft": 30.0, "depth_ft": 40.0}},
            candidates=[{"candidate_id": 1}],
            vaastu_kb_version="v1",
            vaastu_kb_hash="vh1",
            standards_kb_version="s1",
            standards_kb_hash="sh1",
        )


def test_average_edits_per_accepted_layout(session: Session) -> None:
    _seed_events(session)

    result = average_edits_per_accepted_layout(session)

    assert result.average_edits == pytest.approx(2.0)


def test_room_type_adjustment_stats(session: Session) -> None:
    _seed_events(session)

    result = room_type_manual_adjustment_stats(session)

    assert [row.room_type for row in result] == ["kitchen", "bedroom"]
    assert [row.edit_count for row in result] == [3, 1]
    assert result[0].average_change == pytest.approx((2.0 + 7.0 + 1.0) / 3.0)
    assert result[1].average_change == pytest.approx(1.0)


def test_candidate_rank_selection_fractions(session: Session) -> None:
    _seed_events(session)

    result = candidate_rank_selection_fractions(session, max_rank=3)

    assert [row.rank for row in result] == [1, 2, 3]
    assert [row.generated_count for row in result] == [3, 2, 1]
    assert [row.selected_count for row in result] == [1, 1, 0]
    assert [row.ignored_count for row in result] == [2, 1, 1]
    assert [row.selected_fraction for row in result] == pytest.approx([1.0 / 3.0, 0.5, 0.0])
