"""Ready-to-run analytics queries over feedback logging tables."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Float, Integer, and_, case, cast, func, literal, select, union_all
from sqlalchemy.orm import Session

from app.feedback.schema import EditEvent, FinalLayoutEvent, GenerationEvent, SelectionEvent


@dataclass(frozen=True)
class EditsPerAcceptedLayout:
    average_edits: float


@dataclass(frozen=True)
class RoomTypeEditStat:
    room_type: str
    edit_count: int
    average_change: float


@dataclass(frozen=True)
class CandidateRankSelectionStat:
    rank: int
    generated_count: int
    selected_count: int
    ignored_count: int
    selected_fraction: float


def average_edits_per_accepted_layout(session: Session) -> EditsPerAcceptedLayout:
    """Return the average number of edits attached to accepted (finalized) layouts."""
    edits_per_selection = (
        select(
            EditEvent.selection_event_id.label("selection_event_id"),
            func.count(EditEvent.id).label("edit_count"),
        )
        .group_by(EditEvent.selection_event_id)
        .subquery()
    )

    stmt = select(
        cast(func.coalesce(func.avg(func.coalesce(edits_per_selection.c.edit_count, 0)), 0.0), Float)
    ).select_from(FinalLayoutEvent).join(
        edits_per_selection,
        edits_per_selection.c.selection_event_id == FinalLayoutEvent.selection_event_id,
        isouter=True,
    )

    value = session.execute(stmt).scalar_one()
    return EditsPerAcceptedLayout(average_edits=float(value))


def room_type_manual_adjustment_stats(session: Session) -> list[RoomTypeEditStat]:
    """Return room-type edit frequency and average change magnitude.

    For ``position``, change magnitude is Manhattan displacement:
    ``abs(dx) + abs(dy)``.
    For ``width``/``height``, change magnitude is ``abs(new - old)``.
    """
    x_old = cast(EditEvent.old_value["x_ft"].as_float(), Float)
    y_old = cast(EditEvent.old_value["y_ft"].as_float(), Float)
    x_new = cast(EditEvent.new_value["x_ft"].as_float(), Float)
    y_new = cast(EditEvent.new_value["y_ft"].as_float(), Float)
    # ``width``/``height`` edits store a bare JSON number rather than an object,
    # so there is no index expression to hang ``.as_float()`` off; the column
    # itself is cast. SQLite casts the JSON text and PostgreSQL casts jsonb to
    # numeric, so the same statement runs on both.
    scalar_old = cast(EditEvent.old_value, Float)
    scalar_new = cast(EditEvent.new_value, Float)

    magnitude = case(
        (EditEvent.field_changed == "position", func.abs(x_new - x_old) + func.abs(y_new - y_old)),
        else_=func.abs(scalar_new - scalar_old),
    )

    stmt = (
        select(
            EditEvent.room_type,
            cast(func.count(EditEvent.id), Integer).label("edit_count"),
            cast(func.avg(magnitude), Float).label("average_change"),
        )
        .where(EditEvent.field_changed.in_(["position", "width", "height"]))
        .group_by(EditEvent.room_type)
        .order_by(func.count(EditEvent.id).desc(), EditEvent.room_type.asc())
    )

    rows = session.execute(stmt).all()
    return [
        RoomTypeEditStat(
            room_type=str(row.room_type),
            edit_count=int(row.edit_count),
            average_change=float(row.average_change or 0.0),
        )
        for row in rows
    ]


def candidate_rank_selection_fractions(
    session: Session, *, max_rank: int = 3
) -> list[CandidateRankSelectionStat]:
    """Return selected-vs-ignored fractions for candidate ranks 1..max_rank."""
    if max_rank < 1:
        raise ValueError("max_rank must be >= 1")

    rank_selects = [select(literal(rank).label("rank")) for rank in range(1, max_rank + 1)]
    ranks = union_all(*rank_selects).subquery()

    generated_by_rank = (
        select(
            ranks.c.rank,
            cast(func.count(GenerationEvent.id), Integer).label("generated_count"),
        )
        .select_from(ranks)
        .join(GenerationEvent, GenerationEvent.candidate_count >= ranks.c.rank, isouter=True)
        .group_by(ranks.c.rank)
        .subquery()
    )

    selected_by_rank = (
        select(
            ranks.c.rank,
            cast(func.count(SelectionEvent.id), Integer).label("selected_count"),
        )
        .select_from(ranks)
        .join(
            SelectionEvent,
            and_(
                SelectionEvent.selected_candidate_rank == ranks.c.rank,
                SelectionEvent.selected_candidate_id.is_not(None),
            ),
            isouter=True,
        )
        .join(
            GenerationEvent,
            and_(
                GenerationEvent.id == SelectionEvent.generation_event_id,
                GenerationEvent.candidate_count >= ranks.c.rank,
            ),
            isouter=True,
        )
        .group_by(ranks.c.rank)
        .subquery()
    )

    stmt = (
        select(
            generated_by_rank.c.rank,
            generated_by_rank.c.generated_count,
            selected_by_rank.c.selected_count,
            (generated_by_rank.c.generated_count - selected_by_rank.c.selected_count).label(
                "ignored_count"
            ),
            case(
                (generated_by_rank.c.generated_count == 0, 0.0),
                else_=cast(selected_by_rank.c.selected_count, Float)
                / cast(generated_by_rank.c.generated_count, Float),
            ).label("selected_fraction"),
        )
        .select_from(generated_by_rank)
        .join(selected_by_rank, selected_by_rank.c.rank == generated_by_rank.c.rank)
        .order_by(generated_by_rank.c.rank.asc())
    )

    rows = session.execute(stmt).all()
    return [
        CandidateRankSelectionStat(
            rank=int(row.rank),
            generated_count=int(row.generated_count),
            selected_count=int(row.selected_count),
            ignored_count=int(row.ignored_count),
            selected_fraction=float(row.selected_fraction or 0.0),
        )
        for row in rows
    ]
