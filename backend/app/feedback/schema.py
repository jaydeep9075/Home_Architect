"""SQLAlchemy schema for feedback logging events."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

JSONType = JSON().with_variant(JSONB, "postgresql")


class Base(DeclarativeBase):
    """Declarative base for feedback tables."""


class GenerationEvent(Base):
    """One solve_top_candidates run and the full candidate set it returned."""

    __tablename__ = "generation_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    requirement_spec: Mapped[dict] = mapped_column(JSONType, nullable=False)
    candidates: Mapped[list[dict]] = mapped_column(JSONType, nullable=False)
    candidate_count: Mapped[int] = mapped_column(Integer, nullable=False)

    vaastu_kb_version: Mapped[str] = mapped_column(String(128), nullable=False)
    vaastu_kb_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    standards_kb_version: Mapped[str] = mapped_column(String(128), nullable=False)
    standards_kb_hash: Mapped[str] = mapped_column(String(128), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    selections: Mapped[list["SelectionEvent"]] = relationship(
        back_populates="generation", cascade="all, delete-orphan"
    )


class SelectionEvent(Base):
    """User/architect choice for a generated candidate (or no-pick event)."""

    __tablename__ = "selection_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    generation_event_id: Mapped[int] = mapped_column(
        ForeignKey("generation_events.id", ondelete="CASCADE"), nullable=False, index=True
    )

    selected_candidate_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    selected_candidate_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    generation: Mapped[GenerationEvent] = relationship(back_populates="selections")
    edits: Mapped[list["EditEvent"]] = relationship(
        back_populates="selection", cascade="all, delete-orphan"
    )
    final_layouts: Mapped[list["FinalLayoutEvent"]] = relationship(
        back_populates="selection", cascade="all, delete-orphan"
    )


class EditEvent(Base):
    """One completed manual room edit from the frontend editor."""

    __tablename__ = "edit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    selection_event_id: Mapped[int] = mapped_column(
        ForeignKey("selection_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    room_type: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    field_changed: Mapped[str] = mapped_column(String(32), nullable=False)
    old_value: Mapped[dict | float | int] = mapped_column(JSONType, nullable=False)
    new_value: Mapped[dict | float | int] = mapped_column(JSONType, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    selection: Mapped[SelectionEvent] = relationship(back_populates="edits")


class FinalLayoutEvent(Base):
    """Layout at accept/export time for post-hoc diffs against proposals."""

    __tablename__ = "final_layout_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    selection_event_id: Mapped[int] = mapped_column(
        ForeignKey("selection_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rooms: Mapped[list[dict]] = mapped_column(JSONType, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    selection: Mapped[SelectionEvent] = relationship(back_populates="final_layouts")


def create_feedback_schema(engine) -> None:
    """Create feedback tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
