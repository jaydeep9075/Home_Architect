"""Tests for PDF export bytes output."""

from __future__ import annotations

from datetime import date

import pytest

from app.export.pdf_export import ProjectMetadata, export_layout_pdf
from app.solver.models import LayoutCandidate, RoomPlacement


def _candidate() -> LayoutCandidate:
    return LayoutCandidate(
        rooms=[
            RoomPlacement(
                room_type="bedroom",
                x_ft=0.0,
                y_ft=0.0,
                width_ft=10.0,
                height_ft=10.0,
            ),
            RoomPlacement(
                room_type="living_room",
                x_ft=10.0,
                y_ft=0.0,
                width_ft=10.0,
                height_ft=10.0,
            ),
        ],
        plot_width_ft=20.0,
        plot_depth_ft=10.0,
    )


def test_pdf_export_returns_valid_pdf_bytes() -> None:
    metadata = ProjectMetadata(
        project_name="Demo Project",
        project_date=date(2026, 8, 21),
        plot_width_ft=20.0,
        plot_depth_ft=10.0,
    )

    try:
        pdf_bytes = export_layout_pdf(_candidate(), metadata)
    except RuntimeError as exc:
        pytest.skip(f"WeasyPrint runtime unavailable: {exc}")

    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 100
