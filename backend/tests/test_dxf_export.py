"""Tests for DXF CAD export output."""

from __future__ import annotations

from datetime import date
import io

import ezdxf

from app.export.dxf_export import ProjectMetadata, export_layout_dxf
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


def _norm_segment(start: tuple[float, float], end: tuple[float, float]) -> tuple[int, int, int, int]:
    rounded = (
        int(round(start[0])),
        int(round(start[1])),
        int(round(end[0])),
        int(round(end[1])),
    )
    if rounded[0] < rounded[2]:
        return rounded
    if rounded[0] > rounded[2]:
        return (rounded[2], rounded[3], rounded[0], rounded[1])
    if rounded[1] <= rounded[3]:
        return rounded
    return (rounded[2], rounded[3], rounded[0], rounded[1])


def test_dxf_export_parses_and_contains_expected_wall_segments() -> None:
    metadata = ProjectMetadata(
        project_name="Demo Project",
        project_date=date(2026, 8, 21),
        plot_width_ft=20.0,
        plot_depth_ft=10.0,
    )

    dxf_bytes = export_layout_dxf(_candidate(), metadata)

    parsed = ezdxf.read(io.StringIO(dxf_bytes.decode("utf-8")))
    msp = parsed.modelspace()

    wall_lines = list(msp.query('LINE[layer=="WALLS"]'))
    assert wall_lines

    segments = {
        _norm_segment(
            (line.dxf.start.x, line.dxf.start.y),
            (line.dxf.end.x, line.dxf.end.y),
        )
        for line in wall_lines
    }

    assert (0, 0, 120, 0) in segments
    assert (240, 0, 240, 120) in segments
    assert (120, 0, 120, 120) in segments
