"""Tests for the combined per-candidate report."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.kb.standards_loader import load_standards_kb
from app.scoring.report import build_layout_report, build_layout_reports
from app.solver.models import LayoutCandidate, RoomPlacement
from tests.standards_fixtures import (
    placeholder_room_minimum,
    room_minimum,
    ventilation,
    write_kb,
)
from tests.vaastu_fixtures import build_vaastu_kb, room_rule

PLOT_FT = 30.0


def _vaastu_kb(tmp_path: Path):
    return build_vaastu_kb(
        tmp_path / "vaastu",
        room_rules=[
            room_rule(
                "kitchen",
                ideal_zones=["southeast"],
                acceptable_zones=["east"],
                forbidden_zones=["northeast"],
                weight=8,
                acceptable_not_ideal=3,
                forbidden=25,
            ),
            room_rule(
                "bedroom",
                ideal_zones=["southwest"],
                acceptable_zones=["west"],
                forbidden_zones=["center"],
                weight=6,
                acceptable_not_ideal=2,
                forbidden=20,
            ),
        ],
    )


def _standards_kb(tmp_path: Path):
    return load_standards_kb(
        write_kb(
            tmp_path / "standards",
            rooms=[
                room_minimum("bedroom", min_area_sqm=9.0, min_width_m=2.4),
                room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
                placeholder_room_minimum("study"),
            ],
            vents=[
                ventilation("bedroom", min_openable_area_fraction=0.1),
                ventilation("kitchen", min_openable_area_fraction=0.15),
            ],
        )
    )


def _room(room_type: str, x_ft: float, y_ft: float, size_ft: float = 11.0) -> RoomPlacement:
    return RoomPlacement(
        room_type=room_type, x_ft=x_ft, y_ft=y_ft, width_ft=size_ft, height_ft=size_ft
    )


def _candidate(
    *rooms: RoomPlacement, objective_score: float | None = None, optimality_proven: bool = True
) -> LayoutCandidate:
    return LayoutCandidate(
        rooms=list(rooms),
        plot_width_ft=PLOT_FT,
        plot_depth_ft=PLOT_FT,
        objective_score=objective_score,
        optimality_proven=optimality_proven,
    )


def test_report_carries_score_compliance_and_optimality_together(tmp_path: Path) -> None:
    candidate = _candidate(
        _room("kitchen", 19.0, 0.0),  # southeast, ideal, on two boundaries
        _room("bedroom", 0.0, 0.0),  # southwest, ideal, on two boundaries
        objective_score=-1234.0,
        optimality_proven=True,
    )

    report = build_layout_report(
        candidate,
        _vaastu_kb(tmp_path),
        _standards_kb(tmp_path),
        overall_rank=1,
    )

    assert report.vaastu_score == 100.0
    assert report.vaastu_breakdown.total_points_lost == 0
    assert report.code_compliance_pass is True
    assert report.code_violations == []
    assert report.optimality_proven is True
    assert report.overall_rank == 1
    assert report.objective_score == -1234.0


def test_report_vaastu_score_mirrors_the_breakdown_exactly(tmp_path: Path) -> None:
    """One number, one source -- the headline is the breakdown's own total."""
    candidate = _candidate(_room("kitchen", 19.0, 19.0), _room("bedroom", 0.0, 12.0))

    report = build_layout_report(
        candidate, _vaastu_kb(tmp_path), _standards_kb(tmp_path), overall_rank=2
    )

    assert report.vaastu_score == report.vaastu_breakdown.score_out_of_100
    assert [r.room_type for r in report.vaastu_breakdown.hard_violations] == ["kitchen"]
    assert [r.room_type for r in report.vaastu_breakdown.minor_deviations] == ["bedroom"]


def test_a_failing_code_check_does_not_dent_the_vaastu_score(tmp_path: Path) -> None:
    """The two verdicts stay separate: one is graded, the other is binary."""
    candidate = _candidate(
        _room("kitchen", 19.0, 0.0),  # ideal placement...
        # ...paired with a 9 ft square bedroom: wide enough at 2.74 m, but only
        # 7.5 sqm against the 9.0 sqm minimum.
        _room("bedroom", 0.0, 0.0, size_ft=9.0),
    )

    report = build_layout_report(
        candidate, _vaastu_kb(tmp_path), _standards_kb(tmp_path), overall_rank=1
    )

    assert report.vaastu_score == 100.0
    assert report.code_compliance_pass is False
    assert {check.rule for check in report.code_violations} == {"min_area"}


def test_an_untranscribed_standard_blocks_a_compliance_claim(tmp_path: Path) -> None:
    candidate = _candidate(_room("study", 0.0, 0.0))

    report = build_layout_report(
        candidate, _vaastu_kb(tmp_path), _standards_kb(tmp_path), overall_rank=1
    )

    assert report.code_violations == []
    assert report.code_unevaluated
    assert report.code_compliance_pass is False
    assert report.code_compliance_certifiable is False


def test_reports_rank_in_the_order_the_solver_returned(tmp_path: Path) -> None:
    """Rank follows the solver's combined objective, not the Vaastu score alone."""
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)
    # The solver's best candidate is Vaastu-worse: it won on area and adjacency.
    solver_best = _candidate(_room("kitchen", 19.0, 12.0), objective_score=-900.0)
    solver_second = _candidate(_room("kitchen", 19.0, 0.0), objective_score=-100.0)

    reports = build_layout_reports([solver_best, solver_second], vaastu_kb, standards_kb)

    assert [report.overall_rank for report in reports] == [1, 2]
    assert reports[0].objective_score == -900.0
    assert reports[0].vaastu_score < reports[1].vaastu_score


def test_report_carries_no_room_geometry(tmp_path: Path) -> None:
    """What the explainer is allowed to see is decided by this object's shape."""
    candidate = _candidate(_room("kitchen", 19.0, 0.0))

    payload = build_layout_report(
        candidate, _vaastu_kb(tmp_path), _standards_kb(tmp_path), overall_rank=1
    ).model_dump_json()

    for geometry_field in ("x_ft", "y_ft", "width_ft", "height_ft", "plot_width_ft"):
        assert geometry_field not in payload


def test_reports_are_deterministic(tmp_path: Path) -> None:
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)
    candidate = _candidate(
        _room("kitchen", 19.0, 19.0), _room("bedroom", 0.0, 12.0), objective_score=-7.5
    )

    payloads = {
        build_layout_report(
            candidate, vaastu_kb, standards_kb, overall_rank=1
        ).model_dump_json()
        for _ in range(15)
    }

    assert len(payloads) == 1


def test_city_travels_into_both_halves_of_the_report(tmp_path: Path) -> None:
    strict_city = {
        "pune": {
            "display_name": "Pune",
            "authority": "TEST FIXTURE — fictional city authority",
            "room_minimums": [room_minimum("kitchen", min_area_sqm=30.0, min_width_m=2.0)],
        }
    }
    standards_kb = load_standards_kb(
        write_kb(
            tmp_path / "standards_city",
            rooms=[room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8)],
            vents=[ventilation("kitchen", min_openable_area_fraction=0.15)],
            cities=strict_city,
        )
    )
    candidate = _candidate(_room("kitchen", 19.0, 0.0))  # 11.2 sqm

    report = build_layout_report(
        candidate, _vaastu_kb(tmp_path), standards_kb, overall_rank=1, city="Pune"
    )

    assert report.city == "Pune"
    assert report.code_compliance_pass is False
    assert report.code_violations[0].required == pytest.approx(30.0)
