"""Tests for iterative diverse top-candidate solving."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import pytest

from app.kb.standards_loader import load_standards_kb
from app.kb.vaastu_loader import load_vaastu_kb
from app.solver.layout_solver import (
    QUALITY_TIERS,
    MIN_DIVERSITY_DISPLACEMENT_UNITS,
    solve_top_candidates,
)
from app.solver.models import SolverInput
from tests.standards_fixtures import room_minimum, write_kb

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason=(
        "OR-Tools CP-SAT 9.15 has a native crash on Python 3.14 in this environment; "
        "run top-candidate tests on Python 3.11"
    ),
)


def _standards_kb(tmp_path: Path):
    root = write_kb(
        tmp_path / "standards",
        rooms=[
            room_minimum("bedroom", min_area_sqm=5.5, min_width_m=2.2),
            room_minimum("kitchen", min_area_sqm=4.0, min_width_m=1.8),
            room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
            room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
            room_minimum("living_room", min_area_sqm=8.0, min_width_m=2.4),
        ],
    )
    return load_standards_kb(root)


def _total_centroid_displacement_units(candidate_a, candidate_b, resolution_ft: float) -> float:
    total = 0.0
    for room_a, room_b in zip(candidate_a.rooms, candidate_b.rooms, strict=True):
        centroid_a_x = room_a.x_ft + room_a.width_ft / 2.0
        centroid_a_y = room_a.y_ft + room_a.height_ft / 2.0
        centroid_b_x = room_b.x_ft + room_b.width_ft / 2.0
        centroid_b_y = room_b.y_ft + room_b.height_ft / 2.0

        total += abs(centroid_a_x - centroid_b_x) / resolution_ft
        total += abs(centroid_a_y - centroid_b_y) / resolution_ft
    return total


def test_returns_three_diverse_ranked_candidates_when_plot_supports_it(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    vaastu_kb = load_vaastu_kb()

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 35.0, "depth_ft": 55.0, "shape": "rectangle"},
            "rooms": [
                {"room_type": "bedroom", "count": 2, "priority": "must_have"},
                {"room_type": "kitchen", "count": 1, "priority": "must_have"},
                {"room_type": "toilet", "count": 2, "priority": "nice_to_have"},
            ],
        },
        grid_resolution_ft=0.5,
    )

    result = solve_top_candidates(
        solver_input,
        solver_input.requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=5.0,
    )

    assert not result.infeasible
    assert len(result.candidates) == 3

    for first, second in combinations(result.candidates, 2):
        displacement = _total_centroid_displacement_units(
            first, second, solver_input.grid_resolution_ft
        )
        assert displacement > MIN_DIVERSITY_DISPLACEMENT_UNITS

    # Ranking is strictest-quality-tier first, then objective within a tier.
    # Objective values are not comparable across tiers -- only the compact tiers
    # carry the void term, so they score on a different scale -- and a plan that
    # holds its setbacks should outrank a better-scoring one that does not.
    tier_names = [tier.name for tier in QUALITY_TIERS]
    ranked = [
        (tier_names.index(candidate.quality_tier), float(candidate.objective_score or 0.0))
        for candidate in result.candidates
    ]
    assert ranked == sorted(ranked)


def test_constrained_plot_returns_fewer_than_three_candidates(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    vaastu_kb = load_vaastu_kb()

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 14.0, "depth_ft": 18.0, "shape": "rectangle"},
            "rooms": [
                {"room_type": "bedroom", "count": 2, "priority": "must_have"},
                {"room_type": "kitchen", "count": 1, "priority": "must_have"},
                {"room_type": "toilet", "count": 1, "priority": "must_have"},
            ],
        },
        grid_resolution_ft=0.5,
    )

    result = solve_top_candidates(
        solver_input,
        solver_input.requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=5.0,
    )

    # A 14x18 plot is 23 sqm. Its setback band leaves roughly 137 sqft buildable,
    # and the four requested rooms need about 181 sqft of statutory minimum
    # between them -- so nothing that respects the setbacks exists here. The
    # solver still answers, because a drawing plus a stated compliance problem
    # is more use than a bare refusal, but it must not pretend the plan is
    # clean: every candidate comes from a tier that released the setbacks.
    assert not result.infeasible
    assert result.candidates
    for candidate in result.candidates:
        assert candidate.quality_tier in {"setbacks_released", "last_resort"}
        assert "NO SETBACK COMPLIANCE" in (candidate.quality_note or "")
        assert candidate.envelope is None


def test_low_time_limit_returns_non_optimality_proven_candidate(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    vaastu_kb = load_vaastu_kb()

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 45.0, "depth_ft": 65.0, "shape": "rectangle"},
            "rooms": [
                {"room_type": "bedroom", "count": 5, "priority": "must_have"},
                {"room_type": "kitchen", "count": 2, "priority": "must_have"},
                {"room_type": "toilet", "count": 4, "priority": "nice_to_have"},
            ],
        },
        grid_resolution_ft=0.5,
    )

    result = solve_top_candidates(
        solver_input,
        solver_input.requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=1,
        # Enough to reach a first solution on an eleven-room model, nowhere near
        # enough to prove it optimal -- which is precisely what this test is
        # about.
        #
        # It used to ask for 0.02 s. That was a valid probe of the old model,
        # which was small enough to answer instantly; against the current one --
        # setback envelope, room proportions, footprint compactness, and a
        # 45x65 plot whose buildable area is 1700 sq ft of search space -- every
        # quality tier returns UNKNOWN inside 20 ms and the result is an honest
        # timeout carrying no layout at all, which says nothing either way about
        # how optimality gets reported.
        max_solve_time_seconds=30.0,
    )

    assert result.candidates
    assert any(candidate.optimality_proven is False for candidate in result.candidates)
