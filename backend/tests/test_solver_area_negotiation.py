"""Phase 4b room-area negotiation scenarios."""

from __future__ import annotations

import sys
from pathlib import Path

from ortools.sat.python import cp_model
import pytest

from app.kb.standards_loader import load_standards_kb
from app.solver.layout_solver import (
    HALL_ROOM_TYPES,
    add_circulation_constraints,
    add_minimum_size_constraints,
    build_base_model,
    compute_available_area,
    negotiate_room_sizes,
    solve_layout_with_negotiation,
)
from app.solver.models import SolverInput
from tests.standards_fixtures import room_minimum, write_kb

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason=(
        "OR-Tools CP-SAT 9.15 has a native crash on Python 3.14 in this environment; "
        "run solver area-negotiation tests on Python 3.11"
    ),
)


def _standards_kb_for_area_tests(tmp_path: Path):
    root = write_kb(
        tmp_path / "standards_kb",
        rooms=[
            room_minimum("bedroom", min_area_sqm=6.0, min_width_m=2.4),
            room_minimum("kitchen", min_area_sqm=4.0, min_width_m=1.8),
            room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
            room_minimum("store_room", min_area_sqm=3.0, min_width_m=1.5),
            # The solver adds an implicit corridor when a brief names no
            # circulation space, and it is a real room with a real minimum.
            room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
        ],
    )
    return load_standards_kb(root)


def _solve_model(model: cp_model.CpModel) -> tuple[int, cp_model.CpSolver]:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    return status, solver


def test_tight_scenario_compresses_nice_to_have_first(tmp_path: Path) -> None:
    standards_kb = _standards_kb_for_area_tests(tmp_path)

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 20.0, "depth_ft": 30.0, "shape": "rectangle"},
            "rooms": [
                {
                    "room_type": "bedroom",
                    "count": 3,
                    "priority": "must_have",
                    "target_area_sqft": 125.0,
                },
                {
                    "room_type": "kitchen",
                    "count": 1,
                    "priority": "nice_to_have",
                    "target_area_sqft": 120.0,
                },
                {
                    "room_type": "toilet",
                    "count": 2,
                    "priority": "nice_to_have",
                    "target_area_sqft": 70.0,
                },
            ],
        },
        grid_resolution_ft=0.5,
    )

    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, solver_input.requirement_spec, standards_kb)
    add_circulation_constraints(model, room_vars, solver_input.requirement_spec)
    objective_terms = negotiate_room_sizes(
        model,
        room_vars,
        solver_input.requirement_spec,
        compute_available_area(solver_input),
    )

    assert objective_terms.infeasibility_report is None

    status, solver = _solve_model(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    must_have_deficits: list[int] = []
    nice_to_have_deficits: list[int] = []

    for room_id, room_info in objective_terms.per_room.items():
        area_var = room_info["area_units_var"]
        assert isinstance(area_var, cp_model.IntVar)
        area_units = solver.Value(area_var)

        min_area_units = int(room_info["min_area_units"])
        target_area_units = int(room_info["target_area_units"])
        assert area_units >= min_area_units

        deficit = max(0, target_area_units - area_units)
        priority = str(room_info["priority"])
        if priority == "must_have":
            must_have_deficits.append(deficit)
        elif str(room_info["room_type"]).lower() not in HALL_ROOM_TYPES:
            nice_to_have_deficits.append(deficit)

    assert must_have_deficits
    assert nice_to_have_deficits
    assert max(must_have_deficits) == 0
    assert max(nice_to_have_deficits) > 0


def test_impossible_scenario_returns_structured_infeasibility(tmp_path: Path) -> None:
    standards_kb = _standards_kb_for_area_tests(tmp_path)

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 15.0, "depth_ft": 20.0, "shape": "rectangle"},
            "rooms": [
                {"room_type": "bedroom", "count": 4, "priority": "must_have"},
                {"room_type": "store_room", "count": 1, "priority": "nice_to_have"},
                {"room_type": "toilet", "count": 2, "priority": "must_have"},
            ],
        },
        grid_resolution_ft=0.5,
    )

    result = solve_layout_with_negotiation(solver_input, standards_kb)

    assert result.infeasible is True
    assert result.candidates == []
    assert result.infeasibility_report is not None

    report = result.infeasibility_report
    available = int(report["available_area_units"])
    required = int(report["required_min_area_units"])
    shortfall = int(report["shortfall_units"])
    assert required - available == shortfall

    suggestions = report.get("suggested_relaxations", [])
    assert isinstance(suggestions, list)
    assert len(suggestions) >= 2


def test_generous_scenario_distributes_surplus_and_respects_max(tmp_path: Path) -> None:
    standards_kb = _standards_kb_for_area_tests(tmp_path)

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 40.0, "depth_ft": 60.0, "shape": "rectangle"},
            "rooms": [
                {
                    "room_type": "bedroom",
                    "count": 2,
                    "priority": "must_have",
                    "target_area_sqft": 140.0,
                }
            ],
        },
        grid_resolution_ft=0.5,
    )

    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, solver_input.requirement_spec, standards_kb)
    add_circulation_constraints(model, room_vars, solver_input.requirement_spec)
    objective_terms = negotiate_room_sizes(
        model,
        room_vars,
        solver_input.requirement_spec,
        compute_available_area(solver_input),
    )

    assert objective_terms.infeasibility_report is None

    status, solver = _solve_model(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    circulation_growth_units: list[int] = []
    bedroom_growth_units: list[int] = []

    for room_info in objective_terms.per_room.values():
        area_var = room_info["area_units_var"]
        assert isinstance(area_var, cp_model.IntVar)
        area_units = solver.Value(area_var)

        target_units = int(room_info["target_area_units"])
        max_units = int(room_info["max_area_units"])
        assert area_units <= max_units

        growth_units = max(0, area_units - target_units)
        room_type = str(room_info["room_type"]).lower()
        if room_type in HALL_ROOM_TYPES:
            circulation_growth_units.append(growth_units)
        elif room_type == "bedroom":
            bedroom_growth_units.append(growth_units)

    # Every room stays inside its own ceiling, and the surplus on a generous
    # plot does get taken up rather than left as an unexplained gap.
    assert bedroom_growth_units
    assert max(bedroom_growth_units) > 0

    # The implicit circulation space exists, and it must stay a passage. This
    # assertion used to run the other way round, back when the implicit room was
    # labelled "hallway" and weighted as a hall -- which is how a 40x60 plot
    # ended up with a 400-square-foot corridor.
    #
    # The bound is its own ceiling rather than the bedrooms': the bedrooms here
    # state a target area, which caps them tightly, while the corridor states
    # none and is held by its room-type maximum instead. What matters is that
    # neither can run away with the plot.
    assert circulation_growth_units, "An implicit circulation space should exist"
    corridor_area = max(
        int(solver.Value(info["area_units_var"]))
        for info in objective_terms.per_room.values()
        if str(info["room_type"]).lower() in HALL_ROOM_TYPES
    )
    assert corridor_area * 0.25 <= 110.0, "a corridor is a passage, not a room"
