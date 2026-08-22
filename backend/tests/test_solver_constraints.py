"""Independent tests for hard constraint layers in the layout solver."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

from ortools.sat.python import cp_model
import pytest
from shapely.geometry import Polygon, box

from app.kb.standards_loader import load_standards_kb
from app.solver.layout_solver import (
    HALL_ROOM_TYPES,
    add_circulation_constraints,
    add_minimum_size_constraints,
    add_structural_sanity_constraints,
    build_base_model,
    ft_to_units,
    units_to_ft,
)
from app.solver.models import SolverInput
from tests.standards_fixtures import room_minimum, write_kb

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason=(
        "OR-Tools CP-SAT 9.15 has a native crash on Python 3.14 in this environment; "
        "run solver constraint tests on Python 3.11"
    ),
)


def _solve_model(model: cp_model.CpModel) -> tuple[int, cp_model.CpSolver]:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    return status, solver


def _room_polygons_in_ft(
    room_vars: dict[str, dict[str, object]],
    solver: cp_model.CpSolver,
    resolution_ft: float,
) -> dict[str, Polygon]:
    polygons: dict[str, Polygon] = {}
    for room_id, vars_for_room in room_vars.items():
        x_ft = units_to_ft(solver.Value(vars_for_room["x"]), resolution_ft)
        y_ft = units_to_ft(solver.Value(vars_for_room["y"]), resolution_ft)
        width_ft = units_to_ft(solver.Value(vars_for_room["width"]), resolution_ft)
        height_ft = units_to_ft(solver.Value(vars_for_room["height"]), resolution_ft)
        polygons[room_id] = box(x_ft, y_ft, x_ft + width_ft, y_ft + height_ft)
    return polygons


def _shares_edge_segment(a: Polygon, b: Polygon) -> bool:
    shared_boundary = a.boundary.intersection(b.boundary)
    return shared_boundary.length > 0


def test_minimum_size_constraint_marks_too_small_single_room_infeasible(tmp_path: Path) -> None:
    standards_root = write_kb(
        tmp_path / "standards_kb",
        rooms=[room_minimum("bedroom", min_area_sqm=10.0, min_width_m=3.0)],
    )
    standards_kb = load_standards_kb(standards_root)

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 5.0, "depth_ft": 5.0, "shape": "rectangle"},
            "rooms": [{"room_type": "bedroom", "count": 1}],
        },
        grid_resolution_ft=0.5,
    )

    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, solver_input.requirement_spec, standards_kb)

    status, _ = _solve_model(model)
    assert status == cp_model.INFEASIBLE


def test_structural_sanity_rejects_span_that_exceeds_limit() -> None:
    requirement_spec = {
        "plot": {"width_ft": 20.0, "depth_ft": 8.0, "shape": "rectangle"},
        "rooms": [{"room_type": "living_room", "count": 1}],
    }
    resolution_ft = 0.5

    feasible_model = cp_model.CpModel()
    x = feasible_model.NewIntVar(0, ft_to_units(20.0, resolution_ft), "x_hall")
    y = feasible_model.NewIntVar(0, ft_to_units(8.0, resolution_ft), "y_hall")
    width = feasible_model.NewIntVar(0, ft_to_units(20.0, resolution_ft), "width_hall")
    height = feasible_model.NewIntVar(0, ft_to_units(8.0, resolution_ft), "height_hall")
    feasible_room_vars = {
        "living_room_0_0": {
            "room_type": "living_room",
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "_resolution_ft": resolution_ft,
        }
    }
    feasible_model.Add(x == 0)
    feasible_model.Add(y == 0)
    feasible_model.Add(width == ft_to_units(20.0, resolution_ft))
    feasible_model.Add(height == ft_to_units(8.0, resolution_ft))

    feasible_status, _ = _solve_model(feasible_model)
    assert feasible_status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    constrained_model = cp_model.CpModel()
    cx = constrained_model.NewIntVar(0, ft_to_units(20.0, resolution_ft), "x_hall")
    cy = constrained_model.NewIntVar(0, ft_to_units(8.0, resolution_ft), "y_hall")
    cwidth = constrained_model.NewIntVar(0, ft_to_units(20.0, resolution_ft), "width_hall")
    cheight = constrained_model.NewIntVar(0, ft_to_units(8.0, resolution_ft), "height_hall")
    constrained_room_vars = {
        "living_room_0_0": {
            "room_type": "living_room",
            "x": cx,
            "y": cy,
            "width": cwidth,
            "height": cheight,
            # Hand-built room_vars have to carry the grid resolution, the way
            # build_base_model stamps it on. Without it every helper that reads
            # the grid has to be given the requirement_spec instead, and
            # add_structural_sanity_constraints has no spec to be given.
            "_resolution_ft": resolution_ft,
        }
    }
    constrained_model.Add(cx == 0)
    constrained_model.Add(cy == 0)
    constrained_model.Add(cwidth == ft_to_units(20.0, resolution_ft))
    constrained_model.Add(cheight == ft_to_units(8.0, resolution_ft))

    add_structural_sanity_constraints(
        constrained_model,
        constrained_room_vars,
        max_clear_span_ft=16.0,
    )
    constrained_status, _ = _solve_model(constrained_model)
    assert constrained_status == cp_model.INFEASIBLE


def test_circulation_constraints_produce_layout_with_no_landlocked_rooms() -> None:
    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 30.0, "depth_ft": 50.0, "shape": "rectangle"},
            "rooms": [
                {"room_type": "bedroom", "count": 1},
                {"room_type": "kitchen", "count": 1},
                {"room_type": "toilet", "count": 1},
                {"room_type": "study", "count": 1},
            ],
        },
        grid_resolution_ft=0.5,
    )

    model, room_vars = build_base_model(solver_input)
    add_circulation_constraints(model, room_vars, solver_input.requirement_spec)

    hallway_ids = [
        room_id
        for room_id, vars_for_room in room_vars.items()
        if str(vars_for_room["room_type"]).lower() in HALL_ROOM_TYPES
    ]
    assert hallway_ids, "An implicit hallway should be added when no hall is specified"

    status, solver = _solve_model(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    polygons = _room_polygons_in_ft(room_vars, solver, solver_input.grid_resolution_ft)

    for first_id, second_id in combinations(polygons.keys(), 2):
        assert polygons[first_id].intersection(polygons[second_id]).area == 0.0

    for room_id, room_polygon in polygons.items():
        room_type = str(room_vars[room_id]["room_type"]).lower()
        if room_type in HALL_ROOM_TYPES:
            continue

        hallway_edge_access = any(
            _shares_edge_segment(room_polygon, polygons[hallway_id]) for hallway_id in hallway_ids
        )
        room_edge_access = any(
            _shares_edge_segment(room_polygon, other_polygon)
            for other_id, other_polygon in polygons.items()
            if other_id != room_id
        )
        assert hallway_edge_access or room_edge_access