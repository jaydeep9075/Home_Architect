"""Tests for the base CP-SAT layout model construction."""

from __future__ import annotations

from itertools import combinations

from ortools.sat.python import cp_model
from shapely.geometry import box

from app.solver.layout_solver import build_base_model, units_to_ft
from app.solver.models import SolverInput


def test_build_base_model_finds_non_overlapping_layout_within_plot() -> None:
    solver_input = SolverInput(
        requirement_spec={
            "plot": {
                "width_ft": 30.0,
                "depth_ft": 50.0,
                "shape": "rectangle",
            },
            "rooms": [
                {"room_type": "bedroom", "count": 1},
                {"room_type": "kitchen", "count": 1},
                {"room_type": "hall", "count": 1},
            ],
        },
        grid_resolution_ft=0.5,
    )

    model, room_vars = build_base_model(solver_input)
    assert len(room_vars) == 3

    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    plot_width_ft = float(solver_input.requirement_spec["plot"]["width_ft"])
    plot_depth_ft = float(solver_input.requirement_spec["plot"]["depth_ft"])

    solved_rooms: dict[str, tuple[float, float, float, float]] = {}
    for room_id, vars_for_room in room_vars.items():
        x_units = solver.Value(vars_for_room["x"])
        y_units = solver.Value(vars_for_room["y"])
        width_units = solver.Value(vars_for_room["width"])
        height_units = solver.Value(vars_for_room["height"])

        x_ft = units_to_ft(x_units, solver_input.grid_resolution_ft)
        y_ft = units_to_ft(y_units, solver_input.grid_resolution_ft)
        width_ft = units_to_ft(width_units, solver_input.grid_resolution_ft)
        height_ft = units_to_ft(height_units, solver_input.grid_resolution_ft)

        assert x_ft >= 0.0
        assert y_ft >= 0.0
        assert x_ft + width_ft <= plot_width_ft
        assert y_ft + height_ft <= plot_depth_ft

        solved_rooms[room_id] = (x_ft, y_ft, width_ft, height_ft)

    room_polygons = {
        room_id: box(x_ft, y_ft, x_ft + width_ft, y_ft + height_ft)
        for room_id, (x_ft, y_ft, width_ft, height_ft) in solved_rooms.items()
    }

    for first_room_id, second_room_id in combinations(room_polygons.keys(), 2):
        intersection = room_polygons[first_room_id].intersection(room_polygons[second_room_id])
        assert intersection.area == 0.0