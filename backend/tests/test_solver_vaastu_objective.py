"""Vaastu + adjacency weighted objective tests for layout solver."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model
import pytest
import yaml
from shapely.geometry import box

from app.kb.vaastu_loader import default_kb_path, load_vaastu_kb
from app.solver.layout_solver import (
    build_base_model,
    build_combined_objective,
    compute_available_area,
    add_minimum_size_constraints,
    negotiate_room_sizes,
)
from app.solver.models import SolverInput
from tests.standards_fixtures import room_minimum, write_kb
from app.kb.standards_loader import load_standards_kb

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason=(
        "OR-Tools CP-SAT 9.15 has a native crash on Python 3.14 in this environment; "
        "run Vaastu objective tests on Python 3.11"
    ),
)


def _solve_model(model: cp_model.CpModel) -> tuple[int, cp_model.CpSolver]:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    status = solver.Solve(model)
    return status, solver


def _set_room_rule(
    room_doc: dict[str, Any],
    *,
    room_type: str,
    ideal_zones: list[str],
    acceptable_zones: list[str],
    forbidden_zones: list[str],
    weight: int,
    acceptable_not_ideal: int,
    forbidden: int,
) -> None:
    for entry in room_doc["rooms"]:
        if entry["room_type"] != room_type:
            continue
        entry["ideal_zones"] = ideal_zones
        entry["acceptable_zones"] = acceptable_zones
        entry["forbidden_zones"] = forbidden_zones
        entry["weight"] = weight
        entry["violation_severity"] = {
            "acceptable_not_ideal": acceptable_not_ideal,
            "forbidden": forbidden,
        }
        entry["source"] = "domain expert input"
        entry["last_verified"] = "2026-08-21"
        return
    raise AssertionError(f"room_type {room_type!r} not found in room_zones.yaml")


#: A canonical room type no solver test puts on a plot, so forbidding it in the
#: Brahmasthan constrains nothing.
INERT_CENTER_OCCUPANT = "septic_tank"


def _prepare_vaastu_kb(
    tmp_path: Path,
    *,
    room_rule_updates: list[dict[str, Any]],
    forbidden_center_occupants: list[str],
) -> Any:
    root = tmp_path / "vaastu"
    shutil.copytree(default_kb_path(), root)

    room_zones_path = root / "room_zones.yaml"
    room_doc = yaml.safe_load(room_zones_path.read_text(encoding="utf-8"))
    for update in room_rule_updates:
        _set_room_rule(room_doc, **update)
    room_zones_path.write_text(yaml.safe_dump(room_doc, sort_keys=False), encoding="utf-8")

    brahmasthan_path = root / "brahmasthan_rules.yaml"
    brah_doc = yaml.safe_load(brahmasthan_path.read_text(encoding="utf-8"))
    brah_doc["rule"]["extent"] = {"grid": 9, "center_fraction": None}
    # An authored rule must carry rule data, and the loader counts an empty
    # list as no data at all -- deliberately, since a half-filled Vaastu rule
    # scores wrongly. Tests that only want the Brahmasthan out of the way name a
    # room type their spec never asks for, which is an authored rule that
    # happens not to bite, rather than a rule with a hole in it.
    brah_doc["rule"]["forbidden_occupants"] = forbidden_center_occupants or [INERT_CENTER_OCCUPANT]
    brah_doc["rule"]["discouraged_occupants"] = []
    brah_doc["rule"]["permitted_occupants"] = []
    brah_doc["rule"]["weight"] = 9
    brah_doc["rule"]["violation_severity"] = {"acceptable_not_ideal": 10, "forbidden": 50}
    brah_doc["rule"]["source"] = "domain expert input"
    brah_doc["rule"]["last_verified"] = "2026-08-21"
    brahmasthan_path.write_text(yaml.safe_dump(brah_doc, sort_keys=False), encoding="utf-8")

    return load_vaastu_kb(root)


def _standards_kb(tmp_path: Path):
    root = write_kb(
        tmp_path / "standards",
        rooms=[
            room_minimum("bedroom", min_area_sqm=5.0, min_width_m=2.0),
            room_minimum("kitchen", min_area_sqm=4.0, min_width_m=1.8),
            room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
        ],
    )
    return load_standards_kb(root)


def _edge_adjacent(room_a: tuple[float, float, float, float], room_b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = room_a
    bx, by, bw, bh = room_b
    pa = box(ax, ay, ax + aw, ay + ah)
    pb = box(bx, by, bx + bw, by + bh)
    return pa.boundary.intersection(pb.boundary).length > 0


def _solve_with_objective(
    solver_input: SolverInput,
    vaastu_kb: Any,
    standards_kb: Any,
    *,
    area_weight: int = 10,
    vaastu_weight: int = 4,
    adjacency_weight: int = 3,
):
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, solver_input.requirement_spec, standards_kb)
    objective_terms = negotiate_room_sizes(
        model,
        room_vars,
        solver_input.requirement_spec,
        compute_available_area(solver_input),
    )
    assert objective_terms.infeasibility_report is None
    objective_terms = build_combined_objective(
        model,
        room_vars,
        solver_input.requirement_spec,
        objective_terms,
        vaastu_kb=vaastu_kb,
        area_weight=area_weight,
        vaastu_weight=vaastu_weight,
        adjacency_weight=adjacency_weight,
    )
    status, solver = _solve_model(model)
    return status, solver, room_vars, objective_terms


def test_forbidden_zone_soft_constraint_still_solves(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    vaastu_kb = _prepare_vaastu_kb(
        tmp_path,
        room_rule_updates=[
            {
                "room_type": "bedroom",
                "ideal_zones": ["northwest"],
                "acceptable_zones": ["north", "west"],
                "forbidden_zones": ["center"],
                "weight": 8,
                "acceptable_not_ideal": 4,
                "forbidden": 30,
            }
        ],
        forbidden_center_occupants=[],
    )

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 12.0, "depth_ft": 12.0, "shape": "rectangle"},
            "rooms": [
                # 64 sqft, matching the 8x8 forced below. The fixture's own
                # bedroom minimum is 5.0 sqm -- 53.8 sqft -- so a 36 sqft target
                # was never satisfiable here, and it now also caps the room
                # below the geometry the test forces on it.
                {"room_type": "bedroom", "count": 1, "priority": "must_have", "target_area_sqft": 64.0}
            ],
        },
        grid_resolution_ft=1.0,
    )

    status, solver, room_vars, _ = _solve_with_objective(solver_input, vaastu_kb, standards_kb)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    _ = (solver, room_vars)

    # Force center geometry and re-solve to confirm soft behavior remains feasible.
    #
    # 8x8 at (2,2), not 6x6 at (3,3): the centroid lands in the middle band
    # either way, but the fixture's own bedroom minimum is 5.0 sqm / 2.0 m --
    # 53.8 sqft and 6'7" -- and a 6x6 room clears neither. Forcing geometry that
    # contradicts the minimum-size constraints makes the model INFEASIBLE for a
    # reason that has nothing to do with the Vaastu behaviour under test.
    forced_model, forced_room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(
        forced_model,
        forced_room_vars,
        solver_input.requirement_spec,
        standards_kb,
    )
    forced_room_id = next(iter(forced_room_vars))
    forced_room = forced_room_vars[forced_room_id]
    forced_model.Add(forced_room["x"] == 2)
    forced_model.Add(forced_room["y"] == 2)
    forced_model.Add(forced_room["width"] == 8)
    forced_model.Add(forced_room["height"] == 8)

    forced_terms = negotiate_room_sizes(
        forced_model,
        forced_room_vars,
        solver_input.requirement_spec,
        compute_available_area(solver_input),
    )
    forced_terms = build_combined_objective(
        forced_model,
        forced_room_vars,
        solver_input.requirement_spec,
        forced_terms,
        vaastu_kb=vaastu_kb,
    )
    forced_status, forced_solver = _solve_model(forced_model)
    assert forced_status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    penalty = forced_room_vars[forced_room_id].get("vaastu_penalty_var")
    assert isinstance(penalty, cp_model.IntVar)
    assert forced_solver.Value(penalty) > 0


def test_brahmasthan_forbidden_room_never_centers_across_plot_configs(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    vaastu_kb = _prepare_vaastu_kb(
        tmp_path,
        room_rule_updates=[
            {
                "room_type": "kitchen",
                "ideal_zones": ["center"],
                "acceptable_zones": ["east", "west", "north", "south"],
                "forbidden_zones": [],
                "weight": 8,
                "acceptable_not_ideal": 2,
                "forbidden": 20,
            }
        ],
        forbidden_center_occupants=["kitchen"],
    )

    for width, depth in [(18.0, 18.0), (30.0, 15.0)]:
        solver_input = SolverInput(
            requirement_spec={
                "plot": {"width_ft": width, "depth_ft": depth, "shape": "rectangle"},
                "rooms": [{"room_type": "kitchen", "count": 1, "priority": "must_have"}],
            },
            grid_resolution_ft=1.0,
        )

        status, solver, room_vars, _ = _solve_with_objective(
            solver_input, vaastu_kb, standards_kb
        )
        assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

        room_id = next(iter(room_vars))
        center_ind = room_vars[room_id]["zone_indicators"]["center"]
        assert solver.Value(center_ind) == 0


def test_adjacency_preference_respected_unless_brahmasthan_conflict(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    no_conflict_kb = _prepare_vaastu_kb(
        tmp_path / "kb1",
        room_rule_updates=[
            {
                "room_type": "bedroom",
                "ideal_zones": ["west", "center", "east"],
                "acceptable_zones": ["north", "south"],
                "forbidden_zones": [],
                "weight": 3,
                "acceptable_not_ideal": 1,
                "forbidden": 10,
            },
            {
                "room_type": "kitchen",
                "ideal_zones": ["center", "east"],
                "acceptable_zones": ["west"],
                "forbidden_zones": [],
                "weight": 3,
                "acceptable_not_ideal": 1,
                "forbidden": 10,
            },
        ],
        forbidden_center_occupants=[],
    )

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 27.0, "depth_ft": 9.0, "shape": "rectangle"},
            "rooms": [
                {"room_type": "bedroom", "count": 1, "priority": "must_have"},
                {
                    "room_type": "kitchen",
                    "count": 1,
                    "priority": "must_have",
                    "adjacency_preferences": ["bedroom"],
                },
            ],
        },
        grid_resolution_ft=1.0,
    )

    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, solver_input.requirement_spec, standards_kb)

    bedroom_id = [rid for rid, rv in room_vars.items() if rv["room_type"] == "bedroom"][0]
    kitchen_id = [rid for rid, rv in room_vars.items() if rv["room_type"] == "kitchen"][0]

    model.Add(room_vars[bedroom_id]["x"] == 0)
    model.Add(room_vars[bedroom_id]["y"] == 0)
    model.Add(room_vars[bedroom_id]["width"] == 9)
    model.Add(room_vars[bedroom_id]["height"] == 9)

    model.Add(room_vars[kitchen_id]["y"] == 0)
    model.Add(room_vars[kitchen_id]["width"] == 9)
    model.Add(room_vars[kitchen_id]["height"] == 9)

    terms = negotiate_room_sizes(
        model,
        room_vars,
        solver_input.requirement_spec,
        compute_available_area(solver_input),
    )
    build_combined_objective(model, room_vars, solver_input.requirement_spec, terms, vaastu_kb=no_conflict_kb)

    status, solver = _solve_model(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    b = room_vars[bedroom_id]
    k = room_vars[kitchen_id]
    bed_rect = (
        float(solver.Value(b["x"])),
        float(solver.Value(b["y"])),
        float(solver.Value(b["width"])),
        float(solver.Value(b["height"])),
    )
    kit_rect = (
        float(solver.Value(k["x"])),
        float(solver.Value(k["y"])),
        float(solver.Value(k["width"])),
        float(solver.Value(k["height"])),
    )
    assert _edge_adjacent(bed_rect, kit_rect)

    conflict_kb = _prepare_vaastu_kb(
        tmp_path / "kb2",
        room_rule_updates=[
            {
                "room_type": "bedroom",
                "ideal_zones": ["west", "center", "east"],
                "acceptable_zones": ["north", "south"],
                "forbidden_zones": [],
                "weight": 3,
                "acceptable_not_ideal": 1,
                "forbidden": 10,
            },
            {
                "room_type": "kitchen",
                "ideal_zones": ["center"],
                "acceptable_zones": ["east"],
                "forbidden_zones": [],
                "weight": 3,
                "acceptable_not_ideal": 1,
                "forbidden": 10,
            },
        ],
        forbidden_center_occupants=["kitchen"],
    )

    model2, room_vars2 = build_base_model(solver_input)
    add_minimum_size_constraints(model2, room_vars2, solver_input.requirement_spec, standards_kb)

    bedroom_id2 = [rid for rid, rv in room_vars2.items() if rv["room_type"] == "bedroom"][0]
    kitchen_id2 = [rid for rid, rv in room_vars2.items() if rv["room_type"] == "kitchen"][0]

    model2.Add(room_vars2[bedroom_id2]["x"] == 0)
    model2.Add(room_vars2[bedroom_id2]["y"] == 0)
    model2.Add(room_vars2[bedroom_id2]["width"] == 9)
    model2.Add(room_vars2[bedroom_id2]["height"] == 9)

    model2.Add(room_vars2[kitchen_id2]["y"] == 0)
    model2.Add(room_vars2[kitchen_id2]["width"] == 9)
    model2.Add(room_vars2[kitchen_id2]["height"] == 9)

    terms2 = negotiate_room_sizes(
        model2,
        room_vars2,
        solver_input.requirement_spec,
        compute_available_area(solver_input),
    )
    build_combined_objective(model2, room_vars2, solver_input.requirement_spec, terms2, vaastu_kb=conflict_kb)

    status2, solver2 = _solve_model(model2)
    assert status2 in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    b2 = room_vars2[bedroom_id2]
    k2 = room_vars2[kitchen_id2]
    bed_rect2 = (
        float(solver2.Value(b2["x"])),
        float(solver2.Value(b2["y"])),
        float(solver2.Value(b2["width"])),
        float(solver2.Value(b2["height"])),
    )
    kit_rect2 = (
        float(solver2.Value(k2["x"])),
        float(solver2.Value(k2["y"])),
        float(solver2.Value(k2["width"])),
        float(solver2.Value(k2["height"])),
    )
    assert not _edge_adjacent(bed_rect2, kit_rect2)


def test_higher_vaastu_weight_prefers_zone_quality_over_area_target(tmp_path: Path) -> None:
    standards_kb = _standards_kb(tmp_path)
    vaastu_kb = _prepare_vaastu_kb(
        tmp_path,
        room_rule_updates=[
            {
                "room_type": "bedroom",
                "ideal_zones": ["east"],
                "acceptable_zones": ["north", "south"],
                "forbidden_zones": ["center"],
                "weight": 8,
                "acceptable_not_ideal": 3,
                "forbidden": 40,
            }
        ],
        forbidden_center_occupants=[],
    )

    solver_input = SolverInput(
        requirement_spec={
            "plot": {"width_ft": 30.0, "depth_ft": 10.0, "shape": "rectangle"},
            "rooms": [
                {
                    "room_type": "bedroom",
                    "count": 1,
                    "priority": "must_have",
                    "target_area_sqft": 240.0,
                }
            ],
        },
        grid_resolution_ft=1.0,
    )

    def run(vaastu_weight: int) -> tuple[int, int]:
        model, room_vars = build_base_model(solver_input)
        add_minimum_size_constraints(model, room_vars, solver_input.requirement_spec, standards_kb)
        room_id = next(iter(room_vars))
        room = room_vars[room_id]

        model.Add(room["y"] == 0)
        model.Add(room["height"] == 10)
        model.Add(room["x"] + room["width"] == 30)

        terms = negotiate_room_sizes(
            model,
            room_vars,
            solver_input.requirement_spec,
            compute_available_area(solver_input),
        )
        build_combined_objective(
            model,
            room_vars,
            solver_input.requirement_spec,
            terms,
            vaastu_kb=vaastu_kb,
            vaastu_weight=vaastu_weight,
        )
        status, solver = _solve_model(model)
        assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

        area_var = terms.per_room[room_id]["area_units_var"]
        target = int(terms.per_room[room_id]["target_area_units"])
        penalty_var = room_vars[room_id].get("vaastu_penalty_var")
        assert isinstance(area_var, cp_model.IntVar)
        assert isinstance(penalty_var, cp_model.IntVar)

        area_deviation = abs(solver.Value(area_var) - target)
        vaastu_penalty = solver.Value(penalty_var)
        return area_deviation, vaastu_penalty

    # The gap has to be wide enough for the trade to actually happen. Area is
    # weighted an order of magnitude above Vaastu by design -- a workable house
    # outranks a zone preference -- so at vaastu_weight=25 the model will still
    # not give up meaningful floor area to improve a zone, and the assertion
    # below would be testing the calibration rather than the mechanism.
    low_area_dev, low_vaastu_penalty = run(vaastu_weight=1)
    high_area_dev, high_vaastu_penalty = run(vaastu_weight=3000)

    assert high_vaastu_penalty < low_vaastu_penalty
    assert high_area_dev > low_area_dev
