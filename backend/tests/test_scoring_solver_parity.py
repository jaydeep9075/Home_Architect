"""The regression test that keeps the report and the solver telling one story.

``compute_layout_vaastu_score`` must return, for a given layout, exactly the
Vaastu penalty CP-SAT itself computed for that layout while optimising. If the
two ever diverge, the number a customer is shown is not the number the engine
optimised against, and the refactor that pulled the rules into
``app.scoring.vaastu_scorer`` has silently grown a second copy again.

So these tests never assert against a hand-written expected penalty. They read
the value out of the solver's own ``vaastu_penalty_*`` variables -- the terms
the objective is built from -- and compare that integer with the report's.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from ortools.sat.python import cp_model

from app.kb.standards_loader import load_standards_kb
from app.scoring.vaastu_scorer import compute_layout_vaastu_score, zone_for_placement
from app.solver.layout_solver import (
    _extract_solution_candidate,
    add_circulation_constraints,
    add_minimum_size_constraints,
    build_base_model,
    build_combined_objective,
    compute_available_area,
    ft_to_units,
    negotiate_room_sizes,
    solve_top_candidates,
)
from app.solver.models import LayoutCandidate, SolverInput
from tests.standards_fixtures import room_minimum, write_kb
from tests.vaastu_fixtures import build_vaastu_kb, room_rule

RESOLUTION_FT = 1.0

#: The full Phase 4.7 entry point crashes OR-Tools 9.15 natively on Python 3.14
#: in this environment, the same reason ``test_layout_solver_integration`` skips
#: there. The parity tests that build the model directly run everywhere.
requires_working_cpsat_pipeline = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason=(
        "OR-Tools CP-SAT 9.15 has a native crash on Python 3.14 in this environment; "
        "run the full-pipeline parity test on Python 3.11"
    ),
)


def _vaastu_kb(tmp_path: Path):
    return build_vaastu_kb(
        tmp_path / "vaastu",
        room_rules=[
            room_rule(
                "bedroom",
                ideal_zones=["southwest", "west"],
                acceptable_zones=["south", "northwest"],
                forbidden_zones=["center", "northeast"],
                weight=8,
                acceptable_not_ideal=3,
                forbidden=25,
            ),
            room_rule(
                "kitchen",
                ideal_zones=["southeast"],
                acceptable_zones=["east", "south"],
                forbidden_zones=["center", "northwest"],
                weight=7,
                acceptable_not_ideal=4,
                forbidden=30,
            ),
            room_rule(
                "toilet",
                ideal_zones=["northwest"],
                acceptable_zones=["west", "north"],
                forbidden_zones=["center", "northeast", "southeast"],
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
                room_minimum("bedroom", min_area_sqm=6.5, min_width_m=2.4),
                room_minimum("kitchen", min_area_sqm=4.5, min_width_m=1.8),
                room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
                # The solver adds an implicit corridor when a brief names no
                # circulation space, and it is a real room with a real minimum.
                room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
            ],
        )
    )


def _requirement_spec(width_ft: float = 30.0, depth_ft: float = 30.0) -> dict[str, Any]:
    return {
        "plot": {"width_ft": width_ft, "depth_ft": depth_ft, "shape": "rectangle"},
        "rooms": [
            {"room_type": "bedroom", "count": 1, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 1, "priority": "must_have"},
        ],
    }


def _build_model(
    spec: dict[str, Any],
    standards_kb: Any,
    vaastu_kb: Any,
    *,
    with_circulation: bool,
) -> tuple[cp_model.CpModel, dict[str, dict[str, Any]]]:
    """The solver's own model, assembled exactly as ``solve_top_candidates`` does."""
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=RESOLUTION_FT)
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, standards_kb)
    if with_circulation:
        add_circulation_constraints(model, room_vars, spec)
    terms = negotiate_room_sizes(
        model, room_vars, spec, compute_available_area(solver_input)
    )
    assert terms.infeasibility_report is None
    build_combined_objective(model, room_vars, spec, terms, vaastu_kb=vaastu_kb)
    return model, room_vars


def _solver_penalty(solver: cp_model.CpSolver, room_vars: dict[str, dict[str, Any]]) -> int:
    """The Vaastu term of the objective, read back off the solver's variables."""
    total = 0
    for room_data in room_vars.values():
        penalty = room_data.get("vaastu_penalty_var")
        total += solver.Value(penalty) if isinstance(penalty, cp_model.IntVar) else int(penalty)
    return total


def _solve(model: cp_model.CpModel) -> tuple[int, cp_model.CpSolver]:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 30.0
    return solver.Solve(model), solver


def _pin_layout(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    candidate: LayoutCandidate,
) -> None:
    """Constrain the model to one already-solved layout.

    ``_extract_solution_candidate`` emits rooms in sorted ``room_id`` order, so
    the two sequences line up; the room-type assertion holds that invariant in
    place rather than trusting it.
    """
    room_ids = sorted(room_vars)
    assert len(room_ids) == len(candidate.rooms)
    for room_id, room in zip(room_ids, candidate.rooms, strict=True):
        room_data = room_vars[room_id]
        assert str(room_data["room_type"]) == room.room_type
        model.Add(room_data["x"] == ft_to_units(room.x_ft, RESOLUTION_FT))
        model.Add(room_data["y"] == ft_to_units(room.y_ft, RESOLUTION_FT))
        model.Add(room_data["width"] == ft_to_units(room.width_ft, RESOLUTION_FT))
        model.Add(room_data["height"] == ft_to_units(room.height_ft, RESOLUTION_FT))


def _solver_penalty_for_layout(
    candidate: LayoutCandidate,
    spec: dict[str, Any],
    standards_kb: Any,
    vaastu_kb: Any,
) -> int:
    """What the CP-SAT objective charges ``candidate``, computed by CP-SAT.

    Built with circulation constraints so the model carries the same rooms the
    candidate does, implicit hallway included.
    """
    model, room_vars = _build_model(spec, standards_kb, vaastu_kb, with_circulation=True)
    _pin_layout(model, room_vars, candidate)
    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}, (
        "the pinned layout should be feasible in the model that produced it"
    )
    return _solver_penalty(solver, room_vars)


def test_report_penalty_equals_the_objective_penalty_for_the_solved_layout(
    tmp_path: Path,
) -> None:
    """The headline case: one solve, two readings of the same layout."""
    spec = _requirement_spec()
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)

    model, room_vars = _build_model(spec, standards_kb, vaastu_kb, with_circulation=False)
    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    candidate = _extract_solution_candidate(
        solver,
        room_vars,
        plot_width_ft=spec["plot"]["width_ft"],
        plot_depth_ft=spec["plot"]["depth_ft"],
        resolution_ft=RESOLUTION_FT,
        objective_score=float(solver.ObjectiveValue()),
        optimality_proven=status == cp_model.OPTIMAL,
    )

    report = compute_layout_vaastu_score(candidate, vaastu_kb)

    assert report.total_points_lost == pytest.approx(
        _solver_penalty(solver, room_vars), abs=1e-9
    )


def test_parity_holds_when_the_layout_is_forced_into_forbidden_zones(
    tmp_path: Path,
) -> None:
    """Parity must survive the expensive cases, not just the optimum.

    Left to itself the solver avoids forbidden zones, so an agreement at the
    optimum could be an agreement on zero. Here the rooms are pinned into a
    corner arrangement the objective would never choose.
    """
    spec = _requirement_spec()
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)

    model, room_vars = _build_model(spec, standards_kb, vaastu_kb, with_circulation=False)
    # bedroom -> northeast (forbidden), kitchen -> northwest (forbidden),
    # toilet -> southwest (unlisted). Ids sort bedroom, kitchen, toilet.
    # Sizes sit inside each room type's negotiated minimum and maximum, so the
    # placements are perfectly legal and only their zones are objectionable.
    pinned = {
        "bedroom_0_0": (21, 21, 9, 9),
        "kitchen_1_0": (0, 21, 9, 9),
        "toilet_2_0": (0, 0, 6, 8),
    }
    for room_id, (x_units, y_units, width_units, height_units) in pinned.items():
        model.Add(room_vars[room_id]["x"] == x_units)
        model.Add(room_vars[room_id]["y"] == y_units)
        model.Add(room_vars[room_id]["width"] == width_units)
        model.Add(room_vars[room_id]["height"] == height_units)

    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    candidate = _extract_solution_candidate(
        solver,
        room_vars,
        plot_width_ft=spec["plot"]["width_ft"],
        plot_depth_ft=spec["plot"]["depth_ft"],
        resolution_ft=RESOLUTION_FT,
        objective_score=float(solver.ObjectiveValue()),
        optimality_proven=status == cp_model.OPTIMAL,
    )
    report = compute_layout_vaastu_score(candidate, vaastu_kb)

    zones = {
        room.room_type: zone_for_placement(
            room, candidate.plot_width_ft, candidate.plot_depth_ft
        )
        for room in candidate.rooms
    }
    assert zones == {
        "bedroom": "northeast",
        "kitchen": "northwest",
        "toilet": "southwest",
    }
    assert len(report.hard_violations) == 2
    assert report.total_points_lost > 0
    assert report.total_points_lost == _solver_penalty(solver, room_vars)


@pytest.mark.parametrize(
    ("width_ft", "depth_ft"),
    [(30.0, 30.0), (24.0, 40.0), (45.0, 21.0)],
)
def test_parity_holds_across_plot_proportions(
    tmp_path: Path, width_ft: float, depth_ft: float
) -> None:
    """Zone banding is where a float re-implementation would drift first."""
    spec = _requirement_spec(width_ft, depth_ft)
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)

    model, room_vars = _build_model(spec, standards_kb, vaastu_kb, with_circulation=False)
    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    candidate = _extract_solution_candidate(
        solver,
        room_vars,
        plot_width_ft=width_ft,
        plot_depth_ft=depth_ft,
        resolution_ft=RESOLUTION_FT,
        objective_score=float(solver.ObjectiveValue()),
        optimality_proven=status == cp_model.OPTIMAL,
    )

    assert (
        compute_layout_vaastu_score(candidate, vaastu_kb).total_points_lost
        == _solver_penalty(solver, room_vars)
    )

    # And every room's zone agrees with the indicator CP-SAT set for it.
    for room_id, room in zip(sorted(room_vars), candidate.rooms, strict=True):
        indicators = room_vars[room_id]["zone_indicators"]
        solver_zone = next(
            zone for zone, var in indicators.items() if solver.Value(var) == 1
        )
        assert zone_for_placement(room, width_ft, depth_ft) == solver_zone


@requires_working_cpsat_pipeline
def test_parity_holds_for_real_phase_4_7_solver_output(tmp_path: Path) -> None:
    """Against candidates from ``solve_top_candidates`` itself, circulation and all.

    Each returned candidate is pinned back into the solver's model so CP-SAT
    re-derives its own penalty for that exact layout, which is then compared
    with the report's.
    """
    spec = _requirement_spec()
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=RESOLUTION_FT)

    result = solve_top_candidates(
        solver_input,
        spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=30,
    )

    assert not result.infeasible
    assert result.candidates

    for candidate in result.candidates:
        report = compute_layout_vaastu_score(candidate, vaastu_kb)
        assert report.total_points_lost == pytest.approx(
            _solver_penalty_for_layout(candidate, spec, standards_kb, vaastu_kb),
            abs=1e-9,
        )


@requires_working_cpsat_pipeline
def test_full_pipeline_parity_with_circulation_constraints(tmp_path: Path) -> None:
    """The same equality with the circulation constraints in the model."""
    spec = _requirement_spec()
    vaastu_kb, standards_kb = _vaastu_kb(tmp_path), _standards_kb(tmp_path)

    model, room_vars = _build_model(spec, standards_kb, vaastu_kb, with_circulation=True)
    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    candidate = _extract_solution_candidate(
        solver,
        room_vars,
        plot_width_ft=spec["plot"]["width_ft"],
        plot_depth_ft=spec["plot"]["depth_ft"],
        resolution_ft=RESOLUTION_FT,
        objective_score=float(solver.ObjectiveValue()),
        optimality_proven=status == cp_model.OPTIMAL,
    )

    assert (
        compute_layout_vaastu_score(candidate, vaastu_kb).total_points_lost
        == _solver_penalty(solver, room_vars)
    )
