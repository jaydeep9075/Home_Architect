"""The constraints that make a layout buildable rather than merely non-overlapping.

Proportion, envelope, compactness, habitability and plot cutouts. Each of these
was absent at some point, and each absence produced a plan that looked finished
on screen: a one-foot-wide toilet, a house drawn to the plot line, six-foot
voids between rooms, a front door on the master bedroom, rooms standing in the
notch of an L-shaped plot.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from ortools.sat.python import cp_model

from app.kb.standards_loader import load_standards_kb
from app.kb.vaastu_loader import load_vaastu_kb
from app.solver.envelope import BuildingEnvelope
from app.solver.layout_solver import (
    ABSOLUTE_MIN_DIMENSION_FT,
    MIN_CONNECTING_WALL_FT,
    QUALITY_TIERS,
    add_circulation_constraints,
    add_compactness_constraints,
    add_envelope_constraints,
    add_habitability_constraints,
    add_minimum_size_constraints,
    add_proportion_constraints,
    build_base_model,
    compute_available_area,
    plot_cutouts_ft,
    solve_top_candidates,
)
from app.solver.models import SolverInput
from tests.standards_fixtures import room_minimum, write_kb


def _standards(tmp_path: Path):
    return load_standards_kb(
        write_kb(
            tmp_path / "standards",
            rooms=[
                room_minimum("bedroom", min_area_sqm=6.5, min_width_m=2.4),
                room_minimum("master_bedroom", min_area_sqm=9.0, min_width_m=2.7),
                room_minimum("living_room", min_area_sqm=9.0, min_width_m=2.4),
                room_minimum("kitchen", min_area_sqm=4.5, min_width_m=1.8),
                room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.0),
                room_minimum("balcony", min_area_sqm=3.0, min_width_m=1.2),
                room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
            ],
        )
    )


def _envelope(x0=0.0, y0=5.0, x1=30.0, y1=30.0) -> BuildingEnvelope:
    return BuildingEnvelope(
        x0_ft=x0, y0_ft=y0, x1_ft=x1, y1_ft=y1,
        setbacks_ft={"north": 10.0, "south": 5.0, "east": 0.0, "west": 0.0},
        provenance_tier="unverified", provenance_note="test", source="test", authority=None,
    )


def _solve(model: cp_model.CpModel, seconds: float = 10.0):
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    return solver.Solve(model), solver


def _spec(**overrides):
    spec = {
        "plot": {"width_ft": 30.0, "depth_ft": 40.0, "shape": "rectangle",
                 "facing_direction": "N"},
        "rooms": [
            {"room_type": "living_room", "count": 1, "priority": "must_have"},
            {"room_type": "master_bedroom", "count": 1, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 1, "priority": "must_have"},
            {"room_type": "corridor", "count": 1, "priority": "must_have"},
        ],
    }
    spec.update(overrides)
    return spec


# ------------------------------------------------------------- proportions


def test_the_minimum_dimension_applies_to_both_axes(tmp_path: Path) -> None:
    """Only ``width`` was bounded, so depth was free to collapse.

    That is how a toilet satisfying "at least 19 sq ft" came out 19'6" long and
    1'0" wide -- a perfect score on every constraint, and not a room.
    """
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_proportion_constraints(model, room_vars, spec)

    toilet = next(v for v in room_vars.values() if v["room_type"] == "toilet")
    model.Add(toilet["height"] == 2)  # 1 ft
    status, _ = _solve(model)
    assert status == cp_model.INFEASIBLE


def test_no_room_is_narrower_than_a_door(tmp_path: Path) -> None:
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_proportion_constraints(model, room_vars, spec)
    add_circulation_constraints(model, room_vars, spec)

    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}
    for vars_for_room in room_vars.values():
        assert solver.Value(vars_for_room["width"]) * 0.5 >= ABSOLUTE_MIN_DIMENSION_FT - 1e-9
        assert solver.Value(vars_for_room["height"]) * 0.5 >= ABSOLUTE_MIN_DIMENSION_FT - 1e-9


def test_an_aspect_ratio_beyond_the_limit_is_rejected(tmp_path: Path) -> None:
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_proportion_constraints(model, room_vars, spec)

    bedroom = next(v for v in room_vars.values() if v["room_type"] == "master_bedroom")
    model.Add(bedroom["width"] == 40)   # 20 ft
    model.Add(bedroom["height"] == 8)   # 4 ft, a 5:1 slot
    status, _ = _solve(model)
    assert status == cp_model.INFEASIBLE


def test_a_corridor_is_allowed_to_be_long_and_thin(tmp_path: Path) -> None:
    """The proportion limit is per room type; a corridor is meant to be a strip."""
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_proportion_constraints(model, room_vars, spec)

    corridor = next(v for v in room_vars.values() if v["room_type"] == "corridor")
    model.Add(corridor["width"] == 40)  # 20 ft
    model.Add(corridor["height"] == 8)  # 4 ft
    status, _ = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}


# ---------------------------------------------------------------- envelope


def test_rooms_are_confined_to_the_envelope_not_the_plot(tmp_path: Path) -> None:
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_circulation_constraints(model, room_vars, spec)
    add_envelope_constraints(model, room_vars, spec, _envelope())

    status, solver = _solve(model)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}
    for vars_for_room in room_vars.values():
        assert solver.Value(vars_for_room["y"]) * 0.5 >= 5.0 - 1e-9
        assert solver.Value(vars_for_room["y_end"]) * 0.5 <= 30.0 + 1e-9


def test_available_area_is_measured_against_the_envelope_when_one_applies() -> None:
    """Measuring the programme against the plot while confining it to the
    envelope is how an impossible brief gets past the area check and then fails
    as a bare INFEASIBLE with no explanation of the shortfall."""
    solver_input = SolverInput(requirement_spec=_spec(), grid_resolution_ft=0.5)
    plot_area = compute_available_area(solver_input)
    envelope_area = compute_available_area(solver_input, _envelope())
    assert envelope_area < plot_area


# ------------------------------------------------------------- compactness


def test_compactness_bounds_the_gap_inside_the_footprint(tmp_path: Path) -> None:
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_circulation_constraints(model, room_vars, spec)
    add_envelope_constraints(model, room_vars, spec, _envelope())
    void = add_compactness_constraints(
        model, room_vars, spec, _envelope(), max_void_fraction=0.05
    )
    assert void is not None

    status, solver = _solve(model, 20.0)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    built = sum(
        solver.Value(v["width"]) * solver.Value(v["height"]) for v in room_vars.values()
    )
    x0 = min(solver.Value(v["x"]) for v in room_vars.values())
    y0 = min(solver.Value(v["y"]) for v in room_vars.values())
    x1 = max(solver.Value(v["x_end"]) for v in room_vars.values())
    y1 = max(solver.Value(v["y_end"]) for v in room_vars.values())
    footprint = (x1 - x0) * (y1 - y0)

    assert footprint > 0
    assert (footprint - built) / footprint <= 0.05 + 1e-6


# ------------------------------------------------------------ habitability


def test_an_entry_capable_room_reaches_the_front_edge(tmp_path: Path) -> None:
    """Nothing in the objective cared which room reached the road, so the front
    door landed wherever there was frontage -- in practice, a bedroom."""
    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    envelope = _envelope()
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_circulation_constraints(model, room_vars, spec)
    add_envelope_constraints(model, room_vars, spec, envelope)
    add_habitability_constraints(model, room_vars, spec, envelope)

    status, solver = _solve(model, 20.0)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    north_edge_units = int(round(envelope.y1_ft / 0.5))
    at_front = {
        v["room_type"]
        for v in room_vars.values()
        if solver.Value(v["y_end"]) == north_edge_units
    }
    assert at_front & {"living_room", "corridor", "entrance_foyer", "veranda", "dining_room"}


def test_a_balcony_is_given_an_outside_wall(tmp_path: Path) -> None:
    """A balcony ringed by other rooms is a cupboard."""
    spec = _spec()
    spec["rooms"].append({"room_type": "balcony", "count": 1, "priority": "must_have"})
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    envelope = _envelope()

    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_circulation_constraints(model, room_vars, spec)
    add_envelope_constraints(model, room_vars, spec, envelope)
    add_habitability_constraints(model, room_vars, spec, envelope)

    status, solver = _solve(model, 20.0)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    balcony = next(v for v in room_vars.values() if v["room_type"] == "balcony")
    edges = {
        solver.Value(balcony["x"]) == int(round(envelope.x0_ft / 0.5)),
        solver.Value(balcony["x_end"]) == int(round(envelope.x1_ft / 0.5)),
        solver.Value(balcony["y"]) == int(round(envelope.y0_ft / 0.5)),
        solver.Value(balcony["y_end"]) == int(round(envelope.y1_ft / 0.5)),
    }
    assert True in edges


# ----------------------------------------------------------------- cutouts


def test_a_cutout_is_read_from_either_spelling() -> None:
    single = {"plot": {"l_shape_cutout": {"x_min_ft": 10, "y_min_ft": 10,
                                          "x_max_ft": 30, "y_max_ft": 50}}}
    many = {"plot": {"cutouts": [{"x_min_ft": 0, "y_min_ft": 0,
                                  "x_max_ft": 5, "y_max_ft": 5}]}}
    assert plot_cutouts_ft(single) == [(10.0, 10.0, 30.0, 50.0)]
    assert plot_cutouts_ft(many) == [(0.0, 0.0, 5.0, 5.0)]


def test_an_empty_or_inverted_cutout_is_ignored_rather_than_fatal() -> None:
    spec = {"plot": {"cutouts": [
        {"x_min_ft": 10, "y_min_ft": 10, "x_max_ft": 10, "y_max_ft": 20},   # zero width
        {"x_min_ft": 20, "y_min_ft": 20, "x_max_ft": 10, "y_max_ft": 10},   # inverted
        {"x_min_ft": 0, "y_min_ft": 0},                                      # incomplete
    ]}}
    assert plot_cutouts_ft(spec) == []


def test_no_room_stands_in_the_notch_of_an_l_shaped_plot(tmp_path: Path) -> None:
    """``shape: l_shape`` was accepted and the cutout never read, so plans
    spread across the whole bounding box including someone else's land."""
    spec = _spec()
    spec["plot"]["shape"] = "l_shape"
    spec["plot"]["l_shape_cutout"] = {
        "x_min_ft": 18.0, "y_min_ft": 24.0, "x_max_ft": 30.0, "y_max_ft": 40.0,
    }
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    model, room_vars = build_base_model(solver_input)
    add_minimum_size_constraints(model, room_vars, spec, _standards(tmp_path))
    add_circulation_constraints(model, room_vars, spec)

    status, solver = _solve(model, 20.0)
    assert status in {cp_model.OPTIMAL, cp_model.FEASIBLE}

    for vars_for_room in room_vars.values():
        x0 = solver.Value(vars_for_room["x"]) * 0.5
        y0 = solver.Value(vars_for_room["y"]) * 0.5
        x1 = solver.Value(vars_for_room["x_end"]) * 0.5
        y1 = solver.Value(vars_for_room["y_end"]) * 0.5
        overlap = max(0.0, min(x1, 30.0) - max(x0, 18.0)) * max(
            0.0, min(y1, 40.0) - max(y0, 24.0)
        )
        assert overlap == pytest.approx(0.0, abs=1e-6), (
            f"{vars_for_room['room_type']} stands in the cutout"
        )


def test_cutout_area_is_removed_from_the_available_area() -> None:
    plain = SolverInput(requirement_spec=_spec(), grid_resolution_ft=0.5)
    notched_spec = _spec()
    notched_spec["plot"]["l_shape_cutout"] = {
        "x_min_ft": 18.0, "y_min_ft": 24.0, "x_max_ft": 30.0, "y_max_ft": 40.0,
    }
    notched = SolverInput(requirement_spec=notched_spec, grid_resolution_ft=0.5)
    assert compute_available_area(notched) < compute_available_area(plain)


# ------------------------------------------------------------ the tier ladder


def test_the_tier_ladder_gives_up_the_least_harmful_thing_first() -> None:
    """Void tolerance, then habitability, then setbacks, then proportion.

    Order is the whole design: a gap is ugly, a released setback is a compliance
    problem that has to be said out loud, and a one-foot-wide bedroom is not a
    compromise but a wrong answer -- so it goes last.
    """
    names = [tier.name for tier in QUALITY_TIERS]
    assert names[0] == "full"
    assert names[-1] == "last_resort"
    assert names.index("relaxed_habitability") < names.index("setbacks_released")

    envelope_released = [t.name for t in QUALITY_TIERS if not t.enforce_envelope]
    proportion_released = [t.name for t in QUALITY_TIERS if not t.enforce_proportion]
    assert names.index(envelope_released[0]) < names.index(proportion_released[0])

    for tier in QUALITY_TIERS:
        if not tier.enforce_envelope:
            assert "NO SETBACK COMPLIANCE" in tier.note


def test_a_released_tier_says_so_on_the_candidate(tmp_path: Path) -> None:
    """Far too much programme for the plot: it has to be drawn *and* flagged."""
    spec = {
        "plot": {"width_ft": 16.0, "depth_ft": 20.0, "shape": "rectangle",
                 "facing_direction": "N"},
        "rooms": [
            {"room_type": "bedroom", "count": 2, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "living_room", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 1, "priority": "must_have"},
        ],
    }
    result = solve_top_candidates(
        SolverInput(requirement_spec=spec, grid_resolution_ft=0.5),
        spec,
        _standards(tmp_path),
        load_vaastu_kb(),
        max_candidates=1,
        max_solve_time_seconds=20.0,
    )

    if result.candidates:
        candidate = result.candidates[0]
        assert candidate.quality_tier is not None
        if candidate.quality_tier != "full":
            assert candidate.quality_note
    else:
        assert result.infeasibility_report is not None


def test_the_connecting_wall_minimum_is_at_least_a_door_wide() -> None:
    """Connectivity has to mean *door-width* connectivity.

    It used to be one grid cell -- six inches. Non-overlap plus "touches
    something" was satisfied by a nick of shared wall that reads as connected to
    the constraint and is a solid wall to a person, and the opening pass then
    reported half the rooms unreachable, correctly and far too late.
    """
    from app.solver.openings import DOOR_CLEAR_FT

    assert MIN_CONNECTING_WALL_FT >= DOOR_CLEAR_FT


# ------------------------------------------------------------- connectivity


def test_the_circulation_space_is_itself_connected(tmp_path: Path) -> None:
    """A corridor no room can reach is the failure this constraint exists for.

    The target set used to be seeded with the circulation spaces and then have
    every room in the plan added to it, which made the seeding pointless: a
    chain of rooms touching each other satisfied "every room touches something"
    while the corridor sat in a corner touching nothing.
    """
    from app.solver.openings import shared_walls

    spec = _spec()
    solver_input = SolverInput(requirement_spec=spec, grid_resolution_ft=0.5)
    result = solve_top_candidates(
        solver_input, spec, _standards(tmp_path), load_vaastu_kb(),
        max_candidates=1, max_solve_time_seconds=20.0,
    )
    assert result.candidates

    candidate = result.candidates[0]
    corridors = [
        index for index, room in enumerate(candidate.rooms)
        if room.room_type in ("corridor", "hall", "hallway")
    ]
    assert corridors, "a circulation space should always exist"

    walls = shared_walls(candidate.rooms)
    connected = {item.a for item in walls} | {item.b for item in walls}
    for index in corridors:
        assert index in connected, "the circulation space touches nothing"


def test_a_solved_layout_leaves_no_room_without_a_door(tmp_path: Path) -> None:
    """The end-to-end version of the same property, through the opening pass."""
    spec = _spec()
    spec["rooms"].append({"room_type": "balcony", "count": 1, "priority": "nice_to_have"})
    result = solve_top_candidates(
        SolverInput(requirement_spec=spec, grid_resolution_ft=0.5),
        spec, _standards(tmp_path), load_vaastu_kb(),
        max_candidates=1, max_solve_time_seconds=20.0,
    )
    assert result.candidates

    candidate = result.candidates[0]
    assert candidate.unreachable_rooms == []
    for room in candidate.rooms:
        assert room.door_positions, f"{room.room_type} has no door"


def test_a_wet_room_may_open_off_a_bedroom_rather_than_the_corridor() -> None:
    """An attached bath is the point of an attached bath, not a compromise.

    Forcing every wet room onto the passage is what makes a small plan
    impossible to lay out, so the constraint names the rooms a space may
    legitimately be entered through instead.
    """
    from app.solver.layout_solver import ENTERED_THROUGH

    assert "master_bedroom" in ENTERED_THROUGH["toilet"]
    assert "bedroom" in ENTERED_THROUGH["bathroom"]
    assert "dining_room" in ENTERED_THROUGH["kitchen"]
    assert "toilet" not in ENTERED_THROUGH.get("kitchen", frozenset())
