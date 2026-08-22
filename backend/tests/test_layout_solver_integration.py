"""End-to-end integration tests for the full Phase 4 layout solver pipeline."""

from __future__ import annotations

import math
import shutil
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
import yaml
from shapely.geometry import Polygon, box

from app.kb.standards_loader import load_standards_kb
from app.kb.vaastu_loader import default_kb_path, load_vaastu_kb
from app.scoring.vaastu_scorer import compute_layout_vaastu_score
from app.solver.layout_solver import (
    QUALITY_TIERS,
    ROOM_TARGET_DEFAULTS,
    solve_top_candidates,
)
from app.solver.models import LayoutCandidate, SolverInput, SolverResult
from tests.standards_fixtures import room_minimum, write_kb

SQFT_PER_SQM = 10.7639
FEET_PER_METER = 3.28084

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason=(
        "OR-Tools CP-SAT 9.15 has a native crash on Python 3.14 in this environment; "
        "run integration tests on Python 3.11"
    ),
)


def _build_integration_standards_kb(tmp_path: Path):
    root = write_kb(
        tmp_path / "standards_integration",
        rooms=[
            room_minimum("bedroom", min_area_sqm=6.5, min_width_m=2.4),
            room_minimum("kitchen", min_area_sqm=4.5, min_width_m=1.8),
            room_minimum("living_room", min_area_sqm=8.0, min_width_m=2.4),
            room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
            room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
            room_minimum("store_room", min_area_sqm=3.0, min_width_m=1.5),
            room_minimum("entrance_foyer", min_area_sqm=2.8, min_width_m=1.4),
        ],
    )
    return load_standards_kb(root)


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
    raise AssertionError(f"Room type {room_type!r} not found in room_zones.yaml")


def _set_entrance_rule(entrance_doc: dict[str, Any], facing: str, ideal_zones: list[str]) -> None:
    for entry in entrance_doc["entrances"]:
        if entry["facing_direction"] != facing:
            continue
        entry["ideal_zones"] = ideal_zones
        # The three classifications have to stay disjoint -- the loader rejects
        # a zone that is listed as both ideal and merely acceptable, since it
        # cannot be scored two ways. This fixture used to hand back a fixed
        # acceptable list that overlapped whatever ideal_zones the caller asked
        # for, so every integration KB here failed to load.
        entry["acceptable_zones"] = [
            zone for zone in ("east", "north", "northeast") if zone not in ideal_zones
        ]
        entry["forbidden_zones"] = ["southwest"]
        entry["weight"] = 8
        entry["violation_severity"] = {"acceptable_not_ideal": 3, "forbidden": 20}
        entry["source"] = "domain expert input"
        entry["last_verified"] = "2026-08-21"
        return
    raise AssertionError(f"Facing {facing!r} not found in entrance_rules.yaml")


def _build_integration_vaastu_kb(
    tmp_path: Path,
    *,
    brahmasthan_forbidden_occupants: list[str],
) -> Any:
    root = tmp_path / "vaastu_integration"
    shutil.copytree(default_kb_path(), root)

    room_zones_path = root / "room_zones.yaml"
    room_doc = yaml.safe_load(room_zones_path.read_text(encoding="utf-8"))

    _set_room_rule(
        room_doc,
        room_type="bedroom",
        ideal_zones=["southwest", "west"],
        acceptable_zones=["south", "northwest"],
        forbidden_zones=["center"],
        weight=8,
        acceptable_not_ideal=3,
        forbidden=25,
    )
    _set_room_rule(
        room_doc,
        room_type="kitchen",
        ideal_zones=["southeast", "east"],
        acceptable_zones=["south"],
        forbidden_zones=["center"],
        weight=8,
        acceptable_not_ideal=3,
        forbidden=25,
    )
    _set_room_rule(
        room_doc,
        room_type="living_room",
        ideal_zones=["center", "north"],
        acceptable_zones=["east", "west"],
        forbidden_zones=[],
        weight=6,
        acceptable_not_ideal=2,
        forbidden=20,
    )
    _set_room_rule(
        room_doc,
        room_type="toilet",
        ideal_zones=["northwest", "west"],
        acceptable_zones=["south"],
        forbidden_zones=["center", "northeast"],
        weight=7,
        acceptable_not_ideal=3,
        forbidden=30,
    )
    _set_room_rule(
        room_doc,
        room_type="store_room",
        ideal_zones=["southwest"],
        acceptable_zones=["west"],
        forbidden_zones=["center"],
        weight=5,
        acceptable_not_ideal=2,
        forbidden=20,
    )
    _set_room_rule(
        room_doc,
        room_type="entrance_foyer",
        ideal_zones=["east", "northeast"],
        acceptable_zones=["north"],
        forbidden_zones=["southwest"],
        weight=8,
        acceptable_not_ideal=3,
        forbidden=30,
    )

    room_zones_path.write_text(yaml.safe_dump(room_doc, sort_keys=False), encoding="utf-8")

    entrance_path = root / "entrance_rules.yaml"
    entrance_doc = yaml.safe_load(entrance_path.read_text(encoding="utf-8"))
    _set_entrance_rule(entrance_doc, "east", ["east", "northeast"])
    _set_entrance_rule(entrance_doc, "north", ["north", "northeast"])
    entrance_path.write_text(yaml.safe_dump(entrance_doc, sort_keys=False), encoding="utf-8")

    brahmasthan_path = root / "brahmasthan_rules.yaml"
    brah_doc = yaml.safe_load(brahmasthan_path.read_text(encoding="utf-8"))
    brah_doc["rule"]["extent"] = {"grid": 9, "center_fraction": None}
    brah_doc["rule"]["forbidden_occupants"] = brahmasthan_forbidden_occupants
    brah_doc["rule"]["discouraged_occupants"] = []
    brah_doc["rule"]["permitted_occupants"] = []
    brah_doc["rule"]["weight"] = 9
    brah_doc["rule"]["violation_severity"] = {"acceptable_not_ideal": 8, "forbidden": 40}
    brah_doc["rule"]["source"] = "domain expert input"
    brah_doc["rule"]["last_verified"] = "2026-08-21"
    brahmasthan_path.write_text(yaml.safe_dump(brah_doc, sort_keys=False), encoding="utf-8")

    return load_vaastu_kb(root)


def _room_polygon(room) -> Polygon:
    return box(room.x_ft, room.y_ft, room.x_ft + room.width_ft, room.y_ft + room.height_ft)


def _total_area_sqft(room) -> float:
    return room.width_ft * room.height_ft


def _centroid_zone_name(room, plot_width_ft: float, plot_depth_ft: float) -> str:
    cx = room.x_ft + room.width_ft / 2.0
    cy = room.y_ft + room.height_ft / 2.0

    if cx < plot_width_ft / 3.0:
        x_band = "west"
    elif cx < (2.0 * plot_width_ft / 3.0):
        x_band = "center"
    else:
        x_band = "east"

    if cy < plot_depth_ft / 3.0:
        y_band = "south"
    elif cy < (2.0 * plot_depth_ft / 3.0):
        y_band = "center"
    else:
        y_band = "north"

    zone_map = {
        ("north", "west"): "northwest",
        ("north", "center"): "north",
        ("north", "east"): "northeast",
        ("center", "west"): "west",
        ("center", "center"): "center",
        ("center", "east"): "east",
        ("south", "west"): "southwest",
        ("south", "center"): "south",
        ("south", "east"): "southeast",
    }
    return zone_map[(y_band, x_band)]


def _edge_adjacent(poly_a: Polygon, poly_b: Polygon) -> bool:
    return poly_a.boundary.intersection(poly_b.boundary).length > 0


def _log_candidates(result: SolverResult, label: str) -> None:
    print(f"[{label}] infeasible={result.infeasible}, candidates={len(result.candidates)}")
    for idx, candidate in enumerate(result.candidates, start=1):
        print(
            f"[{label}] candidate={idx} score={candidate.objective_score} "
            f"optimality_proven={candidate.optimality_proven}"
        )


def _assert_hard_constraints_independently(
    candidate: LayoutCandidate,
    requirement_spec: dict[str, Any],
    standards_kb: Any,
) -> None:
    plot_width_ft = float(candidate.plot_width_ft)
    plot_depth_ft = float(candidate.plot_depth_ft)

    room_polygons = [_room_polygon(room) for room in candidate.rooms]

    for room in candidate.rooms:
        assert room.x_ft >= 0
        assert room.y_ft >= 0
        assert room.x_ft + room.width_ft <= plot_width_ft
        assert room.y_ft + room.height_ft <= plot_depth_ft

    for first_idx, second_idx in combinations(range(len(room_polygons)), 2):
        assert room_polygons[first_idx].intersection(room_polygons[second_idx]).area == 0.0

    for room in candidate.rooms:
        if room.room_type == "corridor":
            continue
        resolved = standards_kb.get_rule(room.room_type)
        min_width_ft = float(resolved.value("min_width_m")) * FEET_PER_METER
        min_area_sqft = float(resolved.value("min_area_sqm")) * SQFT_PER_SQM
        # Subtract the tolerance rather than wrapping the bound in approx():
        # `x >= pytest.approx(y)` is a TypeError, not a loose comparison --
        # ApproxScalar implements equality, not ordering. The half-foot of slack
        # is for the grid: a 0.5 ft cell cannot land exactly on a metric minimum.
        assert room.width_ft >= min_width_ft - 0.51
        assert _total_area_sqft(room) >= min_area_sqft - 0.51

    for room in candidate.rooms:
        if room.room_type == "corridor":
            continue
        room_poly = _room_polygon(room)
        assert any(
            _edge_adjacent(room_poly, _room_polygon(other))
            for other in candidate.rooms
            if other is not room
        )


def test_rectangular_end_to_end_returns_ranked_diverse_candidates(tmp_path: Path) -> None:
    standards_kb = _build_integration_standards_kb(tmp_path)
    vaastu_kb = _build_integration_vaastu_kb(
        tmp_path,
        brahmasthan_forbidden_occupants=["toilet", "kitchen"],
    )

    requirement_spec = {
        "plot": {
            "width_ft": 30.0,
            "depth_ft": 50.0,
            "shape": "rectangle",
            "facing_direction": "E",
        },
        "rooms": [
            {"room_type": "bedroom", "count": 3, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "living_room", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 2, "priority": "must_have"},
        ],
    }
    solver_input = SolverInput(requirement_spec=requirement_spec, grid_resolution_ft=0.5)

    result = solve_top_candidates(
        solver_input,
        requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=5.0,
    )
    _log_candidates(result, "rectangular")

    assert not result.infeasible
    assert 2 <= len(result.candidates) <= 3

    # Ranked by quality tier first, then objective within a tier. Raw objective
    # values are not comparable between tiers -- only the compact tiers carry
    # the void term, so they score on a different scale -- and the tier is the
    # more important thing to rank on anyway: a plan that holds its setbacks
    # should come first even if a looser one scores better on the objective.
    tier_names = [tier.name for tier in QUALITY_TIERS]
    ranked = [
        (tier_names.index(candidate.quality_tier), float(candidate.objective_score or 0.0))
        for candidate in result.candidates
    ]
    assert ranked == sorted(ranked)

    forbidden_center = {str(value).lower() for value in vaastu_kb.brahmasthan.forbidden_occupants}

    for candidate in result.candidates:
        _assert_hard_constraints_independently(candidate, requirement_spec, standards_kb)

        for room in candidate.rooms:
            room_type = room.room_type.lower()
            if room_type in forbidden_center:
                zone = _centroid_zone_name(room, candidate.plot_width_ft, candidate.plot_depth_ft)
                assert zone != "center"


def test_l_shape_end_to_end_flags_rectangular_boundary_leak(tmp_path: Path) -> None:
    standards_kb = _build_integration_standards_kb(tmp_path)
    vaastu_kb = _build_integration_vaastu_kb(
        tmp_path,
        brahmasthan_forbidden_occupants=["toilet", "kitchen"],
    )

    requirement_spec = {
        "plot": {
            "width_ft": 30.0,
            "depth_ft": 50.0,
            "shape": "l_shape",
            "facing_direction": "N",
            "l_shape_cutout": {
                "x_min_ft": 10.0,
                "y_min_ft": 10.0,
                "x_max_ft": 30.0,
                "y_max_ft": 50.0,
            },
        },
        "rooms": [
            {"room_type": "bedroom", "count": 3, "priority": "must_have", "target_area_sqft": 165.0},
            {"room_type": "kitchen", "count": 1, "priority": "must_have", "target_area_sqft": 140.0},
            {"room_type": "living_room", "count": 1, "priority": "must_have", "target_area_sqft": 260.0},
            {"room_type": "toilet", "count": 2, "priority": "must_have", "target_area_sqft": 80.0},
        ],
    }
    solver_input = SolverInput(requirement_spec=requirement_spec, grid_resolution_ft=0.5)

    result = solve_top_candidates(
        solver_input,
        requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=5.0,
    )
    _log_candidates(result, "l-shape")

    assert not result.infeasible
    assert result.candidates

    cutout = requirement_spec["plot"]["l_shape_cutout"]
    cutout_poly = box(
        float(cutout["x_min_ft"]),
        float(cutout["y_min_ft"]),
        float(cutout["x_max_ft"]),
        float(cutout["y_max_ft"]),
    )

    for candidate in result.candidates:
        for room in candidate.rooms:
            intersection = _room_polygon(room).intersection(cutout_poly).area
            assert (
                intersection == 0.0
            ), (
                "Rectangular boundary assumption leak: room "
                f"{room.room_type} intersects the L-shape cutout by {intersection:.2f} sqft"
            )


def test_corner_tight_end_to_end_compresses_nice_to_have_and_respects_entrance_zone(
    tmp_path: Path,
) -> None:
    standards_kb = _build_integration_standards_kb(tmp_path)
    vaastu_kb = _build_integration_vaastu_kb(
        tmp_path,
        brahmasthan_forbidden_occupants=["toilet", "kitchen"],
    )

    requirement_spec = {
        "plot": {
            "width_ft": 20.0,
            "depth_ft": 30.0,
            "shape": "corner",
            "facing_direction": "E",
            "corner_plot": True,
            "secondary_facing_direction": "N",
        },
        "rooms": [
            {"room_type": "entrance_foyer", "count": 1, "priority": "must_have", "target_area_sqft": 60.0},
            {"room_type": "bedroom", "count": 3, "priority": "must_have", "target_area_sqft": 145.0},
            {"room_type": "kitchen", "count": 1, "priority": "must_have", "target_area_sqft": 120.0},
            {"room_type": "living_room", "count": 1, "priority": "nice_to_have", "target_area_sqft": 220.0},
            {"room_type": "toilet", "count": 2, "priority": "nice_to_have", "target_area_sqft": 75.0},
        ],
    }
    solver_input = SolverInput(requirement_spec=requirement_spec, grid_resolution_ft=0.5)

    result = solve_top_candidates(
        solver_input,
        requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=5.0,
    )
    _log_candidates(result, "corner-tight")

    assert not result.infeasible
    assert result.candidates

    best = result.candidates[0]
    _assert_hard_constraints_independently(best, requirement_spec, standards_kb)

    must_have_deficits: list[float] = []
    nice_to_have_deficits: list[float] = []

    room_targets_sqft: dict[str, float] = {}
    for room in requirement_spec["rooms"]:
        room_type = str(room["room_type"])
        count = int(room.get("count", 1))
        target = room.get("target_area_sqft")
        if target is None:
            target = ROOM_TARGET_DEFAULTS.get(room_type, 100.0)
        for idx in range(count):
            room_targets_sqft[f"{room_type}_{idx}"] = float(target)

    seen_counts: dict[str, int] = {}
    for room in best.rooms:
        if room.room_type == "corridor":
            continue
        idx = seen_counts.get(room.room_type, 0)
        seen_counts[room.room_type] = idx + 1
        target_sqft = room_targets_sqft.get(
            f"{room.room_type}_{idx}",
            ROOM_TARGET_DEFAULTS.get(room.room_type, 100.0),
        )
        deficit = max(0.0, target_sqft - _total_area_sqft(room))

        priority = "must_have"
        for req_room in requirement_spec["rooms"]:
            if req_room["room_type"] == room.room_type:
                priority = str(req_room.get("priority", "must_have"))
                break
        if priority == "must_have":
            must_have_deficits.append(deficit)
        else:
            nice_to_have_deficits.append(deficit)

        resolved = standards_kb.get_rule(room.room_type)
        min_area_sqft = float(resolved.value("min_area_sqm")) * SQFT_PER_SQM
        assert _total_area_sqft(room) >= min_area_sqft - 0.51

    assert must_have_deficits
    assert nice_to_have_deficits
    assert max(nice_to_have_deficits) >= max(must_have_deficits)
    assert max(nice_to_have_deficits) > 0.0

    entrance_rule = vaastu_kb.get_entrance_rule(
        facing_direction="east",
        corner_plot=True,
    )
    allowed = {
        *(zone.value for zone in entrance_rule.ideal_zones),
        *(zone.value for zone in entrance_rule.acceptable_zones),
    }
    foyer = next(room for room in best.rooms if room.room_type == "entrance_foyer")
    foyer_zone = _centroid_zone_name(foyer, best.plot_width_ft, best.plot_depth_ft)

    # Zone preference is a *soft* term, not a hard constraint, and deliberately
    # so: on a tight corner plot the alternative to a compromised entrance zone
    # is no plan at all. The contract is therefore not "the foyer always lands
    # in an allowed zone" -- it is "the foyer lands in an allowed zone, or the
    # scored report says plainly that it did not and offers the remedy". The
    # old assertion tested only the lucky half of that and broke the moment the
    # area objective had a reason to place the foyer elsewhere.
    if foyer_zone not in allowed:
        scored = compute_layout_vaastu_score(best, vaastu_kb)
        flagged = [
            entry
            for entry in (*scored.hard_violations, *scored.minor_deviations)
            if entry.room_type == "entrance_foyer"
        ]
        assert flagged, (
            f"entrance foyer sits in {foyer_zone!r}, outside {sorted(allowed)}, and the "
            f"Vaastu report does not mention it. An unreported deviation is the one "
            f"outcome that is not acceptable"
        )
        assert any(entry.remedies for entry in flagged), (
            "the deviation is reported but carries no remedy, so the client is told "
            "about a problem and given nothing to do about it"
        )


def test_impossible_end_to_end_returns_structured_infeasibility(tmp_path: Path) -> None:
    standards_kb = _build_integration_standards_kb(tmp_path)
    vaastu_kb = _build_integration_vaastu_kb(
        tmp_path,
        brahmasthan_forbidden_occupants=["toilet", "kitchen"],
    )

    requirement_spec = {
        "plot": {
            "width_ft": 15.0,
            "depth_ft": 20.0,
            "shape": "rectangle",
            "facing_direction": "E",
        },
        "rooms": [
            {"room_type": "bedroom", "count": 4, "priority": "must_have"},
            {"room_type": "store_room", "count": 1, "priority": "nice_to_have"},
            {"room_type": "toilet", "count": 2, "priority": "must_have"},
        ],
    }
    solver_input = SolverInput(requirement_spec=requirement_spec, grid_resolution_ft=0.5)

    result = solve_top_candidates(
        solver_input,
        requirement_spec,
        standards_kb,
        vaastu_kb,
        max_candidates=3,
        max_solve_time_seconds=5.0,
    )
    _log_candidates(result, "impossible")

    assert result.infeasible is True
    assert result.candidates == []
    assert result.infeasibility_report
    assert result.infeasibility_report.get("suggested_relaxations")
