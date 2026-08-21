"""Base CP-SAT layout model construction.

This module builds the core integer-grid model used by the layout solver.
It intentionally limits itself to model setup and does not perform scoring
or higher-level optimization strategy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ortools.sat.python import cp_model

from app.kb.vaastu_loader import Zone, get_vaastu_kb
from app.scoring.vaastu_scorer import (
    ZONE_ORDER,
    normalize_room_type,
    resolve_room_rule,
    zone_penalty_table,
)

from .models import LayoutCandidate, RoomPlacement, SolverInput, SolverResult

__all__ = [
    "RoomPlacement",
    "LayoutCandidate",
    "SolverInput",
    "SolverResult",
    "ft_to_units",
    "units_to_ft",
    "build_base_model",
    "add_minimum_size_constraints",
    "add_structural_sanity_constraints",
    "add_circulation_constraints",
    "compute_available_area",
    "negotiate_room_sizes",
    "compute_zone_indicators",
    "build_combined_objective",
    "solve_top_candidates",
    "solve_layout_with_negotiation",
]


SQFT_PER_SQM = 10.7639
HALL_ROOM_TYPES = frozenset({"hall", "hallway", "corridor"})
DEFAULT_IMPLICIT_HALL_AREA_FT2 = 24.0
DEFAULT_IMPLICIT_HALL_MIN_WIDTH_FT = 3.0
CIRCULATION_OVERHEAD_FRACTION = 0.12

ROOM_TARGET_DEFAULTS: dict[str, float] = {
    "bedroom": 140.0,
    "kitchen": 90.0,
    "toilet": 35.0,
    "hall": 180.0,
    "hallway": 120.0,
    "store": 45.0,
    "store_room": 45.0,
}

ROOM_MAX_DEFAULTS: dict[str, float] = {
    "bedroom": 240.0,
    "kitchen": 160.0,
    "toilet": 60.0,
    "hall": 420.0,
    "hallway": 320.0,
    "store": 70.0,
    "store_room": 70.0,
}

ROOM_SURPLUS_WEIGHT: dict[str, float] = {
    "hall": 3.0,
    "hallway": 3.0,
    "living_room": 3.0,
    "bedroom": 1.5,
    "kitchen": 1.0,
    "toilet": 0.2,
    "store": 0.2,
    "store_room": 0.2,
}

PRIORITY_WEIGHT: dict[str, int] = {
    "must_have": 12,
    "nice_to_have": 3,
}

SURPLUS_OBJECTIVE_SCALE = 100

# First tuning knobs once real user feedback arrives (Phase 8).
AREA_WEIGHT = 10
VAASTU_WEIGHT = 4
ADJACENCY_WEIGHT = 3
MIN_DIVERSITY_DISPLACEMENT_UNITS = 12

# ZONE_ORDER is imported from app.scoring.vaastu_scorer, which owns the zone
# vocabulary along with the rules scored over it. Re-exported here because the
# indicator variables built below are named after it.


@dataclass
class ObjectiveTerms:
    """Artifacts produced while attaching area-negotiation constraints/objective."""

    infeasibility_report: dict[str, Any] | None
    min_area_sum_units: int
    target_area_sum_units: int
    per_room: dict[str, dict[str, Any]]
    area_cost_expr: cp_model.LinearExpr | None = None
    vaastu_penalty_expr: cp_model.LinearExpr | None = None
    adjacency_bonus_expr: cp_model.LinearExpr | None = None


def ft_to_units(value_ft: float, resolution_ft: float) -> int:
    """Convert feet to integer grid units using the configured resolution."""
    return int(round(value_ft / resolution_ft))


def units_to_ft(value_units: int, resolution_ft: float) -> float:
    """Convert integer grid units back to feet."""
    return float(value_units) * resolution_ft


def _ft2_to_cell_area_units(value_ft2: float, resolution_ft: float) -> int:
    """Convert area in square feet to integer cell-area units."""
    return int(math.ceil(value_ft2 / (resolution_ft * resolution_ft)))


def _cell_area_units_to_ft2(value_units: int, resolution_ft: float) -> float:
    """Convert integer cell-area units back to square feet."""
    return float(value_units) * (resolution_ft * resolution_ft)


def _extract_plot_dimensions(requirement_spec: dict[str, Any]) -> tuple[float, float]:
    plot = requirement_spec.get("plot", {})
    if not isinstance(plot, dict):
        raise ValueError("requirement_spec.plot must be an object")

    width_ft = plot.get("width_ft")
    depth_ft = plot.get("depth_ft")

    if width_ft is None or depth_ft is None:
        raise ValueError("requirement_spec.plot.width_ft and depth_ft are required")

    return float(width_ft), float(depth_ft)


def _expand_room_requests(requirement_spec: dict[str, Any]) -> list[dict[str, Any]]:
    rooms = requirement_spec.get("rooms", [])
    if not isinstance(rooms, list):
        raise ValueError("requirement_spec.rooms must be a list")

    expanded: list[dict[str, Any]] = []
    for room_index, room in enumerate(rooms):
        if not isinstance(room, dict):
            raise ValueError("Each room entry must be an object")

        room_type = str(room.get("room_type", f"room_{room_index}"))
        adjacency_preferences_raw = room.get("adjacency_preferences", [])
        adjacency_preferences = (
            [str(item) for item in adjacency_preferences_raw]
            if isinstance(adjacency_preferences_raw, list)
            else []
        )
        target_area_sqft = room.get("target_area_sqft")
        priority = str(room.get("priority", "must_have"))
        count_raw = room.get("count", 1)
        try:
            count = int(count_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid count for room type '{room_type}'") from exc

        if count < 1:
            raise ValueError(f"Room count must be >= 1 for room type '{room_type}'")

        for instance_index in range(count):
            room_id = f"{room_type}_{room_index}_{instance_index}"
            expanded.append(
                {
                    "room_id": room_id,
                    "room_type": room_type,
                    "adjacency_preferences": adjacency_preferences,
                    "target_area_sqft": target_area_sqft,
                    "priority": priority,
                }
            )

    return expanded


def _var_upper_bound(var: cp_model.IntVar) -> int:
    """Upper bound of a CP-SAT variable's domain.

    Read through ``var.domain``, never ``var.Proto()``. Since OR-Tools 9.12 the
    model is held in C++ and ``IntVar.Proto()`` hands back a *view* onto the
    ``CpModelProto`` that owns it. Adding any variable afterwards reallocates
    that proto's repeated field, leaving the view dangling; freeing it -- which
    happens whenever the GC next runs, arbitrarily far from here -- writes
    through the freed pointer and corrupts the process heap (Windows
    ``0xc0000374``). ``var.domain`` returns an owned ``Domain`` value instead,
    so it stays valid however the model grows.
    """
    domain = var.domain
    if domain.is_empty():
        raise ValueError("Variable has no domain")
    return int(domain.max())


def _infer_resolution_ft(
    requirement_spec: dict[str, Any] | None,
    room_vars: dict[str, dict[str, Any]],
) -> float:
    if not room_vars:
        raise ValueError("room_vars is empty")

    sample_room = next(iter(room_vars.values()))
    if "_resolution_ft" in sample_room:
        return float(sample_room["_resolution_ft"])

    if requirement_spec is None:
        raise ValueError("requirement_spec is required when room_vars do not carry _resolution_ft")

    x_var = sample_room["x"]
    y_var = sample_room["y"]

    if not isinstance(x_var, cp_model.IntVar) or not isinstance(y_var, cp_model.IntVar):
        raise ValueError("room_vars entries must contain CP-SAT integer variables")

    plot_width_units = _var_upper_bound(x_var)
    plot_depth_units = _var_upper_bound(y_var)

    plot_width_ft, plot_depth_ft = _extract_plot_dimensions(requirement_spec)
    if plot_width_units <= 0 or plot_depth_units <= 0:
        raise ValueError("Plot unit bounds must be positive")

    resolution_width = plot_width_ft / plot_width_units
    resolution_depth = plot_depth_ft / plot_depth_units
    if not math.isclose(resolution_width, resolution_depth, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Inconsistent inferred grid resolution across width/depth")
    return resolution_width


def _resolve_room_rule(standards_kb: Any, room_type: str, city: str | None) -> Any:
    if hasattr(standards_kb, "get_rule"):
        if city is None:
            return standards_kb.get_rule(room_type)
        return standards_kb.get_rule(room_type, city=city)
    if hasattr(standards_kb, "resolve_room_minimums"):
        return standards_kb.resolve_room_minimums(room_type, city=city)
    raise ValueError("standards_kb must expose get_rule(room_type) or resolve_room_minimums")


def _normalize_room_type(room_type: str) -> str:
    """Alias of the scorer's canonical spelling, so both agree on lookup keys."""
    return normalize_room_type(room_type)


def _room_target_sqft(room_data: dict[str, Any]) -> float:
    target_area_sqft = room_data.get("target_area_sqft")
    if target_area_sqft is not None:
        return float(target_area_sqft)
    room_type = _normalize_room_type(str(room_data.get("room_type", "")))
    return ROOM_TARGET_DEFAULTS.get(room_type, 100.0)


def _room_max_sqft(room_data: dict[str, Any]) -> float:
    room_type = _normalize_room_type(str(room_data.get("room_type", "")))
    return ROOM_MAX_DEFAULTS.get(room_type, 260.0)


def _room_priority(room_data: dict[str, Any]) -> str:
    return str(room_data.get("priority", "must_have")).strip().lower()


def _room_priority_weight(room_data: dict[str, Any]) -> int:
    return PRIORITY_WEIGHT.get(_room_priority(room_data), PRIORITY_WEIGHT["must_have"])


def _room_surplus_weight(room_data: dict[str, Any]) -> float:
    room_type = _normalize_room_type(str(room_data.get("room_type", "")))
    return ROOM_SURPLUS_WEIGHT.get(room_type, 1.0)


def _room_id_to_zone_var_name(room_id: str, zone_name: str) -> str:
    return f"zone_{zone_name}_{room_id}"


def _room_id_to_centroid_var_name(room_id: str, axis: str) -> str:
    return f"centroid2_{axis}_{room_id}"


def _get_or_create_area_var(
    model: cp_model.CpModel,
    room_id: str,
    room_data: dict[str, Any],
) -> cp_model.IntVar:
    existing = room_data.get("area_units_var")
    if isinstance(existing, cp_model.IntVar):
        return existing

    width_var = room_data["width"]
    height_var = room_data["height"]
    if not isinstance(width_var, cp_model.IntVar) or not isinstance(height_var, cp_model.IntVar):
        raise ValueError(f"Room variables for {room_id} must be IntVar")

    plot_width_units = int(room_data.get("_plot_width_units", 0))
    plot_depth_units = int(room_data.get("_plot_depth_units", 0))
    width_max = plot_width_units if plot_width_units > 0 else _var_upper_bound(width_var)
    height_max = plot_depth_units if plot_depth_units > 0 else _var_upper_bound(height_var)
    area_var = model.NewIntVar(0, width_max * height_max, f"area_units_{room_id}")
    model.AddMultiplicationEquality(area_var, [width_var, height_var])
    room_data["area_units_var"] = area_var
    return area_var


def _get_or_create_centroid2_vars(
    model: cp_model.CpModel,
    room_id: str,
    room_data: dict[str, Any],
) -> tuple[cp_model.IntVar, cp_model.IntVar]:
    existing_x = room_data.get("centroid_x2_var")
    existing_y = room_data.get("centroid_y2_var")
    if isinstance(existing_x, cp_model.IntVar) and isinstance(existing_y, cp_model.IntVar):
        return existing_x, existing_y

    x = room_data["x"]
    y = room_data["y"]
    width = room_data["width"]
    height = room_data["height"]
    if not all(isinstance(v, cp_model.IntVar) for v in [x, y, width, height]):
        raise ValueError(f"Room variables for {room_id} must be IntVar")

    plot_width_units, plot_depth_units = _infer_plot_units({room_id: room_data})
    centroid_x2 = model.NewIntVar(0, 2 * plot_width_units, _room_id_to_centroid_var_name(room_id, "x"))
    centroid_y2 = model.NewIntVar(0, 2 * plot_depth_units, _room_id_to_centroid_var_name(room_id, "y"))
    model.Add(centroid_x2 == 2 * x + width)
    model.Add(centroid_y2 == 2 * y + height)

    room_data["centroid_x2_var"] = centroid_x2
    room_data["centroid_y2_var"] = centroid_y2
    return centroid_x2, centroid_y2


def _build_infeasibility_report(
    *,
    available_area_units: int,
    room_requirements: dict[str, dict[str, Any]],
    resolution_ft: float,
) -> dict[str, Any]:
    min_area_sum_units = sum(int(item["min_area_units"]) for item in room_requirements.values())
    shortfall_units = max(0, min_area_sum_units - available_area_units)

    rooms_by_min = sorted(
        room_requirements.items(), key=lambda item: int(item[1]["min_area_units"]), reverse=True
    )

    suggestions: list[dict[str, Any]] = []
    if rooms_by_min:
        largest_room_id, largest_room = rooms_by_min[0]
        reclaim = int(largest_room["min_area_units"])
        suggestions.append(
            {
                "action": "drop_room",
                "room_id": largest_room_id,
                "room_type": largest_room["room_type"],
                "reclaimed_area_units": reclaim,
                "reclaimed_area_sqft": round(_cell_area_units_to_ft2(reclaim, resolution_ft), 2),
                "remaining_shortfall_units": max(0, shortfall_units - reclaim),
            }
        )

    kitchen_ids = [
        room_id
        for room_id, room in room_requirements.items()
        if _normalize_room_type(str(room["room_type"])) == "kitchen"
    ]
    dining_ids = [
        room_id
        for room_id, room in room_requirements.items()
        if _normalize_room_type(str(room["room_type"])) == "dining_room"
    ]
    if kitchen_ids and dining_ids:
        dining_id = dining_ids[0]
        reclaim = int(room_requirements[dining_id]["min_area_units"])
        suggestions.append(
            {
                "action": "merge_kitchen_dining",
                "primary_room_id": kitchen_ids[0],
                "secondary_room_id": dining_id,
                "reclaimed_area_units": reclaim,
                "reclaimed_area_sqft": round(_cell_area_units_to_ft2(reclaim, resolution_ft), 2),
                "remaining_shortfall_units": max(0, shortfall_units - reclaim),
            }
        )

    counts_by_room_type: dict[str, list[int]] = {}
    for room_data in room_requirements.values():
        room_type = _normalize_room_type(str(room_data["room_type"]))
        counts_by_room_type.setdefault(room_type, []).append(int(room_data["min_area_units"]))

    repeated = sorted(
        (
            room_type,
            areas,
        )
        for room_type, areas in counts_by_room_type.items()
        if len(areas) > 1
    )
    if repeated:
        room_type, areas = max(repeated, key=lambda item: sum(item[1]) / len(item[1]))
        reclaim = int(round(sum(areas) / len(areas)))
        suggestions.append(
            {
                "action": "reduce_room_count",
                "room_type": room_type,
                "reduce_by": 1,
                "reclaimed_area_units": reclaim,
                "reclaimed_area_sqft": round(_cell_area_units_to_ft2(reclaim, resolution_ft), 2),
                "remaining_shortfall_units": max(0, shortfall_units - reclaim),
            }
        )

    while len(suggestions) > 3:
        suggestions.pop()

    return {
        "reason": "minimum_area_exceeds_available_area",
        "available_area_units": available_area_units,
        "available_area_sqft": round(_cell_area_units_to_ft2(available_area_units, resolution_ft), 2),
        "required_min_area_units": min_area_sum_units,
        "required_min_area_sqft": round(_cell_area_units_to_ft2(min_area_sum_units, resolution_ft), 2),
        "shortfall_units": shortfall_units,
        "shortfall_sqft": round(_cell_area_units_to_ft2(shortfall_units, resolution_ft), 2),
        "room_requirements": [
            {
                "room_id": room_id,
                "room_type": room_data["room_type"],
                "priority": _room_priority(room_data),
                "min_area_units": int(room_data["min_area_units"]),
                "min_area_sqft": round(
                    _cell_area_units_to_ft2(int(room_data["min_area_units"]), resolution_ft), 2
                ),
                "target_area_units": int(room_data["target_area_units"]),
                "target_area_sqft": round(
                    _cell_area_units_to_ft2(int(room_data["target_area_units"]), resolution_ft), 2
                ),
            }
            for room_id, room_data in sorted(room_requirements.items())
        ],
        "suggested_relaxations": suggestions,
    }


def _infer_plot_units(room_vars: dict[str, dict[str, Any]]) -> tuple[int, int]:
    if not room_vars:
        raise ValueError("room_vars is empty")
    sample = next(iter(room_vars.values()))
    plot_width_units = int(sample.get("_plot_width_units", 0))
    plot_depth_units = int(sample.get("_plot_depth_units", 0))
    if plot_width_units > 0 and plot_depth_units > 0:
        return plot_width_units, plot_depth_units

    x_var = sample["x"]
    y_var = sample["y"]
    if not isinstance(x_var, cp_model.IntVar) or not isinstance(y_var, cp_model.IntVar):
        raise ValueError("room_vars entries must contain CP-SAT integer variables")
    return _var_upper_bound(x_var), _var_upper_bound(y_var)


def _preferred_room_pairs(room_vars: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    room_ids = sorted(room_vars)
    for room_id in room_ids:
        room_data = room_vars[room_id]
        preferences = room_data.get("adjacency_preferences", [])
        if not isinstance(preferences, list):
            continue
        preferred_types = {_normalize_room_type(str(value)) for value in preferences}
        for other_id in room_ids:
            if other_id == room_id:
                continue
            other_type = _normalize_room_type(str(room_vars[other_id].get("room_type", "")))
            if other_type in preferred_types:
                pairs.add(tuple(sorted((room_id, other_id))))
    return sorted(pairs)


def compute_zone_indicators(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    plot_width_units: int,
    plot_depth_units: int,
) -> dict[str, dict[str, cp_model.IntVar]]:
    """Create 3x3 compass-zone indicator variables from room centroids."""

    if plot_width_units <= 0 or plot_depth_units <= 0:
        raise ValueError("plot dimensions in units must be > 0")

    indicators_by_room: dict[str, dict[str, cp_model.IntVar]] = {}
    for room_id, room_data in room_vars.items():
        x = room_data["x"]
        y = room_data["y"]
        width = room_data["width"]
        height = room_data["height"]
        if not all(isinstance(v, cp_model.IntVar) for v in [x, y, width, height]):
            raise ValueError(f"Room variables for {room_id} must be IntVar")

        center_x2, center_y2 = _get_or_create_centroid2_vars(model, room_id, room_data)

        center_x6 = model.NewIntVar(0, 6 * plot_width_units, f"center_x6_{room_id}")
        center_y6 = model.NewIntVar(0, 6 * plot_depth_units, f"center_y6_{room_id}")
        model.Add(center_x6 == 3 * center_x2)
        model.Add(center_y6 == 3 * center_y2)

        west = model.NewBoolVar(f"band_x_west_{room_id}")
        center_x = model.NewBoolVar(f"band_x_center_{room_id}")
        east = model.NewBoolVar(f"band_x_east_{room_id}")
        model.Add(center_x6 <= 2 * plot_width_units - 1).OnlyEnforceIf(west)
        model.Add(center_x6 >= 2 * plot_width_units).OnlyEnforceIf(center_x)
        model.Add(center_x6 <= 4 * plot_width_units - 1).OnlyEnforceIf(center_x)
        model.Add(center_x6 >= 4 * plot_width_units).OnlyEnforceIf(east)
        model.AddExactlyOne([west, center_x, east])

        south = model.NewBoolVar(f"band_y_south_{room_id}")
        center_y = model.NewBoolVar(f"band_y_center_{room_id}")
        north = model.NewBoolVar(f"band_y_north_{room_id}")
        model.Add(center_y6 <= 2 * plot_depth_units - 1).OnlyEnforceIf(south)
        model.Add(center_y6 >= 2 * plot_depth_units).OnlyEnforceIf(center_y)
        model.Add(center_y6 <= 4 * plot_depth_units - 1).OnlyEnforceIf(center_y)
        model.Add(center_y6 >= 4 * plot_depth_units).OnlyEnforceIf(north)
        model.AddExactlyOne([south, center_y, north])

        zone_map: dict[str, cp_model.IntVar] = {}
        for zone_name in ZONE_ORDER:
            zone_var = model.NewBoolVar(_room_id_to_zone_var_name(room_id, zone_name))
            zone_map[zone_name] = zone_var

        model.AddBoolAnd([north, west]).OnlyEnforceIf(zone_map["northwest"])
        model.AddBoolAnd([north, center_x]).OnlyEnforceIf(zone_map["north"])
        model.AddBoolAnd([north, east]).OnlyEnforceIf(zone_map["northeast"])
        model.AddBoolAnd([center_y, west]).OnlyEnforceIf(zone_map["west"])
        model.AddBoolAnd([center_y, center_x]).OnlyEnforceIf(zone_map["center"])
        model.AddBoolAnd([center_y, east]).OnlyEnforceIf(zone_map["east"])
        model.AddBoolAnd([south, west]).OnlyEnforceIf(zone_map["southwest"])
        model.AddBoolAnd([south, center_x]).OnlyEnforceIf(zone_map["south"])
        model.AddBoolAnd([south, east]).OnlyEnforceIf(zone_map["southeast"])

        model.AddImplication(zone_map["northwest"], north)
        model.AddImplication(zone_map["northwest"], west)
        model.AddImplication(zone_map["north"], north)
        model.AddImplication(zone_map["north"], center_x)
        model.AddImplication(zone_map["northeast"], north)
        model.AddImplication(zone_map["northeast"], east)
        model.AddImplication(zone_map["west"], center_y)
        model.AddImplication(zone_map["west"], west)
        model.AddImplication(zone_map["center"], center_y)
        model.AddImplication(zone_map["center"], center_x)
        model.AddImplication(zone_map["east"], center_y)
        model.AddImplication(zone_map["east"], east)
        model.AddImplication(zone_map["southwest"], south)
        model.AddImplication(zone_map["southwest"], west)
        model.AddImplication(zone_map["south"], south)
        model.AddImplication(zone_map["south"], center_x)
        model.AddImplication(zone_map["southeast"], south)
        model.AddImplication(zone_map["southeast"], east)

        model.AddExactlyOne(list(zone_map.values()))
        room_data["zone_indicators"] = zone_map
        indicators_by_room[room_id] = zone_map

    return indicators_by_room


def build_combined_objective(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
    objective_terms: ObjectiveTerms,
    *,
    vaastu_kb: Any | None = None,
    area_weight: int = AREA_WEIGHT,
    vaastu_weight: int = VAASTU_WEIGHT,
    adjacency_weight: int = ADJACENCY_WEIGHT,
) -> ObjectiveTerms:
    """Combine area, Vaastu, and adjacency soft terms into one objective."""

    knowledge_base = vaastu_kb if vaastu_kb is not None else get_vaastu_kb()
    plot_width_units, plot_depth_units = _infer_plot_units(room_vars)
    zone_by_room = compute_zone_indicators(model, room_vars, plot_width_units, plot_depth_units)

    brahmasthan = getattr(knowledge_base, "brahmasthan", None)
    forbidden_center = {
        _normalize_room_type(item)
        for item in (brahmasthan.forbidden_occupants if brahmasthan is not None else [])
    }

    vaastu_penalty_terms: list[cp_model.LinearExpr] = []
    for room_id, room_data in room_vars.items():
        room_type = _normalize_room_type(str(room_data["room_type"]))
        if room_type in forbidden_center:
            model.Add(zone_by_room[room_id][Zone.CENTER.value] == 0)

        # Adapter, not a second implementation: which rooms are scorable, what
        # each zone costs, and the penalty ceiling all come from the shared
        # scorer. All that happens here is turning that table into reified
        # CP-SAT constraints, because the objective needs linear integer terms.
        rule = resolve_room_rule(room_type, knowledge_base)
        if rule is None:
            room_data["vaastu_penalty_var"] = 0
            continue

        penalty_by_zone = zone_penalty_table(rule)
        penalty_var = model.NewIntVar(0, rule.max_penalty, f"vaastu_penalty_{room_id}")
        room_data["vaastu_penalty_var"] = penalty_var
        vaastu_penalty_terms.append(penalty_var)

        for zone_name, zone_var in zone_by_room[room_id].items():
            model.Add(penalty_var == penalty_by_zone[zone_name]).OnlyEnforceIf(zone_var)

    adjacency_bonus_terms: list[cp_model.LinearExpr] = []
    adjacency_pairs = _preferred_room_pairs(room_vars)
    min_overlap_units = 1
    for room_a_id, room_b_id in adjacency_pairs:
        adjacent = _add_edge_adjacency_constraint(
            model,
            room_vars[room_a_id],
            room_vars[room_b_id],
            min_overlap_units=min_overlap_units,
            key=f"pref_{room_a_id}_to_{room_b_id}",
        )
        bonus = model.NewIntVar(0, 1, f"adjacency_bonus_{room_a_id}_{room_b_id}")
        model.Add(bonus == adjacent)
        adjacency_bonus_terms.append(bonus)

    area_cost = objective_terms.area_cost_expr if objective_terms.area_cost_expr is not None else 0
    vaastu_cost = sum(vaastu_penalty_terms) if vaastu_penalty_terms else 0
    adjacency_bonus = sum(adjacency_bonus_terms) if adjacency_bonus_terms else 0

    model.Minimize(area_weight * area_cost + vaastu_weight * vaastu_cost - adjacency_weight * adjacency_bonus)

    objective_terms.vaastu_penalty_expr = vaastu_cost
    objective_terms.adjacency_bonus_expr = adjacency_bonus
    return objective_terms


def add_minimum_size_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
    standards_kb: Any,
) -> None:
    """Enforce minimum room width and area from the standards knowledge base."""

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    city = requirement_spec.get("city")

    for room_id, vars_for_room in room_vars.items():
        room_type = str(vars_for_room["room_type"])
        resolved = _resolve_room_rule(standards_kb, room_type, city)

        min_width_m = float(resolved.value("min_width_m"))
        min_area_sqm = float(resolved.value("min_area_sqm"))

        min_width_ft = min_width_m * 3.28084
        min_area_ft2 = min_area_sqm * SQFT_PER_SQM

        min_width_units = ft_to_units(min_width_ft, resolution_ft)
        min_area_units = _ft2_to_cell_area_units(min_area_ft2, resolution_ft)

        width_var = vars_for_room["width"]
        height_var = vars_for_room["height"]
        if not isinstance(width_var, cp_model.IntVar) or not isinstance(height_var, cp_model.IntVar):
            raise ValueError(f"Room variables for {room_id} must be IntVar")

        model.Add(width_var >= min_width_units)

        area_var = _get_or_create_area_var(model, room_id, vars_for_room)
        model.Add(area_var >= min_area_units)

        vars_for_room["min_width_units"] = min_width_units
        vars_for_room["min_area_units"] = min_area_units


def add_structural_sanity_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    max_clear_span_ft: float = 16.0,
) -> None:
    """Add a conservative span sanity bound for each room dimension.

    This is a planning-time sanity check only; true structural design for
    beams/columns requires a licensed structural engineer's review.
    """

    if max_clear_span_ft <= 0:
        raise ValueError("max_clear_span_ft must be > 0")

    resolution_ft = _infer_resolution_ft(None, room_vars)
    max_span_units = ft_to_units(max_clear_span_ft, resolution_ft)

    for room_id, vars_for_room in room_vars.items():
        width_var = vars_for_room["width"]
        height_var = vars_for_room["height"]
        if not isinstance(width_var, cp_model.IntVar) or not isinstance(height_var, cp_model.IntVar):
            raise ValueError(f"Room variables for {room_id} must be IntVar")

        model.Add(width_var <= max_span_units)
        model.Add(height_var <= max_span_units)


def _add_edge_adjacency_constraint(
    model: cp_model.CpModel,
    room_a: dict[str, Any],
    room_b: dict[str, Any],
    *,
    min_overlap_units: int,
    key: str,
) -> cp_model.IntVar:
    """Create a boolean that is true when two rooms share a wall segment."""

    x_a = room_a["x"]
    y_a = room_a["y"]
    w_a = room_a["width"]
    h_a = room_a["height"]
    x_end_a = room_a["x_end"]
    y_end_a = room_a["y_end"]

    x_b = room_b["x"]
    y_b = room_b["y"]
    w_b = room_b["width"]
    h_b = room_b["height"]
    x_end_b = room_b["x_end"]
    y_end_b = room_b["y_end"]

    if not all(
        isinstance(v, cp_model.IntVar)
        for v in [x_a, y_a, w_a, h_a, x_end_a, y_end_a, x_b, y_b, w_b, h_b, x_end_b, y_end_b]
    ):
        raise ValueError("Adjacency constraints require IntVar room coordinates")

    max_x = max(
        int(room_a.get("_plot_width_units", 0)),
        int(room_b.get("_plot_width_units", 0)),
    )
    max_y = max(
        int(room_a.get("_plot_depth_units", 0)),
        int(room_b.get("_plot_depth_units", 0)),
    )
    if max_x <= 0 or max_y <= 0:
        max_x = max(_var_upper_bound(x_a), _var_upper_bound(x_b))
        max_y = max(_var_upper_bound(y_a), _var_upper_bound(y_b))

    y_overlap_start = model.NewIntVar(0, max_y, f"y_ov_start_{key}")
    y_overlap_end = model.NewIntVar(0, max_y, f"y_ov_end_{key}")
    y_overlap_len = model.NewIntVar(0, max_y, f"y_ov_len_{key}")
    model.AddMaxEquality(y_overlap_start, [y_a, y_b])
    model.AddMinEquality(y_overlap_end, [y_end_a, y_end_b])
    model.Add(y_overlap_len == y_overlap_end - y_overlap_start)

    x_overlap_start = model.NewIntVar(0, max_x, f"x_ov_start_{key}")
    x_overlap_end = model.NewIntVar(0, max_x, f"x_ov_end_{key}")
    x_overlap_len = model.NewIntVar(0, max_x, f"x_ov_len_{key}")
    model.AddMaxEquality(x_overlap_start, [x_a, x_b])
    model.AddMinEquality(x_overlap_end, [x_end_a, x_end_b])
    model.Add(x_overlap_len == x_overlap_end - x_overlap_start)

    a_east_b_west = model.NewBoolVar(f"a_east_b_west_{key}")
    a_west_b_east = model.NewBoolVar(f"a_west_b_east_{key}")
    a_north_b_south = model.NewBoolVar(f"a_north_b_south_{key}")
    a_south_b_north = model.NewBoolVar(f"a_south_b_north_{key}")

    model.Add(x_end_a == x_b).OnlyEnforceIf(a_east_b_west)
    model.Add(y_overlap_len >= min_overlap_units).OnlyEnforceIf(a_east_b_west)

    model.Add(x_a == x_end_b).OnlyEnforceIf(a_west_b_east)
    model.Add(y_overlap_len >= min_overlap_units).OnlyEnforceIf(a_west_b_east)

    model.Add(y_end_a == y_b).OnlyEnforceIf(a_north_b_south)
    model.Add(x_overlap_len >= min_overlap_units).OnlyEnforceIf(a_north_b_south)

    model.Add(y_a == y_end_b).OnlyEnforceIf(a_south_b_north)
    model.Add(x_overlap_len >= min_overlap_units).OnlyEnforceIf(a_south_b_north)

    adjacent = model.NewBoolVar(f"adjacent_{key}")
    model.AddBoolOr([a_east_b_west, a_west_b_east, a_north_b_south, a_south_b_north]).OnlyEnforceIf(
        adjacent
    )
    model.AddImplication(a_east_b_west, adjacent)
    model.AddImplication(a_west_b_east, adjacent)
    model.AddImplication(a_north_b_south, adjacent)
    model.AddImplication(a_south_b_north, adjacent)

    return adjacent


def _add_implicit_hallway(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
) -> str:
    """Add an implicit hallway room if none exists and return its room id."""

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    sample_room = next(iter(room_vars.values()))
    sample_x = sample_room["x"]
    sample_y = sample_room["y"]
    if not isinstance(sample_x, cp_model.IntVar) or not isinstance(sample_y, cp_model.IntVar):
        raise ValueError("room_vars entries must contain CP-SAT integer variables")

    plot_width_units = _var_upper_bound(sample_x)
    plot_depth_units = _var_upper_bound(sample_y)

    hallway_room_id = "hallway_implicit_0"
    x = model.NewIntVar(0, plot_width_units, f"x_{hallway_room_id}")
    y = model.NewIntVar(0, plot_depth_units, f"y_{hallway_room_id}")
    width = model.NewIntVar(0, plot_width_units, f"width_{hallway_room_id}")
    height = model.NewIntVar(0, plot_depth_units, f"height_{hallway_room_id}")
    x_end = model.NewIntVar(0, plot_width_units, f"x_end_{hallway_room_id}")
    y_end = model.NewIntVar(0, plot_depth_units, f"y_end_{hallway_room_id}")

    model.Add(x_end == x + width)
    model.Add(y_end == y + height)
    model.Add(x + width <= plot_width_units)
    model.Add(y + height <= plot_depth_units)

    min_width_units = ft_to_units(DEFAULT_IMPLICIT_HALL_MIN_WIDTH_FT, resolution_ft)
    min_area_units = _ft2_to_cell_area_units(DEFAULT_IMPLICIT_HALL_AREA_FT2, resolution_ft)
    model.Add(width >= min_width_units)

    area = model.NewIntVar(0, plot_width_units * plot_depth_units, f"area_units_{hallway_room_id}")
    model.AddMultiplicationEquality(area, [width, height])
    model.Add(area >= min_area_units)

    x_interval = model.NewIntervalVar(x, width, x_end, f"x_interval_{hallway_room_id}")
    y_interval = model.NewIntervalVar(y, height, y_end, f"y_interval_{hallway_room_id}")

    room_vars[hallway_room_id] = {
        "room_type": "hallway",
        "priority": "nice_to_have",
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "x_end": x_end,
        "y_end": y_end,
        "x_interval": x_interval,
        "y_interval": y_interval,
        "adjacency_preferences": [],
        "implicit": True,
        "_resolution_ft": resolution_ft,
        "_plot_width_units": plot_width_units,
        "_plot_depth_units": plot_depth_units,
    }

    return hallway_room_id


def add_circulation_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
) -> None:
    """Ensure every room has edge-accessible circulation adjacency."""

    if not room_vars:
        return

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    min_overlap_units = max(1, ft_to_units(resolution_ft, resolution_ft))

    hallway_ids = [
        room_id
        for room_id, vars_for_room in room_vars.items()
        if str(vars_for_room.get("room_type", "")).lower() in HALL_ROOM_TYPES
    ]
    if not hallway_ids:
        hallway_ids = [_add_implicit_hallway(model, room_vars, requirement_spec)]

    x_intervals = [vars_for_room["x_interval"] for vars_for_room in room_vars.values()]
    y_intervals = [vars_for_room["y_interval"] for vars_for_room in room_vars.values()]
    model.AddNoOverlap2D(x_intervals, y_intervals)

    room_ids = list(room_vars.keys())
    for room_id in room_ids:
        room_type = str(room_vars[room_id]["room_type"]).lower()
        if room_type in HALL_ROOM_TYPES:
            continue

        adjacency_targets: set[str] = set(hallway_ids)
        preferences = room_vars[room_id].get("adjacency_preferences", [])
        if isinstance(preferences, list):
            preferred_types = {str(item).lower() for item in preferences}
            for candidate_id, candidate_vars in room_vars.items():
                if candidate_id == room_id:
                    continue
                candidate_type = str(candidate_vars.get("room_type", "")).lower()
                if candidate_type in preferred_types:
                    adjacency_targets.add(candidate_id)

        for candidate_id in room_ids:
            if candidate_id != room_id:
                adjacency_targets.add(candidate_id)

        adjacency_bools: list[cp_model.IntVar] = []
        for candidate_id in sorted(adjacency_targets):
            if candidate_id == room_id:
                continue
            adj = _add_edge_adjacency_constraint(
                model,
                room_vars[room_id],
                room_vars[candidate_id],
                min_overlap_units=min_overlap_units,
                key=f"{room_id}_to_{candidate_id}",
            )
            adjacency_bools.append(adj)

        if not adjacency_bools:
            raise ValueError(f"No adjacency candidates available for room {room_id}")
        model.AddBoolOr(adjacency_bools)


def compute_available_area(solver_input: SolverInput) -> int:
    """Estimate buildable area in grid units after circulation/wall overhead.

    ``CIRCULATION_OVERHEAD_FRACTION`` is an explicit estimate to be tuned later,
    once rendered wall-thickness and passage geometry (Phase 6) provide measured
    overhead figures.
    """

    if solver_input.grid_resolution_ft <= 0:
        raise ValueError("grid_resolution_ft must be > 0")
    plot_width_ft, plot_depth_ft = _extract_plot_dimensions(solver_input.requirement_spec)

    plot_width_units = ft_to_units(plot_width_ft, solver_input.grid_resolution_ft)
    plot_depth_units = ft_to_units(plot_depth_ft, solver_input.grid_resolution_ft)
    plot_area_units = plot_width_units * plot_depth_units

    usable = int(math.floor(plot_area_units * (1.0 - CIRCULATION_OVERHEAD_FRACTION)))
    return max(0, usable)


def negotiate_room_sizes(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
    available_area_units: int,
) -> ObjectiveTerms:
    """Attach target/max area constraints and optimization terms.

    Adds weighted target-deviation penalties for each room and supports
    surplus-driven growth when usable area exceeds total targets.
    """

    if available_area_units < 0:
        raise ValueError("available_area_units must be >= 0")

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    per_room: dict[str, dict[str, Any]] = {}
    objective_terms: list[cp_model.LinearExpr] = []
    surplus_expr_terms: list[cp_model.LinearExpr] = []

    for room_id, room_data in room_vars.items():
        area_var = _get_or_create_area_var(model, room_id, room_data)

        min_area_units = int(room_data.get("min_area_units", 0))
        target_area_units = _ft2_to_cell_area_units(_room_target_sqft(room_data), resolution_ft)
        max_area_units = _ft2_to_cell_area_units(_room_max_sqft(room_data), resolution_ft)
        if max_area_units < min_area_units:
            max_area_units = min_area_units
        if target_area_units < min_area_units:
            target_area_units = min_area_units

        model.Add(area_var <= max_area_units)

        deviation = model.NewIntVar(0, max_area_units, f"target_abs_delta_{room_id}")
        diff = model.NewIntVar(-max_area_units, max_area_units, f"target_diff_{room_id}")
        model.Add(diff == area_var - target_area_units)
        model.AddAbsEquality(deviation, diff)

        surplus = model.NewIntVar(0, max_area_units, f"surplus_units_{room_id}")
        model.AddMaxEquality(surplus, [diff, 0])

        priority_weight = _room_priority_weight(room_data)
        objective_terms.append(priority_weight * deviation)

        surplus_weight = _room_surplus_weight(room_data)
        surplus_expr_terms.append(int(round(surplus_weight * SURPLUS_OBJECTIVE_SCALE)) * surplus)

        room_data["target_area_units"] = target_area_units
        room_data["max_area_units"] = max_area_units

        per_room[room_id] = {
            "room_type": room_data["room_type"],
            "priority": _room_priority(room_data),
            "min_area_units": min_area_units,
            "target_area_units": target_area_units,
            "max_area_units": max_area_units,
            "priority_weight": priority_weight,
            "surplus_weight": surplus_weight,
            "area_units_var": area_var,
            "deviation_var": deviation,
            "surplus_var": surplus,
        }

    min_area_sum_units = sum(int(item["min_area_units"]) for item in per_room.values())
    target_area_sum_units = sum(int(item["target_area_units"]) for item in per_room.values())

    if min_area_sum_units > available_area_units:
        report = _build_infeasibility_report(
            available_area_units=available_area_units,
            room_requirements=per_room,
            resolution_ft=resolution_ft,
        )
        return ObjectiveTerms(
            infeasibility_report=report,
            min_area_sum_units=min_area_sum_units,
            target_area_sum_units=target_area_sum_units,
            per_room=per_room,
        )

    total_area_expr = sum(
        info["area_units_var"] for info in per_room.values() if isinstance(info["area_units_var"], cp_model.IntVar)
    )
    model.Add(total_area_expr <= available_area_units)

    if objective_terms:
        if available_area_units > target_area_sum_units and surplus_expr_terms:
            area_cost_expr: cp_model.LinearExpr = sum(objective_terms) - sum(surplus_expr_terms)
        else:
            area_cost_expr = sum(objective_terms)
    else:
        area_cost_expr = 0

    model.Minimize(area_cost_expr)

    return ObjectiveTerms(
        infeasibility_report=None,
        min_area_sum_units=min_area_sum_units,
        target_area_sum_units=target_area_sum_units,
        per_room=per_room,
        area_cost_expr=area_cost_expr,
    )


def _extract_solution_candidate(
    solver: cp_model.CpSolver,
    room_vars: dict[str, dict[str, Any]],
    *,
    plot_width_ft: float,
    plot_depth_ft: float,
    resolution_ft: float,
    objective_score: float | None,
    optimality_proven: bool,
) -> LayoutCandidate:
    rooms: list[RoomPlacement] = []
    for room_id in sorted(room_vars):
        room_data = room_vars[room_id]
        x = room_data["x"]
        y = room_data["y"]
        width = room_data["width"]
        height = room_data["height"]
        if not all(isinstance(v, cp_model.IntVar) for v in [x, y, width, height]):
            raise ValueError(f"Room variables for {room_id} must be IntVar")
        rooms.append(
            RoomPlacement(
                room_type=str(room_data["room_type"]),
                x_ft=units_to_ft(solver.Value(x), resolution_ft),
                y_ft=units_to_ft(solver.Value(y), resolution_ft),
                width_ft=units_to_ft(solver.Value(width), resolution_ft),
                height_ft=units_to_ft(solver.Value(height), resolution_ft),
            )
        )
    return LayoutCandidate(
        rooms=rooms,
        plot_width_ft=plot_width_ft,
        plot_depth_ft=plot_depth_ft,
        objective_score=objective_score,
        optimality_proven=optimality_proven,
    )


def _capture_centroids2_solution(
    solver: cp_model.CpSolver,
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    captured: dict[str, tuple[int, int]] = {}
    for room_id in sorted(room_vars):
        cx2, cy2 = _get_or_create_centroid2_vars(model, room_id, room_vars[room_id])
        captured[room_id] = (solver.Value(cx2), solver.Value(cy2))
    return captured


def _add_diversity_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    prior_centroids2: list[dict[str, tuple[int, int]]],
) -> None:
    if not prior_centroids2:
        return

    threshold_x2y2 = 2 * MIN_DIVERSITY_DISPLACEMENT_UNITS
    plot_width_units, plot_depth_units = _infer_plot_units(room_vars)
    max_per_room_disp = 2 * plot_width_units + 2 * plot_depth_units

    for prior_index, prior in enumerate(prior_centroids2):
        displacement_terms: list[cp_model.IntVar] = []
        for room_id, room_data in room_vars.items():
            if room_id not in prior:
                continue
            prior_cx2, prior_cy2 = prior[room_id]
            cx2, cy2 = _get_or_create_centroid2_vars(model, room_id, room_data)

            dx_raw = model.NewIntVar(
                -2 * plot_width_units,
                2 * plot_width_units,
                f"div_dx_raw_{prior_index}_{room_id}",
            )
            dx_abs = model.NewIntVar(0, 2 * plot_width_units, f"div_dx_abs_{prior_index}_{room_id}")
            model.Add(dx_raw == cx2 - prior_cx2)
            model.AddAbsEquality(dx_abs, dx_raw)

            dy_raw = model.NewIntVar(
                -2 * plot_depth_units,
                2 * plot_depth_units,
                f"div_dy_raw_{prior_index}_{room_id}",
            )
            dy_abs = model.NewIntVar(0, 2 * plot_depth_units, f"div_dy_abs_{prior_index}_{room_id}")
            model.Add(dy_raw == cy2 - prior_cy2)
            model.AddAbsEquality(dy_abs, dy_raw)

            displacement_terms.append(dx_abs)
            displacement_terms.append(dy_abs)

        if not displacement_terms:
            continue

        total_disp = model.NewIntVar(
            0,
            len(room_vars) * max_per_room_disp,
            f"div_total_{prior_index}",
        )
        model.Add(total_disp == sum(displacement_terms))
        model.Add(total_disp >= threshold_x2y2 + 1)


def solve_top_candidates(
    solver_input: SolverInput,
    requirement_spec: dict[str, Any],
    standards_kb: Any,
    vaastu_kb: Any,
    max_candidates: int = 3,
    max_solve_time_seconds: float = 30,
    *,
    area_weight: int = AREA_WEIGHT,
    vaastu_weight: int = VAASTU_WEIGHT,
    adjacency_weight: int = ADJACENCY_WEIGHT,
) -> SolverResult:
    """Solve up to top-N diverse layout candidates under one weighted objective."""

    if max_candidates < 1:
        raise ValueError("max_candidates must be >= 1")
    if max_solve_time_seconds <= 0:
        raise ValueError("max_solve_time_seconds must be > 0")

    working_input = SolverInput(
        requirement_spec=requirement_spec,
        grid_resolution_ft=solver_input.grid_resolution_ft,
    )

    plot_width_ft, plot_depth_ft = _extract_plot_dimensions(requirement_spec)
    model, room_vars = build_base_model(working_input)

    add_minimum_size_constraints(model, room_vars, requirement_spec, standards_kb)
    add_circulation_constraints(model, room_vars, requirement_spec)

    available_area_units = compute_available_area(working_input)
    objective_terms = negotiate_room_sizes(model, room_vars, requirement_spec, available_area_units)
    if objective_terms.infeasibility_report is not None:
        return SolverResult(
            candidates=[],
            infeasible=True,
            infeasibility_report=objective_terms.infeasibility_report,
        )

    build_combined_objective(
        model,
        room_vars,
        requirement_spec,
        objective_terms,
        vaastu_kb=vaastu_kb,
        area_weight=area_weight,
        vaastu_weight=vaastu_weight,
        adjacency_weight=adjacency_weight,
    )

    candidates: list[LayoutCandidate] = []
    prior_centroids2: list[dict[str, tuple[int, int]]] = []

    for _ in range(max_candidates):
        _add_diversity_constraints(model, room_vars, prior_centroids2)

        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = float(max_solve_time_seconds)
        status = solver.Solve(model)

        if status not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
            break

        objective_score = float(solver.ObjectiveValue())
        optimality_proven = status == cp_model.OPTIMAL
        candidate = _extract_solution_candidate(
            solver,
            room_vars,
            plot_width_ft=plot_width_ft,
            plot_depth_ft=plot_depth_ft,
            resolution_ft=working_input.grid_resolution_ft,
            objective_score=objective_score,
            optimality_proven=optimality_proven,
        )
        candidates.append(candidate)
        prior_centroids2.append(_capture_centroids2_solution(solver, model, room_vars))

    if not candidates:
        return SolverResult(
            candidates=[],
            infeasible=True,
            infeasibility_report={
                "reason": "solver_failed_to_find_feasible_layout",
            },
        )

    candidates.sort(key=lambda item: float(item.objective_score if item.objective_score is not None else 0.0))
    return SolverResult(candidates=candidates, infeasible=False, infeasibility_report=None)


def solve_layout_with_negotiation(
    solver_input: SolverInput,
    standards_kb: Any,
    *,
    vaastu_kb: Any | None = None,
    area_weight: int = AREA_WEIGHT,
    vaastu_weight: int = VAASTU_WEIGHT,
    adjacency_weight: int = ADJACENCY_WEIGHT,
) -> SolverResult:
    """Solve one negotiated layout candidate or return structured infeasibility."""

    knowledge_base = vaastu_kb if vaastu_kb is not None else get_vaastu_kb()
    result = solve_top_candidates(
        solver_input,
        solver_input.requirement_spec,
        standards_kb,
        knowledge_base,
        max_candidates=1,
        area_weight=area_weight,
        vaastu_weight=vaastu_weight,
        adjacency_weight=adjacency_weight,
    )
    return result


def build_base_model(
    solver_input: SolverInput,
) -> tuple[cp_model.CpModel, dict[str, dict[str, Any]]]:
    """Build the core grid-based CP-SAT model for room placement.

    Creates integer variables for each requested room instance, constrains every
    room inside the plot boundary, and adds a 2D non-overlap constraint using
    OR-Tools' ``AddNoOverlap2D`` primitive.
    """

    resolution_ft = solver_input.grid_resolution_ft
    if resolution_ft <= 0:
        raise ValueError("grid_resolution_ft must be > 0")

    plot_width_ft, plot_depth_ft = _extract_plot_dimensions(solver_input.requirement_spec)
    plot_width_units = ft_to_units(plot_width_ft, resolution_ft)
    plot_depth_units = ft_to_units(plot_depth_ft, resolution_ft)

    model = cp_model.CpModel()
    room_vars: dict[str, dict[str, Any]] = {}
    x_intervals: list[cp_model.IntervalVar] = []
    y_intervals: list[cp_model.IntervalVar] = []

    for room_data in _expand_room_requests(solver_input.requirement_spec):
        room_id = str(room_data["room_id"])
        room_type = str(room_data["room_type"])
        x = model.NewIntVar(0, plot_width_units, f"x_{room_id}")
        y = model.NewIntVar(0, plot_depth_units, f"y_{room_id}")
        width = model.NewIntVar(0, plot_width_units, f"width_{room_id}")
        height = model.NewIntVar(0, plot_depth_units, f"height_{room_id}")

        x_end = model.NewIntVar(0, plot_width_units, f"x_end_{room_id}")
        y_end = model.NewIntVar(0, plot_depth_units, f"y_end_{room_id}")

        model.Add(x_end == x + width)
        model.Add(y_end == y + height)

        model.Add(x + width <= plot_width_units)
        model.Add(y + height <= plot_depth_units)
        model.Add(x >= 0)
        model.Add(y >= 0)

        x_interval = model.NewIntervalVar(x, width, x_end, f"x_interval_{room_id}")
        y_interval = model.NewIntervalVar(y, height, y_end, f"y_interval_{room_id}")
        x_intervals.append(x_interval)
        y_intervals.append(y_interval)

        room_vars[room_id] = {
            "room_type": room_type,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "x_end": x_end,
            "y_end": y_end,
            "x_interval": x_interval,
            "y_interval": y_interval,
            "adjacency_preferences": room_data.get("adjacency_preferences", []),
            "_resolution_ft": resolution_ft,
            "_plot_width_units": plot_width_units,
            "_plot_depth_units": plot_depth_units,
        }

    if len(x_intervals) > 1 and len(y_intervals) > 1:
        model.AddNoOverlap2D(x_intervals, y_intervals)

    return model, room_vars