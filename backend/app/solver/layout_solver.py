"""Base CP-SAT layout model construction.

This module builds the core integer-grid model used by the layout solver.
It intentionally limits itself to model setup and does not perform scoring
or higher-level optimization strategy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import monotonic
from typing import Any

from ortools.sat.python import cp_model

from app.kb.functional_minimums import functional_minimum
from app.kb.vaastu_loader import Zone, get_vaastu_kb
from app.scoring.vaastu_scorer import (
    ZONE_ORDER,
    normalize_room_type,
    resolve_room_rule,
    zone_penalty_table,
)

from .envelope import resolve_envelope
from .openings import place_openings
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
    "ensure_circulation_space",
    "add_proportion_constraints",
    "add_envelope_constraints",
    "add_compactness_constraints",
    "add_habitability_constraints",
    "plot_cutouts_ft",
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
#: Share of the buildable rectangle that the room rectangles cannot occupy.
#:
#: This is *wall thickness*, and only wall thickness. It used to be 12% and was
#: called circulation-and-wall overhead, which double-counted: the room set
#: always contains a corridor -- ``ensure_circulation_space`` adds one when the
#: brief names none -- so circulation is already modelled as floor area and
#: taking another eighth off the top charges for it twice. On a deep plot
#: fronting the short side, where setbacks already halve the buildable width,
#: that phantom eighth was the difference between a compliant plan and a
#: setbacks-released one.
#:
#: 7% is the share 9" external and 4.5" internal walls take out of a typical
#: small-house footprint. It stays an estimate; ``render/svg_renderer`` knows
#: the real wall geometry and could measure it.
WALL_OVERHEAD_FRACTION = 0.07

# Sizes assumed when a brief names a room but not how big it should be, in
# square feet. Keyed by the canonical vocabulary in ``app/kb/room_types.py``:
# the parser normalises "hall" to living_room and "store" to store_room before
# anything reaches here, so those spellings would be dead keys.
ROOM_TARGET_DEFAULTS: dict[str, float] = {
    "living_room": 180.0,
    "dining_room": 120.0,
    "master_bedroom": 160.0,
    "bedroom": 140.0,
    "children_bedroom": 120.0,
    "guest_bedroom": 120.0,
    "kitchen": 90.0,
    "toilet": 35.0,
    "bathroom": 45.0,
    "corridor": 90.0,
    "entrance_foyer": 45.0,
    "pooja_room": 24.0,
    "balcony": 45.0,
    "veranda": 70.0,
    "staircase": 60.0,
    "study": 90.0,
    "home_office": 100.0,
    "utility": 40.0,
    "store_room": 45.0,
    "garage": 150.0,
}

ROOM_MAX_DEFAULTS: dict[str, float] = {
    "living_room": 420.0,
    "dining_room": 240.0,
    "master_bedroom": 280.0,
    "bedroom": 240.0,
    "children_bedroom": 200.0,
    "guest_bedroom": 200.0,
    "kitchen": 160.0,
    "toilet": 60.0,
    "bathroom": 80.0,
    "corridor": 110.0,
    "entrance_foyer": 90.0,
    "pooja_room": 60.0,
    "balcony": 110.0,
    "veranda": 160.0,
    "staircase": 110.0,
    "study": 160.0,
    "home_office": 180.0,
    "utility": 80.0,
    "store_room": 70.0,
    "garage": 260.0,
}

# How eagerly a room should absorb leftover floor area. Living space wants it;
# a toilet emphatically does not.
ROOM_SURPLUS_WEIGHT: dict[str, float] = {
    "living_room": 3.0,
    "dining_room": 2.0,
    "master_bedroom": 2.0,
    "corridor": 0.4,
    "balcony": 1.2,
    "bedroom": 1.5,
    "kitchen": 1.0,
    "toilet": 0.2,
    "bathroom": 0.2,
    "pooja_room": 0.3,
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


def plot_cutouts_ft(requirement_spec: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    """Rectangles of the plot that are not the client's to build on, in feet.

    A non-rectangular plot is modelled as its bounding rectangle minus one or
    more cutouts -- the notch of an L, the corner another owner holds. The spec
    has carried ``plot.l_shape_cutout`` since the parser was written and nothing
    read it, so ``shape: l_shape`` produced a plan spread across the whole
    bounding box, including the part of it that belongs to someone else.

    Accepts a single mapping or a list of them, and ignores a cutout that is
    empty or inverted rather than raising: a zero-area notch is a no-op, and
    failing the whole generation over one would be a poor trade.
    """
    plot = requirement_spec.get("plot") or {}
    raw = plot.get("l_shape_cutout") or plot.get("cutouts") or []
    entries = [raw] if isinstance(raw, dict) else list(raw) if isinstance(raw, list) else []

    cutouts: list[tuple[float, float, float, float]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            x0 = float(entry["x_min_ft"])
            y0 = float(entry["y_min_ft"])
            x1 = float(entry["x_max_ft"])
            y1 = float(entry["y_max_ft"])
        except (KeyError, TypeError, ValueError):
            continue
        if x1 > x0 and y1 > y0:
            cutouts.append((x0, y0, x1, y1))
    return cutouts


def _add_cutout_obstacles(
    model: cp_model.CpModel,
    requirement_spec: dict[str, Any],
    resolution_ft: float,
) -> tuple[list[cp_model.IntervalVar], list[cp_model.IntervalVar]]:
    """Fixed intervals standing in for the parts of the plot we may not use.

    Handing them to the same ``AddNoOverlap2D`` the rooms go through is the
    whole implementation: an obstacle is just a rectangle nothing may intersect,
    which is exactly what non-overlap already means.
    """
    x_intervals: list[cp_model.IntervalVar] = []
    y_intervals: list[cp_model.IntervalVar] = []
    for index, (x0, y0, x1, y1) in enumerate(plot_cutouts_ft(requirement_spec)):
        start_x = ft_to_units(x0, resolution_ft)
        start_y = ft_to_units(y0, resolution_ft)
        size_x = max(1, ft_to_units(x1, resolution_ft) - start_x)
        size_y = max(1, ft_to_units(y1, resolution_ft) - start_y)
        x_intervals.append(
            model.NewFixedSizeIntervalVar(start_x, size_x, f"cutout_x_{index}")
        )
        y_intervals.append(
            model.NewFixedSizeIntervalVar(start_y, size_y, f"cutout_y_{index}")
        )
    return x_intervals, y_intervals


def _cutout_area_sqft(requirement_spec: dict[str, Any]) -> float:
    """Total cutout area. Overlapping cutouts are not deduplicated."""
    return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in plot_cutouts_ft(requirement_spec))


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


#: How far past an explicitly requested area a room may still grow.
#:
#: Spare floor area should get used rather than left unbuilt, which is what the
#: surplus reward in ``negotiate_room_sizes`` is for. But that reward outweighs
#: the target-deviation penalty, so every room inflated to its room-type ceiling
#: whenever there was room -- a client who asked for a 40 sq ft toilet got 58.
#: A stated figure is information; a type default is not, so a stated one binds
#: much more tightly.
EXPLICIT_TARGET_HEADROOM = 1.25


def _room_max_sqft(room_data: dict[str, Any]) -> float:
    """The largest this room may grow to, in square feet."""
    requested = room_data.get("target_area_sqft")
    if requested is not None:
        return float(requested) * EXPLICIT_TARGET_HEADROOM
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
    void_var: cp_model.IntVar | None = None,
) -> ObjectiveTerms:
    """Combine area, Vaastu, adjacency and void soft terms into one objective."""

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

    void_cost = VOID_WEIGHT * void_var if void_var is not None else 0
    model.Minimize(
        area_weight * area_cost
        + vaastu_weight * vaastu_cost
        + void_cost
        - adjacency_weight * adjacency_bonus
    )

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

        if getattr(resolved, "is_not_applicable", False):
            # The code prescribes nothing for this space -- a pooja niche, a
            # water tank. That is an answer, not a gap, so there is no statutory
            # minimum to read. But "no requirement" is not "no size": with no
            # floor at all the area objective collapses the room to a sliver,
            # because a smaller room is always cheaper. So the floor comes from
            # the separate, explicitly non-statutory functional table, and is
            # recorded as such for the report.
            functional = functional_minimum(room_type)
            if functional is None:
                vars_for_room["min_width_units"] = 0
                vars_for_room["min_area_units"] = 0
                vars_for_room["min_size_basis"] = "unconstrained"
                continue
            min_width_ft = functional.min_width_ft
            min_area_ft2 = functional.min_area_sqft
            vars_for_room["min_size_basis"] = "functional_non_statutory"
        else:
            min_width_ft = float(resolved.value("min_width_m")) * 3.28084
            min_area_ft2 = float(resolved.value("min_area_sqm")) * SQFT_PER_SQM
            vars_for_room["min_size_basis"] = "statutory"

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


@dataclass(frozen=True)
class QualityTier:
    """One rung of the ladder the solver walks down when a brief is tight.

    The three architectural constraints -- setback envelope, room proportion,
    footprint compactness -- are what make a generated plan buildable rather
    than merely non-overlapping. But applied all at once to a small plot with an
    ambitious brief they can be jointly unsatisfiable, and an INFEASIBLE with no
    drawing helps nobody.

    So they come off in a deliberate order, worst-consequence-last: void
    tolerance first (a gap is ugly, not illegal), then the setback envelope
    (which is a compliance matter and gets said out loud), and proportion last,
    because a 1-foot-wide bedroom is not a compromise, it is a wrong answer.
    Whichever rung produced the drawing travels out on the candidate, so the
    report can state what was given up rather than presenting a relaxed plan as
    a clean one.
    """

    name: str
    max_void_fraction: float | None
    enforce_envelope: bool
    enforce_proportion: bool
    note: str
    #: Front door on an entry-capable room, balconies on an outside wall.
    #: Cheap to satisfy on a normal plot, and the first thing worth dropping
    #: when a plot is too tight to satisfy everything.
    enforce_habitability: bool = True


QUALITY_TIERS: tuple[QualityTier, ...] = (
    QualityTier(
        name="full",
        max_void_fraction=0.04,
        enforce_envelope=True,
        enforce_proportion=True,
        note="Setbacks held, room proportions held, footprint essentially solid.",
    ),
    QualityTier(
        name="relaxed_compactness",
        max_void_fraction=0.15,
        enforce_envelope=True,
        enforce_proportion=True,
        note=(
            "Setbacks and room proportions held, but the plan leaves some "
            "unbuilt pockets inside its own footprint. Worth a look at whether "
            "a room can grow into them or the footprint can shrink."
        ),
    ),
    QualityTier(
        name="open_footprint",
        max_void_fraction=None,
        enforce_envelope=True,
        enforce_proportion=True,
        note=(
            "Setbacks and room proportions held; no compactness requirement was "
            "applied, so rooms may sit apart within the buildable area."
        ),
    ),
    QualityTier(
        name="relaxed_habitability",
        max_void_fraction=None,
        enforce_envelope=True,
        enforce_proportion=True,
        enforce_habitability=False,
        note=(
            "Setbacks and room proportions held, but the plan could not put an "
            "entry-capable room on the front edge, or could not give every "
            "balcony an outside wall. Check the entrance and any balcony "
            "against what the drawing actually shows before going further."
        ),
    ),
    QualityTier(
        name="setbacks_released",
        max_void_fraction=None,
        enforce_envelope=False,
        enforce_proportion=True,
        note=(
            "NO SETBACK COMPLIANCE. The brief does not fit inside the setbacks "
            "this plot's rules require, so the plan was drawn to the plot line. "
            "It cannot be submitted for sanction as drawn -- either the room "
            "programme has to come down or the setbacks have to be checked "
            "against the actual local regulations."
        ),
    ),
    QualityTier(
        name="last_resort",
        max_void_fraction=None,
        enforce_envelope=False,
        enforce_proportion=False,
        note=(
            "NO SETBACK COMPLIANCE AND NO PROPORTION CONTROL. This is a "
            "feasibility sketch showing that the areas fit on the plot, nothing "
            "more. Rooms may be unusably narrow. Do not build from it."
        ),
    ),
)


#: Weight on leftover area inside the footprint. Deliberately heavy: a void is
#: cheap for the area objective to create and expensive for a client to
#: discover, so the objective has to want to close it, not merely tolerate it.
VOID_WEIGHT = 40

#: Never give a quality tier less than this, however little budget is left. A
#: tier handed 20 milliseconds returns UNKNOWN on any real model, which reads as
#: "no layout exists" rather than "we did not look".
_MIN_TIER_SECONDS = 0.75

#: Fraction of the remaining budget each quality tier may spend. The last rung
#: takes whatever is left, since there is nothing after it to save for.
_TIER_BUDGET_SHARE = 0.5

#: Fraction of a tier's time the first solve gets. The rest is for the
#: alternatives the ranking compares against, which are worth having and not
#: worth starving the answer for.
_FIRST_SOLVE_SHARE = 0.6


#: Widest permitted width:depth ratio, per room type, either way round.
#:
#: Without this the area objective is free to satisfy "toilet >= 19.4 sqft" with
#: a strip 19'6" long and 1'0" wide, which scores perfectly and cannot be built.
#: A room's *minimum* dimension is a code question; its *proportion* is not --
#: no code forbids a 1-foot-wide bedroom, it simply is not a bedroom. So the
#: bound lives here in the solver as a habitability rule, not in the standards
#: KB where it would be pretending to a legal basis it does not have.
ASPECT_RATIO_LIMIT: dict[str, float] = {
    "corridor": 6.0,
    "balcony": 5.0,
    "veranda": 4.0,
    "utility": 3.0,
    "store_room": 2.5,
    "staircase": 3.0,
    "toilet": 2.2,
    "bathroom": 2.2,
    "pooja_room": 2.0,
}
DEFAULT_ASPECT_RATIO_LIMIT = 2.0

#: Absolute floor on either dimension of any enclosed space, in feet. A door is
#: 2'6" wide; a room narrower than that cannot be entered.
ABSOLUTE_MIN_DIMENSION_FT = 2.5

#: How much wall two rooms must share before the solver calls them connected.
#:
#: This used to be one grid cell -- six inches. Non-overlap plus "touches
#: something" was satisfied by a six-inch nick of shared wall, which reads as a
#: connected plan to the constraint and is a solid wall to a person. The opening
#: pass, which needs a real 2'6" leaf plus its jambs, then found nowhere to hang
#: a door and reported half the rooms unreachable -- correctly, and far too late
#: to do anything about it. Connectivity has to mean door-width connectivity at
#: the point the geometry is decided.
MIN_CONNECTING_WALL_FT = 3.0


def _aspect_limit(room_type: str) -> float:
    return ASPECT_RATIO_LIMIT.get(_normalize_room_type(room_type), DEFAULT_ASPECT_RATIO_LIMIT)


def add_proportion_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
) -> None:
    """Keep every room a shape a person can use.

    Two rules, both absent before and both load-bearing:

    * the minimum clear dimension applies to **both** axes, not just width. The
      standards KB states one ``min_width_m`` per room and the solver was
      applying it to ``width`` alone, so depth was free to collapse.
    * width and depth stay within :data:`ASPECT_RATIO_LIMIT` of one another, so
      a room cannot meet its area target as a corridor-shaped slot.
    """
    if not room_vars:
        return

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    absolute_min_units = max(1, ft_to_units(ABSOLUTE_MIN_DIMENSION_FT, resolution_ft))

    for room_id, vars_for_room in room_vars.items():
        width_var = vars_for_room["width"]
        height_var = vars_for_room["height"]
        if not isinstance(width_var, cp_model.IntVar) or not isinstance(height_var, cp_model.IntVar):
            raise ValueError(f"Room variables for {room_id} must be IntVar")

        min_units = max(absolute_min_units, int(vars_for_room.get("min_width_units", 0)))
        model.Add(width_var >= min_units)
        model.Add(height_var >= min_units)

        # Scale the ratio to integers so the constraint stays linear: for a
        # limit of 2.5, `2 * width <= 5 * height` and its mirror.
        limit = _aspect_limit(str(vars_for_room["room_type"]))
        numerator = int(round(limit * 2))
        model.Add(2 * width_var <= numerator * height_var)
        model.Add(2 * height_var <= numerator * width_var)

        vars_for_room["aspect_limit"] = limit
        vars_for_room["min_dimension_units"] = min_units


def add_envelope_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
    envelope: Any,
) -> None:
    """Confine every room to the buildable envelope rather than the plot.

    The difference between the two is the front yard, the rear open space and
    the side clearance -- the part of the plot a plan may not occupy. Drawing to
    the plot line is the single most common reason a generated layout is
    unusable, and it is invisible on screen because the drawing still looks like
    a house.
    """
    if not room_vars or envelope is None:
        return

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    x0 = ft_to_units(envelope.x0_ft, resolution_ft)
    y0 = ft_to_units(envelope.y0_ft, resolution_ft)
    x1 = ft_to_units(envelope.x1_ft, resolution_ft)
    y1 = ft_to_units(envelope.y1_ft, resolution_ft)

    for vars_for_room in room_vars.values():
        model.Add(vars_for_room["x"] >= x0)
        model.Add(vars_for_room["y"] >= y0)
        model.Add(vars_for_room["x_end"] <= x1)
        model.Add(vars_for_room["y_end"] <= y1)
        vars_for_room["_envelope_units"] = (x0, y0, x1, y1)


def add_compactness_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
    envelope: Any,
    *,
    max_void_fraction: float,
) -> cp_model.IntVar | None:
    """Make the built rooms tile a contiguous footprint instead of scattering.

    Non-overlap alone says nothing about *gaps*. The solver was free to leave
    six-foot voids between rooms inside the envelope -- unreachable, unroofed,
    un-drawable slivers that are not courtyards and not rooms. This bounds the
    footprint the rooms collectively occupy (its own rectangle, a decision
    variable inside the envelope) and requires the rooms to fill all but
    ``max_void_fraction`` of it.

    Returns the void variable so the objective can also push it toward zero;
    ``None`` when there is nothing to constrain.
    """
    if not room_vars:
        return None

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    ex0, ey0, ex1, ey1 = (
        ft_to_units(envelope.x0_ft, resolution_ft),
        ft_to_units(envelope.y0_ft, resolution_ft),
        ft_to_units(envelope.x1_ft, resolution_ft),
        ft_to_units(envelope.y1_ft, resolution_ft),
    )
    env_w = max(1, ex1 - ex0)
    env_h = max(1, ey1 - ey0)

    fx0 = model.NewIntVar(ex0, ex1, "footprint_x0")
    fy0 = model.NewIntVar(ey0, ey1, "footprint_y0")
    fx1 = model.NewIntVar(ex0, ex1, "footprint_x1")
    fy1 = model.NewIntVar(ey0, ey1, "footprint_y1")
    fw = model.NewIntVar(1, env_w, "footprint_w")
    fh = model.NewIntVar(1, env_h, "footprint_h")
    model.Add(fw == fx1 - fx0)
    model.Add(fh == fy1 - fy0)

    # The footprint is exactly the bounding box of the rooms: every room inside
    # it, and each of its four sides touching at least one room. Without the
    # second half the solver would inflate the box to whatever makes the void
    # ratio easiest and the constraint would mean nothing.
    for vars_for_room in room_vars.values():
        model.Add(vars_for_room["x"] >= fx0)
        model.Add(vars_for_room["y"] >= fy0)
        model.Add(vars_for_room["x_end"] <= fx1)
        model.Add(vars_for_room["y_end"] <= fy1)

    model.AddMinEquality(fx0, [vars_for_room["x"] for vars_for_room in room_vars.values()])
    model.AddMinEquality(fy0, [vars_for_room["y"] for vars_for_room in room_vars.values()])
    model.AddMaxEquality(fx1, [vars_for_room["x_end"] for vars_for_room in room_vars.values()])
    model.AddMaxEquality(fy1, [vars_for_room["y_end"] for vars_for_room in room_vars.values()])

    footprint_area = model.NewIntVar(1, env_w * env_h, "footprint_area")
    model.AddMultiplicationEquality(footprint_area, [fw, fh])

    built_area = sum(
        _get_or_create_area_var(model, room_id, vars_for_room)
        for room_id, vars_for_room in room_vars.items()
    )

    void = model.NewIntVar(0, env_w * env_h, "footprint_void")
    # A cutout inside the bounding box is unbuildable, not wasted: counting it
    # as void would make any L-shaped plot fail the compactness bound outright.
    cutout_units = _ft2_to_cell_area_units(
        _cutout_area_sqft(requirement_spec), resolution_ft
    )
    model.Add(void == footprint_area - built_area - cutout_units)

    # void <= fraction * footprint_area, kept integral by scaling both sides.
    scale = 1000
    model.Add(scale * void <= int(round(max_void_fraction * scale)) * footprint_area)

    return void


#: Spaces a house may legitimately be entered through. A brief that names none
#: of them still gets a front door, but it goes on whichever of these the plan
#: does contain -- never on a bedroom.
ENTRY_CAPABLE = ("entrance_foyer", "veranda", "living_room", "corridor", "dining_room")

#: Spaces that are meaningless without open air on at least one side.
NEEDS_OUTSIDE_WALL = ("balcony", "veranda")

#: Rooms a space may legitimately be entered through instead of off circulation.
#: An attached bath opening off its bedroom is the point of an attached bath,
#: not a compromise, and forcing every wet room onto the corridor is what makes
#: a small plan impossible to lay out.
ENTERED_THROUGH: dict[str, frozenset[str]] = {
    "toilet": frozenset({"master_bedroom", "bedroom", "children_bedroom", "guest_bedroom"}),
    "bathroom": frozenset({"master_bedroom", "bedroom", "children_bedroom", "guest_bedroom"}),
    "kitchen": frozenset({"dining_room", "living_room"}),
    "dining_room": frozenset({"living_room", "kitchen"}),
    "utility": frozenset({"kitchen"}),
    "store_room": frozenset({"kitchen", "utility"}),
    "balcony": frozenset({"living_room", "master_bedroom", "bedroom", "dining_room"}),
    "pooja_room": frozenset({"living_room"}),
}


def add_habitability_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
    envelope: Any,
) -> None:
    """Two rules that are obvious to a person and invisible to a solver.

    **You enter a house through a room you can be seen in.** Nothing in the
    objective cared which room reached the road, so the front door landed
    wherever the opening pass could find frontage -- in practice, on the master
    bedroom. Requiring some entry-capable space to reach the front edge fixes it
    at the point where it is a geometry decision, rather than leaving the
    opening pass to make the best of a plan that has already gone wrong.

    **A balcony needs outside.** A balcony ringed by other rooms is a cupboard.
    Non-overlap has no opinion about this, so the constraint says it: these
    spaces put at least one side on the boundary of the buildable area.

    Both are skipped when no envelope was resolved -- there is no "front edge"
    to speak of without one, and inventing one would be worse than the gap.
    """
    if not room_vars or envelope is None:
        return

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    x0 = ft_to_units(envelope.x0_ft, resolution_ft)
    y0 = ft_to_units(envelope.y0_ft, resolution_ft)
    x1 = ft_to_units(envelope.x1_ft, resolution_ft)
    y1 = ft_to_units(envelope.y1_ft, resolution_ft)

    facing = str((requirement_spec.get("plot") or {}).get("facing_direction") or "N").upper()
    front_edges = {
        "N": ("N",), "S": ("S",), "E": ("E",), "W": ("W",),
        "NE": ("N", "E"), "NW": ("N", "W"), "SE": ("S", "E"), "SW": ("S", "W"),
    }.get(facing, ("N",))

    def _on_edge(vars_for_room: dict[str, Any], edge: str, key: str) -> cp_model.IntVar:
        flag = model.NewBoolVar(f"on_{edge}_{key}")
        target, variable = {
            "N": (y1, vars_for_room["y_end"]),
            "S": (y0, vars_for_room["y"]),
            "E": (x1, vars_for_room["x_end"]),
            "W": (x0, vars_for_room["x"]),
        }[edge]
        model.Add(variable == target).OnlyEnforceIf(flag)
        model.Add(variable != target).OnlyEnforceIf(flag.Not())
        return flag

    entry_flags: list[cp_model.IntVar] = []
    for room_id, vars_for_room in room_vars.items():
        room_type = _normalize_room_type(str(vars_for_room["room_type"]))

        if room_type in ENTRY_CAPABLE:
            entry_flags.extend(_on_edge(vars_for_room, edge, f"entry_{room_id}") for edge in front_edges)

        if room_type in NEEDS_OUTSIDE_WALL:
            model.AddBoolOr(
                [_on_edge(vars_for_room, edge, f"air_{room_id}") for edge in ("N", "S", "E", "W")]
            )

    if entry_flags:
        model.AddBoolOr(entry_flags)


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

    # Projection overlap, clamped at zero.
    #
    # The clamp is the whole point. ``end - start`` is *negative* for two rooms
    # that do not overlap on this axis, so binding it with ``==`` to a variable
    # declared over [0, max] does not compute an overlap of zero -- it asserts
    # ``end >= start``, i.e. that the two projections touch. Applied to every
    # pair, on both axes, that silently demands a mutual-contact clique the
    # non-overlap constraint cannot satisfy, and the whole model comes back
    # INFEASIBLE for any brief with more than a couple of rooms. So the
    # difference gets its own signed variable and the length is max(diff, 0).
    y_overlap_start = model.NewIntVar(0, max_y, f"y_ov_start_{key}")
    y_overlap_end = model.NewIntVar(0, max_y, f"y_ov_end_{key}")
    y_overlap_diff = model.NewIntVar(-max_y, max_y, f"y_ov_diff_{key}")
    y_overlap_len = model.NewIntVar(0, max_y, f"y_ov_len_{key}")
    model.AddMaxEquality(y_overlap_start, [y_a, y_b])
    model.AddMinEquality(y_overlap_end, [y_end_a, y_end_b])
    model.Add(y_overlap_diff == y_overlap_end - y_overlap_start)
    model.AddMaxEquality(y_overlap_len, [y_overlap_diff, 0])

    x_overlap_start = model.NewIntVar(0, max_x, f"x_ov_start_{key}")
    x_overlap_end = model.NewIntVar(0, max_x, f"x_ov_end_{key}")
    x_overlap_diff = model.NewIntVar(-max_x, max_x, f"x_ov_diff_{key}")
    x_overlap_len = model.NewIntVar(0, max_x, f"x_ov_len_{key}")
    model.AddMaxEquality(x_overlap_start, [x_a, x_b])
    model.AddMinEquality(x_overlap_end, [x_end_a, x_end_b])
    model.Add(x_overlap_diff == x_overlap_end - x_overlap_start)
    model.AddMaxEquality(x_overlap_len, [x_overlap_diff, 0])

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

    hallway_room_id = "corridor_implicit_0"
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
        "room_type": "corridor",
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


def ensure_circulation_space(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
) -> list[str]:
    """Ids of the circulation spaces, adding an implicit one if the brief has none.

    Idempotent, and separated from :func:`add_circulation_constraints` so it can
    be called *before* :func:`add_minimum_size_constraints`. Order matters here:
    the implicit space is a ``corridor``, a room type the standards knowledge
    base has a minimum for, and if it is created after the minimum-size pass it
    silently keeps the hardcoded ``DEFAULT_IMPLICIT_HALL_*`` figures instead --
    a corridor narrower than the code allows, in a plan that reports as
    compliant because nothing ever checked it.
    """
    existing = [
        room_id
        for room_id, vars_for_room in room_vars.items()
        if str(vars_for_room.get("room_type", "")).lower() in HALL_ROOM_TYPES
    ]
    if existing:
        return existing
    return [_add_implicit_hallway(model, room_vars, requirement_spec)]


def add_circulation_constraints(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    requirement_spec: dict[str, Any],
) -> None:
    """Every room opens onto circulation, or onto the room it is entered through.

    "Edge-accessible" used to mean *touching any other room at all*, because the
    target set was seeded with the circulation spaces and the preferred
    neighbours and then had every room in the plan added to it -- which made the
    first two pointless. A chain of rooms holding hands satisfied that while the
    corridor sat in a corner touching nothing, and the plan came out with a
    circulation space no room could reach.

    So the target set is now what it was always meant to be: circulation, plus
    whatever the brief asked to be adjacent, plus the room a wet space is
    conventionally entered through. And the circulation spaces are constrained
    too, rather than skipped -- a corridor connected to nothing is the exact
    failure this whole constraint exists to prevent.
    """

    if not room_vars:
        return

    resolution_ft = _infer_resolution_ft(requirement_spec, room_vars)
    min_overlap_units = max(1, ft_to_units(MIN_CONNECTING_WALL_FT, resolution_ft))

    hallway_ids = ensure_circulation_space(model, room_vars, requirement_spec)

    x_intervals = [vars_for_room["x_interval"] for vars_for_room in room_vars.values()]
    y_intervals = [vars_for_room["y_interval"] for vars_for_room in room_vars.values()]
    cutout_x, cutout_y = _add_cutout_obstacles(model, requirement_spec, resolution_ft)
    x_intervals.extend(cutout_x)
    y_intervals.extend(cutout_y)
    model.AddNoOverlap2D(x_intervals, y_intervals)

    room_ids = list(room_vars.keys())
    for room_id in room_ids:
        room_type = _normalize_room_type(str(room_vars[room_id]["room_type"]))

        if room_type in HALL_ROOM_TYPES:
            # A circulation space has to reach *something*; which room is not a
            # design decision, so every other room is a legitimate target.
            adjacency_targets = {other for other in room_ids if other != room_id}
        else:
            adjacency_targets = set(hallway_ids)

            preferences = room_vars[room_id].get("adjacency_preferences", [])
            wanted_types = (
                {str(item).lower() for item in preferences}
                if isinstance(preferences, list)
                else set()
            )
            # A toilet or bath is normally entered from a bedroom rather than
            # off the corridor, and a kitchen from the dining room. Allowing
            # those keeps the constraint from forcing every wet room onto the
            # passage, which is what makes small plans unbuildable.
            wanted_types |= ENTERED_THROUGH.get(room_type, frozenset())

            for candidate_id, candidate_vars in room_vars.items():
                if candidate_id == room_id:
                    continue
                if _normalize_room_type(str(candidate_vars.get("room_type", ""))) in wanted_types:
                    adjacency_targets.add(candidate_id)

        adjacency_targets.discard(room_id)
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


def compute_available_area(solver_input: SolverInput, envelope: Any = None) -> int:
    """Estimate buildable area in grid units after circulation/wall overhead.

    ``envelope`` is the rectangle setbacks leave available. Pass it whenever the
    envelope is actually being enforced: measuring the room programme against
    the *plot* while the geometry is confined to the *envelope* is how a brief
    that cannot possibly fit gets past the area check and then fails as a bare
    INFEASIBLE with no explanation of the shortfall. With the envelope supplied,
    the same brief comes back with a report that names the missing square feet.

    ``WALL_OVERHEAD_FRACTION`` is an explicit estimate of what wall thickness
    takes out, to be tuned once the renderer's measured wall geometry can supply
    a real figure.
    """

    if solver_input.grid_resolution_ft <= 0:
        raise ValueError("grid_resolution_ft must be > 0")

    if envelope is not None:
        width_ft, depth_ft = envelope.width_ft, envelope.depth_ft
    else:
        width_ft, depth_ft = _extract_plot_dimensions(solver_input.requirement_spec)

    width_units = ft_to_units(width_ft, solver_input.grid_resolution_ft)
    depth_units = ft_to_units(depth_ft, solver_input.grid_resolution_ft)
    area_units = width_units * depth_units

    # Land inside the bounding rectangle that is not ours is not available area.
    cutout_sqft = _cutout_area_sqft(solver_input.requirement_spec)
    if cutout_sqft > 0:
        area_units -= _ft2_to_cell_area_units(cutout_sqft, solver_input.grid_resolution_ft)

    usable = int(math.floor(max(0, area_units) * (1.0 - WALL_OVERHEAD_FRACTION)))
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
    envelope = _resolve_envelope_or_none(requirement_spec, standards_kb, plot_width_ft, plot_depth_ft)

    facing = (requirement_spec.get("plot") or {}).get("facing_direction")
    collected: list[LayoutCandidate] = []
    last_report: dict[str, Any] | None = None
    timed_out = False

    # ``max_solve_time_seconds`` is the budget for the whole call, not for each
    # rung. Handing every tier the full figure turns a 30-second request into a
    # possible two and a half minutes, and the caller has no way to see it
    # coming.
    #
    # Each rung gets half of what is left, floored at ``_MIN_TIER_SECONDS``.
    #
    # Both obvious alternatives fail. An even split hands the strict tier a
    # fifth of the budget -- it is much the most expensive to solve and the one
    # whose answer we actually want, so it times out and the call falls through
    # to a setbacks-released plan it never needed. Giving the strict tier
    # everything bar a fixed reserve fails the other way: on a large brief it
    # burns the whole budget failing, and the fallbacks get a fraction of a
    # second each, so the call returns *nothing at all*.
    #
    # Halving splits the difference: the strict tier gets much the largest
    # share, and every rung below still gets a usable one. Unused time rolls
    # forward -- the remaining budget is recomputed each rung -- so a tier that
    # proves itself infeasible in a moment hands nearly all of its share on.
    deadline = monotonic() + float(max_solve_time_seconds)

    for tier_index, tier in enumerate(QUALITY_TIERS):
        wanted = max_candidates - len(collected)
        if wanted <= 0:
            break

        remaining = deadline - monotonic()
        if remaining <= _MIN_TIER_SECONDS:
            timed_out = True
            break
        is_last = tier_index == len(QUALITY_TIERS) - 1
        share = remaining if is_last else remaining * _TIER_BUDGET_SHARE
        tier_budget = min(remaining, max(_MIN_TIER_SECONDS, share))

        model, room_vars = build_base_model(working_input)

        ensure_circulation_space(model, room_vars, requirement_spec)
        add_minimum_size_constraints(model, room_vars, requirement_spec, standards_kb)
        add_circulation_constraints(model, room_vars, requirement_spec)
        if tier.enforce_proportion:
            add_proportion_constraints(model, room_vars, requirement_spec)

        tier_envelope = envelope if (envelope is not None and tier.enforce_envelope) else None
        if tier_envelope is not None:
            add_envelope_constraints(model, room_vars, requirement_spec, tier_envelope)
            if tier.enforce_habitability:
                add_habitability_constraints(model, room_vars, requirement_spec, tier_envelope)

        available_area_units = compute_available_area(working_input, tier_envelope)
        objective_terms = negotiate_room_sizes(
            model, room_vars, requirement_spec, available_area_units
        )
        if objective_terms.infeasibility_report is not None:
            # The programme does not fit in the area this tier allows. Unlike a
            # geometric failure this one is arithmetic and certain -- but it is
            # not final, because a later tier releases the setbacks and the plot
            # really is bigger than the envelope. So it is recorded and the
            # ladder continues; only a shortfall that survives the last tier is
            # a genuine "this brief does not fit on this plot".
            last_report = dict(objective_terms.infeasibility_report)
            last_report["failed_at_quality_tier"] = tier.name
            continue

        void_var = None
        if tier_envelope is not None and tier.max_void_fraction is not None:
            void_var = add_compactness_constraints(
                model,
                room_vars,
                requirement_spec,
                tier_envelope,
                max_void_fraction=tier.max_void_fraction,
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
            void_var=void_var,
        )

        found, exhausted = _solve_candidate_set(
            model,
            room_vars,
            max_candidates=wanted,
            tier_deadline=monotonic() + tier_budget,
            plot_width_ft=plot_width_ft,
            plot_depth_ft=plot_depth_ft,
            resolution_ft=working_input.grid_resolution_ft,
        )
        timed_out = timed_out or not exhausted

        for candidate in found:
            candidate.quality_tier = tier.name
            candidate.quality_note = tier.note
            candidate.envelope = tier_envelope.as_dict() if tier_envelope is not None else None
            # Openings are geometry over a layout that is already fixed, so they
            # run here rather than inside the model: putting doors in CP-SAT
            # would multiply the search space to decide something no part of the
            # objective depends on.
            opening_plan = place_openings(candidate, facing_direction=facing)
            candidate.opening_issues = list(opening_plan.notes)
            candidate.unreachable_rooms = list(opening_plan.unreachable_rooms)
        collected.extend(found)

        if not found:
            last_report = {
                "reason": "solver_timed_out" if timed_out else "solver_found_no_feasible_layout",
                "failed_at_quality_tier": tier.name,
                "detail": tier.note,
            }

    if not collected:
        return SolverResult(
            candidates=[],
            infeasible=True,
            infeasibility_report=last_report
            or {"reason": "solver_found_no_feasible_layout"},
        )

    # Strictest tier first, then by objective within a tier. Objective values are
    # not comparable across tiers -- a tier with the void term in its objective
    # scores on a different scale from one without -- so tier rank has to lead,
    # and it is also the ranking a client wants: a plan that holds its setbacks
    # beats a better-scoring one that does not.
    tier_rank_by_name = {tier.name: rank for rank, tier in enumerate(QUALITY_TIERS)}
    collected.sort(
        key=lambda item: (
            tier_rank_by_name.get(item.quality_tier or "", len(QUALITY_TIERS)),
            float(item.objective_score if item.objective_score is not None else 0.0),
        )
    )
    return SolverResult(candidates=collected, infeasible=False, infeasibility_report=None)


def _resolve_envelope_or_none(
    requirement_spec: dict[str, Any],
    standards_kb: Any,
    plot_width_ft: float,
    plot_depth_ft: float,
) -> Any:
    """The buildable envelope, or ``None`` when the KB cannot supply setbacks.

    ``None`` means "build to the plot line", which is what the solver did
    unconditionally before envelopes existed. It is the wrong answer
    architecturally, so it is reserved for the one case where there is no better
    one -- a knowledge base with no setback band for this plot -- and the
    resulting candidate carries no ``envelope`` for the report to draw, which is
    how the omission stays visible instead of looking like a zero setback.
    """
    if not hasattr(standards_kb, "resolve_setback"):
        return None
    plot = requirement_spec.get("plot") or {}
    try:
        return resolve_envelope(
            plot_width_ft=plot_width_ft,
            plot_depth_ft=plot_depth_ft,
            facing_direction=plot.get("facing_direction"),
            standards_kb=standards_kb,
            city=requirement_spec.get("city"),
        )
    except Exception:  # noqa: BLE001 - an unauthored setback band is not fatal here
        return None


def _solve_candidate_set(
    model: cp_model.CpModel,
    room_vars: dict[str, dict[str, Any]],
    *,
    max_candidates: int,
    tier_deadline: float,
    plot_width_ft: float,
    plot_depth_ft: float,
    resolution_ft: float,
) -> tuple[list[LayoutCandidate], bool]:
    """Solve repeatedly, forcing each solution away from the ones before it.

    ``tier_deadline`` is a wall-clock instant covering *all* the solves this
    call makes, not a per-solve limit. That distinction was worth a factor of
    three: asking for three candidates ran three full-length solves, so a
    40-second budget spent two minutes before the caller saw anything.

    Returns the candidates and whether the search finished on its own terms. A
    run that stopped because the time ran out is not the same answer as one that
    stopped because no further distinct layout exists, and the caller has to be
    able to tell them apart -- reporting a timeout as "no layout satisfies this
    brief" sends the client off rewriting a brief that was fine.
    """
    candidates: list[LayoutCandidate] = []
    prior_centroids2: list[dict[str, tuple[int, int]]] = []
    exhausted = True

    for index in range(max_candidates):
        remaining = tier_deadline - monotonic()
        if remaining <= 0.05:
            exhausted = False
            break
        # The first solution is the one that matters; the extras exist only to
        # give the ranking something to choose between, and a brief with no
        # second answer is a normal outcome. So the first solve takes most of
        # the tier's time and the rest divide what it leaves -- rather than an
        # even split, which would hand two thirds of an expensive tier to
        # candidates nobody will see.
        share = (
            remaining * _FIRST_SOLVE_SHARE
            if index == 0 and max_candidates > 1
            else remaining / (max_candidates - index)
        )
        slice_seconds = max(0.05, min(remaining, share))

        _add_diversity_constraints(model, room_vars, prior_centroids2)

        solver = cp_model.CpSolver()
        solver.parameters.num_workers = 1
        solver.parameters.max_time_in_seconds = float(slice_seconds)
        status = solver.Solve(model)

        if status not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
            exhausted = status == cp_model.INFEASIBLE
            break

        candidates.append(
            _extract_solution_candidate(
                solver,
                room_vars,
                plot_width_ft=plot_width_ft,
                plot_depth_ft=plot_depth_ft,
                resolution_ft=resolution_ft,
                objective_score=float(solver.ObjectiveValue()),
                optimality_proven=status == cp_model.OPTIMAL,
            )
        )
        prior_centroids2.append(_capture_centroids2_solution(solver, model, room_vars))

    return candidates, exhausted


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
            # Carried through from the request, not defaulted here.
            # ``_expand_room_requests`` has read both off the brief and they were
            # being dropped at this boundary, which quietly disabled two whole
            # features: every room fell back to its room-type default area no
            # matter what the client asked for, and every room read as
            # "must_have", so nothing was ever compressed nice-to-have-first.
            "target_area_sqft": room_data.get("target_area_sqft"),
            "priority": room_data.get("priority", "must_have"),
            "_resolution_ft": resolution_ft,
            "_plot_width_units": plot_width_units,
            "_plot_depth_units": plot_depth_units,
        }

    cutout_x, cutout_y = _add_cutout_obstacles(model, solver_input.requirement_spec, resolution_ft)
    x_intervals.extend(cutout_x)
    y_intervals.extend(cutout_y)

    if len(x_intervals) > 1 and len(y_intervals) > 1:
        model.AddNoOverlap2D(x_intervals, y_intervals)

    return model, room_vars