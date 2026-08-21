"""Re-validation of a hand-edited layout against the solver's hard constraints.

A manual edit arriving from the Phase 7a canvas is geometry that no solver ever
checked. It gets the same hard constraints the CP-SAT model was required to
satisfy, re-derived here with Shapely exactly as ``tests/test_solver_*.py``
derive them from a solution:

* every room inside the plot boundary
* no two rooms overlapping
* every room at or above its minimum area and width from the standards KB
* every room edge-adjacent to at least one other room (circulation)

The checks mirror **what the solver was asked to enforce**, deliberately and not
what Phase 5 later reports. Two places where those differ:

* the solver constrains the ``width`` axis against ``min_width_m``;
  :func:`app.scoring.code_validator.validate_layout_against_code` applies the
  stricter narrowest-side reading. The stricter one stays a *reported*
  compliance verdict, because enforcing it here would reject an edit for a
  violation the generated layout already carried.
* tolerances are one grid cell wide. The layout being edited was snapped to that
  grid, and ``ft_to_units`` rounds to nearest, so a solver-produced room can sit
  a fraction of a cell under a minimum. Rejecting an edit for the solver's
  rounding would be a bug, not a safeguard.

A room whose standard is not transcribed in the knowledge base is *not* silently
passed: it is named in :attr:`EditValidationResult.unchecked`, which the API
returns alongside the accepted edit, so "we could not check this" never reads as
"this is fine".
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from shapely.geometry import Polygon, box

from app.solver.layout_solver import HALL_ROOM_TYPES
from app.solver.models import LayoutCandidate, RoomPlacement

__all__ = [
    "EditValidationResult",
    "HardConstraintViolation",
    "validate_edited_layout",
]

SQFT_PER_SQM = 10.7639
FEET_PER_METER = 3.28084

#: Areas smaller than this are treated as "not overlapping" -- float noise from
#: coordinates that came back through JSON, not a real intersection.
_OVERLAP_EPSILON_SQFT = 1e-9


@dataclass(frozen=True)
class HardConstraintViolation:
    """One hard constraint the edited layout no longer satisfies."""

    constraint: str
    message: str
    room_type: str | None = None
    room_index: int | None = None
    required: float | None = None
    actual: float | None = None
    unit: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "constraint": self.constraint,
            "message": self.message,
            "room_type": self.room_type,
            "room_index": self.room_index,
            "required": self.required,
            "actual": self.actual,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class EditValidationResult:
    """The verdict on one edited layout."""

    violations: tuple[HardConstraintViolation, ...] = ()
    unchecked: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when no hard constraint is violated."""
        return not self.violations


def _room_polygon(room: RoomPlacement) -> Polygon:
    return box(
        room.x_ft,
        room.y_ft,
        room.x_ft + room.width_ft,
        room.y_ft + room.height_ft,
    )


def _shared_wall_length_ft(first: Polygon, second: Polygon) -> float:
    """Length of wall the two rooms share. Corner contact measures zero."""
    return float(first.boundary.intersection(second.boundary).length)


def _program_violations(
    rooms: Sequence[RoomPlacement], expected_room_types: Sequence[str] | None
) -> list[HardConstraintViolation]:
    """The edit must be the same rooms, in the same order, moved.

    Order matters as much as membership: every edit is logged against the room
    it changed, and a reordered list would attribute one room's move to another
    in the corpus without any of the geometry checks noticing.
    """
    if expected_room_types is None:
        return []
    actual = [room.room_type for room in rooms]
    expected = list(expected_room_types)
    if actual == expected:
        return []

    if Counter(actual) == Counter(expected):
        return [
            HardConstraintViolation(
                constraint="program",
                message=(
                    "the edited room list holds the right rooms in a different order. "
                    "Send them in the order /generate returned them, so each change is "
                    "recorded against the room that actually moved"
                ),
            )
        ]

    added = sorted((Counter(actual) - Counter(expected)).elements())
    removed = sorted((Counter(expected) - Counter(actual)).elements())
    detail: list[str] = []
    if added:
        detail.append(f"added {', '.join(added)}")
    if removed:
        detail.append(f"removed {', '.join(removed)}")
    return [
        HardConstraintViolation(
            constraint="program",
            message=(
                "the edit changes the room programme rather than repositioning it "
                f"({'; '.join(detail)}). Rooms can be moved and resized, but adding or "
                "dropping one changes the requirement the layout was solved against, so "
                "it has to go back through /generate"
            ),
        )
    ]


def _geometry_violations(
    candidate: LayoutCandidate, polygons: list[Polygon], tolerance_ft: float
) -> list[HardConstraintViolation]:
    violations: list[HardConstraintViolation] = []
    plot = box(0.0, 0.0, candidate.plot_width_ft, candidate.plot_depth_ft)

    for index, room in enumerate(candidate.rooms):
        if room.width_ft <= 0.0 or room.height_ft <= 0.0:
            violations.append(
                HardConstraintViolation(
                    constraint="boundary",
                    message=(
                        f"{room.room_type} has a non-positive dimension "
                        f"({room.width_ft:.2f} ft x {room.height_ft:.2f} ft); a room must "
                        f"enclose area"
                    ),
                    room_type=room.room_type,
                    room_index=index,
                )
            )
            continue

        if not plot.buffer(tolerance_ft).covers(polygons[index]):
            violations.append(
                HardConstraintViolation(
                    constraint="boundary",
                    message=(
                        f"{room.room_type} extends outside the plot: it occupies "
                        f"({room.x_ft:.2f}, {room.y_ft:.2f}) to "
                        f"({room.x_ft + room.width_ft:.2f}, "
                        f"{room.y_ft + room.height_ft:.2f}) ft on a "
                        f"{candidate.plot_width_ft:.2f} x {candidate.plot_depth_ft:.2f} ft plot"
                    ),
                    room_type=room.room_type,
                    room_index=index,
                )
            )

    for first in range(len(polygons)):
        for second in range(first + 1, len(polygons)):
            overlap = polygons[first].intersection(polygons[second]).area
            if overlap > _OVERLAP_EPSILON_SQFT:
                room_a = candidate.rooms[first]
                room_b = candidate.rooms[second]
                violations.append(
                    HardConstraintViolation(
                        constraint="overlap",
                        message=(
                            f"{room_a.room_type} (room {first}) and {room_b.room_type} "
                            f"(room {second}) overlap by {overlap:.2f} sqft; rooms may share "
                            f"a wall but not floor area"
                        ),
                        room_type=room_a.room_type,
                        room_index=first,
                        required=0.0,
                        actual=round(overlap, 4),
                        unit="sqft",
                    )
                )

    return violations


def _minimum_size_violations(
    candidate: LayoutCandidate,
    standards_kb: Any,
    city: str | None,
    tolerance_ft: float,
) -> tuple[list[HardConstraintViolation], list[str]]:
    violations: list[HardConstraintViolation] = []
    unchecked: list[str] = []
    area_tolerance_sqft = tolerance_ft * tolerance_ft

    for index, room in enumerate(candidate.rooms):
        try:
            resolved = standards_kb.resolve_room_minimums(room.room_type, city=city)
        except Exception as exc:  # noqa: BLE001 - loader raises its own error hierarchy
            unchecked.append(f"{room.room_type}[{index}]: minimum size not checked ({exc})")
            continue

        if getattr(resolved, "is_not_applicable", False):
            continue

        try:
            min_area_sqft = float(resolved.value("min_area_sqm")) * SQFT_PER_SQM
        except Exception as exc:  # noqa: BLE001
            unchecked.append(f"{room.room_type}[{index}]: minimum area not checked ({exc})")
        else:
            actual_sqft = room.width_ft * room.height_ft
            if actual_sqft < min_area_sqft - area_tolerance_sqft:
                violations.append(
                    HardConstraintViolation(
                        constraint="min_area",
                        message=(
                            f"{room.room_type} is {actual_sqft:.2f} sqft after the edit, "
                            f"below the {min_area_sqft:.2f} sqft minimum the standards "
                            f"knowledge base requires for it"
                        ),
                        room_type=room.room_type,
                        room_index=index,
                        required=round(min_area_sqft, 2),
                        actual=round(actual_sqft, 2),
                        unit="sqft",
                    )
                )

        try:
            min_width_ft = float(resolved.value("min_width_m")) * FEET_PER_METER
        except Exception as exc:  # noqa: BLE001
            unchecked.append(f"{room.room_type}[{index}]: minimum width not checked ({exc})")
        else:
            if room.width_ft < min_width_ft - tolerance_ft:
                violations.append(
                    HardConstraintViolation(
                        constraint="min_width",
                        message=(
                            f"{room.room_type} is {room.width_ft:.2f} ft wide after the "
                            f"edit, below the {min_width_ft:.2f} ft minimum the standards "
                            f"knowledge base requires for it"
                        ),
                        room_type=room.room_type,
                        room_index=index,
                        required=round(min_width_ft, 2),
                        actual=round(room.width_ft, 2),
                        unit="ft",
                    )
                )

    return violations, unchecked


def _circulation_violations(
    candidate: LayoutCandidate, polygons: list[Polygon], min_shared_wall_ft: float
) -> list[HardConstraintViolation]:
    if len(candidate.rooms) < 2:
        return []

    violations: list[HardConstraintViolation] = []
    for index, room in enumerate(candidate.rooms):
        if room.room_type.strip().lower() in HALL_ROOM_TYPES:
            continue
        reachable = any(
            _shared_wall_length_ft(polygons[index], polygons[other])
            >= min_shared_wall_ft - 1e-9
            for other in range(len(polygons))
            if other != index
        )
        if not reachable:
            violations.append(
                HardConstraintViolation(
                    constraint="circulation",
                    message=(
                        f"{room.room_type} no longer shares a wall of at least "
                        f"{min_shared_wall_ft:.2f} ft with any other room, so there is "
                        f"nowhere to put a door into it"
                    ),
                    room_type=room.room_type,
                    room_index=index,
                    required=round(min_shared_wall_ft, 2),
                    unit="ft",
                )
            )
    return violations


def validate_edited_layout(
    candidate: LayoutCandidate,
    standards_kb: Any,
    *,
    city: str | None = None,
    expected_room_types: Sequence[str] | None = None,
    grid_resolution_ft: float = 0.5,
) -> EditValidationResult:
    """Check an edited layout against every hard constraint the solver enforced.

    ``expected_room_types`` is the room-type sequence of the layout being edited.
    Passing it turns "the editor sent a different set of rooms" into a rejection
    instead of a silently re-scored different building.
    """
    if grid_resolution_ft <= 0:
        raise ValueError("grid_resolution_ft must be > 0")

    polygons = [_room_polygon(room) for room in candidate.rooms]

    violations = _program_violations(candidate.rooms, expected_room_types)
    violations += _geometry_violations(candidate, polygons, grid_resolution_ft)
    size_violations, unchecked = _minimum_size_violations(
        candidate, standards_kb, city, grid_resolution_ft
    )
    violations += size_violations
    violations += _circulation_violations(candidate, polygons, grid_resolution_ft)

    return EditValidationResult(violations=tuple(violations), unchecked=tuple(unchecked))
