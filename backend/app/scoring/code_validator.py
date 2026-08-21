"""Building-code validation: strict pass/fail, never a percentage.

Vaastu is graded; the building code is not. A room either meets the minimum
area the code prescribes or it does not, and a plan that is 94% compliant is
simply non-compliant. So every check here answers ``True``/``False`` and the
layout-level verdict is the conjunction of all of them. Nothing in this module
returns a score, and nothing averages a failure away against a pass.

There is a third answer, and it is not a soft failure: ``NOT_EVALUATED``. The
standards knowledge base ships almost entirely unauthored on purpose -- the
loader raises rather than let an un-transcribed clause reach the solver as a
guessed number. A check against a clause nobody has transcribed cannot honestly
be called a pass, so it is reported as un-evaluated, listed by name, and it
stops :attr:`LayoutCodeResult.passed` from being ``True``. "We have not checked
this" and "this is fine" must never look the same to a customer.

Resolution order is the knowledge base's own: city override -> national
fallback -> raise. This module never supplies a default of its own.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.kb.standards_loader import StandardsKBError
from app.solver.models import LayoutCandidate, RoomPlacement

__all__ = [
    "CheckStatus",
    "RuleCheck",
    "RoomCodeResult",
    "LayoutCodeResult",
    "validate_layout_against_code",
]

SQFT_PER_SQM = 10.7639
FEET_PER_METER = 3.28084

#: Room geometry arrives on a fixed grid (0.5 ft by default), so a room sized
#: exactly to the minimum can land a floating-point hair under it. This is a
#: float-noise allowance only -- at 1e-6 m it is roughly a thousandth of a
#: millimetre, far too small to pass a room that is actually undersized.
_DIMENSION_TOLERANCE_M = 1e-6
_AREA_TOLERANCE_SQM = 1e-6
_BOUNDARY_TOLERANCE_FT = 1e-6


class CheckStatus(str, Enum):
    """The outcome of one rule applied to one room."""

    PASS = "pass"
    FAIL = "fail"
    #: The code deliberately prescribes nothing here. An answer, not a gap.
    NOT_APPLICABLE = "not_applicable"
    #: Nobody has transcribed the clause, or it cannot be decided from the
    #: layout alone. Not a pass and not a failure -- an absence of evidence.
    NOT_EVALUATED = "not_evaluated"


class RuleCheck(BaseModel):
    """One code rule, applied to one room, with the number it turned on."""

    model_config = ConfigDict(frozen=True)

    room_type: str
    #: Index of the room within ``candidate.rooms``, so two bedrooms are
    #: distinguishable in the report without carrying their geometry.
    room_index: int = Field(ge=0)
    rule: str
    status: CheckStatus
    required: float | None = None
    actual: float | None = None
    unit: str | None = None
    message: str
    #: Provenance tier of the standard used, from the standards KB
    #: (``city_override`` / ``national_fallback`` / ``unverified``).
    provenance_tier: str | None = None
    provenance_note: str | None = None

    @property
    def passed(self) -> bool | None:
        """``True``/``False`` for a decided check, ``None`` when undecidable.

        ``NOT_APPLICABLE`` is ``True``: the code prescribing nothing is a rule
        satisfied, not a rule skipped.
        """
        if self.status is CheckStatus.PASS or self.status is CheckStatus.NOT_APPLICABLE:
            return True
        if self.status is CheckStatus.FAIL:
            return False
        return None


class RoomCodeResult(BaseModel):
    """Every code check that applied to a single room."""

    model_config = ConfigDict(frozen=True)

    room_type: str
    room_index: int = Field(ge=0)
    checks: list[RuleCheck] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True only when every check on this room came back decided and passing."""
        return all(check.passed is True for check in self.checks)

    @property
    def violations(self) -> list[RuleCheck]:
        return [check for check in self.checks if check.status is CheckStatus.FAIL]


class LayoutCodeResult(BaseModel):
    """The whole candidate's compliance verdict."""

    model_config = ConfigDict(frozen=True)

    rooms: list[RoomCodeResult] = Field(default_factory=list)
    city: str | None = None

    @property
    def checks(self) -> list[RuleCheck]:
        return [check for room in self.rooms for check in room.checks]

    @property
    def violations(self) -> list[RuleCheck]:
        """Every check that failed outright."""
        return [check for check in self.checks if check.status is CheckStatus.FAIL]

    @property
    def unevaluated(self) -> list[RuleCheck]:
        """Every check that could not be decided, with the reason on each."""
        return [check for check in self.checks if check.status is CheckStatus.NOT_EVALUATED]

    @property
    def passed(self) -> bool:
        """True only when every applicable check was evaluated and passed.

        An un-evaluated check keeps this ``False``. Compliance is a claim about
        the code, and it cannot be made on the strength of clauses that have
        never been read.
        """
        return not self.violations and not self.unevaluated


def _room_area_sqm(room: RoomPlacement) -> float:
    return (room.width_ft * room.height_ft) / SQFT_PER_SQM


def _room_clear_width_m(room: RoomPlacement) -> float:
    """The room's narrowest plan dimension, in metres.

    A minimum width is a floor on the *narrow* side: a 1.0 m x 20 m strip is
    not a legal bedroom however large its area. The solver constrains only the
    ``width`` variable, so this check can catch an over-slender room the solver
    was free to produce.
    """
    return min(room.width_ft, room.height_ft) / FEET_PER_METER


def _touches_plot_boundary(
    room: RoomPlacement, plot_width_ft: float, plot_depth_ft: float
) -> bool:
    return (
        room.x_ft <= _BOUNDARY_TOLERANCE_FT
        or room.y_ft <= _BOUNDARY_TOLERANCE_FT
        or room.x_ft + room.width_ft >= plot_width_ft - _BOUNDARY_TOLERANCE_FT
        or room.y_ft + room.height_ft >= plot_depth_ft - _BOUNDARY_TOLERANCE_FT
    )


class _ProvenanceFields(TypedDict):
    """The provenance keys every :class:`RuleCheck` carries, for ``**`` unpacking."""

    provenance_tier: str | None
    provenance_note: str | None


def _provenance_fields(resolved: Any) -> _ProvenanceFields:
    """Where the standard behind a check came from, ready to splat into it."""
    provenance = getattr(resolved, "provenance", None)
    if provenance is None:
        return {"provenance_tier": None, "provenance_note": None}
    tier = getattr(provenance, "tier", None)
    return {
        "provenance_tier": getattr(tier, "value", None) if tier is not None else None,
        "provenance_note": getattr(provenance, "note", None),
    }


def _not_evaluated(
    room: RoomPlacement, index: int, rule: str, reason: str, resolved: Any = None
) -> RuleCheck:
    return RuleCheck(
        room_type=room.room_type,
        room_index=index,
        rule=rule,
        status=CheckStatus.NOT_EVALUATED,
        message=reason,
        **_provenance_fields(resolved),
    )


def _minimum_check(
    room: RoomPlacement,
    index: int,
    rule: str,
    *,
    required: float,
    actual: float,
    unit: str,
    tolerance: float,
    resolved: Any,
    subject: str,
) -> RuleCheck:
    """A ``actual >= required`` check, rendered as pass or fail."""
    ok = actual >= required - tolerance
    return RuleCheck(
        room_type=room.room_type,
        room_index=index,
        rule=rule,
        status=CheckStatus.PASS if ok else CheckStatus.FAIL,
        required=required,
        actual=actual,
        unit=unit,
        message=(
            f"{subject} is {actual:.2f} {unit} against a required minimum of "
            f"{required:.2f} {unit}"
            + ("" if ok else " -- below the code minimum")
        ),
        **_provenance_fields(resolved),
    )


def _room_minimum_checks(
    room: RoomPlacement, index: int, standards_kb: Any, city: str | None
) -> list[RuleCheck]:
    try:
        resolved = standards_kb.resolve_room_minimums(room.room_type, city=city)
    except StandardsKBError as exc:
        return [
            _not_evaluated(room, index, "min_area", str(exc)),
            _not_evaluated(room, index, "min_width", str(exc)),
        ]

    if getattr(resolved, "is_not_applicable", False):
        reason = getattr(resolved.standard, "not_applicable_reason", None) or (
            "the code prescribes no minimum dimensions for this space"
        )
        provenance = _provenance_fields(resolved)
        return [
            RuleCheck(
                room_type=room.room_type,
                room_index=index,
                rule=rule,
                status=CheckStatus.NOT_APPLICABLE,
                message=reason,
                **provenance,
            )
            for rule in ("min_area", "min_width")
        ]

    checks: list[RuleCheck] = []
    for rule, field, actual, unit, tolerance, subject in (
        (
            "min_area",
            "min_area_sqm",
            _room_area_sqm(room),
            "sqm",
            _AREA_TOLERANCE_SQM,
            "floor area",
        ),
        (
            "min_width",
            "min_width_m",
            _room_clear_width_m(room),
            "m",
            _DIMENSION_TOLERANCE_M,
            "narrowest clear width",
        ),
    ):
        try:
            required = float(resolved.value(field))
        except StandardsKBError as exc:
            checks.append(_not_evaluated(room, index, rule, str(exc), resolved))
            continue
        checks.append(
            _minimum_check(
                room,
                index,
                rule,
                required=required,
                actual=actual,
                unit=unit,
                tolerance=tolerance,
                resolved=resolved,
                subject=subject,
            )
        )
    return checks


def _ventilation_check(
    room: RoomPlacement,
    index: int,
    standards_kb: Any,
    city: str | None,
    *,
    plot_width_ft: float,
    plot_depth_ft: float,
) -> RuleCheck:
    """Whether the room can meet its openable-area requirement at all.

    The code states ventilation as openable window area over floor area, and a
    layout has no windows in it yet -- they are scheduled in a later phase. What
    *is* decidable now is the precondition: a room required to ventilate
    naturally must have a wall on the plot boundary to put a window in. A room
    with none cannot satisfy the clause under any window schedule, so it fails
    here rather than at sanction. The required opening area is carried on the
    check as the target the window schedule must hit.
    """
    rule = "ventilation"
    try:
        resolved = standards_kb.resolve_ventilation(room.room_type, city=city)
    except StandardsKBError as exc:
        return _not_evaluated(room, index, rule, str(exc))

    if getattr(resolved, "is_not_applicable", False):
        reason = getattr(resolved.standard, "not_applicable_reason", None) or (
            "the code prescribes no ventilation requirement for this space"
        )
        return RuleCheck(
            room_type=room.room_type,
            room_index=index,
            rule=rule,
            status=CheckStatus.NOT_APPLICABLE,
            message=reason,
            **_provenance_fields(resolved),
        )

    if getattr(resolved.standard, "mechanical_ventilation_required", None) is True:
        return _not_evaluated(
            room,
            index,
            rule,
            (
                "the code requires mechanical ventilation for this room, which is "
                "specified in the services drawing and cannot be decided from the "
                "layout geometry"
            ),
            resolved,
        )

    try:
        fraction = float(resolved.value("min_openable_area_fraction"))
    except StandardsKBError as exc:
        return _not_evaluated(room, index, rule, str(exc), resolved)

    required_openable_sqm = fraction * _room_area_sqm(room)
    has_exterior_wall = _touches_plot_boundary(room, plot_width_ft, plot_depth_ft)
    return RuleCheck(
        room_type=room.room_type,
        room_index=index,
        rule=rule,
        status=CheckStatus.PASS if has_exterior_wall else CheckStatus.FAIL,
        required=required_openable_sqm,
        actual=None,
        unit="sqm openable area",
        message=(
            (
                f"the room has an external wall, so the required openable area of "
                f"{required_openable_sqm:.2f} sqm ({fraction:.0%} of its floor area) "
                f"can be provided"
            )
            if has_exterior_wall
            else (
                f"the room is fully internal, so the required openable area of "
                f"{required_openable_sqm:.2f} sqm ({fraction:.0%} of its floor area) "
                f"cannot be provided by natural ventilation"
            )
        ),
        **_provenance_fields(resolved),
    )


def _circulation_element_keys(standards_kb: Any, city: str | None) -> list[str]:
    """Every circulation element the KB knows, national plus this city's."""
    keys = set(getattr(standards_kb, "circulation", {}) or {})
    if city is not None:
        overrides = getattr(standards_kb, "city_overrides", {}) or {}
        for override in overrides.values():
            keys.update(getattr(override, "circulation", {}) or {})
    return sorted(keys)


def _element_governs(entry: Any, room_type: str) -> bool:
    return room_type in {
        str(name) for name in (getattr(entry, "applies_to_room_types", ()) or ())
    }


def _circulation_checks(
    room: RoomPlacement, index: int, standards_kb: Any, city: str | None
) -> list[RuleCheck]:
    """Clear-width checks for every circulation element governing this room.

    Circulation standards are keyed by element -- corridor, doorway, staircase
    -- rather than by room type, so an element applies to a room only where its
    ``applies_to_room_types`` says so. A room no element governs gets no check,
    which is not a gap: the code simply does not treat it as circulation.
    """
    national = getattr(standards_kb, "circulation", {}) or {}
    checks: list[RuleCheck] = []

    for element in _circulation_element_keys(standards_kb, city):
        try:
            resolved = standards_kb.resolve_circulation(element, city=city)
        except StandardsKBError as exc:
            # Only report an un-transcribed element when the entry on file says
            # it governs this room; otherwise it is none of this room's business.
            if _element_governs(national.get(element), room.room_type):
                checks.append(
                    _not_evaluated(room, index, f"circulation.{element}", str(exc))
                )
            continue

        if not _element_governs(resolved.standard, room.room_type):
            continue

        rule = f"circulation.{element}"
        if getattr(resolved, "is_not_applicable", False):
            reason = getattr(resolved.standard, "not_applicable_reason", None) or (
                f"the code prescribes no clearance for {element}"
            )
            checks.append(
                RuleCheck(
                    room_type=room.room_type,
                    room_index=index,
                    rule=rule,
                    status=CheckStatus.NOT_APPLICABLE,
                    message=reason,
                    **_provenance_fields(resolved),
                )
            )
            continue

        try:
            required = float(resolved.value("min_clear_width_m"))
        except StandardsKBError as exc:
            checks.append(_not_evaluated(room, index, rule, str(exc), resolved))
            continue

        checks.append(
            _minimum_check(
                room,
                index,
                rule,
                required=required,
                actual=_room_clear_width_m(room),
                unit="m",
                tolerance=_DIMENSION_TOLERANCE_M,
                resolved=resolved,
                subject=f"clear width as {element}",
            )
        )
    return checks


def validate_layout_against_code(
    candidate: LayoutCandidate, standards_kb: Any, city: str | None = None
) -> LayoutCodeResult:
    """Check every room of ``candidate`` against the standards knowledge base.

    Returns a pass/fail per room per rule -- minimum area, minimum clear width,
    ventilation and circulation clearances -- resolved city-first through the
    knowledge base's own fallback chain. Nothing here is scored, weighted or
    averaged: :attr:`LayoutCodeResult.passed` is the conjunction of every check.
    """
    rooms = [
        RoomCodeResult(
            room_type=room.room_type,
            room_index=index,
            checks=[
                *_room_minimum_checks(room, index, standards_kb, city),
                _ventilation_check(
                    room,
                    index,
                    standards_kb,
                    city,
                    plot_width_ft=candidate.plot_width_ft,
                    plot_depth_ft=candidate.plot_depth_ft,
                ),
                *_circulation_checks(room, index, standards_kb, city),
            ],
        )
        for index, room in enumerate(candidate.rooms)
    ]
    return LayoutCodeResult(rooms=rooms, city=city)
