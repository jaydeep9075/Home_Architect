"""Vaastu scoring -- the single implementation of the room-zone penalty rules.

Every Vaastu number this product shows a customer, and every Vaastu term the
CP-SAT objective minimises, comes from the functions in this module. That is
the whole point of it existing.

The solver has to express the penalty as integer/linear terms over reified zone
indicators, so ``app.solver.layout_solver`` keeps a thin adapter that wires
:func:`zone_penalty_table` into ``OnlyEnforceIf`` constraints. But the adapter
computes nothing: which zones are ideal, what a forbidden placement costs, and
which rooms are skipped entirely are decided *here*, once. A customer-facing
report therefore cannot drift away from the objective the solver actually
optimised, because there is no second copy of the rules to drift.

Zone geometry is the other half of that guarantee. :func:`zone_for_centroid`
reproduces, in floating point, exactly the banding that
``compute_zone_indicators`` builds in integer grid units -- see the docstring
of that function for the algebra -- so a placed room lands in the same one of
the nine zones whichever side of the fence you ask from.

No Vaastu knowledge is hardcoded here. Zones, weights, severities and remedies
all come from the knowledge base loaded by ``app.kb.vaastu_loader``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.solver.models import LayoutCandidate, RoomPlacement

__all__ = [
    "ZONE_ORDER",
    "ZoneStatus",
    "ScoredRoomRule",
    "RoomVaastuResult",
    "LayoutVaastuResult",
    "normalize_room_type",
    "zone_for_centroid",
    "zone_for_placement",
    "resolve_room_rule",
    "zone_penalty_table",
    "compute_room_vaastu_score",
    "compute_layout_vaastu_score",
]


#: The nine zones, in reading order of the 3x3 compass grid. The solver builds
#: one boolean indicator per room per entry of this tuple.
ZONE_ORDER: tuple[str, ...] = (
    "northwest",
    "north",
    "northeast",
    "west",
    "center",
    "east",
    "southwest",
    "south",
    "southeast",
)

#: Guards the band comparisons against float noise in coordinates that are
#: exact multiples of the grid resolution. Boundaries belong to the *higher*
#: band (``>=``), matching the integer comparisons in the CP-SAT model, so the
#: tolerance is applied in that direction only.
_BAND_EPSILON = 1e-9

_ZONE_BY_BAND: dict[tuple[str, str], str] = {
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


class ZoneStatus(str, Enum):
    """How a room's zone rates against its rule."""

    IDEAL = "ideal"
    ACCEPTABLE = "acceptable"
    UNLISTED = "unlisted"
    FORBIDDEN = "forbidden"
    NOT_SCORED = "not_scored"

    @property
    def is_hard_violation(self) -> bool:
        """True for a placement the knowledge base forbids outright."""
        return self is ZoneStatus.FORBIDDEN

    @property
    def is_minor_deviation(self) -> bool:
        """True for a placement that is allowed but not ideal.

        ``UNLISTED`` sits here with ``ACCEPTABLE`` because the rules charge it
        the acceptable-not-ideal severity: a zone the expert did not name is
        treated as tolerated, never as forbidden.
        """
        return self in (ZoneStatus.ACCEPTABLE, ZoneStatus.UNLISTED)


def normalize_room_type(room_type: str) -> str:
    """Canonical spelling used for every knowledge-base lookup."""
    return room_type.strip().lower()


def zone_for_centroid(
    centroid_x_ft: float,
    centroid_y_ft: float,
    plot_width_ft: float,
    plot_depth_ft: float,
) -> str:
    """The compass zone a centroid falls in, on a 3x3 grid over the plot.

    This is the float twin of the integer banding in
    ``layout_solver.compute_zone_indicators``. There, with the plot ``W`` units
    wide, the model compares ``center_x6 = 6 * centroid_units`` against ``2W``
    and ``4W``; dividing through by 6 and multiplying by the grid resolution
    leaves the scale-free comparisons below, so both sides put a room in the
    same zone -- including on an exact band boundary, which belongs to the
    higher band.
    """
    if plot_width_ft <= 0 or plot_depth_ft <= 0:
        raise ValueError("plot dimensions must be > 0 to locate a zone")

    x_ratio = 3.0 * centroid_x_ft / plot_width_ft
    if x_ratio >= 2.0 - _BAND_EPSILON:
        x_band = "east"
    elif x_ratio >= 1.0 - _BAND_EPSILON:
        x_band = "center"
    else:
        x_band = "west"

    y_ratio = 3.0 * centroid_y_ft / plot_depth_ft
    if y_ratio >= 2.0 - _BAND_EPSILON:
        y_band = "north"
    elif y_ratio >= 1.0 - _BAND_EPSILON:
        y_band = "center"
    else:
        y_band = "south"

    return _ZONE_BY_BAND[(y_band, x_band)]


def zone_for_placement(
    room_placement: RoomPlacement, plot_width_ft: float, plot_depth_ft: float
) -> str:
    """The compass zone of a placed room, taken at its centroid."""
    return zone_for_centroid(
        room_placement.x_ft + room_placement.width_ft / 2.0,
        room_placement.y_ft + room_placement.height_ft / 2.0,
        plot_width_ft,
        plot_depth_ft,
    )


@dataclass(frozen=True)
class ScoredRoomRule:
    """One room-zone rule, reduced to what scoring needs and nothing else.

    Built only by :func:`resolve_room_rule`, which returns ``None`` rather than
    a zero-cost rule when the knowledge base has nothing usable to say. That
    distinction matters: a room with no authored rule is *unscored*, and saying
    so is different from telling a customer it scored perfectly.
    """

    room_type: str
    weight: int
    severity_acceptable: int
    severity_forbidden: int
    ideal_zones: frozenset[str]
    acceptable_zones: frozenset[str]
    forbidden_zones: frozenset[str]
    remedies: tuple[tuple[str, str], ...] = ()

    @property
    def max_penalty(self) -> int:
        """The worst this rule can charge one room. Also the CP-SAT var bound."""
        return self.weight * max(self.severity_acceptable, self.severity_forbidden)

    def status_for_zone(self, zone: str) -> ZoneStatus:
        """How ``zone`` rates for this room type."""
        if zone in self.ideal_zones:
            return ZoneStatus.IDEAL
        if zone in self.forbidden_zones:
            return ZoneStatus.FORBIDDEN
        if zone in self.acceptable_zones:
            return ZoneStatus.ACCEPTABLE
        return ZoneStatus.UNLISTED

    def penalty_for_zone(self, zone: str) -> int:
        """Points this rule deducts for a room sitting in ``zone``."""
        status = self.status_for_zone(zone)
        if status is ZoneStatus.IDEAL:
            return 0
        if status is ZoneStatus.FORBIDDEN:
            return self.weight * self.severity_forbidden
        return self.weight * self.severity_acceptable

    def remedies_for(self, zone: str, status: ZoneStatus) -> tuple[str, ...]:
        """Suggestions the knowledge base prescribes for this violation.

        Remedies whose ``condition`` names the zone or the severity are
        preferred. When none of them names either -- the common case, since an
        expert usually writes one remedy per rule rather than one per zone --
        every remedy on the rule is returned, because the rule as a whole is
        the thing being violated.
        """
        if status in (ZoneStatus.IDEAL, ZoneStatus.NOT_SCORED) or not self.remedies:
            return ()
        keywords = {zone, status.value}
        if status.is_minor_deviation:
            keywords |= {"not ideal", "not_ideal", "acceptable_not_ideal"}
        matched = tuple(
            suggestion
            for condition, suggestion in self.remedies
            if any(keyword in condition.lower() for keyword in keywords)
        )
        return matched or tuple(suggestion for _, suggestion in self.remedies)


def _zone_names(zones: Any) -> frozenset[str]:
    return frozenset(
        str(zone.value if hasattr(zone, "value") else zone).lower() for zone in zones or ()
    )


def resolve_room_rule(room_type: str, vaastu_kb: Any) -> ScoredRoomRule | None:
    """The scoring rule for ``room_type``, or ``None`` when it cannot be scored.

    ``None`` comes back -- never a zero-penalty rule -- when the knowledge base
    has no entry for the room type, when the entry is an acknowledged
    placeholder awaiting expert input, or when it carries no weight/severity to
    score with. The solver skips exactly these rooms when building penalty
    terms, so both sides agree on what is and is not being scored.

    The lookup is deliberately tolerant of what ``vaastu_kb`` raises:
    :meth:`~app.kb.vaastu_loader.VaastuKnowledgeBase.get_rule` raises
    ``VaastuRuleNotFoundError`` for an unknown room type, and test doubles
    raise types of their own.
    """
    normalized = normalize_room_type(room_type)
    getter = getattr(vaastu_kb, "get_rule", None)
    if getter is None:
        return None
    try:
        rule = getter(normalized)
    except Exception:
        return None
    if rule is None or getattr(rule, "is_placeholder", False):
        return None

    weight = getattr(rule, "weight", None)
    severity = getattr(rule, "violation_severity", None)
    if weight is None or severity is None:
        return None

    return ScoredRoomRule(
        room_type=normalized,
        weight=int(weight),
        severity_acceptable=int(severity.acceptable_not_ideal),
        severity_forbidden=int(severity.forbidden),
        ideal_zones=_zone_names(getattr(rule, "ideal_zones", ())),
        acceptable_zones=_zone_names(getattr(rule, "acceptable_zones", ())),
        forbidden_zones=_zone_names(getattr(rule, "forbidden_zones", ())),
        remedies=tuple(
            (str(remedy.condition), str(remedy.suggestion))
            for remedy in getattr(rule, "remedies", ()) or ()
        ),
    )


def zone_penalty_table(rule: ScoredRoomRule) -> dict[str, int]:
    """Penalty for every one of the nine zones, keyed by zone name.

    The solver reifies this table -- one ``penalty_var == table[zone]``
    constraint per zone indicator -- and the report reads the entry for the
    zone the room actually landed in. One table, two consumers.
    """
    return {zone: rule.penalty_for_zone(zone) for zone in ZONE_ORDER}


class RoomVaastuResult(BaseModel):
    """One room's Vaastu outcome, in the terms a customer can be shown."""

    model_config = ConfigDict(frozen=True)

    room_type: str
    zone: str
    status: ZoneStatus
    points_lost: int = Field(ge=0)
    max_points: int = Field(ge=0)
    weight: int = Field(ge=0)
    ideal_zones: list[str] = Field(default_factory=list)
    acceptable_zones: list[str] = Field(default_factory=list)
    forbidden_zones: list[str] = Field(default_factory=list)
    remedies: list[str] = Field(default_factory=list)
    #: Why no rule was applied. Set only when ``status`` is ``NOT_SCORED``.
    not_scored_reason: str | None = None

    @property
    def scored(self) -> bool:
        return self.status is not ZoneStatus.NOT_SCORED


class LayoutVaastuResult(BaseModel):
    """A whole candidate's Vaastu outcome.

    ``hard_violations`` and ``minor_deviations`` are reported side by side and
    never averaged into one another: a toilet in a forbidden zone and a bedroom
    one zone off ideal are different kinds of problem, and a single blended
    number would hide which one the customer actually has.
    """

    model_config = ConfigDict(frozen=True)

    score_out_of_100: float = Field(ge=0.0, le=100.0)
    total_points_lost: int = Field(ge=0)
    max_points: int = Field(ge=0)
    rooms: list[RoomVaastuResult] = Field(default_factory=list)
    hard_violations: list[RoomVaastuResult] = Field(default_factory=list)
    minor_deviations: list[RoomVaastuResult] = Field(default_factory=list)
    unscored_rooms: list[RoomVaastuResult] = Field(default_factory=list)
    #: Rooms the Brahmasthan rule forbids from the centre that landed there
    #: anyway. The solver enforces this as a hard constraint rather than a
    #: penalty, so entries here carry no points and never move the score --
    #: a non-empty list means a layout reached the report without passing
    #: through that constraint.
    brahmasthan_violations: list[str] = Field(default_factory=list)

    @property
    def ideal_room_count(self) -> int:
        return sum(1 for room in self.rooms if room.status is ZoneStatus.IDEAL)


def compute_room_vaastu_score(
    room_placement: RoomPlacement,
    vaastu_kb: Any,
    *,
    plot_width_ft: float,
    plot_depth_ft: float,
) -> RoomVaastuResult:
    """Score one placed room against the knowledge base.

    The plot dimensions are keyword-only because they are not a property of the
    room: the same rectangle is northeast on one plot and centre on another,
    and making the caller name the plot puts that beyond forgetting.
    """
    zone = zone_for_placement(room_placement, plot_width_ft, plot_depth_ft)
    room_type = normalize_room_type(room_placement.room_type)
    rule = resolve_room_rule(room_type, vaastu_kb)

    if rule is None:
        return RoomVaastuResult(
            room_type=room_type,
            zone=zone,
            status=ZoneStatus.NOT_SCORED,
            points_lost=0,
            max_points=0,
            weight=0,
            not_scored_reason=(
                f"the Vaastu knowledge base has no authored placement rule for "
                f"{room_type!r}, so this room was left out of the score rather than "
                f"counted as compliant"
            ),
        )

    status = rule.status_for_zone(zone)
    return RoomVaastuResult(
        room_type=room_type,
        zone=zone,
        status=status,
        points_lost=rule.penalty_for_zone(zone),
        max_points=rule.max_penalty,
        weight=rule.weight,
        ideal_zones=sorted(rule.ideal_zones),
        acceptable_zones=sorted(rule.acceptable_zones),
        forbidden_zones=sorted(rule.forbidden_zones),
        remedies=list(rule.remedies_for(zone, status)),
    )


def _brahmasthan_violations(
    vaastu_kb: Any, results: list[RoomVaastuResult]
) -> list[str]:
    brahmasthan = getattr(vaastu_kb, "brahmasthan", None)
    if brahmasthan is None or getattr(brahmasthan, "is_placeholder", False):
        return []
    forbidden = {
        normalize_room_type(str(occupant))
        for occupant in getattr(brahmasthan, "forbidden_occupants", ()) or ()
    }
    if not forbidden:
        return []
    return sorted(
        {
            result.room_type
            for result in results
            if result.zone == "center" and result.room_type in forbidden
        }
    )


def compute_layout_vaastu_score(
    candidate: LayoutCandidate, vaastu_kb: Any
) -> LayoutVaastuResult:
    """Aggregate every room's Vaastu outcome into one score out of 100.

    The score is the share of available points the layout kept:
    ``100 * (max_points - points_lost) / max_points``, where a room's available
    points are the worst its own rule could charge it. Rooms with no authored
    rule add to neither side, so an unauthored knowledge base narrows the
    score's coverage -- reported in ``unscored_rooms`` -- without silently
    inflating or deflating the number itself.

    ``total_points_lost`` is the same integer the CP-SAT objective minimises as
    its Vaastu term, which ``tests/test_scoring_solver_parity.py`` pins down.
    """
    results = [
        compute_room_vaastu_score(
            room,
            vaastu_kb,
            plot_width_ft=candidate.plot_width_ft,
            plot_depth_ft=candidate.plot_depth_ft,
        )
        for room in candidate.rooms
    ]

    total_points_lost = sum(result.points_lost for result in results)
    max_points = sum(result.max_points for result in results)
    score = 100.0 if max_points == 0 else 100.0 * (max_points - total_points_lost) / max_points

    return LayoutVaastuResult(
        score_out_of_100=round(score, 2),
        total_points_lost=total_points_lost,
        max_points=max_points,
        rooms=results,
        hard_violations=[r for r in results if r.status.is_hard_violation],
        minor_deviations=[
            r for r in results if r.status.is_minor_deviation and r.points_lost > 0
        ],
        unscored_rooms=[r for r in results if r.status is ZoneStatus.NOT_SCORED],
        brahmasthan_violations=_brahmasthan_violations(vaastu_kb, results),
    )
