"""The buildable envelope: plot minus the setbacks the standards KB resolves.

Before this module existed the solver treated the whole plot as buildable, which
is wrong in a way that shows up at sanction rather than on screen: a plan drawn
to the plot line has no front yard, no rear open space, and no side clearance,
and no municipality will pass it.

Orientation convention, shared with :mod:`app.scoring.vaastu_scorer`: the origin
is the plot's south-west corner, ``+x`` runs east and ``+y`` runs north. The
*front* setback is taken on the side the plot faces -- a north-facing plot has
its road to the north, so its front setback comes off the high-``y`` edge.
Diagonal facings (NE, SE, ...) apply the front setback to both contributing
edges, because a corner plot addresses both streets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEET_PER_METRE = 3.28084
SQM_PER_SQFT = 0.092903

#: Which plot edges the *front* setback applies to, per facing direction.
_FRONT_EDGES: dict[str, tuple[str, ...]] = {
    "N": ("north",),
    "S": ("south",),
    "E": ("east",),
    "W": ("west",),
    "NE": ("north", "east"),
    "NW": ("north", "west"),
    "SE": ("south", "east"),
    "SW": ("south", "west"),
}

#: The edge directly opposite each edge, which is where *rear* setback lands.
_OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


@dataclass(frozen=True)
class BuildingEnvelope:
    """The rectangle a building may occupy, in feet, in plot coordinates.

    ``provenance_note`` is carried rather than dropped because a setback that
    came from a national fallback and one that came from a transcribed city DCR
    look identical as numbers and are worlds apart as commitments.
    """

    x0_ft: float
    y0_ft: float
    x1_ft: float
    y1_ft: float
    setbacks_ft: dict[str, float]
    provenance_tier: str
    provenance_note: str
    source: str
    authority: str | None
    relaxed: bool = False
    relaxation_note: str | None = None

    @property
    def width_ft(self) -> float:
        return self.x1_ft - self.x0_ft

    @property
    def depth_ft(self) -> float:
        return self.y1_ft - self.y0_ft

    @property
    def area_sqft(self) -> float:
        return max(0.0, self.width_ft) * max(0.0, self.depth_ft)

    def as_dict(self) -> dict[str, Any]:
        return {
            "x0_ft": round(self.x0_ft, 3),
            "y0_ft": round(self.y0_ft, 3),
            "x1_ft": round(self.x1_ft, 3),
            "y1_ft": round(self.y1_ft, 3),
            "width_ft": round(self.width_ft, 3),
            "depth_ft": round(self.depth_ft, 3),
            "area_sqft": round(self.area_sqft, 2),
            "setbacks_ft": {edge: round(value, 3) for edge, value in self.setbacks_ft.items()},
            "provenance_tier": self.provenance_tier,
            "provenance_note": self.provenance_note,
            "source": self.source,
            "authority": self.authority,
            "relaxed": self.relaxed,
            "relaxation_note": self.relaxation_note,
        }


class SetbackUnavailable(RuntimeError):
    """Raised when no setback band covers the plot and none may be guessed."""


def _edge_setbacks(
    facing: str | None,
    *,
    front_ft: float,
    rear_ft: float,
    side_left_ft: float,
    side_right_ft: float,
) -> dict[str, float]:
    """Map front/rear/left/right onto north/south/east/west for this facing.

    With no stated facing the plot is treated as north-facing. That is a
    documented assumption rather than a silent one: it travels out in
    ``assumptions_made`` so the client sees which way the drawing thinks the
    road runs, and can correct it in one word.
    """
    front_edges = _FRONT_EDGES.get((facing or "N").upper(), ("north",))
    rear_edges = tuple(_OPPOSITE[edge] for edge in front_edges)

    setbacks = {edge: None for edge in ("north", "south", "east", "west")}
    for edge in front_edges:
        setbacks[edge] = front_ft
    for edge in rear_edges:
        # A diagonal facing can make one edge both a front and a rear (NE has
        # fronts north+east, rears south+west -- disjoint, fine). Where they do
        # collide the larger requirement governs, never the smaller.
        setbacks[edge] = rear_ft if setbacks[edge] is None else max(setbacks[edge], rear_ft)

    remaining = [edge for edge, value in setbacks.items() if value is None]
    for edge, value in zip(sorted(remaining), (side_left_ft, side_right_ft), strict=False):
        setbacks[edge] = value
    for edge in setbacks:
        if setbacks[edge] is None:
            setbacks[edge] = min(side_left_ft, side_right_ft)

    return {edge: float(value) for edge, value in setbacks.items()}


def resolve_envelope(
    *,
    plot_width_ft: float,
    plot_depth_ft: float,
    facing_direction: str | None,
    standards_kb: Any,
    city: str | None = None,
    min_buildable_ft: float = 8.0,
) -> BuildingEnvelope:
    """Plot dimensions plus the KB's setbacks -> the rectangle we may build in.

    If the resolved setbacks would leave a strip narrower than
    ``min_buildable_ft`` in either direction, they are scaled back
    proportionally and the envelope is flagged ``relaxed``. That is not the
    solver quietly ignoring the code -- an envelope of nine inches is not a
    buildable plot and returning one only produces an INFEASIBLE further down
    with no explanation. The relaxation is recorded, reported to the client as a
    blocker to check against the local DCR, and never presented as compliant.
    """
    if plot_width_ft <= 0 or plot_depth_ft <= 0:
        raise ValueError("plot dimensions must be positive to resolve an envelope")

    plot_area_sqm = plot_width_ft * plot_depth_ft * SQM_PER_SQFT
    resolved = standards_kb.resolve_setback(plot_area_sqm, city=city)

    front_ft = float(resolved.value("front_m")) * FEET_PER_METRE
    rear_ft = float(resolved.value("rear_m")) * FEET_PER_METRE
    left_ft = float(resolved.value("side_left_m")) * FEET_PER_METRE
    right_ft = float(resolved.value("side_right_m")) * FEET_PER_METRE

    setbacks = _edge_setbacks(
        facing_direction,
        front_ft=front_ft,
        rear_ft=rear_ft,
        side_left_ft=left_ft,
        side_right_ft=right_ft,
    )

    relaxed = False
    relaxation_note: str | None = None

    def _fit(span_ft: float, low: float, high: float) -> tuple[float, float, bool]:
        if span_ft - low - high >= min_buildable_ft:
            return low, high, False
        demanded = low + high
        allowed = max(0.0, span_ft - min_buildable_ft)
        if demanded <= 0:
            return low, high, False
        scale = allowed / demanded
        return low * scale, high * scale, True

    south, north, shrank_y = _fit(plot_depth_ft, setbacks["south"], setbacks["north"])
    west, east, shrank_x = _fit(plot_width_ft, setbacks["west"], setbacks["east"])
    if shrank_y or shrank_x:
        relaxed = True
        relaxation_note = (
            f"the resolved setbacks leave less than {min_buildable_ft:g} ft buildable in "
            f"at least one direction on this {plot_width_ft:g} x {plot_depth_ft:g} ft plot, "
            f"so they have been scaled back proportionally to produce a drawing. The plan "
            f"below does NOT meet the setbacks the knowledge base resolved and must be "
            f"checked against the local development control regulations before it is used."
        )
        setbacks = {"south": south, "north": north, "west": west, "east": east}

    return BuildingEnvelope(
        x0_ft=setbacks["west"],
        y0_ft=setbacks["south"],
        x1_ft=plot_width_ft - setbacks["east"],
        y1_ft=plot_depth_ft - setbacks["north"],
        setbacks_ft=setbacks,
        provenance_tier=resolved.tier.value,
        provenance_note=resolved.provenance.note,
        source=resolved.provenance.source,
        authority=resolved.provenance.authority,
        relaxed=relaxed,
        relaxation_note=relaxation_note,
    )
