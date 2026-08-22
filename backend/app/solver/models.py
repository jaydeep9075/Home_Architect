"""Pydantic models for layout solver inputs and outputs.

This module intentionally contains data models only and no solving logic.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RoomPlacement(BaseModel):
    """A room placement in a candidate layout.

    Coordinates and dimensions are always expressed in feet. The coordinate
    origin is the plot's bottom-left corner.

    ``rotation_deg`` is restricted to 0 or 90 only. Rooms are represented as
    axis-aligned rectangles (or L-shapes composed of two axis-aligned
    rectangles), with no arbitrary-angle rotation. This keeps downstream
    rendering tractable in later phases.
    """

    room_type: str
    x_ft: float
    y_ft: float
    width_ft: float
    height_ft: float
    rotation_deg: Literal[0, 90] = 0
    door_positions: list[dict] = Field(
        default_factory=list
    )  # each: {"x_ft": float, "y_ft": float, "wall": Literal["N","S","E","W"], "width_ft": float, "kind": str}
    window_positions: list[dict] = Field(
        default_factory=list
    )  # same shape as door_positions; kind == "window"


class LayoutCandidate(BaseModel):
    rooms: list[RoomPlacement]
    plot_width_ft: float
    plot_depth_ft: float
    objective_score: float | None = None
    optimality_proven: bool = True

    #: Which rung of ``layout_solver.QUALITY_TIERS`` produced this layout, and
    #: the sentence explaining what that rung gave up. Carried on the candidate
    #: rather than computed downstream because only the solver knows which
    #: constraints it had to drop to return anything at all, and a relaxed plan
    #: that does not say so is worse than no plan.
    quality_tier: str | None = None
    quality_note: str | None = None

    #: Problems the opening pass could not solve -- a room nothing can reach, a
    #: habitable room with no exterior wall. Kept on the candidate so a layout
    #: that is geometrically fine and practically unusable says so.
    opening_issues: list[str] = Field(default_factory=list)
    unreachable_rooms: list[str] = Field(default_factory=list)

    #: The buildable rectangle the rooms had to fit inside, with the setbacks
    #: and their provenance. ``None`` means no setback band was resolvable and
    #: the layout was drawn to the plot line.
    envelope: Optional[dict] = None


class SolverInput(BaseModel):
    requirement_spec: dict  # RequirementSpec kept as dict to avoid parser<->solver circular import
    grid_resolution_ft: float = (
        0.5  # CP-SAT cell size: balances practical boundary fidelity and solve speed
    )


class SolverResult(BaseModel):
    candidates: list[LayoutCandidate]
    infeasible: bool = False
    infeasibility_report: Optional[
        dict
    ] = None  # Populated only when infeasible=True; see Phase 4b IMPOSSIBLE scenario for shape
