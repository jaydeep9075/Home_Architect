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
    )  # each: {"x_ft": float, "y_ft": float, "wall": Literal["N", "S", "E", "W"]}


class LayoutCandidate(BaseModel):
    rooms: list[RoomPlacement]
    plot_width_ft: float
    plot_depth_ft: float
    objective_score: float | None = None
    optimality_proven: bool = True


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
