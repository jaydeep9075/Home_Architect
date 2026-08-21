"""Shared domain types.

Pydantic models describing the objects that flow between pipeline stages:
requirements, plot/site definitions, rooms, adjacency graphs, candidate
layouts and score reports. Deliberately free of behaviour.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class PlotSpec(BaseModel):
	"""Plot-level facts used to constrain floor-plan generation."""

	width_ft: Optional[float] = None
	depth_ft: Optional[float] = None
	total_area_sqft: Optional[float] = None
	shape: Literal["rectangle", "l_shape", "irregular"] = "rectangle"
	facing_direction: Optional[Literal["N", "S", "E", "W", "NE", "NW", "SE", "SW"]] = None
	corner_plot: bool = False
	secondary_facing_direction: Optional[Literal["N", "S", "E", "W", "NE", "NW", "SE", "SW"]] = None


class RoomRequest(BaseModel):
	"""Requested room program, count, and soft adjacency preferences."""

	room_type: str
	count: int = 1
	priority: Literal["must_have", "nice_to_have"] = "must_have"
	target_area_sqft: Optional[float] = None
	adjacency_preferences: List[str] = Field(default_factory=list)


class RequirementSpec(BaseModel):
	"""Top-level requirement payload parsed from a client brief."""

	plot: PlotSpec
	rooms: List[RoomRequest] = Field(default_factory=list)
	floors: int = 1
	notes: str = ""
	assumptions_made: List[str] = Field(default_factory=list)


class ClarificationNeeded(BaseModel):
	"""Questions returned when required brief inputs are missing."""

	questions: List[str]
