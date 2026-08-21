"""Brief -> structured requirements.

Prompts the LLM to extract rooms, counts, adjacencies, orientation and plot
facts from natural-language input, then validates the result against
``app.models``. Invalid or low-confidence extractions are rejected and
surfaced to the user for confirmation -- never guessed downstream.
"""

from __future__ import annotations

from typing import Any

from app.models import ClarificationNeeded, RequirementSpec

# Key is max-plot-area threshold in sqft (inclusive); value is default room mix.
ROOM_DEFAULTS_BY_PLOT_SIZE: dict[float, list[dict[str, Any]]] = {
	1500.0: [
		{"room_type": "bedroom", "count": 2},
		{"room_type": "kitchen", "count": 1},
		{"room_type": "toilet", "count": 2},
		{"room_type": "hall", "count": 1},
	],
	3000.0: [
		{"room_type": "bedroom", "count": 3},
		{"room_type": "kitchen", "count": 1},
		{"room_type": "toilet", "count": 3},
		{"room_type": "hall", "count": 1},
		{"room_type": "dining", "count": 1},
	],
}


def _to_float(value: Any) -> float | None:
	if value is None:
		return None
	if isinstance(value, (int, float)):
		return float(value)
	if isinstance(value, str):
		cleaned = value.strip()
		if cleaned == "":
			return None
		try:
			return float(cleaned)
		except ValueError:
			return None
	return None


def _to_bool(value: Any, default: bool = False) -> bool:
	if isinstance(value, bool):
		return value
	if isinstance(value, str):
		lowered = value.strip().lower()
		if lowered in {"true", "1", "yes", "y"}:
			return True
		if lowered in {"false", "0", "no", "n"}:
			return False
	return default


def _coerce_plot(raw_extraction: dict[str, Any]) -> dict[str, Any]:
	nested_plot = raw_extraction.get("plot")
	plot_data = nested_plot if isinstance(nested_plot, dict) else {}

	return {
		"width_ft": _to_float(plot_data.get("width_ft", raw_extraction.get("width_ft"))),
		"depth_ft": _to_float(plot_data.get("depth_ft", raw_extraction.get("depth_ft"))),
		"total_area_sqft": _to_float(
			plot_data.get("total_area_sqft", raw_extraction.get("total_area_sqft"))
		),
		"shape": plot_data.get("shape", raw_extraction.get("shape", "rectangle")),
		"facing_direction": plot_data.get(
			"facing_direction", raw_extraction.get("facing_direction")
		),
		"corner_plot": _to_bool(
			plot_data.get("corner_plot", raw_extraction.get("corner_plot", False))
		),
		"secondary_facing_direction": plot_data.get(
			"secondary_facing_direction",
			raw_extraction.get("secondary_facing_direction"),
		),
	}


def _area_mismatch_ratio(dims_area: float, total_area_sqft: float) -> float:
	if total_area_sqft <= 0:
		return 1.0
	return abs(dims_area - total_area_sqft) / total_area_sqft


def _default_rooms_for_plot_area(plot_area_sqft: float) -> list[dict[str, Any]]:
	if not ROOM_DEFAULTS_BY_PLOT_SIZE:
		return []

	for max_area_sqft in sorted(ROOM_DEFAULTS_BY_PLOT_SIZE):
		if plot_area_sqft <= max_area_sqft:
			return [dict(item) for item in ROOM_DEFAULTS_BY_PLOT_SIZE[max_area_sqft]]

	largest_bucket = max(ROOM_DEFAULTS_BY_PLOT_SIZE)
	return [dict(item) for item in ROOM_DEFAULTS_BY_PLOT_SIZE[largest_bucket]]


def _bhk_label(rooms: list[dict[str, Any]]) -> str:
	bedrooms = 0
	for room in rooms:
		room_type = str(room.get("room_type", "")).strip().lower()
		if room_type == "bedroom":
			bedrooms += int(_to_float(room.get("count")) or 1)
	return f"{bedrooms}BHK" if bedrooms > 0 else "standard"


def apply_field_tiers(raw_extraction: dict[str, Any]) -> RequirementSpec | ClarificationNeeded:
	"""Apply tiered requirement checks/defaults to raw extracted data."""

	plot = _coerce_plot(raw_extraction)
	width_ft = plot["width_ft"]
	depth_ft = plot["depth_ft"]
	total_area_sqft = plot["total_area_sqft"]

	has_dims = width_ft is not None and depth_ft is not None
	has_total = total_area_sqft is not None

	if not has_dims and not has_total:
		return ClarificationNeeded(
			questions=[
				(
					"Please provide plot size as width_ft + depth_ft or total_area_sqft so "
					"layout generation can proceed."
				)
			]
		)

	if has_dims and has_total:
		dims_area = float(width_ft) * float(depth_ft)
		mismatch = _area_mismatch_ratio(dims_area=dims_area, total_area_sqft=float(total_area_sqft))
		if mismatch > 0.15:
			return ClarificationNeeded(
				questions=[
					(
						"width_ft x depth_ft and total_area_sqft differ by more than 15%. "
						"Please confirm which plot size value is correct."
					)
				]
			)

	assumptions_raw = raw_extraction.get("assumptions_made", [])
	assumptions_made = [str(item) for item in assumptions_raw] if isinstance(assumptions_raw, list) else []

	facing_direction = plot.get("facing_direction")
	if not isinstance(facing_direction, str) or facing_direction.strip() == "":
		assumptions_made.append(
			"facing direction not specified, generating for the 2-3 most common facing assumptions"
		)
		plot["facing_direction"] = None

	rooms_raw = raw_extraction.get("rooms", [])
	rooms: list[dict[str, Any]]
	if isinstance(rooms_raw, list):
		rooms = [item for item in rooms_raw if isinstance(item, dict)]
	else:
		rooms = []

	if not rooms:
		if has_total:
			plot_area_sqft = float(total_area_sqft)
		else:
			plot_area_sqft = float(width_ft) * float(depth_ft)

		rooms = _default_rooms_for_plot_area(plot_area_sqft)
		assumptions_made.append(
			f"no room list given - assumed {_bhk_label(rooms)} layout based on plot size"
		)

	payload = {
		"plot": plot,
		"rooms": rooms,
		"floors": raw_extraction.get("floors", 1),
		"notes": raw_extraction.get("notes", ""),
		"assumptions_made": assumptions_made,
	}
	return RequirementSpec.model_validate(payload)
