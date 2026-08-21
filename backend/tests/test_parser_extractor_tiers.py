"""Tests for tiered field enforcement on extracted requirement payloads."""

from __future__ import annotations

from app.models import ClarificationNeeded, RequirementSpec
from app.parser.extractor import apply_field_tiers


def test_tier1_blocks_when_plot_size_missing() -> None:
    result = apply_field_tiers({"plot": {}, "rooms": [{"room_type": "bedroom", "count": 2}]})

    assert isinstance(result, ClarificationNeeded)
    assert "plot size" in result.questions[0].lower()


def test_tier1_blocks_when_dims_and_total_area_mismatch() -> None:
    raw = {
        "plot": {"width_ft": 20, "depth_ft": 40, "total_area_sqft": 1200},
        "rooms": [{"room_type": "bedroom", "count": 2}],
    }

    result = apply_field_tiers(raw)

    assert isinstance(result, ClarificationNeeded)
    assert "differ by more than 15%" in result.questions[0]


def test_tier2_missing_facing_adds_assumption_without_blocking() -> None:
    raw = {
        "plot": {"width_ft": 30, "depth_ft": 40},
        "rooms": [{"room_type": "bedroom", "count": 2}],
    }

    result = apply_field_tiers(raw)

    assert isinstance(result, RequirementSpec)
    assert (
        "facing direction not specified, generating for the 2-3 most common facing assumptions"
        in result.assumptions_made
    )


def test_tier3_empty_rooms_defaults_from_plot_size_and_logs_assumption() -> None:
    raw = {
        "plot": {"total_area_sqft": 1400, "facing_direction": "N"},
        "rooms": [],
    }

    result = apply_field_tiers(raw)

    assert isinstance(result, RequirementSpec)
    assert len(result.rooms) > 0
    bedroom = next(room for room in result.rooms if room.room_type == "bedroom")
    assert bedroom.count == 2
    assert "no room list given - assumed 2BHK layout based on plot size" in result.assumptions_made


def test_tier3_keeps_existing_rooms_without_defaulting() -> None:
    raw = {
        "plot": {"total_area_sqft": 2200, "facing_direction": "E"},
        "rooms": [{"room_type": "bedroom", "count": 4}],
    }

    result = apply_field_tiers(raw)

    assert isinstance(result, RequirementSpec)
    assert len(result.rooms) == 1
    assert result.rooms[0].room_type == "bedroom"
    assert result.rooms[0].count == 4
    assert all("no room list given" not in assumption for assumption in result.assumptions_made)
