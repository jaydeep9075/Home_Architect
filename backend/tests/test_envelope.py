"""Setbacks -> the rectangle a building may occupy."""

from __future__ import annotations

from typing import Any

import pytest

from app.solver.envelope import FEET_PER_METRE, resolve_envelope


class _Band:
    def __init__(self, **values: float) -> None:
        self._values = values

    def __getattr__(self, name: str) -> float:
        return self._values[name]


class _Resolved:
    """The shape ``StandardsKnowledgeBase.resolve_setback`` returns."""

    def __init__(self, band: _Band, tier: str = "national_fallback") -> None:
        self._band = band
        self.tier = type("Tier", (), {"value": tier})()
        self.provenance = type(
            "Provenance",
            (),
            {
                "note": "a national fallback, not your municipality's rule",
                "source": "test fixture",
                "authority": "Test Authority",
            },
        )()

    def value(self, field: str) -> float:
        return getattr(self._band, field)


class _KB:
    def __init__(self, **metres: float) -> None:
        self._band = _Band(**metres)

    def resolve_setback(self, plot_area_sqm: float, city: str | None = None) -> Any:
        return _Resolved(self._band)


def _kb(front: float = 3.0, rear: float = 1.5, left: float = 1.0, right: float = 1.0) -> _KB:
    return _KB(front_m=front, rear_m=rear, side_left_m=left, side_right_m=right)


def test_a_north_facing_plot_takes_its_front_setback_off_the_north_edge() -> None:
    """The origin is the south-west corner and +y runs north.

    A north-facing plot has its road to the north, so the front setback -- the
    largest one -- comes off the high-y edge and the front yard is drawn there.
    """
    envelope = resolve_envelope(
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        facing_direction="N",
        standards_kb=_kb(front=3.0, rear=1.5),
    )

    assert envelope.setbacks_ft["north"] == pytest.approx(3.0 * FEET_PER_METRE)
    assert envelope.setbacks_ft["south"] == pytest.approx(1.5 * FEET_PER_METRE)
    assert envelope.y1_ft == pytest.approx(40.0 - 3.0 * FEET_PER_METRE)
    assert envelope.y0_ft == pytest.approx(1.5 * FEET_PER_METRE)


def test_a_south_facing_plot_mirrors_it() -> None:
    envelope = resolve_envelope(
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        facing_direction="S",
        standards_kb=_kb(front=3.0, rear=1.5),
    )
    assert envelope.setbacks_ft["south"] == pytest.approx(3.0 * FEET_PER_METRE)
    assert envelope.setbacks_ft["north"] == pytest.approx(1.5 * FEET_PER_METRE)


def test_a_corner_facing_applies_the_front_setback_to_both_streets() -> None:
    """A north-east plot addresses two roads, so both edges take the front figure."""
    envelope = resolve_envelope(
        plot_width_ft=40.0,
        plot_depth_ft=40.0,
        facing_direction="NE",
        standards_kb=_kb(front=3.0, rear=1.5),
    )
    assert envelope.setbacks_ft["north"] == pytest.approx(3.0 * FEET_PER_METRE)
    assert envelope.setbacks_ft["east"] == pytest.approx(3.0 * FEET_PER_METRE)
    assert envelope.setbacks_ft["south"] == pytest.approx(1.5 * FEET_PER_METRE)
    assert envelope.setbacks_ft["west"] == pytest.approx(1.5 * FEET_PER_METRE)


def test_an_unstated_facing_is_treated_as_north_rather_than_refused() -> None:
    envelope = resolve_envelope(
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        facing_direction=None,
        standards_kb=_kb(front=3.0, rear=1.5),
    )
    assert envelope.setbacks_ft["north"] > envelope.setbacks_ft["south"]


def test_zero_setbacks_are_honoured_as_a_value_not_read_as_missing() -> None:
    """Row housing really does build to the side boundary."""
    envelope = resolve_envelope(
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        facing_direction="N",
        standards_kb=_kb(left=0.0, right=0.0),
    )
    assert envelope.x0_ft == 0.0
    assert envelope.x1_ft == 30.0
    assert envelope.width_ft == 30.0


def test_setbacks_that_would_leave_nothing_buildable_are_scaled_back_and_flagged() -> None:
    """A nine-inch envelope is not a plot; it is an INFEASIBLE with no explanation.

    So the setbacks are relaxed proportionally to keep a drawing possible -- and
    the envelope says loudly that it did, because a relaxed setback presented as
    a clean one is the failure that reaches a sanctioning authority.
    """
    envelope = resolve_envelope(
        plot_width_ft=12.0,
        plot_depth_ft=12.0,
        facing_direction="N",
        standards_kb=_kb(front=3.0, rear=3.0, left=2.0, right=2.0),
        min_buildable_ft=8.0,
    )

    assert envelope.relaxed is True
    assert envelope.relaxation_note is not None
    assert "does NOT meet the setbacks" in envelope.relaxation_note
    assert envelope.width_ft >= 8.0 - 1e-9
    assert envelope.depth_ft >= 8.0 - 1e-9


def test_a_comfortable_plot_is_not_flagged_as_relaxed() -> None:
    envelope = resolve_envelope(
        plot_width_ft=50.0,
        plot_depth_ft=70.0,
        facing_direction="N",
        standards_kb=_kb(),
    )
    assert envelope.relaxed is False
    assert envelope.relaxation_note is None


def test_provenance_travels_with_the_envelope() -> None:
    """A national fallback and a transcribed city DCR are identical as numbers."""
    envelope = resolve_envelope(
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        facing_direction="N",
        standards_kb=_kb(),
    )
    assert envelope.provenance_tier == "national_fallback"
    assert "not your municipality" in envelope.provenance_note
    assert envelope.as_dict()["provenance_note"] == envelope.provenance_note


def test_a_non_positive_plot_is_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_envelope(
            plot_width_ft=0.0,
            plot_depth_ft=40.0,
            facing_direction="N",
            standards_kb=_kb(),
        )


def test_as_dict_carries_everything_the_drawing_needs() -> None:
    payload = resolve_envelope(
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        facing_direction="N",
        standards_kb=_kb(),
    ).as_dict()

    assert {"x0_ft", "y0_ft", "x1_ft", "y1_ft", "setbacks_ft", "area_sqft"} <= set(payload)
    assert set(payload["setbacks_ft"]) == {"north", "south", "east", "west"}
