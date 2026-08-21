"""Tests for binary building-code validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.kb.standards_loader import StandardsKnowledgeBase, load_standards_kb
from app.scoring.code_validator import CheckStatus, validate_layout_against_code
from app.solver.models import LayoutCandidate, RoomPlacement
from tests.standards_fixtures import (
    circulation,
    not_applicable_room_minimum,
    placeholder_room_minimum,
    room_minimum,
    ventilation,
    write_kb,
)

SQFT_PER_SQM = 10.7639
FEET_PER_METER = 3.28084

PLOT_WIDTH_FT = 40.0
PLOT_DEPTH_FT = 40.0

#: 9 sqm floor / 2.4 m narrow side, the minimums the fixture KB below asks for.
BEDROOM_MIN_AREA_SQM = 9.0
BEDROOM_MIN_WIDTH_M = 2.4


def _kb(tmp_path: Path, *, cities: dict | None = None) -> StandardsKnowledgeBase:
    return load_standards_kb(
        write_kb(
            tmp_path / "standards",
            rooms=[
                room_minimum(
                    "bedroom",
                    min_area_sqm=BEDROOM_MIN_AREA_SQM,
                    min_width_m=BEDROOM_MIN_WIDTH_M,
                ),
                room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
                room_minimum("corridor", min_area_sqm=1.0, min_width_m=0.9),
                placeholder_room_minimum("study"),
                not_applicable_room_minimum(
                    "balcony", "the code sets no minimum for an open balcony"
                ),
            ],
            vents=[
                ventilation("bedroom", min_openable_area_fraction=0.1),
                ventilation("kitchen", min_openable_area_fraction=0.15),
                ventilation("corridor", min_openable_area_fraction=0.05),
                ventilation("balcony", min_openable_area_fraction=0.1),
            ],
            elements=[
                circulation(
                    "corridor", applies_to_room_types=["corridor"], min_clear_width_m=1.2
                )
            ],
            cities=cities,
        )
    )


def _room(
    room_type: str,
    *,
    x_ft: float = 0.0,
    y_ft: float = 0.0,
    width_ft: float = 12.0,
    height_ft: float = 12.0,
) -> RoomPlacement:
    return RoomPlacement(
        room_type=room_type, x_ft=x_ft, y_ft=y_ft, width_ft=width_ft, height_ft=height_ft
    )


def _candidate(*rooms: RoomPlacement) -> LayoutCandidate:
    return LayoutCandidate(
        rooms=list(rooms), plot_width_ft=PLOT_WIDTH_FT, plot_depth_ft=PLOT_DEPTH_FT
    )


def _check(result, room_index: int, rule: str):
    matches = [
        check
        for room in result.rooms
        if room.room_index == room_index
        for check in room.checks
        if check.rule == rule
    ]
    assert len(matches) == 1, f"expected exactly one {rule!r} check on room {room_index}"
    return matches[0]


def test_a_layout_meeting_every_standard_passes(tmp_path: Path) -> None:
    candidate = _candidate(
        # 12 x 12 ft = 13.4 sqm, 3.66 m narrow side, on the west boundary.
        _room("bedroom", x_ft=0.0, y_ft=0.0),
        # 10 x 10 ft = 9.3 sqm, 3.05 m narrow side, on the east boundary.
        _room("kitchen", x_ft=30.0, y_ft=0.0, width_ft=10.0, height_ft=10.0),
    )

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    assert result.violations == []
    assert result.unevaluated == []
    assert result.passed is True
    assert all(check.passed is True for check in result.checks)


def test_a_room_below_the_minimum_area_fails(tmp_path: Path) -> None:
    # 8 x 8 ft = 5.95 sqm against a 9.0 sqm minimum.
    candidate = _candidate(_room("bedroom", width_ft=8.0, height_ft=8.0))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    area = _check(result, 0, "min_area")
    assert area.status is CheckStatus.FAIL
    assert area.passed is False
    assert area.required == pytest.approx(BEDROOM_MIN_AREA_SQM)
    assert area.actual == pytest.approx(64.0 / SQFT_PER_SQM, rel=1e-6)
    assert result.passed is False
    assert area in result.violations


def test_a_room_below_the_minimum_width_fails_however_large_its_area(
    tmp_path: Path,
) -> None:
    """A 3 ft x 35 ft strip clears the area minimum and is still not a bedroom."""
    candidate = _candidate(_room("bedroom", width_ft=3.0, height_ft=35.0))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    assert _check(result, 0, "min_area").status is CheckStatus.PASS
    width = _check(result, 0, "min_width")
    assert width.status is CheckStatus.FAIL
    assert width.actual == pytest.approx(3.0 / FEET_PER_METER, rel=1e-6)
    assert result.passed is False


def test_pass_fail_is_binary_and_never_scored(tmp_path: Path) -> None:
    candidate = _candidate(
        _room("bedroom"), _room("bedroom", x_ft=20.0, width_ft=8.0, height_ft=8.0)
    )

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    assert all(check.passed in (True, False, None) for check in result.checks)
    # One good room and one bad room is a failing layout, not a 50% one.
    assert result.rooms[0].passed is True
    assert result.rooms[1].passed is False
    assert result.passed is False


def test_a_room_sized_exactly_to_the_minimum_passes(tmp_path: Path) -> None:
    """The float tolerance is noise-sized, and it lets an exact fit through."""
    side_ft = (BEDROOM_MIN_AREA_SQM * SQFT_PER_SQM) ** 0.5
    candidate = _candidate(_room("bedroom", width_ft=side_ft, height_ft=side_ft))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    assert _check(result, 0, "min_area").status is CheckStatus.PASS
    assert _check(result, 0, "min_width").status is CheckStatus.PASS


def test_an_internal_room_fails_ventilation(tmp_path: Path) -> None:
    """No wall on the boundary means no window, whatever the window schedule says."""
    candidate = _candidate(_room("bedroom", x_ft=14.0, y_ft=14.0))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    vent = _check(result, 0, "ventilation")
    assert vent.status is CheckStatus.FAIL
    assert vent.required == pytest.approx(0.1 * (144.0 / SQFT_PER_SQM), rel=1e-6)
    assert "fully internal" in vent.message
    assert result.passed is False


def test_an_untranscribed_standard_is_not_evaluated_rather_than_passed(
    tmp_path: Path,
) -> None:
    """A clause nobody has read cannot be certified as met."""
    candidate = _candidate(_room("study"))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    area = _check(result, 0, "min_area")
    assert area.status is CheckStatus.NOT_EVALUATED
    assert area.passed is None
    assert "unauthored placeholder" in area.message
    assert result.violations == []
    assert area in result.unevaluated
    # Nothing failed, and the layout still cannot be called compliant.
    assert result.passed is False


def test_a_not_applicable_standard_counts_as_satisfied(tmp_path: Path) -> None:
    """'The code prescribes nothing here' is an answer, not a gap."""
    candidate = _candidate(_room("balcony"))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    area = _check(result, 0, "min_area")
    assert area.status is CheckStatus.NOT_APPLICABLE
    assert area.passed is True
    assert "open balcony" in area.message
    assert result.passed is True


def test_circulation_clearance_applies_only_to_the_rooms_it_governs(
    tmp_path: Path,
) -> None:
    candidate = _candidate(
        _room("corridor", width_ft=3.0, height_ft=12.0),  # 0.91 m < 1.2 m required
        _room("bedroom", x_ft=20.0),
    )

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    corridor_check = _check(result, 0, "circulation.corridor")
    assert corridor_check.status is CheckStatus.FAIL
    assert corridor_check.required == pytest.approx(1.2)
    assert not [
        check for check in result.rooms[1].checks if check.rule.startswith("circulation.")
    ]


def test_a_wide_enough_corridor_passes_its_clearance(tmp_path: Path) -> None:
    candidate = _candidate(_room("corridor", width_ft=5.0, height_ft=12.0))

    result = validate_layout_against_code(candidate, _kb(tmp_path))

    assert _check(result, 0, "circulation.corridor").status is CheckStatus.PASS


def test_a_city_override_governs_over_the_national_baseline(tmp_path: Path) -> None:
    """The KB's own city -> national -> raise chain, not a second copy of it."""
    strict_city = {
        "pune": {
            "display_name": "Pune",
            "authority": "TEST FIXTURE — fictional city authority",
            "room_minimums": [room_minimum("bedroom", min_area_sqm=20.0, min_width_m=3.0)],
        }
    }
    kb = _kb(tmp_path, cities=strict_city)
    # 13.4 sqm: comfortably over the 9.0 sqm national minimum, under Pune's 20.
    candidate = _candidate(_room("bedroom"))

    national = validate_layout_against_code(candidate, kb)
    local = validate_layout_against_code(candidate, kb, city="Pune")

    assert national.passed is True
    assert _check(local, 0, "min_area").status is CheckStatus.FAIL
    assert _check(local, 0, "min_area").required == pytest.approx(20.0)
    assert _check(local, 0, "min_area").provenance_tier == "city_override"
    assert local.passed is False


def test_every_check_carries_the_provenance_of_the_standard_it_used(
    tmp_path: Path,
) -> None:
    result = validate_layout_against_code(_candidate(_room("bedroom")), _kb(tmp_path))

    decided = [
        check
        for check in result.checks
        if check.status in (CheckStatus.PASS, CheckStatus.FAIL)
    ]
    assert decided
    for check in decided:
        assert check.provenance_tier is not None
        assert check.provenance_note


def test_validation_is_deterministic(tmp_path: Path) -> None:
    kb = _kb(tmp_path)
    candidate = _candidate(
        _room("bedroom", width_ft=8.0, height_ft=8.0),
        _room("kitchen", x_ft=20.0, y_ft=20.0),
        _room("study", x_ft=30.0),
    )

    results = [validate_layout_against_code(candidate, kb) for _ in range(15)]

    assert len({result.model_dump_json() for result in results}) == 1
