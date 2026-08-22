"""Tests for the shared Vaastu scorer."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.kb.vaastu_loader import VaastuKnowledgeBase
from app.scoring.vaastu_scorer import (
    ZONE_ORDER,
    ZoneStatus,
    compute_layout_vaastu_score,
    compute_room_vaastu_score,
    resolve_room_rule,
    zone_for_centroid,
    zone_penalty_table,
)
from app.solver.models import LayoutCandidate, RoomPlacement
from tests.vaastu_fixtures import build_vaastu_kb, room_rule

PLOT_FT = 30.0


def _kb(tmp_path: Path) -> VaastuKnowledgeBase:
    return build_vaastu_kb(
        tmp_path / "vaastu",
        room_rules=[
            room_rule(
                "kitchen",
                ideal_zones=["southeast"],
                acceptable_zones=["east", "south"],
                forbidden_zones=["northeast", "center"],
                weight=8,
                acceptable_not_ideal=3,
                forbidden=25,
                remedies=[
                    {
                        "condition": "kitchen in a forbidden zone",
                        "suggestion": "Relocate the hob to the south-east corner of the room.",
                    }
                ],
            ),
            room_rule(
                "bedroom",
                ideal_zones=["southwest"],
                acceptable_zones=["west", "south"],
                forbidden_zones=["center"],
                weight=6,
                acceptable_not_ideal=2,
                forbidden=20,
            ),
        ],
        brahmasthan_forbidden_occupants=["kitchen", "toilet"],
        # These tests need a room the KB genuinely cannot score. The seed
        # room_zones.yaml authors every room type, so the fixture has to reset
        # this one to a placeholder rather than assume the file left it blank.
        unauthored_room_types=["garage"],
    )


def _room(room_type: str, x_ft: float, y_ft: float, size_ft: float = 6.0) -> RoomPlacement:
    return RoomPlacement(
        room_type=room_type, x_ft=x_ft, y_ft=y_ft, width_ft=size_ft, height_ft=size_ft
    )


def _candidate(*rooms: RoomPlacement) -> LayoutCandidate:
    return LayoutCandidate(
        rooms=list(rooms), plot_width_ft=PLOT_FT, plot_depth_ft=PLOT_FT
    )


# --------------------------------------------------------------------- zones


@pytest.mark.parametrize(
    ("centroid_x", "centroid_y", "expected"),
    [
        (5.0, 5.0, "southwest"),
        (15.0, 5.0, "south"),
        (25.0, 5.0, "southeast"),
        (5.0, 15.0, "west"),
        (15.0, 15.0, "center"),
        (25.0, 15.0, "east"),
        (5.0, 25.0, "northwest"),
        (15.0, 25.0, "north"),
        (25.0, 25.0, "northeast"),
    ],
)
def test_zone_for_centroid_covers_the_nine_zones(
    centroid_x: float, centroid_y: float, expected: str
) -> None:
    assert zone_for_centroid(centroid_x, centroid_y, PLOT_FT, PLOT_FT) == expected
    assert expected in ZONE_ORDER


def test_zone_band_boundary_belongs_to_the_higher_band() -> None:
    """Matches the CP-SAT comparisons, which are ``>=`` at every boundary."""
    # 10.0 is exactly one third of the plot: west ends below it, center starts on it.
    assert zone_for_centroid(9.999, 15.0, PLOT_FT, PLOT_FT) == "west"
    assert zone_for_centroid(10.0, 15.0, PLOT_FT, PLOT_FT) == "center"
    assert zone_for_centroid(20.0, 15.0, PLOT_FT, PLOT_FT) == "east"


def test_zone_for_centroid_rejects_a_degenerate_plot() -> None:
    with pytest.raises(ValueError, match="must be > 0"):
        zone_for_centroid(1.0, 1.0, 0.0, PLOT_FT)


# ---------------------------------------------------------------- room score


def test_ideal_placement_loses_no_points(tmp_path: Path) -> None:
    kb = _kb(tmp_path)

    result = compute_room_vaastu_score(
        _room("kitchen", 22.0, 2.0), kb, plot_width_ft=PLOT_FT, plot_depth_ft=PLOT_FT
    )

    assert result.zone == "southeast"
    assert result.status is ZoneStatus.IDEAL
    assert result.points_lost == 0
    assert result.max_points == 8 * 25
    assert result.remedies == []


def test_forbidden_placement_charges_the_forbidden_severity(tmp_path: Path) -> None:
    kb = _kb(tmp_path)

    result = compute_room_vaastu_score(
        _room("kitchen", 22.0, 22.0), kb, plot_width_ft=PLOT_FT, plot_depth_ft=PLOT_FT
    )

    assert result.zone == "northeast"
    assert result.status is ZoneStatus.FORBIDDEN
    assert result.points_lost == 8 * 25
    assert result.remedies == [
        "Relocate the hob to the south-east corner of the room."
    ]


def test_acceptable_and_unlisted_zones_both_charge_the_minor_severity(
    tmp_path: Path,
) -> None:
    kb = _kb(tmp_path)

    acceptable = compute_room_vaastu_score(
        _room("kitchen", 22.0, 12.0), kb, plot_width_ft=PLOT_FT, plot_depth_ft=PLOT_FT
    )
    unlisted = compute_room_vaastu_score(
        _room("kitchen", 12.0, 22.0), kb, plot_width_ft=PLOT_FT, plot_depth_ft=PLOT_FT
    )

    assert (acceptable.zone, acceptable.status) == ("east", ZoneStatus.ACCEPTABLE)
    assert (unlisted.zone, unlisted.status) == ("north", ZoneStatus.UNLISTED)
    assert acceptable.points_lost == unlisted.points_lost == 8 * 3


def test_room_without_an_authored_rule_is_unscored_not_perfect(tmp_path: Path) -> None:
    """A placeholder entry must not read as a flawless placement."""
    kb = _kb(tmp_path)

    result = compute_room_vaastu_score(
        _room("garage", 2.0, 2.0), kb, plot_width_ft=PLOT_FT, plot_depth_ft=PLOT_FT
    )

    assert resolve_room_rule("garage", kb) is None
    assert result.status is ZoneStatus.NOT_SCORED
    assert result.scored is False
    assert (result.points_lost, result.max_points) == (0, 0)
    assert "no authored placement rule" in (result.not_scored_reason or "")


def test_zone_penalty_table_covers_every_zone_once(tmp_path: Path) -> None:
    rule = resolve_room_rule("kitchen", _kb(tmp_path))
    assert rule is not None

    table = zone_penalty_table(rule)

    assert set(table) == set(ZONE_ORDER)
    assert table["southeast"] == 0
    assert table["center"] == 8 * 25
    assert table["south"] == 8 * 3
    assert max(table.values()) == rule.max_penalty


# -------------------------------------------------------------- layout score


def test_layout_score_is_the_share_of_points_kept(tmp_path: Path) -> None:
    kb = _kb(tmp_path)
    candidate = _candidate(
        _room("kitchen", 22.0, 2.0),  # southeast: ideal, 0 of 200
        _room("bedroom", 2.0, 12.0),  # west: acceptable, 12 of 120
    )

    result = compute_layout_vaastu_score(candidate, kb)

    assert result.total_points_lost == 12
    assert result.max_points == 320
    assert result.score_out_of_100 == pytest.approx(100.0 * (320 - 12) / 320, abs=0.01)


def test_hard_violations_and_minor_deviations_are_reported_separately(
    tmp_path: Path,
) -> None:
    kb = _kb(tmp_path)
    candidate = _candidate(
        _room("kitchen", 22.0, 22.0),  # northeast: forbidden
        _room("bedroom", 2.0, 12.0),  # west: acceptable, not ideal
        _room("garage", 12.0, 2.0),  # no authored rule
    )

    result = compute_layout_vaastu_score(candidate, kb)

    assert [r.room_type for r in result.hard_violations] == ["kitchen"]
    assert [r.room_type for r in result.minor_deviations] == ["bedroom"]
    assert [r.room_type for r in result.unscored_rooms] == ["garage"]
    # The two categories stay disjoint -- nothing is counted as both, and the
    # single score never stands in for either list.
    assert not set(r.room_type for r in result.hard_violations) & set(
        r.room_type for r in result.minor_deviations
    )


def test_a_flawless_layout_scores_one_hundred(tmp_path: Path) -> None:
    kb = _kb(tmp_path)
    candidate = _candidate(_room("kitchen", 22.0, 2.0), _room("bedroom", 2.0, 2.0))

    result = compute_layout_vaastu_score(candidate, kb)

    assert result.score_out_of_100 == 100.0
    assert result.total_points_lost == 0
    assert result.hard_violations == []
    assert result.minor_deviations == []


def test_layout_with_no_scorable_rooms_does_not_divide_by_zero(tmp_path: Path) -> None:
    kb = _kb(tmp_path)

    result = compute_layout_vaastu_score(_candidate(_room("garage", 2.0, 2.0)), kb)

    assert result.max_points == 0
    assert result.score_out_of_100 == 100.0
    assert len(result.unscored_rooms) == 1


def test_brahmasthan_occupancy_is_flagged_without_moving_the_score(
    tmp_path: Path,
) -> None:
    """The solver forbids this outright, so it carries no penalty points."""
    kb = _kb(tmp_path)
    candidate = _candidate(_room("kitchen", 12.0, 12.0))

    result = compute_layout_vaastu_score(candidate, kb)

    assert result.brahmasthan_violations == ["kitchen"]
    # center is also a forbidden zone for kitchen, so the points come from the
    # zone rule alone -- the Brahmasthan flag adds nothing on top of it.
    assert result.total_points_lost == 8 * 25


# ------------------------------------------------------------- determinism


def test_identical_layouts_score_identically(tmp_path: Path) -> None:
    """No randomness, no iteration-order drift, no dependence on call count."""
    kb = _kb(tmp_path)
    rooms = (
        _room("kitchen", 22.0, 12.0),
        _room("bedroom", 2.0, 22.0),
        _room("garage", 12.0, 2.0),
    )

    results = [compute_layout_vaastu_score(_candidate(*rooms), kb) for _ in range(25)]

    assert all(result == results[0] for result in results)
    assert len({result.model_dump_json() for result in results}) == 1


def test_score_does_not_depend_on_room_ordering(tmp_path: Path) -> None:
    kb = _kb(tmp_path)
    kitchen = _room("kitchen", 22.0, 12.0)
    bedroom = _room("bedroom", 2.0, 22.0)

    forwards = compute_layout_vaastu_score(_candidate(kitchen, bedroom), kb)
    backwards = compute_layout_vaastu_score(_candidate(bedroom, kitchen), kb)

    assert forwards.total_points_lost == backwards.total_points_lost
    assert forwards.score_out_of_100 == backwards.score_out_of_100


def test_two_kb_loads_of_the_same_files_agree(tmp_path: Path) -> None:
    """Determinism survives a reload, so a restarted worker cannot disagree."""
    first = _kb(tmp_path / "a")
    second = _kb(tmp_path / "b")
    candidate = _candidate(_room("kitchen", 22.0, 22.0), _room("bedroom", 2.0, 12.0))

    assert compute_layout_vaastu_score(candidate, first) == compute_layout_vaastu_score(
        candidate, second
    )
