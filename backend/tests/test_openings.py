"""Door and window placement over fixed geometry."""

from __future__ import annotations

import pytest

from app.solver.models import LayoutCandidate, RoomPlacement
from app.solver.openings import (
    DOOR_CLEAR_FT,
    _connection_cost,
    place_openings,
    shared_walls,
)


def _room(room_type: str, x: float, y: float, w: float, h: float) -> RoomPlacement:
    return RoomPlacement(room_type=room_type, x_ft=x, y_ft=y, width_ft=w, height_ft=h)


def _candidate(*rooms: RoomPlacement, width: float = 30.0, depth: float = 40.0) -> LayoutCandidate:
    return LayoutCandidate(rooms=list(rooms), plot_width_ft=width, plot_depth_ft=depth)


def _simple_house() -> LayoutCandidate:
    """A corridor spine with rooms either side, all reaching the north wall."""
    return _candidate(
        _room("corridor", 12.0, 0.0, 6.0, 30.0),
        _room("living_room", 0.0, 15.0, 12.0, 15.0),
        _room("master_bedroom", 0.0, 0.0, 12.0, 15.0),
        _room("kitchen", 18.0, 0.0, 12.0, 15.0),
        _room("toilet", 18.0, 15.0, 12.0, 15.0),
    )


# ------------------------------------------------------------- shared walls


def test_shared_walls_finds_abutment_and_ignores_corner_touches() -> None:
    candidate = _candidate(
        _room("living_room", 0.0, 0.0, 10.0, 10.0),
        _room("kitchen", 10.0, 0.0, 10.0, 10.0),   # shares a full 10 ft wall
        _room("store_room", 20.0, 10.0, 5.0, 5.0),  # touches only at a corner
    )
    walls = shared_walls(candidate.rooms)

    pairs = {(item.a, item.b) for item in walls}
    assert (0, 1) in pairs
    assert (1, 2) not in pairs, "a corner contact is not a wall a door can go in"


def test_shared_walls_rejects_an_overlap_too_narrow_for_a_door() -> None:
    candidate = _candidate(
        _room("living_room", 0.0, 0.0, 10.0, 10.0),
        # Abuts on the east, but only over a one-foot stretch.
        _room("store_room", 10.0, 9.0, 6.0, 1.0),
    )
    assert shared_walls(candidate.rooms) == []
    assert shared_walls(candidate.rooms, min_length_ft=0.5), "the stretch does exist"


# -------------------------------------------------------------------- doors


def test_every_room_gets_a_door_and_the_plan_reports_none_unreachable() -> None:
    candidate = _simple_house()
    plan = place_openings(candidate, facing_direction="N")

    assert plan.unreachable_rooms == []
    for room in candidate.rooms:
        assert room.door_positions, f"{room.room_type} has no door"


def test_the_front_door_is_never_on_a_bedroom() -> None:
    """The entrance goes on a room you can receive a visitor in.

    Nothing in the geometry stops a bedroom from having the widest frontage, so
    without an explicit preference the front door lands there -- which is how
    the first working version of this drew a house entered through the master
    bedroom.
    """
    candidate = _candidate(
        # The bedroom has by far the most north frontage.
        _room("master_bedroom", 0.0, 20.0, 22.0, 10.0),
        _room("living_room", 22.0, 20.0, 8.0, 10.0),
        _room("corridor", 0.0, 14.0, 30.0, 6.0),
        _room("kitchen", 0.0, 0.0, 15.0, 14.0),
        _room("toilet", 15.0, 0.0, 15.0, 14.0),
    )
    plan = place_openings(candidate, facing_direction="N")

    assert plan.main_entrance is not None
    entry_room = candidate.rooms[plan.main_entrance.room_index]
    assert entry_room.room_type == "living_room"


def test_a_door_is_recorded_against_both_rooms_it_serves() -> None:
    """Otherwise the neighbour's wall is drawn solid straight across the opening."""
    candidate = _candidate(
        _room("corridor", 0.0, 0.0, 6.0, 20.0),
        _room("bedroom", 6.0, 0.0, 12.0, 20.0),
    )
    place_openings(candidate, facing_direction="N")

    corridor, bedroom = candidate.rooms
    internal_corridor = [d for d in corridor.door_positions if d.get("kind") == "door"]
    internal_bedroom = [d for d in bedroom.door_positions if d.get("kind") == "door"]

    assert internal_corridor and internal_bedroom
    assert internal_corridor[0]["wall"] == "E"
    assert internal_bedroom[0]["wall"] == "W"
    assert internal_corridor[0]["y_ft"] == pytest.approx(internal_bedroom[0]["y_ft"])


def test_doors_are_at_least_a_clear_door_width() -> None:
    candidate = _simple_house()
    place_openings(candidate, facing_direction="N")

    for room in candidate.rooms:
        for door in room.door_positions:
            assert float(door["width_ft"]) >= DOOR_CLEAR_FT


def test_a_landlocked_room_is_reported_rather_than_left_silently_doorless() -> None:
    candidate = _candidate(
        _room("living_room", 0.0, 0.0, 20.0, 20.0),
        # Nowhere near anything else.
        _room("store_room", 25.0, 30.0, 5.0, 6.0),
    )
    plan = place_openings(candidate, facing_direction="N")

    assert "store_room" in plan.unreachable_rooms
    assert any("not reachable" in note for note in plan.notes)


# --------------------------------------------------------- connection costs


def test_a_toilet_opening_off_the_kitchen_costs_more_than_off_a_bedroom() -> None:
    """The costs *are* the design rules; the tree search just minimises them."""
    assert _connection_cost("kitchen", "toilet") > _connection_cost("bedroom", "toilet")
    assert _connection_cost("corridor", "toilet") == 0
    assert _connection_cost("bedroom", "bedroom") > _connection_cost("corridor", "bedroom")


def test_a_bedroom_is_reached_from_circulation_not_through_another_bedroom() -> None:
    candidate = _candidate(
        _room("corridor", 0.0, 0.0, 6.0, 30.0),
        _room("bedroom", 6.0, 0.0, 12.0, 15.0),
        _room("bedroom", 6.0, 15.0, 12.0, 15.0),
        _room("living_room", 18.0, 0.0, 12.0, 30.0),
    )
    place_openings(candidate, facing_direction="N")

    for index in (1, 2):
        connects = {
            opening.get("wall")
            for opening in candidate.rooms[index].door_positions
            if opening.get("kind") == "door"
        }
        assert "W" in connects, "each bedroom should open onto the corridor"


# ------------------------------------------------------------------ windows


def test_habitable_rooms_on_an_outside_wall_get_windows() -> None:
    candidate = _simple_house()
    plan = place_openings(candidate, facing_direction="N")

    windowed = {candidate.rooms[opening.room_index].room_type for opening in plan.windows}
    assert {"living_room", "master_bedroom", "kitchen"} <= windowed


def test_a_habitable_room_with_no_outside_wall_is_reported() -> None:
    """An interior bedroom is a real planning failure, not a rendering detail."""
    candidate = _candidate(
        _room("living_room", 0.0, 0.0, 30.0, 12.0),
        _room("corridor", 0.0, 12.0, 30.0, 6.0),
        _room("bedroom", 0.0, 18.0, 30.0, 12.0),
        width=30.0,
        depth=30.0,
    )
    # Box the bedroom in on all four sides by pushing the plot out around it.
    boxed = _candidate(
        _room("living_room", 0.0, 0.0, 30.0, 10.0),
        _room("corridor", 0.0, 10.0, 30.0, 6.0),
        _room("bedroom", 10.0, 16.0, 10.0, 8.0),
        _room("store_room", 0.0, 16.0, 10.0, 8.0),
        _room("utility", 20.0, 16.0, 10.0, 8.0),
        _room("kitchen", 0.0, 24.0, 30.0, 6.0),
        width=30.0,
        depth=30.0,
    )
    assert candidate.rooms  # the open arrangement is fine

    plan = place_openings(boxed, facing_direction="N")
    assert "bedroom" in plan.windowless_habitable_rooms
    assert any("no exterior wall" in note for note in plan.notes)
