"""Doors and windows for a solved layout.

The solver decides where rooms are. It does not decide how you get into them,
and until this module existed nothing did: every candidate came back with
``door_positions: []``, which the renderer faithfully drew as a house with no
way in and no way between any two rooms.

Openings are a pure post-pass over fixed geometry, so they are plain Python
rather than more CP-SAT. The two questions it answers:

* **Doors** -- build a connectivity tree rooted at the front door and hang one
  door on each edge. A tree, not a graph: exactly enough doors to reach every
  room once, chosen by what a plan *should* connect (bedrooms off circulation,
  toilets not off the kitchen) rather than by whatever walls happen to touch.
* **Windows** -- every habitable room gets openable area on an exterior wall,
  sized as a fraction of its floor area and biased toward the north and east
  light that Indian residential practice prefers.

A room the tree cannot reach is reported, never silently left doorless.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Any

from app.solver.models import LayoutCandidate, RoomPlacement

DOOR_CLEAR_FT = 2.5
DOOR_WIDTH_FT = 3.0
MAIN_DOOR_WIDTH_FT = 3.5
WINDOW_MIN_WIDTH_FT = 2.0
WINDOW_MAX_WIDTH_FT = 6.0

#: Openable window area as a fraction of floor area. The one-tenth rule is the
#: figure Indian residential practice works to and the NBC's natural-light
#: provisions sit around; it is applied here as a drafting default, not as a
#: compliance check -- ``scoring.code_validator`` owns that and reads the
#: ventilation KB for it.
WINDOW_AREA_FRACTION = 0.10
WINDOW_HEIGHT_FT = 4.0

#: Rooms that need daylight and cross-ventilation, in the order they get first
#: claim on the good walls when several rooms compete for the same frontage.
HABITABLE = (
    "living_room",
    "master_bedroom",
    "bedroom",
    "children_bedroom",
    "guest_bedroom",
    "dining_room",
    "kitchen",
    "study",
    "home_office",
    "servant_room",
)

#: Spaces that exist to be passed through. Doors hung off these are free.
CIRCULATION = ("corridor", "entrance_foyer", "staircase", "veranda")

#: Where the front door wants to be, best first.
ENTRY_PREFERENCE = ("entrance_foyer", "veranda", "living_room", "corridor", "dining_room")

_WET = ("toilet", "bathroom")
_NO_WINDOW = ("staircase", "store_room", "septic_tank", "underground_water_tank")


@dataclass(frozen=True)
class Opening:
    """One door or window, as a centre point on a named wall of one room."""

    room_index: int
    wall: str
    x_ft: float
    y_ft: float
    width_ft: float
    kind: str
    connects_to_index: int | None = None
    note: str = ""

    def as_door_dict(self) -> dict[str, Any]:
        return {
            "x_ft": round(self.x_ft, 3),
            "y_ft": round(self.y_ft, 3),
            "wall": self.wall,
            "width_ft": round(self.width_ft, 3),
            "kind": self.kind,
        }


@dataclass
class OpeningPlan:
    """Everything the drawing and the schedules need about openings."""

    doors: list[Opening] = field(default_factory=list)
    windows: list[Opening] = field(default_factory=list)
    main_entrance: Opening | None = None
    unreachable_rooms: list[str] = field(default_factory=list)
    windowless_habitable_rooms: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Shared:
    """A stretch of wall two rooms hold in common, long enough for a door."""

    a: int
    b: int
    axis: str  # "V" when the shared wall is vertical, "H" when horizontal
    coord_ft: float
    start_ft: float
    end_ft: float

    @property
    def length_ft(self) -> float:
        return self.end_ft - self.start_ft

    @property
    def mid_ft(self) -> float:
        return (self.start_ft + self.end_ft) / 2.0


def _rect(room: RoomPlacement) -> tuple[float, float, float, float]:
    return room.x_ft, room.y_ft, room.x_ft + room.width_ft, room.y_ft + room.height_ft


def _norm(room_type: str) -> str:
    return room_type.strip().lower()


def shared_walls(
    rooms: list[RoomPlacement], *, min_length_ft: float = DOOR_CLEAR_FT
) -> list[_Shared]:
    """Every pair of rooms that abut over a stretch wide enough to hold a door."""
    found: list[_Shared] = []
    for i in range(len(rooms)):
        ax1, ay1, ax2, ay2 = _rect(rooms[i])
        for j in range(i + 1, len(rooms)):
            bx1, by1, bx2, by2 = _rect(rooms[j])

            if math.isclose(ax2, bx1, abs_tol=1e-6) or math.isclose(bx2, ax1, abs_tol=1e-6):
                coord = ax2 if math.isclose(ax2, bx1, abs_tol=1e-6) else ax1
                start, end = max(ay1, by1), min(ay2, by2)
                if end - start >= min_length_ft:
                    found.append(_Shared(i, j, "V", coord, start, end))

            if math.isclose(ay2, by1, abs_tol=1e-6) or math.isclose(by2, ay1, abs_tol=1e-6):
                coord = ay2 if math.isclose(ay2, by1, abs_tol=1e-6) else ay1
                start, end = max(ax1, bx1), min(ax2, bx2)
                if end - start >= min_length_ft:
                    found.append(_Shared(i, j, "H", coord, start, end))

    return found


def _connection_cost(a_type: str, b_type: str) -> int:
    """How much a plan should dislike hanging a door between these two rooms.

    The tree search minimises this, so the numbers *are* the design rules: a
    door off a corridor is free, a bedroom reached only by walking through
    another bedroom is expensive, and a toilet opening straight onto the kitchen
    is nearly forbidden. Encoding it as cost rather than as a hard rule matters
    because on a tight plot some of these are unavoidable, and a plan that
    breaks the weakest rule beats no plan at all.
    """
    a, b = _norm(a_type), _norm(b_type)
    pair = {a, b}

    if a in CIRCULATION or b in CIRCULATION:
        return 0
    if pair & {"living_room"} and pair & set(_WET):
        return 30
    if pair & {"kitchen"} and pair & set(_WET):
        return 60
    if pair & {"pooja_room"} and pair & set(_WET):
        return 80
    if pair & set(_WET):
        # An attached bath off a bedroom is the point, not a compromise.
        bedrooms = {"master_bedroom", "bedroom", "guest_bedroom", "children_bedroom"}
        return 4 if pair & bedrooms else 25
    if pair & {"kitchen"} and pair & {"dining_room"}:
        return 1
    if pair & {"living_room", "dining_room"}:
        return 6
    bedrooms = {"master_bedroom", "bedroom", "children_bedroom", "guest_bedroom"}
    if len(pair & bedrooms) == 2:
        return 90
    if pair & bedrooms:
        return 40
    return 20


def _front_edges(facing: str | None) -> tuple[str, ...]:
    table = {
        "N": ("N",),
        "S": ("S",),
        "E": ("E",),
        "W": ("W",),
        "NE": ("N", "E"),
        "NW": ("N", "W"),
        "SE": ("S", "E"),
        "SW": ("S", "W"),
    }
    return table.get((facing or "N").upper(), ("N",))


def _exterior_runs(
    rooms: list[RoomPlacement], index: int, shared: Iterable[_Shared]
) -> dict[str, list[tuple[float, float]]]:
    """The stretches of each of a room's four walls that face outdoors.

    Anything another room covers is subtracted, so what is left is genuinely
    external wall -- the only place a window or a front door may go.
    """
    x1, y1, x2, y2 = _rect(rooms[index])
    covered: dict[str, list[tuple[float, float]]] = {"N": [], "S": [], "E": [], "W": []}

    for item in shared:
        if index not in (item.a, item.b):
            continue
        if item.axis == "V":
            wall = "E" if math.isclose(item.coord_ft, x2, abs_tol=1e-6) else "W"
            if math.isclose(item.coord_ft, x2, abs_tol=1e-6) or math.isclose(
                item.coord_ft, x1, abs_tol=1e-6
            ):
                covered[wall].append((item.start_ft, item.end_ft))
        else:
            wall = "N" if math.isclose(item.coord_ft, y2, abs_tol=1e-6) else "S"
            if math.isclose(item.coord_ft, y2, abs_tol=1e-6) or math.isclose(
                item.coord_ft, y1, abs_tol=1e-6
            ):
                covered[wall].append((item.start_ft, item.end_ft))

    spans = {"N": (x1, x2), "S": (x1, x2), "E": (y1, y2), "W": (y1, y2)}
    runs: dict[str, list[tuple[float, float]]] = {}
    for wall, (start, end) in spans.items():
        runs[wall] = _subtract(start, end, covered[wall])
    return runs


def _subtract(
    start: float, end: float, blocks: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    free = [(start, end)]
    for block_start, block_end in sorted(blocks):
        nxt: list[tuple[float, float]] = []
        for run_start, run_end in free:
            if block_end <= run_start or block_start >= run_end:
                nxt.append((run_start, run_end))
                continue
            if block_start > run_start:
                nxt.append((run_start, block_start))
            if block_end < run_end:
                nxt.append((block_end, run_end))
        free = nxt
    return [(a, b) for a, b in free if b - a > 1e-6]


def _wall_point(
    room: RoomPlacement, wall: str, position_ft: float
) -> tuple[float, float]:
    x1, y1, x2, y2 = _rect(room)
    if wall == "N":
        return position_ft, y2
    if wall == "S":
        return position_ft, y1
    if wall == "E":
        return x2, position_ft
    return x1, position_ft


def _choose_entry_room(
    rooms: list[RoomPlacement],
    shared: list[_Shared],
    facing: str | None,
) -> tuple[int, str, tuple[float, float]] | None:
    """The room, wall and stretch the front door goes on.

    Preference order is the room *type* first -- you enter a house through its
    foyer or its living room, not through a bedroom that happens to sit nearest
    the road -- and only then by how much frontage that room actually has on a
    front-facing wall.
    """
    front = _front_edges(facing)
    best: tuple[int, int, float, int, str, tuple[float, float]] | None = None

    for index, room in enumerate(rooms):
        room_type = _norm(room.room_type)
        try:
            preference = ENTRY_PREFERENCE.index(room_type)
        except ValueError:
            if room_type in _WET or room_type in ("pooja_room", "store_room"):
                continue
            preference = len(ENTRY_PREFERENCE) + 1

        runs = _exterior_runs(rooms, index, shared)
        for wall in front:
            for run in runs.get(wall, []):
                length = run[1] - run[0]
                if length < MAIN_DOOR_WIDTH_FT:
                    continue
                key = (preference, 0, -length, index, wall, run)
                if best is None or key < best:
                    best = key

    if best is None:
        # Nothing on a front-facing wall is wide enough. Fall back to the widest
        # exterior run anywhere -- a door on the wrong side beats no door.
        for index, room in enumerate(rooms):
            if _norm(room.room_type) in _WET:
                continue
            runs = _exterior_runs(rooms, index, shared)
            for wall, wall_runs in runs.items():
                for run in wall_runs:
                    length = run[1] - run[0]
                    if length < MAIN_DOOR_WIDTH_FT:
                        continue
                    key = (99, 1, -length, index, wall, run)
                    if best is None or key < best:
                        best = key

    if best is None:
        return None
    _, _, _, index, wall, run = best
    return index, wall, run


def _spanning_doors(
    rooms: list[RoomPlacement], shared: list[_Shared], root: int
) -> tuple[list[tuple[_Shared, int, int]], list[int]]:
    """Prim's algorithm over the abutment graph, weighted by design preference.

    Returns the chosen edges (with the direction each was entered from) and any
    rooms the tree never reached.
    """
    adjacency: dict[int, list[tuple[int, int, _Shared]]] = {i: [] for i in range(len(rooms))}
    for item in shared:
        cost = _connection_cost(rooms[item.a].room_type, rooms[item.b].room_type)
        adjacency[item.a].append((cost, item.b, item))
        adjacency[item.b].append((cost, item.a, item))

    visited = {root}
    frontier: list[tuple[int, int, int, int]] = []
    edge_by_key: dict[int, _Shared] = {}
    counter = 0
    for cost, neighbour, item in adjacency[root]:
        edge_by_key[counter] = item
        heappush(frontier, (cost, counter, root, neighbour))
        counter += 1

    chosen: list[tuple[_Shared, int, int]] = []
    while frontier:
        cost, key, source, target = heappop(frontier)
        if target in visited:
            continue
        visited.add(target)
        chosen.append((edge_by_key[key], source, target))
        for next_cost, neighbour, item in adjacency[target]:
            if neighbour not in visited:
                edge_by_key[counter] = item
                heappush(frontier, (next_cost, counter, target, neighbour))
                counter += 1

    unreached = [i for i in range(len(rooms)) if i not in visited]
    return chosen, unreached


def _door_on_shared(
    rooms: list[RoomPlacement], item: _Shared, source: int, target: int
) -> tuple[Opening, Opening]:
    """One physical door, recorded against both rooms it serves.

    Both sides get an entry because the renderer derives wall openings per room:
    a door written against only one of the two rooms leaves the neighbour's wall
    drawn solid straight across the opening.
    """
    position = item.mid_ft
    width = min(DOOR_WIDTH_FT, max(DOOR_CLEAR_FT, item.length_ft - 0.5))

    x1, y1, x2, y2 = _rect(rooms[source])
    if item.axis == "V":
        source_wall = "E" if math.isclose(x2, item.coord_ft, abs_tol=1e-6) else "W"
        target_wall = "W" if source_wall == "E" else "E"
    else:
        source_wall = "N" if math.isclose(y2, item.coord_ft, abs_tol=1e-6) else "S"
        target_wall = "S" if source_wall == "N" else "N"

    sx, sy = _wall_point(rooms[source], source_wall, position)
    tx, ty = _wall_point(rooms[target], target_wall, position)
    return (
        Opening(source, source_wall, sx, sy, width, "door", target),
        Opening(target, target_wall, tx, ty, width, "door", source),
    )


def _windows_for_room(
    rooms: list[RoomPlacement], index: int, shared: list[_Shared]
) -> list[Opening]:
    """Openable area on this room's exterior walls, biased toward north/east.

    The bias is not decoration. North light is even and does not overheat, and
    east light is the morning sun Indian planning explicitly wants in living and
    prayer spaces; west walls take the hard afternoon heat and get a window only
    when nothing better is available.
    """
    room = rooms[index]
    room_type = _norm(room.room_type)
    if room_type in _NO_WINDOW:
        return []

    required_area = room.width_ft * room.height_ft * WINDOW_AREA_FRACTION
    required_width = max(WINDOW_MIN_WIDTH_FT, required_area / WINDOW_HEIGHT_FT)
    if room_type in _WET:
        required_width = WINDOW_MIN_WIDTH_FT

    runs = _exterior_runs(rooms, index, shared)
    ranked: list[tuple[int, float, str, tuple[float, float]]] = []
    bias = {"N": 0, "E": 1, "S": 2, "W": 3}
    for wall, wall_runs in runs.items():
        for run in wall_runs:
            length = run[1] - run[0]
            if length >= WINDOW_MIN_WIDTH_FT + 1.0:
                ranked.append((bias[wall], -length, wall, run))
    ranked.sort()

    placed: list[Opening] = []
    remaining = required_width
    for _, _, wall, run in ranked:
        if remaining <= 0:
            break
        usable = (run[1] - run[0]) - 1.0  # keep half a foot of wall at each end
        width = min(WINDOW_MAX_WIDTH_FT, usable, max(WINDOW_MIN_WIDTH_FT, remaining))
        if width < WINDOW_MIN_WIDTH_FT:
            continue
        centre = (run[0] + run[1]) / 2.0
        x, y = _wall_point(room, wall, centre)
        placed.append(Opening(index, wall, x, y, width, "window"))
        remaining -= width

    return placed


def place_openings(
    candidate: LayoutCandidate, *, facing_direction: str | None = None
) -> OpeningPlan:
    """Add a front door, internal doors and windows to a solved candidate.

    Mutates ``candidate.rooms[*].door_positions`` and ``window_positions`` in
    place, and returns the plan so the report can list what was placed and --
    more usefully -- what could not be.
    """
    plan = OpeningPlan()
    rooms = candidate.rooms
    if not rooms:
        return plan

    shared = shared_walls(rooms)

    entry = _choose_entry_room(rooms, shared, facing_direction)
    root = 0
    if entry is not None:
        index, wall, run = entry
        centre = (run[0] + run[1]) / 2.0
        x, y = _wall_point(rooms[index], wall, centre)
        width = min(MAIN_DOOR_WIDTH_FT, (run[1] - run[0]) - 0.5)
        plan.main_entrance = Opening(
            index, wall, x, y, width, "main_door", None, "Main entrance"
        )
        plan.doors.append(plan.main_entrance)
        root = index
    else:
        plan.notes.append(
            "No exterior wall run was wide enough for a front door, so the plan has "
            "no marked entrance. This is a geometry problem in the layout, not a "
            "drafting choice -- treat the drawing as incomplete."
        )

    edges, unreached = _spanning_doors(rooms, shared, root)
    for item, source, target in edges:
        near, far = _door_on_shared(rooms, item, source, target)
        plan.doors.extend([near, far])

    plan.unreachable_rooms = [rooms[i].room_type for i in unreached]
    if unreached:
        plan.notes.append(
            "These rooms do not touch any other room over a stretch wide enough for "
            "a door, so no door could be placed into them: "
            + ", ".join(sorted(set(plan.unreachable_rooms)))
            + ". They are drawn, but they are not reachable."
        )

    for index in range(len(rooms)):
        plan.windows.extend(_windows_for_room(rooms, index, shared))

    windowed = {opening.room_index for opening in plan.windows}
    plan.windowless_habitable_rooms = sorted(
        {
            rooms[i].room_type
            for i in range(len(rooms))
            if _norm(rooms[i].room_type) in HABITABLE and i not in windowed
        }
    )
    if plan.windowless_habitable_rooms:
        plan.notes.append(
            "These habitable rooms have no exterior wall long enough for a window: "
            + ", ".join(plan.windowless_habitable_rooms)
            + ". They will need a light well, a borrowed opening or a re-plan."
        )

    for index, room in enumerate(rooms):
        room.door_positions = [
            opening.as_door_dict() for opening in plan.doors if opening.room_index == index
        ]
        room.window_positions = [
            opening.as_door_dict() for opening in plan.windows if opening.room_index == index
        ]

    return plan
