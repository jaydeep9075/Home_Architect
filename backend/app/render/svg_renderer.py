"""Self-contained SVG renderer for layout candidates.

The renderer accepts only geometry from ``LayoutCandidate`` and emits an SVG
string. It does not depend on solver internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from xml.etree import ElementTree as ET

from app.solver.models import LayoutCandidate, RoomPlacement

EXTERNAL_WALL_THICKNESS_IN = 9.0
INTERNAL_WALL_THICKNESS_IN = 4.5
DOOR_WIDTH_IN = 36.0
DIMENSION_OFFSET_IN = 30.0
DRAWING_MARGIN_IN = 72.0
SCALE_BAR_MAJOR_FT = 10

SVG_NS = "http://www.w3.org/2000/svg"


@dataclass(frozen=True)
class _DoorOpening:
    wall: str
    line_coord_in: int
    interval_start_in: int
    interval_end_in: int
    center_x_in: int
    center_y_in: int


@dataclass(frozen=True)
class _RoomInches:
    room_type: str
    x1_in: float
    y1_in: float
    x2_in: float
    y2_in: float
    width_ft: float
    height_ft: float
    doors: tuple[_DoorOpening, ...]


@dataclass(frozen=True)
class _WallSegment:
    orientation: str
    coord_in: int
    start_in: int
    end_in: int
    wall_type: str


@dataclass(frozen=True)
class WallSegmentInches:
    x1_in: int
    y1_in: int
    x2_in: int
    y2_in: int
    wall_type: str


def ft_to_inches(value_ft: float) -> float:
    return value_ft * 12.0


def format_feet_inches(value_ft: float) -> str:
    total_inches = int(round(ft_to_inches(value_ft)))
    feet = total_inches // 12
    inches = total_inches % 12
    return f"{feet}'{inches}\""


def render_layout_svg(candidate: LayoutCandidate) -> str:
    plot_width_in = ft_to_inches(candidate.plot_width_ft)
    plot_depth_in = ft_to_inches(candidate.plot_depth_ft)

    rooms_in = tuple(_room_to_inches(room) for room in candidate.rooms)
    wall_segments = _derive_visible_wall_segments(rooms_in)

    width = plot_width_in + (2.0 * DRAWING_MARGIN_IN)
    height = plot_depth_in + (2.0 * DRAWING_MARGIN_IN)
    plot_left = DRAWING_MARGIN_IN
    plot_top = DRAWING_MARGIN_IN

    ET.register_namespace("", SVG_NS)
    svg = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "viewBox": f"0 0 {width:.2f} {height:.2f}",
            "width": f"{width:.2f}",
            "height": f"{height:.2f}",
            "font-family": "Arial, sans-serif",
        },
    )

    ET.SubElement(
        svg,
        f"{{{SVG_NS}}}rect",
        {
            "x": "0",
            "y": "0",
            "width": f"{width:.2f}",
            "height": f"{height:.2f}",
            "fill": "white",
        },
    )

    wall_layer = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "walls"})
    for segment in wall_segments:
        _draw_wall_rect(wall_layer, segment, plot_left, plot_top, plot_depth_in)

    door_layer = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "doors"})
    for room in rooms_in:
        for door in room.doors:
            _draw_door_swing(door_layer, door, plot_left, plot_top, plot_depth_in)

    room_layer = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "room-labels"})
    for room in rooms_in:
        _draw_room_label(room_layer, room, plot_left, plot_top, plot_depth_in)

    dim_layer = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "dimensions"})
    _draw_plot_dimensions(dim_layer, candidate, plot_left, plot_top, plot_width_in, plot_depth_in)

    scale_layer = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "scale-bar"})
    _draw_scale_bar(scale_layer, plot_left, plot_top, plot_width_in, plot_depth_in)

    return ET.tostring(svg, encoding="unicode")


def derive_wall_segments_in_inches(candidate: LayoutCandidate) -> list[WallSegmentInches]:
    rooms_in = tuple(_room_to_inches(room) for room in candidate.rooms)
    return _derive_visible_wall_segments(rooms_in)


def _derive_visible_wall_segments(rooms_in: tuple[_RoomInches, ...]) -> list[WallSegmentInches]:
    base_segments = _generate_wall_segments(rooms_in)
    visible: list[WallSegmentInches] = []
    for segment in base_segments:
        for part in _split_segment_with_openings(segment, rooms_in):
            if part.orientation == "H":
                visible.append(
                    WallSegmentInches(
                        x1_in=part.start_in,
                        y1_in=part.coord_in,
                        x2_in=part.end_in,
                        y2_in=part.coord_in,
                        wall_type=part.wall_type,
                    )
                )
            else:
                visible.append(
                    WallSegmentInches(
                        x1_in=part.coord_in,
                        y1_in=part.start_in,
                        x2_in=part.coord_in,
                        y2_in=part.end_in,
                        wall_type=part.wall_type,
                    )
                )
    return visible


def _room_to_inches(room: RoomPlacement) -> _RoomInches:
    x1_in = ft_to_inches(room.x_ft)
    y1_in = ft_to_inches(room.y_ft)
    x2_in = x1_in + ft_to_inches(room.width_ft)
    y2_in = y1_in + ft_to_inches(room.height_ft)

    doors: list[_DoorOpening] = []
    for door in room.door_positions:
        wall = str(door["wall"]).upper()
        x_center_in = int(round(ft_to_inches(float(door["x_ft"]))))
        y_center_in = int(round(ft_to_inches(float(door["y_ft"]))))
        half = int(round(DOOR_WIDTH_IN / 2.0))
        if wall in {"N", "S"}:
            doors.append(
                _DoorOpening(
                    wall=wall,
                    line_coord_in=int(round(y2_in if wall == "N" else y1_in)),
                    interval_start_in=x_center_in - half,
                    interval_end_in=x_center_in + half,
                    center_x_in=x_center_in,
                    center_y_in=y_center_in,
                )
            )
        elif wall in {"E", "W"}:
            doors.append(
                _DoorOpening(
                    wall=wall,
                    line_coord_in=int(round(x2_in if wall == "E" else x1_in)),
                    interval_start_in=y_center_in - half,
                    interval_end_in=y_center_in + half,
                    center_x_in=x_center_in,
                    center_y_in=y_center_in,
                )
            )

    return _RoomInches(
        room_type=room.room_type,
        x1_in=x1_in,
        y1_in=y1_in,
        x2_in=x2_in,
        y2_in=y2_in,
        width_ft=room.width_ft,
        height_ft=room.height_ft,
        doors=tuple(doors),
    )


def _snap(value: float) -> int:
    return int(round(value))


def _generate_wall_segments(rooms: tuple[_RoomInches, ...]) -> list[_WallSegment]:
    snapped = [
        (
            room.room_type,
            _snap(room.x1_in),
            _snap(room.y1_in),
            _snap(room.x2_in),
            _snap(room.y2_in),
        )
        for room in rooms
    ]

    internal: list[_WallSegment] = []
    edge_coverage: dict[tuple[int, int, str, str], list[tuple[int, int]]] = {}

    for (i, room_a), (j, room_b) in combinations(enumerate(snapped), 2):
        _, ax1, ay1, ax2, ay2 = room_a
        _, bx1, by1, bx2, by2 = room_b

        if ax2 == bx1 or bx2 == ax1:
            x = ax2 if ax2 == bx1 else ax1
            overlap_start = max(ay1, by1)
            overlap_end = min(ay2, by2)
            if overlap_end > overlap_start:
                internal.append(_WallSegment("V", x, overlap_start, overlap_end, "internal"))
                _mark_coverage(edge_coverage, i, x, "E" if ax2 == bx1 else "W", overlap_start, overlap_end)
                _mark_coverage(edge_coverage, j, x, "W" if ax2 == bx1 else "E", overlap_start, overlap_end)

        if ay2 == by1 or by2 == ay1:
            y = ay2 if ay2 == by1 else ay1
            overlap_start = max(ax1, bx1)
            overlap_end = min(ax2, bx2)
            if overlap_end > overlap_start:
                internal.append(_WallSegment("H", y, overlap_start, overlap_end, "internal"))
                _mark_coverage(edge_coverage, i, y, "N" if ay2 == by1 else "S", overlap_start, overlap_end)
                _mark_coverage(edge_coverage, j, y, "S" if ay2 == by1 else "N", overlap_start, overlap_end)

    external: list[_WallSegment] = []
    for idx, room in enumerate(snapped):
        _, x1, y1, x2, y2 = room
        horizontal_edges = [
            ("S", y1, x1, x2),
            ("N", y2, x1, x2),
        ]
        vertical_edges = [
            ("W", x1, y1, y2),
            ("E", x2, y1, y2),
        ]

        for side, coord, start, end in horizontal_edges:
            blocked = edge_coverage.get((idx, coord, "H", side), [])
            for part_start, part_end in _subtract_intervals(start, end, blocked):
                if part_end > part_start:
                    external.append(_WallSegment("H", coord, part_start, part_end, "external"))

        for side, coord, start, end in vertical_edges:
            blocked = edge_coverage.get((idx, coord, "V", side), [])
            for part_start, part_end in _subtract_intervals(start, end, blocked):
                if part_end > part_start:
                    external.append(_WallSegment("V", coord, part_start, part_end, "external"))

    return internal + external


def _mark_coverage(
    coverage: dict[tuple[int, int, str, str], list[tuple[int, int]]],
    room_idx: int,
    coord: int,
    orientation: str,
    start: int,
    end: int,
) -> None:
    key = (room_idx, coord, "V" if orientation in {"E", "W"} else "H", orientation)
    coverage.setdefault(key, []).append((start, end))


def _subtract_intervals(
    start: int, end: int, blocked: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    if not blocked:
        return [(start, end)]

    clamped = sorted((max(start, b0), min(end, b1)) for b0, b1 in blocked if b1 > start and b0 < end)
    cursor = start
    output: list[tuple[int, int]] = []
    for b0, b1 in clamped:
        if b0 > cursor:
            output.append((cursor, b0))
        cursor = max(cursor, b1)
    if cursor < end:
        output.append((cursor, end))
    return output


def _split_segment_with_openings(
    segment: _WallSegment, rooms: tuple[_RoomInches, ...]
) -> list[_WallSegment]:
    blocked: list[tuple[int, int]] = []
    for room in rooms:
        for door in room.doors:
            if segment.orientation == "H" and door.wall in {"N", "S"}:
                if door.line_coord_in == segment.coord_in:
                    blocked.append((door.interval_start_in, door.interval_end_in))
            if segment.orientation == "V" and door.wall in {"E", "W"}:
                if door.line_coord_in == segment.coord_in:
                    blocked.append((door.interval_start_in, door.interval_end_in))

    parts = _subtract_intervals(segment.start_in, segment.end_in, blocked)
    return [
        _WallSegment(segment.orientation, segment.coord_in, part_start, part_end, segment.wall_type)
        for part_start, part_end in parts
        if part_end > part_start
    ]


def _draw_wall_rect(
    parent: ET.Element,
    wall: WallSegmentInches,
    plot_left: float,
    plot_top: float,
    plot_depth_in: float,
) -> None:
    thickness = EXTERNAL_WALL_THICKNESS_IN if wall.wall_type == "external" else INTERNAL_WALL_THICKNESS_IN

    if wall.y1_in == wall.y2_in:
        x = plot_left + wall.x1_in
        y_center = plot_top + (plot_depth_in - wall.y1_in)
        y = y_center - (thickness / 2.0)
        width = wall.x2_in - wall.x1_in
        height = thickness
        x1, y1, x2, y2 = wall.x1_in, wall.y1_in, wall.x2_in, wall.y2_in
    else:
        x_center = plot_left + wall.x1_in
        x = x_center - (thickness / 2.0)
        y = plot_top + (plot_depth_in - wall.y2_in)
        width = thickness
        height = wall.y2_in - wall.y1_in
        x1, y1, x2, y2 = wall.x1_in, wall.y1_in, wall.x2_in, wall.y2_in

    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}rect",
        {
            "class": f"wall {wall.wall_type}",
            "x": f"{x:.2f}",
            "y": f"{y:.2f}",
            "width": f"{width:.2f}",
            "height": f"{height:.2f}",
            "fill": "#1f2937",
            "data-orientation": "H" if wall.y1_in == wall.y2_in else "V",
            "data-x1": str(x1),
            "data-y1": str(y1),
            "data-x2": str(x2),
            "data-y2": str(y2),
        },
    )


def _draw_room_label(
    parent: ET.Element,
    room: _RoomInches,
    plot_left: float,
    plot_top: float,
    plot_depth_in: float,
) -> None:
    cx = plot_left + ((room.x1_in + room.x2_in) / 2.0)
    cy = plot_top + (plot_depth_in - ((room.y1_in + room.y2_in) / 2.0))
    label = room.room_type.replace("_", " ").upper()
    dims = f"{format_feet_inches(room.width_ft)}x{format_feet_inches(room.height_ft)}"

    text = ET.SubElement(
        parent,
        f"{{{SVG_NS}}}text",
        {
            "x": f"{cx:.2f}",
            "y": f"{cy:.2f}",
            "text-anchor": "middle",
            "dominant-baseline": "central",
            "font-size": "12",
            "fill": "#111827",
        },
    )
    t1 = ET.SubElement(text, f"{{{SVG_NS}}}tspan", {"x": f"{cx:.2f}", "dy": "-0.6em"})
    t1.text = label
    t2 = ET.SubElement(text, f"{{{SVG_NS}}}tspan", {"x": f"{cx:.2f}", "dy": "1.2em"})
    t2.text = dims


def _draw_door_swing(
    parent: ET.Element,
    door: _DoorOpening,
    plot_left: float,
    plot_top: float,
    plot_depth_in: float,
) -> None:
    radius = DOOR_WIDTH_IN
    cx = plot_left + door.center_x_in
    cy = plot_top + (plot_depth_in - door.center_y_in)

    if door.wall == "N":
        end_x, end_y, sweep = cx + radius, cy + radius, 1
    elif door.wall == "S":
        end_x, end_y, sweep = cx + radius, cy - radius, 0
    elif door.wall == "E":
        end_x, end_y, sweep = cx - radius, cy + radius, 0
    else:
        end_x, end_y, sweep = cx + radius, cy + radius, 1

    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}path",
        {
            "class": "door-arc",
            "d": f"M {cx:.2f} {cy:.2f} A {radius:.2f} {radius:.2f} 0 0 {sweep} {end_x:.2f} {end_y:.2f}",
            "stroke": "#2563eb",
            "stroke-width": "1.25",
            "fill": "none",
        },
    )


def _draw_plot_dimensions(
    parent: ET.Element,
    candidate: LayoutCandidate,
    plot_left: float,
    plot_top: float,
    plot_width_in: float,
    plot_depth_in: float,
) -> None:
    stroke = "#4b5563"
    tick = 6.0

    x1 = plot_left
    x2 = plot_left + plot_width_in
    y1 = plot_top
    y2 = plot_top + plot_depth_in

    y_dim = y1 - DIMENSION_OFFSET_IN
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x1:.2f}", "y1": f"{y1:.2f}", "x2": f"{x1:.2f}", "y2": f"{y_dim:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x2:.2f}", "y1": f"{y1:.2f}", "x2": f"{x2:.2f}", "y2": f"{y_dim:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x1:.2f}", "y1": f"{y_dim:.2f}", "x2": f"{x2:.2f}", "y2": f"{y_dim:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x1:.2f}", "y1": f"{y_dim - tick:.2f}", "x2": f"{x1:.2f}", "y2": f"{y_dim + tick:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x2:.2f}", "y1": f"{y_dim - tick:.2f}", "x2": f"{x2:.2f}", "y2": f"{y_dim + tick:.2f}", "stroke": stroke, "stroke-width": "1"})
    width_label = ET.SubElement(parent, f"{{{SVG_NS}}}text", {"x": f"{((x1 + x2) / 2.0):.2f}", "y": f"{(y_dim - 8.0):.2f}", "text-anchor": "middle", "font-size": "10", "fill": stroke})
    width_label.text = format_feet_inches(candidate.plot_width_ft)

    x_dim = x2 + DIMENSION_OFFSET_IN
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x2:.2f}", "y1": f"{y1:.2f}", "x2": f"{x_dim:.2f}", "y2": f"{y1:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x2:.2f}", "y1": f"{y2:.2f}", "x2": f"{x_dim:.2f}", "y2": f"{y2:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x_dim:.2f}", "y1": f"{y1:.2f}", "x2": f"{x_dim:.2f}", "y2": f"{y2:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x_dim - tick:.2f}", "y1": f"{y1:.2f}", "x2": f"{x_dim + tick:.2f}", "y2": f"{y1:.2f}", "stroke": stroke, "stroke-width": "1"})
    ET.SubElement(parent, f"{{{SVG_NS}}}line", {"x1": f"{x_dim - tick:.2f}", "y1": f"{y2:.2f}", "x2": f"{x_dim + tick:.2f}", "y2": f"{y2:.2f}", "stroke": stroke, "stroke-width": "1"})
    depth_label = ET.SubElement(
        parent,
        f"{{{SVG_NS}}}text",
        {
            "x": f"{(x_dim + 11.0):.2f}",
            "y": f"{((y1 + y2) / 2.0):.2f}",
            "text-anchor": "middle",
            "font-size": "10",
            "fill": stroke,
            "transform": f"rotate(-90 {(x_dim + 11.0):.2f} {((y1 + y2) / 2.0):.2f})",
        },
    )
    depth_label.text = format_feet_inches(candidate.plot_depth_ft)


def _draw_scale_bar(
    parent: ET.Element,
    plot_left: float,
    plot_top: float,
    plot_width_in: float,
    plot_depth_in: float,
) -> None:
    major_ft = min(SCALE_BAR_MAJOR_FT, max(1, int(plot_width_in // 24)))
    segment_count = major_ft
    segment_width = 12.0
    bar_height = 6.0
    origin_x = plot_left
    origin_y = plot_top + plot_depth_in + 24.0

    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}text",
        {
            "x": f"{origin_x:.2f}",
            "y": f"{(origin_y - 8.0):.2f}",
            "font-size": "9",
            "fill": "#111827",
        },
    ).text = "Scale"

    for i in range(segment_count):
        ET.SubElement(
            parent,
            f"{{{SVG_NS}}}rect",
            {
                "x": f"{(origin_x + i * segment_width):.2f}",
                "y": f"{origin_y:.2f}",
                "width": f"{segment_width:.2f}",
                "height": f"{bar_height:.2f}",
                "fill": "#111827" if i % 2 == 0 else "#f3f4f6",
                "stroke": "#111827",
                "stroke-width": "0.8",
            },
        )

    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}text",
        {
            "x": f"{origin_x:.2f}",
            "y": f"{(origin_y + 18.0):.2f}",
            "font-size": "8",
            "fill": "#111827",
        },
    ).text = "0"
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}text",
        {
            "x": f"{(origin_x + segment_count * segment_width):.2f}",
            "y": f"{(origin_y + 18.0):.2f}",
            "font-size": "8",
            "text-anchor": "end",
            "fill": "#111827",
        },
    ).text = f"{major_ft} ft"
