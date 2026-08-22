"""A complete, self-contained drawing sheet for one layout.

:mod:`app.render.svg_renderer` draws the *plan* -- walls, doors, room labels,
overall dimensions. That is the right scope for it and it stays as it is. What a
client actually receives, though, is a **sheet**: the plan plus everything
needed to read it without the app open. Nobody can act on a floor plan that says
"BEDROOM 12'0"x10'0"" and nothing else.

So this module wraps the plan in the apparatus a drawing normally carries:

* per-wall running dimensions on all four sides, so any length can be scaled off
* room areas beside room names, and a schedule totalling them
* windows, and a door/window schedule keyed to marks on the drawing
* the plot boundary, the setback lines and the building envelope drawn
  separately, so it is visible what the house may and may not occupy
* a north arrow and the Vaastu nine-square grid over the plan
* an area statement -- plot, built-up, coverage, FAR, open space
* the Vaastu findings, and where a placement could not be fixed, the remedy
* a title block naming the provenance of every standard the plan relied on

Everything is one SVG with no external references, because the file has to
survive being downloaded and opened on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree as ET

from app.render.svg_renderer import (
    DOOR_WIDTH_IN,
    INTERNAL_WALL_THICKNESS_IN,
    SVG_NS,
    format_feet_inches,
    ft_to_inches,
)
from app.solver.models import LayoutCandidate

SHEET_MARGIN_IN = 96.0
PANEL_WIDTH_IN = 430.0
PANEL_GAP_IN = 40.0
DIM_RING_IN = 34.0

#: Fill per room family. Muted on purpose -- a floor plan is read by its lines,
#: and saturated blocks fight the walls for attention. The point of the colour
#: is only to let the eye group wet areas, circulation and sleeping zones at a
#: glance.
ROOM_FILL: dict[str, str] = {
    "living_room": "#eef4fb",
    "dining_room": "#eef4fb",
    "master_bedroom": "#f3f0fa",
    "bedroom": "#f3f0fa",
    "children_bedroom": "#f3f0fa",
    "guest_bedroom": "#f3f0fa",
    "servant_room": "#f3f0fa",
    "kitchen": "#fdf2e6",
    "utility": "#fdf2e6",
    "toilet": "#e9f5f2",
    "bathroom": "#e9f5f2",
    "corridor": "#f6f6f4",
    "entrance_foyer": "#f6f6f4",
    "staircase": "#f6f6f4",
    "pooja_room": "#fbf0f3",
    "balcony": "#f0f7ee",
    "veranda": "#f0f7ee",
    "courtyard": "#f0f7ee",
    "store_room": "#f4f2ee",
    "garage": "#f1f1f1",
    "study": "#eef4fb",
    "home_office": "#eef4fb",
}
DEFAULT_ROOM_FILL = "#f7f7f5"

INK = "#111827"
RULE = "#4b5563"
FAINT = "#9ca3af"
ACCENT = "#0e6f72"
ALERT = "#b91c1c"

#: Zone names on the Vaastu nine-square, laid out south row first so the index
#: arithmetic matches the y-up plan coordinates.
_ZONE_GRID = (
    ("southwest", "south", "southeast"),
    ("west", "center", "east"),
    ("northwest", "north", "northeast"),
)


@dataclass(frozen=True)
class SheetContext:
    """Everything outside the geometry that the sheet has to state.

    All optional. A sheet rendered with none of it is still a correct drawing --
    it just carries less of the reasoning, which is what happens when the caller
    has only the layout to hand.
    """

    project_name: str = "Generated Plan"
    drawing_title: str = "PROPOSED GROUND FLOOR PLAN"
    revision: str = "A"
    prepared_on: str = ""
    vaastu_score: float | None = None
    vaastu_findings: Sequence[dict[str, Any]] = ()
    vaastu_remedies: Sequence[dict[str, Any]] = ()
    code_findings: Sequence[dict[str, Any]] = ()
    provenance_notes: Sequence[str] = ()
    assumptions: Sequence[str] = ()
    far_permitted: float | None = None
    coverage_permitted_pct: float | None = None


def _norm(room_type: str) -> str:
    return room_type.strip().lower()


def _title(room_type: str) -> str:
    return room_type.replace("_", " ").title()


def _area(room: Any) -> float:
    return float(room.width_ft) * float(room.height_ft)


class _Canvas:
    """Thin ElementTree wrapper, so the drawing code reads like drawing code."""

    def __init__(self, parent: ET.Element) -> None:
        self.parent = parent

    def group(self, **attrs: str) -> _Canvas:
        return _Canvas(ET.SubElement(self.parent, f"{{{SVG_NS}}}g", attrs))

    def rect(self, x: float, y: float, w: float, h: float, **attrs: str) -> ET.Element:
        return ET.SubElement(
            self.parent,
            f"{{{SVG_NS}}}rect",
            {"x": f"{x:.2f}", "y": f"{y:.2f}", "width": f"{max(0.0, w):.2f}",
             "height": f"{max(0.0, h):.2f}", **attrs},
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, **attrs: str) -> ET.Element:
        return ET.SubElement(
            self.parent,
            f"{{{SVG_NS}}}line",
            {"x1": f"{x1:.2f}", "y1": f"{y1:.2f}", "x2": f"{x2:.2f}", "y2": f"{y2:.2f}", **attrs},
        )

    def path(self, d: str, **attrs: str) -> ET.Element:
        return ET.SubElement(self.parent, f"{{{SVG_NS}}}path", {"d": d, **attrs})

    def text(self, x: float, y: float, value: str, **attrs: str) -> ET.Element:
        node = ET.SubElement(
            self.parent,
            f"{{{SVG_NS}}}text",
            {"x": f"{x:.2f}", "y": f"{y:.2f}", "fill": INK, "font-size": "11", **attrs},
        )
        node.text = value
        return node


def render_plan_sheet(
    candidate: LayoutCandidate,
    context: SheetContext | None = None,
) -> str:
    """One layout -> one self-contained, printable, dimensioned SVG sheet."""
    ctx = context or SheetContext()

    plot_w_in = ft_to_inches(candidate.plot_width_ft)
    plot_d_in = ft_to_inches(candidate.plot_depth_ft)

    drawing_left = SHEET_MARGIN_IN + DIM_RING_IN
    drawing_top = SHEET_MARGIN_IN + DIM_RING_IN
    drawing_right = drawing_left + plot_w_in
    drawing_bottom = drawing_top + plot_d_in

    panel_left = drawing_right + DIM_RING_IN + PANEL_GAP_IN
    sheet_w = panel_left + PANEL_WIDTH_IN + SHEET_MARGIN_IN
    sheet_h = max(drawing_bottom + DIM_RING_IN + 210.0, 1180.0) + SHEET_MARGIN_IN

    ET.register_namespace("", SVG_NS)
    svg = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "viewBox": f"0 0 {sheet_w:.2f} {sheet_h:.2f}",
            "width": f"{sheet_w:.2f}",
            "height": f"{sheet_h:.2f}",
            "font-family": "Inter, 'Helvetica Neue', Arial, sans-serif",
        },
    )
    canvas = _Canvas(svg)
    canvas.rect(0, 0, sheet_w, sheet_h, fill="#ffffff")
    canvas.rect(
        SHEET_MARGIN_IN / 2, SHEET_MARGIN_IN / 2,
        sheet_w - SHEET_MARGIN_IN, sheet_h - SHEET_MARGIN_IN,
        fill="none", stroke=RULE, **{"stroke-width": "1.5"},
    )

    # Plan coordinates are y-up from the south-west corner; SVG is y-down.
    def sx(x_ft: float) -> float:
        return drawing_left + ft_to_inches(x_ft)

    def sy(y_ft: float) -> float:
        return drawing_bottom - ft_to_inches(y_ft)

    _draw_plot_and_envelope(canvas, candidate, sx, sy)
    _draw_vaastu_grid(canvas, candidate, sx, sy)
    _draw_rooms(canvas, candidate, sx, sy)
    _draw_vaastu_zone_captions(canvas, candidate, sx, sy)
    _draw_walls(canvas, candidate, sx, sy)
    marks = _draw_openings(canvas, candidate, sx, sy)
    _draw_room_labels(canvas, candidate, sx, sy)
    _draw_running_dimensions(canvas, candidate, sx, sy, drawing_left, drawing_top,
                             drawing_right, drawing_bottom)
    _draw_north_arrow(canvas, candidate, drawing_right + DIM_RING_IN - 30.0, drawing_top - 6.0)
    _draw_scale_bar(canvas, drawing_left, drawing_bottom + DIM_RING_IN + 42.0)

    _draw_panels(canvas, candidate, ctx, marks, panel_left, SHEET_MARGIN_IN, PANEL_WIDTH_IN)
    _draw_title_block(canvas, candidate, ctx, SHEET_MARGIN_IN / 2, sheet_h - SHEET_MARGIN_IN / 2,
                      sheet_w - SHEET_MARGIN_IN)

    return ET.tostring(svg, encoding="unicode")


# ------------------------------------------------------------------ plan body


def _draw_plot_and_envelope(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> None:
    """Plot line solid, setback line dashed, the gap between them hatched.

    Drawing the two boundaries separately is the point. A plan drawn only to the
    plot line looks finished and is unbuildable; showing the setback strip makes
    the front yard and rear open space a visible part of the design rather than
    something discovered at sanction.
    """
    layer = canvas.group(id="site")
    layer.rect(
        sx(0), sy(candidate.plot_depth_ft),
        ft_to_inches(candidate.plot_width_ft), ft_to_inches(candidate.plot_depth_ft),
        fill="#fbfaf7", stroke=INK, **{"stroke-width": "2"},
    )

    envelope = candidate.envelope
    if not envelope:
        return

    x0, y0 = float(envelope["x0_ft"]), float(envelope["y0_ft"])
    x1, y1 = float(envelope["x1_ft"]), float(envelope["y1_ft"])
    layer.rect(
        sx(x0), sy(y1), ft_to_inches(x1 - x0), ft_to_inches(y1 - y0),
        fill="#ffffff", stroke=ACCENT, **{"stroke-width": "1.1", "stroke-dasharray": "9 5"},
    )

    setbacks = envelope.get("setbacks_ft") or {}
    edges = (
        ("north", (x0 + x1) / 2, (y1 + candidate.plot_depth_ft) / 2),
        ("south", (x0 + x1) / 2, y0 / 2),
        ("east", (x1 + candidate.plot_width_ft) / 2, (y0 + y1) / 2),
        ("west", x0 / 2, (y0 + y1) / 2),
    )
    for edge, label_x, label_y in edges:
        value = float(setbacks.get(edge, 0.0) or 0.0)
        if value <= 0.05:
            continue
        caption = f"{edge.upper()} SETBACK {format_feet_inches(value)}"
        x, y = sx(label_x), sy(label_y)
        attrs = {"text-anchor": "middle", "font-size": "9.5", "fill": ACCENT,
                 "letter-spacing": "0.5"}
        if edge in ("east", "west"):
            # Side strips are narrow -- often a couple of feet -- and a caption
            # set across one runs off the drawing in both directions. Turned
            # along the strip it fits whatever the setback happens to be.
            attrs["transform"] = f"rotate(-90 {x:.2f} {y:.2f})"
        layer.text(x, y, caption, **attrs)


def _draw_vaastu_grid(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> None:
    """The nine-square, faint, with each sector named in its corner.

    Faint deliberately: it is a reading aid laid over the plan, not part of the
    plan. Anyone checking a placement against a zone rule needs to see the
    sector boundaries; nobody needs them competing with the walls.
    """
    layer = canvas.group(id="vaastu-grid")
    for index in (1, 2):
        x_ft = candidate.plot_width_ft * index / 3.0
        y_ft = candidate.plot_depth_ft * index / 3.0
        layer.line(sx(x_ft), sy(0), sx(x_ft), sy(candidate.plot_depth_ft),
                   stroke=FAINT, **{"stroke-width": "0.6", "stroke-dasharray": "3 6"})
        layer.line(sx(0), sy(y_ft), sx(candidate.plot_width_ft), sy(y_ft),
                   stroke=FAINT, **{"stroke-width": "0.6", "stroke-dasharray": "3 6"})


def _draw_vaastu_zone_captions(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> None:
    """Sector names, drawn after the room fills so they are not painted over.

    Set on a pale plate rather than straight onto the plan: over a room fill the
    caption competes with the room's own label, and over a wall it is simply
    unreadable. The plate is what keeps a reference overlay legible without
    letting it take over the drawing.
    """
    layer = canvas.group(id="vaastu-zones")
    for row, zone_row in enumerate(_ZONE_GRID):
        for col, zone in enumerate(zone_row):
            # Top-left corner of the cell, not its centre. The centre is exactly
            # where a room label wants to be, and two pieces of small grey text
            # on the same spot make both unreadable; the corner is empty on
            # almost any plan.
            x_ft = candidate.plot_width_ft * col / 3.0
            y_ft = candidate.plot_depth_ft * (row + 1) / 3.0
            caption = zone.upper()
            width = len(caption) * 4.9 + 10.0
            layer.rect(sx(x_ft) + 3.0, sy(y_ft) + 3.0, width, 11.0,
                       fill="#ffffff", opacity="0.8", stroke="none", rx="2")
            layer.text(sx(x_ft) + 8.0, sy(y_ft) + 11.5, caption,
                       **{"font-size": "7", "fill": "#9b9ba3", "letter-spacing": "0.9"})


def _draw_rooms(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> None:
    layer = canvas.group(id="room-fills")
    for room in candidate.rooms:
        layer.rect(
            sx(room.x_ft), sy(room.y_ft + room.height_ft),
            ft_to_inches(room.width_ft), ft_to_inches(room.height_ft),
            fill=ROOM_FILL.get(_norm(room.room_type), DEFAULT_ROOM_FILL),
            stroke="none",
        )


def _draw_walls(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> None:
    """Room outlines, with openings cut out of them.

    Drawn per room rather than through the shared wall-derivation pass because
    the sheet needs the opening gaps to line up with the marks in the schedule,
    and the two have to come from one traversal of the same opening list.
    """
    layer = canvas.group(id="walls")
    for room in candidate.rooms:
        x0, y0 = room.x_ft, room.y_ft
        x1, y1 = room.x_ft + room.width_ft, room.y_ft + room.height_ft
        openings = list(room.door_positions) + list(room.window_positions)

        for wall, (ax, ay, bx, by) in (
            ("S", (x0, y0, x1, y0)),
            ("N", (x0, y1, x1, y1)),
            ("W", (x0, y0, x0, y1)),
            ("E", (x1, y0, x1, y1)),
        ):
            horizontal = wall in ("S", "N")
            span_start, span_end = (x0, x1) if horizontal else (y0, y1)
            blocks: list[tuple[float, float]] = []
            for opening in openings:
                if str(opening.get("wall", "")).upper() != wall:
                    continue
                centre = float(opening["x_ft"] if horizontal else opening["y_ft"])
                half = float(opening.get("width_ft", DOOR_WIDTH_IN / 12.0)) / 2.0
                blocks.append((centre - half, centre + half))

            for run_start, run_end in _subtract(span_start, span_end, blocks):
                if horizontal:
                    layer.line(sx(run_start), sy(ay), sx(run_end), sy(by),
                               stroke=INK, **{"stroke-width": "2.6", "stroke-linecap": "butt"})
                else:
                    layer.line(sx(ax), sy(run_start), sx(bx), sy(run_end),
                               stroke=INK, **{"stroke-width": "2.6", "stroke-linecap": "butt"})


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


def _draw_openings(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> list[dict[str, Any]]:
    """Door swings and window symbols, each given a schedule mark.

    Returns the mark list so the schedule and the drawing cannot drift: they are
    produced from the same walk, in the same order.
    """
    door_layer = canvas.group(id="doors")
    window_layer = canvas.group(id="windows")
    marks: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    door_no = window_no = 0

    for room in candidate.rooms:
        for opening in room.door_positions:
            key = (int(round(float(opening["x_ft"]) * 24)),
                   int(round(float(opening["y_ft"]) * 24)), "door")
            if key in seen:
                continue  # the same physical door is recorded against both rooms
            seen.add(key)
            door_no += 1
            kind = str(opening.get("kind", "door"))
            mark = "MD" if kind == "main_door" else f"D{door_no}"
            width_ft = float(opening.get("width_ft", 3.0))
            _draw_door_symbol(door_layer, opening, width_ft, sx, sy,
                              main=kind == "main_door")
            _draw_mark(door_layer, opening, mark, sx, sy, ACCENT)
            marks.append({"mark": mark, "kind": "Door" if kind != "main_door" else "Main door",
                          "room": _title(room.room_type), "width_ft": width_ft,
                          "height_ft": 7.0})

        for opening in room.window_positions:
            key = (int(round(float(opening["x_ft"]) * 24)),
                   int(round(float(opening["y_ft"]) * 24)), "window")
            if key in seen:
                continue
            seen.add(key)
            window_no += 1
            mark = f"W{window_no}"
            width_ft = float(opening.get("width_ft", 3.0))
            _draw_window_symbol(window_layer, opening, width_ft, sx, sy)
            _draw_mark(window_layer, opening, mark, sx, sy, "#7c5cbf")
            marks.append({"mark": mark, "kind": "Window", "room": _title(room.room_type),
                          "width_ft": width_ft, "height_ft": 4.0})

    return marks


def _opening_span(opening: dict[str, Any], width_ft: float) -> tuple[float, float, float, float]:
    wall = str(opening["wall"]).upper()
    x, y = float(opening["x_ft"]), float(opening["y_ft"])
    half = width_ft / 2.0
    if wall in ("N", "S"):
        return x - half, y, x + half, y
    return x, y - half, x, y + half


def _draw_door_symbol(layer: _Canvas, opening: dict[str, Any], width_ft: float, sx, sy,
                      *, main: bool) -> None:
    ax, ay, bx, by = _opening_span(opening, width_ft)
    wall = str(opening["wall"]).upper()
    stroke = ALERT if main else ACCENT

    layer.line(sx(ax), sy(ay), sx(bx), sy(by), stroke="#ffffff",
               **{"stroke-width": "3.4"})
    layer.line(sx(ax), sy(ay), sx(bx), sy(by), stroke=stroke,
               **{"stroke-width": "1.6" if main else "1.2"})

    radius_in = ft_to_inches(width_ft)
    hinge_x, hinge_y = sx(ax), sy(ay)
    if wall == "N":
        end_x, end_y, sweep = hinge_x, hinge_y - radius_in, 0
    elif wall == "S":
        end_x, end_y, sweep = hinge_x, hinge_y + radius_in, 1
    elif wall == "E":
        end_x, end_y, sweep = hinge_x - radius_in, hinge_y, 1
    else:
        end_x, end_y, sweep = hinge_x + radius_in, hinge_y, 0

    layer.path(
        f"M {sx(bx):.2f} {sy(by):.2f} A {radius_in:.2f} {radius_in:.2f} 0 0 {sweep} "
        f"{end_x:.2f} {end_y:.2f}",
        stroke=stroke, fill="none",
        **{"stroke-width": "0.9", "stroke-dasharray": "4 3"},
    )


def _draw_window_symbol(layer: _Canvas, opening: dict[str, Any], width_ft: float, sx, sy) -> None:
    """The conventional three-line window: reveal, glazing, reveal."""
    ax, ay, bx, by = _opening_span(opening, width_ft)
    wall = str(opening["wall"]).upper()
    offset = INTERNAL_WALL_THICKNESS_IN / 2.0

    layer.line(sx(ax), sy(ay), sx(bx), sy(by), stroke="#ffffff", **{"stroke-width": "3.4"})
    for shift in (-offset, 0.0, offset):
        if wall in ("N", "S"):
            layer.line(sx(ax), sy(ay) + shift, sx(bx), sy(by) + shift,
                       stroke="#7c5cbf", **{"stroke-width": "0.85"})
        else:
            layer.line(sx(ax) + shift, sy(ay), sx(bx) + shift, sy(by),
                       stroke="#7c5cbf", **{"stroke-width": "0.85"})


def _draw_mark(layer: _Canvas, opening: dict[str, Any], mark: str, sx, sy, colour: str) -> None:
    wall = str(opening["wall"]).upper()
    x, y = sx(float(opening["x_ft"])), sy(float(opening["y_ft"]))
    push = 15.0
    if wall == "N":
        y -= push
    elif wall == "S":
        y += push + 3
    elif wall == "E":
        x += push
    else:
        x -= push
    layer.text(x, y, mark, **{"text-anchor": "middle", "font-size": "7.5", "fill": colour,
                              "font-weight": "700"})


#: Label sizes to try, largest first. A room takes the biggest that fits.
_LABEL_SIZES = (11.0, 9.0, 7.5, 6.5)

#: Average glyph width as a fraction of the font size, for these weights. Rough
#: on purpose: SVG cannot measure text before it is laid out, and the cost of
#: being slightly conservative is a smaller label, not a broken one.
_GLYPH_WIDTH_RATIO = 0.62


def _text_fits(text: str, font_size: float, room_width_in: float) -> bool:
    """True when ``text`` sits inside the room with a little air either side."""
    return len(text) * font_size * _GLYPH_WIDTH_RATIO <= room_width_in - 10.0


def _draw_room_labels(canvas: _Canvas, candidate: LayoutCandidate, sx, sy) -> None:
    """Name, clear size and area -- as many of the three as the room can hold.

    The area line is the one clients actually use; it is what a room gets
    compared and costed by. But a 3'x3' pooja niche cannot carry three lines of
    text, and writing them anyway is worse than writing none: the overflow lands
    on top of the neighbouring room's label and makes *both* unreadable. So the
    label degrades with the space available -- three lines, then two, then a
    keyed number that the room schedule spells out -- and the schedule always
    carries the full text for every room regardless.
    """
    layer = canvas.group(id="room-labels")
    for index, room in enumerate(candidate.rooms, start=1):
        cx = sx(room.x_ft + room.width_ft / 2.0)
        cy = sy(room.y_ft + room.height_ft / 2.0)
        width_in = ft_to_inches(room.width_ft)
        height_in = ft_to_inches(room.height_ft)

        name = _title(room.room_type).upper()
        size_line = f"{format_feet_inches(room.width_ft)} x {format_feet_inches(room.height_ft)}"
        area_line = f"{_area(room):.1f} sq ft"

        lines: list[tuple[str, str, str]] = []
        font = _LABEL_SIZES[-1]
        for candidate_size in _LABEL_SIZES:
            lines = [
                (name, "700", INK),
                (size_line, "400", RULE),
                (area_line, "400", FAINT),
            ]
            while lines and (
                not all(_text_fits(text, candidate_size, width_in) for text, _, _ in lines)
                or len(lines) * candidate_size * 1.25 > height_in - 8.0
            ):
                lines.pop()
            if lines:
                font = candidate_size
                break

        if not lines:
            if min(width_in, height_in) >= 16.0:
                layer.text(cx, cy, str(index),
                           **{"text-anchor": "middle", "dominant-baseline": "central",
                              "font-size": "8", "font-weight": "700", "fill": RULE})
            continue

        first_dy = -((len(lines) - 1) * 0.575)
        node = ET.SubElement(
            layer.parent, f"{{{SVG_NS}}}text",
            {"x": f"{cx:.2f}", "y": f"{cy:.2f}", "text-anchor": "middle",
             "dominant-baseline": "central", "font-size": f"{font}", "fill": INK},
        )
        for position, (value, weight, colour) in enumerate(lines):
            span = ET.SubElement(
                node, f"{{{SVG_NS}}}tspan",
                {"x": f"{cx:.2f}",
                 "dy": f"{first_dy}em" if position == 0 else "1.15em",
                 "font-weight": weight, "fill": colour},
            )
            span.text = value


# ------------------------------------------------------------- dimension ring


def _draw_running_dimensions(canvas: _Canvas, candidate: LayoutCandidate, sx, sy,
                             left: float, top: float, right: float, bottom: float) -> None:
    """A dimension string on each of the four sides, plus the overall.

    The stations are the room edges projected onto that side, so every wall
    length on the drawing can be read off directly instead of being scaled with
    a ruler. This is the single thing that most separates a drawing someone can
    build from a picture of a floor plan.
    """
    layer = canvas.group(id="dimensions")

    x_stations = sorted({0.0, candidate.plot_width_ft} | {
        round(value, 3)
        for room in candidate.rooms
        for value in (room.x_ft, room.x_ft + room.width_ft)
    })
    y_stations = sorted({0.0, candidate.plot_depth_ft} | {
        round(value, 3)
        for room in candidate.rooms
        for value in (room.y_ft, room.y_ft + room.height_ft)
    })

    _dimension_string(layer, x_stations, axis="x", line=top - 15.0,
                      project=sx, low=left, high=right, flip=False)
    _dimension_string(layer, x_stations, axis="x", line=bottom + 21.0,
                      project=sx, low=left, high=right, flip=False)
    _dimension_string(layer, y_stations, axis="y", line=left - 15.0,
                      project=sy, low=bottom, high=top, flip=True)
    _dimension_string(layer, y_stations, axis="y", line=right + 21.0,
                      project=sy, low=bottom, high=top, flip=True)

    layer.line(left, top - 30.0, right, top - 30.0, stroke=INK, **{"stroke-width": "1"})
    layer.text((left + right) / 2, top - 34.0, format_feet_inches(candidate.plot_width_ft),
               **{"text-anchor": "middle", "font-size": "11", "font-weight": "700"})
    layer.line(right + 36.0, top, right + 36.0, bottom, stroke=INK, **{"stroke-width": "1"})
    mid_y = (top + bottom) / 2
    layer.text(right + 32.0, mid_y, format_feet_inches(candidate.plot_depth_ft),
               **{"text-anchor": "middle", "font-size": "11", "font-weight": "700",
                  "transform": f"rotate(-90 {right + 32.0:.2f} {mid_y:.2f})"})


def _dimension_string(layer: _Canvas, stations: list[float], *, axis: str, line: float,
                      project, low: float, high: float, flip: bool) -> None:
    horizontal = axis == "x"
    if horizontal:
        layer.line(low, line, high, line, stroke=RULE, **{"stroke-width": "0.8"})
    else:
        layer.line(line, low, line, high, stroke=RULE, **{"stroke-width": "0.8"})

    for station in stations:
        position = project(station)
        if horizontal:
            layer.line(position, line - 4, position, line + 4, stroke=RULE,
                       **{"stroke-width": "0.8"})
        else:
            layer.line(line - 4, position, line + 4, position, stroke=RULE,
                       **{"stroke-width": "0.8"})

    for start, end in zip(stations, stations[1:], strict=False):
        length = end - start
        if length < 0.75:
            continue  # too short to letter; the tick still shows the station
        midpoint = project((start + end) / 2.0)
        label = format_feet_inches(length)
        if horizontal:
            layer.text(midpoint, line - 5.5, label,
                       **{"text-anchor": "middle", "font-size": "8", "fill": RULE})
        else:
            layer.text(line - 5.5, midpoint, label,
                       **{"text-anchor": "middle", "font-size": "8", "fill": RULE,
                          "transform": f"rotate(-90 {line - 5.5:.2f} {midpoint:.2f})"})


def _draw_north_arrow(canvas: _Canvas, candidate: LayoutCandidate, x: float, y: float) -> None:
    """North is up, always. The plot's facing is stated beside it in words.

    Rotating the sheet to the plot's orientation would be the other convention,
    but every Vaastu zone name on the drawing is written for north-up, and two
    competing norths on one sheet is how a kitchen ends up in the wrong corner.
    """
    layer = canvas.group(id="north")
    layer.path(f"M {x:.2f} {y - 30:.2f} L {x - 9:.2f} {y + 8:.2f} L {x:.2f} {y + 1:.2f} Z",
               fill=INK, stroke="none")
    layer.path(f"M {x:.2f} {y - 30:.2f} L {x + 9:.2f} {y + 8:.2f} L {x:.2f} {y + 1:.2f} Z",
               fill="#ffffff", stroke=INK, **{"stroke-width": "0.9"})
    layer.text(x, y + 21, "N", **{"text-anchor": "middle", "font-size": "12",
                                  "font-weight": "700"})


def _draw_scale_bar(canvas: _Canvas, x: float, y: float) -> None:
    layer = canvas.group(id="scale")
    foot = 12.0
    for index in range(10):
        layer.rect(x + index * foot, y, foot, 5.5,
                   fill=INK if index % 2 == 0 else "#ffffff",
                   stroke=INK, **{"stroke-width": "0.6"})
    layer.text(x, y + 17, "0", **{"font-size": "8", "fill": RULE})
    layer.text(x + 10 * foot, y + 17, "10 ft",
               **{"font-size": "8", "fill": RULE, "text-anchor": "end"})
    layer.text(x, y - 7, 'DRAWN AT 1" = 1\'-0"',
               **{"font-size": "8", "fill": FAINT, "letter-spacing": "0.6"})


# ------------------------------------------------------------------- panels


def _draw_panels(canvas: _Canvas, candidate: LayoutCandidate, ctx: SheetContext,
                 marks: list[dict[str, Any]], x: float, y: float, width: float) -> None:
    cursor = y + 8.0
    cursor = _area_statement(canvas, candidate, ctx, x, cursor, width)
    cursor = _room_schedule(canvas, candidate, x, cursor + 18.0, width)
    cursor = _opening_schedule(canvas, marks, x, cursor + 18.0, width)
    cursor = _vaastu_panel(canvas, ctx, x, cursor + 18.0, width)
    _notes_panel(canvas, candidate, ctx, x, cursor + 18.0, width)


def _panel_heading(canvas: _Canvas, x: float, y: float, width: float, title: str) -> float:
    canvas.text(x, y, title.upper(),
                **{"font-size": "10", "font-weight": "700", "letter-spacing": "1.2"})
    canvas.line(x, y + 5.0, x + width, y + 5.0, stroke=INK, **{"stroke-width": "1"})
    return y + 19.0


def _row(canvas: _Canvas, x: float, y: float, columns: Sequence[tuple[float, str]],
         *, weight: str = "400", colour: str = INK, size: str = "9.5") -> float:
    for offset, value in columns:
        anchor = "end" if offset < 0 else "start"
        canvas.text(x + abs(offset), y, value,
                    **{"font-size": size, "fill": colour, "font-weight": weight,
                       "text-anchor": anchor})
    return y + 13.0


def _area_statement(canvas: _Canvas, candidate: LayoutCandidate, ctx: SheetContext,
                    x: float, y: float, width: float) -> float:
    """Plot, built-up, coverage, FAR and open space -- the numbers a sanction asks for."""
    cursor = _panel_heading(canvas, x, y, width, "Area statement")

    plot_area = candidate.plot_width_ft * candidate.plot_depth_ft
    built = sum(_area(room) for room in candidate.rooms)
    covered = sum(
        _area(room) for room in candidate.rooms
        if _norm(room.room_type) not in ("balcony", "veranda", "courtyard")
    )
    coverage_pct = (covered / plot_area * 100.0) if plot_area else 0.0
    far = built / plot_area if plot_area else 0.0

    rows = [
        ("Plot area", f"{plot_area:,.1f} sq ft"),
        ("Built-up area", f"{built:,.1f} sq ft"),
        ("Ground coverage", f"{covered:,.1f} sq ft  ({coverage_pct:.1f}%)"),
        ("Floor area ratio", f"{far:.2f}"),
        ("Open / unbuilt", f"{max(0.0, plot_area - covered):,.1f} sq ft"),
    ]
    envelope = candidate.envelope
    if envelope:
        rows.insert(1, ("Buildable envelope", f"{float(envelope['area_sqft']):,.1f} sq ft"))

    for label, value in rows:
        cursor = _row(canvas, x, cursor, [(0.0, label), (-width, value)])

    if ctx.coverage_permitted_pct is not None:
        over = coverage_pct > ctx.coverage_permitted_pct + 0.05
        cursor = _row(
            canvas, x, cursor + 3.0,
            [(0.0, f"Permitted coverage {ctx.coverage_permitted_pct:.0f}%"),
             (-width, "EXCEEDED" if over else "within limit")],
            colour=ALERT if over else ACCENT, weight="700",
        )
    if ctx.far_permitted is not None:
        over = far > ctx.far_permitted + 0.005
        cursor = _row(
            canvas, x, cursor,
            [(0.0, f"Permitted FAR {ctx.far_permitted:.2f}"),
             (-width, "EXCEEDED" if over else "within limit")],
            colour=ALERT if over else ACCENT, weight="700",
        )
    return cursor


def _room_schedule(canvas: _Canvas, candidate: LayoutCandidate, x: float, y: float,
                   width: float) -> float:
    cursor = _panel_heading(canvas, x, y, width, "Room schedule")
    cursor = _row(canvas, x, cursor,
                  [(0.0, "Room"), (200.0, "Size"), (-width, "Area")],
                  weight="700", size="8.5", colour=RULE)

    for room in sorted(candidate.rooms, key=lambda item: (-_area(item), item.room_type)):
        cursor = _row(canvas, x, cursor, [
            (0.0, _title(room.room_type)),
            (200.0, f"{format_feet_inches(room.width_ft)} x {format_feet_inches(room.height_ft)}"),
            (-width, f"{_area(room):.1f}"),
        ])

    canvas.line(x, cursor - 9.0, x + width, cursor - 9.0, stroke=FAINT,
                **{"stroke-width": "0.6"})
    total = sum(_area(room) for room in candidate.rooms)
    return _row(canvas, x, cursor + 3.0,
                [(0.0, f"Total, {len(candidate.rooms)} spaces"), (-width, f"{total:.1f} sq ft")],
                weight="700")


def _opening_schedule(canvas: _Canvas, marks: list[dict[str, Any]], x: float, y: float,
                      width: float) -> float:
    cursor = _panel_heading(canvas, x, y, width, "Door and window schedule")
    if not marks:
        return _row(canvas, x, cursor, [(0.0, "No openings placed.")], colour=ALERT)

    cursor = _row(canvas, x, cursor,
                  [(0.0, "Mark"), (55.0, "Type"), (150.0, "Location"), (-width, "Size (w x h)")],
                  weight="700", size="8.5", colour=RULE)
    for mark in marks:
        cursor = _row(canvas, x, cursor, [
            (0.0, mark["mark"]),
            (55.0, mark["kind"]),
            (150.0, mark["room"]),
            (-width, f"{format_feet_inches(mark['width_ft'])} x "
                     f"{format_feet_inches(mark['height_ft'])}"),
        ])
    return cursor


def _vaastu_panel(canvas: _Canvas, ctx: SheetContext, x: float, y: float, width: float) -> float:
    """Score, then every deviation, then the remedy for each.

    The remedies are the reason this panel exists. A layout on a real plot
    cannot always satisfy every zone rule, and the useful answer in that case is
    not a lower score -- it is "the kitchen could not go south-east, so put the
    hob in the south-east corner of the kitchen you have".
    """
    cursor = _panel_heading(canvas, x, y, width, "Vaastu assessment")

    if ctx.vaastu_score is not None:
        cursor = _row(canvas, x, cursor,
                      [(0.0, "Compliance score"), (-width, f"{ctx.vaastu_score:.0f} / 100")],
                      weight="700")

    if not ctx.vaastu_findings:
        cursor = _row(canvas, x, cursor,
                      [(0.0, "No zone deviations recorded for the placed rooms.")], colour=ACCENT)
    else:
        for finding in ctx.vaastu_findings:
            severity = str(finding.get("severity", "deviation"))
            cursor = _row(
                canvas, x, cursor + 2.0,
                [(0.0, f"{_title(str(finding.get('room_type', 'room')))} - "
                       f"in {finding.get('zone', 'unknown')}"),
                 (-width, severity)],
                weight="700", colour=ALERT if severity == "hard" else "#b45309",
            )

    if ctx.vaastu_remedies:
        cursor += 6.0
        cursor = _row(canvas, x, cursor, [(0.0, "REMEDIES")],
                      weight="700", size="8.5", colour=RULE)
        for remedy in ctx.vaastu_remedies:
            room = _title(str(remedy.get("room_type", "")))
            for line in _wrap(f"{room}: {remedy.get('suggestion', '')}", 62):
                cursor = _row(canvas, x, cursor, [(0.0, line)], size="8.5", colour=INK)
    return cursor


def _notes_panel(canvas: _Canvas, candidate: LayoutCandidate, ctx: SheetContext,
                 x: float, y: float, width: float) -> float:
    cursor = _panel_heading(canvas, x, y, width, "Notes, limits and provenance")

    if candidate.quality_note:
        note = candidate.quality_note
        relaxed = "NO SETBACK" in note or "NO PROPORTION" in note
        for line in _wrap(note, 62):
            cursor = _row(canvas, x, cursor, [(0.0, line)], size="8.5",
                          colour=ALERT if relaxed else INK,
                          weight="700" if relaxed else "400")
        cursor += 4.0

    envelope = candidate.envelope or {}
    if envelope.get("relaxation_note"):
        for line in _wrap(str(envelope["relaxation_note"]), 62):
            cursor = _row(canvas, x, cursor, [(0.0, line)], size="8.5", colour=ALERT,
                          weight="700")
        cursor += 4.0

    for issue in candidate.opening_issues:
        for line in _wrap(issue, 62):
            cursor = _row(canvas, x, cursor, [(0.0, line)], size="8.5", colour=ALERT)
        cursor += 3.0

    for finding in ctx.code_findings:
        text = f"{_title(str(finding.get('room_type', '')))}: {finding.get('detail', '')}"
        for line in _wrap(text, 62):
            cursor = _row(canvas, x, cursor, [(0.0, line)], size="8.5", colour="#b45309")
        cursor += 3.0

    for note in ctx.assumptions:
        for line in _wrap(f"Assumed: {note}", 62):
            cursor = _row(canvas, x, cursor, [(0.0, line)], size="8.5", colour=RULE)

    for note in ctx.provenance_notes:
        for line in _wrap(note, 68):
            cursor = _row(canvas, x, cursor, [(0.0, line)], size="7.8", colour=FAINT)
        cursor += 2.0

    return cursor


def _draw_title_block(canvas: _Canvas, candidate: LayoutCandidate, ctx: SheetContext,
                      x: float, baseline: float, width: float) -> None:
    height = 74.0
    top = baseline - height
    canvas.rect(x, top, width, height, fill="#fbfaf7", stroke=INK, **{"stroke-width": "1.2"})
    canvas.line(x + width * 0.52, top, x + width * 0.52, baseline, stroke=INK,
                **{"stroke-width": "1"})

    canvas.text(x + 16, top + 26, ctx.drawing_title,
                **{"font-size": "15", "font-weight": "700", "letter-spacing": "1"})
    canvas.text(x + 16, top + 46, ctx.project_name, **{"font-size": "11", "fill": RULE})
    canvas.text(x + 16, top + 62,
                f"Plot {format_feet_inches(candidate.plot_width_ft)} x "
                f"{format_feet_inches(candidate.plot_depth_ft)}",
                **{"font-size": "9", "fill": FAINT})

    right = x + width * 0.52 + 16
    canvas.text(right, top + 22, f"Revision {ctx.revision}", **{"font-size": "9", "fill": RULE})
    if ctx.prepared_on:
        canvas.text(right, top + 38, f"Date {ctx.prepared_on}", **{"font-size": "9", "fill": RULE})
    canvas.text(right, top + 54,
                "Computer-generated planning drawing. Not for construction; structural, "
                "plumbing and electrical design and municipal sanction remain with a licensed "
                "professional.",
                **{"font-size": "7.4", "fill": FAINT})


def _wrap(text: str, width: int) -> list[str]:
    """Greedy word wrap. SVG has no flow text, so lines are placed by hand."""
    words = str(text).split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= width:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines
