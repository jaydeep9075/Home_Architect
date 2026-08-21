"""Regression tests for SVG wall closure and drawing extents."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from math import hypot
from xml.etree import ElementTree as ET

import pytest

from app.render.svg_renderer import DRAWING_MARGIN_IN, ft_to_inches, render_layout_svg
from app.solver.models import LayoutCandidate, RoomPlacement

SVG_NS = {"svg": "http://www.w3.org/2000/svg"}


def _simple_candidate() -> LayoutCandidate:
    return LayoutCandidate(
        rooms=[
            RoomPlacement(
                room_type="bed_room",
                x_ft=0.0,
                y_ft=0.0,
                width_ft=10.0,
                height_ft=10.0,
                door_positions=[{"x_ft": 5.0, "y_ft": 0.0, "wall": "S"}],
            ),
            RoomPlacement(
                room_type="living_room",
                x_ft=10.0,
                y_ft=0.0,
                width_ft=10.0,
                height_ft=10.0,
                door_positions=[{"x_ft": 15.0, "y_ft": 10.0, "wall": "N"}],
            ),
        ],
        plot_width_ft=20.0,
        plot_depth_ft=10.0,
    )


def test_svg_viewbox_matches_plot_plus_margins() -> None:
    candidate = _simple_candidate()

    svg_text = render_layout_svg(candidate)
    root = ET.fromstring(svg_text)
    view_box = root.attrib["viewBox"]
    _, _, width_text, height_text = view_box.split()

    expected_width = ft_to_inches(candidate.plot_width_ft) + (2.0 * DRAWING_MARGIN_IN)
    expected_height = ft_to_inches(candidate.plot_depth_ft) + (2.0 * DRAWING_MARGIN_IN)

    assert float(width_text) == pytest.approx(expected_width, abs=0.01)
    assert float(height_text) == pytest.approx(expected_height, abs=0.01)


def test_wall_endpoints_close_on_shared_grid_nodes() -> None:
    candidate = _simple_candidate()

    svg_text = render_layout_svg(candidate)
    root = ET.fromstring(svg_text)
    wall_rects = root.findall(".//svg:rect[@class]", SVG_NS)

    endpoints_by_corner: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for rect in wall_rects:
        css_class = rect.attrib.get("class", "")
        if not css_class.startswith("wall"):
            continue

        x1 = float(rect.attrib["data-x1"])
        y1 = float(rect.attrib["data-y1"])
        x2 = float(rect.attrib["data-x2"])
        y2 = float(rect.attrib["data-y2"])
        p1 = (x1, y1)
        p2 = (x2, y2)
        endpoints_by_corner[(round(x1), round(y1))].append(p1)
        endpoints_by_corner[(round(x2), round(y2))].append(p2)

    shared_corners = [points for points in endpoints_by_corner.values() if len(points) >= 2]
    assert shared_corners

    tolerance_in = 0.1
    for points in shared_corners:
        deltas = [hypot(a[0] - b[0], a[1] - b[1]) for a, b in combinations(points, 2)]
        if deltas:
            assert max(deltas) < tolerance_in
