"""The drawing sheet: what has to be on it for it to be usable off the screen."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from app.render.plan_sheet import SheetContext, render_plan_sheet
from app.solver.models import LayoutCandidate, RoomPlacement
from app.solver.openings import place_openings

SVG_NS = "http://www.w3.org/2000/svg"


def _room(room_type: str, x: float, y: float, w: float, h: float) -> RoomPlacement:
    return RoomPlacement(room_type=room_type, x_ft=x, y_ft=y, width_ft=w, height_ft=h)


def _candidate() -> LayoutCandidate:
    candidate = LayoutCandidate(
        rooms=[
            _room("living_room", 0.0, 16.0, 14.0, 14.0),
            _room("corridor", 14.0, 5.0, 4.0, 25.0),
            _room("master_bedroom", 0.0, 5.0, 14.0, 11.0),
            _room("kitchen", 18.0, 5.0, 12.0, 12.0),
            _room("toilet", 18.0, 17.0, 12.0, 13.0),
        ],
        plot_width_ft=30.0,
        plot_depth_ft=40.0,
        quality_tier="full",
        quality_note="Setbacks held, room proportions held, footprint essentially solid.",
        envelope={
            "x0_ft": 0.0, "y0_ft": 5.0, "x1_ft": 30.0, "y1_ft": 30.0,
            "width_ft": 30.0, "depth_ft": 25.0, "area_sqft": 750.0,
            "setbacks_ft": {"north": 10.0, "south": 5.0, "east": 0.0, "west": 0.0},
            "provenance_tier": "unverified",
            "provenance_note": "a national baseline, not your municipality's rule",
            "source": "test", "authority": "Test", "relaxed": False, "relaxation_note": None,
        },
    )
    place_openings(candidate, facing_direction="N")
    return candidate


def _text(svg: str) -> str:
    return " ".join(
        node.text or "" for node in ET.fromstring(svg).iter() if (node.text or "").strip()
    )


def test_the_sheet_is_well_formed_svg_with_no_external_references() -> None:
    """It has to survive being downloaded and opened on its own."""
    svg = render_plan_sheet(_candidate())
    root = ET.fromstring(svg)

    assert root.tag == f"{{{SVG_NS}}}svg"
    assert "viewBox" in root.attrib
    for attribute in ("href", "src", "{http://www.w3.org/1999/xlink}href"):
        assert not root.iter() or all(attribute not in node.attrib for node in root.iter())


def test_room_labels_carry_the_area_not_just_the_size() -> None:
    """Area is what a room gets compared and costed by."""
    text = _text(render_plan_sheet(_candidate()))
    assert "LIVING ROOM" in text
    assert "sq ft" in text


def test_the_running_dimensions_include_a_length_for_each_room_edge() -> None:
    """Every wall length has to be readable without scaling off with a ruler."""
    candidate = _candidate()
    text = _text(render_plan_sheet(candidate))

    # The corridor is 4 ft wide and starts at x=14; that station must produce a
    # dimension of 4'0" on the horizontal string.
    assert "4'0\"" in text
    assert "30'0\"" in text  # the overall width
    assert "40'0\"" in text  # the overall depth


def test_the_area_statement_reports_coverage_and_far() -> None:
    text = _text(render_plan_sheet(_candidate()))
    for label in ("Plot area", "Built-up area", "Ground coverage", "Floor area ratio",
                  "Open / unbuilt", "Buildable envelope"):
        assert label in text


def test_permitted_limits_are_called_out_when_exceeded() -> None:
    context = SheetContext(coverage_permitted_pct=20.0, far_permitted=0.2)
    text = _text(render_plan_sheet(_candidate(), context))
    assert "EXCEEDED" in text


def test_permitted_limits_read_as_within_when_they_are() -> None:
    context = SheetContext(coverage_permitted_pct=95.0, far_permitted=3.0)
    text = _text(render_plan_sheet(_candidate(), context))
    assert "within limit" in text
    assert "EXCEEDED" not in text


def test_every_room_appears_in_the_schedule_however_small() -> None:
    """A room too small to letter on the plan still has to be listed somewhere."""
    candidate = _candidate()
    candidate.rooms.append(_room("pooja_room", 14.0, 2.0, 3.0, 3.0))
    text = _text(render_plan_sheet(candidate))

    assert "Pooja Room" in text
    assert f"Total, {len(candidate.rooms)} spaces" in text


def test_doors_and_windows_are_scheduled_with_marks() -> None:
    text = _text(render_plan_sheet(_candidate()))
    assert "DOOR AND WINDOW SCHEDULE" in text.upper()
    assert "MD" in text, "the main entrance should carry its own mark"


def test_the_vaastu_panel_shows_remedies_when_a_zone_could_not_be_honoured() -> None:
    """The remedy is the actionable half; a lower score on its own is not advice."""
    context = SheetContext(
        vaastu_score=64.0,
        vaastu_findings=[{"room_type": "kitchen", "zone": "northeast", "severity": "hard"}],
        vaastu_remedies=[
            {"room_type": "kitchen", "severity": "hard",
             "suggestion": "Place the hob in the south-east corner of the kitchen."}
        ],
    )
    text = _text(render_plan_sheet(_candidate(), context))

    assert "64 / 100" in text
    assert "REMEDIES" in text
    assert "south-east corner" in text


def test_a_relaxed_plan_says_so_on_the_sheet() -> None:
    """A relaxed plan that does not announce it is worse than no plan."""
    candidate = _candidate()
    candidate.quality_tier = "setbacks_released"
    candidate.quality_note = (
        "NO SETBACK COMPLIANCE. The brief does not fit inside the setbacks this "
        "plot's rules require, so the plan was drawn to the plot line."
    )
    text = _text(render_plan_sheet(candidate))
    assert "NO SETBACK COMPLIANCE" in text


def test_unreachable_rooms_are_printed_on_the_drawing() -> None:
    candidate = _candidate()
    candidate.opening_issues = ["These rooms do not touch any other room: store_room."]
    assert "store_room" in _text(render_plan_sheet(candidate))


def test_the_setback_strip_is_drawn_and_labelled() -> None:
    text = _text(render_plan_sheet(_candidate()))
    assert "NORTH SETBACK" in text
    assert "SOUTH SETBACK" in text
    assert "EAST SETBACK" not in text, "a zero setback has no strip to label"


def test_the_vaastu_grid_names_all_nine_sectors() -> None:
    text = _text(render_plan_sheet(_candidate()))
    for zone in ("NORTHWEST", "NORTH", "NORTHEAST", "WEST", "CENTER", "EAST",
                 "SOUTHWEST", "SOUTH", "SOUTHEAST"):
        assert zone in text


def test_the_title_block_carries_the_not_for_construction_notice() -> None:
    text = _text(render_plan_sheet(_candidate(), SheetContext(project_name="Demo House")))
    assert "Demo House" in text
    assert "Not for construction" in text


def test_a_candidate_with_no_envelope_still_renders() -> None:
    """No setback band resolvable is a real state, not a crash."""
    candidate = _candidate()
    candidate.envelope = None
    text = _text(render_plan_sheet(candidate))
    assert "Plot area" in text
    assert "Buildable envelope" not in text


def test_an_empty_layout_does_not_raise() -> None:
    empty = LayoutCandidate(rooms=[], plot_width_ft=30.0, plot_depth_ft=40.0)
    assert ET.fromstring(render_plan_sheet(empty)) is not None
