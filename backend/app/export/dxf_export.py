"""DXF export for CAD-compatible wall and annotation entities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import io

import ezdxf

from app.render.svg_renderer import derive_wall_segments_in_inches, format_feet_inches, ft_to_inches
from app.solver.models import LayoutCandidate


@dataclass(frozen=True)
class ProjectMetadata:
    project_name: str
    project_date: date | datetime | str
    plot_width_ft: float
    plot_depth_ft: float


WALL_LAYER = "WALLS"
TEXT_LAYER = "TEXT"
DIMENSION_LAYER = "DIMENSIONS"


def export_layout_dxf(candidate: LayoutCandidate, metadata: ProjectMetadata) -> bytes:
    """Build CAD entities from layout geometry and return DXF bytes."""
    doc = ezdxf.new(dxfversion="R2010")
    _ensure_layer(doc, WALL_LAYER, color=7)
    _ensure_layer(doc, TEXT_LAYER, color=3)
    _ensure_layer(doc, DIMENSION_LAYER, color=5)

    msp = doc.modelspace()

    wall_segments = derive_wall_segments_in_inches(candidate)
    for wall in wall_segments:
        msp.add_line(
            (wall.x1_in, wall.y1_in),
            (wall.x2_in, wall.y2_in),
            dxfattribs={"layer": WALL_LAYER},
        )

    for room in candidate.rooms:
        center_x = ft_to_inches(room.x_ft + (room.width_ft / 2.0))
        center_y = ft_to_inches(room.y_ft + (room.height_ft / 2.0))
        label = (
            f"{room.room_type.replace('_', ' ').upper()}\\P"
            f"{format_feet_inches(room.width_ft)}x{format_feet_inches(room.height_ft)}"
        )
        msp.add_mtext(
            label,
            dxfattribs={"layer": TEXT_LAYER, "char_height": 8.0},
        ).set_location((center_x, center_y), attachment_point=5)

    _add_dimension_entities(msp, metadata)

    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


def _add_dimension_entities(msp: ezdxf.layouts.Modelspace, metadata: ProjectMetadata) -> None:
    width_in = ft_to_inches(metadata.plot_width_ft)
    depth_in = ft_to_inches(metadata.plot_depth_ft)
    offset = 24.0
    tick = 4.0

    # Bottom horizontal dimension line + extension lines.
    msp.add_line((0, 0), (0, -offset), dxfattribs={"layer": DIMENSION_LAYER})
    msp.add_line((width_in, 0), (width_in, -offset), dxfattribs={"layer": DIMENSION_LAYER})
    msp.add_line((0, -offset), (width_in, -offset), dxfattribs={"layer": DIMENSION_LAYER})
    msp.add_line((0, -offset - tick), (0, -offset + tick), dxfattribs={"layer": DIMENSION_LAYER})
    msp.add_line(
        (width_in, -offset - tick),
        (width_in, -offset + tick),
        dxfattribs={"layer": DIMENSION_LAYER},
    )

    msp.add_text(
        format_feet_inches(metadata.plot_width_ft),
        dxfattribs={"layer": DIMENSION_LAYER, "height": 6.0},
    ).set_placement((width_in / 2.0, -offset - 10.0), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)

    # Right-side vertical dimension line + extension lines.
    msp.add_line((width_in, 0), (width_in + offset, 0), dxfattribs={"layer": DIMENSION_LAYER})
    msp.add_line(
        (width_in, depth_in),
        (width_in + offset, depth_in),
        dxfattribs={"layer": DIMENSION_LAYER},
    )
    msp.add_line(
        (width_in + offset, 0),
        (width_in + offset, depth_in),
        dxfattribs={"layer": DIMENSION_LAYER},
    )
    msp.add_line(
        (width_in + offset - tick, 0),
        (width_in + offset + tick, 0),
        dxfattribs={"layer": DIMENSION_LAYER},
    )
    msp.add_line(
        (width_in + offset - tick, depth_in),
        (width_in + offset + tick, depth_in),
        dxfattribs={"layer": DIMENSION_LAYER},
    )
    msp.add_text(
        format_feet_inches(metadata.plot_depth_ft),
        dxfattribs={"layer": DIMENSION_LAYER, "height": 6.0, "rotation": 90.0},
    ).set_placement(
        (width_in + offset + 10.0, depth_in / 2.0),
        align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER,
    )


def _ensure_layer(doc: ezdxf.document.Drawing, name: str, color: int) -> None:
    if name in doc.layers:
        return
    doc.layers.new(name, dxfattribs={"color": color})
