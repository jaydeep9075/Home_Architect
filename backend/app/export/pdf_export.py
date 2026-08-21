"""PDF export from rendered SVG layout."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from html import escape

from app.render.svg_renderer import format_feet_inches, render_layout_svg
from app.solver.models import LayoutCandidate


@dataclass(frozen=True)
class ProjectMetadata:
    project_name: str
    project_date: date | datetime | str
    plot_width_ft: float
    plot_depth_ft: float


SUPPORTED_SHEET_SIZES = {"A3", "A2"}


def export_layout_pdf(
    candidate: LayoutCandidate,
    metadata: ProjectMetadata,
    sheet_size: str = "A3",
) -> bytes:
    """Render a layout to PDF bytes using an HTML title sheet and embedded SVG."""
    normalized_sheet = sheet_size.upper()
    if normalized_sheet not in SUPPORTED_SHEET_SIZES:
        raise ValueError(f"Unsupported sheet size: {sheet_size}")

    try:
        from weasyprint import HTML
    except (ImportError, OSError) as exc:  # pragma: no cover - environment-specific dependency
      raise RuntimeError("WeasyPrint runtime is not available for PDF export") from exc

    svg_markup = render_layout_svg(candidate)
    date_text = _format_date(metadata.project_date)
    plot_text = (
        f"{format_feet_inches(metadata.plot_width_ft)} x "
        f"{format_feet_inches(metadata.plot_depth_ft)}"
    )

    html = f"""
<!doctype html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <style>
      @page {{
        size: {normalized_sheet} landscape;
        margin: 12mm;
      }}
      body {{
        margin: 0;
        font-family: Arial, sans-serif;
        color: #111827;
      }}
      .sheet {{
        border: 1px solid #111827;
        box-sizing: border-box;
        width: 100%;
        height: 100%;
        padding: 10mm;
        display: grid;
        grid-template-rows: 1fr auto;
        gap: 8mm;
      }}
      .drawing {{
        border: 1px solid #9ca3af;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
      }}
      .drawing svg {{
        width: 100%;
        height: 100%;
      }}
      .title-block {{
        border: 1px solid #111827;
        padding: 4mm;
        display: grid;
        grid-template-columns: 2fr 1fr 1fr;
        gap: 6mm;
        font-size: 10pt;
      }}
      .title {{
        font-size: 12pt;
        font-weight: 700;
      }}
      .label {{
        font-weight: 700;
      }}
    </style>
  </head>
  <body>
    <div class=\"sheet\">
      <div class=\"drawing\">{svg_markup}</div>
      <div class=\"title-block\">
        <div>
          <div class=\"title\">{escape(metadata.project_name)}</div>
          <div><span class=\"label\">Sheet:</span> Floor Plan</div>
        </div>
        <div>
          <div><span class=\"label\">Date:</span> {escape(date_text)}</div>
          <div><span class=\"label\">Paper:</span> {normalized_sheet}</div>
        </div>
        <div>
          <div><span class=\"label\">Plot:</span> {escape(plot_text)}</div>
          <div><span class=\"label\">Scale:</span> As indicated</div>
        </div>
      </div>
    </div>
  </body>
</html>
"""

    return HTML(string=html).write_pdf()


def _format_date(value: date | datetime | str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)
