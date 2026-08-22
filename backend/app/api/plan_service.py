"""One brief in, one finished plan out -- and the loop that improves it.

``/generate`` was built to return a shortlist for a person to choose between.
That is a reasonable product and it is not the one being asked for here: a
client wants *the* plan for their brief, drawn properly, with the reasoning
attached, and then wants to say what is wrong with it and get a better one.

This module is that shape:

* :func:`build_plan` -- solve, score, draw the sheet, assemble the reasoning
  into one object. The solver still explores several candidates internally,
  because comparing is how it finds the best one; only the winner comes out.
* :func:`apply_refinement` -- free-text feedback plus the current spec produce
  a *revised* spec, which goes back through :func:`build_plan`. Refinement is
  re-solving under changed requirements, never nudging geometry: a plan edited
  by hand stops being a plan the constraints vouch for.
* :func:`learn_from_refinement` -- the same correction, distilled into parser
  guidance so the next brief starts closer.

The refinement parser is the only LLM call here, it maps text onto a fixed
vocabulary of edits, and it is bounded: anything it returns that is not a known
edit on a known room type is dropped with a note rather than applied.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.kb.room_types import canonical_room_types
from app.llm.client import LLMClient, LLMClientError
from app.parser.prompt_memory import distil_lessons, load_memory, remember, save_memory
from app.render.plan_sheet import SheetContext, render_plan_sheet
from app.render.svg_renderer import render_layout_svg
from app.scoring.report import LayoutReport, build_layout_reports
from app.solver.layout_solver import ROOM_TARGET_DEFAULTS as DEFAULT_TARGET_SQFT
from app.solver.models import LayoutCandidate, SolverInput, SolverResult

logger = logging.getLogger(__name__)

#: How many layouts the solver explores before one is returned. More than one,
#: because the ranking is what makes the answer *the best* rather than merely
#: feasible; small, because each extra candidate costs a full solve.
INTERNAL_CANDIDATES = 3


class RefinementError(RuntimeError):
    """Raised when feedback cannot be turned into a change to the brief."""


@dataclass
class PlanResult:
    """One finished plan: the drawing, the numbers, and why it looks like this."""

    candidate: LayoutCandidate
    report: LayoutReport
    sheet_svg: str
    plan_svg: str
    vaastu_findings: list[dict[str, Any]] = field(default_factory=list)
    vaastu_remedies: list[dict[str, Any]] = field(default_factory=list)
    provenance_notes: list[str] = field(default_factory=list)
    compromises: list[str] = field(default_factory=list)
    considered: int = 0


# ------------------------------------------------------------------ building


def build_plan(
    requirement_spec: dict[str, Any],
    *,
    solver: Any,
    standards_kb: Any,
    vaastu_kb: Any,
    city: str | None = None,
    grid_resolution_ft: float = 0.5,
    max_solve_time_seconds: float = 30.0,
    project_name: str = "Generated Plan",
    drawing_title: str = "PROPOSED GROUND FLOOR PLAN",
    revision: str = "A",
) -> tuple[PlanResult | None, SolverResult]:
    """Solve, score and draw. ``(None, result)`` when nothing satisfies the brief."""
    spec = dict(requirement_spec)
    if city is not None:
        spec["city"] = city

    solver_result: SolverResult = solver(
        SolverInput(requirement_spec=spec, grid_resolution_ft=grid_resolution_ft),
        spec,
        standards_kb,
        vaastu_kb,
        max_candidates=INTERNAL_CANDIDATES,
        max_solve_time_seconds=max_solve_time_seconds,
    )
    if solver_result.infeasible or not solver_result.candidates:
        return None, solver_result

    reports = build_layout_reports(solver_result.candidates, vaastu_kb, standards_kb, city=city)
    best_index = min(
        range(len(reports)), key=lambda index: reports[index].overall_rank
    )
    candidate = solver_result.candidates[best_index]
    report = reports[best_index]

    findings, remedies = _vaastu_narrative(report)
    result = PlanResult(
        candidate=candidate,
        report=report,
        plan_svg=render_layout_svg(candidate),
        sheet_svg="",
        vaastu_findings=findings,
        vaastu_remedies=remedies,
        provenance_notes=_provenance(candidate, report),
        compromises=_compromises(candidate, report),
        considered=len(solver_result.candidates),
    )
    result.sheet_svg = render_plan_sheet(
        candidate,
        SheetContext(
            project_name=project_name,
            drawing_title=drawing_title,
            revision=revision,
            prepared_on=date.today().isoformat(),
            vaastu_score=report.vaastu_score,
            vaastu_findings=findings,
            vaastu_remedies=remedies,
            code_findings=[
                {"room_type": check.room_type, "detail": check.message}
                for check in list(report.code_violations)[:6]
            ],
            provenance_notes=result.provenance_notes,
            assumptions=list(spec.get("assumptions_made") or [])[:4],
        ),
    )
    return result, solver_result


def _vaastu_narrative(report: LayoutReport) -> tuple[list[dict], list[dict]]:
    """Deviations and their remedies, flattened for the sheet and the API.

    Remedies are pulled out separately rather than left nested inside the
    findings because they are the part a client acts on. A plan on a real plot
    cannot honour every zone rule; the useful output is not a lower score, it is
    "this could not be placed south-east, so do *this* instead".
    """
    findings: list[dict[str, Any]] = []
    remedies: list[dict[str, Any]] = []

    for entry, severity in (
        *[(item, "hard") for item in report.vaastu_breakdown.hard_violations],
        *[(item, "minor") for item in report.vaastu_breakdown.minor_deviations],
    ):
        findings.append(
            {
                "room_type": entry.room_type,
                "zone": getattr(entry, "zone", ""),
                "severity": severity,
                "points_lost": getattr(entry, "points_lost", None),
            }
        )
        for suggestion in getattr(entry, "remedies", ()) or ():
            remedies.append(
                {
                    "room_type": entry.room_type,
                    "severity": severity,
                    "suggestion": suggestion,
                }
            )

    for violation in report.vaastu_breakdown.brahmasthan_violations:
        findings.append(
            {
                "room_type": getattr(violation, "room_type", "centre"),
                "zone": "center",
                "severity": "hard",
                "points_lost": None,
            }
        )
    return findings, remedies


def _provenance(candidate: LayoutCandidate, report: LayoutReport) -> list[str]:
    """Where the numbers came from, in the client's words rather than tiers.

    A setback that came from a transcribed municipal DCR and one that came from
    a national fallback are identical as numbers and completely different as
    commitments. If the sheet does not say which it had, the client has no way
    to know the drawing needs checking.
    """
    notes: list[str] = []
    envelope = candidate.envelope or {}
    if envelope.get("provenance_note"):
        notes.append(str(envelope["provenance_note"]))
    if not envelope:
        notes.append(
            "No setback rule was available for this plot size, so the layout was drawn "
            "to the plot line. Setbacks must be applied from the local development "
            "control regulations before this is used."
        )
    for check in list(report.code_unevaluated)[:4]:
        notes.append(f"Not checked -- {check.rule}: {check.message}")
    return notes


def _compromises(candidate: LayoutCandidate, report: LayoutReport) -> list[str]:
    """Everything the plan gave up, stated once, in plain words."""
    items: list[str] = []
    if candidate.quality_note and candidate.quality_tier != "full":
        items.append(candidate.quality_note)
    envelope = candidate.envelope or {}
    if envelope.get("relaxation_note"):
        items.append(str(envelope["relaxation_note"]))
    items.extend(candidate.opening_issues)
    if not candidate.optimality_proven:
        items.append(
            "The search hit its time limit before proving this the best arrangement. "
            "It is a good plan, not a provably optimal one -- allow more solve time "
            "if that distinction matters."
        )
    if not report.code_compliance_pass and not report.code_violations:
        items.append(
            "Compliance could not be certified: nothing failed, but some clauses this "
            "brief needs are not transcribed in the knowledge base, so they were not "
            "checked at all."
        )
    return items


# ---------------------------------------------------------------- refinement

_EDIT_SCHEMA = """{
  "changes": [
    {"op": "add_room",     "room_type": string, "count": number,
     "priority": "must_have"|"nice_to_have", "target_area_sqft": number|null},
    {"op": "remove_room",  "room_type": string},
    {"op": "set_count",    "room_type": string, "count": number},
    {"op": "set_area",     "room_type": string, "target_area_sqft": number},
    {"op": "scale_area",   "room_type": string, "factor": number},
    {"op": "set_priority", "room_type": string, "priority": "must_have"|"nice_to_have"},
    {"op": "set_adjacency","room_type": string, "adjacent_to": [string]},
    {"op": "set_facing",   "facing_direction": "N"|"S"|"E"|"W"|"NE"|"NW"|"SE"|"SW"},
    {"op": "set_plot",     "width_ft": number, "depth_ft": number},
    {"op": "note",         "text": string}
  ],
  "unhandled": [string]
}"""

_REFINE_RULES = """Rules:
1) Express the feedback ONLY as operations from the schema. Invent no other op.
2) room_type must be one of the canonical types listed below. Map synonyms onto
   them ("hall" -> living_room, "puja" -> pooja_room, "store" -> store_room).
3) Change only what the feedback asks for. Do not restate unchanged requirements.
3a) Vague size feedback is a "scale_area", not a "note". "a bit bigger" is
   factor 1.2, "bigger" 1.4, "much bigger" 1.8; "a bit smaller" 0.85,
   "smaller" 0.7, "much smaller" 0.55. Use "set_area" only when the client
   states an actual figure. Never invent a square-foot number for a vague ask.
4) Anything you cannot express as an operation goes in "unhandled", verbatim.
5) Never change plot dimensions or facing unless the feedback states them
   explicitly. A request for more space is a room change, not a bigger plot.
6) Return strict JSON only. No markdown, no commentary."""


def build_refinement_prompt(feedback: str, requirement_spec: dict[str, Any]) -> str:
    vocabulary = ", ".join(sorted(canonical_room_types()))
    current = json.dumps(
        {"plot": requirement_spec.get("plot", {}), "rooms": requirement_spec.get("rooms", [])},
        indent=2,
    )
    return (
        "A client has reviewed a generated floor plan and asked for changes. "
        "Convert their words into edits to the requirement specification.\n"
        f"Schema:\n{_EDIT_SCHEMA}\n"
        f"{_REFINE_RULES}\n"
        f"Canonical room types: {vocabulary}\n"
        f"Current specification:\n{current}\n"
        f"Client feedback:\n{feedback}"
    )


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def parse_refinement(feedback: str, requirement_spec: dict[str, Any], client: LLMClient) -> dict:
    """Feedback -> a validated change list. Raises when it cannot be read."""
    try:
        raw = client.extract_json(build_refinement_prompt(feedback, requirement_spec))
    except LLMClientError as exc:
        raise RefinementError(f"the feedback could not be interpreted: {exc}") from exc

    text = _strip_fences(raw)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise RefinementError(
                "the model did not return a change list for this feedback"
            ) from None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise RefinementError("the change list was not valid JSON") from exc

    if not isinstance(payload, dict):
        raise RefinementError("the change list must be a JSON object")
    return payload


def apply_refinement(
    requirement_spec: dict[str, Any],
    feedback: str,
    client: LLMClient,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Return ``(revised_spec, applied_descriptions, unhandled_notes)``.

    Every operation is checked against the canonical vocabulary and the schema
    before it touches the spec, and a rejected one becomes a note the client
    sees rather than a silent no-op. That boundary is the point: an LLM reading
    free text is the right tool for "what did they mean", and the wrong tool to
    trust with "what shall we change", so it proposes and this function decides.
    """
    payload = parse_refinement(feedback, requirement_spec, client)
    revised = json.loads(json.dumps(requirement_spec))  # deep copy, JSON-safe
    revised.setdefault("plot", {})
    rooms: list[dict[str, Any]] = list(revised.get("rooms") or [])

    vocabulary = canonical_room_types()
    applied: list[str] = []
    unhandled: list[str] = [
        str(item) for item in (payload.get("unhandled") or []) if str(item).strip()
    ]

    def _find(room_type: str) -> dict[str, Any] | None:
        for room in rooms:
            if str(room.get("room_type")) == room_type:
                return room
        return None

    for change in payload.get("changes") or []:
        if not isinstance(change, dict):
            continue
        op = str(change.get("op", ""))
        room_type = str(change.get("room_type", "")).strip().lower()

        if op in {"add_room", "remove_room", "set_count", "set_area", "scale_area",
                  "set_priority", "set_adjacency"} and room_type not in vocabulary:
            unhandled.append(
                f"'{op}' referred to '{room_type or '(missing)'}', which is not a room "
                f"type this system plans. Rename it to a known type and ask again."
            )
            continue

        if op == "add_room":
            count = max(1, int(change.get("count") or 1))
            existing = _find(room_type)
            if existing is not None:
                existing["count"] = int(existing.get("count", 1)) + count
                applied.append(f"increased {room_type} to {existing['count']}")
                continue
            entry: dict[str, Any] = {
                "room_type": room_type,
                "count": count,
                "priority": str(change.get("priority") or "must_have"),
                "adjacency_preferences": [],
            }
            if isinstance(change.get("target_area_sqft"), int | float):
                entry["target_area_sqft"] = float(change["target_area_sqft"])
            rooms.append(entry)
            applied.append(f"added {count} x {room_type}")

        elif op == "remove_room":
            before = len(rooms)
            rooms = [room for room in rooms if str(room.get("room_type")) != room_type]
            if len(rooms) < before:
                applied.append(f"removed {room_type}")
            else:
                unhandled.append(f"there was no {room_type} in the brief to remove")

        elif op == "set_count":
            count = int(change.get("count") or 0)
            room = _find(room_type)
            if room is None:
                unhandled.append(f"cannot set a count for {room_type}; it is not in the brief")
            elif count <= 0:
                rooms = [item for item in rooms if str(item.get("room_type")) != room_type]
                applied.append(f"removed {room_type}")
            else:
                room["count"] = count
                applied.append(f"set {room_type} count to {count}")

        elif op == "set_area":
            area = change.get("target_area_sqft")
            room = _find(room_type)
            if room is None or not isinstance(area, int | float) or area <= 0:
                unhandled.append(f"could not set a target area for {room_type}")
            else:
                room["target_area_sqft"] = float(area)
                applied.append(f"set {room_type} target area to {float(area):.0f} sq ft")

        elif op == "scale_area":
            # "A bit bigger" is the commonest kind of feedback there is, and the
            # schema had no way to say it -- so it arrived as a note, which
            # changes nothing. A multiplier keeps the client's vagueness intact
            # instead of making the model invent a square-foot figure.
            factor = change.get("factor")
            room = _find(room_type)
            if room is None or not isinstance(factor, int | float) or not 0.2 <= factor <= 4.0:
                unhandled.append(
                    f"could not resize {room_type}; a scale factor must be between "
                    f"0.2 and 4.0 and the room must be in the brief"
                )
            else:
                current = room.get("target_area_sqft")
                if current is None:
                    current = DEFAULT_TARGET_SQFT.get(room_type, 100.0)
                updated = round(float(current) * float(factor), 1)
                room["target_area_sqft"] = updated
                direction = "increased" if factor > 1 else "reduced"
                applied.append(f"{direction} {room_type} to about {updated:.0f} sq ft")

        elif op == "set_priority":
            priority = str(change.get("priority") or "")
            room = _find(room_type)
            if room is None or priority not in {"must_have", "nice_to_have"}:
                unhandled.append(f"could not set a priority for {room_type}")
            else:
                room["priority"] = priority
                applied.append(f"marked {room_type} as {priority.replace('_', '-')}")

        elif op == "set_adjacency":
            targets = [
                str(item).strip().lower()
                for item in (change.get("adjacent_to") or [])
                if str(item).strip().lower() in vocabulary
            ]
            room = _find(room_type)
            if room is None or not targets:
                unhandled.append(f"could not set adjacency for {room_type}")
            else:
                room["adjacency_preferences"] = targets
                applied.append(f"placed {room_type} next to {', '.join(targets)}")

        elif op == "set_facing":
            facing = str(change.get("facing_direction") or "").upper()
            if facing not in {"N", "S", "E", "W", "NE", "NW", "SE", "SW"}:
                unhandled.append(f"'{facing}' is not a compass direction this system reads")
            else:
                revised["plot"]["facing_direction"] = facing
                applied.append(f"set the plot facing to {facing}")

        elif op == "set_plot":
            width, depth = change.get("width_ft"), change.get("depth_ft")
            if not all(isinstance(value, int | float) and value > 0 for value in (width, depth)):
                unhandled.append("plot dimensions must both be positive numbers")
            else:
                revised["plot"]["width_ft"] = float(width)
                revised["plot"]["depth_ft"] = float(depth)
                revised["plot"]["total_area_sqft"] = float(width) * float(depth)
                applied.append(f"set the plot to {float(width):.0f} x {float(depth):.0f} ft")

        elif op == "note":
            text = str(change.get("text") or "").strip()
            if text:
                revised["notes"] = f"{revised.get('notes', '')}\n{text}".strip()
                applied.append("recorded a note against the brief")

        else:
            unhandled.append(f"'{op}' is not an operation this system can carry out")

    revised["rooms"] = rooms
    if not applied:
        raise RefinementError(
            "nothing in that feedback could be turned into a change to the brief. "
            + (" ".join(unhandled) if unhandled else "Try naming a room and what to do with it.")
        )
    return revised, applied, unhandled


def learn_from_refinement(
    *,
    feedback: str,
    before: dict[str, Any],
    after: dict[str, Any],
    path: Any = None,
) -> list[str]:
    """Fold this correction into the parser's learned guidance.

    Never raises. Learning is a side benefit of a refinement, and a plan the
    client is waiting for must not fail because a preferences file could not be
    written.
    """
    try:
        lessons = distil_lessons(feedback_text=feedback, before=before, after=after)
        if not lessons:
            return []
        memory, added = remember(load_memory(path), lessons, origin="plan_refinement")
        save_memory(memory, path)
        return added
    except Exception as exc:  # noqa: BLE001 - see docstring
        logger.warning("could not record refinement lessons: %s", exc)
        return []
