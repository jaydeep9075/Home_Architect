"""HTTP routers -- the one place every phase is joined up.

The pipeline in the README, as five endpoints:

``POST /requirements``            brief -> :class:`RequirementSpec` (Phase 3.3)
``POST /generate``                spec -> ranked, scored, rendered candidates
                                  (Phases 1, 2, 4.6, 5, 6, logged by Phase 8)
``POST /layouts/{id}/edit``       a hand edit from the canvas (Phase 7a),
                                  re-validated, re-scored and re-rendered
``POST /layouts/{id}/select``     which candidate the customer chose
``POST /layouts/{id}/export/...`` PDF / DXF of the current layout (Phase 7b)

Three properties of this module are load-bearing:

* **An impossible brief is a 422, never an empty 200.** A caller reading the
  status code has to be able to tell "no layout satisfies this" from "here are
  zero layouts, oddly", and only one of those two answers is worth showing a
  customer. The infeasibility report from Phase 4 travels in the body.
* **A hand edit gets the solver's own hard constraints re-checked.** Boundary,
  overlap, minimum size and circulation are re-derived with Shapely in
  :mod:`app.api.edit_validation` and the edit is rejected if any of them now
  fails. An edit that skipped validation because a human made it is exactly how
  an unbuildable plan reaches a sanctioning authority.
* **Every generation, selection, edit and export is logged before the response
  goes out.** The Phase 8 tables are the training corpus for later rule-weight
  tuning, and their value depends entirely on the four event types lining up
  through ``generation_event_id`` and ``selection_event_id``. A failed
  generation is never written as a successful one; it is not written at all.

No LLM sits anywhere in the generation path. The two model calls this module can
make -- requirement parsing and the plain-language summary -- both happen at the
edges, and the summary's failure never takes a computed layout down with it.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import (
    LayoutSolver,
    get_feedback_session,
    get_layout_solver,
    get_llm_client_dependency,
    get_standards_kb_dependency,
    get_vaastu_kb_dependency,
    kb_fingerprint,
)
from app.api.edit_validation import EditValidationResult, validate_edited_layout
from app.api.layout_state import LayoutStore, StoredCandidate, StoredLayout
from app.config import get_settings
from app.export.dxf_export import ProjectMetadata as DxfMetadata
from app.export.dxf_export import export_layout_dxf
from app.export.pdf_export import ProjectMetadata as PdfMetadata
from app.export.pdf_export import export_layout_pdf
from app.feedback.logger import log_edit, log_final_layout, log_generation, log_selection
from app.kb.standards_loader import StandardNotFoundError, StandardsKBError, StandardsKnowledgeBase
from app.kb.vaastu_loader import VaastuKBError, VaastuKnowledgeBase
from app.llm.client import LLMClient
from app.models import RequirementSpec
from app.parser.requirement_parser import extract_requirements_from_text
from app.render.svg_renderer import render_layout_svg
from app.rules.priority import (
    CandidateRule,
    ConflictResolution,
    RuleCategory,
    UnresolvableConflictError,
    resolve_all,
    standards_candidate,
    vaastu_candidate,
)
from app.scoring.explainer import explain_layout
from app.scoring.report import LayoutReport, build_layout_report, build_layout_reports
from app.solver.models import LayoutCandidate, RoomPlacement, SolverInput, SolverResult

logger = logging.getLogger(__name__)

#: 422 as a literal: Starlette renamed its constant and deprecated the old
#: spelling, and the number is the stable half of that pair.
_HTTP_422 = 422
_SQFT_PER_SQM = 10.7639

router = APIRouter()

#: Live layouts, keyed by the ``layout_id`` ``/generate`` returns.
LAYOUT_STORE = LayoutStore()


def get_layout_store() -> LayoutStore:
    """The process-wide layout store (overridable in tests)."""
    return LAYOUT_STORE


# --------------------------------------------------------------------------- schemas


class RequirementsRequest(BaseModel):
    """A free-text client brief."""

    text: str


class RuleOverrideResponse(BaseModel):
    """A rule that lost a precedence contest, with the reason it existed."""

    rule_id: str
    category: str
    requirement: str
    rationale: str
    source: str
    provenance_tier: str | None = None
    overridden_by: str
    explanation: str


class RuleResolutionResponse(BaseModel):
    """What governs one ``(room_type, subject)`` after conflict resolution."""

    room_type: str
    subject: str
    winning_rule_id: str
    decided_by: str
    requirement: str
    source: str
    had_conflict: bool
    explanation: str
    overridden: list[RuleOverrideResponse] = Field(default_factory=list)


class CandidateResponse(BaseModel):
    """One scored, rendered candidate."""

    candidate_id: int
    rank: int
    rooms: list[RoomPlacement]
    plot_width_ft: float
    plot_depth_ft: float
    objective_score: float | None = None
    optimality_proven: bool
    report: LayoutReport
    svg: str
    plain_language_summary: str | None = None
    #: Set when the summary could not be produced. The report above is complete
    #: either way -- the summary is a rephrasing of it, never a source of fact.
    summary_unavailable_reason: str | None = None
    edited: bool = False


class GenerateResponse(BaseModel):
    """A successful generation: at least one candidate, all of them scored."""

    layout_id: str
    generation_event_id: int
    candidates: list[CandidateResponse]
    rule_resolutions: list[RuleResolutionResponse] = Field(default_factory=list)


class MissingStandardResponse(BaseModel):
    subject: str
    kb_file: str
    detail: str


class GeneratePreflightResponse(BaseModel):
    ready: bool
    missing_standards: list[MissingStandardResponse] = Field(default_factory=list)


class EditRequest(BaseModel):
    """The updated room list from the Phase 7a canvas."""

    rooms: list[RoomPlacement]
    #: Which candidate was edited. Defaults to the top-ranked one.
    candidate_id: int | None = None


class EditResponse(BaseModel):
    """An accepted edit: re-validated, re-scored, re-rendered."""

    layout_id: str
    candidate_id: int
    accepted: Literal[True] = True
    rooms: list[RoomPlacement]
    report: LayoutReport
    svg: str
    previous_vaastu_score: float
    vaastu_score: float
    vaastu_score_delta: float
    selection_event_id: int
    edit_event_ids: list[int] = Field(default_factory=list)
    #: Hard constraints that could not be decided because the knowledge base has
    #: no transcribed value for them. Not the same thing as "passed".
    unchecked_constraints: list[str] = Field(default_factory=list)


class SelectRequest(BaseModel):
    """Which candidate the customer picked."""

    candidate_id: int


class SelectResponse(BaseModel):
    layout_id: str
    candidate_id: int
    rank: int
    selection_event_id: int
    generation_event_id: int


class ExportRequest(BaseModel):
    """Optional title-block details for an export."""

    candidate_id: int | None = None
    project_name: str = "Untitled project"
    #: PDF only. ``A3`` or ``A2``; anything else is a 400.
    sheet_size: str = "A3"


# --------------------------------------------------------------------------- helpers


def _layout_or_404(store: LayoutStore, layout_id: str) -> StoredLayout:
    layout = store.get(layout_id)
    if layout is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"no layout {layout_id!r} is loaded. Layouts live in the process that "
                f"generated them; re-run POST /generate to obtain a new layout_id"
            ),
        )
    return layout


def _candidate_or_404(layout: StoredLayout, candidate_id: int | None) -> StoredCandidate:
    stored = layout.candidate(candidate_id)
    if stored is None:
        known = ", ".join(str(key) for key in sorted(layout.candidates))
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"layout {layout.layout_id} has no candidate {candidate_id}. Known: {known}",
        )
    return stored


def _summarise(
    report: LayoutReport, client: LLMClient | None, *, wanted: bool
) -> tuple[str | None, str | None]:
    """``(summary, reason_it_is_missing)`` for one finished report."""
    if not wanted:
        return None, "not requested"
    if client is None:
        return None, (
            "no LLM provider is configured, so the plain-language summary was skipped. "
            "The report itself is complete and was computed without one"
        )
    try:
        return explain_layout(report, client=client), None
    except Exception as exc:  # noqa: BLE001 - a summary failure must not lose a layout
        logger.warning("plain-language summary failed: %s", exc)
        return None, f"the plain-language summary could not be produced: {exc}"


def _requested_room_types(requirement_spec: dict[str, Any]) -> list[str]:
    seen: list[str] = []
    for room in requirement_spec.get("rooms", []) or []:
        room_type = str(room.get("room_type", "")).strip().lower()
        if room_type and room_type not in seen:
            seen.append(room_type)
    return seen


def _plot_area_sqm_from_spec(spec: RequirementSpec) -> float | None:
    if spec.plot.total_area_sqft is not None and spec.plot.total_area_sqft > 0:
        return float(spec.plot.total_area_sqft) / _SQFT_PER_SQM
    if spec.plot.width_ft is not None and spec.plot.depth_ft is not None:
        area_sqft = float(spec.plot.width_ft) * float(spec.plot.depth_ft)
        if area_sqft > 0:
            return area_sqft / _SQFT_PER_SQM
    return None


def _collect_missing_standards(
    spec: RequirementSpec,
    standards_kb: StandardsKnowledgeBase,
    *,
    city: str | None,
) -> list[MissingStandardResponse]:
    missing: list[MissingStandardResponse] = []

    seen_room_types: set[str] = set()
    for room in spec.rooms:
        room_type = room.room_type.strip().lower()
        if room_type in seen_room_types:
            continue
        seen_room_types.add(room_type)
        try:
            standards_kb.resolve_room_minimums(room_type, city=city)
        except StandardNotFoundError as exc:
            missing.append(
                MissingStandardResponse(
                    subject=f"room_minimums.{room_type}",
                    kb_file="knowledge-base/standards/room_minimums.yaml",
                    detail=str(exc),
                )
            )

    plot_area_sqm = _plot_area_sqm_from_spec(spec)
    if plot_area_sqm is not None:
        try:
            standards_kb.resolve_setback(plot_area_sqm, city=city)
        except StandardNotFoundError as exc:
            missing.append(
                MissingStandardResponse(
                    subject="setback.plot_area_sqm",
                    kb_file="knowledge-base/standards/setback_rules.yaml",
                    detail=str(exc),
                )
            )

    return missing


def _rule_candidates(
    requirement_spec: dict[str, Any],
    vaastu_kb: VaastuKnowledgeBase,
    standards_kb: StandardsKnowledgeBase,
    city: str | None,
) -> list[CandidateRule]:
    """Every rule from both knowledge bases that has something to say here.

    Both KBs are read for the same rooms and the result is handed to
    :func:`app.rules.priority.resolve_all`. Today the two mostly constrain
    disjoint subjects -- the standards KB sets minimum sizes, the Vaastu KB sets
    placement zones -- so most resolutions have a single rule and no contest. The
    machinery is wired anyway: the moment a byelaw does constrain placement, it
    outranks the Vaastu preference here, automatically, rather than because
    somebody remembered to make it.
    """
    candidates: list[CandidateRule] = []

    for room_type in _requested_room_types(requirement_spec):
        try:
            resolved = standards_kb.resolve_room_minimums(room_type, city=city)
        except Exception:  # noqa: BLE001 - an untranscribed clause is not a rule
            resolved = None

        if resolved is not None and not getattr(resolved, "is_not_applicable", False):
            for field_name, unit, subject_label in (
                ("min_area_sqm", "sqm", "floor area"),
                ("min_width_m", "m", "clear width"),
            ):
                try:
                    value = float(resolved.value(field_name))
                except Exception:  # noqa: BLE001 - value not transcribed yet
                    continue
                candidates.append(
                    standards_candidate(
                        resolved,
                        rule_id=f"standards.room_minimums.{room_type}.{field_name}",
                        room_type=room_type,
                        subject=field_name,
                        requirement=f"a {subject_label} of at least {value:g} {unit}",
                        rationale=(
                            f"the building code sets a floor on {subject_label} for a "
                            f"{room_type.replace('_', ' ')}"
                        ),
                        category=RuleCategory.LEGAL_BUILDING_CODE,
                        value=value,
                    )
                )

        try:
            zone_rule = vaastu_kb.get_rule(room_type)
        except Exception:  # noqa: BLE001 - no Vaastu entry for this room type
            continue
        if getattr(zone_rule, "is_placeholder", False) or not zone_rule.ideal_zones:
            continue

        zones = ", ".join(zone.value for zone in zone_rule.ideal_zones)
        candidates.append(
            vaastu_candidate(
                rule_id=f"vaastu.room_zones.{room_type}",
                room_type=room_type,
                subject="placement_zone",
                requirement=f"placement in the {zones} zone",
                rationale=(
                    f"Vaastu places a {room_type.replace('_', ' ')} in the {zones} zone"
                    + (f"; {zone_rule.notes}" if zone_rule.notes else "")
                ),
                source=zone_rule.source,
                value=zones,
            )
        )

    return candidates


def _serialise_resolution(resolution: ConflictResolution) -> RuleResolutionResponse:
    return RuleResolutionResponse(
        room_type=resolution.room_type,
        subject=resolution.subject,
        winning_rule_id=resolution.winner.rule_id,
        decided_by=resolution.decided_by.label,
        requirement=resolution.winner.requirement,
        source=resolution.winner.source,
        had_conflict=resolution.had_conflict,
        explanation=resolution.explanation,
        overridden=[
            RuleOverrideResponse(
                rule_id=loser.rule_id,
                category=loser.category.label,
                requirement=loser.requirement,
                rationale=loser.rationale,
                source=loser.source,
                provenance_tier=loser.provenance_tier,
                overridden_by=loser.overridden_by,
                explanation=loser.explanation,
            )
            for loser in resolution.overridden
        ],
    )


def _logged_candidate_payload(stored: StoredCandidate) -> dict[str, Any]:
    """One candidate in the shape :func:`log_generation` insists on."""
    return {
        "candidate_id": stored.candidate_id,
        "rank": stored.rank,
        "rooms": [room.model_dump(mode="json") for room in stored.candidate.rooms],
        "plot_width_ft": stored.candidate.plot_width_ft,
        "plot_depth_ft": stored.candidate.plot_depth_ft,
        "vaastu_score": stored.report.vaastu_score,
        "code_compliance_pass": stored.report.code_compliance_pass,
        "optimality_proven": stored.report.optimality_proven,
        "objective_score": stored.candidate.objective_score,
    }


def _candidate_response(stored: StoredCandidate) -> CandidateResponse:
    return CandidateResponse(
        candidate_id=stored.candidate_id,
        rank=stored.rank,
        rooms=list(stored.candidate.rooms),
        plot_width_ft=stored.candidate.plot_width_ft,
        plot_depth_ft=stored.candidate.plot_depth_ft,
        objective_score=stored.candidate.objective_score,
        optimality_proven=stored.candidate.optimality_proven,
        report=stored.report,
        svg=stored.svg,
        plain_language_summary=stored.plain_language_summary,
        summary_unavailable_reason=stored.summary_unavailable_reason,
        edited=stored.edited,
    )


def _ensure_selection(
    session: Session, layout: StoredLayout, stored: StoredCandidate
) -> int:
    """The selection event for this candidate, logging one if none exists yet.

    An edit or an export implies a choice. Logging it here means the edit and
    final-layout rows always have a selection to hang off, and that "the
    customer never pressed select" does not silently detach them from the
    generation they came from.
    """
    if stored.selection_event_id is None:
        event = log_selection(
            session,
            generation_event_id=layout.generation_event_id,
            selected_candidate_id=stored.candidate_id,
            selected_candidate_rank=stored.rank,
        )
        stored.selection_event_id = int(event.id)
    return stored.selection_event_id


def _room_diffs(
    before: list[RoomPlacement], after: list[RoomPlacement]
) -> list[tuple[str, str, Any, Any]]:
    """``(room_type, field_changed, old, new)`` for every field the edit moved.

    ``field_changed`` is one of ``position`` / ``width`` / ``height`` -- the
    vocabulary :func:`app.feedback.logger.log_edit` accepts, and the one
    :mod:`app.feedback.analytics_queries` measures displacement in.
    """
    diffs: list[tuple[str, str, Any, Any]] = []
    for old, new in zip(before, after, strict=True):
        if old.x_ft != new.x_ft or old.y_ft != new.y_ft:
            diffs.append(
                (
                    new.room_type,
                    "position",
                    {"x_ft": old.x_ft, "y_ft": old.y_ft},
                    {"x_ft": new.x_ft, "y_ft": new.y_ft},
                )
            )
        if old.width_ft != new.width_ft:
            diffs.append((new.room_type, "width", old.width_ft, new.width_ft))
        if old.height_ft != new.height_ft:
            diffs.append((new.room_type, "height", old.height_ft, new.height_ft))
    return diffs


def _rejection(result: EditValidationResult, layout_id: str, candidate_id: int) -> JSONResponse:
    return JSONResponse(
        status_code=_HTTP_422,
        content={
            "accepted": False,
            "layout_id": layout_id,
            "candidate_id": candidate_id,
            "detail": (
                "the edited layout violates "
                f"{len(result.violations)} hard constraint(s) and was not applied. "
                "Nothing was scored, rendered or logged"
            ),
            "violations": [violation.as_dict() for violation in result.violations],
            "unchecked_constraints": list(result.unchecked),
        },
    )


# --------------------------------------------------------------------------- health


@router.get("/")
def root() -> dict[str, str]:
    """Service banner."""
    settings = get_settings()
    return {
        "service": settings.app_name,
        "message": "Hello, world",
        "environment": settings.environment,
    }


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


# --------------------------------------------------------------------------- pipeline


@router.post("/requirements", response_model=None)
def parse_requirements(
    body: RequirementsRequest,
    llm_client: Annotated[LLMClient | None, Depends(get_llm_client_dependency)],
) -> Any:
    """Free-text brief -> a validated :class:`RequirementSpec` (Phase 3.3).

    Answers 200 with the spec, or 422 with the questions the parser needs
    answered before a spec can be built. The 422 is not an error in the client's
    request -- it is the parser refusing to guess a plot size, which is the one
    thing it must never do.
    """
    if llm_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "requirement parsing needs an LLM provider and none is configured. "
                "Set LLM_PROVIDER and the matching API key"
            ),
        )

    parsed = extract_requirements_from_text(body.text, client=llm_client)
    if "questions" in parsed:
        return JSONResponse(status_code=_HTTP_422, content=parsed)
    return JSONResponse(status_code=status.HTTP_200_OK, content=parsed)


@router.post("/generate", response_model=None)
def generate_layouts(
    spec: RequirementSpec,
    vaastu_kb: Annotated[VaastuKnowledgeBase, Depends(get_vaastu_kb_dependency)],
    standards_kb: Annotated[StandardsKnowledgeBase, Depends(get_standards_kb_dependency)],
    solver: Annotated[LayoutSolver, Depends(get_layout_solver)],
    llm_client: Annotated[LLMClient | None, Depends(get_llm_client_dependency)],
    session: Annotated[Session, Depends(get_feedback_session)],
    store: Annotated[LayoutStore, Depends(get_layout_store)],
    city: Annotated[
        str | None,
        Query(description="City whose byelaws override the national standard."),
    ] = None,
    max_candidates: Annotated[int, Query(ge=1, le=5)] = 3,
    max_solve_time_seconds: Annotated[float, Query(gt=0.0, le=300.0)] = 30.0,
    grid_resolution_ft: Annotated[float, Query(gt=0.0, le=2.0)] = 0.5,
    explain: Annotated[
        bool, Query(description="Produce the plain-language summaries.")
    ] = True,
) -> Any:
    """Spec -> ranked candidates, each scored, rendered and explained.

    422 when no layout satisfies the brief, carrying Phase 4's infeasibility
    report and its suggested relaxations. Nothing is written to
    ``generation_events`` in that case: a failed generation must not be
    indistinguishable from a successful empty one in the corpus this is all
    being logged for.
    """
    requirement_spec = spec.model_dump(mode="json")
    if city is not None:
        requirement_spec["city"] = city

    try:
        resolutions = resolve_all(
            _rule_candidates(requirement_spec, vaastu_kb, standards_kb, city)
        )
    except UnresolvableConflictError as exc:
        raise HTTPException(
            status_code=_HTTP_422,
            detail=(
                f"the knowledge base contains two rules of equal standing that contradict "
                f"each other, so no layout can be generated until it is corrected: {exc}"
            ),
        ) from exc

    solver_input = SolverInput(
        requirement_spec=requirement_spec, grid_resolution_ft=grid_resolution_ft
    )
    try:
        result: SolverResult = solver(
            solver_input,
            requirement_spec,
            standards_kb,
            vaastu_kb,
            max_candidates=max_candidates,
            max_solve_time_seconds=max_solve_time_seconds,
        )
    except (StandardsKBError, VaastuKBError) as exc:
        # The knowledge bases refuse to default or guess a value nobody has
        # transcribed, and the solver cannot constrain a room without one. That
        # is the designed behaviour, so it gets a stated answer rather than a
        # stack trace: the plan cannot be produced until the clause is entered.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"a rule this brief needs has not been transcribed into the knowledge "
                f"base yet, so no layout can be generated for it: {exc}"
            ),
        ) from exc

    if result.infeasible or not result.candidates:
        report = result.infeasibility_report or {
            "reason": "solver_returned_no_candidates",
        }
        logger.info("generation infeasible: %s", report.get("reason"))
        return JSONResponse(
            status_code=_HTTP_422,
            content={
                "infeasible": True,
                "detail": (
                    "no layout satisfies this brief. The report below states the shortfall "
                    "and what could be relaxed to clear it"
                ),
                "infeasibility_report": report,
                # Explicit, because its absence is the point: a run that produced
                # nothing is not logged as a generation that produced nothing.
                "logged_as_generation": False,
            },
        )

    reports = build_layout_reports(result.candidates, vaastu_kb, standards_kb, city=city)

    stored_candidates: list[StoredCandidate] = []
    for layout_report, candidate in zip(reports, result.candidates, strict=True):
        summary, reason = _summarise(layout_report, llm_client, wanted=explain)
        stored_candidates.append(
            StoredCandidate(
                candidate_id=layout_report.overall_rank,
                rank=layout_report.overall_rank,
                candidate=candidate,
                report=layout_report,
                svg=render_layout_svg(candidate),
                plain_language_summary=summary,
                summary_unavailable_reason=reason,
                room_type_sequence=tuple(room.room_type for room in candidate.rooms),
            )
        )

    vaastu_version, vaastu_hash = kb_fingerprint(vaastu_kb.root)
    standards_version, standards_hash = kb_fingerprint(standards_kb.root)
    event = log_generation(
        session,
        requirement_spec=requirement_spec,
        candidates=[_logged_candidate_payload(item) for item in stored_candidates],
        vaastu_kb_version=vaastu_version,
        vaastu_kb_hash=vaastu_hash,
        standards_kb_version=standards_version,
        standards_kb_hash=standards_hash,
    )

    layout = store.create(
        requirement_spec=requirement_spec,
        generation_event_id=int(event.id),
        candidates=stored_candidates,
        city=city,
        grid_resolution_ft=grid_resolution_ft,
    )

    return GenerateResponse(
        layout_id=layout.layout_id,
        generation_event_id=layout.generation_event_id,
        candidates=[_candidate_response(item) for item in stored_candidates],
        rule_resolutions=[_serialise_resolution(item) for item in resolutions],
    )


@router.post("/generate/preflight", response_model=GeneratePreflightResponse)
def generate_preflight(
    spec: RequirementSpec,
    standards_kb: Annotated[StandardsKnowledgeBase, Depends(get_standards_kb_dependency)],
    city: Annotated[
        str | None,
        Query(description="City whose byelaws override the national standard."),
    ] = None,
) -> GeneratePreflightResponse:
    """Check whether standards needed for generation are authored for this brief.

    This endpoint is intentionally side-effect free and does not run the solver.
    It reports every missing hard-standard dependency it can detect up front.
    """
    missing = _collect_missing_standards(spec, standards_kb, city=city)
    return GeneratePreflightResponse(ready=not missing, missing_standards=missing)


@router.post("/layouts/{layout_id}/edit", response_model=None)
def edit_layout(
    body: EditRequest,
    layout_id: Annotated[str, Path(description="The layout_id returned by /generate.")],
    vaastu_kb: Annotated[VaastuKnowledgeBase, Depends(get_vaastu_kb_dependency)],
    standards_kb: Annotated[StandardsKnowledgeBase, Depends(get_standards_kb_dependency)],
    llm_client: Annotated[LLMClient | None, Depends(get_llm_client_dependency)],
    session: Annotated[Session, Depends(get_feedback_session)],
    store: Annotated[LayoutStore, Depends(get_layout_store)],
    explain: Annotated[
        bool, Query(description="Re-run the plain-language summary.")
    ] = False,
) -> Any:
    """Apply a hand edit from the canvas, if it still satisfies every hard constraint.

    Rejected edits are answered 422 with the violated constraints named, and
    change nothing: not the stored layout, not the score, not the feedback log.
    """
    layout = _layout_or_404(store, layout_id)
    stored = _candidate_or_404(layout, body.candidate_id)

    edited = LayoutCandidate(
        rooms=body.rooms,
        plot_width_ft=stored.candidate.plot_width_ft,
        plot_depth_ft=stored.candidate.plot_depth_ft,
        # A hand-moved layout is no longer the objective the solver proved. Both
        # facts are dropped rather than carried forward as if they still held.
        objective_score=None,
        optimality_proven=False,
    )

    validation = validate_edited_layout(
        edited,
        standards_kb,
        city=layout.city,
        expected_room_types=stored.room_type_sequence,
        grid_resolution_ft=layout.grid_resolution_ft,
    )
    if not validation.ok:
        return _rejection(validation, layout.layout_id, stored.candidate_id)

    previous_rooms = list(stored.candidate.rooms)
    previous_score = stored.report.vaastu_score

    report = build_layout_report(
        edited,
        vaastu_kb,
        standards_kb,
        overall_rank=stored.rank,
        city=layout.city,
    )
    summary, reason = _summarise(report, llm_client, wanted=explain)

    selection_event_id = _ensure_selection(session, layout, stored)
    edit_event_ids: list[int] = []
    for room_type, field_changed, old_value, new_value in _room_diffs(previous_rooms, body.rooms):
        edit_event = log_edit(
            session,
            selection_event_id=selection_event_id,
            room_type=room_type,
            field_changed=field_changed,
            old_value=old_value,
            new_value=new_value,
        )
        edit_event_ids.append(int(edit_event.id))

    stored.candidate = edited
    stored.report = report
    stored.svg = render_layout_svg(edited)
    stored.plain_language_summary = summary
    stored.summary_unavailable_reason = reason
    stored.edited = True
    stored.edit_event_ids.extend(edit_event_ids)

    return EditResponse(
        layout_id=layout.layout_id,
        candidate_id=stored.candidate_id,
        rooms=list(edited.rooms),
        report=report,
        svg=stored.svg,
        previous_vaastu_score=previous_score,
        vaastu_score=report.vaastu_score,
        vaastu_score_delta=round(report.vaastu_score - previous_score, 2),
        selection_event_id=selection_event_id,
        edit_event_ids=edit_event_ids,
        unchecked_constraints=list(validation.unchecked),
    )


@router.post("/layouts/{layout_id}/select", response_model=SelectResponse)
def select_candidate(
    body: SelectRequest,
    layout_id: Annotated[str, Path(description="The layout_id returned by /generate.")],
    session: Annotated[Session, Depends(get_feedback_session)],
    store: Annotated[LayoutStore, Depends(get_layout_store)],
) -> SelectResponse:
    """Record which candidate the customer chose.

    Separate from editing and exporting on purpose: a customer who picks the
    second candidate and exports it unchanged is the most informative datapoint
    the corpus has about ranking, and it would be invisible if selection were
    only ever inferred from an edit.
    """
    layout = _layout_or_404(store, layout_id)
    stored = _candidate_or_404(layout, body.candidate_id)
    selection_event_id = _ensure_selection(session, layout, stored)

    return SelectResponse(
        layout_id=layout.layout_id,
        candidate_id=stored.candidate_id,
        rank=stored.rank,
        selection_event_id=selection_event_id,
        generation_event_id=layout.generation_event_id,
    )


def _export_metadata(stored: StoredCandidate, project_name: str) -> dict[str, Any]:
    """Title-block fields, shared by both exporters' metadata dataclasses."""
    return {
        "project_name": project_name,
        "project_date": date.today(),
        "plot_width_ft": stored.candidate.plot_width_ft,
        "plot_depth_ft": stored.candidate.plot_depth_ft,
    }


def _log_export(
    session: Session, layout: StoredLayout, stored: StoredCandidate
) -> tuple[int, int]:
    """Record the exported layout as the final one. Returns ``(selection, final)``."""
    selection_event_id = _ensure_selection(session, layout, stored)
    final = log_final_layout(
        session,
        selection_event_id=selection_event_id,
        rooms=[room.model_dump(mode="json") for room in stored.candidate.rooms],
    )
    return selection_event_id, int(final.id)


def _export_headers(
    layout: StoredLayout,
    stored: StoredCandidate,
    selection_event_id: int,
    final_layout_event_id: int,
    filename: str,
) -> dict[str, str]:
    return {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "X-Layout-Id": layout.layout_id,
        "X-Candidate-Id": str(stored.candidate_id),
        "X-Generation-Event-Id": str(layout.generation_event_id),
        "X-Selection-Event-Id": str(selection_event_id),
        "X-Final-Layout-Event-Id": str(final_layout_event_id),
    }


@router.post("/layouts/{layout_id}/export/pdf")
def export_pdf(
    layout_id: Annotated[str, Path(description="The layout_id returned by /generate.")],
    session: Annotated[Session, Depends(get_feedback_session)],
    store: Annotated[LayoutStore, Depends(get_layout_store)],
    body: ExportRequest | None = None,
) -> Response:
    """A PDF drawing sheet of the current -- possibly edited -- layout.

    Exporting is the natural "this is what got built" signal, so it is where the
    final-layout event is written.
    """
    request = body or ExportRequest()
    layout = _layout_or_404(store, layout_id)
    stored = _candidate_or_404(layout, request.candidate_id)

    metadata = PdfMetadata(**_export_metadata(stored, request.project_name))
    try:
        payload = export_layout_pdf(stored.candidate, metadata, sheet_size=request.sheet_size)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"PDF export is unavailable in this deployment: {exc}",
        ) from exc

    selection_event_id, final_layout_event_id = _log_export(session, layout, stored)
    return Response(
        content=payload,
        media_type="application/pdf",
        headers=_export_headers(
            layout,
            stored,
            selection_event_id,
            final_layout_event_id,
            f"{layout.layout_id}-candidate-{stored.candidate_id}.pdf",
        ),
    )


@router.post("/layouts/{layout_id}/export/dxf")
def export_dxf(
    layout_id: Annotated[str, Path(description="The layout_id returned by /generate.")],
    session: Annotated[Session, Depends(get_feedback_session)],
    store: Annotated[LayoutStore, Depends(get_layout_store)],
    body: ExportRequest | None = None,
) -> Response:
    """A DXF of the current -- possibly edited -- layout, on CAD layers."""
    request = body or ExportRequest()
    layout = _layout_or_404(store, layout_id)
    stored = _candidate_or_404(layout, request.candidate_id)

    metadata = DxfMetadata(**_export_metadata(stored, request.project_name))
    payload = export_layout_dxf(stored.candidate, metadata)

    selection_event_id, final_layout_event_id = _log_export(session, layout, stored)
    return Response(
        content=payload,
        media_type="image/vnd.dxf",
        headers=_export_headers(
            layout,
            stored,
            selection_event_id,
            final_layout_event_id,
            f"{layout.layout_id}-candidate-{stored.candidate_id}.dxf",
        ),
    )
