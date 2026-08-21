"""The one structured report per candidate that everything downstream reads.

Ranking, the API response and the plain-language summary all consume this
object rather than the solver's internals, so there is exactly one place where
"what this layout scored" is decided.

Two properties matter more than the shape of it:

* The Vaastu numbers are the solver's own. ``vaastu_breakdown`` comes from
  :mod:`app.scoring.vaastu_scorer`, the same module the CP-SAT objective builds
  its penalty terms from -- not a re-derivation that could disagree with it.
* Compliance stays a boolean next to a graded score without either infecting
  the other. ``vaastu_score`` is out of 100; ``code_compliance_pass`` is
  ``True`` or ``False``; they are never combined into one headline number,
  because a beautifully aligned plan that breaks the code is not an 80%.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.scoring.code_validator import (
    LayoutCodeResult,
    RuleCheck,
    validate_layout_against_code,
)
from app.scoring.vaastu_scorer import LayoutVaastuResult, compute_layout_vaastu_score
from app.solver.models import LayoutCandidate

__all__ = ["LayoutReport", "build_layout_report", "build_layout_reports"]


class LayoutReport(BaseModel):
    """Everything known about one candidate layout, as computed facts.

    Deliberately carries no room geometry. Coordinates belong to the renderer
    and the DXF export; a report is what the layout *scored*, and keeping the
    two apart is what lets this object be handed to a language model without
    inviting it to re-reason about the plan (see :mod:`app.scoring.explainer`).
    """

    model_config = ConfigDict(frozen=True)

    vaastu_score: float = Field(ge=0.0, le=100.0)
    vaastu_breakdown: LayoutVaastuResult
    code_compliance_pass: bool
    code_violations: list[RuleCheck] = Field(default_factory=list)
    #: Checks that could not be decided because the clause is not transcribed
    #: in the standards KB. These are why ``code_compliance_pass`` can be
    #: ``False`` with an empty ``code_violations`` -- nothing failed, but
    #: nothing could be certified either.
    code_unevaluated: list[RuleCheck] = Field(default_factory=list)
    #: From the solver (Phase 4.6): ``True`` when CP-SAT proved this the
    #: optimal layout, ``False`` when it was the best found before the time
    #: limit and something better may exist.
    optimality_proven: bool
    overall_rank: int = Field(ge=1)
    #: The solver's raw combined objective (area + Vaastu + adjacency). Lower
    #: is better, and it is not comparable across different requirements.
    objective_score: float | None = None
    city: str | None = None

    @property
    def code_compliance_certifiable(self) -> bool:
        """True when every check was actually decided, whatever the verdict."""
        return not self.code_unevaluated


def build_layout_report(
    candidate: LayoutCandidate,
    vaastu_kb: Any,
    standards_kb: Any,
    *,
    overall_rank: int,
    city: str | None = None,
) -> LayoutReport:
    """Score, validate and package one candidate.

    ``overall_rank`` is passed in rather than inferred: rank is a property of a
    set of candidates, and a single report has no view of the set.
    """
    vaastu = compute_layout_vaastu_score(candidate, vaastu_kb)
    code: LayoutCodeResult = validate_layout_against_code(candidate, standards_kb, city)
    return LayoutReport(
        vaastu_score=vaastu.score_out_of_100,
        vaastu_breakdown=vaastu,
        code_compliance_pass=code.passed,
        code_violations=code.violations,
        code_unevaluated=code.unevaluated,
        optimality_proven=candidate.optimality_proven,
        overall_rank=overall_rank,
        objective_score=candidate.objective_score,
        city=city,
    )


def build_layout_reports(
    candidates: Sequence[LayoutCandidate] | Iterable[LayoutCandidate],
    vaastu_kb: Any,
    standards_kb: Any,
    *,
    city: str | None = None,
) -> list[LayoutReport]:
    """One report per candidate, ranked in the order the solver returned them.

    ``solve_top_candidates`` already sorts by the combined objective it
    optimised, so rank 1 is the solver's best. Re-sorting here on the Vaastu
    score alone would quietly overrule the area and adjacency terms the solver
    weighed against it, and hand the customer a "best" layout that the engine
    did not choose.
    """
    return [
        build_layout_report(
            candidate,
            vaastu_kb,
            standards_kb,
            overall_rank=rank,
            city=city,
        )
        for rank, candidate in enumerate(candidates, start=1)
    ]
