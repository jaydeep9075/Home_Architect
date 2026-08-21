"""Plain-language summary of a finished report. The LLM rephrases; it never judges.

The model is handed the serialised :class:`~app.scoring.report.LayoutReport` and
nothing else -- no room coordinates, no plot geometry, no knowledge-base rules
to interpret. It cannot examine the layout, so it cannot form an opinion about
the layout; all it can do is turn numbers that were already computed
deterministically into sentences.

That restriction is the whole design. A model shown a floor plan and asked
whether it is compliant will answer, fluently and sometimes wrongly, and a
fabricated "the kitchen meets the ventilation requirement" is indistinguishable
from a real one at a glance. Shown only the report, the worst it can do is
paraphrase a number badly -- and :func:`build_explanation_prompt` refuses to
build a prompt at all if geometry has somehow found its way into the payload.

The provider comes from :func:`app.llm.client.get_llm_client`, so this module
works against whatever ``LLM_PROVIDER`` names and imports no provider SDK.
"""

from __future__ import annotations

import json
from typing import Any

from app.llm.client import LLMClient, LLMClientError, get_llm_client
from app.scoring.report import LayoutReport

__all__ = [
    "GEOMETRY_FIELD_NAMES",
    "SUMMARY_SYSTEM_RULES",
    "build_explanation_prompt",
    "explain_layout",
]

#: Field names that carry room or plot geometry. None of these may appear in a
#: payload bound for the model; see :func:`_reject_geometry`.
GEOMETRY_FIELD_NAMES = frozenset(
    {
        "x_ft",
        "y_ft",
        "width_ft",
        "height_ft",
        "rotation_deg",
        "door_positions",
        "plot_width_ft",
        "plot_depth_ft",
        "rooms_placement",
    }
)

SUMMARY_SYSTEM_RULES = """\
You are writing a short summary for a homeowner who has just been shown one
candidate floor plan. A structured report is given to you below as JSON. It was
computed deterministically by a geometry engine and a rules engine.

Your only job is to restate that report in plain language.

Rules, all of them absolute:
- Use only facts present in the JSON. Every number you write must appear there.
- Do not assess, re-check, or form an opinion about the layout. You cannot see
  it. You are rephrasing a result, not producing one.
- Never state or imply that anything is compliant, safe or approved unless the
  report says so. If code_compliance_pass is false, say the plan does not pass,
  and name what is listed in code_violations.
- If code_unevaluated is non-empty, say plainly that those requirements could
  not be checked because the relevant standard has not been transcribed, and
  that the plan is therefore not certified as compliant. Do not describe an
  unchecked requirement as met.
- Report hard Vaastu violations (forbidden zones) separately from minor
  deviations (allowed but not ideal). Do not merge them into one judgement.
- Mention remedies only where the report supplies them, worded as the report
  words them.
- If optimality_proven is false, note that the engine returned the best layout
  it found within its time limit rather than a proven optimum.

Write 120-200 words, warm and direct, no headings, no bullet points, no
markdown. Start with the Vaastu score out of 100.\
"""


def _reject_geometry(payload: Any, path: str = "report") -> None:
    """Raise if any geometry field reached the payload.

    A guard against a future edit widening :class:`LayoutReport` -- adding the
    room placements to it "for context" is exactly the change that would let
    the model start reasoning about the plan, and it would not otherwise fail
    any test.
    """
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in GEOMETRY_FIELD_NAMES:
                raise LLMClientError(
                    f"refusing to build an explanation prompt: {path}.{key} carries "
                    f"raw layout geometry. The explainer may only receive computed "
                    f"report facts, never the placement it would then be able to "
                    f"reason about independently"
                )
            _reject_geometry(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, item in enumerate(payload):
            _reject_geometry(item, f"{path}[{index}]")


def build_explanation_prompt(report: LayoutReport) -> str:
    """The full prompt for ``report``: the rules above plus the report as JSON."""
    payload = report.model_dump(mode="json")
    _reject_geometry(payload)
    return (
        f"{SUMMARY_SYSTEM_RULES}\n\n"
        f"Report JSON:\n{json.dumps(payload, indent=2, sort_keys=True)}\n"
    )


def explain_layout(report: LayoutReport, client: LLMClient | None = None) -> str:
    """A customer-facing summary of ``report``, as plain text.

    ``client`` is injectable so tests can run against a double; left unset, the
    provider configured by ``LLM_PROVIDER`` is used.
    """
    prompt = build_explanation_prompt(report)
    active_client = client or get_llm_client()
    try:
        summary = active_client.extract_json(prompt)
    except LLMClientError:
        raise
    except Exception as exc:
        raise LLMClientError("Unexpected explainer LLM client error") from exc

    if not summary.strip():
        raise LLMClientError("The LLM returned an empty layout explanation")
    return summary.strip()
