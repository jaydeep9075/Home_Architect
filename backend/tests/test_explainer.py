"""Tests for the customer-facing explainer.

Nothing here reaches a provider. Every test injects a double, and
``test_no_test_can_reach_a_real_provider`` fails loudly if a code path ever
tries to build a real client instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.kb.standards_loader import load_standards_kb
from app.llm.client import LLMClient, LLMClientError
from app.scoring import explainer
from app.scoring.explainer import (
    GEOMETRY_FIELD_NAMES,
    build_explanation_prompt,
    explain_layout,
)
from app.scoring.report import LayoutReport, build_layout_report
from app.solver.models import LayoutCandidate, RoomPlacement
from tests.standards_fixtures import placeholder_room_minimum, room_minimum, ventilation, write_kb
from tests.vaastu_fixtures import build_vaastu_kb, room_rule

PLOT_FT = 30.0


class _FakeLLMClient(LLMClient):
    """Records what it was asked and returns a canned summary."""

    def __init__(self, response: str = "This layout scores 82/100 on Vaastu.") -> None:
        self.response = response
        self.prompts: list[str] = []

    def extract_json(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.response


class _ExplodingLLMClient(LLMClient):
    def extract_json(self, prompt: str) -> str:
        raise RuntimeError("provider blew up")


def _vaastu_kb(tmp_path: Path):
    return build_vaastu_kb(
        tmp_path / "vaastu",
        room_rules=[
            room_rule(
                "kitchen",
                ideal_zones=["southeast"],
                acceptable_zones=["east"],
                forbidden_zones=["northeast"],
                weight=8,
                acceptable_not_ideal=3,
                forbidden=25,
                remedies=[
                    {
                        "condition": "kitchen in a forbidden zone",
                        "suggestion": "Move the cooking platform to the south-east.",
                    }
                ],
            ),
            room_rule(
                "bedroom",
                ideal_zones=["southwest"],
                acceptable_zones=["west"],
                forbidden_zones=["center"],
                weight=6,
            ),
        ],
    )


def _standards_kb(tmp_path: Path):
    return load_standards_kb(
        write_kb(
            tmp_path / "standards",
            rooms=[
                room_minimum("bedroom", min_area_sqm=9.0, min_width_m=2.4),
                room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
                placeholder_room_minimum("study"),
            ],
            vents=[
                ventilation("bedroom", min_openable_area_fraction=0.1),
                ventilation("kitchen", min_openable_area_fraction=0.15),
            ],
        )
    )


def _report(tmp_path: Path, *rooms: RoomPlacement, rank: int = 1) -> LayoutReport:
    candidate = LayoutCandidate(
        rooms=list(rooms),
        plot_width_ft=PLOT_FT,
        plot_depth_ft=PLOT_FT,
        objective_score=-42.0,
    )
    return build_layout_report(
        candidate, _vaastu_kb(tmp_path), _standards_kb(tmp_path), overall_rank=rank
    )


def _room(room_type: str, x_ft: float, y_ft: float, size_ft: float = 11.0) -> RoomPlacement:
    return RoomPlacement(
        room_type=room_type, x_ft=x_ft, y_ft=y_ft, width_ft=size_ft, height_ft=size_ft
    )


def test_explain_layout_delegates_to_the_injected_client(tmp_path: Path) -> None:
    fake = _FakeLLMClient("The kitchen is in the ideal south-east zone.")
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0))

    summary = explain_layout(report, client=fake)

    assert summary == "The kitchen is in the ideal south-east zone."
    assert len(fake.prompts) == 1


def test_explain_layout_uses_the_factory_when_no_client_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provider selection stays in app.llm.client -- no SDK is imported here."""
    fake = _FakeLLMClient()
    monkeypatch.setattr(explainer, "get_llm_client", lambda: fake)
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0))

    assert explain_layout(report) == fake.response
    assert len(fake.prompts) == 1


def test_no_test_can_reach_a_real_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the factory is ever consulted for a real client, this blows up."""

    def _forbidden() -> LLMClient:
        raise AssertionError("explain_layout tried to construct a real provider client")

    monkeypatch.setattr(explainer, "get_llm_client", _forbidden)
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0))

    assert explain_layout(report, client=_FakeLLMClient()) == _FakeLLMClient().response


def test_prompt_carries_the_report_facts(tmp_path: Path) -> None:
    fake = _FakeLLMClient()
    report = _report(tmp_path, _room("kitchen", 19.0, 19.0), _room("bedroom", 0.0, 0.0))

    explain_layout(report, client=fake)
    prompt = fake.prompts[0]

    assert str(report.vaastu_score) in prompt
    assert '"northeast"' in prompt  # the zone the kitchen actually landed in
    assert "forbidden" in prompt
    assert "Move the cooking platform to the south-east." in prompt


def test_prompt_never_carries_room_geometry(tmp_path: Path) -> None:
    """The model cannot second-guess a plan it has never been shown."""
    fake = _FakeLLMClient()
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0), _room("bedroom", 0.0, 0.0))

    explain_layout(report, client=fake)
    prompt = fake.prompts[0]

    for field in GEOMETRY_FIELD_NAMES:
        assert field not in prompt
    for coordinate in ("19.0", "x_ft", "door_positions"):
        assert coordinate not in prompt


def test_prompt_forbids_independent_compliance_reasoning(tmp_path: Path) -> None:
    prompt = build_explanation_prompt(_report(tmp_path, _room("kitchen", 19.0, 0.0)))

    assert "Use only facts present in the JSON" in prompt
    assert "You cannot see" in prompt
    assert "code_compliance_pass is false" in prompt


def test_geometry_leaking_into_the_payload_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A future widening of LayoutReport must fail here, not ship quietly."""
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0))
    leaky = dict(report.model_dump(mode="json"))
    leaky["rooms_placement"] = [{"room_type": "kitchen", "x_ft": 19.0}]
    monkeypatch.setattr(
        type(report), "model_dump", lambda self, **kwargs: leaky, raising=True
    )

    with pytest.raises(LLMClientError, match="raw layout geometry"):
        build_explanation_prompt(report)


def test_prompt_is_deterministic_for_one_report(tmp_path: Path) -> None:
    report = _report(tmp_path, _room("kitchen", 19.0, 19.0), _room("bedroom", 0.0, 12.0))

    assert len({build_explanation_prompt(report) for _ in range(10)}) == 1


def test_an_unevaluated_standard_is_named_in_the_prompt(tmp_path: Path) -> None:
    report = _report(tmp_path, _room("study", 0.0, 0.0))

    prompt = build_explanation_prompt(report)

    assert report.code_compliance_pass is False
    assert "code_unevaluated" in prompt
    assert "not certified as compliant" in prompt


def test_an_empty_response_is_an_error_not_an_empty_summary(tmp_path: Path) -> None:
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0))

    with pytest.raises(LLMClientError, match="empty layout explanation"):
        explain_layout(report, client=_FakeLLMClient("   \n "))


def test_an_unexpected_provider_error_is_wrapped(tmp_path: Path) -> None:
    report = _report(tmp_path, _room("kitchen", 19.0, 0.0))

    with pytest.raises(LLMClientError, match="Unexpected explainer LLM client error"):
        explain_layout(report, client=_ExplodingLLMClient())
