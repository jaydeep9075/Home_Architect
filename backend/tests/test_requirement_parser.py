"""Tests for provider-agnostic requirement extraction and tiered defaults."""

from __future__ import annotations

import json

import pytest

from app.parser import requirement_parser


class _MockAnthropicClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def extract_json(self, prompt: str) -> str:
        return self.payload


class _MockGeminiClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def extract_json(self, prompt: str) -> str:
        return self.payload


class _MockOpenAIClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload

    def extract_json(self, prompt: str) -> str:
        return self.payload


class _MockSequenceClient:
    def __init__(self, payloads: list[str]) -> None:
        self.payloads = payloads
        self.calls = 0

    def extract_json(self, prompt: str) -> str:
        index = self.calls if self.calls < len(self.payloads) else len(self.payloads) - 1
        self.calls += 1
        return self.payloads[index]


def _set_fake_client(monkeypatch: pytest.MonkeyPatch, payload: str) -> None:
    monkeypatch.setattr(
        requirement_parser,
        "get_llm_client",
        lambda: _MockAnthropicClient(payload),
    )


def _assert_non_empty_assumptions_with_message(result: dict, expected_text: str) -> None:
    assumptions = result.get("assumptions_made", [])
    assert assumptions, "assumptions_made must not be empty when defaults/normalizations are used"
    assert any(expected_text in item for item in assumptions)


def test_minimal_plot_size_defaults_rooms_and_logs_assumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {"total_area_sqft": 1200},
            "rooms": [],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text("1200 sqft plot")

    assert "questions" not in result
    assert result["plot"]["total_area_sqft"] == 1200.0
    assert result["rooms"]
    _assert_non_empty_assumptions_with_message(
        result,
        "no room list given - assumed 2BHK layout based on plot size",
    )


def test_rich_input_all_fields_specified_keeps_assumptions_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {
                "width_ft": 30,
                "depth_ft": 40,
                "total_area_sqft": 1200,
                "shape": "rectangle",
                "facing_direction": "N",
                "corner_plot": False,
                "secondary_facing_direction": None,
            },
            "rooms": [
                {"room_type": "bedroom", "count": 3, "priority": "must_have"},
                {"room_type": "kitchen", "count": 1, "priority": "must_have"},
                {"room_type": "toilet", "count": 2, "priority": "must_have"},
                {"room_type": "living_room", "count": 1, "priority": "must_have"},
            ],
            "floors": 2,
            "notes": "All details provided",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text(
        "30 by 40 feet north-facing rectangle plot, 3 bedrooms, 1 kitchen, 2 toilets, living room, 2 floors"
    )

    assert "questions" not in result
    assert result["assumptions_made"] == []


def test_facing_omitted_is_non_blocking_and_logs_assumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {"width_ft": 30, "depth_ft": 40},
            "rooms": [{"room_type": "bedroom", "count": 2, "priority": "must_have"}],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text("30 by 40 feet plot with 2 bedrooms")

    assert "questions" not in result
    _assert_non_empty_assumptions_with_message(
        result,
        "facing direction not specified, generating for the 2-3 most common facing assumptions",
    )


def test_contradictory_dimensions_return_clarification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {"width_ft": 20, "depth_ft": 40, "total_area_sqft": 1200},
            "rooms": [{"room_type": "bedroom", "count": 2, "priority": "must_have"}],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text(
        "20 by 40 feet plot and also 1200 sqft total area"
    )

    assert "questions" in result
    assert any("differ by more than 15%" in question for question in result["questions"])


def test_bhk_shorthand_expands_to_expected_rooms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {"total_area_sqft": 1800},
            "rooms": [],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text("Need a 3BHK plan for 1800 sqft")

    assert "questions" not in result
    room_counts = {room["room_type"]: room["count"] for room in result["rooms"]}
    assert room_counts["bedroom"] == 3
    assert room_counts["kitchen"] == 1
    _assert_non_empty_assumptions_with_message(
        result,
        "expanded 3BHK shorthand into explicit room list",
    )


def test_mixed_units_normalized_to_feet_and_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {},
            "rooms": [{"room_type": "bedroom", "count": 2, "priority": "must_have"}],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text("Plot size is 9x15 meters")

    assert "questions" not in result
    assert result["plot"]["width_ft"] == pytest.approx(29.53, abs=0.02)
    assert result["plot"]["depth_ft"] == pytest.approx(49.21, abs=0.02)
    _assert_non_empty_assumptions_with_message(
        result,
        "converted metric plot dimensions to feet from source text",
    )


@pytest.mark.parametrize(
    "client_cls",
    [_MockAnthropicClient, _MockGeminiClient, _MockOpenAIClient],
)
def test_provider_agnostic_consistency_for_identical_json(
    monkeypatch: pytest.MonkeyPatch,
    client_cls: type[_MockAnthropicClient] | type[_MockGeminiClient] | type[_MockOpenAIClient],
) -> None:
    payload = json.dumps(
        {
            "plot": {"total_area_sqft": 1500, "facing_direction": "E"},
            "rooms": [{"room_type": "bedroom", "count": 2, "priority": "must_have"}],
            "floors": 1,
            "notes": "provider-agnostic test",
            "assumptions_made": [],
        }
    )

    monkeypatch.setattr(requirement_parser, "get_llm_client", lambda: client_cls(payload))

    result = requirement_parser.extract_requirements_from_text(
        "1500 sqft east-facing plot with 2 bedrooms"
    )

    baseline = {
        "plot": {
            "width_ft": None,
            "depth_ft": None,
            "total_area_sqft": 1500.0,
            "shape": "rectangle",
            "facing_direction": "E",
            "corner_plot": False,
            "secondary_facing_direction": None,
        },
        "rooms": [
            {
                "room_type": "bedroom",
                "count": 2,
                "priority": "must_have",
                "target_area_sqft": None,
                "adjacency_preferences": [],
            }
        ],
        "floors": 1,
        "notes": "provider-agnostic test",
        "assumptions_made": [],
    }
    assert result == baseline


def test_room_type_aliases_and_case_are_normalized_to_canonical_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {"width_ft": 30, "depth_ft": 50, "facing_direction": "N"},
            "rooms": [
                {
                    "room_type": "Bedroom",
                    "count": 2,
                    "priority": "must_have",
                    "adjacency_preferences": ["Kitchen", "Hall"],
                },
                {"room_type": "Master Bed Room", "count": 1, "priority": "must_have"},
                {"room_type": "washroom", "count": 2, "priority": "must_have"},
            ],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text(
        "North facing 30 by 50 feet with bedrooms and washrooms"
    )

    assert "questions" not in result
    room_types = [room["room_type"] for room in result["rooms"]]
    assert room_types == ["bedroom", "master_bedroom", "bathroom"]
    assert result["rooms"][0]["adjacency_preferences"] == ["kitchen", "living_room"]
    _assert_non_empty_assumptions_with_message(
        result,
        "normalized room names to canonical room types",
    )


def test_living_hall_alias_normalizes_to_living_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        {
            "plot": {"width_ft": 30, "depth_ft": 60, "facing_direction": "N"},
            "rooms": [
                {"room_type": "living hall", "count": 2, "priority": "must_have"},
                {"room_type": "Kitchen", "count": 2, "priority": "must_have"},
            ],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    _set_fake_client(monkeypatch, payload)

    result = requirement_parser.extract_requirements_from_text(
        "30 by 60 north facing, two families with living hall and kitchen"
    )

    assert "questions" not in result
    room_types = [room["room_type"] for room in result["rooms"]]
    assert room_types == ["living_room", "kitchen"]


def test_retries_malformed_first_response_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = "not json"
    second = json.dumps(
        {
            "plot": {"width_ft": 30, "depth_ft": 40, "facing_direction": "N"},
            "rooms": [{"room_type": "bedroom", "count": 2, "priority": "must_have"}],
            "floors": 1,
            "notes": "",
            "assumptions_made": [],
        }
    )
    client = _MockSequenceClient([first, second])
    monkeypatch.setattr(requirement_parser, "get_llm_client", lambda: client)

    result = requirement_parser.extract_requirements_from_text(
        "30 by 40 feet north facing with 2 bedrooms"
    )

    assert "questions" not in result
    assert result["plot"]["width_ft"] == 30.0
    assert result["rooms"][0]["room_type"] == "bedroom"
    assert client.calls == 2


def test_single_attempt_mode_disables_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _MockSequenceClient(["not json", json.dumps({"plot": {"total_area_sqft": 1000}})])
    monkeypatch.setattr(requirement_parser, "get_llm_client", lambda: client)
    monkeypatch.setenv("LLM_PARSE_ATTEMPTS", "1")

    result = requirement_parser.extract_requirements_from_text("1000 sqft plot")

    assert "questions" in result
    assert client.calls == 1
