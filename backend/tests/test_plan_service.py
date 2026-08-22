"""Refinement: free-text feedback becomes a bounded change to the brief."""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.api.plan_service import (
    RefinementError,
    apply_refinement,
    build_refinement_prompt,
    parse_refinement,
)


class _Client:
    """An LLM double that returns whatever the test wants it to propose."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.prompts: list[str] = []

    def extract_json(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.payload if isinstance(self.payload, str) else json.dumps(self.payload)


def _spec() -> dict[str, Any]:
    return {
        "plot": {"width_ft": 30.0, "depth_ft": 40.0, "facing_direction": "N"},
        "rooms": [
            {"room_type": "bedroom", "count": 2, "priority": "must_have",
             "adjacency_preferences": []},
            {"room_type": "kitchen", "count": 1, "priority": "must_have",
             "adjacency_preferences": []},
            {"room_type": "balcony", "count": 1, "priority": "nice_to_have",
             "adjacency_preferences": []},
        ],
        "floors": 1,
    }


def _refine(changes: list[dict], unhandled: list[str] | None = None):
    return apply_refinement(
        _spec(), "some feedback", _Client({"changes": changes, "unhandled": unhandled or []})
    )


# ------------------------------------------------------------------ prompt


def test_the_prompt_carries_the_canonical_vocabulary_and_the_current_spec() -> None:
    prompt = build_refinement_prompt("bigger kitchen", _spec())
    assert "master_bedroom" in prompt and "pooja_room" in prompt
    assert '"room_type": "kitchen"' in prompt
    assert "bigger kitchen" in prompt


# ------------------------------------------------------------- parsing edges


def test_fenced_json_is_read() -> None:
    payload = parse_refinement(
        "x", _spec(), _Client('```json\n{"changes": [], "unhandled": []}\n```')
    )
    assert payload == {"changes": [], "unhandled": []}


def test_json_buried_in_prose_is_recovered() -> None:
    payload = parse_refinement(
        "x", _spec(), _Client('Sure! {"changes": [], "unhandled": ["hi"]} Hope that helps.')
    )
    assert payload["unhandled"] == ["hi"]


def test_a_response_with_no_json_at_all_is_an_error_not_a_silent_no_op() -> None:
    with pytest.raises(RefinementError):
        parse_refinement("x", _spec(), _Client("I could not understand that."))


# ------------------------------------------------------------- applying ops


def test_adding_a_room_that_is_not_in_the_brief_appends_it() -> None:
    revised, applied, _ = _refine(
        [{"op": "add_room", "room_type": "study", "count": 1, "priority": "nice_to_have"}]
    )
    types = [room["room_type"] for room in revised["rooms"]]
    assert "study" in types
    assert applied == ["added 1 x study"]


def test_adding_a_room_that_already_exists_raises_its_count() -> None:
    revised, applied, _ = _refine([{"op": "add_room", "room_type": "bedroom", "count": 1}])
    bedroom = next(r for r in revised["rooms"] if r["room_type"] == "bedroom")
    assert bedroom["count"] == 3
    assert "increased bedroom to 3" in applied


def test_removing_a_room_drops_it() -> None:
    revised, applied, _ = _refine([{"op": "remove_room", "room_type": "balcony"}])
    assert "balcony" not in [room["room_type"] for room in revised["rooms"]]
    assert "removed balcony" in applied


def test_setting_a_count_to_zero_removes_the_room() -> None:
    revised, applied, _ = _refine([{"op": "set_count", "room_type": "balcony", "count": 0}])
    assert "balcony" not in [room["room_type"] for room in revised["rooms"]]
    assert "removed balcony" in applied


def test_setting_an_area_and_a_priority() -> None:
    revised, applied, _ = _refine([
        {"op": "set_area", "room_type": "kitchen", "target_area_sqft": 140},
        {"op": "set_priority", "room_type": "balcony", "priority": "must_have"},
    ])
    kitchen = next(r for r in revised["rooms"] if r["room_type"] == "kitchen")
    balcony = next(r for r in revised["rooms"] if r["room_type"] == "balcony")
    assert kitchen["target_area_sqft"] == 140.0
    assert balcony["priority"] == "must_have"
    assert len(applied) == 2


def test_adjacency_is_filtered_to_the_canonical_vocabulary() -> None:
    revised, _, _ = _refine([
        {"op": "set_adjacency", "room_type": "kitchen",
         "adjacent_to": ["dining_room", "spaceship"]},
    ])
    kitchen = next(r for r in revised["rooms"] if r["room_type"] == "kitchen")
    assert kitchen["adjacency_preferences"] == ["dining_room"]


def test_setting_the_plot_recomputes_its_area() -> None:
    revised, _, _ = _refine([{"op": "set_plot", "width_ft": 40, "depth_ft": 50}])
    assert revised["plot"]["total_area_sqft"] == 2000.0


# --------------------------------------------------- the boundary that matters


def test_an_unknown_room_type_is_refused_and_reported_not_applied() -> None:
    """The model proposes; this function decides.

    An LLM reading free text is the right tool for "what did they mean" and the
    wrong one to trust with "what shall we change", so anything outside the
    known vocabulary becomes a note the client sees rather than a silent edit.
    """
    revised, applied, unhandled = _refine([
        {"op": "add_room", "room_type": "helipad", "count": 1},
        {"op": "add_room", "room_type": "study", "count": 1},
    ])
    assert "study" in [room["room_type"] for room in revised["rooms"]]
    assert "helipad" not in [room["room_type"] for room in revised["rooms"]]
    assert any("helipad" in note for note in unhandled)
    assert applied == ["added 1 x study"]


def test_an_invented_operation_is_refused() -> None:
    _, _, unhandled = _refine([
        {"op": "demolish_everything"},
        {"op": "add_room", "room_type": "study", "count": 1},
    ])
    assert any("demolish_everything" in note for note in unhandled)


def test_a_nonsense_compass_direction_is_refused() -> None:
    _, _, unhandled = _refine([
        {"op": "set_facing", "facing_direction": "UPWARDS"},
        {"op": "add_room", "room_type": "study", "count": 1},
    ])
    assert any("UPWARDS" in note for note in unhandled)


def test_negative_plot_dimensions_are_refused() -> None:
    _, _, unhandled = _refine([
        {"op": "set_plot", "width_ft": -5, "depth_ft": 40},
        {"op": "add_room", "room_type": "study", "count": 1},
    ])
    assert any("positive numbers" in note for note in unhandled)


def test_feedback_that_changes_nothing_is_an_error_rather_than_a_silent_reprint() -> None:
    """Re-solving an unchanged brief and calling it a revision is a lie."""
    with pytest.raises(RefinementError):
        _refine([], unhandled=["I would like it to be nicer"])


def test_the_original_spec_is_never_mutated() -> None:
    original = _spec()
    apply_refinement(
        original,
        "drop the balcony",
        _Client({"changes": [{"op": "remove_room", "room_type": "balcony"}], "unhandled": []}),
    )
    assert [room["room_type"] for room in original["rooms"]] == ["bedroom", "kitchen", "balcony"]


# ----------------------------------------------------- vague size feedback


def test_a_vague_size_request_becomes_a_scale_not_an_invented_number() -> None:
    """"A bit bigger" is the commonest feedback there is.

    Before ``scale_area`` existed the schema had no way to express it, so the
    model recorded it as a note -- which reads as understood and changes
    nothing. A multiplier keeps the client's vagueness intact rather than making
    the model invent a square-foot figure it has no basis for.
    """
    revised, applied, unhandled = _refine(
        [{"op": "scale_area", "room_type": "kitchen", "factor": 1.2}]
    )
    kitchen = next(r for r in revised["rooms"] if r["room_type"] == "kitchen")

    assert kitchen["target_area_sqft"] > 0
    assert unhandled == []
    assert applied and "increased kitchen" in applied[0]


def test_scaling_an_existing_target_multiplies_it() -> None:
    spec = _spec()
    spec["rooms"][1]["target_area_sqft"] = 100.0  # kitchen
    revised, _, _ = apply_refinement(
        spec,
        "bigger kitchen",
        _Client({"changes": [{"op": "scale_area", "room_type": "kitchen", "factor": 1.4}],
                 "unhandled": []}),
    )
    kitchen = next(r for r in revised["rooms"] if r["room_type"] == "kitchen")
    assert kitchen["target_area_sqft"] == pytest.approx(140.0)


def test_scaling_a_room_with_no_stated_target_starts_from_its_type_default() -> None:
    revised, _, _ = _refine([{"op": "scale_area", "room_type": "kitchen", "factor": 0.7}])
    kitchen = next(r for r in revised["rooms"] if r["room_type"] == "kitchen")
    assert 0 < kitchen["target_area_sqft"] < 100.0


@pytest.mark.parametrize("factor", [0, -1, 12.0, 0.05, "big", None])
def test_an_absurd_scale_factor_is_refused(factor) -> None:
    _, _, unhandled = _refine([
        {"op": "scale_area", "room_type": "kitchen", "factor": factor},
        {"op": "add_room", "room_type": "study", "count": 1},
    ])
    assert any("scale factor" in note for note in unhandled)


def test_scaling_a_room_that_is_not_in_the_brief_is_refused() -> None:
    _, _, unhandled = _refine([
        {"op": "scale_area", "room_type": "study", "factor": 1.2},
        {"op": "add_room", "room_type": "pooja_room", "count": 1},
    ])
    assert any("study" in note for note in unhandled)


def test_the_prompt_tells_the_model_to_scale_rather_than_invent_a_figure() -> None:
    prompt = build_refinement_prompt("make the pooja room a bit bigger", _spec())
    assert "scale_area" in prompt
    assert "Never invent a square-foot number" in prompt
