"""The parser's learned guidance: what it keeps, and what it refuses to."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.parser.prompt_memory import (
    MAX_ACTIVE_DIRECTIVES,
    MAX_DIRECTIVE_CHARS,
    PromptMemory,
    PromptMemoryError,
    distil_lessons,
    guidance_block,
    load_memory,
    remember,
    retire,
    save_memory,
)


@pytest.fixture()
def store(tmp_path: Path) -> Path:
    return tmp_path / "learned" / "parser_directives.json"


# ------------------------------------------------------------------ storage


def test_a_missing_store_is_an_empty_memory_not_an_error(store: Path) -> None:
    memory = load_memory(store)
    assert memory.directives == []
    assert guidance_block(memory) == ""


def test_a_corrupt_store_raises_rather_than_silently_starting_over(store: Path) -> None:
    """Starting fresh would discard everything learned and look like working."""
    store.parent.mkdir(parents=True)
    store.write_text("{ this is not json", encoding="utf-8")

    with pytest.raises(PromptMemoryError):
        load_memory(store)


def test_a_saved_memory_round_trips(store: Path) -> None:
    memory, _ = remember(PromptMemory(), ["Assume a pooja room when none is named."])
    save_memory(memory, store)

    reloaded = load_memory(store)
    assert [item.text for item in reloaded.directives] == [
        "Assume a pooja room when none is named."
    ]
    assert reloaded.corrections_seen == 1


def test_saving_leaves_no_temporary_file_behind(store: Path) -> None:
    save_memory(remember(PromptMemory(), ["Work in metres."])[0], store)
    assert store.exists()
    assert not list(store.parent.glob("*.tmp"))


# ----------------------------------------------------------------- learning


def test_a_repeated_lesson_raises_its_evidence_instead_of_duplicating() -> None:
    lesson = "This client expects a pooja room."
    memory, first = remember(PromptMemory(), [lesson])
    memory, second = remember(memory, [lesson])

    assert first == [lesson]
    assert second == [], "the second sighting is corroboration, not a new rule"
    assert len(memory.directives) == 1
    assert memory.directives[0].evidence_count == 2


def test_corroborated_directives_are_injected_first() -> None:
    memory, _ = remember(PromptMemory(), ["Rule A", "Rule B"])
    memory, _ = remember(memory, ["Rule B"])
    memory, _ = remember(memory, ["Rule B"])

    assert [item.text for item in memory.active()][0] == "Rule B"


def test_an_overlong_directive_is_dropped() -> None:
    memory, added = remember(PromptMemory(), ["x" * (MAX_DIRECTIVE_CHARS + 1)])
    assert added == []
    assert memory.directives == []


def test_blank_lessons_are_dropped() -> None:
    memory, added = remember(PromptMemory(), ["", "   ", "\n"])
    assert added == []


def test_only_a_bounded_number_of_directives_reach_the_prompt() -> None:
    """Past a point the accumulated preferences drown out the actual brief."""
    memory, _ = remember(PromptMemory(), [f"Rule {index}" for index in range(60)])
    assert len(memory.directives) == 60
    assert len(memory.active()) == MAX_ACTIVE_DIRECTIVES


def test_retiring_hides_a_directive_without_erasing_the_record() -> None:
    memory, _ = remember(PromptMemory(), ["Always assume a basement."])
    assert retire(memory, "basement", "wrong for this region") == 1

    assert memory.active() == []
    assert memory.directives[0].retired is True
    assert memory.directives[0].retired_reason == "wrong for this region"


def test_retiring_something_that_is_not_there_reports_zero() -> None:
    assert retire(PromptMemory(), "nothing matches this", "n/a") == 0


def test_relearning_a_retired_lesson_brings_it_back() -> None:
    memory, _ = remember(PromptMemory(), ["Assume a car porch."])
    retire(memory, "car porch", "withdrawn")
    memory, _ = remember(memory, ["Assume a car porch."])

    assert memory.directives[0].retired is False
    assert memory.active()


# ------------------------------------------------------------ the injection


def test_the_guidance_block_states_that_it_cannot_override_the_rules() -> None:
    """Precedence is the safety property, so it is written into the text itself.

    A learned preference must never be able to talk the model into supplying a
    plot dimension the brief does not state -- that is the one thing the parser
    exists to refuse.
    """
    memory, _ = remember(PromptMemory(), ["Assume 30x40 when no size is given."])
    block = " ".join(guidance_block(memory).split())

    assert "never override the numbered rules above" in block
    assert "no convention below can supply a plot dimension" in block
    assert "Assume 30x40 when no size is given." in block


def test_evidence_counts_are_shown_to_the_model() -> None:
    memory, _ = remember(PromptMemory(), ["Prefer larger kitchens."])
    memory, _ = remember(memory, ["Prefer larger kitchens."])
    assert "seen 2x" in guidance_block(memory)


# ---------------------------------------------------------------- distilling


def test_a_diff_becomes_directives_without_asking_a_model() -> None:
    """Model-authored text feeding the prompt that shapes the model is a loop
    nobody can review, so the lessons come from the structural diff instead."""
    lessons = distil_lessons(
        feedback_text="add a pooja room and drop the balcony",
        before={"plot": {"facing_direction": "N"}, "rooms": [{"room_type": "balcony", "count": 1}]},
        after={
            "plot": {"facing_direction": "N"},
            "rooms": [{"room_type": "pooja_room", "count": 1}],
        },
    )

    joined = " ".join(lessons)
    assert "pooja room" in joined
    assert "removed the balcony" in joined
    assert any(lesson.startswith("When the brief is ambiguous") for lesson in lessons)


def test_a_corrected_count_produces_a_directive_about_counts() -> None:
    lessons = distil_lessons(
        feedback_text="three bedrooms not two",
        before={"rooms": [{"room_type": "bedroom", "count": 2}]},
        after={"rooms": [{"room_type": "bedroom", "count": 3}]},
    )
    assert any("corrected from 2 to 3" in lesson for lesson in lessons)


def test_a_corrected_facing_produces_a_directive_about_reading_it() -> None:
    lessons = distil_lessons(
        feedback_text="it faces east",
        before={"plot": {"facing_direction": "N"}, "rooms": []},
        after={"plot": {"facing_direction": "E"}, "rooms": []},
    )
    assert any("facing direction" in lesson for lesson in lessons)


def test_feedback_alone_still_yields_a_lesson() -> None:
    assert distil_lessons(feedback_text="make the rooms bigger", before=None, after=None)


def test_no_feedback_and_no_diff_yields_nothing() -> None:
    assert distil_lessons(feedback_text="", before={}, after={}) == []


def test_lessons_survive_a_full_save_load_inject_cycle(store: Path) -> None:
    lessons = distil_lessons(
        feedback_text="always include a store room",
        before={"rooms": []},
        after={"rooms": [{"room_type": "store_room", "count": 1}]},
    )
    memory, _ = remember(load_memory(store), lessons)
    save_memory(memory, store)

    block = guidance_block(load_memory(store))
    assert "store room" in block
    assert json.loads(store.read_text(encoding="utf-8"))["corrections_seen"] == 1
