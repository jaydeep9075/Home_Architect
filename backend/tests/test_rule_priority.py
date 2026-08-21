"""Tests for the fixed conflict-resolution priority order.

The priority order -- structural safety > legal/building code > Vaastu placement
> aesthetic preference -- is a permanent design decision. These tests exist to
make a change to it fail loudly and force a conversation, and to prove the two
properties the explanation layer depends on:

* the order cannot be reordered dynamically by the solver, and
* the losing rule's rationale survives the resolution, so the customer can be
  told *why* their Vaastu preference was overridden rather than just finding it
  quietly absent from the plan.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from app.kb.standards_loader import ProvenanceTier, load_standards_kb
from app.rules import priority
from app.rules.priority import (
    PRIORITY_ORDER,
    CandidateRule,
    MixedSubjectError,
    RuleCategory,
    RulePriorityError,
    UnresolvableConflictError,
    assert_priority_order_intact,
    priority_order,
    resolve_all,
    resolve_conflict,
    resolve_vaastu_vs_standard,
    standards_candidate,
    vaastu_candidate,
)
from tests.standards_fixtures import FAKE_CITY_SOURCE, room_minimum, write_kb

# --------------------------------------------------------------- the order itself


def test_priority_order_is_the_documented_one() -> None:
    assert PRIORITY_ORDER == (
        RuleCategory.STRUCTURAL_SAFETY,
        RuleCategory.LEGAL_BUILDING_CODE,
        RuleCategory.VAASTU_PLACEMENT,
        RuleCategory.AESTHETIC_PREFERENCE,
    )
    assert_priority_order_intact()
    assert priority_order() == PRIORITY_ORDER


def test_category_values_rank_in_the_documented_order() -> None:
    assert (
        RuleCategory.STRUCTURAL_SAFETY
        > RuleCategory.LEGAL_BUILDING_CODE
        > RuleCategory.VAASTU_PLACEMENT
        > RuleCategory.AESTHETIC_PREFERENCE
    )


def test_no_public_function_accepts_a_priority_override() -> None:
    """The solver must not be able to reorder priorities at runtime.

    Enforced structurally: if no entry point takes a parameter that could carry
    an alternative ordering, no caller can supply one. A future refactor that
    adds such a knob fails here, which is the point.
    """
    forbidden = {"priority", "priorities", "order", "ordering", "weight", "weights", "rank"}
    checked = 0
    for name, function in vars(priority).items():
        if name.startswith("_") or not inspect.isfunction(function):
            continue
        if function.__module__ != priority.__name__:
            continue  # imported helper, not one of this module's entry points
        checked += 1
        params = set(inspect.signature(function).parameters)
        offending = params & forbidden
        assert not offending, (
            f"{name}() accepts {sorted(offending)}, which would let a caller reorder "
            f"the fixed priority order at runtime. See the module docstring"
        )
    assert checked, "no entry points were inspected; this test would pass vacuously"


def test_priority_order_covers_every_category() -> None:
    assert set(PRIORITY_ORDER) == set(RuleCategory)


# ------------------------------------------------------------------- basic outcomes


def _vaastu(room: str = "kitchen", subject: str = "placement_zone") -> CandidateRule:
    return vaastu_candidate(
        rule_id="vaastu.room_zones.kitchen",
        room_type=room,
        subject=subject,
        requirement="kitchen placed in the south-east zone",
        rationale=(
            "The south-east is the fire zone (Agni); a kitchen placed there is held to "
            "support the health of the household."
        ),
        source="domain expert input",
    )


def _code(room: str = "kitchen", subject: str = "placement_zone") -> CandidateRule:
    return CandidateRule(
        rule_id="standards.setback.rear",
        category=RuleCategory.LEGAL_BUILDING_CODE,
        room_type=room,
        subject=subject,
        requirement="kitchen kept clear of the 3.0 m rear setback strip",
        rationale="The rear setback is mandatory open space and cannot be built on.",
        source="TEST FIXTURE — fictional DCR clause 0.0",
        provenance_tier="city_override",
    )


def _structural(room: str = "kitchen", subject: str = "placement_zone") -> CandidateRule:
    return CandidateRule(
        rule_id="structural.shear_wall.grid_c",
        category=RuleCategory.STRUCTURAL_SAFETY,
        room_type=room,
        subject=subject,
        requirement="kitchen kept clear of the grid C shear wall",
        rationale="Removing the shear wall would leave the frame without lateral bracing.",
        source="structural model, grid C",
    )


def _aesthetic(room: str = "kitchen", subject: str = "placement_zone") -> CandidateRule:
    return CandidateRule(
        rule_id="preference.kitchen.garden_view",
        category=RuleCategory.AESTHETIC_PREFERENCE,
        room_type=room,
        subject=subject,
        requirement="kitchen placed to overlook the garden",
        rationale="The client asked for a garden outlook from the kitchen sink.",
        source="client brief",
    )


def test_building_code_beats_vaastu() -> None:
    resolution = resolve_conflict(_vaastu(), _code())
    assert resolution.winner.rule_id == "standards.setback.rear"
    assert resolution.decided_by is RuleCategory.LEGAL_BUILDING_CODE


def test_structural_safety_beats_building_code() -> None:
    resolution = resolve_conflict(_code(), _structural())
    assert resolution.winner.rule_id == "structural.shear_wall.grid_c"


def test_vaastu_beats_aesthetic_preference() -> None:
    resolution = resolve_conflict(_aesthetic(), _vaastu())
    assert resolution.winner.rule_id == "vaastu.room_zones.kitchen"


def test_full_stack_resolves_top_down() -> None:
    resolution = resolve_conflict(_aesthetic(), _vaastu(), _code(), _structural())
    assert resolution.decided_by is RuleCategory.STRUCTURAL_SAFETY
    assert [rule.category for rule in resolution.overridden] == [
        RuleCategory.LEGAL_BUILDING_CODE,
        RuleCategory.VAASTU_PLACEMENT,
        RuleCategory.AESTHETIC_PREFERENCE,
    ]


def test_a_single_rule_resolves_to_itself_without_a_conflict() -> None:
    resolution = resolve_conflict(_vaastu())
    assert resolution.winner.rule_id == "vaastu.room_zones.kitchen"
    assert not resolution.had_conflict
    assert resolution.overridden == ()


# --------------------------------------------------- the losing rationale survives


def test_the_losing_rules_rationale_is_recorded_not_discarded() -> None:
    """WORST-CASE PATH 3: a genuine Vaastu-vs-standards conflict.

    The building code wins per the fixed order, but the Vaastu rule's reason for
    existing has to come back with the resolution. Without it the report can
    only say the kitchen is not in the south-east; it cannot say what was wanted
    or why it could not be had.
    """
    vaastu = _vaastu()
    resolution = resolve_vaastu_vs_standard(vaastu, _code())

    assert resolution.winner.category is RuleCategory.LEGAL_BUILDING_CODE
    assert resolution.had_conflict
    assert len(resolution.overridden) == 1

    overridden = resolution.overridden[0]
    assert overridden.rule_id == vaastu.rule_id
    assert overridden.category is RuleCategory.VAASTU_PLACEMENT
    assert overridden.rationale == vaastu.rationale
    assert overridden.requirement == vaastu.requirement
    assert overridden.source == vaastu.source
    assert overridden.overridden_by == "standards.setback.rear"
    assert vaastu.rationale in resolution.overridden_rationales()


def test_the_customer_facing_explanation_names_both_sides() -> None:
    resolution = resolve_vaastu_vs_standard(_vaastu(), _code())
    overridden = resolution.overridden[0]

    assert "Vaastu placement" in overridden.explanation
    assert "building code" in overridden.explanation
    assert "south-east" in overridden.explanation  # what the customer wanted
    assert "fire zone (Agni)" in overridden.explanation  # why they wanted it
    assert "rear setback" in overridden.explanation  # why they cannot have it

    assert "standards.setback.rear" in resolution.explanation
    assert "vaastu.room_zones.kitchen" in resolution.explanation
    assert "structural safety > building code" in resolution.explanation


def test_every_loser_in_a_multi_way_conflict_keeps_its_rationale() -> None:
    rules = [_aesthetic(), _vaastu(), _code(), _structural()]
    resolution = resolve_conflict(*rules)
    kept = set(resolution.overridden_rationales())
    for rule in rules:
        if rule.rule_id != resolution.winner.rule_id:
            assert rule.rationale in kept


def test_a_rule_without_a_rationale_is_refused_at_construction() -> None:
    """A rule that cannot be explained must not enter the pipeline at all."""
    with pytest.raises(ValueError, match="rationale must be non-empty"):
        CandidateRule(
            rule_id="x",
            category=RuleCategory.VAASTU_PLACEMENT,
            room_type="kitchen",
            subject="placement_zone",
            requirement="something",
            rationale="   ",
            source="somewhere",
        )


# ------------------------------------------------------------ provenance passthrough


def test_the_standards_provenance_tier_survives_conflict_resolution(
    tmp_path: Path,
) -> None:
    """A national fallback that overrode a Vaastu preference must say so.

    "Your kitchen was moved because your city requires it" and "...because the
    national code requires it and we have no data for your city" are different
    messages to the customer, and the difference has to survive from the loader,
    through the conflict, into the report.
    """
    root = write_kb(
        tmp_path / "kb",
        rooms=[room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8)],
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city="Nagpur")
    assert resolved.tier is ProvenanceTier.NATIONAL_FALLBACK

    code_rule = standards_candidate(
        resolved,
        rule_id="standards.room_minimums.kitchen",
        room_type="kitchen",
        subject="min_area_sqm",
        requirement="kitchen at least 5.0 m² in area",
        rationale="A kitchen below the code minimum cannot be sanctioned.",
        value=resolved.value("min_area_sqm"),
    )
    vaastu_rule = vaastu_candidate(
        rule_id="vaastu.room_zones.kitchen.compact",
        room_type="kitchen",
        subject="min_area_sqm",
        requirement="kitchen kept compact so the south-east corner stays uncrowded",
        rationale="A compact south-east kitchen is the preferred proportion.",
        source="domain expert input",
    )

    resolution = resolve_vaastu_vs_standard(vaastu_rule, code_rule)

    assert resolution.winner.provenance_tier == ProvenanceTier.NATIONAL_FALLBACK.value
    assert "national_fallback" in resolution.overridden[0].explanation
    assert "no local standard on file for nagpur" in resolution.winner.rationale


def test_a_city_override_tier_also_survives(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        cities={
            "pune": {
                "display_name": "Pune",
                "authority": "TEST FIXTURE — fictional PMC DCR",
                "room_minimums": [
                    room_minimum(
                        "kitchen", min_area_sqm=6.5, min_width_m=2.0, source=FAKE_CITY_SOURCE
                    )
                ],
            }
        },
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city="Pune")
    code_rule = standards_candidate(
        resolved,
        rule_id="standards.room_minimums.kitchen",
        room_type="kitchen",
        subject="min_area_sqm",
        requirement="kitchen at least 6.5 m² in area",
        rationale="A kitchen below the local minimum cannot be sanctioned.",
    )
    resolution = resolve_vaastu_vs_standard(
        vaastu_candidate(
            rule_id="vaastu.room_zones.kitchen.compact",
            room_type="kitchen",
            subject="min_area_sqm",
            requirement="kitchen kept compact",
            rationale="A compact south-east kitchen is the preferred proportion.",
            source="domain expert input",
        ),
        code_rule,
    )
    assert resolution.winner.provenance_tier == ProvenanceTier.CITY_OVERRIDE.value
    assert "city_override" in resolution.overridden[0].explanation


# ------------------------------------------------------------------ misuse is loud


def test_two_rules_in_the_same_category_that_disagree_raise() -> None:
    """The priority order cannot break a tie inside one category, so it refuses to."""
    first = _code()
    second = CandidateRule(
        rule_id="standards.setback.front",
        category=RuleCategory.LEGAL_BUILDING_CODE,
        room_type="kitchen",
        subject="placement_zone",
        requirement="kitchen kept clear of the 4.5 m front setback strip",
        rationale="The front setback is mandatory open space.",
        source="TEST FIXTURE — fictional DCR clause 0.1",
    )
    with pytest.raises(UnresolvableConflictError, match="cannot break a tie inside one category"):
        resolve_conflict(first, second)


def test_two_rules_in_the_same_category_that_agree_do_not_raise() -> None:
    duplicate = CandidateRule(
        rule_id="standards.setback.rear.restated",
        category=RuleCategory.LEGAL_BUILDING_CODE,
        room_type="kitchen",
        subject="placement_zone",
        requirement=_code().requirement,
        rationale="Restated by the local byelaw.",
        source="TEST FIXTURE — fictional DCR clause 0.2",
    )
    resolution = resolve_conflict(_code(), duplicate)
    assert resolution.decided_by is RuleCategory.LEGAL_BUILDING_CODE


def test_rules_for_different_subjects_are_not_treated_as_a_conflict() -> None:
    with pytest.raises(MixedSubjectError, match="different subjects"):
        resolve_conflict(_vaastu(subject="placement_zone"), _code(subject="min_area_sqm"))


def test_rules_for_different_rooms_are_not_treated_as_a_conflict() -> None:
    with pytest.raises(MixedSubjectError, match="different rooms"):
        resolve_vaastu_vs_standard(_vaastu(room="kitchen"), _code(room="bedroom"))


def test_resolve_all_groups_by_subject_and_drops_nothing() -> None:
    """A Vaastu zone rule and a minimum-area clause both apply; neither loses."""
    rules = [
        _vaastu(subject="placement_zone"),
        _code(subject="placement_zone"),
        vaastu_candidate(
            rule_id="vaastu.room_zones.bedroom",
            room_type="bedroom",
            subject="placement_zone",
            requirement="bedroom placed in the south-west zone",
            rationale="The south-west is held to suit rest and stability.",
            source="domain expert input",
        ),
    ]
    resolutions = resolve_all(rules)

    assert {(r.room_type, r.subject) for r in resolutions} == {
        ("kitchen", "placement_zone"),
        ("bedroom", "placement_zone"),
    }
    by_room = {r.room_type: r for r in resolutions}
    assert by_room["kitchen"].had_conflict
    assert not by_room["bedroom"].had_conflict
    assert by_room["bedroom"].winner.rule_id == "vaastu.room_zones.bedroom"


def test_resolve_conflict_with_no_rules_raises() -> None:
    with pytest.raises(RulePriorityError, match="at least one rule"):
        resolve_conflict()


def test_a_miscategorised_rule_in_the_vaastu_slot_raises() -> None:
    with pytest.raises(RulePriorityError, match="expected VAASTU_PLACEMENT"):
        resolve_vaastu_vs_standard(_code(), _code())


def test_a_miscategorised_rule_in_the_standards_slot_raises() -> None:
    with pytest.raises(RulePriorityError, match="expected LEGAL_BUILDING_CODE"):
        resolve_vaastu_vs_standard(_vaastu(), _aesthetic())
