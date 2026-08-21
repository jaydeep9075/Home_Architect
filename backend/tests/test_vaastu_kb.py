"""Tests for the Vaastu knowledge base.

These load the real YAML files under ``knowledge-base/vaastu`` -- not mocks --
so the suite fails when the KB itself is wrong, which is the point: the KB is
data that drives a scoring engine, so a broken rule file is a production
defect, not a fixture problem.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from app.kb.room_types import RoomType, canonical_room_types
from app.kb.vaastu_loader import (
    ALL_FACING_DIRECTIONS,
    EXPERT_SOURCE,
    TODO_SOURCE,
    Direction,
    PlotShape,
    RoomZoneRule,
    VaastuKBError,
    VaastuKBValidationError,
    VaastuKnowledgeBase,
    VaastuRuleNotFoundError,
    coverage_report,
    default_kb_path,
    load_vaastu_kb,
    room_types_referenced_by_standards,
)


@pytest.fixture(scope="module")
def kb() -> VaastuKnowledgeBase:
    """The real knowledge base, loaded from disk."""
    return load_vaastu_kb()


@pytest.fixture
def kb_copy(tmp_path: Path) -> Path:
    """A writable copy of the real KB, for corruption tests."""
    destination = tmp_path / "vaastu"
    shutil.copytree(default_kb_path(), destination)
    return destination


def _rewrite(path: Path, mutate: Callable[[Any], None]) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")


# --------------------------------------------------------------------- coverage


def test_kb_loads_from_disk(kb: VaastuKnowledgeBase) -> None:
    assert kb.room_rules
    assert kb.entrance_rules
    assert kb.plot_shapes


def test_every_referenced_room_type_has_a_vaastu_rule(kb: VaastuKnowledgeBase) -> None:
    """Every room the solver or the standards KB names must have an entry.

    A placeholder entry counts -- an acknowledged gap is fine. What is not fine
    is a room type nobody has even listed, because that one scores silently.
    """
    referenced = canonical_room_types() | room_types_referenced_by_standards()
    assert kb.missing_room_rules(referenced) == []


def test_get_rule_resolves_every_canonical_room_type(kb: VaastuKnowledgeBase) -> None:
    for room_type in RoomType:
        assert kb.get_rule(room_type.value).room_type == room_type.value


def test_get_rule_raises_for_unknown_room_type(kb: VaastuKnowledgeBase) -> None:
    with pytest.raises(VaastuRuleNotFoundError, match="no Vaastu rule for room_type"):
        kb.get_rule("wine_cellar")


def test_coverage_report_lists_placeholders(kb: VaastuKnowledgeBase) -> None:
    report = coverage_report(kb)
    assert report["missing_room_rules"] == []
    assert report["placeholders"] == kb.placeholder_entries()


# --------------------------------------------------------------------- entrances


def test_all_eight_facing_directions_have_an_entrance_rule(
    kb: VaastuKnowledgeBase,
) -> None:
    assert len(ALL_FACING_DIRECTIONS) == 8
    assert set(kb.entrance_rules) == set(ALL_FACING_DIRECTIONS)


@pytest.mark.parametrize("facing", [d.value for d in Direction])
def test_entrance_lookup_resolves_for_every_facing(
    kb: VaastuKnowledgeBase, facing: str
) -> None:
    assert kb.get_entrance_rule(facing).facing_direction.value == facing


@pytest.mark.parametrize("facing", [d.value for d in Direction])
def test_corner_plot_lookup_resolves_for_every_facing(
    kb: VaastuKnowledgeBase, facing: str
) -> None:
    """Corner-plot lookups work even though only the rectangular case exists.

    With no corner override authored yet the base rule comes back -- the lookup
    degrades to the rectangular answer instead of raising or blanking out.
    """
    base = kb.get_entrance_rule(facing, corner_plot=False)
    corner = kb.get_entrance_rule(facing, corner_plot=True)
    assert corner.facing_direction == base.facing_direction
    assert corner.ideal_zones == base.ideal_zones


def test_unknown_facing_direction_raises(kb: VaastuKnowledgeBase) -> None:
    with pytest.raises(VaastuRuleNotFoundError, match="is not a facing direction"):
        kb.get_entrance_rule("north-north-east")


def test_missing_facing_direction_is_a_load_error(kb_copy: Path) -> None:
    _rewrite(kb_copy / "entrance_rules.yaml", lambda doc: doc["entrances"].pop(3))
    with pytest.raises(VaastuKBValidationError, match="missing an entrance rule"):
        load_vaastu_kb(kb_copy)


# --------------------------------------------------------------------- plot shapes


@pytest.mark.parametrize("shape", [s.value for s in PlotShape])
def test_every_plot_shape_resolves(kb: VaastuKnowledgeBase, shape: str) -> None:
    assert kb.get_plot_shape_rule(shape).shape.value == shape


def test_irregular_and_corner_shapes_are_modelled(kb: VaastuKnowledgeBase) -> None:
    for shape in (PlotShape.L_SHAPED, PlotShape.IRREGULAR, PlotShape.CORNER):
        assert kb.get_plot_shape_rule(shape.value) is not None


def test_cut_or_extended_corner_covers_all_four_corners(
    kb: VaastuKnowledgeBase,
) -> None:
    entry = kb.get_plot_shape_rule(PlotShape.CUT_OR_EXTENDED_CORNER.value)
    corners = {modifier.corner.value for modifier in entry.corner_modifiers}
    assert corners == {"northeast", "northwest", "southeast", "southwest"}


def test_unknown_plot_shape_raises(kb: VaastuKnowledgeBase) -> None:
    with pytest.raises(VaastuRuleNotFoundError, match="not a known plot shape"):
        kb.get_plot_shape_rule("triangular")


def test_missing_plot_shape_is_a_load_error(kb_copy: Path) -> None:
    _rewrite(kb_copy / "plot_shape_exceptions.yaml", lambda doc: doc["shapes"].pop(0))
    with pytest.raises(
        VaastuKBValidationError, match="missing an entry for plot shape"
    ):
        load_vaastu_kb(kb_copy)


# --------------------------------------------------------------------- strictness


def test_placeholder_carrying_rule_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="marked as a placeholder"):
        RoomZoneRule(room_type="kitchen", ideal_zones=["southeast"], source=TODO_SOURCE)


def test_authored_rule_with_holes_is_rejected() -> None:
    with pytest.raises(ValueError, match="missing required field"):
        RoomZoneRule(
            room_type="kitchen",
            ideal_zones=["southeast"],
            source=EXPERT_SOURCE,
            last_verified="2026-08-21",
        )


def test_authored_rule_without_last_verified_is_rejected() -> None:
    with pytest.raises(ValueError, match="last_verified"):
        RoomZoneRule(
            room_type="kitchen",
            ideal_zones=["southeast"],
            weight=8,
            violation_severity={"forbidden": 20, "acceptable_not_ideal": 5},
            source=EXPERT_SOURCE,
        )


def test_a_zone_cannot_be_both_ideal_and_forbidden() -> None:
    with pytest.raises(ValueError, match="two classifications"):
        RoomZoneRule(
            room_type="kitchen",
            ideal_zones=["southeast"],
            forbidden_zones=["southeast"],
            weight=8,
            violation_severity={"forbidden": 20, "acceptable_not_ideal": 5},
            source=EXPERT_SOURCE,
            last_verified="2026-08-21",
        )


def test_a_fully_authored_rule_is_accepted() -> None:
    """Strictness must not make a complete, well-formed rule unrepresentable.

    The zone values here are shape-of-the-data only, not a Vaastu claim.
    """
    rule = RoomZoneRule(
        room_type="kitchen",
        ideal_zones=["southeast"],
        acceptable_zones=["northwest"],
        forbidden_zones=["northeast"],
        weight=8,
        violation_severity={"forbidden": 20, "acceptable_not_ideal": 5},
        remedies=[{"condition": "example condition", "suggestion": "example remedy"}],
        source=EXPERT_SOURCE,
        last_verified="2026-08-21",
    )
    assert not rule.is_placeholder
    assert rule.weight == 8


def test_unknown_room_type_in_yaml_is_a_load_error(kb_copy: Path) -> None:
    def mutate(doc: Any) -> None:
        doc["rooms"][0]["room_type"] = "kichen"

    _rewrite(kb_copy / "room_zones.yaml", mutate)
    with pytest.raises(
        VaastuKBValidationError, match="not in the canonical vocabulary"
    ):
        load_vaastu_kb(kb_copy)


def test_unknown_key_in_yaml_is_a_load_error(kb_copy: Path) -> None:
    def mutate(doc: Any) -> None:
        doc["rooms"][0]["idea_zones"] = ["north"]

    _rewrite(kb_copy / "room_zones.yaml", mutate)
    with pytest.raises(VaastuKBValidationError, match="is invalid"):
        load_vaastu_kb(kb_copy)


def test_duplicate_room_type_is_a_load_error(kb_copy: Path) -> None:
    _rewrite(
        kb_copy / "room_zones.yaml",
        lambda doc: doc["rooms"].append(dict(doc["rooms"][0])),
    )
    with pytest.raises(VaastuKBValidationError, match="defined more than once"):
        load_vaastu_kb(kb_copy)


def test_unparseable_yaml_is_a_load_error(kb_copy: Path) -> None:
    (kb_copy / "staircase_rules.yaml").write_text("rule: [unclosed\n", encoding="utf-8")
    with pytest.raises(VaastuKBValidationError, match="not valid YAML"):
        load_vaastu_kb(kb_copy)


def test_missing_file_is_a_load_error(kb_copy: Path) -> None:
    (kb_copy / "brahmasthan_rules.yaml").unlink()
    with pytest.raises(VaastuKBValidationError, match="missing"):
        load_vaastu_kb(kb_copy)


def test_missing_directory_is_a_load_error(tmp_path: Path) -> None:
    with pytest.raises(VaastuKBError, match="not a directory"):
        load_vaastu_kb(tmp_path / "nope")
