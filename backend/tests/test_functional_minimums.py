"""Functional floors for spaces the code does not govern."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.kb.functional_minimums import (
    SCHEMA,
    FunctionalMinimumsError,
    functional_minimum,
    load_functional_minimums,
)


def _write(tmp_path: Path, rooms: list[dict], schema: str = SCHEMA) -> Path:
    path = tmp_path / "functional_minimums.yaml"
    path.write_text(
        yaml.safe_dump({"version": 1, "schema": schema, "rooms": rooms}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _entry(**overrides) -> dict:
    entry = {
        "room_type": "pooja_room",
        "min_area_sqft": 9.0,
        "min_width_ft": 2.5,
        "rationale": "A niche needs depth for the platform and room to kneel.",
    }
    entry.update(overrides)
    return entry


def test_the_shipped_file_loads_and_covers_the_not_applicable_rooms() -> None:
    """These are exactly the rooms ``room_minimums.yaml`` marks not_applicable.

    Without a floor for them the area objective collapses a pooja room to a
    six-inch sliver, because a smaller room is always cheaper.
    """
    table = load_functional_minimums()
    assert {"pooja_room", "overhead_water_tank", "underground_water_tank",
            "septic_tank"} <= set(table)
    for entry in table.values():
        assert entry.min_area_sqft > 0
        assert entry.min_width_ft > 0
        assert entry.rationale


def test_a_value_from_here_never_claims_to_be_statutory() -> None:
    """The whole reason this is a separate module from the standards loader."""
    assert load_functional_minimums()["pooja_room"].is_statutory is False


def test_a_missing_file_is_an_error_not_an_empty_table(tmp_path: Path) -> None:
    with pytest.raises(FunctionalMinimumsError):
        load_functional_minimums(tmp_path / "nope.yaml")


def test_an_unknown_room_type_is_refused(tmp_path: Path) -> None:
    """A typo here is a room that silently keeps no floor at all."""
    path = _write(tmp_path, [_entry(room_type="pooja_rom")])
    with pytest.raises(FunctionalMinimumsError, match="canonical vocabulary"):
        load_functional_minimums(path)


def test_a_repeated_room_type_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry(), _entry()])
    with pytest.raises(FunctionalMinimumsError, match="repeats"):
        load_functional_minimums(path)


@pytest.mark.parametrize("value", [0, -1, None, "wide", True])
def test_a_non_positive_dimension_is_refused(tmp_path: Path, value) -> None:
    path = _write(tmp_path, [_entry(min_width_ft=value)])
    with pytest.raises(FunctionalMinimumsError, match="positive number"):
        load_functional_minimums(path)


def test_an_entry_with_no_rationale_is_refused(tmp_path: Path) -> None:
    """A dimension nobody can justify is the kind that gets copied forward."""
    path = _write(tmp_path, [_entry(rationale="   ")])
    with pytest.raises(FunctionalMinimumsError, match="rationale"):
        load_functional_minimums(path)


def test_the_wrong_schema_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, [_entry()], schema="standards.room_minimums/v1")
    with pytest.raises(FunctionalMinimumsError, match="schema"):
        load_functional_minimums(path)


def test_invalid_yaml_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "functional_minimums.yaml"
    path.write_text("rooms: [unclosed", encoding="utf-8")
    with pytest.raises(FunctionalMinimumsError, match="not valid YAML"):
        load_functional_minimums(path)


def test_a_room_with_no_authored_floor_returns_none_rather_than_a_default(
    tmp_path: Path,
) -> None:
    """``None`` means "leave it unconstrained", and must not become a guess."""
    path = _write(tmp_path, [_entry()])
    assert functional_minimum("garage", path) is None
    assert functional_minimum("pooja_room", path) is not None


def test_a_broken_file_degrades_to_none_at_the_lookup(tmp_path: Path) -> None:
    """The solver asks per room; one bad file must not take generation down."""
    path = tmp_path / "functional_minimums.yaml"
    path.write_text("nonsense: true", encoding="utf-8")
    assert functional_minimum("pooja_room", path) is None
