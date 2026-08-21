"""Tests for the building-standards knowledge base and its fallback resolution.

Two kinds of test live here.

*Coverage and validation* tests load the real YAML under
``knowledge-base/standards`` -- not mocks -- so the suite fails when the KB
itself is wrong. A broken rule file is a production defect, not a fixture
problem.

*Resolution* tests build small synthetic KBs in ``tmp_path`` (see
``standards_fixtures``), because the real seed files are deliberately entirely
unauthored and so cannot exercise the paths where a value actually resolves.

The worst-case paths are the point of this file: a room with no city override, a
room with nothing at any tier, and every room the Vaastu KB names having either
a standards entry or an explicit "not applicable" marker.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.kb.room_types import canonical_room_types
from app.kb.standards_loader import (
    RESOLUTION_ORDER,
    Applicability,
    Origin,
    ProvenanceTier,
    StandardNotFoundError,
    StandardsKBValidationError,
    StandardsKnowledgeBase,
    Verification,
    coverage_report,
    load_standards_kb,
    normalize_city_name,
)
from app.kb.vaastu_loader import load_vaastu_kb
from tests.standards_fixtures import (
    FAKE_CITY_SOURCE,
    TODO,
    UNVERIFIED,
    VERIFIED,
    circulation,
    not_applicable_room_minimum,
    placeholder_room_minimum,
    placeholder_setback_band,
    room_minimum,
    setback_band,
    ventilation,
    write_kb,
)


@pytest.fixture(scope="module")
def real_kb() -> StandardsKnowledgeBase:
    """The real knowledge base, loaded from disk."""
    return load_standards_kb()


# ------------------------------------------------------------------ real KB coverage


def test_real_kb_loads_from_disk(real_kb: StandardsKnowledgeBase) -> None:
    assert real_kb.room_minimums
    assert real_kb.ventilation
    assert real_kb.circulation
    assert real_kb.setback.bands


def test_every_vaastu_room_type_has_a_standards_entry_or_a_not_applicable_marker(
    real_kb: StandardsKnowledgeBase,
) -> None:
    """No room the Vaastu KB scores may be silently missing from the standards KB.

    A ``not_applicable`` entry counts as covered -- a pooja room has no NBC
    minimum area and that is the expected answer, not a gap. What is not
    acceptable is a room type nobody has listed at all, because the compliance
    layer would then have nothing to check it against and no record of why.
    """
    vaastu_rooms = set(load_vaastu_kb().room_rules)
    assert vaastu_rooms, "the Vaastu KB defines no rooms; this test would pass vacuously"

    missing = real_kb.missing_room_standards(vaastu_rooms)
    assert missing == [], (
        f"room type(s) {missing} are scored by the Vaastu KB but have no standards "
        f"entry at all. Add an entry -- an explicit applicability: not_applicable with "
        f"a reason is a valid answer; silence is not"
    )

    for room_type in sorted(vaastu_rooms):
        entry = real_kb.room_minimums[room_type]
        assert entry.is_not_applicable or entry.is_placeholder or entry.populated_fields(), (
            f"{room_type} has an entry that is neither authored, nor an acknowledged "
            f"placeholder, nor marked not applicable"
        )


def test_pooja_room_is_marked_not_applicable_with_a_reason(
    real_kb: StandardsKnowledgeBase,
) -> None:
    """The canonical 'expected absence' case is recorded as an answer, not a gap."""
    entry = real_kb.room_minimums["pooja_room"]
    assert entry.applicability is Applicability.NOT_APPLICABLE
    assert entry.not_applicable_reason and entry.not_applicable_reason.strip()
    assert "pooja_room" in real_kb.not_applicable_room_types()


def test_not_applicable_resolves_instead_of_raising(
    real_kb: StandardsKnowledgeBase,
) -> None:
    """'The code says nothing here' must come back as a result, not an exception."""
    resolved = real_kb.resolve_room_minimums("pooja_room", city="Pune")
    assert resolved.is_not_applicable
    assert resolved.standard.min_area_sqm is None
    assert resolved.provenance.note


def test_real_kb_covers_the_whole_canonical_vocabulary(
    real_kb: StandardsKnowledgeBase,
) -> None:
    assert real_kb.missing_room_standards(canonical_room_types()) == []
    assert set(real_kb.ventilation) == canonical_room_types()


def test_seed_files_declare_themselves_as_the_national_fallback(
    real_kb: StandardsKnowledgeBase,
) -> None:
    """The flag is what stops a national stand-in being reported as a local standard."""
    seed_files = (
        "room_minimums.yaml",
        "ventilation.yaml",
        "circulation.yaml",
        "setback_rules.yaml",
    )
    for name in seed_files:
        doc = yaml.safe_load((real_kb.root / name).read_text(encoding="utf-8"))
        assert doc["national_fallback"] is True, f"{name} must set national_fallback: true"


def test_city_overrides_stub_loads_empty(real_kb: StandardsKnowledgeBase) -> None:
    """An empty stub is a valid state: everything falls back to national."""
    assert real_kb.known_cities() == []


def test_coverage_report_separates_gaps_from_answers(
    real_kb: StandardsKnowledgeBase,
) -> None:
    report = coverage_report(real_kb)
    assert report["missing_room_standards"] == []
    assert "pooja_room" in report["not_applicable"]
    assert set(report["not_applicable"]).isdisjoint(report["missing_room_standards"])


def test_resolution_order_is_city_then_national() -> None:
    assert RESOLUTION_ORDER == (Origin.CITY_OVERRIDE, Origin.NATIONAL_FALLBACK)


# --------------------------------------------------------- tier 2: national fallback


def test_room_type_with_no_city_override_falls_back_to_national_and_is_tagged(
    tmp_path: Path,
) -> None:
    """WORST-CASE PATH 1: a city is on file but says nothing about this room.

    The national value must be used, and it must be *labelled* as a fallback so
    the report can tell the customer no local data was found for their city.
    """
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
            room_minimum("bedroom", min_area_sqm=9.0, min_width_m=2.4),
        ],
        cities={
            "pune": {
                "display_name": "Pune",
                "authority": "TEST FIXTURE — fictional PMC DCR",
                # Pune restates the kitchen only. The bedroom is not mentioned.
                "room_minimums": [
                    room_minimum(
                        "kitchen",
                        min_area_sqm=6.5,
                        min_width_m=2.0,
                        source=FAKE_CITY_SOURCE,
                    )
                ],
            }
        },
    )
    kb = load_standards_kb(root)

    resolved = kb.resolve_room_minimums("bedroom", city="Pune")

    assert resolved.tier is ProvenanceTier.NATIONAL_FALLBACK
    assert resolved.provenance.origin is Origin.NATIONAL_FALLBACK
    assert resolved.value("min_area_sqm") == 9.0
    assert resolved.provenance.requested_city == "pune"
    assert resolved.provenance.resolved_city is None
    assert "no local standard on file for pune" in resolved.provenance.note
    assert not resolved.provenance.is_local_standard


def test_a_partial_city_override_does_not_blank_the_rest(tmp_path: Path) -> None:
    """The half a DCR covers wins; the other half still falls back, correctly tagged."""
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
            room_minimum("bedroom", min_area_sqm=9.0, min_width_m=2.4),
        ],
        cities={
            "pune": {
                "display_name": "Pune",
                "authority": "TEST FIXTURE — fictional PMC DCR",
                "room_minimums": [
                    room_minimum(
                        "kitchen",
                        min_area_sqm=6.5,
                        min_width_m=2.0,
                        source=FAKE_CITY_SOURCE,
                    )
                ],
            }
        },
    )
    kb = load_standards_kb(root)

    kitchen = kb.resolve_room_minimums("kitchen", city="Pune")
    bedroom = kb.resolve_room_minimums("bedroom", city="Pune")

    assert kitchen.tier is ProvenanceTier.CITY_OVERRIDE
    assert kitchen.value("min_area_sqm") == 6.5
    assert bedroom.tier is ProvenanceTier.NATIONAL_FALLBACK
    assert bedroom.value("min_area_sqm") == 9.0


def test_no_city_supplied_still_resolves_and_says_so(tmp_path: Path) -> None:
    root = write_kb(tmp_path / "kb")
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen")

    assert resolved.tier is ProvenanceTier.NATIONAL_FALLBACK
    assert resolved.provenance.requested_city is None
    assert "No city was supplied" in resolved.provenance.note


def test_unknown_city_falls_back_rather_than_raising(tmp_path: Path) -> None:
    """A city we have no DCR for is an ordinary fallback, not an error."""
    root = write_kb(tmp_path / "kb")
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city="Nagpur")

    assert resolved.tier is ProvenanceTier.NATIONAL_FALLBACK
    assert "Nagpur".lower() in resolved.provenance.note.lower()


# ------------------------------------------------------------- tier 1: city override


def test_city_override_wins_over_the_national_baseline(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8)],
        cities={
            "pune": {
                "display_name": "Pune",
                "authority": "TEST FIXTURE — fictional PMC DCR",
                "room_minimums": [
                    room_minimum(
                        "kitchen",
                        min_area_sqm=6.5,
                        min_width_m=2.0,
                        source=FAKE_CITY_SOURCE,
                    )
                ],
            }
        },
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city="Pune")

    assert resolved.tier is ProvenanceTier.CITY_OVERRIDE
    assert resolved.provenance.is_local_standard
    assert resolved.value("min_area_sqm") == 6.5
    assert resolved.provenance.resolved_city == "Pune"
    assert "governs over the national code" in resolved.provenance.note


@pytest.mark.parametrize("spelling", ["Pune", "  pune  ", "PUNE", "pu ne"])
def test_city_names_are_normalised(tmp_path: Path, spelling: str) -> None:
    root = write_kb(
        tmp_path / "kb",
        cities={
            normalize_city_name(spelling): {
                "display_name": spelling.strip(),
                "room_minimums": [
                    room_minimum(
                        "kitchen", min_area_sqm=6.5, min_width_m=2.0, source=FAKE_CITY_SOURCE
                    )
                ],
            }
        },
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city=spelling)
    assert resolved.tier is ProvenanceTier.CITY_OVERRIDE


def test_normalize_city_name_folds_separators() -> None:
    assert normalize_city_name("Navi Mumbai") == "navi_mumbai"
    assert normalize_city_name("navi-mumbai") == "navi_mumbai"
    assert normalize_city_name("  NAVI   MUMBAI ") == "navi_mumbai"


def test_duplicate_city_spellings_are_rejected(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        cities={
            "Navi Mumbai": {"display_name": "Navi Mumbai"},
            "navi-mumbai": {"display_name": "Navi Mumbai"},
        },
    )
    with pytest.raises(StandardsKBValidationError, match="normalises to"):
        load_standards_kb(root)


# ------------------------------------------------------------------- tier 3: nothing


def test_room_type_with_neither_city_override_nor_national_value_raises(
    tmp_path: Path,
) -> None:
    """WORST-CASE PATH 2: nothing at any tier. It must raise, not fabricate.

    ``study`` has an entry, but that entry has never been transcribed. An
    un-transcribed clause is not a standard, so the lookup fails loudly instead
    of handing the solver a null, a zero, or a plausible-looking guess.
    """
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
            placeholder_room_minimum("study"),
        ],
        cities={"pune": {"display_name": "Pune"}},
    )
    kb = load_standards_kb(root)

    with pytest.raises(StandardNotFoundError) as excinfo:
        kb.resolve_room_minimums("study", city="Pune")

    message = str(excinfo.value)
    assert "no standard found for room_minimums.study" in message
    assert "unauthored placeholder" in message
    assert "must not be defaulted or guessed" in message


def test_room_type_absent_from_the_kb_entirely_raises(tmp_path: Path) -> None:
    kb = load_standards_kb(write_kb(tmp_path / "kb"))
    with pytest.raises(StandardNotFoundError, match="no standard found for room_minimums"):
        kb.resolve_room_minimums("wine_cellar")


def test_lookups_never_return_none_for_an_unset_field(tmp_path: Path) -> None:
    """``value()`` refuses to let 'not transcribed' pass for 'no limit'."""
    root = write_kb(
        tmp_path / "kb",
        rooms=[room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8)],
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen")

    assert resolved.value("min_area_sqm") == 5.0
    with pytest.raises(StandardNotFoundError, match="no standard found for"):
        resolved.value("min_height_m")


def test_the_real_seed_kb_handles_room_minimums_in_its_current_authoring_state(
    real_kb: StandardsKnowledgeBase,
) -> None:
    """The seed KB may be placeholder-only or partially authored over time.

    This test stays stable across both states:
    - placeholder seed: lookup raises
    - authored seed: lookup resolves to a positive minimum
    """
    try:
        resolved = real_kb.resolve_room_minimums("kitchen", city="Pune")
    except StandardNotFoundError as exc:
        assert "no standard found for room_minimums.kitchen" in str(exc)
        return

    assert resolved.value("min_area_sqm") > 0
    assert resolved.value("min_width_m") > 0


# --------------------------------------------------------------- unverified tier


def test_unverified_national_value_is_tagged_unverified_not_fallback(
    tmp_path: Path,
) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum(
                "kitchen", min_area_sqm=5.0, min_width_m=1.8, verification=UNVERIFIED
            )
        ],
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city="Pune")

    assert resolved.tier is ProvenanceTier.UNVERIFIED
    assert resolved.provenance.origin is Origin.NATIONAL_FALLBACK
    assert resolved.provenance.verification is Verification.UNVERIFIED
    assert "not been verified against the primary source" in resolved.provenance.note


def test_unverified_city_override_is_never_reported_as_a_verified_local_standard(
    tmp_path: Path,
) -> None:
    """An untranscribed DCR must not masquerade as the customer's local standard."""
    root = write_kb(
        tmp_path / "kb",
        cities={
            "pune": {
                "display_name": "Pune",
                "authority": "TEST FIXTURE — fictional PMC DCR",
                "room_minimums": [
                    room_minimum(
                        "kitchen",
                        min_area_sqm=6.5,
                        min_width_m=2.0,
                        verification=UNVERIFIED,
                        source=FAKE_CITY_SOURCE,
                    )
                ],
            }
        },
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen", city="Pune")

    assert resolved.tier is ProvenanceTier.UNVERIFIED
    assert not resolved.provenance.is_local_standard
    # The origin detail is kept even though the tier masks it.
    assert resolved.provenance.origin is Origin.CITY_OVERRIDE
    assert resolved.value("min_area_sqm") == 6.5


def test_every_resolution_carries_a_tier_and_a_note(tmp_path: Path) -> None:
    """Provenance is not optional on any path out of the loader."""
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
            not_applicable_room_minimum("pooja_room", "no code minimum for this space"),
        ],
        vents=[ventilation("kitchen", min_openable_area_fraction=0.1)],
        elements=[circulation("corridor", min_clear_width_m=0.9)],
    )
    kb = load_standards_kb(root)
    resolutions = [
        kb.resolve_room_minimums("kitchen", city="Pune"),
        kb.resolve_room_minimums("pooja_room", city="Pune"),
        kb.resolve_ventilation("kitchen", city="Pune"),
        kb.resolve_circulation("corridor", city="Pune"),
        kb.resolve_setback(150.0, city="Pune"),
    ]
    for resolved in resolutions:
        assert resolved.tier in set(ProvenanceTier)
        assert resolved.provenance.note.strip()
        assert resolved.provenance.source.strip()


# ------------------------------------------------------------------------- setbacks


def test_setback_is_a_function_of_plot_area_not_a_constant(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        bands=[
            setback_band(
                "small", min_area=0, max_area=100, front_m=1.5, rear_m=1.5,
                side_left_m=0.0, side_right_m=0.0,
            ),
            setback_band(
                "large", min_area=100, max_area=None, front_m=3.0, rear_m=3.0,
                side_left_m=1.5, side_right_m=1.5,
            ),
        ],
    )
    kb = load_standards_kb(root)

    assert kb.resolve_setback(80.0).value("front_m") == 1.5
    assert kb.resolve_setback(250.0).value("front_m") == 3.0
    # The band boundary is half-open: min inclusive, max exclusive.
    assert kb.resolve_setback(100.0).key == "large"


def test_setback_city_override_wins_and_national_covers_the_rest(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        bands=[
            setback_band(
                "nat.small", min_area=0, max_area=100, front_m=1.5, rear_m=1.5,
                side_left_m=0.0, side_right_m=0.0,
            ),
            setback_band(
                "nat.large", min_area=100, max_area=None, front_m=3.0, rear_m=3.0,
                side_left_m=1.5, side_right_m=1.5,
            ),
        ],
        cities={
            "pune": {
                "display_name": "Pune",
                "authority": "TEST FIXTURE — fictional PMC DCR",
                "setback": {
                    "authoring_status": "authored",
                    # Pune describes small plots only.
                    "bands": [
                        setback_band(
                            "pune.small", min_area=0, max_area=100, front_m=1.0,
                            rear_m=1.0, side_left_m=0.0, side_right_m=0.0,
                            source=FAKE_CITY_SOURCE,
                        )
                    ],
                },
            }
        },
    )
    kb = load_standards_kb(root)

    small = kb.resolve_setback(80.0, city="Pune")
    large = kb.resolve_setback(250.0, city="Pune")

    assert small.tier is ProvenanceTier.CITY_OVERRIDE
    assert small.value("front_m") == 1.0
    assert large.tier is ProvenanceTier.NATIONAL_FALLBACK
    assert large.value("front_m") == 3.0


def test_untranscribed_setback_band_raises(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        bands=[placeholder_setback_band("nat.all", min_area=0, max_area=None)],
    )
    kb = load_standards_kb(root)
    with pytest.raises(StandardNotFoundError) as excinfo:
        kb.resolve_setback(150.0, city="Pune")
    assert "unauthored placeholder" in str(excinfo.value)
    assert "must not be guessed" in str(excinfo.value)


def test_zero_is_a_real_setback_value_not_an_absent_one(tmp_path: Path) -> None:
    """Row housing genuinely has zero side setbacks; 0.0 must not read as null."""
    root = write_kb(
        tmp_path / "kb",
        bands=[
            setback_band(
                "row", min_area=0, max_area=None, front_m=1.5, rear_m=1.5,
                side_left_m=0.0, side_right_m=0.0,
            )
        ],
    )
    resolved = load_standards_kb(root).resolve_setback(120.0)
    assert resolved.value("side_left_m") == 0.0


def test_non_positive_plot_area_raises(tmp_path: Path) -> None:
    kb = load_standards_kb(write_kb(tmp_path / "kb"))
    with pytest.raises(StandardNotFoundError, match="plot area must be positive"):
        kb.resolve_setback(0.0)


def test_setback_bands_must_tile_the_plot_area_axis(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        bands=[
            setback_band(
                "a", min_area=0, max_area=100, front_m=1.5, rear_m=1.5,
                side_left_m=0.0, side_right_m=0.0,
            ),
            setback_band(
                "b", min_area=150, max_area=None, front_m=3.0, rear_m=3.0,
                side_left_m=1.5, side_right_m=1.5,
            ),
        ],
    )
    with pytest.raises(StandardsKBValidationError, match="do not meet"):
        load_standards_kb(root)


def test_setback_bands_must_start_at_zero(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        bands=[
            setback_band(
                "a", min_area=50, max_area=None, front_m=1.5, rear_m=1.5,
                side_left_m=0.0, side_right_m=0.0,
            )
        ],
    )
    with pytest.raises(StandardsKBValidationError, match="must start at 0"):
        load_standards_kb(root)


# ---------------------------------------------------------------- loud validation


def test_placeholder_carrying_a_value_is_rejected(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum(
                "kitchen",
                min_area_sqm=5.0,
                min_width_m=1.8,
                source=TODO,
                last_verified=None,
                verification=UNVERIFIED,
            )
        ],
    )
    with pytest.raises(StandardsKBValidationError, match="marked as a placeholder"):
        load_standards_kb(root)


def test_authored_entry_missing_a_required_field_is_rejected(tmp_path: Path) -> None:
    root = write_kb(tmp_path / "kb", rooms=[room_minimum("kitchen", min_area_sqm=5.0)])
    with pytest.raises(StandardsKBValidationError, match="missing required field"):
        load_standards_kb(root)


def test_authored_entry_without_last_verified_is_rejected(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8, last_verified=None)],
    )
    with pytest.raises(StandardsKBValidationError, match="last_verified"):
        load_standards_kb(root)


def test_not_applicable_without_a_reason_is_rejected(tmp_path: Path) -> None:
    entry = room_minimum("pooja_room", applicability="not_applicable", last_verified=None)
    root = write_kb(tmp_path / "kb", rooms=[entry])
    with pytest.raises(StandardsKBValidationError, match="requires not_applicable_reason"):
        load_standards_kb(root)


def test_not_applicable_carrying_a_value_is_rejected(tmp_path: Path) -> None:
    entry = room_minimum(
        "pooja_room",
        min_area_sqm=4.0,
        min_width_m=1.5,
        applicability="not_applicable",
        not_applicable_reason="the code says nothing here",
        last_verified=None,
    )
    root = write_kb(tmp_path / "kb", rooms=[entry])
    with pytest.raises(StandardsKBValidationError, match="must carry no values"):
        load_standards_kb(root)


def test_reason_without_the_not_applicable_marker_is_rejected(tmp_path: Path) -> None:
    entry = room_minimum(
        "kitchen",
        min_area_sqm=5.0,
        min_width_m=1.8,
        not_applicable_reason="stray reason left behind",
    )
    root = write_kb(tmp_path / "kb", rooms=[entry])
    with pytest.raises(StandardsKBValidationError, match="not_applicable_reason is set"):
        load_standards_kb(root)


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    entry = room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8)
    entry["min_are_sqm"] = 5.0  # typo
    root = write_kb(tmp_path / "kb", rooms=[entry])
    with pytest.raises(StandardsKBValidationError, match="min_are_sqm"):
        load_standards_kb(root)


def test_room_type_outside_the_canonical_vocabulary_is_rejected(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[room_minimum("wine_cellar", min_area_sqm=5.0, min_width_m=1.8)],
    )
    with pytest.raises(StandardsKBValidationError, match="canonical vocabulary"):
        load_standards_kb(root)


def test_duplicate_room_type_is_rejected(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8),
            room_minimum("kitchen", min_area_sqm=6.0, min_width_m=2.0),
        ],
    )
    with pytest.raises(StandardsKBValidationError, match="defined more than once"):
        load_standards_kb(root)


def test_seed_file_without_the_national_fallback_flag_is_rejected(tmp_path: Path) -> None:
    root = write_kb(tmp_path / "kb", national_fallback=False)
    with pytest.raises(StandardsKBValidationError, match="national_fallback"):
        load_standards_kb(root)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    root = write_kb(tmp_path / "kb")
    (root / "ventilation.yaml").unlink()
    with pytest.raises(StandardsKBValidationError, match="missing"):
        load_standards_kb(root)


def test_malformed_yaml_is_rejected(tmp_path: Path) -> None:
    root = write_kb(tmp_path / "kb")
    (root / "circulation.yaml").write_text("elements: [ unclosed", encoding="utf-8")
    with pytest.raises(StandardsKBValidationError, match="not valid YAML"):
        load_standards_kb(root)


def test_city_overrides_without_a_cities_key_is_rejected(tmp_path: Path) -> None:
    root = write_kb(tmp_path / "kb")
    (root / "city_overrides.yaml").write_text("version: 1\n", encoding="utf-8")
    with pytest.raises(StandardsKBValidationError, match="no top-level 'cities' key"):
        load_standards_kb(root)


def test_circulation_element_referencing_an_unknown_room_type_is_rejected(
    tmp_path: Path,
) -> None:
    root = write_kb(
        tmp_path / "kb",
        elements=[
            circulation(
                "corridor", applies_to_room_types=["hallway"], min_clear_width_m=0.9
            )
        ],
    )
    with pytest.raises(StandardsKBValidationError, match="canonical vocabulary"):
        load_standards_kb(root)


def test_verified_entries_are_tagged_as_such(tmp_path: Path) -> None:
    root = write_kb(
        tmp_path / "kb",
        rooms=[
            room_minimum(
                "kitchen", min_area_sqm=5.0, min_width_m=1.8, verification=VERIFIED
            )
        ],
    )
    resolved = load_standards_kb(root).resolve_room_minimums("kitchen")
    assert resolved.provenance.verification is Verification.VERIFIED
    assert resolved.tier is ProvenanceTier.NATIONAL_FALLBACK
