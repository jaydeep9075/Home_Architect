"""Builders for synthetic standards knowledge bases used by the tests.

The real seed files under ``knowledge-base/standards`` are, by design, entirely
unauthored: every value is null so that nothing un-transcribed can reach the
solver. That is the correct production state, but it means the *success* paths
-- a value resolving from a city override, a value falling back to the national
baseline -- cannot be exercised against it.

So the fallback-resolution tests build small, obviously-synthetic KBs in
``tmp_path``. The numbers below are test fixtures with fictional citations; they
are deliberately not plausible NBC values and must never be copied into
``knowledge-base/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

UNVERIFIED = "unverified_against_primary_source"
VERIFIED = "verified_against_primary_source"
TODO = "TODO — awaiting primary-source verification"

#: Obviously-fake citation, so a fixture value can never be mistaken for a real
#: clause if one ever leaks out of the test suite.
FAKE_NATIONAL_SOURCE = "TEST FIXTURE — fictional national clause 0.0"
FAKE_CITY_SOURCE = "TEST FIXTURE — fictional DCR clause 0.0"


def room_minimum(
    room_type: str,
    *,
    min_area_sqm: float | None = None,
    min_width_m: float | None = None,
    min_height_m: float | None = None,
    applicability: str = "applicable",
    not_applicable_reason: str | None = None,
    verification: str = VERIFIED,
    source: str = FAKE_NATIONAL_SOURCE,
    last_verified: str | None = "2026-01-01",
) -> dict[str, Any]:
    """One ``room_minimums`` entry. Defaults to an authored, verified entry."""
    return {
        "room_type": room_type,
        "min_area_sqm": min_area_sqm,
        "min_width_m": min_width_m,
        "min_height_m": min_height_m,
        "min_area_sqm_if_only_room": None,
        "applicability": applicability,
        "not_applicable_reason": not_applicable_reason,
        "verification": verification,
        "source": source,
        "last_verified": last_verified,
        "notes": None,
    }


def placeholder_room_minimum(room_type: str) -> dict[str, Any]:
    """A ``room_minimums`` entry that exists but has never been transcribed."""
    return room_minimum(
        room_type,
        min_area_sqm=None,
        min_width_m=None,
        verification=UNVERIFIED,
        source=TODO,
        last_verified=None,
    )


def not_applicable_room_minimum(room_type: str, reason: str) -> dict[str, Any]:
    """A ``room_minimums`` entry recording that the code prescribes nothing."""
    return room_minimum(
        room_type,
        applicability="not_applicable",
        not_applicable_reason=reason,
        verification=UNVERIFIED,
        source="TEST FIXTURE — no requirement prescribed for this space type",
        last_verified=None,
    )


def ventilation(
    room_type: str,
    *,
    min_openable_area_fraction: float | None = None,
    verification: str = VERIFIED,
    source: str = FAKE_NATIONAL_SOURCE,
    last_verified: str | None = "2026-01-01",
) -> dict[str, Any]:
    return {
        "room_type": room_type,
        "min_openable_area_fraction": min_openable_area_fraction,
        "min_natural_light_area_fraction": None,
        "min_air_changes_per_hour": None,
        "mechanical_ventilation_required": None,
        "min_openable_area_sqm": None,
        "applicability": "applicable",
        "not_applicable_reason": None,
        "verification": verification,
        "source": source,
        "last_verified": last_verified,
        "notes": None,
    }


def circulation(
    element: str,
    *,
    applies_to_room_types: list[str] | None = None,
    min_clear_width_m: float | None = None,
    verification: str = VERIFIED,
    source: str = FAKE_NATIONAL_SOURCE,
    last_verified: str | None = "2026-01-01",
) -> dict[str, Any]:
    return {
        "element": element,
        "applies_to_room_types": applies_to_room_types or [],
        "min_clear_width_m": min_clear_width_m,
        "min_clear_height_m": None,
        "max_travel_distance_m": None,
        "min_tread_m": None,
        "max_riser_m": None,
        "min_landing_depth_m": None,
        "max_slope_ratio": None,
        "applicability": "applicable",
        "not_applicable_reason": None,
        "verification": verification,
        "source": source,
        "last_verified": last_verified,
        "notes": None,
    }


def setback_band(
    band_id: str,
    *,
    min_area: float,
    max_area: float | None,
    front_m: float | None = None,
    rear_m: float | None = None,
    side_left_m: float | None = None,
    side_right_m: float | None = None,
    verification: str = VERIFIED,
    source: str = FAKE_NATIONAL_SOURCE,
    last_verified: str | None = "2026-01-01",
) -> dict[str, Any]:
    return {
        "id": band_id,
        "plot_area_sqm": {"min": min_area, "max": max_area},
        "front_m": front_m,
        "rear_m": rear_m,
        "side_left_m": side_left_m,
        "side_right_m": side_right_m,
        "verification": verification,
        "source": source,
        "last_verified": last_verified,
        "notes": None,
    }


def placeholder_setback_band(
    band_id: str, *, min_area: float, max_area: float | None
) -> dict[str, Any]:
    return setback_band(
        band_id,
        min_area=min_area,
        max_area=max_area,
        verification=UNVERIFIED,
        source=TODO,
        last_verified=None,
    )


def write_kb(
    root: Path,
    *,
    rooms: list[dict[str, Any]] | None = None,
    vents: list[dict[str, Any]] | None = None,
    elements: list[dict[str, Any]] | None = None,
    bands: list[dict[str, Any]] | None = None,
    cities: dict[str, Any] | None = None,
    national_fallback: bool = True,
    authority: str | None = "TEST FIXTURE — fictional national authority",
) -> Path:
    """Write a complete, loadable standards KB into ``root``."""
    root.mkdir(parents=True, exist_ok=True)

    def header(schema: str) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "version": 1,
            "schema": schema,
            "jurisdiction": "national",
            "authority": authority,
        }
        if national_fallback:
            doc["national_fallback"] = True
        return doc

    room_doc = header("standards.room_minimums/v1")
    room_doc["rooms"] = rooms or [room_minimum("kitchen", min_area_sqm=5.0, min_width_m=1.8)]
    (root / "room_minimums.yaml").write_text(
        yaml.safe_dump(room_doc, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    vent_doc = header("standards.ventilation/v1")
    vent_doc["rooms"] = vents or [ventilation("kitchen", min_openable_area_fraction=0.1)]
    (root / "ventilation.yaml").write_text(
        yaml.safe_dump(vent_doc, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    circ_doc = header("standards.circulation/v1")
    circ_doc["elements"] = elements or [
        circulation("corridor", applies_to_room_types=["corridor"], min_clear_width_m=0.9)
    ]
    (root / "circulation.yaml").write_text(
        yaml.safe_dump(circ_doc, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    setback_doc = header("standards.setback/v1")
    setback_doc["authoring_status"] = "authored"
    setback_doc["bands"] = bands or [
        setback_band(
            "test.band.all",
            min_area=0,
            max_area=None,
            front_m=1.0,
            rear_m=1.0,
            side_left_m=0.0,
            side_right_m=0.0,
        )
    ]
    (root / "setback_rules.yaml").write_text(
        yaml.safe_dump(setback_doc, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    (root / "city_overrides.yaml").write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "schema": "standards.city_overrides/v1",
                "cities": cities if cities is not None else {},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root
