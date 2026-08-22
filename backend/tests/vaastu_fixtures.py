"""Builders for Vaastu knowledge bases used by the scoring tests.

The seeded KB under ``knowledge-base/vaastu`` is largely unauthored, so the
scoring paths -- an ideal placement, a forbidden one, a remedy coming back with
a violation -- cannot be exercised against it as shipped. These helpers copy
the real KB and overwrite named entries with obviously synthetic rules, which
keeps the file schema and the loader's validation in the loop while giving the
tests values they can predict exactly.

The numbers here are test fixtures. They are not Vaastu guidance and must never
be copied into ``knowledge-base/``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

from app.kb.vaastu_loader import VaastuKnowledgeBase, default_kb_path, load_vaastu_kb

FIXTURE_SOURCE = "domain expert input"
FIXTURE_VERIFIED_ON = "2026-08-21"


def room_rule(
    room_type: str,
    *,
    ideal_zones: list[str],
    acceptable_zones: list[str] | None = None,
    forbidden_zones: list[str] | None = None,
    weight: int = 5,
    acceptable_not_ideal: int = 2,
    forbidden: int = 20,
    remedies: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """One authored ``room_zones`` rule, as the YAML would carry it."""
    return {
        "room_type": room_type,
        "ideal_zones": ideal_zones,
        "acceptable_zones": acceptable_zones or [],
        "forbidden_zones": forbidden_zones or [],
        "weight": weight,
        "violation_severity": {
            "acceptable_not_ideal": acceptable_not_ideal,
            "forbidden": forbidden,
        },
        "remedies": remedies or [],
        "source": FIXTURE_SOURCE,
        "last_verified": FIXTURE_VERIFIED_ON,
    }


TODO_SOURCE = "TODO -- awaiting expert input"


def placeholder_rule(room_type: str) -> dict[str, Any]:
    """An acknowledged gap: an entry that exists but carries no rule.

    The loader's coherence check defines a placeholder as an entry whose
    ``source`` starts with ``TODO`` and which holds no rule data at all, so both
    halves have to be right or the KB refuses to load.
    """
    return {
        "room_type": room_type,
        "ideal_zones": [],
        "acceptable_zones": [],
        "forbidden_zones": [],
        "weight": None,
        "violation_severity": None,
        "remedies": [],
        "notes": None,
        "source": TODO_SOURCE,
        "last_verified": None,
    }


def build_vaastu_kb(
    root: Path,
    *,
    room_rules: list[dict[str, Any]],
    brahmasthan_forbidden_occupants: list[str] | None = None,
    unauthored_room_types: list[str] | None = None,
) -> VaastuKnowledgeBase:
    """A loaded KB with ``room_rules`` applied over a copy of the real files.

    Each entry of ``room_rules`` replaces the matching ``room_type`` in
    ``room_zones.yaml``.

    ``unauthored_room_types`` forces the named entries back to placeholders.
    Tests that need an *unscorable* room have to say so explicitly: the seed
    ``room_zones.yaml`` now authors every room type in the vocabulary, so
    picking a room that "obviously has no rule" and relying on the seed file to
    leave it blank is a test that silently changes meaning the day someone
    authors that room -- which is exactly what happened to the ones that used
    ``garage``.
    """
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(default_kb_path(), root)

    room_zones_path = root / "room_zones.yaml"
    document = yaml.safe_load(room_zones_path.read_text(encoding="utf-8"))
    by_type = {entry["room_type"]: index for index, entry in enumerate(document["rooms"])}

    replacements = list(room_rules)
    replacements += [placeholder_rule(name) for name in (unauthored_room_types or [])]
    for rule in replacements:
        room_type = rule["room_type"]
        if room_type not in by_type:
            raise AssertionError(
                f"room_type {room_type!r} is not in room_zones.yaml; the canonical "
                f"vocabulary must be extended before a fixture can use it"
            )
        document["rooms"][by_type[room_type]] = rule
    room_zones_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    occupants = brahmasthan_forbidden_occupants or []
    brahmasthan_path = root / "brahmasthan_rules.yaml"
    brahmasthan = yaml.safe_load(brahmasthan_path.read_text(encoding="utf-8"))
    if occupants:
        brahmasthan["rule"].update(
            {
                "extent": {"grid": 9, "center_fraction": None},
                "forbidden_occupants": occupants,
                "discouraged_occupants": [],
                "permitted_occupants": [],
                "weight": 9,
                "violation_severity": {"acceptable_not_ideal": 8, "forbidden": 40},
                "source": FIXTURE_SOURCE,
                "last_verified": FIXTURE_VERIFIED_ON,
            }
        )
        brahmasthan_path.write_text(
            yaml.safe_dump(brahmasthan, sort_keys=False), encoding="utf-8"
        )

    return load_vaastu_kb(root)
