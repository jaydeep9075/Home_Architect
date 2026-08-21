"""Canonical room-type vocabulary shared by the solver, the standards KB and Vaastu.

This is deliberately the *only* place the spelling of a room type is decided.
The solver emits these values, the standards knowledge base keys its
applicability predicates off them, and ``vaastu_loader`` refuses any Vaastu
rule whose ``room_type`` is not listed here -- so a typo in a YAML file is a
load-time error rather than a room that silently scores zero.

Adding a room type here without adding a matching entry to
``knowledge-base/vaastu/room_zones.yaml`` is reported at startup by
:func:`app.kb.vaastu_loader.coverage_report`.
"""

from __future__ import annotations

from enum import Enum


class RoomType(str, Enum):
    """Every space the solver is allowed to place on a plot."""

    ENTRANCE_FOYER = "entrance_foyer"
    LIVING_ROOM = "living_room"
    DINING_ROOM = "dining_room"
    KITCHEN = "kitchen"
    MASTER_BEDROOM = "master_bedroom"
    BEDROOM = "bedroom"
    CHILDREN_BEDROOM = "children_bedroom"
    GUEST_BEDROOM = "guest_bedroom"
    POOJA_ROOM = "pooja_room"
    STUDY = "study"
    HOME_OFFICE = "home_office"
    BATHROOM = "bathroom"
    TOILET = "toilet"
    STORE_ROOM = "store_room"
    UTILITY = "utility"
    STAIRCASE = "staircase"
    CORRIDOR = "corridor"
    BALCONY = "balcony"
    VERANDA = "veranda"
    COURTYARD = "courtyard"
    GARAGE = "garage"
    SERVANT_ROOM = "servant_room"
    OVERHEAD_WATER_TANK = "overhead_water_tank"
    UNDERGROUND_WATER_TANK = "underground_water_tank"
    SEPTIC_TANK = "septic_tank"


def canonical_room_types() -> frozenset[str]:
    """The room-type vocabulary as plain strings."""
    return frozenset(member.value for member in RoomType)
