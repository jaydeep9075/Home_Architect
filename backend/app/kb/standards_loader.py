"""Typed loader for the building-standards knowledge base under ``knowledge-base/standards``.

This mirrors :mod:`app.kb.vaastu_loader` -- typed Pydantic models, unknown keys
forbidden, coherence enforced at load, **loud failures everywhere** -- and adds
the one thing the Vaastu KB does not need: a *tiered* resolution order, because
a building standard is not a single national number.

Resolution order, applied to every lookup
-----------------------------------------
1. **City override.** If ``city_overrides.yaml`` carries an entry for the
   requested city, it wins. A municipality's Development Control Regulations
   legally override the NBC where the two conflict: the NBC is a model code,
   the DCR is what is enforced at sanction.
2. **National NBC baseline.** The seed files (``room_minimums.yaml``,
   ``ventilation.yaml``, ``circulation.yaml``, ``setback_rules.yaml``), each
   marked ``national_fallback: true``.
3. **Nothing.** :class:`StandardNotFoundError` -- "no standard found for X".
   Never ``None``, never a zero, never a plausible-looking guess. A missing
   standard has to stop the pipeline, because a floor plan generated against a
   fabricated minimum is a plan that fails at sanction while looking compliant.

An entry that exists but has never been authored (all values null) counts as
*nothing*: it raises, with a message saying the entry exists and is unauthored,
so that gap stays distinguishable from a typo'd room type.

Provenance survives the pipeline
--------------------------------
Every lookup returns a :class:`ResolvedStandard`, never a bare number, and every
one carries a :class:`Provenance` naming the tier it came from:

``city_override``
    A verified local standard for the requested city.
``national_fallback``
    No local data for that city; the national baseline is standing in.
``unverified``
    A value is on file but nobody has checked it against the primary source
    (``verification: unverified_against_primary_source`` in the YAML). This
    label deliberately outranks the other two: an unverified DCR value must
    never be presented to a customer as a verified local standard.

The scoring and explanation layers (Phase 5) read this tier to tell the customer
whether a number is their municipality's actual requirement or a national
stand-in used in the absence of local data. That distinction is the difference
between "your plan complies" and "your plan complies with the national code, and
we could not check it against your city" -- so it must reach the final report
intact. Nothing in this module hands out a value stripped of it.

No building knowledge lives in this file. It is schema, validation, tiering and
lookup only; every actual clause value comes from the YAML.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Generic, NoReturn, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.config import get_settings
from app.kb.room_types import canonical_room_types

logger = logging.getLogger(__name__)

#: Sentinel recorded in ``source`` for an entry nobody has transcribed yet.
TODO_SOURCE = "TODO — awaiting primary-source verification"

ROOM_MINIMUMS_FILE = "room_minimums.yaml"
VENTILATION_FILE = "ventilation.yaml"
CIRCULATION_FILE = "circulation.yaml"
SETBACK_FILE = "setback_rules.yaml"
CITY_OVERRIDES_FILE = "city_overrides.yaml"


# --------------------------------------------------------------------------- errors


class StandardsKBError(RuntimeError):
    """Base class for every failure raised by this module."""


class StandardsKBValidationError(StandardsKBError):
    """A KB file is missing, unparseable, or violates the schema."""


class StandardNotFoundError(StandardsKBError):
    """No standard exists for the requested subject, at any tier.

    Raised instead of returning ``None`` or a default, so an un-transcribed
    clause stops the pipeline rather than becoming an invented minimum the
    solver then satisfies.
    """


# --------------------------------------------------------------------------- enums


class ProvenanceTier(str, Enum):
    """Which tier of the resolution order a returned value came from.

    Carried on every :class:`ResolvedStandard` and required to survive into the
    customer-facing report. See the module docstring.
    """

    CITY_OVERRIDE = "city_override"
    NATIONAL_FALLBACK = "national_fallback"
    UNVERIFIED = "unverified"


class Origin(str, Enum):
    """Structurally, which file the value was read from.

    Kept alongside :class:`ProvenanceTier` because ``UNVERIFIED`` masks the
    tier: an unverified city override reports ``tier=unverified`` (so it is
    never shown as a verified local standard) but ``origin=city_override`` (so
    the detail is not lost).
    """

    CITY_OVERRIDE = "city_override"
    NATIONAL_FALLBACK = "national_fallback"


class Applicability(str, Enum):
    """Whether the code prescribes anything at all for this subject.

    ``NOT_APPLICABLE`` is an *answer*, not a gap: a pooja room has no NBC
    minimum area, and that is expected. It resolves successfully, with null
    values and a stated reason, rather than raising.
    """

    APPLICABLE = "applicable"
    NOT_APPLICABLE = "not_applicable"


class Verification(str, Enum):
    """Whether a human has actually read the cited clause."""

    VERIFIED = "verified_against_primary_source"
    UNVERIFIED = "unverified_against_primary_source"


class StandardDomain(str, Enum):
    """The four standards families this KB holds."""

    ROOM_MINIMUMS = "room_minimums"
    VENTILATION = "ventilation"
    CIRCULATION = "circulation"
    SETBACK = "setback"


#: The resolution order, in the order it is applied. Exposed as data so the
#: explanation layer can render it. It is not configurable.
RESOLUTION_ORDER: tuple[Origin, ...] = (Origin.CITY_OVERRIDE, Origin.NATIONAL_FALLBACK)


# --------------------------------------------------------------------------- models


class _Strict(BaseModel):
    """Every KB model forbids unknown keys, so a typo is an error not a no-op."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class _Provenanced(_Strict):
    """Shared provenance fields and the placeholder/authored coherence rule.

    ``_VALUE_FIELDS`` is every field carrying an actual code value;
    ``_REQUIRED_FIELDS`` is the subset an authored entry must populate. An entry
    is a placeholder when ``source`` starts with ``TODO``. A placeholder
    carrying values -- or an authored entry with holes -- is rejected rather
    than half-honoured: both mean somebody stopped midway through transcribing a
    clause that the solver would then enforce as if it were whole.

    ``0`` and ``0.0`` are real values here (a row house genuinely has a zero
    side setback), so emptiness is tested as ``is None``, never as falsiness.
    """

    _VALUE_FIELDS: ClassVar[tuple[str, ...]] = ()
    _REQUIRED_FIELDS: ClassVar[tuple[str, ...]] = ()

    source: str = Field(min_length=1)
    last_verified: date | None = None
    verification: Verification

    @property
    def is_placeholder(self) -> bool:
        """True when this entry is an acknowledged gap, not a transcribed clause."""
        return self.source.strip().upper().startswith("TODO")

    @property
    def is_unverified(self) -> bool:
        """True when nobody has checked this entry against the primary source."""
        return self.verification is Verification.UNVERIFIED

    def populated_fields(self) -> list[str]:
        """Names of the value fields that actually carry a number."""
        return [name for name in self._VALUE_FIELDS if getattr(self, name, None) is not None]

    def _check_authoring(self, *, values_forbidden: bool, reason: str) -> None:
        populated = self.populated_fields()
        if values_forbidden:
            if populated:
                raise ValueError(
                    f"{reason}, so it must carry no values, but {populated} are set"
                )
            return
        if self.is_placeholder:
            if populated:
                raise ValueError(
                    f"entry is marked as a placeholder (source={self.source!r}) but "
                    f"carries values in {populated}. Either null those fields, or "
                    f"finish the entry and cite the clause in source"
                )
            if self.last_verified is not None:
                raise ValueError(
                    "a placeholder entry cannot have last_verified set; nobody has "
                    "verified it"
                )
            return
        if not populated:
            raise ValueError(
                f"entry cites source={self.source!r} but carries no values at all. "
                f"Populate it, mark it applicability: not_applicable with a reason, "
                f"or set source: {TODO_SOURCE!r}"
            )
        missing = [name for name in self._REQUIRED_FIELDS if name not in populated]
        if missing:
            raise ValueError(
                f"entry cites source={self.source!r} but is missing required field(s) "
                f"{missing}. A partially transcribed clause constrains the solver "
                f"wrongly, so it is refused"
            )
        if self.last_verified is None:
            raise ValueError(
                "last_verified (YYYY-MM-DD) is required once an entry has been "
                "authored, so a stale clause can be found later"
            )


class _StandardEntry(_Provenanced):
    """A provenanced entry that can also declare that the code says nothing here."""

    applicability: Applicability = Applicability.APPLICABLE
    not_applicable_reason: str | None = None
    notes: str | None = None

    @property
    def is_not_applicable(self) -> bool:
        """True when this entry records a deliberate 'the code is silent here'."""
        return self.applicability is Applicability.NOT_APPLICABLE

    @model_validator(mode="after")
    def _check_coherence(self) -> _StandardEntry:
        if self.is_not_applicable:
            if not (self.not_applicable_reason or "").strip():
                raise ValueError(
                    "applicability: not_applicable requires not_applicable_reason "
                    "explaining why the code prescribes nothing here -- an unexplained "
                    "'not applicable' is indistinguishable from an unfilled gap"
                )
            self._check_authoring(
                values_forbidden=True,
                reason="entry is marked applicability: not_applicable",
            )
            return self
        if self.not_applicable_reason is not None:
            raise ValueError(
                "not_applicable_reason is set but applicability is "
                f"{self.applicability.value!r}; set applicability: not_applicable or "
                f"clear the reason"
            )
        self._check_authoring(values_forbidden=False, reason="")
        return self


class RoomMinimums(_StandardEntry):
    """Minimum dimensions the code requires of one room type."""

    _VALUE_FIELDS = (
        "min_area_sqm",
        "min_width_m",
        "min_height_m",
        "min_area_sqm_if_only_room",
    )
    _REQUIRED_FIELDS = ("min_area_sqm", "min_width_m")

    room_type: str = Field(min_length=1)
    min_area_sqm: float | None = Field(default=None, gt=0)
    min_width_m: float | None = Field(default=None, gt=0)
    min_height_m: float | None = Field(default=None, gt=0)
    min_area_sqm_if_only_room: float | None = Field(default=None, gt=0)


class VentilationStandard(_StandardEntry):
    """Ventilation and natural-light requirements for one room type."""

    _VALUE_FIELDS = (
        "min_openable_area_fraction",
        "min_natural_light_area_fraction",
        "min_air_changes_per_hour",
        "mechanical_ventilation_required",
        "min_openable_area_sqm",
    )
    _REQUIRED_FIELDS = ("min_openable_area_fraction",)

    room_type: str = Field(min_length=1)
    min_openable_area_fraction: float | None = Field(default=None, gt=0, le=1)
    min_natural_light_area_fraction: float | None = Field(default=None, gt=0, le=1)
    min_air_changes_per_hour: float | None = Field(default=None, ge=0)
    mechanical_ventilation_required: bool | None = None
    min_openable_area_sqm: float | None = Field(default=None, gt=0)


class CirculationStandard(_StandardEntry):
    """Clearances for one circulation element.

    Keyed by ``element`` rather than by room type, because a doorway or a
    landing is not a room. ``applies_to_room_types`` links back to the canonical
    vocabulary where such a link exists, so the coverage check can see which
    rooms an element governs.
    """

    _VALUE_FIELDS = (
        "min_clear_width_m",
        "min_clear_height_m",
        "max_travel_distance_m",
        "min_tread_m",
        "max_riser_m",
        "min_landing_depth_m",
        "max_slope_ratio",
    )
    _REQUIRED_FIELDS = ("min_clear_width_m",)

    element: str = Field(min_length=1)
    applies_to_room_types: list[str] = Field(default_factory=list)
    min_clear_width_m: float | None = Field(default=None, gt=0)
    min_clear_height_m: float | None = Field(default=None, gt=0)
    max_travel_distance_m: float | None = Field(default=None, gt=0)
    min_tread_m: float | None = Field(default=None, gt=0)
    max_riser_m: float | None = Field(default=None, gt=0)
    min_landing_depth_m: float | None = Field(default=None, gt=0)
    max_slope_ratio: float | None = Field(default=None, gt=0)


class PlotAreaRange(_Strict):
    """A half-open plot-area band: ``min`` inclusive, ``max`` exclusive.

    ``max: null`` means unbounded above.
    """

    min: float = Field(ge=0)
    max: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _check_ordered(self) -> PlotAreaRange:
        if self.max is not None and self.max <= self.min:
            raise ValueError(f"max ({self.max}) must be greater than min ({self.min})")
        return self

    def contains(self, plot_area_sqm: float) -> bool:
        """True when a plot of this area falls in the band."""
        if plot_area_sqm < self.min:
            return False
        return self.max is None or plot_area_sqm < self.max

    def describe(self) -> str:
        """Human-readable band, for the explanation layer."""
        if self.max is None:
            return f"{self.min:g} sqm and above"
        return f"{self.min:g}-{self.max:g} sqm"


class SetbackBand(_Provenanced):
    """Required setbacks for plots whose area falls in one band.

    Setback is deliberately never a scalar in this codebase: it is a function of
    ``(plot_area_sqm, city)``. This is one cell of that function.
    """

    _VALUE_FIELDS = ("front_m", "rear_m", "side_left_m", "side_right_m")
    _REQUIRED_FIELDS = ("front_m", "rear_m", "side_left_m", "side_right_m")

    id: str = Field(min_length=1)
    plot_area_sqm: PlotAreaRange
    front_m: float | None = Field(default=None, ge=0)
    rear_m: float | None = Field(default=None, ge=0)
    side_left_m: float | None = Field(default=None, ge=0)
    side_right_m: float | None = Field(default=None, ge=0)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_coherence(self) -> SetbackBand:
        self._check_authoring(values_forbidden=False, reason="")
        return self


class SetbackTable(_Strict):
    """A complete, contiguous set of plot-area bands for one jurisdiction."""

    authoring_status: str = "authored"
    bands: tuple[SetbackBand, ...]

    @model_validator(mode="after")
    def _check_bands_tile_the_axis(self) -> SetbackTable:
        if not self.bands:
            raise ValueError("a setback table must define at least one plot-area band")
        ordered = sorted(self.bands, key=lambda band: band.plot_area_sqm.min)
        if ordered[0].plot_area_sqm.min != 0:
            raise ValueError(
                f"the first band starts at {ordered[0].plot_area_sqm.min} sqm; bands "
                f"must start at 0 so no plot size falls through unmatched"
            )
        seen: set[str] = set()
        for band in ordered:
            if band.id in seen:
                raise ValueError(f"band id {band.id!r} is used more than once")
            seen.add(band.id)
        for lower, upper in zip(ordered, ordered[1:], strict=False):
            if lower.plot_area_sqm.max is None:
                raise ValueError(
                    f"band {lower.id!r} is unbounded above but {upper.id!r} follows it; "
                    f"only the last band may be unbounded"
                )
            if lower.plot_area_sqm.max != upper.plot_area_sqm.min:
                raise ValueError(
                    f"bands {lower.id!r} and {upper.id!r} do not meet: one ends at "
                    f"{lower.plot_area_sqm.max} and the next starts at "
                    f"{upper.plot_area_sqm.min}. Overlaps and gaps both mean some plot "
                    f"size resolves ambiguously or not at all"
                )
        return self

    def band_for(self, plot_area_sqm: float) -> SetbackBand | None:
        """The band covering ``plot_area_sqm``, or ``None`` if no band does."""
        for band in self.bands:
            if band.plot_area_sqm.contains(plot_area_sqm):
                return band
        return None


class CityOverride(_Strict):
    """One municipality's DCR, as a partial overlay on the national baseline.

    Every collection is optional and may be partial. Anything a city does not
    restate resolves from the national baseline and is tagged
    ``national_fallback``, so a half-transcribed DCR stays honest about which
    half it covers instead of blanking the rest.
    """

    display_name: str | None = None
    authority: str | None = None
    supersedes_national: bool = True
    room_minimums: dict[str, RoomMinimums] = Field(default_factory=dict)
    ventilation: dict[str, VentilationStandard] = Field(default_factory=dict)
    circulation: dict[str, CirculationStandard] = Field(default_factory=dict)
    setback: SetbackTable | None = None
    notes: str | None = None


# --------------------------------------------------------------------------- provenance


class Provenance(_Strict):
    """Where a resolved value came from, and how far it can be trusted.

    Attached to every value this loader hands out. The explanation layer renders
    :attr:`note` more or less verbatim; the scoring layer branches on
    :attr:`tier`.
    """

    tier: ProvenanceTier
    origin: Origin
    jurisdiction: str
    authority: str | None
    source: str
    last_verified: date | None
    verification: Verification
    requested_city: str | None
    resolved_city: str | None
    note: str

    @property
    def is_local_standard(self) -> bool:
        """True only for a verified standard belonging to the requested city."""
        return self.tier is ProvenanceTier.CITY_OVERRIDE


StandardT = TypeVar("StandardT", bound=BaseModel)


class ResolvedStandard(BaseModel, Generic[StandardT]):
    """A standard plus the provenance that has to travel with it.

    Deliberately the only thing the lookups return. There is no accessor that
    yields a bare number, because a number without its tier cannot be explained
    to the customer -- and an unexplained number is exactly how a national
    fallback ends up being reported as the customer's local requirement.
    """

    model_config = ConfigDict(frozen=True)

    domain: StandardDomain
    key: str
    standard: StandardT
    provenance: Provenance

    @property
    def applicability(self) -> Applicability:
        return getattr(self.standard, "applicability", Applicability.APPLICABLE)

    @property
    def is_not_applicable(self) -> bool:
        """True when the code genuinely prescribes nothing here."""
        return self.applicability is Applicability.NOT_APPLICABLE

    @property
    def tier(self) -> ProvenanceTier:
        return self.provenance.tier

    def value(self, field: str) -> Any:
        """One field of the underlying standard, by name.

        Raises rather than returning ``None`` for a field the entry does not
        carry, so a caller cannot mistake "not transcribed" for "no limit".
        """
        if not hasattr(self.standard, field):
            raise StandardNotFoundError(
                f"{self.domain.value} standard for {self.key!r} has no field {field!r}"
            )
        found = getattr(self.standard, field)
        if found is None:
            raise StandardNotFoundError(
                f"no standard found for {self.domain.value}.{self.key}.{field} "
                f"({self.provenance.note}). The entry exists but does not set this "
                f"field; it must not be defaulted or guessed"
            )
        return found


def _provenance_note(
    *,
    tier: ProvenanceTier,
    origin: Origin,
    requested_city: str | None,
    resolved_city: str | None,
    authority: str | None,
    source: str,
    subject: str,
) -> str:
    """The sentence the customer-facing report shows for this value."""
    cite = f"{authority} -- {source}" if authority else source
    if tier is ProvenanceTier.UNVERIFIED:
        where = (
            f"the {resolved_city} regulations"
            if origin is Origin.CITY_OVERRIDE and resolved_city
            else "the national code"
        )
        return (
            f"{subject}: a value is on file from {where} ({cite}), but it has not been "
            f"verified against the primary source. Treat it as indicative, not as a "
            f"compliance guarantee."
        )
    if tier is ProvenanceTier.CITY_OVERRIDE:
        return (
            f"{subject}: local standard for {resolved_city} ({cite}), which governs "
            f"over the national code where the two differ."
        )
    if requested_city:
        return (
            f"{subject}: no local standard on file for {requested_city}, so the national "
            f"code applies as a fallback ({cite}). Confirm against the local Development "
            f"Control Regulations before sanction."
        )
    return f"{subject}: national standard ({cite}). No city was supplied to check against."


def _make_provenance(
    entry: _Provenanced,
    *,
    origin: Origin,
    requested_city: str | None,
    resolved_city: str | None,
    jurisdiction: str,
    authority: str | None,
    subject: str,
) -> Provenance:
    """Compute the tier for ``entry`` and package it with its citation."""
    if entry.is_unverified:
        tier = ProvenanceTier.UNVERIFIED
    elif origin is Origin.CITY_OVERRIDE:
        tier = ProvenanceTier.CITY_OVERRIDE
    else:
        tier = ProvenanceTier.NATIONAL_FALLBACK
    return Provenance(
        tier=tier,
        origin=origin,
        jurisdiction=jurisdiction,
        authority=authority,
        source=entry.source,
        last_verified=entry.last_verified,
        verification=entry.verification,
        requested_city=requested_city,
        resolved_city=resolved_city,
        note=_provenance_note(
            tier=tier,
            origin=origin,
            requested_city=requested_city,
            resolved_city=resolved_city,
            authority=authority,
            source=entry.source,
            subject=subject,
        ),
    )


def normalize_city_name(city: str) -> str:
    """Fold a city name to its lookup key: lowercased, trimmed, underscored.

    ``"Navi Mumbai"``, ``"navi-mumbai"`` and ``"navi_mumbai"`` are one city.
    """
    folded = city.strip().lower().replace("-", " ").replace("_", " ")
    return "_".join(folded.split())


# --------------------------------------------------------------------------- kb


class StandardsKnowledgeBase(BaseModel):
    """The whole standards KB, loaded and validated, ready for the rule engine."""

    model_config = ConfigDict(frozen=True)

    root: Path
    jurisdiction: str
    authority: str | None
    room_minimums: dict[str, RoomMinimums]
    ventilation: dict[str, VentilationStandard]
    circulation: dict[str, CirculationStandard]
    setback: SetbackTable
    city_overrides: dict[str, CityOverride]

    # -- internals --------------------------------------------------------

    def _city(self, city: str | None) -> tuple[str | None, CityOverride | None]:
        """Normalised city key and its override, if any is on file."""
        if city is None:
            return None, None
        key = normalize_city_name(city)
        if not key:
            return None, None
        return key, self.city_overrides.get(key)

    def _resolve(
        self,
        *,
        domain: StandardDomain,
        key: str,
        city: str | None,
        national: Mapping[str, Any],
        city_table: str,
        subject: str,
        known_label: str,
    ) -> ResolvedStandard[Any]:
        """The three-step resolution order, shared by every keyed lookup.

        1. city override, 2. national baseline, 3. :class:`StandardNotFoundError`.
        """
        city_key, override = self._city(city)

        if override is not None:
            entry = getattr(override, city_table).get(key)
            if entry is not None and not entry.is_placeholder:
                return ResolvedStandard(
                    domain=domain,
                    key=key,
                    standard=entry,
                    provenance=_make_provenance(
                        entry,
                        origin=Origin.CITY_OVERRIDE,
                        requested_city=city_key,
                        resolved_city=override.display_name or city_key,
                        jurisdiction=override.display_name or (city_key or "local"),
                        authority=override.authority,
                        subject=subject,
                    ),
                )

        entry = national.get(key)
        if entry is None:
            known = ", ".join(sorted(national)) or "(none)"
            raise StandardNotFoundError(
                f"no standard found for {domain.value}.{key}"
                f"{f' in {city_key}' if city_key else ''}: there is no city override and "
                f"no national entry for it. Known {known_label}: {known}"
            )
        if entry.is_placeholder:
            raise StandardNotFoundError(
                f"no standard found for {domain.value}.{key}"
                f"{f' in {city_key}' if city_key else ''}: the national entry exists but "
                f"is an unauthored placeholder (source={entry.source!r}), and no city "
                f"override supplies a value. Transcribe the clause into "
                f"knowledge-base/standards/ -- it must not be defaulted or guessed"
            )
        return ResolvedStandard(
            domain=domain,
            key=key,
            standard=entry,
            provenance=_make_provenance(
                entry,
                origin=Origin.NATIONAL_FALLBACK,
                requested_city=city_key,
                resolved_city=None,
                jurisdiction=self.jurisdiction,
                authority=self.authority,
                subject=subject,
            ),
        )

    # -- lookups ----------------------------------------------------------

    def resolve_room_minimums(
        self, room_type: str, city: str | None = None
    ) -> ResolvedStandard[RoomMinimums]:
        """Minimum dimensions for ``room_type``, resolved city-first."""
        return self._resolve(
            domain=StandardDomain.ROOM_MINIMUMS,
            key=room_type,
            city=city,
            national=self.room_minimums,
            city_table="room_minimums",
            subject=f"Minimum dimensions for {room_type.replace('_', ' ')}",
            known_label="room types",
        )

    def get_rule(self, room_type: str, city: str | None = None) -> ResolvedStandard[RoomMinimums]:
        """Compatibility accessor for room-minimum standards.

        The resolution order is unchanged: city override -> national fallback -> raise.
        """
        return self.resolve_room_minimums(room_type, city=city)

    def resolve_ventilation(
        self, room_type: str, city: str | None = None
    ) -> ResolvedStandard[VentilationStandard]:
        """Ventilation requirements for ``room_type``, resolved city-first."""
        return self._resolve(
            domain=StandardDomain.VENTILATION,
            key=room_type,
            city=city,
            national=self.ventilation,
            city_table="ventilation",
            subject=f"Ventilation for {room_type.replace('_', ' ')}",
            known_label="room types",
        )

    def resolve_circulation(
        self, element: str, city: str | None = None
    ) -> ResolvedStandard[CirculationStandard]:
        """Clearances for a circulation ``element``, resolved city-first."""
        return self._resolve(
            domain=StandardDomain.CIRCULATION,
            key=element,
            city=city,
            national=self.circulation,
            city_table="circulation",
            subject=f"Clearances for {element.replace('_', ' ')}",
            known_label="circulation elements",
        )

    def resolve_setback(
        self, plot_area_sqm: float, city: str | None = None
    ) -> ResolvedStandard[SetbackBand]:
        """Required setbacks for a plot of ``plot_area_sqm`` in ``city``.

        Setback is a function of ``(plot_area, city)``, not a constant: the
        city's DCR table is consulted first, then the national band table.
        """
        if plot_area_sqm <= 0:
            raise StandardNotFoundError(
                f"cannot resolve a setback for a plot area of {plot_area_sqm} sqm; "
                f"plot area must be positive"
            )
        city_key, override = self._city(city)
        subject = f"Setback for a {plot_area_sqm:g} sqm plot"

        if override is not None and override.setback is not None:
            band = override.setback.band_for(plot_area_sqm)
            if band is not None and not band.is_placeholder:
                return ResolvedStandard(
                    domain=StandardDomain.SETBACK,
                    key=band.id,
                    standard=band,
                    provenance=_make_provenance(
                        band,
                        origin=Origin.CITY_OVERRIDE,
                        requested_city=city_key,
                        resolved_city=override.display_name or city_key,
                        jurisdiction=override.display_name or (city_key or "local"),
                        authority=override.authority,
                        subject=f"{subject} in {override.display_name or city_key}",
                    ),
                )

        band = self.setback.band_for(plot_area_sqm)
        if band is None:
            raise StandardNotFoundError(
                f"no standard found for setback at plot_area_sqm={plot_area_sqm:g}"
                f"{f' in {city_key}' if city_key else ''}: no city override and no "
                f"national plot-area band covers that size"
            )
        if band.is_placeholder:
            raise StandardNotFoundError(
                f"no standard found for setback at plot_area_sqm={plot_area_sqm:g}"
                f"{f' in {city_key}' if city_key else ''}: the national band "
                f"{band.id!r} ({band.plot_area_sqm.describe()}) exists but is an "
                f"unauthored placeholder (source={band.source!r}), and no city override "
                f"supplies a value. Setback varies by municipality and must not be "
                f"guessed"
            )
        return ResolvedStandard(
            domain=StandardDomain.SETBACK,
            key=band.id,
            standard=band,
            provenance=_make_provenance(
                band,
                origin=Origin.NATIONAL_FALLBACK,
                requested_city=city_key,
                resolved_city=None,
                jurisdiction=self.jurisdiction,
                authority=self.authority,
                subject=subject,
            ),
        )

    # -- introspection ----------------------------------------------------

    def has_room_standard(self, room_type: str) -> bool:
        """True when an entry exists at all -- placeholder or not.

        The non-raising counterpart of :meth:`resolve_room_minimums`, for
        coverage checks. It answers "is this room type acknowledged?", never
        "what is its minimum?", so it cannot be misused as a silent lookup.
        """
        return room_type in self.room_minimums

    def known_cities(self) -> list[str]:
        """Normalised keys of every city with an override on file."""
        return sorted(self.city_overrides)

    def missing_room_standards(self, referenced: Iterable[str]) -> list[str]:
        """Room types referenced elsewhere with no standards entry at all.

        A ``not_applicable`` entry is *not* missing: it is an answer. Only room
        types nobody has listed show up here.
        """
        return sorted({name for name in referenced if name not in self.room_minimums})

    def not_applicable_room_types(self) -> list[str]:
        """Room types the code deliberately prescribes no minimum for."""
        return sorted(
            room_type
            for room_type, entry in self.room_minimums.items()
            if entry.is_not_applicable
        )

    def placeholder_entries(self) -> list[str]:
        """Dotted names of every entry still awaiting transcription."""
        pending: list[str] = []
        pending += [
            f"room_minimums.{name}"
            for name, entry in sorted(self.room_minimums.items())
            if entry.is_placeholder
        ]
        pending += [
            f"ventilation.{name}"
            for name, entry in sorted(self.ventilation.items())
            if entry.is_placeholder
        ]
        pending += [
            f"circulation.{name}"
            for name, entry in sorted(self.circulation.items())
            if entry.is_placeholder
        ]
        pending += [
            f"setback.{band.id}" for band in self.setback.bands if band.is_placeholder
        ]
        for city_key, override in sorted(self.city_overrides.items()):
            for table in ("room_minimums", "ventilation", "circulation"):
                pending += [
                    f"city_overrides.{city_key}.{table}.{name}"
                    for name, entry in sorted(getattr(override, table).items())
                    if entry.is_placeholder
                ]
            if override.setback is not None:
                pending += [
                    f"city_overrides.{city_key}.setback.{band.id}"
                    for band in override.setback.bands
                    if band.is_placeholder
                ]
        return pending

    def unverified_entries(self) -> list[str]:
        """Dotted names of every entry not yet checked against a primary source."""
        found: list[str] = []
        found += [
            f"room_minimums.{name}"
            for name, entry in sorted(self.room_minimums.items())
            if entry.is_unverified
        ]
        found += [
            f"ventilation.{name}"
            for name, entry in sorted(self.ventilation.items())
            if entry.is_unverified
        ]
        found += [
            f"circulation.{name}"
            for name, entry in sorted(self.circulation.items())
            if entry.is_unverified
        ]
        found += [
            f"setback.{band.id}" for band in self.setback.bands if band.is_unverified
        ]
        for city_key, override in sorted(self.city_overrides.items()):
            for table in ("room_minimums", "ventilation", "circulation"):
                found += [
                    f"city_overrides.{city_key}.{table}.{name}"
                    for name, entry in sorted(getattr(override, table).items())
                    if entry.is_unverified
                ]
            if override.setback is not None:
                found += [
                    f"city_overrides.{city_key}.setback.{band.id}"
                    for band in override.setback.bands
                    if band.is_unverified
                ]
        return found


# --------------------------------------------------------------------------- parsing


def _fail(path: Path, message: str, cause: BaseException | None = None) -> NoReturn:
    """Abort the load. Declared ``NoReturn`` so callers narrow types after it."""
    raise StandardsKBValidationError(f"{path}: {message}") from cause


def _read_yaml(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        _fail(path, "required knowledge-base file is missing")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        _fail(path, f"is not valid YAML: {exc}", exc)
    if raw is None:
        _fail(path, "is empty; it must define the documented top-level keys")
    if not isinstance(raw, Mapping):
        _fail(path, f"must be a mapping at the top level, got {type(raw).__name__}")
    return raw


def _require_sequence(doc: Mapping[str, Any], key: str, path: Path) -> Sequence[Any]:
    if key not in doc:
        _fail(path, f"has no top-level {key!r} key")
    value = doc[key]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        _fail(path, f"{key!r} must be a list, got {type(value).__name__}")
    return value


def _build(model: type[BaseModel], payload: Any, path: Path, where: str) -> Any:
    if not isinstance(payload, Mapping):
        _fail(path, f"{where} must be a mapping, got {type(payload).__name__}")
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(part) for part in err['loc']) or '<entry>'}: {err['msg']}"
            for err in exc.errors()
        )
        _fail(path, f"{where} is invalid -- {details}", exc)


def _require_national_fallback(doc: Mapping[str, Any], path: Path) -> None:
    """A seed file must say out loud that it is the national baseline.

    The flag is what lets the loader, and the report after it, distinguish a
    national stand-in from a local requirement. A seed file without it would be
    silently promoted to "the standard", which is the exact failure this whole
    tiering exists to prevent.
    """
    if doc.get("national_fallback") is not True:
        _fail(
            path,
            "must set 'national_fallback: true' at the top level. This file is the "
            "national NBC baseline, and every value read from it is reported to the "
            "customer as a fallback rather than as their local standard",
        )


def _index_room_entries(
    model: type[BaseModel], doc: Mapping[str, Any], path: Path, *, enforce_vocabulary: bool
) -> dict[str, Any]:
    known = canonical_room_types()
    entries: dict[str, Any] = {}
    for index, payload in enumerate(_require_sequence(doc, "rooms", path)):
        entry = _build(model, payload, path, f"rooms[{index}]")
        if enforce_vocabulary and entry.room_type not in known:
            _fail(
                path,
                f"rooms[{index}] has room_type {entry.room_type!r}, which is not in the "
                f"canonical vocabulary. Add it to app/kb/room_types.py or fix the "
                f"spelling",
            )
        if entry.room_type in entries:
            _fail(path, f"room_type {entry.room_type!r} is defined more than once")
        entries[entry.room_type] = entry
    if not entries:
        _fail(path, "defines no rooms at all")
    return entries


def _load_room_minimums(root: Path) -> dict[str, RoomMinimums]:
    path = root / ROOM_MINIMUMS_FILE
    doc = _read_yaml(path)
    _require_national_fallback(doc, path)
    return _index_room_entries(RoomMinimums, doc, path, enforce_vocabulary=True)


def _load_ventilation(root: Path) -> dict[str, VentilationStandard]:
    path = root / VENTILATION_FILE
    doc = _read_yaml(path)
    _require_national_fallback(doc, path)
    return _index_room_entries(VentilationStandard, doc, path, enforce_vocabulary=True)


def _load_circulation(root: Path) -> dict[str, CirculationStandard]:
    path = root / CIRCULATION_FILE
    doc = _read_yaml(path)
    _require_national_fallback(doc, path)
    known = canonical_room_types()
    entries: dict[str, CirculationStandard] = {}
    for index, payload in enumerate(_require_sequence(doc, "elements", path)):
        entry: CirculationStandard = _build(
            CirculationStandard, payload, path, f"elements[{index}]"
        )
        unknown = sorted(set(entry.applies_to_room_types) - known)
        if unknown:
            _fail(
                path,
                f"elements[{index}] ({entry.element!r}) lists applies_to_room_types "
                f"{unknown}, which are not in the canonical vocabulary",
            )
        if entry.element in entries:
            _fail(path, f"element {entry.element!r} is defined more than once")
        entries[entry.element] = entry
    if not entries:
        _fail(path, "defines no circulation elements at all")
    return entries


def _load_setback(root: Path) -> SetbackTable:
    path = root / SETBACK_FILE
    doc = _read_yaml(path)
    _require_national_fallback(doc, path)
    bands = [
        _build(SetbackBand, payload, path, f"bands[{index}]")
        for index, payload in enumerate(_require_sequence(doc, "bands", path))
    ]
    status = doc.get("authoring_status", "authored")
    if not isinstance(status, str):
        _fail(path, f"authoring_status must be a string, got {type(status).__name__}")
    try:
        return SetbackTable(authoring_status=status, bands=tuple(bands))
    except ValidationError as exc:
        details = "; ".join(err["msg"] for err in exc.errors())
        _fail(path, f"setback bands are invalid -- {details}", exc)


def _load_city_overrides(root: Path) -> dict[str, CityOverride]:
    """Load the city-override stub.

    An empty ``cities: {}`` is a valid, fully-loadable state: with no city on
    file every lookup falls through to the national baseline and is tagged
    accordingly.
    """
    path = root / CITY_OVERRIDES_FILE
    doc = _read_yaml(path)
    raw = doc.get("cities")
    if raw is None:
        _fail(
            path,
            "has no top-level 'cities' key. Use 'cities: {}' for the empty stub -- an "
            "absent key is indistinguishable from a file someone forgot to finish",
        )
    if not isinstance(raw, Mapping):
        _fail(path, f"'cities' must be a mapping, got {type(raw).__name__}")

    overrides: dict[str, CityOverride] = {}
    for city_name, payload in raw.items():
        if not isinstance(city_name, str) or not city_name.strip():
            _fail(path, f"city key {city_name!r} must be a non-empty string")
        key = normalize_city_name(city_name)
        if key in overrides:
            _fail(
                path,
                f"city key {city_name!r} normalises to {key!r}, which is already "
                f"defined. Two spellings of one city would resolve unpredictably",
            )
        if not isinstance(payload, Mapping):
            _fail(
                path,
                f"cities.{city_name} must be a mapping, got {type(payload).__name__}",
            )
        overrides[key] = _build(
            CityOverride,
            _normalise_city_payload(payload, path, city_name),
            path,
            f"cities.{city_name}",
        )
    return overrides


def _normalise_city_payload(
    payload: Mapping[str, Any], path: Path, city_name: str
) -> dict[str, Any]:
    """Turn a city's YAML lists into the keyed dicts :class:`CityOverride` wants."""
    data = dict(payload)
    for table, key_field in (
        ("room_minimums", "room_type"),
        ("ventilation", "room_type"),
        ("circulation", "element"),
    ):
        rows = data.get(table)
        if rows is None:
            continue
        if isinstance(rows, Mapping):
            continue
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            _fail(
                path,
                f"cities.{city_name}.{table} must be a list, got {type(rows).__name__}",
            )
        keyed: dict[str, Any] = {}
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping) or key_field not in row:
                _fail(
                    path,
                    f"cities.{city_name}.{table}[{index}] must be a mapping with a "
                    f"{key_field!r} key",
                )
            name = row[key_field]
            if name in keyed:
                _fail(
                    path,
                    f"cities.{city_name}.{table} defines {key_field} {name!r} twice",
                )
            keyed[name] = row
        data[table] = keyed
    setback = data.get("setback")
    if isinstance(setback, Mapping) and "bands" in setback:
        data["setback"] = {
            "authoring_status": setback.get("authoring_status", "authored"),
            "bands": tuple(setback["bands"]),
        }
    return data


# --------------------------------------------------------------------------- entry points


def default_standards_path() -> Path:
    """Where the standards YAML lives.

    Prefers the configured ``KNOWLEDGE_BASE_PATH`` (``/knowledge-base`` inside
    the container) and falls back to the repository checkout, so the same code
    loads under Docker and under a bare ``pytest`` on the host.
    """
    configured = Path(get_settings().knowledge_base_path) / "standards"
    if configured.is_dir():
        return configured
    repo_local = Path(__file__).resolve().parents[3] / "knowledge-base" / "standards"
    if repo_local.is_dir():
        return repo_local
    raise StandardsKBValidationError(
        f"standards knowledge base not found at {configured} or {repo_local}. "
        f"Set KNOWLEDGE_BASE_PATH to the directory containing standards/"
    )


def load_standards_kb(root: Path | None = None) -> StandardsKnowledgeBase:
    """Load and validate every standards YAML file. Raises on anything malformed."""
    kb_root = Path(root) if root is not None else default_standards_path()
    if not kb_root.is_dir():
        raise StandardsKBValidationError(f"{kb_root} is not a directory")
    header = _read_yaml(kb_root / ROOM_MINIMUMS_FILE)
    return StandardsKnowledgeBase(
        root=kb_root,
        jurisdiction=str(header.get("jurisdiction") or "national"),
        authority=header.get("authority"),
        room_minimums=_load_room_minimums(kb_root),
        ventilation=_load_ventilation(kb_root),
        circulation=_load_circulation(kb_root),
        setback=_load_setback(kb_root),
        city_overrides=_load_city_overrides(kb_root),
    )


@lru_cache(maxsize=1)
def get_standards_kb() -> StandardsKnowledgeBase:
    """Process-wide cached knowledge base."""
    return load_standards_kb()


def coverage_report(kb: StandardsKnowledgeBase | None = None) -> dict[str, list[str]]:
    """What the standards KB does not yet cover.

    ``missing_room_standards`` are room types the solver or the Vaastu KB name
    that have no standards entry whatsoever -- unacknowledged gaps.
    ``not_applicable`` are rooms the code deliberately says nothing about, which
    are answers rather than gaps. ``placeholders`` exist but await
    transcription; ``unverified`` carry values nobody has checked.
    """
    knowledge_base = kb if kb is not None else get_standards_kb()
    return {
        "missing_room_standards": knowledge_base.missing_room_standards(
            canonical_room_types()
        ),
        "not_applicable": knowledge_base.not_applicable_room_types(),
        "placeholders": knowledge_base.placeholder_entries(),
        "unverified": knowledge_base.unverified_entries(),
    }


def log_coverage_report(kb: StandardsKnowledgeBase | None = None) -> dict[str, list[str]]:
    """Emit the coverage report to the log. Safe to call on API startup."""
    report = coverage_report(kb)
    if report["missing_room_standards"]:
        logger.error(
            "standards KB has no entry at all for %d room type(s): %s",
            len(report["missing_room_standards"]),
            ", ".join(report["missing_room_standards"]),
        )
    if report["placeholders"]:
        logger.warning(
            "standards KB has %d entry/entries awaiting transcription: %s",
            len(report["placeholders"]),
            ", ".join(report["placeholders"]),
        )
    if report["unverified"]:
        logger.warning(
            "standards KB has %d entry/entries unverified against a primary source; "
            "values from these are reported to the customer as indicative: %s",
            len(report["unverified"]),
            ", ".join(report["unverified"]),
        )
    if report["not_applicable"]:
        logger.info(
            "standards KB records %d room type(s) the code prescribes nothing for: %s",
            len(report["not_applicable"]),
            ", ".join(report["not_applicable"]),
        )
    return report
