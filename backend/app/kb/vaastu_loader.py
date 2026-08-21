"""Typed loader for the Vaastu knowledge base under ``knowledge-base/vaastu``.

This module turns five YAML files into validated, immutable Pydantic objects
and hands them to the scoring engine. It has one non-negotiable behaviour:
**it fails loudly.** A malformed entry, an unknown room type, a missing facing
direction, a half-filled rule -- every one of these raises
:class:`VaastuKBError` at load time. Nothing here warns-and-continues, because
a silently skipped rule is a silently wrong compliance score, and a wrong score
that looks right is worse than no score at all.

The one thing that is *not* an error is an honest gap: an entry explicitly
marked ``source: "TODO -- awaiting expert input"`` with an empty rule body.
Those load fine and are reported, by name, through :func:`coverage_report` --
which the API calls on startup so an unauthored rule shows up in the log rather
than at scoring time.

No Vaastu knowledge lives in this file. It is schema, validation and lookup
only; every actual rule value comes from the YAML, authored by a domain expert.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.config import get_settings
from app.kb.room_types import canonical_room_types

logger = logging.getLogger(__name__)

#: Sentinel recorded in ``source`` for a rule the expert has not described yet.
TODO_SOURCE = "TODO — awaiting expert input"
#: Sentinel recorded in ``source`` for a rule that came from the domain expert.
EXPERT_SOURCE = "domain expert input"

ROOM_ZONES_FILE = "room_zones.yaml"
ENTRANCE_FILE = "entrance_rules.yaml"
STAIRCASE_FILE = "staircase_rules.yaml"
BRAHMASTHAN_FILE = "brahmasthan_rules.yaml"
PLOT_SHAPE_FILE = "plot_shape_exceptions.yaml"


# --------------------------------------------------------------------------- errors


class VaastuKBError(RuntimeError):
    """Base class for every failure raised by this module."""


class VaastuKBValidationError(VaastuKBError):
    """A KB file is missing, unparseable, or violates the schema."""


class VaastuRuleNotFoundError(VaastuKBError):
    """A lookup asked for a rule that the knowledge base does not define."""


# --------------------------------------------------------------------------- enums


class Zone(str, Enum):
    """A compass zone of the plot, plus the centre."""

    NORTH = "north"
    NORTHEAST = "northeast"
    EAST = "east"
    SOUTHEAST = "southeast"
    SOUTH = "south"
    SOUTHWEST = "southwest"
    WEST = "west"
    NORTHWEST = "northwest"
    CENTER = "center"


class Direction(str, Enum):
    """The eight directions a plot's frontage can face."""

    NORTH = "north"
    NORTHEAST = "northeast"
    EAST = "east"
    SOUTHEAST = "southeast"
    SOUTH = "south"
    SOUTHWEST = "southwest"
    WEST = "west"
    NORTHWEST = "northwest"


class Corner(str, Enum):
    """The four corners a plot can have cut or extended."""

    NORTHEAST = "northeast"
    NORTHWEST = "northwest"
    SOUTHEAST = "southeast"
    SOUTHWEST = "southwest"


class Rotation(str, Enum):
    """Direction of travel of a staircase, seen from above."""

    CLOCKWISE = "clockwise"
    ANTICLOCKWISE = "anticlockwise"


class PlotShape(str, Enum):
    """Plot shapes that modify the base rules."""

    RECTANGULAR = "rectangular"
    L_SHAPED = "l_shaped"
    IRREGULAR = "irregular"
    CORNER = "corner"
    CUT_OR_EXTENDED_CORNER = "cut_or_extended_corner"


ALL_FACING_DIRECTIONS: tuple[Direction, ...] = tuple(Direction)
ALL_PLOT_SHAPES: tuple[PlotShape, ...] = tuple(PlotShape)


# --------------------------------------------------------------------------- models


class _Strict(BaseModel):
    """Every KB model forbids unknown keys, so a typo is an error not a no-op."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Fields that identify a row rather than assert anything about it, and so
    #: do not count as authored content. See :func:`_has_content`.
    _CONTENT_EXCLUDE: ClassVar[frozenset[str]] = frozenset()


class Remedy(_Strict):
    """A prescribed correction for a specific violation."""

    condition: str = Field(min_length=1)
    suggestion: str = Field(min_length=1)


class ViolationSeverity(_Strict):
    """Score penalties applied when placement is less than ideal."""

    forbidden: int = Field(ge=0)
    acceptable_not_ideal: int = Field(ge=0)


def _has_content(value: Any) -> bool:
    """True when a field carries something an expert actually authored.

    Recurses, so a scaffold that is structurally present but empty -- a table
    of four corners with every effect still null, say -- reads as no content.
    Fields named in a model's ``_CONTENT_EXCLUDE`` are skipped: they identify
    the row rather than assert anything about it.
    """
    if value is None:
        return False
    if isinstance(value, BaseModel):
        excluded = getattr(type(value), "_CONTENT_EXCLUDE", frozenset())
        return any(
            _has_content(inner)
            for name, inner in value.__dict__.items()
            if name not in excluded
        )
    if isinstance(value, Mapping):
        return any(_has_content(inner) for inner in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_has_content(item) for item in value)
    if isinstance(value, str):
        return bool(value.strip())
    return True


class _KBEntry(_Strict):
    """Shared provenance handling and the placeholder/complete coherence rule.

    ``_RULE_FIELDS`` is every field that carries actual Vaastu content;
    ``_REQUIRED_FIELDS`` is the subset a completed entry must populate. An
    entry is a placeholder when its ``source`` starts with ``TODO``. A
    placeholder carrying rule data -- or a completed entry with holes in it --
    is rejected rather than half-honoured, because both mean somebody stopped
    halfway through authoring a rule the scorer would then apply as if whole.
    """

    _RULE_FIELDS: ClassVar[tuple[str, ...]] = ()
    _REQUIRED_FIELDS: ClassVar[tuple[str, ...]] = ()

    source: str = Field(min_length=1)
    last_verified: date | None = None

    @property
    def is_placeholder(self) -> bool:
        """True when this entry is an acknowledged gap, not a rule."""
        return self.source.strip().upper().startswith("TODO")

    def _populated(self) -> list[str]:
        return [name for name in self._RULE_FIELDS if _has_content(getattr(self, name, None))]

    @model_validator(mode="after")
    def _check_coherence(self) -> _KBEntry:
        populated = self._populated()
        if self.is_placeholder:
            if populated:
                raise ValueError(
                    f"entry is marked as a placeholder (source={self.source!r}) but "
                    f"carries rule data in {populated}. Either empty those fields, or "
                    f"complete the entry and set source: {EXPERT_SOURCE!r}"
                )
            if self.last_verified is not None:
                raise ValueError(
                    "a placeholder entry cannot have last_verified set; nobody has "
                    "verified it"
                )
            return self

        if not populated:
            raise ValueError(
                f"entry claims source={self.source!r} but carries no rule data at all. "
                f"Populate it, or mark it source: {TODO_SOURCE!r}"
            )
        missing = [name for name in self._REQUIRED_FIELDS if name not in populated]
        if missing:
            raise ValueError(
                f"entry claims source={self.source!r} but is missing required field(s) "
                f"{missing}. A partially specified rule scores wrongly, so it is refused"
            )
        if self.last_verified is None:
            raise ValueError(
                "last_verified (YYYY-MM-DD) is required once an entry has been "
                "authored, so a stale rule can be found later"
            )
        return self


class _ZonedEntry(_KBEntry):
    """An entry that sorts the nine zones into ideal/acceptable/forbidden."""

    ideal_zones: list[Zone] = Field(default_factory=list)
    acceptable_zones: list[Zone] = Field(default_factory=list)
    forbidden_zones: list[Zone] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_zones_disjoint(self) -> _ZonedEntry:
        buckets = {
            "ideal_zones": self.ideal_zones,
            "acceptable_zones": self.acceptable_zones,
            "forbidden_zones": self.forbidden_zones,
        }
        for name, zones in buckets.items():
            duplicates = sorted({z.value for z in zones if zones.count(z) > 1})
            if duplicates:
                raise ValueError(f"{name} lists {duplicates} more than once")
        seen: dict[Zone, str] = {}
        for name, zones in buckets.items():
            for zone in zones:
                if zone in seen:
                    raise ValueError(
                        f"zone {zone.value!r} appears in both {seen[zone]} and {name}; "
                        f"a zone cannot hold two classifications at once"
                    )
                seen[zone] = name
        return self


class RoomZoneRule(_ZonedEntry):
    """Where a single room type may and may not sit on the plot."""

    _RULE_FIELDS = (
        "ideal_zones",
        "acceptable_zones",
        "forbidden_zones",
        "weight",
        "violation_severity",
        "remedies",
    )
    _REQUIRED_FIELDS = ("ideal_zones", "weight", "violation_severity")

    room_type: str = Field(min_length=1)
    weight: int | None = Field(default=None, ge=1, le=10)
    violation_severity: ViolationSeverity | None = None
    remedies: list[Remedy] = Field(default_factory=list)
    notes: str | None = None


class CornerPlotEntranceOverride(_Strict):
    """Per-facing entrance adjustments that apply only on a corner plot.

    Every field is optional. Only populated fields override the base rule, so
    an empty override -- the state of every entry until the expert fills one in
    -- leaves the rectangular-plot answer intact instead of blanking it.
    """

    ideal_zones: list[Zone] = Field(default_factory=list)
    acceptable_zones: list[Zone] = Field(default_factory=list)
    forbidden_zones: list[Zone] = Field(default_factory=list)
    weight: int | None = Field(default=None, ge=1, le=10)
    violation_severity: ViolationSeverity | None = None
    remedies: list[Remedy] = Field(default_factory=list)
    notes: str | None = None
    source: str | None = None
    last_verified: date | None = None


class EntranceRule(_ZonedEntry):
    """Where the main entrance may sit, for one plot facing."""

    _RULE_FIELDS = (
        "ideal_zones",
        "acceptable_zones",
        "forbidden_zones",
        "weight",
        "violation_severity",
        "remedies",
        "corner_plot",
    )
    _REQUIRED_FIELDS = ("ideal_zones", "weight", "violation_severity")

    facing_direction: Direction
    weight: int | None = Field(default=None, ge=1, le=10)
    violation_severity: ViolationSeverity | None = None
    remedies: list[Remedy] = Field(default_factory=list)
    corner_plot: CornerPlotEntranceOverride | None = None
    notes: str | None = None

    def for_corner_plot(self) -> EntranceRule:
        """This rule with the corner-plot override applied, field by field.

        Absent or empty override fields fall through to the base rule, so this
        always returns a usable rule even when only the rectangular case has
        been described.
        """
        override = self.corner_plot
        if override is None:
            return self
        updates: dict[str, Any] = {}
        for name in ("ideal_zones", "acceptable_zones", "forbidden_zones", "remedies"):
            value = getattr(override, name)
            if value:
                updates[name] = value
        for name in ("weight", "violation_severity", "notes"):
            value = getattr(override, name)
            if value is not None:
                updates[name] = value
        if not updates:
            return self
        return self.model_copy(update=updates)


class StaircaseRotation(_Strict):
    """Which way a flight should turn as it rises."""

    ideal: Rotation | None = None
    forbidden: Rotation | None = None
    notes: str | None = None


class StaircaseRule(_ZonedEntry):
    """Placement and rotation of the staircase."""

    _RULE_FIELDS = (
        "ideal_zones",
        "acceptable_zones",
        "forbidden_zones",
        "rotation",
        "must_not_cross_brahmasthan",
        "weight",
        "violation_severity",
        "remedies",
    )
    _REQUIRED_FIELDS = ("ideal_zones", "weight", "violation_severity")

    rotation: StaircaseRotation = Field(default_factory=StaircaseRotation)
    must_not_cross_brahmasthan: bool | None = None
    weight: int | None = Field(default=None, ge=1, le=10)
    violation_severity: ViolationSeverity | None = None
    remedies: list[Remedy] = Field(default_factory=list)
    notes: str | None = None


class BrahmasthanExtent(_Strict):
    """How much of the plot counts as the centre."""

    grid: int | None = Field(default=None, ge=1)
    center_fraction: float | None = Field(default=None, gt=0.0, le=1.0)


class BrahmasthanInterruption(_Strict):
    """How much structural interruption of the centre is tolerated."""

    max_obstructed_area_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    max_obstructed_span_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    columns_permitted: bool | None = None
    violation_threshold_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = None


class BrahmasthanRule(_KBEntry):
    """What may never occupy the plot centre, and how far it may be broken."""

    _RULE_FIELDS = (
        "extent",
        "forbidden_occupants",
        "discouraged_occupants",
        "permitted_occupants",
        "interruption",
        "weight",
        "violation_severity",
        "remedies",
    )
    _REQUIRED_FIELDS = ("extent", "forbidden_occupants", "weight", "violation_severity")

    extent: BrahmasthanExtent = Field(default_factory=BrahmasthanExtent)
    forbidden_occupants: list[str] = Field(default_factory=list)
    discouraged_occupants: list[str] = Field(default_factory=list)
    permitted_occupants: list[str] = Field(default_factory=list)
    interruption: BrahmasthanInterruption = Field(default_factory=BrahmasthanInterruption)
    weight: int | None = Field(default=None, ge=1, le=10)
    violation_severity: ViolationSeverity | None = None
    remedies: list[Remedy] = Field(default_factory=list)
    notes: str | None = None


class ZoneAdjustment(_Strict):
    """One way a plot shape bends the base rules."""

    applies_to: str = Field(min_length=1)
    adjustment: str = Field(min_length=1)
    reason: str | None = None


class CornerPlotPolicy(_Strict):
    """Which of a corner plot's two facings governs the entrance."""

    priority_facing_rule: str | None = None
    secondary_facing_scored: bool | None = None
    secondary_facing_weight_multiplier: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = None


class CornerEffect(_Strict):
    """The consequence of cutting or extending one corner."""

    favorable: bool | None = None
    score_impact: int | None = None
    notes: str | None = None


class CornerModifier(_Strict):
    """Cut and extension outcomes for a single corner."""

    _CONTENT_EXCLUDE = frozenset({"corner"})

    corner: Corner
    extension: CornerEffect = Field(default_factory=CornerEffect)
    cut: CornerEffect = Field(default_factory=CornerEffect)


class PlotShapeException(_KBEntry):
    """How the base rules adjust for one non-rectangular plot shape."""

    _RULE_FIELDS = (
        "zone_adjustments",
        "additional_forbidden_zones",
        "weight_multiplier",
        "corner_plot",
        "corner_modifiers",
        "remedies",
    )
    _REQUIRED_FIELDS = ()

    shape: PlotShape
    description: str | None = None
    zone_adjustments: list[ZoneAdjustment] = Field(default_factory=list)
    additional_forbidden_zones: list[Zone] = Field(default_factory=list)
    weight_multiplier: float | None = Field(default=None, ge=0.0)
    corner_plot: CornerPlotPolicy | None = None
    corner_modifiers: list[CornerModifier] = Field(default_factory=list)
    remedies: list[Remedy] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_corner_modifiers_unique(self) -> PlotShapeException:
        seen: set[Corner] = set()
        for modifier in self.corner_modifiers:
            if modifier.corner in seen:
                raise ValueError(f"corner {modifier.corner.value!r} is described twice")
            seen.add(modifier.corner)
        return self


# --------------------------------------------------------------------------- kb


class VaastuKnowledgeBase(BaseModel):
    """The whole Vaastu KB, loaded and validated, ready for the scorer."""

    model_config = ConfigDict(frozen=True)

    root: Path
    room_rules: dict[str, RoomZoneRule]
    entrance_rules: dict[Direction, EntranceRule]
    staircase: StaircaseRule
    brahmasthan: BrahmasthanRule
    plot_shapes: dict[PlotShape, PlotShapeException]

    # -- lookups ----------------------------------------------------------

    def get_rule(self, room_type: str) -> RoomZoneRule:
        """The placement rule for ``room_type``.

        Raises :class:`VaastuRuleNotFoundError` when no entry exists -- an
        unknown room type is a bug, not a zero score. An entry that exists but
        is still a placeholder is returned; callers check ``is_placeholder``.
        """
        try:
            return self.room_rules[room_type]
        except KeyError:
            known = ", ".join(sorted(self.room_rules)) or "(none)"
            raise VaastuRuleNotFoundError(
                f"no Vaastu rule for room_type {room_type!r}. Known room types: {known}"
            ) from None

    def get_entrance_rule(
        self, facing_direction: str, corner_plot: bool = False
    ) -> EntranceRule:
        """The entrance rule for a plot facing ``facing_direction``.

        With ``corner_plot=True`` the per-facing corner-plot override is
        applied on top of the base rule; where no override has been described
        the base rule comes back unchanged, so the lookup never fails merely
        because the corner case is unauthored.
        """
        try:
            direction = Direction(facing_direction)
        except ValueError:
            valid = ", ".join(d.value for d in ALL_FACING_DIRECTIONS)
            raise VaastuRuleNotFoundError(
                f"{facing_direction!r} is not a facing direction. Valid: {valid}"
            ) from None
        try:
            rule = self.entrance_rules[direction]
        except KeyError:
            raise VaastuRuleNotFoundError(
                f"no entrance rule defined for {direction.value!r} facing plots"
            ) from None
        return rule.for_corner_plot() if corner_plot else rule

    def get_plot_shape_rule(self, shape: str) -> PlotShapeException:
        """The adjustments that apply to plots of ``shape``."""
        try:
            key = PlotShape(shape)
        except ValueError:
            valid = ", ".join(s.value for s in ALL_PLOT_SHAPES)
            raise VaastuRuleNotFoundError(
                f"{shape!r} is not a known plot shape. Valid: {valid}"
            ) from None
        try:
            return self.plot_shapes[key]
        except KeyError:
            raise VaastuRuleNotFoundError(
                f"no plot-shape exception defined for {key.value!r}"
            ) from None

    # -- introspection ----------------------------------------------------

    def missing_room_rules(self, referenced: Iterable[str]) -> list[str]:
        """Room types referenced elsewhere that have no entry here at all."""
        return sorted({name for name in referenced if name not in self.room_rules})

    def placeholder_entries(self) -> list[str]:
        """Dotted names of every entry still awaiting expert input."""
        pending: list[str] = []
        pending += [
            f"room_zones.{name}"
            for name, rule in sorted(self.room_rules.items())
            if rule.is_placeholder
        ]
        pending += [
            f"entrance_rules.{direction.value}"
            for direction in ALL_FACING_DIRECTIONS
            if direction in self.entrance_rules
            and self.entrance_rules[direction].is_placeholder
        ]
        if self.staircase.is_placeholder:
            pending.append("staircase_rules.rule")
        if self.brahmasthan.is_placeholder:
            pending.append("brahmasthan_rules.rule")
        pending += [
            f"plot_shape_exceptions.{shape.value}"
            for shape in ALL_PLOT_SHAPES
            if shape in self.plot_shapes and self.plot_shapes[shape].is_placeholder
        ]
        return pending


# --------------------------------------------------------------------------- parsing


def _fail(path: Path, message: str, cause: BaseException | None = None) -> None:
    raise VaastuKBValidationError(f"{path}: {message}") from cause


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


def _require_mapping(doc: Mapping[str, Any], key: str, path: Path) -> Mapping[str, Any]:
    if key not in doc:
        _fail(path, f"has no top-level {key!r} key")
    value = doc[key]
    if not isinstance(value, Mapping):
        _fail(path, f"{key!r} must be a mapping, got {type(value).__name__}")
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


def _load_room_rules(root: Path) -> dict[str, RoomZoneRule]:
    path = root / ROOM_ZONES_FILE
    doc = _read_yaml(path)
    known = canonical_room_types()
    rules: dict[str, RoomZoneRule] = {}
    for index, payload in enumerate(_require_sequence(doc, "rooms", path)):
        rule: RoomZoneRule = _build(RoomZoneRule, payload, path, f"rooms[{index}]")
        if rule.room_type not in known:
            _fail(
                path,
                f"rooms[{index}] has room_type {rule.room_type!r}, which is not in the "
                f"canonical vocabulary. Add it to app/kb/room_types.py or fix the "
                f"spelling",
            )
        if rule.room_type in rules:
            _fail(path, f"room_type {rule.room_type!r} is defined more than once")
        rules[rule.room_type] = rule
    if not rules:
        _fail(path, "defines no rooms at all")
    return rules


def _load_entrance_rules(root: Path) -> dict[Direction, EntranceRule]:
    path = root / ENTRANCE_FILE
    doc = _read_yaml(path)
    rules: dict[Direction, EntranceRule] = {}
    for index, payload in enumerate(_require_sequence(doc, "entrances", path)):
        rule: EntranceRule = _build(EntranceRule, payload, path, f"entrances[{index}]")
        if rule.facing_direction in rules:
            _fail(
                path,
                f"facing_direction {rule.facing_direction.value!r} is defined twice",
            )
        rules[rule.facing_direction] = rule
    missing = [d.value for d in ALL_FACING_DIRECTIONS if d not in rules]
    if missing:
        _fail(
            path,
            f"is missing an entrance rule for {missing}. Facing varies plot to plot, "
            f"so all eight directions must be present -- add a placeholder entry if "
            f"the guidance for one has not been described yet",
        )
    return rules


def _load_staircase(root: Path) -> StaircaseRule:
    path = root / STAIRCASE_FILE
    doc = _read_yaml(path)
    return _build(StaircaseRule, _require_mapping(doc, "rule", path), path, "rule")


def _load_brahmasthan(root: Path) -> BrahmasthanRule:
    path = root / BRAHMASTHAN_FILE
    doc = _read_yaml(path)
    return _build(BrahmasthanRule, _require_mapping(doc, "rule", path), path, "rule")


def _load_plot_shapes(root: Path) -> dict[PlotShape, PlotShapeException]:
    path = root / PLOT_SHAPE_FILE
    doc = _read_yaml(path)
    shapes: dict[PlotShape, PlotShapeException] = {}
    for index, payload in enumerate(_require_sequence(doc, "shapes", path)):
        entry: PlotShapeException = _build(
            PlotShapeException, payload, path, f"shapes[{index}]"
        )
        if entry.shape in shapes:
            _fail(path, f"shape {entry.shape.value!r} is defined more than once")
        shapes[entry.shape] = entry
    missing = [s.value for s in ALL_PLOT_SHAPES if s not in shapes]
    if missing:
        _fail(path, f"is missing an entry for plot shape(s) {missing}")
    return shapes


# --------------------------------------------------------------------------- entry points


def default_kb_path() -> Path:
    """Where the Vaastu YAML lives.

    Prefers the configured ``KNOWLEDGE_BASE_PATH`` (``/knowledge-base`` inside
    the container) and falls back to the repository checkout, so the same code
    loads under Docker and under a bare ``pytest`` on the host.
    """
    configured = Path(get_settings().knowledge_base_path) / "vaastu"
    if configured.is_dir():
        return configured
    repo_local = Path(__file__).resolve().parents[3] / "knowledge-base" / "vaastu"
    if repo_local.is_dir():
        return repo_local
    raise VaastuKBValidationError(
        f"Vaastu knowledge base not found at {configured} or {repo_local}. "
        f"Set KNOWLEDGE_BASE_PATH to the directory containing vaastu/"
    )


def load_vaastu_kb(root: Path | None = None) -> VaastuKnowledgeBase:
    """Load and validate every Vaastu YAML file. Raises on anything malformed."""
    kb_root = Path(root) if root is not None else default_kb_path()
    if not kb_root.is_dir():
        raise VaastuKBValidationError(f"{kb_root} is not a directory")
    return VaastuKnowledgeBase(
        root=kb_root,
        room_rules=_load_room_rules(kb_root),
        entrance_rules=_load_entrance_rules(kb_root),
        staircase=_load_staircase(kb_root),
        brahmasthan=_load_brahmasthan(kb_root),
        plot_shapes=_load_plot_shapes(kb_root),
    )


@lru_cache(maxsize=1)
def get_vaastu_kb() -> VaastuKnowledgeBase:
    """Process-wide cached knowledge base."""
    return load_vaastu_kb()


def room_types_referenced_by_standards(standards_root: Path | None = None) -> set[str]:
    """Room types the standards KB keys its rules off.

    Walks every ``*.yaml`` under ``standards/`` looking for ``room_type`` and
    ``room_types`` keys at any depth, so a room the NBC or a local byelaw talks
    about is caught by the coverage check even if the solver never emits it.
    """
    if standards_root is None:
        configured = Path(get_settings().knowledge_base_path) / "standards"
        repo_local = Path(__file__).resolve().parents[3] / "knowledge-base" / "standards"
        standards_root = configured if configured.is_dir() else repo_local
    if not standards_root.is_dir():
        return set()

    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                if key == "room_type" and isinstance(value, str):
                    found.add(value)
                elif (
                    key == "room_types"
                    and isinstance(value, Sequence)
                    and not isinstance(value, (str, bytes))
                ):
                    found.update(item for item in value if isinstance(item, str))
                else:
                    walk(value)
        elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
            for item in node:
                walk(item)

    for path in sorted(standards_root.rglob("*.yaml")):
        try:
            walk(yaml.safe_load(path.read_text(encoding="utf-8")))
        except yaml.YAMLError as exc:
            raise VaastuKBValidationError(f"{path}: is not valid YAML: {exc}") from exc
    return found


def coverage_report(kb: VaastuKnowledgeBase | None = None) -> dict[str, list[str]]:
    """What the Vaastu KB does not yet cover.

    ``missing_room_rules`` are room types the solver or the standards KB refer
    to that have no Vaastu entry whatsoever -- gaps nobody has acknowledged.
    ``placeholders`` are entries that exist but are awaiting expert input.
    """
    knowledge_base = kb if kb is not None else get_vaastu_kb()
    referenced = canonical_room_types() | room_types_referenced_by_standards()
    return {
        "missing_room_rules": knowledge_base.missing_room_rules(referenced),
        "placeholders": knowledge_base.placeholder_entries(),
    }


def log_coverage_report(kb: VaastuKnowledgeBase | None = None) -> dict[str, list[str]]:
    """Emit the coverage report to the log. Called on API startup."""
    report = coverage_report(kb)
    missing = report["missing_room_rules"]
    placeholders = report["placeholders"]
    if missing:
        logger.error(
            "Vaastu KB has no rule at all for %d room type(s) referenced elsewhere: %s",
            len(missing),
            ", ".join(missing),
        )
    if placeholders:
        logger.warning(
            "Vaastu KB has %d entry/entries awaiting expert input: %s",
            len(placeholders),
            ", ".join(placeholders),
        )
    if not missing and not placeholders:
        logger.info("Vaastu KB is fully populated.")
    return report
