"""Conflict resolution between rules that constrain the same thing.

THE PRIORITY ORDER IS A PERMANENT DESIGN DECISION
=================================================
When two rules make incompatible demands of the same room, the winner is
decided by *category*, in this fixed order, highest first::

    1. structural safety        (RuleCategory.STRUCTURAL_SAFETY)
    2. legal / building code    (RuleCategory.LEGAL_BUILDING_CODE)
    3. Vaastu placement         (RuleCategory.VAASTU_PLACEMENT)
    4. aesthetic preference     (RuleCategory.AESTHETIC_PREFERENCE)

This order is not configurable, not weightable, and not passed in as an
argument anywhere in this module. **The solver must never be able to reorder it
dynamically.** That is deliberate and it is not an implementation convenience:

- A structural rule losing to anything else can produce a building that falls
  down. Nothing outranks it.
- A building-code rule losing to a Vaastu preference produces a plan that is
  refused at sanction. The customer paid for a buildable plan, so the code wins
  over preference every time -- however strongly the preference is held.
- Vaastu outranks aesthetics because the customer asked for a Vaastu-compliant
  home; a styling preference is the thing that yields.

If the solver could raise a soft preference above a hard constraint -- even
through an innocuous-looking "weight" -- it could search its way into an
unbuildable or unsanctionable plan and still report a high score. So there is no
such knob. Changing this order means editing :data:`PRIORITY_ORDER` here, in a
reviewed commit, and nowhere else. :func:`assert_priority_order_intact` exists so
a test can prove it has not drifted.

THE LOSING RULE IS NEVER DISCARDED
==================================
Every resolution carries its losers forward as :class:`OverriddenRule`, each
still holding the rationale that motivated it. The explanation layer (Phase 5)
needs them: "your kitchen is not in the south-east because the local building
code requires a 1.5 m rear setback that leaves no room there" is a useful
answer. Silently dropping the Vaastu rule would leave the customer with a plan
that quietly ignores what they asked for and no way to find out why.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

# --------------------------------------------------------------------------- errors


class RulePriorityError(RuntimeError):
    """Base class for every failure raised by this module."""


class UnresolvableConflictError(RulePriorityError):
    """Two rules of the same category contradict each other.

    The priority order cannot break a tie inside a single category -- two
    building-code clauses demanding different minimum widths for one room is a
    knowledge-base defect, not a trade-off to arbitrate. It raises rather than
    picking one, because picking one silently would bake a coin-flip into a
    compliance report.
    """


class MixedSubjectError(RulePriorityError):
    """Rules that do not constrain the same thing were passed to one resolution."""


# --------------------------------------------------------------------------- categories


class RuleCategory(IntEnum):
    """What kind of rule this is. The integer value *is* the priority.

    Higher wins. See the module docstring: this ordering is fixed by design.
    """

    AESTHETIC_PREFERENCE = 10
    VAASTU_PLACEMENT = 20
    LEGAL_BUILDING_CODE = 30
    STRUCTURAL_SAFETY = 40

    @property
    def label(self) -> str:
        """How this category is named to the customer."""
        return _CATEGORY_LABELS[self]


_CATEGORY_LABELS: dict[RuleCategory, str] = {
    RuleCategory.STRUCTURAL_SAFETY: "structural safety",
    RuleCategory.LEGAL_BUILDING_CODE: "building code",
    RuleCategory.VAASTU_PLACEMENT: "Vaastu placement",
    RuleCategory.AESTHETIC_PREFERENCE: "aesthetic preference",
}

#: The priority order, highest first. Frozen data, read by the explanation layer
#: so the report can state the rule it was decided by. Editing this changes
#: behaviour everywhere and is a reviewed decision, never a runtime one.
PRIORITY_ORDER: tuple[RuleCategory, ...] = (
    RuleCategory.STRUCTURAL_SAFETY,
    RuleCategory.LEGAL_BUILDING_CODE,
    RuleCategory.VAASTU_PLACEMENT,
    RuleCategory.AESTHETIC_PREFERENCE,
)


def priority_order() -> tuple[RuleCategory, ...]:
    """The fixed priority order, highest first.

    A read-only accessor on purpose: there is no setter, and no caller can pass
    a different order into any function in this module.
    """
    return PRIORITY_ORDER


def assert_priority_order_intact() -> None:
    """Raise if the fixed priority order has drifted.

    Called by the test suite. The order is a permanent design decision, so a
    change to it should fail a test and force a conversation, not slip through
    as an ordinary refactor.
    """
    expected = (
        RuleCategory.STRUCTURAL_SAFETY,
        RuleCategory.LEGAL_BUILDING_CODE,
        RuleCategory.VAASTU_PLACEMENT,
        RuleCategory.AESTHETIC_PREFERENCE,
    )
    if PRIORITY_ORDER != expected:
        raise RulePriorityError(
            f"PRIORITY_ORDER has been changed to {PRIORITY_ORDER!r}; the documented "
            f"order is {expected!r}. See the module docstring in app/rules/priority.py"
        )
    if sorted(PRIORITY_ORDER, reverse=True) != list(PRIORITY_ORDER):
        raise RulePriorityError(
            "PRIORITY_ORDER is not sorted by descending RuleCategory value; the enum "
            "values and the documented order have diverged"
        )
    if set(PRIORITY_ORDER) != set(RuleCategory):
        missing = sorted(c.name for c in set(RuleCategory) - set(PRIORITY_ORDER))
        raise RulePriorityError(
            f"RuleCategory member(s) {missing} are not ranked in PRIORITY_ORDER; every "
            f"category must have a defined precedence or a conflict involving it is "
            f"unresolvable"
        )


# --------------------------------------------------------------------------- rules


@dataclass(frozen=True, slots=True)
class CandidateRule:
    """One rule's demand on one aspect of one room.

    ``subject`` is what the rule constrains -- ``"placement_zone"``,
    ``"min_area_sqm"``, ``"rear_setback_m"``. Two rules conflict only when they
    share a ``room_type`` *and* a ``subject``; a Vaastu zone preference and a
    minimum-area clause both apply to the kitchen without contradicting each
    other, and this module will not pretend otherwise.

    ``rationale`` is mandatory and must be non-empty. It is what the explanation
    layer shows the customer when this rule loses, so a rule with no stated
    reason is refused at construction rather than producing an unexplainable
    override later.
    """

    rule_id: str
    category: RuleCategory
    room_type: str
    subject: str
    requirement: str
    rationale: str
    source: str
    provenance_tier: str | None = None
    value: Any = None

    def __post_init__(self) -> None:
        for name in ("rule_id", "room_type", "subject", "requirement", "rationale", "source"):
            if not str(getattr(self, name) or "").strip():
                raise ValueError(
                    f"CandidateRule.{name} must be non-empty; rule_id="
                    f"{self.rule_id!r}. A rule that cannot be cited cannot be explained"
                )
        if not isinstance(self.category, RuleCategory):
            raise ValueError(
                f"CandidateRule.category must be a RuleCategory, got "
                f"{type(self.category).__name__}"
            )

    @property
    def scope(self) -> tuple[str, str]:
        """What this rule constrains: ``(room_type, subject)``."""
        return (self.room_type, self.subject)


@dataclass(frozen=True, slots=True)
class OverriddenRule:
    """A rule that lost, with the reason it existed preserved.

    Deliberately not just a rule id. The Phase 5 report has to be able to say
    *what* the customer's preference was and *why* it was set aside, without
    going back to the knowledge base to look it up.
    """

    rule_id: str
    category: RuleCategory
    requirement: str
    rationale: str
    source: str
    provenance_tier: str | None
    overridden_by: str
    explanation: str


@dataclass(frozen=True, slots=True)
class ConflictResolution:
    """The outcome for one ``(room_type, subject)``.

    ``overridden`` is empty when there was nothing to resolve -- a single rule
    resolves to itself, which keeps callers from having to special-case the
    common no-conflict path.
    """

    room_type: str
    subject: str
    winner: CandidateRule
    overridden: tuple[OverriddenRule, ...] = field(default_factory=tuple)
    explanation: str = ""

    @property
    def had_conflict(self) -> bool:
        """True when at least one rule was set aside to reach this outcome."""
        return bool(self.overridden)

    @property
    def decided_by(self) -> RuleCategory:
        """The category that carried the decision."""
        return self.winner.category

    def overridden_rationales(self) -> tuple[str, ...]:
        """Every losing rule's rationale, in priority order. Never discarded."""
        return tuple(rule.rationale for rule in self.overridden)


# --------------------------------------------------------------------------- resolution


def _override_explanation(winner: CandidateRule, loser: CandidateRule) -> str:
    """The sentence shown to the customer for one overridden rule."""
    provenance = ""
    if winner.provenance_tier:
        provenance = f", provenance: {winner.provenance_tier}"
    return (
        f"{loser.category.label.capitalize()} rule {loser.rule_id} asked for "
        f"{loser.requirement}, but {winner.category.label} takes precedence over "
        f"{loser.category.label}. {winner.requirement} applies instead "
        f"({winner.source}{provenance}). The reason for the {loser.category.label} "
        f"rule is recorded and unchanged: {loser.rationale}"
    )


def _winner_explanation(
    winner: CandidateRule, losers: Sequence[CandidateRule], room_type: str, subject: str
) -> str:
    """The sentence summarising the whole resolution."""
    readable_room = room_type.replace("_", " ")
    readable_subject = subject.replace("_", " ")
    if not losers:
        return (
            f"{readable_subject} for the {readable_room} is set by "
            f"{winner.category.label} rule {winner.rule_id}: {winner.requirement} "
            f"({winner.source}). No other rule contested it."
        )
    beaten = ", ".join(f"{rule.rule_id} ({rule.category.label})" for rule in losers)
    return (
        f"{readable_subject} for the {readable_room} is set by {winner.category.label} "
        f"rule {winner.rule_id}: {winner.requirement} ({winner.source}). It overrides "
        f"{beaten}, because the fixed priority order is "
        f"{' > '.join(category.label for category in PRIORITY_ORDER)}."
    )


def resolve_conflict(*candidates: CandidateRule) -> ConflictResolution:
    """Resolve competing rules for one ``(room_type, subject)``.

    All candidates must constrain the same aspect of the same room; passing
    unrelated rules is a caller bug and raises :class:`MixedSubjectError` rather
    than silently comparing things that do not compete. Use
    :func:`resolve_all` for a mixed batch.

    The highest-priority category wins, per the fixed order documented at the
    top of this module. There is no argument that can change that order. Every
    losing rule is returned in :attr:`ConflictResolution.overridden` with its
    rationale intact.

    Two rules in the same category demanding different things raise
    :class:`UnresolvableConflictError`: the priority order has nothing to say
    about that, and guessing would hide a knowledge-base defect.
    """
    rules = list(candidates)
    if not rules:
        raise RulePriorityError("resolve_conflict needs at least one rule to resolve")

    scopes = {rule.scope for rule in rules}
    if len(scopes) > 1:
        listed = ", ".join(f"{room}.{subject}" for room, subject in sorted(scopes))
        raise MixedSubjectError(
            f"resolve_conflict was given rules covering {len(scopes)} different "
            f"subjects ({listed}). Rules only conflict when they constrain the same "
            f"(room_type, subject); use resolve_all() for a mixed batch"
        )
    room_type, subject = rules[0].scope

    ranked = sorted(rules, key=lambda rule: (-rule.category.value, rule.rule_id))
    winner = ranked[0]
    contenders = [rule for rule in ranked[1:] if rule.category is winner.category]
    disagreeing = [rule for rule in contenders if rule.requirement != winner.requirement]
    if disagreeing:
        ids = ", ".join(rule.rule_id for rule in [winner, *disagreeing])
        raise UnresolvableConflictError(
            f"rules {ids} are all {winner.category.label} rules for {room_type}."
            f"{subject} but demand different things "
            f"({winner.requirement!r} vs "
            f"{', '.join(repr(rule.requirement) for rule in disagreeing)}). The priority "
            f"order cannot break a tie inside one category -- fix the knowledge base"
        )

    losers = [rule for rule in ranked[1:] if rule.category is not winner.category]
    overridden = tuple(
        OverriddenRule(
            rule_id=rule.rule_id,
            category=rule.category,
            requirement=rule.requirement,
            rationale=rule.rationale,
            source=rule.source,
            provenance_tier=rule.provenance_tier,
            overridden_by=winner.rule_id,
            explanation=_override_explanation(winner, rule),
        )
        for rule in losers
    )
    return ConflictResolution(
        room_type=room_type,
        subject=subject,
        winner=winner,
        overridden=overridden,
        explanation=_winner_explanation(winner, losers, room_type, subject),
    )


def resolve_vaastu_vs_standard(
    vaastu_rule: CandidateRule, standards_rule: CandidateRule
) -> ConflictResolution:
    """Resolve one Vaastu rule against one standards rule for the same room.

    A thin, intention-revealing wrapper over :func:`resolve_conflict` for the
    common two-rule case. It checks that the arguments really are what they
    claim: a Vaastu rule passed in the standards slot would otherwise resolve
    without complaint and quietly produce the wrong precedence.
    """
    if vaastu_rule.category is not RuleCategory.VAASTU_PLACEMENT:
        raise RulePriorityError(
            f"vaastu_rule {vaastu_rule.rule_id!r} has category "
            f"{vaastu_rule.category.name}, expected VAASTU_PLACEMENT"
        )
    if standards_rule.category not in (
        RuleCategory.LEGAL_BUILDING_CODE,
        RuleCategory.STRUCTURAL_SAFETY,
    ):
        raise RulePriorityError(
            f"standards_rule {standards_rule.rule_id!r} has category "
            f"{standards_rule.category.name}, expected LEGAL_BUILDING_CODE or "
            f"STRUCTURAL_SAFETY"
        )
    if vaastu_rule.room_type != standards_rule.room_type:
        raise MixedSubjectError(
            f"rules are for different rooms ({vaastu_rule.room_type!r} vs "
            f"{standards_rule.room_type!r}); they cannot conflict"
        )
    return resolve_conflict(vaastu_rule, standards_rule)


def resolve_all(candidates: Iterable[CandidateRule]) -> tuple[ConflictResolution, ...]:
    """Resolve a mixed batch, grouped by ``(room_type, subject)``.

    Returns one resolution per subject, in a stable order, including subjects
    where only a single rule applied. Nothing is dropped: a rule that had no
    competitor still comes back as the winner of its own subject, so the caller
    gets a complete picture of what governs the plan.
    """
    grouped: dict[tuple[str, str], list[CandidateRule]] = {}
    for rule in candidates:
        grouped.setdefault(rule.scope, []).append(rule)
    return tuple(
        resolve_conflict(*grouped[scope]) for scope in sorted(grouped)
    )


# --------------------------------------------------------------------------- adapters


def standards_candidate(
    resolved: Any,
    *,
    rule_id: str,
    room_type: str,
    subject: str,
    requirement: str,
    rationale: str,
    category: RuleCategory = RuleCategory.LEGAL_BUILDING_CODE,
    value: Any = None,
) -> CandidateRule:
    """Build a :class:`CandidateRule` from a standards-loader result.

    Carries the provenance tier (``city_override`` / ``national_fallback`` /
    ``unverified``) across from :class:`app.kb.standards_loader.ResolvedStandard`
    onto the rule, so it survives conflict resolution and reaches the report.
    A code rule that overrode a Vaastu preference on the strength of a *national
    fallback* is a materially different message to the customer than one backed
    by their city's own regulations, and that difference must not be lost here.
    """
    provenance = getattr(resolved, "provenance", None)
    tier = getattr(getattr(provenance, "tier", None), "value", None)
    source = getattr(provenance, "source", None) or "unknown source"
    note = getattr(provenance, "note", None)
    if note:
        rationale = f"{rationale} ({note})"
    return CandidateRule(
        rule_id=rule_id,
        category=category,
        room_type=room_type,
        subject=subject,
        requirement=requirement,
        rationale=rationale,
        source=source,
        provenance_tier=tier,
        value=value,
    )


def vaastu_candidate(
    *,
    rule_id: str,
    room_type: str,
    subject: str,
    requirement: str,
    rationale: str,
    source: str,
    value: Any = None,
) -> CandidateRule:
    """Build a Vaastu :class:`CandidateRule`. Category is fixed, not a parameter."""
    return CandidateRule(
        rule_id=rule_id,
        category=RuleCategory.VAASTU_PLACEMENT,
        room_type=room_type,
        subject=subject,
        requirement=requirement,
        rationale=rationale,
        source=source,
        value=value,
    )
