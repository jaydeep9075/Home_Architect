"""Guidance the parser has learned from being corrected, and how it gets there.

The requirement parser's prompt is fixed text. That is fine on the first brief
and steadily worse afterwards, because the same client keeps meaning the same
things by the same words and the parser keeps not knowing it. Somebody who says
"3BHK" and then always adds a pooja room is telling you something about the next
brief; somebody who twice corrects a 30x40 plot into 30x40 *metres* is telling
you what units they think in.

So the prompt has two parts. The fixed part states the schema and the rules that
must never drift. The learned part is a short, append-only list of directives
distilled from actual corrections, injected as *additional* context. The split
matters: learned guidance may add a default or a preferred spelling, and it can
never override "never invent a plot dimension", because that rule lives in the
half no feedback can reach.

Storage is a JSON file rather than a table. The lessons are small, need to be
readable and editable by a person, and want to be diffable in review -- three
things a database row is bad at. A directive nobody can read is a directive
nobody will notice going wrong.

Nothing here is automatic. A lesson is written only when a caller passes an
explicit correction, because a parser that rewrites its own prompt from every
generation is a parser whose behaviour nobody can account for.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings

#: Ceiling on the number of directives injected into a prompt. Not a storage
#: limit -- everything is kept -- but a limit on how much learned text can
#: crowd out the brief itself. Past roughly this many the model starts weighing
#: accumulated preferences over what the client actually just wrote.
MAX_ACTIVE_DIRECTIVES = 25

#: A directive longer than this is a paragraph, not a rule, and paragraphs are
#: where contradictions hide.
MAX_DIRECTIVE_CHARS = 220

STORE_VERSION = 2


@dataclass
class Directive:
    """One learned rule, with the evidence that earned it."""

    text: str
    origin: str
    created_at: str
    evidence_count: int = 1
    last_seen_at: str = ""
    retired: bool = False
    retired_reason: str = ""

    def key(self) -> str:
        """Normalised form used to recognise a repeat of the same lesson."""
        return re.sub(r"[^a-z0-9 ]+", "", self.text.lower()).strip()


@dataclass
class PromptMemory:
    """The full learned state for one deployment."""

    version: int = STORE_VERSION
    directives: list[Directive] = field(default_factory=list)
    corrections_seen: int = 0

    def active(self) -> list[Directive]:
        """Live directives, most-corroborated first, capped for prompt size."""
        live = [item for item in self.directives if not item.retired]
        live.sort(key=lambda item: (-item.evidence_count, item.created_at))
        return live[:MAX_ACTIVE_DIRECTIVES]


class PromptMemoryError(RuntimeError):
    """Raised when the memory file exists but cannot be trusted."""


def default_path() -> Path:
    return Path(get_settings().knowledge_base_path) / "learned" / "parser_directives.json"


def load_memory(path: Path | None = None) -> PromptMemory:
    """Read the store, or return an empty one.

    A missing file is the normal first-run state and yields empty guidance. A
    *corrupt* file is not: it raises, because silently starting over would throw
    away everything the system had learned and look exactly like working.
    """
    resolved = path or default_path()
    if not resolved.is_file():
        return PromptMemory()

    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromptMemoryError(f"{resolved}: learned-prompt store is unreadable: {exc}") from exc

    if not isinstance(payload, dict):
        raise PromptMemoryError(f"{resolved}: learned-prompt store must be a JSON object")

    directives: list[Directive] = []
    for entry in payload.get("directives", []):
        if not isinstance(entry, dict) or not str(entry.get("text", "")).strip():
            continue
        directives.append(
            Directive(
                text=str(entry["text"]).strip(),
                origin=str(entry.get("origin", "unknown")),
                created_at=str(entry.get("created_at", "")),
                evidence_count=int(entry.get("evidence_count", 1)),
                last_seen_at=str(entry.get("last_seen_at", "")),
                retired=bool(entry.get("retired", False)),
                retired_reason=str(entry.get("retired_reason", "")),
            )
        )

    return PromptMemory(
        version=int(payload.get("version", STORE_VERSION)),
        directives=directives,
        corrections_seen=int(payload.get("corrections_seen", 0)),
    )


def save_memory(memory: PromptMemory, path: Path | None = None) -> Path:
    """Write the store atomically, so a crash cannot truncate it."""
    resolved = path or default_path()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": memory.version,
        "corrections_seen": memory.corrections_seen,
        "directives": [asdict(item) for item in memory.directives],
    }
    temporary = resolved.with_suffix(resolved.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(resolved)
    return resolved


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def remember(
    memory: PromptMemory,
    lessons: Iterable[str],
    *,
    origin: str = "client_feedback",
) -> tuple[PromptMemory, list[str]]:
    """Fold new lessons in, returning the memory and what actually changed.

    A lesson that repeats one already held raises its evidence count instead of
    being added again -- that is what makes the ordering meaningful, and it is
    why the same correction arriving five times outranks a one-off. Anything
    over :data:`MAX_DIRECTIVE_CHARS`, or empty once trimmed, is dropped.
    """
    by_key = {item.key(): item for item in memory.directives}
    added: list[str] = []

    for raw in lessons:
        text = " ".join(str(raw).split())
        if not text or len(text) > MAX_DIRECTIVE_CHARS:
            continue
        candidate = Directive(text=text, origin=origin, created_at=_now(), last_seen_at=_now())
        existing = by_key.get(candidate.key())
        if existing is not None:
            existing.evidence_count += 1
            existing.last_seen_at = _now()
            existing.retired = False
            existing.retired_reason = ""
            continue
        memory.directives.append(candidate)
        by_key[candidate.key()] = candidate
        added.append(text)

    memory.corrections_seen += 1
    return memory, added


def retire(memory: PromptMemory, text_fragment: str, reason: str) -> int:
    """Retire directives matching ``text_fragment``. Returns how many.

    Retired rather than deleted: a rule that turned out to be wrong is itself
    worth keeping a record of, and an operator looking at odd parser behaviour
    needs to see what was once being injected.
    """
    needle = text_fragment.strip().lower()
    if not needle:
        return 0
    count = 0
    for item in memory.directives:
        if not item.retired and needle in item.text.lower():
            item.retired = True
            item.retired_reason = reason
            count += 1
    return count


def guidance_block(memory: PromptMemory) -> str:
    """The learned directives, formatted for injection. Empty when nothing is held.

    The framing is deliberate and does two jobs at once: it tells the model
    these are *defaults for ambiguity*, not facts about this brief, and it
    restates the precedence rule, so a learned preference can never talk the
    model out of the schema rules or into inventing a dimension.
    """
    active = memory.active()
    if not active:
        return ""

    lines = [
        "LEARNED CLIENT CONVENTIONS",
        "These were distilled from corrections this client made to earlier",
        "extractions. Apply them only to resolve genuine ambiguity in the brief.",
        "They never override the numbered rules above, and they are never",
        "evidence for a fact the brief does not state -- in particular, no",
        "convention below can supply a plot dimension, an area or a facing.",
        "",
    ]
    for index, directive in enumerate(active, start=1):
        corroboration = (
            f"  (seen {directive.evidence_count}x)" if directive.evidence_count > 1 else ""
        )
        lines.append(f"{index}. {directive.text}{corroboration}")
    return "\n".join(lines)


def distil_lessons(
    *,
    feedback_text: str,
    before: dict[str, Any] | None = None,
    after: dict[str, Any] | None = None,
) -> list[str]:
    """Turn one correction into candidate directives, without an LLM.

    Deliberately mechanical. The tempting design is to ask a model to summarise
    what it should have done differently, but that puts model-authored text into
    the prompt that shapes the model's next answer, with nobody in between --
    a loop that drifts and cannot be reviewed after the fact.

    So this reads the *structural diff* between the spec as parsed and the spec
    as corrected, which is unambiguous, plus the client's own words kept
    verbatim. Everything it produces traces to something a person did.
    """
    lessons: list[str] = []

    said = " ".join(str(feedback_text).split())
    if said:
        lessons.append(f'When the brief is ambiguous, prefer what the client asked for: "{said}"')

    if not isinstance(before, dict) or not isinstance(after, dict):
        return lessons

    old_plot = before.get("plot") or {}
    new_plot = after.get("plot") or {}
    for field_name, label in (
        ("facing_direction", "facing direction"),
        ("width_ft", "plot width in feet"),
        ("depth_ft", "plot depth in feet"),
        ("corner_plot", "corner-plot flag"),
    ):
        old_value, new_value = old_plot.get(field_name), new_plot.get(field_name)
        if old_value != new_value and new_value is not None:
            lessons.append(
                f"This client's briefs have had the {label} corrected from "
                f"{old_value!r} to {new_value!r}; read that field carefully and ask "
                f"rather than assume when it is not explicit."
            )

    def _counts(spec: dict[str, Any]) -> dict[str, int]:
        table: dict[str, int] = {}
        for room in spec.get("rooms", []) or []:
            if isinstance(room, dict) and room.get("room_type"):
                key = str(room["room_type"])
                table[key] = table.get(key, 0) + int(room.get("count", 1) or 1)
        return table

    old_counts, new_counts = _counts(before), _counts(after)
    for room_type in sorted(set(new_counts) - set(old_counts)):
        lessons.append(
            f"This client expects a {room_type.replace('_', ' ')} even when the brief "
            f"does not name one; include it as nice_to_have if it is not mentioned."
        )
    for room_type in sorted(set(old_counts) - set(new_counts)):
        lessons.append(
            f"This client removed the {room_type.replace('_', ' ')} that was inferred; "
            f"do not add one unless the brief asks for it."
        )
    for room_type in sorted(set(old_counts) & set(new_counts)):
        if old_counts[room_type] != new_counts[room_type]:
            lessons.append(
                f"Count for {room_type.replace('_', ' ')} was corrected from "
                f"{old_counts[room_type]} to {new_counts[room_type]}; re-read counts for "
                f"this room type rather than defaulting."
            )

    return lessons
