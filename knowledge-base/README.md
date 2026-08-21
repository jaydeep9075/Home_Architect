# Knowledge base

YAML rule files consumed by `backend/app/kb`. Two families:

- `vaastu/` — directional/zonal preferences. Mostly **soft** rules that carry a
  weight into scoring.
- `standards/` — NBC clauses and local byelaws. Mostly **hard** rules that
  become solver constraints and pass/fail compliance checks.

Every rule records where it came from, so any score deduction can be traced
back to the clause that caused it.

## `vaastu/`

Five files, loaded and validated by `backend/app/kb/vaastu_loader.py`:

| File | Holds |
| --- | --- |
| `room_zones.yaml` | Per-room ideal / acceptable / forbidden zones, weight, penalties, remedies |
| `entrance_rules.yaml` | One entry per plot facing (all 8), plus an optional corner-plot override |
| `staircase_rules.yaml` | Staircase zones and rotation |
| `brahmasthan_rules.yaml` | What may never occupy the centre, and how far it may be interrupted |
| `plot_shape_exceptions.yaml` | How the above bend for L-shaped, irregular, corner and cut/extended-corner plots |

Room types come from a single vocabulary in `backend/app/kb/room_types.py`. A
`room_type` in YAML that is not in that enum is a load-time error, not a
silently unscored room.

### Authoring a rule

An entry is in exactly one of two states, and the loader enforces it:

- **Placeholder** — `source: "TODO — awaiting expert input"`, every rule field
  empty or null, no `last_verified`.
- **Authored** — `source: "domain expert input"`, the required fields
  populated, and `last_verified: YYYY-MM-DD` set.

Anything in between — a placeholder carrying half a rule, or an authored rule
with holes in it — is rejected at load. That is deliberate: this KB drives a
scoring engine, and a partially specified rule produces a score that looks
right and is wrong.

Unrecognised keys are rejected too, so a misspelt field name fails loudly
instead of being ignored.

### What is still missing

The API logs every placeholder entry by name on startup
(`app.kb.vaastu_loader.log_coverage_report`), and separately logs, as an error,
any room type referenced by the solver or the standards KB that has no Vaastu
entry at all. `docker compose logs backend` shows the current list.

## `standards/`

Five files, loaded and validated by `backend/app/kb/standards_loader.py`:

| File | Holds |
| --- | --- |
| `room_minimums.yaml` | Per-room minimum area, width and height |
| `ventilation.yaml` | Per-room openable area, natural light, air changes |
| `circulation.yaml` | Corridor / stair / doorway / ramp clearances, keyed by `element` |
| `setback_rules.yaml` | National setback bands, as a function of plot area |
| `city_overrides.yaml` | Per-city DCR overlays, keyed by normalised city name |

The first four are the **national NBC baseline** and each must declare
`national_fallback: true` at the top level. The loader refuses one that does
not: the flag is what stops a national stand-in being reported to a customer as
their local standard.

`nbc.yaml` and `byelaws-local.yaml` are earlier, unused placeholder stubs. No
loader reads them.

### Setback is a function, not a number

Front / rear / side setbacks are set by each municipality's Development Control
Regulations, which legally override the NBC where the two conflict, and they
vary with plot size *within* a city. So setback is looked up as
`(plot_area_sqm, city)` — never stored as a constant anywhere in the codebase.
`setback_rules.yaml` holds only the national bands; city tables live in
`city_overrides.yaml`.

### Resolution order

Every lookup resolves in exactly this order:

1. **city override** — `city_overrides.yaml`, for the requested city
2. **national fallback** — the seed files
3. **nothing** — raises `StandardNotFoundError`

There is no fourth step. The loader never returns `None`, a zero, or a default
in place of a standard it does not have, because a plan generated against a
fabricated minimum fails at sanction while looking compliant.

Every returned value carries the tier it came from — `city_override`,
`national_fallback` or `unverified` — and that tag is required to survive into
the final report, so the customer can be told whether a number is their
municipality's actual requirement or a national stand-in used in the absence of
local data.

### Authoring an entry

An entry is in exactly one of three states, and the loader enforces it:

- **Placeholder** — `source` starts with `TODO`, every value null, no
  `last_verified`. Lookups against it *raise*; an un-transcribed clause is not a
  standard.
- **Authored** — `source` cites the clause, the required values are populated,
  and `last_verified: YYYY-MM-DD` is set.
- **Not applicable** — `applicability: not_applicable` plus a
  `not_applicable_reason`, every value null. This is an **answer, not a gap**: a
  pooja room has no NBC minimum area, and recording that explicitly is what
  keeps it from looking like something nobody got round to filling in. Lookups
  resolve normally and report `is_not_applicable`.

Separately, every entry carries `verification:`
(`verified_against_primary_source` | `unverified_against_primary_source`).
Anything read from an unverified entry is tagged tier `unverified`, whichever
file it came from — so an untranscribed DCR value is never presented as a
verified local standard.

Unrecognised keys are rejected, so a misspelt field name fails loudly.

### What is still missing

`app.kb.standards_loader.log_coverage_report` reports, by name: room types with
no standards entry at all (an error), entries awaiting transcription, entries
unverified against a primary source, and rooms the code deliberately prescribes
nothing for.

**Every value in the shipped seed files is currently null.** That is the correct
state, not a bug — no NBC clause has been transcribed yet, so every lookup
raises rather than feeding the solver a guess. The band boundaries in
`setback_rules.yaml` are likewise structural scaffolding, marked
`authoring_status: scaffold`, and must be corrected against the real NBC table
when the values are filled in.

## Conflicts between the two KBs

When a Vaastu rule and a standards rule contradict each other,
`backend/app/rules/priority.py` resolves it on a fixed, non-configurable order:

> structural safety > legal/building code > Vaastu placement > aesthetic preference

The losing rule is never discarded — its rationale is carried forward so the
report can explain *why* a Vaastu preference was overridden, rather than leaving
the customer with a plan that quietly ignores what they asked for.
