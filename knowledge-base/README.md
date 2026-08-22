# Knowledge base

Data, not code. Every file here is a rule set the engine reads at load time;
adding a byelaw or a Vaastu rule is a YAML edit, not a code change.

```
standards/
  room_minimums.yaml        what the code REQUIRES for each room type
  functional_minimums.yaml  usable floors for spaces the code does NOT govern
  setback_rules.yaml        setbacks by plot-area band (national baseline)
  city_overrides.yaml       municipal DCRs — consulted first, and authoritative
  ventilation.yaml          openable area and light, per room type
  circulation.yaml          corridors, doorways, stairs, ramps
  nbc.yaml, byelaws-local.yaml   older stubs, superseded by the files above

vaastu/
  room_zones.yaml           ideal / acceptable / forbidden zone per room type
  entrance_rules.yaml       main-entrance zones, per plot facing
  brahmasthan_rules.yaml    what may and may not occupy the centre
  staircase_rules.yaml      stair placement and direction of ascent
  plot_shape_exceptions.yaml  how irregular plots change the above

learned/
  parser_directives.json    conventions distilled from client corrections
```

## The three states an entry can be in

Enforced by `backend/app/kb/standards_loader.py`, and the reason a missing rule
fails loudly instead of quietly defaulting:

| State | `source` | values | `last_verified` |
| --- | --- | --- | --- |
| **placeholder** | starts with `TODO` | all null | null |
| **authored** | cites the clause | populated | `YYYY-MM-DD` |
| **not_applicable** | cites the reasoning | all null, `applicability: not_applicable` + reason | set |

`not_applicable` is an **answer**, not a gap: it means the code genuinely
prescribes nothing for that space. A lookup against a placeholder raises
`StandardNotFoundError` rather than returning a null or a guess.

## Verification is a separate axis

`verification` is always one of `verified_against_primary_source` or
`unverified_against_primary_source`, independently of the three states above.
Every value from an unverified entry is tagged provenance tier `unverified`, and
that tag survives all the way into the customer-facing report.

**Most numbers here are currently unverified planning baselines** — the figures a
practising draughtsman would start a sketch from, not clauses anyone has read out
of the NBC. They are usable for planning and are not a sanction guarantee.

## Resolution order

1. city override for the requested city → tier `city_override`
2. national baseline → tier `national_fallback` (or `unverified`)
3. `StandardNotFoundError` — never a `None`, never a guess

A city entry is a partial overlay: list only what the DCR actually changes.
Anything it omits still falls through to the national baseline and is still
tagged as such, so a half-transcribed DCR is honest about which half it covers.

## Statutory vs functional minimums

Two files, deliberately not one:

- `room_minimums.yaml` → "the code requires at least this"
- `functional_minimums.yaml` → "nobody requires anything; this is the smallest
  size at which the room still works"

Only the solver reads the second, and only for entries the first has explicitly
marked `not_applicable`. The code validator never reads it at all. A value from
it must never be reported as compliance.

## Room-type vocabulary

Spellings come from `backend/app/kb/room_types.py` and nowhere else. A room type
in a YAML file that is not in that enum is a **load-time error**, not a rule that
silently never matches.

## The learned directory

`learned/parser_directives.json` is written by the refinement loop, not by hand
— though it is plain JSON precisely so it can be read, diffed and corrected. Its
contents are injected into the requirement-parsing prompt as conventions for
resolving ambiguity. They cannot override the parser's fixed rules and cannot
supply a plot dimension, an area or a facing the brief does not state.
