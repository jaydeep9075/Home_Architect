# Home Architect

Turns a natural-language brief into **one** dimensioned, scored, downloadable
floor-plan drawing — then improves it from your feedback, and reads the next
brief better because of it.

```
"3BHK on a 30x40 north-facing plot, pooja room, balcony off the living room"
        ↓
a drawing sheet with wall dimensions, room areas, door and window schedules,
setback lines, a Vaastu assessment and remedies for what it could not honour
        ↓
"the second bedroom is too small, and drop the balcony"
        ↓
a revised brief, re-solved from scratch — and a lesson kept for next time
```

## The core architectural rule

**The LLM reads. It never draws.**

A model is used at exactly three points, all of them at the edges:

1. turning a free-text brief into a schema-validated requirements object,
2. turning free-text feedback into a bounded list of *edits to that object*,
3. writing the plain-language summary of an already-computed report.

Everything between — constraint compilation, geometry, layout search, scoring,
rendering, export — is deterministic Python. No model call sits anywhere in the
generation path.

This is deliberate:

- **Reproducible.** Same brief + same seed ⇒ byte-identical plans.
- **Explainable.** Every score deduction traces to a rule id in a YAML file with
  a source citation. "Why is this a 72?" always has an answer.
- **Correct.** Setbacks, FAR and minimum room dimensions are arithmetic and
  constraint satisfaction, not next-token prediction.
- **Bounded.** Feedback proposes edits from a fixed vocabulary; anything outside
  it is reported back to the client, never silently applied.

If you find yourself wanting a model call downstream of `parser/`, the answer is
a rule in the knowledge base instead.

## Pipeline

```
brief (text)
   │
   ▼
┌───────────┐   LLM — free text → validated Requirements
│  parser   │   plus learned client conventions (prompt_memory)
└───────────┘
   │
   ▼
┌───────────┐   ◀── kb: vaastu + standards YAML
│   rules   │   Requirements + Site → hard constraints + soft weights
└───────────┘
   │
   ▼
┌───────────┐   setbacks → buildable envelope
│ envelope  │
└───────────┘
   │
   ▼
┌───────────┐   OR-Tools CP-SAT, fixed seed, quality-tier ladder
│  solver   │   → ranked candidate layouts
└───────────┘
   │
   ▼
┌───────────┐   front door, internal doors, windows
│ openings  │
└───────────┘
   │
   ▼
┌───────────┐   vaastu + NBC/byelaw compliance + efficiency
│  scoring  │   → the best layout, with itemised deductions and remedies
└───────────┘
   │
   ├──────────────┬──────────────┐
   ▼              ▼              ▼
┌────────┐   ┌────────┐   ┌────────┐
│ sheet  │   │ export │   │ refine │  feedback → revised brief → re-solve
└────────┘   └────────┘   └────────┘
                               │
                               ▼
                     prompt_memory (learns for next time)
```

## What makes the drawing usable

A floor plan that says `BEDROOM 12'0"x10'0"` and nothing else cannot be built
from. `render/plan_sheet.py` produces a **sheet**, not just a plan:

- running dimension strings on all four sides, stationed at every room edge, so
  any wall length reads off directly
- room name, clear size **and area**, degrading gracefully in small rooms
- door swings and window symbols, marked and scheduled
- plot line, setback lines and building envelope drawn separately, so what the
  house may and may not occupy is visible
- an area statement — plot, built-up, ground coverage, FAR, open space
- the Vaastu assessment, and for every deviation, the remedy
- a title block naming the provenance of every standard the plan relied on

One SVG, no external references, so it survives being downloaded.

## Honesty properties

These are the ones worth knowing about, because they are what stop a generated
plan from looking finished while being unbuildable.

**Quality tiers.** The solver holds setbacks, room proportions, footprint
compactness and habitability rules. On a plot too tight for all of them it walks
down a ladder in a deliberate order — void tolerance first (a gap is ugly), then
habitability, then setbacks (a compliance matter, said out loud), and proportion
last (a one-foot-wide bedroom is not a compromise but a wrong answer). Whichever
rung produced the drawing travels out on the candidate, and the sheet prints it.

**Provenance travels.** A setback from a transcribed municipal DCR and one from
a national fallback are identical as numbers and completely different as
commitments. Every resolved standard carries its tier into the report.

**The knowledge base refuses to guess.** A clause nobody has transcribed raises
rather than defaulting. Values marked `unverified_against_primary_source` resolve
and are tagged as indicative — never as a compliance guarantee.

**Statutory and functional minimums are separate files.** `room_minimums.yaml`
says what the code requires. `functional_minimums.yaml` gives a usable floor to
spaces the code explicitly does not govern (a pooja niche, a water tank) so the
area objective cannot collapse them to slivers. They can never be confused at
the point of use.

**Vaastu is weighed, not obeyed.** Zone placement is a soft term. Where a
workable house and a zone rule cannot both be had, the plan keeps the house and
the report carries the remedy.

## Learning

`parser/prompt_memory.py` keeps a small, append-only list of directives distilled
from actual corrections, injected into the parser prompt as *additional* context.

- Lessons come from the **structural diff** between the spec as parsed and the
  spec as corrected, plus the client's own words verbatim. No model authors the
  text that shapes the next model call.
- The fixed rules — above all *never invent a plot dimension* — live in the half
  of the prompt no feedback can reach, and the injected block restates that.
- Repeats raise an evidence count rather than duplicating; injection is capped.
- It is a JSON file, readable and diffable, exposed at `GET /learned-guidance`
  and retractable at `DELETE /learned-guidance?match=…`. Guidance that silently
  shapes every extraction and that nobody can inspect is guidance nobody can
  debug.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /plan` | brief **or** spec → one finished, drawn, scored plan |
| `POST /plan/{id}/refine` | feedback → revised brief → new plan |
| `GET/POST/DELETE /learned-guidance` | read, teach, retire parser conventions |
| `POST /requirements` | brief → validated spec (parsing only) |
| `POST /generate` | spec → ranked candidate shortlist (the older, multi-plan path) |
| `POST /layouts/{id}/edit` | hand edit from the canvas, re-validated and re-scored |
| `POST /layouts/{id}/export/pdf` · `/dxf` | drawing export |

`POST /plan` answers **422** when no layout satisfies the brief, carrying the
shortfall and what could be relaxed — and distinguishes that from a timeout,
because one means "rewrite the brief" and the other means "wait longer".

## Layout

```
backend/                Python 3.11 · FastAPI · OR-Tools CP-SAT · Poetry
  app/
    kb/                 knowledge-base loaders (vaastu, standards, functional)
    parser/             brief → requirements, and the learned-prompt store
    rules/              rule precedence and conflict resolution
    solver/             envelope, layout search, openings
    scoring/            vaastu + code-compliance scoring
    render/             plan SVG and the full drawing sheet
    export/             PDF / DXF
    feedback/           logging of generations, edits and acceptances
    api/                FastAPI routes, plan service, layout state
  tests/                365 tests

frontend/               Next.js 14 · TypeScript · Tailwind
  app/                  App Router routes and API proxies
  app/_components/      plan sheet, feedback panel, findings, guidance

knowledge-base/         data, not code — versioned separately from logic
  vaastu/               YAML rule files
  standards/            YAML rule files (NBC + local byelaws + functional)
  learned/              directives distilled from client corrections
```

Rules are data: adding a byelaw is a YAML edit, not a code change.

## Running it

```bash
cp .env.example .env      # set LLM_PROVIDER and the matching API key
docker compose up --build
```

- API — <http://localhost:8000> · docs at `/docs` · health at `/health`
- Postgres — `localhost:5432`, `floorplan` / `floorplan` / db `floorplan`

### Backend without Docker

```bash
cd backend
poetry install
poetry run uvicorn app.main:app --reload
poetry run pytest
```

### Frontend

```bash
cd frontend
npm install
npm run dev      # http://localhost:3000
```

## Configuration

All settings load through `backend/app/config.py`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+psycopg://floorplan:floorplan@db:5432/floorplan` | Postgres connection |
| `KNOWLEDGE_BASE_PATH` | `/knowledge-base` | Rule-file root |
| `LLM_PROVIDER` | `anthropic` | `anthropic` \| `gemini` \| `openai` |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | — / `gemini-3.1-pro` | Gemini credentials |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | — / `claude-sonnet-5` | Anthropic credentials |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — / `gpt-4o-mini` | OpenAI credentials |
| `LLM_TIMEOUT_SECONDS` | `30` | Per-call timeout |
| `ENVIRONMENT` | `development` | Runtime environment |

## Limits

Stated rather than buried, because they bound what the output is good for.

- **Not for construction.** Structural, plumbing and electrical design and
  municipal sanction remain with a licensed professional.
- **Setback values are a planning baseline, not a transcribed code table.** They
  carry `unverified_against_primary_source` and report as indicative. Transcribe
  your municipality's DCR into `city_overrides.yaml` before relying on them.
- **Single floor.** `floors > 1` parses but only the ground floor is planned.
- **The layout store is in-process.** A `layout_id` does not survive a restart
  or cross uvicorn workers.
- **Solve time scales with room count.** Eight rooms take a few seconds; twelve
  can take most of a 45-second budget, and the tier reached is reported.
