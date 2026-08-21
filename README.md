# Floor-plan Generation System

Turns a natural-language client brief into scored, code-compliant floor plans —
rendered as SVG and exported to PDF/DXF.

## The core architectural rule

**The LLM parses. It never generates.**

An LLM is used at exactly one point in the system: converting a free-form brief
("3BHK, north-facing 30×40 plot, pooja room near the kitchen") into a strict,
schema-validated requirements object. That is the entire extent of its job.

Everything after that — constraint compilation, geometry, layout search,
scoring, rendering, export — is deterministic Python. No model call sits
anywhere in the generation path.

This is deliberate:

- **Reproducible.** Same brief + same seed ⇒ byte-identical plans. Necessary
  for anything that ends up in front of a plan-sanctioning authority.
- **Explainable.** Every score deduction traces to a specific rule id in a YAML
  file with a source citation. "Why is this an 82?" always has an answer.
- **Correct.** Setbacks, FAR and minimum room dimensions are arithmetic and
  constraint satisfaction, not next-token prediction.
- **Cheap and fast.** One bounded LLM call per project, not per candidate.

If you find yourself wanting to add a model call downstream of `parser/`, the
answer is a rule in the knowledge base instead.

## Pipeline

```
brief (text)
   │
   ▼
┌───────────┐   LLM — the only model call in the system
│  parser   │   free text → validated Requirements
└───────────┘
   │
   ▼
┌───────────┐   ◀── kb: vaastu + standards YAML
│   rules   │   Requirements + Site → hard constraints + soft weights
└───────────┘
   │
   ▼
┌───────────┐   OR-Tools CP-SAT, fixed seed
│  solver   │   → N feasible candidate layouts
└───────────┘
   │
   ▼
┌───────────┐   vaastu + NBC/byelaw compliance + efficiency
│  scoring  │   → ranked layouts, itemised deductions
└───────────┘
   │
   ├─────────────┐
   ▼             ▼
┌────────┐   ┌────────┐
│ render │   │ export │   SVG → PDF / DXF
└────────┘   └────────┘
   │
   ▼
frontend editor (Konva) ──► feedback  (edits + acceptances, for later tuning)
```

## Layout

```
backend/                Python 3.11 · FastAPI · Poetry
  app/
    kb/                 knowledge-base loaders (vaastu + building standards)
    parser/             requirement parsing (LLM-backed) — the only LLM caller
    rules/              constraint / rule engine
    solver/             layout generation (OR-Tools CP-SAT)
    scoring/            vaastu + code-compliance scoring
    render/             SVG rendering engine
    export/             PDF / DXF export
    feedback/           logging of edits and acceptances for future learning
    api/                FastAPI routes
  tests/
  pyproject.toml

frontend/               Next.js 14 · TypeScript · Tailwind · Konva.js
  app/                  App Router routes
  components/editor/    plan canvas + editing state

knowledge-base/         data, not code — versioned separately from logic
  vaastu/               YAML rule files
  standards/            YAML rule files (NBC + local byelaws)
```

The knowledge base is mounted read-only into the backend container at
`/knowledge-base`. Rules are data: adding a byelaw is a YAML edit, not a code
change.

## Status

Scaffolding. Every module is an empty package with a docstring stating its
responsibility, and no business logic exists yet. What works today is
`docker compose up`: Postgres with `pgvector` enabled, plus a FastAPI
hello-world.

## Running it

```bash
cp .env.example .env      # optional; compose has working defaults
docker compose up --build
```

- API — <http://localhost:8000> → `{"message": "Hello, world", ...}`
- Docs — <http://localhost:8000/docs>
- Health — <http://localhost:8000/health>
- Postgres — `localhost:5432`, `floorplan` / `floorplan` / db `floorplan`

`pgvector` and `uuid-ossp` are created by `docker/initdb/01-extensions.sql` on
first initialisation of the volume. Vector storage is there for retrieval over
the standards corpus — a `parser`-side concern, still not in the generation
path.

Backend source is bind-mounted, so uvicorn hot-reloads on edit.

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

The frontend is not part of the compose stack yet — it's run directly during
development.

## Configuration

All settings load through `backend/app/config.py`; nothing else reads the
environment directly.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+psycopg://floorplan:floorplan@db:5432/floorplan` | Postgres connection |
| `KNOWLEDGE_BASE_PATH` | `/knowledge-base` | Rule-file root |
| `ANTHROPIC_API_KEY` | — | Requirement parsing only |
| `PARSER_MODEL` | `claude-sonnet-5` | Parser model id |
| `ENVIRONMENT` | `development` | Runtime environment |
