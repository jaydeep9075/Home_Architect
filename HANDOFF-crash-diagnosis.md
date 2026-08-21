# Handoff: OR-Tools heap-corruption crash — diagnosed & fixed

## TL;DR

The reported diagnosis was wrong on every point. It was **not** an access violation,
**not** in `_read_yaml`, **not** YAML-related, and **not** a pyyaml bug.

It was a **dangling pointer into OR-Tools' C++-owned `CpModelProto`**, caused by one
line of our own code: `app/solver/layout_solver.py:192`.

**Status: root cause found, fix applied, verified. Suite no longer crashes.**
239 tests now complete: **223 passed, 15 failed, 1 skipped** — the 15 failures are a
separate, pre-existing KB-fixture problem (see "Remaining work").

---

## 1. What actually crashed

| Reported | Actual |
|---|---|
| Access violation (`0xc0000005`) | **`0xc0000374` = STATUS_HEAP_CORRUPTION** (sometimes surfaces as `0xc0000005`) |
| In `_read_yaml` parsing YAML | Nowhere near YAML — top frame was SQLAlchemy, then `Garbage-collecting` |
| Only in the full suite (corruption carried over) | **Crashes standalone**, in a 15-line script with no pytest/FastAPI/SQLAlchemy |
| pyyaml < 6.0.2 bug | pyyaml is already **6.0.3**. Irrelevant. |

The GC frame and the SQLAlchemy frame are both **red herrings**. Heap corruption is
detected by the Windows allocator whenever it *next* touches the corrupted arena — that
is usually GC, because GC allocates and frees constantly. The crash site tells you
nothing about the crash cause.

### Isolation result (step 1 of the brief)

```
pytest ...test_impossible_requirement_is_422...[recorded]  -> PASSED
pytest ...test_impossible_requirement_is_422...[cp_sat]    -> 0xc0000374
```

Crashes **in isolation**, on the `cp_sat` parametrization only. So: not carried-over
corruption from an earlier test. It is self-inflicted, within this one test.

---

## 2. Root cause

`app/solver/layout_solver.py:191` (before the fix):

```python
def _var_upper_bound(var: cp_model.IntVar) -> int:
    domain = var.Proto().domain        # <-- the bug
    ...
```

Since **OR-Tools 9.12** the CP-SAT model lives in C++ behind pybind11
(`ortools.sat.python.cp_model_helper`). `IntVar.Proto()` does not return a copy — it
returns a **view onto the `CpModelProto` owned by the C++ model**.

Adding any variable afterwards makes that proto's `variables` repeated field
**reallocate**. The view we took is now pointing at freed memory. When that view object
is eventually deallocated — whenever the GC next runs, arbitrarily far away from
`_var_upper_bound` — it writes through the freed pointer and corrupts the heap.

### Minimal proof (no app code at all)

```python
from ortools.sat.python import cp_model
import gc
m = cp_model.CpModel()
vs = [m.NewIntVar(0, 10 + i, f"v{i}") for i in range(8)]

p = vs[0].Proto()                      # take a view
del p                                  # even deleting it does not save you

more = [m.NewIntVar(0, 100, f"w{i}") for i in range(200)]   # realloc
gc.collect()                           # -> Windows fatal exception: 0xc0000374
```

Verified against ortools 9.15.6755 / protobuf 6.33.6 / Python 3.11.9.
Removing only the `.Proto()` line makes it exit cleanly.

### Why *only* this one test

`_var_upper_bound` is reached exclusively via `_add_implicit_hallway`
(`layout_solver.py:795`), and `add_circulation_constraints` only calls that when the
spec contains **no** corridor/hall room:

```python
if not hallway_ids:
    hallway_ids = [_add_implicit_hallway(model, room_vars, requirement_spec)]
```

`IMPOSSIBLE_SPEC` is 4 bedrooms + store_room + 2 toilets — **no corridor**. Every other
solver test's spec includes a `corridor` room, so `_add_implicit_hallway` never runs and
`.Proto()` is never touched. That is the entire reason this looked like one weird
YAML-adjacent test rather than a general solver bug.

Bisection trail: `build_base_model` OK -> `add_minimum_size_constraints` OK ->
`add_circulation_constraints` **CRASH** -> `_add_implicit_hallway` **CRASH** ->
`_var_upper_bound` **CRASH** -> `var.Proto()` **CRASH**.

---

## 3. The fix (applied)

`app/solver/layout_solver.py` — read the bound through the **owned** `Domain` value
object instead of a proto view:

```python
def _var_upper_bound(var: cp_model.IntVar) -> int:
    """Upper bound of a CP-SAT variable's domain.

    Read through ``var.domain``, never ``var.Proto()``. Since OR-Tools 9.12 the
    model is held in C++ and ``IntVar.Proto()`` hands back a *view* onto the
    ``CpModelProto`` that owns it. Adding any variable afterwards reallocates
    that proto's repeated field, leaving the view dangling; freeing it -- which
    happens whenever the GC next runs, arbitrarily far from here -- writes
    through the freed pointer and corrupts the process heap (Windows
    ``0xc0000374``). ``var.domain`` returns an owned ``Domain`` value instead,
    so it stays valid however the model grows.
    """
    domain = var.domain
    if domain.is_empty():
        raise ValueError("Variable has no domain")
    return int(domain.max())
```

`var.domain` returns `ortools.util.python.sorted_interval_list.Domain`, a by-value
object with `.min()`, `.max()`, `.is_empty()`. Verified safe across model growth.

Note this also **deletes dead code**: the old `except TypeError` branch with its
`hasattr(domain, "max")` / `FlattenedIntervals()` fallbacks was unreachable defensive
scaffolding against an API shape that no longer exists.

A grep confirms `layout_solver.py:192` was the **only** `.Proto()` / `.proto` use
anywhere in `app/` or `tests/`, so there is no second instance of this bug.

### Verification

```
pytest "tests/test_api_end_to_end.py::test_impossible_requirement_is_422_and_is_not_logged_as_a_generation"
-> 2 passed in 0.59s          (was: 0xc0000374 fatal)

pytest -q   (full suite, clean process)
-> 15 failed, 223 passed, 1 skipped in 16.00s     = 239 tests, no fatal crash
```

---

## 4. Why a try/except was never going to work

Correct as stated in the brief, but for a sharper reason: there was nothing to catch
*and nothing wrong at the point you'd have wrapped*. `_read_yaml` was innocent. The
corruption was written earlier by a C++ destructor; the crash was the OS noticing, in an
unrelated part of execution, long after. Only removing the dangling view fixes it.

---

## 5. Remaining work for Copilot

### 5a. Remove the now-false CP-SAT guard  *(not yet done)*

`tests/test_api_end_to_end.py:78`:

```python
_CP_SAT_UNSAFE = sys.version_info >= (3, 14)
_CP_SAT_SKIP_REASON = (
    "OR-Tools CP-SAT 9.15 crashes natively on Python 3.14 in this environment; "
    "run the live-solver tests on Python 3.11"
)
```

This premise is **wrong** — the crash was never Python-version-specific; it reproduced
on 3.11.9. The earlier "Python 3.14" fix misattributed the same underlying bug. With
`_var_upper_bound` fixed, delete `_CP_SAT_UNSAFE` / `_CP_SAT_SKIP_REASON` and the two
`skipif` marks that use them (line ~1128 and line ~1203), then confirm the live-solver
tests pass unguarded.

Keeping the guard is actively harmful: it would silently skip real solver coverage on
any future interpreter.

### 5b. Fix the 15 failing tests — separate, pre-existing bug

These are **unrelated to the crash** and were simply never reached before, because the
suite died first. All 15 are KB fixture/validator mismatches, not solver failures:

- 10 x `app.kb.standards_loader.StandardsKBValidationError`
- 3 x `app.kb.vaastu_loader.VaastuKBValidationError` —
  all 9 message occurrences report `missing required field(s) ['forbidden_occupants']`
  in `brahmasthan_rules.yaml`
- 1 x plain `AssertionError`

Affected files: `test_api_end_to_end.py` (1), `test_layout_solver_integration.py` (4),
`test_solver_area_negotiation.py` (3), `test_solver_constraints.py` (1),
`test_solver_top_candidates.py` (3), `test_solver_vaastu_objective.py` (3).

The likely shape: the validators in `app/kb/vaastu_loader.py` and
`app/kb/standards_loader.py` require fields that the test fixture builders
(`tests/vaastu_fixtures.py`, `tests/standards_fixtures.py`) do not emit. Either the
fixture builders need updating to emit `forbidden_occupants` etc., or the validator's
required-field set drifted ahead of them. **Read the validator and the fixture builder
side by side before changing either** — do not "fix" it by loosening the validator; its
strictness is deliberate (a partially specified rule scores wrongly).

### 5c. `standards_loader.py` size audit — result: no action needed

Investigated as requested (step 4 of the brief). **It is not bloated with duplication.**

- 1268 lines, 71 defs, **zero duplicate class definitions**.
- The two apparently-duplicated names, `_check_coherence` (lines 259, 398) and
  `is_not_applicable` (lines 254, 518), are **methods on different classes**, not
  redefinitions. Legitimate.
- The file is large because it validates many distinct KB record types, each with its
  own coherence rules — not because the 3-tier fallback chain is duplicated.

Unrelated observation while auditing `app/`: several **docstring-only placeholder
modules** shadow their real implementations —
`export/dxf.py` (6 lines) vs `export/dxf_export.py` (120),
`export/pdf.py` (5) vs `export/pdf_export.py` (129),
`render/svg.py` (5) vs `render/svg_renderer.py` (544),
`scoring/vaastu.py` (9) vs `scoring/vaastu_scorer.py` (451),
`solver/model.py` (6) + `solver/generator.py` (6) vs `solver/models.py` (54) and
`solver/layout_solver.py` (1327).

These are empty stubs — harmless today, but a live import-the-wrong-module trap. Worth
deleting, but it is cleanup, not a bug, and out of scope for this crash.

---

## 6. Environment (confirmed)

```
Python      3.11.9         (venv: floorplan-backend-GtnQS9gO-py3.11)
ortools     9.15.6755
protobuf    6.33.6         (within ortools' >=6.33.1,<6.34 — no mismatch)
PyYAML      6.0.3          (already >= 6.0.2; step 3 of the brief was moot)
SQLAlchemy  2.0.52
numpy 2.4.6 / pandas 3.0.5 / shapely 2.1.2 / fastapi 0.115.14 / pydantic 2.13.4
```

Poetry is not on PATH; it lives at `backend/.venv311/Scripts/poetry.exe`.
Run tests as `./.venv311/Scripts/poetry.exe run pytest -q` from `backend/`.
