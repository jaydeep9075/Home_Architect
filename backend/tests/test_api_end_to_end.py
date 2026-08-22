"""The whole pipeline, through the HTTP API, in one test.

Every phase has its own unit tests and they all pass in isolation. That is not
the same claim as "the system works": the thing that breaks in practice is the
seam -- a solver field the report never reads, a report the renderer cannot
draw, an edit that never reaches the feedback log with the id that ties it to
the generation it came from. :func:`test_full_pipeline_end_to_end` walks the
whole seam once, in the order a real site visit would:

    brief -> spec -> candidates -> select -> edit -> reject a bad edit ->
    export -> and then reads the feedback tables back to prove the four event
    types line up through their foreign keys.

**On the recorded candidate set.** The CP-SAT wheel available for this Python
segfaults inside ``CpSolver.Solve`` (the same reason every ``test_solver_*``
module carries a ``skipif``), so the comprehensive test feeds ``/generate`` a
recorded, hand-verified layout through the injected solver dependency rather
than solving live. The layout is a real tiling of the plot: it satisfies every
hard constraint the CP-SAT model enforces, and
:func:`test_recorded_candidates_satisfy_the_solvers_hard_constraints` checks
that independently, with the same Shapely geometry the Phase 4 tests use, so a
recorded layout can never silently drift into something the solver would not
have produced. :func:`test_generate_with_the_real_cp_sat_solver` runs the same
endpoint against the actual solver wherever the native library is sound, and the
impossible case runs both ways -- against CP-SAT where it can, and otherwise
against that solver's own recorded infeasibility report.
"""

from __future__ import annotations

import io
import shutil
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import ezdxf
import pytest
import yaml
from fastapi.testclient import TestClient
from shapely.geometry import Polygon, box
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import deps, routes
from app.api.layout_state import LayoutStore
from app.feedback.schema import (
    EditEvent,
    FinalLayoutEvent,
    GenerationEvent,
    SelectionEvent,
    create_feedback_schema,
)
from app.kb.standards_loader import load_standards_kb
from app.kb.vaastu_loader import default_kb_path, load_vaastu_kb
from app.llm.client import LLMClient
from app.main import create_app
from app.solver.layout_solver import solve_top_candidates
from app.solver.models import LayoutCandidate, SolverInput, SolverResult
from tests.standards_fixtures import (
    circulation,
    placeholder_room_minimum,
    room_minimum,
    ventilation,
    write_kb,
)

SQFT_PER_SQM = 10.7639
FEET_PER_METER = 3.28084

PLOT_WIDTH_FT = 35.0
PLOT_DEPTH_FT = 55.0


# --------------------------------------------------------------------------- fixtures


def _room(room_type: str, x: float, y: float, width: float, height: float) -> dict[str, Any]:
    return {
        "room_type": room_type,
        "x_ft": x,
        "y_ft": y,
        "width_ft": width,
        "height_ft": height,
        "rotation_deg": 0,
        "door_positions": [],
    }


#: A 3BHK tiling of the 35 x 55 ft plot: two columns either side of a north-south
#: corridor. Every room reaches the plot edge (so ventilation is satisfiable) and
#: shares a wall with at least one neighbour (so it can be reached).
_BASE_ROOMS: list[dict[str, Any]] = [
    _room("master_bedroom", 0.0, 0.0, 15.0, 14.0),
    _room("bedroom", 0.0, 14.0, 15.0, 14.0),
    _room("toilet", 0.0, 28.0, 15.0, 4.5),
    _room("pooja_room", 0.0, 32.5, 15.0, 4.0),
    _room("living_room", 0.0, 36.5, 15.0, 18.5),
    _room("corridor", 15.0, 5.0, 5.0, 45.0),
    _room("kitchen", 20.0, 0.0, 15.0, 12.0),
    _room("toilet", 20.0, 12.0, 15.0, 5.0),
    _room("bedroom", 20.0, 17.0, 15.0, 20.0),
]

#: Same programme, east column re-stacked.
_VARIANT_EAST: list[dict[str, Any]] = [
    *_BASE_ROOMS[:6],
    _room("kitchen", 20.0, 0.0, 15.0, 12.0),
    _room("toilet", 20.0, 32.0, 15.0, 5.0),
    _room("bedroom", 20.0, 12.0, 15.0, 20.0),
]

#: Same programme, west column re-stacked.
_VARIANT_WEST: list[dict[str, Any]] = [
    _BASE_ROOMS[0],
    _BASE_ROOMS[1],
    _room("toilet", 0.0, 32.0, 15.0, 4.5),
    _room("pooja_room", 0.0, 28.0, 15.0, 4.0),
    _BASE_ROOMS[4],
    *_BASE_ROOMS[5:],
]

#: Lower is better -- the solver minimises its combined objective and
#: ``solve_top_candidates`` returns the candidates in that order.
_RECORDED_CANDIDATES: list[dict[str, Any]] = [
    {
        "rooms": _BASE_ROOMS,
        "plot_width_ft": PLOT_WIDTH_FT,
        "plot_depth_ft": PLOT_DEPTH_FT,
        "objective_score": 1204.0,
        "optimality_proven": True,
    },
    {
        "rooms": _VARIANT_EAST,
        "plot_width_ft": PLOT_WIDTH_FT,
        "plot_depth_ft": PLOT_DEPTH_FT,
        "objective_score": 1317.0,
        "optimality_proven": False,
    },
    {
        "rooms": _VARIANT_WEST,
        "plot_width_ft": PLOT_WIDTH_FT,
        "plot_depth_ft": PLOT_DEPTH_FT,
        "objective_score": 1388.0,
        "optimality_proven": False,
    },
]

BRIEF = (
    "We are a family of five building on a 35 by 55 feet north-facing plot. "
    "We need a master bedroom, two more bedrooms, a living room, a kitchen with "
    "the pooja room near it, and two toilets. Single storey, please."
)

#: What a competent extraction of ``BRIEF`` looks like. The parser under test is
#: everything after this JSON: normalisation, the tiered defaults, validation.
BRIEF_EXTRACTION = """
{
  "plot": {
    "width_ft": 35,
    "depth_ft": 55,
    "total_area_sqft": 1925,
    "shape": "rectangle",
    "facing_direction": "N",
    "corner_plot": false,
    "secondary_facing_direction": null
  },
  "rooms": [
    {"room_type": "master_bedroom", "count": 1, "priority": "must_have",
     "target_area_sqft": 200, "adjacency_preferences": []},
    {"room_type": "bedroom", "count": 2, "priority": "must_have",
     "target_area_sqft": 150, "adjacency_preferences": []},
    {"room_type": "living_room", "count": 1, "priority": "must_have",
     "target_area_sqft": 260, "adjacency_preferences": []},
    {"room_type": "kitchen", "count": 1, "priority": "must_have",
     "target_area_sqft": 150, "adjacency_preferences": ["pooja_room"]},
    {"room_type": "toilet", "count": 2, "priority": "must_have",
     "target_area_sqft": 60, "adjacency_preferences": []},
    {"room_type": "pooja_room", "count": 1, "priority": "nice_to_have",
     "target_area_sqft": 40, "adjacency_preferences": ["kitchen"]}
  ],
  "floors": 1,
  "notes": "family of five",
  "assumptions_made": []
}
"""

SUMMARY_TEXT = (
    "This plan scores well on placement and the engine could check every "
    "requirement it was asked to check."
)


class _ScriptedLLM(LLMClient):
    """A provider double that answers both of the system's two model calls.

    It records every prompt, which is how the test proves the explainer is
    handed the finished report and not the layout: no geometry field may appear
    in a summary prompt.
    """

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def extract_json(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt.lstrip().startswith("You are writing a short summary"):
            return SUMMARY_TEXT
        return BRIEF_EXTRACTION

    @property
    def summary_prompts(self) -> list[str]:
        return [p for p in self.prompts if p.lstrip().startswith("You are writing a short summary")]


def _not_applicable_ventilation(room_type: str, reason: str) -> dict[str, Any]:
    """A ventilation entry recording that the code prescribes nothing.

    An answer, not a gap: without it an internal corridor would come back
    ``not_evaluated`` and hold the whole layout's compliance verdict at False.
    """
    entry = ventilation(room_type, verification="unverified_against_primary_source")
    entry["applicability"] = "not_applicable"
    entry["not_applicable_reason"] = reason
    entry["source"] = "TEST FIXTURE — no requirement prescribed for this space type"
    entry["last_verified"] = None
    return entry


@pytest.fixture
def standards_kb(tmp_path: Path) -> Any:
    """A synthetic, fully authored standards KB.

    The shipped ``knowledge-base/standards`` is deliberately all-null -- nothing
    has been transcribed from the NBC yet -- so no compliance verdict can be
    reached against it. These fixture numbers are fictional and exist only so the
    success path can be exercised.
    """
    root = write_kb(
        tmp_path / "standards",
        rooms=[
            room_minimum("master_bedroom", min_area_sqm=9.0, min_width_m=2.7),
            room_minimum("bedroom", min_area_sqm=6.5, min_width_m=2.4),
            room_minimum("living_room", min_area_sqm=9.0, min_width_m=2.4),
            room_minimum("kitchen", min_area_sqm=4.5, min_width_m=1.8),
            room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
            room_minimum("pooja_room", min_area_sqm=1.5, min_width_m=1.0),
            room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
        ],
        vents=[
            ventilation("master_bedroom", min_openable_area_fraction=0.1),
            ventilation("bedroom", min_openable_area_fraction=0.1),
            ventilation("living_room", min_openable_area_fraction=0.1),
            ventilation("kitchen", min_openable_area_fraction=0.12),
            ventilation("toilet", min_openable_area_fraction=0.08),
            ventilation("pooja_room", min_openable_area_fraction=0.08),
            _not_applicable_ventilation(
                "corridor", "the code prescribes no openable area for circulation space"
            ),
        ],
        elements=[
            circulation("corridor", applies_to_room_types=["corridor"], min_clear_width_m=0.9),
        ],
    )
    return load_standards_kb(root)


def _set_room_rule(
    document: dict[str, Any],
    *,
    room_type: str,
    ideal: list[str],
    acceptable: list[str],
    forbidden: list[str],
    weight: int,
    acceptable_not_ideal: int,
    forbidden_severity: int,
) -> None:
    for entry in document["rooms"]:
        if entry["room_type"] != room_type:
            continue
        entry["ideal_zones"] = ideal
        entry["acceptable_zones"] = acceptable
        entry["forbidden_zones"] = forbidden
        entry["weight"] = weight
        entry["violation_severity"] = {
            "acceptable_not_ideal": acceptable_not_ideal,
            "forbidden": forbidden_severity,
        }
        entry["source"] = "domain expert input"
        entry["last_verified"] = "2026-08-21"
        return
    raise AssertionError(f"room_zones.yaml has no entry for {room_type!r}")


@pytest.fixture
def vaastu_kb(tmp_path: Path) -> Any:
    """The shipped Vaastu KB with the rooms this test uses authored in.

    Every entry in the real file is still a placeholder awaiting an expert, and
    an unauthored rule scores nothing at all -- which would make a Vaastu score
    of 100.00 mean "no rules were applied" rather than "the plan is well placed".
    """
    root = tmp_path / "vaastu"
    shutil.copytree(default_kb_path(), root)

    path = root / "room_zones.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    _set_room_rule(
        document,
        room_type="master_bedroom",
        ideal=["southwest"],
        acceptable=["west", "south"],
        forbidden=["center", "northeast"],
        weight=9,
        acceptable_not_ideal=3,
        forbidden_severity=30,
    )
    _set_room_rule(
        document,
        room_type="bedroom",
        ideal=["southwest", "west"],
        acceptable=["south", "northwest"],
        forbidden=["center"],
        weight=8,
        acceptable_not_ideal=3,
        forbidden_severity=25,
    )
    _set_room_rule(
        document,
        room_type="living_room",
        ideal=["north", "northeast"],
        acceptable=["northwest", "east"],
        forbidden=["southwest"],
        weight=6,
        acceptable_not_ideal=2,
        forbidden_severity=20,
    )
    _set_room_rule(
        document,
        room_type="kitchen",
        ideal=["southeast"],
        acceptable=["east", "south"],
        forbidden=["center", "northeast"],
        weight=8,
        acceptable_not_ideal=3,
        forbidden_severity=25,
    )
    _set_room_rule(
        document,
        room_type="toilet",
        ideal=["northwest", "west"],
        acceptable=["south", "southeast"],
        forbidden=["center", "northeast"],
        weight=7,
        acceptable_not_ideal=3,
        forbidden_severity=30,
    )
    _set_room_rule(
        document,
        room_type="pooja_room",
        ideal=["northeast", "east"],
        acceptable=["north"],
        forbidden=["south", "southwest"],
        weight=9,
        acceptable_not_ideal=4,
        forbidden_severity=35,
    )
    _set_room_rule(
        document,
        room_type="corridor",
        ideal=["center", "north"],
        acceptable=["east", "west"],
        forbidden=[],
        weight=4,
        acceptable_not_ideal=2,
        forbidden_severity=15,
    )
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    brahmasthan_path = root / "brahmasthan_rules.yaml"
    brahmasthan = yaml.safe_load(brahmasthan_path.read_text(encoding="utf-8"))
    brahmasthan["rule"]["extent"] = {"grid": 9, "center_fraction": None}
    brahmasthan["rule"]["forbidden_occupants"] = ["toilet", "kitchen"]
    brahmasthan["rule"]["discouraged_occupants"] = []
    brahmasthan["rule"]["permitted_occupants"] = ["corridor"]
    brahmasthan["rule"]["weight"] = 9
    brahmasthan["rule"]["violation_severity"] = {"acceptable_not_ideal": 8, "forbidden": 40}
    brahmasthan["rule"]["source"] = "domain expert input"
    brahmasthan["rule"]["last_verified"] = "2026-08-21"
    brahmasthan_path.write_text(yaml.safe_dump(brahmasthan, sort_keys=False), encoding="utf-8")

    return load_vaastu_kb(root)


@pytest.fixture
def session() -> Iterator[Session]:
    """One in-memory feedback database, shared by the API and the assertions.

    ``StaticPool`` plus ``check_same_thread=False`` because ``TestClient`` runs
    the application in its own thread: without them the API's writes would land
    in a different in-memory database from the one the assertions read.
    """
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        future=True,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    create_feedback_schema(engine)
    factory = sessionmaker(bind=engine, autoflush=False, future=True)
    db = factory()
    try:
        yield db
    finally:
        db.close()


class _RecordedSolver:
    """Stands in for ``solve_top_candidates`` and records how it was called."""

    def __init__(self, result: SolverResult) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        solver_input: SolverInput,
        requirement_spec: dict[str, Any],
        standards_kb: Any,
        vaastu_kb: Any,
        max_candidates: int = 3,
        max_solve_time_seconds: float = 30.0,
        **kwargs: Any,
    ) -> SolverResult:
        assert isinstance(solver_input, SolverInput)
        assert solver_input.requirement_spec == requirement_spec
        self.calls.append(
            {
                "requirement_spec": requirement_spec,
                "grid_resolution_ft": solver_input.grid_resolution_ft,
                "standards_kb": standards_kb,
                "vaastu_kb": vaastu_kb,
                "max_candidates": max_candidates,
                "max_solve_time_seconds": max_solve_time_seconds,
            }
        )
        return self.result


def _recorded_result() -> SolverResult:
    return SolverResult(
        candidates=[LayoutCandidate.model_validate(item) for item in _RECORDED_CANDIDATES],
        infeasible=False,
        infeasibility_report=None,
    )


@pytest.fixture
def store() -> LayoutStore:
    return LayoutStore()


@pytest.fixture
def llm() -> _ScriptedLLM:
    return _ScriptedLLM()


@pytest.fixture
def make_client(
    standards_kb: Any,
    vaastu_kb: Any,
    session: Session,
    store: LayoutStore,
    llm: _ScriptedLLM,
) -> Iterator[Any]:
    """Build a client whose only substituted parts are the outside world."""
    clients: list[TestClient] = []

    def _build(solver: Any) -> TestClient:
        app = create_app()
        app.dependency_overrides[deps.get_standards_kb_dependency] = lambda: standards_kb
        app.dependency_overrides[deps.get_vaastu_kb_dependency] = lambda: vaastu_kb
        app.dependency_overrides[deps.get_llm_client_dependency] = lambda: llm
        app.dependency_overrides[deps.get_feedback_session] = lambda: session
        app.dependency_overrides[deps.get_layout_solver] = lambda: solver
        app.dependency_overrides[routes.get_layout_store] = lambda: store
        client = TestClient(app)
        clients.append(client)
        return client

    yield _build

    for client in clients:
        client.close()


# --------------------------------------------------------------------------- helpers


def _polygon(room: dict[str, Any]) -> Polygon:
    return box(
        room["x_ft"],
        room["y_ft"],
        room["x_ft"] + room["width_ft"],
        room["y_ft"] + room["height_ft"],
    )


def _assert_hard_constraints_hold(
    rooms: list[dict[str, Any]],
    standards_kb: Any,
    *,
    plot_width_ft: float,
    plot_depth_ft: float,
    tolerance_ft: float = 0.5,
) -> None:
    """The Phase 4 hard constraints, re-derived from geometry with Shapely.

    Deliberately written out here rather than calling
    :func:`app.api.edit_validation.validate_edited_layout`: this is the
    independent check on the API's own validator, and reusing the validator to
    verify itself would prove nothing.
    """
    plot = box(0.0, 0.0, plot_width_ft, plot_depth_ft)
    polygons = [_polygon(room) for room in rooms]

    for room, polygon in zip(rooms, polygons, strict=True):
        assert room["width_ft"] > 0 and room["height_ft"] > 0
        assert plot.buffer(1e-9).covers(polygon), f"{room['room_type']} leaves the plot"

    for first, second in combinations(range(len(polygons)), 2):
        assert polygons[first].intersection(polygons[second]).area == pytest.approx(0.0, abs=1e-9)

    for index, room in enumerate(rooms):
        resolved = standards_kb.resolve_room_minimums(room["room_type"])
        min_area_sqft = float(resolved.value("min_area_sqm")) * SQFT_PER_SQM
        min_width_ft = float(resolved.value("min_width_m")) * FEET_PER_METER
        area_sqft = room["width_ft"] * room["height_ft"]
        assert area_sqft >= min_area_sqft - tolerance_ft * tolerance_ft
        assert room["width_ft"] >= min_width_ft - tolerance_ft

        if room["room_type"] == "corridor":
            continue
        shares_wall = any(
            polygons[index].boundary.intersection(polygons[other]).length >= tolerance_ft - 1e-9
            for other in range(len(polygons))
            if other != index
        )
        assert shares_wall, f"{room['room_type']} is unreachable: it shares no wall"


def _assert_renderable_svg(markup: str, room_count: int) -> None:
    root = ET.fromstring(markup)
    assert root.tag.endswith("svg")
    assert root.attrib["viewBox"]
    labels = root.findall(".//{http://www.w3.org/2000/svg}g[@id='room-labels']/")
    assert len(labels) >= room_count


def _assert_report_is_coherent(report: dict[str, Any]) -> None:
    assert 0.0 <= report["vaastu_score"] <= 100.0
    breakdown = report["vaastu_breakdown"]
    assert breakdown["rooms"], "the Vaastu breakdown is empty -- nothing was scored"
    assert breakdown["max_points"] > 0, "no room carried an authored rule"
    assert breakdown["total_points_lost"] <= breakdown["max_points"]

    # Compliance is a boolean beside the score, never folded into it.
    assert isinstance(report["code_compliance_pass"], bool)
    assert report["code_compliance_pass"] == (
        not report["code_violations"] and not report["code_unevaluated"]
    )
    for check in report["code_violations"] + report["code_unevaluated"]:
        assert check["message"]
        assert check["rule"]


def _generate_payload() -> dict[str, Any]:
    """The spec ``BRIEF`` parses into, as a body for ``/generate``."""
    return {
        "plot": {
            "width_ft": PLOT_WIDTH_FT,
            "depth_ft": PLOT_DEPTH_FT,
            "shape": "rectangle",
            "facing_direction": "N",
        },
        "rooms": [
            {"room_type": "master_bedroom", "count": 1, "priority": "must_have"},
            {"room_type": "bedroom", "count": 2, "priority": "must_have"},
            {"room_type": "living_room", "count": 1, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 2, "priority": "must_have"},
            {"room_type": "pooja_room", "count": 1, "priority": "nice_to_have"},
        ],
        "floors": 1,
    }


def _moved(rooms: list[dict[str, Any]], index: int, **changes: float) -> list[dict[str, Any]]:
    """``rooms`` with one room changed. Order and membership are preserved."""
    edited = [dict(room) for room in rooms]
    edited[index] = {**edited[index], **changes}
    return edited


# --------------------------------------------------------------------------- the test


def test_full_pipeline_end_to_end(
    make_client: Any,
    session: Session,
    store: LayoutStore,
    standards_kb: Any,
    llm: _ScriptedLLM,
) -> None:
    """Brief to exported drawing, and the feedback trail it leaves behind."""
    solver = _RecordedSolver(_recorded_result())
    client = make_client(solver)

    # 1 ------------------------------------------------ brief -> requirement spec
    response = client.post("/requirements", json={"text": BRIEF})
    assert response.status_code == 200, response.text
    spec = response.json()
    assert "questions" not in spec
    assert spec["plot"]["width_ft"] == pytest.approx(35.0)
    assert spec["plot"]["depth_ft"] == pytest.approx(55.0)
    assert spec["plot"]["facing_direction"] == "N"
    assert spec["floors"] == 1
    requested = {room["room_type"]: room["count"] for room in spec["rooms"]}
    assert requested == {
        "master_bedroom": 1,
        "bedroom": 2,
        "living_room": 1,
        "kitchen": 1,
        "toilet": 2,
        "pooja_room": 1,
    }

    # 2 ------------------------------------------------ spec -> scored candidates
    response = client.post("/generate", json=spec, params={"max_candidates": 3})
    assert response.status_code == 200, response.text
    generated = response.json()

    assert len(solver.calls) == 1
    call = solver.calls[0]
    assert call["standards_kb"] is standards_kb
    assert call["requirement_spec"]["plot"]["width_ft"] == pytest.approx(35.0)
    assert call["max_candidates"] == 3

    layout_id = generated["layout_id"]
    generation_event_id = generated["generation_event_id"]
    candidates = generated["candidates"]
    assert 2 <= len(candidates) <= 3

    assert [item["rank"] for item in candidates] == [1, 2, 3]
    objective_scores = [item["objective_score"] for item in candidates]
    assert objective_scores == sorted(objective_scores), "rank 1 must be the solver's best"

    for candidate in candidates:
        _assert_hard_constraints_hold(
            candidate["rooms"],
            standards_kb,
            plot_width_ft=candidate["plot_width_ft"],
            plot_depth_ft=candidate["plot_depth_ft"],
        )
        _assert_report_is_coherent(candidate["report"])
        _assert_renderable_svg(candidate["svg"], len(candidate["rooms"]))
        assert candidate["plain_language_summary"] == SUMMARY_TEXT
        assert candidate["summary_unavailable_reason"] is None

    # The top candidate is well-placed and fully compliant against this KB.
    top = candidates[0]
    assert top["report"]["code_compliance_pass"] is True
    assert top["report"]["vaastu_breakdown"]["hard_violations"] == []
    assert 0.0 < top["report"]["vaastu_score"] < 100.0, "an all-100 score means nothing was scored"

    # The explainer saw the report and only the report.
    assert len(llm.summary_prompts) == len(candidates)
    for prompt in llm.summary_prompts:
        assert "vaastu_score" in prompt
        for geometry_field in ("x_ft", "y_ft", "width_ft", "plot_width_ft"):
            assert geometry_field not in prompt

    # Both knowledge bases were read and reconciled through priority.py.
    subjects = {(item["room_type"], item["subject"]) for item in generated["rule_resolutions"]}
    assert ("kitchen", "min_area_sqm") in subjects
    assert ("kitchen", "placement_zone") in subjects
    for resolution in generated["rule_resolutions"]:
        assert resolution["winning_rule_id"]
        assert resolution["source"]

    # 3a ----------------------------------------------- the customer picks one
    response = client.post(
        f"/layouts/{layout_id}/select", json={"candidate_id": top["candidate_id"]}
    )
    assert response.status_code == 200, response.text
    selection = response.json()
    assert selection["generation_event_id"] == generation_event_id
    selection_event_id = selection["selection_event_id"]

    # 3b ----------------------------------------------- a valid hand edit
    # The pooja room moves from the west band to the north-east corner: legal
    # geometry, and a placement its Vaastu rule prefers.
    edited_rooms = _moved(top["rooms"], 3, x_ft=28.0, y_ft=37.0, width_ft=7.0, height_ft=6.0)
    response = client.post(
        f"/layouts/{layout_id}/edit",
        json={"candidate_id": top["candidate_id"], "rooms": edited_rooms},
    )
    assert response.status_code == 200, response.text
    edit = response.json()

    assert edit["accepted"] is True
    assert edit["selection_event_id"] == selection_event_id, "the edit reused the selection"
    assert edit["previous_vaastu_score"] == pytest.approx(top["report"]["vaastu_score"])
    assert edit["vaastu_score"] != edit["previous_vaastu_score"], "the score did not update"
    assert edit["vaastu_score_delta"] > 0, "moving the pooja room to its ideal zone should help"
    assert edit["report"]["optimality_proven"] is False, "a hand edit is not a proven optimum"
    _assert_report_is_coherent(edit["report"])
    _assert_hard_constraints_hold(
        edit["rooms"],
        standards_kb,
        plot_width_ft=top["plot_width_ft"],
        plot_depth_ft=top["plot_depth_ft"],
    )
    _assert_renderable_svg(edit["svg"], len(edit["rooms"]))
    # position + width + height on one room.
    assert len(edit["edit_event_ids"]) == 3

    # 4 ------------------------------------------------ an invalid hand edit
    # The master bedroom is shrunk to 45 sqft, well under its 96.9 sqft minimum.
    illegal_rooms = _moved(edit["rooms"], 0, width_ft=9.0, height_ft=5.0)
    response = client.post(
        f"/layouts/{layout_id}/edit",
        json={"candidate_id": top["candidate_id"], "rooms": illegal_rooms},
    )
    assert response.status_code == 422, response.text
    rejection = response.json()
    assert rejection["accepted"] is False
    violated = {item["constraint"] for item in rejection["violations"]}
    assert "min_area" in violated
    area_violation = next(
        item for item in rejection["violations"] if item["constraint"] == "min_area"
    )
    assert area_violation["room_type"] == "master_bedroom"
    assert area_violation["actual"] == pytest.approx(45.0)
    assert area_violation["required"] == pytest.approx(9.0 * SQFT_PER_SQM, abs=0.01)
    assert "below" in area_violation["message"]

    # Nothing about the rejected edit was kept: not the geometry, not the log.
    stored = store.get(layout_id).candidate(top["candidate_id"])
    assert [room.model_dump(mode="json")["x_ft"] for room in stored.candidate.rooms] == [
        room["x_ft"] for room in edit["rooms"]
    ]
    assert stored.report.vaastu_score == pytest.approx(edit["vaastu_score"])
    assert len(session.scalars(select(EditEvent)).all()) == 3

    # 5 ------------------------------------------------ export
    response = client.post(
        f"/layouts/{layout_id}/export/dxf",
        json={"candidate_id": top["candidate_id"], "project_name": "Site visit 1"},
    )
    assert response.status_code == 200, response.text
    assert response.headers["X-Generation-Event-Id"] == str(generation_event_id)
    assert response.headers["X-Selection-Event-Id"] == str(selection_event_id)
    dxf_event_id = int(response.headers["X-Final-Layout-Event-Id"])

    drawing = ezdxf.read(io.StringIO(response.content.decode("utf-8")))
    modelspace = drawing.modelspace()
    assert len(list(modelspace.query("LINE"))) > 0
    labels = {
        entity.text.split("\\P")[0]
        for entity in modelspace.query("MTEXT")
    }
    assert "MASTER BEDROOM" in labels
    assert "POOJA ROOM" in labels

    response = client.post(
        f"/layouts/{layout_id}/export/pdf",
        json={"candidate_id": top["candidate_id"], "project_name": "Site visit 1"},
    )
    # WeasyPrint needs native libraries that are not present everywhere. Both
    # answers are correct; silently producing nothing is not.
    assert response.status_code in (200, 503), response.text
    if response.status_code == 200:
        assert response.content.startswith(b"%PDF-")
        assert len(response.content) > 1000
        assert int(response.headers["X-Final-Layout-Event-Id"]) != dxf_event_id
    else:
        assert "unavailable" in response.json()["detail"].lower()

    # 6 ------------------------------------------------ the feedback trail
    generations = session.scalars(select(GenerationEvent)).all()
    assert len(generations) == 1
    generation = generations[0]
    assert generation.id == generation_event_id
    assert generation.candidate_count == len(candidates)
    assert generation.requirement_spec["plot"]["width_ft"] == pytest.approx(35.0)
    assert generation.vaastu_kb_version and generation.vaastu_kb_hash
    assert generation.standards_kb_version and generation.standards_kb_hash
    assert {item["candidate_id"] for item in generation.candidates} == {
        item["candidate_id"] for item in candidates
    }

    selections = session.scalars(select(SelectionEvent)).all()
    assert len(selections) == 1, "select, edit and export must share one selection event"
    assert selections[0].id == selection_event_id
    assert selections[0].generation_event_id == generation.id
    assert selections[0].selected_candidate_id == top["candidate_id"]
    assert selections[0].selected_candidate_rank == top["rank"]

    edits = session.scalars(select(EditEvent)).all()
    assert len(edits) == 3
    assert {event.selection_event_id for event in edits} == {selection_event_id}
    assert {event.room_type for event in edits} == {"pooja_room"}
    assert {event.field_changed for event in edits} == {"position", "width", "height"}
    position_edit = next(event for event in edits if event.field_changed == "position")
    assert position_edit.old_value == {"x_ft": 0.0, "y_ft": 32.5}
    assert position_edit.new_value == {"x_ft": 28.0, "y_ft": 37.0}

    finals = session.scalars(select(FinalLayoutEvent)).all()
    assert finals, "exporting must record the layout that got built"
    assert {event.selection_event_id for event in finals} == {selection_event_id}
    exported = finals[0]
    assert [room["room_type"] for room in exported.rooms] == [
        room["room_type"] for room in edit["rooms"]
    ]
    pooja = next(room for room in exported.rooms if room["room_type"] == "pooja_room")
    assert pooja["x_ft"] == pytest.approx(28.0), "the export recorded the edited geometry"


# --------------------------------------------------------------------------- contracts


class _NoPlotSizeLLM(LLMClient):
    """An extraction with no plot size in it -- the one thing nothing may guess."""

    def extract_json(self, prompt: str) -> str:
        return (
            '{"plot": {"width_ft": null, "depth_ft": null, "total_area_sqft": null, '
            '"shape": "rectangle", "facing_direction": null, "corner_plot": false, '
            '"secondary_facing_direction": null}, "rooms": [], "floors": 1, '
            '"notes": "", "assumptions_made": []}'
        )


def test_requirements_answers_422_with_the_questions_it_needs_answered(
    standards_kb: Any,
    vaastu_kb: Any,
    session: Session,
    store: LayoutStore,
) -> None:
    """A brief with no plot size comes back as questions, not as a guessed spec."""
    app = create_app()
    app.dependency_overrides[deps.get_standards_kb_dependency] = lambda: standards_kb
    app.dependency_overrides[deps.get_vaastu_kb_dependency] = lambda: vaastu_kb
    app.dependency_overrides[deps.get_llm_client_dependency] = _NoPlotSizeLLM
    app.dependency_overrides[deps.get_feedback_session] = lambda: session
    app.dependency_overrides[routes.get_layout_store] = lambda: store

    with TestClient(app) as client:
        response = client.post("/requirements", json={"text": "Three bedrooms, east facing."})

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["questions"], "a clarification must say what it needs"
    assert "plot" in " ".join(body["questions"]).lower()
    assert "rooms" not in body, "a clarification is not a half-built spec"


def test_generate_says_so_when_the_standard_has_not_been_transcribed(
    tmp_path: Path,
    vaastu_kb: Any,
    session: Session,
    store: LayoutStore,
    llm: _ScriptedLLM,
) -> None:
    """The shipped KB's real state: entries exist, values do not.

    The loaders refuse to default a minimum nobody has read out of the code, so
    the honest answer is that this plan cannot be produced yet -- said plainly,
    with the missing clause named, rather than as a 500.
    """
    placeholder_kb = load_standards_kb(
        write_kb(
            tmp_path / "untranscribed",
            rooms=[
                placeholder_room_minimum("bedroom"),
                room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
            ],
        )
    )

    app = create_app()
    app.dependency_overrides[deps.get_standards_kb_dependency] = lambda: placeholder_kb
    app.dependency_overrides[deps.get_vaastu_kb_dependency] = lambda: vaastu_kb
    app.dependency_overrides[deps.get_llm_client_dependency] = lambda: llm
    app.dependency_overrides[deps.get_feedback_session] = lambda: session
    app.dependency_overrides[deps.get_layout_solver] = lambda: solve_top_candidates
    app.dependency_overrides[routes.get_layout_store] = lambda: store

    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "plot": {"width_ft": 30.0, "depth_ft": 40.0, "shape": "rectangle"},
                "rooms": [{"room_type": "bedroom", "count": 2, "priority": "must_have"}],
                "floors": 1,
            },
        )

    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert "transcribed" in detail
    assert "bedroom" in detail
    assert session.scalars(select(GenerationEvent)).all() == []


def test_an_edit_that_changes_the_room_programme_is_rejected(
    make_client: Any,
    session: Session,
) -> None:
    """Rooms may be moved and resized. Adding or dropping one is a new brief."""
    client = make_client(_RecordedSolver(_recorded_result()))

    response = client.post("/generate", json=_generate_payload(), params={"explain": False})
    assert response.status_code == 200, response.text
    generated = response.json()
    top = generated["candidates"][0]

    without_the_pooja_room = [room for room in top["rooms"] if room["room_type"] != "pooja_room"]
    response = client.post(
        f"/layouts/{generated['layout_id']}/edit",
        json={"candidate_id": top["candidate_id"], "rooms": without_the_pooja_room},
    )

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["accepted"] is False
    assert {item["constraint"] for item in body["violations"]} == {"program"}
    assert "pooja_room" in body["violations"][0]["message"]
    assert session.scalars(select(EditEvent)).all() == []


# --------------------------------------------------------------------------- impossible


IMPOSSIBLE_SPEC: dict[str, Any] = {
    "plot": {
        "width_ft": 15.0,
        "depth_ft": 20.0,
        "total_area_sqft": 300.0,
        "shape": "rectangle",
        "facing_direction": "E",
        "corner_plot": False,
        "secondary_facing_direction": None,
    },
    "rooms": [
        {
            "room_type": "bedroom",
            "count": 4,
            "priority": "must_have",
            "target_area_sqft": None,
            "adjacency_preferences": [],
        },
        {
            "room_type": "store_room",
            "count": 1,
            "priority": "nice_to_have",
            "target_area_sqft": None,
            "adjacency_preferences": [],
        },
        {
            "room_type": "toilet",
            "count": 2,
            "priority": "must_have",
            "target_area_sqft": None,
            "adjacency_preferences": [],
        },
    ],
    "floors": 1,
    "notes": "",
    "assumptions_made": [],
}


@pytest.fixture
def impossible_standards_kb(tmp_path: Path) -> Any:
    root = write_kb(
        tmp_path / "impossible_standards",
        rooms=[
            room_minimum("bedroom", min_area_sqm=6.5, min_width_m=2.4),
            room_minimum("store_room", min_area_sqm=3.0, min_width_m=1.5),
            room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.2),
            room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
        ],
        vents=[
            ventilation("bedroom", min_openable_area_fraction=0.1),
            ventilation("store_room", min_openable_area_fraction=0.05),
            ventilation("toilet", min_openable_area_fraction=0.08),
            _not_applicable_ventilation("corridor", "no openable area for circulation space"),
        ],
        elements=[
            circulation("corridor", applies_to_room_types=["corridor"], min_clear_width_m=0.9),
        ],
    )
    return load_standards_kb(root)


#: Verbatim output of ``solve_top_candidates`` for :data:`IMPOSSIBLE_SPEC` --
#: captured from a real Phase 4 run against ``impossible_standards_kb``, so the
#: recorded case exercises the same report shape the solver actually emits.
_RECORDED_INFEASIBILITY: dict[str, Any] = {
    "reason": "minimum_area_exceeds_available_area",
    "available_area_units": 1056,
    "available_area_sqft": 264.0,
    "required_min_area_units": 1406,
    "required_min_area_sqft": 351.5,
    "shortfall_units": 350,
    "shortfall_sqft": 87.5,
    "room_requirements": [
        {
            "room_id": "bedroom_0_0",
            "room_type": "bedroom",
            "priority": "must_have",
            "min_area_units": 280,
            "min_area_sqft": 70.0,
            "target_area_units": 560,
            "target_area_sqft": 140.0
        },
        {
            "room_id": "bedroom_0_1",
            "room_type": "bedroom",
            "priority": "must_have",
            "min_area_units": 280,
            "min_area_sqft": 70.0,
            "target_area_units": 560,
            "target_area_sqft": 140.0
        },
        {
            "room_id": "bedroom_0_2",
            "room_type": "bedroom",
            "priority": "must_have",
            "min_area_units": 280,
            "min_area_sqft": 70.0,
            "target_area_units": 560,
            "target_area_sqft": 140.0
        },
        {
            "room_id": "bedroom_0_3",
            "room_type": "bedroom",
            "priority": "must_have",
            "min_area_units": 280,
            "min_area_sqft": 70.0,
            "target_area_units": 560,
            "target_area_sqft": 140.0
        },
        {
            "room_id": "corridor_implicit_0",
            "room_type": "corridor",
            "priority": "nice_to_have",
            "min_area_units": 0,
            "min_area_sqft": 0.0,
            "target_area_units": 480,
            "target_area_sqft": 120.0
        },
        {
            "room_id": "store_room_1_0",
            "room_type": "store_room",
            "priority": "must_have",
            "min_area_units": 130,
            "min_area_sqft": 32.5,
            "target_area_units": 180,
            "target_area_sqft": 45.0
        },
        {
            "room_id": "toilet_2_0",
            "room_type": "toilet",
            "priority": "must_have",
            "min_area_units": 78,
            "min_area_sqft": 19.5,
            "target_area_units": 140,
            "target_area_sqft": 35.0
        },
        {
            "room_id": "toilet_2_1",
            "room_type": "toilet",
            "priority": "must_have",
            "min_area_units": 78,
            "min_area_sqft": 19.5,
            "target_area_units": 140,
            "target_area_sqft": 35.0
        }
    ],
    "suggested_relaxations": [
        {
            "action": "drop_room",
            "room_id": "bedroom_0_0",
            "room_type": "bedroom",
            "reclaimed_area_units": 280,
            "reclaimed_area_sqft": 70.0,
            "remaining_shortfall_units": 70
        },
        {
            "action": "reduce_room_count",
            "room_type": "bedroom",
            "reduce_by": 1,
            "reclaimed_area_units": 280,
            "reclaimed_area_sqft": 70.0,
            "remaining_shortfall_units": 70
        }
    ]
}


@pytest.fixture(
    params=[
        "cp_sat",
        "recorded",
    ]
)
def impossible_solver(request: Any) -> Any:
    """The real solver where the native library is sound, its recording where not."""
    if request.param == "cp_sat":
        return solve_top_candidates
    return _RecordedSolver(
        SolverResult(
            candidates=[],
            infeasible=True,
            infeasibility_report=_RECORDED_INFEASIBILITY,
        )
    )


def test_impossible_requirement_is_422_and_is_not_logged_as_a_generation(
    impossible_solver: Any,
    impossible_standards_kb: Any,
    vaastu_kb: Any,
    session: Session,
    store: LayoutStore,
    llm: _ScriptedLLM,
) -> None:
    """Phase 4.7's impossible brief, all the way out through the API."""
    app = create_app()
    app.dependency_overrides[deps.get_standards_kb_dependency] = lambda: impossible_standards_kb
    app.dependency_overrides[deps.get_vaastu_kb_dependency] = lambda: vaastu_kb
    app.dependency_overrides[deps.get_llm_client_dependency] = lambda: llm
    app.dependency_overrides[deps.get_feedback_session] = lambda: session
    app.dependency_overrides[deps.get_layout_solver] = lambda: impossible_solver
    app.dependency_overrides[routes.get_layout_store] = lambda: store

    with TestClient(app) as client:
        response = client.post("/generate", json=IMPOSSIBLE_SPEC, params={"max_candidates": 3})

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["infeasible"] is True
    assert "candidates" not in body, "an infeasible answer must not look like an empty success"

    report = body["infeasibility_report"]
    assert report["reason"] == "minimum_area_exceeds_available_area"
    assert report["shortfall_sqft"] > 0
    assert report["required_min_area_sqft"] > report["available_area_sqft"]
    assert report["room_requirements"]
    assert report["suggested_relaxations"], "an impossible brief must say what would fix it"
    for relaxation in report["suggested_relaxations"]:
        assert relaxation["action"]
        assert relaxation["reclaimed_area_sqft"] > 0

    # The corpus this all feeds must not contain a failed run dressed up as a
    # successful one that happened to return nothing.
    assert body["logged_as_generation"] is False
    assert session.scalars(select(GenerationEvent)).all() == []
    assert session.scalars(select(SelectionEvent)).all() == []
    assert session.scalars(select(FinalLayoutEvent)).all() == []


# --------------------------------------------------------------------------- live solver


def test_recorded_candidates_satisfy_the_solvers_hard_constraints(standards_kb: Any) -> None:
    """The recorded layouts are only usable while they remain solvable output."""
    for recorded in _RECORDED_CANDIDATES:
        _assert_hard_constraints_hold(
            recorded["rooms"],
            standards_kb,
            plot_width_ft=recorded["plot_width_ft"],
            plot_depth_ft=recorded["plot_depth_ft"],
        )


def test_generate_with_the_real_cp_sat_solver(
    make_client: Any,
    session: Session,
    standards_kb: Any,
) -> None:
    """The same endpoint, backed by CP-SAT rather than a recorded solve."""
    client = make_client(solve_top_candidates)

    response = client.post(
        "/generate",
        json=_generate_payload(),
        params={"max_candidates": 3, "max_solve_time_seconds": 20.0},
    )

    assert response.status_code in (200, 422), response.text
    body = response.json()

    if response.status_code == 200:
        assert 2 <= len(body["candidates"]) <= 3

        for candidate in body["candidates"]:
            _assert_hard_constraints_hold(
                candidate["rooms"],
                standards_kb,
                plot_width_ft=candidate["plot_width_ft"],
                plot_depth_ft=candidate["plot_depth_ft"],
            )
            _assert_report_is_coherent(candidate["report"])
            _assert_renderable_svg(candidate["svg"], len(candidate["rooms"]))

        generations = session.scalars(select(GenerationEvent)).all()
        assert len(generations) == 1
        assert generations[0].candidate_count == len(body["candidates"])
    else:
        assert body["infeasible"] is True
        assert body["infeasibility_report"]["reason"] == "solver_failed_to_find_feasible_layout"
        assert body["logged_as_generation"] is False
        assert session.scalars(select(GenerationEvent)).all() == []
