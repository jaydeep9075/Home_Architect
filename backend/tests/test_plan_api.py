"""``POST /plan``, ``POST /plan/{id}/refine`` and the learned-guidance endpoints.

The whole product path in one file: a brief becomes one drawn plan, feedback
becomes a revised brief and a new plan, and the correction becomes guidance for
the next brief.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api import routes as routes_module
from app.api.deps import (
    get_feedback_session,
    get_layout_solver,
    get_llm_client_dependency,
    get_standards_kb_dependency,
    get_vaastu_kb_dependency,
)
from app.api.layout_state import LayoutStore
from app.api.routes import get_layout_store
from app.kb.standards_loader import load_standards_kb
from app.kb.vaastu_loader import load_vaastu_kb
from app.main import create_app
from app.solver.layout_solver import solve_top_candidates
from tests.standards_fixtures import room_minimum, write_kb

PLOT_WIDTH_FT = 30.0
PLOT_DEPTH_FT = 40.0


def _standards(tmp_path: Path):
    return load_standards_kb(
        write_kb(
            tmp_path / "standards",
            rooms=[
                room_minimum("master_bedroom", min_area_sqm=9.0, min_width_m=2.7),
                room_minimum("bedroom", min_area_sqm=6.5, min_width_m=2.4),
                room_minimum("living_room", min_area_sqm=9.0, min_width_m=2.4),
                room_minimum("dining_room", min_area_sqm=6.0, min_width_m=2.1),
                room_minimum("kitchen", min_area_sqm=4.5, min_width_m=1.8),
                room_minimum("toilet", min_area_sqm=1.8, min_width_m=1.0),
                room_minimum("study", min_area_sqm=5.0, min_width_m=2.0),
                room_minimum("balcony", min_area_sqm=3.0, min_width_m=1.2),
                room_minimum("corridor", min_area_sqm=3.0, min_width_m=1.2),
                room_minimum(
                    "pooja_room",
                    applicability="not_applicable",
                    not_applicable_reason="No enforceable national minimum for this space.",
                ),
            ],
        )
    )


def _spec() -> dict[str, Any]:
    return {
        "plot": {
            "width_ft": PLOT_WIDTH_FT,
            "depth_ft": PLOT_DEPTH_FT,
            "shape": "rectangle",
            "facing_direction": "N",
        },
        "rooms": [
            {"room_type": "living_room", "count": 1, "priority": "must_have"},
            {"room_type": "master_bedroom", "count": 1, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 1, "priority": "must_have"},
            {"room_type": "pooja_room", "count": 1, "priority": "nice_to_have"},
            {"room_type": "corridor", "count": 1, "priority": "must_have"},
        ],
        "floors": 1,
    }


class _StubClient:
    """Returns queued responses, so no test reaches a network."""

    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def extract_json(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError("the stub LLM was called more times than expected")
        value = self.responses.pop(0)
        return value if isinstance(value, str) else json.dumps(value)


class _Session:
    """A feedback session that records instead of writing to Postgres."""

    def __init__(self) -> None:
        self.events: list[Any] = []


def _log_generation(session: Any, **kwargs: Any) -> Any:
    session.events.append(kwargs)
    return type("Event", (), {"id": len(session.events)})()


@pytest.fixture()
def app_with(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An app wired to real KBs and the real solver, with logging stubbed out."""
    monkeypatch.setattr(routes_module, "log_generation", _log_generation)
    standards = _standards(tmp_path)
    vaastu = load_vaastu_kb()
    store = LayoutStore()
    session = _Session()

    def _build(llm: Any) -> TestClient:
        app = create_app()
        app.dependency_overrides[get_standards_kb_dependency] = lambda: standards
        app.dependency_overrides[get_vaastu_kb_dependency] = lambda: vaastu
        app.dependency_overrides[get_layout_solver] = lambda: solve_top_candidates
        app.dependency_overrides[get_feedback_session] = lambda: session
        app.dependency_overrides[get_llm_client_dependency] = lambda: llm
        app.dependency_overrides[get_layout_store] = lambda: store
        return TestClient(app)

    return _build


# ------------------------------------------------------------------- /plan


def test_a_spec_produces_one_finished_plan(app_with) -> None:
    """One plan, not a shortlist -- and the drawing comes with it."""
    client = app_with(None)
    response = client.post(
        "/plan",
        json={"spec": _spec(), "project_name": "Test House",
              "max_solve_time_seconds": 12, "explain": False},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["revision"] == 1
    assert body["considered"] >= 1
    assert body["rooms"]
    assert body["sheet_svg"].startswith("<svg") or "<svg" in body["sheet_svg"][:200]
    assert 0.0 <= body["vaastu_score"] <= 100.0
    assert isinstance(body["code_compliance_pass"], bool)
    assert body["quality_tier"]


def test_the_plan_carries_its_compromises_and_provenance(app_with) -> None:
    """A relaxed plan that does not say so is worse than no plan."""
    client = app_with(None)
    body = client.post(
        "/plan",
        json={"spec": _spec(), "max_solve_time_seconds": 12, "explain": False},
    ).json()

    assert isinstance(body["compromises"], list)
    assert isinstance(body["provenance_notes"], list)
    if body["quality_tier"] != "full":
        assert body["compromises"], "a relaxed tier must explain itself"


def test_every_room_in_the_plan_has_a_door(app_with) -> None:
    client = app_with(None)
    body = client.post(
        "/plan",
        json={"spec": _spec(), "max_solve_time_seconds": 12, "explain": False},
    ).json()

    for room in body["rooms"]:
        assert room["door_positions"], f"{room['room_type']} has no door"


def test_a_pooja_room_the_code_does_not_govern_is_still_a_usable_size(app_with) -> None:
    """Its statutory entry is not_applicable, so the floor comes from the
    functional table. Without one the area objective collapses it to a sliver."""
    client = app_with(None)
    body = client.post(
        "/plan",
        json={"spec": _spec(), "max_solve_time_seconds": 12, "explain": False},
    ).json()

    pooja = next((r for r in body["rooms"] if r["room_type"] == "pooja_room"), None)
    if pooja is not None:
        assert pooja["width_ft"] * pooja["height_ft"] >= 8.9


def test_neither_a_brief_nor_a_spec_is_a_400(app_with) -> None:
    assert app_with(None).post("/plan", json={"project_name": "x"}).status_code == 400


def test_a_free_text_brief_without_a_provider_is_a_503(app_with) -> None:
    response = app_with(None).post("/plan", json={"brief": "3BHK on a 30x40 plot"})
    assert response.status_code == 503
    assert "LLM_PROVIDER" in response.json()["detail"]


def test_a_brief_is_parsed_then_planned(app_with) -> None:
    llm = _StubClient({
        "plot": {"width_ft": 30, "depth_ft": 40, "shape": "rectangle",
                 "facing_direction": "N", "corner_plot": False},
        "rooms": [
            {"room_type": "living_room", "count": 1, "priority": "must_have"},
            {"room_type": "bedroom", "count": 1, "priority": "must_have"},
            {"room_type": "kitchen", "count": 1, "priority": "must_have"},
            {"room_type": "toilet", "count": 1, "priority": "must_have"},
            {"room_type": "corridor", "count": 1, "priority": "must_have"},
        ],
        "floors": 1,
    })
    response = app_with(llm).post(
        "/plan",
        json={"brief": "A small house on a 30 x 40 ft north facing plot.",
              "max_solve_time_seconds": 12, "explain": False},
    )
    assert response.status_code == 200, response.text
    assert llm.prompts, "the parser should have been called exactly once"


def test_an_impossible_brief_is_a_422_carrying_the_shortfall(app_with) -> None:
    spec = _spec()
    spec["plot"] = {"width_ft": 9.0, "depth_ft": 9.0, "shape": "rectangle",
                    "facing_direction": "N"}
    spec["rooms"] = [
        {"room_type": "bedroom", "count": 4, "priority": "must_have"},
        {"room_type": "living_room", "count": 1, "priority": "must_have"},
        {"room_type": "kitchen", "count": 1, "priority": "must_have"},
    ]
    response = app_with(None).post(
        "/plan", json={"spec": spec, "max_solve_time_seconds": 10, "explain": False}
    )
    assert response.status_code == 422
    body = response.json()
    assert body["infeasible"] is True
    assert body["logged_as_generation"] is False
    assert "infeasibility_report" in body


# ----------------------------------------------------------------- /refine


def _generate(client: TestClient) -> str:
    response = client.post(
        "/plan",
        json={"spec": _spec(), "max_solve_time_seconds": 12, "explain": False},
    )
    assert response.status_code == 200, response.text
    return response.json()["layout_id"]


def test_feedback_revises_the_brief_and_redraws(app_with, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        routes_module, "learn_from_refinement", lambda **kwargs: ["a lesson"]
    )
    llm = _StubClient(
        {"changes": [{"op": "add_room", "room_type": "study", "count": 1,
                      "priority": "nice_to_have"}],
         "unhandled": []}
    )
    client = app_with(llm)
    layout_id = _generate(client)

    response = client.post(
        f"/plan/{layout_id}/refine",
        json={"feedback": "add a study", "max_solve_time_seconds": 12},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["revision"] == 2
    assert "added 1 x study" in body["applied_changes"]
    assert body["learned"] == ["a lesson"]
    assert any(room["room_type"] == "study" for room in body["rooms"])
    assert body["layout_id"] != layout_id, "a revision is its own layout"


def test_a_refinement_that_changes_nothing_is_a_422(app_with) -> None:
    llm = _StubClient({"changes": [], "unhandled": ["make it nicer"]})
    client = app_with(llm)
    layout_id = _generate(client)

    response = client.post(
        f"/plan/{layout_id}/refine", json={"feedback": "make it nicer"}
    )
    assert response.status_code == 422
    assert "nothing in that feedback" in response.json()["detail"].lower()


def test_a_refinement_that_cannot_be_built_keeps_the_old_plan_and_says_what_it_understood(
    app_with,
) -> None:
    """The client has to be able to tell which of their asks would not fit."""
    llm = _StubClient(
        {"changes": [{"op": "add_room", "room_type": "bedroom", "count": 12}],
         "unhandled": []}
    )
    client = app_with(llm)
    layout_id = _generate(client)

    response = client.post(
        f"/plan/{layout_id}/refine",
        json={"feedback": "add twelve bedrooms", "max_solve_time_seconds": 10},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["applied_changes"], "the understood changes still come back"
    assert "previous plan is unchanged" in body["detail"]
    # The 422 is the proof the old plan survived: a refinement that cannot be
    # built never replaces what the client already has.


def test_refining_an_unknown_layout_is_a_404(app_with) -> None:
    response = app_with(_StubClient()).post(
        "/plan/does-not-exist/refine", json={"feedback": "bigger kitchen"}
    )
    assert response.status_code == 404


def test_refining_without_a_provider_is_a_503(app_with) -> None:
    client = app_with(None)
    layout_id = _generate(client)
    response = client.post(f"/plan/{layout_id}/refine", json={"feedback": "bigger"})
    assert response.status_code == 503


def test_learning_can_be_switched_off(app_with, monkeypatch) -> None:
    """It changes how *future* briefs are read, so it has to be refusable."""
    calls: list[Any] = []
    monkeypatch.setattr(
        routes_module,
        "learn_from_refinement",
        lambda **kwargs: calls.append(kwargs) or ["x"],
    )
    llm = _StubClient(
        {"changes": [{"op": "add_room", "room_type": "study", "count": 1}], "unhandled": []}
    )
    client = app_with(llm)
    layout_id = _generate(client)

    body = client.post(
        f"/plan/{layout_id}/refine",
        json={"feedback": "add a study", "learn": False, "max_solve_time_seconds": 12},
    ).json()

    assert body["learned"] == []
    assert calls == []


# -------------------------------------------------------- learned guidance


def test_guidance_can_be_read_taught_and_retired(app_with, tmp_path, monkeypatch) -> None:
    from app.parser.prompt_memory import load_memory, save_memory

    store = tmp_path / "learned.json"
    monkeypatch.setattr(routes_module, "load_memory", lambda: load_memory(store))
    monkeypatch.setattr(routes_module, "save_memory", lambda memory: save_memory(memory, store))

    client = app_with(None)

    assert client.get("/learned-guidance").json()["active"] == []

    taught = client.post(
        "/learned-guidance", json={"lessons": ["Read plot sizes as metres."]}
    ).json()
    assert [item["text"] for item in taught["active"]] == ["Read plot sizes as metres."]

    retired = client.request(
        "DELETE", "/learned-guidance", params={"match": "metres", "reason": "wrong region"}
    ).json()
    assert retired["active"] == []
    assert retired["retired"][0]["reason"] == "wrong region"


def test_retiring_something_that_is_not_there_is_a_404(app_with, tmp_path, monkeypatch) -> None:
    from app.parser.prompt_memory import load_memory, save_memory

    store = tmp_path / "learned.json"
    monkeypatch.setattr(routes_module, "load_memory", lambda: load_memory(store))
    monkeypatch.setattr(routes_module, "save_memory", lambda memory: save_memory(memory, store))

    response = app_with(None).request(
        "DELETE", "/learned-guidance", params={"match": "nothing here"}
    )
    assert response.status_code == 404


def test_teaching_with_no_lessons_is_rejected(app_with) -> None:
    assert app_with(None).post("/learned-guidance", json={"lessons": []}).status_code == 422
