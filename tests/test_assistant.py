from __future__ import annotations

from app import assistant

#: What `frontend/src/quanta/store.tsx` posts as `context.history`.
RUNS = [
    {"n": 1, "at": "2026-09-26T10:00:00Z", "kind": "solve", "label": "qpso solve",
     "scenario": "DELHI_CNP", "method": "qpso", "objective": 122230, "feasible": True},
    {"n": 2, "at": "2026-09-26T10:02:00Z", "kind": "compare", "label": "Benchmark · 4 methods",
     "scenario": "DELHI_CNP", "method": "alns", "objective": 120010, "feasible": True},
    {"n": 3, "at": "2026-09-26T10:05:00Z", "kind": "whatif", "label": "What-if · baseline vs disrupted",
     "scenario": "DELHI_CNP", "objective": 131400, "feasible": True},
]


def test_history_answers_what_changed_since_the_first_run():
    history = assistant.analyze("What changed since my first run?", {"history": RUNS})["history"]
    assert history["count"] == 3
    assert (history["first"]["objective"], history["last"]["objective"]) == (122230, 131400)
    asked = history["requested_history"]
    assert (asked["a"]["n"], asked["b"]["n"]) == (1, 3)
    assert asked["delta"] == 9170 and asked["improved"] is False
    assert history["changes"][0]["delta"] == -2220  # run 1 -> run 2, step by step


def test_history_can_be_asked_about_two_named_runs():
    asked = assistant.analyze("How did run 1 and run 2 differ?", {"history": RUNS})["history"]["requested_history"]
    assert (asked["a"]["n"], asked["b"]["n"]) == (1, 2)
    assert asked["delta"] == -2220 and asked["improved"] is True


def test_history_without_any_runs_says_so_instead_of_guessing():
    facts = assistant.analyze("What changed?", {"section": "dashboard"})
    assert "history" not in facts
    assert any("No earlier runs are in memory" in note for note in facts["missing"])


def test_history_with_a_single_run_reports_nothing_to_compare():
    facts = assistant.analyze("What changed since my first run?", {"history": RUNS[:1]})
    assert "requested_history" not in facts["history"]
    assert "nothing to compare" in assistant.render_local("What changed since my first run?", facts)


def test_local_answer_quotes_the_exact_point_gap():
    facts = assistant.analyze("What changed since my first run?", {"history": RUNS})
    answer = assistant.render_local("What changed since my first run?", facts)
    assert "122230" in answer and "131400" in answer and "9170" in answer
    assert "lower is better" in answer
    assert "122,230" not in answer and "131,400" not in answer  # numbers stay copyable


def test_unrelated_questions_never_drag_in_run_history():
    facts = assistant.analyze("Can I change the fleet size?", {"section": "dashboard"})
    assert not any("earlier runs" in note for note in facts["missing"])


def test_earlier_questions_travel_with_the_message():
    facts = assistant.analyze("and the second one?", {"conversation": [
        {"role": "user", "text": "What changed since my first run?"},
        {"role": "assistant", "text": "Run 1 scored 122230."},
    ]})
    assert facts["previous_questions"] == ["What changed since my first run?"]


def test_assistant_route_keeps_run_history_in_its_facts(monkeypatch):
    from fastapi.testclient import TestClient

    from app.server import app

    monkeypatch.setattr(assistant, "_groq_answer", lambda message, facts: None)  # never hit the network
    response = TestClient(app).post("/api/assistant/ask", json={
        "message": "What changed since my first run?",
        "context": {"section": "dashboard", "history": RUNS},
    })
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "local"
    assert body["facts"]["history"]["count"] == 3
    assert body["facts"]["history"]["requested_history"]["delta"] == 9170
