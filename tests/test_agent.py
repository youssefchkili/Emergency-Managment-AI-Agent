"""Tests for the integrated agent and its replanning in a dynamic environment."""
from pathlib import Path

import pytest

from agent.agent import EmergencyAgent
from agent.replanning import handle_event, run
from environment.interface import apply_event, load_events, load_scenario
from planning.actions import initial_facts
from planning.validator import validate_plan

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


def events(name):
    return load_events(SCENARIOS / "events" / f"{name}.json")


@pytest.fixture
def agent():
    return EmergencyAgent(load_scenario(SCENARIOS / "base.json"), output=lambda _line: None)


def executed(agent):
    return [str(a) for a in agent.executed]


def journal_has(agent, text):
    return any(text in line for line in agent.journal)


def test_decision_cycle_uses_every_component(agent):
    plan = agent.decide()
    for stage in ("[INPUT]", "[ML]", "[DL]", "[REASONING]", "[SEARCH]", "[PLAN]"):
        assert journal_has(agent, stage)
    assert agent.kb.contains(("DL_Risk", "P1", "Critical", agent.kb.ask(("DL_Risk", "P1", "l", "p"))[0]["p"]))
    assert str(plan[0]) == "AssignDoctor(P1,D1)"
    assert validate_plan(plan, initial_facts(agent.state, agent.conclusions)).valid


def test_complete_scenario_executes_whole_plan(agent):
    run(agent)
    steps = executed(agent)
    assert steps[:6] == ["AssignDoctor(P1,D1)", "UrgentEvaluation(P1,D1)", "ReserveICUBed(P1,ICU1)",
                         "TransferToICU(P1,ICU1)", "StartMonitoring(P1,ICU1)", "Reevaluate(P1,D1)"]
    assert agent.state.resources_of("P1") == ("D1", "ICU1")
    assert ("Reevaluated", "P1") in agent.progress
    assert agent.cycles == 1


def test_icu_unavailable_invalidates_plan_and_replans(agent):
    run(agent, {2: events("icu_unavailable")})
    assert journal_has(agent, "remaining plan is obsolete")
    assert agent.cycles == 2
    steps = executed(agent)
    assert steps[:2] == ["AssignDoctor(P1,D1)", "UrgentEvaluation(P1,D1)"]
    assert steps[2].startswith("ReserveERBed(P1,")
    assert "ReserveICUBed(P1,ICU1)" not in steps


def test_new_critical_patient_changes_requirements(agent):
    run(agent, {2: events("new_critical_patient")})
    assert journal_has(agent, "+RequiresICU(P4)")
    assert agent.cycles == 2
    beds = {p: agent.state.resources_of(p) for p in ("P1", "P4")}
    assert sum("ICU1" in r for r in beds.values()) == 1      # only one ICU bed, no double use
    assert all(any(r.startswith(("ER", "ICU")) for r in res) for res in beds.values())


def test_patient_deterioration_reruns_learning_and_replans(agent):
    run(agent, {2: events("p2_deteriorates")})
    assert journal_has(agent, "+CriticalRisk(P2)")
    assert agent.cycles >= 2
    assert any("P2" in s for s in executed(agent))


def test_unchanged_situation_keeps_plan(agent):
    agent.decide()
    agent.execute_next()
    replanned = handle_event(agent, {"type": "resource_unavailable", "resource_id": "M1"})
    assert not replanned
    assert journal_has(agent, "still valid")


def test_doctor_leaving_releases_and_replans(agent):
    run(agent, {2: events("doctor_unavailable")})
    assert "D1" not in agent.state.resources_of("P1")
    assert "AssignDoctor(P1,D2)" in executed(agent)


def test_resource_unavailable_event_releases_assignment():
    state = load_scenario(SCENARIOS / "base.json").assign("P1", "D1")
    new_state, _ = apply_event(state, {"type": "resource_unavailable", "resource_id": "D1"})
    assert new_state.resources_of("P1") == ()
    assert not new_state.get_resource("D1").available


def test_events_after_the_end_of_the_plan_are_applied(agent):
    run(agent, {50: events("new_critical_patient")})
    assert journal_has(agent, "New patient P4 arrived")
    assert journal_has(agent, "+RequiresICU(P4)")
    # every doctor and bed is already in use: the agent reports it cannot serve P4
    assert journal_has(agent, "no valid allocation")


def test_agent_best_effort_fallback_allocates_free_bed_when_doctors_busy():
    state = load_scenario(SCENARIOS / "base.json")
    for doc in ("D1", "D2"):
        state = state.set_availability(doc, False)
    agent = EmergencyAgent(
        state,
        ml_predict=lambda p: ("Critical", 0.9) if p.id == "P1" else ("Low", 0.8),
        dl_predict=lambda _h: None,
        output=lambda _line: None,
    )
    plan = agent.decide()
    assert any(line.startswith("[SEARCH] falling back to best-effort allocation") for line in agent.journal)
    assert any(str(a) == "ReserveICUBed(P1,ICU1)" for a in plan)
