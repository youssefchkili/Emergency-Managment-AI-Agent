"""Tests for STRIPS actions, the planner and the plan validator."""
from pathlib import Path

import pytest

from environment.interface import apply_event, load_events, load_scenario
from logic.inference import forward_chain
from logic.knowledge_base import KnowledgeBase
from planning.actions import assign_doctor, initial_facts, reserve_icu_bed, transfer_to_icu
from planning.planner import bfs_plan, make_plan, patient_goal
from planning.validator import validate_plan
from search.astar import astar_search
from search.problem import AllocationProblem, needs_from_conclusions

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


def decide(state):
    """Reasoning -> search -> plan, without the learning models."""
    conclusions = forward_chain(KnowledgeBase.from_state(state))
    problem = AllocationProblem(needs_from_conclusions(state, conclusions), state)
    allocation = problem.allocation(astar_search(problem).goal)
    start = initial_facts(state, conclusions)
    return make_plan(state, conclusions, allocation, start), start


@pytest.fixture
def base_state():
    return load_scenario(SCENARIOS / "base.json")


def names(plan):
    return [str(step) for step in plan.steps]


def test_action_preconditions_and_effects():
    action = assign_doctor("P1", "D1")
    facts = frozenset({("PatientWaiting", "P1"), ("Available", "D1")})
    assert action.is_applicable(facts)
    after = action.apply(facts)
    assert ("DoctorAssigned", "P1", "D1") in after
    assert ("Available", "D1") not in after and ("PatientWaiting", "P1") not in after
    assert not action.is_applicable(after)          # D1 is now busy


def test_reserve_icu_requires_critical_risk():
    facts = frozenset({("Available", "ICU1"), ("Type", "ICU1", "ICU")})
    assert reserve_icu_bed("P3", "ICU1").missing(facts) == ["CriticalRisk(P3)"]


def test_plan_for_p1_is_ordered(base_state):
    plan, _ = decide(base_state)
    steps = names(plan)
    p1 = [s for s in steps if "(P1" in s]
    assert p1[0] == "AssignDoctor(P1,D1)"
    assert steps.index("ReserveICUBed(P1,ICU1)") < steps.index("TransferToICU(P1,ICU1)")
    assert steps.index("UrgentEvaluation(P1,D1)") < steps.index("TransferToICU(P1,ICU1)")
    assert p1[-2:] == ["StartMonitoring(P1,ICU1)", "Reevaluate(P1,D1)"]
    assert steps.index("Reevaluate(P1,D1)") < steps.index("AssignDoctor(P2,D2)")  # most urgent first


def test_non_urgent_patient_gets_normal_evaluation(base_state):
    steps = names(decide(base_state)[0])
    assert "Evaluation(P2,D2)" in steps
    assert "UrgentEvaluation(P2,D2)" not in steps


def test_generated_plan_is_valid(base_state):
    plan, start = decide(base_state)
    assert validate_plan(plan.steps, start).valid
    assert plan.unreachable == []


def test_validator_detects_bad_order(base_state):
    _, start = decide(base_state)
    bad = [transfer_to_icu("P1", "ICU1"), reserve_icu_bed("P1", "ICU1")]
    result = validate_plan(bad, start)
    assert not result.valid
    assert result.failed_step == 1
    assert "BedReserved(P1,ICU1)" in result.missing
    assert "cannot be executed" in result.message()


def test_validator_detects_busy_doctor(base_state):
    _, start = decide(base_state)
    result = validate_plan([assign_doctor("P1", "D1"), assign_doctor("P2", "D1")], start)
    assert result.failed_step == 2 and "Available(D1)" in result.missing


def test_unreachable_goal_is_reported():
    facts = frozenset({("Available", "ICU1"), ("Type", "ICU1", "ICU")})  # no CriticalRisk(P3)
    actions = [reserve_icu_bed("P3", "ICU1")]
    assert bfs_plan(facts, actions, patient_goal("P3", None, "ICU1")) is None


def test_icu_unavailable_gives_er_plan(base_state):
    (event,) = load_events(SCENARIOS / "events" / "icu_unavailable.json")
    plan, start = decide(apply_event(base_state, event)[0])
    steps = names(plan)
    assert any(s.startswith("ReserveERBed(P1,") for s in steps)
    assert not any("ICU1" in s for s in steps)
    assert validate_plan(plan.steps, start).valid


def test_planning_continues_from_existing_assignments(base_state):
    state = base_state.assign("P1", "D1")            # doctor already assigned earlier
    plan, start = decide(state)
    steps = names(plan)
    assert "AssignDoctor(P1,D1)" not in steps
    assert "UrgentEvaluation(P1,D1)" in steps
    assert validate_plan(plan.steps, start).valid


def test_planning_transfers_to_new_bed_even_if_already_reevaluated(base_state):
    state = base_state.assign("P1", "D1")
    conclusions = forward_chain(KnowledgeBase.from_state(state))
    progress = frozenset({("Evaluated", "P1"), ("InBed", "P1", "ER1"),
                          ("Monitored", "P1"), ("Reevaluated", "P1")})
    start = initial_facts(state, conclusions, progress)
    plan = make_plan(state, conclusions, {"P1": {"doctor": "D1", "bed": "ICU1"}}, start)
    steps = names(plan)
    assert "ReserveICUBed(P1,ICU1)" in steps
    assert "TransferToICU(P1,ICU1)" in steps
    assert validate_plan(plan.steps, start).valid
