"""Tests for the allocation search problem, UCS and A*."""
from pathlib import Path

import pytest

from environment.interface import apply_event, load_events, load_scenario
from logic.inference import forward_chain
from logic.knowledge_base import KnowledgeBase
from search.astar import astar_search
from search.compare import format_allocation, format_table, larger_problem, run_both
from search.problem import AllocationProblem, PatientNeeds, needs_from_conclusions
from search.ucs import uniform_cost_search

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


def problem_for(state):
    """Search problem built from the symbolic reasoning only (no ML/DL)."""
    result = forward_chain(KnowledgeBase.from_state(state))
    return AllocationProblem(needs_from_conclusions(state, result), state)


@pytest.fixture
def base_state():
    return load_scenario(SCENARIOS / "base.json")


def with_event(state, name):
    (event,) = load_events(SCENARIOS / "events" / f"{name}.json")
    return apply_event(state, event)[0]


def test_needs_come_from_the_reasoning(base_state):
    needs = {n.patient_id: n for n in problem_for(base_state).needs}
    assert needs["P1"] == PatientNeeds("P1", "Critical", True, "Cardiology", "ICU")
    assert needs["P2"].bed == "ER" and needs["P2"].risk == "Medium"
    assert needs["P3"].bed is None
    assert list(needs) == ["P1", "P2", "P3"]          # most urgent first


def test_needs_ignore_resources_already_assigned(base_state):
    state = base_state.assign("P1", "D1")
    p1 = next(n for n in problem_for(state).needs if n.patient_id == "P1")
    assert not p1.doctor and p1.bed == "ICU"


def test_icu_and_cardiologist_go_to_p1(base_state):
    problem = problem_for(base_state)
    result = astar_search(problem)
    allocation = problem.allocation(result.goal)
    assert allocation["P1"] == {"doctor": "D1", "bed": "ICU1"}
    assert allocation["P2"]["bed"] == "ER1"


def test_no_resource_used_twice(base_state):
    state = with_event(base_state, "new_critical_patient")
    result = astar_search(problem_for(state))
    used = [r for r in result.goal if r is not None]
    assert len(used) == len(set(used))


def test_goal_requires_critical_patients_served(base_state):
    problem = problem_for(base_state)
    nothing = tuple(None for _ in problem.slots)
    assert not problem.is_goal(nothing)
    assert not problem.is_goal(())


def test_ucs_and_astar_agree_on_optimal_cost(base_state):
    for state in (base_state, with_event(base_state, "new_critical_patient")):
        ucs, astar = run_both(problem_for(state))
        assert ucs.cost == astar.cost
        assert astar.expanded <= ucs.expanded


def test_astar_explores_fewer_states_on_larger_problem():
    ucs, astar = run_both(larger_problem())
    assert ucs.cost == astar.cost
    assert astar.expanded < ucs.expanded


def test_heuristic_is_admissible_at_start(base_state):
    problem = problem_for(base_state)
    assert problem.heuristic(problem.initial_state) <= uniform_cost_search(problem).cost


def test_icu_unavailable_falls_back_to_er_bed(base_state):
    problem = problem_for(with_event(base_state, "icu_unavailable"))
    result = astar_search(problem)
    assert result.found
    assert problem.allocation(result.goal)["P1"]["bed"].startswith("ER")


def test_no_solution_when_no_bed_at_all(base_state):
    state = base_state
    for bed in ("ER1", "ER2", "ICU1"):
        state = state.set_availability(bed, False)
    problem = problem_for(state)
    result = astar_search(problem)
    assert not result.found
    assert "no valid allocation" in format_allocation(problem, result)

    # Best-effort fallback still assigns available doctors even when beds are exhausted
    needs = needs_from_conclusions(state, forward_chain(KnowledgeBase.from_state(state)))
    fallback = AllocationProblem(needs, state, require_critical=False)
    best_effort = astar_search(fallback)
    assert best_effort.found
    assert fallback.allocation(best_effort.goal)["P1"]["doctor"] == "D1"


def test_comparison_table(base_state):
    table = format_table(run_both(problem_for(base_state)))
    assert "UCS" in table and "A*" in table and "expanded" in table
