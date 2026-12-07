"""Planner: turn the allocation chosen by Search into an ordered sequence of actions.

For each patient (most urgent first) a goal is set:
* doctor and bed   -> ``Reevaluated(P)`` (assign, evaluate, transfer, monitor, re-evaluate)
* doctor only      -> ``Evaluated(P)``
* bed only         -> ``BedReserved(P,B)`` (no doctor free yet: keep the bed)

A breadth-first forward search over that patient's ground actions finds the
shortest valid action sequence from the current planning state. Only
applicable actions are expanded, so the plan never contains an action whose
preconditions are not satisfied.
"""
from collections import deque
from dataclasses import dataclass, field

from environment.entities import Bed, Doctor
from environment.objectives import RISK_PRIORITY
from environment.state import HospitalState
from logic.inference import InferenceResult
from planning.actions import Facts, GroundAction, patient_actions
from search.problem import risk_of

MAX_PLAN_LENGTH = 12


@dataclass
class Plan:
    """Ordered actions, plus the patients whose goal could not be reached."""
    steps: list[GroundAction] = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [f"  {i}. {step}" for i, step in enumerate(self.steps, start=1)]
        out += [f"  ! no valid plan for {p}" for p in self.unreachable]
        return out or ["  (nothing to do)"]


def patient_goal(p: str, doctor: str | None, bed: str | None) -> frozenset:
    """Goal facts for one patient given the resources it receives."""
    if doctor and bed:
        return frozenset({("DoctorAssigned", p, doctor), ("InBed", p, bed), ("Reevaluated", p)})
    if doctor:
        return frozenset({("DoctorAssigned", p, doctor), ("Evaluated", p)})
    if bed:
        return frozenset({("BedReserved", p, bed)})
    return frozenset()


def bfs_plan(start: Facts, actions: list[GroundAction], goal: frozenset) -> list[GroundAction] | None:
    """Shortest sequence of applicable actions reaching ``goal`` (None if impossible)."""
    frontier = deque([(start, [])])
    visited = {start}
    while frontier:
        facts, path = frontier.popleft()
        if goal <= facts:
            return path
        if len(path) >= MAX_PLAN_LENGTH:
            continue
        for action in actions:
            if action.is_applicable(facts):
                child = action.apply(facts)
                if child not in visited:
                    visited.add(child)
                    frontier.append((child, path + [action]))
    return None


def resources_per_patient(state: HospitalState,
                          allocation: dict[str, dict]) -> dict[str, tuple[str | None, str | None]]:
    """(doctor, bed) of every patient: resources already held, completed by the allocation."""
    result = {}
    for patient in state.patients:
        held = [state.get_resource(r) for r in state.resources_of(patient.id)]
        doctor = next((r.id for r in held if isinstance(r, Doctor)), None)
        bed = next((r.id for r in held if isinstance(r, Bed)), None)
        chosen = allocation.get(patient.id, {})
        doctor, bed = doctor or chosen.get("doctor"), bed or chosen.get("bed")
        if doctor or bed:
            result[patient.id] = (doctor, bed)
    return result


def make_plan(state: HospitalState, conclusions: InferenceResult, allocation: dict[str, dict],
              start: Facts) -> Plan:
    """Plan every patient's actions, most urgent patient first."""
    resources = resources_per_patient(state, allocation)
    order = sorted(resources, key=lambda p: (-RISK_PRIORITY[risk_of(p, conclusions)], p))
    plan, facts = Plan(), start
    for p in order:
        doctor, bed = resources[p]
        steps = bfs_plan(facts, patient_actions(p, doctor, bed), patient_goal(p, doctor, bed))
        if steps is None:
            plan.unreachable.append(p)
            continue
        for step in steps:
            facts = step.apply(facts)
        plan.steps += steps
    return plan
