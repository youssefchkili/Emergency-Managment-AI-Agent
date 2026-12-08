"""The integrated intelligent agent.

One decision cycle makes every component cooperate; none of them decides alone:

    INPUT      the current HospitalState (Block 1)
    ML / DL    learned evidence: ML_Risk / DL_Risk facts (Block 3)
    KB         environment facts + evidence; REASONING derives risks and needs (Block 2)
    SEARCH     A* chooses which doctor and bed go to which patient (Block 4)
    PLAN       the planner orders the actions that realize that choice (Block 5)

The agent then executes the plan step by step (ACT). Executing an action
updates the hospital state (assignments) and the agent's memory of the care
already given (``progress``: Evaluated, InBed, Monitored, ...).
"""
from dataclasses import dataclass
from typing import Callable

from environment.state import HospitalState
from learning.bridge import DLPredictor, Evidence, MLPredictor, add_evidence, collect_evidence
from logic.inference import InferenceResult, forward_chain
from logic.knowledge_base import KnowledgeBase
from logic.terms import atom_to_str
from planning.actions import PROGRESS_PREDICATES, GroundAction, initial_facts
from planning.planner import make_plan
from planning.validator import validate_plan
from search.astar import astar_search
from search.best_first import SearchResult
from search.compare import format_allocation
from search.problem import AllocationProblem, needs_from_conclusions
from search.ucs import uniform_cost_search

KEY_PREDICATES = ("HighRisk", "CriticalRisk", "MediumRisk", "RequiresICU", "RequiresERBed",
                  "RequiresSpecialist", "RequiresUrgentEvaluation")
ASSIGNING_ACTIONS = ("AssignDoctor", "ReserveICUBed", "ReserveERBed")


@dataclass(frozen=True)
class CycleReport:
    """Everything one decision cycle produced (used by the web interface)."""
    number: int
    state: HospitalState
    evidence: tuple[Evidence, ...]
    conclusions: InferenceResult
    problem: AllocationProblem
    ucs: SearchResult
    astar: SearchResult
    allocation: dict
    plan: tuple[GroundAction, ...]
    unreachable: tuple[str, ...]
    validation: str


class EmergencyAgent:
    """Perceives the emergency department, decides, plans and acts."""

    def __init__(self, state: HospitalState, ml_predict: MLPredictor | None = None,
                 dl_predict: DLPredictor | None = None, output: Callable[[str], None] = print):
        self.state = state
        self.ml_predict, self.dl_predict = ml_predict, dl_predict
        self.output = output
        self.journal: list[str] = []
        self.progress: frozenset = frozenset()
        self.kb = KnowledgeBase()
        self.conclusions = InferenceResult((), ())
        self.plan: list[GroundAction] = []
        self.executed: list[GroundAction] = []
        self.cycles = 0
        self.reports: list[CycleReport] = []  # structured results, one per decision cycle

    def log(self, stage: str, message: str) -> None:
        """Record and print one line of the agent's trace."""
        line = f"[{stage}] {message}"
        self.journal.append(line)
        self.output(line)

    # ------------------------------------------------------------ thinking
    def think(self) -> tuple[InferenceResult, list[Evidence]]:
        """Learning + reasoning on the current state (updates the agent's KB)."""
        evidence = collect_evidence(self.state, self.ml_predict, self.dl_predict)
        self.kb = add_evidence(KnowledgeBase.from_state(self.state), evidence)
        return forward_chain(self.kb), evidence

    def decide(self) -> list[GroundAction]:
        """Run one full decision cycle and store the resulting plan."""
        self.cycles += 1
        self.log("CYCLE", f"decision cycle {self.cycles}")
        self.log("INPUT", self.state.summary())
        conclusions, evidence = self.think()
        self._log_evidence(evidence)
        self._log_reasoning(conclusions)
        self.conclusions = conclusions

        problem, ucs, astar = self._search(conclusions)
        allocation = problem.allocation(astar.goal) if astar.found else {}
        start = initial_facts(self.state, conclusions, self.progress)
        plan = make_plan(self.state, conclusions, allocation, start)
        for line in plan.lines():
            self.log("PLAN", line.strip())
        validation = validate_plan(plan.steps, start).message()
        self.log("PLAN", validation)
        self.plan = list(plan.steps)
        self.reports.append(CycleReport(self.cycles, self.state, tuple(evidence), conclusions,
                                        problem, ucs, astar, allocation, tuple(plan.steps),
                                        tuple(plan.unreachable), validation))
        return self.plan

    def _search(self, conclusions: InferenceResult) -> tuple[AllocationProblem, SearchResult, SearchResult]:
        problem = AllocationProblem(needs_from_conclusions(self.state, conclusions), self.state)
        ucs, astar = uniform_cost_search(problem), astar_search(problem)
        self.log("SEARCH", f"UCS: {ucs.expanded} states expanded, A*: {astar.expanded} "
                           f"states expanded, optimal cost {astar.cost}")
        for line in format_allocation(problem, astar).splitlines():
            if not line.strip().startswith("actions:"):
                self.log("SEARCH", line.strip())
        return problem, ucs, astar

    def _log_evidence(self, evidence: list[Evidence]) -> None:
        for item in evidence:
            note = "-> KB" if item.is_confident else "(ignored: low confidence)"
            self.log(item.source, f"{atom_to_str(item.fact)} {note}")

    def _log_reasoning(self, conclusions: InferenceResult) -> None:
        for derivation in conclusions.derivations:
            if derivation.fact[0] in KEY_PREDICATES:
                self.log("REASONING", str(derivation))

    # ------------------------------------------------------------ acting
    def execute_next(self) -> GroundAction | None:
        """Execute the next action of the plan (None when the plan is finished)."""
        if not self.plan:
            return None
        action = self.plan.pop(0)
        facts = initial_facts(self.state, self.conclusions, self.progress)
        if not action.is_applicable(facts):
            self.log("ACT", f"cannot execute {action}: missing {', '.join(action.missing(facts))}")
            self.plan = []
            return None
        if action.name in ASSIGNING_ACTIONS:
            self.state = self.state.assign(action.args[0], action.args[1])
        self.progress |= {f for f in action.add if f[0] in PROGRESS_PREDICATES}
        self.executed.append(action)
        self.log("ACT", f"{len(self.executed)}. {action}")
        return action
