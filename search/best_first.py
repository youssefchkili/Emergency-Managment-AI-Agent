"""Generic best-first graph search, shared by Uniform Cost Search and A*.

The frontier is a priority queue ordered by ``priority(g, state)``: UCS uses
f(n) = g(n), A* uses f(n) = g(n) + h(n). States are expanded once.
"""
import heapq
import time
from dataclasses import dataclass, field
from itertools import count
from typing import Callable

from search.problem import Action, AllocationProblem, State


@dataclass
class SearchResult:
    """Outcome of a search run, with the measures used to compare algorithms."""
    algorithm: str
    goal: State | None
    actions: list[Action] = field(default_factory=list)
    cost: int | None = None
    expanded: int = 0
    generated: int = 0
    seconds: float = 0.0

    @property
    def found(self) -> bool:
        return self.goal is not None


def best_first_search(problem: AllocationProblem, priority: Callable[[int, State], float],
                      name: str) -> SearchResult:
    """Expand the frontier node with the lowest priority until a goal is reached."""
    start = time.perf_counter()
    tie_breaker = count()
    frontier = [(priority(0, problem.initial_state), next(tie_breaker), 0, problem.initial_state, [])]
    explored = set()
    result = SearchResult(name, goal=None, generated=1)

    while frontier:
        _, _, g, state, path = heapq.heappop(frontier)
        if state in explored:
            continue
        explored.add(state)
        result.expanded += 1
        if problem.is_goal(state):
            result.goal, result.actions, result.cost = state, path, g
            break
        for action in problem.actions(state):
            child = problem.result(state, action)
            if child not in explored:
                child_g = g + action.cost
                heapq.heappush(frontier, (priority(child_g, child), next(tie_breaker),
                                          child_g, child, path + [action]))
                result.generated += 1

    result.seconds = time.perf_counter() - start
    return result
