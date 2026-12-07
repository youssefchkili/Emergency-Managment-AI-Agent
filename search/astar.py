"""A* search: expands the state with the lowest f(n) = g(n) + h(n).

h(n) = sum, over the needs not decided yet, of the cheapest option still
available for that need (see ``AllocationProblem.heuristic``). It counts the
unsatisfied requirements and gives more weight to critical patients (their
fallback and waiting penalties are multiplied by the priority). Because it
ignores conflicts between patients it never overestimates, so A* stays optimal.
"""
from search.best_first import SearchResult, best_first_search
from search.problem import AllocationProblem


def astar_search(problem: AllocationProblem) -> SearchResult:
    """Optimal search guided by the cost paid plus the admissible heuristic."""
    return best_first_search(problem, lambda g, state: g + problem.heuristic(state), "A*")
