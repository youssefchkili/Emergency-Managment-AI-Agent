"""Uniform Cost Search: expands the state with the lowest accumulated cost g(n)."""
from search.best_first import SearchResult, best_first_search
from search.problem import AllocationProblem


def uniform_cost_search(problem: AllocationProblem) -> SearchResult:
    """Optimal search guided only by the cost already paid."""
    return best_first_search(problem, lambda g, state: g, "UCS")
