"""Compare UCS and A* on the same allocation problems.

Run with:  python -m search.compare
"""
from environment.entities import Bed, Doctor, Patient, Vitals
from environment.state import HospitalState
from search.astar import astar_search
from search.best_first import SearchResult
from search.problem import AllocationProblem, PatientNeeds
from search.ucs import uniform_cost_search


def run_both(problem: AllocationProblem) -> list[SearchResult]:
    """Solve the problem with UCS and with A*."""
    return [uniform_cost_search(problem), astar_search(problem)]


def format_table(results: list[SearchResult]) -> str:
    """Comparison table: time, explored states, solution cost."""
    lines = [f"{'algorithm':<10}{'time (ms)':>12}{'expanded':>10}{'generated':>11}{'cost':>8}"]
    for r in results:
        cost = r.cost if r.found else "none"
        lines.append(f"{r.algorithm:<10}{r.seconds * 1000:>12.2f}{r.expanded:>10}"
                     f"{r.generated:>11}{cost:>8}")
    return "\n".join(lines)


def format_allocation(problem: AllocationProblem, result: SearchResult) -> str:
    """One line per patient: doctor and bed received."""
    if not result.found:
        return "  no valid allocation (a critical patient cannot be served)"
    lines = []
    for need in problem.needs:
        chosen = problem.allocation(result.goal)[need.patient_id]
        parts = [f"{kind}={chosen[kind] or 'NONE'}" for kind in ("doctor", "bed") if kind in chosen]
        lines.append(f"  {need.patient_id} [{need.risk}] " + "  ".join(parts))
    lines.append("  actions: " + ", ".join(str(a) for a in result.actions))
    return "\n".join(lines)


def larger_problem() -> AllocationProblem:
    """A busier synthetic department: 7 patients, 4 doctors, 4 beds."""
    vitals = Vitals(100, 110, 95, 37.5, 18)
    risks = ["Critical", "Critical", "High", "High", "Medium", "Medium", "Low"]
    needs = tuple(PatientNeeds(f"Q{i + 1}", risk, doctor=True,
                               specialty="Cardiology" if risk == "Critical" else None,
                               bed={"Critical": "ICU", "High": "ER", "Medium": "ER"}.get(risk))
                  for i, risk in enumerate(risks))
    state = HospitalState(
        patients=tuple(Patient(n.patient_id, 50, vitals) for n in needs),
        doctors=(Doctor("D1", "Cardiology"), Doctor("D2", "General"),
                 Doctor("D3", "General"), Doctor("D4", "Cardiology")),
        beds=(Bed("ICU1", "ICU"), Bed("ER1", "ER"), Bed("ER2", "ER"), Bed("ER3", "ER")),
    )
    return AllocationProblem(needs, state)


def main() -> None:
    problem = larger_problem()
    results = run_both(problem)
    print("Larger synthetic problem (7 patients, 4 doctors, 1 ICU bed, 3 ER beds)")
    print(format_table(results))
    print(format_allocation(problem, results[1]))


if __name__ == "__main__":
    main()
