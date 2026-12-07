"""Command-line entry point of the emergency management agent.

Usage examples:
    python main.py scenarios/base.json
    python main.py scenarios/base.json --event scenarios/events/icu_unavailable.json
    python main.py scenarios/base.json --add-patient
"""
import argparse
import json
import sys

from environment.facts import diff_facts, fact_to_str, state_to_facts
from environment.interface import apply_event, load_events, load_scenario, prompt_patient
from environment.objectives import describe_objectives
from environment.state import HospitalState
from learning.bridge import Evidence, add_evidence, collect_evidence
from logic.inference import InferenceResult, forward_chain
from logic.knowledge_base import KnowledgeBase
from logic.resolution import prove
from logic.terms import atom_to_str, parse_atom
from logic.unification import substitution_to_str, unify
from search.compare import format_allocation, format_table, run_both
from search.problem import AllocationProblem, needs_from_conclusions
from planning.actions import initial_facts
from planning.planner import make_plan
from planning.validator import validate_plan

DISCLAIMER = ("Educational simulation only - this program does NOT provide real "
              "medical diagnosis or treatment advice.")
DEFAULT_QUERIES = ("RequiresICU(P1)", "RequiresICU(P3)", "RequiresSpecialist(P1,s)")


def print_section(title: str) -> None:
    """Print a visible section header."""
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def print_state(state: HospitalState) -> None:
    """Print the state summary and every fact of the knowledge representation."""
    print(state.summary())
    for fact in state_to_facts(state):
        print("  " + fact_to_str(fact))


def print_changes(before: HospitalState, after: HospitalState) -> None:
    """Print the facts added and removed by a change of state."""
    added, removed = diff_facts(state_to_facts(before), state_to_facts(after))
    for fact in added:
        print("  + " + fact_to_str(fact))
    for fact in removed:
        print("  - " + fact_to_str(fact))
    print(after.summary())


def print_unification_example() -> None:
    """The unification example of the project statement."""
    a, b = parse_atom("RequiresSpecialist(x,Cardiology)"), parse_atom("RequiresSpecialist(P1,Cardiology)")
    print(f"unify({atom_to_str(a)}, {atom_to_str(b)}) = {substitution_to_str(unify(a, b))}")


def build_kb(state: HospitalState) -> tuple[KnowledgeBase, list[Evidence]]:
    """KB describing the state, enriched with the ML/DL predictions."""
    evidence = collect_evidence(state)
    return add_evidence(KnowledgeBase.from_state(state), evidence), evidence


def print_evidence(evidence: list[Evidence]) -> None:
    """Print each prediction and whether it entered the Knowledge Base."""
    for item in evidence:
        status = "-> added to KB" if item.is_confident else "(ignored: low confidence)"
        print(f"  {atom_to_str(item.fact):<32} {status}")


def print_reasoning(result: InferenceResult) -> None:
    """Print every derived fact with the rule and substitution that produced it."""
    for derivation in result.derivations:
        print("  " + str(derivation))


def print_reasoning_changes(before: InferenceResult, after: InferenceResult) -> None:
    """Print conclusions gained or lost after a change of the environment."""
    added, removed = diff_facts(list(before.derived_facts()), list(after.derived_facts()))
    for fact in added:
        print("  + " + atom_to_str(fact))
    for fact in removed:
        print("  - " + atom_to_str(fact))
    if not added and not removed:
        print("  (no change in the conclusions)")


def print_resolution(kb: KnowledgeBase, queries: list[str]) -> None:
    """Prove each query by resolution and print the trace."""
    for text in queries:
        print()
        for line in prove(kb, parse_atom(text)).trace():
            print("  " + line)


def print_search(state: HospitalState, conclusions: InferenceResult) -> dict:
    """Formulate the allocation problem from the conclusions, solve it with UCS and A*.

    Return the allocation selected by A* (empty if no valid allocation exists).
    """
    problem = AllocationProblem(needs_from_conclusions(state, conclusions), state)
    for need in problem.needs:
        wanted = [f"doctor ({need.specialty or 'any'})" if need.doctor else "",
                  f"{need.bed} bed" if need.bed else ""]
        print(f"  {need.patient_id} [{need.risk}] needs: " + ", ".join(w for w in wanted if w))
    results = run_both(problem)
    print(format_table(results))
    print("Selected allocation (A*):")
    print(format_allocation(problem, results[1]))
    return problem.allocation(results[1].goal) if results[1].found else {}


def print_plan(state: HospitalState, conclusions: InferenceResult, allocation: dict) -> None:
    """Build the action plan for the allocation and check it with the validator."""
    start = initial_facts(state, conclusions)
    plan = make_plan(state, conclusions, allocation, start)
    print("\n".join(plan.lines()))
    print("Validation: " + validate_plan(plan.steps, start).message())


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line arguments."""
    parser = argparse.ArgumentParser(description="Emergency management AI agent (simulation)")
    parser.add_argument("scenario", help="scenario JSON file")
    parser.add_argument("--event", action="append", default=[],
                        help="event JSON file to apply (can be repeated)")
    parser.add_argument("--add-patient", action="store_true",
                        help="enter a new patient interactively")
    parser.add_argument("--query", action="append", default=[],
                        help='query to prove by resolution, e.g. "RequiresICU(P1)" (can be repeated)')
    return parser.parse_args(argv)


def show_initial(state: HospitalState, args: argparse.Namespace) -> InferenceResult:
    """Print the environment, the reasoning and the resolution proofs."""
    print_section("OBJECTIVES")
    print(describe_objectives())
    print_section(f"INITIAL STATE ({args.scenario})")
    print_state(state)
    print_section("KNOWLEDGE BASE RULES")
    for rule in KnowledgeBase().rules:
        print(f"  {rule}")
    print_section("UNIFICATION")
    print_unification_example()
    print_section("LEARNING (ML: current vitals, DL: evolution)")
    kb, evidence = build_kb(state)
    print_evidence(evidence)
    print_section("REASONING (forward chaining)")
    result = forward_chain(kb)
    print_reasoning(result)
    print_section("RESOLUTION")
    print_resolution(kb, args.query or list(DEFAULT_QUERIES))
    print_section("SEARCH (resource allocation)")
    allocation = print_search(state, result)
    print_section("PLAN (ordered actions)")
    print_plan(state, result, allocation)
    return result


def apply_change(state: HospitalState, new_state: HospitalState, title: str,
                 conclusions: InferenceResult) -> InferenceResult:
    """Print what an environment change does to the facts and to the conclusions."""
    print_section(title)
    print_changes(state, new_state)
    kb, evidence = build_kb(new_state)
    print("Learning update:")
    print_evidence(evidence)
    new_conclusions = forward_chain(kb)
    print("Reasoning update:")
    print_reasoning_changes(conclusions, new_conclusions)
    print("Search update:")
    allocation = print_search(new_state, new_conclusions)
    print("Plan update:")
    print_plan(new_state, new_conclusions, allocation)
    return new_conclusions


def run(args: argparse.Namespace) -> None:
    """Load the scenario, show its representation and reasoning, then apply events."""
    print(DISCLAIMER)
    state = load_scenario(args.scenario)
    conclusions = show_initial(state, args)

    if args.add_patient:
        print_section("NEW PATIENT (interactive)")
        new_state = state.add_patient(prompt_patient())
        conclusions = apply_change(state, new_state, "NEW PATIENT ADDED", conclusions)
        state = new_state

    for event_file in args.event:
        for event in load_events(event_file):
            new_state, description = apply_event(state, event)
            conclusions = apply_change(state, new_state, f"EVENT: {description}", conclusions)
            state = new_state


def main(argv: list[str] | None = None) -> int:
    """Run the CLI. Return 0 on success, 1 on invalid input."""
    args = parse_args(argv)
    try:
        run(args)
    except EOFError:
        print("\nError: input ended before all patient data was entered", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
