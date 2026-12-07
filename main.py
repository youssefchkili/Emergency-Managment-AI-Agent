"""Command-line entry point of the emergency management agent.

Usage examples:
    python main.py scenarios/base.json
    python main.py scenarios/base.json --event scenarios/events/icu_unavailable.json
    python main.py scenarios/base.json --event scenarios/events/new_critical_patient.json@3
    python main.py scenarios/base.json --query "RequiresSpecialist(P1,s)" --add-patient

An event file given as FILE@N happens after N executed actions (default 2).
"""
import argparse
import json
import sys

from agent.agent import EmergencyAgent
from agent.replanning import execute
from environment.facts import fact_to_str, state_to_facts
from environment.interface import load_events, load_scenario, prompt_patient
from environment.objectives import describe_objectives
from logic.knowledge_base import KnowledgeBase
from logic.resolution import prove
from logic.terms import atom_to_str, parse_atom
from logic.unification import substitution_to_str, unify

DISCLAIMER = ("Educational simulation only - this program does NOT provide real "
              "medical diagnosis or treatment advice.")
DEFAULT_QUERIES = ("RequiresICU(P1)", "RequiresICU(P3)", "RequiresSpecialist(P1,s)")
DEFAULT_EVENT_STEP = 2


def print_section(title: str) -> None:
    """Print a visible section header."""
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def parse_event_argument(text: str) -> tuple[str, int]:
    """'file.json@3' -> ('file.json', 3); 'file.json' -> ('file.json', DEFAULT_EVENT_STEP)."""
    path, _, step = text.rpartition("@")
    if path and step.isdigit():
        return path, int(step)
    return text, DEFAULT_EVENT_STEP


def load_timed_events(arguments: list[str]) -> dict[int, list[dict]]:
    """Group the events of every --event argument by the step after which they happen."""
    timed: dict[int, list[dict]] = {}
    for argument in arguments:
        path, step = parse_event_argument(argument)
        timed.setdefault(step, []).extend(load_events(path))
    return timed


def print_knowledge(state) -> None:
    """Environment facts, rules and the unification example (Blocks 1 and 2)."""
    print_section("ENVIRONMENT FACTS")
    print(state.summary())
    for fact in state_to_facts(state):
        print("  " + fact_to_str(fact))
    print_section("KNOWLEDGE BASE RULES")
    for rule in KnowledgeBase().rules:
        print(f"  {rule}")
    print_section("UNIFICATION")
    a = parse_atom("RequiresSpecialist(x,Cardiology)")
    b = parse_atom("RequiresSpecialist(P1,Cardiology)")
    print(f"  unify({atom_to_str(a)}, {atom_to_str(b)}) = {substitution_to_str(unify(a, b))}")


def print_resolution(kb: KnowledgeBase, queries: list[str]) -> None:
    """Prove each query by resolution on the agent's knowledge base."""
    for text in queries:
        print()
        for line in prove(kb, parse_atom(text)).trace():
            print("  " + line)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line arguments."""
    parser = argparse.ArgumentParser(description="Emergency management AI agent (simulation)")
    parser.add_argument("scenario", help="scenario JSON file")
    parser.add_argument("--event", action="append", default=[],
                        help="event JSON file, optionally FILE@STEP (can be repeated)")
    parser.add_argument("--add-patient", action="store_true",
                        help="enter a new patient interactively before the agent starts")
    parser.add_argument("--query", action="append", default=[],
                        help='query to prove by resolution, e.g. "RequiresICU(P1)" (can be repeated)')
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Show the knowledge, then let the agent decide, act and adapt to events."""
    print(DISCLAIMER)
    state = load_scenario(args.scenario)
    events = load_timed_events(args.event)
    for query in args.query:
        parse_atom(query)  # fail early on an invalid query

    print_section("OBJECTIVES")
    print(describe_objectives())
    if args.add_patient:
        print_section("NEW PATIENT (interactive)")
        state = state.add_patient(prompt_patient())
    print_knowledge(state)

    print_section("AGENT: FIRST DECISION")
    agent = EmergencyAgent(state)
    agent.decide()
    print_section("RESOLUTION (on the agent's knowledge base)")
    print_resolution(agent.kb, args.query or list(DEFAULT_QUERIES))
    print_section("AGENT: EXECUTION IN A DYNAMIC ENVIRONMENT")
    execute(agent, events)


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
