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

DISCLAIMER = ("Educational simulation only - this program does NOT provide real "
              "medical diagnosis or treatment advice.")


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


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line arguments."""
    parser = argparse.ArgumentParser(description="Emergency management AI agent (simulation)")
    parser.add_argument("scenario", help="scenario JSON file")
    parser.add_argument("--event", action="append", default=[],
                        help="event JSON file to apply (can be repeated)")
    parser.add_argument("--add-patient", action="store_true",
                        help="enter a new patient interactively")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    """Load the scenario, show its representation, then apply events."""
    print(DISCLAIMER)
    state = load_scenario(args.scenario)

    print_section("OBJECTIVES")
    print(describe_objectives())
    print_section(f"INITIAL STATE ({args.scenario})")
    print_state(state)

    if args.add_patient:
        print_section("NEW PATIENT (interactive)")
        new_state = state.add_patient(prompt_patient())
        print_changes(state, new_state)
        state = new_state

    for event_file in args.event:
        for event in load_events(event_file):
            new_state, description = apply_event(state, event)
            print_section(f"EVENT: {description}")
            print_changes(state, new_state)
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
