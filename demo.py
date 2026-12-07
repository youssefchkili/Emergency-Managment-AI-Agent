"""Demonstration of the integrated emergency agent (for the project presentation).

Scenarios (all start from scenarios/base.json, the example of the statement):
    complete       patient information -> predictions -> reasoning -> allocation -> plan
    icu            the ICU bed becomes unavailable during execution
    new-patient    a second critical patient arrives during execution
    deterioration  P2's measurements get worse during execution
    doctor         the cardiologist D1 leaves during execution

Usage:
    python demo.py                          # every scenario, one after the other
    python demo.py -s icu                   # one scenario
    python demo.py --pause                  # wait for Enter at each decision and event
    python demo.py --logs docs/demo/logs    # also save one log file per scenario
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent.agent import EmergencyAgent
from agent.replanning import execute
from environment.interface import load_events, load_scenario
from environment.state import HospitalState
from logic.resolution import prove

ROOT = Path(__file__).resolve().parent
BASE_SCENARIO = ROOT / "scenarios" / "base.json"
EVENTS_DIR = ROOT / "scenarios" / "events"
EVENT_STEP = 2  # the event happens after this many executed actions
DISCLAIMER = "Educational simulation only - no real medical diagnosis or treatment advice."
PAUSE_TAGS = ("[CYCLE]", "[EVENT] ")


@dataclass(frozen=True)
class Scenario:
    title: str
    story: str
    event_file: str | None
    look_for: str


SCENARIOS = {
    "complete": Scenario(
        "Complete scenario", "Three patients arrive; nothing unexpected happens.", None,
        "ML/DL evidence enters the KB, reasoning derives RequiresICU(P1), A* gives ICU1 and "
        "the cardiologist to P1, the planner orders the actions, the agent executes them."),
    "icu": Scenario(
        "Dynamic scenario A - ICU unavailable",
        "After two actions, the only ICU bed goes out of service.", "icu_unavailable.json",
        "the validator finds that ReserveICUBed(P1,ICU1) can no longer be executed; "
        "the agent replans and P1 receives an emergency bed instead."),
    "new-patient": Scenario(
        "Dynamic scenario B - new critical patient",
        "After two actions, P4 (80 years, chest pain, SpO2 84%) arrives.",
        "new_critical_patient.json",
        "the new conclusions (+RequiresICU(P4)) change the requirements; the agent "
        "recomputes the allocation for the two critical patients sharing one ICU bed."),
    "deterioration": Scenario(
        "Dynamic scenario C - patient deterioration",
        "After two actions, three new measurements show that P2 is getting worse.",
        "p2_deteriorates.json",
        "ML and DL are re-run on the new measurements, P2 becomes HighRisk then "
        "CriticalRisk, and each change of requirements triggers a new plan."),
    "doctor": Scenario(
        "Dynamic scenario D - doctor unavailable",
        "After two actions, the cardiologist D1 (already treating P1) leaves.",
        "doctor_unavailable.json",
        "P1 loses its doctor, the remaining plan becomes invalid, and the agent assigns D2."),
}


def describe_state(state: HospitalState) -> list[str]:
    """Readable description of the input: patients and resources."""
    lines = ["Patients:"]
    for p in state.patients:
        v = p.vitals
        lines.append(f"  {p.id}: {p.age} y, HR {v.heart_rate}, BP {v.systolic_bp}, SpO2 {v.spo2}%, "
                     f"T {v.temperature}C, RR {v.respiratory_rate}, symptoms: "
                     f"{', '.join(p.symptoms) or '-'} ({len(p.history)} measurements)")
    doctors = ", ".join(f"{d.id} ({d.specialty})" for d in state.doctors)
    beds = ", ".join(f"{b.id} ({b.type})" for b in state.beds)
    lines += [f"Doctors: {doctors}", f"Beds: {beds}"]
    return lines


def run_scenario(key: str, output: Callable[[str], None] = print,
                 wait: Callable[[], None] | None = None) -> list[str]:
    """Run one scenario; return every printed line (the scenario log)."""
    scenario = SCENARIOS[key]
    lines: list[str] = []

    def emit(line: str) -> None:
        if wait and line.startswith(PAUSE_TAGS) and not line.startswith(("[EVENT] +", "[EVENT] -")):
            wait()
        lines.append(line)
        output(line)

    for line in ["=" * 78, scenario.title.upper(), "=" * 78, DISCLAIMER,
                 f"Story: {scenario.story}", f"Look for: {scenario.look_for}", ""]:
        emit(line)
    state = load_scenario(BASE_SCENARIO)
    for line in describe_state(state) + [""]:
        emit(line)

    agent = EmergencyAgent(state, output=emit)
    agent.decide()
    if key == "complete":
        emit("")
        for line in prove(agent.kb, ("RequiresICU", "P1")).trace():
            emit(f"[RESOLUTION] {line}")
    events = {EVENT_STEP: load_events(EVENTS_DIR / scenario.event_file)} if scenario.event_file else {}
    execute(agent, events)
    emit("")
    return lines


def save_log(directory: Path, key: str, lines: list[str]) -> Path:
    """Write a scenario log to ``directory/<key>.txt``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demonstration of the emergency agent")
    parser.add_argument("-s", "--scenario", choices=list(SCENARIOS), action="append",
                        help="scenario to run (can be repeated; default: all)")
    parser.add_argument("--pause", action="store_true",
                        help="wait for Enter before each decision cycle and each event")
    parser.add_argument("--logs", type=Path, help="folder where one log per scenario is saved")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    wait = (lambda: input("   ... press Enter to continue ...")) if args.pause else None
    for key in args.scenario or list(SCENARIOS):
        lines = run_scenario(key, wait=wait)
        if args.logs:
            print(f"(log saved to {save_log(args.logs, key, lines)})\n")


if __name__ == "__main__":
    main()
