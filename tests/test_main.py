"""Tests for the command-line entry point and the objectives."""
from pathlib import Path

from environment.objectives import OBJECTIVES, RISK_PRIORITY, describe_objectives
from main import DEFAULT_EVENT_STEP, main, parse_event_argument

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"
BASE = str(SCENARIOS / "base.json")
EVENTS = SCENARIOS / "events"


def run_cli(capsys, *args):
    code = main([BASE, *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_objectives_defined():
    names = {o.name for o in OBJECTIVES}
    assert {"PrioritizeCritical", "NoDoubleAssignment", "ReduceWaitingTime"} <= names
    assert RISK_PRIORITY["Critical"] > RISK_PRIORITY["High"] > RISK_PRIORITY["Low"]
    assert describe_objectives().startswith("  [hard]")


def test_event_argument_parsing():
    assert parse_event_argument("a.json@3") == ("a.json", 3)
    assert parse_event_argument("a.json") == ("a.json", DEFAULT_EVENT_STEP)


def test_full_scenario_output(capsys):
    code, out, _ = run_cli(capsys)
    assert code == 0
    assert "does NOT provide real medical" in out
    assert "HasSymptom(P1,ChestPain)" in out                      # environment facts
    assert "{x/P1}" in out                                         # unification
    assert "[DL] DL_Risk(P1,Critical," in out                      # learning
    assert "[REASONING] RequiresICU(P1)  <= R14" in out            # deduction
    assert "RequiresICU(P1) is PROVED" in out                      # resolution
    assert "RequiresICU(P3) is NOT provable" in out
    assert "RequiresSpecialist(P1,Cardiology) is PROVED" in out
    assert "[SEARCH] P1 [Critical] doctor=D1  bed=ICU1" in out     # search
    assert "[PLAN] 1. AssignDoctor(P1,D1)" in out                  # planning
    assert "[PLAN] plan is valid" in out
    assert "[ACT] 4. TransferToICU(P1,ICU1)" in out                # execution
    assert "[DONE]" in out


def test_custom_and_invalid_queries(capsys):
    code, out, _ = run_cli(capsys, "--query", "RequiresERBed(P2)")
    assert code == 0 and "RequiresERBed(P2) is PROVED" in out
    code, _, err = run_cli(capsys, "--query", "not a query")
    assert code == 1 and "Not a valid atom" in err


def test_icu_unavailable_triggers_replanning(capsys):
    code, out, _ = run_cli(capsys, "--event", str(EVENTS / "icu_unavailable.json"))
    after = out.split("[EVENT]", 1)[1]
    assert code == 0
    assert "[CHECK] remaining plan is obsolete" in after
    assert "[REPLAN]" in after
    assert "ReserveERBed(P1," in after


def test_new_patient_event_changes_requirements(capsys):
    code, out, _ = run_cli(capsys, "--event", str(EVENTS / "new_critical_patient.json") + "@1")
    assert code == 0
    assert "+RequiresICU(P4)" in out
    assert out.index("[ACT] 1.") < out.index("[EVENT] New patient P4") < out.index("[ACT] 2.")


def test_interactive_patient(monkeypatch, capsys):
    answers = iter(["P5", "68", "120", "85", "90", "39", "24", "chest pain, fever"])
    monkeypatch.setattr("builtins.input", lambda _question: next(answers))
    code, out, _ = run_cli(capsys, "--add-patient")
    assert code == 0 and "HasSymptom(P5,ChestPain)" in out


def test_interactive_patient_errors(monkeypatch, capsys):
    answers = iter(["P5", "200", "120", "85", "90", "39", "24", "fever"])
    monkeypatch.setattr("builtins.input", lambda _question: next(answers))
    code, _, err = run_cli(capsys, "--add-patient")
    assert code == 1 and "age must be" in err

    def no_more_input(_question):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_more_input)
    code, _, err = run_cli(capsys, "--add-patient")
    assert code == 1 and "input ended" in err


def test_missing_file(capsys):
    assert main(["does_not_exist.json"]) == 1
    assert "Error" in capsys.readouterr().err
