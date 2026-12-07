"""Tests for the command-line entry point and the objectives."""
from pathlib import Path

from environment.objectives import OBJECTIVES, RISK_PRIORITY, describe_objectives
from main import main

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


def test_objectives_defined():
    names = {o.name for o in OBJECTIVES}
    assert {"PrioritizeCritical", "NoDoubleAssignment", "ReduceWaitingTime"} <= names
    assert RISK_PRIORITY["Critical"] > RISK_PRIORITY["High"] > RISK_PRIORITY["Low"]
    assert describe_objectives().startswith("  [hard]")


def test_main_prints_state_and_facts(capsys):
    code = main([str(SCENARIOS / "base.json")])
    out = capsys.readouterr().out
    assert code == 0
    assert "does NOT provide real medical" in out
    assert "HasSymptom(P1,ChestPain)" in out
    assert "Available(ICU1)" in out


def test_main_applies_event(capsys):
    code = main([str(SCENARIOS / "base.json"),
                 "--event", str(SCENARIOS / "events" / "icu_unavailable.json")])
    out = capsys.readouterr().out
    assert code == 0
    assert "EVENT: ICU1 became unavailable" in out
    assert "+ NotAvailable(ICU1)" in out
    assert "- Available(ICU1)" in out


def test_main_handles_early_end_of_input(monkeypatch, capsys):
    answers = iter(["P5", "68"])

    def fake_input(_question):
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    code = main([str(SCENARIOS / "base.json"), "--add-patient"])
    assert code == 1
    assert "input ended" in capsys.readouterr().err


def test_main_rejects_invalid_patient(monkeypatch, capsys):
    answers = iter(["P5", "200", "120", "85", "90", "39", "24", "fever"])
    monkeypatch.setattr("builtins.input", lambda _question: next(answers))
    assert main([str(SCENARIOS / "base.json"), "--add-patient"]) == 1
    assert "age must be" in capsys.readouterr().err


def test_main_prints_reasoning_and_resolution(capsys):
    assert main([str(SCENARIOS / "base.json")]) == 0
    out = capsys.readouterr().out
    assert "{x/P1}" in out                                   # unification example
    assert "RequiresICU(P1)  <= R14" in out                  # forward chaining trace
    assert "RequiresICU(P1) is PROVED" in out
    assert "RequiresICU(P3) is NOT provable" in out
    assert "RequiresSpecialist(P1,Cardiology) is PROVED" in out


def test_main_custom_query(capsys):
    assert main([str(SCENARIOS / "base.json"), "--query", "RequiresERBed(P2)"]) == 0
    out = capsys.readouterr().out
    assert "RequiresERBed(P2) is PROVED" in out
    assert "RequiresICU(P3)" not in out.split("=== RESOLUTION")[1]


def test_main_invalid_query(capsys):
    assert main([str(SCENARIOS / "base.json"), "--query", "not a query"]) == 1
    assert "Not a valid atom" in capsys.readouterr().err


def test_main_event_updates_conclusions(capsys):
    code = main([str(SCENARIOS / "base.json"),
                 "--event", str(SCENARIOS / "events" / "new_critical_patient.json")])
    out = capsys.readouterr().out.split("EVENT:")[1]
    assert code == 0
    assert "+ RequiresICU(P4)" in out


def test_main_prints_search_and_reacts_to_icu_loss(capsys):
    code = main([str(SCENARIOS / "base.json"),
                 "--event", str(SCENARIOS / "events" / "icu_unavailable.json")])
    initial, after_event = capsys.readouterr().out.split("EVENT:")
    assert code == 0
    assert "P1 [Critical] doctor=D1  bed=ICU1" in initial
    assert "P1 [Critical] doctor=D1  bed=ER" in after_event


def test_main_prints_valid_plan(capsys):
    assert main([str(SCENARIOS / "base.json")]) == 0
    out = capsys.readouterr().out
    assert "1. AssignDoctor(P1,D1)" in out
    assert "TransferToICU(P1,ICU1)" in out
    assert "Validation: plan is valid" in out


def test_main_reports_missing_file(capsys):
    code = main(["does_not_exist.json"])
    assert code == 1
    assert "Error" in capsys.readouterr().err
