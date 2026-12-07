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


def test_main_reports_missing_file(capsys):
    code = main(["does_not_exist.json"])
    assert code == 1
    assert "Error" in capsys.readouterr().err
