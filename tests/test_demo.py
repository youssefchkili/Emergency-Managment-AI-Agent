"""Tests for the demonstration script."""
from demo import SCENARIOS, main, run_scenario, save_log


def silent(_line):
    pass


def test_complete_scenario_shows_every_stage():
    log = "\n".join(run_scenario("complete", output=silent))
    for tag in ("[INPUT]", "[ML]", "[DL]", "[REASONING]", "[SEARCH]", "[PLAN]",
                "[RESOLUTION]", "[ACT]", "[DONE]"):
        assert tag in log
    assert "RequiresICU(P1) is PROVED" in log
    assert "[EVENT]" not in log


def test_every_dynamic_scenario_replans():
    for key in ("icu", "new-patient", "deterioration", "doctor"):
        log = "\n".join(run_scenario(key, output=silent))
        assert "[EVENT]" in log and "[REPLAN]" in log, key


def test_pause_waits_before_cycles_and_events():
    calls = []
    run_scenario("icu", output=silent, wait=lambda: calls.append(1))
    assert len(calls) == 3   # first cycle, the event, the new cycle


def test_logs_are_saved(tmp_path, capsys):
    main(["-s", "icu", "--logs", str(tmp_path)])
    text = (tmp_path / "icu.txt").read_text(encoding="utf-8")
    assert "DYNAMIC SCENARIO A" in text and "[REPLAN]" in text
    assert "log saved" in capsys.readouterr().out
    assert save_log(tmp_path, "x", ["a"]).read_text(encoding="utf-8") == "a\n"
    assert set(SCENARIOS) == {"complete", "icu", "new-patient", "deterioration", "doctor"}
