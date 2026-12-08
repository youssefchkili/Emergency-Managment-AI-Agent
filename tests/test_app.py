"""Tests for the Streamlit web interface (run headless with Streamlit's AppTest)."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def start():
    return AppTest.from_file(APP, default_timeout=120).run()


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_page_loads_before_running():
    at = start()
    assert not at.exception
    assert at.title[0].value == "Emergency Agent"
    assert any("Run the agent" in i.value for i in at.info)


def test_run_complete_scenario():
    at = start()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert metric(at, "Decision cycles") == "1"
    assert any("PROVED" in s.value for s in at.success)          # resolution of RequiresICU(P1)
    assert any("plan is valid" in s.value for s in at.success)


def test_run_with_icu_event_replans():
    at = start()
    at.sidebar.selectbox[0].select("The ICU bed becomes unavailable")
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert metric(at, "Replans") == "1"
    at.radio[0].set_value("Cycle 2 (after a change)").run()
    assert not at.exception


def test_invalid_query_shows_error():
    at = start()
    at.sidebar.button[0].click().run()
    at.text_input[0].input("not a query").run()
    assert any("Not a valid atom" in e.value for e in at.error)
