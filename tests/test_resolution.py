"""Tests for resolution refutation."""
from pathlib import Path

import pytest

from environment.interface import load_scenario
from logic.knowledge_base import KnowledgeBase
from logic.resolution import clause_to_str, prove
from logic.terms import parse_atom, parse_rule

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


@pytest.fixture
def base_kb():
    return KnowledgeBase.from_state(load_scenario(SCENARIOS / "base.json"))


def test_clause_format():
    assert clause_to_str((("CriticalRisk", "x"),), ("RequiresICU", "x")) == \
        "~CriticalRisk(x) | RequiresICU(x)"
    assert clause_to_str(()) == "[]"


def test_requires_icu_p1_is_proved(base_kb):
    result = prove(base_kb, ("RequiresICU", "P1"))
    assert result.proved
    assert result.proof[0].goal == "~RequiresICU(P1)"
    assert result.proof[0].used.startswith("R14:")
    assert result.proof[-1].resolvent == "[]"
    assert "PROVED" in result.trace()[-1]


def test_requires_icu_p3_is_not_provable(base_kb):
    result = prove(base_kb, ("RequiresICU", "P3"))
    assert not result.proved
    assert result.proof == []
    assert result.attempts                     # it did try some resolutions
    assert "NOT provable" in result.trace()[-1]


def test_query_with_variable_returns_binding(base_kb):
    result = prove(base_kb, parse_atom("RequiresSpecialist(P1,s)"))
    assert result.proved
    assert result.answer == ("RequiresSpecialist", "P1", "Cardiology")


def test_pdf_learning_evidence_example():
    kb = KnowledgeBase((parse_atom("DL_Risk(P1,Critical,0.91)"),))
    result = prove(kb, ("RequiresICU", "P1"))
    assert result.proved
    assert [s.used.split(":")[0] for s in result.proof] == ["R14", "R11", "fact"]


def test_backtracking_finds_second_rule():
    rules = (parse_rule("A1: Never(x) -> Goal(x)"), parse_rule("A2: Base(x) -> Goal(x)"))
    kb = KnowledgeBase((("Base", "P1"),), rules)
    result = prove(kb, ("Goal", "P1"))
    assert result.proved
    assert [s.used.split(":")[0] for s in result.proof] == ["A2", "fact"]
    assert len(result.attempts) == 3           # A1 dead end, then A2, then the fact


def test_depth_limit_stops_recursive_rules():
    rules = (parse_rule("L1: Loop(x) -> Loop(x)"),)
    result = prove(KnowledgeBase((), rules), ("Loop", "P1"), max_depth=5)
    assert not result.proved
