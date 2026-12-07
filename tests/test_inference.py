"""Tests for the knowledge base and forward chaining."""
from pathlib import Path

import pytest

from environment.interface import apply_event, load_events, load_scenario
from logic.inference import explain, forward_chain, query
from logic.knowledge_base import KnowledgeBase
from logic.terms import parse_atom, parse_rule

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


@pytest.fixture
def base_kb():
    return KnowledgeBase.from_state(load_scenario(SCENARIOS / "base.json"))


def atoms(*texts):
    return {parse_atom(t) for t in texts}


def test_pdf_chain_high_risk_then_urgent_evaluation():
    rules = (parse_rule("R1: HasSymptom(x,ChestPain) & LowBloodPressure(x) -> HighRisk(x)"),
             parse_rule("R2: HighRisk(x) -> RequiresUrgentEvaluation(x)"))
    kb = KnowledgeBase(tuple(atoms("HasSymptom(P1,ChestPain)", "LowBloodPressure(P1)",
                                   "OxygenSaturation(P1,88)")), rules)
    result = forward_chain(kb)
    assert result.derived_facts() == (("HighRisk", "P1"), ("RequiresUrgentEvaluation", "P1"))
    assert result.derivations[0].substitution == {"x": "P1"}


def test_base_scenario_conclusions(base_kb):
    result = forward_chain(base_kb)
    assert atoms("HighRisk(P1)", "CriticalRisk(P1)", "RequiresICU(P1)",
                 "RequiresUrgentEvaluation(P1)", "RequiresSpecialist(P1,Cardiology)",
                 "MediumRisk(P2)", "RequiresERBed(P2)",
                 "RequiresExamination(P3)", "RequiresDoctor(P3)") <= set(result.facts)
    assert not result.holds(("RequiresICU", "P2"))
    assert not result.holds(("RequiresICU", "P3"))
    assert not result.holds(("HighRisk", "P3"))


def test_conclusions_are_derived_not_stored(base_kb):
    assert not base_kb.contains(("RequiresICU", "P1"))
    assert forward_chain(base_kb).holds(("RequiresICU", "P1"))


def test_learned_evidence_leads_to_icu():
    kb = KnowledgeBase((parse_atom("DL_Risk(P7,Critical,0.91)"),))
    result = forward_chain(kb)
    assert result.holds(("CriticalRisk", "P7"))
    assert result.holds(("RequiresICU", "P7"))


def test_ml_high_and_chest_pain_give_specialist():
    kb = KnowledgeBase(tuple(atoms("ML_Risk(P8,High,0.87)", "HasSymptom(P8,ChestPain)")))
    result = forward_chain(kb)
    assert result.holds(("RequiresUrgentEvaluation", "P8"))
    assert result.holds(("RequiresSpecialist", "P8", "Cardiology"))


def test_explain_gives_proof_tree(base_kb):
    lines = explain(("RequiresICU", "P1"), forward_chain(base_kb))
    assert lines[0].startswith("RequiresICU(P1)   by R14")
    assert any("CriticalRisk(P1)" in line for line in lines)
    assert any("[fact]" in line for line in lines)


def test_query_with_variable(base_kb):
    answers = query(forward_chain(base_kb), ("RequiresICU", "x"))
    assert [a["x"] for a in answers] == ["P1"]


def test_kb_tell_retract_and_ask(base_kb):
    kb = base_kb.tell(("ML_Risk", "P2", "High", 0.8))
    assert kb.ask(("ML_Risk", "P2", "r", "p")) == [{"r": "High", "p": 0.8}]
    assert kb.retract("ML_Risk", "P2").ask(("ML_Risk", "x", "r", "p")) == []
    assert len(base_kb.facts) < len(kb.facts)   # original KB unchanged


def test_new_critical_patient_event_updates_conclusions():
    state = load_scenario(SCENARIOS / "base.json")
    (event,) = load_events(SCENARIOS / "events" / "new_critical_patient.json")
    new_state, _ = apply_event(state, event)
    result = forward_chain(KnowledgeBase.from_state(new_state))
    assert result.holds(("RequiresICU", "P4"))


def test_assigned_patient_no_longer_requires_doctor():
    state = load_scenario(SCENARIOS / "base.json").assign("P3", "D2")
    result = forward_chain(KnowledgeBase.from_state(state))
    assert not result.holds(("RequiresDoctor", "P3"))
