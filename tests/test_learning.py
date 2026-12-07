"""Tests for the datasets, the ML and DL models and the bridge to the Knowledge Base."""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from environment.interface import load_scenario
from learning import dl_model, ml_model
from learning.bridge import CONFIDENCE_THRESHOLD, Evidence, add_evidence, collect_evidence
from learning.data_generation import (
    RISK_LEVELS, SEQUENCE_STEPS, TABULAR_FEATURES, generate_sequences, generate_tabular,
)
from logic.inference import forward_chain
from logic.knowledge_base import KnowledgeBase

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"


@pytest.fixture(scope="module")
def base_state():
    return load_scenario(SCENARIOS / "base.json")


# ------------------------------------------------------------------ datasets
def test_tabular_dataset_shape_and_balance():
    X, y = generate_tabular(n=400)
    assert X.shape == (400, len(TABULAR_FEATURES))
    counts = Counter(y)
    assert set(counts) == set(RISK_LEVELS)
    assert min(counts.values()) > 70                 # roughly balanced classes


def test_datasets_are_reproducible():
    assert np.array_equal(generate_tabular(n=50)[0], generate_tabular(n=50)[0])
    assert np.array_equal(generate_sequences(n=20)[0], generate_sequences(n=20)[0])


def test_sequence_dataset_shape():
    X, y = generate_sequences(n=40)
    assert X.shape == (40, SEQUENCE_STEPS, 3)
    assert set(y) == set(RISK_LEVELS)


# ------------------------------------------------------------------ ML
def test_ml_models_are_compared_and_useful():
    _, best, results = ml_model.train_and_compare()
    assert set(results) == {"DecisionTree", "RandomForest", "LogisticRegression", "KNN"}
    assert best in results
    assert results[best]["f1"] > 0.75


def test_ml_predict_p1(base_state):
    level, probability = ml_model.predict(base_state.get_patient("P1"))
    assert level in ("High", "Critical")
    assert 0 < probability <= 1


def test_ml_predict_stable_patient_is_low_or_medium(base_state):
    level, _ = ml_model.predict(base_state.get_patient("P3"))
    assert level in ("Low", "Medium")


# ------------------------------------------------------------------ DL
def test_lstm_beats_last_step_baseline():
    _, _, _, results = dl_model.train_and_evaluate()
    lstm = results["LSTM (5 time steps)"]["f1"]
    baseline = results["Baseline (last step)"]["f1"]
    assert lstm > 0.85
    assert lstm > baseline + 0.1


def test_dl_detects_p1_deterioration(base_state):
    level, probability = dl_model.predict(base_state.get_patient("P1").history)
    assert level == "Critical"
    assert probability >= CONFIDENCE_THRESHOLD


def test_dl_still_critical_after_p1_deteriorates(base_state):
    from environment.interface import apply_event, load_events
    (event,) = load_events(SCENARIOS / "events" / "p1_deteriorates.json")
    worse, _ = apply_event(base_state, event)
    assert dl_model.predict(worse.get_patient("P1").history)[0] == "Critical"


def test_dl_needs_enough_history(base_state):
    assert dl_model.predict(base_state.get_patient("P3").history) is None


def test_history_padding(base_state):
    history = base_state.get_patient("P1").history[-3:]
    array = dl_model.history_to_array(history)
    assert array.shape == (SEQUENCE_STEPS, 3)
    assert (array[0] == array[2]).all()          # padded with the first measurement


# ------------------------------------------------------------------ bridge
def fake_ml(patient):
    return ("High", 0.87) if patient.id == "P1" else ("Low", 0.55)


def fake_dl(history):
    return ("Critical", 0.91) if len(history) >= 5 else None


def test_collect_evidence_with_fake_models(base_state):
    evidence = collect_evidence(base_state, fake_ml, fake_dl)
    facts = {e.fact for e in evidence}
    assert ("ML_Risk", "P1", "High", 0.87) in facts
    assert ("DL_Risk", "P1", "Critical", 0.91) in facts
    assert not any(e.source == "DL" and e.patient_id == "P3" for e in evidence)


def test_only_confident_evidence_enters_kb(base_state):
    kb = add_evidence(KnowledgeBase.from_state(base_state),
                      collect_evidence(base_state, fake_ml, fake_dl))
    assert kb.contains(("DL_Risk", "P1", "Critical", 0.91))
    assert not kb.contains(("ML_Risk", "P3", "Low", 0.55))     # below the threshold


def test_new_evidence_replaces_old():
    kb = KnowledgeBase((("DL_Risk", "P1", "High", 0.7),))
    kb = add_evidence(kb, [Evidence("P1", "DL", "Critical", 0.9)])
    assert kb.ask(("DL_Risk", "P1", "l", "p")) == [{"l": "Critical", "p": 0.9}]


def test_dl_evidence_leads_to_icu_requirement():
    kb = add_evidence(KnowledgeBase((("Patient", "P9"),)), [Evidence("P9", "DL", "Critical", 0.91)])
    result = forward_chain(kb)
    assert result.holds(("CriticalRisk", "P9"))
    assert result.holds(("RequiresICU", "P9"))


def test_real_models_end_to_end(base_state):
    kb = add_evidence(KnowledgeBase.from_state(base_state), collect_evidence(base_state))
    assert forward_chain(kb).holds(("RequiresICU", "P1"))
