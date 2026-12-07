"""Tests for JSON loading, events and interactive patient entry."""
from pathlib import Path

import pytest

from environment.entities import IN_ICU
from environment.facts import fact_to_str, state_to_facts
from environment.interface import (
    apply_event, load_events, load_scenario, normalize_symptom, patient_from_dict,
    prompt_patient, state_from_dict, vitals_from_dict,
)

SCENARIOS = Path(__file__).resolve().parent.parent / "scenarios"
GOOD_VITALS = {"heart_rate": 80, "systolic_bp": 120, "spo2": 98,
               "temperature": 37, "respiratory_rate": 16}


@pytest.fixture
def base_state():
    return load_scenario(SCENARIOS / "base.json")


def test_load_base_scenario(base_state):
    assert [p.id for p in base_state.patients] == ["P1", "P2", "P3"]
    assert len(base_state.doctors) == 2
    assert [b.id for b in base_state.available_beds("ICU")] == ["ICU1"]
    p1 = base_state.get_patient("P1")
    assert len(p1.history) == 5                    # 4 older measurements + current
    assert p1.history[-1] == p1.vitals
    assert [v.heart_rate for v in p1.history] == [105, 112, 118, 125, 132]


def test_scenario_becomes_facts(base_state):
    facts = {fact_to_str(f) for f in state_to_facts(base_state)}
    assert {"HasSymptom(P1,ChestPain)", "LowBloodPressure(P1)",
            "Specialty(D1,Cardiology)", "Type(ICU1,ICU)"} <= facts


def test_normalize_symptom():
    assert normalize_symptom("chest pain") == "ChestPain"
    assert normalize_symptom("shortness_of_breath") == "ShortnessOfBreath"
    assert normalize_symptom("Fever") == "Fever"


def test_vitals_validation():
    assert vitals_from_dict(GOOD_VITALS).temperature == 37.0
    with pytest.raises(ValueError):
        vitals_from_dict({**GOOD_VITALS, "spo2": 120})
    with pytest.raises(ValueError):
        vitals_from_dict({k: v for k, v in GOOD_VITALS.items() if k != "heart_rate"})
    with pytest.raises(ValueError):
        vitals_from_dict({**GOOD_VITALS, "heart_rate": "fast"})


def test_patient_validation():
    with pytest.raises(ValueError):
        patient_from_dict({"id": "P9", "age": -3, "vitals": GOOD_VITALS})
    with pytest.raises(ValueError):
        patient_from_dict({"age": 30, "vitals": GOOD_VITALS})


def test_invalid_scenario_rejected():
    with pytest.raises(ValueError):
        state_from_dict({"beds": [{"id": "B1", "type": "Sofa"}]})
    with pytest.raises(ValueError):
        state_from_dict({"doctors": [{"id": "X"}], "beds": [{"id": "X", "type": "ER"}]})


def test_event_icu_unavailable(base_state):
    (event,) = load_events(SCENARIOS / "events" / "icu_unavailable.json")
    new_state, text = apply_event(base_state, event)
    assert new_state.available_beds("ICU") == ()
    assert "ICU1" in text


def test_event_new_critical_patient(base_state):
    (event,) = load_events(SCENARIOS / "events" / "new_critical_patient.json")
    new_state, _ = apply_event(base_state, event)
    assert new_state.get_patient("P4").age == 80
    assert len(new_state.waiting_patients()) == 4


def test_event_p1_deteriorates(base_state):
    (event,) = load_events(SCENARIOS / "events" / "p1_deteriorates.json")
    new_state, _ = apply_event(base_state, event)
    p1 = new_state.get_patient("P1")
    assert p1.vitals.spo2 == 84
    assert len(p1.history) == 6


def test_event_resource_available_again(base_state):
    busy, _ = apply_event(base_state, {"type": "resource_unavailable", "resource_id": "D1"})
    free, _ = apply_event(busy, {"type": "resource_available", "resource_id": "D1"})
    assert free.get_resource("D1").available


def test_unknown_event_rejected(base_state):
    with pytest.raises(ValueError):
        apply_event(base_state, {"type": "earthquake"})


def test_prompt_patient_builds_patient():
    answers = iter(["P5", "68", "120", "85", "90", "39", "24", "chest pain, fever"])
    patient = prompt_patient(lambda _question: next(answers))
    assert patient.id == "P5"
    assert patient.vitals.spo2 == 90
    assert patient.symptoms == ("ChestPain", "Fever")


def test_prompt_patient_rejects_bad_number():
    answers = iter(["P5", "old"])
    with pytest.raises(ValueError):
        prompt_patient(lambda _question: next(answers))


def test_assign_icu_after_loading(base_state):
    assert base_state.assign("P1", "ICU1").get_patient("P1").status == IN_ICU
