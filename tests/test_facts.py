"""Tests for the state -> facts translation."""
from environment.facts import diff_facts, fact_to_str, state_to_facts


def as_strings(state):
    return {fact_to_str(f) for f in state_to_facts(state)}


def test_fact_to_str_formats_like_the_pdf():
    assert fact_to_str(("HasSymptom", "P1", "ChestPain")) == "HasSymptom(P1,ChestPain)"
    assert fact_to_str(("Temperature", "P1", 39.0)) == "Temperature(P1,39)"
    assert fact_to_str(("Temperature", "P1", 38.5)) == "Temperature(P1,38.5)"


def test_p1_facts_match_pdf_example(state):
    facts = as_strings(state)
    expected = {
        "Patient(P1)", "Age(P1,72)", "HeartRate(P1,125)", "OxygenSaturation(P1,88)",
        "Temperature(P1,39)", "HasSymptom(P1,ChestPain)",
        "HasSymptom(P1,ShortnessOfBreath)", "LowBloodPressure(P1)", "PatientWaiting(P1)",
    }
    assert expected <= facts


def test_qualitative_facts_from_thresholds(state):
    facts = as_strings(state)
    assert {"Tachycardia(P1)", "LowOxygen(P1)", "HighTemperature(P1)",
            "Tachypnea(P1)", "Elderly(P1)"} <= facts
    # P2 has stable measurements
    assert "LowBloodPressure(P2)" not in facts
    assert "LowOxygen(P2)" not in facts


def test_resource_facts(state):
    facts = as_strings(state)
    assert {"Doctor(D1)", "Specialty(D1,Cardiology)", "Available(D1)",
            "Bed(ICU1)", "Type(ICU1,ICU)", "Available(ICU1)", "Nurse(N1)",
            "Equipment(V1)", "Kind(V1,Ventilator)"} <= facts


def test_assignment_changes_facts(state):
    before = state_to_facts(state)
    after = state_to_facts(state.assign("P1", "D1"))
    added, removed = diff_facts(before, after)
    added_str = {fact_to_str(f) for f in added}
    removed_str = {fact_to_str(f) for f in removed}
    assert {"Assigned(P1,D1)", "NotAvailable(D1)", "UnderTreatment(P1)"} <= added_str
    assert {"Available(D1)", "PatientWaiting(P1)"} <= removed_str
