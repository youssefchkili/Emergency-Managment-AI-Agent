"""Tests for HospitalState queries and updates."""
import pytest

from environment.entities import IN_ICU, UNDER_TREATMENT, WAITING, Patient, Vitals


def test_initial_state_counts(state):
    assert len(state.patients) == 3
    assert len(state.waiting_patients()) == 3
    assert len(state.available_doctors()) == 2
    assert [b.id for b in state.available_beds("ICU")] == ["ICU1"]


def test_add_patient_returns_new_state(state, p1_vitals):
    new_state = state.add_patient(Patient("P4", 60, p1_vitals))
    assert len(new_state.patients) == 4
    assert len(state.patients) == 3          # old state unchanged
    assert new_state.time == state.time + 1
    assert new_state.get_patient("P4").history == (p1_vitals,)


def test_add_duplicate_patient_fails(state, p1_vitals):
    with pytest.raises(ValueError):
        state.add_patient(Patient("P1", 50, p1_vitals))


def test_update_vitals_appends_history(state):
    worse = Vitals(heart_rate=135, systolic_bp=80, spo2=85, temperature=39.5, respiratory_rate=30)
    new_state = state.update_vitals("P1", worse)
    p1 = new_state.get_patient("P1")
    assert p1.vitals == worse
    assert p1.history[-1] == worse
    assert len(p1.history) == len(state.get_patient("P1").history) + 1


def test_assign_doctor_changes_availability_and_status(state):
    new_state = state.assign("P1", "D1")
    assert not new_state.get_resource("D1").available
    assert new_state.get_patient("P1").status == UNDER_TREATMENT
    assert new_state.resources_of("P1") == ("D1",)
    assert state.get_resource("D1").available  # old state unchanged


def test_assign_icu_bed_puts_patient_in_icu(state):
    new_state = state.assign("P1", "ICU1")
    assert new_state.get_patient("P1").status == IN_ICU
    assert new_state.available_beds("ICU") == ()


def test_cannot_assign_busy_resource(state):
    busy = state.assign("P1", "D1")
    with pytest.raises(ValueError):
        busy.assign("P2", "D1")


def test_release_frees_resource(state):
    new_state = state.assign("P2", "ER1").release("P2", "ER1")
    assert new_state.get_resource("ER1").available
    assert new_state.assignments == ()
    assert new_state.get_patient("P2").status == WAITING


def test_release_updates_status_based_on_remaining_resources(state):
    in_icu = state.assign("P1", "D1").assign("P1", "ICU1")
    assert in_icu.get_patient("P1").status == IN_ICU
    after_icu_left = in_icu.release("P1", "ICU1")
    assert after_icu_left.get_patient("P1").status == UNDER_TREATMENT
    after_all_left = after_icu_left.release("P1", "D1")
    assert after_all_left.get_patient("P1").status == WAITING


def test_release_unknown_assignment_fails(state):
    with pytest.raises(ValueError):
        state.release("P1", "D1")


def test_set_availability(state):
    new_state = state.set_availability("ICU1", False)
    assert new_state.available_beds("ICU") == ()


def test_unknown_ids_raise_key_error(state):
    with pytest.raises(KeyError):
        state.get_patient("P99")
    with pytest.raises(KeyError):
        state.set_availability("X1", False)


def test_invalid_status_rejected(state):
    with pytest.raises(ValueError):
        state.set_patient_status("P1", "flying")
    assert state.get_patient("P1").status == WAITING


def test_summary_mentions_counts(state):
    text = state.summary()
    assert "3 waiting" in text and "free ICU beds: 1" in text
