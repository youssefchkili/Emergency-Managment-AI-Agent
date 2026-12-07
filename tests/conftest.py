"""Shared test fixtures: a small hospital built from the PDF example."""
import pytest

from environment.entities import Bed, Doctor, Equipment, Nurse, Patient, Vitals
from environment.state import HospitalState


@pytest.fixture
def p1_vitals() -> Vitals:
    """P1 from the PDF: tachycardia, low blood pressure, low SpO2, fever."""
    return Vitals(heart_rate=125, systolic_bp=85, spo2=88, temperature=39.0, respiratory_rate=26)


@pytest.fixture
def state(p1_vitals: Vitals) -> HospitalState:
    """Three patients, two doctors, two ER beds, one ICU bed."""
    stable = Vitals(heart_rate=80, systolic_bp=120, spo2=98, temperature=37.0, respiratory_rate=16)
    hospital = HospitalState(
        doctors=(Doctor("D1", "Cardiology"), Doctor("D2", "General")),
        nurses=(Nurse("N1"),),
        beds=(Bed("ER1", "ER"), Bed("ER2", "ER"), Bed("ICU1", "ICU")),
        equipment=(Equipment("V1", "Ventilator"),),
    )
    hospital = hospital.add_patient(
        Patient("P1", 72, p1_vitals, symptoms=("ChestPain", "ShortnessOfBreath")))
    hospital = hospital.add_patient(Patient("P2", 45, stable, symptoms=("Fever",)))
    return hospital.add_patient(Patient("P3", 30, stable, symptoms=("AbdominalPain",)))
