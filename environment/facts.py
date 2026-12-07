"""Translate a HospitalState into symbolic facts (predicates).

A fact is a tuple: ``("HasSymptom", "P1", "ChestPain")``, printed as
``HasSymptom(P1,ChestPain)``. The first element is the predicate name, the
others are its arguments.

Numeric measurements are turned into qualitative facts here (for example
SpO2 below 92 gives ``LowOxygen(P1)``), so that the logic engine of Block 2
only has to deal with symbols. All thresholds are named constants below.
"""
from environment.entities import IN_ICU, UNDER_TREATMENT, WAITING, Patient
from environment.state import HospitalState

Fact = tuple

# Clinical-style thresholds (simulation values, not medical guidance).
TACHYCARDIA_HR = 110        # heart rate above -> Tachycardia
LOW_SYSTOLIC_BP = 90        # systolic BP below -> LowBloodPressure
LOW_SPO2 = 92               # oxygen saturation below -> LowOxygen
FEVER_TEMPERATURE = 38.0    # temperature at or above -> HighTemperature
TACHYPNEA_RR = 22           # respiratory rate above -> Tachypnea
ELDERLY_AGE = 65            # age at or above -> Elderly

STATUS_PREDICATES = {
    WAITING: "PatientWaiting",
    UNDER_TREATMENT: "UnderTreatment",
    IN_ICU: "InICU",
}


def fact_to_str(fact: Fact) -> str:
    """Format a fact as ``Predicate(arg1,arg2)``."""
    name, *args = fact
    return f"{name}({','.join(_format_value(a) for a in args)})"


def _format_value(value) -> str:
    """Print 39.0 as 39 and keep other values as they are."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def patient_facts(patient: Patient) -> list[Fact]:
    """Facts describing one patient: identity, measurements, symptoms, status."""
    pid, v = patient.id, patient.vitals
    facts = [
        ("Patient", pid),
        ("Age", pid, patient.age),
        ("HeartRate", pid, v.heart_rate),
        ("BloodPressure", pid, v.systolic_bp),
        ("OxygenSaturation", pid, v.spo2),
        ("Temperature", pid, v.temperature),
        ("RespiratoryRate", pid, v.respiratory_rate),
        (STATUS_PREDICATES[patient.status], pid),
    ]
    facts += [("HasSymptom", pid, symptom) for symptom in patient.symptoms]
    facts += qualitative_facts(patient)
    return facts


def qualitative_facts(patient: Patient) -> list[Fact]:
    """Facts obtained by comparing measurements with the thresholds."""
    pid, v = patient.id, patient.vitals
    checks = [
        ("Elderly", patient.age >= ELDERLY_AGE),
        ("Tachycardia", v.heart_rate > TACHYCARDIA_HR),
        ("LowBloodPressure", v.systolic_bp < LOW_SYSTOLIC_BP),
        ("LowOxygen", v.spo2 < LOW_SPO2),
        ("HighTemperature", v.temperature >= FEVER_TEMPERATURE),
        ("Tachypnea", v.respiratory_rate > TACHYPNEA_RR),
    ]
    return [(name, pid) for name, is_true in checks if is_true]


def resource_facts(state: HospitalState) -> list[Fact]:
    """Facts describing doctors, nurses, beds and equipment."""
    facts = []
    for d in state.doctors:
        facts += [("Doctor", d.id), ("Specialty", d.id, d.specialty)]
    for n in state.nurses:
        facts.append(("Nurse", n.id))
    for b in state.beds:
        facts += [("Bed", b.id), ("Type", b.id, b.type)]
    for e in state.equipment:
        facts += [("Equipment", e.id), ("Kind", e.id, e.kind)]
    for r in state.all_resources():
        facts.append(("Available", r.id) if r.available else ("NotAvailable", r.id))
    return facts


def assignment_facts(state: HospitalState) -> list[Fact]:
    """``Assigned(P,R)`` for every assignment."""
    return [("Assigned", a.patient_id, a.resource_id) for a in state.assignments]


def state_to_facts(state: HospitalState) -> list[Fact]:
    """All facts describing the current state of the environment."""
    facts = []
    for patient in state.patients:
        facts += patient_facts(patient)
    return facts + resource_facts(state) + assignment_facts(state)


def diff_facts(before: list[Fact], after: list[Fact]) -> tuple[list[Fact], list[Fact]]:
    """Return (added, removed) facts between two fact lists, in stable order."""
    before_set, after_set = set(before), set(after)
    added = [f for f in after if f not in before_set]
    removed = [f for f in before if f not in after_set]
    return added, removed
