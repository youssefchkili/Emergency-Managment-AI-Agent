"""Structured interface: JSON scenarios, JSON events and interactive patient entry.

Everything entered here is validated and converted into the internal
representation (entities -> HospitalState -> facts).

Scenario JSON::

    {"patients":  [{"id": "P1", "age": 72, "symptoms": ["ChestPain"],
                    "vitals": {"heart_rate": 125, "systolic_bp": 85, "spo2": 88,
                               "temperature": 39.0, "respiratory_rate": 26},
                    "history": [ <older vitals, oldest first> ]}],
     "doctors":   [{"id": "D1", "specialty": "Cardiology"}],
     "nurses":    [{"id": "N1"}],
     "beds":      [{"id": "ICU1", "type": "ICU"}],
     "equipment": [{"id": "V1", "kind": "Ventilator"}]}

Event JSON (one object or a list of objects)::

    {"type": "new_patient", "patient": {...}}
    {"type": "update_vitals", "patient_id": "P1", "vitals": {...}}
    {"type": "resource_unavailable", "resource_id": "ICU1"}
    {"type": "resource_available", "resource_id": "ICU1"}
"""
import json
from pathlib import Path
from typing import Callable

from environment.entities import BED_TYPES, Bed, Doctor, Equipment, Nurse, Patient, Vitals
from environment.state import HospitalState

# Accepted ranges for measurements: anything outside is treated as an input error.
VITAL_RANGES = {
    "heart_rate": (20, 250),
    "systolic_bp": (40, 250),
    "spo2": (50, 100),
    "temperature": (30.0, 45.0),
    "respiratory_rate": (4, 60),
}
MAX_AGE = 120


# ------------------------------------------------------------------ conversion
def normalize_symptom(text: str) -> str:
    """'chest pain' or 'chest_pain' -> 'ChestPain' (the predicate argument form)."""
    words = text.replace("_", " ").replace("-", " ").split()
    if not words:
        raise ValueError("Empty symptom")
    return "".join(w[0].upper() + w[1:] for w in words)


def vitals_from_dict(data: dict) -> Vitals:
    """Build validated Vitals from a dict with the five measurement keys."""
    values = {}
    for key, (low, high) in VITAL_RANGES.items():
        if key not in data:
            raise ValueError(f"Missing measurement: {key}")
        value = data[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{key} must be a number, got {value!r}")
        if not low <= value <= high:
            raise ValueError(f"{key}={value} is outside the range [{low}, {high}]")
        values[key] = value
    values["temperature"] = float(values["temperature"])
    return Vitals(**values)


def patient_from_dict(data: dict) -> Patient:
    """Build a validated Patient. ``history`` (optional) holds older measurements."""
    patient_id = _required_id(data, "patient")
    age = data.get("age")
    if not isinstance(age, int) or isinstance(age, bool) or not 0 <= age <= MAX_AGE:
        raise ValueError(f"Patient {patient_id}: age must be an integer in [0, {MAX_AGE}]")
    vitals = vitals_from_dict(data.get("vitals", {}))
    older = tuple(vitals_from_dict(v) for v in data.get("history", []))
    symptoms = tuple(normalize_symptom(s) for s in data.get("symptoms", []))
    return Patient(patient_id, age, vitals, symptoms=symptoms, history=older + (vitals,))


def state_from_dict(data: dict) -> HospitalState:
    """Build a HospitalState from a scenario dict."""
    state = HospitalState(
        doctors=tuple(Doctor(_required_id(d, "doctor"), d.get("specialty", "General"))
                      for d in data.get("doctors", [])),
        nurses=tuple(Nurse(_required_id(n, "nurse")) for n in data.get("nurses", [])),
        beds=tuple(Bed(_required_id(b, "bed"), _bed_type(b)) for b in data.get("beds", [])),
        equipment=tuple(Equipment(_required_id(e, "equipment"), e.get("kind", "Unknown"))
                        for e in data.get("equipment", [])),
    )
    _check_unique_ids([r.id for r in state.all_resources()])
    for patient_data in data.get("patients", []):
        state = state.add_patient(patient_from_dict(patient_data))
    return state


def _required_id(data: dict, what: str) -> str:
    value = data.get("id") if isinstance(data, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Each {what} needs a non-empty string 'id'")
    return value.strip()


def _bed_type(data: dict) -> str:
    bed_type = data.get("type")
    if bed_type not in BED_TYPES:
        raise ValueError(f"Bed {data.get('id')}: type must be one of {BED_TYPES}")
    return bed_type


def _check_unique_ids(ids: list[str]) -> None:
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate resource ids: {sorted(duplicates)}")


# ------------------------------------------------------------------ files
def load_json(path: str | Path):
    """Read a JSON file and return its content."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_scenario(path: str | Path) -> HospitalState:
    """Load a scenario JSON file into a HospitalState."""
    return state_from_dict(load_json(path))


def load_events(path: str | Path) -> list[dict]:
    """Load an event file containing one event object or a list of events."""
    content = load_json(path)
    return content if isinstance(content, list) else [content]


# ------------------------------------------------------------------ events
def apply_event(state: HospitalState, event: dict) -> tuple[HospitalState, str]:
    """Apply one event to the state. Return the new state and a description."""
    kind = event.get("type")
    if kind == "new_patient":
        patient = patient_from_dict(event.get("patient", {}))
        return state.add_patient(patient), f"New patient {patient.id} arrived"
    if kind == "update_vitals":
        patient_id = event.get("patient_id")
        vitals = vitals_from_dict(event.get("vitals", {}))
        return state.update_vitals(patient_id, vitals), f"New measurements for {patient_id}"
    if kind == "resource_unavailable":
        resource_id = event.get("resource_id")
        for assignment in [a for a in state.assignments if a.resource_id == resource_id]:
            state = state.release(assignment.patient_id, resource_id)  # the resource leaves
        return state.set_availability(resource_id, False), f"{resource_id} became unavailable"
    if kind == "resource_available":
        resource_id = event.get("resource_id")
        return state.set_availability(resource_id, True), f"{resource_id} became available"
    raise ValueError(f"Unknown event type: {kind!r}")


# ------------------------------------------------------------------ interactive entry
def prompt_patient(ask: Callable[[str], str] | None = None) -> Patient:
    """Ask the user for a patient's data on the command line.

    ``ask`` is the function used to read answers (``input`` by default),
    which makes this function easy to test.
    """
    ask = ask or input
    data = {
        "id": ask("Patient id (e.g. P4): ").strip(),
        "age": _ask_number(ask, "Age: ", int),
        "vitals": {
            "heart_rate": _ask_number(ask, "Heart rate (bpm): ", int),
            "systolic_bp": _ask_number(ask, "Systolic blood pressure (mmHg): ", int),
            "spo2": _ask_number(ask, "Oxygen saturation (%): ", int),
            "temperature": _ask_number(ask, "Temperature (C): ", float),
            "respiratory_rate": _ask_number(ask, "Respiratory rate (/min): ", int),
        },
        "symptoms": [s for s in ask("Symptoms, comma separated: ").split(",") if s.strip()],
    }
    return patient_from_dict(data)


def _ask_number(ask: Callable[[str], str], question: str, number_type: type):
    answer = ask(question).strip()
    try:
        return number_type(answer)
    except ValueError:
        raise ValueError(f"Expected a number for '{question.strip()}', got {answer!r}") from None
