"""Entities of the emergency department.

All entities are frozen dataclasses: they are never modified in place.
To change one, build a new copy with ``dataclasses.replace``.
"""
from dataclasses import dataclass

# Patient status values
WAITING = "waiting"
UNDER_TREATMENT = "under_treatment"
IN_ICU = "in_icu"
PATIENT_STATUSES = (WAITING, UNDER_TREATMENT, IN_ICU)

# Bed types
ER_BED = "ER"
ICU_BED = "ICU"
BED_TYPES = (ER_BED, ICU_BED)


@dataclass(frozen=True)
class Vitals:
    """One set of physiological measurements taken at a given moment."""
    heart_rate: int          # beats per minute
    systolic_bp: int         # mmHg
    spo2: int                # oxygen saturation, %
    temperature: float       # degrees Celsius
    respiratory_rate: int    # breaths per minute


@dataclass(frozen=True)
class Patient:
    """A patient with current vitals, symptoms and the history of measurements.

    ``history`` holds every measurement in time order; its last element is
    always equal to ``vitals`` (the current measurement).
    """
    id: str
    age: int
    vitals: Vitals
    symptoms: tuple[str, ...] = ()
    history: tuple[Vitals, ...] = ()
    status: str = WAITING


@dataclass(frozen=True)
class Doctor:
    """A doctor with a medical specialty."""
    id: str
    specialty: str
    available: bool = True


@dataclass(frozen=True)
class Nurse:
    """A nurse."""
    id: str
    available: bool = True


@dataclass(frozen=True)
class Bed:
    """An emergency (ER) or intensive care (ICU) bed."""
    id: str
    type: str
    available: bool = True


@dataclass(frozen=True)
class Equipment:
    """A piece of medical equipment (ventilator, cardiac monitor, ...)."""
    id: str
    kind: str
    available: bool = True


@dataclass(frozen=True)
class Assignment:
    """Records that a resource (doctor, nurse, bed, equipment) serves a patient."""
    patient_id: str
    resource_id: str
