"""State of the emergency environment at one moment.

``HospitalState`` is immutable: every update returns a NEW state and leaves the
old one unchanged. This makes it safe for Search and Planning to explore many
alternative states later, and it lets the agent compare a state before and
after an event.
"""
from dataclasses import dataclass, replace

from environment.entities import (
    ER_BED, ICU_BED, IN_ICU, PATIENT_STATUSES, UNDER_TREATMENT, WAITING,
    Assignment, Bed, Doctor, Equipment, Nurse, Patient, Vitals,
)

# Names of the HospitalState fields that hold resources.
RESOURCE_FIELDS = ("doctors", "nurses", "beds", "equipment")


@dataclass(frozen=True)
class HospitalState:
    """Patients, resources and assignments of the emergency department."""
    patients: tuple[Patient, ...] = ()
    doctors: tuple[Doctor, ...] = ()
    nurses: tuple[Nurse, ...] = ()
    beds: tuple[Bed, ...] = ()
    equipment: tuple[Equipment, ...] = ()
    assignments: tuple[Assignment, ...] = ()
    time: int = 0  # increases by one each time the state changes

    # ------------------------------------------------------------ queries
    def get_patient(self, patient_id: str) -> Patient:
        """Return the patient with this id, or raise KeyError."""
        for patient in self.patients:
            if patient.id == patient_id:
                return patient
        raise KeyError(f"Unknown patient: {patient_id}")

    def get_resource(self, resource_id: str) -> Doctor | Nurse | Bed | Equipment:
        """Return the doctor, nurse, bed or equipment with this id, or raise KeyError."""
        for resource in self.all_resources():
            if resource.id == resource_id:
                return resource
        raise KeyError(f"Unknown resource: {resource_id}")

    def all_resources(self) -> tuple:
        """Every resource of the department, whatever its kind."""
        return self.doctors + self.nurses + self.beds + self.equipment

    def waiting_patients(self) -> tuple[Patient, ...]:
        """Patients that have not started treatment yet."""
        return tuple(p for p in self.patients if p.status == WAITING)

    def available_doctors(self, specialty: str | None = None) -> tuple[Doctor, ...]:
        """Free doctors, optionally only those of one specialty."""
        return tuple(
            d for d in self.doctors
            if d.available and (specialty is None or d.specialty == specialty)
        )

    def available_beds(self, bed_type: str | None = None) -> tuple[Bed, ...]:
        """Free beds, optionally only those of one type (ER or ICU)."""
        return tuple(
            b for b in self.beds
            if b.available and (bed_type is None or b.type == bed_type)
        )

    def resources_of(self, patient_id: str) -> tuple[str, ...]:
        """Ids of the resources currently assigned to a patient."""
        return tuple(a.resource_id for a in self.assignments if a.patient_id == patient_id)

    def summary(self) -> str:
        """Short human-readable description of the state."""
        return (
            f"t={self.time} | patients: {len(self.patients)} "
            f"({len(self.waiting_patients())} waiting) | "
            f"free doctors: {len(self.available_doctors())}/{len(self.doctors)} | "
            f"free ER beds: {len(self.available_beds(ER_BED))} | "
            f"free ICU beds: {len(self.available_beds(ICU_BED))} | "
            f"assignments: {len(self.assignments)}"
        )

    # ------------------------------------------------------------ updates
    def add_patient(self, patient: Patient) -> "HospitalState":
        """Return a new state with one more patient."""
        if any(p.id == patient.id for p in self.patients):
            raise ValueError(f"Patient {patient.id} already exists")
        if patient.status not in PATIENT_STATUSES:
            raise ValueError(f"Invalid status: {patient.status}")
        if not patient.history:
            patient = replace(patient, history=(patient.vitals,))
        return self._next(patients=self.patients + (patient,))

    def update_vitals(self, patient_id: str, vitals: Vitals) -> "HospitalState":
        """Return a new state where the patient has a new measurement."""
        patient = self.get_patient(patient_id)
        updated = replace(patient, vitals=vitals, history=patient.history + (vitals,))
        return self._replace_patient(updated)

    def set_patient_status(self, patient_id: str, status: str) -> "HospitalState":
        """Return a new state where the patient has a new status."""
        if status not in PATIENT_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        patient = self.get_patient(patient_id)
        return self._replace_patient(replace(patient, status=status))

    def set_availability(self, resource_id: str, available: bool) -> "HospitalState":
        """Return a new state where a resource becomes available or unavailable."""
        self.get_resource(resource_id)  # raises KeyError if unknown
        changes = {
            field_name: tuple(
                replace(r, available=available) if r.id == resource_id else r
                for r in getattr(self, field_name)
            )
            for field_name in RESOURCE_FIELDS
        }
        return self._next(**changes)

    def assign(self, patient_id: str, resource_id: str) -> "HospitalState":
        """Assign a free resource to a patient.

        The resource becomes unavailable. A waiting patient becomes
        "under treatment", or "in ICU" when the resource is an ICU bed.
        """
        patient = self.get_patient(patient_id)
        resource = self.get_resource(resource_id)
        if not resource.available:
            raise ValueError(f"Resource {resource_id} is not available")

        state = self.set_availability(resource_id, False)
        state = replace(state, assignments=state.assignments + (Assignment(patient_id, resource_id),))
        if isinstance(resource, Bed) and resource.type == ICU_BED:
            return state.set_patient_status(patient_id, IN_ICU)
        if patient.status == WAITING:
            return state.set_patient_status(patient_id, UNDER_TREATMENT)
        return state

    def release(self, patient_id: str, resource_id: str) -> "HospitalState":
        """Free a resource that was assigned to a patient and update patient status."""
        assignment = Assignment(patient_id, resource_id)
        if assignment not in self.assignments:
            raise ValueError(f"{resource_id} is not assigned to {patient_id}")
        remaining = tuple(a for a in self.assignments if a != assignment)
        state = replace(self, assignments=remaining).set_availability(resource_id, True)
        remaining_resources = [state.get_resource(r) for r in state.resources_of(patient_id)]
        if any(isinstance(r, Bed) and r.type == ICU_BED for r in remaining_resources):
            new_status = IN_ICU
        elif remaining_resources:
            new_status = UNDER_TREATMENT
        else:
            new_status = WAITING
        return state.set_patient_status(patient_id, new_status)

    # ------------------------------------------------------------ helpers
    def _replace_patient(self, updated: Patient) -> "HospitalState":
        patients = tuple(updated if p.id == updated.id else p for p in self.patients)
        return self._next(patients=patients)

    def _next(self, **changes) -> "HospitalState":
        """Build the next state: apply the changes and advance the clock."""
        return replace(self, time=self.time + 1, **changes)
