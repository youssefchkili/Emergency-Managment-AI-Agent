"""Resource allocation formulated as a state-space search problem.

Input: the requirements derived by the reasoning component (Block 2, with the
ML/DL evidence of Block 3) and the free resources of the current state.

* **Slots**: each patient need is a slot, e.g. "P1 needs a doctor (Cardiology)"
  or "P1 needs an ICU bed". Slots are ordered by priority (Critical first).
* **State**: the tuple of choices already made, one per handled slot
  (a resource id, or None when the need is left unserved).
* **Initial state**: ``()`` - nothing decided yet.
* **Actions**: for the next slot, ``AssignDoctor(P,D)``, ``ReserveICUBed(P,B)``,
  ``ReserveERBed(P,B)`` with a FREE resource not used yet in this state, or
  ``LeaveDoctorUnassigned(P)`` / ``LeaveBedUnassigned(P)``. ICU beds are only
  offered to patients that the reasoning says require the ICU.
* **Transition**: append the chosen resource to the state.
* **Goal test**: every slot decided AND every critical patient received a doctor
  and a bed. No resource can be used twice, by construction of the actions.
* **Cost** (sum of action costs), meaningful for an emergency department:
    - 1 for every assignment (using a resource is not free);
    - UNMET_PENALTY x priority for a need left unserved (the patient waits,
      and waiting is worse the more critical the patient is);
    - fallback penalties x priority when a weaker resource replaces the right
      one (ER bed instead of ICU bed, general doctor instead of specialist);
    - SCARCE_USE_PENALTY when a specialist is used for a patient who does not
      need one (they may be missing for the next critical patient).
"""
from dataclasses import dataclass

from environment.entities import Bed, Doctor, ER_BED, ICU_BED
from environment.objectives import RISK_PRIORITY
from environment.state import HospitalState
from logic.inference import InferenceResult, query

DOCTOR, BED = "doctor", "bed"
GENERAL = "General"
BASE_COST = 1
UNMET_PENALTY = 10
SPECIALTY_PENALTY = 3
ICU_FALLBACK_PENALTY = 4
SCARCE_USE_PENALTY = 2

State = tuple  # chosen resource id (or None) for each handled slot


@dataclass(frozen=True)
class PatientNeeds:
    """What one patient still needs, as concluded by the reasoning."""
    patient_id: str
    risk: str
    doctor: bool
    specialty: str | None
    bed: str | None          # "ICU", "ER" or None

    @property
    def priority(self) -> int:
        return RISK_PRIORITY[self.risk]


@dataclass(frozen=True)
class Slot:
    needs: PatientNeeds
    kind: str                # DOCTOR or BED


@dataclass(frozen=True)
class Action:
    name: str
    patient_id: str
    resource_id: str | None
    cost: int

    def __str__(self) -> str:
        args = self.patient_id if self.resource_id is None else f"{self.patient_id},{self.resource_id}"
        return f"{self.name}({args})"


def risk_of(patient_id: str, result: InferenceResult) -> str:
    """Highest risk level concluded for a patient (Low if none)."""
    for level in ("Critical", "High", "Medium"):
        if result.holds((f"{level}Risk", patient_id)):
            return level
    return "Low"


def needs_from_conclusions(state: HospitalState, result: InferenceResult) -> tuple[PatientNeeds, ...]:
    """Unsatisfied requirements of every patient, most urgent first."""
    needs = []
    for patient in state.patients:
        pid = patient.id
        assigned = [state.get_resource(r) for r in state.resources_of(pid)]
        has_doctor = any(isinstance(r, Doctor) for r in assigned)
        has_bed = any(isinstance(r, Bed) for r in assigned)
        specialties = [answer["s"] for answer in query(result, ("RequiresSpecialist", pid, "s"))]
        bed = ICU_BED if result.holds(("RequiresICU", pid)) else (
            ER_BED if result.holds(("RequiresERBed", pid)) else None)
        item = PatientNeeds(
            patient_id=pid,
            risk=risk_of(pid, result),
            doctor=result.holds(("RequiresDoctor", pid)) and not has_doctor,
            specialty=specialties[0] if specialties and not has_doctor else None,
            bed=None if has_bed else bed,
        )
        if item.doctor or item.bed:
            needs.append(item)
    return tuple(sorted(needs, key=lambda n: (-n.priority, n.patient_id)))


class AllocationProblem:
    """Search problem: assign free doctors and beds to the patients' needs."""

    def __init__(self, needs: tuple[PatientNeeds, ...], state: HospitalState,
                 require_critical: bool = True):
        self.needs = needs
        self.doctors = state.available_doctors()
        self.beds = state.available_beds()
        self.require_critical = require_critical
        self.slots = tuple(Slot(n, kind) for n in needs
                           for kind, wanted in ((DOCTOR, n.doctor), (BED, n.bed)) if wanted)
        self.initial_state: State = ()

    # ------------------------------------------------------------ search interface
    def is_goal(self, state: State) -> bool:
        """All slots decided; when ``require_critical`` is True, critical patients must be served."""
        if len(state) != len(self.slots):
            return False
        if not self.require_critical:
            return True
        return all(choice is not None for slot, choice in zip(self.slots, state)
                   if slot.needs.risk == "Critical")

    def actions(self, state: State) -> list[Action]:
        """Possible decisions for the next slot (only free, unused resources)."""
        if len(state) == len(self.slots):
            return []
        return self._options(self.slots[len(state)], set(state))

    def result(self, state: State, action: Action) -> State:
        """Transition model: record the decision for the current slot."""
        return state + (action.resource_id,)

    def heuristic(self, state: State) -> int:
        """Admissible estimate: cheapest option for each remaining slot.

        Conflicts between remaining slots are ignored (two of them may pick the
        same resource), so the estimate can only be lower than the true cost.
        """
        used = set(state)
        return sum(min(a.cost for a in self._options(slot, used))
                   for slot in self.slots[len(state):])

    # ------------------------------------------------------------ helpers
    def _options(self, slot: Slot, used: set) -> list[Action]:
        needs, p = slot.needs, slot.needs.priority
        if slot.kind == DOCTOR:
            options = [Action("AssignDoctor", needs.patient_id, d.id, self._doctor_cost(d, needs))
                       for d in self.doctors if d.id not in used]
            options.append(Action("LeaveDoctorUnassigned", needs.patient_id, None, UNMET_PENALTY * p))
        else:
            options = [Action(f"Reserve{b.type}Bed", needs.patient_id, b.id, self._bed_cost(b, needs))
                       for b in self.beds
                       if b.id not in used and (b.type != ICU_BED or needs.bed == ICU_BED)]
            options.append(Action("LeaveBedUnassigned", needs.patient_id, None, UNMET_PENALTY * p))
        return options

    @staticmethod
    def _doctor_cost(doctor: Doctor, needs: PatientNeeds) -> int:
        if needs.specialty and doctor.specialty != needs.specialty:
            return BASE_COST + SPECIALTY_PENALTY * needs.priority
        if not needs.specialty and doctor.specialty != GENERAL:
            return BASE_COST + SCARCE_USE_PENALTY
        return BASE_COST

    @staticmethod
    def _bed_cost(bed: Bed, needs: PatientNeeds) -> int:
        if needs.bed == ICU_BED and bed.type != ICU_BED:
            return BASE_COST + ICU_FALLBACK_PENALTY * needs.priority
        return BASE_COST

    def allocation(self, state: State) -> dict[str, dict[str, str | None]]:
        """Readable result: {patient: {"doctor": id or None, "bed": id or None}}."""
        result = {n.patient_id: {} for n in self.needs}
        for slot, choice in zip(self.slots, state):
            result[slot.needs.patient_id][slot.kind] = choice
        return result
