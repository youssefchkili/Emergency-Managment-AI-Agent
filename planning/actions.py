"""STRIPS actions of the emergency department.

Each ground action has preconditions (facts that must hold), an add list
(facts that become true) and a delete list (facts that become false).
A planning state is a frozenset of facts (the same tuples as everywhere else).

Search (Block 4) decides WHICH resources go to which patient; these actions
describe HOW that configuration is reached, step by step.
"""
from dataclasses import dataclass

from environment.entities import Bed, Doctor
from environment.facts import state_to_facts
from environment.state import HospitalState
from logic.inference import InferenceResult
from logic.terms import Atom, atom_to_str

Facts = frozenset

# Facts produced by the plan that the hospital state does not store; the agent
# keeps them between decision cycles (see Block 6).
PROGRESS_PREDICATES = ("Evaluated", "InBed", "PatientAssignedToICU", "Monitored", "Reevaluated")


@dataclass(frozen=True)
class GroundAction:
    """A fully instantiated action, e.g. AssignDoctor(P1,D1)."""
    name: str
    args: tuple[str, ...]
    preconditions: frozenset
    add: frozenset
    delete: frozenset = frozenset()

    def __str__(self) -> str:
        return f"{self.name}({','.join(self.args)})"

    def missing(self, facts: Facts) -> list[str]:
        """Preconditions that do not hold in ``facts``."""
        return sorted(atom_to_str(p) for p in self.preconditions - facts)

    def is_applicable(self, facts: Facts) -> bool:
        return self.preconditions <= facts

    def apply(self, facts: Facts) -> Facts:
        """Successor state: remove the delete list, then add the add list."""
        return (facts - self.delete) | self.add

    def describe(self) -> str:
        """Readable 'pre / add / del' description."""
        def show(atoms):
            return ", ".join(sorted(atom_to_str(a) for a in atoms)) or "-"
        return f"{self}  pre: {show(self.preconditions)} | add: {show(self.add)} | del: {show(self.delete)}"


def _action(name: str, args: tuple, pre: list[Atom], add: list[Atom], delete: list[Atom] = ()) -> GroundAction:
    return GroundAction(name, args, frozenset(pre), frozenset(add), frozenset(delete))


def assign_doctor(p: str, d: str) -> GroundAction:
    return _action("AssignDoctor", (p, d),
                   pre=[("PatientWaiting", p), ("Available", d)],
                   add=[("DoctorAssigned", p, d), ("NotAvailable", d)],
                   delete=[("Available", d), ("PatientWaiting", p)])


def reserve_icu_bed(p: str, b: str) -> GroundAction:
    return _action("ReserveICUBed", (p, b),
                   pre=[("CriticalRisk", p), ("Available", b), ("Type", b, "ICU")],
                   add=[("BedReserved", p, b), ("NotAvailable", b)],
                   delete=[("Available", b)])


def reserve_er_bed(p: str, b: str) -> GroundAction:
    return _action("ReserveERBed", (p, b),
                   pre=[("Available", b), ("Type", b, "ER")],
                   add=[("BedReserved", p, b), ("NotAvailable", b)],
                   delete=[("Available", b)])


def urgent_evaluation(p: str, d: str) -> GroundAction:
    return _action("UrgentEvaluation", (p, d),
                   pre=[("DoctorAssigned", p, d), ("RequiresUrgentEvaluation", p)],
                   add=[("Evaluated", p)])


def evaluation(p: str, d: str) -> GroundAction:
    return _action("Evaluation", (p, d), pre=[("DoctorAssigned", p, d)], add=[("Evaluated", p)])


def transfer_to_icu(p: str, b: str) -> GroundAction:
    return _action("TransferToICU", (p, b),
                   pre=[("BedReserved", p, b), ("Evaluated", p), ("Type", b, "ICU")],
                   add=[("InBed", p, b), ("PatientAssignedToICU", p)])


def transfer_to_er_bed(p: str, b: str) -> GroundAction:
    return _action("TransferToERBed", (p, b),
                   pre=[("BedReserved", p, b), ("Evaluated", p), ("Type", b, "ER")],
                   add=[("InBed", p, b)])


def start_monitoring(p: str, b: str) -> GroundAction:
    return _action("StartMonitoring", (p, b), pre=[("InBed", p, b)], add=[("Monitored", p)])


def reevaluate(p: str, d: str) -> GroundAction:
    return _action("Reevaluate", (p, d),
                   pre=[("Monitored", p), ("DoctorAssigned", p, d)], add=[("Reevaluated", p)])


def patient_actions(p: str, doctor: str | None, bed: str | None) -> list[GroundAction]:
    """Every ground action for one patient with the resources chosen by Search."""
    actions = []
    if doctor:
        actions += [assign_doctor(p, doctor), urgent_evaluation(p, doctor),
                    evaluation(p, doctor), reevaluate(p, doctor)]
    if bed:
        actions += [reserve_icu_bed(p, bed), reserve_er_bed(p, bed), transfer_to_icu(p, bed),
                    transfer_to_er_bed(p, bed), start_monitoring(p, bed)]
    return actions


def initial_facts(state: HospitalState, conclusions: InferenceResult,
                  progress: frozenset = frozenset()) -> Facts:
    """Planning state: CURRENT environment facts + derived conclusions + plan progress.

    Assignments stored in the hospital state are expressed with the planning
    predicates ``DoctorAssigned(P,D)`` and ``BedReserved(P,B)``, and
    ``PatientWaiting(P)`` means "P has no doctor yet".
    """
    facts = {f for f in state_to_facts(state) if f[0] != "PatientWaiting"}
    facts |= set(conclusions.derived_facts()) | set(progress)
    with_doctor = set()
    for a in state.assignments:
        resource = state.get_resource(a.resource_id)
        if isinstance(resource, Doctor):
            facts.add(("DoctorAssigned", a.patient_id, a.resource_id))
            with_doctor.add(a.patient_id)
        elif isinstance(resource, Bed):
            facts.add(("BedReserved", a.patient_id, a.resource_id))
    facts |= {("PatientWaiting", p.id) for p in state.patients if p.id not in with_doctor}
    return frozenset(facts)
