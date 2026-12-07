"""Bridge between the learning components and the Knowledge Base.

Predictions become symbolic facts, exactly as in the project statement:
``ML_Risk(P1,High,0.87)`` and ``DL_Risk(P1,Critical,0.91)``. Only predictions
whose probability reaches CONFIDENCE_THRESHOLD are inserted: weak evidence is
ignored. The rules of Block 2 then turn these facts into ``HighRisk`` or
``CriticalRisk`` and, for example, ``RequiresICU``.
"""
from dataclasses import dataclass
from typing import Callable

from environment.entities import Patient, Vitals
from environment.state import HospitalState
from logic.knowledge_base import KnowledgeBase
from logic.terms import Atom

CONFIDENCE_THRESHOLD = 0.6

MLPredictor = Callable[[Patient], tuple[str, float]]
DLPredictor = Callable[[tuple[Vitals, ...]], tuple[str, float] | None]


@dataclass(frozen=True)
class Evidence:
    """One prediction about one patient."""
    patient_id: str
    source: str          # "ML" or "DL"
    level: str
    probability: float

    @property
    def fact(self) -> Atom:
        return (f"{self.source}_Risk", self.patient_id, self.level, self.probability)

    @property
    def is_confident(self) -> bool:
        return self.probability >= CONFIDENCE_THRESHOLD


def _default_ml() -> MLPredictor:
    from learning.ml_model import predict
    return predict


def _default_dl() -> DLPredictor:
    from learning.dl_model import predict
    return predict


def collect_evidence(state: HospitalState, ml_predict: MLPredictor | None = None,
                     dl_predict: DLPredictor | None = None) -> list[Evidence]:
    """Run the ML model (current vitals) and the DL model (history) on every patient."""
    ml_predict = ml_predict or _default_ml()
    dl_predict = dl_predict or _default_dl()
    evidence = []
    for patient in state.patients:
        level, probability = ml_predict(patient)
        evidence.append(Evidence(patient.id, "ML", level, probability))
        temporal = dl_predict(patient.history)
        if temporal is not None:
            evidence.append(Evidence(patient.id, "DL", *temporal))
    return evidence


def add_evidence(kb: KnowledgeBase, evidence: list[Evidence]) -> KnowledgeBase:
    """Replace older ML/DL facts of these patients by the new confident predictions."""
    for item in evidence:
        kb = kb.retract(f"{item.source}_Risk", item.patient_id)
    return kb.tell(*(item.fact for item in evidence if item.is_confident))
