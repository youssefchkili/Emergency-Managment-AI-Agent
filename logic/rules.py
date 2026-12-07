"""Domain rules of the emergency department (simulation rules, not medical guidance).

Each rule is a Horn clause written in plain text and parsed into a ``Rule``.
Lowercase names are variables: ``x`` is a patient, ``p`` a probability.

Qualitative facts such as ``LowOxygen(x)`` or ``Tachycardia(x)`` come from
``environment.facts`` (numeric thresholds). ``ML_Risk`` / ``DL_Risk`` facts
come from the learning components of Block 3.
"""
from logic.terms import parse_rule

RULE_TEXTS = (
    # --- risk from learned evidence (Block 3); listed first so that the
    #     inference trace shows the learned evidence when it is available
    "R1: DL_Risk(x,Medium,p) -> MediumRisk(x)",
    "R2: DL_Risk(x,High,p) -> HighRisk(x)",
    "R3: DL_Risk(x,Critical,p) -> CriticalRisk(x)",
    "R4: ML_Risk(x,Medium,p) -> MediumRisk(x)",
    "R5: ML_Risk(x,High,p) -> HighRisk(x)",
    "R6: ML_Risk(x,Critical,p) -> CriticalRisk(x)",
    # --- risk from symbolic knowledge
    "R7: HasSymptom(x,ChestPain) & LowBloodPressure(x) -> HighRisk(x)",
    "R8: LowOxygen(x) & Tachycardia(x) -> HighRisk(x)",
    "R9: HasSymptom(x,ShortnessOfBreath) & LowOxygen(x) -> HighRisk(x)",
    "R10: HighRisk(x) & LowOxygen(x) & Tachypnea(x) -> CriticalRisk(x)",
    "R11: HighTemperature(x) -> MediumRisk(x)",
    # --- requirements (used by Search in Block 4)
    "R12: HighRisk(x) -> RequiresUrgentEvaluation(x)",
    "R13: CriticalRisk(x) -> RequiresUrgentEvaluation(x)",
    "R14: CriticalRisk(x) -> RequiresICU(x)",
    "R15: HasSymptom(x,ChestPain) & RequiresUrgentEvaluation(x) -> RequiresSpecialist(x,Cardiology)",
    "R16: HighRisk(x) -> RequiresERBed(x)",
    "R17: MediumRisk(x) -> RequiresERBed(x)",
    "R18: HasSymptom(x,AbdominalPain) -> RequiresExamination(x)",
    "R19: Patient(x) -> RequiresDoctor(x)",  # Search checks whether a doctor is already assigned
)

RULES = tuple(parse_rule(text) for text in RULE_TEXTS)
