"""Objectives of the intelligent agent.

They describe what a good decision looks like. The Search component (Block 4)
will turn them into a goal test and a cost function, and the Planning
component (Block 5) will respect them when ordering actions.
"""
from dataclasses import dataclass

# Priority of each risk level: higher number = must be served first.
RISK_PRIORITY = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}


@dataclass(frozen=True)
class Objective:
    """One objective of the agent. ``hard`` objectives must never be violated."""
    name: str
    description: str
    hard: bool


OBJECTIVES = (
    Objective("PrioritizeCritical",
              "Critical patients are served before less urgent patients.", hard=True),
    Objective("SatisfyRequirements",
              "Each patient receives the resources the reasoning says they require "
              "(for example an ICU bed and a cardiologist).", hard=True),
    Objective("NoDoubleAssignment",
              "A resource is never assigned to two patients at the same time.", hard=True),
    Objective("ReduceWaitingTime",
              "Patients, weighted by their risk, wait as little as possible.", hard=False),
    Objective("EfficientUse",
              "Scarce resources (ICU beds, specialists) are not used when a simpler "
              "resource is enough.", hard=False),
)


def describe_objectives() -> str:
    """Readable list of the objectives, hard constraints first."""
    ordered = sorted(OBJECTIVES, key=lambda o: not o.hard)
    return "\n".join(
        f"  [{'hard' if o.hard else 'soft'}] {o.name}: {o.description}" for o in ordered
    )
