"""Plan validation: simulate the plan and check every precondition.

A plan is valid in a state if each action is applicable at the moment it is
executed. The validator is also used by the agent (Block 6) to detect that
the remaining part of a plan became obsolete after the environment changed.
"""
from dataclasses import dataclass

from planning.actions import Facts, GroundAction


@dataclass(frozen=True)
class Validation:
    valid: bool
    failed_step: int | None = None        # 1-based index of the first failing action
    failed_action: str | None = None
    missing: tuple[str, ...] = ()
    final_facts: Facts = frozenset()

    def message(self) -> str:
        if self.valid:
            return "plan is valid: every precondition holds when its action is executed"
        return (f"step {self.failed_step} {self.failed_action} cannot be executed: "
                f"missing {', '.join(self.missing)}")


def validate_plan(steps: list[GroundAction], facts: Facts) -> Validation:
    """Execute the plan on ``facts`` and stop at the first unsatisfied precondition."""
    for index, action in enumerate(steps, start=1):
        if not action.is_applicable(facts):
            return Validation(False, index, str(action), tuple(action.missing(facts)), facts)
        facts = action.apply(facts)
    return Validation(True, final_facts=facts)
