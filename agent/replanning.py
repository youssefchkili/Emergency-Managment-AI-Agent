"""Dynamic environment: react to events that happen while a plan is executed.

When an event arrives the agent:
1. updates its environment representation (new state);
2. runs learning and reasoning again on the new state;
3. checks whether the REMAINING plan is still executable (plan validator) and
   whether the patients' risks or requirements changed;
4. if the plan became obsolete or the requirements changed, it starts a new
   decision cycle (new search, new plan) instead of continuing the old plan.
"""
from agent.agent import KEY_PREDICATES, EmergencyAgent
from environment.facts import diff_facts, fact_to_str, state_to_facts
from environment.interface import apply_event
from logic.inference import InferenceResult
from planning.actions import initial_facts
from planning.validator import validate_plan

MAX_STEPS = 100  # safety limit for the execution loop


def requirement_changes(before: InferenceResult, after: InferenceResult) -> list[str]:
    """Risk / requirement conclusions gained (+) or lost (-)."""
    def key_facts(result):
        return [f for f in result.derived_facts() if f[0] in KEY_PREDICATES]
    added, removed = diff_facts(key_facts(before), key_facts(after))
    return [f"+{fact_to_str(f)}" for f in added] + [f"-{fact_to_str(f)}" for f in removed]


def handle_event(agent: EmergencyAgent, event: dict) -> bool:
    """Apply an event; replan if needed. Return True when the agent replanned."""
    old_facts = state_to_facts(agent.state)
    agent.state, description = apply_event(agent.state, event)
    agent.log("EVENT", description)
    added, removed = diff_facts(old_facts, state_to_facts(agent.state))
    for fact in added:
        agent.log("EVENT", f"+ {fact_to_str(fact)}")
    for fact in removed:
        agent.log("EVENT", f"- {fact_to_str(fact)}")

    new_conclusions, _ = agent.think()
    changes = requirement_changes(agent.conclusions, new_conclusions)
    check = validate_plan(agent.plan, initial_facts(agent.state, new_conclusions, agent.progress))

    if check.valid and not changes:
        agent.log("CHECK", "remaining plan still valid and requirements unchanged -> continue")
        agent.conclusions = new_conclusions
        return False
    if not check.valid:
        agent.log("CHECK", f"remaining plan is obsolete: {check.message()}")
    if changes:
        agent.log("CHECK", "requirements changed: " + ", ".join(changes))
    agent.log("REPLAN", "the old plan is dropped; reconsidering the whole situation")
    agent.decide()
    return True


def run(agent: EmergencyAgent, events_by_step: dict[int, list[dict]] | None = None) -> None:
    """Make a first decision, then execute it while reacting to the events."""
    agent.decide()
    execute(agent, events_by_step)


def execute(agent: EmergencyAgent, events_by_step: dict[int, list[dict]] | None = None) -> None:
    """Execute the current plan; apply each event after its step number.

    ``events_by_step[n]`` holds the events that happen after n executed actions.
    Events planned after the end of the plan are applied when the plan ends.
    """
    pending = {step: list(events) for step, events in (events_by_step or {}).items()}
    step = 0
    for _ in range(MAX_STEPS):
        for event in pending.pop(step, []):
            handle_event(agent, event)
        if agent.plan:
            agent.execute_next()
            step += 1
        elif pending:
            step = min(pending)
        else:
            break
    agent.log("DONE", f"{len(agent.executed)} actions executed in {agent.cycles} decision cycle(s)")
    agent.log("DONE", agent.state.summary())
