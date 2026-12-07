"""Knowledge Base: the facts the agent knows plus the rules it can use.

The KB is immutable: ``tell`` and ``retract`` return a new KB. It is built
from the environment state (Block 1) and later receives the evidence of the
learning components (Block 3).
"""
from dataclasses import dataclass

from environment.facts import state_to_facts
from environment.state import HospitalState
from logic.rules import RULES
from logic.terms import Atom, Rule
from logic.unification import Substitution, unify


@dataclass(frozen=True)
class KnowledgeBase:
    """Ground facts and Horn rules."""
    facts: tuple[Atom, ...] = ()
    rules: tuple[Rule, ...] = RULES

    @classmethod
    def from_state(cls, state: HospitalState, rules: tuple[Rule, ...] = RULES) -> "KnowledgeBase":
        """Build a KB whose facts describe the given environment state."""
        return cls(tuple(dict.fromkeys(state_to_facts(state))), rules)

    def tell(self, *facts: Atom) -> "KnowledgeBase":
        """Return a new KB with extra facts (duplicates are ignored)."""
        return KnowledgeBase(tuple(dict.fromkeys(self.facts + facts)), self.rules)

    def retract(self, predicate: str, subject=None) -> "KnowledgeBase":
        """Return a new KB without the facts of ``predicate`` (optionally only about ``subject``)."""
        kept = tuple(f for f in self.facts
                     if not (f[0] == predicate and (subject is None or f[1:2] == (subject,))))
        return KnowledgeBase(kept, self.rules)

    def contains(self, fact: Atom) -> bool:
        """True if the fact is explicitly stored in the KB."""
        return fact in self.facts

    def ask(self, pattern: Atom) -> list[Substitution]:
        """All substitutions that make ``pattern`` match a stored fact."""
        answers = []
        for fact in self.facts:
            theta = unify(pattern, fact)
            if theta is not None:
                answers.append(theta)
        return answers
