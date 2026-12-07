"""Deduction by forward chaining, with an inference trace.

Starting from the facts of the KB, every rule whose premises can all be
matched (by unification) produces its conclusion. This is repeated until no
new fact appears (a fixpoint). Each new fact remembers which rule, which
substitution and which premises produced it, so conclusions can be explained.
"""
from dataclasses import dataclass
from typing import Iterator

from logic.knowledge_base import KnowledgeBase
from logic.terms import Atom, Rule, atom_to_str
from logic.unification import Substitution, substitute, substitution_to_str, unify, variables_of


@dataclass(frozen=True)
class Derivation:
    """How one new fact was obtained."""
    fact: Atom
    rule: Rule
    substitution: Substitution
    premises: tuple[Atom, ...]

    def __str__(self) -> str:
        used = ", ".join(atom_to_str(p) for p in self.premises)
        theta = substitution_to_str(self.substitution)
        return f"{atom_to_str(self.fact)}  <= {self.rule.name} {theta} from {used}"


@dataclass(frozen=True)
class InferenceResult:
    """All known facts (given + derived) and the derivations in the order found."""
    facts: tuple[Atom, ...]
    derivations: tuple[Derivation, ...]

    def derived_facts(self) -> tuple[Atom, ...]:
        return tuple(d.fact for d in self.derivations)

    def holds(self, fact: Atom) -> bool:
        return fact in self.facts


def match_premises(premises: tuple[Atom, ...], index: dict[str, list[Atom]],
                   theta: Substitution) -> Iterator[Substitution]:
    """Yield every substitution that satisfies all premises using known facts."""
    if not premises:
        yield theta
        return
    first, rest = premises[0], premises[1:]
    for fact in index.get(first[0], []):
        extended = unify(first, fact, theta)
        if extended is not None:
            yield from match_premises(rest, index, extended)


def forward_chain(kb: KnowledgeBase) -> InferenceResult:
    """Apply the rules until no new fact can be derived."""
    known = dict.fromkeys(kb.facts)
    index: dict[str, list[Atom]] = {}
    for fact in known:
        index.setdefault(fact[0], []).append(fact)

    derivations = []
    changed = True
    while changed:
        changed = False
        for rule in kb.rules:
            for theta in list(match_premises(rule.premises, index, {})):
                new_fact = substitute(rule.conclusion, theta)
                if new_fact in known or variables_of(new_fact):
                    continue
                known[new_fact] = None
                index.setdefault(new_fact[0], []).append(new_fact)
                premises = tuple(substitute(p, theta) for p in rule.premises)
                derivations.append(Derivation(new_fact, rule, theta, premises))
                changed = True
    return InferenceResult(tuple(known), tuple(derivations))


def explain(fact: Atom, result: InferenceResult, indent: int = 0) -> list[str]:
    """Proof tree of a fact as indented lines (given facts are marked [fact])."""
    pad = "  " * indent
    for derivation in result.derivations:
        if derivation.fact == fact:
            theta = substitution_to_str(derivation.substitution)
            lines = [f"{pad}{atom_to_str(fact)}   by {derivation.rule.name} {theta}"]
            for premise in derivation.premises:
                lines += explain(premise, result, indent + 1)
            return lines
    marker = "[fact]" if result.holds(fact) else "[unknown]"
    return [f"{pad}{atom_to_str(fact)}   {marker}"]


def query(result: InferenceResult, pattern: Atom) -> list[Substitution]:
    """All substitutions making ``pattern`` true among the known facts."""
    answers = []
    for fact in result.facts:
        theta = unify(pattern, fact)
        if theta is not None:
            answers.append(theta)
    return answers
