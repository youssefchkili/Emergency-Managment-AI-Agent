"""Atoms, variables and rules of the first-order logic used by the agent.

* An **atom** is a tuple ``(predicate, arg1, arg2, ...)``, exactly like the
  facts produced by ``environment.facts``: ``("HasSymptom", "P1", "ChestPain")``.
* A **variable** is a string starting with a lowercase letter (``x``, ``p``, ``x_3``).
* A **constant** is anything else: ``"P1"``, ``"Cardiology"``, ``88``, ``0.91``.
* A **rule** is a Horn clause ``premise1 & premise2 -> conclusion``.
"""
import re
from dataclasses import dataclass

from environment.facts import fact_to_str

Atom = tuple

_ATOM_PATTERN = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$")


def is_variable(term) -> bool:
    """A variable is a string whose first character is a lowercase letter."""
    return isinstance(term, str) and term[:1].islower()


def atom_to_str(atom: Atom) -> str:
    """Format an atom as ``Predicate(arg1,arg2)``."""
    return fact_to_str(atom)


def parse_atom(text: str) -> Atom:
    """Parse ``"HasSymptom(x,ChestPain)"`` into ``("HasSymptom", "x", "ChestPain")``."""
    match = _ATOM_PATTERN.match(text)
    if not match:
        raise ValueError(f"Not a valid atom: {text!r}")
    name, args_text = match.groups()
    args = [a.strip() for a in args_text.split(",")] if args_text.strip() else []
    if any(not a for a in args):
        raise ValueError(f"Empty argument in atom: {text!r}")
    return (name, *(_parse_constant(a) for a in args))


def _parse_constant(text: str):
    """Turn "88" into 88 and "0.91" into 0.91; keep other text as a string."""
    for number_type in (int, float):
        try:
            return number_type(text)
        except ValueError:
            pass
    return text


@dataclass(frozen=True)
class Rule:
    """A Horn rule: if every premise holds then the conclusion holds."""
    name: str
    premises: tuple[Atom, ...]
    conclusion: Atom

    def __str__(self) -> str:
        body = " & ".join(atom_to_str(p) for p in self.premises)
        return f"{self.name}: {body} -> {atom_to_str(self.conclusion)}"


def parse_rule(text: str) -> Rule:
    """Parse ``"R1: A(x) & B(x) -> C(x)"`` into a Rule."""
    if ":" not in text or "->" not in text:
        raise ValueError(f"A rule must look like 'Name: A(x) & B(x) -> C(x)', got {text!r}")
    name, body = text.split(":", 1)
    premises_text, conclusion_text = body.split("->", 1)
    premises = tuple(parse_atom(p) for p in premises_text.split("&"))
    return Rule(name.strip(), premises, parse_atom(conclusion_text))
