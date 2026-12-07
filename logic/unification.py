"""Unification: find a substitution that makes two expressions identical.

A substitution is a dict ``{variable: value}``. For example, unifying
``RequiresSpecialist(x,Cardiology)`` with ``RequiresSpecialist(P1,Cardiology)``
gives ``{"x": "P1"}``. Expressions are atoms (tuples) or terms; nested tuples
are treated as compound terms, which is why the occurs check is needed.
"""
from itertools import count

from logic.terms import Atom, Rule, is_variable

Substitution = dict

_fresh_ids = count(1)


def substitute(expr, theta: Substitution):
    """Apply a substitution to a term or an atom (following chains x -> y -> P1)."""
    if is_variable(expr):
        return substitute(theta[expr], theta) if expr in theta else expr
    if isinstance(expr, tuple):
        return tuple(substitute(part, theta) for part in expr)
    return expr


def occurs_in(var: str, expr, theta: Substitution) -> bool:
    """True if ``var`` appears inside ``expr`` (after applying ``theta``)."""
    expr = substitute(expr, theta)
    if expr == var:
        return True
    return isinstance(expr, tuple) and any(occurs_in(var, part, theta) for part in expr)


def unify(a, b, theta: Substitution | None = None) -> Substitution | None:
    """Return the most general unifier of ``a`` and ``b`` extending ``theta``, or None."""
    theta = {} if theta is None else theta
    a, b = substitute(a, theta), substitute(b, theta)
    if a == b:
        return theta
    if is_variable(a):
        return _bind(a, b, theta)
    if is_variable(b):
        return _bind(b, a, theta)
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        for part_a, part_b in zip(a, b):
            theta = unify(part_a, part_b, theta)
            if theta is None:
                return None
        return theta
    return None


def _bind(var: str, value, theta: Substitution) -> Substitution | None:
    if occurs_in(var, value, theta):
        return None
    return {**theta, var: value}


def rename_rule(rule: Rule) -> Rule:
    """Give the rule's variables fresh names (standardizing apart): x -> x_7."""
    suffix = next(_fresh_ids)
    mapping = {v: f"{v}_{suffix}" for atom in (*rule.premises, rule.conclusion)
               for v in atom[1:] if is_variable(v)}
    return Rule(rule.name,
                tuple(substitute(p, mapping) for p in rule.premises),
                substitute(rule.conclusion, mapping))


def substitution_to_str(theta: Substitution, only: set[str] | None = None) -> str:
    """Format ``{"x": "P1"}`` as ``{x/P1}``; optionally keep only some variables."""
    items = [f"{var}/{substitute(var, theta)}" for var in theta
             if only is None or var in only]
    return "{" + ", ".join(items) + "}"


def variables_of(atom: Atom) -> set[str]:
    """Variables appearing in an atom."""
    return {arg for arg in atom[1:] if is_variable(arg)}
