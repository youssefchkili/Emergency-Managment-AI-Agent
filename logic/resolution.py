"""Resolution refutation: prove a query from the KB and show every step.

Method (SLD resolution, complete for Horn clauses):

1. Every fact ``F`` becomes the clause ``F``; every rule
   ``A & B -> C`` becomes the clause ``~A | ~B | C``.
2. The query ``Q`` is negated: we start from the goal clause ``~Q``.
3. Repeatedly, the first negative literal ``~G`` of the goal clause is
   resolved with a clause whose positive literal unifies with ``G``.
   The resolvent replaces ``~G`` by the negated premises of that clause.
4. Reaching the empty clause ``[]`` is a contradiction, so ``Q`` follows from
   the KB. If every branch fails, ``Q`` cannot be proved.

The trace keeps, for each step, the clauses used, the unifier and the resolvent.
"""
from dataclasses import dataclass, field

from logic.knowledge_base import KnowledgeBase
from logic.terms import Atom, Rule, atom_to_str
from logic.unification import Substitution, rename_rule, substitute, substitution_to_str, unify

MAX_DEPTH = 30  # protects against infinite loops with recursive rules


@dataclass(frozen=True)
class Step:
    """One resolution step."""
    depth: int
    goal: str        # current goal clause, e.g. "~RequiresICU(P1)"
    used: str        # clause it was resolved with, e.g. "R14: ~CriticalRisk(x_1) | RequiresICU(x_1)"
    unifier: str     # e.g. "{x_1/P1}"
    resolvent: str   # e.g. "~CriticalRisk(P1)" or "[]"

    def __str__(self) -> str:
        return (f"{'  ' * self.depth}{self.goal}  with  {self.used}  "
                f"{self.unifier}  =>  {self.resolvent}")


@dataclass
class ResolutionResult:
    """Outcome of a proof attempt."""
    query: Atom
    proved: bool
    proof: list[Step] = field(default_factory=list)      # successful path only
    attempts: list[Step] = field(default_factory=list)   # every step tried
    answer: Atom | None = None                          # query with variables bound

    def trace(self) -> list[str]:
        """Readable trace: the proof if found, otherwise every attempt."""
        steps = self.proof if self.proved else self.attempts
        lines = [f"Query: {atom_to_str(self.query)}?   Negated goal: ~{atom_to_str(self.query)}"]
        lines += [str(step) for step in steps]
        if self.proved:
            lines.append(f"Empty clause reached => {atom_to_str(self.answer)} is PROVED")
        else:
            lines.append(f"No refutation found => {atom_to_str(self.query)} is NOT provable")
        return lines


def clause_to_str(negatives: tuple[Atom, ...], positive: Atom | None = None) -> str:
    """Format a Horn clause: ``~A | ~B | C`` (``[]`` when empty)."""
    parts = [f"~{atom_to_str(a)}" for a in negatives]
    if positive is not None:
        parts.append(atom_to_str(positive))
    return " | ".join(parts) if parts else "[]"


def prove(kb: KnowledgeBase, query: Atom, max_depth: int = MAX_DEPTH) -> ResolutionResult:
    """Try to prove ``query`` from the facts and rules of the KB by refutation."""
    result = ResolutionResult(query, proved=False)
    facts_by_predicate: dict[str, list[Atom]] = {}
    for fact in kb.facts:
        facts_by_predicate.setdefault(fact[0], []).append(fact)

    theta = _solve((query,), {}, 0, kb.rules, facts_by_predicate, result, max_depth)
    if theta is not None:
        result.proved = True
        result.answer = substitute(query, theta)
    return result


def _solve(goals: tuple[Atom, ...], theta: Substitution, depth: int, rules: tuple[Rule, ...],
           facts: dict[str, list[Atom]], result: ResolutionResult,
           max_depth: int) -> Substitution | None:
    """Depth-first SLD resolution. Return the final substitution or None."""
    if not goals:
        return theta
    if depth >= max_depth:
        return None
    goal = substitute(goals[0], theta)
    rest = goals[1:]
    current = clause_to_str(tuple(substitute(g, theta) for g in goals))

    for label, premises, head in _candidate_clauses(goal, rules, facts):
        new_theta = unify(goal, head, theta)
        if new_theta is None:
            continue
        new_goals = premises + rest
        step = Step(depth, current, f"{label}: {clause_to_str(premises, head)}",
                    _new_bindings(theta, new_theta),
                    clause_to_str(tuple(substitute(g, new_theta) for g in new_goals)))
        result.attempts.append(step)
        result.proof.append(step)
        final = _solve(new_goals, new_theta, depth + 1, rules, facts, result, max_depth)
        if final is not None:
            return final
        result.proof.pop()  # dead end: backtrack
    return None


def _candidate_clauses(goal: Atom, rules: tuple[Rule, ...], facts: dict[str, list[Atom]]):
    """Clauses whose positive literal has the goal's predicate: facts first, then rules."""
    for fact in facts.get(goal[0], []):
        yield "fact", (), fact
    for rule in rules:
        if rule.conclusion[0] == goal[0]:
            renamed = rename_rule(rule)
            yield renamed.name, renamed.premises, renamed.conclusion


def _new_bindings(old: Substitution, new: Substitution) -> str:
    """Show only the bindings added by this step."""
    return substitution_to_str(new, only=set(new) - set(old))
