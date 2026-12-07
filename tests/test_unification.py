"""Tests for atom/rule parsing and unification."""
import pytest

from logic.terms import is_variable, parse_atom, parse_rule
from logic.unification import rename_rule, substitute, substitution_to_str, unify


def test_parse_atom():
    assert parse_atom("HasSymptom(x,ChestPain)") == ("HasSymptom", "x", "ChestPain")
    assert parse_atom("DL_Risk(P1, Critical, 0.91)") == ("DL_Risk", "P1", "Critical", 0.91)
    assert parse_atom("OxygenSaturation(P1,88)") == ("OxygenSaturation", "P1", 88)
    with pytest.raises(ValueError):
        parse_atom("not an atom")


def test_parse_rule():
    rule = parse_rule("R1: HasSymptom(x,ChestPain) & LowBloodPressure(x) -> HighRisk(x)")
    assert rule.name == "R1"
    assert rule.premises == (("HasSymptom", "x", "ChestPain"), ("LowBloodPressure", "x"))
    assert rule.conclusion == ("HighRisk", "x")
    assert str(rule) == "R1: HasSymptom(x,ChestPain) & LowBloodPressure(x) -> HighRisk(x)"
    with pytest.raises(ValueError):
        parse_rule("A(x) B(x)")


def test_variables_and_constants():
    assert is_variable("x") and is_variable("p_2")
    assert not is_variable("P1") and not is_variable(88)


def test_unify_pdf_example():
    theta = unify(parse_atom("RequiresSpecialist(x,Cardiology)"),
                  parse_atom("RequiresSpecialist(P1,Cardiology)"))
    assert theta == {"x": "P1"}
    assert substitution_to_str(theta) == "{x/P1}"


def test_unify_failures():
    assert unify(("RequiresSpecialist", "x", "Cardiology"),
                 ("RequiresSpecialist", "P1", "Neurology")) is None
    assert unify(("HighRisk", "x"), ("LowRisk", "P1")) is None
    assert unify(("Age", "P1", 72), ("Age", "P1", 72, 3)) is None


def test_unify_same_variable_twice():
    theta = unify(("Assigned", "x", "x"), ("Assigned", "P1", "y"))
    assert substitute(("Assigned", "x", "y"), theta) == ("Assigned", "P1", "P1")
    assert unify(("Assigned", "x", "x"), ("Assigned", "P1", "D1")) is None


def test_occurs_check():
    assert unify("x", ("f", "x")) is None


def test_rename_rule_standardizes_apart():
    rule = parse_rule("R6: CriticalRisk(x) -> RequiresICU(x)")
    renamed = rename_rule(rule)
    var = renamed.conclusion[1]
    assert var != "x" and var.startswith("x_")
    assert renamed.premises[0] == ("CriticalRisk", var)
