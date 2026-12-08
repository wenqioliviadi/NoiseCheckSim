"""Parser tests: the assignment's example loads correctly, and every kind of
mistake gives an error that names the problem and the line."""

from pathlib import Path

import numpy as np
import pytest

from noisecheck import parse

EXAMPLE = (Path(__file__).parent.parent / "examples" / "assignment_example.txt").read_text()


def errors_of(text):
    res = parse(text)
    assert not res.ok, "expected the model to be rejected"
    return res.errors


def one_error(text):
    errs = errors_of(text)
    assert len(errs) == 1, [str(e) for e in errs]
    return errs[0]


# ------------------------------------------------------------- the good model
def test_example_loads():
    res = parse(EXAMPLE)
    assert res.ok, [str(e) for e in res.errors]
    m = res.model
    assert m.species == ["A", "B", "C", "D", "X"]
    assert m.boundary == [False, False, False, False, True]
    assert [r.name for r in m.reactions] == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert m.initial == {"A": 100, "B": 50, "C": 0, "D": 0, "X": 10}
    assert m.rates["k1"] == 0.001 and m.rates["k4"] == 2


def test_example_stoichiometry_matrix():
    m = parse(EXAMPLE).model
    expected = np.array([
        #  J1  J2  J3  J4  J5  J6
        [-1, +1, -2, +1,  0, +1],   # A
        [-1, +1,  0,  0,  0,  0],   # B
        [+1, -1,  0,  0,  0,  0],   # C
        [ 0,  0, +1,  0, -1,  0],   # D
        [ 0,  0,  0,  0,  0,  0],   # X  (boundary: never changes)
    ])
    assert (m.stoichiometry() == expected).all()


def test_example_propensities_by_hand():
    m = parse(EXAMPLE).model
    # A=100, B=50, C=0, D=0, X=10
    expected = [
        0.001 * 100 * 50,           # J1: k1*A*B          = 5
        0.1 * 0,                    # J2: k2*C            = 0
        0.0005 * 100 * 99 / 2,      # J3: k3*A*(A-1)/2    = 2.475
        2,                          # J4: k4              = 2
        0.05 * 0,                   # J5: k5*D            = 0
        0.2 * 10,                   # J6: k6*X            = 2
    ]
    assert np.allclose(m.propensities(m.initial_vector()), expected)


def test_dimer_propensity_at_small_counts():
    m = parse("2 A -> B; k\nA = 1\nB = 0\nk = 3").model
    assert m.propensities(np.array([1, 0]))[0] == 0          # one molecule cannot pair
    assert m.propensities(np.array([2, 0]))[0] == 3          # exactly one pair


def test_unnamed_reactions_numbered_in_order():
    m = parse("-> A; k\nA -> ; k\nX: A -> B; k\nB -> ; k\nA=0\nB=0\nk=1").model
    assert [r.name for r in m.reactions] == ["J1", "J2", "X", "J4"]


def test_a_plus_a_is_2a():
    m = parse("A + A -> B; k\nA = 5\nB = 0\nk = 1").model
    assert m.reactions[0].reactants == {"A": 2}
    assert m.propensity_formula(0) == "k·A·(A-1)/2"


def test_dollar_anywhere_makes_boundary_everywhere():
    m = parse("$X -> A; k1\nA -> X; k2\nX=5\nA=0\nk1=1\nk2=1").model
    assert m.is_boundary("X")
    assert (m.stoichiometry()[m.index("X")] == 0).all()


def test_blank_lines_comments_semicolons_and_exponents():
    m = parse("\n# hello\n  J1: -> A; k1   # trailing\nA = 0;\nk1 = 2.5e-3\n").model
    assert m.rates["k1"] == 0.0025


def test_empty_both_sides_is_a_warning_not_an_error():
    res = parse("-> ; k\n-> A; k\nA = 0\nk = 1")
    assert res.ok and any("does nothing" in w.message for w in res.warnings)


def test_unused_value_is_a_warning():
    res = parse("-> A; k\nA = 0\nk = 1\nZ = 4")
    assert res.ok and res.warnings[0].line == 4


# ------------------------------------------------------------------ the errors
def test_missing_rate_constant_names_symbol_and_line():
    e = one_error("-> A; k1\nA -> ; k3\nA = 0\nk1 = 1")
    assert e.line == 2 and "Missing value for k3" in e.message and "line 2" in e.message


def test_missing_species_value():
    e = one_error("-> A; k\nA -> B; k\nA = 0\nk = 1")
    assert e.line == 2 and "Missing value for B" in e.message


def test_three_reactant_molecules():
    e = one_error("A + B + C -> D; k\nA=1\nB=1\nC=1\nD=0\nk=1")
    assert e.line == 1 and "at most 2" in e.message


def test_3a_is_too_many():
    e = one_error("3 A -> B; k\nA=1\nB=0\nk=1")
    assert e.line == 1 and "3 reactant molecules" in e.message


def test_syntax_error_reports_line():
    e = one_error("-> A; k\nthis is nonsense\nA = 0\nk = 1")
    assert e.line == 2


def test_missing_semicolon():
    e = one_error("-> A; k\nA -> B k\nA = 0\nB = 0\nk = 1")
    assert e.line == 2 and "';'" in e.message


def test_rate_law_instead_of_constant():
    e = one_error("A -> ; k*A\nA = 1\nk = 1")
    assert e.line == 1 and "name of a rate constant" in e.message


def test_bad_value_line():
    e = one_error("-> A; k\nA = lots\nk = 1")
    assert e.line == 2


def test_negative_count():
    e = one_error("-> A; k\nA = -3\nk = 1")
    assert e.line == 2 and "negative" in e.message


def test_fractional_count():
    e = one_error("-> A; k\nA = 2.5\nk = 1")
    assert e.line == 2 and "whole number" in e.message


def test_negative_rate_constant():
    e = one_error("-> A; k\nA = 0\nk = -1")
    assert e.line == 3 and "negative" in e.message


def test_value_given_twice():
    e = one_error("-> A; k\nA = 0\nk = 1\nk = 2")
    assert e.line == 4 and "twice" in e.message


def test_name_used_as_species_and_rate_constant():
    e = one_error("-> A; A\nA = 0")
    assert "both as a species" in e.message


def test_reaction_name_clashes_with_automatic_name():
    e = one_error("-> A; k\nJ1: A -> ; k\nA = 0\nk = 1")
    assert "unnamed reaction would be called J1" in e.message


def test_duplicate_reaction_name():
    e = one_error("R: -> A; k\nR: A -> ; k\nA = 0\nk = 1")
    assert e.line == 2 and "already used" in e.message


def test_reserved_word():
    errs = errors_of("-> time; k\nk = 1")
    assert "reserved" in errs[0].message


def test_dangling_plus():
    errs = errors_of("A + -> B; k\nA=1\nB=0\nk=1")
    assert errs[0].line == 1


def test_no_reactions():
    e = one_error("# empty model\n")
    assert "no reactions" in e.message


def test_several_errors_all_reported_in_line_order():
    errs = errors_of("-> A; k\nbad line\nA = -1\nA + B + C -> ; k\nk = 1")
    assert [e.line for e in errs] == sorted(e.line for e in errs)
    assert {2, 3, 4} <= {e.line for e in errs}


def test_parser_never_raises_on_garbage():
    for text in ["", "->", ";", "::->;;", "= =", "$", "2", "A -> B; ", "-> ; ;", "\x00", "A = 1e999",
                 "-> A; k\nA = 1e999\nk = 1", "-> A; k\nA = 0\nk = 1e999"]:
        parse(text)  # must not raise
