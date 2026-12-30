"""Structured reasoning (Task 03A-7).

The steps are judged by oracles that share nothing with ``derivation``: the truth of every "equivalent" step is
compared with the problem on a grid of points, equalities are evaluated with mpmath (quadrature, numeric
derivatives), matrix facts were computed by hand. The solver's own result is only the subject of the test.
"""

import itertools
import json
import random
import re
import signal
import time
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from types import SimpleNamespace

import mpmath
import pytest
from sympy import (
    Derivative, Float, ImmutableMatrix, Integer, Integral, Limit, Rational, Subs, Symbol, lambdify, oo, sqrt, symbols,
)

from mathbridge.execution import derivation, integral_check, reasoning, response_budget, soft_deadline, solver_jobs
from mathbridge.execution.derivation import explain
from mathbridge.execution.equation_check import EquationProblem
from mathbridge.execution.protocol import (
    MAX_OUTPUT_FIELDS, ExecutionLimits, ExecutionResult, ExecutionStatus, encode_response,
)
from mathbridge.execution.reasoning import (
    MAX_REASONING_BYTES, MAX_STEPS, Derivation, Gap, Kind, Label, Line, Reasoning, Relation, Rule, Step, encoded_size,
)
from mathbridge.execution.verdict import Claim, Completeness, Evidence, Method, Reason, Status, Verdict
from mathbridge.execution.verification import verify
from mathbridge.parser.commands import parse_safe_command
from tests.test_execution_solver_jobs import _TRIPWIRE, run_with

a, b, x, y = symbols("a b x y")


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


@pytest.fixture(autouse=True)
def more_time(monkeypatch):
    """The steps are tested here, not the speed of a busy machine."""
    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 20.0)
    monkeypatch.setattr(solver_jobs, "MAX_REASONING_SECONDS", 20.0)


def claimed(text: str) -> tuple[Claim, Verdict]:
    output, case = solver_jobs._handle(*solver_jobs._read(text))
    claim = solver_jobs._claim(output, case)
    return claim, verify(claim)


def reasoned(text: str) -> Reasoning:
    return explain(*claimed(text))[0]


def explained(text: str) -> tuple[dict, dict]:
    output = solver_jobs.explain_text(text)
    return output, json.loads(output["reasoning"])


def encoded(output: dict) -> int:
    """Bytes of the whole response."""
    return len(encode_response(ExecutionResult(ExecutionStatus.OK, output=output)))


def derived(found: Reasoning) -> list[Step]:
    return [step for step in found.steps if step.kind is Kind.DERIVATION]


def rules(found: Reasoning) -> list[str]:
    return [step.rule.code for step in derived(found)]


def texts(found: Reasoning, rule: Rule) -> list[str]:
    (step,) = [step for step in found.steps if step.rule is rule]
    return [reasoning._printed(line, str, str)["text"] for line in step.lines]


# ---------------------------------------------------------------------------
# Equations: every step has the same solutions as the problem
# ---------------------------------------------------------------------------


def holds_at(step: Step, point: dict) -> bool:
    """The step as a statement about one point; exact rational arithmetic, no solving."""
    def value(side) -> Rational:
        return side.subs(point, simultaneous=True)

    found = []
    for line in step.lines:
        if isinstance(line.right, ImmutableMatrix) or line.right is None:  # rows of [A | b]
            rows = (line.right or line.left).tolist()
            vector = [*point.values(), -1]
            found += [sum(p * q for p, q in zip(row, vector, strict=True)) == 0 for row in rows]
        else:
            found.append((value(line.left) == value(line.right)) == (line.symbol == "="))
    return any(found) if step.join == "or" else all(found)


def check_equivalences(found: Reasoning, variables: tuple, truth, points) -> None:
    """``truth``: the problem, written by hand; False where it is undefined."""
    steps = derived(found)
    assert found.derivation is Derivation.COMPLETE and steps
    for values in points:
        point = dict(zip(variables, values))
        expected = truth(*values)
        if expected is None:  # outside the domain nothing is claimed
            continue
        for step in steps:
            if step.relation is Relation.EQUIVALENT:
                assert holds_at(step, point) == expected, (step, point)
            else:
                assert step.rule in (Rule.EXCLUDED, Rule.CONTRADICTION) and holds_at(step, point), (step, point)
        answer = next(step for step in found.steps if step.kind is Kind.ANSWER)
        assert (bool(answer.lines) and holds_at(answer, point)) == expected


GRID = [Fraction(n, 2) for n in range(-13, 14)]


@pytest.mark.parametrize(
    ("text", "truth", "used"),
    [
        ("solve x^2 - 5*x + 6 = 0", lambda t: t * t - 5 * t + 6 == 0, ["factor", "zero_product"]),
        ("solve 3*x - 1 = x + 4", lambda t: 3 * t - 1 == t + 4, ["standard_form", "solve_linear"]),
        ("solve 1/x = 2", lambda t: 1 / t == 2 if t else None, ["standard_form", "solve_linear"]),
        ("solve (x^2 - 1)/(x - 1) = 0", lambda t: (t * t - 1) / (t - 1) == 0 if t != 1 else None,
         ["standard_form", "factor", "zero_product", "excluded_values"]),
        ("solve x/(x - 1) = 1/(x - 1)", lambda t: t / (t - 1) == 1 / (t - 1) if t != 1 else None,
         ["standard_form", "contradiction"]),  # the common factor cancels at once
        ("solve x^2/(x - 1) = 1/(x - 1)", lambda t: t * t / (t - 1) == 1 / (t - 1) if t != 1 else None,
         ["standard_form", "factor", "zero_product", "excluded_values"]),
        ("solve 1/(x + 1) = 0", lambda t: False if t != -1 else None, ["standard_form", "contradiction"]),
        ("solve (x - 2)^2*(x + 3) = 0", lambda t: (t - 2) ** 2 * (t + 3) == 0, ["factor", "zero_product"]),
        ("solve 4*x^4 - 5*x^2 + 1 = 0", lambda t: 4 * t**4 - 5 * t**2 + 1 == 0, ["factor", "zero_product"]),
        ("solve x + 6/x = 5", lambda t: t + 6 / t == 5 if t else None, ["standard_form", "factor", "zero_product"]),
    ],
)
def test_equation_steps_are_equivalent(text, truth, used) -> None:
    found = reasoned(text)
    check_equivalences(found, (x,), truth, [(Rational(t.numerator, t.denominator),) for t in GRID])
    assert [rule for rule in rules(found) if rule != "standard_form"] == [r for r in used if r != "standard_form"]


def test_random_equations_with_chosen_roots() -> None:
    generator = random.Random(7)
    for _ in range(25):
        roots = [generator.randint(-6, 6) for _ in range(generator.randint(1, 4))]
        pole, scale = generator.randint(-6, 6), generator.choice([-3, -1, 2, 5])
        product = "*".join(f"(x - ({root}))" for root in roots)
        found = reasoned(f"solve {scale}*{product}/(x - ({pole})) = 0")
        points = [(Rational(t),) for t in range(-7, 8)]
        check_equivalences(found, (x,), lambda t: None if t == pole else t in roots, points)
        assert f"x - {pole} != 0".replace("- -", "+ ") in found.domain or pole == 0


@pytest.mark.parametrize(
    ("text", "truth"),
    [
        ("solve x + y = 3, x - y = 1", lambda s, t: s + t == 3 and s - t == 1),
        ("solve 2*x + 4*y = 6, x + 2*y = 3 for x, y", lambda s, t: s + 2 * t == 3),
        ("solve x + y = 1, 2*x + 2*y = 3", lambda s, t: False),
        ("solve x/y = 1, x + y = 4", lambda s, t: s == t and s + t == 4 if t else None),
        ("solve (x - 1)/(y - 1) = 1, x = 1", lambda s, t: False if t != 1 else None),
        ("solve y = 2, x + 3*y = 5", lambda s, t: t == 2 and s + 3 * t == 5),
    ],
)
def test_system_steps_are_equivalent(text, truth) -> None:
    points = [(Integer(s), Integer(t)) for s, t in itertools.product(range(-6, 7), repeat=2)]
    check_equivalences(reasoned(text), (x, y), truth, points)


def test_matrix_systems() -> None:
    unknowns = symbols("x1 x2 x3")
    points = [tuple(map(Integer, p)) for p in itertools.product(range(-2, 4), repeat=3)]
    check_equivalences(reasoned("[[0, 1, 1], [1, 0, 1], [1, 1, 0]] x = [5; 4; 3]"), unknowns,
                       lambda p, q, r: q + r == 5 and p + r == 4 and p + q == 3, points)
    assert texts(reasoned("[[1, 2], [2, 4]] x = [1; 2]"), Rule.ALL_SOLUTIONS) == ["(x1, x2) = (1 - 2*x2, x2)"]


def test_steps_state_where_they_hold() -> None:
    """The denominator disappears while the equation is brought to standard form; its condition must not."""
    problem, standard, *_ = reasoned("solve x^2/(x - 1) = x/(x - 1)").steps
    assert problem.conditions == standard.conditions == ("x - 1 != 0",)
    found = reasoned("solve (x^2 - 1)/(x - 1) = 0")
    assert found.steps[4].rule is Rule.EXCLUDED and found.steps[4].conditions == ("x - 1 != 0",)
    assert found.steps[4].sources == (0, 3) and found.steps[5].sources == (3, 4)
    # Cardano's roots are fractions although the leading coefficient is 1.
    cubic = reasoned("solve x^3 + a*x + b = 0 for x")
    assert cubic.assumptions and all(step.conditions == cubic.assumptions for step in cubic.steps[1:])


def test_sources_name_every_step_that_is_used() -> None:
    found = reasoned("([[1, 2], [3, 4]] + [[1, 0], [0, 1]]) x = [1; 2] + [3; 4]")
    assert [(step.rule, step.sources) for step in found.steps[1:4]] == [
        (Rule.OPERANDS, (0,)), (Rule.OPERANDS, (0,)), (Rule.AUGMENTED, (1, 2))]


def test_no_empty_or_trivial_steps() -> None:
    texts_ = ("[[0, 0], [0, 0]] x = [0; 0]", "limit 5 as x -> oo", "limit x as x -> oo", "solve x = 3",
              "rref [[1, 0], [0, 1]]", "integrate 0 dx")
    for text in texts_:
        for step in derived(reasoned(text)):
            assert step.lines and all(line.left != line.right for line in step.lines)


def test_irrational_and_symbolic_roots() -> None:
    found = reasoned("x^2 = 2*x + 1")
    assert rules(found) == ["standard_form", "quadratic_formula"]
    assert set(texts(found, Rule.QUADRATIC)) == {"x = 1 - sqrt(2)", "x = 1 + sqrt(2)"}
    found = reasoned("solve a*x = b for x")
    linear, = [step for step in found.steps if step.rule is Rule.LINEAR]
    assert linear.conditions == found.assumptions == ("a != 0",)
    found = reasoned("solve x^2 - a^2 = 0 for x")
    assert found.derivation is Derivation.COMPLETE and found.assumptions == ()


@pytest.mark.parametrize(
    ("text", "derivation_", "completeness"),
    [
        ("solve x^3 = x + 1", Derivation.PARTIAL, Completeness.PROVEN),         # no formula of degree 3 is shown
        ("solve sin(x) = 1/2", Derivation.UNAVAILABLE, Completeness.NOT_GUARANTEED),
        ("solve sqrt(x) = 3", Derivation.UNAVAILABLE, Completeness.NOT_GUARANTEED),  # squaring is not reversible
        ("solve x^2 + y^2 = 1, x = y", Derivation.UNAVAILABLE, Completeness.NOT_GUARANTEED),
        ("[[a, 1], [1, 1]] x = [1; 2]", Derivation.UNAVAILABLE, Completeness.PROVEN),  # pivots with parameters
    ],
)
def test_no_derivation_is_pretended(text, derivation_, completeness) -> None:
    found = reasoned(text)
    assert (found.derivation, found.gap, found.completeness) == (derivation_, Gap.NO_METHOD, completeness)
    answer = next(step for step in found.steps if step.kind is Kind.ANSWER)
    assert answer.sources == (0,)  # not from the steps that stop before it
    listed_all = completeness is Completeness.PROVEN
    assert answer.relation is (Relation.EQUIVALENT if listed_all else Relation.SATISFIES)
    assert (reasoning.Limitation.MORE_SOLUTIONS in found.limitations) != listed_all


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------


def as_fractions(line: Line) -> list[list[Fraction]]:
    return [[Fraction(entry.p, entry.q) for entry in row] for row in (line.right or line.left).tolist()]


def leibniz(m: list[list[Fraction]]) -> Fraction:
    total = Fraction(0)
    for order in itertools.permutations(range(len(m))):
        inversions = sum(order[i] > order[j] for i in range(len(m)) for j in range(i + 1, len(m)))
        term = Fraction((-1) ** inversions)
        for i, j in enumerate(order):
            term *= m[i][j]
        total += term
    return total


def test_random_determinants_keep_their_value_up_to_the_sign() -> None:
    generator = random.Random(11)
    for size in (2, 3, 4) * 4:
        m = [[generator.choice([0, 0, 1, 2, -1, 3]) for _ in range(size)] for _ in range(size)]
        found = reasoned(f"det {m}")
        expected = leibniz([[Fraction(entry) for entry in row] for row in m])
        assert found.derivation is Derivation.COMPLETE
        assert texts(found, Rule.DIAGONAL_PRODUCT) == [f"det(A) = {expected}"]
        for step in found.steps:
            if step.rule is Rule.ROW_REDUCTION:
                assert abs(leibniz(as_fractions(step.lines[0]))) == abs(expected)


def test_inverse_rank_and_reduced_form() -> None:
    found = reasoned("inv [[2, 1], [7, 4]]")  # determinant 1
    assert texts(found, Rule.VALUE) == [f"A^(-1) = {ImmutableMatrix([[4, -1], [-7, 2]])}"]
    for step in derived(found):  # every stage [M | N] satisfies N*A = M
        rows = as_fractions(step.lines[0])
        original = [[2, 1], [7, 4]]
        assert [[sum(row[2 + k] * original[k][j] for k in range(2)) for j in range(2)] for row in rows] == [
            row[:2] for row in rows]
    assert rules(reasoned("inv [[1, 2], [2, 4]]")) == ["row_reduction", "zero_row"]
    assert texts(reasoned("rank [[1, 2, 3], [2, 4, 6], [1, 0, 1]]"), Rule.COUNT_ROWS) == ["rank(A) = 2"]
    assert texts(reasoned("rref [[1, 2, 3], [4, 5, 6]]"), Rule.VALUE) == [
        f"rref(A) = {ImmutableMatrix([[1, 0, -1], [0, 1, 2]])}"]
    assert texts(reasoned("det ([[1, 2], [3, 4]] + [[1, 0], [0, 1]])"), Rule.OPERANDS) == [
        f"A = {ImmutableMatrix([[2, 2], [3, 5]])}"]


def test_eigenvalues_and_their_name() -> None:
    found = reasoned("eigenvalues [[2, 1], [1, 2]]")
    assert texts(found, Rule.CHARACTERISTIC) == ["det(t*I - A) = t**2 - 4*t + 3"]
    assert set(texts(found, Rule.ZERO_PRODUCT)) == {"t = 1", "t = 3"}
    named = reasoned("eigenvalues [[t, 0], [0, 1]]")  # t is taken
    assert set(texts(named, Rule.ZERO_PRODUCT)) == {"t' = 1", "t' = t"} and named.assumptions == ("t - 1 != 0",)
    vectors = reasoned("eigenvectors [[2, 0], [0, 3]]")
    assert vectors.derivation is Derivation.PARTIAL and Rule.EIGENVECTORS in {step.rule for step in vectors.steps}


def test_long_reductions_are_combined_not_cut() -> None:
    size = 6
    m = [[int(i == j) + int(i != j and (i + j) % 3 == 0) * 2 for j in range(size)] for i in range(size)]
    found = reasoned(f"inv {m}")
    assert found.derivation is Derivation.COMPLETE and rules(found) == ["augmented_identity", "row_reductions"]
    last = as_fractions(derived(found)[-1].lines[0])
    inverse = [row[size:] for row in last]
    assert [[sum(p[k] * m[k][j] for k in range(size)) for j in range(size)] for p in inverse] == [
        [int(i == j) for j in range(size)] for i in range(size)]


# ---------------------------------------------------------------------------
# Calculus: every line that is shown is true numerically
# ---------------------------------------------------------------------------


def number(side, values: dict) -> complex:
    if isinstance(side, Integral):
        integrand, (variable, low, high) = side.args
        inner = {key: value for key, value in values.items() if key != variable}
        f = lambdify(variable, integrand.subs(inner), "mpmath")
        ends = [mpmath.mpmathify(str(end.subs(inner).evalf(20)).replace("oo", "inf")) for end in (low, high)]
        middle = [] if any(map(mpmath.isinf, ends)) else sorted(range(-4, 5), reverse=ends[0] > ends[1])
        return complex(mpmath.quad(f, [ends[0], *(m for m in middle if min(ends) < m < max(ends)), ends[1]]))
    if isinstance(side, Derivative):
        (variable, order), = side.variable_count
        inner = {key: value for key, value in values.items() if key != variable}
        f = lambdify(variable, side.expr.subs(inner), "mpmath")
        return complex(mpmath.diff(f, mpmath.mpmathify(values[variable]), int(order)))
    if isinstance(side, Subs):
        return number(side.expr.subs(dict(zip(side.variables, side.point)), simultaneous=True), values)
    if isinstance(side, Limit):
        function, variable, point, direction = side.args
        near = {oo: Float(60), -oo: Float(-60)}.get(point)
        if near is None:
            near = point.subs(values).evalf(30) + (Float("1e-18", 30) if str(direction) != "-" else -Float("1e-18", 30))
        return number(function.subs(variable, near), values)
    return complex(side.subs(values).evalf(20))


def check_lines(found: Reasoning, values: dict) -> int:
    """Lines that relate two expressions; oo and "x -> 0" have to be judged by hand."""
    count = 0
    for step in found.steps:
        for line in step.lines:
            if line.symbol != "=" or line.right is None or line.right.has(oo, -oo) or isinstance(line.left, Label):
                continue
            left, right = line.left, line.right
            if isinstance(left, Integral) and len(left.args) != 2:  # a double integral: its parts are checked
                continue
            if isinstance(left, Integral) and len(left.args[1]) == 1:  # an antiderivative
                left, right = left.function, Derivative(right, left.args[1][0])
            assert abs(number(left, values) - number(right, values)) < 1e-6, (step.rule, line)
            count += 1
    return count


@pytest.mark.parametrize(
    ("text", "values", "used"),
    [
        ("integrate x^2 dx from 0 to 1", {x: 0.3}, ["fundamental_theorem"]),
        ("integrate x^2 dx from 1 to 0", {x: 0.3}, ["fundamental_theorem"]),
        ("integrate exp(-x) dx from 0 to oo", {x: 0.3}, ["fundamental_theorem_limits"]),
        ("integrate 1/sqrt(x) dx from 1 to 0", {x: 0.3}, ["split_path"]),  # reversed and improper
        ("integrate 1/(x - a) dx from 0 to 1", {x: 0.3, a: -0.7}, ["fundamental_theorem"]),
        ("integrate exp(-a*x) dx from 0 to oo", {x: 0.3, a: 1.3}, ["fundamental_theorem_limits"]),
        ("double integrate x*y from x = 0 to y, y = 0 to 1", {x: 0.3, y: 0.6}, ["fundamental_theorem"] * 2),
        ("double integrate 1/(x + y) from x = 1 to 2, y = 1 to 2", {x: 1.3, y: 1.6}, ["fundamental_theorem"] * 2),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", {x: 0.3}, ["cancel", "substitute"]),
        ("limit exp(x)/(x - a) as x -> 0", {a: 1.3}, ["substitute"]),
        ("integrate x^2 + 1/x + 3*sin(2*x) dx", {x: 0.3}, ["termwise"]),
        ("integrate (x + 1)^3 dx", {x: 0.3}, ["expand", "termwise"]),
    ],
)
def test_calculus_lines_are_true(text, values, used) -> None:
    found = reasoned(text)
    assert (found.derivation, rules(found)) == (Derivation.COMPLETE, used)
    assert check_lines(found, values) >= 2


def test_split_paths_and_cases() -> None:
    found = reasoned("integrate abs(x) dx from -1 to 2")
    assert texts(found, Rule.SPLIT) == [
        "Derivative(-x**2/2, x) = -x", "Derivative(x**2/2, x) = x", "Integral(-x, (x, -1, 0)) = 1/2",
        "Integral(x, (x, 0, 2)) = 2", "Integral(Abs(x), (x, -1, 2)) = 5/2"]
    general, special = derived(reasoned("integrate exp(a*x) dx from 0 to 1"))
    assert (general.case, special.case) == (("a != 0",), ("a = 0",)) and general.sources == special.sources == (0,)
    answer = next(step for step in reasoned("integrate exp(a*x) dx from 0 to 1").steps if step.kind is Kind.ANSWER)
    assert answer.sources == (1, 2)  # all cases, not only the last one


def test_inner_integrals_state_the_range_of_the_outer_variable() -> None:
    inner, outer = derived(reasoned("double integrate 1/(x + y) from x = 1 to 2, y = 1 to 2"))
    assert (inner.case, outer.case) == (("y from 1 to 2",), ())  # false for y = -3/2


def test_divergence_and_principal_values() -> None:
    found = reasoned("integrate 1/x dx from -1 to 1")
    assert texts(found, Rule.DIVERGES) == ["Derivative(log(x), x) = 1/x", "x -> 0"]
    assert Rule.NO_INTEGRAL in {step.rule for step in found.steps} and found.derivation is Derivation.COMPLETE
    assert found.steps[-1].rule is Rule.DIVERGENT  # not "the value was computed again"
    signed = reasoned("integrate 1/x^2 dx from -1 to 1")  # the sign of oo is verified but not derived
    assert signed.derivation is Derivation.PARTIAL and signed.steps[-2].sources == (0,)


def test_an_unevaluated_case_is_not_presented_as_a_result() -> None:
    found = reasoned("integrate exp(-a*x) dx from 0 to oo")
    assert reasoning.Limitation.UNEVALUATED in found.limitations and found.assumptions == ("Abs(arg(a)) < pi/2",)
    assert all(step.conditions == found.assumptions for step in found.steps if step.kind is not Kind.GIVEN)


@pytest.mark.parametrize(
    ("text", "derivation_", "evidence"),
    [
        ("sin(x)/x as x -> 0", "unavailable",
         ["Limit(sin(x)/x, x, 0, dir='-') = 1", "Limit(sin(x)/x, x, 0, dir='+') = 1"]),
        ("1/x as x -> 0", "unavailable", ["Limit(1/x, x, 0, dir='-') = -oo", "Limit(1/x, x, 0, dir='+') = oo"]),
        ("1/x as x -> 0+", "unavailable", ["Limit(1/x, x, 0, dir='+') = oo"]),  # only the side that was asked for
        ("sin(1/x) as x -> 0", "unavailable", []),
        ("a*x as x -> oo", "unavailable", []),  # the sign depends on a
        ("(2*x^2 + 1)/(3*x^2 - x) as x -> oo", "complete", ["Limit((2*x**2 + 1)/(3*x**2 - x), x, oo, dir='-') = 2/3"]),
        ("-2*x^3 + x as x -> -oo", "complete", ["Limit(-2*x**3 + x, x, -oo, dir='+') = oo"]),
        ("-2*x^2 + x as x -> -oo", "complete", ["Limit(-2*x**2 + x, x, -oo, dir='+') = -oo"]),
    ],
)
def test_limits(text, derivation_, evidence) -> None:
    found = reasoned("limit " + text)
    assert found.derivation.value == derivation_
    assert [reasoning._printed(line, str, str)["text"] for line in found.steps[-1].lines] == evidence


def test_differential_equations() -> None:
    found = reasoned("y'' + 3*y' + 2*y = 0")
    assert found.derivation is Derivation.PARTIAL and texts(found, Rule.EXPONENTIAL) == ["r**2 + 3*r + 2 = 0"]
    assert set(texts(found, Rule.ZERO_PRODUCT)) == {"r = -1", "r = -2"}  # exp(-x), exp(-2*x) by hand
    halved = reasoned("y''/2 + y/2 = 0")  # the same exponents after scaling
    assert set(texts(halved, Rule.QUADRATIC)) == {"r = I", "r = -I"}
    local = reasoned("y' = y^2")  # also y = 0
    assert local.derivation is Derivation.UNAVAILABLE and local.completeness is Completeness.NOT_GUARANTEED
    assert {reasoning.Limitation.LOCAL, reasoning.Limitation.MORE_SOLUTIONS} <= set(local.limitations)
    initial = reasoned("y' = 2*y, y(0) = 3")
    assert "Subs(3*exp(2*x), x, 0) = 3" in texts(initial, Rule.SUBSTITUTED)
    assert reasoned("y' = x*y").derivation is Derivation.UNAVAILABLE  # coefficients are not constant


# ---------------------------------------------------------------------------
# Wrong proposals, wrong answers, wrong conditions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "wrong", "text"),
    [
        ("fraction", lambda real: lambda e: (real(e)[0] + 1, real(e)[1]), "solve 2*x + 3 = 5"),
        ("fraction", lambda real: lambda e: (real(e)[0], Integer(1)), "solve 1/x + 1/(x + 1) = 1"),
        ("Poly", lambda real: lambda *a, **k: SimpleNamespace(
            factor_list=lambda: (2 * real(*a, **k).factor_list()[0], real(*a, **k).factor_list()[1])), "solve x^2 = 4"),
        ("numerator_coefficients", lambda real: lambda e, v: {**(real(e, v) or {}), (0,): Integer(9)}, "solve x^2 = 4"),
        ("sqrt", lambda real: lambda e: real(e + 1), "solve x^2 - 2 = 0"),
        ("cancel", lambda real: lambda e: real(e) + x - 1, "limit (x^2 - 1)/(x - 1) as x -> 1"),  # right only at x = 1
        ("cancel", lambda real: lambda e: Integer(2), "limit (x^2 - 1)/(x - 1) as x -> 1"),       # the answer itself
        ("_term_primitive", lambda real: lambda t, v: 2 * real(t, v), "integrate x^2 dx"),
        ("determinant", lambda real: lambda m: 3 * real(m), "det [[1, 2], [3, 4]]"),
        ("characteristic", lambda real: lambda m: [Integer(1), Integer(-4), Integer(4)],
         "eigenvalues [[2, 1], [1, 2]]"),
        ("product", lambda real: lambda p, q: q, "rank [[1, 2], [3, 4]]"),
        ("is_excluded", lambda real: lambda *_: False, "solve (x^2 - 1)/(x - 1) = 0"),
        ("ode_coefficients", lambda real: lambda o: (real(o)[0], {(1, 0): Integer(5), (0, 1): Integer(1)}),
         "y' + y = 0"),
    ],
)
def test_wrong_proposals_cost_the_derivation(monkeypatch, name, wrong, text) -> None:
    claim, verdict = claimed(text)
    assert explain(claim, verdict)[0].derivation is not Derivation.UNAVAILABLE
    monkeypatch.setattr(derivation, name, wrong(getattr(derivation, name)))
    found = explain(claim, verdict)[0]
    assert found.derivation is Derivation.UNAVAILABLE and derived(found) == []
    assert {step.kind for step in found.steps} == {Kind.GIVEN, Kind.ANSWER, Kind.EVIDENCE}


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("solve x^2 = 4", (((x, Integer(2)),), ((x, Integer(3)),))),
        ("solve x^2 = 4", (((x, Integer(2)),),)),                              # a missing root
        ("solve (x^2 - 1)/(x - 1) = 0", (((x, Integer(-1)),), ((x, Integer(1)),))),  # an extraneous one
        ("solve x + y = 3, x - y = 1", (((x, Integer(1)), (y, Integer(2))),)),
        ("[[1, 2], [3, 4]] x = [5; 6]", (((Symbol("x1"), Integer(0)), (Symbol("x2"), Integer(0))),)),
        ("det [[1, 2], [3, 4]]", (Integer(2),)),
        ("rank [[1, 2], [2, 4]]", (2,)),
        ("inv [[1, 2], [3, 4]]", (((Integer(1), Integer(0)), (Integer(0), Integer(1))),)),
        ("eigenvalues [[2, 1], [1, 2]]", (((Integer(3), 2),),)),
        ("integrate x^2 dx", (x**3,)),
        ("integrate x^2 dx from 0 to 1", (Integer(1),)),
        ("limit x^2 as x -> 3", (Integer(6),)),
    ],
)
def test_a_derivation_never_supports_another_answer(text, answer) -> None:
    """Even if a verdict were wrong, the steps do not lead to a wrong answer."""
    claim, verdict = claimed(text)
    found = explain(replace(claim, candidates=answer), verdict)[0]
    assert found.derivation is Derivation.UNAVAILABLE and derived(found) == []


def test_steps_need_no_condition_that_the_verdict_does_not_state() -> None:
    claim, verdict = claimed("solve a*x = b for x")
    silent = explain(replace(claim, conditions=(), stated=()), replace(verdict, assumptions=()))[0]
    assert silent.derivation is Derivation.UNAVAILABLE  # dividing by a would add "a != 0" silently
    claim, verdict = claimed("solve 1/x = 2")
    hidden = replace(claim, problem=replace(claim.problem, restrictions=()))
    assert explain(hidden, verdict)[0].derivation is Derivation.UNAVAILABLE
    claim, verdict = claimed("limit (a*x^2 + 1)/(b*x^2 + 1) as x -> oo")
    assert explain(claim, replace(verdict, assumptions=()))[0].derivation is Derivation.UNAVAILABLE


def test_zeros_that_sympy_does_not_notice() -> None:
    """The regressions of 03A-6: a hidden zero and a corrupted unevaluated case get no reasoning beyond the problem."""
    zero = (sqrt(2) + sqrt(3)) ** 2 - 5 - 2 * sqrt(6)
    command = parse_safe_command("limit a^2*x as x -> oo")
    claim = Claim("limit", command, (oo * zero,), domain_known=True, completeness=Completeness.NOT_APPLICABLE)
    found = explain(claim, verify(claim))[0]
    assert [step.kind for step in found.steps] == [Kind.GIVEN] and found.gap is Gap.NOT_VERIFIED
    problem = EquationProblem(((zero * x, Integer(1)),), (x,), ())  # 0*x = 1
    claim = Claim("solve", problem, (((x, 1 / zero),),), domain_known=True, completeness=Completeness.PROVEN)
    verdict = verify(claim)
    assert verdict.status is not Status.VERIFIED
    forged = Verdict(Status.VERIFIED, Method.SUBSTITUTION, Evidence.EXACT, completeness=Completeness.PROVEN)
    assert explain(claim, forged)[0].derivation is Derivation.UNAVAILABLE


def test_traces_belong_to_verified_verdicts_only() -> None:
    _claim, verdict = claimed("integrate x^2 dx from 0 to 1")
    assert verdict.trace and "trace" not in verdict.to_json()
    assert verdict.without_conditions().trace == ()
    with pytest.raises(ValueError):
        replace(verdict, status=Status.INCONCLUSIVE, reason=Reason.DOMAIN)
    with pytest.raises(TypeError):
        replace(verdict, trace=([],))


# ---------------------------------------------------------------------------
# Corrupted traces: the verifier's record is confirmed before it is shown
# ---------------------------------------------------------------------------

_PATH = "integrate abs(x) dx from -1 to 2"
_CASES = "integrate exp(a*x) dx from 0 to 1"
_DIVERGENT = "integrate 1/x dx from -1 to 1"


def with_piece(trace: tuple, **changes) -> tuple:
    """The trace with a changed first piece."""
    case, *others = trace
    first, *rest = case.integrations
    pieces = (replace(first.pieces[0], **changes), *first.pieces[1:])
    return replace(case, integrations=(replace(first, pieces=pieces), *rest)), *others


def with_integration(trace: tuple, change) -> tuple:
    case, *others = trace
    return replace(case, integrations=tuple(map(change, case.integrations))), *others


def check_nothing_recorded_is_shown(claim: Claim, verdict: Verdict, trace: tuple) -> Reasoning:
    genuine, found = explain(claim, verdict)[0], explain(claim, replace(verdict, trace=trace))[0]
    assert Kind.EVIDENCE not in {step.kind for step in found.steps}
    assert reasoning.Limitation.EVIDENCE in found.limitations
    answers = [next(step for step in item.steps if step.kind is Kind.ANSWER) for item in (genuine, found)]
    assert answers[0].lines == answers[1].lines and found.assumptions == genuine.assumptions
    return found


@pytest.mark.parametrize(
    ("text", "corrupt"),
    [
        # the independent reviewer's counterexample
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, primitive=x**3, at_high=Integer(99))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, primitive=x**3)),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, primitive=Integral(x**2, x))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, at_high=Integer(99))),
        # the difference is right, the endpoint values are not
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, at_low=Integer(5), at_high=Rational(16, 3))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, low=Integer(-1))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, integrand=2 * x, primitive=x**2)),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, limits=True)),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, at_high=None)),  # "diverges"
        ("integrate x^2 dx from 0 to 1", lambda t: with_integration(t, lambda i: replace(i, value=Integer(99)))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_integration(t, lambda i: replace(i, integrand=x**5))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_integration(t, lambda i: replace(i, high=Integer(7)))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_integration(t, lambda i: replace(i, variable=y))),
        ("integrate x^2 dx from 0 to 1", lambda t: with_integration(t, lambda i: replace(i, pieces=()))),
        ("integrate x^2 dx from 0 to 1", lambda t: (replace(t[0], answer=Integer(99)),)),
        ("integrate x^2 dx from 0 to 1", lambda t: (replace(t[0], given=((a, Integer(0)),)),)),
        ("integrate x^2 dx from 0 to 1", lambda t: ()),
        ("integrate x^2 dx from 0 to 1", lambda t: (None, "x", 1)),
        ("integrate x^2 dx from 0 to 1", lambda t: with_piece(t, primitive="x**3/3")),
        (_PATH, lambda t: with_integration(t, lambda i: replace(i, pieces=i.pieces[1:]))),
        (_PATH, lambda t: with_integration(t, lambda i: replace(i, pieces=i.pieces[::-1]))),
        (_PATH, lambda t: with_piece(t, at_high=Integer(99))),
        (_CASES, lambda t: t[:1]),
        (_CASES, lambda t: t[1:]),
        (_CASES, lambda t: (replace(t[0], excluded=()), t[1])),
        (_CASES, lambda t: (t[0], replace(t[1], given=()))),
        (_CASES, lambda t: (t[0], replace(t[1], given=((a, Integer(1)),)))),
        (_CASES, lambda t: (replace(t[0], answer=t[1].answer), replace(t[1], answer=t[0].answer))),
        (_DIVERGENT, lambda t: with_piece(t, primitive=x**2)),
        (_DIVERGENT, lambda t: with_piece(t, low=Integer(0), high=Integer(5))),
        (_DIVERGENT, lambda t: with_integration(t, lambda i: replace(i, value=Integer(0)))),  # the principal value
        ("integrate exp(-x) dx from 0 to oo", lambda t: with_piece(t, at_high=Integer(1))),
        ("double integrate x*y from x = 0 to y, y = 0 to 1", lambda t: with_piece(t, at_high=y**2)),
        ("double integrate x*y from x = 0 to y, y = 0 to 1",
         lambda t: (replace(t[0], integrations=t[0].integrations[::-1]),)),
    ],
)
def test_corrupted_integral_traces_are_not_shown(text, corrupt) -> None:
    claim, verdict = claimed(text)
    found = check_nothing_recorded_is_shown(claim, verdict, corrupt(verdict.trace))
    assert (found.derivation, found.gap) == (Derivation.UNAVAILABLE, Gap.FAILED) and derived(found) == []


@pytest.mark.parametrize(
    ("text", "corrupt"),
    [
        # the independent reviewer's counterexample
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: tuple(replace(side, value=Integer(99)) for side in t)),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: (t[0], replace(t[1], value=Integer(99)))),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: (t[0], replace(t[1], infinite=True))),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: (t[0], replace(t[1], value=None))),  # "oscillates"
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: (t[0], replace(t[1], side="-"))),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: t[:1]),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: ()),
        ("limit (x^2 - 1)/(x - 1) as x -> 1", lambda t: (None, "x")),
        ("limit 1/x as x -> 0", lambda t: (replace(t[0], value=t[1].value), replace(t[1], value=t[0].value))),
        ("limit 1/x as x -> 0", lambda t: tuple(replace(side, value=None, infinite=False) for side in t)),
        ("limit 1/x as x -> 0+", lambda t: (replace(t[0], value=-t[0].value),)),
        ("limit a*x as x -> oo", lambda t: (replace(t[0], value=Integer(1)),)),  # the sign of a is not known
    ],
)
def test_corrupted_limit_traces_are_not_shown(text, corrupt) -> None:
    claim, verdict = claimed(text)
    found = check_nothing_recorded_is_shown(claim, verdict, corrupt(verdict.trace))
    assert derived(found) == derived(explain(claim, verdict)[0])  # those steps do not come from the trace


def test_a_trace_needs_the_assumptions_of_the_verdict() -> None:
    for text in (_CASES.replace("0 to 1", "0 to oo").replace("a*x", "-a*x"), "limit x/(b*x + 1) as x -> oo"):
        claim, verdict = claimed(text)
        assert verdict.assumptions and explain(claim, verdict)[0].steps[-1].kind is Kind.EVIDENCE
        found = explain(claim, replace(verdict, assumptions=()))[0]
        assert found.steps[-1].kind is Kind.ANSWER and reasoning.Limitation.EVIDENCE in found.limitations


def test_a_trace_of_another_answer_is_not_shown() -> None:
    for text in ("limit x^2 as x -> 3", "integrate x^2 dx from 0 to 1"):
        claim, verdict = claimed(text)
        found = explain(replace(claim, candidates=(Integer(6),)), verdict)[0]
        assert [step.kind for step in found.steps] == [Kind.GIVEN, Kind.ANSWER]


def test_another_correct_antiderivative_is_a_correct_computation() -> None:
    """The antiderivative is only a proposal: x^3/3 + 5 with its own endpoint values proves the same."""
    claim, verdict = claimed("integrate x^2 dx from 0 to 1")
    trace = with_piece(verdict.trace, primitive=x**3 / 3 + 5, at_low=Integer(5), at_high=Rational(16, 3))
    found = explain(claim, replace(verdict, trace=trace))[0]
    assert found.derivation is Derivation.COMPLETE and check_lines(found, {x: 0.3}) >= 4


def test_confirming_a_trace_does_not_integrate_again(monkeypatch) -> None:
    checked = [claimed(text) for text in (_PATH, _CASES, _DIVERGENT)]
    monkeypatch.setattr(integral_check, "integrate", lambda *_args, **_kwargs: pytest.fail("integrated again"))
    assert all(explain(*item)[0].derivation is Derivation.COMPLETE for item in checked)


def test_corrupted_traces_and_exhausted_budgets_in_the_solver(monkeypatch) -> None:
    text = "integrate x^2 dx from 0 to 1"
    plain, real = solver_jobs.solve_text(text), solver_jobs.verify

    def corrupted(claim: Claim) -> Verdict:
        verdict = real(claim)
        return replace(verdict, trace=with_piece(verdict.trace, primitive=x**3, at_high=Integer(99)))

    monkeypatch.setattr(solver_jobs, "verify", corrupted)
    output, data = explained(text)
    assert {**plain, "reasoning": output["reasoning"]} == output and "99" not in json.dumps(output)
    assert (data["derivation"], data["reason"]) == ("unavailable", "failed")
    assert [item["code"] for item in data["limitations"]] == ["evidence_omitted"]

    def endless(*_args):
        while True:
            pass

    monkeypatch.setattr(derivation, "check_definite", endless)
    monkeypatch.setattr(solver_jobs, "MAX_REASONING_SECONDS", 0.3)
    output, data = explained(text)
    assert output["answer"] == "1/3" and _minimal("budget").items() <= data.items()


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------

_GIVEN = Step(Kind.GIVEN, Rule.PROBLEM, Relation.GIVEN)
_MIDDLE = Step(Kind.DERIVATION, Rule.FACTOR, Relation.EQUIVALENT, sources=(0,))
_ANSWER = Step(Kind.ANSWER, Rule.SOLUTIONS, Relation.SATISFIES, sources=(1,))
_VALID = Reasoning(Status.VERIFIED, Derivation.COMPLETE, None, (_GIVEN, _MIDDLE, _ANSWER), ("a != 0",), (),
                   Completeness.NOT_GUARANTEED)


@pytest.mark.parametrize(
    "change",
    [
        {"verification": Status.DISPROVEN}, {"verification": Status.INCONCLUSIVE}, {"gap": Gap.NO_METHOD},
        {"derivation": Derivation.PARTIAL}, {"derivation": Derivation.UNAVAILABLE, "gap": Gap.NO_METHOD},
        {"steps": (_GIVEN, *(_MIDDLE,) * MAX_STEPS)}, {"steps": (_GIVEN, _ANSWER, _MIDDLE)},
        {"steps": (_GIVEN, replace(_MIDDLE, sources=(1,)))}, {"steps": (_GIVEN, replace(_MIDDLE, sources=()))},
        {"steps": (_GIVEN, replace(_MIDDLE, conditions=("b != 0",)))},  # an assumption nobody stated
        {"steps": (_GIVEN, _MIDDLE, replace(_ANSWER, rule=Rule.ALL_SOLUTIONS))},  # completeness is not proven
        {"steps": (_GIVEN, replace(_MIDDLE, lines=(Line("x", Integer(0)),)))},    # text instead of an object
        {"steps": (_GIVEN, replace(_MIDDLE, lines=(Line(x, Integer(0), "<"),)))},
        {"steps": (_GIVEN, replace(_MIDDLE, join="xor"))},
    ],
)
def test_inconsistent_reasoning_cannot_exist(change) -> None:
    with pytest.raises(ValueError):
        replace(_VALID, **change)


def test_records_are_immutable_and_identifiers_are_stable() -> None:
    with pytest.raises(FrozenInstanceError):
        _VALID.steps = ()
    codes = [rule.code for rule in Rule]
    assert len(codes) == len(set(codes)) == len(Rule) and all(re.fullmatch(r"[a-z_]+", code) for code in codes)
    # Fixed texts must not use names that may mean something else in the problem, except in the formula itself.
    assert not [rule for rule in Rule if re.search(r"\bt\b|\br\b|\bx\b", rule.text) and rule is not Rule.QUADRATIC]
    data = json.loads(_VALID.to_json(str, str))
    assert list(data) == ["v", "verification", "derivation", "reason", "steps", "assumptions", "domain_restrictions",
                          "completeness", "limitations"]
    assert [step["id"] for step in data["steps"]] == ["s1", "s2", "s3"] and data["steps"][1]["from"] == ["s1"]


# ---------------------------------------------------------------------------
# With the solver
# ---------------------------------------------------------------------------

_MIXED = (
    "solve x^2 - 5*x + 6 = 0", "solve a*x = b for x", "solve sin(x) = 1/2", "solve sqrt(x) = -1", "x + 1 = x + 1",
    "2 + 2 = 5",
    "solve x + y = 3, x - y = 1", "det [[1, 2], [3, 4]]", "[[1, 2], [3, 4]] * [[0, 1], [1, 0]]", "[[1, 2], [3, 4]]",
    "eigenvectors [[a, 0], [0, 1]]", "integrate x^2 dx", "integrate exp(a*x) dx from 0 to 1",
    "integrate sin(x)/x dx from 0 to oo",
    "limit sin(x)/x as x -> 0", "limit x*sin(x) as x -> oo", "y' = y, y(0) = 1", "simplify (x^2 - 1)/(x - 1)",
    "differentiate x^2", "integrate 0.5*x dx from 0 to 1", "double integrate x*y wrt x, y",
)


@pytest.mark.parametrize("text", _MIXED)
def test_reasoning_changes_nothing_else(text) -> None:
    plain, full = solver_jobs.solve_text(text), solver_jobs.explain_text(text)
    assert {name: value for name, value in full.items() if name != "reasoning"} == plain
    verification = json.loads(plain["verification"])
    if verification["status"] == "disproven":
        assert "reasoning" not in full
        return
    data = json.loads(full["reasoning"])
    assert (data["verification"], data["completeness"]) == (verification["status"], verification["completeness"])
    if verification["status"] == "verified":
        assert data["assumptions"] == verification["assumptions"]
        assert [step["kind"] for step in data["steps"]][-2:] == ["answer", "evidence"]
    else:
        assert [step["kind"] for step in data["steps"]] == ["given"] and data["reason"] == "not_verified"
    declared = {*data["assumptions"], *(data["domain_restrictions"] or ())}
    assert all(declared.issuperset(step["conditions"]) for step in data["steps"])
    if "domain_restrictions" in plain:
        assert data["domain_restrictions"] == json.loads(plain["domain_restrictions"])
    assert encoded(full) - encoded(plain) == encoded_size("reasoning", full["reasoning"])


def test_latex_input_is_explained_and_not_read_twice(monkeypatch) -> None:
    calls = []
    real = solver_jobs.parse_safe_latex
    monkeypatch.setattr(solver_jobs, "parse_safe_latex", lambda text: calls.append(text) or real(text))
    output = solver_jobs.explain_latex(r"\frac{1}{x} = 2")
    lines = json.loads(output["reasoning"])["steps"][0]["lines"]
    assert lines == [{"text": "1/x = 2", "latex": r"\frac{1}{x} = 2"}] and len(calls) == 1


def test_wrong_answers_leave_no_trace(monkeypatch) -> None:
    real_equation, real_definite = solver_jobs.solve_equation, solver_jobs.definite

    def equation(*args):
        found = real_equation(*args)
        return replace(found, items=[{x: Integer(777)}])

    def definite(*args):
        found = real_definite(*args)
        found.value += 777
        return found

    monkeypatch.setattr(solver_jobs, "solve_equation", equation)
    monkeypatch.setattr(solver_jobs, "definite", definite)
    for text in ("solve x^2 = 4", "integrate x^2 dx from 0 to 1"):
        output = solver_jobs.explain_text(text)
        assert output["status"] == "rejected" and "reasoning" not in output and "777" not in json.dumps(output)
    with pytest.raises(ValueError):
        explain(claimed("solve x^2 = 9")[0], Verdict(Status.DISPROVEN, Method.SUBSTITUTION, Evidence.EXACT))


def test_unverified_answers_are_not_repeated(monkeypatch) -> None:
    """The reasoning of an answer that could not be checked must not look like support for it."""
    monkeypatch.setattr(solver_jobs, "verify", lambda claim: Verdict(
        Status.INCONCLUSIVE, Method.SUBSTITUTION, reason=Reason.UNDECIDED, completeness=Completeness.NOT_GUARANTEED))
    output, data = explained("solve x^2 = 1764")
    assert "42" in output["answer"] and "42" not in output["reasoning"]
    assert data["limitations"][0]["code"] == "not_verified"


# ---------------------------------------------------------------------------
# Budgets and failures
# ---------------------------------------------------------------------------


def _minimal(gap: str) -> dict:
    return {"derivation": "unavailable", "reason": gap, "steps": [], "domain_restrictions": None}


def test_time_memory_and_internal_failures_keep_the_answer(monkeypatch) -> None:
    def endless(*_args):
        while True:
            pass

    def exhausted(*_args):
        raise MemoryError

    def broken(*_args):
        raise RuntimeError("API_KEY=sk-test")

    text = "solve a*x = b for x"
    plain = solver_jobs.solve_text(text)
    monkeypatch.setattr(solver_jobs, "MAX_REASONING_SECONDS", 0.3)
    for failure, gap in ((endless, "budget"), (exhausted, "memory"), (broken, "failed")):
        monkeypatch.setattr(solver_jobs, "explain", failure)
        output, data = explained(text)
        assert {**plain, "reasoning": output["reasoning"]} == output and "sk-test" not in json.dumps(output)
        assert _minimal(gap).items() <= data.items()
        assert data["assumptions"] == ["a != 0"]  # never dropped
        assert data["limitations"][0]["code"] == "details_omitted"


def test_no_time_left_means_no_reasoning_but_an_answer(monkeypatch) -> None:
    monkeypatch.setattr(solver_jobs, "MAX_REASONING_SECONDS", 0.0)
    output, data = explained("solve x^2 = 4")
    assert output["answer"] == "x = -2; x = 2" and _minimal("budget").items() <= data.items()


def test_reasoning_gives_way_to_the_response_limit(monkeypatch) -> None:
    text = "solve (a + 1)*x^2 + b*x + c = 0 for x"
    plain, full = solver_jobs.solve_text(text), solver_jobs.explain_text(text)
    size = encoded(full)
    seen = []
    for limit in (size, size - 1, 1300, 1024):
        monkeypatch.setattr(response_budget, "_max_bytes", limit)
        output = solver_jobs.explain_text(text)
        assert encoded(output) <= limit
        assert {name: value for name, value in output.items() if name != "reasoning"} == plain
        data = json.loads(output.get("reasoning", "{}"))
        assert not data or data["assumptions"] == ["a + 1 != 0"]
        seen.append((data.get("derivation"), len(data.get("steps", ()))))
    assert seen == [("complete", 5), ("unavailable", 3), ("unavailable", 0), (None, 0)]


def test_reasoning_budget_counts_encoded_bytes(monkeypatch) -> None:
    text = r"solve x^2 = 1/3"  # LaTeX backslashes are escaped twice
    output = solver_jobs.explain_text(text)
    size = encoded_size("reasoning", output["reasoning"])
    assert size > len(output["reasoning"]) + 100
    monkeypatch.setattr(solver_jobs, "MAX_REASONING_BYTES", size)
    assert solver_jobs.explain_text(text) == output
    monkeypatch.setattr(solver_jobs, "MAX_REASONING_BYTES", size - 1)
    assert json.loads(solver_jobs.explain_text(text)["reasoning"])["reason"] == "too_large"
    assert MAX_REASONING_BYTES == 32 * 1024 and MAX_STEPS == 12
    awkward = 'é"\\\n\u2028\U0001d465'
    with_it, without = ({"operation": "o", **extra} for extra in ({"reasoning": awkward}, {}))
    assert encoded_size("reasoning", awkward) == encoded(with_it) - encoded(without)


def test_large_expressions_are_left_out_whole(monkeypatch) -> None:
    monkeypatch.setattr(solver_jobs, "MAX_ANSWER_UNITS", 15)
    output, data = explained("integrate (x + 1)^3 dx from 0 to 1")
    assert output["answer"] == "15/4" and (data["derivation"], data["reason"]) == ("unavailable", "too_large")
    assert [step["kind"] for step in data["steps"]] == ["given", "answer", "evidence"]


def test_field_limit(monkeypatch) -> None:
    fields = max((solver_jobs.explain_text(text) for text in _MIXED), key=len)
    assert len(fields) <= MAX_OUTPUT_FIELDS
    full = {**{f"f{i}": "v" for i in range(MAX_OUTPUT_FIELDS - 1)}, "operation": "solve"}
    claim, verdict = claimed("solve x = 1")
    full["verification"] = verdict.to_json()
    full.pop("f0")
    assert len(full) == MAX_OUTPUT_FIELDS and solver_jobs._with_reasoning(full, claim, verdict) == full


@pytest.mark.parametrize(
    ("job", "text"),
    [
        ("explain_text", "solve q7^2 - 7919*q7 = 0"), ("explain_text", "integrate q^2 dq from 0 to 7919"),
        ("explain_text", "limit (q7^2 - 7919^2)/(q7 - 7919) as q7 -> 7919"), ("explain_text", "y'' + 7919*y = 0"),
        ("explain_text", "inv [[7919, 2], [3, 4]]"), ("explain_text", "[[1, 2], [3, 4]] x = [q7; 7919]"),
        ("explain_latex", r"\int_{0}^{1} \int_{0}^{x} 7919 x y \, dy \, dx"),
    ],
)
def test_no_legacy_parser_or_generated_code(job, text) -> None:
    result = run_with(_TRIPWIRE, job, text)
    assert result.status is ExecutionStatus.OK, (result.status, result.code)
    data = json.loads(result.output["reasoning"])
    assert data["verification"] == "verified" and data["derivation"] != "unavailable"


def test_fresh_workers_agree() -> None:
    first, second = (run_with("", "explain_text", "solve x^4 - 5*x^2 + 6 = 0") for _ in range(2))
    assert first.output == second.output and json.loads(first.output["reasoning"])["derivation"] == "complete"


@pytest.mark.parametrize(
    "text",
    [
        "inv [[2,1,1,1,1,1,1,1],[1,3,1,1,1,1,1,1],[1,1,4,1,1,1,1,1],[1,1,1,5,1,1,1,1],[1,1,1,1,6,1,1,1],"
        "[1,1,1,1,1,7,1,1],[1,1,1,1,1,1,8,1],[1,1,1,1,1,1,1,9]]",
        "solve (x+1)^30*(x-1)^20 = 0", "integrate (x + 1)^60 dx", "limit (x^50 - 1)/(x - 1) as x -> 1",
        "solve x^24 - 1 = 0", "solve 1/(x+1) + 1/(x+2) + 1/(x+3) + 1/(x+4) + 1/(x+5) = 0",
        "eigenvalues [[a, b, c], [b, a, c], [c, b, a]]", "integrate sin(x)^20 dx from 0 to pi",
    ],
)
def test_expensive_problems_stay_within_the_limits(text) -> None:
    start = time.monotonic()
    plain, full = run_with("", "solve_text", text), run_with("", "explain_text", text)
    assert time.monotonic() - start < 30
    assert plain.status is full.status
    if full.status is ExecutionStatus.OK:
        assert full.output["answer"] == plain.output["answer"]
        assert encoded_size("reasoning", full.output["reasoning"]) <= MAX_REASONING_BYTES


def test_small_response_limit_in_a_worker() -> None:
    result = run_with("", "explain_text", "solve x^2 = 1764", ExecutionLimits(max_response_bytes=1024))
    assert result.status is ExecutionStatus.OK and result.output["answer"] == "x = -42; x = 42"
