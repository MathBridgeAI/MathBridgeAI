"""Verification of definite integrals (Task 03A-6).

``judge`` checks a chosen answer against the parsed input, without the solver; ``solve`` runs the solver as
well. Expected values were derived by hand or with independent formulas; mpmath's quadrature is a second
opinion in the tests only.
"""

import json
import random
import signal
import time
from fractions import Fraction

import mpmath
import pytest
from sympy import (
    Abs, E, Eq, I, Integer, Integral, Ne, Piecewise, Rational, arg, atan, cos, erfi, exp, floor, log, oo, pi, sin, sqrt,
    symbols, tan, tanh, true,
)

from mathbridge.execution import integral_check, soft_deadline, solver_jobs
from mathbridge.execution.exact_check import PathCondition, Undecided
from mathbridge.execution.integral_check import _Path
from mathbridge.execution.protocol import ExecutionStatus
from mathbridge.execution.verdict import Assertion, Claim, Completeness, Evidence, Method, Reason, Status
from mathbridge.execution.verification import verify
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.commands import parse_safe_command
from tests.test_execution_solver_jobs import _TRIPWIRE, run_with

a, b, c, d, n, x, y = symbols("a b c d n x y")
V, D, U = Status.VERIFIED, Status.DISPROVEN, Status.INCONCLUSIVE


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


@pytest.fixture(autouse=True)
def more_time(monkeypatch):
    """The verdicts are tested here, not the speed of a busy machine."""
    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 20.0)


def judge(text: str, *answers, stated: tuple = ()):
    """No answer: "the integral does not converge"."""
    command = parse_safe_command(text)
    return verify(Claim(
        "definite_multiple_integral" if command.multi_bounds else "definite_integral", command,
        tuple(Integer(v) if type(v) is int else v for v in answers), conditions=tuple(map(str, stated)),
        stated=stated, domain_known=command.restrictions is not None, completeness=Completeness.NOT_APPLICABLE,
        asserts=Assertion.SOLUTIONS if answers else Assertion.NO_VALUE))


def solve(text: str) -> tuple[dict, dict]:
    output = solver_jobs.solve_text(text)
    return output, json.loads(output["verification"])


# ---------------------------------------------------------------------------
# Right and wrong answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "right", "wrong"),
    [
        # polynomials and rational functions
        ("integrate x^2 dx from 0 to 1", Rational(1, 3), Rational(1, 2)),
        ("integrate x^10*(1 - x)^10 dx from 0 to 1", Rational(1, 3879876), Rational(1, 3879875)),  # 10!^2/21!
        ("integrate 1/x dx from 1 to 2", log(2), log(3)),
        ("integrate 1/x dx from -2 to -1", -log(2), log(2)),
        ("integrate 1/(x^2 + 1) dx from 0 to 1", pi / 4, pi / 2),
        ("integrate 1/(x^2 - 2) dx from 0 to 1", log(((sqrt(2) - 1) / (1 + sqrt(2))) ** (sqrt(2) / 4)), log(2)),
        ("integrate x/(x - 1) dx from 0 to 1/2", Rational(1, 2) - log(2), Rational(1, 2)),
        ("integrate 1/(x^2 - 4x + 5) dx from 0 to 4", 2 * atan(2), atan(2)),
        # trigonometric, exponential, logarithmic
        ("integrate sin(x)^2 dx from 0 to pi", pi / 2, pi),
        ("integrate 1/sin(x)^2 dx from pi/4 to 3*pi/4", 2, -2),
        ("integrate x*exp(x) dx from 0 to 1", 1, E),
        ("integrate exp(x)*cos(x) dx from 0 to pi", -exp(pi) / 2 - Rational(1, 2), exp(pi) / 2),
        ("integrate ln(x) dx from 1 to e", 1, 0),
        ("integrate atan(x) dx from 0 to 1", pi / 4 - log(2) / 2, pi / 4),
        ("integrate tanh(x) dx from 0 to 1", 1 - log(1 + tanh(1)), log(2)),  # e/cosh(1) = 1 + tanh(1)
        # the antiderivative of these jumps at pi, 3*pi/2, ...: F(b) - F(a) alone would be 0
        ("integrate 1/(2 + cos(x)) dx from 0 to 2*pi", 2 * pi / sqrt(3), 0),
        ("integrate 1/(5 - 4*cos(x)) dx from 0 to 2*pi", 2 * pi / 3, 0),
        ("integrate 1/(2 + sin(x)) dx from 0 to 2*pi", 2 * pi / sqrt(3), 0),
        # orientation and width
        ("integrate x^2 dx from 1 to 0", Rational(-1, 3), Rational(1, 3)),
        ("integrate 1/sqrt(x) dx from 1 to 0", -2, 2),
        ("integrate exp(-x) dx from oo to 0", -1, 1),
        ("integrate x^2 dx from 2 to 2", 0, 1),
        ("integrate 1/x dx from sqrt(4) to 2", 0, 1),
        # absolute values and case distinctions
        ("integrate abs(x) dx from -1 to 2", Rational(5, 2), Rational(3, 2)),
        ("integrate abs(sin(x)) dx from 0 to 2*pi", 4, 0),
        ("integrate abs(x^2 - 1) dx from 0 to 2", 2, Rational(2, 3)),
        ("integrate sign(x) dx from -1 to 2", 1, 3),
        ("integrate max(x, x^2) dx from 0 to 2", Rational(1, 2) + Rational(7, 3), Rational(8, 3)),
        # improper integrals that converge
        ("integrate 1/sqrt(x) dx from 0 to 1", 2, 1),
        ("integrate ln(x) dx from 0 to 1", -1, 0),
        ("integrate ln(abs(x)) dx from -1 to 1", -2, 0),
        ("integrate 1/sqrt(1 - x^2) dx from -1 to 1", pi, pi / 2),
        ("integrate 1/x^2 dx from 1 to oo", 1, 0),
        ("integrate exp(-x)*x^3 dx from 0 to oo", 6, 3),
        ("integrate exp(-x)*sin(x) dx from 0 to oo", Rational(1, 2), 0),
        ("integrate exp(-x^2) dx from -oo to oo", sqrt(pi), pi),
        ("integrate 1/(1 + x^2) dx from -oo to oo", pi, 0),
        ("integrate 1/(x^3 + 1) dx from 0 to oo", 2 * pi / (3 * sqrt(3)), pi / 3),
        ("integrate 1/(x*ln(x)^2) dx from 2 to oo", 1 / log(2), log(2)),
        ("integrate exp(-abs(x)) dx from -oo to oo", 2, 0),
        # removable points of the integrand as written
        ("integrate (x^2 - 1)/(x - 1) dx from 0 to 2", 4, 2),
        ("integrate x/x dx from -1 to 1", 2, 0),
        # complex bounds, entire integrand: independent of the path
        ("integrate x^2 dx from 0 to I", -I / 3, I / 3),
    ],
)
def test_right_answers_are_verified_and_wrong_ones_disproven(text, right, wrong) -> None:
    verdict = judge(text, right)
    assert (verdict.status, verdict.method, verdict.evidence) == (V, Method.THEOREM, Evidence.EXACT), verdict.reason
    assert not verdict.assumptions
    assert judge(text, wrong).status is D
    assert judge(text, oo).status is D
    assert judge(text).status is D  # "does not converge"


@pytest.mark.parametrize(
    ("text", "infinite", "tempting"),
    [
        ("integrate 1/x dx from -1 to 1", None, 0),                 # principal value
        ("integrate 1/x^2 dx from -1 to 1", oo, -2),                # F(1) - F(-1)
        ("integrate 1/x^2 dx from 1 to -1", -oo, 2),
        ("integrate 1/(x^2 - 1) dx from 0 to 2", None, -log(3) / 2),
        ("integrate tan(x) dx from 0 to pi", None, 0),
        ("integrate sec(x)^2 dx from 0 to pi", oo, 0),
        ("integrate 1/sin(x) dx from 3 to 4", None, 1),
        ("integrate 1/x dx from 0 to 1", oo, 0),
        ("integrate 1/x dx from -1 to 0", -oo, 0),                  # log(x) is complex there
        ("integrate ln(x)/x dx from 0 to 1", -oo, 0),
        ("integrate 1/(x*ln(x)) dx from 1 to 2", oo, log(log(2))),
        ("integrate 1/(1 + cos(x)) dx from 0 to 2*pi", oo, 0),
        ("integrate 1/(3 + 5*cos(x)) dx from 0 to pi", None, 0),    # zero of the denominator at acos(-3/5)
        ("integrate 1/x dx from 1 to oo", oo, 0),
        ("integrate x dx from -oo to oo", None, 0),
        ("integrate cos(x) dx from 0 to oo", None, 0),
        ("integrate cos(x)^2 dx from 0 to oo", oo, 0),
    ],
)
def test_divergent_integrals(text, infinite, tempting) -> None:
    assert judge(text).status is V
    assert judge(text, tempting).status is D
    for value in (oo, -oo):
        assert judge(text, value).status is (V if value == infinite else D if infinite else U), value


def test_complex_integrands_do_not_diverge_to_a_signed_infinity() -> None:
    text = "integrate exp(x^2 + sqrt(x))*(2*x + 1/(2*sqrt(x))) dx from -oo to -1"  # exp(x^2 + sqrt(x))
    assert judge(text).status is V
    assert [judge(text, value).status for value in (oo, -oo)] == [U, U]


def test_random_polynomials_against_fractions() -> None:
    rng = random.Random(308)
    for _ in range(40):
        coefficients = [rng.randint(-9, 9) for _ in range(rng.randint(1, 7))]
        low, high = (Fraction(rng.randint(-6, 6), rng.randint(1, 5)) for _ in range(2))
        value = sum(Fraction(k, i + 1) * (high ** (i + 1) - low ** (i + 1)) for i, k in enumerate(coefficients))
        integrand = " + ".join(f"({k})*x^{i}" for i, k in enumerate(coefficients))
        text = f"integrate {integrand} dx from {low} to {high}"
        assert judge(text, Rational(value.numerator, value.denominator)).status is V, text
        value += Fraction(1, rng.randint(50, 10**6))
        assert judge(text, Rational(value.numerator, value.denominator)).status is D, text


def test_random_poles_and_periodic_integrands() -> None:
    rng = random.Random(309)
    for _ in range(12):
        low, pole, high = sorted(rng.sample(range(-9, 10), 3))
        assert judge(f"integrate 1/(x - ({pole})) dx from {low} to {high}").status is V
        outside = high + rng.randint(1, 5)
        value = log(Rational(outside - high, outside - low))
        assert judge(f"integrate 1/(x - {outside}) dx from {low} to {high}", value).status is V
        p, q = rng.randint(4, 9), rng.choice([-3, -2, -1, 1, 2, 3])  # 2*pi/sqrt(p^2 - q^2)
        value = 2 * pi / sqrt(p * p - q * q)
        assert judge(f"integrate 1/({p} + ({q})*cos(x)) dx from 0 to 2*pi", value).status is V
        assert judge(f"integrate 1/({p} + ({q})*cos(x)) dx from 0 to 2*pi", value / 2).status is D


@pytest.mark.parametrize(
    ("text", "integrand", "low", "high"),
    [
        ("integrate 1/(x^4 + 1) dx from 0 to 1", lambda t: 1 / (t**4 + 1), 0, 1),
        ("integrate x*sqrt(x + 1) dx from 0 to 3", lambda t: t * mpmath.sqrt(t + 1), 0, 3),
        ("integrate x^2*exp(-x^2) dx from 0 to oo", lambda t: t**2 * mpmath.exp(-(t**2)), 0, mpmath.inf),
        ("integrate 1/(exp(x) + 1) dx from 0 to oo", lambda t: 1 / (mpmath.exp(t) + 1), 0, mpmath.inf),
        ("integrate sin(x)^3 dx from 1 to 2", lambda t: mpmath.sin(t) ** 3, 1, 2),
    ],
)
def test_verified_solver_answers_agree_with_quadrature(monkeypatch, text, integrand, low, high) -> None:
    values: list = []
    real = solver_jobs.definite
    monkeypatch.setattr(solver_jobs, "definite", lambda *args: values.append(real(*args)) or values[-1])
    assert solve(text)[1]["status"] == "verified"
    assert abs(complex(values[0].value.evalf()) - complex(mpmath.quad(integrand, [low, high]))) < 1e-9


# ---------------------------------------------------------------------------
# Parameters and conditions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer", "status"),
    [
        ("integrate a*x + b dx from c to d", a * (d**2 - c**2) / 2 + b * (d - c), V),
        ("integrate a*x + b dx from c to d", a * (d**2 - c**2) / 2 + b * d, D),
        ("integrate exp(a*x) dx from 0 to 1", Piecewise(((exp(a) - 1) / a, Ne(a, 0)), (1, True)), V),
        ("integrate exp(a*x) dx from 0 to 1", Piecewise(((exp(a) - 1) / a, Ne(a, 0)), (0, True)), D),
        ("integrate exp(a*x) dx from 0 to 1", Piecewise((exp(a) / a, Ne(a, 0)), (1, True)), D),
        ("integrate sin(n*x) dx from 0 to pi", Piecewise(((1 - cos(pi * n)) / n, Ne(n, 0)), (0, True)), V),
        ("integrate a/x dx from 1 to 2", a * log(2), V),
        ("integrate a/x dx from 1 to 2", log(2), D),
    ],
)
def test_parameters(text, answer, status) -> None:
    assert judge(text, answer).status is status


def test_an_unconditional_answer_says_what_it_needs() -> None:
    assert judge("integrate exp(a*x) dx from 0 to 1", (exp(a) - 1) / a).assumptions == ("a != 0",)
    assert judge("integrate x*a/a dx from 0 to 2", 2).assumptions == ("a != 0",)
    assert judge("integrate x dx from 0 to a/a", Rational(1, 2)).assumptions == ("a != 0",)
    assert judge("integrate 1/(a*x) dx from -1 to 1").assumptions == ("a != 0",)


def test_exponential_decay_needs_a_positive_real_part() -> None:
    text = "integrate exp(-a*x) dx from 0 to oo"
    otherwise = (Integral(exp(-a * x), (x, 0, oo)), True)
    decays = Abs(arg(a)) < pi / 2
    assert judge(text, Piecewise((1 / a, decays), otherwise)).status is V
    assert judge(text, Piecewise((2 / a, decays), otherwise)).status is D
    assert judge(text, Piecewise((1 / a, Abs(arg(-a)) < pi / 2), otherwise)).status is U
    assert judge(text, 1 / a).status is U                          # wrong for a < 0
    assert judge(text, Piecewise((1 / a, Ne(a, 0)), otherwise)).status is U


def test_path_conditions_are_used_and_checked() -> None:
    text = "integrate 1/(x - a) dx from 0 to 1"
    off_the_path = PathCondition(x - a, x, Integer(0), Integer(1))
    verdict = judge(text, log(1 - a) - log(-a), stated=(off_the_path,))
    assert verdict.status is V and verdict.assumptions == ("-a + x != 0 for 0 <= x <= 1",)
    assert judge(text, log(1 - a) - 2 * log(-a), stated=(off_the_path,)).status is not V
    assert judge(text, log(1 - a) - log(-a)).status is U          # the condition is missing
    assert judge(text, log(1 - a) - log(-a), stated=(DomainRestriction(a),)).status is U
    elsewhere = PathCondition(x - a, x, Integer(2), Integer(3))
    assert judge(text, log(1 - a) - log(-a), stated=(elsewhere,)).status is U


def test_conditions_that_nothing_satisfies_prove_nothing() -> None:
    impossible = PathCondition(a * x, x, Integer(-1), Integer(1))  # x = 0 is on the path for every a
    assert judge("integrate 1/(a*x) dx from -1 to 1", Integer(0), stated=(impossible,)).status is not V


def test_real_bounds_become_an_assumption() -> None:
    condition = PathCondition(x, x, Integer(1), a)
    assert set(judge("integrate 1/x dx from 1 to a", log(a), stated=(condition,)).assumptions) == {
        "x != 0 for 1 <= x <= a", "a real"}


@pytest.mark.parametrize(
    ("text", "answer", "reason"),
    [
        ("integrate 1/x dx from 0 to 0", 0, Reason.DOMAIN),           # not defined on the path at all
        ("integrate sin(x)/x dx from 0 to oo", pi / 2, Reason.UNDECIDED),
        ("integrate x^a dx from 0 to 1", 1 / (a + 1), Reason.UNDECIDED),
        ("integrate 1/(a + cos(x)) dx from 0 to 2*pi", 2 * pi / sqrt(a**2 - 1), Reason.DOMAIN),
        ("integrate 1/(x^5 - x - 1) dx from 1 to 2", 0, Reason.UNDECIDED),  # a pole that has no simple form
        ("integrate floor(x) dx from 0 to 2", 1, Reason.UNDECIDED),
        ("integrate 1/x dx from 1 to I", I * pi / 2, Reason.UNDECIDED),  # depends on the path
        ("integrate 0.5*x dx from 0 to 2", 1, Reason.DECIMAL),
        ("integrate x dx from 0 to 0.1*10", Rational(1, 2), Reason.DECIMAL),
    ],
)
def test_what_cannot_be_established_is_inconclusive(text, answer, reason) -> None:
    verdict = judge(text, answer)
    assert (verdict.status, verdict.reason) == (U, reason)


def test_only_entire_integrands_have_complex_bounds() -> None:
    assert judge("integrate atan(x) dx from 0 to 2*I", 2 * I * atan(2 * I) - log(-3) / 2).status is U  # passes i
    assert judge("integrate 1/(x + I) dx from 0 to -2*I", log(-I) - log(I)).status is U
    assert judge("integrate 1/(x + I) dx from 0 to sqrt(2)", log(sqrt(2) + I) - log(I)).status is V
    assert set(judge("integrate 1/(x + I) dx from a to b", log(b + I) - log(a + I)).assumptions) == {
        "a real", "b real"}


def test_nonelementary_antiderivative_that_is_entire() -> None:
    assert judge("integrate exp(x^2) dx from 0 to 1", sqrt(pi) * erfi(1) / 2).status is V
    assert judge("integrate exp(x^2) dx from 0 to 1", 1).status is U  # no enclosure of erfi


def test_symbolic_answers_that_only_repeat_the_question() -> None:
    assert judge("integrate exp(-x) dx from 0 to oo", Piecewise(
        (Integral(exp(-x), (x, 0, oo)), Ne(a, 0)), (Integral(exp(-x), (x, 0, oo)), true))).status is U


_EXP = "integrate exp(a*x) dx from 0 to 1"
_EXP_ITSELF = Integral(exp(a * x), (x, 0, 1))
_DECAY = "integrate exp(-a*x) dx from 0 to oo"
_DECAY_ITSELF = Integral(exp(-a * x), (x, 0, oo))


_CORRUPTED = [
    999 + Integral(x, (x, 0, 1)), _EXP_ITSELF + 1, 2 * _EXP_ITSELF, -_EXP_ITSELF, _EXP_ITSELF**2,
    Integral(exp(a * x) + 1, (x, 0, 1)), Integral(exp(b * x), (x, 0, 1)),
    Integral(exp(a * x), (x, 0, 2)), Integral(exp(a * x), (x, 1, 0)), -Integral(exp(a * x), (x, 1, 0)),
    Integral(exp(a * x), (a, 0, 1)), Integral(exp(a * x), x),
    Integral(_EXP_ITSELF, (y, 0, 1)), Integral(_EXP_ITSELF, (a, 0, 1)),
]


@pytest.mark.parametrize("other", _CORRUPTED, ids=str)
def test_an_unevaluated_case_must_repeat_the_question(other) -> None:
    assert judge(_EXP, Piecewise(((exp(a) - 1) / a, Ne(a, 0)), (other, True))).status is U
    assert judge(_EXP, Piecewise((other, Eq(a, 0)), ((exp(a) - 1) / a, True))).status is U
    assert judge(_EXP, Piecewise((exp(a) / a, Ne(a, 0)), (other, True))).status is D  # the evaluated case is wrong


@pytest.mark.parametrize(
    "other", [999 + Integral(x, (x, 0, 1)), 2 * _DECAY_ITSELF, Integral(exp(-a * x), (x, oo, 0)), _EXP_ITSELF], ids=str)
def test_an_unevaluated_case_outside_convergence_must_repeat_the_question(other) -> None:
    assert judge(_DECAY, Piecewise((1 / a, Abs(arg(a)) < pi / 2), (other, True))).status is U


def test_an_unevaluated_case_is_not_covered_by_the_verdict() -> None:
    value = (exp(a) - 1) / a
    for cases in (((value, Ne(a, 0)), (_EXP_ITSELF, True)), ((_EXP_ITSELF, Eq(a, 0)), (value, True))):
        verdict = judge(_EXP, Piecewise(*cases))
        assert verdict.status is V and verdict.assumptions == ("a != 0",)
    assert judge(_EXP, Piecewise((value, Ne(a, 0)), (1, True))).assumptions == ()  # every case is evaluated
    verdict = judge(_DECAY, Piecewise((1 / a, Abs(arg(a)) < pi / 2), (_DECAY_ITSELF, True)))
    assert verdict.status is V and verdict.assumptions == ("Abs(arg(a)) < pi/2",)
    assert solve(_DECAY)[1]["assumptions"] == ["Abs(arg(a)) < pi/2"]


@pytest.mark.parametrize(
    "answer",
    [
        _EXP_ITSELF,
        Piecewise((_EXP_ITSELF, Ne(a, 0)), (1, True)),                   # the general case is open
        Piecewise(((exp(a) - 1) / a, Ne(a, 0))),                         # nothing is said about a = 0
        Piecewise(((exp(a) - 1) / a, a > 0), (_EXP_ITSELF, True)),
        Piecewise(((exp(a) - 1) / a, Ne(a**2, a)), (_EXP_ITSELF, True)),
        Piecewise(((exp(a) - 1) / a, Ne(x, 0)), (_EXP_ITSELF, True)),    # x is not a parameter
        2 * Piecewise(((exp(a) - 1) / a / 2, Ne(a, 0)), (_EXP_ITSELF, True)),
    ],
    ids=str,
)
def test_open_missing_and_undecidable_cases(answer) -> None:
    assert judge(_EXP, answer).status is U


def test_unevaluated_multiple_integrals_keep_order_and_bounds() -> None:
    text = "double integrate exp(a*x) from x = 0 to 1, y = 0 to 2"
    value = (2 * (exp(a) - 1) / a, Ne(a, 0))
    first, second = (x, 0, 1), (y, 0, 2)
    assert judge(text, Piecewise(value, (Integral(exp(a * x), first, second), True))).assumptions == ("a != 0",)
    for other in (Integral(exp(a * x), second, first), Integral(exp(a * x), first), Integral(exp(a * x), first, first),
                  Integral(exp(a * x), (x, 0, 2), (y, 0, 1))):
        assert judge(text, Piecewise(value, (other, True))).status is U


# ---------------------------------------------------------------------------
# Multiple integrals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "right", "wrong"),
    [
        ("double integrate x*y from x = 0 to y, y = 0 to 1", Rational(1, 8), Rational(1, 4)),
        ("triple integrate x*y*z from x = 0 to 1, y = 0 to 2, z = 0 to 3", Rational(9, 2), 9),
        ("double integrate 1/(x + y) from x = 1 to 2, y = 1 to 2", 10 * log(2) - 6 * log(3), log(2)),
        ("double integrate x^2 + y^2 from y = 0 to sqrt(1 - x^2), x = 0 to 1", pi / 8, pi / 4),
        ("double integrate exp(-x - y) from x = 0 to oo, y = 0 to oo", 1, 2),
        ("double integrate exp(-x^2 - y^2) from x = -oo to oo, y = -oo to oo", pi, sqrt(pi)),
        ("double integrate a*x*y from x = 0 to 1, y = 0 to 1", a / 4, a),
        ("double integrate x*y/y from x = 0 to 1, y = -1 to 1", 1, 0),
        ("double integrate y/x from x = 1 to 2, y = 1 to 0", -log(2) / 2, log(2) / 2),
    ],
)
def test_multiple_integrals(text, right, wrong) -> None:
    assert judge(text, right).status is V
    assert judge(text, wrong).status is D


def test_multiple_integrals_with_singular_inner_steps_are_not_decided() -> None:
    assert judge("double integrate 1/(x - y) from x = 0 to 1, y = 0 to 1", 0).status is U
    assert judge("double integrate 1/sqrt(x + y) from x = 0 to 1, y = 0 to 1", 8 * (sqrt(2) - 1) / 3).status is U
    assert judge("double integrate 1/x from x = -1 to 1, y = 0 to 1", 0).status is U
    outer = PathCondition(x - y, x, Integer(0), Integer(1))  # not a condition on parameters
    assert judge("double integrate 1/(x - y) from x = 0 to 1, y = 2 to 3", 0, stated=(outer,)).status is U


# ---------------------------------------------------------------------------
# The parts of the check
# ---------------------------------------------------------------------------


def test_zeros_on_a_path() -> None:
    def zeros(expr, low, high):
        return sorted(_Path(x, Integer(low) if type(low) is int else low, high).zeros(expr), key=float)

    assert zeros(x**2 - 2, 0, Integer(2)) == [sqrt(2)]
    assert zeros(x**3 - 2, 2, oo) == []
    assert zeros(x**2 + 1, -oo, oo) == []
    assert zeros(1 + cos(x), 0, 4 * pi) == [pi, 3 * pi]
    assert zeros(2 * sin(3 * x + 1) - 1, 0, Integer(1)) == [pi * Rational(5, 18) - Rational(1, 3)]
    assert zeros(exp(x) - 3, -oo, oo) == [log(3)] and zeros(exp(x) + 3, -oo, oo) == []
    assert zeros(log(x) + 1, 0, oo) == [exp(-1)]
    assert zeros(tan(x) - 1, 0, pi) == [pi / 4]
    assert zeros(x + cos(x) / 4 + 1, 0, Integer(5)) == []  # interval arithmetic
    for unknown in (x + cos(x), x**5 - x - 1, exp(sqrt(x)) - 1, x - a, sin(x**2)):
        with pytest.raises(Undecided):  # exp(sqrt(x)) = 1 also holds at -4*pi^2
            zeros(unknown, -50, Integer(50))


@pytest.mark.parametrize("proposal", [x**3, Integer(0), x**3 / 3 + floor(x), log(x), 1 / x, Abs(x)])
def test_wrong_proposals_are_never_used(monkeypatch, proposal) -> None:
    """``integrate`` only proposes: a wrong antiderivative costs the verdict but cannot change it."""
    monkeypatch.setattr(integral_check, "integrate", lambda *_args, **_kwargs: proposal)
    right, wrong = (judge("integrate x^2 dx from 0 to 3/2", v).status for v in (Rational(9, 8), Integer(7)))
    assert (right, wrong) == ((V, D) if proposal.has(floor) else (U, U))  # a jump function is constant between jumps


def test_a_primitive_with_a_hidden_jump_is_split() -> None:
    """atan(1/x) is an antiderivative of -1/(1 + x^2) that jumps at 0."""
    real = integral_check.integrate
    try:
        integral_check.integrate = lambda *_args, **_kwargs: -atan(1 / x)
        assert judge("integrate 1/(1 + x^2) dx from -1 to 1", pi / 2).status is V
        assert judge("integrate 1/(1 + x^2) dx from -1 to 1", -pi / 2).status is D  # F(1) - F(-1)
    finally:
        integral_check.integrate = real


# ---------------------------------------------------------------------------
# With the solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "verdict"),
    [
        ("integrate 1/x dx from -1 to 1", "undefined", "verified"),
        ("integrate 1/x^2 dx from -1 to 1", "divergent", "verified"),
        ("integrate 1/(2 + cos(x)) dx from 0 to 2*pi", "solved", "verified"),
        ("integrate exp(-a*x) dx from 0 to oo", "conditional", "verified"),
        ("integrate 1/(x - a) dx from 0 to 1", "conditional", "verified"),
        ("integrate 1/x dx from a to b", "conditional", "verified"),
        ("integrate 1/(a + cos(x)) dx from 0 to 2*pi", "no_closed_form", "inconclusive"),
        ("integrate 1/(x^2 + a^2) dx from 0 to 1", "conditional", "inconclusive"),
        ("integrate 0.5*x dx from 0 to 1", "solved", "inconclusive"),
    ],
)
def test_solver_answers(text, status, verdict) -> None:
    output, data = solve(text)
    assert (output["status"], data["status"]) == (status, verdict)
    assert not data["undecided"] or verdict == "inconclusive"


def test_corrupted_answers_are_withheld(monkeypatch) -> None:
    real = solver_jobs.definite

    def corrupted(*args):
        result = real(*args)
        result.value += 777
        return result

    monkeypatch.setattr(solver_jobs, "definite", corrupted)
    for text in ("integrate x^2 dx from 0 to 1", "integrate 1/(x - a) dx from 0 to 1",
                 "double integrate x*y from x = 0 to y, y = 0 to 1"):
        output, data = solve(text)
        assert (output["status"], data["status"]) == ("rejected", "disproven")
        assert "777" not in json.dumps(output) and not {"conditions", "approx"} & set(output)


def test_neither_quadrature_nor_limits_nor_heuristics_are_used(monkeypatch) -> None:
    import sympy

    def forbidden(*_args, **_kwargs):
        raise AssertionError("heuristic")

    primitives = {1 / (1 + x**2): atan(x), exp(-x): -exp(-x)}
    monkeypatch.setattr(integral_check, "integrate", lambda f, *_args, **_kwargs: primitives[f])
    for name in ("simplify", "equals", "subs", "evalf", "n", "is_constant", "factor", "integrate", "limit", "series"):
        monkeypatch.setattr(sympy.Expr, name, forbidden)
    assert judge("integrate 1/(1 + x^2) dx from -oo to oo", pi).status is V
    assert judge("integrate exp(-x) dx from 0 to oo", Integer(1)).status is V


def test_unknown_domain_prevents_verified(monkeypatch) -> None:
    from mathbridge.parser import commands

    def broken(*_args):
        raise ValueError

    monkeypatch.setattr(commands, "parse_domain_restrictions", broken)
    for text in ("integrate x^2 dx from 0 to 1", "double integrate x*y from x = 0 to 1, y = 0 to 1"):
        output, data = solve(text)
        assert (output["status"], data["status"], data["reason"]) == ("solved", "inconclusive", "domain")


def test_time_and_memory_failures_keep_the_answer(monkeypatch) -> None:
    def endless(*_args, **_kwargs):
        while True:
            pass

    def exhausted(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.3)
    for failure, reason in ((endless, "budget"), (exhausted, "memory")):
        monkeypatch.setattr(integral_check, "integrate", failure)
        output, data = solve("integrate x^2 dx from 0 to 1")
        assert (output["answer"], data["status"], data["reason"]) == ("1/3", "inconclusive", reason)


@pytest.mark.parametrize(
    "text",
    ["integrate q7^2 + 7919 from 0 to 1 wrt q7", "integrate 7919/q7^2 from 1 to 2 wrt q7",
     "integrate 1/(7919 + cos(q7)) from 0 to 2*pi wrt q7", "integrate 7919*exp(-q7) from 0 to oo wrt q7",
     "double integrate q7*y + 7919 from q7 = 0 to y, y = 0 to 1"],
)
def test_no_legacy_parser_or_generated_code(text) -> None:
    result = run_with(_TRIPWIRE, "solve_text", text)
    assert result.status is ExecutionStatus.OK, (result.status, result.code)
    assert json.loads(result.output["verification"])["status"] == "verified"


def test_fresh_workers_agree() -> None:
    for text in ("integrate 1/(x^3 + 1) dx from 0 to oo", "limit (sin(x)/x)^(1/x^2) as x -> 0"):
        first, second = (run_with("", "solve_text", text) for _ in range(2))
        assert first.status is ExecutionStatus.OK and first.output == second.output
        assert json.loads(first.output["verification"])["status"] == "verified"


@pytest.mark.parametrize(
    "text",
    ["integrate sin(x)^20*cos(x)^20 dx from 0 to pi", "integrate exp(-7919*x) dx from 0 to oo",
     "integrate 1/(x^8 + x + 3) dx from 0 to 1",
     "integrate sin(1000*x)/x dx from 1 to 2", "integrate tan(100*x) dx from 0 to 100",
     "integrate exp(exp(x)) dx from 0 to 1"],
)
def test_adversarial_integrals_end_within_the_limits(text) -> None:
    start = time.monotonic()
    result = run_with("", "solve_text", text)
    assert time.monotonic() - start < 20
    assert result.status in (ExecutionStatus.OK, ExecutionStatus.CPU_LIMIT, ExecutionStatus.INPUT_ERROR,
                             ExecutionStatus.TIMEOUT)
    if result.status is ExecutionStatus.OK:
        assert json.loads(result.output["verification"])["status"] != "disproven"
