"""Verification of limits (Task 03A-6).

``judge`` checks a chosen answer against the parsed input, without the solver; ``solve`` runs the solver as
well. Expected values were derived by hand (Taylor polynomials, leading terms), never with SymPy's ``limit``.
"""

import json
import random
import signal
import sys
import time
from dataclasses import replace
from fractions import Fraction

import pytest
from sympy import (
    AccumBounds, Abs, E, I, Integer, Mul, Rational, asinh, atan, cbrt, cos, erf, exp, log, oo, pi, sign, sin, sqrt,
    symbols, tan, tanh,
)

from mathbridge.execution import expansion, soft_deadline, solver_jobs
from mathbridge.execution.exact_check import Undecided
from mathbridge.execution.expansion import Approach, one_sided
from mathbridge.execution.protocol import ExecutionStatus
from mathbridge.execution.verdict import Assertion, Claim, Completeness, Evidence, Method, Reason, Status
from mathbridge.execution.verification import verify
from mathbridge.parser.commands import parse_safe_command
from tests.test_execution_solver_jobs import _TRIPWIRE, run_with

a, b, x = symbols("a b x")
V, D, U = Status.VERIFIED, Status.DISPROVEN, Status.INCONCLUSIVE


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


def judge(text: str, *answers, exists: bool = True):
    command = parse_safe_command("limit " + text)
    return verify(Claim(
        "limit", command, tuple(Integer(v) if type(v) is int else v for v in answers),
        domain_known=command.restrictions is not None, completeness=Completeness.NOT_APPLICABLE,
        asserts=Assertion.SOLUTIONS if exists else Assertion.NO_VALUE))


def solve(text: str) -> tuple[dict, dict]:
    output = solver_jobs.solve_text("limit " + text)
    return output, json.loads(output["verification"])


# ---------------------------------------------------------------------------
# Right and wrong answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "right", "wrong"),
    [
        # continuity
        ("x^2 + 1 as x -> 3", 10, 9),
        ("cos(x) as x -> pi", -1, 1),
        ("ln(x) as x -> e", 1, E),
        # removable singularities
        ("(x^2 - 1)/(x - 1) as x -> 1", 2, 1),
        ("(x^50 - 1)/(x - 1) as x -> 1", 50, 49),
        ("(sqrt(x) - 2)/(x - 4) as x -> 4", Rational(1, 4), Rational(1, 2)),
        # leading terms
        ("(3x^2 + 1)/(2x^2 - x) as x -> oo", Rational(3, 2), 3),
        ("x/(x^2 + 1) as x -> -oo", 0, 1),
        ("sqrt(x^2 + 1)/x as x -> -oo", -1, 1),               # the root is positive, x is not
        ("sqrt(x^2 + x) - x as x -> oo", Rational(1, 2), 0),
        ("cbrt(x^3 + x^2) - x as x -> oo", Rational(1, 3), 0),
        # Taylor polynomials
        ("sin(x)/x as x -> 0", 1, 0),
        ("(1 - cos(x))/x^2 as x -> 0", Rational(1, 2), 1),
        ("(sin(x) - x + x^3/6)/x^5 as x -> 0", Rational(1, 120), 0),
        ("(tan(x) - sin(x))/x^3 as x -> 0", Rational(1, 2), 0),
        ("((1 + x)^(1/x) - e)/x as x -> 0", -E / 2, E / 2),
        ("(sin(x)/x)^(1/x^2) as x -> 0", exp(Rational(-1, 6)), 1),
        ("(2^x - 1)/x as x -> 0", log(2), 1),
        # logarithms and exponentials
        ("(1 + 1/x)^x as x -> oo", E, 1),
        ("x*ln(x) as x -> 0+", 0, -oo),
        ("ln(x)/x as x -> oo", 0, 1),
        ("x^x as x -> 0+", 1, 0),
        ("x^10*exp(-x) as x -> oo", 0, oo),
        ("exp(-1/x^2)/x^10 as x -> 0", 0, oo),
        ("tanh(x) as x -> -oo", -1, 1),
        ("asinh(x) - ln(x) as x -> oo", log(2), 0),
        # bounded factors, inverse functions
        ("x*sin(1/x) as x -> 0", 0, 1),
        ("(x + sin(x))/x as x -> oo", 1, 2),
        ("atan(x) as x -> oo", pi / 2, pi),
        ("acos(x) as x -> 1-", 0, pi),
        # absolute values, sign, maximum
        ("abs(x) as x -> 0", 0, 1),
        ("abs(x - 2)/(x - 2) as x -> 2-", -1, 1),
        ("max(x, 0)/x as x -> 0-", 0, 1),
        ("min(x, x^2)/x as x -> 0+", 0, 1),
        # infinite limits
        ("1/x as x -> 0+", oo, -oo),
        ("1/x as x -> 0-", -oo, oo),
        ("1/x^2 as x -> 0", oo, 0),
        ("ln(x) as x -> 0+", -oo, 0),
        ("exp(x)/x^50 as x -> oo", oo, 0),
        ("(3x^3 + 1)/(2x^2 - x) as x -> -oo", -oo, oo),
        ("tan(x) as x -> pi/2-", oo, -oo),
        ("1/(x - sin(x)) as x -> 0+", oo, 6),
        # parameters
        ("x^2 as x -> a", a**2, a),
        ("(x^2 - a^2)/(x - a) as x -> a", 2 * a, a),
        ("sin(a*x)/x as x -> 0", a, 1),
        ("(1 + a*x)^(1/x) as x -> 0", exp(a), E),
        ("1/(x - a)^2 as x -> a", oo, -oo),
    ],
)
def test_right_answers_are_verified_and_wrong_ones_disproven(text, right, wrong) -> None:
    verdict = judge(text, right)
    assert (verdict.status, verdict.method, verdict.evidence) == (V, Method.LOCAL_EXPANSION, Evidence.EXACT)
    assert not verdict.assumptions
    assert judge(text, wrong).status is D
    assert judge(text, exists=False).status is D  # "does not exist" is wrong as well


@pytest.mark.parametrize(
    ("text", "left", "right"),
    [
        ("1/x as x -> 0", -oo, oo),
        ("abs(x)/x as x -> 0", -1, 1),
        ("sign(x) as x -> 0", -1, 1),
        ("exp(1/x) as x -> 0", 0, oo),
        ("1/(1 + exp(1/x)) as x -> 0", 1, 0),
        ("atan(1/x) as x -> 0", -pi / 2, pi / 2),
        ("tan(x) as x -> pi/2", oo, -oo),
        ("sin(1/x) as x -> 0", AccumBounds(-1, 1), AccumBounds(-1, 1)),
    ],
)
def test_limits_with_different_sides(text, left, right) -> None:
    assert judge(text, left, right, exists=False).status is V
    assert judge(text, right, left, exists=False).status is (V if left == right else D)  # the shown sides count
    for value in (left, right, 0):
        assert judge(text, value).status is not V


@pytest.mark.parametrize(
    "text",
    ["sin(x) as x -> oo", "x*sin(x) as x -> oo", "tan(x) as x -> oo", "cos(x) + cos(2x) as x -> -oo",
     "sin(x)/(2 + cos(x)) as x -> oo", "cos(1/x)/x as x -> 0+", "x^2*sin(1/x^3)/x^2 as x -> 0"],
)
def test_oscillation_is_proven_by_two_sequences(text) -> None:
    assert judge(text, exists=False).status is V
    for value in (0, 1, oo):
        assert judge(text, value).status is D


def test_accumulation_points_are_checked() -> None:
    # sin + cos = sqrt(2)*sin(u + pi/4): SymPy says [-2, 2]
    assert judge("sin(1/x) + cos(1/x) as x -> 0+", AccumBounds(-2, 2), exists=False).status is U
    assert judge("x + 3*sin(1/x) as x -> 0+", AccumBounds(-3, 3), exists=False).status is V
    assert judge("x + 3*sin(1/x) as x -> 0+", AccumBounds(-3, 4), exists=False).status is U
    assert judge("sin(1/x) as x -> 0+", 0, exists=False).status is D


# ---------------------------------------------------------------------------
# Domain and parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer", "reason"),
    [
        ("sqrt(x) as x -> 0", 0, Reason.DOMAIN),            # not real on the left
        ("ln(x) as x -> 0", -oo, Reason.DOMAIN),
        ("asin(x) as x -> 1", pi / 2, Reason.DOMAIN),
        ("ln(x) as x -> -1", I * pi, Reason.DOMAIN),
        ("x*sin(1/x)/sin(1/x) as x -> 0", 0, Reason.UNDECIDED),  # undefined arbitrarily close to 0
        ("1/(2 + sin(x))/x as x -> oo", 0, Reason.UNDECIDED),    # true, but not supported
        ("floor(x) as x -> 1/2", 0, Reason.UNDECIDED),
        ("x + I as x -> oo", oo, Reason.UNDECIDED),
        ("x*0.5 as x -> 2", 1, Reason.DECIMAL),
        ("x/0.1*0.1 as x -> 2", 2, Reason.DECIMAL),
    ],
)
def test_what_cannot_be_established_is_inconclusive(text, answer, reason) -> None:
    verdict = judge(text, answer)
    assert (verdict.status, verdict.reason) == (U, reason)


def test_one_wrong_side_outweighs_an_undecided_one() -> None:
    assert judge("sqrt(x) as x -> 0", 1).status is D
    assert judge("ln(x) as x -> 0", oo).status is D


@pytest.mark.parametrize(
    ("text", "answer", "assumptions"),
    [
        ("a*x as x -> oo", oo * a / Abs(a), {"a != 0", "a real"}),
        ("a*x as x -> oo", oo * sign(a), {"a != 0", "a real"}),
        ("a/x as x -> 0-", -oo * sign(a), {"a != 0", "a real"}),
        ("(a*x^2 + 1)/(b*x^2 + 1) as x -> oo", a / b, {"b != 0"}),
        ("ln(x) as x -> a", log(a), {"a > 0"}),
        ("x*a/a as x -> 2", Integer(2), {"a != 0"}),        # cancelled by SymPy
        ("x as x -> a/a", Integer(1), {"a != 0"}),
    ],
)
def test_parameters_become_assumptions(text, answer, assumptions) -> None:
    verdict = judge(text, answer)
    assert verdict.status is V and set(verdict.assumptions) == assumptions


def test_signs_of_parameters_are_not_guessed() -> None:
    assert judge("a*x as x -> oo", oo).status is U
    assert judge("a*x as x -> oo", -oo * sign(a)).status is D
    assert judge("a*x as x -> oo", a).status is D
    assert judge("exp(a*x) as x -> oo", 0).status is U
    assert judge("a^2*x as x -> oo", oo).assumptions == ("a != 0", "a real")
    assert judge("a*abs(x)/x as x -> 0", -a, a, exists=False).assumptions == ("a != 0",)


_ZERO = (sqrt(2) + sqrt(3)) ** 2 - 5 - 2 * sqrt(6)  # exactly 0, which SymPy does not notice
_ZERO_IN_A = (a + 1) ** 2 - a**2 - 2 * a - 1
_COMPLEX = Integer(-1) ** Rational(1, 3)            # no visible I


@pytest.mark.parametrize(
    "factor",
    [_ZERO, -_ZERO, _ZERO**2, 1 / _ZERO, sign(_ZERO), Abs(_ZERO), _ZERO_IN_A, _ZERO_IN_A**2, Abs(_ZERO_IN_A),
     Mul(_ZERO, 1 / _ZERO, evaluate=False)],
)
def test_zero_times_infinity_is_no_answer(factor) -> None:
    verdict = judge("a^2*x as x -> oo", Mul(oo, factor, evaluate=False))
    assert (verdict.status, verdict.reason) == (U, Reason.DOMAIN)


@pytest.mark.parametrize(
    "factor", [_COMPLEX, (b + _COMPLEX) ** 2, exp(_COMPLEX * b), Abs(b) ** I, Abs(b) ** _COMPLEX, erf(1) - 1, b, b + 1])
def test_a_factor_of_unknown_sign_is_not_positive(factor) -> None:
    for direction in (oo, -oo):
        assert judge("a^2*x as x -> oo", Mul(direction, factor, evaluate=False)).status is U


def test_constant_factors_of_known_sign() -> None:
    close = sqrt(2) + sqrt(3) - Rational(31462643699, 10**10)  # 4.2e-11
    for positive in (close, 1 / close, sqrt(2) - 1, pi - 3):
        for factor, status in ((positive, V), (-positive, D)):
            assert judge("a^2*x as x -> oo", Mul(oo, factor, evaluate=False)).status is status
            assert judge("-a^2*x as x -> oo", Mul(-oo, factor, evaluate=False)).status is status


@pytest.mark.parametrize("factor", [b**2, b**-2, Abs(b), 1 / Abs(b), sign(b) / b])
def test_a_factor_that_may_vanish_is_an_assumption(factor) -> None:
    verdict = judge("a^2*x as x -> oo", oo * factor)
    assert verdict.status is V and set(verdict.assumptions) == {"a != 0", "b != 0", "a real", "b real"}


def test_opposite_infinite_sides_need_real_parameters() -> None:
    """The sides are 1/x and -exp(2*a)/x times a constant: equal signs for a = i*pi/2."""
    assert judge("exp(a*abs(x)/x)/x as x -> 0", exists=False).assumptions == ("a real",)


def test_nowhere_defined_input_has_no_verdict() -> None:
    command = parse_safe_command("limit x/a as x -> 0")
    nowhere = parse_safe_command("limit (x/((a + 1)^2 - a^2 - 2*a - 1)) as x -> 0")
    assert verify(Claim("limit", command, (Integer(0),), domain_known=True)).status is V
    assert verify(Claim("limit", nowhere, (Integer(0),), domain_known=True)).status is U


# ---------------------------------------------------------------------------
# The expansion itself
# ---------------------------------------------------------------------------


def test_random_rational_functions_against_integer_arithmetic() -> None:
    """(x - r)^m*A / ((x - r)^n*B) at r: only m, n, A(r) and B(r) matter."""
    rng = random.Random(306)

    def polynomial(r: int) -> tuple:
        while True:
            c = [rng.randint(-5, 5) for _ in range(3)]
            if value := c[0] + c[1] * r + c[2] * r * r:
                return c[0] + c[1] * x + c[2] * x**2, value

    for _ in range(60):
        r, m, n = rng.randint(-4, 4), rng.randint(0, 4), rng.randint(0, 4)
        (top, p), (bottom, q) = polynomial(r), polynomial(r)
        expr = ((x - r) ** m * top).expand() / ((x - r) ** n * bottom).expand()
        for side in "+-":
            found = one_sided(expr, Approach(x, Integer(r), side))
            direction = -1 if side == "-" and (m - n) % 2 else 1
            assert found.infinite is (m < n)
            if m > n:
                assert found.value == 0
            elif m == n:
                assert found.value == Rational(p, q)
            else:
                assert (found.value > 0) == (Fraction(p, q) * direction > 0)


def test_random_degrees_at_infinity() -> None:
    rng = random.Random(307)
    for _ in range(40):
        top, bottom = ([rng.choice([-3, -2, -1, 1, 2, 3]) for _ in range(rng.randint(1, 6))] for _ in range(2))
        expr = sum(c * x**k for k, c in enumerate(top)) / sum(c * x**k for k, c in enumerate(bottom))
        degree = len(top) - len(bottom)
        for point in (oo, -oo):
            found = one_sided(expr, Approach(x, point, "+"))
            assert found.infinite is (degree > 0)
            if degree == 0:
                assert found.value == Rational(top[-1], bottom[-1])
            elif degree < 0:
                assert found.value == 0
            else:
                flip = -1 if point == -oo and degree % 2 else 1
                assert (found.value > 0) == (top[-1] * bottom[-1] * flip > 0)


@pytest.mark.parametrize(
    ("expr", "point", "side", "value"),
    [
        # antiderivatives need principal values and one-sided limits at jumps
        (atan(tan(x / 2) / sqrt(3)), pi, "-", pi / 2), (atan(tan(x / 2) / sqrt(3)), pi, "+", -pi / 2),
        (log(x - 1), Integer(0), "+", I * pi), (log(x - I), Integer(0), "+", -I * pi / 2),
        (sqrt(x), Integer(-4), "+", 2 * I), (cbrt(x), Integer(-8), "-", 2 * (-1) ** Rational(1, 3)),
        (erf(x), -oo, "+", Integer(-1)), (x - log(exp(x) + 1), oo, "+", Integer(0)),
        (tanh(x) * asinh(1 / x), oo, "+", Integer(0)),
    ],
)
def test_principal_values(expr, point, side, value) -> None:
    found = one_sided(expr, Approach(x, point, side, principal=True))
    assert not found.infinite and found.value == value


def test_cancelled_leading_terms_do_not_count() -> None:
    hidden = (sqrt(2) + 1) ** 2 - 3 - 2 * sqrt(2)
    assert hidden != 0  # zero, but SymPy does not evaluate it
    assert one_sided(hidden * x**2 + 1 / x, Approach(x, oo, "+")).value == 0
    with pytest.raises(Undecided):
        one_sided(x / (hidden * x), Approach(x, Integer(0), "+"))


def test_unknown_remainders_are_not_ignored() -> None:
    for expr in (sin(x), 1 / (2 + sin(x)), exp(sin(x)), x + x * sin(x), sin(x) ** 2 + cos(x) ** 2 + sin(x)):
        with pytest.raises(Undecided):
            one_sided(expr, Approach(x, oo, "+"))
    # more cancellation than the largest order resolves
    many = exp(x) - sum(x**k / Integer(expansion.factorial(k)) for k in range(30))
    with pytest.raises(Undecided):
        one_sided(many / x**30, Approach(x, Integer(0), "+"))


# ---------------------------------------------------------------------------
# With the solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "verdict"),
    [
        ("sin(x)/x as x -> 0", "solved", "verified"),
        ("1/x as x -> 0", "does_not_exist", "verified"),
        ("sin(x) as x -> oo", "does_not_exist", "verified"),
        ("a*x as x -> oo", "infinite", "verified"),
        ("ln(x) as x -> 0", "infinite", "inconclusive"),
        ("sin(1/x) + cos(1/x) as x -> 0", "does_not_exist", "inconclusive"),
        ("x*0.5 as x -> 1", "solved", "inconclusive"),
        # SymPy 1.14: a Piecewise of AccumBounds, and "does not exist" with two equal infinite sides
        ("x*sin(x) as x -> oo", "rejected", "disproven"),
        ("b/(x - a)^2 as x -> a", "rejected", "disproven"),
    ],
)
def test_solver_answers(text, status, verdict) -> None:
    output, data = solve(text)
    assert (output["status"], data["status"]) == (status, verdict)


def test_corrupted_answers_are_withheld(monkeypatch) -> None:
    real = solver_jobs._solve_limit

    def corrupted(*args):
        result = real(*args)
        extra = {name: value + 777 if name in ("left", "right") and value is not None else value
                 for name, value in result.extra.items()}
        return replace(result, answer=None if result.answer is None else result.answer + 777, extra=extra)

    monkeypatch.setattr(solver_jobs, "_solve_limit", corrupted)
    for text in ("sin(x)/x as x -> 0", "abs(x)/x as x -> 0", "x^2 as x -> a"):
        output, data = solve(text)
        assert (output["status"], data["status"]) == ("rejected", "disproven")
        assert "77" not in json.dumps(output) and not {"left", "right", "approx"} & set(output)


def test_no_heuristic_sympy_function_is_used(monkeypatch) -> None:
    import sympy

    def forbidden(*_args, **_kwargs):
        raise AssertionError("heuristic")

    for name in ("simplify", "equals", "subs", "evalf", "n", "is_constant", "factor", "limit", "series", "nseries",
                 "aseries", "leadterm", "as_leading_term", "_eval_nseries"):
        monkeypatch.setattr(sympy.Expr, name, forbidden, raising=False)
    monkeypatch.setattr(sys.modules["sympy.series.limits"], "limit", forbidden)
    assert judge("(1 - cos(x))/x^2 as x -> 0", Rational(1, 2)).status is V
    assert judge("sqrt(x^2 + x) - x as x -> oo", Rational(1, 2)).status is V
    assert judge("sin(x) as x -> oo", exists=False).status is V


def test_unknown_domain_prevents_verified(monkeypatch) -> None:
    from mathbridge.parser import commands

    def broken(*_args):
        raise ValueError

    monkeypatch.setattr(commands, "parse_domain_restrictions", broken)
    output, data = solve("sin(x)/x as x -> 0")
    assert (output["status"], data["status"], data["reason"]) == ("solved", "inconclusive", "domain")


def test_time_and_memory_failures_keep_the_answer(monkeypatch) -> None:
    def endless(*_args):
        while True:
            pass

    def exhausted(*_args):
        raise MemoryError

    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.3)
    for failure, reason in ((endless, "budget"), (exhausted, "memory")):
        monkeypatch.setattr(expansion, "decided", failure)
        output, data = solve("sin(x)/(x*(sqrt(2) + 1)) as x -> 0")
        assert (output["status"], data["status"], data["reason"]) == ("solved", "inconclusive", reason)


@pytest.mark.parametrize(
    "text", ["limit sin(q7)/(7919*q7) as q7 -> 0", "limit 7919/q7 as q7 -> 0", "limit cos(7919*q7) as q7 -> oo"])
def test_no_legacy_parser_or_generated_code(text) -> None:
    result = run_with(_TRIPWIRE, "solve_text", text)
    assert result.status is ExecutionStatus.OK, (result.status, result.code)
    assert json.loads(result.output["verification"])["status"] == "verified"


@pytest.mark.parametrize(
    "text",
    ["limit exp(exp(exp(x)))/exp(exp(x)) as x -> oo", "limit (1 + x + x^2 + x^3)^60/x^90 as x -> oo",
     "limit sin(sin(sin(sin(1/x)))) as x -> 0", "limit (cos(x) - 1)^20/x^40 as x -> 0"],
)
def test_adversarial_limits_end_within_the_limits(text) -> None:
    start = time.monotonic()
    result = run_with("", "solve_text", text)
    assert time.monotonic() - start < 20
    assert result.status in (ExecutionStatus.OK, ExecutionStatus.CPU_LIMIT, ExecutionStatus.INPUT_ERROR)
    if result.status is ExecutionStatus.OK:
        assert json.loads(result.output["verification"])["status"] != "disproven"
