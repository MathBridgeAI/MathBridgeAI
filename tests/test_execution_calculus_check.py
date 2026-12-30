"""Verification of antiderivatives and ODE solutions (Task 03A-5).

``judge`` checks a chosen answer against the parsed input, without the solver; ``solve`` runs the
solver as well. Expected values were derived by hand (see the comments).
"""

import json
import signal
import time

import pytest
from sympy import (
    Abs, Eq, Function, I, Integer, Integral, Ne, Piecewise, Rational, airyai, atan, cos, erf, exp, floor, log,
    pi, sin, sinh, sqrt, symbols, tan,
)

from mathbridge.execution import calculus_check, exact_check, soft_deadline, solver_jobs
from mathbridge.execution.protocol import ExecutionStatus
from mathbridge.execution.verdict import Claim, Completeness, Evidence, Method, Reason, Scope, Status
from mathbridge.execution.verification import verify
from mathbridge.parser.builder import parse_domain_restrictions
from mathbridge.parser.commands import parse_safe_command
from tests.test_execution_solver_jobs import _TRIPWIRE, run_with

a, b, n, x, y, C1, C2, C3 = symbols("a b n x y C1 C2 C3")
V, D, U = Status.VERIFIED, Status.DISPROVEN, Status.INCONCLUSIVE


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


def judge(text: str, *answers, stated: str = ""):
    command = parse_safe_command(text)
    ode = command.operation == "ode"
    problem = command.ode if ode else command
    conditions = parse_domain_restrictions(stated) if stated else ()
    return verify(Claim(
        "ode" if ode else "indefinite_integral", problem, tuple(Integer(v) if type(v) is int else v for v in answers),
        conditions=tuple(map(str, conditions)), stated=conditions, domain_known=problem.restrictions is not None,
        completeness=Completeness.PROVEN if ode else Completeness.NOT_APPLICABLE))


def solve(text: str) -> tuple[dict, dict]:
    output = solver_jobs.solve_text(text)
    return output, json.loads(output["verification"])


# ---------------------------------------------------------------------------
# Antiderivatives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("integrand", "right", "wrong"),
    [
        ("x^2", x**3 / 3, x**3 / 2),
        ("1/x", log(x), 1 / x**2),
        ("1/(x^2 + 1)", atan(x), atan(2 * x)),
        ("1/(x^2 - 1)", log(x - 1) / 2 - log(x + 1) / 2, log(x - 1) + log(x + 1)),
        ("x*exp(x^2)", exp(x**2) / 2, exp(x**2)),
        ("exp(-x^2)", sqrt(pi) * erf(x) / 2, sqrt(pi) * erf(x)),
        ("tan(x)", -log(cos(x)), log(cos(x))),
        ("sec(x)^2", tan(x), tan(x) ** 2),
        ("cot(x)", log(sin(x)), 1 / sin(x) ** 2),
        ("sinh(x)*cosh(x)", sinh(x) ** 2 / 2, sinh(x) ** 2),
        ("sin(x)^2", x / 2 - sin(2 * x) / 4, x / 2 + sin(2 * x) / 4),          # double angle
        ("exp(x)*sin(x)", -sqrt(2) * exp(x) * cos(x + pi / 4) / 2, exp(x) * cos(x + pi / 4)),  # shifted angle
        ("cos(a*x)*a", sin(a * x), sin(a * x) / a),
        ("2^x", 2**x / log(2), 2**x),
    ],
)
def test_right_and_wrong_antiderivatives(integrand, right, wrong) -> None:
    text = f"integrate {integrand} dx"
    verdict = judge(text, right)
    assert (verdict.status, verdict.method, verdict.evidence) == (V, Method.DIFFERENTIATION, Evidence.EXACT)
    assert judge(text, wrong).status is D


def test_constants_of_integration() -> None:
    for constant in (7, C1, log(2), exp(a) / 3):
        assert judge("integrate 2*x dx", x**2 + constant).status is V
    assert judge("integrate 2*x dx", x**2 + C1 * x).status is D     # not a constant
    assert judge("integrate x*y dx", x**2 * y / 2 + sin(y)).status is V  # constant with respect to x
    assert judge("integrate 1/x dx", log(5 * x)).status is V        # log(5*x) = log(x) + log(5) for x > 0


@pytest.mark.parametrize(
    ("integrand", "answer", "assumptions", "scope"),
    [
        ("x^2", x**3 / 3, (), Scope.GLOBAL),
        ("exp(a*x)*a", exp(a * x), (), Scope.GLOBAL),
        ("x*y/y", x**2 / 2, ("y != 0",), Scope.GLOBAL),                 # holds for every x
        ("(x^2 - 1)/(x - 1)", x**2 / 2 + x, ("x - 1 != 0",), Scope.LOCAL),
        ("1/x", log(x), ("x != 0",), Scope.LOCAL),
        ("0*(1/x) + 1", x, ("x != 0",), Scope.LOCAL),                   # the pole has been cancelled
        ("sqrt(x)", 2 * x ** Rational(3, 2) / 3, (), Scope.LOCAL),      # a branch cut, but no pole
        ("1/(x*log(x))", log(log(x)), ("x*log(x) != 0", "x != 0", "log(x) != 0"), Scope.LOCAL),
    ],
)
def test_domain_and_scope(integrand, answer, assumptions, scope) -> None:
    verdict = judge(f"integrate {integrand} dx", answer)
    assert (verdict.status, verdict.assumptions, verdict.scope) == (V, assumptions, scope)


@pytest.mark.parametrize(
    ("integrand", "answer", "reason"),
    [
        ("x", x * sqrt(x**2) / 2, Reason.UNDECIDED),        # right for x > 0, wrong for x < 0
        ("-x", x * sqrt(x**2) / 2, Reason.LOCAL_ONLY),      # the other way round: not "disproven"
        ("1", sqrt(x**2), Reason.UNDECIDED),
        ("abs(x)", x * Abs(x) / 2, Reason.UNDECIDED),       # only for real x
        ("sin(x)/x", Integral(sin(x) / x, x), Reason.UNDECIDED),  # correct, but no answer
        ("1", x + floor(x), Reason.UNDECIDED),
        ("x/((x + 1)^2 - x^2 - 2*x - 1)", x, Reason.DOMAIN),   # nowhere defined
        ("0*(1/((x + 1)^2 - x^2 - 2*x - 1))", 0, Reason.DOMAIN),
        ("0.5*x", x**2 / 4, Reason.DECIMAL),
    ],
)
def test_undecidable_antiderivatives(integrand, answer, reason) -> None:
    verdict = judge(f"integrate {integrand} dx", answer)
    assert (verdict.status, verdict.reason, verdict.scope) == (U, reason, None)


def test_every_case_of_a_parameter_is_checked() -> None:
    power = x ** (n + 1) / (n + 1)
    assert judge("integrate x^n dx", Piecewise((power, Ne(n, -1)), (log(x), True))).status is V
    assert judge("integrate x^n dx", Piecewise((log(x), Eq(n, -1)), (power, True))).status is V
    assert judge("integrate x^n dx", Piecewise((power, Ne(n, -1)), (2 * log(x), True))).status is D
    # Off by the factor 2: certain at the sample point, but x^n has branches. Never verified.
    assert judge("integrate x^n dx", Piecewise((2 * power, Ne(n, -1)), (log(x), True))).reason is Reason.LOCAL_ONLY
    assert judge("integrate x^n dx", Piecewise((power, Ne(n, 1)), (log(x), True))).status is D  # wrong exception
    assert judge("integrate x^n dx", Piecewise((power, Ne(n, -1)))).reason is Reason.DOMAIN     # n = -1 is missing
    assert judge("integrate x^n dx", Piecewise((power, n > 0), (power + 1, True))).reason is Reason.DOMAIN
    # Without cases: the condition becomes an assumption.
    verdict = judge("integrate x^n dx", power)
    assert verdict.status is V and "n + 1 != 0" in verdict.assumptions
    # a^x: the exception is log(a) = 0, so a = 1. The case a = 0 of 1/a is not part of the input at all.
    assert judge("integrate a^x dx", Piecewise((a**x / log(a), Ne(log(a), 0)), (x, True))).status is V
    assert judge("integrate 1/a dx", Piecewise((x / a, Ne(a, 0)), (77, True))).status is V


def test_multiple_antiderivatives() -> None:
    text = "double integrate 1/(x*y) dx dy"
    assert judge(text, log(x) * log(y)).status is V
    assert judge(text, log(x) * log(y) + sin(x) + y**2).status is V  # vanishes in d/dx d/dy
    assert judge(text, log(x) + log(y)).status is D


def test_stated_conditions_of_an_antiderivative() -> None:
    assert judge("integrate 1/(a*x + b) dx", log(a * x + b) / a, stated="1/a").assumptions[0] == "a != 0"
    command = parse_safe_command("integrate abs(a)*x dx")
    text_only = Claim("indefinite_integral", command, (x**2 * Abs(a) / 2,), conditions=("a real",), domain_known=True)
    assert verify(text_only).reason is Reason.DOMAIN


# ---------------------------------------------------------------------------
# ODE solutions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "right", "wrong"),
    [
        ("y' = y", C1 * exp(x), C1 * exp(x) + C2),
        ("y'' + y = 0", C1 * sin(x) + C2 * cos(x), C1 * sin(x) + C2 * sinh(x)),
        ("y'' - 3*y' + 2*y = exp(x)", (C1 + C2 * exp(x) - x) * exp(x), (C1 + C2 * exp(x) + x) * exp(x)),
        ("y' + y = sin(x)", C1 * exp(-x) - sqrt(2) * cos(x + pi / 4) / 2, C1 * exp(-x) + sin(x)),
        ("y' = y^2", -1 / (C1 + x), 1 / (C1 + x)),
        ("y' = -x/y", sqrt(C1 - x**2), x),
        ("y' = exp(y)", log(-1 / (C1 + x)), 1 / (C1 + x)),
        ("(y')^2 = 4*y", (x - C1) ** 2, C1 * (x - 1) ** 2),        # only C1 = 1 and C1 = 0 are solutions
        ("x^2*y'' + x*y' - y = 0", C1 * x + C2 / x, C1 * x + C2 / x**2),
        ("y''' = y", C1 * exp(x), C1 * exp(-x)),
    ],
)
def test_right_and_wrong_ode_solutions(text, right, wrong) -> None:
    verdict = judge(text, right)
    assert (verdict.status, verdict.method, verdict.evidence) == (V, Method.SUBSTITUTION, Evidence.EXACT)
    assert judge(text, wrong).status is D
    assert judge(text, right, wrong).status is D  # one wrong solution is enough


@pytest.mark.parametrize(
    ("text", "answer", "status"),
    [
        ("y' = y, y(0) = 1", exp(x), V),
        ("y' = y, y(0) = 1", 2 * exp(x), D),
        ("y' = y, y(0) = 1", C1 * exp(x), D),                       # only for C1 = 1
        ("y'' = -y, y(0) = 1, y'(0) = 0", cos(x), V),
        ("y'' = -y, y(0) = 1, y'(0) = 0", cos(x) + sin(x), D),      # y(0) is right, y'(0) is 1
        ("y'' = -y, y(0) = 0", C1 * sin(x), V),                     # one constant is left
        ("y' = a*y, y(b) = 2", 2 * exp(a * (x - b)), V),
        ("y' = y^2, y(0) = 1", 1 / (1 - x), V),
        ("y' = y^2, y(0) = 1, y(2) = -1", 1 / (1 - x), U),          # the pole x = 1 is in between
        ("y'' = -y, y(0) = 0, y(pi/2) = 1", sin(x), V),             # entire: both points are connected
        ("y' = 1/x, y(1) = 0", log(x), V),
        ("y' = 1/x, y(-1) = I*pi", log(x), V),                      # along the real line on the other side
        ("y' = 1/x, y(0) = 0", log(x), U),                          # the initial point is singular
        ("y' = y/x, y(0) = 0", C1 * x, U),                          # the equation is undefined at x = 0
        ("x*y' = y, y(0) = 0", C1 * x, V),                          # here it is not
        ("y' = -x/y, y(0) = 1", sqrt(1 - x**2), V),
        ("y' = -x/y, y(0) = 1", -sqrt(1 - x**2), D),
        ("y' = -x/y, y(1) = 0", sqrt(1 - x**2), U),                 # -1/0 at the initial point
        # exp(i*x) crosses the cut at x = pi: sqrt(exp(i*x)) = i to the left of it, -i to the right
        ("y' = I*y/2, y(pi) = I", sqrt(exp(I * x)), U),
        ("y' = I*y/2, y(0) = 1", exp(I * x / 2), V),
    ],
)
def test_initial_conditions(text, answer, status) -> None:
    assert judge(text, answer).status is status


@pytest.mark.parametrize(
    ("text", "answer", "assumptions", "scope"),
    [
        ("y' = y", C1 * exp(x), (), Scope.GLOBAL),
        ("y' = y^2", -1 / (C1 + x), ("C1 + x != 0",), Scope.LOCAL),
        ("y' = x*y/x", C1 * exp(x), ("x != 0",), Scope.LOCAL),
        ("y' = 1 + y^2, y(0) = 0", tan(x), ("cos(x) != 0",), Scope.LOCAL),
        ("a*y' = y", C1 * exp(x / a), ("a != 0",), Scope.GLOBAL),
        ("x*y' = y", C1 * x, (), Scope.GLOBAL),
    ],
)
def test_local_and_global_solutions(text, answer, assumptions, scope) -> None:
    verdict = judge(text, answer)
    assert (verdict.status, verdict.assumptions, verdict.scope) == (V, assumptions, scope)


@pytest.mark.parametrize(
    ("text", "answer", "assumptions", "scope", "complete"),
    [
        # 0*a^x is 0 for SymPy, but at a = 0 the input is only defined for re(x) > 0.
        ("y' = y + 0*a^x", C1 * exp(x), ("a != 0 or re(x) > 0",), Scope.LOCAL, False),
        ("y' = y + 0*a^x, y(1) = 1", exp(x - 1), ("a != 0 or re(x) > 0",), Scope.LOCAL, False),
        ("y' = a^x*y, y(1) = 0", 0, ("a != 0 or re(x) > 0",), Scope.LOCAL, False),
        ("y' = y + 0*a^y", C1 * exp(x), ("a != 0 or re(C1*exp(x)) > 0",), Scope.LOCAL, False),
        ("y' = y + 0*(a^x)^x", C1 * exp(x), ("a**x != 0 or re(x) > 0", "a != 0 or re(x) > 0"), Scope.LOCAL, False),
        # Controls: the base cannot vanish, or the input says so, or the condition is not about x.
        ("y' = 2^x*y", C1 * exp(2**x / log(2)), (), Scope.GLOBAL, True),
        ("y' = y + 0*(2^x)^x", C1 * exp(x), (), Scope.GLOBAL, True),
        ("y' = y + 0*exp(x)^a", C1 * exp(x), (), Scope.GLOBAL, True),
        ("y' = a^x*y/a, y(1) = 0", 0, ("a != 0",), Scope.GLOBAL, True),
        ("y' = y + 0*b^a", C1 * exp(x), ("b != 0 or re(a) > 0",), Scope.GLOBAL, True),
    ],
)
def test_domain_that_depends_on_the_variable_through_an_exponent(text, answer, assumptions, scope, complete) -> None:
    verdict = judge(text, answer)
    assert (verdict.status, verdict.assumptions, verdict.scope) == (V, assumptions, scope)
    assert (verdict.completeness is Completeness.PROVEN) is complete


def test_points_are_not_connected_through_an_unknown_domain() -> None:
    text = "y'' = -y + 0*{}, y(0) = 0, y(pi/2) = 1"
    assert judge(text.format("a^(x - 1)"), sin(x)).reason is Reason.LOCAL_ONLY
    assert judge(text.format("2^(x - 1)"), sin(x)).status is V
    # At the point itself only the value of the exponent counts: a^2 needs nothing, a^(-1) needs a != 0.
    assert judge("y' = 0*a^x, y(2) = 1", 1).assumptions == ("a != 0 or re(x) > 0",)
    assert judge("y' = 0*a^x, y(-1) = 1", 1).assumptions == ("a != 0",)


@pytest.mark.parametrize(
    ("integrand", "answer", "assumptions", "scope"),
    [
        ("0*a^x + x", x**2 / 2, ("a != 0 or re(x) > 0",), Scope.LOCAL),
        ("0*(a^x)^2 + 1", x, ("a != 0 or re(x) > 0",), Scope.LOCAL),
        ("0*(a^x)/a + 1", x, ("a != 0",), Scope.GLOBAL),
        ("a^x*log(a)", a**x, ("a != 0",), Scope.GLOBAL),
        ("0*a^b + 1", x, ("a != 0 or re(b) > 0",), Scope.GLOBAL),
        ("0*a^(x - x) + 1", x, (), Scope.GLOBAL),
    ],
)
def test_exponents_in_the_domain_of_an_integrand(integrand, answer, assumptions, scope) -> None:
    verdict = judge(f"integrate {integrand} dx", answer)
    assert (verdict.status, verdict.assumptions, verdict.scope) == (V, assumptions, scope)


def test_exponent_with_any_of_several_integration_variables() -> None:
    for exponent, scope in (("x", Scope.LOCAL), ("y", Scope.LOCAL), ("x*y", Scope.LOCAL), ("b", Scope.GLOBAL)):
        assert judge(f"double integrate 0*a^({exponent}) + 1 dx dy", x * y).scope is scope


def test_zero_base_with_a_symbolic_exponent_is_not_decided() -> None:
    for text, answer in (("integrate 0*0^x + x dx", x**2 / 2), ("y' = y + 0*0^x", C1 * exp(x))):
        assert judge(text, answer).reason is Reason.DOMAIN


def test_only_implied_assumptions_are_dropped() -> None:
    cases = Piecewise((x ** (n + 1) / (n + 1), Ne(n, -1)), (log(x), True))
    assert judge("integrate x^n dx", cases).assumptions == ("x != 0",)            # implies x != 0 or re(n) > 0
    assert judge("integrate 0*x^n + 1 dx", x).assumptions == ("x != 0 or re(n) > 0",)  # not the other way round
    unrelated = judge("integrate 0*x^n + 1/a dx", x / a)
    assert set(unrelated.assumptions) == {"x != 0 or re(n) > 0", "a != 0"}
    assert judge("integrate 1/(x*(x - 1)) dx", log(x - 1) - log(x)).assumptions == ("x*(x - 1) != 0",)
    # Not a polynomial fact: x*log(x) != 0 stays although both factors are listed.
    assert judge("integrate 1/(x*log(x)) dx", log(log(x))).assumptions == ("x*log(x) != 0", "x != 0", "log(x) != 0")
    # Conditions that the answer itself states are always repeated.
    stated = judge("integrate 1/a^2 dx", x / a**2, stated="1/a + 1/a^2")
    assert stated.status is V and set(stated.assumptions) == {"a != 0", "a**2 != 0"}


def test_a_solution_must_keep_the_equation_defined() -> None:
    assert judge("y*y'/y = 0", 0).status is D       # y is a divisor
    assert judge("y*y' = 0", 0).status is V
    assert judge("y' = ln(y)/ln(y) - 1", 1).status is D  # ln(1) = 0 is a divisor
    nowhere = judge("y' = y + 0*(1/((x + 1)^2 - x^2 - 2*x - 1))", exp(x))
    assert (nowhere.status, nowhere.reason) == (U, Reason.DOMAIN)


@pytest.mark.parametrize(
    ("text", "answer", "reason"),
    [
        ("y' = sqrt(y), y(0) = 0", x**2 / 4, Reason.UNDECIDED),     # sqrt(x^2/4) = x/2 only for x >= 0
        ("y' = 3*y^(2/3)", (x + C1) ** 3, Reason.UNDECIDED),
        ("y'' = x*y", C1 * airyai(x), Reason.UNDECIDED),            # right, but the function is unknown here
        ("y' = 0.5*y", C1 * exp(x / 2), Reason.DECIMAL),
        ("y' = y", Eq(log(Function("y")(x)), x + C1), Reason.UNDECIDED),  # implicit
        ("y' = y", Integral(Function("y")(x), x), Reason.UNDECIDED),
        ("y' = abs(y)", exp(x), Reason.UNDECIDED),                  # exp(x) is not positive for complex x
    ],
)
def test_undecidable_ode_solutions(text, answer, reason) -> None:
    verdict = judge(text, answer)
    assert (verdict.status, verdict.reason, verdict.scope) == (U, reason, None)


# ---------------------------------------------------------------------------
# Missing and singular solutions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "family", "missing"),
    [
        ("y' = y^2", -1 / (C1 + x), Integer(0)),
        ("y' = y*(1 - y)", 1 / (1 + C1 * exp(-x)), Integer(0)),
        ("y = x*y' + (y')^2", C1 * x + C1**2, -(x**2) / 4),         # Clairaut: the envelope of the lines
        ("(y')^2 = 4*y", (x - C1) ** 2, Integer(0)),
        ("y*y' = y", x + C1, Integer(0)),
        ("(y')^2 = 1", x + C1, C1 - x),
        ("y'' - a^2*y = 0", C1 * exp(a * x), C2 * exp(-a * x)),     # linear, but one constant is missing
    ],
)
def test_family_with_missing_solutions_is_not_complete(text, family, missing) -> None:
    for answers in ((family,), (missing,), (family, missing)):
        verdict = judge(text, *answers)
        assert (verdict.status, verdict.completeness) == (V, Completeness.NOT_GUARANTEED)


@pytest.mark.parametrize(
    ("text", "answer", "complete"),
    [
        ("y' = y", C1 * exp(x), True),
        ("y'' + y = 0", C1 * sin(x) + C2 * cos(x), True),
        ("y'' + y = 0", (C1 + C2) * sin(x), False),                  # two constants, one function
        ("y'' + y = 0", C1 * sin(x) + C2 * sin(x) / 2, False),       # Wronskian 0
        ("y'' + y = 0", C1 * sin(x), False),
        ("y' = y", C1**2 * exp(x), False),                           # not affine in C1
        ("y' = y", exp(x), False),
        ("y'' - a^2*y = 0", C1 * exp(a * x) + C2 * exp(-a * x), False),  # a = 0: C2*x is missing
        ("a*y' = y", C1 * exp(x / a), False),                        # a = 0: y = 0
        ("y'/a = y", C1 * exp(a * x), True),                         # here a = 0 is not part of the input
        ("x*y' = 2*y", C1 * x**2, False),                            # also x*|x|
        ("y' = x*y/x", C1 * exp(x), False),                          # other constants for x < 0 and x > 0
        ("exp(x)*y' = y", C1 * exp(-exp(-x)), True),                 # exp(x) never vanishes
        ("y' = C1*y", C2 * exp(C1 * x), True),                       # C1 is a parameter here
        ("y'' = -y, y(0) = 1, y'(0) = 0", cos(x), True),
        ("y'' = -y, y(0) = 0", C1 * sin(x), False),                  # true, but there is no certificate
        ("y'' = -y, y(0) = 0, y(pi) = 0", Integer(0), False),        # also every C1*sin(x)
        ("y' = sin(y), y(0) = 0", Integer(0), False),                # unique, but not linear
    ],
)
def test_completeness_of_linear_equations(text, answer, complete) -> None:
    verdict = judge(text, answer)
    assert verdict.status is V
    assert (verdict.completeness is Completeness.PROVEN) is complete


# ---------------------------------------------------------------------------
# Complete jobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "complete"),
    [
        ("integrate x^2 dx", "verified", None),
        ("integrate x*exp(x) dx", "verified", None),
        ("integrate 1/(a*x + b) dx", "verified", None),
        ("double integrate x*y dx dy", "verified", None),
        ("integrate abs(x) dx", "inconclusive", None),
        ("integrate sin(x)/x dx", "inconclusive", None),
        ("integrate exp(x^3) + 1/ln(x) dx", "inconclusive", None),
        ("y'' + y = 0", "verified", "true"),
        ("y' = y, y(0) = 2", "verified", "true"),
        ("y' = y^2", "verified", "not_guaranteed"),
        ("y' = sqrt(y), y(0) = 0", "inconclusive", "not_guaranteed"),  # the finding of the 03A-1 audit
    ],
)
def test_solver_answers(text, status, complete) -> None:
    output, data = solve(text)
    assert (data["status"], output.get("solutions_complete")) == (status, complete)
    assert output["status"] != "rejected"


def test_domain_is_shown_with_the_answer() -> None:
    output, data = solve("integrate (x^2 - 1)/(x - 1) dx")
    assert json.loads(output["domain_restrictions"]) == ["x - 1 != 0"] == data["assumptions"]
    output, data = solve("y' = x*y/x")
    assert json.loads(output["domain_restrictions"]) == ["x != 0"] == data["assumptions"]
    assert (data["scope"], solve("y' = y")[1]["scope"]) == ("local", "global")


def test_latex_input_is_verified_too() -> None:
    for text in (r"\int x \cos(x) \, dx", r"\frac{dy}{dx} = 2y"):
        assert json.loads(solver_jobs.solve_latex(text)["verification"])["status"] == "verified"


def test_corrupted_answers_are_withheld(monkeypatch) -> None:
    def corrupted(name, change):
        real = getattr(solver_jobs, name)
        monkeypatch.setattr(solver_jobs, name, lambda *args, **kwargs: change(real(*args, **kwargs)))

    def integral(result):
        result.value += 777 * x
        return result

    corrupted("indefinite", integral)
    corrupted("dsolve", lambda found: Eq(found.lhs, found.rhs + 777))
    for text in ("integrate x^2 dx", "double integrate x*y + 1/x dx dy", "y' = y", "y' = y, y(0) = 1"):
        output, data = solve(text)
        expected = ("rejected", "disproven") if not text.startswith("double") else ("solved", "verified")
        assert (output["status"], data["status"]) == expected, text  # 777*x vanishes in d/dx d/dy
        if expected[0] == "rejected":
            assert "777" not in json.dumps(output) and not {"solutions", "solutions_complete"} & set(output)


def test_unknown_domain_prevents_verified(monkeypatch) -> None:
    from mathbridge.parser import commands, ode

    def broken(*_args):
        raise ValueError

    monkeypatch.setattr(commands, "parse_domain_restrictions", broken)
    monkeypatch.setattr(ode, "node_restrictions", broken)
    for text in ("integrate x^2 dx", "y' = y"):
        output, data = solve(text)
        assert (output["status"], data["status"], data["reason"]) == ("solved", "inconclusive", "domain")
        assert data["completeness"] != "proven"


def test_checks_use_no_heuristic_sympy_function(monkeypatch) -> None:
    import sympy
    from sympy.solvers import ode

    def forbidden(*_args, **_kwargs):
        raise AssertionError("heuristic")

    for name in ("simplify", "equals", "subs", "evalf", "n", "is_constant", "factor", "integrate"):
        monkeypatch.setattr(sympy.Expr, name, forbidden)
    monkeypatch.setattr(ode, "checkodesol", forbidden)
    assert judge("integrate sin(x)^2 dx", x / 2 - sin(2 * x) / 4).status is V
    assert judge("y'' + y = 0", C1 * sin(x) + C2 * cos(x)).completeness is Completeness.PROVEN


# ---------------------------------------------------------------------------
# Limits and real workers
# ---------------------------------------------------------------------------


def test_time_and_memory_failures_keep_the_answer(monkeypatch) -> None:
    def endless(*_args):
        while True:
            pass

    def exhausted(*_args):
        raise MemoryError

    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.3)
    for failure, reason in ((endless, "budget"), (exhausted, "memory")):
        monkeypatch.setattr(exact_check, "exact_zero", failure)
        monkeypatch.setattr(calculus_check, "requirements", failure)
        for text, answer in (("integrate x^2 dx", "x**3/3"), ("y' = y", "y(x) = C1*exp(x)")):
            output, data = solve(text)
            assert (output["answer"], data["status"], data["reason"]) == (answer, "inconclusive", reason)


def test_large_answers_are_refused_before_differentiation(monkeypatch) -> None:
    large = sum((x**k * sin(k * x) for k in range(1, 400)), Integer(0))
    monkeypatch.setattr(type(large), "diff", lambda *_: pytest.fail("differentiated"))
    assert judge("integrate x dx", large).reason is Reason.TOO_LARGE
    assert judge("y' = y", large).reason is Reason.TOO_LARGE


@pytest.mark.parametrize(
    "text", ["integrate q7*x + 7919 dx", "integrate q7^x dx", "y' = q7*y + 7919*q7", "y'' + 7919*y = 0, y(0) = q7"])
def test_no_legacy_parser_or_generated_code(text) -> None:
    result = run_with(_TRIPWIRE, "solve_text", text)
    assert result.status is ExecutionStatus.OK, (result.status, result.code)
    assert json.loads(result.output["verification"])["status"] == "verified"


def test_fresh_workers_agree() -> None:
    for text in ("integrate 1/(x^4 + 1) dx", "y'' - 3*y' + 2*y = exp(x)", "integrate x^n dx"):
        first, second = (run_with("", "solve_text", text) for _ in range(2))
        assert first.status is ExecutionStatus.OK and first.output == second.output
        assert json.loads(first.output["verification"])["status"] == "verified"


@pytest.mark.parametrize(
    "text",
    [
        "integrate sin(x)^20*cos(x)^20 dx",
        "integrate 1/((x - a)*(x - b)*(x + a)*(x + b)) dx",
        "integrate exp(exp(exp(x))) dx",
        "y'''''''''' = y",
        "y'' + a*y' + b*y = exp(x)*sin(x)",
        "y' = y^30",
    ],
)
def test_adversarial_calculus_ends_within_the_limits(text) -> None:
    start = time.monotonic()
    result = run_with("", "solve_text", text)
    assert time.monotonic() - start < 20
    assert result.status in (ExecutionStatus.OK, ExecutionStatus.CPU_LIMIT, ExecutionStatus.INPUT_ERROR)
    if result.status is ExecutionStatus.OK:
        assert json.loads(result.output["verification"])["status"] != "disproven"
