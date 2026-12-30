"""Mathematical semantics of the solver jobs: domains, completeness, parameters (Task 02C-5 remediation).

These call the job functions in this process (fast); test_execution_solver_jobs.py runs the real
worker. Expected values are derived by hand or by plain numeric quadrature written here.
"""

import json
import math
import signal

import pytest
from sympy import Abs, Integer, Rational, Symbol

from mathbridge.execution import solver_integrals, solver_jobs
from mathbridge.execution.solver_errors import UnsupportedProblemError
from mathbridge.execution.solver_jobs import solve_latex, solve_text
from mathbridge.parser.builder import parse_domain_restrictions
from mathbridge.parser.commands import parse_safe_command
from mathbridge.parser.limits import LimitExceededError, UndefinedExpressionError


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    """Verification, and with it every completeness claim, needs an ignored SIGALRM."""
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


def conditions(output: dict) -> list:
    return json.loads(output.get("conditions", "[]"))


# ---------------------------------------------------------------------------
# M1 / M3: domains and completeness of equations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "solve x + 1/y = 2 + 1/y, y = 0",
        "solve x*y/y = 2, y = 0",                  # cancelled while parsing, not while solving
        "solve x + 0*(1/y) = 2, y = 0",
        "solve x + log(y) = 2 + log(y), y = 0",
        "solve x + y^(-2) = 1 + y^(-2), y = 0",
        "solve x + tan(y) - tan(y) = 1, 2*y = pi",
        "solve x + 1/(y - x) = 1 + 1/(y - x), y = 1",  # the denominator vanishes at the pair (1, 1)
        "solve x + 1/(x - 1) = 1 + 1/(x - 1)",
        "solve (x^2 - 1)/(x - 1) = 2",
        "solve x^2/x = 0",
        "solve x/x + x = 1",
        "solve x/(x^2 - 2) = sqrt(2)/(x^2 - 2)",   # irrational excluded root
        "solve x!/x! + x = 0",                     # (-1)! is undefined
        "solve 1/x = 0",
    ],
)
def test_excluded_candidates_leave_a_proven_no_solution(text: str) -> None:
    output = solve_text(text)
    assert (output["status"], output["solutions"], output["solutions_complete"]) == ("no_solution", "[]", "true")
    assert json.loads(output["domain_restrictions"])


@pytest.mark.parametrize(
    ("text", "solutions"),
    [
        ("solve x + 1/y = 2 + 1/y, y = 3", [{"x": "2", "y": "3"}]),       # same terms, defined here
        ("solve x + 1/(x - 1) = 3 + 1/(x - 1)", ["3"]),
        ("solve (x - 1)*(x - 2)/(x - 1) = 0", ["2"]),
        ("solve x + y^0 = 3 for x", ["2"]),
        ("solve (x - 1)^2 = 0", ["1"]),                                   # double root, still complete
        ("solve x^2 - 5x + 6 = 0", ["2", "3"]),
    ],
)
def test_defined_candidates_are_kept_and_complete(text: str, solutions: list) -> None:
    output = solve_text(text)
    assert (output["status"], json.loads(output["solutions"])) == ("solved", solutions)
    assert output["solutions_complete"] == "true"


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("solve x = 1/y, y = 0", "no_solution_found"),         # nonlinear: an empty result is no proof
        ("solve sqrt(x) = -1", "no_solution_found"),
        ("solve x + y = a, x + y = b for x, y", "no_solution_found"),  # solvable if a = b
        ("solve sin(x) = 1/2", "solved"),
        ("solve x^2 + y^2 = 5, x - y = 1", "solved"),
    ],
)
def test_completeness_is_not_claimed_without_a_reason(text: str, status: str) -> None:
    output = solve_text(text)
    assert (output["status"], output["solutions_complete"]) == (status, "not_guaranteed")


def test_parameters_and_free_variables_get_conditions() -> None:
    assert conditions(solve_text("solve a*x = b for x")) == ["a != 0"]
    assert conditions(solve_text("solve a*x^2 + b*x + c = 0 for x")) == ["a != 0"]
    assert conditions(solve_text("solve a*x + y = 1, x + y = 2 for x, y")) == ["a - 1 != 0"]  # determinant
    line = solve_text("solve x + y = 2, 2x + 2y + 1/x = 4 + 1/x")
    assert (line["status"], line["answer"], conditions(line)) == ("parametric", "x = 2 - y", ["2 - y != 0"])


def test_identity_reports_where_it_holds() -> None:
    output = solve_text("solve 1/x = 1/x")
    assert (output["status"], output["domain_restrictions"]) == ("identity", '["x != 0"]')


def test_undecidable_or_undefined_domains_are_refused() -> None:
    with pytest.raises(UndefinedExpressionError):  # the denominator is identically zero
        solve_text("solve 1/(sin(x)^2 + cos(x)^2 - 1) = x")
    with pytest.raises(UnsupportedProblemError):  # 0^a: depends on a
        solve_text("solve x^a/x^a + x = 1 for x")


# ---------------------------------------------------------------------------
# Domain restrictions from the syntax tree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x*y/y", ["y != 0"]),
        ("x/x = 1", ["x != 0"]),
        ("1/(x - 1) + 1/(x - 1)", ["x - 1 != 0"]),
        ("0*(1/x)", ["x != 0"]),
        ("x^(-2)", ["x != 0"]),
        ("x^a", ["x != 0 or re(a) > 0"]),
        ("ln(x)", ["x != 0"]),
        ("tan(x)", ["cos(x) != 0"]),
        ("log(x, b)", ["b != 0", "b - 1 != 0", "x != 0"]),
        ("x^2 + x/2 + sin(x) + e^x + sqrt(x)", []),
    ],
)
def test_domain_restrictions(text: str, expected: list) -> None:
    assert sorted(map(str, parse_domain_restrictions(text))) == sorted(expected)


def test_restrictions_do_not_change_command_equality() -> None:
    with_domain, plain = parse_safe_command("solve x + x^2/x = 2"), parse_safe_command("solve x + x = 2")
    assert with_domain == plain
    assert with_domain.restrictions and not plain.restrictions


def test_domain_is_reported_for_expressions_and_latex() -> None:
    output = solve_text("(x^2 - 1)/(x - 1)")
    assert (output["answer"], output["domain_restrictions"]) == ("x + 1", '["x - 1 != 0"]')
    assert solve_latex(r"\frac{x^2 - 1}{x - 1}")["domain_restrictions"] == '["x - 1 != 0"]'
    assert solve_latex(r"\frac{x^2 - 1}{x - 1} = 2")["status"] == "no_solution"


# ---------------------------------------------------------------------------
# M2: integrals with parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("integrate exp(a*x) dx from 0 to 1", "Piecewise(((exp(a) - 1)/a, Ne(a, 0)), (1, True))"),
        ("integrate exp(a*x) dx from 1 to 0", "Piecewise(((1 - exp(a))/a, Ne(a, 0)), (-1, True))"),
        ("integrate cos(a*x) dx from 0 to pi", "Piecewise((sin(pi*a)/a, Ne(a, 0)), (pi, True))"),
        ("integrate x^a dx from 1 to 2", "Piecewise(((2**(a + 1) - 1)/(a + 1), Ne(a, -1)), (log(2), True))"),
        ("integrate exp(a*x) dx", "Piecewise((exp(a*x)/a, Ne(a, 0)), (x, True))"),
        ("integrate x^a dx", "Piecewise((x**(a + 1)/(a + 1), Ne(a, -1)), (log(x), True))"),
        ("integrate a*x^2 dx from 0 to 1", "a/3"),
        # int_0^1 (e^(ay) - 1)/a dy = (e^a - 1 - a)/a^2; for a = 0 the area 1/2 of the triangle
        ("double integrate exp(a*x) dx dy from 0 to y, 0 to 1",
         "Piecewise(((-a + exp(a) - 1)/a**2, Ne(a, 0)), (1/2, True))"),
        ("double integrate a*x*y dx dy from 0 to y, 0 to 1", "a/8"),
    ],
)
def test_parameter_cases_are_complete(text: str, answer: str) -> None:
    output = solve_text(text)
    assert (output["status"], output["answer"], conditions(output)) == ("solved", answer, [])


@pytest.mark.parametrize(
    ("text", "fragments", "expected_conditions"),
    [
        ("integrate x^a dx from 0 to 1", ["1/(a + 1), Ne(a, -1) & (re(a) + 1 > 0)", "(oo, True)"], []),
        ("integrate exp(-a*x) dx from 0 to oo", ["1/a, Abs(arg(a)) < pi/2", "Integral("], []),
        ("integrate x^(-a) dx from 1 to oo", ["1/(a - 1), re(a) > 1", "Integral("], []),
        ("integrate 1/(x - a) dx from 0 to 1", ["log(1 - a)"], ["-a + x != 0 for 0 <= x <= 1"]),
        ("integrate 1/(1 + a*x) dx from 0 to 1", ["log(a + 1)/a"], ["a*x + 1 != 0 for 0 <= x <= 1", "a != 0"]),
        ("integrate 1/x dx from 1 to a", ["log(a)"], ["x != 0 for 1 <= x <= a", "a != 0"]),
        ("integrate abs(x - a) dx from 0 to 1", ["Min(1, Max(0, a))"], ["a real"]),
    ],
)
def test_conditional_results_say_when_they_hold(text: str, fragments: list, expected_conditions: list) -> None:
    output = solve_text(text)
    assert output["status"] == "conditional"
    assert all(fragment in output["answer"] for fragment in fragments)
    assert set(conditions(output)) <= set(expected_conditions) and bool(conditions(output)) == bool(expected_conditions)


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("integrate 1/x dx from -1 to 1", "undefined"),
        ("integrate a/x dx from -1 to 1", "undefined"),
        ("integrate 1/(x^2 - 1) dx from 0 to 2", "undefined"),   # pole at 1
        ("integrate tan(x) dx from 0 to pi", "undefined"),       # pole at pi/2
        ("integrate 1/sin(x) dx from 1 to 4", "undefined"),      # pole at pi
        ("integrate 1/x dx from 0 to 1", "divergent"),
        ("integrate 1/(x - 1)^2 dx from 0 to 2", "divergent"),
        ("integrate exp(a*x)/(x - 1/2) dx from 0 to 1", "no_closed_form"),
        ("integrate x^x dx from 0 to 1", "no_closed_form"),
    ],
)
def test_divergent_undefined_and_unevaluated_are_distinguished(text: str, status: str) -> None:
    assert solve_text(text)["status"] == status


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("integrate 1/sqrt(x) dx from 0 to 1", "2"),             # integrable singularity
        ("integrate log(x) dx from 0 to 1", "-1"),
        ("integrate sin(x)/x dx from 0 to oo", "pi/2"),          # removable singularity
        ("integrate 1/x^2 dx from 1 to oo", "1"),
        ("integrate sqrt(x^2) dx from -1 to 1", "1"),            # kinks: quadrature is less accurate there
        ("integrate abs(x - 1/3) dx from 0 to 1", "5/18"),       # (1/9 + 4/9)/2
        ("integrate abs(sin(x)) dx from 0 to 2*pi", "4"),
        ("integrate 1/(x - 3)^2 dx from 0 to 1", "1/6"),         # pole outside: 1/2 - 1/3
        ("integrate 1/(2 + cos(x)) dx from 0 to 2*pi", "2*sqrt(3)*pi/3"),  # 2 pi/sqrt(3)
        ("double integrate 1/y dx dy from 0 to y, 0 to 1", "1"),
        ("double integrate 1/(x + y) dx dy from 0 to 1, 0 to 1", "log(4)"),
    ],
)
def test_harmless_singularities_are_still_solved(text: str, answer: str) -> None:
    output = solve_text(text)
    assert (output["status"], output["answer"]) == ("solved", answer)


@pytest.mark.parametrize(
    ("bounds", "path", "low", "high"),
    [
        ("0 to 1", "0 <= x <= 1", 0.0, 1.0),
        ("1 to 0", "0 <= x <= 1", 1.0, 0.0),
        ("-2 to -1", "-2 <= x <= -1", -2.0, -1.0),
        ("-1 to -2", "-2 <= x <= -1", -1.0, -2.0),
        ("sqrt(2) to 1", "1 <= x <= sqrt(2)", math.sqrt(2), 1.0),
    ],
)
def test_path_conditions_are_ordered_and_orientation_is_kept(monkeypatch, bounds, path, low, high) -> None:
    values: list = []
    real_definite = solver_jobs.definite
    monkeypatch.setattr(solver_jobs, "definite", lambda *args: values.append(real_definite(*args)) or values[-1])
    output = solve_text(f"integrate 1/(x - a) dx from {bounds}")
    assert output["status"] == "conditional"
    assert f"-a + x != 0 for {path}" in conditions(output)
    (symbol,) = values[0].value.free_symbols
    for a in (3, -3):  # outside every path: int 1/(x - a) dx = log|(high - a)/(low - a)|
        expected = math.log((high - a) / (low - a))
        assert complex(values[0].value.subs(symbol, a)) == pytest.approx(expected, abs=1e-12)


def test_path_conditions_with_reversed_infinite_and_symbolic_bounds() -> None:
    reversed_infinite = solve_text("integrate 1/(x^2 + a^2) dx from oo to 0")
    assert "a**2 + x**2 != 0 for 0 <= x <= oo" in conditions(reversed_infinite)
    # The order of 1 and a is not known: the bounds are shown as they were given.
    assert "x != 0 for 1 <= x <= a" in conditions(solve_text("integrate 1/x dx from 1 to a"))


def test_wrong_sympy_results_are_not_returned() -> None:
    # SymPy 1.14: 0 here, but the value is 2 pi/sqrt(a^2 - 1) for a > 1
    assert solve_text("integrate 1/(a + cos(x)) dx from 0 to 2*pi")["status"] == "no_closed_form"
    # SymPy 1.14: 1 for a = 0, but the integrand is then the constant e^b
    output = solve_text("integrate exp(a*x + b) dx from 0 to 1")
    assert output["status"] == "conditional" and "(1, True)" not in output["answer"]


@pytest.mark.parametrize("text", ["double integrate 1/(x - y) dx dy from 0 to 1, 0 to 1",
                                  "double integrate 1/(x - y)^2 dx dy from 0 to 1, 0 to 1"])
def test_singularities_inside_a_region_are_refused(text: str) -> None:
    with pytest.raises(UnsupportedProblemError):
        solve_text(text)


@pytest.mark.parametrize(("wrong", "accepted"), [("1", True), ("0", False), ("51/50", False)])
def test_numeric_check_still_rejects_wrong_values_at_a_kink(monkeypatch, wrong: str, accepted: bool) -> None:
    monkeypatch.setattr(solver_integrals, "safe_real_integrate", lambda *args: Rational(wrong))
    x = Symbol("x")
    assert (solver_integrals.definite(Abs(x), [(x, Integer(-1), Integer(1))]).status == "solved") is accepted


def simpson(f, low: float, high: float, n: int = 2000) -> complex:
    h = (high - low) / n
    return h / 3 * sum((1 if i in (0, n) else 4 if i % 2 else 2) * f(low + i * h) for i in range(n + 1))


@pytest.mark.parametrize("a", [2.5, -2.5, 0.75 + 1.5j])
@pytest.mark.parametrize(
    ("text", "integrand"),
    [
        ("integrate exp(a*x) dx from 0 to 1", lambda x, a: math.e ** (a * x)),
        ("integrate 1/(x - a) dx from 0 to 1", lambda x, a: 1 / (x - a)),
        ("integrate 1/(x^2 - a) dx from 0 to 1", lambda x, a: 1 / (x * x - a)),
        ("integrate x*exp(a*x) dx from 0 to 1", lambda x, a: x * math.e ** (a * x)),
    ],
)
def test_formulas_match_independent_quadrature(monkeypatch, text: str, integrand, a) -> None:
    """Real and complex parameters, compared with Simpson's rule on the integrand written here."""
    values: list = []
    real_definite = solver_jobs.definite
    monkeypatch.setattr(solver_jobs, "definite", lambda *args: values.append(real_definite(*args)) or values[-1])
    solve_text(text)
    (symbol,) = values[0].value.free_symbols
    assert complex(values[0].value.subs(symbol, a)) == pytest.approx(simpson(lambda x: integrand(x, a), 0.0, 1.0), abs=1e-9)


# ---------------------------------------------------------------------------
# M4: metadata and output size
# ---------------------------------------------------------------------------


def test_derivative_of_abs_says_real() -> None:
    assert conditions(solve_text("differentiate abs(x)")) == ["x real"]


def test_interpreted_latex_counts_towards_the_output_size(monkeypatch) -> None:
    output = solve_latex(r"\frac{1}{2} + \frac{1}{3}")
    size = sum(len(k) + len(v) for k, v in output.items())
    monkeypatch.setattr(solver_jobs, "MAX_OUTPUT_CHARS", size)
    assert solve_latex(r"\frac{1}{2} + \frac{1}{3}") == output
    monkeypatch.setattr(solver_jobs, "MAX_OUTPUT_CHARS", size - 1)
    with pytest.raises(LimitExceededError):
        solve_latex(r"\frac{1}{2} + \frac{1}{3}")
