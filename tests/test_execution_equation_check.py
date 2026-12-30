"""Equation and system verification (Task 03A-3).

``judge`` checks chosen candidates against the parsed problem, without the solver; ``solve`` runs
the solver as well. Expected values were derived by hand (see the comments) and never by the code
under test.
"""

import json
import signal
import time

import pytest
from sympy import (
    CRootOf, I, Integer, Rational, Symbol, exp, log, oo, pi, sqrt, symbols,
)

from mathbridge.execution import exact_check, soft_deadline, solver_jobs
from mathbridge.execution.equation_check import EquationProblem
from mathbridge.execution.exact_zero import numerator_coefficients
from mathbridge.execution.protocol import ExecutionStatus
from mathbridge.execution.verdict import Assertion, Claim, Completeness, Evidence, Method, Reason, Status
from mathbridge.execution.verification import verify
from mathbridge.parser.builder import parse_domain_restrictions
from mathbridge.parser.commands import parse_safe_command
from tests.test_execution_solver_jobs import run_with

x, y, z, a, b, c = symbols("x y z a b c")
V, D, U = Status.VERIFIED, Status.DISPROVEN, Status.INCONCLUSIVE


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


def judge(text: str, *candidates, stated: str = "", asserts: Assertion = Assertion.SOLUTIONS):
    """``stated``: conditions as fractions, "1/a" for a != 0. Completeness is always claimed."""
    command = parse_safe_command(text)
    if len(command.variables) == 1:
        candidates = [{command.variables[0]: value} for value in candidates]
    conditions = parse_domain_restrictions(stated) if stated else ()
    return verify(Claim(
        "solve", EquationProblem(command.equations, command.variables, command.restrictions),
        tuple(tuple((v, Integer(e) if isinstance(e, int) else e) for v, e in item.items()) for item in candidates),
        conditions=tuple(map(str, conditions)), stated=conditions, domain_known=True,
        completeness=Completeness.PROVEN, asserts=asserts))


def complete(verdict) -> bool:
    return verdict.completeness is Completeness.PROVEN


def solve(text: str) -> tuple[dict, dict]:
    output = solver_jobs.solve_text(text)
    return output, json.loads(output["verification"])


# ---------------------------------------------------------------------------
# One polynomial equation: correct, incomplete, repeated and wrong candidates
# ---------------------------------------------------------------------------

QUINTIC = [CRootOf(x**5 - x - 1, k) for k in range(5)]
OMEGA = Rational(-1, 2) + sqrt(3) * I / 2  # cube root of unity


@pytest.mark.parametrize(
    ("text", "candidates", "status", "all_found"),
    [
        ("solve 3x + 2 = 0", [Rational(-2, 3)], V, True),
        ("solve 3x + 2 = 0", [Rational(2, 3)], D, False),
        ("solve x^2 - 5x + 6 = 0", [2, 3], V, True),
        ("solve x^2 - 5x + 6 = 0", [2], V, False),
        ("solve x^2 - 5x + 6 = 0", [2, 2], V, False),               # one root listed twice
        ("solve x^2 - 5x + 6 = 0", [2, 4], D, False),
        ("solve x^2 + x + 1 = 0", [OMEGA, OMEGA**2], V, True),
        ("solve x^2 + x + 1 = 0", [-OMEGA], D, False),
        ("solve x^2 - 2*sqrt(2)*x + 2 = 0", [sqrt(2)], V, True),    # (x - sqrt(2))^2
        ("solve x^3 - 6x^2 + 11x - 6 = 0", [1, 2, 3], V, True),
        ("solve (x - 1)^2*(x + 2) = 0", [1, -2], V, True),          # double root counts once
        ("solve x^4 - 10x^2 + 1 = 0",                               # (sqrt2 +- sqrt3)^2 = 5 +- 2 sqrt6
         [sqrt(2) + sqrt(3), sqrt(2) - sqrt(3), sqrt(3) - sqrt(2), -sqrt(2) - sqrt(3)], V, True),
        ("solve x^4 - 10x^2 + 1 = 0", [sqrt(2) + sqrt(3), sqrt(10)], D, False),
        ("solve x^5 - x - 1 = 0", QUINTIC, V, True),
        ("solve x^5 - x - 1 = 0", QUINTIC[:4], V, False),
        ("solve x^5 - x + 1 = 0", QUINTIC, D, False),               # its roots are the negatives
        ("solve (x^2 - 2)*(x^5 - x - 1) = 0", [sqrt(2), -sqrt(2), *QUINTIC], V, True),
        ("solve (x^2 - 2)*(x^5 - x - 1) = 0", [sqrt(2), *QUINTIC], V, False),
    ],
)
def test_polynomial_candidates(text, candidates, status, all_found) -> None:
    verdict = judge(text, *candidates)
    assert (verdict.status, complete(verdict)) == (status, all_found)


@pytest.mark.parametrize(
    ("text", "roots", "duplicate"),
    [
        ("solve (x - 1)^2*(x + 2) = 0", [1, -2], 1),            # double root, rational coefficients
        ("solve x^2 - 2*sqrt(2)*x + 2 = 0", [sqrt(2)], sqrt(8) / 2 + 0),  # double root, others
        ("solve x^2 - (a + 1)*x + a = 0 for x", [a, 1], a),     # simple roots, parameter
        ("solve x^5 - x - 1 = 0", QUINTIC, QUINTIC[0]),
    ],
)
def test_repeated_candidates_add_nothing_whatever_the_multiplicity(text, roots, duplicate) -> None:
    assert complete(judge(text, *roots)) and complete(judge(text, *roots, duplicate))
    if len(roots) > 1:  # a duplicate does not replace a missing root
        assert not complete(judge(text, *roots[:-1], roots[0]))


def test_nearly_correct_candidates_are_disproven_not_accepted_numerically() -> None:
    near = Rational(14142135623730950488, 10**19)  # sqrt(2) to 19 digits
    assert judge("solve x^2 = 2", near).status is D
    verdict = judge("solve x = pi", Rational(355, 113))
    assert (verdict.status, verdict.evidence) == (D, Evidence.INTERVAL)


# ---------------------------------------------------------------------------
# Domains, extraneous roots, branches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "candidate", "status"),
    [
        ("solve (x^2 - 1)/(x - 1) = 0", -1, V),
        ("solve (x^2 - 1)/(x - 1) = 2", 1, D),                 # solves only the cancelled equation
        ("solve x + 1/(x - 1) = 1 + 1/(x - 1)", 1, D),
        ("solve x/(x^2 - 2) = sqrt(2)/(x^2 - 2)", sqrt(2), D),
        ("solve sqrt(x) = x - 2", 4, V),
        ("solve sqrt(x) = x - 2", 1, D),                       # from squaring: sqrt(1) = 1, not -1
        ("solve sqrt(x) = -1", 1, D),
        ("solve ln(x) = I*pi", -1, V),                         # principal value
        ("solve ln(x) = 3*I*pi", -1, D),
        ("solve x*ln(x) = 0", 0, D),                           # log(0) is undefined
        ("solve exp(x) = 1", 2 * pi * I, V),
        ("solve sqrt(x^2) = -x", -3, V),
        ("solve sqrt(x^2) = -x", 3, D),
        ("solve x^x = 1", 0, U),                               # 0^0 is a convention: neither accepted nor called wrong
        ("solve 1/x = 0", oo, U),                              # not a number
    ],
)
def test_domain_and_branches(text, candidate, status) -> None:
    assert judge(text, candidate).status is status


def test_excluded_roots_do_not_block_completeness_and_are_named() -> None:
    verdict = judge("solve (x - 1)*(x - 2)/(x - 1) = 0", 2)
    assert verdict.proven == ("x - 1 != 0",) and not verdict.assumptions and complete(verdict)
    # A multiplied-out pole of higher degree: x^2 - 2 divides the numerator and the denominator
    assert complete(judge("solve (x - 3)*(x^2 - 2)/(x^2 - 2) + (x - 3)/(x^2 - 2) = 0", 3)) is False  # x^2 = 1 too
    assert complete(judge("solve (x - 3)*(x^2 - 2)/(x^2 - 2) + (x - 3)/(x^2 - 2) = 0", 3, 1, -1))


def test_undecided_domain_does_not_hide_a_wrong_residual() -> None:
    text = "solve x + (y - y)/floor(x) = 5 for x"  # floor is outside the exact test
    assert judge(text, 5).status in (V, U)
    assert judge(text, 4).status is D


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def test_needed_assumptions_are_listed_whether_stated_or_not() -> None:
    stated = judge("solve a*x = b for x", b / a, stated="1/a")
    assert (stated.status, stated.assumptions, stated.proven) == (V, ("a != 0",), ()) and complete(stated)
    missing = judge("solve a*x = b for x", b / a)
    assert (missing.status, missing.assumptions) == (V, ("a != 0",))
    assert not complete(missing)  # a = 0, b = 0: every x is a solution, and nobody excluded it


def test_implied_assumptions_are_not_repeated() -> None:
    verdict = judge("solve (a^2 - 1)*x = a + 1 for x", 1 / (a - 1), stated="1/(1 - a^2)")
    assert (verdict.status, verdict.assumptions) == (V, ("1 - a**2 != 0",)) and complete(verdict)
    weaker = judge("solve (a^2 - 1)*x = a + 1 for x", 1 / (a - 1), stated="1/(a - 1)")
    assert weaker.status is V and not complete(weaker)  # a = -1: every x


def test_facts_are_separated_from_assumptions() -> None:
    verdict = judge("solve a*exp(b)*x = 1 for x", exp(-b) / a, stated="1/a + 1/exp(b)")
    assert (verdict.assumptions, verdict.proven) == (("a != 0",), ("exp(b) != 0",))


def test_impossible_condition_is_never_accepted() -> None:
    verdict = judge("solve a*x = b for x", b / a, stated="1/((a + 1)^2 - a^2 - 2*a - 1) + 1/a")
    assert (verdict.status, verdict.reason) == (U, Reason.DOMAIN)


@pytest.mark.parametrize(
    ("text", "candidate", "status", "reason"),
    [
        ("solve a*x = b for x", a / b, D, None),
        ("solve x = exp(a) for x", exp(-a), D, None),           # entire: differs almost everywhere
        ("solve sqrt(x) = a for x", a**2, U, Reason.UNDECIDED),   # only for a in the right half-plane
        ("solve sqrt(x) = -a for x", a**2, U, Reason.LOCAL_ONLY),  # wrong at a = 1, right at a = -1
        ("solve ln(x) = a for x", exp(a), U, Reason.UNDECIDED),   # only for -pi < Im(a) <= pi
        ("solve exp(x) = a for x", log(a), V, None),
        ("solve x^a = 0 for x", 0, U, Reason.DOMAIN),           # depends on re(a)
    ],
)
def test_no_symbol_is_assumed_to_be_real_or_positive(text, candidate, status, reason) -> None:
    verdict = judge(text, candidate)
    assert (verdict.status, verdict.reason) == (status, reason)


def test_parametric_quadratic_is_complete_only_with_both_roots() -> None:
    root = sqrt(b**2 - 4 * a * c)
    plus, minus = (-b + root) / (2 * a), (-b - root) / (2 * a)
    text = "solve a*x^2 + b*x + c = 0 for x"
    assert complete(judge(text, plus, minus, stated="1/a"))
    alone = judge(text, plus, stated="1/a")
    assert alone.status is V and not complete(alone)
    assert judge(text, plus, -minus, stated="1/a").status is not V  # differs from a root by -b/a


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "candidates", "status", "all_found"),
    [
        ("solve x + y = 3, x - y = 1", [{x: 2, y: 1}], V, True),
        ("solve x + y = 3, x - y = 1", [{x: 1, y: 2}], D, False),          # fits the first equation only
        ("solve x + y = 2, 2x + 2y = 4", [{x: 2 - y}], V, True),
        ("solve x + y = 2, 2x + 2y = 4", [{x: 1, y: 1}], V, False),        # one point of a line
        ("solve x + y = 2, 2x + 2y = 4", [{x: 2 + y}], D, False),
        ("solve x + y + z = 6, x + 2*y = 5, z = z for x, y, z", [{x: 7 - 2 * z, y: z - 1}], V, True),
        ("solve x + y = a, x - y = b for x, y", [{x: (a + b) / 2, y: (a - b) / 2}], V, True),
        ("solve x + y = a, x - y = b for x, y", [{x: (a - b) / 2, y: (a + b) / 2}], D, False),
        ("solve x^2 + y^2 = 5, x - y = 1", [{x: 2, y: 1}, {x: -1, y: -2}], V, False),  # nonlinear
        ("solve x^2 + y^2 = 5, x - y = 1", [{x: 2, y: 1}, {x: 1, y: -2}], D, False),
        ("solve x^5 - x = 1, y = x^2", [{x: r, y: r**2} for r in QUINTIC], V, False),
        ("solve x + 1/y = 2 + 1/y, y = 0", [{x: 2, y: 0}], D, False),
        ("solve x + y = 2, x = y", [{x: y, y: 1}], U, False),              # refers to a solved variable
    ],
)
def test_systems(text, candidates, status, all_found) -> None:
    verdict = judge(text, *candidates)
    assert (verdict.status, complete(verdict)) == (status, all_found)


def test_symbolic_determinant_needs_a_stated_condition() -> None:
    """Determinant a - 1; x = 1/(1 - a), y = (1 - 2a)/(1 - a)."""
    text, point = "solve a*x + y = 1, x + y = 2 for x, y", {x: 1 / (1 - a), y: (1 - 2 * a) / (1 - a)}
    assert complete(judge(text, point, stated="1/(a - 1)"))
    verdict = judge(text, point)
    assert (verdict.status, verdict.assumptions) == (V, ("1 - a != 0",)) and not complete(verdict)


# ---------------------------------------------------------------------------
# "No solution", identities, equalities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "proven"),
    [
        ("solve x = x + 1", True),
        ("solve 1/x = 0", True),
        ("solve (x^2 - 1)/(x - 1) = 2", True),
        ("solve x/(x^2 - 2) = sqrt(2)/(x^2 - 2)", True),
        ("solve x + y = 2, x + y = 3", True),
        ("solve x + y = 1, x - y = 0, x = 3 for x, y", True),
        ("solve x + y = 1, 2*y = 0, 1/x = 1/x for x, y", False),  # x = 1, y = 0 solves it
        ("solve x + y = 3, x - y = 1", False),
        ("solve x^2 = 4", False),
        ("solve (x - 1)*(x - 2)/(x - 1) = 0", False),            # x = 2 remains
        ("solve x + y = a, x + y = b for x, y", False),          # solvable if a = b
        ("solve sqrt(x) = -1", False),                           # true, but there is no certificate
        ("solve sin(x) = 2", False),                             # has complex solutions
        ("solve x = 1/y, y = 0", False),
    ],
)
def test_no_solution_needs_a_certificate(text, proven) -> None:
    verdict = judge(text, asserts=Assertion.NONE)
    if proven:
        assert (verdict.status, verdict.method, verdict.evidence) == (V, Method.CERTIFICATE, Evidence.EXACT)
    else:
        assert (verdict.status, verdict.reason) == (U, Reason.NO_CANDIDATES)
    assert complete(verdict) == proven


def test_empty_candidate_list_is_no_statement() -> None:
    verdict = judge("solve x = x + 1")  # even though there is indeed no solution
    assert (verdict.status, verdict.reason, complete(verdict)) == (U, Reason.NO_CANDIDATES, False)


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("solve (x + 1)^2 = x^2 + 2x + 1", V),
        ("solve sin(x)^2 + cos(x)^2 = 1", V),
        ("solve (x + 1)^2 = x^2 + 1", D),
        ("solve sqrt(x^2) = x", U),
        ("solve sqrt(x^2) = -x", D),  # fails at x = 1
    ],
)
def test_identities(text, status) -> None:
    assert judge(text, asserts=Assertion.ALWAYS).status is status


@pytest.mark.parametrize(
    ("text", "answer", "status"),
    [("sqrt(6) = sqrt(2)*sqrt(3)", "true", "verified"), ("pi = 355/113", "false", "verified"),
     ("0.5 = 1/2", "true", "inconclusive")],
)
def test_equalities_of_numbers(text, answer, status) -> None:
    output, data = solve(text)
    assert (output["answer"], data["status"]) == (answer, status)


# ---------------------------------------------------------------------------
# Solver and check together
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("solve 0.5*x = 1", "x = 2.00000000000000"),
        ("solve 3x = 1.0", "x = 0.333333333333333"),           # rounded: must not be called wrong
        ("solve 0.5*x - 0.5*x + x = 1", "x = 1"),              # no trace of the decimal after parsing
        ("solve x^2 = 2e0", "x = -1.41421356237310; x = 1.41421356237310"),
    ],
)
def test_decimal_answers_are_kept_without_a_verdict(text, answer) -> None:
    output, data = solve(text)
    assert (output["status"], output["answer"]) == ("solved", answer)
    assert (data["status"], data["reason"], data["completeness"]) == ("inconclusive", "decimal", "not_guaranteed")
    assert output["solutions_complete"] == "not_guaranteed"


def test_decimal_provenance_survives_latex() -> None:
    output = solver_jobs.solve_latex(r"0.5 x - 0.5 x + x = 1")
    assert output["answer"] == "x = 1" and json.loads(output["verification"])["reason"] == "decimal"


def test_wrong_solver_answer_is_withheld(monkeypatch) -> None:
    real = solver_jobs.solve_equation

    def wrong(*args):
        found = real(*args)
        found.items[-1] = {x: Integer(77)}
        return found

    monkeypatch.setattr(solver_jobs, "solve_equation", wrong)
    output, data = solve("solve x^2 = 4")
    assert (output["status"], data["status"], data["evidence"]) == ("rejected", "disproven", "exact")
    assert "77" not in json.dumps(output) and "solutions" not in output and "solutions_complete" not in output


def test_solver_completeness_claim_is_withdrawn_without_a_certificate(monkeypatch) -> None:
    real = solver_jobs.solve_equation

    def lossy(*args):
        found = real(*args)
        found.items = found.items[:keep]
        return found

    monkeypatch.setattr(solver_jobs, "solve_equation", lossy)
    keep = 1
    output, data = solve("solve x^2 = 4")
    assert (output["status"], output["solutions_complete"], data["status"]) == ("solved", "not_guaranteed", "verified")
    keep = 0
    output, data = solve("solve x^2 = 4")
    assert (output["status"], output["answer"]) == ("no_solution_found", "no solution found")
    assert (output["solutions_complete"], data["reason"]) == ("not_guaranteed", "no_candidates")


def test_check_does_not_use_the_solver_or_its_heuristics(monkeypatch) -> None:
    from sympy import Expr
    from sympy.solvers import solvers

    def forbidden(*_args, **_kwargs):
        raise AssertionError("heuristic used")

    for name in ("equals", "simplify", "is_constant"):
        monkeypatch.setattr(Expr, name, forbidden)
    monkeypatch.setattr(solvers, "solve", forbidden)
    assert complete(judge("solve x^2 - 5x + 6 = 0", 2, 3))
    assert complete(judge("solve x + y = 3, x - y = 1", {x: 2, y: 1}))


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "candidate"),
    [
        ("solve ((x^100 + 1)^100 + 1)^100 = 0", 10**6),      # 2 * 10^7 bits
        ("solve x!/x! + x = 1000000000", 10**9 - 1),         # residual 0, but the domain needs (10^9 - 1)!
        ("solve 2^x = 1", 10**12),
        ("solve x^65 = x", CRootOf(x**65 - x - 1, 0)),
    ],
)
def test_huge_substitutions_are_refused_before_the_work(text, candidate) -> None:
    start = time.process_time()
    verdict = judge(text, candidate)
    assert (verdict.status, verdict.reason) == (U, Reason.TOO_LARGE)
    assert time.process_time() - start < 1.0


def test_running_out_of_time_or_memory_keeps_the_answer(monkeypatch) -> None:
    def endless(*_args):
        while True:
            pass

    def exhausted(*_args):
        raise MemoryError

    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.3)
    for failure, reason in ((endless, "budget"), (exhausted, "memory")):
        monkeypatch.setattr(exact_check, "exact_zero", failure)
        output, data = solve("solve x^2 = 4")
        assert (output["answer"], output["solutions_complete"]) == ("x = -2; x = 2", "not_guaranteed")
        assert (data["status"], data["reason"]) == ("inconclusive", reason)


def test_numerators() -> None:
    assert numerator_coefficients(1 / (x - 1) - a / x, (x,)) == {(1,): 1 - a, (0,): a}
    assert numerator_coefficients((x + 1) ** 2 - x**2 - 2 * x - 1, (x,)) == {}
    for other in (sqrt(x), exp(x), 2**x, 1 / Symbol("n", integer=True)):
        assert numerator_coefficients(other + 1, (x,)) is None


def test_fresh_workers_agree() -> None:
    for text, status, completeness in (
        ("solve x^5 - x - 1 = 0", "verified", "proven"),
        ("solve a*x + y = 1, x + y = 2 for x, y", "verified", "proven"),
        ("solve x + 1/y = 2 + 1/y, y = 0", "verified", "proven"),
        ("solve sqrt(x) = a for x", "inconclusive", "not_guaranteed"),
    ):
        results = [run_with("", "solve_text", text) for _ in range(2)]
        assert all(result.status is ExecutionStatus.OK for result in results)
        assert results[0].output == results[1].output
        data = json.loads(results[0].output["verification"])
        assert (data["status"], data["completeness"]) == (status, completeness)
