"""Verification foundation (Task 03A-2): contract, exact zero test, soft deadline, dispatch, output.

The checks used here are small test doubles; end-to-end tests install them in a real production
worker. The equation checks: test_execution_equation_check.py. Expected values were derived by hand.
"""

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
from sympy import (
    Abs, CRootOf, E, Float, Function, I, ImmutableMatrix, Integer, Integral, Matrix, Pow, Rational, Symbol, asinh, atan, cos,
    cosh, diff, exp, floor, log, nan, oo, pi, sin, sinh, solve, sqrt, symbols, tan, zoo,
)

from mathbridge.execution import response_budget, soft_deadline, solver_jobs, verification
from mathbridge.execution.exact_zero import Zero, exact_zero
from mathbridge.execution.protocol import (
    MAX_OUTPUT_FIELDS, ExecutionLimits, ExecutionRequest, ExecutionResult, ExecutionStatus, ProtocolError,
    encode_request, encode_response,
)
from mathbridge.execution.soft_deadline import Failure, available_seconds, run_bounded
from mathbridge.execution.verdict import Scope
from mathbridge.execution.verification import (
    Claim, Completeness, Evidence, Method, Reason, Status, Verdict, inconclusive, verify,
)
from mathbridge.execution.worker import _BOOTSTRAP, worker_command
from mathbridge.parser.commands import parse_safe_command
from mathbridge.parser.limits import LimitExceededError
from tests.test_execution_solver_jobs import _TRIPWIRE, IS_LINUX, ROOT, run_with

S = ExecutionStatus
x, y, a = symbols("x y a")
VERIFIED = Verdict(Status.VERIFIED, Method.SUBSTITUTION, Evidence.EXACT)
DISPROVEN = Verdict(Status.DISPROVEN, Method.SUBSTITUTION, Evidence.EXACT)


def claim(**changes) -> Claim:
    values = {"operation": "solve", "problem": (x**2, Integer(4)), "candidates": (Integer(2), Integer(-2)),
              "domain_known": True, "completeness": Completeness.PROVEN}
    return Claim(**{**values, **changes})


def run(verdict, **changes) -> Verdict:
    return verify(claim(**changes), {"solve": lambda _claim: verdict})


@pytest.fixture(autouse=True)
def timer_is_always_restored():
    """SIGALRM is ignored, as in a worker; every test must leave it like that, with no timer."""
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    state = signal.getsignal(signal.SIGALRM), signal.getitimer(signal.ITIMER_REAL)
    signal.setitimer(signal.ITIMER_REAL, 0.0)
    signal.signal(signal.SIGALRM, before)
    assert state == (signal.SIG_IGN, (0.0, 0.0))


# ---------------------------------------------------------------------------
# Exact zero test
# ---------------------------------------------------------------------------

CUBIC = x**3 - 3 * x + 1
HIDDEN_ZERO = (x + 1) ** 2 - x**2 - 2 * x - 1


@pytest.mark.parametrize(
    "expr",
    [
        Integer(0),
        HIDDEN_ZERO,
        (a**2 - 1) / (a - 1) - a - 1,
        sqrt(x + 1) ** 3 - (x + 1) * sqrt(x + 1),
        (sqrt(2) + sqrt(3)) ** 2 - 5 - 2 * sqrt(6),
        (1 + I) ** 4 + 4,
        sin(x) ** 2 + cos(x) ** 2 - 1,
        cosh(x) ** 2 - sinh(x) ** 2 - 1,
        tan(x) * cos(x) - sin(x),
        (exp(x) + 1) ** 2 - exp(2 * x) - 2 * exp(x) - 1,
        CRootOf(x**5 - x + 1, 0) ** 5 - CRootOf(x**5 - x + 1, 0) + 1,
        *(CUBIC.subs(x, root) for root in solve(CUBIC, x)),
        diff(x * sqrt(1 - x**2) / 2, x) - sqrt(1 - x**2) + 1 / (2 * sqrt(1 - x**2)),
    ],
)
def test_exact_zero(expr) -> None:
    result = exact_zero(expr)
    assert (result.outcome, result.exact) == (Zero.ZERO, True)


@pytest.mark.parametrize(
    ("expr", "outcome", "exact"),
    [
        (Rational(1, 10**30), Zero.NONZERO, True),
        (pi - Rational(355, 113), Zero.NONZERO, False),
        # Differs from an integer by only 7.5e-13 (Ramanujan's constant)
        (exp(pi * sqrt(163)) - 640320**3 - 744, Zero.NONZERO, False),
        (sqrt(2) + sqrt(3) - pi, Zero.NONZERO, False),
        (sqrt(-2) - 1, Zero.NONZERO, False),
        (a * x - 1, Zero.NOT_IDENTICALLY_ZERO, True),  # still zero at x = 1/a: not called NONZERO
        (1 / (x - a), Zero.NOT_IDENTICALLY_ZERO, True),
        (sin(x) - x, Zero.NOT_IDENTICALLY_ZERO, False),
    ],
)
def test_exact_nonzero(expr, outcome, exact) -> None:
    result = exact_zero(expr)
    assert (result.outcome, result.exact) == (outcome, exact)


@pytest.mark.parametrize(
    ("expr", "reason"),
    [
        (sqrt(x**2) - x, "undecided"),              # true for x > 0 only: x is not assumed real or positive
        (log(x**2) - 2 * log(x), "undecided"),
        (sqrt(x) * sqrt(y) - sqrt(x * y), "undecided"),  # wrong for x = y = -1
        (Abs(x) - x, "undecided"),
        (1 / HIDDEN_ZERO, "undecided"),             # defined nowhere
        (log(HIDDEN_ZERO), "undecided"),
        (sqrt(5 + 2 * sqrt(6)) - sqrt(2) - sqrt(3), "undecided"),  # zero, but not shown by these rules
        (Float("0.5") * x - 1, "decimal"),
        (Float(0), "decimal"),
        (oo, "unsupported"), (nan, "unsupported"), (zoo, "unsupported"),
        (floor(x), "unsupported"),
        (Function("f")(x), "unsupported"),
        (Integral(x, x), "unsupported"),
        (Symbol("n", integer=True) - 1, "unsupported"),
        (Symbol("m", negative=True) + 1, "unsupported"),
        (Symbol("A", commutative=False), "unsupported"),
        (Matrix([1]), "unsupported"),
        (Integer(10) ** 7000, "too_large"),
        (sum(Symbol(f"s{i}") for i in range(20)), "too_large"),
        ((x + 1) ** 1000 - 1, "too_large"),
    ],
)
def test_undecidable_expressions(expr, reason) -> None:
    result = exact_zero(expr)
    assert (result.outcome, result.reason) == (Zero.UNDECIDED, reason)


QUINTIC = CRootOf(x**5 - x - 1, 0)


@pytest.mark.parametrize(
    ("expr", "outcome"),
    [
        (QUINTIC**5 - QUINTIC - 1, Zero.ZERO),
        ((QUINTIC**5 - 1) / QUINTIC - 1, Zero.ZERO),
        (QUINTIC**2 - 2, Zero.NONZERO),                  # degree 5 is prime: no quadratic relation
        (1 / (QUINTIC**2 - 2), Zero.NONZERO),
        (a * QUINTIC - a, Zero.NOT_IDENTICALLY_ZERO),
        (CRootOf(x**64 - x - 1, 0) ** 64 - CRootOf(x**64 - x - 1, 0) - 1, Zero.ZERO),  # largest degree
    ],
)
def test_polynomial_roots_are_decided_exactly(expr, outcome) -> None:
    result = exact_zero(expr)
    assert (result.outcome, result.exact) == (outcome, True)


HALF = Rational(1, 2)


def raw_power(base, exponent):
    """A power as SymPy may keep it inside a larger expression, without its automatic rules."""
    return Pow(base, exponent, evaluate=False)


@pytest.mark.parametrize(
    ("expr", "outcome"),
    [
        (raw_power(Integer(0), HALF), Zero.ZERO),
        (raw_power(Integer(0), Integer(3)), Zero.ZERO),
        (raw_power(Integer(0), -HALF), Zero.UNDECIDED),
        (raw_power(Integer(0), Integer(-1)), Zero.UNDECIDED),
        (raw_power(Integer(0), Integer(0)), Zero.UNDECIDED),
        (raw_power(Integer(0), a), Zero.UNDECIDED),          # depends on re(a)
        (raw_power(Integer(0), sqrt(2)), Zero.UNDECIDED),
        (raw_power(HIDDEN_ZERO, HALF), Zero.UNDECIDED),      # zero, but never called nonzero
        # A root that is rational after all has no irreducible polynomial x^n - p
        (raw_power(Integer(4), HALF) - 2, Zero.ZERO),
        (raw_power(Integer(8), Rational(1, 3)) - 2, Zero.ZERO),
        (raw_power(Rational(4, 9), -HALF) - Rational(3, 2), Zero.ZERO),
        (raw_power(Integer(1), HALF) - 1, Zero.ZERO),
        (raw_power(Integer(4), HALF) + 2, Zero.NONZERO),     # principal root 2, not -2
        (raw_power(Integer(-8), Rational(1, 3)) + 2, Zero.NONZERO),  # principal root 1 + sqrt(3)*I
        (raw_power(Integer(-8), Rational(1, 3)) - 2 * exp(I * pi / 3), Zero.ZERO),
        (raw_power(Integer(10**14), HALF) - 10**7, Zero.UNDECIDED),  # not factored: no claim
    ],
)
def test_unevaluated_powers_of_special_bases(expr, outcome) -> None:
    assert exact_zero(expr).outcome is outcome


@pytest.mark.parametrize(
    ("expr", "outcome"),
    [
        (x ** (a + 1) / x - x**a, Zero.ZERO),
        (x ** (2 * a) - (x**a) ** 2, Zero.ZERO),
        (2 ** (x + 3) - 8 * 2**x, Zero.ZERO),
        (x ** (a / 2) * x ** (a / 2) - x**a, Zero.ZERO),
        ((x**a) ** Rational(1, 2) - x ** (a / 2), Zero.UNDECIDED),  # x = 1, a = 2*pi*i*k... : another branch
        ((x * y) ** a - x**a * y**a, Zero.UNDECIDED),               # false for x = y = -1, a = 1/2
        (x ** (a + 1) - x**a, Zero.NOT_IDENTICALLY_ZERO),
        (asinh(x) - asinh(x) / 2 - asinh(x) / 2, Zero.ZERO),
        (asinh(x) - log(x + sqrt(x**2 + 1)), Zero.UNDECIDED),       # true, but not known to the normal form
    ],
)
def test_symbolic_powers_and_asinh(expr, outcome) -> None:
    assert exact_zero(expr).outcome is outcome


def test_two_different_polynomial_roots_are_not_treated_as_independent() -> None:
    """r0 + ... + r4 = 0 (no x^4 term): the formal result is not zero, so nothing may be concluded."""
    assert exact_zero(sum(CRootOf(x**5 - x - 1, k) for k in range(5))).outcome is Zero.UNDECIDED


@pytest.mark.parametrize(
    "expr",
    [
        CRootOf(x**65 - x - 1, 0),                                    # degree
        CRootOf(x**5 - x - 10**2500, 0),                              # digits of one coefficient
        sum(CRootOf(x**40 - x - n, 0) for n in range(1, 60)),         # all polynomials together
        (sum(symbols("t0:12")) + 1) ** 40,                            # C(52, 12) terms
        (10**300 * x + 1) ** 60 - 1,                                  # 60 * 1000 bits
        (QUINTIC + 1) ** 64 * (QUINTIC + 2) ** 64 * (x + y + a) ** 60,
    ],
    ids=["degree", "coefficient", "aggregate", "terms", "bits", "product"],
)
def test_hidden_complexity_is_refused_before_the_work(expr) -> None:
    start = time.process_time()
    result = exact_zero(expr)
    assert (result.outcome, result.reason) == (Zero.UNDECIDED, "too_large")
    assert time.process_time() - start < 1.0


def test_true_branch_dependent_identities_are_never_reported_as_false() -> None:
    """Zero at every sample point used, but not an identity: no statement in either direction."""
    assert exact_zero(atan(x) + atan(1 / x) - pi / 2).outcome is Zero.UNDECIDED


def test_zero_test_uses_no_random_or_heuristic_sympy_function(monkeypatch) -> None:
    from sympy import Expr
    from sympy.core import random as sympy_random

    def forbidden(*_args, **_kwargs):
        raise AssertionError("heuristic used")

    monkeypatch.setattr(Expr, "equals", forbidden)
    monkeypatch.setattr(Expr, "_random", forbidden)
    monkeypatch.setattr(Expr, "simplify", forbidden)
    for name in ("random", "uniform", "randint", "random_complex_number"):
        monkeypatch.setattr(sympy_random, name, forbidden)
    assert exact_zero(sqrt(x + 1) ** 3 - (x + 1) * sqrt(x + 1)).outcome is Zero.ZERO
    assert exact_zero(pi - E - I).outcome is Zero.NONZERO


# ---------------------------------------------------------------------------
# Claim and verdict contract
# ---------------------------------------------------------------------------


def test_claim_is_immutable_and_rejects_mutable_values() -> None:
    made = claim(problem=parse_safe_command("solve x^2 = 4"), candidates=(ImmutableMatrix([1, 2]), (x, Integer(1))))
    with pytest.raises(FrozenInstanceError):
        made.candidates = ()
    for changes in ({"candidates": [Integer(2)]}, {"candidates": ({x: 2},)}, {"candidates": (Matrix([1]),)},
                    {"problem": [x]}, {"problem": 0.5}, {"conditions": ["a != 0"]}, {"conditions": ("",)},
                    {"domain_known": 1}, {"completeness": "proven"}):
        with pytest.raises(TypeError):
            claim(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"evidence": Evidence.NUMERIC}, {"evidence": Evidence.INTERVAL}, {"evidence": Evidence.NONE},
        {"method": Method.NONE}, {"reason": Reason.UNDECIDED}, {"undecided": ("a != 0",)}, {"omitted": 1},
        {"status": Status.DISPROVEN, "evidence": Evidence.NUMERIC},
        {"status": Status.INCONCLUSIVE},  # needs a reason
        {"status": Status.UNSUPPORTED, "reason": Reason.UNDECIDED},
        {"status": Status.DISPROVEN, "scope": Scope.LOCAL},
    ],
)
def test_inconsistent_verdicts_cannot_be_built(changes) -> None:
    with pytest.raises(ValueError):
        replace(VERIFIED, **changes)


def test_all_statuses_serialize_with_a_fixed_schema() -> None:
    unsupported = Verdict(Status.UNSUPPORTED, reason=Reason.NO_VERIFIER)
    for verdict in (VERIFIED, DISPROVEN, inconclusive(Reason.UNDECIDED), unsupported):
        data = json.loads(verdict.to_json())
        assert list(data) == ["status", "method", "evidence", "reason", "completeness", "assumptions", "proven",
                              "undecided", "omitted", "scope"]
        assert data["status"] == verdict.status.value


# ---------------------------------------------------------------------------
# Dispatch rules
# ---------------------------------------------------------------------------


def test_each_status_can_be_reached() -> None:
    assert run(VERIFIED).status is Status.VERIFIED
    assert run(DISPROVEN).status is Status.DISPROVEN
    assert run(inconclusive(Reason.UNDECIDED)).status is Status.INCONCLUSIVE
    missing = verify(claim(), {})
    assert (missing.status, missing.reason) == (Status.UNSUPPORTED, Reason.NO_VERIFIER)


def test_a_check_based_on_the_zero_test_separates_true_and_false_claims() -> None:
    def substitute(c: Claim) -> Verdict:
        lhs, rhs = c.problem
        outcomes = {exact_zero((lhs - rhs).subs(x, value)).outcome for value in c.candidates}
        if Zero.NONZERO in outcomes:
            return DISPROVEN
        return VERIFIED if outcomes == {Zero.ZERO} else inconclusive(Reason.UNDECIDED)

    checks = {"solve": substitute}
    assert verify(claim(), checks).status is Status.VERIFIED
    assert verify(claim(candidates=(Integer(2), Integer(3))), checks).status is Status.DISPROVEN
    wrong_by_little = claim(problem=(x, pi), candidates=(Rational(355, 113),))
    assert verify(wrong_by_little, checks).status is Status.DISPROVEN
    branch = claim(problem=(sqrt(x**2), y), candidates=(y,))
    assert verify(branch, checks).status is Status.INCONCLUSIVE


def test_empty_candidate_list_is_never_verified() -> None:
    verdict = run(VERIFIED, candidates=())
    assert (verdict.status, verdict.reason) == (Status.INCONCLUSIVE, Reason.NO_CANDIDATES)
    assert verdict.completeness is Completeness.NOT_GUARANTEED  # the solver's argument alone is no proof


def test_numeric_evidence_stays_inconclusive() -> None:
    verdict = run(inconclusive(Reason.NUMERIC_ONLY, Evidence.NUMERIC))
    assert (verdict.status, verdict.evidence) == (Status.INCONCLUSIVE, Evidence.NUMERIC)


def test_conditions_must_be_accounted_for() -> None:
    conditions = ("a != 0", "a real")
    forgotten = run(replace(VERIFIED, assumptions=("a != 0",)), conditions=conditions)
    assert (forgotten.status, forgotten.reason) == (Status.INCONCLUSIVE, Reason.DOMAIN)
    assert (forgotten.assumptions, forgotten.undecided) == (("a != 0",), ("a real",))
    covered = run(replace(VERIFIED, assumptions=("a real",), proven=("a != 0",)), conditions=conditions)
    assert covered.status is Status.VERIFIED
    assert (covered.assumptions, covered.proven) == (("a real",), ("a != 0",))
    for other in (DISPROVEN, inconclusive(Reason.UNDECIDED)):
        assert run(other, conditions=conditions).undecided == conditions


def test_unknown_domain_prevents_verified() -> None:
    verdict = run(VERIFIED, domain_known=False)
    assert (verdict.status, verdict.reason) == (Status.INCONCLUSIVE, Reason.DOMAIN)


@pytest.mark.parametrize("changes", [{"problem": (Float("0.1") * x, x / 10)}, {"candidates": (Float("0.3333"),)}])
def test_decimals_prevent_verified(changes) -> None:
    assert Float("0.1") * x - x / 10 == 0  # SymPy hides the decimal from a check
    verdict = run(VERIFIED, **changes)
    assert (verdict.status, verdict.reason) == (Status.INCONCLUSIVE, Reason.DECIMAL)


@pytest.mark.parametrize("verdict", [VERIFIED, DISPROVEN])
@pytest.mark.parametrize(
    "changes",
    [
        {"decimal": True},                          # written as 0.5*x - 0.5*x: no Float is left
        {"problem": (Float("0.1") * x, x / 10)},
        {"candidates": (Float("0.333333333333333"),)},
    ],
)
def test_decimals_prevent_a_conclusion_in_both_directions(verdict, changes) -> None:
    result = run(verdict, **changes)
    assert (result.status, result.reason) == (Status.INCONCLUSIVE, Reason.DECIMAL)
    assert run(verdict).status is verdict.status  # control


def test_completeness_is_never_raised_by_a_check() -> None:
    proud = replace(VERIFIED, completeness=Completeness.PROVEN)
    assert run(proud, completeness=Completeness.NOT_GUARANTEED).completeness is Completeness.NOT_GUARANTEED
    assert run(replace(DISPROVEN, completeness=Completeness.PROVEN)).completeness is Completeness.NOT_GUARANTEED
    assert run(proud).completeness is Completeness.NOT_GUARANTEED  # claimed by both, but no certificate


@pytest.mark.parametrize(
    ("certificate", "certified"),
    [(lambda _c: True, True), (lambda _c: False, False), (lambda _c: 1, False), (lambda _c: spin(), False),
     (lambda _c: _raise(MemoryError()), False), (lambda _c: _raise(RuntimeError()), False)],
    ids=["yes", "no", "not-a-bool", "timeout", "memory", "error"],
)
def test_a_failing_certificate_costs_completeness_but_not_the_verdict(certificate, certified, monkeypatch) -> None:
    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.4)
    verdict = verify(claim(), {"solve": lambda _c: VERIFIED}, {"solve": certificate})
    assert verdict.status is Status.VERIFIED
    assert (verdict.completeness is Completeness.PROVEN) == certified


def _raise(error: BaseException):
    raise error


@pytest.mark.parametrize(
    ("check", "reason"),
    [
        (lambda _c: _raise(MemoryError()), Reason.MEMORY),
        (lambda _c: _raise(RuntimeError("API_KEY=sk-test")), Reason.CHECK_FAILED),
        (lambda _c: _raise(RecursionError()), Reason.CHECK_FAILED),
        (lambda _c: "verified", Reason.CHECK_FAILED),
        (lambda _c: True, Reason.CHECK_FAILED),
        (lambda _c: None, Reason.CHECK_FAILED),
    ],
)
def test_failing_checks_are_inconclusive_and_reveal_nothing(check, reason) -> None:
    verdict = verify(claim(), {"solve": check})
    assert (verdict.status, verdict.reason) == (Status.INCONCLUSIVE, reason)
    assert "sk-test" not in verdict.to_json()


def test_too_many_candidates_are_not_checked() -> None:
    verdict = run(VERIFIED, candidates=tuple(Integer(n) for n in range(verification.MAX_CANDIDATES + 1)))
    assert (verdict.status, verdict.reason) == (Status.INCONCLUSIVE, Reason.TOO_LARGE)


# ---------------------------------------------------------------------------
# Soft deadline
# ---------------------------------------------------------------------------


def spin() -> None:
    while True:
        pass


def test_timeout_is_inconclusive(monkeypatch) -> None:
    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.3)
    start = time.monotonic()
    verdict = verify(claim(), {"solve": lambda _c: spin()})
    assert time.monotonic() - start < 5
    assert (verdict.status, verdict.reason) == (Status.INCONCLUSIVE, Reason.BUDGET)


@pytest.mark.parametrize("handler", [signal.SIG_DFL, lambda _signum, _frame: None], ids=["default", "custom"])
def test_other_signal_handlers_are_refused_and_left_alone(handler) -> None:
    called = []
    signal.signal(signal.SIGALRM, handler)
    try:
        assert run_bounded(lambda: called.append(1), 1.0).failure is Failure.UNAVAILABLE
        assert run(VERIFIED).reason is Reason.BUDGET  # no timer, no check, not verified
        assert signal.getsignal(signal.SIGALRM) == handler and not called
    finally:
        signal.signal(signal.SIGALRM, signal.SIG_IGN)


def test_result_after_a_swallowed_interrupt_is_discarded() -> None:
    def swallow() -> Verdict:
        try:
            spin()
        except:  # noqa: E722 - like the bare excepts in mpmath
            return VERIFIED

    assert run_bounded(swallow, 0.05) == soft_deadline.Bounded(failure=Failure.EXPIRED)


def test_repeated_interrupts_are_bounded(monkeypatch) -> None:
    monkeypatch.setattr(soft_deadline, "TICK_SECONDS", 0.01)
    monkeypatch.setattr(soft_deadline, "MAX_TICKS", 3)
    counts = []

    def stubborn() -> None:
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            try:
                while time.monotonic() < end:
                    pass
            except BaseException:
                counts[-1] += 1

    for _ in range(5):  # an interrupt may also hit outside the inner try and end the function early
        counts.append(0)
        assert run_bounded(stubborn, 0.01).failure is Failure.EXPIRED
    assert max(counts) == 3


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_exit_requests_propagate_after_restoring(error) -> None:
    with pytest.raises(error):
        run_bounded(lambda: _raise(error()), 5.0)
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_nothing_runs_without_a_safe_timer() -> None:
    called = []
    outcome = []
    thread = threading.Thread(target=lambda: outcome.append(run_bounded(lambda: called.append(1), 1.0)))
    thread.start()
    thread.join(10)
    signal.setitimer(signal.ITIMER_REAL, 1000.0)
    try:  # somebody else's timer is left alone
        outcome.append(run_bounded(lambda: called.append(1), 1.0))
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 900
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    outcome.append(run_bounded(lambda: called.append(1), 0.0))
    assert [item.failure for item in outcome] == [Failure.UNAVAILABLE] * 3 and not called


def test_budget_respects_the_hard_limits(monkeypatch) -> None:
    monkeypatch.setattr(soft_deadline.time, "process_time", lambda: 6.0)
    monkeypatch.setattr(soft_deadline.time, "monotonic", lambda: 100.0)
    infinite = soft_deadline.resource.RLIM_INFINITY
    for soft, wall, expected in [(infinite, None, 2.0), (8, None, 1.0), (7, None, 0.0), (infinite, 101.5, 0.5),
                                 (8, 101.1, 0.0), (5, 200.0, 0.0)]:
        monkeypatch.setattr(soft_deadline.resource, "getrlimit", lambda _which, soft=soft: (soft, soft))
        monkeypatch.setattr(soft_deadline, "_wall_deadline", wall)
        assert available_seconds() == pytest.approx(expected)
        if not expected:
            assert run(VERIFIED).reason is Reason.BUDGET


@pytest.mark.parametrize("seconds", [math.inf, -math.inf, math.nan, -1.0, 1e300, 10**400])
def test_impossible_durations_are_refused_without_touching_the_timer(seconds, monkeypatch) -> None:
    def untouchable(*_args):
        raise AssertionError("signal state changed")

    called = []
    with monkeypatch.context() as patch:
        patch.setattr(soft_deadline.signal, "setitimer", untouchable)
        patch.setattr(soft_deadline.signal, "signal", untouchable)
        assert run_bounded(lambda: called.append(1), seconds).failure is Failure.UNAVAILABLE
    assert not called
    assert run_bounded(lambda: 7, 1.0).value == 7  # still usable afterwards


@pytest.mark.parametrize(("deadline", "expected"), [(math.nan, 0.0), (-math.inf, 0.0), (math.inf, 2.0)])
def test_nonfinite_wall_deadline(deadline, expected, monkeypatch) -> None:
    infinite = soft_deadline.resource.RLIM_INFINITY
    monkeypatch.setattr(soft_deadline.resource, "getrlimit", lambda _which: (infinite, infinite))
    monkeypatch.setattr(soft_deadline, "_wall_deadline", deadline)
    assert available_seconds() == expected


_RACE = """
import signal, sys, time
sys.path.append(sys.argv[1])
from mathbridge.execution import soft_deadline as sd
sd.TICK_SECONDS, sd.MAX_TICKS = 5e-5, 10**9
signal.signal(signal.SIGALRM, signal.SIG_IGN)
report = sys.unraisablehook
def hook(item):  # CPython reports (does not raise) an alarm that it dropped; anything else is printed
    if str(item.exc_value) != "Signal 14 ignored due to race condition": report(item)
sys.unraisablehook = hook
def work(n):
    try:
        for _ in range(n): pass
    finally:
        sum(range(n))
    return n
kinds, end, count = {None: 0, sd.Failure.EXPIRED: 0}, time.monotonic() + 5, 0
while time.monotonic() < end:
    count += 1
    kinds[sd.run_bounded(lambda: work(count % 400), 1e-6 + (count % 37) * 2e-6).failure] += 1
    assert signal.getsignal(signal.SIGALRM) is signal.SIG_IGN
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
print(count, kinds[None], kinds[sd.Failure.EXPIRED])
"""


def test_alarm_races_never_escape_or_kill_the_process() -> None:
    """Alarms every 50 us around start and end, thousands of times."""
    done = subprocess.run([sys.executable, "-I", "-B", "-c", _RACE, str(ROOT)], capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
    count, finished, expired = map(int, done.stdout.split())
    assert count > 1000 and finished > 50 and expired > 50


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------

BASE = {"operation": "solve", "status": "solved", "answer": "x = 2", "answer_latex": "x = 2"}


def test_disproven_answer_is_withheld() -> None:
    output = {**BASE, "answer": "SECRET", "answer_latex": "SECRET", "solutions": '["SECRET"]', "approx": "SECRET",
              "approximations": "SECRET", "characteristic_polynomial": "SECRET", "left": "SECRET", "right": "SECRET",
              "steps": "SECRET", "solutions_complete": "true", "conditions": '["a != 0"]', "variables": "x",
              "interpreted": "x = 2"}
    result = solver_jobs._with_verdict(output, replace(DISPROVEN, undecided=("a != 0",)))
    assert "SECRET" not in json.dumps(result)
    assert set(result) == {"operation", "variables", "interpreted", "status", "answer", "answer_latex", "verification"}
    assert (result["status"], result["answer"]) == ("rejected", "no reliable answer")
    assert json.loads(result["verification"])["undecided"] == ["a != 0"]


@pytest.mark.parametrize("verdict", [VERIFIED, DISPROVEN, inconclusive(Reason.UNDECIDED)])
def test_oversized_conditions_are_counted_not_truncated(verdict) -> None:
    big = replace(verdict, assumptions=tuple(f"a{n} != 0" for n in range(5000)))
    assert big.to_json() is None
    data = json.loads(solver_jobs._with_verdict(BASE, big)["verification"])
    assert (data["assumptions"], data["omitted"]) == ([], 5000)
    assert data["status"] == ("inconclusive" if verdict is VERIFIED else verdict.status.value)
    assert data["reason"] == ("too_large" if verdict is VERIFIED else json.loads(verdict.to_json())["reason"])


def test_verification_size_is_measured_in_bytes() -> None:
    half = verification.MAX_VERIFICATION_BYTES // 2
    assert replace(VERIFIED, assumptions=("a" * half,)).to_json() is not None
    assert replace(VERIFIED, assumptions=("≠" * half,)).to_json() is None


def test_complete_output_is_checked_against_every_limit() -> None:
    # Below the character limit, but every quote doubles in JSON: over 256 KiB of bytes.
    for answer in ('"' * 150_000, "a" * 200_000):
        with pytest.raises(LimitExceededError):
            solver_jobs._with_verdict({**BASE, "answer": answer}, VERIFIED)
    fields = {f"f{n}": "v" for n in range(MAX_OUTPUT_FIELDS - len(BASE) - 1)}
    assert len(solver_jobs._with_verdict({**BASE, **fields}, VERIFIED)) == MAX_OUTPUT_FIELDS
    with pytest.raises(ProtocolError):
        solver_jobs._with_verdict({**BASE, **fields, "one_more": "v"}, VERIFIED)


def test_conditions_are_dropped_before_the_answer_is() -> None:
    long = replace(inconclusive(Reason.UNDECIDED), undecided=("c" * 10_000,))
    result = solver_jobs._with_verdict({**BASE, "answer": "a" * 195_000}, long)
    assert len(result["answer"]) == 195_000 and json.loads(result["verification"])["omitted"] == 1


def test_verdict_respects_the_response_limit_of_the_request(monkeypatch) -> None:
    long = replace(VERIFIED, assumptions=tuple(f"a{n} != 0" for n in range(100)))
    complete = solver_jobs._with_verdict(BASE, long)
    size = len(encode_response(ExecutionResult(S.OK, output=complete)))
    for limit, omitted in ((size, 0), (size - 1, 100)):
        monkeypatch.setattr(response_budget, "_max_bytes", limit)
        result = solver_jobs._with_verdict(BASE, long)
        assert json.loads(result["verification"])["omitted"] == omitted
        assert len(encode_response(ExecutionResult(S.OK, output=result))) <= limit
    monkeypatch.setattr(response_budget, "_max_bytes", 1024)
    with pytest.raises(LimitExceededError):
        solver_jobs._with_verdict({**BASE, "answer": "a" * 900}, VERIFIED)


# ---------------------------------------------------------------------------
# Real workers
# ---------------------------------------------------------------------------


def with_check(body: str) -> str:
    """Prelude: the production worker with one check for "solve" and candidates taken from the answer."""
    lines = "\n".join("        " + line for line in body.strip().splitlines())
    return f'''
import sys
sys.path.append({str(ROOT)!r})
from mathbridge.execution import worker as _worker
def _job(text):
    from dataclasses import replace
    from sympy import Integer, pi, sqrt
    from mathbridge.execution import soft_deadline, solver_jobs, verification as v
    from mathbridge.execution.exact_zero import Zero, exact_zero
    good = v.Verdict(v.Status.VERIFIED, v.Method.SUBSTITUTION, v.Evidence.EXACT)
    def check(claim):
{lines}
    original = solver_jobs._claim
    solver_jobs._claim = lambda output, value: replace(
        original(output, value), candidates=(Integer(2), Integer(-2)), domain_known=True)
    v.CHECKS = {{"solve": check}}
    return solver_jobs.solve_text(text)
_worker.PRODUCTION_JOBS = {{"solve_text": _job}}
'''


# Never ends. One level is not enough: an alarm between "except" and the next "try" escapes from it.
STUBBORN = """
def hold(levels):
    while True:
        try:
            while levels == 0: pass
            hold(levels - 1)
        except BaseException: pass
hold(5)
"""


def solve_with(body: str, limits: ExecutionLimits | None = None, prelude: str = "", text: str = "solve x^2 = 4"):
    return run_with(prelude + with_check(body), "solve_text", text, limits)


def verdict_of(result) -> dict:
    assert result.status is S.OK, (result.status, result.code)
    return json.loads(result.output["verification"])


@pytest.mark.parametrize(
    ("job", "text", "completeness"),
    [
        ("solve_text", "integrate x^2 dx from 0 to 1", "not_applicable"),
        ("solve_text", "differentiate x^2", "not_applicable"),
        ("solve_latex", r"\lim_{x \to 0} \frac{\sin(x)}{x}", "not_applicable"),
    ],
)
def test_production_results_are_honestly_unsupported(job, text, completeness) -> None:
    result = run_with("", job, text)
    data = verdict_of(result)
    assert (data["status"], data["reason"], data["evidence"]) == ("unsupported", "no_verifier", "none")
    assert data["completeness"] == completeness and result.output["status"] == "solved"


def test_conditions_of_the_answer_appear_in_the_verdict() -> None:
    result = run_with("", "solve_text", "solve a*x = b for x")
    data = verdict_of(result)
    assert json.loads(result.output["conditions"]) == ["a != 0"] == data["assumptions"]
    assert (data["status"], data["proven"], data["undecided"]) == ("verified", [], [])


def test_worker_keeps_the_answer_when_verification_fails() -> None:
    for body, reason in [
        ("while True: pass", "budget"),
        ("try:\n    while True: pass\nexcept:\n    return good", "budget"),
        ("raise MemoryError", "memory"),
        ("raise RuntimeError('API_KEY=sk-test')", "check_failed"),
    ]:
        result = solve_with(body)
        data = verdict_of(result)
        assert (data["status"], data["reason"]) == ("inconclusive", reason)
        assert result.output["answer"] == "x = -2; x = 2"
        assert "sk-test" not in json.dumps(dict(result.output))


def test_worker_response_limit_boundary() -> None:
    text = "[[a, b, c, d], [f, g, h, k], [l, m, n, p], [q, r, s, t]]^2"  # no conditions that could be dropped
    full = run_with("", "solve_text", text)
    size = len(encode_response(full))
    assert size > 1100  # else the smallest configurable limit would hide the boundary
    assert run_with("", "solve_text", text, ExecutionLimits(max_response_bytes=size)).output == full.output
    refused = run_with("", "solve_text", text, ExecutionLimits(max_response_bytes=size - 1))
    assert (refused.status, refused.code) == (S.INPUT_ERROR, "limit_exceeded")


def test_worker_withholds_a_disproven_answer() -> None:
    result = solve_with("return replace(good, status=v.Status.DISPROVEN)")
    assert verdict_of(result)["status"] == "disproven" and result.output["status"] == "rejected"
    assert "2" not in "".join(text for name, text in result.output.items() if name != "verification")


def test_hard_cpu_limit_stays_authoritative() -> None:
    """A check that swallows every interrupt is ended by RLIMIT_CPU, as before."""
    result = solve_with(STUBBORN, ExecutionLimits(wall_seconds=20, cpu_seconds=3))
    assert result.status is S.CPU_LIMIT


def test_wall_limit_stays_authoritative_and_shortens_the_budget() -> None:
    result = solve_with("while True: pass", ExecutionLimits(wall_seconds=3, cpu_seconds=2))
    assert verdict_of(result)["reason"] == "budget"


@pytest.mark.skipif(not IS_LINUX, reason="RLIMIT_AS; run on Linux")
def test_linux_real_allocation_failure_keeps_the_answer() -> None:
    result = solve_with("bytearray(1024 * 2**20)", ExecutionLimits(memory_bytes=256 * 2**20))
    assert verdict_of(result)["reason"] == "memory" and result.output["answer"] == "x = -2; x = 2"


def test_parent_death_is_detected_while_the_timer_fires() -> None:
    prelude = ("from mathbridge.execution import soft_deadline as _s\n_s.MAX_SECONDS, _s.MAX_TICKS = 0.3, 10**9\n"
               "_s.TICK_SECONDS = 0.001\n")
    read_end, write_end = os.pipe()
    argv = worker_command(read_end)
    argv[argv.index(_BOOTSTRAP)] = f"import sys\nsys.path.append({str(ROOT)!r})\n" + prelude + with_check(
        STUBBORN) + _BOOTSTRAP
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               pass_fds=(read_end,), start_new_session=True)
    try:
        os.close(read_end)
        limits = ExecutionLimits(wall_seconds=60, cpu_seconds=50)
        process.stdin.write(encode_request(ExecutionRequest("solve_text", "solve x^2 = 4", limits)))
        process.stdin.close()
        time.sleep(3)
        assert process.poll() is None
        os.close(write_end)
        write_end = -1
        assert process.wait(timeout=5) == -signal.SIGKILL
    finally:
        if write_end >= 0:
            os.close(write_end)
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()


def test_fresh_workers_give_identical_results() -> None:
    """Every worker has another hash seed; the random generators start from the same state."""
    draw = ("import random\nfrom sympy.core.random import random as sympy_random\n"
            "return replace(good, assumptions=(repr((random.random(), sympy_random())),))")
    assert len({solve_with(draw).output["verification"] for _ in range(3)}) == 1
    zero = ("roots = [exact_zero(e) for e in (sqrt(2)*sqrt(3) - sqrt(6), pi - 3, sqrt(claim.problem.variables[0]**2))]\n"
            "return replace(good, proven=tuple(map(repr, roots)))")
    assert len({json.dumps(dict(solve_with(zero).output)) for _ in range(3)}) == 1
    for text in ("solve x^3 - 3*x + 1 = 0", "integrate 1/(x^3 + 1) dx"):
        assert len({json.dumps(dict(run_with("", "solve_text", text).output)) for _ in range(3)}) == 1


def test_zero_test_in_the_worker_runs_no_dynamic_code_and_no_legacy_parser() -> None:
    body = '''
lhs, rhs = claim.problem.equations[0]
symbol = claim.problem.variables[0]
residuals = [(lhs - rhs).subs(symbol, value) for value in claim.candidates]
extra = exact_zero(sqrt(symbol + 1)**3 - (symbol + 1)*sqrt(symbol + 1)).outcome, exact_zero(pi - 7919).outcome
if any(exact_zero(r).outcome is not Zero.ZERO for r in residuals) or extra != (Zero.ZERO, Zero.NONZERO):
    return v.inconclusive(v.Reason.UNDECIDED)
return good
'''
    # The tripwire refuses source that contains q7 or 7919 and any import of a legacy parser.
    result = solve_with(body, prelude=_TRIPWIRE, text="solve q7^2 = 4")
    assert verdict_of(result)["status"] == "verified"
    violation = solve_with("eval('1')", prelude=_TRIPWIRE)
    assert violation.status is S.CRASHED
