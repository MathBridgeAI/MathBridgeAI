"""Bounded dispatch of verification checks (contract: ``verdict``; checks: ``equation_check``,
``matrix_check``, ``calculus_check``, ``limit_check``, ``integral_check``).

``verify`` runs the check registered for the operation under a soft time budget. Whatever a check
returns, there is no "verified" without a known domain, with an undecided or unmentioned condition,
on numeric evidence, after a time, memory or internal failure, or for an empty list of candidates;
and no conclusion in either direction if a decimal was written or returned: a ``Float`` does not
tell whether it was rounded, and ``0.1*x - x/10`` is exactly 0 for SymPy. Such an answer is kept,
only without a verdict.

Completeness (or "nothing satisfies this") needs a certificate. It is looked for after the
check, within the same budget, so that running out of time there does not cost the verdict. A
certificate confirms what the solver claims and never raises it. "The limit or integral does not
exist" (``Assertion.NO_VALUE``) needs none: the check computes the value itself.
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import MappingProxyType
from typing import Callable, Mapping

from mathbridge.execution import soft_deadline
from mathbridge.execution.calculus_check import certify_ode, check_antiderivative, check_ode
from mathbridge.execution.equation_check import certify_equations, check_equations
from mathbridge.execution.integral_check import check_definite
from mathbridge.execution.limit_check import check_limit
from mathbridge.execution.matrix_check import MATRIX_OPERATIONS, certify_matrix, check_matrix
from mathbridge.execution.soft_deadline import Failure
from mathbridge.execution.verdict import (
    MAX_VERIFICATION_BYTES, Assertion, Claim, Completeness, Evidence, Method, Reason, Status, Verdict, inconclusive,
    uncertified,
)

__all__ = [
    "CERTIFICATES", "CHECKS", "MAX_CANDIDATES", "MAX_VERIFICATION_BYTES", "Assertion", "Claim", "Completeness",
    "Evidence", "Method", "Reason", "Status", "Verdict", "inconclusive", "verify",
]

MAX_CANDIDATES = 16

Check = Callable[[Claim], Verdict]
Certificate = Callable[[Claim], bool]

_EQUATIONS = ("solve", "solve_system", "equality_check")
_ANTIDERIVATIVES = ("indefinite_integral", "multiple_integral")
_DEFINITE = ("definite_integral", "definite_multiple_integral")

# operation -> trusted check. Derivatives have none yet.
CHECKS: Mapping[str, Check] = MappingProxyType({
    **dict.fromkeys(_EQUATIONS, check_equations), **dict.fromkeys(MATRIX_OPERATIONS, check_matrix),
    **dict.fromkeys(_ANTIDERIVATIVES, check_antiderivative), **dict.fromkeys(_DEFINITE, check_definite),
    "limit": check_limit, "ode": check_ode})
CERTIFICATES: Mapping[str, Certificate] = MappingProxyType({
    **dict.fromkeys(_EQUATIONS, certify_equations), **dict.fromkeys(MATRIX_OPERATIONS, certify_matrix),
    "ode": certify_ode})

_FAILURES = MappingProxyType({
    Failure.EXPIRED: Reason.BUDGET,
    Failure.UNAVAILABLE: Reason.BUDGET,
    Failure.MEMORY: Reason.MEMORY,
    Failure.ERROR: Reason.CHECK_FAILED,
})


def verify(claim: Claim, checks: Mapping[str, Check] | None = None,
           certificates: Mapping[str, Certificate] | None = None) -> Verdict:
    check = (CHECKS if checks is None else checks).get(claim.operation)
    certificate = (CERTIFICATES if certificates is None else certificates).get(claim.operation)
    if check is None:
        return _enforced(claim, Verdict(Status.UNSUPPORTED, reason=Reason.NO_VERIFIER))
    if claim.has_decimal:
        return _enforced(claim, inconclusive(Reason.DECIMAL))
    if claim.asserts is Assertion.SOLUTIONS and not claim.candidates:
        return _enforced(claim, inconclusive(Reason.NO_CANDIDATES))
    if len(claim.candidates) > MAX_CANDIDATES:
        return _enforced(claim, inconclusive(Reason.TOO_LARGE))

    start, budget = time.monotonic(), soft_deadline.available_seconds()
    if claim.asserts is Assertion.NONE:
        proven, failure = _certified(certificate, claim, budget)
        verdict = inconclusive(failure or Reason.NO_CANDIDATES)
        if proven:  # under the conditions of the answer; the certificate may have used them
            verdict = Verdict(Status.VERIFIED, Method.CERTIFICATE, Evidence.EXACT, assumptions=claim.conditions)
        return _enforced(claim, verdict, proven)
    if not budget:
        return _enforced(claim, inconclusive(Reason.BUDGET))
    result = soft_deadline.run_bounded(lambda: check(claim), budget)
    if result.failure is not None:
        return _enforced(claim, inconclusive(_FAILURES[result.failure]))
    if type(result.value) is not Verdict:
        return _enforced(claim, inconclusive(Reason.CHECK_FAILED))
    verdict = result.value
    if verdict.status is Status.VERIFIED and claim.completeness is Completeness.PROVEN:
        left = min(budget - (time.monotonic() - start), soft_deadline.available_seconds())
        return _enforced(claim, verdict, _certified(certificate, claim, left)[0])
    return _enforced(claim, verdict)


def _certified(certificate: Certificate | None, claim: Claim, seconds: float) -> tuple[bool, Reason | None]:
    if certificate is None:
        return False, None
    if seconds < soft_deadline.MIN_SECONDS:
        return False, Reason.BUDGET
    result = soft_deadline.run_bounded(lambda: certificate(claim), seconds)
    return result.value is True, None if result.failure is None else _FAILURES[result.failure]


def _enforced(claim: Claim, verdict: Verdict, certified: bool = False) -> Verdict:
    """Rules that hold whatever a check returned."""
    mentioned = {*verdict.assumptions, *verdict.proven, *verdict.undecided}
    missing = tuple(dict.fromkeys(text for text in claim.conditions if text not in mentioned))
    if verdict.status is Status.VERIFIED and (missing or not claim.domain_known):
        verdict = replace(verdict, status=Status.INCONCLUSIVE, reason=Reason.DOMAIN, scope=None, trace=())
    completeness = claim.completeness
    if not (certified and verdict.status is Status.VERIFIED):
        completeness = uncertified(completeness)
    return replace(verdict, undecided=verdict.undecided + missing, completeness=completeness)
