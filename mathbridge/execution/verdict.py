"""Verification contract: what a solver says (``Claim``) and what a check found (``Verdict``).

    verified      an exact check of what the answer says succeeded, under the listed assumptions
    disproven     a certain contradiction (exact or interval arithmetic); the answer is withheld
    inconclusive  not decided; ``reason`` says why
    unsupported   no check exists for this operation

The status is about what is shown: usually the *candidates*. ``completeness`` (are these all
solutions?) is separate. "verified" means exact within SymPy, which the solver uses as well; it is
not a formal proof.

``scope`` tells for antiderivatives and ODE solutions where the identity holds: "global" (everything is
entire, so it holds for every value of the variable) or "local" (near every point where the answer is
analytic, under the assumptions: not across poles or branch cuts). It says nothing about completeness.

Conditions are kept apart: ``assumptions`` (taken for granted), ``proven`` (established by the
check) and ``undecided``. The rules that every verdict must obey are enforced in ``verification``.

Serialized as one JSON string in the output field ``verification``. Nothing is ever truncated: if a
verdict is too large, its conditions are left out, ``omitted`` says how many, and it is not
"verified".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from typing import Any

from sympy import Basic, Float

MAX_VERIFICATION_BYTES = 16 * 1024


class Status(Enum):
    VERIFIED = "verified"
    DISPROVEN = "disproven"
    INCONCLUSIVE = "inconclusive"
    UNSUPPORTED = "unsupported"


class Evidence(Enum):
    NONE = "none"
    EXACT = "exact"        # exact arithmetic
    INTERVAL = "interval"  # certain "not zero" by interval arithmetic: can disprove, never verify
    NUMERIC = "numeric"    # agreement of approximations: proves nothing


class Reason(Enum):
    NO_VERIFIER = "no_verifier"
    NO_CANDIDATES = "no_candidates"
    UNDECIDED = "undecided"
    DOMAIN = "domain"
    LOCAL_ONLY = "local_only"
    NUMERIC_ONLY = "numeric_only"
    DECIMAL = "decimal"
    TOO_LARGE = "too_large"
    BUDGET = "budget"
    MEMORY = "memory"
    CHECK_FAILED = "check_failed"


class Method(Enum):
    NONE = "none"
    SUBSTITUTION = "substitution"
    IDENTITY = "identity"          # both sides are the same function
    CERTIFICATE = "certificate"    # proof that nothing satisfies the equations
    DIFFERENTIATION = "differentiation"
    MATRIX_IDENTITY = "matrix_identity"
    THEOREM = "theorem"            # definite integrals: fundamental theorem on every regular piece
    LOCAL_EXPANSION = "local_expansion"  # limits: exact expansion with a remainder term


class Completeness(Enum):
    PROVEN = "proven"                  # by the solver's argument *and* an independent certificate
    NOT_GUARANTEED = "not_guaranteed"
    NOT_APPLICABLE = "not_applicable"


class Scope(Enum):
    LOCAL = "local"
    GLOBAL = "global"


class Assertion(Enum):
    """What an answer says. An empty list of solutions alone says nothing."""

    SOLUTIONS = "solutions"  # the candidates satisfy the problem
    NONE = "none"            # nothing satisfies it
    ALWAYS = "always"        # it holds wherever it is defined
    NO_VALUE = "no_value"    # the limit or integral does not exist; candidates: one-sided limits shown with it


# ---------------------------------------------------------------------------
# Claim
# ---------------------------------------------------------------------------


def _is_immutable(value: Any) -> bool:
    """SymPy objects (``Basic`` includes ImmutableMatrix, not Matrix), frozen dataclasses, tuples."""
    if value is None or isinstance(value, (bool, int, str, Basic, Enum)):
        return True
    if type(value) is tuple:
        return all(map(_is_immutable, value))
    return (is_dataclass(value) and not isinstance(value, type) and type(value).__dataclass_params__.frozen
            and all(_is_immutable(getattr(value, field.name)) for field in fields(value)))


def _has_decimal(value: Any) -> bool:
    if isinstance(value, Basic):
        return value.has(Float)
    if type(value) is tuple:
        return any(map(_has_decimal, value))
    return is_dataclass(value) and any(_has_decimal(getattr(value, field.name)) for field in fields(value))


def _check_texts(*groups: Any) -> None:
    for group in groups:
        if type(group) is not tuple or not all(type(text) is str and text for text in group):
            raise TypeError("conditions must be a tuple of texts")


@dataclass(frozen=True, slots=True)
class Claim:
    """What a handler says: these ``candidates`` answer ``problem`` under ``conditions``."""

    operation: str
    problem: Any                      # the safe parser's own objects, never solver intermediates
    candidates: tuple = ()            # raw SymPy results, not text
    conditions: tuple[str, ...] = ()  # exactly the conditions shown with the answer
    domain_known: bool = False        # False: restrictions of the input were not determined
    completeness: Completeness = Completeness.NOT_GUARANTEED
    asserts: Assertion = Assertion.SOLUTIONS
    stated: tuple = ()                # ``conditions`` as mathematical objects, in the same order
    decimal: bool = False             # a decimal was written, even if SymPy has cancelled it since

    def __post_init__(self) -> None:
        _check_texts(self.conditions)
        if (type(self.operation) is not str or type(self.domain_known) is not bool
                or type(self.completeness) is not Completeness or type(self.candidates) is not tuple
                or type(self.asserts) is not Assertion or type(self.decimal) is not bool
                or not _is_immutable((self.problem, self.candidates, self.stated))):
            raise TypeError("a claim holds immutable values only")
        if self.asserts not in (Assertion.SOLUTIONS, Assertion.NO_VALUE) and self.candidates:
            raise ValueError("only solutions have candidates")

    @property
    def has_decimal(self) -> bool:
        return self.decimal or _has_decimal((self.problem, self.candidates))


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Verdict:
    """Validated on construction: an inconsistent verdict cannot exist."""

    status: Status
    method: Method = Method.NONE
    evidence: Evidence = Evidence.NONE
    reason: Reason | None = None
    completeness: Completeness = Completeness.NOT_GUARANTEED
    assumptions: tuple[str, ...] = ()
    proven: tuple[str, ...] = ()
    undecided: tuple[str, ...] = ()
    omitted: int = 0  # conditions left out because of the size limit
    scope: Scope | None = None
    # What the check computed on the way (integral_check.IntegralCase, limit_check.Side), for ``derivation``.
    # Never serialized, and only a verified verdict may carry it: no other status vouches for it.
    trace: tuple = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        _check_texts(self.assumptions, self.proven, self.undecided)
        for value, kind in ((self.status, Status), (self.method, Method), (self.evidence, Evidence),
                            (self.completeness, Completeness), (self.omitted, int)):
            if type(value) is not kind:
                raise TypeError("invalid verdict field")
        if (self.reason is not None and type(self.reason) is not Reason
                or self.scope is not None and type(self.scope) is not Scope):
            raise TypeError("invalid verdict field")
        if type(self.trace) is not tuple or not _is_immutable(self.trace):
            raise TypeError("a trace holds immutable values only")
        decided = self.status in (Status.VERIFIED, Status.DISPROVEN)
        valid = decided == (self.reason is None) and self.omitted >= 0
        if self.status is Status.VERIFIED:
            valid &= self.evidence is Evidence.EXACT and not self.undecided and not self.omitted
        elif self.status is Status.DISPROVEN:
            valid &= self.evidence in (Evidence.EXACT, Evidence.INTERVAL)
        elif self.status is Status.UNSUPPORTED:
            valid &= self.reason is Reason.NO_VERIFIER and self.evidence is Evidence.NONE
        if self.status is not Status.VERIFIED:
            valid &= self.scope is None and self.trace == ()
        if decided:
            valid &= self.method is not Method.NONE
        if not valid:
            raise ValueError("inconsistent verdict")

    def to_json(self) -> str | None:
        """Compact JSON with a fixed key order, or None if it is over the size limit."""
        text = json.dumps({
            "status": self.status.value,
            "method": self.method.value,
            "evidence": self.evidence.value,
            "reason": None if self.reason is None else self.reason.value,
            "completeness": self.completeness.value,
            "assumptions": self.assumptions,
            "proven": self.proven,
            "undecided": self.undecided,
            "omitted": self.omitted,
            "scope": None if self.scope is None else self.scope.value,
        }, ensure_ascii=False, separators=(",", ":"))
        return text if len(text.encode("utf-8", "surrogatepass")) <= MAX_VERIFICATION_BYTES else None

    def without_conditions(self) -> Verdict:
        """The small form: says how many conditions are missing, and never claims "verified"."""
        count = self.omitted + len(self.assumptions) + len(self.proven) + len(self.undecided)
        small = self
        if self.status is Status.VERIFIED:  # nor "complete": that may depend on a missing assumption
            small = replace(self, status=Status.INCONCLUSIVE, reason=Reason.TOO_LARGE, scope=None, trace=(),
                            completeness=uncertified(self.completeness))
        return replace(small, assumptions=(), proven=(), undecided=(), omitted=count)


def inconclusive(reason: Reason, evidence: Evidence = Evidence.NONE, method: Method = Method.NONE) -> Verdict:
    return Verdict(Status.INCONCLUSIVE, method, evidence, reason)


def uncertified(completeness: Completeness) -> Completeness:
    return Completeness.NOT_GUARANTEED if completeness is Completeness.PROVEN else completeness
