"""Shared rules of the exact checks: decisions, conditions and polynomial facts over Q.

Every decision comes from ``exact_zero``. A check raises ``Disproven`` for a certain contradiction and
``Undecided`` for anything it cannot settle; nothing here guesses.
"""

from __future__ import annotations

from dataclasses import dataclass

from sympy import (
    QQ, Abs, CRootOf, Expr, Mul, Poly, Pow, Symbol, acos, asin, asinh, atan, exp, gcd, log, preorder_traversal,
)

from mathbridge.execution.exact_zero import Zero, ZeroTest, exact_zero, numerator_coefficients, requirements
from mathbridge.execution.verdict import Claim, Evidence, Reason
from mathbridge.parser.builder import DomainRestriction

MAX_DEGREE = 64


class Undecided(Exception):
    """``args[0]`` is the Reason."""


class Disproven(Exception):
    """``args[0]`` is the Evidence."""


_REASONS = {"decimal": Reason.DECIMAL, "too_large": Reason.TOO_LARGE}


def decided(expr: Expr) -> ZeroTest:
    result = exact_zero(expr)
    if result.outcome is Zero.UNDECIDED:
        raise Undecided(_REASONS.get(result.reason, Reason.UNDECIDED))
    return result


def certainly(expr: Expr, outcome: Zero) -> bool:
    return exact_zero(expr).outcome is outcome


def _meromorphic(expr: Expr) -> bool:
    """If so, nonzero at one point means nonzero almost everywhere; branch cuts break this."""
    for item in preorder_traversal(expr):
        if isinstance(item, (log, Abs, asin, acos, atan, asinh)) and item.free_symbols:
            return False
        if isinstance(item, Pow) and item.base.free_symbols and not item.exp.is_Integer:
            return False
    return True


def expect_zero(residual: Expr) -> None:
    """``residual`` has to vanish for (almost) all values of its symbols."""
    result = decided(residual)
    if result.outcome is Zero.ZERO:
        return
    if result.outcome is Zero.NOT_IDENTICALLY_ZERO and not result.exact and not _meromorphic(residual):
        raise Undecided(Reason.LOCAL_ONLY)
    raise Disproven(Evidence.EXACT if result.exact else Evidence.INTERVAL)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------


def never_zero(expr: Expr) -> bool:
    """Not zero for any value of the symbols (as far as ``expr`` is defined)."""
    if isinstance(expr, exp):
        return True
    if isinstance(expr, Mul):
        return all(map(never_zero, expr.args))
    if isinstance(expr, Pow):  # b^e = exp(e*log(b)) for b != 0
        return never_zero(expr.base)
    return not expr.free_symbols and exact_zero(expr).outcome is Zero.NONZERO


def vanishing_part(expr: Expr) -> Expr:
    """``expr`` without factors that are never zero and without outer roots: zero at the same points.

    1 if ``expr`` is never zero."""
    factors: dict[Expr, None] = {}
    for factor in Mul.make_args(expr):
        while isinstance(factor, Pow) and factor.exp.is_Rational and factor.exp > 0:
            factor = factor.base
        if isinstance(factor, Mul):
            factor = vanishing_part(factor)
        if not (isinstance(factor, Pow) and factor.exp.is_Rational) and not never_zero(factor):
            factors[factor] = None
    return Mul(*factors)


def rational_polynomial(expr: Expr, variables: tuple[Symbol, ...]) -> Poly | None:
    """The numerator of ``expr`` over Q, if it has rational coefficients."""
    found = numerator_coefficients(expr, variables)
    if not found or not all(c.is_Rational for c in found.values()):
        return None
    if max(map(sum, found)) > MAX_DEGREE:
        return None
    return Poly.from_dict({place: QQ(c.p, c.q) for place, c in found.items()}, *variables, domain=QQ)


def implied(base: Expr, stated: tuple[DomainRestriction, ...]) -> bool:
    """Does ``base != 0`` follow from the stated conditions? (Every factor is a factor of one of them.)"""
    base = vanishing_part(base)
    if base == 1:
        return True
    given = [vanishing_part(item.base) for item in stated if item.exponent is None]
    if base in given:
        return True
    if isinstance(base, Pow) and not base.exp.is_Rational:
        return implied(base.base, stated)
    symbols = tuple(sorted(base.free_symbols.union(*(g.free_symbols for g in given)), key=str))
    rest = rational_polynomial(base, symbols) if symbols else None
    for other in (rational_polynomial(g, symbols) for g in given if rest is not None):
        while other is not None and not rest.is_ground:
            common = gcd(rest, other)
            if common.is_ground:
                break
            rest = rest.quo(common)
    return rest is not None and rest.is_ground


@dataclass(frozen=True, slots=True)
class PathCondition:
    """``base != 0`` for all values of ``variable`` between the bounds, in the order shown."""

    base: Expr
    variable: Symbol
    first: Expr
    last: Expr

    def __str__(self) -> str:
        return f"{self.base} != 0 for {self.first} <= {self.variable} <= {self.last}"


class Conditions:
    """Collects, over all candidates, what is assumed and what was proven."""

    def __init__(self, claim: Claim) -> None:
        self.stated = self._claimed = claim.stated
        self.assumed: dict[str, DomainRestriction] = {}
        self.proven: dict[str, None] = {}
        self.open: set[str] = set()  # restrictions that some candidate only satisfies by assumption
        for text, item in zip(claim.conditions, claim.stated, strict=True):
            if never_zero(item.base):
                self.proven[text] = None
            elif decided(item.base).outcome is Zero.NOT_IDENTICALLY_ZERO:
                self.assumed[text] = item  # otherwise no value satisfies it: stays unmentioned

    def grant(self, restrictions: tuple[DomainRestriction, ...]) -> None:
        """Take over where the input is defined. The answer says nothing about any other point."""
        for item in restrictions:
            if decided(item.base).outcome is Zero.ZERO:
                raise Undecided(Reason.DOMAIN)
            if not self.require(item.base, item.exponent):
                self.stated += (item,)

    def require_defined(self, *values: Expr) -> None:
        for value in values:
            needed = requirements(value)
            if needed is None:
                decided(value)  # raises with the reason
                raise Undecided(Reason.UNDECIDED)
            for base in needed:
                try:
                    self.require(base)
                except Disproven:  # a defect of the form of the answer, not a contradiction
                    raise Undecided(Reason.DOMAIN) from None

    def require(self, base: Expr, exponent: Expr | None = None) -> bool:
        """``base != 0`` (or a positive exponent) at the candidate. True if proven, False if assumed."""
        if never_zero(base) or exponent is not None and exponent.is_Rational and exponent > 0:
            return True
        result = decided(base)
        if result.outcome is Zero.ZERO:
            if exponent is None or (exponent.is_Rational and exponent < 0):
                raise Disproven(Evidence.EXACT)
            if not exponent.is_Rational or exponent == 0:  # 0^0 is a convention, not a contradiction
                raise Undecided(Reason.DOMAIN)
            return True
        if result.outcome is Zero.NONZERO:
            return True
        if DomainRestriction(base, exponent) not in self.stated and not implied(base, self.stated):
            item = DomainRestriction(base, exponent)
            self.assumed[str(item)] = item
        return False

    def known(self) -> tuple[DomainRestriction, ...]:
        """Everything of the form ``base != 0`` that may be used so far."""
        return tuple(item for item in (*self.stated, *self.assumed.values()) if item.exponent is None)

    def assumptions(self) -> tuple[str, ...]:
        """Without those that follow from the others. What the answer states itself is always kept."""
        shown = {str(item) for item in self._claimed}
        kept = dict(self.assumed)
        for text, item in reversed(self.assumed.items()):
            others = tuple(other for name, other in kept.items() if name != text)
            if text not in shown and implied(item.base, others):
                del kept[text]
        return tuple(kept)


# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------


def different(a: Expr, b: Expr) -> bool:
    if isinstance(a, CRootOf) and isinstance(b, CRootOf) and a.poly == b.poly:
        return a.index != b.index  # an irreducible polynomial has no repeated root
    return certainly(a - b, Zero.NONZERO)


def without_duplicates(items: list, same) -> list:
    """Reported solutions are a set: a repeated entry adds nothing, and says nothing about multiplicity."""
    kept: list = []
    for item in items:
        if not any(same(item, other) for other in kept):
            kept.append(item)
    return kept


def same_value(a: Expr, b: Expr) -> bool:
    return a == b or (not isinstance(a, CRootOf) or not isinstance(b, CRootOf)) and certainly(a - b, Zero.ZERO)
