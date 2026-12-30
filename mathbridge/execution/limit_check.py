"""Independent check of limits (Task 03A-6).

The limit is computed again from exact local expansions (``expansion``); SymPy's ``limit`` and sample
points are not used. The input as written must be defined on every side that is approached, the point itself
excluded: sin(1/x)*x/sin(1/x) is cancelled to x by SymPy but has no limit at 0 as written, because it is
undefined arbitrarily close to 0.

- A two-sided limit needs both sides. A function that is not real on one side (log(x) at 0) is not decided.
- "Does not exist" needs two sides that certainly differ, or two sequences of points (u = angle + 2*pi*k in
  sin(u), cos(u)) along which the expression certainly tends to different values.
- Infinite limits are signed. With parameters, the sign is compared for real parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from sympy import (
    Abs, AccumBounds, Add, Dummy, Expr, I, Integer, Mul, Pow, Symbol, cos, exp, nan, oo, pi, sign as sign_function,
    sin, zoo,
)

from mathbridge.execution.calculus_check import expect_identity
from mathbridge.execution.exact_check import Conditions, Disproven, Undecided, certainly, decided, vanishing_part
from mathbridge.execution.exact_zero import Zero
from mathbridge.execution.expansion import (
    Approach, Assumed, OneSided, at_angle, definitions, nonzero_nearby, one_sided, oscillating_angle, sign,
)
from mathbridge.execution.verdict import (
    Assertion, Claim, Evidence, Method, Reason, Status, Verdict, inconclusive,
)
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.commands import SafeCommand

_ANGLES = tuple(pi * n / 4 for n in (0, 2, 4, 6, 1))


@dataclass(frozen=True)
class _Oscillates:
    """No limit. ``bounds``: exactly the accumulation points form this interval, if known."""

    bounds: tuple[Expr, Expr] | None


@dataclass(frozen=True, slots=True)
class Side:
    """The certified behaviour on one side, for the verdict's trace."""

    side: str
    value: Expr | None      # the limit; if ``infinite``, the leading coefficient; None: oscillates
    infinite: bool = False


class Assumptions:
    """What a check took for granted, as texts for the verdict, and what it computed (``trace``)."""

    def __init__(self, conditions: Conditions) -> None:
        self.conditions = conditions
        self._texts: dict[str, None] = {}
        self.trace: list = []

    def add(self, assumed: Assumed) -> None:
        for base in assumed.nonzero:
            if base not in assumed.positive:
                self.conditions.require(vanishing_part(base))
        for base in assumed.positive:
            self.note(f"{base} > 0")
        for symbol in assumed.real:
            self.note(f"{symbol} real")

    def note(self, text: str) -> None:
        self._texts[text] = None

    def verdict(self, method: Method) -> Verdict:
        implied = {f"{text.removesuffix(' > 0')} != 0" for text in self._texts}
        texts = dict.fromkeys((*(t for t in self.conditions.assumptions() if t not in implied), *self._texts))
        return Verdict(Status.VERIFIED, method, Evidence.EXACT, assumptions=tuple(texts),
                       proven=tuple(self.conditions.proven), trace=tuple(self.trace))


def check_limit(claim: Claim) -> Verdict:
    command: SafeCommand = claim.problem
    try:
        if command.restrictions is None or len(claim.stated) != len(claim.conditions):
            raise Undecided(Reason.DOMAIN)
        assumptions = Assumptions(Conditions(claim))
        _check(claim, command, assumptions)
        return assumptions.verdict(Method.LOCAL_EXPANSION)
    except Disproven as exc:
        return Verdict(Status.DISPROVEN, Method.LOCAL_EXPANSION, exc.args[0])
    except Undecided as exc:
        return inconclusive(exc.args[0], method=Method.LOCAL_EXPANSION)


def _check(claim: Claim, command: SafeCommand, assumptions: Assumptions) -> None:
    (variable,) = command.variables
    local = tuple(item for item in command.restrictions if _mentions(item, variable))
    assumptions.conditions.grant(tuple(item for item in command.restrictions if item not in local))
    if command.point.has(I):
        raise Undecided(Reason.DOMAIN)
    sides = ("-", "+") if command.direction == "+-" and command.point not in (oo, -oo) else (command.direction[0],)
    approaches = [Approach(variable, command.point, side) for side in sides]
    if claim.asserts is Assertion.NO_VALUE:
        _check_nonexistence(claim, command, local, approaches, assumptions)
        return
    (candidate,) = claim.candidates
    doubt = None
    for approach in approaches:
        try:  # one wrong side disproves the answer even if the other one is undecided
            _compare(candidate, _side(command.expression, local, approach, assumptions), assumptions)
        except Undecided as exc:
            doubt = doubt or exc
    if doubt is not None:
        raise doubt


def _mentions(item: DomainRestriction, variable: Expr) -> bool:
    return variable in item.base.free_symbols | (item.exponent.free_symbols if item.exponent else set())


def _side(expr: Expr, restrictions: tuple[DomainRestriction, ...], approach: Approach,
          assumptions: Assumptions) -> OneSided | _Oscillates:
    try:
        for item in restrictions:
            assumptions.add(nonzero_nearby(item.base, approach))
        found = one_sided(expr, approach)
    except Undecided as exc:
        oscillation = _oscillation(expr, restrictions, approach)
        if oscillation is None:
            raise exc
        assumptions.trace.append(Side(approach.side, None))
        return oscillation
    assumptions.add(found.assumed)
    assumptions.trace.append(Side(approach.side, found.value, found.infinite))
    return found


def oscillates(expr: Expr, approach: Approach) -> bool:
    """Is it certain that ``expr`` tends neither to a value nor to infinity?"""
    return _oscillation(expr, (), approach) is not None


def _oscillation(expr: Expr, restrictions: tuple[DomainRestriction, ...], approach: Approach) -> _Oscillates | None:
    """Two sequences of points where the input is defined and the limits differ."""
    expr = definitions(expr)
    angle = oscillating_angle(expr, approach)
    if angle is None:
        return None
    _u, multiples = angle
    found: list[OneSided] = []
    for value in _ANGLES:
        try:
            for item in restrictions:
                nonzero_nearby(at_angle(definitions(item.base), multiples, value), approach)
            here = one_sided(at_angle(expr, multiples, value), approach)
        except Undecided:
            continue
        if here.assumed != Assumed():
            continue
        if any(_differ(here, other) for other in found):
            return _Oscillates(_accumulation(expr, approach))
        found.append(here)
    return None


def _differ(a: OneSided, b: OneSided) -> bool:
    if a.infinite != b.infinite:
        return True
    if a.infinite:
        try:
            return sign(a.value) != sign(b.value)
        except Undecided:
            return False
    return certainly(a.value - b.value, Zero.NONZERO)


def _accumulation(expr: Expr, approach: Approach) -> tuple[Expr, Expr] | None:
    """A + B*sin(u) with finite limits of A and B has exactly the accumulation points A - |B| ... A + |B|."""
    waves = [item for item in expr.atoms(sin, cos) if approach.variable in item.free_symbols]
    if len(waves) != 1:
        return None
    wave = Dummy()
    linear = expr.xreplace({waves[0]: wave})
    if linear.diff(wave).has(wave):
        return None
    try:
        ends = [one_sided(linear.xreplace({wave: Integer(end)}), approach) for end in (-1, 1)]
        if any(end.infinite or end.assumed != Assumed() for end in ends):
            return None
        low, high = (end.value for end in ends)
        return (low, high) if sign(high - low) > 0 else (high, low)
    except Undecided:
        return None


# ---------------------------------------------------------------------------
# Comparison with the answer
# ---------------------------------------------------------------------------


def _compare(candidate: Expr, found: OneSided | _Oscillates, assumptions: Assumptions) -> None:
    if isinstance(found, _Oscillates):
        raise Disproven(Evidence.EXACT)
    if not candidate.has(oo, -oo, nan, zoo, AccumBounds):
        if found.infinite:
            raise Disproven(Evidence.EXACT)
        assumptions.conditions.require_defined(candidate)
        expect_identity(candidate - found.value)
        return
    if not found.infinite and candidate in (oo, -oo):
        raise Disproven(Evidence.EXACT)
    if found.infinite and not found.real:  # x + i has no signed limit
        raise Undecided(Reason.UNDECIDED)
    if candidate in (oo, -oo) and not found.value.free_symbols:
        if sign(found.value) != (1 if candidate == oo else -1):
            raise Disproven(Evidence.EXACT)
        return
    direction = _direction(candidate, assumptions)
    if direction is None or not found.infinite:
        raise Undecided(Reason.UNDECIDED)
    agreement = direction * found.value
    if _is_positive(-agreement):
        raise Disproven(Evidence.EXACT)
    if not _is_positive(agreement):
        raise Undecided(Reason.UNDECIDED)
    for symbol in sorted(agreement.free_symbols | found.value.free_symbols | candidate.free_symbols, key=str):
        assumptions.note(f"{symbol} real")


def _direction(candidate: Expr, assumptions: Assumptions) -> Expr | None:
    """r such that the answer means sign(r)*oo, for real parameters: ``oo*a/Abs(a)``, ``oo*sign(a)``.

    No factor may be zero, not even one that is dropped or cancelled: 0*oo is not a value."""
    if candidate in (oo, -oo):
        return Integer(1 if candidate == oo else -1)
    if not isinstance(candidate, Mul) or not {oo, -oo} & set(candidate.args):
        return None
    factors = []
    for factor in candidate.args:
        if factor in (oo, -oo):
            factors.append(Integer(1 if factor == oo else -1))
            continue
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, Integer(1))
        if isinstance(base, Abs):  # |u|^r > 0 for real r
            _require_nonzero(base.args[0], assumptions)
            assumptions.conditions.require_defined(exponent)
            if not _is_real(exponent):
                return None
            continue
        if isinstance(factor, sign_function):
            factor = factor.args[0]
        if factor.has(oo, -oo, nan, zoo, AccumBounds, sign_function):
            return None
        _require_nonzero(factor, assumptions)
        factors.append(factor)
    return Mul(*factors)


def _require_nonzero(expr: Expr, assumptions: Assumptions) -> None:
    assumptions.conditions.require_defined(expr)
    try:
        assumptions.conditions.require(vanishing_part(expr))
    except Disproven:  # the answer is undefined, which contradicts nothing
        raise Undecided(Reason.DOMAIN) from None


def _is_real(expr: Expr) -> bool:
    """For all real values of the symbols. Raises if a constant is not known to be real."""
    if not expr.free_symbols:
        sign(expr)
        return True
    if isinstance(expr, (Add, Mul)):
        return all(map(_is_real, expr.args))
    return isinstance(expr, Symbol) or isinstance(expr, Pow) and expr.exp.is_Integer and _is_real(expr.base)


def _is_positive(expr: Expr) -> bool:
    """For all real values of the symbols for which ``expr`` is defined and not zero. Raises if the sign of a
    constant is not known."""
    if not expr.free_symbols:
        return sign(expr) > 0
    if isinstance(expr, Mul):
        constants = [sign(factor) for factor in expr.args if not factor.free_symbols]
        return prod(constants) > 0 and all(_is_positive(factor) for factor in expr.args if factor.free_symbols)
    if isinstance(expr, exp):
        return _is_real(expr.args[0])
    if isinstance(expr, Pow) and expr.exp.is_Integer:
        return _is_real(expr.base) if expr.exp % 2 == 0 else _is_positive(expr.base)
    return False


def _check_nonexistence(claim: Claim, command: SafeCommand, restrictions: tuple[DomainRestriction, ...],
                        approaches: list[Approach], assumptions: Assumptions) -> None:
    found, doubt = [], None
    for approach in approaches:
        try:
            found.append(_side(command.expression, restrictions, approach, assumptions))
        except Undecided as exc:
            doubt = doubt or exc
    if doubt is not None:
        raise doubt
    if not any(isinstance(side, _Oscillates) for side in found) and not (
            len(found) == 2 and _certainly_differ(*found, assumptions)):
        raise Disproven(Evidence.EXACT)
    if claim.candidates and len(claim.candidates) != len(found):
        raise Undecided(Reason.UNDECIDED)
    for shown, side in zip(claim.candidates, found):  # the one-sided values are part of the answer
        if not isinstance(side, _Oscillates):
            _compare(shown, side, assumptions)
        elif not isinstance(shown, AccumBounds):
            raise Disproven(Evidence.EXACT) if shown != nan else Undecided(Reason.UNDECIDED)
        elif side.bounds is None or not all(
                certainly(a - b, Zero.ZERO) for a, b in zip((shown.min, shown.max), side.bounds)):
            raise Undecided(Reason.UNDECIDED)


def _certainly_differ(a: OneSided, b: OneSided, assumptions: Assumptions) -> bool:
    """False: certainly equal."""
    if a.infinite != b.infinite:
        return True
    if a.infinite:
        ratio = a.value / b.value
        for symbol in sorted(ratio.free_symbols, key=str):
            assumptions.note(f"{symbol} real")
        if _is_positive(ratio):
            return False
        if _is_positive(-ratio):
            return True
        raise Undecided(Reason.UNDECIDED)
    if decided(a.value - b.value).outcome is Zero.ZERO:
        return False
    assumptions.conditions.require(vanishing_part(a.value - b.value))  # for other parameters the limit exists
    return True
