"""Independent check of definite integrals (Task 03A-6).

The value is computed again with the fundamental theorem of calculus, one regular piece at a time:

1. All points of the path where the integrand (also as written, before cancellation) or the antiderivative
   F may be singular are located exactly, or proven absent. If that fails, nothing is concluded.
2. Between two such points F is differentiable and F' = f is checked with ``expect_identity``. The piece is
   F(end-) - F(start+), with one-sided limits from ``expansion``: this is the definition of the improper
   integral, and it is not affected by jumps of F (tan(x/2) in the antiderivative of 1/(2 + cos(x))).
3. If a one-sided limit is infinite or does not exist, the integral diverges. Principal values and
   cancellation between pieces are not used: 1/x on [-1, 1] has no value.

F is only proposed by SymPy's ``integrate``; it counts because of steps 1 and 2, and a wrong or missing
proposal leads to "inconclusive". The answer of the solver is never used to find F.

Parameters: an entire integrand and antiderivative on a finite path need nothing else. Otherwise the stated
path conditions (``x - a != 0 for 0 <= x <= 1``) must cover every singular expression. Multiple integrals are
checked step by step, innermost first; every inner step must be regular on the whole region.

A case of the answer may repeat the problem unevaluated, but only exactly as it was written. It is not a
result: "verified" then covers the other cases only, and the verdict lists what excludes it (``a != 0``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, replace

from sympy import (
    Abs, Add, E, Expr, I, Integer, Integral, Max, Min, Mul, Piecewise, Poly, Pow, Rational, StrictLessThan,
    Symbol, acos, arg, asin, asinh, atan, cos, cosh, erf, erfi, exp, floor, integrate, log, nan, oo, pi,
    preorder_traversal, primefactors, sign as sign_function, sin, sinh, sqrt, tan, tanh, true, zoo,
)
from sympy.polys.polyerrors import BasePolynomialError

from mathbridge.execution.calculus_check import QUOTIENTS, at_point, cases, expect_identity, is_entire, rewritten
from mathbridge.execution.equation_check import Assignment, substituted
from mathbridge.execution.exact_check import (
    MAX_DEGREE, Conditions, Disproven, PathCondition, Undecided, certainly, decided, implied, never_zero,
)
from mathbridge.execution.exact_zero import MAX_FACTORED, Zero, enclosure, numerator_coefficients, requirements
from mathbridge.execution.expansion import Approach, has_cut, one_sided, sign
from mathbridge.execution.limit_check import Assumptions, oscillates
from mathbridge.execution.verdict import Assertion, Claim, Evidence, Method, Reason, Status, Verdict, inconclusive
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.commands import SafeCommand

MAX_BREAKS = 16       # singular points on one path
MAX_BOXES = 512       # interval arithmetic: parts of a region
_ENTIRE = (exp, sin, cos, sinh, cosh, erf, erfi)
_SAMPLES = (Rational(17, 10), Integer(3), Integer(-3), Rational(1, 7))

Propose = Callable[[Expr, Symbol], list[Expr]]  # untrusted antiderivatives of an integrand
Box = dict[Symbol, tuple[Rational, Rational] | None]  # None: not bounded


@dataclass(frozen=True)
class _Diverges:
    direction: int | None  # +-1: to +-oo; None: otherwise, or not determined


@dataclass(frozen=True, slots=True)
class Piece:
    """An antiderivative of ``integrand`` on one part of the path, and its values at both ends."""

    integrand: Expr
    primitive: Expr
    low: Expr
    high: Expr
    at_low: Expr | None    # None: no finite limit
    at_high: Expr | None
    limits: bool = False   # the values are one-sided limits


@dataclass(frozen=True, slots=True)
class Integration:
    """One integral over one variable. ``pieces`` run upwards, also if ``low`` > ``high``; () for zero width."""

    variable: Symbol
    low: Expr
    high: Expr
    integrand: Expr
    pieces: tuple[Piece, ...]
    value: Expr | None     # None: diverges


@dataclass(frozen=True, slots=True)
class IntegralCase:
    """The certified computation for one case of the answer, innermost integral first (verdict's trace)."""

    given: tuple[tuple[Symbol, Expr], ...]
    excluded: tuple[DomainRestriction, ...]
    integrations: tuple[Integration, ...]
    answer: Expr | None  # the value in the answer that agrees with it; None: "does not converge"


@dataclass(frozen=True)
class _Singular:
    """What ``base`` must be for the expression to be analytic."""

    base: Expr
    kind: str  # "pole": not 0; "cut": real and not 0 (or never real); "positive": > 0; "real": real


# ---------------------------------------------------------------------------
# The claim
# ---------------------------------------------------------------------------


def check_definite(claim: Claim, propose: Propose | None = None) -> Verdict:
    """``propose``: where antiderivatives come from, by default SymPy. They are certified in any case."""
    command: SafeCommand = claim.problem
    try:
        if command.restrictions is None:
            raise Undecided(Reason.DOMAIN)
        stated = {str(item): item for item in claim.stated}
        if any(text not in stated and not text.endswith(" real") for text in claim.conditions):
            raise Undecided(Reason.DOMAIN)
        plain = {text: item for text, item in stated.items() if isinstance(item, DomainRestriction)}
        assumptions = Assumptions(Conditions(replace(
            claim, conditions=tuple(plain), stated=tuple(plain.values()))))
        paths = tuple(item for item in claim.stated if isinstance(item, PathCondition))
        for text in claim.conditions:
            if text not in plain:
                assumptions.note(text)
        for path in paths:
            others = (path.base.free_symbols | path.first.free_symbols | path.last.free_symbols) - {path.variable}
            if others & set(command.variables) or not _satisfiable(path):
                raise Undecided(Reason.DOMAIN)
        _check_answer(claim, command, paths, assumptions, propose or antiderivatives)
        return assumptions.verdict(Method.THEOREM)
    except Disproven as exc:
        return Verdict(Status.DISPROVEN, Method.THEOREM, exc.args[0])
    except Undecided as exc:
        return inconclusive(exc.args[0], method=Method.THEOREM)


def _check_answer(claim: Claim, command: SafeCommand, paths: tuple[PathCondition, ...],
                  assumptions: Assumptions, propose: Propose) -> None:
    if claim.asserts is Assertion.NO_VALUE:
        found, integrations = _value(command, {}, paths, (), assumptions, propose)
        if not isinstance(found, _Diverges):
            raise Disproven(Evidence.EXACT)
        assumptions.trace.append(IntegralCase((), (), integrations, None))
        return
    (answer,) = claim.candidates
    bounds = command.multi_bounds or (command.bounds,)
    question = Integral(command.expression, *((v, *pair) for v, pair in zip(command.variables, bounds, strict=True)))
    doubt, checked = None, False
    try:
        for value, given, excluded, decaying in _answer_cases(answer, set(command.variables), question):
            if value == question and given:
                symbol, root = list(given.items())[-1]
                assumptions.note(str(DomainRestriction(symbol - root)))
                continue
            if value.has(Integral):  # the general case is open, or it is another integral
                doubt = doubt or Undecided(Reason.UNDECIDED)
                continue
            if decaying:
                assumptions.note(str(answer.args[0][1]))
            checked = True
            own = copy(assumptions)
            own.conditions = copy(assumptions.conditions)  # shares the collected assumptions, not what is stated
            try:
                own.conditions.stated = tuple(
                    at_point(item, given) for item in (*assumptions.conditions.stated, *excluded))
                known = (*own.conditions.stated, *(at_point(item, given) for item in command.restrictions))
                if given and any(certainly(item.base, Zero.ZERO) for item in known):
                    continue  # excluded by the input or by the conditions of the answer
                if given and paths:
                    raise Undecided(Reason.DOMAIN)
                found, integrations = _value(command, given, paths, decaying, own, propose)
                _compare(value, found, own)
                assumptions.trace.append(IntegralCase(
                    tuple(given.items()), () if decaying else excluded, integrations, value))
            except Undecided as exc:  # a wrong case outweighs an undecided one
                doubt = doubt or exc
    except Undecided as exc:
        doubt = doubt or exc
    if doubt is not None or not checked:
        raise doubt or Undecided(Reason.UNDECIDED)


def _answer_cases(
    answer: Expr, variables: set[Symbol], question: Integral
) -> Iterator[tuple[Expr, Assignment, tuple[DomainRestriction, ...], tuple[Expr, ...]]]:
    """(value, parameter values, conditions, expressions with a positive real part) of every case."""
    if isinstance(answer, Piecewise) and len(answer.args) == 2:
        (value, condition), (other, last) = answer.args
        decaying = _positive_real_part(condition)
        if decaying is not None and other == question and last == true and not decaying.free_symbols & variables:
            yield value, {}, (DomainRestriction(decaying),), (decaying,)
            return
    for value, given, excluded in cases(answer, variables):
        yield value, given, excluded, ()


def _positive_real_part(condition: Expr) -> Expr | None:
    """p for ``Abs(arg(p)) < pi/2``, which means re(p) > 0."""
    if isinstance(condition, StrictLessThan) and condition.rhs == pi / 2 and isinstance(condition.lhs, Abs):
        inside = condition.lhs.args[0]
        if isinstance(inside, arg):
            return inside.args[0]
    return None


def _satisfiable(path: PathCondition) -> bool:
    """Is there a value of the parameters that fulfils it? ``a*x != 0 for -1 <= x <= 1`` has none."""
    parameters = sorted((path.base.free_symbols | path.first.free_symbols | path.last.free_symbols)
                        - {path.variable}, key=str)
    for sample in _SAMPLES:
        values = {symbol: sample + index for index, symbol in enumerate(parameters)}
        try:
            ends = [end if end in (oo, -oo) else substituted(end, values) for end in (path.first, path.last)]
            if not _Path(path.variable, *ends).zeros(substituted(path.base, values)):
                return True
        except Undecided:
            continue
    return False


def _compare(value: Expr, found: Expr | _Diverges, assumptions: Assumptions) -> None:
    if value.has(nan, zoo) or value.has(oo, -oo) and value not in (oo, -oo):
        raise Undecided(Reason.UNDECIDED)
    if value in (oo, -oo):
        if not isinstance(found, _Diverges):
            raise Disproven(Evidence.EXACT)
        if found.direction is None:
            raise Undecided(Reason.UNDECIDED)
        if found.direction != (1 if value == oo else -1):
            raise Disproven(Evidence.EXACT)
        return
    if isinstance(found, _Diverges):
        raise Disproven(Evidence.EXACT)
    difference = value - found
    if difference == 0:
        return
    assumptions.conditions.require_defined(value)
    try:
        expect_identity(difference)
    except Undecided:
        plain = _with_prime_logarithms(difference)
        if plain == difference:
            raise
        expect_identity(plain)


def _with_prime_logarithms(expr: Expr) -> Expr:
    """log(1024/729) = 10*log(2) - 6*log(3), log(u^r) = r*log(u), log(-u) = log(u) + i*pi: only for
    positive constants u."""

    def expanded(u: Expr) -> Expr:
        if u.is_Rational and u > 0 and max(u.p, u.q) <= MAX_FACTORED:
            return Add(*(_multiplicity(u, prime) * log(prime) for prime in primefactors(u.p * u.q)))
        try:
            if u.free_symbols:
                return log(u)
            if sign(u) < 0:
                return expanded(-u) + I * pi
            if isinstance(u, Mul) and all(sign(factor) for factor in u.args):  # real, with a positive product
                return Add(*(expanded(factor if sign(factor) > 0 else -factor) for factor in u.args))
            if isinstance(u, Pow) and sign(u.base) > 0:
                sign(u.exp)  # raises unless the exponent is real
                return u.exp * expanded(u.base)
        except Undecided:
            pass
        return log(u)

    return expr.replace(log, expanded)


def _multiplicity(number: Rational, prime: int) -> int:
    count = 0
    for part, step in ((number.p, 1), (number.q, -1)):
        while part % prime == 0:
            part //= prime
            count += step
    return count


# ---------------------------------------------------------------------------
# The value
# ---------------------------------------------------------------------------


def _value(command: SafeCommand, given: Assignment, paths: tuple[PathCondition, ...], decaying: tuple[Expr, ...],
           assumptions: Assumptions, propose: Propose) -> tuple[Expr | _Diverges, tuple[Integration, ...]]:
    limits = command.multi_bounds or (command.bounds,)
    limits = [tuple(end if end in (oo, -oo) else substituted(end, given) for end in pair) for pair in limits]
    if any(end.has(oo, -oo) and end not in (oo, -oo) for pair in limits for end in pair):
        raise Undecided(Reason.DOMAIN)
    variables = command.variables
    region = _region(variables, limits)
    open_items = [at_point(item, given) for item in command.restrictions]
    value = rewritten(substituted(command.expression, given), QUOTIENTS)
    integrations = []
    for index, (variable, (low, high)) in enumerate(zip(variables, limits)):
        outer = {symbol: region[symbol] for symbol in variables[index + 1:]}
        mine = [item for item in open_items if variable in _symbols(item)]
        open_items = [item for item in open_items if item not in mine]
        if index == len(variables) - 1:
            assumptions.conditions.grant(tuple(open_items))
        mine_paths = tuple(item for item in paths
                           if item.variable == variable and {item.first, item.last} == {low, high})
        step = _Step(variable, low, high, region[variable], outer, mine_paths, decaying, assumptions,
                     propose)
        integrand, value = value, step.value(value, [item.base for item in mine])
        if isinstance(value, _Diverges) and outer:
            raise Undecided(Reason.DOMAIN)
        integrations.append(Integration(
            variable, low, high, integrand, step.pieces, None if isinstance(value, _Diverges) else value))
    return value, tuple(integrations)


def _symbols(item: DomainRestriction) -> set[Symbol]:
    return item.base.free_symbols | (item.exponent.free_symbols if item.exponent else set())


def _region(variables: tuple[Symbol, ...], limits: list[tuple[Expr, Expr]]) -> Box:
    """Rational bounds of every variable, from the outermost one inwards."""
    region: Box = {}
    for variable, pair in reversed(list(zip(variables, limits))):
        bounds = [None if end in (oo, -oo) else _bounds(end, region) for end in pair]
        region[variable] = None if None in bounds else (
            min(low for low, _ in bounds), max(high for _, high in bounds))
    return region


def _bounds(expr: Expr, box: Box) -> tuple[Rational, Rational] | None:
    known = {symbol: box[symbol] for symbol in expr.free_symbols if box.get(symbol) is not None}
    return enclosure(expr, known)


class _Step:
    """One integral over ``variable``. ``outer``: variables of later steps, real and in their range."""

    def __init__(self, variable: Symbol, low: Expr, high: Expr, own: tuple | None, outer: Box,
                 paths: tuple[PathCondition, ...], decaying: tuple[Expr, ...], assumptions: Assumptions,
                 propose: Propose) -> None:
        self.variable, self.low, self.high = variable, low, high
        self.own, self.outer, self.paths, self.decaying = own, outer, paths, decaying
        self.assumptions, self._propose = assumptions, propose
        self.finite = low not in (oo, -oo) and high not in (oo, -oo)
        self._proposed: dict[Expr, list[Expr]] = {}
        self.pieces: tuple[Piece, ...] = ()  # of the route that succeeded

    def value(self, integrand: Expr, excluded: list[Expr]) -> Expr | _Diverges:
        if not self.finite:
            if self.low == self.high:
                raise Undecided(Reason.DOMAIN)
        elif certainly(self.high - self.low, Zero.ZERO):
            return self._zero_width(integrand, excluded)
        excluded = self._excluded(excluded)
        first = None
        for route in (self._entire, self._regular, self._pieces):
            try:
                return route(integrand, excluded)
            except Undecided as exc:
                first = first or exc
        raise first

    def _proposals(self, integrand: Expr) -> list[Expr]:
        if integrand not in self._proposed:
            self._proposed[integrand] = self._propose(integrand, self.variable)
        return self._proposed[integrand]

    def _excluded(self, bases: list[Expr]) -> list[Expr]:
        """Single factors. Those with parameters only are conditions, not points of the path."""
        found: dict[Expr, None] = {}
        for factor in (factor for base in bases for factor in Mul.make_args(base)):
            if self.variable in factor.free_symbols or factor.free_symbols & set(self.outer):
                found[factor] = None
            else:
                self.assumptions.conditions.grant((DomainRestriction(factor),))
        return list(found)

    def _zero_width(self, integrand: Expr, excluded: list[Expr]) -> Expr:
        """0, if the integrand is defined there."""
        here = {self.variable: self.low}
        for base in (*excluded, *(item.base for item in singular(integrand, self.variable, kinks=True)
                                  if item.kind != "real")):
            if decided(substituted(base, here)).outcome is not Zero.NONZERO:
                raise Undecided(Reason.DOMAIN)
        return Integer(0)

    # -- everything entire ----------------------------------------------------------------------------

    def _entire(self, integrand: Expr, excluded: list[Expr]) -> Expr:
        """Valid for all complex parameters and bounds: the value does not depend on the path."""
        if not self.finite:
            raise Undecided(Reason.UNDECIDED)
        for base in excluded:  # removable: x/x is integrated over [0, 1] without the point 0
            self._removable(base)
        known = tuple(item for item in self.assumptions.conditions.known()
                      if self.variable not in _symbols(item) and not _symbols(item) & set(self.outer))
        if not is_entire(integrand, {self.variable}, known):
            raise Undecided(Reason.UNDECIDED)
        for candidate in self._proposals(integrand):
            if is_entire(candidate, {self.variable}, known) and is_derivative(candidate, integrand, self.variable):
                self._require_parameters(candidate)
                ends = [substituted(candidate, {self.variable: end}) for end in (self.low, self.high)]
                self.pieces = (Piece(integrand, candidate, self.low, self.high, *ends),)
                return ends[1] - ends[0]
        raise Undecided(Reason.UNDECIDED)

    def _removable(self, base: Expr) -> None:
        """Only finitely many points of the path are excluded."""
        if self._covered(base) or never_zero(base):
            return
        if _is_shifted(_Singular(base, "pole"), self.variable):
            self._require_real_bounds()
            return
        if base.free_symbols - {self.variable} or (self.low.free_symbols | self.high.free_symbols):
            if not self._without_zeros(base):
                raise Undecided(Reason.DOMAIN)
        else:
            _Path(self.variable, self.low, self.high).zeros(base)

    def _require_parameters(self, primitive: Expr) -> None:
        """The parts of F without the variable (1/a) must be defined."""
        needed = requirements(primitive)
        if needed is None:  # erfi and the like: nothing but the denominators matters
            needed = tuple(item.base for item in preorder_traversal(primitive) if isinstance(item, Pow) and not (
                item.exp.is_Rational and item.exp > 0) and item.base != E)
        for base in needed:
            if self.variable in base.free_symbols:
                continue
            if not base.free_symbols & set(self.outer):
                try:
                    self.assumptions.conditions.require(base)
                except Disproven:  # a defect of the proposal, not of the answer
                    raise Undecided(Reason.DOMAIN) from None
            elif not self._without_zeros(base):
                raise Undecided(Reason.DOMAIN)

    # -- no singularity on the path -------------------------------------------------------------------

    def _regular(self, integrand: Expr, excluded: list[Expr]) -> Expr:
        """Everything is analytic on the closed path, for all outer variables and allowed parameters."""
        for base in excluded:
            self._removable(base)
        self._require_regular(integrand)
        for candidate in self._proposals(integrand):
            try:
                self._require_regular(candidate)
            except Undecided:
                continue
            if is_derivative(candidate, integrand, self.variable):
                self._require_parameters(candidate)
                ends = [self._end(candidate, end) for end in (self.low, self.high)]
                self.pieces = (Piece(integrand, candidate, self.low, self.high, *ends, limits=not self.finite),)
                return ends[1] - ends[0]
        raise Undecided(Reason.UNDECIDED)

    def _end(self, primitive: Expr, end: Expr) -> Expr:
        if end not in (oo, -oo):
            return substituted(primitive, {self.variable: end})
        found = one_sided(primitive, Approach(
            self.variable, end, "+", principal=True, real=frozenset(self.outer), decaying=self.decaying))
        if found.infinite or any(
                base.free_symbols & set(self.outer) for base in (*found.assumed.nonzero, *found.assumed.positive)):
            raise Undecided(Reason.UNDECIDED)  # divergence is the business of _pieces
        self.assumptions.add(found.assumed)
        return found.value

    def _require_real_bounds(self) -> None:
        for end in (self.low, self.high):
            if end.free_symbols - set(self.outer):
                self._assume_real(end)
            elif end not in (oo, -oo) and _bounds(end, self.outer) is None:
                raise Undecided(Reason.DOMAIN)

    def _require_regular(self, expr: Expr) -> None:
        items = singular(expr, self.variable)
        if items:  # else there is nothing that a complex path could meet
            self._require_real_bounds()
        for item in items:
            if _is_shifted(item, self.variable):  # x + i
                continue
            if item.kind == "real":
                if not self._real(item.base):
                    self._assume_real(item.base)
            elif item.kind != "positive" and self._covered(item.base):
                if item.kind == "cut" and not self._linear(item.base):
                    self._assume_real(item.base)
            elif not self._without_zeros(item.base) or item.kind == "positive" and not self._positive(item.base):
                raise Undecided(Reason.DOMAIN)

    def _real(self, base: Expr) -> bool:
        if base.free_symbols | self.low.free_symbols | self.high.free_symbols <= {self.variable}:
            return _Path(self.variable, self.low, self.high).is_real(base)
        box = {**self.outer, self.variable: self.own}
        return (base.free_symbols <= set(box) and None not in (box[symbol] for symbol in base.free_symbols)
                and _bounds(base, box) is not None)

    def _covered(self, base: Expr) -> bool:
        """Does the answer state that ``base`` is not zero on this path?"""
        given = tuple(DomainRestriction(item.base) for item in self.paths)
        return bool(given) and self.variable in base.free_symbols and implied(base, given)

    def _linear(self, base: Expr) -> bool:
        """k*x + c with real k != 0: on a real path the imaginary part is constant, no cut is crossed."""
        slope = base.diff(self.variable)
        return slope.is_Rational and slope != 0

    def _assume_real(self, value: Expr) -> None:
        if value.has(I) or any(has_cut(item) for item in preorder_traversal(value)):
            raise Undecided(Reason.UNDECIDED)
        for symbol in sorted(value.free_symbols - {self.variable, *self.outer}, key=str):
            self.assumptions.note(f"{symbol} real")

    def _without_zeros(self, base: Expr) -> bool:
        """``base`` is real and not zero on the closed path (for real bounds)."""
        free = base.free_symbols - {self.variable}
        bounds = self.low.free_symbols | self.high.free_symbols
        if not free and not bounds:
            path = _Path(self.variable, self.low, self.high)
            return not path.zeros(base) and path.is_real(base)
        if free <= set(self.outer) and bounds <= set(self.outer):
            box = {**self.outer, self.variable: self.own}
            return _excludes_zero(base, {symbol: box[symbol] for symbol in base.free_symbols})
        if not free:  # bounds with parameters
            path = _Path(self.variable, -oo, oo)
            return not path.zeros(base) and path.is_real(base)
        return False

    def _positive(self, base: Expr) -> bool:
        box = {**self.outer, self.variable: self.own}
        if None in box.values() or not base.free_symbols <= set(box):
            return False  # then _pieces decides
        bounds = _bounds(base, {symbol: (low, low) for symbol, (low, _) in box.items()})
        return bounds is not None and bounds[0] > 0

    # -- singularities on the path --------------------------------------------------------------------

    def _pieces(self, integrand: Expr, excluded: list[Expr]) -> Expr | _Diverges:
        """Numeric path: split it at every singular point."""
        if self.outer or self.low.free_symbols or self.high.free_symbols:
            raise Undecided(Reason.UNDECIDED)
        orientation = _order(self.low, self.high)
        path = _Path(self.variable, *((self.low, self.high) if orientation > 0 else (self.high, self.low)))
        points = [zero for base in excluded for zero in path.zeros(base)]
        points += [zero for item in singular(integrand, self.variable, kinks=True) for zero in path.zeros_of(item)]
        total, directions, doubt, diverges = Integer(0), set(), None, False
        pieces: list[Piece] = []
        for piece in path.split(points):
            try:
                resolved = piece.resolved(integrand)
                parts = self._ends(piece, resolved)
                pieces += (Piece(resolved, primitive, low, high, *(
                    None if isinstance(found, _Diverges) else found for found in ends), limits=True)
                    for primitive, low, high, *ends in parts)
                signed = [(factor, found) for *_, low, high in parts for factor, found in ((-1, low), (1, high))]
                for sign_of_end, found in signed:
                    if isinstance(found, _Diverges):
                        diverges = True
                        # A real integrand: F is real up to a constant, so its leading term has a sign.
                        known = found.direction is not None and piece.is_real(resolved)
                        directions.add(found.direction * sign_of_end if known else None)
                    else:
                        total += sign_of_end * found
            except Undecided as exc:
                doubt = doubt or exc
        self.pieces = tuple(pieces)
        if diverges:  # one piece is enough
            known = doubt is None and len(directions) == 1 and None not in directions
            return _Diverges(directions.pop() * orientation if known else None)
        if doubt is not None:
            raise doubt
        return orientation * total

    def _ends(self, piece: _Path, integrand: Expr) -> list[tuple]:
        """(F, lower end, upper end, F at the lower end, F at the upper end) for every part of the piece."""
        doubt = Undecided(Reason.UNDECIDED)
        for candidate in self._proposals(integrand):
            candidate = candidate.replace(floor, lambda _u: Integer(0))  # constant on every part
            try:
                points = [zero for item in singular(candidate, self.variable, kinks=True)
                          for zero in piece.zeros_of(item)]
                found = []
                for part in piece.split(points):
                    primitive = part.resolved(candidate)
                    if not is_derivative(primitive, integrand, self.variable):
                        raise Undecided(Reason.UNDECIDED)
                    self._require_parameters(primitive)
                    found.append((primitive, part.low, part.high,
                                  self._at(primitive, part.low, "+"), self._at(primitive, part.high, "-")))
                return found
            except Undecided as exc:
                doubt = exc
        raise doubt

    def _at(self, primitive: Expr, end: Expr, side: str) -> Expr | _Diverges:
        approach = Approach(self.variable, end, side, principal=True, decaying=self.decaying)
        try:
            found = one_sided(primitive, approach)
        except Undecided:
            if oscillates(primitive, approach):
                return _Diverges(None)
            raise
        self.assumptions.add(found.assumed)
        if not found.infinite:
            return found.value
        try:
            return _Diverges(sign(found.value))
        except Undecided:
            return _Diverges(None)


# ---------------------------------------------------------------------------
# Antiderivatives (proposals) and their singularities
# ---------------------------------------------------------------------------


def antiderivatives(integrand: Expr, variable: Symbol) -> list[Expr]:
    """Proposals from SymPy, in all cases that it distinguishes. Nothing about them is trusted."""
    try:
        found = integrate(integrand, variable, meijerg=False)
    except (ArithmeticError, AttributeError, BasePolynomialError, LookupError, NotImplementedError, TypeError,
            ValueError):
        return []
    values = [value for value, _condition in found.args] if isinstance(found, Piecewise) else [found]
    return [rewritten(value, QUOTIENTS) for value in values
            if not value.has(Integral, Piecewise, nan, zoo, oo, -oo)]


def is_derivative(primitive: Expr, integrand: Expr, variable: Symbol) -> bool:
    try:
        expect_identity(primitive.diff(variable) - integrand)
        return True
    except (Disproven, Undecided):  # a bad proposal says nothing about the answer
        return False


def singular(expr: Expr, variable: Symbol, kinks: bool = False) -> list[_Singular]:
    """Everything that can keep ``expr`` from being analytic in the real variable. Raises for functions
    that are not supported. ``kinks``: |u|, sign(u), Max and Min are allowed; they change where u = 0."""
    found: dict[_Singular, None] = {}
    for item in preorder_traversal(expr):
        if variable not in item.free_symbols or isinstance(item, (Add, Mul, Symbol, *_ENTIRE)):
            continue
        if isinstance(item, Pow):
            if item.exp.is_Integer:
                if item.exp < 0:
                    found[_Singular(item.base, "pole")] = None
            elif variable in item.base.free_symbols:
                found[_Singular(item.base, "cut")] = None
            continue
        inside = item.args[0]
        if isinstance(item, log):
            found[_Singular(inside, "cut")] = None
        elif isinstance(item, tan):
            found[_Singular(cos(inside), "pole")] = None
        elif isinstance(item, (asin, acos)):
            found[_Singular(1 - inside**2, "positive")] = None
        elif isinstance(item, (atan, asinh, tanh)):  # 1 + u^2 and cosh(u) are positive for real u
            found[_Singular(inside, "real")] = None
        elif kinks and isinstance(item, (Abs, sign_function)):
            found[_Singular(inside, "cut")] = None
        elif kinks and isinstance(item, (Max, Min)):
            for index, first in enumerate(item.args):
                for other in item.args[index + 1:]:
                    found[_Singular(first - other, "cut")] = None
        else:
            raise Undecided(Reason.UNDECIDED)
    return list(found)


def _is_shifted(item: _Singular, variable: Symbol) -> bool:
    """k*x + c with real k != 0 and a constant c that is not real: never zero, and no cut is crossed."""
    slope = item.base.diff(variable)
    if item.kind not in ("pole", "cut") or not item.base.has(I) or (
            slope.free_symbols or item.base.free_symbols != {variable}):
        return False
    real, imaginary = (item.base - slope * variable).expand().as_real_imag()
    try:
        return sign(slope) != 0 and sign(imaginary) != 0
    except Undecided:
        return False


# ---------------------------------------------------------------------------
# Real zeros on a path without parameters
# ---------------------------------------------------------------------------


def _order(a: Expr, b: Expr) -> int:
    """1 if a < b, -1 if a > b, 0 if equal."""
    if a == b:
        return 0
    if a == -oo or b == oo:
        return 1
    if a == oo or b == -oo:
        return -1
    return sign(b - a)


class _Path:
    """The real interval from ``low`` to ``high`` (constants or +-oo)."""

    def __init__(self, variable: Symbol, low: Expr, high: Expr) -> None:
        self.variable, self.low, self.high = variable, low, high
        if _order(low, high) < 0:
            self.low, self.high = high, low

    # -- splitting ------------------------------------------------------------------------------------

    def split(self, points: list[Expr]) -> list[_Path]:
        inside: list[Expr] = []
        for point in dict.fromkeys(points):
            if _order(self.low, point) <= 0 or _order(point, self.high) <= 0:
                continue
            place = 0
            while place < len(inside) and _order(inside[place], point) > 0:
                place += 1
            if place == len(inside) or _order(inside[place], point) != 0:
                inside.insert(place, point)
        if len(inside) > MAX_BREAKS:
            raise Undecided(Reason.TOO_LARGE)
        edges = [self.low, *inside, self.high]
        return [_Path(self.variable, a, b) for a, b in zip(edges, edges[1:])]

    def sample(self) -> Rational:
        """A rational point inside."""
        low, high = (None if end in (oo, -oo) else enclosure(end, {}) for end in (self.low, self.high))
        if self.low == -oo and self.high == oo:
            return Integer(0)
        if self.low == -oo or self.high == oo:
            end = high if self.low == -oo else low
            if end is None:
                raise Undecided(Reason.UNDECIDED)
            return Integer(end[0].floor() - 1) if self.low == -oo else Integer(end[1].ceiling() + 1)
        if low is None or high is None or not low[1] < high[0]:
            raise Undecided(Reason.UNDECIDED)
        middle = (low[1] + high[0]) / 2
        short = middle.limit_denominator(1000)
        return short if low[1] < short < high[0] else middle

    def _sign_inside(self, base: Expr) -> int:
        """For a real base without zeros inside: its sign, taken at one point."""
        return sign(substituted(base, {self.variable: self.sample()}))

    def is_real(self, expr: Expr) -> bool:
        """For a path without singular points inside."""
        if expr.has(I):
            return False
        try:
            return all(
                self._sign_inside(1 - item.args[0] ** 2 if isinstance(item, (asin, acos)) else item.args[0]) > 0
                for item in preorder_traversal(expr) if has_cut(item))
        except Undecided:
            return False

    def resolved(self, expr: Expr) -> Expr:
        """Without |u|, sign, Max and Min, which are analytic on this piece. Raises if a cut may be crossed."""
        while True:
            node = next((item for item in preorder_traversal(expr) if isinstance(item, (Abs, sign_function, Max, Min))
                         and self.variable in item.free_symbols
                         and not item.args[0].has(Abs, sign_function, Max, Min)), None)
            if node is None:
                break
            if not self.is_real(node):
                raise Undecided(Reason.UNDECIDED)
            if isinstance(node, (Max, Min)):
                best = node.args[0]
                for other in node.args[1:]:
                    if (self._sign_inside(other - best) > 0) == isinstance(node, Max):
                        best = other
                expr = expr.xreplace({node: best})
            else:
                direction = Integer(self._sign_inside(node.args[0]))
                expr = expr.xreplace({node: direction * node.args[0] if isinstance(node, Abs) else direction})
        for item in singular(expr, self.variable):
            if _is_shifted(item, self.variable):
                continue
            if item.kind != "pole" and not self.is_real(item.base):
                raise Undecided(Reason.UNDECIDED)
            if item.kind == "positive" and self._sign_inside(item.base) < 0:
                raise Undecided(Reason.DOMAIN)
        return expr

    # -- zeros ----------------------------------------------------------------------------------------

    def zeros(self, base: Expr) -> list[Expr]:
        """All real zeros of ``base`` on the closed path (perhaps with other points); raises if unknown."""
        found = [zero for zero in dict.fromkeys(self._zeros(base))
                 if _order(self.low, zero) >= 0 and _order(zero, self.high) >= 0]
        if len(found) > MAX_BREAKS:
            raise Undecided(Reason.TOO_LARGE)
        return found

    def zeros_of(self, item: _Singular) -> list[Expr]:
        return [] if item.kind == "real" else self.zeros(item.base)

    def _zeros(self, base: Expr) -> list[Expr]:
        x = self.variable
        if base.free_symbols - {x}:
            raise Undecided(Reason.DOMAIN)
        if x not in base.free_symbols:
            if decided(base).outcome is Zero.ZERO:
                raise Undecided(Reason.DOMAIN)
            return []
        if isinstance(base, exp) or base.has(I) and _is_shifted(_Singular(base, "pole"), x):
            return []
        if isinstance(base, Mul):
            return [zero for factor in base.args for zero in self._zeros(factor)]
        if isinstance(base, Abs):
            return self._zeros(base.args[0])
        if isinstance(base, Pow):
            return self._zeros(base.base) if x in base.base.free_symbols else []
        polynomial = numerator_coefficients(base, (x,))
        if polynomial is not None:
            return self._polynomial_zeros({power: c for (power,), c in polynomial.items()})
        try:
            return self._inverted(base)
        except Undecided:
            if _excludes_zero(base, {x: self._rational_range()}):
                return []
            raise

    def _polynomial_zeros(self, coefficients: dict[int, Expr]) -> list[Expr]:
        x = self.variable
        degree = max(coefficients, default=0)
        if not coefficients or degree > MAX_DEGREE:
            raise Undecided(Reason.DOMAIN if not coefficients else Reason.TOO_LARGE)
        if not all(c.is_Rational for c in coefficients.values()):
            return self._quadratic_zeros([coefficients.get(k, Integer(0)) for k in range(3)], degree)
        found: list[Expr] = []
        for factor, _multiplicity in Poly.from_dict(coefficients, x, domain="QQ").factor_list()[1]:
            if factor.degree() <= 2:
                found += self._quadratic_zeros([factor.coeff_monomial(x**k) for k in range(3)], factor.degree())
            elif factor.count_roots(*self._rational_range(none_if_infinite=True)):
                raise Undecided(Reason.UNDECIDED)  # a root without a simple exact form
        return found

    @staticmethod
    def _quadratic_zeros(coefficients: list[Expr], degree: int) -> list[Expr]:
        c, b, a = coefficients
        if degree > 2 or decided(coefficients[degree]).outcome is not Zero.NONZERO:
            raise Undecided(Reason.UNDECIDED)
        if degree < 2:
            return [-c / b] if degree else []
        discriminant = (b**2 - 4 * a * c).expand()
        direction = sign(discriminant)
        if direction < 0:
            return []
        return [(-b + s * sqrt(discriminant)) / (2 * a) for s in ((1, -1) if direction else (0,))]

    def _rational_range(self, none_if_infinite: bool = False) -> tuple:
        """A rational interval that contains the path."""
        ends = [None if end in (oo, -oo) else enclosure(end, {}) for end in (self.low, self.high)]
        if any(found is None and end not in (oo, -oo) for found, end in zip(ends, (self.low, self.high))):
            raise Undecided(Reason.UNDECIDED)
        if None in ends and not none_if_infinite:
            raise Undecided(Reason.UNDECIDED)
        return (ends[0] and ends[0][0], ends[1] and ends[1][1])

    def _inverted(self, base: Expr) -> list[Expr]:
        """c + k*g(u) = 0, solved for u if g is a function with a known inverse."""
        x = self.variable
        constant, rest = base.as_independent(x, as_Add=True)
        factor, function = rest.as_independent(x, as_Add=False)
        if factor.is_zero is not False and decided(factor).outcome is not Zero.NONZERO or isinstance(function, Add):
            raise Undecided(Reason.UNDECIDED)
        target = -constant / factor
        if isinstance(function, (Mul, Pow)) and constant == 0:
            return self._zeros(function)
        if isinstance(function, log):
            return self._zeros(function.args[0] - exp(target))
        inside = function.args[0]
        if not self._real_inside(inside):  # exp(sqrt(x)) = 1 also holds at x = -4*pi^2
            raise Undecided(Reason.UNDECIDED)
        if isinstance(function, Pow) and function.exp.is_Rational:
            return self._roots(inside, function.exp, target)
        if isinstance(function, exp):
            return self._zeros(inside - log(target)) if sign(target) > 0 else []
        if isinstance(function, cosh) and sign(target - 1) < 0:
            return []
        if isinstance(function, sinh):
            return self._zeros(inside - log(target + sqrt(target**2 + 1)))
        if isinstance(function, (sin, cos)):
            if sign(1 - target**2) < 0:
                return []
            start = (asin if isinstance(function, sin) else acos)(target)
            if start.has(asin, acos):  # not a multiple of pi: by half angles, as in antiderivatives with tan(x/2)
                start = 2 * atan(target / (1 + sqrt(1 - target**2)) if isinstance(function, sin)
                                 else sqrt((1 - target) / (1 + target)))
            return self._periodic(inside, [start, pi - start if isinstance(function, sin) else -start], 2 * pi)
        if isinstance(function, tan):
            return self._periodic(inside, [atan(target)], pi)
        raise Undecided(Reason.UNDECIDED)

    def _real_inside(self, expr: Expr) -> bool:
        """Is ``expr`` real between the ends of the path?"""
        for item in preorder_traversal(expr):
            if has_cut(item) and self.variable in item.free_symbols:
                inside = 1 - item.args[0] ** 2 if isinstance(item, (asin, acos)) else item.args[0]
                if any(_order(self.low, zero) and _order(zero, self.high) for zero in self.zeros(inside)):
                    return False
        return self.is_real(expr)

    def _roots(self, inside: Expr, exponent: Rational, target: Expr) -> list[Expr]:
        """u^r = target for real u."""
        direction = sign(target)
        if exponent < 0:
            if not direction:
                return []
            exponent, target = -exponent, 1 / target
        if exponent.is_Integer and exponent % 2:
            raise Undecided(Reason.UNDECIDED)
        if direction < 0:  # neither an even power nor the principal value of another root of a real number
            return []
        root = target ** (1 / exponent)
        return [zero for s in ((1, -1) if exponent.is_Integer else (1,)) for zero in self._zeros(inside - s * root)]

    def _periodic(self, inside: Expr, starts: list[Expr], period: Expr) -> list[Expr]:
        """x with k*x + c = start + n*period, for all n that can lie on the path."""
        x = self.variable
        slope = inside.diff(x)
        if slope.free_symbols or slope.has(I):
            raise Undecided(Reason.UNDECIDED)
        shift = inside.xreplace({x: Integer(0)})
        found = []
        for start in starts:
            turns = enclosure((inside - start) / period, {x: self._rational_range()})
            if turns is None or turns[1] - turns[0] > MAX_BREAKS:
                raise Undecided(Reason.TOO_LARGE)
            found += [(start + n * period - shift) / slope
                      for n in range(int(turns[0].floor()), int(turns[1].ceiling()) + 1)]
        return found


def _excludes_zero(expr: Expr, box: Box) -> bool:
    """By interval arithmetic: real and not zero anywhere in the box, which is bisected as needed."""
    if None in box.values():
        return False
    waiting, seen = [box], 0
    while waiting:
        part = waiting.pop()
        seen += 1
        if seen > MAX_BOXES:
            return False
        bounds = enclosure(expr, part)
        if bounds is not None and (bounds[0] > 0 or bounds[1] < 0):
            continue
        symbol = max(sorted(part, key=str), key=lambda s: part[s][1] - part[s][0], default=None)
        if symbol is None or part[symbol][0] == part[symbol][1]:
            return False
        low, high = part[symbol]
        middle = (low + high) / 2
        waiting += [{**part, symbol: (low, middle)}, {**part, symbol: (middle, high)}]
    return True
