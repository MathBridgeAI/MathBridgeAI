"""Exact one-sided local expansions with remainder terms (Task 03A-6).

``one_sided`` finds the limit of an expression without SymPy's ``limit``, ``series`` or ``simplify``.
With t -> 0+ (x = p + t, p - t, 1/t or -1/t), every subexpression becomes a finite sum of terms

    c * exp(q(1/t)) * t^(-g) * log(1/t)^k          (q: powers of 1/t without constant term)

plus a remainder O(m) with one such monomial m, or none if the sum is exact. The monomials are totally
ordered by growth and closed under products, so sums, products and quotients keep a true remainder:

- quotients and powers: c*m*(1 + e)^r with e -> 0 and the binomial series, cut after n terms: O(e^n);
- exp, sin, cos, log, atan, erf: Taylor polynomials around the finite part, again with O(e^n);
- sin and cos of something real and infinite are only O(1), exp(-u) with Re u -> oo is O(t^N).

Nothing is concluded from a remainder that is too large: the expansion is repeated with more terms and
then given up (``Undecided``). A leading coefficient must be shown to be nonzero (``exact_zero``); one with
parameters is recorded as an assumption.

``principal=False`` (limits): roots and logarithms of negative numbers are refused, so the function is
real on that side. ``principal=True`` (antiderivatives): they have their principal value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cmp_to_key
from math import gcd, lcm

from sympy import (
    Abs, Add, Dummy, E, Expr, I, Integer, Max, Min, Mul, Pow, Rational, Symbol, acos, asin, asinh, atan, binomial,
    cos, cosh, erf, erfi, exp, factorial, log, nan, oo, pi, preorder_traversal, sign as sign_function, sin, sinh, sqrt,
    tan, tanh, zoo,
)

from mathbridge.execution.calculus_check import QUOTIENTS, rewritten
from mathbridge.execution.exact_check import Undecided, certainly, decided
from mathbridge.execution.exact_zero import MAX_EXPONENT, Zero, enclosure, requirements
from mathbridge.execution.verdict import Reason

ORDERS = (4, 8, 16)  # terms of every Taylor polynomial, until the limit is decided
MAX_TERMS = 40       # further terms go into the remainder
FASTER = 200         # exp(-1/t) = O(t^N) for every N; this one is used

_DEFINITIONS = {
    **QUOTIENTS,
    tan: lambda u: sin(u) / cos(u),
    sinh: lambda u: (exp(u) - exp(-u)) / 2, cosh: lambda u: (exp(u) + exp(-u)) / 2,
    tanh: lambda u: (exp(u) - exp(-u)) / (exp(u) + exp(-u)),
    # for -1 < u < 1, which the root requires (1 - u^2 > 0)
    asin: lambda u: atan(u / sqrt(1 - u**2)), acos: lambda u: pi / 2 - atan(u / sqrt(1 - u**2)),
}


class _Unresolved(Exception):
    """The remainder is too large: more terms may help."""


def sign(value: Expr) -> int:
    """-1, 0 or 1 for a real constant."""
    if value.is_Rational:
        return bool(value > 0) - bool(value < 0)
    outcome = decided(value).outcome
    if outcome is Zero.ZERO:
        return 0
    bounds = enclosure(value, {}) if outcome is Zero.NONZERO else None
    if bounds is None or bounds[0] <= 0 <= bounds[1]:
        raise Undecided(Reason.UNDECIDED)
    return 1 if bounds[0] > 0 else -1


@dataclass(frozen=True, slots=True)
class _Monomial:
    """exp(sum(c / t^p for p, c in fast)) * t^(-power) * log(1/t)^logs"""

    fast: tuple[tuple[Rational, Expr], ...] = ()
    power: Rational = Integer(0)
    logs: int = 0

    def times(self, other: _Monomial) -> _Monomial:
        return _Monomial(_sum(self.fast, other.fast), self.power + other.power, self.logs + other.logs)

    def to(self, exponent: Rational) -> _Monomial:
        logs = self.logs * exponent
        if not logs.is_Integer:
            raise Undecided(Reason.UNDECIDED)
        fast = tuple((p, c * exponent) for p, c in self.fast) if exponent else ()
        return _Monomial(fast, self.power * exponent, int(logs))


_ONE = _Monomial()


def _sum(a: tuple, b: tuple) -> tuple:
    found = dict(a)
    for power, coefficient in b:
        found[power] = found.get(power, Integer(0)) + coefficient
    return tuple((p, found[p]) for p in sorted(found, reverse=True) if found[p] != 0)


def _compare(a: _Monomial, b: _Monomial) -> int:
    """Which one grows faster as t -> 0+?"""
    if a.fast != b.fast:
        for _power, coefficient in _sum(a.fast, tuple((p, -c) for p, c in b.fast)):
            if direction := sign(coefficient):
                return direction
    left, right = (a.power, a.logs), (b.power, b.logs)
    return bool(left > right) - bool(left < right)


_LARGEST_FIRST = cmp_to_key(lambda a, b: _compare(b[0], a[0]))


@dataclass(frozen=True, slots=True)
class _Series:
    terms: tuple[tuple[_Monomial, Expr], ...] = ()  # largest first
    rest: _Monomial | None = None                   # + O(rest); None: exact

    def size(self) -> _Monomial | None:
        return self.terms[0][0] if self.terms else self.rest


@dataclass
class Assumed:
    """What an expansion took for granted about parameters."""

    nonzero: dict[Expr, None] = field(default_factory=dict)
    positive: dict[Expr, None] = field(default_factory=dict)
    real: dict[Symbol, None] = field(default_factory=dict)


@dataclass(frozen=True)
class OneSided:
    """``value`` is the limit, or the leading coefficient of something that tends to infinity.

    ``real``: real near the point for real parameters (``principal=False`` only)."""

    value: Expr
    infinite: bool
    assumed: Assumed
    real: bool = False


@dataclass(frozen=True)
class Approach:
    """``side``: "+" from above, "-" from below; ignored at +-oo.

    ``real``: symbols known to be real. ``decaying``: expressions whose real part is positive."""

    variable: Symbol
    point: Expr
    side: str
    principal: bool = False
    real: frozenset[Symbol] = frozenset()
    decaying: tuple[Expr, ...] = ()


def definitions(expr: Expr) -> Expr:
    return rewritten(expr, _DEFINITIONS)


def one_sided(expr: Expr, approach: Approach) -> OneSided:
    expr = definitions(expr)
    return _with_more_terms(approach, lambda expansion: expansion.limit(expr))


def nonzero_nearby(expr: Expr, approach: Approach) -> Assumed:
    """Raises unless ``expr`` is defined and not zero close to the point (the point itself excluded)."""
    expr = definitions(expr)

    def check(expansion: _Expansion) -> Assumed:
        expansion.leading(expansion.expand(expr))
        return expansion.assumed

    return _with_more_terms(approach, check)


def _with_more_terms(approach: Approach, function):
    for order in ORDERS:
        try:
            return function(_Expansion(approach, order))
        except _Unresolved:
            continue
        except (ZeroDivisionError, RecursionError):
            break
    raise Undecided(Reason.UNDECIDED)


class _Expansion:
    def __init__(self, approach: Approach, order: int) -> None:
        self.at, self.order = approach, order
        self.assumed = Assumed()
        self._known: dict[Expr, _Series] = {}

    # -- arithmetic -----------------------------------------------------------------------------------

    def _collected(self, terms: list[tuple[_Monomial, Expr]], rests: list[_Monomial | None]) -> _Series:
        rest = None
        for other in rests:
            if other is not None and (rest is None or _compare(other, rest) > 0):
                rest = other
        found: dict[_Monomial, Expr] = {}
        for monomial, coefficient in terms:
            found[monomial] = found.get(monomial, Integer(0)) + coefficient
        kept = [item for item in found.items()
                if item[1] != 0 and (rest is None or _compare(item[0], rest) > 0)]
        kept.sort(key=_LARGEST_FIRST)
        if len(kept) > MAX_TERMS:
            kept, rest = kept[:MAX_TERMS], kept[MAX_TERMS][0]
        return _Series(tuple(kept), rest)

    def _plus(self, *parts: _Series) -> _Series:
        return self._collected([term for part in parts for term in part.terms], [part.rest for part in parts])

    def _times(self, a: _Series, b: _Series) -> _Series:
        terms = [(m.times(n), c * d) for m, c in a.terms for n, d in b.terms]
        rests = [x.rest.times(y.size()) for x, y in ((a, b), (b, a)) if x.rest is not None and y.size() is not None]
        return self._collected(terms, rests)

    def _scaled(self, a: _Series, factor: Expr) -> _Series:
        return self._times(a, self._constant(factor))

    @staticmethod
    def _constant(value: Expr) -> _Series:
        return _Series(((_ONE, value),)) if value != 0 else _Series()

    def _nonzero(self, coefficient: Expr) -> bool:
        """False: it is zero. With parameters: assumed to be nonzero."""
        outcome = decided(coefficient).outcome
        if outcome is Zero.NOT_IDENTICALLY_ZERO and not self._decays(coefficient):
            self.assumed.nonzero[coefficient] = None
        return outcome is not Zero.ZERO

    def _cleaned(self, a: _Series, *, above: _Monomial | None = None) -> _Series:
        """Without leading terms whose coefficient is zero (``above``: only terms larger than this matter)."""
        while a.terms and (above is None or _compare(a.terms[0][0], above) > 0) and not self._nonzero(a.terms[0][1]):
            a = _Series(a.terms[1:], a.rest)
        return a

    def _is_large(self, a: _Series) -> bool:
        """Does it certainly tend to infinity? (``a`` is cleaned above 1)"""
        return bool(a.terms) and _compare(a.terms[0][0], _ONE) > 0

    def leading(self, a: _Series) -> tuple[_Monomial, Expr, _Series]:
        """(m, c, e) with a = c*m*(1 + e) and e -> 0."""
        a = self._cleaned(a)
        if not a.terms:
            if a.rest is None:
                raise Undecided(Reason.DOMAIN)  # zero
            raise _Unresolved
        monomial, coefficient = a.terms[0]
        inverse = _Series(((monomial.to(Integer(-1)), 1 / coefficient),))
        return monomial, coefficient, self._times(_Series(a.terms[1:], a.rest), inverse)

    def _taylor(self, coefficients: list[Expr], small: _Series) -> _Series:
        """sum(c_j * e^j) + O(e^n) for a function that is analytic at 0."""
        size = small.size()
        if size is None:
            return self._constant(coefficients[0])
        if _compare(size, _ONE) >= 0:
            raise _Unresolved
        result = self._constant(coefficients[-1])
        for coefficient in reversed(coefficients[:-1]):
            result = self._plus(self._times(result, small), self._constant(coefficient))
        return self._plus(result, _Series((), size.to(Integer(len(coefficients)))))

    def _split(self, a: _Series) -> tuple[_Series, Expr, _Series]:
        """(infinite terms, constant, rest -> 0)"""
        a = self._cleaned(a, above=_ONE)
        large = [term for term in a.terms if _compare(term[0], _ONE) > 0]
        small = [term for term in a.terms if _compare(term[0], _ONE) < 0]
        constant = sum((c for m, c in a.terms[len(large):len(a.terms) - len(small)]), Integer(0))
        if a.rest is not None and _compare(a.rest, _ONE) >= 0:
            raise _Unresolved
        return _Series(tuple(large)), constant, _Series(tuple(small), a.rest)

    # -- functions ------------------------------------------------------------------------------------

    def expand(self, expr: Expr) -> _Series:
        if expr not in self._known:
            self._known[expr] = self._expand(expr)
        return self._known[expr]

    def _expand(self, expr: Expr) -> _Series:
        if expr.has(oo, -oo, nan, zoo):
            raise Undecided(Reason.DOMAIN)
        if self.at.variable not in expr.free_symbols:
            if any(not base.free_symbols and decided(base).outcome is Zero.ZERO for base in requirements(expr) or ()):
                raise Undecided(Reason.DOMAIN)  # a hidden division by zero
            return self._constant(expr)
        if isinstance(expr, Symbol):
            return self._variable()
        if isinstance(expr, Add):
            return self._plus(*map(self.expand, expr.args))
        if isinstance(expr, Mul):
            result = self._constant(Integer(1))
            for factor in expr.args:
                result = self._times(result, self.expand(factor))
            return result
        if isinstance(expr, Pow) and expr.base != E:
            if expr.exp.is_Rational:
                return self._power(expr.base, expr.exp)
            return self._exp(self._times(self.expand(expr.exp), self._log(expr.base)))
        if isinstance(expr, (Max, Min)):
            return self._extreme(expr)
        function = {exp: self._exp_of, log: self._log, sin: self._wave, cos: self._wave, Abs: self._abs,
                    sign_function: self._sign, atan: self._atan, asinh: self._asinh, erf: self._erf,
                    erfi: self._erf}.get(expr.func)
        if function is None:
            raise Undecided(Reason.UNDECIDED)
        return function(expr if function in (self._wave, self._erf) else expr.args[0])

    def _variable(self) -> _Series:
        point = self.at.point
        if point in (oo, -oo):
            return _Series(((_Monomial(power=Integer(1)), Integer(1 if point == oo else -1)),))
        step = _Series(((_Monomial(power=Integer(-1)), Integer(1 if self.at.side == "+" else -1)),))
        return self._plus(self._constant(point), step)

    def _power(self, base: Expr, exponent: Rational) -> _Series:
        if abs(exponent) > MAX_EXPONENT:
            raise Undecided(Reason.TOO_LARGE)
        a = self.expand(base)
        if exponent.is_Integer and exponent > 0:
            result, square, left = None, a, int(exponent)
            while left:
                if left & 1:
                    result = square if result is None else self._times(result, square)
                left >>= 1
                if left:
                    square = self._times(square, square)
            return result
        if exponent > 0 and self._cleaned(a) == _Series():
            return _Series()
        monomial, coefficient, small = self.leading(a)
        if not exponent.is_Integer:
            self._off_the_cut(base, coefficient)
        factor = self._taylor([binomial(exponent, j) for j in range(self.order)], small)
        return self._times(factor, _Series(((monomial.to(exponent), coefficient**exponent),)))

    def _off_the_cut(self, base: Expr, coefficient: Expr) -> None:
        """Roots and logarithms are analytic near c*m*(1 + e): c is not on the negative axis, or the base is
        real and stays on it."""
        if coefficient.free_symbols:
            if self.at.principal:
                raise Undecided(Reason.UNDECIDED)
            self.assumed.positive[coefficient] = None
            return
        if coefficient.has(I):
            imaginary = coefficient.as_real_imag()[1]
            if self.at.principal and sign(imaginary):
                return
            raise Undecided(Reason.UNDECIDED)
        if sign(coefficient) < 0:
            if not self.at.principal:
                raise Undecided(Reason.DOMAIN)
            self._require_real(base)

    def _exp_of(self, argument: Expr) -> _Series:
        return self._exp(self.expand(argument))

    def _exp(self, a: _Series) -> _Series:
        large, constant, small = self._split(a)
        fast, power = [], Integer(0)
        if large.terms:
            monomial, coefficient = large.terms[0]
            if coefficient.free_symbols and self._decays(coefficient) and not monomial.fast and monomial.power > 0:
                return _Series((), _Monomial(power=Integer(-FASTER)))
        for monomial, coefficient in large.terms:
            if monomial.fast or monomial.power > 0 and monomial.logs:
                raise Undecided(Reason.UNDECIDED)
            if monomial.power > 0:
                fast.append((monomial.power, coefficient))
            elif monomial.logs == 1 and coefficient.is_Rational:
                power += coefficient
            else:
                raise Undecided(Reason.UNDECIDED)
        factor = _Series(((_Monomial(tuple(fast), power), exp(constant)),))
        return self._times(factor, self._taylor([1 / factorial(j) for j in range(self.order)], small))

    def _decays(self, coefficient: Expr) -> bool:
        """Is the real part negative, by one of the stated conditions?"""
        return any((ratio := -coefficient / known).is_Rational and ratio > 0 for known in self.at.decaying)

    def _wave(self, expr: Expr) -> _Series:
        argument = expr.args[0]
        a = self._cleaned(self.expand(argument), above=_ONE)
        if self._is_large(a) or a.rest is not None and _compare(a.rest, _ONE) >= 0:
            self._require_real(argument)
            return _Series((), _ONE)
        large, constant, small = self._split(a)
        cycle = [sin(constant), cos(constant), -sin(constant), -cos(constant)]
        start = 0 if isinstance(expr, sin) else 1
        return self._taylor([cycle[(start + j) % 4] / factorial(j) for j in range(self.order)], small)

    def _log(self, argument: Expr) -> _Series:
        monomial, coefficient, small = self.leading(self.expand(argument))
        self._off_the_cut(argument, coefficient)
        if monomial.logs:
            raise Undecided(Reason.UNDECIDED)
        parts = [(_Monomial(power=p), c) for p, c in monomial.fast] + [(_Monomial(logs=1), monomial.power)]
        parts = [term for term in (*parts, (_ONE, log(coefficient))) if term[1] != 0]
        taylor = [Integer(0), *((-1) ** (j + 1) * Rational(1, j) for j in range(1, self.order))]
        return self._plus(self._collected(parts, []), self._taylor(taylor, small))

    def _direction(self, a: _Series) -> int:
        """Sign of a real expansion near the point."""
        return sign(self.leading(a)[1])

    def _abs(self, argument: Expr) -> _Series:
        self._require_real(argument)
        a = self._cleaned(self.expand(argument))
        return a if not a.terms else self._scaled(a, Integer(self._direction(a)))

    def _sign(self, argument: Expr) -> _Series:
        self._require_real(argument)
        a = self._cleaned(self.expand(argument))
        return self._constant(Integer(0 if a == _Series() else self._direction(a)))

    def _extreme(self, expr: Expr) -> _Series:
        self._require_real(expr)
        best, *others = map(self.expand, expr.args)
        for other in others:
            difference = self._cleaned(self._plus(other, self._scaled(best, Integer(-1))))
            if difference != _Series() and (self._direction(difference) > 0) == isinstance(expr, Max):
                best = other
        return best

    def _atan(self, argument: Expr) -> _Series:
        self._require_real(argument)
        a = self._cleaned(self.expand(argument), above=_ONE)
        if self._is_large(a):  # atan(u) = +-pi/2 - atan(1/u)
            monomial, coefficient, small = self.leading(a)
            geometric = self._taylor([Integer((-1) ** j) for j in range(self.order)], small)
            inverse = self._times(geometric, _Series(((monomial.to(Integer(-1)), 1 / coefficient),)))
            return self._plus(self._constant(sign(coefficient) * pi / 2),
                              self._scaled(self._small_atan(inverse), Integer(-1)))
        _large, constant, small = self._split(a)
        if constant == 0:
            return self._small_atan(small)
        # atan(c + e) = atan(c) + atan(e / (1 + c^2 + c*e))
        below = self._plus(self._constant(1 + constant**2), self._scaled(small, constant))
        _, coefficient, tail = self.leading(below)
        quotient = self._times(self._scaled(small, 1 / coefficient),
                               self._taylor([Integer((-1) ** j) for j in range(self.order)], tail))
        return self._plus(self._constant(atan(constant)), self._small_atan(quotient))

    def _small_atan(self, small: _Series) -> _Series:
        return self._taylor([Integer(0) if j % 2 == 0 else Rational((-1) ** (j // 2), j) for j in range(self.order)],
                            small)

    def _asinh(self, argument: Expr) -> _Series:
        """log(u + sqrt(u^2 + 1)); for u -> -oo as an odd function, so that nothing cancels."""
        self._require_real(argument)
        a = self._cleaned(self.expand(argument), above=_ONE)
        if self._is_large(a) and self._direction(a) < 0:
            return self._scaled(self._log(-argument + sqrt(argument**2 + 1)), Integer(-1))
        return self._log(argument + sqrt(argument**2 + 1))

    def _erf(self, expr: Expr) -> _Series:
        argument = expr.args[0]
        a = self._cleaned(self.expand(argument), above=_ONE)
        if self._is_large(a):
            monomial = a.terms[0][0]
            if isinstance(expr, erfi) or not monomial.fast and monomial.power <= 0:
                raise Undecided(Reason.UNDECIDED)
            self._require_real(argument)
            # |erf(u) - 1| <= exp(-u^2) for u > 0
            return self._plus(self._constant(Integer(self._direction(a))),
                              _Series((), _Monomial(power=Integer(-FASTER))))
        _large, constant, small = self._split(a)
        place = Dummy()
        derivative, coefficients = expr.func(place), []
        for j in range(self.order):
            coefficients.append(derivative.xreplace({place: constant}) / factorial(j))
            derivative = derivative.diff(place)
        return self._taylor(coefficients, small)

    # -- conclusions ----------------------------------------------------------------------------------

    def _require_real(self, expr: Expr) -> None:
        """Real near the point, for real values of the parameters."""
        if expr.has(I) or not real_constants(expr, self.at.variable):
            raise Undecided(Reason.UNDECIDED)
        self.assumed.real.update(dict.fromkeys(
            sorted(expr.free_symbols - {self.at.variable, *self.at.real}, key=str)))
        if self.at.principal and any(has_cut(item) and self.at.variable in item.free_symbols
                                     for item in preorder_traversal(expr)):
            strict = Approach(self.at.variable, self.at.point, self.at.side, real=self.at.real)
            other = _Expansion(strict, self.order)
            other.expand(definitions(expr))
            if other.assumed.positive:
                raise Undecided(Reason.UNDECIDED)

    def limit(self, expr: Expr) -> OneSided:
        a = self._cleaned(self.expand(expr), above=_ONE)
        if self._is_large(a):
            real = not self.at.principal and not expr.has(I) and real_constants(expr, self.at.variable)
            return OneSided(a.terms[0][1], True, self.assumed, real)
        if a.rest is not None and _compare(a.rest, _ONE) >= 0:
            raise _Unresolved
        value = a.terms[0][1] if a.terms and a.terms[0][0] == _ONE else Integer(0)
        return OneSided(value, False, self.assumed)


def has_cut(item: Expr) -> bool:
    """A function that is not analytic, or not real, for every real argument (only this node, not its parts)."""
    return isinstance(item, (log, asin, acos)) or isinstance(item, Pow) and item.base != E and not item.exp.is_Integer


def real_constants(expr: Expr, variable: Symbol) -> bool:
    """No root or logarithm of a negative number among the parts of ``expr`` without the variable."""
    for item in preorder_traversal(expr):
        if variable in item.free_symbols or not has_cut(item):
            continue
        inside = 1 - item.args[0] ** 2 if isinstance(item, (asin, acos)) else item.args[0]
        try:
            if inside.free_symbols or sign(inside) < 0:
                return False
        except Undecided:
            return False
    return True


# ---------------------------------------------------------------------------
# Oscillation
# ---------------------------------------------------------------------------


def oscillating_angle(expr: Expr, approach: Approach) -> tuple[Expr, dict[Expr, int]] | None:
    """(u, {argument: n}): every sine and cosine that has no limit is one of n*u, u real and infinite."""
    arguments: dict[Expr, _Series] = {}
    expansion = _Expansion(approach, ORDERS[0])
    for item in preorder_traversal(expr):
        if isinstance(item, (sin, cos)) and approach.variable in item.free_symbols:
            argument = item.args[0]
            try:
                a = expansion._cleaned(expansion.expand(argument), above=_ONE)
                if expansion._is_large(a):
                    expansion._require_real(argument)
                    arguments[argument] = a
            except _Unresolved:
                raise Undecided(Reason.UNDECIDED) from None
    if not arguments or expansion.assumed.real or expansion.assumed.nonzero or expansion.assumed.positive:
        return None
    first = next(iter(arguments))
    ratios = {}
    for argument, a in arguments.items():
        ratio = a.terms[0][1] / arguments[first].terms[0][1]
        if not ratio.is_Rational or not certainly(argument - ratio * first, Zero.ZERO):
            return None
        ratios[argument] = ratio
    unit = Rational(gcd(*(int(r.p) for r in ratios.values())), lcm(*(int(r.q) for r in ratios.values())))
    return unit * first, {argument: int(ratio / unit) for argument, ratio in ratios.items()}


def at_angle(expr: Expr, multiples: dict[Expr, int], angle: Expr) -> Expr:
    """``expr`` at the points where u = angle + 2*pi*k. There are such points arbitrarily far out, because
    u is continuous and unbounded."""
    return expr.xreplace({f(argument): f(n * angle) for argument, n in multiples.items() for f in (sin, cos)})
