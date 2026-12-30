"""Conservative exact zero test (Task 03A-2).

``exact_zero(expr)`` answers one of

    ZERO                  zero wherever the expression is defined (and it is defined somewhere)
    NONZERO               a constant that is not zero
    NOT_IDENTICALLY_ZERO  has symbols and is not the zero function; it may still vanish at points
    UNDECIDED             anything else, with a reason

``simplify``, ``equals`` and random or floating-point sampling are not used. ZERO comes only from
exact arithmetic: the expression becomes a rational function over Q in independent generators
(symbols, pi, exp(t), log(u), radicals, ...) and is reduced with identities that hold on the
principal branch for all complex values:

    (b^(1/n))^n = b,  (-1)^(1/n) = exp(i*pi/n),  (m*n)^r = m^r * n^r only for positive integers,
    exp(s + t) = exp(s)*exp(t),  b^(s + t) = b^s * b^t for b != 0,
    sin^2 + cos^2 = 1,  cosh^2 - sinh^2 = 1,  p(r) = 0 for a root r of p.

No symbol is assumed to be real: sqrt(x^2) - x is not zero. A formal result that is not zero proves
nothing if generators may be related, so "not zero" needs either plain symbols and at most one
algebraic number with a known irreducible polynomial (then the form is unique), or an interval
(outward rounding, 120 bits) that excludes zero, for symbols at one fixed rational point.
Everything that must not vanish (denominators, arguments of log, ...) must be shown to be nonzero
together at such a point; otherwise the result is UNDECIDED. 1/((x+1)^2 - x^2 - 2*x - 1) is nowhere
defined although SymPy does not notice.

Decimals: a SymPy ``Float`` does not tell whether it was typed exactly or rounded, so nothing is
converted to a fraction and the result is always UNDECIDED ("decimal").

The caller limits the time (``soft_deadline``); the size is limited here: the input including the
polynomials of ``CRootOf``, and every product, sum and power before it is computed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import comb, lcm, prod
from typing import Any, Iterable

from mpmath.ctx_iv import MPIntervalContext
from mpmath.libmp import to_rational
from sympy import (
    Abs, Add, CRootOf, E, Expr, Float, I, Integer, Mul, Poly, Pow, QQ, Rational, Symbol, acos, asin, asinh, atan, cos,
    cosh, cyclotomic_poly, erf, exp, factorint, isprime, log, pi, sin, sinh, tan, tanh,
)

MAX_UNITS = 2_000          # expression nodes + digits of numbers
MAX_EXPONENT = 64
MAX_GENERATORS = 16
MAX_ROOT_DEGREE = 64       # of the polynomial of one CRootOf
MAX_PRODUCT_TERMS = 50_000  # term products in one operation on polynomials
MAX_COEFFICIENT_BITS = 20_000
MAX_REDUCTION_STEPS = 10_000
MAX_FACTORED = 10**12      # larger integers under a root stay unfactored
INTERVAL_BITS = 120
_SAMPLE_FACTORS = (Rational(1), Rational(3), Rational(1, 7))
_FUNCTIONS = (exp, log, sin, cos, tan, sinh, cosh, tanh, asin, acos, atan, asinh, erf, Abs)
_BY_NAME = {"sin": sin, "cos": cos, "sinh": sinh, "cosh": cosh}
_PLAIN_ASSUMPTIONS = {"commutative", "complex", "finite", "real", "extended_real", "positive", "nonnegative", "nonzero"}


class Zero(Enum):
    ZERO = "zero"
    NONZERO = "nonzero"
    NOT_IDENTICALLY_ZERO = "not_identically_zero"
    UNDECIDED = "undecided"


@dataclass(frozen=True, slots=True)
class ZeroTest:
    outcome: Zero
    exact: bool = False      # by exact arithmetic (True) or by interval arithmetic (False)
    reason: str | None = None  # UNDECIDED only: "decimal", "too_large", "unsupported" or "undecided"


class _Unsupported(Exception):
    """No statement is possible; ``args[0]`` is the reason."""


def exact_zero(expr: Expr) -> ZeroTest:
    try:
        return _decide(expr)
    except _Unsupported as exc:
        return ZeroTest(Zero.UNDECIDED, reason=exc.args[0])
    except (ZeroDivisionError, RecursionError):
        return ZeroTest(Zero.UNDECIDED, reason="undecided")


def _decide(expr: Expr) -> ZeroTest:
    needed = _requirements(expr)
    if isinstance(expr, Rational):
        return ZeroTest(Zero.ZERO if expr == 0 else Zero.NONZERO, exact=True)
    symbols = sorted(expr.free_symbols, key=str)
    points = _points(symbols)
    if not _nonzero_together(needed, points):
        # Intervals do not cover CRootOf, and a determinant may vanish at the few points used. A base
        # that is exactly nonzero vanishes on a thin set only: it cannot spoil the point of the others.
        if not _nonzero_together([base for base in needed if not _exactly_nonzero(base)], points):
            raise _Unsupported("undecided")
    if not symbols and _excludes_zero(expr, {}):  # much cheaper than the normal form
        return ZeroTest(Zero.NONZERO)
    outcome = Zero.NOT_IDENTICALLY_ZERO if symbols else Zero.NONZERO
    form = _NormalForm(expr)
    if form.is_zero():
        return ZeroTest(Zero.ZERO, exact=True)
    if form.is_unique():
        return ZeroTest(outcome, exact=True)
    if any(_excludes_zero(expr, point) for point in points):
        return ZeroTest(outcome)
    raise _Unsupported("undecided")


def _nonzero_together(bases: list[Expr], points: list[dict[Symbol, Rational]]) -> bool:
    return not bases or any(all(_excludes_zero(base, point) for base in bases) for point in points)


def _exactly_nonzero(expr: Expr) -> bool:
    form = _NormalForm(expr)
    return form.is_unique() and not form.is_zero()


def enclosure(expr: Expr, box: dict[Symbol, tuple[Rational, Rational]]) -> tuple[Rational, Rational] | None:
    """Certain bounds of ``expr`` for all values of its symbols in ``box``; None if there are none.

    None also if ``expr`` may be undefined or not real somewhere in the box."""
    context = MPIntervalContext()
    context.prec = INTERVAL_BITS
    try:
        value, imaginary = _enclose(expr, box, context)
        if not imaginary.a == 0 == imaginary.b:
            return None
        return tuple(Rational(*map(int, to_rational(end))) for end in value._mpi_)
    except (_Unsupported, ArithmeticError, ValueError, TypeError, NotImplementedError, KeyError):
        return None


def requirements(expr: Expr) -> tuple[Expr, ...] | None:
    """What must not vanish for ``expr`` to be defined; None if ``expr`` is not supported."""
    try:
        return tuple(_requirements(expr))
    except _Unsupported:
        return None


def numerator_coefficients(expr: Expr, variables: Iterable[Symbol]) -> dict[tuple[int, ...], Expr] | None:
    """The numerator of ``expr`` as {exponents of ``variables``: coefficient}, {} if ``expr`` is zero.

    None if ``expr`` is not a rational function of the variables, or is too large. Coefficients
    may contain other symbols and algebraic numbers; they are not zero as polynomials."""
    variables = tuple(variables)
    try:
        _requirements(expr)
        form = _NormalForm(expr)
        if any(_inside(key).free_symbols & set(variables) for key in form.roots if key not in variables):
            return None
        return form.coefficients(variables)
    except (_Unsupported, ZeroDivisionError, RecursionError):
        return None


def _requirements(expr: Expr) -> list[Expr]:
    """Check type and size of the whole tree; return what must not be zero for it to be defined."""
    if not isinstance(expr, Expr):
        raise _Unsupported("unsupported")
    needed: dict[Expr, None] = {}
    units, stack, decimal = 0, [expr], False
    while stack:
        item = stack.pop()
        units += 1
        if isinstance(item, Rational):
            units += max(item.p.bit_length(), item.q.bit_length()) // 3
        if units > MAX_UNITS:
            raise _Unsupported("too_large")
        if isinstance(item, Float):
            decimal = True
        elif isinstance(item, Symbol):
            if not {name for name in item._assumptions_orig} <= _PLAIN_ASSUMPTIONS or not all(
                    item._assumptions_orig.values()):
                raise _Unsupported("unsupported")
        elif isinstance(item, Pow):
            if not (item.exp.is_Rational and item.exp > 0) and item.base != E:
                needed[item.base] = None
        elif isinstance(item, log):
            needed[item.args[0]] = None
        elif isinstance(item, (tan, tanh)):
            needed[(cos if isinstance(item, tan) else cosh)(item.args[0])] = None
        elif isinstance(item, atan):
            needed[1 + item.args[0] ** 2] = None
        elif not (item.is_Rational or item in (I, pi, E)
                  or isinstance(item, (Add, Mul, CRootOf, *_FUNCTIONS))):
            raise _Unsupported("unsupported")
        if isinstance(item, CRootOf):
            units += _root_units(item)
        else:
            stack.extend(item.args)
    if units > MAX_UNITS:
        raise _Unsupported("too_large")
    if decimal:
        raise _Unsupported("decimal")
    return [base for base in needed if not (base.is_Rational and base != 0)]


def _root_units(root: CRootOf) -> int:
    """Size of the polynomial behind a CRootOf, which does not show in the expression tree."""
    if root.poly.degree() > MAX_ROOT_DEGREE:
        raise _Unsupported("too_large")
    return sum(1 + max(c.p.bit_length(), c.q.bit_length()) // 3 for c in root.poly.all_coeffs())


# ---------------------------------------------------------------------------
# Exact normal form
# ---------------------------------------------------------------------------


def _inside(key: Any) -> Expr:
    if type(key) is not tuple:
        return key
    return key[1] ** key[2] if key[0] == "power" else key[1]


def _bits(polynomial: Any) -> int:
    return max((max(abs(int(c.numerator)), int(c.denominator)).bit_length() for c in polynomial.values()), default=1)


def _check_cost(terms: int, bits: int) -> None:
    if terms > MAX_PRODUCT_TERMS or bits > MAX_COEFFICIENT_BITS:
        raise _Unsupported("too_large")


def _times(a: Any, b: Any) -> Any:
    _check_cost(len(a.numer) * len(b.numer) + len(a.denom) * len(b.denom),
                max(_bits(a.numer), _bits(a.denom)) + max(_bits(b.numer), _bits(b.denom)))
    return a * b


def _plus(a: Any, b: Any) -> Any:
    if a and b:
        _check_cost(len(a.numer) * len(b.denom) + len(b.numer) * len(a.denom) + len(a.denom) * len(b.denom),
                    max(_bits(a.numer), _bits(a.denom)) + max(_bits(b.numer), _bits(b.denom)))
    return a + b


def _power(a: Any, exponent: int) -> Any:
    n = abs(exponent)
    for part in (a.numer, a.denom):
        # Terms of the result: at most the multinomial count and at most a dense polynomial.
        dense = prod(max(degree, 0) * n + 1 for degree in part.degrees())
        _check_cost(min(comb(len(part) + n - 1, n) if part else 1, dense), n * (_bits(part) + len(part).bit_length()))
    return a**exponent


class _NormalForm:
    """Rational function in generators. First pass: tree and generators, inner ones first; second
    pass: arithmetic in the fraction field; then the numerator is reduced, last generator first."""

    def __init__(self, expr: Expr) -> None:
        self.roots: dict[Any, int] = {}       # generator key -> n: the generator is key^(1/n)
        self.relations: dict[Any, Any] = {}   # generator key -> how its powers reduce
        self.tree = self._convert(expr)
        self.position = {key: index for index, key in enumerate(self.roots)}
        self.field = QQ.frac_field(*[f"g{i}" for i in range(max(1, len(self.roots)))]).field

    def _generator(self, key: Any, power: Rational = Rational(1), relation: Any = None) -> tuple:
        self.roots[key] = lcm(self.roots.get(key, 1), int(power.q))
        if len(self.roots) > MAX_GENERATORS or self.roots[key] > MAX_EXPONENT or abs(power) > MAX_EXPONENT:
            raise _Unsupported("too_large")
        if relation is not None:
            self.relations[key] = relation
        return ("generator", key, power)

    def _root(self, base: Expr, power: Rational) -> tuple:
        if base == 0:  # only in unevaluated powers; zero has no prime factors
            if power < 0:
                raise _Unsupported("undecided")
            return ("number", Integer(0))
        if base.is_Rational:
            factors = [self._generator(Integer(-1), power, ("cyclotomic",))] if base < 0 else []
            for number, sign in ((abs(base.p), 1), (base.q, -1)):
                primes = factorint(number) if number <= MAX_FACTORED else {number: 1}
                for prime, count in primes.items():
                    if prime != 1:
                        key = Integer(prime)
                        factors.append(self._generator(key, sign * count * power, ("base", ("number", key))))
            return ("mul", factors)
        inner = self._convert(base)  # registers the generators of the base first
        return self._generator(("root", base), power, ("base", inner))

    def _convert(self, item: Expr) -> tuple:
        if item.is_Rational:
            return ("number", item)
        if item is I:
            return self._generator(Integer(-1), Rational(1, 2), ("cyclotomic",))
        if isinstance(item, (Add, Mul)):
            return ("add" if isinstance(item, Add) else "mul", [self._convert(arg) for arg in item.args])
        if item is E:
            return self._generator(("exp", Integer(1)))
        if isinstance(item, exp):
            factors = []
            for term in Add.make_args(item.args[0]):
                number, rest = term.as_coeff_Mul(rational=True)
                if rest == I * pi:
                    factors.append(self._generator(Integer(-1), number, ("cyclotomic",)))
                else:
                    factors.append(self._generator(("exp", rest), number))
            return ("mul", factors)
        if isinstance(item, Pow) and item.exp.is_Rational:
            if not item.exp.is_Integer:
                return self._root(item.base, item.exp)
            if abs(item.exp) > MAX_EXPONENT:
                raise _Unsupported("too_large")
            return ("power", self._convert(item.base), int(item.exp))
        if isinstance(item, Pow):  # the base must not be zero, see _requirements
            factors = []
            for term in Add.make_args(item.exp):
                number, rest = term.as_coeff_Mul(rational=True)
                factors.append(self._convert(item.base**number) if rest == 1
                               else self._generator(("power", item.base, rest), number))
            return ("mul", factors)
        if isinstance(item, (sin, cos, tan, sinh, cosh, tanh)):
            circular = isinstance(item, (sin, cos, tan))
            u = item.args[0]
            even = self._generator(("cos" if circular else "cosh", u))
            if isinstance(item, (cos, cosh)):
                return even
            square = ("power", even, 2)
            rest = [("number", Integer(1)), ("mul", [("number", Integer(-1)), square])] if circular else [
                square, ("number", Integer(-1))]
            odd = self._generator(("sin" if circular else "sinh", u), relation=("square", ("add", rest)))
            return odd if isinstance(item, (sin, sinh)) else ("mul", [odd, ("power", even, -1)])
        if isinstance(item, CRootOf):
            return self._generator(item, relation=("polynomial", item.poly))
        return self._generator(item)  # symbol, pi or another function

    def _value(self, node: tuple) -> Any:
        kind = node[0]
        if kind == "number":
            return self.field(QQ(node[1].p, node[1].q))
        if kind == "generator":
            _, key, power = node
            return self.field.gens[self.position[key]] ** int(power * self.roots[key])
        if kind == "power":
            return _power(self._value(node[1]), node[2])
        result = self.field.zero if kind == "add" else self.field.one
        for part in node[1]:
            result = (_plus if kind == "add" else _times)(result, self._value(part))
        return result

    def _relation(self, key: Any) -> list | None:
        """[c0, ..., c(m-1)] with generator^m = c0 + c1*generator + ..."""
        relation, order, field = self.relations.get(key), self.roots[key], self.field
        if relation is None:
            return None
        if relation[0] == "cyclotomic":  # (-1)^(1/n) = exp(i*pi/n): primitive 2n-th root of unity
            coefficients = cyclotomic_poly(2 * order, polys=True).all_coeffs()
        elif relation[0] == "polynomial":
            coefficients = Poly(relation[1], domain=QQ).all_coeffs()
        elif relation[0] == "square":
            return [self._value(relation[1]), field.zero]
        else:  # also for order 1: an unevaluated sqrt(4) is the "generator" 2, not something unknown
            return [self._value(relation[1])] + [field.zero] * (order - 1)
        lead, *rest = [Rational(c) for c in coefficients]
        return [field(QQ((-c / lead).p, (-c / lead).q)) for c in reversed(rest)]

    def _numerator(self) -> Any:
        value = self._value(self.tree)
        for key in reversed(self.roots):
            relation = self._relation(key) if value else None
            if relation is not None:
                value = self._reduced(value.numer, self.position[key], relation)
        return value.numer

    def is_zero(self) -> bool:
        return not self._numerator()

    def is_unique(self) -> bool:
        """Is a reduced numerator that is not zero certainly another function than zero?

        Yes for symbols and at most one algebraic number whose relation is irreducible: roots of
        unity, p^(1/n) for a prime p (Eisenstein; not for 0, 1 or an unfactored number) and CRootOf."""
        others = [key for key in self.roots if not isinstance(key, Symbol)]
        if len(others) != 1:
            return not others
        kind, *data = self.relations.get(others[0], ("none",))
        if kind == "polynomial":
            return bool(data[0].is_irreducible)
        return kind == "cyclotomic" or (
            kind == "base" and isinstance(others[0], Integer) and others[0] <= MAX_FACTORED and isprime(others[0]))

    def coefficients(self, variables: tuple[Symbol, ...]) -> dict[tuple[int, ...], Expr]:
        found: dict[tuple[int, ...], Expr] = {}
        for monomial, number in self._numerator().terms():
            term = Rational(int(number.numerator), int(number.denominator))
            for key, exponent in zip(self.roots, monomial):
                if exponent and key not in variables:
                    term *= self._as_expr(key, Rational(exponent, self.roots[key]))
            place = tuple(monomial[self.position[v]] if v in self.position else 0 for v in variables)
            found[place] = found.get(place, Integer(0)) + term
        return found

    @staticmethod
    def _as_expr(key: Any, power: Rational) -> Expr:
        if type(key) is not tuple:
            return key**power
        kind, inner, *rest = key
        if kind == "power":
            return inner ** (rest[0] * power)
        if kind == "exp":
            return exp(inner * power)
        return (inner if kind == "root" else _BY_NAME[kind](inner)) ** power

    def _reduced(self, polynomial: Any, index: int, relation: list) -> Any:
        field, size = self.field, len(relation)
        by_power: dict[int, Any] = {}
        for monomial, coefficient in polynomial.terms():
            rest = monomial[:index] + (0,) + monomial[index + 1:]
            part = field(field.ring.term_new(rest, coefficient))
            by_power[monomial[index]] = by_power.get(monomial[index], field.zero) + part
        highest = max(by_power)
        if highest * size > MAX_REDUCTION_STEPS:
            raise _Unsupported("too_large")
        result = [field.zero] * size
        current = [field.one] + [field.zero] * (size - 1)  # generator^power, reduced
        for power in range(highest + 1):
            if power in by_power:
                result = [_plus(r, _times(by_power[power], c)) for r, c in zip(result, current)]
            top = current[-1]
            current = [_plus(low, _times(top, c)) for low, c in zip([field.zero, *current[:-1]], relation)]
        generator = field.gens[index]
        return sum((c * generator**power for power, c in enumerate(result)), field.zero)


# ---------------------------------------------------------------------------
# Interval arithmetic: complex numbers as (real interval, imaginary interval). A symbol stands for a
# rational number or for an interval (low, high).
# ---------------------------------------------------------------------------


def _points(symbols: list[Symbol]) -> list[dict[Symbol, Rational]]:
    """Fixed positive rational points: allowed for every accepted symbol (see _PLAIN_ASSUMPTIONS)."""
    if not symbols:
        return [{}]
    return [{s: factor * (Rational(17, 10) + Rational(3, 5) * i) for i, s in enumerate(symbols)}
            for factor in _SAMPLE_FACTORS]


def _excludes_zero(expr: Expr, point: dict[Symbol, Rational]) -> bool:
    """True only if the value at ``point`` is certainly defined and not zero."""
    context = MPIntervalContext()  # own context: no shared precision
    context.prec = INTERVAL_BITS
    try:
        return any(_apart(part) for part in _enclose(expr, point, context))
    except (_Unsupported, ArithmeticError, ValueError, TypeError, NotImplementedError):
        return False


def _apart(x: Any) -> bool:
    return bool(x.a > 0) or bool(x.b < 0)


def _finite(z: tuple) -> tuple:
    for part in z:
        if not (part.a > -part.ctx.inf and part.b < part.ctx.inf):  # also false for nan
            raise _Unsupported("undecided")
    return z


def _enclose(item: Expr, point: dict, c: Any) -> tuple:
    zero, one = c.mpf(0), c.mpf(1)

    def times(p: tuple, q: tuple) -> tuple:
        return p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]

    def inverse(p: tuple) -> tuple:
        if not (_apart(p[0]) or _apart(p[1])):
            raise _Unsupported("undecided")
        size = p[0] ** 2 + p[1] ** 2
        return p[0] / size, -p[1] / size

    def logarithm(p: tuple) -> tuple:
        if not (_apart(p[0]) or _apart(p[1])):
            raise _Unsupported("undecided")
        return c.log(p[0] ** 2 + p[1] ** 2) / 2, c.atan2(p[1], p[0])

    def exponential(p: tuple) -> tuple:
        size = c.exp(p[0])
        return (size, zero) if p[1].a == 0 == p[1].b else (size * c.cos(p[1]), size * c.sin(p[1]))

    def real(p: tuple) -> Any:
        if not p[1].a == 0 == p[1].b:
            raise _Unsupported("undecided")
        return p[0]

    def value(e: Expr) -> tuple:
        if e.is_Rational:
            return c.mpf(int(e.p)) / c.mpf(int(e.q)), zero
        if isinstance(e, Symbol):
            if type(point[e]) is tuple:
                low, high = (value(end)[0] for end in point[e])
                return c.mpf([low.a, high.b]), zero
            return value(point[e])
        if e is I:
            return zero, one
        if e is pi:
            return +c.pi, zero
        if e is E:
            return c.exp(one), zero
        if isinstance(e, Add):
            parts = [value(arg) for arg in e.args]
            return sum((p[0] for p in parts), zero), sum((p[1] for p in parts), zero)
        if isinstance(e, Mul):
            result = (one, zero)
            for arg in e.args:
                result = times(result, value(arg))
            return result
        if isinstance(e, exp):
            return exponential(_finite(value(e.args[0])))
        if isinstance(e, Pow):
            base = value(e.base)
            if e.exp.is_Integer:
                if abs(e.exp) > MAX_EXPONENT:
                    raise _Unsupported("too_large")
                result = (one, zero)
                for _ in range(abs(int(e.exp))):
                    result = times(result, base)
                return inverse(result) if e.exp < 0 else result
            return exponential(_finite(times(value(e.exp), logarithm(base))))
        if isinstance(e, log):
            return logarithm(value(e.args[0]))
        if isinstance(e, (sin, cos, tan, atan, Abs)):
            x = real(value(e.args[0]))
            if isinstance(e, atan):
                return c.atan2(x, one), zero
            if isinstance(e, Abs):
                return abs(x), zero
            if isinstance(e, tan):
                return times((c.sin(x), zero), inverse((c.cos(x), zero)))
            return (c.sin if isinstance(e, sin) else c.cos)(x), zero
        if isinstance(e, (sinh, cosh, tanh)):
            up = exponential(value(e.args[0]))
            down = inverse(up)
            odd, even = (up[0] - down[0], up[1] - down[1]), (up[0] + down[0], up[1] + down[1])
            if isinstance(e, tanh):
                return times(odd, inverse(even))
            return tuple(part / 2 for part in (odd if isinstance(e, sinh) else even))
        raise _Unsupported("unsupported")

    return _finite(value(item))
