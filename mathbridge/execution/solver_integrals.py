"""Integrals whose answer states when it holds (Task 02C-5 remediation).

SymPy's results for integrals with parameters need care:

- They are ``Piecewise``; ``simplify`` rewrites the conditions (even into wrong ones, ``a >= 0`` for
  "otherwise"). Here only the branch values are simplified, never the conditions.
- They may be given without conditions although the integral diverges for some parameters
  (``1/(x - a)`` on [0, 1]). Denominators that can vanish on the path are reported in ``conditions``.
- They can be wrong (``1/(a + cos(x))`` on [0, 2*pi] gives 0). A value on a finite interval is
  compared with quadrature at sample parameters; a value that fails is not returned.

Only integration variables are real. Parameters are finite complex numbers unless a condition says
otherwise. The numeric comparison is a safeguard, not a proof; it is skipped where quadrature is
not reliable, and branch cuts between the samples are not examined.

``status`` (see ``solver_jobs``): solved, conditional, no_closed_form, divergent, undefined.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sympy import (
    Abs, AccumBounds, And, Dummy, Eq, Expr, FiniteSet, Float, I, Integral, Interval, N, Ne, Piecewise, Poly, Pow,
    Rational, S, Symbol, cos, cosh, cot, coth, csc, csch, limit, nan, oo, piecewise_fold, re, sec, sech, simplify,
    sin, sinh, solve, solveset, tan, tanh, zoo, log,
)
from sympy.core.relational import Relational
from sympy.polys.polyerrors import BasePolynomialError

from mathbridge.execution.exact_check import PathCondition
from mathbridge.execution.solver_errors import UnsupportedProblemError
from mathbridge.parser.builder import DomainRestriction
from mathbridge.solver.basic_solver import match_exp_cancellation, safe_real_integrate

Branch = tuple[Expr, object]  # (value, condition)
Limits = tuple[Symbol, Expr, Expr]
MAX_BRANCHES = 8
MAX_EXCEPTIONS = 4
_POLES = {tan: cos, sec: cos, cot: sin, csc: sin, tanh: cosh, sech: cosh, coth: sinh, csch: sinh}


@dataclass
class IntegralResult:
    status: str
    value: Expr
    conditions: list[str | DomainRestriction | PathCondition] = field(default_factory=list)  # shown with ``str``


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------


def _finite_parameters(condition):
    """Decide comparisons of a finite expression with +-oo (``a > -oo``); keep everything else."""

    def decide(relation):
        for side, other in ((relation.lhs, relation.rhs), (relation.rhs, relation.lhs)):
            if side in (oo, -oo) and not other.has(oo, -oo, nan, zoo):
                return relation.func(*(arg if arg == side else S.Zero for arg in relation.args))
        return relation

    if condition in (True, False):
        return S.true if condition else S.false
    return condition.replace(lambda item: isinstance(item, Relational), decide)


def _branches(value: Expr) -> list[Branch]:
    if value.has(Piecewise) and not isinstance(value, Piecewise):
        value = piecewise_fold(value)
    if not isinstance(value, Piecewise):
        return [(value, S.true)]
    found = []
    for branch, condition in value.args:
        condition = _finite_parameters(condition)
        if condition != S.false:
            found.append((branch, condition))
        if condition == S.true:
            break
    return found


def _kind(value: Expr) -> str:
    if value.has(Integral):
        return "integral"
    if value.has(nan, zoo, AccumBounds):
        return "undefined"
    return "infinite" if value.has(oo, -oo) else "finite"


def _simplified(value: Expr) -> Expr:
    return simplify(value) if _kind(value) == "finite" and not value.has(Piecewise) else value


def _join(branches: list[Branch], otherwise: Expr | None) -> Expr:
    """One expression; ``otherwise`` covers what no branch covers."""
    merged: list[Branch] = []
    seen = set()
    for value, condition in branches:
        if condition in seen:  # unreachable
            continue
        seen.add(condition)
        if merged and merged[-1][0] == value and condition == S.true:
            merged[-1] = (value, condition)
        else:
            merged.append((value, condition))
    if merged[-1][1] != S.true and otherwise is not None:
        merged.append((otherwise, S.true))
    if merged[0][1] == S.true:
        return merged[0][0]
    return Piecewise(*merged, evaluate=False)


def _parameter_denominators(
    branches: list[Branch], variables: set[Symbol], logarithms: bool = True
) -> list[DomainRestriction]:
    """``a != 0`` for an unconditional value such as log(a)/a."""
    if len(branches) != 1:
        return []
    value = branches[0][0]
    bases = {p.base for p in value.atoms(Pow) if p.exp.is_negative}
    if logarithms:
        bases |= {f.args[0] for f in value.atoms(log)}
    bases = {b for b in bases if b.free_symbols and not b.free_symbols & variables}
    return [DomainRestriction(base) for base in sorted(bases, key=str)]


def _measure_zero_exception(condition, variables: set[Symbol]) -> bool:
    """``y != 0`` (a polynomial condition on a later integration variable) excludes no area."""
    parts = condition.args if isinstance(condition, And) else (condition,)
    return all(
        isinstance(p, Ne) and (p.lhs - p.rhs).free_symbols & variables
        and (p.lhs - p.rhs).is_polynomial(*variables) for p in parts
    )


# ---------------------------------------------------------------------------
# Singularities on the path of integration
# ---------------------------------------------------------------------------


def _range(expr: Expr, boxes: dict[Symbol, tuple[Expr, Expr]]) -> tuple[Expr, Expr] | None:
    """Real interval that contains ``expr`` for all variables in their boxes (None: unknown)."""
    if not expr.free_symbols <= set(boxes):
        return None
    try:
        value = expr.subs({v: low if low == high else AccumBounds(low, high) for v, (low, high) in boxes.items()})
    except (ValueError, TypeError, NotImplementedError):
        return None
    if isinstance(value, AccumBounds):
        return value.min, value.max
    return (value, value) if value.is_number and value.is_extended_real else None


def _never_zero(base: Expr, boxes) -> bool:
    """Proof (by interval arithmetic) that ``base`` has no zero inside the region."""
    interval = _range(base, boxes)
    if interval is None:
        return False
    low, high = interval
    if (low > 0) == True or (high < 0) == True:  # noqa: E712 - SymPy booleans
        return True
    if low == 0 or high == 0:  # x + y on [0, 1]^2: only a corner, if linear in two or more variables
        try:
            return len(base.free_symbols) > 1 and Poly(base, *base.free_symbols).total_degree() == 1
        except BasePolynomialError:
            return False
    return False


def _singular_factors(expr: Expr, variable: Symbol) -> list[tuple[Expr, Expr]]:
    """(base, exponent) of every factor that may be non-integrable where ``base`` is zero."""
    found = {
        (p.base, p.exp) for p in expr.atoms(Pow)
        if p.base.has(variable) and not (p.exp.is_number and p.exp.is_real and p.exp > -1)
    }
    for function, zero in _POLES.items():
        found |= {(zero(f.args[0]), S.NegativeOne) for f in expr.atoms(function) if f.has(variable)}
    return sorted(found, key=str)


def _integrable_at(expr: Expr, variable: Symbol, point: Expr, sides: str) -> bool:
    for side in sides:
        if limit(expr, variable, point, dir=side).is_finite:
            continue
        if limit((variable - point) * expr, variable, point, dir=side) != 0:
            return False
    return True


def _path_problems(
    expr: Expr, limits: Limits, boxes, back: dict[Symbol, Symbol]
) -> tuple[str, list[tuple[Expr, str | PathCondition]]]:
    """("ok" | "divergent" | "unknown", [(base, condition), ...]) for one integration step.
    ``back``: from the internal real variables to those of the input."""
    variable, lower, upper = limits
    conditions = []
    # Only the text is put in order; the integral keeps its orientation.
    first, last = (upper, lower) if (lower - upper).is_extended_positive else (lower, upper)
    path = [item.xreplace(back) for item in (variable, first, last)]
    parametric_path = (lower.free_symbols | upper.free_symbols) - set(boxes)
    for base, exponent in _singular_factors(expr, variable):
        if parametric_path or base.free_symbols - set(boxes):
            conditions.append((base, PathCondition(base.xreplace(back), *path)))
            continue
        if _never_zero(base, boxes):
            continue
        if base.free_symbols != {variable} or lower.free_symbols or upper.free_symbols:
            return "unknown", []
        low, high = (lower, upper) if (lower <= upper) == True else (upper, lower)  # noqa: E712
        zeros = solveset(base, variable, Interval(low, high))
        if zeros == S.EmptySet:
            continue
        if not isinstance(zeros, FiniteSet):
            if exponent.free_symbols or expr.free_symbols != {variable}:
                return "unknown", []
            continue  # left to SymPy and the numeric comparison
        if exponent.free_symbols:
            shown = (base**exponent).xreplace(back)
            conditions.append((base, f"{shown} is integrable for {path[1]} <= {path[0]} <= {path[2]}"))
            continue
        for zero in zeros:
            sides = "+" if zero == low else "-" if zero == high else "+-"
            if not _integrable_at(expr, variable, zero, sides):
                return "divergent", []
    return "ok", conditions


# ---------------------------------------------------------------------------
# Numeric comparison
# ---------------------------------------------------------------------------


def _quadrature(integral: Integral) -> tuple[Expr, Expr] | None:
    """(value, relative tolerance) of a one-dimensional integral if two precisions agree, else None."""
    low, high = N(integral, 15), N(integral, 30)
    if any(v.has(Integral, nan, oo, -oo, zoo) or not v.is_number for v in (low, high)):
        return None
    # At a kink, as in |x|, SymPy marks the few digits that it reached in the precision of the result.
    bits = min((number._prec for number in low.atoms(Float)), default=53)
    tolerance = max(Float("1e-6"), Float(2) ** (4 - bits))
    if tolerance > Float("1e-2") or abs(low - high) > tolerance * abs(high) + Float("1e-25"):
        return None
    return low, tolerance


def _samples(symbols: list[Symbol], boxes, condition, earlier: list):
    """(is_real, assignment): parameters at a few values, outer variables inside their range.
    Exceptional values (``a = 0`` where an earlier branch says ``a != 0``) are used too: only they
    select a branch such as "otherwise"."""
    first = None
    for factor in (S.One, S(3), -S.One, 1 + I * Rational(2, 3)):
        values = {}
        for index, symbol in enumerate(symbols):
            if symbol in boxes:
                low, high = boxes[symbol]
                if high == oo:
                    values[symbol] = (0 if low == -oo else low) + Rational(17, 10)
                else:
                    values[symbol] = high - Rational(17, 10) if low == -oo else low + (high - low) * Rational(37, 100)
            else:
                values[symbol] = factor * (Rational(17, 10) + index * Rational(3, 5))
        first = first or values
        yield factor.is_real, values
    exceptions = condition.atoms(Eq).union(*(c.atoms(Ne) for c in earlier))
    for relation in sorted(exceptions, key=str)[:MAX_EXCEPTIONS]:
        difference = relation.lhs - relation.rhs
        for symbol in sorted(difference.free_symbols & set(symbols), key=str)[:1]:
            others = {s: v for s, v in first.items() if s != symbol}
            for value in solve(difference.subs(others), symbol):
                yield bool(value.is_real), {**others, symbol: value}


def _compare(expr: Expr, limits: Limits, branch: Branch, earlier: list, bases: list[Expr], boxes) -> str:
    """"ok" (also if nothing could be compared), "real" (fails for complex parameters) or "wrong"."""
    variable, lower, upper = limits
    value, condition = branch
    if lower.has(oo, -oo) or upper.has(oo, -oo):
        return "ok"
    symbols = sorted((expr.free_symbols | value.free_symbols | lower.free_symbols | upper.free_symbols) - {variable}, key=str)
    for is_real, values in _samples(symbols, boxes, condition, earlier):
        try:
            if condition.subs(values) != S.true or any(c.subs(values) != S.false for c in earlier):
                continue  # another branch applies here
            low, high = lower.subs(values), upper.subs(values)
            if not (low.is_real and high.is_real):
                continue
            path = Interval(min(low, high), max(low, high))
            if is_real and any(solveset(b.subs(values), variable, path) != S.EmptySet for b in bases):
                continue
            exact = N(value.subs(values), 15)
            quadrature = _quadrature(Integral(expr.subs(values), (variable, low, high)))
        except (TypeError, ValueError, NotImplementedError):  # e.g. Min/Max of a complex sample
            continue
        if quadrature is None or not exact.is_number or exact.has(nan, zoo, oo, -oo):
            continue
        numeric, tolerance = quadrature
        if abs(exact - numeric) > tolerance * max(1, abs(numeric)):
            return "wrong" if is_real else "real"
        if not symbols:
            break
    return "ok"


# ---------------------------------------------------------------------------
# One integration step and the public functions
# ---------------------------------------------------------------------------


def _step(expr: Expr, limits: Limits, boxes, conditions: list, back) -> list[Branch]:
    """Branches of one definite integral. Branches that are not trusted become integrals."""
    variable, lower, upper = limits
    unevaluated = Integral(expr, limits)
    parameters = expr.free_symbols - set(boxes)
    if expr.has(Abs) and parameters:  # safe_real_integrate uses |.| of real numbers
        conditions.append(f"{', '.join(sorted(map(str, parameters)))} real")
    raw = _branches(safe_real_integrate(expr, limits))
    if any(_kind(value) == "finite" for value, _ in raw):
        state, problems = _path_problems(expr, limits, boxes, back)
        if state == "divergent":
            return [(nan, S.true)]
        if state == "unknown":
            raise UnsupportedProblemError("A singularity in the region could not be excluded")
    else:
        problems = []

    result: list[Branch] = []
    resolved = False
    for position, (value, condition) in enumerate(raw):
        zero_powers = [p for p in value.atoms(Pow) if p.base == 0]
        if _kind(value) != "finite":
            result.append((value, condition))
            continue
        checked = [(value, condition)]
        if zero_powers:  # 0^(a + 1): zero for re(a + 1) > 0; otherwise the integral is left as it is
            resolved = True
            positive = And(condition, *(re(p.exp) > 0 for p in zero_powers))
            checked = [(value.xreplace({p: S.Zero for p in zero_powers}), positive), (unevaluated, condition)]
        verdict = _compare(expr, limits, checked[0], [c for _, c in raw[:position]], [base for base, _ in problems], boxes)
        if verdict == "wrong":
            checked = [(unevaluated, condition)]
        elif verdict == "real":
            conditions.append(f"{', '.join(sorted(map(str, parameters)))} real")
        result.extend((_simplified(v), c) for v, c in checked)
    if not resolved:  # after 0^(a + 1) the branch condition already says when it converges
        conditions.extend(condition for _, condition in problems)
    return result


def _status(branches: list[Branch], conditions: list) -> str:
    kinds = {_kind(value) for value, _ in branches}
    if "finite" in kinds:
        covered = kinds == {"finite"} and branches[-1][1] == S.true
        return "solved" if covered and not conditions else "conditional"
    if "integral" in kinds:
        return "no_closed_form"
    return "divergent" if kinds == {"infinite"} else "undefined"


def _next_expressions(branches: list[Branch], remaining: set[Symbol]) -> list[Branch]:
    """Branches to integrate further; conditions must not involve the remaining variables."""
    for position, (value, condition) in enumerate(branches):
        if condition != S.true and condition.free_symbols & remaining:
            if _measure_zero_exception(condition, remaining):
                return [*branches[:position], (value, S.true)]
            raise UnsupportedProblemError("A case distinction depends on an outer variable")
    return branches


def definite(expr: Expr, limits: list[Limits]) -> IntegralResult:
    """Iterated definite integral, ``limits[0]`` innermost, in exactly this order."""
    original = Integral(expr, *limits)
    real = {variable: Dummy(variable.name, real=True) for variable, _, _ in limits}
    back = {dummy: variable for variable, dummy in real.items()}
    steps = [(real[v], low.xreplace(real), high.xreplace(real)) for v, low, high in limits]
    boxes: dict[Symbol, tuple[Expr, Expr]] = {}
    for variable, low, high in reversed(steps):
        ends = [_range(low, boxes), _range(high, boxes)]
        if None not in ends:
            values = [end for pair in ends for end in pair]
            boxes[variable] = (min(values), max(values))
        else:  # bounds with parameters: a real variable without a known range
            boxes[variable] = (-oo, oo)

    conditions: list[str | DomainRestriction | PathCondition] = []
    branches: list[Branch] = [(expr.xreplace(real), S.true)]
    for position, step in enumerate(steps):
        remaining = {variable for variable, _, _ in steps[position:]}
        # Only this step's variable and the outer ones still occur.
        ranges = {v: box for v, box in boxes.items() if v in remaining}
        following: list[Branch] = []
        for value, condition in _next_expressions(branches, remaining):
            following.extend(
                (inner, And(condition, inner_condition))
                for inner, inner_condition in _step(value, step, ranges, conditions, back)
            )
        branches = following
        if position + 1 < len(steps):
            kinds = {_kind(value) for value, _ in branches}
            if "integral" in kinds or len(branches) > MAX_BRANCHES or (len(branches) > 1 and kinds != {"finite"}):
                return IntegralResult("no_closed_form", original)
            if kinds != {"finite"}:
                raise UnsupportedProblemError("An inner integral diverges")

    unresolved = {"integral", "undefined"} if len(branches) > 1 else {"integral"}
    branches = [(original if _kind(v) in unresolved else v.xreplace(back), c.xreplace(back)) for v, c in branches]
    # Path conditions already cover logarithms such as log(1 - a) - log(-a).
    conditions.extend(_parameter_denominators(branches, set(), logarithms=not conditions))
    status = _status(branches, conditions)
    if status == "no_closed_form":
        return IntegralResult(status, original)
    shown = list({str(item): item for item in conditions}.values()) if status == "conditional" else []
    return IntegralResult(status, _join(branches, original), shown)


def indefinite(expr: Expr, variables: tuple[Symbol, ...]) -> IntegralResult:
    """Antiderivative, integrating over ``variables`` in order (constants omitted)."""
    parameters = expr.free_symbols - set(variables)
    conditions = [f"{', '.join(sorted(map(str, parameters)))} real"] if expr.has(Abs) and parameters else []
    branches: list[Branch] = [(expr, S.true)]
    for position, variable in enumerate(variables):
        remaining = set(variables[position:])
        following: list[Branch] = []
        for value, condition in branches:
            result = safe_real_integrate(value, variable)
            if result.has(Integral):
                matched = match_exp_cancellation(value, variable)
                result = result if matched is None else matched[2]
            if isinstance(result, Piecewise) and any(c.has(variable) for _, c in result.args):
                pieces = [(result, S.true)]  # cases of the variable itself, as for |x|: one function
            else:
                pieces = _branches(result)
            following.extend((_simplified(v), And(condition, c)) for v, c in pieces)
        branches = following
        later = remaining - {variable}
        for index, (value, condition) in enumerate(branches):
            if condition != S.true and condition.free_symbols & later:
                if not _measure_zero_exception(condition, later):
                    raise UnsupportedProblemError("A case distinction depends on another variable")
                conditions.extend(DomainRestriction(p.lhs - p.rhs) for p in sorted(condition.atoms(Ne), key=str))
                branches = [*branches[:index], (value, S.true)]
                break
        if len(branches) > MAX_BRANCHES:
            raise UnsupportedProblemError("Too many cases")
    conditions.extend(_parameter_denominators(branches, set(variables)))
    value = _join(branches, None)
    if value.has(Integral):
        return IntegralResult("no_closed_form", value)
    status = _status(branches, [])
    return IntegralResult("conditional" if status == "solved" and conditions else status, value, conditions)
