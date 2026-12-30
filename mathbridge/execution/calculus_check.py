"""Independent check of antiderivatives and ODE solutions (Task 03A-5).

The answer is differentiated or substituted, and the residual is decided with ``exact_zero``. The
solver, ``checkodesol``, ``simplify`` and sample points are not used.

- Antiderivative F of f: F' - f vanishes, for every case of a ``Piecewise`` over parameters. Constants
  may differ from one interval between singularities to the next, so F need not be continuous.
- ODE: every function of the answer satisfies the equation as written, for all values of its
  constants, and all initial conditions. An initial point must be a point where the equation is
  defined and the function is analytic. Conditions at different points need a global solution:
  1/(1 - x) has the values 1 at 0 and -1 at 2, but no solution of y' = y^2 connects them.

A verified solution says nothing about other solutions (y' = sqrt(y), y(0) = 0 also has y = 0).
``certify_ode`` proves completeness for linear equations only. If all coefficients are entire and the
leading one never vanishes, the solutions form an affine space whose dimension is the order n: n
independent constants describe all of it, and n initial conditions at one point leave one solution.
The leading coefficient matters: x*y' = 2*y is also solved by x*|x|, which is not C1*x^2.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy

from sympy import (
    Add, Derivative, E, Eq, Expr, I, Integer, Mul, Ne, Piecewise, Pow, Symbol, cos, cosh, cot, coth, csc, csch,
    erf, exp, expand_mul, log, pi, preorder_traversal, sec, sech, sin, sinh, tan, tanh, true,
)

from mathbridge.execution.equation_check import Assignment, substituted
from mathbridge.execution.exact_check import (
    Conditions, Disproven, Undecided, certainly, decided, expect_zero, implied, same_value,
)
from mathbridge.execution.exact_zero import Zero, numerator_coefficients, requirements
from mathbridge.execution.matrix_check import determinant
from mathbridge.execution.verdict import Claim, Evidence, Method, Reason, Scope, Status, Verdict, inconclusive
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.commands import SafeCommand
from mathbridge.parser.ode import InitialCondition, SafeODE

_ENTIRE = (Add, Mul, Symbol, exp, sin, cos, sinh, cosh, erf)
_REAL = (*_ENTIRE, tan, tanh)  # real for real arguments

# Definitions, valid for all complex arguments.
QUOTIENTS = {
    sec: lambda u: 1 / cos(u), csc: lambda u: 1 / sin(u), cot: lambda u: cos(u) / sin(u),
    sech: lambda u: 1 / cosh(u), csch: lambda u: 1 / sinh(u), coth: lambda u: cosh(u) / sinh(u),
}
_EXPONENTIALS = {
    exp: lambda u: _exp(u),
    sin: lambda u: (_exp(I * u) - _exp(-I * u)) / (2 * I), cos: lambda u: (_exp(I * u) + _exp(-I * u)) / 2,
    tan: lambda u: (_exp(I * u) - _exp(-I * u)) / (I * (_exp(I * u) + _exp(-I * u))),
    sinh: lambda u: (_exp(u) - _exp(-u)) / 2, cosh: lambda u: (_exp(u) + _exp(-u)) / 2,
    tanh: lambda u: (_exp(u) - _exp(-u)) / (_exp(u) + _exp(-u)),
}


def _exp(u: Expr) -> Expr:
    """exp(u) with multiples of i*pi as radicals: sqrt(2) and exp(i*pi/4) would count as unrelated."""
    turns, rest = Integer(0), []
    for term in Add.make_args(expand_mul(u)):
        ratio = term / (I * pi)
        if ratio.is_Rational:
            turns += ratio
        else:
            rest.append(term)
    return (cos(pi * turns) + I * sin(pi * turns)) * exp(Add(*rest))


def rewritten(expr: Expr, rules: dict) -> Expr:
    for function, rule in rules.items():
        expr = expr.replace(function, rule)
    return expr


def expect_identity(residual: Expr) -> None:
    """``expect_zero``. Exponentials also relate sin(2*x) or cos(x + pi/4) to sin(x) and cos(x)."""
    try:
        expect_zero(residual)
    except Undecided:
        exponentials = rewritten(residual, _EXPONENTIALS)
        if exponentials == residual:
            raise
        expect_zero(exponentials)


def _supported(expr: Expr) -> None:
    """Raises for unknown functions, unevaluated integrals and oversized expressions."""
    if requirements(expr) is None:
        decided(expr)  # raises with the reason
        raise Undecided(Reason.UNDECIDED)


def _depends(item: DomainRestriction, variables: set[Symbol]) -> bool:
    """``a != 0 or re(x) > 0`` is a condition on x as well."""
    return bool(variables & (item.base.free_symbols | (item.exponent.free_symbols if item.exponent else set())))


def _about_parameters(known: tuple[DomainRestriction, ...], variables: set[Symbol]) -> tuple[DomainRestriction, ...]:
    return tuple(item for item in known if item.exponent is None and not _depends(item, variables))


def is_entire(expr: Expr, variables: set[Symbol], known: tuple[DomainRestriction, ...]) -> bool:
    """``known``: conditions on parameters. a^x is entire only for a != 0."""
    for item in preorder_traversal(expr):
        if not item.free_symbols & variables or isinstance(item, _ENTIRE):
            continue
        if not isinstance(item, Pow) or not (
                item.exp.is_Integer and item.exp >= 0
                or not item.base.free_symbols & variables and implied(item.base, known)):
            return False
    return True


def _holds_everywhere(
    restrictions: list[DomainRestriction], variables: set[Symbol], known: tuple[DomainRestriction, ...]
) -> bool:
    """No restriction excludes a value of the variables, given the conditions on parameters."""
    return all(not _depends(item, variables) or implied(item.base, known) for item in restrictions)


def _verdict(method: Method, conditions: Conditions, everywhere: bool) -> Verdict:
    return Verdict(Status.VERIFIED, method, Evidence.EXACT, assumptions=conditions.assumptions(),
                   proven=tuple(conditions.proven), scope=Scope.GLOBAL if everywhere else Scope.LOCAL)


# ---------------------------------------------------------------------------
# Antiderivatives
# ---------------------------------------------------------------------------


def check_antiderivative(claim: Claim) -> Verdict:
    command: SafeCommand = claim.problem
    (answer,) = claim.candidates
    everywhere, doubt = True, None
    try:
        if command.restrictions is None or len(claim.stated) != len(claim.conditions):  # "x real" is only a text
            raise Undecided(Reason.DOMAIN)
        if any(decided(item.base).outcome is Zero.ZERO for item in command.restrictions):
            raise Undecided(Reason.DOMAIN)
        conditions = Conditions(claim)
        try:
            for value, given, excluded in cases(answer, set(command.variables)):
                try:
                    everywhere &= _check_case(command, value, given, excluded, conditions)
                except Undecided as exc:  # a wrong case outweighs an undecided one
                    doubt = doubt or exc
        except Undecided as exc:
            doubt = doubt or exc
        if doubt is not None:
            raise doubt
    except Disproven as exc:
        return Verdict(Status.DISPROVEN, Method.DIFFERENTIATION, exc.args[0])
    except Undecided as exc:
        return inconclusive(exc.args[0], method=Method.DIFFERENTIATION)
    return _verdict(Method.DIFFERENTIATION, conditions, everywhere)


def cases(answer: Expr, variables: set[Symbol]) -> Iterator[tuple[Expr, Assignment, tuple[DomainRestriction, ...]]]:
    """(value, parameter values, conditions) of every case. Only ``u != 0`` and ``u = 0`` are supported."""
    given: Assignment = {}
    excluded: tuple[DomainRestriction, ...] = ()
    for value, condition in answer.args if isinstance(answer, Piecewise) else ((answer, true),):
        if condition == true:
            yield value, given, excluded
            return
        if not isinstance(condition, (Eq, Ne)) or condition.free_symbols & variables:
            break
        difference = substituted(condition.lhs - condition.rhs, given)
        symbol, root = only_zero(difference)
        special = {**{key: old.xreplace({symbol: root}) for key, old in given.items()}, symbol: root}
        general = (*excluded, DomainRestriction(difference))
        if isinstance(condition, Ne):
            yield value, given, general
            given = special
        else:
            yield value, special, excluded
            excluded = general
    raise Undecided(Reason.DOMAIN)


def only_zero(expr: Expr) -> tuple[Symbol, Expr]:
    """(symbol, value) such that ``expr`` vanishes exactly where the symbol has this value."""
    if isinstance(expr, log):
        expr = expr.args[0] - 1
    if requirements(expr) == ():
        for symbol in sorted(expr.free_symbols, key=str):
            found = numerator_coefficients(expr, (symbol,)) or {}
            slope = found.get((1,), Integer(0))
            if slope.is_Rational and slope != 0 and set(found) <= {(0,), (1,)}:
                return symbol, -found.get((0,), Integer(0)) / slope
    raise Undecided(Reason.DOMAIN)


def at_point(item: DomainRestriction, point: Assignment) -> DomainRestriction:
    exponent = None if item.exponent is None else substituted(item.exponent, point)
    if exponent is not None and exponent.is_Rational and exponent <= 0:
        exponent = None
    return DomainRestriction(substituted(item.base, point), exponent)


def _check_case(command: SafeCommand, value: Expr, given: Assignment, excluded: tuple[DomainRestriction, ...],
                conditions: Conditions) -> bool:
    """Is the identity global? Raises if it does not hold."""
    variables = set(command.variables)
    restrictions = tuple(at_point(item, given) for item in command.restrictions)
    own = copy(conditions)  # the same lists of assumptions, but its own stated conditions
    own.stated = tuple(at_point(item, given) for item in (*conditions.stated, *excluded))
    if given and any(certainly(item.base, Zero.ZERO) for item in (*own.stated, *restrictions)):
        return True  # the input or the answer excludes this case
    own.grant(restrictions)
    value, integrand = (rewritten(substituted(expr, given), QUOTIENTS) for expr in (value, command.expression))
    _supported(value)
    derivative = value
    for variable in command.variables:
        derivative = derivative.diff(variable)
    doubt = None
    try:
        own.require_defined(value, derivative)
    except Undecided as exc:
        doubt = exc
    expect_identity(derivative - integrand)
    if doubt is not None:
        raise doubt
    needed = [*restrictions, *map(DomainRestriction, (*requirements(value), *requirements(derivative)))]
    known = _about_parameters(own.known(), variables)
    return all(is_entire(e, variables, known) for e in (value, integrand)) and _holds_everywhere(
        needed, variables, known)


# ---------------------------------------------------------------------------
# Differential equations
# ---------------------------------------------------------------------------


def check_ode(claim: Claim) -> Verdict:
    ode: SafeODE = claim.problem
    everywhere, doubt = True, None
    try:
        if ode.restrictions is None:
            raise Undecided(Reason.DOMAIN)
        conditions = Conditions(claim)
        conditions.grant(tuple(item for item in ode.restrictions if not _mentions(item, ode)))
        for solution in claim.candidates:
            try:
                everywhere &= _check_solution(ode, solution, conditions)
            except Undecided as exc:  # a wrong solution outweighs an undecided one
                doubt = doubt or exc
        if doubt is not None:
            raise doubt
    except Disproven as exc:
        return Verdict(Status.DISPROVEN, Method.SUBSTITUTION, exc.args[0])
    except Undecided as exc:
        return inconclusive(exc.args[0], method=Method.SUBSTITUTION)
    return _verdict(Method.SUBSTITUTION, conditions, everywhere)


def _mentions(item: DomainRestriction, ode: SafeODE) -> bool:
    return item.base.has(ode.function) or item.exponent is not None and item.exponent.has(ode.function)


def _check_solution(ode: SafeODE, solution: Expr, conditions: Conditions) -> bool:
    """Is it a solution for every value of the variable? Raises if it is none."""
    if not isinstance(solution, Expr):  # implicit: F(x, y) = 0
        raise Undecided(Reason.UNDECIDED)
    derivatives = [rewritten(solution, QUOTIENTS)]
    _supported(derivatives[0])
    for _ in range(ode.order):
        derivatives.append(derivatives[-1].diff(ode.variable))
        _supported(derivatives[-1])
    values = {Derivative(ode.function, (ode.variable, k)): derivatives[k] for k in range(1, ode.order + 1)}
    values[ode.function] = derivatives[0]

    doubt = None
    try:
        conditions.require_defined(*derivatives)
        restrictions = [at_point(item, values) for item in ode.restrictions]
    except Undecided as exc:
        doubt, restrictions = exc, []
    for item in restrictions:
        try:
            conditions.require(item.base, item.exponent)
        except Undecided as exc:
            doubt = doubt or exc
    lhs, rhs = (rewritten(substituted(side, values), QUOTIENTS) for side in (ode.lhs, ode.rhs))
    for check in (lambda: expect_identity(lhs - rhs),
                  *(lambda item=item: _check_value(ode, derivatives[item.order], item) for item in
                    ode.initial_conditions)):
        try:
            check()
        except Undecided as exc:
            doubt = doubt or exc
    if doubt is not None:
        raise doubt

    variables = {ode.variable}
    needed = [*restrictions, *(DomainRestriction(base) for d in derivatives for base in requirements(d))]
    functions = [*derivatives, lhs, rhs]
    known = _about_parameters(conditions.known(), variables)
    everywhere = all(is_entire(e, variables, known) for e in functions) and _holds_everywhere(
        needed, variables, known)
    points = [item.point for item in ode.initial_conditions]
    if not everywhere:
        for point in points:
            _require_regular(functions, needed, {ode.variable: point}, conditions)
        if not all(same_value(points[0], point) for point in points[1:]):
            raise Undecided(Reason.LOCAL_ONLY)
    return everywhere


def _check_value(ode: SafeODE, function: Expr, condition: InitialCondition) -> None:
    expect_identity(substituted(function, {ode.variable: condition.point}) - condition.value)


def _require_regular(
    functions: list[Expr], needed: list[DomainRestriction], at: Assignment, conditions: Conditions
) -> None:
    """The point is no singularity, and no root or logarithm jumps there.

    A jump needs an argument that reaches the negative real axis from outside. An argument that is
    real for real x stays on one side of zero as long as it does not vanish."""
    (variable, point), = at.items()
    try:
        for item in (at_point(item, at) for item in needed):
            conditions.require(item.base, item.exponent)
    except Disproven:
        raise Undecided(Reason.DOMAIN) from None
    for item in (item for function in functions for item in preorder_traversal(function)):
        if variable not in item.free_symbols or isinstance(item, _REAL) or isinstance(item, Pow) and (
                item.exp.is_Integer or variable not in item.base.free_symbols):
            continue
        if not (_is_real(item.args[0], variable) and _is_real(point, variable)):
            raise Undecided(Reason.LOCAL_ONLY)


def _is_real(expr: Expr, variable: Symbol) -> bool:
    return expr.free_symbols <= {variable} and all(
        item.is_Rational or item in (pi, E) or isinstance(item, _REAL) or isinstance(item, Pow) and item.exp.is_Integer
        for item in preorder_traversal(expr))


# ---------------------------------------------------------------------------
# Completeness of linear equations
# ---------------------------------------------------------------------------


def certify_ode(claim: Claim) -> bool:
    """For an answer that passed ``check_ode``: does it describe all solutions?"""
    ode: SafeODE = claim.problem
    given = _about_parameters((*claim.stated, *ode.restrictions), {ode.variable})
    if len(claim.candidates) != 1 or any(_mentions(item, ode) for item in ode.restrictions) or not (
            _holds_everywhere(list(ode.restrictions), {ode.variable}, given)):
        return False
    solution = rewritten(claim.candidates[0], QUOTIENTS)
    try:
        return _is_linear(ode, given) and (
            _is_initial_value_problem(ode) if ode.initial_conditions else _is_general(ode, solution, given))
    except Undecided:
        return False


def ode_coefficients(ode: SafeODE) -> tuple[Expr, dict[tuple[int, ...], Expr] | None]:
    """lhs - rhs with symbols for y, y', ..., and its numerator as a polynomial in them."""
    unknowns = [Symbol(ode.function.func.__name__ + "'" * k) for k in range(ode.order + 1)]  # not a possible input
    values = {Derivative(ode.function, (ode.variable, k)): unknowns[k] for k in range(1, ode.order + 1)}
    equation = (ode.lhs - ode.rhs).xreplace({**values, ode.function: unknowns[0]})
    return equation, numerator_coefficients(equation, unknowns)


def _is_linear(ode: SafeODE, given: tuple[DomainRestriction, ...]) -> bool:
    """With entire coefficients and a leading coefficient that never vanishes."""
    equation, found = ode_coefficients(ode)
    if not found or not is_entire(equation, {ode.variable}, given) or any(sum(place) > 1 for place in found):
        return False
    leading = found.get((0,) * ode.order + (1,), Integer(0))
    return leading != 0 and implied(leading, given)


def _is_initial_value_problem(ode: SafeODE) -> bool:
    first, *others = ode.initial_conditions
    return ({item.order for item in ode.initial_conditions} == set(range(ode.order))
            and len(others) == ode.order - 1 and all(same_value(first.point, item.point) for item in others))


def _is_general(ode: SafeODE, solution: Expr, given: tuple[DomainRestriction, ...]) -> bool:
    """n constants with independent coefficients: their Wronskian at x = 0 is not zero."""
    constants = sorted(solution.free_symbols - ode.lhs.free_symbols - ode.rhs.free_symbols - {ode.variable}, key=str)
    if len(constants) != ode.order or not is_entire(solution, {ode.variable}, given):
        return False
    row = [solution.diff(constant) for constant in constants]
    if any(entry.free_symbols & set(constants) for entry in row):
        return False
    rows = []
    for _ in range(ode.order):
        rows.append(tuple(substituted(entry, {ode.variable: Integer(0)}) for entry in row))
        row = [entry.diff(ode.variable) for entry in row]
    return implied(determinant(tuple(rows)), given)
