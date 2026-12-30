"""Equations and systems with the domain of the original input (Task 02C-5 remediation).

SymPy cancels while it builds and simplifies, so ``x + 1/y = 2 + 1/y`` looks like ``x = 2``. Every
candidate is therefore checked against the restrictions read from the syntax tree
(``DomainRestriction``), and completeness is only claimed when it is justified:

- rational equation in one variable: on the domain it is equivalent to "numerator = 0"; complete if
  as many different roots were found as the squarefree numerator has;
- system whose numerators are linear with numeric coefficients (or a square coefficient matrix with
  a determinant that is not identically zero): the linear solution set is complete;
- anything else: ``complete`` is False, and an empty list proves nothing.

``conditions`` are inequalities in the remaining symbols under which the result holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sympy import Expr, Float, N, Poly, Symbol, cancel, fraction, linear_eq_to_matrix, nan, oo, re, simplify, solve
from sympy import together, zoo
from sympy.polys.polyerrors import BasePolynomialError

from mathbridge.execution.solver_errors import UnsupportedProblemError
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.limits import UndefinedExpressionError

Restrictions = tuple[DomainRestriction, ...]
Candidate = dict[Symbol, Expr]


@dataclass
class Solutions:
    identity: bool = False
    items: list[Candidate] = field(default_factory=list)
    complete: bool = False
    conditions: list[DomainRestriction] = field(default_factory=list)


def _numeric_size(value: Expr) -> Expr | None:
    size = abs(N(value, 30))
    return size if size.is_number and size.is_real and size.is_finite else None


def _is_zero(value: Expr) -> bool | None:
    """True / False, or None if undecided. With free symbols: identically zero or not."""
    if value == 0:
        return True
    if value.free_symbols:
        return simplify(value) == 0
    size = _numeric_size(value)
    if size is None:
        return None
    if size > (Float("1e-12") if value.has(Float) else Float("1e-20")):
        return False
    return True if value.has(Float) or simplify(value) == 0 else value.equals(0)


def check_restrictions_statically(restrictions: Restrictions) -> None:
    for item in restrictions:
        if item.exponent is None and _is_zero(item.base):
            raise UndefinedExpressionError("A denominator is identically zero.")


def _admissible(candidate: Candidate, restrictions: Restrictions) -> list[DomainRestriction] | None:
    """None if the original input is undefined at ``candidate``, else the remaining conditions."""
    conditions = []
    for item in restrictions:
        base = item.base.subs(candidate, simultaneous=True)
        if base.has(zoo, nan):
            return None
        zero = _is_zero(base)
        exponent = None if item.exponent is None else item.exponent.subs(candidate, simultaneous=True)
        if zero is None:
            raise UnsupportedProblemError("Could not decide whether a denominator is zero")
        if zero:
            positive = None if exponent is None else re(exponent).is_positive
            if exponent is None or positive is False:
                return None
            if positive is None:
                raise UnsupportedProblemError("Could not decide whether a power of zero is defined")
        elif base.free_symbols:
            conditions.append(DomainRestriction(simplify(base), exponent))
    return conditions


def _satisfied(candidate: Candidate, equations: list[tuple[Expr, Expr]]) -> bool:
    """False if a constant candidate is undefined in, or clearly violates, an equation as built."""
    for sides in equations:
        lhs, rhs = (side.subs(candidate, simultaneous=True) for side in sides)
        if lhs.has(zoo, nan, oo, -oo) or rhs.has(zoo, nan, oo, -oo):
            return False
        if not (lhs - rhs).free_symbols:
            size = _numeric_size(lhs - rhs)
            if size is not None and size > Float("1e-12"):
                return False
    return True


def _filter(found: list[Candidate], equations, restrictions: Restrictions, result: Solutions) -> Solutions:
    for candidate in found:
        conditions = _admissible(candidate, restrictions)
        if conditions is not None and _satisfied(candidate, equations):
            result.items.append(candidate)
            result.conditions.extend(conditions)
    result.conditions = list(dict.fromkeys(result.conditions))
    return result


def _numerator(lhs: Expr, rhs: Expr) -> Expr:
    return fraction(cancel(together(lhs - rhs)))[0]


def solve_equation(lhs: Expr, rhs: Expr, variable: Symbol, restrictions: Restrictions) -> Solutions:
    check_restrictions_statically(restrictions)
    residual = simplify(lhs - rhs)
    if residual.has(nan, zoo):
        raise UndefinedExpressionError("The equation is undefined.")
    if residual == 0:
        return Solutions(identity=True)
    if not residual.has(variable):
        if residual.free_symbols or _is_zero(residual) is not False:
            raise UnsupportedProblemError("The equation does not depend on the variable")
        return Solutions(complete=True)

    if not (lhs - rhs).is_rational_function(variable):
        roots = solve(lhs - rhs, variable)
        if any(variable in root.free_symbols for root in roots):
            raise UnsupportedProblemError("Only an implicit solution was found")
        return _filter([{variable: root} for root in roots], [(lhs, rhs)], restrictions, Solutions())

    polynomial = Poly(_numerator(lhs, rhs), variable)
    roots = solve(polynomial.as_expr(), variable) if polynomial.degree() > 0 else []
    if polynomial.degree() > 0 and not roots:  # a polynomial always has complex roots
        raise UnsupportedProblemError("No method for this polynomial")
    try:
        expected = polynomial.sqf_part().degree()
    except (BasePolynomialError, NotImplementedError):
        expected = polynomial.degree()
    leading = polynomial.LC()
    result = Solutions(complete=len(set(roots)) >= expected)
    if leading.free_symbols:  # for example a*x = b: nothing is claimed for a = 0
        result.conditions.append(DomainRestriction(leading))
    return _filter([{variable: root} for root in roots], [], restrictions, result)


def _linear_completeness(numerators: list[Expr], variables: tuple[Symbol, ...], result: Solutions) -> bool:
    """Is the solution set of these numerators, as found by ``solve``, known to be complete?"""
    try:
        if any(Poly(e, *variables).total_degree() > 1 for e in numerators):
            return False
    except BasePolynomialError:
        return False
    matrix, constants = linear_eq_to_matrix(numerators, *variables)
    if not matrix.free_symbols and not constants.free_symbols:
        return True
    if not matrix.is_square:
        return False
    determinant = simplify(matrix.det())
    if determinant == 0:
        return False
    if determinant.free_symbols:
        result.conditions.append(DomainRestriction(determinant))
    return True


def solve_system(
    equations: tuple[tuple[Expr, Expr], ...], variables: tuple[Symbol, ...], restrictions: Restrictions
) -> Solutions:
    check_restrictions_statically(restrictions)
    remaining = [(lhs, rhs) for lhs, rhs in equations if simplify(lhs - rhs) != 0]
    if any((lhs - rhs).has(nan, zoo) for lhs, rhs in remaining):
        raise UndefinedExpressionError("The system is undefined.")
    if not remaining:
        return Solutions(identity=True)
    result = Solutions()
    if all((lhs - rhs).is_rational_function(*variables) for lhs, rhs in remaining):
        numerators = [_numerator(lhs, rhs) for lhs, rhs in remaining]
        found = solve(numerators, variables, dict=True)
        result.complete = _linear_completeness(numerators, variables, result)
    else:
        found = solve([lhs - rhs for lhs, rhs in remaining], variables, dict=True)
    return _filter(found, remaining, restrictions, result)
