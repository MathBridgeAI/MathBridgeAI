"""Independent check of equations and systems (Task 03A-3).

``check_equations`` substitutes every candidate into every original equation and into every domain
restriction read from the syntax tree, and decides with ``exact_zero`` only. It shares neither
heuristics (``simplify``, ``equals``, numeric tolerance) nor intermediate results with the solver.

- A candidate is disproven by a restriction or a residual that is certainly violated. With
  parameters or free variables that needs a residual that is nonzero *almost everywhere*. sqrt(a^2)
  + a is not 0 at a = 1 but is 0 for negative a, so it leaves the candidate undecided.
- What is needed beyond the conditions stated by the solver becomes an additional assumption.

``certify_equations`` proves, for candidates that passed, that there are no other solutions, or that
there are none at all. On the domain a rational equation is equivalent to "numerator = 0": every
denominator is the denominator of something written in the input and thus covered by a restriction.

- One variable, rational coefficients: every irreducible factor either violates a restriction or has
  as many different candidates as its degree.
- One variable, other coefficients: numerator = leading coefficient * product of (x - candidate)^m.
- Linear systems: rank argument, see ``_certify_linear``.

Everything else (periodic, radical, nonlinear systems) gets no certificate.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations

from sympy import QQ, CRootOf, Expr, Integer, Matrix, Poly, Pow, Symbol, factorial, nan, oo, zoo

from mathbridge.execution.exact_check import (
    MAX_DEGREE, Conditions, Disproven, Undecided, certainly, decided, different, expect_zero, implied,
    rational_polynomial, same_value, without_duplicates,
)
from mathbridge.execution.exact_zero import Zero, numerator_coefficients
from mathbridge.execution.verdict import Assertion, Claim, Evidence, Method, Reason, Status, Verdict, inconclusive
from mathbridge.parser.builder import DomainRestriction

MAX_PRODUCT_DEGREE = 4         # of an equation compared with a product of its roots
MAX_SYMBOLIC_SIZE = 4          # rows and columns of a coefficient matrix with symbols
MAX_SUBSTITUTED_BITS = 50_000  # numbers that SymPy computes at once when a value is inserted

Assignment = Mapping[Expr, Expr]
Coefficients = dict[tuple[int, ...], Expr]


@dataclass(frozen=True, slots=True)
class EquationProblem:
    """Exactly what the safe parser read."""

    equations: tuple[tuple[Expr, Expr], ...]
    variables: tuple[Symbol, ...]
    restrictions: tuple[DomainRestriction, ...]


# ---------------------------------------------------------------------------
# Substitution
# ---------------------------------------------------------------------------


def _number_bits(expr: Expr, assignment: Assignment) -> int:
    """Upper bound for the numbers that arise when SymPy evaluates ``expr`` with the values inserted."""
    if expr in assignment:
        return _number_bits(assignment[expr], {})
    if expr.is_Rational:
        return expr.p.bit_length() + expr.q.bit_length()
    if isinstance(expr, Symbol):
        return 1
    if isinstance(expr, CRootOf):
        return 1
    bits = 1 + sum(_number_bits(arg, assignment) for arg in expr.args)
    if isinstance(expr, (Pow, factorial)):  # the only operations that grow with the *value* of a number
        size = substituted(expr.args[-1], assignment)
        if size.is_Rational:
            bits *= max(1, abs(int(size)))
    if bits > MAX_SUBSTITUTED_BITS:
        raise Undecided(Reason.TOO_LARGE)
    return bits


def substituted(expr: Expr, assignment: Assignment) -> Expr:
    _number_bits(expr, assignment)
    value = expr.xreplace(dict(assignment))  # replaces all variables at once
    if value.has(nan, zoo, oo, -oo):
        raise Undecided(Reason.DOMAIN)
    return value


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def _check_candidate(problem: EquationProblem, candidate: Assignment, conditions: Conditions) -> None:
    if any(value.free_symbols & set(candidate) for value in candidate.values()):
        raise Undecided(Reason.UNDECIDED)  # not resolved: a value refers to a solved variable
    doubt: Undecided | None = None  # an undecided domain must not hide a residual that is wrong

    try:
        conditions.require_defined(*candidate.values())
    except Undecided as exc:
        doubt = exc
    for item in problem.restrictions:
        try:
            exponent = None if item.exponent is None else substituted(item.exponent, candidate)
            if not conditions.require(substituted(item.base, candidate), exponent):
                conditions.open.add(str(item))
        except Undecided as exc:
            doubt = doubt or exc
    for lhs, rhs in problem.equations:
        try:
            expect_zero(substituted(lhs, candidate) - substituted(rhs, candidate))
        except Undecided as exc:
            doubt = doubt or exc
    if doubt is not None:
        raise doubt


def check_equations(claim: Claim) -> Verdict:
    problem: EquationProblem = claim.problem
    identity = claim.asserts is Assertion.ALWAYS
    method = Method.IDENTITY if identity else Method.SUBSTITUTION
    candidates = [dict(pairs) for pairs in claim.candidates]
    doubt: Undecided | None = None
    try:
        if identity:
            _check_identity(problem)
            return Verdict(Status.VERIFIED, method, Evidence.EXACT)
        conditions = Conditions(claim)
        for candidate in candidates:  # all of them: a wrong one outweighs an undecided one
            try:
                _check_candidate(problem, candidate, conditions)
            except Undecided as exc:
                doubt = doubt or exc
        if doubt is not None:
            raise doubt
    except Disproven as exc:
        return Verdict(Status.DISPROVEN, method, exc.args[0])
    except Undecided as exc:
        return inconclusive(exc.args[0], method=method)
    for item in problem.restrictions:
        if item.base.free_symbols and str(item) not in conditions.open:
            conditions.proven[str(item)] = None
    assumed = tuple(text for text in conditions.assumptions() if text not in conditions.proven)
    return Verdict(Status.VERIFIED, method, Evidence.EXACT, assumptions=assumed, proven=tuple(conditions.proven))


def _check_identity(problem: EquationProblem) -> None:
    """Zero wherever defined, and defined somewhere. Restrictions are part of what the answer says."""
    for item in problem.restrictions:
        if decided(item.base).outcome is Zero.ZERO:
            raise Undecided(Reason.DOMAIN)
    for lhs, rhs in problem.equations:
        result = decided(lhs - rhs)
        if result.outcome is not Zero.ZERO:  # one point where it fails is enough
            raise Disproven(Evidence.EXACT if result.exact else Evidence.INTERVAL)


# ---------------------------------------------------------------------------
# Certificates
# ---------------------------------------------------------------------------


def is_excluded(problem: EquationProblem, point: Assignment) -> bool:
    """Is the original input certainly undefined at this point?"""
    for item in problem.restrictions:
        try:
            exponent = None if item.exponent is None else substituted(item.exponent, point)
            if (exponent is None or (exponent.is_Rational and exponent < 0)) and certainly(
                    substituted(item.base, point), Zero.ZERO):
                return True
        except Undecided:
            continue
    return False


def _given(claim: Claim) -> tuple[DomainRestriction, ...]:
    """Conditions on parameters: stated ones, and where the input is defined at all."""
    variables = set(claim.problem.variables)
    return claim.stated + tuple(r for r in claim.problem.restrictions if not r.base.free_symbols & variables)


def certify_equations(claim: Claim) -> bool:
    """For candidates that passed ``check_equations``: are they all solutions? For NONE: is there none?"""
    problem: EquationProblem = claim.problem
    candidates = without_duplicates([dict(pairs) for pairs in claim.candidates], _same_assignment)
    numerators = []
    for lhs, rhs in problem.equations:
        found = numerator_coefficients(lhs - rhs, problem.variables)
        if found is None:
            if not problem.variables:  # an equality of numbers, for example pi = 3
                return claim.asserts is Assertion.NONE and certainly(lhs - rhs, Zero.NONZERO)
            return False
        if len(found) == 1 and _contradiction(found):
            return claim.asserts is Assertion.NONE
        if found:
            numerators.append(found)
    if not numerators:  # every point is a solution
        return candidates == [{}]
    if len(problem.variables) == 1 and len(numerators) == 1:
        return _certify_polynomial(claim, numerators[0], candidates)
    return _certify_linear(claim, numerators, candidates)


def _same_assignment(a: Assignment, b: Assignment) -> bool:
    return a.keys() == b.keys() and all(same_value(a[v], b[v]) for v in a)


def _contradiction(numerator: Coefficients) -> bool:
    (place, value), = numerator.items()
    return not any(place) and certainly(value, Zero.NONZERO)


def _certify_polynomial(claim: Claim, numerator: Coefficients, candidates: list[dict[Symbol, Expr]]) -> bool:
    problem: EquationProblem = claim.problem
    (variable,) = problem.variables
    degree = max(place[0] for place in numerator)
    if not degree or degree > MAX_DEGREE:
        return False
    roots = [candidate[variable] for candidate in candidates]
    if not all(c.is_Rational for c in numerator.values()):
        return _certify_product(claim, numerator, degree, variable, roots)

    polynomial = Poly.from_dict({place: QQ(c.p, c.q) for place, c in numerator.items()}, variable, domain=QQ)
    poles = [rational_polynomial(item.base, (variable,)) for item in problem.restrictions if item.exponent is None]
    left = []
    for factor, _multiplicity in polynomial.factor_list()[1]:
        if any(pole is not None and pole.rem(factor).is_zero for pole in poles):
            continue
        if factor.degree() == 1:
            high, low = factor.all_coeffs()
            if is_excluded(problem, {variable: -low / high}):
                continue
        left.append(factor)
    for factor in left:
        # Every candidate is a root of the product of ``left``; with one factor there is no choice.
        own = roots if len(left) == 1 else [root for root in roots if _is_root(factor, root)]
        if len(own) != factor.degree() or not all(different(a, b) for a, b in combinations(own, 2)):
            return False
    return bool(left) == bool(roots)


def _is_root(factor: Poly, root: Expr) -> bool:
    if isinstance(root, CRootOf):  # both irreducible: a common root means the same polynomial
        return factor.monic() == Poly(root.poly.as_expr(*factor.gens), *factor.gens, domain=QQ).monic()
    return certainly(factor.as_expr().xreplace({factor.gen: root}), Zero.ZERO)


def _certify_product(
    claim: Claim, numerator: Coefficients, degree: int, variable: Symbol, roots: list[Expr]
) -> bool:
    leading = numerator[(degree,)]
    if not implied(leading, _given(claim)):
        return False
    if not roots:
        return degree == 1 and is_excluded(claim.problem, {variable: -numerator.get((0,), Integer(0)) / leading})
    if degree > MAX_PRODUCT_DEGREE or len(roots) > degree:
        return False
    for cuts in combinations(range(1, degree), len(roots) - 1):  # multiplicities m >= 1 with sum = degree
        product = [leading]  # coefficients, highest power first
        for root, start, end in zip(roots, (0, *cuts), (*cuts, degree)):
            for _ in range(end - start):
                product = [high - root * low for high, low in zip([*product, Integer(0)], [Integer(0), *product])]
        if all(certainly(value - numerator.get((degree - k,), Integer(0)), Zero.ZERO)
               for k, value in enumerate(product)):
            return True
    return False


def minors(matrix: Matrix, size: int, columns: tuple[int, ...] | None = None) -> Iterator[Expr]:
    """Determinants of all ``size`` x ``size`` parts, or only of those with the given columns."""
    chosen = [columns] if columns is not None else combinations(range(matrix.cols), size)
    for part in chosen:
        for rows in combinations(range(matrix.rows), size):
            yield matrix.extract(list(rows), list(part)).det(method="berkowitz") if size else Integer(1)


def _certify_linear(claim: Claim, numerators: list[Coefficients], candidates: list[dict[Symbol, Expr]]) -> bool:
    """A*v = b with n unknowns.

    - A verified candidate that gives r unknowns in terms of the n - r others is an affine space of
      dimension n - r. It is the whole solution set if rank(A) >= r: some r x r minor is not zero.
    - No solution: rank(A) <= r because every larger minor vanishes, and rank(A | b) > r.
    - Rational coefficients: the rank is computed. If r = n there is at most one solution, and it
      may also be excluded by a restriction or violate one of the equations.
    """
    problem: EquationProblem = claim.problem
    size = len(problem.variables)
    if any(sum(place) > 1 for found in numerators for place in found) or len(candidates) > 1:
        return False
    units = [tuple(int(i == j) for i in range(size)) for j in range(size)]
    matrix = Matrix([[found.get(unit, Integer(0)) for unit in units] for found in numerators])
    constants = Matrix([-found.get((0,) * size, Integer(0)) for found in numerators])
    exact = all(entry.is_Rational for entry in matrix)
    if not exact and max(matrix.shape) > MAX_SYMBOLIC_SIZE:
        return False
    given = _given(claim)
    if candidates:
        solved = tuple(k for k, v in enumerate(problem.variables) if v in candidates[0])
        if exact:
            return len(solved) == matrix.rank()
        return any(implied(minor, given) for minor in minors(matrix, len(solved), solved))

    if exact:
        rank = matrix.rank()
        if all(entry.is_Rational for entry in constants) and matrix.row_join(constants).rank() > rank:
            return True
        if rank == size:
            rows = list(matrix.T.rref()[1])  # independent equations
            point = matrix.extract(rows, list(range(size))).inv() * constants.extract(rows, [0])
            if any(certainly(value, Zero.NONZERO) for value in matrix * point - constants):
                return True
            return is_excluded(problem, dict(zip(problem.variables, point)))
        if max(matrix.shape) > MAX_SYMBOLIC_SIZE:
            return False
    else:
        rank = next(r for r in range(min(matrix.shape) + 1)
                    if r == min(matrix.shape) or all(certainly(m, Zero.ZERO) for m in minors(matrix, r + 1)))
    if rank == matrix.rows:
        return False
    return any(implied(minor, given) for minor in minors(matrix.row_join(constants), rank + 1))
