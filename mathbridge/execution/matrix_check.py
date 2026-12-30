"""Independent check of matrix answers (Task 03A-4).

The operands are recomputed from the syntax tree by definition (row times column) and the raw answer
is compared with ``exact_zero``. Symbolic determinants use the Leibniz sum, rational ones exact
elimination. What is proven:

- arithmetic, transpose, trace, determinant: every entry equals the recomputed one.
- inverse: A*B = I and B*A = I. "Singular": the determinant is identically zero.
- rank r: every (r+1)-minor vanishes (upper bound) and some r-minor does not (lower bound).
- RREF R with pivot columns P: R has the canonical form, A = A[:, P] * R and A[:, P] has full column
  rank. Then the rows of A and R span the same space, and a space has only one such R.
- eigenvalues: det(t*I - A) = product of (t - value)^multiplicity, with different values. This
  covers the whole spectrum; a total of n multiplicities would not.
- eigenvectors: also A*v = value*v, independent vectors, and as many as the eigenspace has dimensions.
- A*x = b: as equations, see ``equation_check``, including the certificates there.

A condition on a parameter is needed where a minor, a difference of eigenvalues or a denominator
vanishes. One minor is enough, so a condition may exclude more points than necessary, never fewer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import combinations, permutations
from types import MappingProxyType

from sympy import QQ, Add, CRootOf, Expr, Integer, Mul, Poly, Rational, Symbol

from mathbridge.execution.equation_check import EquationProblem, certify_equations, check_equations
from mathbridge.execution.exact_check import (
    Conditions, Disproven, Undecided, certainly, decided, different, expect_zero, implied, same_value,
)
from mathbridge.execution.exact_zero import Zero
from mathbridge.execution.verdict import (
    Assertion, Claim, Evidence, Method, Reason, Status, Verdict, inconclusive,
)
from mathbridge.parser import grammar as g
from mathbridge.parser.builder import build
from mathbridge.parser.matrices import MatrixSource, SafeMatrixCommand, has_placeholder

MAX_SYMBOLIC_SIZE = 4  # determinants of matrices that are not rational: at most 4! products

Rows = tuple[tuple[Expr, ...], ...]


# ---------------------------------------------------------------------------
# Plain arithmetic on rows
# ---------------------------------------------------------------------------


def _rows(matrix: Sequence) -> Rows:
    return tuple(tuple(matrix.row(i)) for i in range(matrix.rows))


def _identity(size: int) -> Rows:
    return tuple(tuple(Integer(i == j) for j in range(size)) for i in range(size))


def _product(a: Rows, b: Rows) -> Rows:
    return tuple(tuple(Add(*(x * y for x, y in zip(row, column, strict=True))) for column in zip(*b)) for row in a)


def _combined(a: Rows, b: Rows, factor: Expr) -> Rows:
    """a + factor * b"""
    return tuple(tuple(x + factor * y for x, y in zip(p, q, strict=True)) for p, q in zip(a, b, strict=True))


def _part(a: Rows, rows: Sequence[int], columns: Sequence[int]) -> Rows:
    return tuple(tuple(a[i][j] for j in columns) for i in rows)


def _is_rational(a: Rows) -> bool:
    return all(entry.is_Rational for row in a for entry in row)


def _echelon(a: Rows) -> tuple[Rational, tuple[int, ...]]:
    """Exact elimination of a rational matrix: (determinant if square, pivot columns)."""
    rows, pivots, determinant = [list(row) for row in a], [], Integer(1)
    for column in range(len(a[0]) if a else 0):
        top = len(pivots)
        found = next((i for i in range(top, len(rows)) if rows[i][column] != 0), None)
        if found is None:
            determinant = Integer(0)
            continue
        if found != top:
            rows[top], rows[found] = rows[found], rows[top]
            determinant = -determinant
        determinant *= rows[top][column]
        for i in range(top + 1, len(rows)):
            factor = rows[i][column] / rows[top][column]
            rows[i] = [x - factor * y for x, y in zip(rows[i], rows[top])]
        pivots.append(column)
    return determinant, tuple(pivots)


def determinant(a: Rows) -> Expr:
    size = len(a)
    if _is_rational(a):
        return _echelon(a)[0]
    if size > MAX_SYMBOLIC_SIZE:
        raise Undecided(Reason.TOO_LARGE)
    terms = []
    for order in permutations(range(size)):
        sign = (-1) ** sum(p > q for p, q in combinations(order, 2))
        terms.append(Mul(sign, *(a[i][j] for i, j in enumerate(order))))
    return Add(*terms)


def _minors(a: Rows, size: int, columns: Sequence[int] | None = None) -> Iterator[Expr]:
    for chosen in combinations(range(len(a[0])), size) if columns is None else [columns]:
        for rows in combinations(range(len(a)), size):
            yield determinant(_part(a, rows, chosen))


# ---------------------------------------------------------------------------
# The operand as written
# ---------------------------------------------------------------------------


def _evaluated(node: g.Node, literals: Mapping[str, Rows]) -> Rows | Expr:
    """The matrix expression by definition. Shapes were checked by the parser; ``strict`` insists."""
    if not has_placeholder(node):
        return build(node)
    if isinstance(node, g.Symbol):
        return literals[node.name]
    if isinstance(node, g.Negate):
        value = _evaluated(node.operand, literals)
        return tuple(tuple(-x for x in row) for row in value)
    if isinstance(node, g.Sum):
        value = _evaluated(node.first, literals)
        for operator, term in node.rest:
            value = _combined(value, _evaluated(term, literals), Integer(1 if operator == "+" else -1))
        return value
    if isinstance(node, g.Product):
        value = _evaluated(node.first, literals)
        for operator, factor, _implicit in node.rest:
            right = _evaluated(factor, literals)
            if type(value) is tuple and type(right) is tuple:
                value = _product(value, right)
            elif type(value) is not tuple and type(right) is not tuple:
                value = value * right if operator == "*" else value / right
            else:
                rows, scalar = (value, right) if type(value) is tuple else (right, value)
                scalar = scalar if operator == "*" else 1 / scalar
                value = tuple(tuple(scalar * x for x in row) for row in rows)
        return value
    if isinstance(node, g.Power):
        base = _evaluated(node.base, literals)
        if isinstance(node.exponent, g.Symbol):  # the parser accepts only T
            return tuple(zip(*base))
        value = _identity(len(base))
        for _ in range(int(build(node.exponent))):
            value = _product(base, value)
        return value
    raise Undecided(Reason.UNDECIDED)


def _operand(source: MatrixSource | None) -> Rows:
    if source is None:
        raise Undecided(Reason.DOMAIN)
    value = _evaluated(source.node, {name: _rows(matrix) for name, matrix in source.literals})
    if type(value) is not tuple:
        raise Undecided(Reason.UNDECIDED)
    return value


def _expect_equal(found: Rows, expected: Rows) -> None:
    if len(found) != len(expected) or any(len(p) != len(q) for p, q in zip(found, expected)):
        raise Disproven(Evidence.EXACT)
    _expect_all_zero(x - y for p, q in zip(found, expected) for x, y in zip(p, q))


def _expect_all_zero(residuals) -> None:
    """A certain contradiction outweighs an entry that cannot be decided."""
    doubt: Undecided | None = None
    for residual in residuals:
        try:
            expect_zero(residual)
        except Undecided as exc:
            doubt = doubt or exc
    if doubt is not None:
        raise doubt


# ---------------------------------------------------------------------------
# Rank and row reduction
# ---------------------------------------------------------------------------


def _require_one(values: Iterator[Expr], conditions: Conditions) -> None:
    """At least one value must not vanish: as a fact, by a stated condition, or by a new one."""
    usable, doubt = [], None
    for value in values:
        if implied(value, conditions.stated):
            return
        try:
            if decided(value).outcome is not Zero.ZERO:
                usable.append(value)
        except Undecided as exc:
            doubt = doubt or exc
    if usable:
        conditions.require(usable[0])
    elif doubt is not None:
        raise doubt
    else:
        raise Disproven(Evidence.EXACT)


def _check_rank(a: Rows, rank: int, conditions: Conditions) -> None:
    if _is_rational(a):
        if len(_echelon(a)[1]) != rank:
            raise Disproven(Evidence.EXACT)
        return
    if not 0 <= rank <= min(len(a), len(a[0])):
        raise Disproven(Evidence.EXACT)
    if rank < min(len(a), len(a[0])):
        _expect_all_zero(_minors(a, rank + 1))
    _require_one(_minors(a, rank), conditions)


def _check_rref(a: Rows, reduced: Rows, pivots: tuple[int, ...], conditions: Conditions) -> None:
    if len(reduced) != len(a) or any(len(row) != len(a[0]) for row in reduced):
        raise Disproven(Evidence.EXACT)
    rising = all(p < q for p, q in zip(pivots, pivots[1:]))
    if not rising or len(pivots) > len(a) or any(not 0 <= p < len(a[0]) for p in pivots):
        raise Disproven(Evidence.EXACT)
    canonical = []
    for i, row in enumerate(reduced):
        start = pivots[i] if i < len(pivots) else len(row)  # zeros before the pivot, or a zero row
        canonical.extend(row[:start])
        if i < len(pivots):
            canonical.extend(other[start] - Integer(k == i) for k, other in enumerate(reduced))
    _expect_all_zero(canonical)
    if not pivots:
        _expect_all_zero(entry for row in a for entry in row)
        return
    basis = _part(a, range(len(a)), pivots)
    _expect_equal(_product(basis, reduced[:len(pivots)]), a)
    _require_one(_minors(a, len(pivots), pivots), conditions)


# ---------------------------------------------------------------------------
# Eigenvalues and eigenvectors
# ---------------------------------------------------------------------------


def _characteristic(a: Rows) -> list[Expr]:
    """Coefficients of det(t*I - A), highest power first: (-1)^k times the sum of the principal k-minors."""
    size = len(a)
    return [Integer(-1) ** k * Add(*(determinant(_part(a, chosen, chosen)) for chosen in combinations(range(size), k)))
            for k in range(size + 1)]


def _check_spectrum(a: Rows, spectrum: tuple[tuple[Expr, int], ...], conditions: Conditions) -> None:
    if sum(m for _, m in spectrum) != len(a) or any(m < 1 for _, m in spectrum):
        raise Disproven(Evidence.EXACT)
    expected = _characteristic(a)
    if all(c.is_Rational for c in expected):
        _check_rational_spectrum(expected, spectrum)
        return
    found = [Integer(1)]
    for value, multiplicity in spectrum:
        for _ in range(multiplicity):
            found = [high - value * low for high, low in zip([*found, Integer(0)], [Integer(0), *found])]
    _expect_all_zero(x - y for x, y in zip(found, expected, strict=True))
    for (p, _), (q, _) in combinations(spectrum, 2):  # equal values would add up their multiplicities
        conditions.require(p - q)


def _check_rational_spectrum(coefficients: list[Expr], spectrum: tuple[tuple[Expr, int], ...]) -> None:
    """Factor by factor over Q: works for values that are only known as roots of a polynomial."""
    t = Symbol("t")
    polynomial = Poly([QQ(c.p, c.q) for c in coefficients], t, domain=QQ)
    left = list(spectrum)
    for factor, multiplicity in polynomial.factor_list()[1]:
        own = [item for item in left if _is_root(factor, item[0])]
        left = [item for item in left if item not in own]
        pairs = [(p, q) for (p, _), (q, _) in combinations(own, 2)]
        if (len(own) != factor.degree() or any(m != multiplicity for _, m in own)
                or any(same_value(p, q) for p, q in pairs)):  # a value listed twice hides a missing one
            raise Disproven(Evidence.EXACT)
        if not all(different(p, q) for p, q in pairs):
            raise Undecided(Reason.UNDECIDED)
    if left:
        raise Disproven(Evidence.EXACT)


def _is_root(factor: Poly, value: Expr) -> bool:
    """An undecided value raises: it must not look like a missing root."""
    if isinstance(value, CRootOf):  # irreducible as well: a common root means the same polynomial
        return factor.monic() == Poly(value.poly.as_expr(factor.gen), factor.gen, domain=QQ).monic()
    residual = Integer(0)
    for c in factor.all_coeffs():
        residual = residual * value + c
    result = decided(residual)
    if result.outcome is Zero.NOT_IDENTICALLY_ZERO and not result.exact:
        raise Undecided(Reason.LOCAL_ONLY)
    return result.outcome is Zero.ZERO


def _check_eigenvectors(a: Rows, spaces: tuple, conditions: Conditions) -> None:
    _check_spectrum(a, tuple((value, m) for value, m, _ in spaces), conditions)
    size = len(a)
    for value, multiplicity, vectors in spaces:
        if not 1 <= len(vectors) <= multiplicity or any(len(v) != size for v in vectors):
            raise Disproven(Evidence.EXACT)
        shifted = _combined(a, _identity(size), -value)
        columns: Rows = tuple(zip(*vectors))
        _expect_all_zero(entry for row in _product(shifted, columns) for entry in row)
        _require_one(_minors(columns, len(vectors)), conditions)  # independent, so none is zero
        if len(vectors) < multiplicity:  # else the dimension cannot be larger anyway
            _require_one(_minors(shifted, size - len(vectors)), conditions)


# ---------------------------------------------------------------------------
# Checks per operation
# ---------------------------------------------------------------------------


def _inverse(a: Rows, answer: Rows, conditions: Conditions) -> None:
    if len(answer) != len(a) or any(len(row) != len(a) for row in answer):
        raise Disproven(Evidence.EXACT)
    _expect_equal(_product(a, answer), _identity(len(a)))
    _expect_equal(_product(answer, a), _identity(len(a)))


def _inspected(a: Rows, answer: tuple, conditions: Conditions) -> None:
    """(matrix, rank) or (matrix, rank, determinant, trace, inverse or None)"""
    matrix, rank, *square = answer
    _expect_equal(matrix, a)
    _check_rank(a, rank, conditions)
    if square:
        det, trace, inverse = square
        expect_zero(det - determinant(a))
        expect_zero(trace - Add(*(row[i] for i, row in enumerate(a))))
        if inverse is not None:
            _inverse(a, inverse, conditions)


_CHECKS: Mapping[str, Callable[[Rows, object, Conditions], None]] = MappingProxyType({
    "arithmetic": lambda a, answer, _: _expect_equal(answer, a),
    "transpose": lambda a, answer, _: _expect_equal(answer, tuple(zip(*a))),
    "trace": lambda a, answer, _: expect_zero(answer - Add(*(row[i] for i, row in enumerate(a)))),
    "det": lambda a, answer, _: expect_zero(answer - determinant(a)),
    "inv": _inverse,
    "rank": _check_rank,
    "rref": lambda a, answer, conditions: _check_rref(a, *answer, conditions),
    "eigenvalues": _check_spectrum,
    "eigenvectors": _check_eigenvectors,
    "inspect": _inspected,
})
MATRIX_OPERATIONS = (*(f"matrix_{name}" for name in _CHECKS), "matrix_solve_linear")


def _values(answer: object) -> list[Expr]:
    if type(answer) is tuple:
        return [value for item in answer for value in _values(item)]
    return [answer] if isinstance(answer, Expr) else []


def check_matrix(claim: Claim) -> Verdict:
    command: SafeMatrixCommand = claim.problem
    method = Method.MATRIX_IDENTITY
    try:
        if command.restrictions is None:
            raise Undecided(Reason.DOMAIN)
        if command.operation == "solve_linear":
            return check_equations(_as_equations(claim))
        a = _operand(command.source)
        conditions = Conditions(claim)
        conditions.grant(command.restrictions)
        (answer,) = claim.candidates
        doubt: Undecided | None = None  # an undecided denominator must not hide a wrong entry
        try:
            conditions.require_defined(*_values(answer))
        except Undecided as exc:
            doubt = exc
        _CHECKS[command.operation](a, answer, conditions)
        if doubt is not None:
            raise doubt
    except Disproven as exc:
        return Verdict(Status.DISPROVEN, method, exc.args[0])
    except Undecided as exc:
        return inconclusive(exc.args[0], method=method)
    return Verdict(Status.VERIFIED, method, Evidence.EXACT,
                   assumptions=conditions.assumptions(), proven=tuple(conditions.proven))


def _as_equations(claim: Claim) -> Claim:
    """A*x = b row by row, recomputed from the syntax trees."""
    command: SafeMatrixCommand = claim.problem
    a, b = _operand(command.source), _operand(command.rhs_source)
    unknowns = unknown_symbols(command)
    equations = tuple(
        (Add(*(x * v for x, v in zip(row, unknowns, strict=True))), value) for row, (value,) in zip(a, b, strict=True))
    return replace(claim, problem=EquationProblem(equations, unknowns, command.restrictions))


def unknown_symbols(command: SafeMatrixCommand) -> tuple[Symbol, ...]:
    return tuple(Symbol(f"{command.variable}{i + 1}") for i in range(command.matrix.cols))


def certify_matrix(claim: Claim) -> bool:
    """Linear systems: all solutions, or none. Inverse: none, because the matrix is singular."""
    command: SafeMatrixCommand = claim.problem
    if command.restrictions is None:
        return False
    try:
        if any(decided(item.base).outcome is Zero.ZERO for item in command.restrictions):
            return False  # nowhere defined: there is no matrix to speak about
        if claim.asserts is Assertion.NONE and not all(
                decided(item.base).outcome in (Zero.NONZERO, Zero.NOT_IDENTICALLY_ZERO) for item in claim.stated):
            return False  # under an impossible condition everything would be "proven"
        if command.operation == "solve_linear":
            return certify_equations(_as_equations(claim))
        return (command.operation == "inv" and claim.asserts is Assertion.NONE and not claim.stated
                and certainly(determinant(_operand(command.source)), Zero.ZERO))
    except (Disproven, Undecided):
        return False
