"""Derivations for verified answers (Task 03A-7). Contract: ``reasoning``.

``explain`` starts from what the parser read and applies transformations that are certified one by one: SymPy
may propose a common denominator, factors or a cancelled form, but a step is only shown if a check that does
not depend on the proposal confirms it (``exact_zero``, multiplying out, a recorded matrix of row operations,
differentiation). For definite integrals and limits the steps are the verifier's own computation
(``Verdict.trace``), which counts only if the verifier arrives at it again (``_confirmed_trace``).

A derivation counts only if it ends at exactly the verified answer. Otherwise all its steps are dropped: an
answer that was found in another way must not look as if it was derived here. A condition that a step needs
has to follow from the assumptions of the verdict and the domain of the input; there are no new ones.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from itertools import combinations
from types import MappingProxyType

from sympy import (
    QQ, Add, Basic, Derivative, Expr, ImmutableMatrix, Integer, Integral, Limit, Mul, Piecewise, Poly, Pow, Subs,
    Symbol, Tuple, cancel, cos, exp, fraction, log, oo, sin, sqrt, together,
)

from mathbridge.execution.calculus_check import is_entire, ode_coefficients
from mathbridge.execution.equation_check import EquationProblem, is_excluded, substituted
from mathbridge.execution.exact_check import (
    Disproven, Undecided, certainly, implied, never_zero, same_value, vanishing_part,
)
from mathbridge.execution.exact_zero import Zero, numerator_coefficients, requirements
from mathbridge.execution.expansion import sign
from mathbridge.execution.integral_check import IntegralCase, Integration, Piece, check_definite, is_derivative
from mathbridge.execution.limit_check import Side, check_limit
from mathbridge.execution.matrix_check import (
    Rows, as_equations, characteristic, determinant, identity, operand, product, unknown_symbols,
)
from mathbridge.execution.reasoning import (
    MAX_STEPS, Derivation, Gap, Kind, Label, Limitation, Line, Reasoning, Relation, Rule, Step,
)
from mathbridge.execution.verdict import Assertion, Claim, Completeness, Method, Reason, Scope, Status, Verdict
from mathbridge.parser import grammar as g
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.commands import SafeCommand
from mathbridge.parser.matrices import MatrixSource, SafeMatrixCommand
from mathbridge.parser.ode import SafeODE

MAX_POLYNOMIAL_DEGREE = 12
MAX_SYMBOLIC_DEGREE = 4
MAX_SHOWN_STAGES = 4   # of a row reduction; more are combined into one step
MAX_EVIDENCE_LINES = 12

Coefficients = dict[tuple[int, ...], Expr]


class _NoDerivation(Exception):
    """``args[0]`` is the Gap."""


class _Unfinished(Exception):
    """The steps so far are right but do not reach the answer."""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def explain(claim: Claim, verdict: Verdict, domain: tuple[str, ...] | None = None) -> tuple[Reasoning, ...]:
    """The reasoning, and a shorter version without the derivation if there is one.

    ``domain``: restrictions already shown with the answer, for problems that do not carry their own."""
    if verdict.status is Status.DISPROVEN:
        raise ValueError("a disproven answer is not explained")
    if domain is None:
        domain = domain_of(claim)
    given = Step(Kind.GIVEN, Rule.PROBLEM, Relation.GIVEN, _problem_lines(claim), conditions=domain or ())
    if verdict.status is not Status.VERIFIED:
        return (Reasoning(verdict.status, Derivation.UNAVAILABLE, Gap.NOT_VERIFIED, (given,), claim.conditions,
                          domain, verdict.completeness, (Limitation.NOT_VERIFIED,)),)

    work = _Work(claim, verdict, domain or ())
    work.trace = _confirmed_trace(claim, verdict)
    gap: Gap | None = None
    try:
        route = _ROUTES.get(claim.operation)
        if route is None:
            raise _NoDerivation(Gap.NO_METHOD)
        route(work)
        status = Derivation.COMPLETE
    except _Unfinished:
        status, gap = (Derivation.PARTIAL if work.steps else Derivation.UNAVAILABLE), Gap.NO_METHOD
    except _NoDerivation as exc:
        status, gap = Derivation.UNAVAILABLE, exc.args[0]
    except (Undecided, Disproven) as exc:  # some certificate failed: nothing of it is shown
        too_large = exc.args[0] in (Reason.TOO_LARGE, Reason.BUDGET)
        status, gap = Derivation.UNAVAILABLE, Gap.TOO_LARGE if too_large else Gap.NO_METHOD
    steps = work.steps if status is not Derivation.UNAVAILABLE else []

    def assembled(derivation: Derivation, reason: Gap | None, middle: list[Step]) -> Reasoning:
        ends = work.ends or [len(middle)]
        answer = replace(_answer(work), sources=tuple(ends) if derivation is Derivation.COMPLETE else (0,))
        evidence, limitations = (), _limitations(claim, verdict)
        if work.trace is None:
            limitations += (Limitation.EVIDENCE,)
        else:
            evidence = (replace(_evidence(work), sources=(0, len(middle) + 1)),)
        return Reasoning(verdict.status, derivation, reason, (given, *middle, answer, *evidence), verdict.assumptions,
                         domain, verdict.completeness, limitations)

    short = assembled(Derivation.UNAVAILABLE, Gap.TOO_LARGE, [])
    if not steps:
        return (replace(short, gap=gap or Gap.NO_METHOD),)
    if len(steps) + 3 > MAX_STEPS:
        return (short,)
    return assembled(status, gap, steps), short


def domain_of(claim: Claim) -> tuple[str, ...] | None:
    """Where the input as written is undefined; None if that was not determined."""
    found = getattr(claim.problem, "restrictions", None)
    return None if found is None else tuple(dict.fromkeys(str(item) for item in found if item.base.free_symbols))


def _confirmed_trace(claim: Claim, verdict: Verdict) -> tuple | None:
    """The trace, if the verifier arrives at exactly this one from the problem and the answer; else None.

    The expensive part of an integral is to find the antiderivatives. Those of the trace are only proposals,
    like SymPy's: ``check_definite`` differentiates them and computes paths, cases, values and sums itself."""
    trace = verdict.trace
    if claim.operation == "limit":
        again = check_limit(claim)
    elif claim.operation in ("definite_integral", "definite_multiple_integral"):
        proposals: dict[tuple[Expr, Symbol], dict[Expr, None]] = {}
        for case in trace:
            for item in case.integrations if isinstance(case, IntegralCase) else ():
                for piece in item.pieces if isinstance(item, Integration) else ():
                    if isinstance(piece, Piece) and isinstance(piece.primitive, Expr):
                        proposals.setdefault((piece.integrand, item.variable), {})[piece.primitive] = None
        again = check_definite(claim, lambda *question: list(proposals.get(question, ())))
    else:
        return ()  # not used
    confirmed = (again.status is Status.VERIFIED and again.trace == trace
                 and set(again.assumptions) <= set(verdict.assumptions))
    return again.trace if confirmed else None


def _limitations(claim: Claim, verdict: Verdict) -> tuple[Limitation, ...]:
    found = []
    if verdict.completeness is Completeness.NOT_GUARANTEED and claim.asserts is Assertion.SOLUTIONS:
        found.append(Limitation.MORE_SOLUTIONS)
    if verdict.scope is Scope.LOCAL:
        found.append(Limitation.LOCAL)
    if any(isinstance(item, Basic) and item.has(Integral) for item in claim.candidates):
        found.append(Limitation.UNEVALUATED)
    return tuple(found)


class _Work:
    """The verified claim, and the derivation as far as it is certified."""

    def __init__(self, claim: Claim, verdict: Verdict, domain: tuple[str, ...]) -> None:
        self.claim, self.verdict = claim, verdict
        self.trace: tuple | None = None  # confirmed
        self.steps: list[Step] = []
        self.ends: list[int] = []  # where the answer comes from, if not only from the last step
        restrictions = getattr(claim.problem, "restrictions", None) or ()
        self._facts = tuple(item for item in (*claim.stated, *restrictions) if isinstance(item, DomainRestriction))
        bound = set(claim.problem.variables) if isinstance(claim.problem, SafeCommand) and (
            claim.problem.point is not None or claim.problem.bounds or claim.problem.multi_bounds) else set()
        # x is not a variable of the value of a limit or definite integral: "x != 0" says nothing about it.
        about = {str(item) for item in restrictions if not item.base.free_symbols & bound}
        self.domain = domain
        self.conditions = tuple(dict.fromkeys((*verdict.assumptions, *(text for text in domain if text in about))))

    def add(self, rule: Rule, relation: Relation, *lines: Line, join: str = "and",
            conditions: tuple[str, ...] = (), case: tuple[str, ...] = (), sources: tuple[int, ...] = ()) -> None:
        """Without ``sources`` the step continues the one before it. Step 0 is the problem."""
        sources = sources or (len(self.steps),)
        self.steps.append(Step(Kind.DERIVATION, rule, relation, lines, join, sources, conditions, case))

    def exclude(self, *lines: Line) -> None:
        """Values from the last step that the domain rules out: the answer needs both steps."""
        self.ends = [len(self.steps), len(self.steps) + 1]
        self.add(Rule.EXCLUDED, Relation.FOLLOWS, *lines, conditions=self.domain, sources=(0, len(self.steps)))

    def nonzero(self, base: Expr) -> tuple[str, ...]:
        """The conditions under which ``base`` does not vanish. Raises if the declared ones are not enough."""
        if never_zero(base):
            return ()
        if implied(base, self._facts) or str(DomainRestriction(vanishing_part(base))) in self.verdict.assumptions:
            return tuple(dict.fromkeys((*self.verdict.assumptions, *self.domain)))
        raise _NoDerivation(Gap.NO_METHOD)


def _require(holds: bool) -> None:
    if not holds:
        raise _NoDerivation(Gap.NO_METHOD)


def _require_zero(*residuals: Expr) -> None:
    _require(all(certainly(residual, Zero.ZERO) for residual in residuals))


# ---------------------------------------------------------------------------
# Equations in one variable
# ---------------------------------------------------------------------------


def _expression(coefficients: Coefficients, variables: tuple[Symbol, ...]) -> Expr:
    return Add(*(c * Mul(*(v**k for v, k in zip(variables, place))) for place, c in coefficients.items()))


def _standard_form(work: _Work, problem: EquationProblem) -> list[Coefficients]:
    """lhs - rhs = P/Q with Q != 0 on the domain, so lhs = rhs exactly if P = 0."""
    found, lines, conditions, changed = [], [], dict.fromkeys(work.domain), False
    for lhs, rhs in problem.equations:
        top, bottom = fraction(together(lhs - rhs))
        coefficients = numerator_coefficients(top, problem.variables)
        _require(coefficients is not None)
        numerator = _expression(coefficients, problem.variables)
        _require_zero(top - numerator, lhs - rhs - numerator / bottom)
        conditions.update(dict.fromkeys(work.nonzero(bottom)))
        changed |= rhs != 0 or numerator != lhs
        found.append(coefficients)
        lines.append(Line(numerator, Integer(0)))
    if changed:
        work.add(Rule.STANDARD_FORM, Relation.EQUIVALENT, *lines, conditions=tuple(conditions))
    return found


def _multiplied(factors: list[tuple[list[Expr], int]], lead: Expr) -> list[Expr]:
    """Coefficients (highest power first) of lead * product of factor^multiplicity."""
    result = [lead]
    for factor, multiplicity in factors:
        for _ in range(multiplicity):
            total = [Integer(0)] * (len(result) + len(factor) - 1)
            for i, p in enumerate(result):
                for j, q in enumerate(factor):
                    total[i + j] += p * q
            result = total
    return result


def _shown_product(lead: Expr, factors: list[tuple[Expr, int]]) -> Expr:
    parts = [factor if m == 1 else Pow(factor, m, evaluate=False) for factor, m in factors]
    parts = parts if lead == 1 else [lead, *parts]
    return parts[0] if len(parts) == 1 else Mul(*parts, evaluate=False)


def _roots(work: _Work, coefficients: list[Expr], variable: Symbol, known: list[Expr]) -> dict[Expr, int]:
    """All zeros with multiplicity, as steps from "polynomial = 0". ``known``: used for symbolic coefficients."""
    lead, degree = coefficients[0], len(coefficients) - 1
    _require(1 <= degree <= MAX_POLYNOMIAL_DEGREE)
    conditions = work.nonzero(lead)
    if degree == 1:
        root = -coefficients[1] / lead
        _require_zero(lead * root + coefficients[1])
        work.add(Rule.LINEAR, Relation.EQUIVALENT, Line(variable, root), conditions=conditions)
        return {root: 1}

    rational = all(c.is_Rational for c in coefficients)
    if rational:
        polynomial = Poly([QQ(c.p, c.q) for c in coefficients], variable, domain=QQ)
        content, found = polynomial.factor_list()
        factors = [(factor.all_coeffs(), int(m)) for factor, m in found]
    else:
        content, factors = lead, _linear_factors(coefficients, known)
        conditions = tuple(dict.fromkeys((*conditions, *work.conditions)))  # the roots may be fractions, too
    _require_zero(*(p - q for p, q in zip(_multiplied(factors, content), coefficients, strict=True)))
    if len(factors) > 1 or factors[0][1] > 1:
        shown = [(_expression({(len(f) - 1 - i,): c for i, c in enumerate(f)}, (variable,)), m) for f, m in factors]
        work.add(Rule.FACTOR, Relation.EQUIVALENT, Line(_shown_product(content, shown), Integer(0)),
                 conditions=conditions)
    if any(len(factor) > 3 for factor, _ in factors):
        raise _Unfinished  # no formula for degree 3 and more

    roots: dict[Expr, int] = {}
    for factor, multiplicity in factors:
        if len(factor) == 2:
            roots[-factor[1] / factor[0]] = multiplicity
        else:
            high, middle, low = factor
            distance = sqrt(middle**2 - 4 * high * low) / (2 * high)
            for root in (-middle / (2 * high) - distance, -middle / (2 * high) + distance):
                roots[root] = multiplicity
    _require_zero(*(p - q for p, q in zip(
        _multiplied([([Integer(1), -root], m) for root, m in roots.items()], lead), coefficients, strict=True)))
    quadratic = any(len(factor) == 3 for factor, _ in factors)
    work.add(Rule.QUADRATIC if quadratic else Rule.ZERO_PRODUCT, Relation.EQUIVALENT,
             *(Line(variable, root) for root in roots), join="or", conditions=conditions)
    return roots


def _linear_factors(coefficients: list[Expr], known: list[Expr]) -> list[tuple[list[Expr], int]]:
    """x - r for the verified solutions r, with the multiplicities that reproduce the polynomial."""
    lead, degree = coefficients[0], len(coefficients) - 1
    _require(degree <= MAX_SYMBOLIC_DEGREE and 1 <= len(known) <= degree)
    for cuts in combinations(range(1, degree), len(known) - 1):
        multiplicities = [end - start for start, end in zip((0, *cuts), (*cuts, degree))]
        factors = [([Integer(1), -root], m) for root, m in zip(known, multiplicities)]
        if all(certainly(p - q, Zero.ZERO) for p, q in zip(_multiplied(factors, lead), coefficients, strict=True)):
            return factors
    raise _NoDerivation(Gap.NO_METHOD)


def _expect_same(found: list[Expr], shown: list[Expr]) -> None:
    """Both lists contain the same values, without repetition."""
    left = list(shown)
    for value in found:
        match = next((other for other in left if same_value(value, other)), None)
        _require(match is not None)
        left.remove(match)
    _require(not left)


def _equation(work: _Work) -> None:
    claim, problem = work.claim, work.claim.problem
    _require(work.verdict.completeness is Completeness.PROVEN or claim.asserts is Assertion.NONE)
    (variable,) = problem.variables
    (coefficients,) = _standard_form(work, problem)
    if set(coefficients) == {(0,)}:
        _contradiction(work, coefficients[(0,)])
        _require(claim.asserts is Assertion.NONE)
        return
    degree = max(place[0] for place in coefficients)
    shown = [dict(pairs)[variable] for pairs in claim.candidates]
    roots = _roots(work, [coefficients.get((k,), Integer(0)) for k in range(degree, -1, -1)], variable, shown)
    outside = [root for root in roots if is_excluded(problem, {variable: root})]
    if outside:
        work.exclude(*(Line(variable, root, "!=") for root in outside))
    _expect_same([root for root in roots if root not in outside], shown)


def _contradiction(work: _Work, value: Expr) -> None:
    _require(certainly(value, Zero.NONZERO))
    work.add(Rule.CONTRADICTION, Relation.FOLLOWS, Line(value, Integer(0), "!="))


# ---------------------------------------------------------------------------
# Row reduction
# ---------------------------------------------------------------------------


def _require_equal(found: Rows, expected: Rows) -> None:
    _require_zero(*(p - q for row, other in zip(found, expected, strict=True) for p, q in zip(row, other, strict=True)))


def _matrix(rows: Rows) -> ImmutableMatrix:
    return ImmutableMatrix([list(row) for row in rows])


@dataclass(frozen=True)
class _Reduction:
    stages: tuple[Rows, ...]  # after every column that needed work
    factor: Expr              # determinant(last stage) = factor * determinant(original)
    pivots: tuple[int, ...]


def _reduced(rows: Rows, columns: int, full: bool) -> _Reduction:
    """Gauss (``full``: Gauss-Jordan) on the first ``columns`` columns, which must be rational.

    Every stage is certified: it is T * (stage before) with a recorded invertible T, multiplied out again."""
    _require(all(entry.is_Rational for row in rows for entry in row[:columns]))
    size, width = len(rows), len(rows[0])
    current, stages, pivots, factor = rows, [], [], Integer(1)
    for column in range(columns):
        top = len(pivots)
        work = [[*row, *unit] for row, unit in zip(current, identity(size))]
        found = next((i for i in range(top, size) if work[i][column] != 0), None)
        if found is None:
            continue
        pivots.append(column)
        work[top], work[found] = work[found], work[top]
        if full:
            work[top] = [entry / work[top][column] for entry in work[top]]
        for i in range(0 if full else top + 1, size):
            if i != top and work[i][column] != 0:
                ratio = work[i][column] / work[top][column]
                work[i] = [p - ratio * q for p, q in zip(work[i], work[top])]
        following = tuple(tuple(row[:width]) for row in work)
        transform = tuple(tuple(row[width:]) for row in work)
        if transform == identity(size):
            continue
        change = determinant(transform)
        _require(change != 0)
        _require_equal(product(transform, current), following)
        factor *= change
        current = following
        stages.append(following)
    return _Reduction(tuple(stages), factor, tuple(pivots))


def _show_stages(work: _Work, reduction: _Reduction, relation: Relation = Relation.FOLLOWS) -> None:
    stages = reduction.stages
    if len(stages) > MAX_SHOWN_STAGES:  # a product of invertible matrices is invertible
        work.add(Rule.ROW_REDUCTIONS, relation, Line(_matrix(stages[-1])))
        return
    for stage in stages:
        work.add(Rule.ROW_REDUCTION, relation, Line(_matrix(stage)))


def _system(work: _Work) -> None:
    claim = work.claim
    matrix_problem = isinstance(claim.problem, SafeMatrixCommand)
    problem: EquationProblem = as_equations(claim).problem if matrix_problem else claim.problem
    _require(work.verdict.completeness is Completeness.PROVEN or claim.asserts is Assertion.NONE)
    if matrix_problem:
        _show_operand(work, claim.problem.source, _A)
        _show_operand(work, claim.problem.rhs_source, _B)
        rows = tuple(a + b for a, b in zip(operand(claim.problem.source), operand(claim.problem.rhs_source)))
    else:
        rows = _augmented(work, problem)
    before = tuple(range(1, len(work.steps) + 1)) if matrix_problem else ()  # A and b may both be computed
    work.add(Rule.AUGMENTED, Relation.EQUIVALENT, Line(Label("[A | b]", r"\left[A \mid b\right]"), _matrix(rows)),
             sources=before)

    variables, size = problem.variables, len(problem.variables)
    reduction = _reduced(rows, size, full=True)
    _show_stages(work, reduction, Relation.EQUIVALENT)
    last = reduction.stages[-1] if reduction.stages else rows
    rest = [row[size] for row in last[len(reduction.pivots):]]
    impossible = next((value for value in rest if certainly(value, Zero.NONZERO)), None)
    if impossible is not None:
        _contradiction(work, impossible)
        _require(claim.asserts is Assertion.NONE)
        return
    _require_zero(*rest)
    values = {}
    for row, pivot in zip(last, reduction.pivots):
        free = Add(*(row[j] * variables[j] for j in range(size) if j not in reduction.pivots))
        values[variables[pivot]] = row[size] - free
    if values:
        work.add(Rule.READ_OFF, Relation.EQUIVALENT, *(Line(v, value) for v, value in values.items()))
    if claim.asserts is Assertion.NONE:
        _require(len(values) == size and is_excluded(problem, values))
        work.exclude(Line(Tuple(*values), Tuple(*values.values()), "!="))
        return
    (candidate,) = map(dict, claim.candidates)
    _require(candidate.keys() == values.keys())
    _require_zero(*(values[v] - candidate[v] for v in values))


def _augmented(work: _Work, problem: EquationProblem) -> Rows:
    size = len(problem.variables)
    equations = _standard_form(work, problem)
    _require(all(sum(place) <= 1 for found in equations for place in found))
    units = identity(size)
    return tuple((*(found.get(tuple(map(int, unit)), Integer(0)) for unit in units),
                  -found.get((0,) * size, Integer(0))) for found in equations)


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------

_A, _B = Label("A", "A"), Label("b", "b")


def _show_operand(work: _Work, source: MatrixSource, name: Label) -> None:
    if not _is_literal(source):
        work.add(Rule.OPERANDS, Relation.EQUAL, Line(name, _matrix(operand(source))),
                 conditions=work.conditions, sources=(0,))


def _is_literal(source: MatrixSource) -> bool:
    return isinstance(source.node, g.Symbol) and len(source.literals) == 1


def _matrix_route(route: Callable[[_Work, Rows, object], None]) -> Callable[[_Work], None]:
    def run(work: _Work) -> None:
        command: SafeMatrixCommand = work.claim.problem
        _show_operand(work, command.source, _A)
        route(work, operand(command.source), work.claim.candidates[0] if work.claim.candidates else None)
    return run


def _determinant(work: _Work, a: Rows, answer: Expr) -> None:
    reduction = _reduced(a, len(a), full=False)
    _show_stages(work, reduction)
    last = reduction.stages[-1] if reduction.stages else a
    _require(all(last[i][j] == 0 for i in range(len(a)) for j in range(i)) and reduction.factor in (1, -1))
    value = Mul(*(last[i][i] for i in range(len(a)))) / reduction.factor
    _require_zero(value - answer)
    work.add(Rule.DIAGONAL_PRODUCT, Relation.FOLLOWS, Line(_NAMES["det"], value))


def _rank(work: _Work, a: Rows, answer: int) -> None:
    reduction = _reduced(a, len(a[0]), full=False)
    _show_stages(work, reduction)
    last = reduction.stages[-1] if reduction.stages else a
    count = sum(any(entry != 0 for entry in row) for row in last)
    _require(count == len(reduction.pivots) == answer)
    work.add(Rule.COUNT_ROWS, Relation.FOLLOWS, Line(_NAMES["rank"], Integer(count)))


def _rref(work: _Work, a: Rows, answer: tuple[Rows, tuple[int, ...]]) -> None:
    reduction = _reduced(a, len(a[0]), full=True)
    _require_equal(reduction.stages[-1] if reduction.stages else a, answer[0])
    _show_stages(work, reduction)


def _inverse(work: _Work, a: Rows, answer: Rows | None) -> None:
    size = len(a)
    if answer is None:
        reduction = _reduced(a, size, full=False)
        _show_stages(work, reduction)
        _require(len(reduction.pivots) < size)
        work.add(Rule.ZERO_ROW, Relation.FOLLOWS, Line(_NAMES["det"], Integer(0)))
        return
    rows = tuple(row + unit for row, unit in zip(a, identity(size)))
    work.add(Rule.AUGMENTED_IDENTITY, Relation.FOLLOWS, Line(Label("[A | I]", r"\left[A \mid I\right]"), _matrix(rows)))
    reduction = _reduced(rows, size, full=True)
    last = reduction.stages[-1] if reduction.stages else rows
    _require_equal(tuple(row[:size] for row in last), identity(size))
    _require_equal(tuple(row[size:] for row in last), answer)
    _show_stages(work, reduction)


def _trace(work: _Work, a: Rows, answer: Expr) -> None:
    entries = [row[i] for i, row in enumerate(a)]
    _require_zero(Add(*entries) - answer)
    work.add(Rule.DIAGONAL_SUM, Relation.EQUAL, Line(_NAMES["trace"], Add(*entries, evaluate=False)),
             conditions=work.conditions)


def _eigenvalues(work: _Work, a: Rows, answer: tuple) -> None:
    spectrum = {value: m for value, m, *_ in answer}
    t = _unused("t", *(entry for row in a for entry in row))
    coefficients = characteristic(a)
    polynomial = _expression({(len(a) - k,): c for k, c in enumerate(coefficients)}, (t,))
    label = Label(f"det({t}*I - A)", rf"\det\left({t} I - A\right)")
    work.add(Rule.CHARACTERISTIC, Relation.EQUAL, Line(label, polynomial), conditions=work.conditions)
    roots = _roots(work, coefficients, t, list(spectrum))
    _expect_same(list(roots), list(spectrum))
    for root, m in roots.items():
        _require(next(other for value, other in spectrum.items() if same_value(root, value)) == m)


def _eigenvectors(work: _Work, a: Rows, answer: tuple) -> None:
    _eigenvalues(work, a, answer)
    raise _Unfinished  # the vectors are only checked


def _unused(name: str, *expressions: Expr) -> Symbol:
    """A name that the problem does not use. Input names have one letter and maybe digits."""
    taken = {str(symbol) for expr in expressions for symbol in expr.free_symbols}
    while name in taken:
        name += "'"
    return Symbol(name)


# ---------------------------------------------------------------------------
# Antiderivatives and differential equations
# ---------------------------------------------------------------------------


def _antiderivative(work: _Work) -> None:
    command, (answer,) = work.claim.problem, work.claim.candidates
    (variable,) = command.variables
    integrand = command.expression
    terms = Add.make_args(integrand)
    primitives = [_term_primitive(term, variable) for term in terms]
    if None in primitives:  # (x + 1)^2 = x^2 + 2*x + 1
        coefficients = numerator_coefficients(integrand, (variable,))
        _require(coefficients is not None)
        expanded = _expression(coefficients, (variable,))
        _require(expanded != integrand)
        _require_zero(integrand - expanded)
        work.add(Rule.EXPAND, Relation.EQUAL, Line(integrand, expanded), conditions=work.conditions)
        terms = Add.make_args(expanded)
        primitives = [_term_primitive(term, variable) for term in terms]
        _require(None not in primitives)
    _require(all(is_derivative(primitive, term, variable) for primitive, term in zip(primitives, terms)))
    _require_zero(Add(*primitives) - answer)
    work.add(Rule.TERMWISE, Relation.SATISFIES, *(Line(Integral(term, variable), primitive)
                                                  for term, primitive in zip(terms, primitives)),
             conditions=work.conditions)


def _term_primitive(term: Expr, x: Symbol) -> Expr | None:
    """For c*x^n, c*exp(u), c*sin(u) and c*cos(u) with u = k*x + m."""
    factor, rest = term.as_independent(x, as_Add=False)
    if rest == 1:
        return factor * x
    if rest == x or isinstance(rest, Pow) and rest.base == x and rest.exp.is_Rational:
        power = Integer(1) if rest == x else rest.exp
        return factor * (log(x) if power == -1 else x ** (power + 1) / (power + 1))
    if isinstance(rest, (exp, sin, cos)):
        inner = rest.exp if isinstance(rest, exp) else rest.args[0]
        slope = inner.diff(x)
        if slope.is_Rational and slope != 0:
            return factor * {exp: exp, sin: lambda u: -cos(u), cos: sin}[rest.func](inner) / slope
    return None


def _ode(work: _Work) -> None:
    """Linear, homogeneous, with rational constant coefficients: only the exponents are derived."""
    ode: SafeODE = work.claim.problem
    _, found = ode_coefficients(ode)
    _require(bool(found) and all(sum(place) == 1 and c.is_Rational for place, c in found.items()))
    coefficients = [found.get(tuple(int(i == k) for i in range(ode.order + 1)), Integer(0))
                    for k in range(ode.order, -1, -1)]
    r = _unused("r", ode.lhs, ode.rhs)
    polynomial = _expression({(ode.order - i,): c for i, c in enumerate(coefficients)}, (r,))
    wave = exp(r * ode.variable)
    values = {Derivative(ode.function, (ode.variable, k)): r**k * wave for k in range(1, ode.order + 1)}
    values[ode.function] = wave
    inserted = substituted(ode.lhs, values) - substituted(ode.rhs, values)
    # ``found`` is the numerator of lhs - rhs, so there may be a constant factor: compare one value.
    sample = next({r: Integer(k)} for k in range(ode.order + 1) if polynomial.xreplace({r: Integer(k)}) != 0)
    ratio = substituted(inserted, {ode.variable: Integer(0), **sample}) / polynomial.xreplace(sample)
    _require(ratio.is_Rational and ratio != 0)
    _require_zero(inserted - ratio * polynomial * wave)
    work.add(Rule.EXPONENTIAL, Relation.FOLLOWS, Line(polynomial, Integer(0)), conditions=work.conditions)
    _roots(work, coefficients, r, [])
    raise _Unfinished


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------


def _limit(work: _Work) -> None:
    command, claim = work.claim.problem, work.claim
    _require(claim.asserts is Assertion.SOLUTIONS)
    (variable,), point, (answer,) = command.variables, command.point, claim.candidates
    if point in (oo, -oo):
        _limit_at_infinity(work, command, variable, answer)
        return
    function = command.expression
    if not _continuous(work, function, variable, point) and function.is_rational_function(variable):
        reduced = cancel(function)
        _require(reduced != function)
        _require_zero(function - reduced)
        work.add(Rule.CANCEL, Relation.EQUAL, Line(function, reduced),
                 conditions=tuple(dict.fromkeys((*work.verdict.assumptions, *work.domain))))
        function = reduced
    _require(_continuous(work, function, variable, point))
    value = substituted(function, {variable: point})
    _require_zero(value - answer)
    work.add(Rule.SUBSTITUTE, Relation.FOLLOWS, Line(_limit_object(command, function), value),
             conditions=work.conditions)


def _limit_object(command: SafeCommand, function: Expr) -> Limit:
    return Limit(function, command.variables[0], command.point, dir=command.direction)


def _continuous(work: _Work, function: Expr, variable: Symbol, point: Expr) -> bool:
    """A quotient of entire functions, with a denominator that does not vanish at the point."""
    needed = requirements(function)
    if needed is None:
        return False
    try:
        for base in needed:
            work.nonzero(substituted(base, {variable: point}))
    except (_NoDerivation, Undecided):
        return False
    top, bottom = fraction(together(function))
    return is_entire(top, {variable}, ()) and is_entire(bottom, {variable}, ())


def _limit_at_infinity(work: _Work, command: SafeCommand, variable: Symbol, answer: Expr) -> None:
    top, bottom = fraction(together(command.expression))
    parts = [numerator_coefficients(side, (variable,)) for side in (top, bottom)]
    _require(all(parts))
    _require_zero(command.expression - _expression(parts[0], (variable,)) / _expression(parts[1], (variable,)))
    (above, p), (below, q) = (max((place[0], c) for place, c in part.items()) for part in parts)
    conditions = work.nonzero(q)
    leading = p / q * variable ** (above - below)
    _require(leading != command.expression)  # nothing to show
    if above > below:
        _require(not (p / q).free_symbols)
        direction = sign(p / q) * (-1 if command.point == -oo and (above - below) % 2 else 1)
        _require(answer == direction * oo)
    else:
        _require_zero((p / q if above == below else Integer(0)) - answer)
    work.add(Rule.LEADING_TERMS, Relation.EQUAL,
             Line(_limit_object(command, command.expression), _limit_object(command, leading)),
             conditions=conditions)


# ---------------------------------------------------------------------------
# Definite integrals: the computation of the verifier
# ---------------------------------------------------------------------------


def _definite(work: _Work) -> None:
    (answer,) = work.claim.candidates or (None,)
    shown = [value for value, _ in answer.args] if isinstance(answer, Piecewise) else [answer]
    if work.trace is None:
        raise _NoDerivation(Gap.FAILED)
    cases: tuple[IntegralCase, ...] = work.trace
    _require(bool(cases) and all(case.answer in shown for case in cases))
    for case in cases:
        for index, item in enumerate(case.integrations):
            # An inner integral is only computed for values of the outer variables on their paths.
            texts = (*(f"{symbol} = {value}" for symbol, value in case.given), *map(str, case.excluded),
                     *(f"{outer.variable} from {outer.low} to {outer.high}" for outer in case.integrations[index + 1:]))
            rule, lines = _integration(item)
            work.add(rule, Relation.EQUAL if item.value is not None else Relation.FOLLOWS, *lines,
                     conditions=work.conditions, case=texts)
            if index == 0:  # every case starts from the problem
                work.steps[-1] = replace(work.steps[-1], sources=(0,))
        work.ends.append(len(work.steps))
    if any(case.answer in (oo, -oo) for case in cases):
        raise _Unfinished  # the steps show that it diverges, not the sign


def _integration(item: Integration) -> tuple[Rule, list[Line]]:
    v = item.variable
    whole = Integral(item.integrand, (v, item.low, item.high))
    if not item.pieces:
        return Rule.ZERO_WIDTH, [Line(whole, Integer(0))]
    if item.value is None:
        piece = next(piece for piece in item.pieces if piece.at_low is None or piece.at_high is None)
        end = piece.low if piece.at_low is None else piece.high
        return Rule.DIVERGES, [Line(Derivative(piece.primitive, v), piece.integrand), Line(v, end, "->")]
    lines = dict.fromkeys(Line(Derivative(piece.primitive, v), piece.integrand) for piece in item.pieces)
    if len(item.pieces) > 1 or item.pieces[0].low != item.low:
        parts = [Line(Integral(piece.integrand, (v, piece.low, piece.high)), piece.at_high - piece.at_low)
                 for piece in item.pieces]
        return Rule.SPLIT, [*lines, *parts, Line(whole, item.value)]
    (piece,) = item.pieces
    ends = []
    for end, value, side in ((piece.high, piece.at_high, "-"), (piece.low, piece.at_low, "+")):
        at_end = Limit(piece.primitive, v, end, dir=side) if piece.limits else Subs(piece.primitive, v, end)
        ends.append(Line(at_end, value))
    return Rule.FUNDAMENTAL_LIMITS if piece.limits else Rule.FUNDAMENTAL, [*lines, *ends, Line(whole, item.value)]


_ROUTES: Mapping[str, Callable[[_Work], None]] = MappingProxyType({
    "solve": _equation, "solve_system": _system, "matrix_solve_linear": _system,
    "matrix_det": _matrix_route(_determinant), "matrix_rank": _matrix_route(_rank),
    "matrix_rref": _matrix_route(_rref), "matrix_inv": _matrix_route(_inverse),
    "matrix_trace": _matrix_route(_trace), "matrix_eigenvalues": _matrix_route(_eigenvalues),
    "matrix_eigenvectors": _matrix_route(_eigenvectors),
    "indefinite_integral": _antiderivative, "ode": _ode, "limit": _limit,
    "definite_integral": _definite, "definite_multiple_integral": _definite,
})


# ---------------------------------------------------------------------------
# Problem, answer and evidence
# ---------------------------------------------------------------------------

_NAMES = {
    "det": Label("det(A)", r"\det A"), "trace": Label("trace(A)", r"\operatorname{tr} A"),
    "rank": Label("rank(A)", r"\operatorname{rank} A"), "rref": Label("rref(A)", r"\operatorname{rref} A"),
    "inv": Label("A^(-1)", "A^{-1}"), "transpose": Label("A^T", "A^{T}"), "arithmetic": _A,
}


def _problem_object(command: SafeCommand) -> Expr:
    """The integral or limit as an unevaluated object."""
    if command.operation == "limit":
        return _limit_object(command, command.expression)
    if command.bounds is not None:
        return Integral(command.expression, (command.variables[0], *command.bounds))
    if command.multi_bounds:
        return Integral(command.expression, *((v, *b) for v, b in zip(command.variables, command.multi_bounds)))
    return Integral(command.expression, *command.variables)


def _problem_lines(claim: Claim) -> tuple[Line, ...]:
    problem = claim.problem
    if isinstance(problem, EquationProblem):
        return tuple(Line(lhs, rhs) for lhs, rhs in problem.equations)
    if isinstance(problem, SafeODE):
        at = []
        for item in problem.initial_conditions:
            there = problem.function.func(item.point) if item.order == 0 else Subs(
                Derivative(problem.function, (problem.variable, item.order)), problem.variable, item.point)
            at.append(Line(there, item.value))
        return (Line(problem.lhs, problem.rhs), *at)
    if isinstance(problem, SafeMatrixCommand):
        return (*_operand_lines(problem.source, _A), *_operand_lines(problem.rhs_source, _B))
    if isinstance(problem, SafeCommand):
        return (Line(problem.expression if problem.operation in ("diff", "partial") else _problem_object(problem)),)
    return (Line(problem),) if isinstance(problem, Basic) else ()


def _operand_lines(source: MatrixSource | None, name: Label) -> list[Line]:
    """The matrices as written. Those of an expression are only numbered: A is not known yet."""
    if source is None:
        return []
    if _is_literal(source):
        return [Line(name, source.literals[0][1])]
    return [Line(Label(f"{name.text}{i + 1}", f"{name.latex}_{{{i + 1}}}"), matrix)
            for i, (_, matrix) in enumerate(source.literals)]


def _answer(work: _Work) -> Step:
    """What was verified, taken from the claim."""
    claim = work.claim
    proven = work.verdict.completeness is Completeness.PROVEN

    def step(rule: Rule, relation: Relation, *lines: Line, join: str = "and") -> Step:
        return Step(Kind.ANSWER, rule, relation, lines, join, (0,), work.conditions)

    if claim.asserts is Assertion.ALWAYS:
        return step(Rule.ALWAYS, Relation.FOLLOWS)
    if claim.asserts is Assertion.NONE:
        return step(Rule.NO_INVERSE if claim.operation == "matrix_inv" else Rule.NO_SOLUTION, Relation.FOLLOWS)
    if claim.asserts is Assertion.NO_VALUE:
        return step(Rule.NO_LIMIT if claim.operation == "limit" else Rule.NO_INTEGRAL, Relation.FOLLOWS)
    problem = claim.problem
    rule, relation = (Rule.ALL_SOLUTIONS, Relation.EQUIVALENT) if proven else (Rule.SOLUTIONS, Relation.SATISFIES)
    if isinstance(problem, SafeODE):
        return step(rule, relation, *(Line(problem.function, f) for f in claim.candidates), join="or")
    if isinstance(problem, EquationProblem) or claim.operation == "matrix_solve_linear":
        unknowns = problem.variables if isinstance(problem, EquationProblem) else unknown_symbols(problem)
        rows = [[dict(pairs).get(v, v) for v in unknowns] for pairs in claim.candidates]  # v = v: free
        lines = [Line(unknowns[0], *row) if len(row) == 1 else Line(Tuple(*unknowns), Tuple(*row)) for row in rows]
        return step(rule, relation, *lines, join="or")
    (answer,) = claim.candidates
    if isinstance(problem, SafeMatrixCommand):
        return step(Rule.VALUE, Relation.EQUAL, *_matrix_answer(problem.operation, answer))
    indefinite = claim.operation in ("indefinite_integral", "multiple_integral")
    return step(Rule.ANTIDERIVATIVE if indefinite else Rule.VALUE,
                Relation.SATISFIES if indefinite else Relation.EQUAL, Line(_problem_object(problem), answer))


def _matrix_answer(operation: str, answer: object) -> list[Line]:
    if operation in ("eigenvalues", "eigenvectors"):
        lines = []
        for value, m, *vectors in answer:
            name = Label(f"lambda (multiplicity {int(m)})", rf"\lambda\;(\text{{multiplicity }}{int(m)})")
            lines.append(Line(name, value))
            lines += [Line(Label("eigenvector", r"\text{eigenvector}"), _matrix(tuple((entry,) for entry in v)))
                      for v in (vectors[0] if vectors else ())]
        return lines
    if operation == "rref":
        return [Line(_NAMES["rref"], _matrix(answer[0]))]
    if operation == "inspect":
        matrix, rank, *square = answer
        lines = [Line(_A, _matrix(matrix)), Line(_NAMES["rank"], Integer(rank))]
        if square:
            det, trace, inverse = square
            lines += [Line(_NAMES["det"], det), Line(_NAMES["trace"], trace)]
            lines += [] if inverse is None else [Line(_NAMES["inv"], _matrix(inverse))]
        return lines
    return [Line(_NAMES[operation], _matrix(answer) if type(answer) is tuple else Integer(answer)
                 if type(answer) is int else answer)]


_MATRIX_EVIDENCE = {
    "inv": Rule.INVERSE_PRODUCT, "rank": Rule.RANK_MINORS, "rref": Rule.ROW_SPACE, "eigenvalues": Rule.SPECTRUM,
    "eigenvectors": Rule.EIGENVECTORS,
}


def _evidence(work: _Work) -> Step:
    """What the check of this operation establishes; see the docstrings of the ``*_check`` modules."""
    claim, method = work.claim, work.verdict.method
    problem = claim.problem
    lines: list[Line] = []
    if method is Method.CERTIFICATE:
        rule = Rule.CERTIFICATE
    elif method is Method.IDENTITY:
        rule = Rule.IDENTITY
        lines = [Line(lhs - rhs, Integer(0)) for lhs, rhs in problem.equations]
    elif isinstance(problem, SafeODE):
        rule, lines = Rule.SUBSTITUTED, _ode_evidence(problem, claim.candidates)
    elif method is Method.SUBSTITUTION:
        rule = Rule.SUBSTITUTED
        if isinstance(problem, EquationProblem):
            lines = [Line(Subs(lhs - rhs, tuple(v for v, _ in pairs), tuple(e for _, e in pairs)), Integer(0))
                     for pairs in claim.candidates if pairs for lhs, rhs in problem.equations]
    elif method is Method.DIFFERENTIATION:
        rule = Rule.DIFFERENTIATED
        lines = [Line(Derivative(claim.candidates[0], *problem.variables), problem.expression)]
    elif method is Method.MATRIX_IDENTITY:
        rule = _MATRIX_EVIDENCE.get(problem.operation, Rule.RECOMPUTED)
    elif method is Method.LOCAL_EXPANSION:
        rule, lines = _limit_evidence(problem, work.trace)
    elif method is Method.THEOREM:
        rule = Rule.DIVERGENT if claim.asserts is Assertion.NO_VALUE else Rule.ENDPOINTS
    else:
        raise _NoDerivation(Gap.FAILED)
    lines = lines if len(lines) <= MAX_EVIDENCE_LINES else []  # the text says the same about all of them
    return Step(Kind.EVIDENCE, rule, Relation.ESTABLISHED, tuple(lines), "and", (0,),
                tuple(dict.fromkeys((*work.verdict.assumptions, *work.domain))))


def _ode_evidence(ode: SafeODE, solutions: tuple[Expr, ...]) -> list[Line]:
    lines = []
    for solution in solutions:
        lines += [Line(Derivative(solution, (ode.variable, k)), solution.diff((ode.variable, k)))
                  for k in range(1, ode.order + 1)]
        lines += [Line(Subs(Derivative(solution, (ode.variable, item.order)) if item.order else solution,
                            ode.variable, item.point), item.value) for item in ode.initial_conditions]
    return lines


def _limit_evidence(command: SafeCommand, sides: tuple[Side, ...]) -> tuple[Rule, list[Line]]:
    if any(item.value is None for item in sides):
        return Rule.OSCILLATES, []
    lines = []
    for item in sides:
        value = item.value
        if item.infinite:
            if value.free_symbols:
                value = None  # the sign depends on the parameters; the answer states it
            else:
                value = sign(value) * oo
        there = Limit(command.expression, command.variables[0], command.point, dir=item.side)
        lines += [] if value is None else [Line(there, value)]
    return Rule.ONE_SIDED, lines
