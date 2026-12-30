"""Matrix answers with the parameter values for which they hold (Task 03A-4).

SymPy treats a symbolic pivot as nonzero: it gives rank 2 for [[a, 1], [1, 1]] although the rank is 1
at a = 1. ``solve_matrix`` keeps SymPy's answer and adds the conditions under which it is right:

- rank, RREF and A*x = b: one minor that is not zero (the simplest one found; a constant if possible)
- inverse: the determinant
- eigenvalues and eigenvectors: different values, independent vectors, no larger eigenspace
- any answer: its own denominators

A condition may exclude more points than necessary. Conditions that follow from the domain of the
input or from each other are left out. ``matrix_check`` verifies all of it independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from types import SimpleNamespace
from typing import Any

from sympy import (
    E, Expr, ImmutableMatrix, Matrix, Pow, Symbol, cancel, count_ops, eye, log, preorder_traversal, simplify,
)

from mathbridge.execution.equation_check import minors
from mathbridge.execution.exact_check import implied, vanishing_part
from mathbridge.execution.matrix_check import unknown_symbols
from mathbridge.execution.solver_equations import check_restrictions_statically
from mathbridge.parser.builder import DomainRestriction
from mathbridge.parser.matrices import SafeMatrixCommand
from mathbridge.solver.matrix_solver import solve_matrix_problem


@dataclass
class MatrixResult:
    data: dict[str, Any]      # as returned by solve_matrix_problem
    candidates: tuple = ()    # the raw answer in the form that matrix_check expects; () if none exists
    conditions: list[DomainRestriction] = field(default_factory=list)


def _normal(expr: Expr) -> Expr:
    return cancel(expr) if expr.is_rational_function() else simplify(expr)  # cancel: canonical and fast


class _Conditions:
    def __init__(self, given: tuple[DomainRestriction, ...]) -> None:
        self._given = given
        self._seen: set[Expr] = set()  # all entries of an inverse share one large denominator
        self.found: list[DomainRestriction] = []

    def add(self, *bases: Expr) -> None:
        for base in bases:
            if base in self._seen:
                continue
            self._seen.add(base)
            base = vanishing_part(_normal(base))
            if base.free_symbols and not implied(base, (*self._given, *self.found)):
                self.found.append(DomainRestriction(base))

    def add_poles(self, *values: Expr) -> None:
        for value in values:
            for item in preorder_traversal(value):
                if isinstance(item, Pow) and item.base != E and not (item.exp.is_Rational and item.exp > 0):
                    self.add(item.base)
                elif isinstance(item, log):
                    self.add(item.args[0])

    def add_one_of(self, bases) -> None:
        """Enough that one of the bases is not zero: take a constant, else the simplest."""
        usable = []
        for base in bases:
            base = vanishing_part(_normal(base))
            if base == 0:
                continue
            if not base.free_symbols or implied(base, (*self._given, *self.found)):
                return
            usable.append(base)
        if usable:
            self.found.append(DomainRestriction(min(usable, key=lambda base: (count_ops(base), str(base)))))


def _rows(matrix: Matrix) -> tuple:
    return tuple(tuple(matrix.row(i)) for i in range(matrix.rows))


def solve_matrix(command: SafeMatrixCommand) -> MatrixResult:
    check_restrictions_statically(command.restrictions or ())
    op, matrix = command.operation, Matrix(command.matrix)
    conditions = _Conditions(command.restrictions or ())
    if op == "inv" and simplify(matrix.det()) == 0:
        return MatrixResult({"op": op, "answer": None})
    rhs = None if command.rhs is None else (str(command.variable), Matrix(command.rhs))
    data = solve_matrix_problem(SimpleNamespace(lhs=matrix, matrix_op=op, matrix_rhs=rhs), SimpleNamespace())
    answer = data["answer"]
    symbolic = bool(command.matrix.free_symbols or (command.rhs is not None and command.rhs.free_symbols))
    result = MatrixResult(data, conditions=conditions.found)

    if op == "solve_linear":
        _linear(command, answer, result, conditions if symbolic else None)
        return result
    if op == "eigenvalues":
        candidate: Any = tuple((value, int(m)) for value, m in answer.items())
    elif op == "eigenvectors":
        candidate = tuple((value, int(m), tuple(tuple(v) for v in vectors)) for value, m, vectors in answer)
    elif op == "rank":
        candidate = int(answer)
    elif op == "rref":
        candidate = (_rows(answer), tuple(int(p) for p in data["pivots"]))
    elif op == "inspect":
        summary = data["summary"]
        inverse = _rows(summary["inverse"]) if "inverse" in summary else None
        square = (summary["det"], summary["trace"], inverse) if "det" in summary else ()
        candidate = (_rows(answer), int(summary["rank"]), *square)
    else:
        candidate = _rows(answer) if isinstance(answer, (Matrix, ImmutableMatrix)) else answer
    result.candidates = (candidate,)
    if not symbolic:
        return result

    if op == "inv":
        conditions.add(data["det"])
        conditions.add_poles(*answer)
    elif op == "rank":
        conditions.add_one_of(minors(matrix, candidate))
    elif op == "rref":
        conditions.add_one_of(minors(matrix, len(data["pivots"]), candidate[1]))
        conditions.add_poles(*answer)
    elif op == "inspect":
        conditions.add_one_of(minors(matrix, candidate[1]))
        conditions.add_poles(*(data["summary"].get("inverse") or ()))
    elif op in ("eigenvalues", "eigenvectors"):
        values = [item[0] for item in candidate]
        conditions.add_poles(*values)
        conditions.add(*(p - q for p, q in combinations(values, 2)))
        if op == "eigenvectors":
            _eigenspaces(matrix, candidate, conditions)
    else:
        conditions.add_poles(*(answer if isinstance(answer, (Matrix, ImmutableMatrix)) else (answer,)))
    return result


def _eigenspaces(matrix: Matrix, spaces: tuple, conditions: _Conditions) -> None:
    for value, multiplicity, vectors in spaces:
        conditions.add_poles(*(entry for vector in vectors for entry in vector))
        conditions.add_one_of(minors(Matrix(vectors).T, len(vectors)))
        if len(vectors) < multiplicity:  # defective: true only while A - value*I keeps its rank
            conditions.add_one_of(minors(matrix - value * eye(matrix.rows), matrix.rows - len(vectors)))


def _linear(
    command: SafeMatrixCommand, answer: Matrix | None, result: MatrixResult, conditions: _Conditions | None
) -> None:
    matrix = Matrix(command.matrix)
    if answer is None:
        if conditions is not None:
            augmented = matrix.row_join(Matrix(command.rhs))
            conditions.add_one_of(minors(augmented, matrix.rank() + 1))
        return
    unknowns: tuple[Symbol, ...] = unknown_symbols(command)
    solved = tuple(k for k, v in enumerate(unknowns) if answer[k] != v)
    result.candidates = (tuple((unknowns[k], answer[k]) for k in solved),)
    if conditions is not None:
        conditions.add_one_of(minors(matrix, len(solved), solved))
        conditions.add_poles(*answer)
