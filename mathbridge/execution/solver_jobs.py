"""Trusted solver jobs that run inside the isolated worker (Task 02C-5).

    text  --route--> exactly one safe parser --> parsed SymPy objects --> one fixed handler
    LaTeX --parse_safe_latex----------------^

``solve_text``, ``solve_latex`` and their ``explain_`` variants are the only entry points. The parsed
objects are used directly: nothing is turned back into text and parsed again, there is no fallback to the
legacy parsers (their modules are not even imported) and no string reaches ``sympify``, ``eval`` or
``lambdify``.

Existing algorithms are reused where they are sound for already validated input (real-aware
differentiation/integration, limits, matrices). These parts of ``basic_solver`` are deliberately not
used: numeric quadrature (``lambdify`` executes generated code), reordering of integral bounds (the
safe parser has already fixed the order), ``conds="none"`` (drops convergence conditions) and
returning only the first ODE solution.

Result: a flat mapping of strings (the protocol's output format). Always present: ``operation``,
``status``, ``answer`` and ``answer_latex``. ``solutions``, ``conditions`` and
``domain_restrictions`` are JSON arrays in a string. Status values:

    solved            exact answer (equations: under ``conditions``, if any)
    conditional       exact answer that only holds under the conditions in it and in ``conditions``
                      (integrals and matrices; equations and systems keep their own status)
    no_closed_form    ``answer`` still contains an integral; ``approx`` is numeric if available
    identity / no_solution / no_solution_found / parametric    equations and linear systems
    infinite / does_not_exist / divergent / undefined          limits, integrals, inverses
    true / false      an equation without variables

``solutions_complete`` is "true" (and ``no_solution`` is used) only if every (complex) solution is
known to be listed: by the solver's argument (``solver_equations``; for ODEs: the equation is linear)
and by an independent certificate (``equation_check``, ``calculus_check``). Else it is "not_guaranteed"
(``sin(x) = 1/2`` lists two of infinitely many, ``y' = y^2`` misses y = 0).
``domain_restrictions``: where the expression or equation as written is undefined, for example
``x - 1 != 0`` for ``(x^2 - 1)/(x - 1)``. Not reported yet for derivatives, limits and
definite integrals (the checks of the last two take it into account).

``verification``: a JSON object, see ``verdict``. If a check disproves the answer, ``status`` is
"rejected" and only the fields that describe the input are kept.

``explain_text`` and ``explain_latex`` return the same fields and, if there is room, ``reasoning``: a JSON
object, see ``reasoning``. It is made after everything else, within its own time limit, and is left out or
reduced rather than changing or losing the answer. A rejected answer has none.

Errors: only the safe parser's own exceptions and ``UnsupportedProblemError`` become messages for
the user; anything else is an internal error (see ``worker._run``). Time and memory are bounded by
the worker's limits, the size of the answer by ``_check_size`` before it is printed.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Iterable

from sympy import (
    Abs, Derivative, Eq, Expr, Float, Integral, Limit, MatrixBase, N, Order, Rational, Symbol,
    dsolve, latex, nan, oo, simplify, zoo,
)
from sympy.core.random import seed as seed_sympy
from sympy.matrices.exceptions import MatrixError
from sympy.polys.polyerrors import BasePolynomialError

from mathbridge.execution import response_budget, soft_deadline
from mathbridge.execution.derivation import explain
from mathbridge.execution.equation_check import EquationProblem
from mathbridge.execution.exact_check import PathCondition
from mathbridge.execution.protocol import (
    MAX_OUTPUT_FIELDS, ExecutionResult, ExecutionStatus, ProtocolError, encode_response,
)
from mathbridge.execution.reasoning import MAX_REASONING_BYTES, Gap, encoded_size, without_steps
from mathbridge.execution.solver_equations import Restrictions, Solutions, solve_equation, solve_system
from mathbridge.execution.solver_errors import UnsupportedProblemError
from mathbridge.execution.solver_integrals import IntegralResult, definite, indefinite
from mathbridge.execution.solver_matrices import solve_matrix
from mathbridge.execution.soft_deadline import Failure
from mathbridge.execution.verdict import Assertion, Claim, Completeness, Reason, Status, Verdict, inconclusive
from mathbridge.execution.verification import CHECKS, verify
from mathbridge.parser.builder import (
    DomainRestriction, parse_domain_restrictions, parse_safe_equation, parse_safe_expression,
)
from mathbridge.parser.commands import SafeCommand, looks_like_command, parse_safe_command
from mathbridge.parser.latex import parse_safe_latex
from mathbridge.parser.limits import LimitExceededError, UndefinedExpressionError
from mathbridge.parser.matrices import SafeMatrixCommand, looks_like_matrix_input, parse_safe_matrix_command
from mathbridge.parser.ode import SafeODE
from mathbridge.parser.tokenizer import AmbiguousNotationError
from mathbridge.solver.basic_solver import _solve_limit, safe_real_diff

MAX_ANSWER_UNITS = 20_000    # expression nodes + number digits in one printed value
MAX_INTEGER_DIGITS = 4_000   # one number (Python refuses to print more than 4300 digits)
MAX_OUTPUT_CHARS = 200_000   # all fields together (the protocol allows 256 KiB)
MAX_REASONING_SECONDS = 1.0  # less than for verification: an answer that is ready must not be put at risk

# Command words of the existing app without a safe path yet: a clear answer instead of a syntax error.
_UNSUPPORTED_RE = re.compile(
    r"(?:taylor|maclaurin|series|graph3d|graph|plot3d|plot|factor|expand)(?=[ \t(]|$)", re.IGNORECASE
)
_SIMPLIFY_RE = re.compile(r"(?:simplify|evaluate)(?:[ \t]+|(?=\())", re.IGNORECASE)

# The parser reads exactly these as decimals ("2e3" too). Commands contain no other dot.
_DECIMAL_RE = re.compile(r"\.|\d[eE][+-]?\d")

Output = dict[str, str]


@dataclass(frozen=True, slots=True)
class _Case:
    """What verification needs besides the output: the problem as parsed and the raw results."""

    problem: Any
    candidates: tuple = ()
    conditions: tuple[DomainRestriction | PathCondition, ...] = ()
    decimal: bool = False
    asserts: Assertion | None = None  # None: follows from the status


# ---------------------------------------------------------------------------
# Bounded output
# ---------------------------------------------------------------------------


def _check_size(value: Any) -> None:
    """Reject a value that is too large to print, without printing it or its numbers."""
    units, stack = 0, [value]
    while stack:
        item = stack.pop()
        units += 1
        if isinstance(item, MatrixBase):
            stack.extend(item.flat())
        elif isinstance(item, Rational):
            digits = max(item.p.bit_length(), item.q.bit_length()) * 30103 // 100000
            if digits > MAX_INTEGER_DIGITS:
                units = MAX_ANSWER_UNITS + 1
            units += digits
        else:
            stack.extend(item.args)
        if units > MAX_ANSWER_UNITS:
            raise LimitExceededError("max_answer_size", "The answer is too large.")


def _text(value: Any) -> str:
    _check_size(value)
    if isinstance(value, MatrixBase):
        return "[" + ", ".join("[" + ", ".join(map(str, row)) + "]" for row in value.tolist()) + "]"
    return str(value)


def _latex(value: Any) -> str:
    _check_size(value)
    return latex(value)


def _json(items: Iterable[Any]) -> str:
    return json.dumps(list(items), ensure_ascii=False)


def _approximation(value: Any) -> Output:
    """15 significant digits for an exact, finite constant that is not an integer."""
    if not isinstance(value, Expr) or value.free_symbols or value.is_Integer or value.has(Float, oo, -oo, zoo, nan):
        return {}
    number = N(value, 15)
    return {"approx": _text(number)} if number.is_number and not number.has(Integral) else {}


def _result(operation: str, status: str, value: Any, **extra: str) -> Output:
    return {"operation": operation, "status": status, "answer": _text(value), "answer_latex": _latex(value), **extra}


def _message(operation: str, status: str, answer: str, **extra: str) -> Output:
    """A result without a mathematical value (no solution, does not exist, ...)."""
    return {"operation": operation, "status": status, "answer": answer, "answer_latex": f"\\text{{{answer}}}", **extra}


def _names(variables: Iterable[Symbol]) -> str:
    return ", ".join(str(v) for v in variables)


# ---------------------------------------------------------------------------
# Expressions and equations
# ---------------------------------------------------------------------------


def _domain(restrictions: Restrictions) -> Output:
    texts = dict.fromkeys(str(item) for item in restrictions if item.base.free_symbols)
    return {"domain_restrictions": _json(texts)} if texts else {}


def _expression(expr: Expr, restrictions: Restrictions) -> Output:
    value = simplify(expr)
    if value.has(nan, zoo):
        raise UndefinedExpressionError("The expression is undefined.")
    return _result("simplify", "solved", value, **_approximation(value), **_domain(restrictions))


def _bare_equation(lhs: Expr, rhs: Expr, restrictions: Restrictions) -> tuple[Output, _Case]:
    variables = sorted(lhs.free_symbols | rhs.free_symbols, key=str)
    if len(variables) > 1:
        raise AmbiguousNotationError("Several variables; say which one to solve for")
    if variables:
        return _equations(((lhs, rhs),), tuple(variables), restrictions)
    holds = simplify(lhs - rhs).equals(0)
    if holds is None:
        raise UnsupportedProblemError("The equality could not be decided")
    text = str(holds).lower()
    return (_message("equality_check", text, text, **_domain(restrictions)),
            _Case(EquationProblem(((lhs, rhs),), (), restrictions)))


def _equations(
    equations: tuple[tuple[Expr, Expr], ...], variables: tuple[Symbol, ...], restrictions: Restrictions
) -> tuple[Output, _Case]:
    problem = EquationProblem(equations, variables, restrictions)
    single = len(equations) == 1 and len(variables) == 1
    operation = "solve" if single else "solve_system"
    found: Solutions = (
        solve_equation(*equations[0], variables[0], restrictions) if single
        else solve_system(equations, variables, restrictions)
    )
    info = {"variables": _names(variables), **_domain(restrictions)}
    if found.identity:
        both = "both sides are" if single else "all sides are"
        return _message(operation, "identity", f"true wherever {both} defined", **info), _Case(problem)
    info["solutions_complete"] = "true" if found.complete else "not_guaranteed"
    conditions = tuple({str(item): item for item in found.conditions}.values())
    if conditions:
        info["conditions"] = _json(map(str, conditions))
    if not found.items:
        # Nothing is left. That is a proof only if the candidates were all solutions there could be.
        proven = found.complete and not found.conditions
        info["solutions_complete"] = "true" if proven else "not_guaranteed"
        status = "no_solution" if proven else "no_solution_found"
        return _message(operation, status, status.replace("_", " "), solutions="[]", **info), _Case(problem)

    solutions = [[(v, item[v]) for v in variables if v in item] for item in found.items]
    free = any(len(s) < len(variables) or any(e.has(Symbol) and e.free_symbols & set(variables) for _, e in s)
               for s in solutions)
    if single:
        listed: list[Any] = [_text(s[0][1]) for s in solutions]
        approximations = [_approximation(s[0][1]).get("approx") for s in solutions]
        if any(approximations):  # null: already an integer, or not a constant
            info["approximations"] = _json(approximations)
    else:
        listed = [{str(v): _text(e) for v, e in s} for s in solutions]
    return {
        "operation": operation, "status": "parametric" if free else "solved",
        "answer": "; ".join(", ".join(f"{v} = {_text(e)}" for v, e in s) for s in solutions),
        "answer_latex": r";\quad ".join(r",\; ".join(f"{_latex(v)} = {_latex(e)}" for v, e in s) for s in solutions),
        "solutions": _json(listed), **info,
    }, _Case(problem, tuple(map(tuple, solutions)), conditions)


# ---------------------------------------------------------------------------
# Calculus
# ---------------------------------------------------------------------------


def _derivative(command: SafeCommand) -> Output:
    sequence = command.variables * command.order
    value = simplify(safe_real_diff(command.expression, *sequence))
    if value.has(nan, zoo):
        raise UndefinedExpressionError("The derivative is undefined.")
    operation = "partial_derivative" if command.operation == "partial" else "derivative"
    info = {"variables": _names(sequence)}
    if command.expression.has(Abs):  # safe_real_diff: |x| of real numbers has the derivative sign(x)
        info["conditions"] = _json([f"{_names(sorted(command.expression.free_symbols, key=str))} real"])
    return _result(operation, "solved", value, **info)


def _numeric_integral(integral: Integral) -> Output:
    """mpmath quadrature through ``evalf``, given only if two precisions agree."""
    if integral.free_symbols or len(integral.limits) != 1 or len(integral.limits[0]) != 3:
        return {}
    low, high = N(integral, 15), N(integral, 30)
    if low.has(Integral, nan, oo, -oo, zoo) or high.has(Integral, nan, oo, -oo, zoo):
        return {}
    if not abs(low - high) <= abs(high) * Float("1e-10"):
        return {}
    return {"approx": _text(low)}


def _integral_output(operation: str, result: IntegralResult, **extra: str) -> Output:
    if result.conditions:
        extra["conditions"] = _json(map(str, result.conditions))
    if result.status == "undefined":
        return _message(operation, "undefined", "the integral does not converge", **extra)
    if result.status == "no_closed_form" and isinstance(result.value, Integral):
        extra.update(_numeric_integral(result.value))
    elif result.status == "solved":
        extra.update(_approximation(result.value))
    return _result(operation, result.status, result.value, **extra)


def _definite(operation: str, command: SafeCommand, limits: list, **info: str) -> tuple[Output, _Case]:
    result = definite(command.expression, limits)
    output = _integral_output(operation, result, **info)
    stated = tuple(item for item in result.conditions if not isinstance(item, str))
    if result.status == "undefined":
        return output, _Case(command, conditions=stated, asserts=Assertion.NO_VALUE)
    # An integral that is only repeated says nothing that could be checked.
    candidates = () if isinstance(result.value, Integral) else (result.value,)
    return output, _Case(command, candidates, stated)


def _antiderivative(operation: str, command: SafeCommand, **info: str) -> tuple[Output, _Case]:
    result = indefinite(command.expression, command.variables)
    output = _integral_output(operation, result, constant_omitted="true", **info, **_domain(command.restrictions or ()))
    candidates = () if result.status == "undefined" else (result.value,)
    stated = tuple(item for item in result.conditions if isinstance(item, DomainRestriction))
    return output, _Case(command, candidates, stated)


def _integral(command: SafeCommand) -> tuple[Output, _Case]:
    (variable,) = command.variables
    if command.bounds is None:
        return _antiderivative("indefinite_integral", command, variables=str(variable))
    return _definite("definite_integral", command, [(variable, *command.bounds)], variables=str(variable))


def _multiple_integral(command: SafeCommand) -> tuple[Output, _Case]:
    """Integrate in exactly the order the parser fixed: ``variables[0]`` is the innermost."""
    info = {"variables": _names(command.variables), "integration_order": "innermost_first"}
    if not command.multi_bounds:
        return _antiderivative("multiple_integral", command, **info)
    limits = [(v, *bounds) for v, bounds in zip(command.variables, command.multi_bounds, strict=True)]
    return _definite("definite_multiple_integral", command, limits, **info)


def _limit(command: SafeCommand) -> tuple[Output, _Case]:
    (variable,) = command.variables
    problem = SimpleNamespace(
        lhs=command.expression, target_var=variable, limit_point=command.point, limit_dir=command.direction
    )
    result = _solve_limit(problem, SimpleNamespace(label="limit"))
    sides = [side for side in (result.extra["left"], result.extra["right"]) if side is not None]
    if any(value.has(Limit) for value in [*sides, *([result.answer] if result.answer is not None else [])]):
        raise UnsupportedProblemError("The limit could not be evaluated")
    info = {"variables": str(variable), "direction": command.direction}
    if not result.extra["exists"]:
        for name in ("left", "right"):
            if result.extra[name] is not None:
                info[name] = _text(result.extra[name])
        # The one-sided values are shown, so they are part of what has to be checked.
        return (_message("limit", "does_not_exist", "the limit does not exist", **info),
                _Case(command, tuple(sides), asserts=Assertion.NO_VALUE))
    status = "infinite" if result.answer.has(oo, -oo) else "solved"
    return (_result("limit", status, result.answer, **_approximation(result.answer), **info),
            _Case(command, (result.answer,)))


def _is_linear(ode: SafeODE) -> bool:
    """No derivative by y, y', ... contains y again."""
    unknowns = [ode.function, *(Derivative(ode.function, (ode.variable, k)) for k in range(1, ode.order + 1))]
    return not any((ode.lhs - ode.rhs).diff(unknown).has(ode.function) for unknown in unknowns)


def _ode(ode: SafeODE) -> tuple[Output, _Case]:
    equation = Eq(ode.lhs, ode.rhs)
    if not isinstance(equation, Eq):  # collapsed to true/false: nothing to solve
        raise UnsupportedProblemError("Not a differential equation")
    conditions = {}
    for condition in ode.initial_conditions:
        unknown = ode.function if condition.order == 0 else Derivative(ode.function, (ode.variable, condition.order))
        conditions[unknown.subs(ode.variable, condition.point)] = condition.value
    try:
        found = dsolve(equation, ode.function, ics=conditions or None)
    except ValueError as exc:  # SymPy's way to say "no method" or "conditions cannot be met"
        raise UnsupportedProblemError("No method for this ODE") from exc
    solutions = [Eq(s.lhs, simplify(s.rhs)) for s in (found if isinstance(found, list) else [found])]
    if not solutions or any(not isinstance(s, Eq) or s.has(Order, nan, zoo) for s in solutions):
        raise UnsupportedProblemError("No exact solution")
    candidates = tuple(s.rhs if s.lhs == ode.function else s for s in solutions)
    return {
        "operation": "ode",
        "status": "no_closed_form" if any(s.has(Integral) for s in solutions) else "solved",
        "answer": "; ".join(f"{_text(s.lhs)} = {_text(s.rhs)}" for s in solutions),
        "answer_latex": r",\; ".join(_latex(s) for s in solutions),
        "solutions": _json(f"{_text(s.lhs)} = {_text(s.rhs)}" for s in solutions),
        "solutions_complete": "true" if len(solutions) == 1 and _is_linear(ode) else "not_guaranteed",
        "variables": str(ode.variable), "order": str(ode.order), **_domain(ode.restrictions or ()),
    }, _Case(ode, candidates)


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------


def _matrix(command: SafeMatrixCommand) -> tuple[Output, _Case]:
    result = solve_matrix(command)
    output = _matrix_output(command, result.data)
    output.update(_domain(command.restrictions or ()))
    if result.conditions:
        output["conditions"] = _json(map(str, result.conditions))
        if output["status"] == "solved":
            output["status"] = "conditional"
        elif output["status"] == "no_solution":
            output.update(_message(output["operation"], "no_solution", "no solution under the listed conditions"))
    return output, _Case(command, result.candidates, tuple(result.conditions))


def _matrix_output(command: SafeMatrixCommand, data: dict[str, Any]) -> Output:
    op, matrix, answer = command.operation, command.matrix, data["answer"]
    operation = f"matrix_{op}"
    if op == "inv" and answer is None:
        return _message(operation, "does_not_exist", "the matrix is singular and has no inverse")

    if op == "eigenvalues":
        pairs = list(answer.items())
        return {
            "operation": operation, "status": "solved",
            "answer": "; ".join(f"{_text(v)} (multiplicity {m})" for v, m in pairs),
            "answer_latex": r",\; ".join(rf"\lambda = {_latex(v)}" for v, _ in pairs),
            "solutions": _json({"value": _text(v), "multiplicity": int(m)} for v, m in pairs),
            "characteristic_polynomial": _text(data["charpoly"]),
        }
    if op == "eigenvectors":
        return {
            "operation": operation, "status": "solved",
            "answer": "; ".join(f"{_text(v)}: " + ", ".join(_text(x) for x in xs) for v, _, xs in answer),
            "answer_latex": r";\quad ".join(
                rf"\lambda = {_latex(v)}:\; " + r",\; ".join(_latex(x) for x in xs) for v, _, xs in answer
            ),
            "solutions": _json(
                {"value": _text(v), "multiplicity": int(m), "vectors": [_text(x) for x in xs]} for v, m, xs in answer
            ),
        }
    if op == "solve_linear":
        unknowns = _names(data["unknowns"])
        if answer is None:
            return _message(operation, "no_solution", "no solution", variables=unknowns, solutions_complete="true")
        status = "parametric" if answer.free_symbols & set(data["unknowns"]) else "solved"
        return _result(operation, status, answer, variables=unknowns, solutions_complete="true")
    if op == "rank":
        return {"operation": operation, "status": "solved", "answer": str(answer), "answer_latex": str(answer)}
    extra = {}
    if op == "rref":
        extra["pivot_columns"] = _json(int(p) + 1 for p in data["pivots"])
    if op == "inspect":
        summary = data["summary"]
        extra = {"rank": str(summary["rank"]), "shape": f"{matrix.rows}x{matrix.cols}"}
        extra.update({key: _text(summary[key]) for key in ("det", "trace", "inverse") if key in summary})
    if isinstance(answer, Expr):
        extra.update(_approximation(answer))
    return _result(operation, "solved", answer, **extra)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

# A handler returns its own case if there is something to verify.
_COMMAND_HANDLERS: MappingProxyType[str, Callable[[SafeCommand], Output | tuple[Output, _Case]]] = MappingProxyType({
    "integrate": _integral,
    "multi_integrate": _multiple_integral,
    "diff": _derivative,
    "partial": _derivative,
    "limit": _limit,
    "ode": lambda command: _ode(command.ode),
})
_KIND_HANDLERS: MappingProxyType[str, Callable[[Any], Output | tuple[Output, _Case]]] = MappingProxyType({
    "command": lambda command: _COMMAND_HANDLERS[command.operation](command),
    "ode": _ode,
})


def _solve(kind: str, value: Any, source: str, explained: bool = False, **extra: str) -> Output:
    """``source``: the text the parser read. SymPy objects no longer show cancelled terms and decimals."""
    _seed()
    output, case = _handle(kind, value, source)
    return _finish({**output, **extra}, replace(case, decimal=_DECIMAL_RE.search(source) is not None), explained)


def _seed() -> None:
    """SymPy tries random values in places. A fixed seed makes that repeatable, not more correct."""
    random.seed(0)
    seed_sympy(0)


def _handle(kind: str, value: Any, source: str) -> tuple[Output, _Case]:
    try:
        if kind == "equation":
            return _bare_equation(*value, parse_domain_restrictions(source))
        if kind == "command" and value.operation == "solve":
            return _equations(value.equations, value.variables, value.restrictions)
        if kind == "matrix":
            return _matrix(value)
        if kind == "expression":
            return _expression(value, parse_domain_restrictions(source)), _Case(value)
        result = _KIND_HANDLERS[kind](value)
        return result if type(result) is tuple else (result, _Case(value))
    except (NotImplementedError, BasePolynomialError, MatrixError) as exc:  # SymPy has no method
        raise UnsupportedProblemError("No method for this problem") from exc


# Fields that describe the input, not the result: all that is left of a disproven answer.
_INPUT_FIELDS = frozenset({
    "operation", "variables", "direction", "order", "integration_order", "domain_restrictions", "interpreted",
})


_ASSERTIONS = MappingProxyType({
    "identity": Assertion.ALWAYS, "true": Assertion.ALWAYS, "no_solution": Assertion.NONE, "false": Assertion.NONE,
    "does_not_exist": Assertion.NONE,
})


def _claim(output: Output, case: _Case) -> Claim:
    complete = {"true": Completeness.PROVEN, "not_guaranteed": Completeness.NOT_GUARANTEED}
    return Claim(
        output["operation"], case.problem, case.candidates,
        conditions=tuple(json.loads(output.get("conditions", "[]"))),
        domain_known=getattr(case.problem, "restrictions", None) is not None and output["operation"] in CHECKS,
        completeness=complete.get(output.get("solutions_complete", ""), Completeness.NOT_APPLICABLE),
        asserts=case.asserts or _ASSERTIONS.get(output["status"], Assertion.SOLUTIONS),
        stated=case.conditions, decimal=case.decimal,
    )


def _finish(output: Output, case: _Case, explained: bool) -> Output:
    claim = None
    try:
        claim = _claim(output, case)
        verdict = verify(claim)
    except (TypeError, ValueError):  # a claim that breaks the contract must not cost the answer
        verdict = inconclusive(Reason.CHECK_FAILED)
    output = _with_verdict(output, verdict)
    return _with_reasoning(output, claim, verdict) if explained and claim is not None else output


_GAPS = MappingProxyType({
    Failure.EXPIRED: Gap.BUDGET, Failure.UNAVAILABLE: Gap.BUDGET, Failure.MEMORY: Gap.MEMORY, Failure.ERROR: Gap.FAILED,
})


def _with_reasoning(output: Output, claim: Claim, verdict: Verdict) -> Output:
    """Add ``reasoning`` in the most detailed form that fits. Every other field stays as it is."""
    if verdict.status is Status.DISPROVEN or len(output) >= MAX_OUTPUT_FIELDS:
        return output
    if output["verification"] != verdict.to_json():  # it was too large; explain what is shown instead
        verdict = verdict.without_conditions()
    domain = tuple(json.loads(output["domain_restrictions"])) if "domain_restrictions" in output else None

    def versions() -> list[str]:
        found = []
        for version in explain(claim, verdict, domain):
            try:
                found.append(version.to_json(_text, _latex))
            except LimitExceededError:
                continue
        return found

    seconds = min(MAX_REASONING_SECONDS, soft_deadline.available_seconds())
    result = soft_deadline.run_bounded(versions, seconds)
    texts = result.value or []
    gap = Gap.TOO_LARGE if result.failure is None else _GAPS[result.failure]
    known = verdict.assumptions if verdict.status is Status.VERIFIED else claim.conditions
    texts.append(without_steps(verdict.status, verdict.completeness, known, gap).to_json(_text, _latex))
    for text in texts:
        if encoded_size("reasoning", text) <= MAX_REASONING_BYTES and _fits(complete := {**output, "reasoning": text}):
            return complete
    return output


def _with_verdict(output: Output, verdict: Verdict) -> Output:
    """Attach the verdict; withhold a disproven answer; keep the whole output within every limit."""
    if verdict.status is Status.DISPROVEN:
        kept = {name: text for name, text in output.items() if name in _INPUT_FIELDS}
        output = {**kept, **_message(output["operation"], "rejected", "no reliable answer")}
    for candidate in (verdict, verdict.without_conditions()):
        text = candidate.to_json()
        shown = output if candidate.completeness is Completeness.PROVEN else _without_completeness(output)
        if text is not None and _fits(complete := {**shown, "verification": text}):
            return complete
    raise LimitExceededError("max_answer_size", "The answer is too large.")


def _without_completeness(output: Output) -> Output:
    """The solver's own argument is not enough to say "these are all" or "there is none"."""
    if output.get("solutions_complete") != "true":
        return output
    changed = {**output, "solutions_complete": "not_guaranteed"}
    if output["status"] == "no_solution":
        changed.update(_message(output["operation"], "no_solution_found", "no solution found"))
    return changed


def _fits(output: Output) -> bool:
    if sum(len(key) + len(value) for key, value in output.items()) > MAX_OUTPUT_CHARS:
        return False
    try:  # the real encoding: field count, field names and bytes after escaping
        encode_response(ExecutionResult(ExecutionStatus.OK, output=output), response_budget.max_bytes())
    except ProtocolError as exc:
        if exc.reason != "too_large":
            raise
        return False
    return True


def _read(text: str) -> tuple[str, Any, str]:
    """(kind, parsed value, text that was parsed). The route depends on the notation only; parsers are never retried."""
    stripped = text.strip(" \t")
    if _UNSUPPORTED_RE.match(stripped):
        raise UnsupportedProblemError("This command is not supported yet")
    if looks_like_matrix_input(text):
        return "matrix", parse_safe_matrix_command(text), text
    if looks_like_command(text):
        return "command", parse_safe_command(text), text
    if "=" in text:
        return "equation", parse_safe_equation(text), text
    word = _SIMPLIFY_RE.match(stripped)
    source = stripped[word.end():] if word else text
    return "expression", parse_safe_expression(source), source


def solve_text(text: str) -> Output:
    """Solve one typed problem."""
    return _solve(*_read(text))


def explain_text(text: str) -> Output:
    return _solve(*_read(text), explained=True)


def solve_latex(text: str, explained: bool = False) -> Output:
    """Solve one LaTeX problem; ``interpreted`` shows how it was read (useful to check OCR)."""
    parsed = parse_safe_latex(text)
    return _solve(parsed.kind, parsed.value, parsed.translated, explained, interpreted=parsed.translated)


def explain_latex(text: str) -> Output:
    return solve_latex(text, explained=True)
