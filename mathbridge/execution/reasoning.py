"""Structured reasoning: what is shown between a problem and its answer (Task 03A-7).

``derivation.explain`` builds a ``Reasoning``; this module only defines the contract and its JSON form.
All texts are fixed (``Rule``). Everything that depends on the problem is a SymPy object in a ``Line``.

- Kinds of steps: the problem as read (``given``), transformations that lead to the answer (``derivation``),
  the ``answer``, and what the verifier established about it (``evidence``). They are never mixed: evidence
  shows *that* an answer is right, not how it was found.
- ``derivation`` is "complete" if the steps lead from the problem to the answer, "partial" if they stop
  before, else "unavailable"; ``reason`` says why. The steps are a derivation of their own, certified one by
  one. They are not a log of what SymPy did inside.
- ``relation`` says what a step claims with respect to the steps in ``from``, under its ``conditions``
  (texts from ``assumptions`` and ``domain_restrictions``) and in its ``case``.

Without a verified verdict only the problem is shown. A disproven answer has no reasoning at all.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from sympy import Basic

from mathbridge.execution.verdict import Completeness, Status

VERSION = 1
MAX_STEPS = 12
MAX_REASONING_BYTES = 32 * 1024  # as part of the response: the field name, its quotes and all escapes included


class Kind(Enum):
    GIVEN = "given"
    DERIVATION = "derivation"
    ANSWER = "answer"
    EVIDENCE = "evidence"


class Relation(Enum):
    GIVEN = "given"
    EQUIVALENT = "equivalent"    # exactly the same solutions
    FOLLOWS = "follows"          # true because of the earlier steps; the converse is not claimed
    EQUAL = "equal"              # both sides of every line are equal
    SATISFIES = "satisfies"      # what is listed solves the problem; there may be more
    ESTABLISHED = "established"  # a fact that the verifier has checked exactly


class Derivation(Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class Gap(Enum):
    """Why there is no complete derivation."""

    NOT_VERIFIED = "not_verified"
    NO_METHOD = "no_method"
    TOO_LARGE = "too_large"
    BUDGET = "budget"
    MEMORY = "memory"
    FAILED = "failed"


class Limitation(Enum):
    NOT_VERIFIED = "not_verified", "The answer was not verified, so no steps are shown."
    MORE_SOLUTIONS = "solutions_may_be_missing", "It is not proven that these are all solutions."
    LOCAL = "holds_locally", "This holds near points where the answer is analytic, not across its singularities."
    UNEVALUATED = "unevaluated_case", (
        "One case of the answer only repeats the problem. It is excluded by an assumption.")
    EVIDENCE = "evidence_omitted", "What was recorded during the check could not be confirmed, so it is not shown."
    OMITTED = "details_omitted", "The steps and the domain restrictions had to be left out."

    @property
    def code(self) -> str:
        return self.value[0]

    @property
    def text(self) -> str:
        return self.value[1]


class Rule(Enum):
    """(stable identifier, fixed text)"""

    PROBLEM = "problem", "The problem as it was read."
    # equations
    STANDARD_FORM = "standard_form", (
        "Bring everything to one side over a common denominator. Where the problem is defined the denominator "
        "is not zero, so the numerator has to vanish.")
    FACTOR = "factor", "Factor the polynomial."
    ZERO_PRODUCT = "zero_product", "A product is zero exactly if one of its factors is zero."
    LINEAR = "solve_linear", "Solve for the unknown. Its coefficient is not zero."
    QUADRATIC = "quadratic_formula", (
        "Set every factor to zero. a*x^2 + b*x + c = 0 has the solutions (-b +- sqrt(b^2 - 4*a*c))/(2*a).")
    EXCLUDED = "excluded_values", "The problem is not defined for these values, so they are no solutions."
    CONTRADICTION = "contradiction", "This number would have to be zero, but it is not."
    # linear algebra
    OPERANDS = "operands", "Compute the matrix entry by entry from the definition of the operations."
    AUGMENTED = "augmented_matrix", "Write the system as an augmented matrix."
    AUGMENTED_IDENTITY = "augmented_identity", (
        "Write the identity next to the matrix. The operations that turn A into I turn I into the inverse.")
    ROW_REDUCTION = "row_reduction", "Clear a column with reversible row operations."
    ROW_REDUCTIONS = "row_reductions", "Apply reversible row operations, several columns at once."
    READ_OFF = "read_off", "Read the unknowns off the reduced matrix."
    DIAGONAL_PRODUCT = "diagonal_product", (
        "The determinant is the product of the diagonal. Every exchange of two rows has changed its sign.")
    COUNT_ROWS = "count_rows", "The rank is the number of rows that are not zero."
    DIAGONAL_SUM = "diagonal_sum", "Add the diagonal entries."
    ZERO_ROW = "zero_row", "A row became zero, so the determinant is zero."
    CHARACTERISTIC = "characteristic_polynomial", "The eigenvalues are the zeros of the characteristic polynomial."
    # calculus
    EXPAND = "expand", "Expand the integrand."
    TERMWISE = "termwise", (
        "Integrate term by term, up to constants. Every line was confirmed by differentiation.")
    SUBSTITUTE = "substitute", "The function is continuous at this point, so its value there is the limit."
    CANCEL = "cancel", "Cancel common factors. The limit does not depend on the value at the point itself."
    LEADING_TERMS = "leading_terms", "Far out only the highest powers of numerator and denominator matter."
    EXPONENTIAL = "characteristic_equation", (
        "An exponential function solves this linear equation exactly if its rate is a zero of this polynomial.")
    FUNDAMENTAL = "fundamental_theorem", (
        "Take an antiderivative (confirmed by differentiation) and subtract its values at both ends.")
    FUNDAMENTAL_LIMITS = "fundamental_theorem_limits", (
        "Take an antiderivative (confirmed by differentiation) and subtract its one-sided limits at both ends.")
    SPLIT = "split_path", (
        "Split the path where the integrand or its antiderivative is singular. On every part, subtract the "
        "one-sided limits of an antiderivative that was confirmed by differentiation. Reversed bounds change the sign.")
    ZERO_WIDTH = "zero_width", "Both bounds are equal and the integrand is defined there."
    DIVERGES = "divergent_end", (
        "The antiderivative (confirmed by differentiation) has no finite one-sided limit at this point. "
        "One such end is enough for divergence.")
    # answers
    SOLUTIONS = "solutions", "The solutions."
    ALL_SOLUTIONS = "all_solutions", "These are all solutions, complex ones included."
    NO_SOLUTION = "no_solution", "There is no solution."
    ALWAYS = "always_true", "This holds wherever both sides are defined."
    VALUE = "value", "The value."
    ANTIDERIVATIVE = "antiderivative", "An antiderivative. Any constant of integration may be added."
    NO_LIMIT = "no_limit", "The limit does not exist."
    NO_INTEGRAL = "no_integral", "The integral does not converge."
    NO_INVERSE = "no_inverse", "The matrix has no inverse."
    # evidence
    SUBSTITUTED = "substituted", "Inserting the solution makes both sides equal, and the problem is defined there."
    IDENTITY = "identity", "The difference of both sides is zero."
    CERTIFICATE = "certificate", "An independent certificate shows that nothing satisfies the problem."
    DIFFERENTIATED = "differentiated", "Differentiating the answer gives back the integrand."
    RECOMPUTED = "recomputed", "Every entry agrees with an independent computation from the definition."
    INVERSE_PRODUCT = "inverse_product", "The product with the matrix is the identity, in both orders."
    RANK_MINORS = "rank_minors", (
        "A minor of this size is not zero under the assumptions, and all larger ones vanish.")
    ROW_SPACE = "row_space", "The matrix has reduced form and the same row space as the original one."
    SPECTRUM = "spectrum", "Multiplying the linear factors of all eigenvalues gives the characteristic polynomial."
    EIGENVECTORS = "eigenvectors", (
        "A*v = eigenvalue*v holds for every vector. They are independent and span every eigenspace.")
    ENDPOINTS = "endpoint_limits", (
        "The value was computed again from an antiderivative, with every singular point of the path located exactly.")
    DIVERGENT = "divergent_part", "A part of the path was found on which the integral has no finite value."
    ONE_SIDED = "one_sided_limits", "One-sided limits from exact local expansions with a bounded remainder."
    OSCILLATES = "oscillation", "Along two sequences of points the expression tends to different values."

    @property
    def code(self) -> str:
        return self.value[0]

    @property
    def text(self) -> str:
        return self.value[1]


@dataclass(frozen=True, slots=True)
class Label:
    """A fixed name such as det(A). Never made from user input."""

    text: str
    latex: str


@dataclass(frozen=True, slots=True)
class Line:
    """``left symbol right``, or only ``left``."""

    left: Basic | Label
    right: Basic | None = None
    symbol: str = "="


_SYMBOLS = {"=": "=", "!=": r"\neq", "->": r"\to"}


@dataclass(frozen=True, slots=True)
class Step:
    kind: Kind
    rule: Rule
    relation: Relation
    lines: tuple[Line, ...] = ()
    join: str = "and"                 # how the lines belong together: "and" / "or"
    sources: tuple[int, ...] = ()     # indices of earlier steps
    conditions: tuple[str, ...] = ()  # some of the assumptions and domain restrictions
    case: tuple[str, ...] = ()        # parameter values of this case, paths of outer integration variables


@dataclass(frozen=True, slots=True)
class Reasoning:
    """Validated on construction, like ``Verdict``: an inconsistent explanation cannot exist."""

    verification: Status
    derivation: Derivation
    gap: Gap | None
    steps: tuple[Step, ...]
    assumptions: tuple[str, ...]
    domain: tuple[str, ...] | None  # None: not determined
    completeness: Completeness
    limitations: tuple[Limitation, ...] = ()

    def __post_init__(self) -> None:
        kinds = [step.kind for step in self.steps]
        declared = {*self.assumptions, *(self.domain or ())}
        valid = (
            self.verification is not Status.DISPROVEN and len(self.steps) <= MAX_STEPS
            and (self.gap is None) == (self.derivation is Derivation.COMPLETE)
            and (Kind.DERIVATION in kinds) == (self.derivation is not Derivation.UNAVAILABLE)
            and (self.verification is Status.VERIFIED or set(kinds) <= {Kind.GIVEN})
            and (self.verification is Status.VERIFIED or self.completeness is not Completeness.PROVEN)
            and kinds == sorted(kinds, key=list(Kind).index)
        )
        for index, step in enumerate(self.steps):
            valid = (
                valid and all(0 <= source < index for source in step.sources)
                and (step.kind is Kind.GIVEN) == (not step.sources)
                and declared.issuperset(step.conditions)
                and step.join in ("and", "or")
                and all((line.right is None or line.symbol in _SYMBOLS)
                        and all(side is None or isinstance(side, (Basic, Label)) for side in (line.left, line.right))
                        for line in step.lines)
            )
            if step.kind is Kind.ANSWER and step.rule is Rule.ALL_SOLUTIONS:
                valid &= self.completeness is Completeness.PROVEN
        if not valid:
            raise ValueError("inconsistent reasoning")

    def to_json(self, text: Callable[[Any], str], latex: Callable[[Any], str]) -> str:
        """``text`` and ``latex`` print a SymPy object or raise if it is too large; nothing is shortened."""
        return json.dumps({
            "v": VERSION,
            "verification": self.verification.value,
            "derivation": self.derivation.value,
            "reason": None if self.gap is None else self.gap.value,
            "steps": [{
                "id": f"s{index + 1}",
                "kind": step.kind.value,
                "rule": step.rule.code,
                "text": step.rule.text,
                "relation": step.relation.value,
                "from": [f"s{source + 1}" for source in step.sources],
                "lines": [_printed(line, text, latex) for line in step.lines],
                "join": step.join,
                "conditions": step.conditions,
                "case": step.case,
            } for index, step in enumerate(self.steps)],
            "assumptions": self.assumptions,
            "domain_restrictions": self.domain,
            "completeness": self.completeness.value,
            "limitations": [{"code": item.code, "text": item.text} for item in self.limitations],
        }, ensure_ascii=False, separators=(",", ":"))


def _printed(line: Line, text: Callable[[Any], str], latex: Callable[[Any], str]) -> dict[str, str]:
    def side(value: Basic | Label, printer: Callable[[Any], str], name: str) -> str:
        return getattr(value, name) if isinstance(value, Label) else printer(value)

    plain, tex = side(line.left, text, "text"), side(line.left, latex, "latex")
    if line.right is not None:
        plain += f" {line.symbol} {side(line.right, text, 'text')}"
        tex += f" {_SYMBOLS[line.symbol]} {side(line.right, latex, 'latex')}"
    return {"text": plain, "latex": tex}


def encoded_size(name: str, value: str) -> int:
    """Bytes that this field adds to the response: ``,"name":"value"`` as ``protocol`` encodes it."""
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8", "surrogatepass")) + len(name) + 4


def without_steps(verdict_status: Status, completeness: Completeness, assumptions: tuple[str, ...],
                  gap: Gap) -> Reasoning:
    """Only what must never be missing."""
    return Reasoning(verdict_status, Derivation.UNAVAILABLE, gap, (), assumptions, None, completeness,
                     (Limitation.OMITTED,))
