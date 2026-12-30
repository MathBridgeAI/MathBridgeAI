"""Build SymPy expressions from the safe AST, using only allowlisted constructors.

Pipeline (all four stages are pure and keep no shared state):

    text --tokenize--> tokens --grammar--> AST --limits--> checked AST --build--> SymPy Expr

Only the objects in FUNCTIONS and CONSTANTS below, plus Integer/Float/Symbol and the
arithmetic operators, are ever used. There is no eval, exec, parse_expr or string
sympify anywhere in this pipeline.

Status (Task 02B-1): standalone. The running application still uses the old,
unsafe parser in expression_parser.py / matrix_parser.py until Task 02B-2/02B-3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

from sympy import (
    Abs,
    E,
    Expr,
    Float,
    I,
    Integer,
    Max,
    Min,
    Symbol as SympySymbol,
    acos,
    acosh,
    acot,
    acoth,
    acsc,
    asec,
    asin,
    asinh,
    atan,
    atanh,
    cbrt,
    ceiling,
    cos,
    cosh,
    cot,
    coth,
    csc,
    csch,
    exp,
    factorial,
    floor,
    log,
    nan,
    oo,
    pi,
    sec,
    sech,
    sign,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    zoo,
)

from mathbridge.parser import grammar as g
from mathbridge.parser.limits import (
    DEFAULT_LIMITS,
    LimitExceededError,
    ParserLimits,
    UndefinedExpressionError,
    check_constant_sizes,
    check_limits_object,
)

FUNCTIONS = MappingProxyType(
    {
        "sin": sin, "cos": cos, "tan": tan, "sec": sec, "csc": csc, "cosec": csc, "cot": cot,
        "asin": asin, "acos": acos, "atan": atan, "asec": asec, "acsc": acsc, "acot": acot,
        "arcsin": asin, "arccos": acos, "arctan": atan, "arcsec": asec, "arccsc": acsc, "arccot": acot,
        "sinh": sinh, "cosh": cosh, "tanh": tanh, "sech": sech, "csch": csch, "coth": coth,
        "asinh": asinh, "acosh": acosh, "atanh": atanh, "acoth": acoth,
        "arcsinh": asinh, "arccosh": acosh, "arctanh": atanh,
        "exp": exp, "ln": log, "log": log, "sqrt": sqrt, "cbrt": cbrt, "abs": Abs,
        "floor": floor, "ceil": ceiling, "ceiling": ceiling, "sign": sign, "min": Min, "max": Max,
    }
)

CONSTANTS = MappingProxyType(
    {"pi": pi, "e": E, "E": E, "I": I, "oo": oo, "inf": oo, "infinity": oo}
)


_MAX_FACTORIAL_ARGUMENT = 10**6  # never reached with sane limits; a hard stop before lgamma/factorial


def build(node: g.Node, limits: ParserLimits = DEFAULT_LIMITS) -> Expr:
    """Convert a (limit-checked) AST into a SymPy expression.

    check_constant_sizes() estimates sizes before anything is built. As a second, independent
    layer, every power, factorial and function call is checked again here on the real SymPy
    values, before the operation (so nothing huge is computed) and after it.
    """
    check_limits_object(limits)
    try:
        result = _Builder(limits).build(node)
    except (LimitExceededError, UndefinedExpressionError):
        raise
    except (TypeError, ArithmeticError, ValueError) as exc:
        # SymPy errors such as "The argument 'I' is not comparable" or Python's 4300-digit
        # int-to-str guard: give one stable message instead of library internals.
        raise UndefinedExpressionError("This expression is undefined or not supported.") from exc
    if not isinstance(result, Expr):
        raise UndefinedExpressionError("This input is not a mathematical expression.")
    if result.has(zoo, nan):
        raise UndefinedExpressionError("Division by zero or undefined expression.")
    return result


class _Builder:
    """One builder per input: holds only the limits, never shared between requests."""

    def __init__(self, limits: ParserLimits) -> None:
        self._limits = limits
        self._max_bits = math.ceil(limits.max_result_digits * math.log2(10))
        self._big = Float(f"1e{limits.max_result_digits}")
        self._small = Float(f"1e-{limits.max_result_digits}")

    def _too_big(self, what: str) -> LimitExceededError:
        return LimitExceededError(
            "max_result_digits",
            f"{what} in this expression would have more than {self._limits.max_result_digits} digits.",
        )

    def _checked(self, value: Expr) -> Expr:
        """Reject numbers above max_result_digits and symbolic powers above max_exponent."""
        if value.is_Rational:
            if max(abs(int(value.p)).bit_length(), int(value.q).bit_length()) > self._max_bits:
                raise self._too_big("A number")
        elif value.is_Float and not value.is_zero and value.is_finite:  # Float(0.0) != 0 in SymPy
            magnitude = abs(value)
            if magnitude >= self._big or magnitude <= self._small:
                raise self._too_big("A number")
        for term in value.args if value.is_Mul else (value,):
            # (x^100)^100 or x^100*x^100 are merged by SymPy into one bigger power
            if term.is_Pow and term.exp.is_Number and term.exp.is_finite and abs(term.exp) > self._limits.max_exponent:
                raise LimitExceededError(
                    "max_exponent", f"Exponent is too large (limit is {self._limits.max_exponent})."
                )
        return value

    def build(self, node: g.Node) -> Expr:
        if isinstance(node, g.Number):
            text = node.text
            return self._checked(Float(text) if any(ch in text for ch in ".eE") else Integer(int(text)))

        if isinstance(node, g.Symbol):
            return SympySymbol(node.name)

        if isinstance(node, g.Constant):
            return CONSTANTS[node.name]

        if isinstance(node, g.Negate):
            return -self.build(node.operand)

        if isinstance(node, g.Sum):
            value = self.build(node.first)
            for operator, term in node.rest:
                value = self._checked(value + self.build(term) if operator == "+" else value - self.build(term))
            return value

        if isinstance(node, g.Product):
            value = self.build(node.first)
            for operator, factor, _implicit in node.rest:
                value = self._checked(value * self.build(factor) if operator == "*" else value / self.build(factor))
            return value

        if isinstance(node, g.Power):
            return self._power(self.build(node.base), self.build(node.exponent))

        if isinstance(node, g.Factorial):
            return self._factorial(self.build(node.operand))

        if isinstance(node, g.Call):
            return self._checked(FUNCTIONS[node.name](*(self.build(argument) for argument in node.args)))

        raise TypeError(f"Unknown AST node: {type(node).__name__}")

    def _power(self, base: Expr, exponent: Expr) -> Expr:
        if exponent.is_Number and exponent.is_finite:
            if abs(exponent) > self._limits.max_exponent:
                raise LimitExceededError(
                    "max_exponent", f"Exponent is too large (limit is {self._limits.max_exponent})."
                )
            if base.is_Rational and exponent.is_Integer:
                bits = max(abs(int(base.p)).bit_length(), int(base.q).bit_length())
                if (bits - 1) * abs(int(exponent)) >= self._max_bits:  # lower bound: reject before computing
                    raise self._too_big("A power")
        return self._checked(base**exponent)

    def _factorial(self, argument: Expr) -> Expr:
        if argument.is_Number and argument.is_finite:
            if argument.is_Integer:
                n = int(argument)
                if n > _MAX_FACTORIAL_ARGUMENT or (
                    n >= 0 and math.lgamma(n + 1) / math.log(10) >= self._limits.max_result_digits
                ):
                    raise self._too_big("A factorial")
            elif abs(argument) > 10**4:
                raise self._too_big("A factorial")
        return self._checked(factorial(argument))


def check_expression_statically(tokens: tuple[g.Token, ...], limits: ParserLimits = DEFAULT_LIMITS) -> None:
    """Parse already tokenized input into an AST and run the static size guards on it, then discard it.
    Nothing is built or evaluated: token, depth, digit, exponent and result-size limits raise
    LimitExceededError (2^101, (2^100)^100); a statically undefined part (1/0) raises
    UndefinedExpressionError."""
    check_constant_sizes(g.parse_expression_tokens(tokens, limits), limits)


def parse_safe_expression(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> Expr:
    """Safely parse untrusted text such as '2x^2 + sin(x)' into a SymPy expression."""
    node = g.parse_expression_ast(text, limits)
    check_constant_sizes(node, limits)
    return build(node, limits)


def parse_safe_equation(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> tuple[Expr, Expr]:
    """Safely parse untrusted 'lhs = rhs' into two SymPy expressions."""
    lhs_node, rhs_node = g.parse_equation_ast(text, limits)
    check_constant_sizes(lhs_node, limits)
    check_constant_sizes(rhs_node, limits)
    return build(lhs_node, limits), build(rhs_node, limits)


# ---------------------------------------------------------------------------
# Domain restrictions (SymPy cancels x*y/y to x while building; the syntax tree still knows)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DomainRestriction:
    """``base != 0``; with an ``exponent`` (from ``base^exponent``) a zero base is also fine when
    the exponent has a positive real part."""

    base: Expr
    exponent: Expr | None = None

    def __str__(self) -> str:
        return f"{self.base} != 0" + ("" if self.exponent is None else f" or re({self.exponent}) > 0")


# f(u) is undefined where one of these expressions of u is zero.
_FUNCTION_ZEROS = MappingProxyType({
    log: lambda u: (u,), tan: lambda u: (cos(u),), sec: lambda u: (cos(u),),
    cot: lambda u: (sin(u),), csc: lambda u: (sin(u),),
    tanh: lambda u: (cosh(u),), sech: lambda u: (cosh(u),),
    coth: lambda u: (sinh(u),), csch: lambda u: (sinh(u),),
    asec: lambda u: (u,), acsc: lambda u: (u,),
    atan: lambda u: (1 + u**2,), acot: lambda u: (1 + u**2,),
    atanh: lambda u: (1 - u**2,), acoth: lambda u: (1 - u**2,),
})


def node_restrictions(node: g.Node, limits: ParserLimits) -> tuple[DomainRestriction, ...]:
    """Restrictions of one checked syntax tree, before SymPy cancels anything."""
    found: dict[DomainRestriction, None] = {}  # ordered set

    def require(base: Expr, exponent: Expr | None = None) -> None:
        if not (base.is_number and base.is_zero is False):
            found[DomainRestriction(base, exponent)] = None

    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, g.Negate):
            stack.append(item.operand)
        elif isinstance(item, g.Sum):
            stack.extend((item.first, *(term for _, term in item.rest)))
        elif isinstance(item, g.Product):
            stack.extend((item.first, *(factor for _, factor, _ in item.rest)))
            for operator, factor, _ in item.rest:
                if operator == "/":
                    require(build(factor, limits))
        elif isinstance(item, g.Power):
            stack.extend((item.base, item.exponent))
            exponent = build(item.exponent, limits)
            if not (exponent.is_number and exponent.is_nonnegative):
                require(build(item.base, limits), None if exponent.is_negative else exponent)
        elif isinstance(item, g.Factorial):
            stack.append(item.operand)
            require(1 / factorial(build(item.operand, limits)))
        elif isinstance(item, g.Call):
            stack.extend(item.args)
            arguments = [build(argument, limits) for argument in item.args]
            for base in _FUNCTION_ZEROS.get(FUNCTIONS[item.name], lambda u: ())(arguments[0]):
                require(base)
            if FUNCTIONS[item.name] is log and len(arguments) == 2:  # log(x, b) = log(x)/log(b)
                require(arguments[1])
                require(arguments[1] - 1)
    return tuple(found)


def parse_domain_restrictions(text: str, limits: ParserLimits = DEFAULT_LIMITS) -> tuple[DomainRestriction, ...]:
    """Where an expression or equation, *as written*, is undefined (before SymPy cancels anything).

    Same grammar and limits as ``parse_safe_expression`` / ``parse_safe_equation``."""
    nodes = g.parse_equation_ast(text, limits) if "=" in text else (g.parse_expression_ast(text, limits),)
    for node in nodes:
        check_constant_sizes(node, limits)
    return tuple(dict.fromkeys(item for node in nodes for item in node_restrictions(node, limits)))
