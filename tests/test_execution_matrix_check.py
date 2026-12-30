"""Matrix verification (Task 03A-4).

``judge`` checks a chosen answer against the parsed input, without the solver; ``solve`` runs the
solver as well. Expected values were derived by hand (see the comments).
"""

import json
import signal
import time

import pytest
from sympy import CRootOf, I, Integer, Matrix, Mul, Pow, Rational, exp, sqrt, symbols

from mathbridge.execution import exact_check, matrix_check, soft_deadline, solver_jobs, solver_matrices
from mathbridge.execution.protocol import ExecutionLimits, ExecutionStatus, encode_response
from mathbridge.execution.verdict import Assertion, Claim, Completeness, Evidence, Method, Reason, Status
from mathbridge.execution.verification import verify
from mathbridge.parser.builder import parse_domain_restrictions
from mathbridge.parser.matrices import parse_safe_matrix_command
from tests.test_execution_solver_jobs import _TRIPWIRE, run_with

a, b, c, d, x, x1, x2, x3 = symbols("a b c d x x1 x2 x3")
V, D, U = Status.VERIFIED, Status.DISPROVEN, Status.INCONCLUSIVE
NOTHING = object()


@pytest.fixture(autouse=True)
def signals_as_in_a_worker():
    before = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGALRM, before)


def exactly(value):
    """Numbers to SymPy, nested lists to tuples (multiplicities, ranks and pivots are marked by ``n``)."""
    if isinstance(value, (list, tuple)):
        return tuple(map(exactly, value))
    if isinstance(value, dict):
        return tuple((k, exactly(v)) for k, v in value.items())
    return Integer(value) if type(value) is int else value


class n(int):
    """An integer that stays a Python int."""


def judge(text: str, answer=NOTHING, stated: str = ""):
    command = parse_safe_matrix_command(text)
    conditions = parse_domain_restrictions(stated) if stated else ()
    none = answer is NOTHING
    return verify(Claim(
        f"matrix_{command.operation}", command, () if none else (exactly(answer),),
        conditions=tuple(map(str, conditions)), stated=conditions, domain_known=command.restrictions is not None,
        completeness=Completeness.PROVEN if command.operation == "solve_linear" else Completeness.NOT_APPLICABLE,
        asserts=Assertion.NONE if none else Assertion.SOLUTIONS))


def solve(text: str) -> tuple[dict, dict]:
    output = solver_jobs.solve_text(text)
    return output, json.loads(output["verification"])


# ---------------------------------------------------------------------------
# Arithmetic, transpose, trace, determinant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "right", "wrong"),
    [
        ("[[1, 2], [3, 4]] + [[0, 1], [1, 0]]", [[1, 3], [4, 4]], [[1, 3], [4, 5]]),
        ("[[1, 2]] - [[1, 5]]", [[0, -3]], [[0, 3]]),
        ("[[1, 2], [3, 4]] * [[0, 1], [1, 0]]", [[2, 1], [4, 3]], [[3, 4], [1, 2]]),  # wrong: other order
        ("[[1, 2, 3]] * [1; 1; 1]", [[6]], [[1, 2, 3]] * 3),                          # wrong: other shape
        ("2*[[a, 1]]/4 - [[0, 1]]", [[a / 2, Rational(-1, 2)]], [[a / 2, Rational(1, 2)]]),
        ("[[1, 1], [0, 1]]^10", [[1, 10], [0, 1]], [[1, 9], [0, 1]]),
        ("[[0, 1], [-1, 0]]^2", [[-1, 0], [0, -1]], [[1, 0], [0, 1]]),
        ("[[7, 8], [9, 5]]^0", [[1, 0], [0, 1]], [[1, 1], [1, 1]]),
        ("[[a, 1], [0, b]]^2", [[a**2, a + b], [0, b**2]], [[a**2, 1], [0, b**2]]),   # wrong: entrywise
        ("transpose [[1, 2, 3], [4, 5, 6]]", [[1, 4], [2, 5], [3, 6]], [[1, 2], [3, 4], [5, 6]]),
        ("trace [[a, 2], [3, 4]]", a + 4, 5),
        ("det [[1, 2], [3, 4]]", -2, 10),
        ("det [[a, b], [c, d]]", a * d - b * c, a * d + b * c),
        ("det [[0, 1, 0], [0, 0, 1], [1, 0, 0]]", 1, -1),                             # even permutation
        ("det [[2, 0, 0, 0, 0], [0, 3, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0], [0, 0, 0, 0, 5]]", -30, 30),
    ],
)
def test_entrywise_operations(text, right, wrong) -> None:
    verdict = judge(text, right)
    assert (verdict.status, verdict.method, verdict.evidence) == (V, Method.MATRIX_IDENTITY, Evidence.EXACT)
    assert judge(text, wrong).status is D


# ---------------------------------------------------------------------------
# Inverse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer", "status"),
    [
        ("inv [[1, 2], [3, 4]]", [[-2, 1], [Rational(3, 2), Rational(-1, 2)]], V),
        ("inv [[1, 2], [3, 4]]", [[-2, 1], [Rational(3, 2), Rational(1, 2)]], D),
        ("inv [[1, 0], [0, 1]]", [[1, 0], [0, 1]], V),
        ("inv [[1, 2], [2, 4]]", [[1, 0], [0, 1]], D),
        ("inv [[1, 1], [1, sqrt(2)]]", [[2 + sqrt(2), -1 - sqrt(2)], [-1 - sqrt(2), 1 + sqrt(2)]], V),
        ("inv [[1, I], [0, 1]]", [[1, -I], [0, 1]], V),
        ("inv [[1, 2], [3, 4]]", [[1, 0, 0], [0, 1, 0]], D),
    ],
)
def test_inverse(text, answer, status) -> None:
    assert judge(text, answer).status is status


def test_both_products_are_needed_for_an_inverse(monkeypatch) -> None:
    compared = []
    monkeypatch.setattr(matrix_check, "_expect_equal", lambda found, _expected: compared.append(found))
    judge("inv [[1, 2], [3, 4]]", [[0, 1], [0, 0]])
    assert compared == [exactly([[0, 1], [0, 3]]), exactly([[3, 4], [0, 0]])]  # A*B and B*A


def test_singular_needs_a_vanishing_determinant() -> None:
    for text in ("inv [[1, 2], [2, 4]]", "inv [[0, 0], [0, 0]]", "inv [[a, 2*a], [b, 2*b]]",
                 "inv [[sqrt(2), 2], [1, sqrt(2)]]"):
        verdict = judge(text)
        assert (verdict.status, verdict.method) == (V, Method.CERTIFICATE)
    for text in ("inv [[1, 2], [3, 4]]", "inv [[a, 1], [1, 1]]"):
        assert judge(text).status is U


# ---------------------------------------------------------------------------
# Rank and RREF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "rank"),
    [
        ("rank [[1, 2], [2, 4]]", 1), ("rank [[1, 2, 3], [4, 5, 6]]", 2), ("rank [[1], [2], [3]]", 1),
        ("rank [[0, 0], [0, 0]]", 0), ("rank [[1, 0, 0], [0, 1, 0], [0, 0, 1]]", 3),
        ("rank [[1, 2, 3], [4, 5, 6], [7, 8, 9]]", 2),        # row 1 + row 3 = 2 * row 2
        ("rank [[sqrt(2), 2], [1, sqrt(2)]]", 1), ("rank [[1, I], [I, -1]]", 1),  # row 2 = I * row 1
        ("rank [[a, 2*a, 1], [b, 2*b, 0]]", None),
    ],
)
def test_rank_has_a_lower_and_an_upper_bound(text, rank) -> None:
    if rank is None:  # minor -b of the columns 1 and 3
        verdict = judge(text, n(2))
        assert verdict.status is V and len(verdict.assumptions) == 1
        assert judge(text, n(1)).status is D and judge(text, n(3)).status is D
        return
    assert [judge(text, n(r)).status for r in (rank - 1, rank, rank + 1)] == [D, V, D]


@pytest.mark.parametrize(
    ("reduced", "pivots", "status"),
    [
        ([[1, 2, 0], [0, 0, 1]], [n(0), n(2)], V),
        ([[1, 0, 0], [0, 1, 0]], [n(0), n(1)], D),            # canonical and of rank 2, but another row space
        ([[1, 2, 1], [0, 0, 1]], [n(0), n(2)], D),            # equivalent, but not cleared above the pivot
        ([[2, 4, 0], [0, 0, 1]], [n(0), n(2)], D),            # leading entry 2
        ([[0, 0, 1], [1, 2, 0]], [n(2), n(0)], D),            # rows not in staircase order
        ([[1, 2, 0], [0, 0, 1]], [n(0), n(1)], D),            # wrong pivot column
        ([[1, 2, 0], [0, 0, 0]], [n(0)], D),                  # a row was lost
        ([[1, 2, 0]], [n(0)], D),                             # shape
    ],
)
def test_rref_needs_canonical_form_and_row_equivalence(reduced, pivots, status) -> None:
    assert judge("rref [[1, 2, 3], [2, 4, 7]]", (reduced, pivots)).status is status


def test_rref_special_cases() -> None:
    zero, one = [[0, 0], [0, 0]], [[1, 0], [0, 1]]
    assert judge("rref [[0, 0], [0, 0]]", (zero, [])).status is V
    assert judge("rref [[0, 0], [0, 5]]", (zero, [])).status is D
    assert judge("rref [[3, 1], [1, 1]]", (one, [n(0), n(1)])).status is V
    assert judge("rref [[0, 2], [0, 3]]", ([[0, 1], [0, 0]], [n(1)])).status is V
    # Pivot column (a, 0): one row less at a = 0
    verdict = judge("rref [[a, 1], [0, 0]]", ([[1, 1 / a], [0, 0]], [n(0)]), stated="1/a")
    assert (verdict.status, verdict.assumptions) == (V, ("a != 0",))


# ---------------------------------------------------------------------------
# Eigenvalues and eigenvectors
# ---------------------------------------------------------------------------

COMPANION = "[[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [1, 1, 0, 0, 0]]"  # t^5 - t - 1
QUINTIC = [CRootOf(x**5 - x - 1, k) for k in range(5)]


@pytest.mark.parametrize(
    ("matrix", "spectrum", "status"),
    [
        ("[[2, 1], [1, 2]]", {1: n(1), 3: n(1)}, V),
        ("[[2, 1], [1, 2]]", {1: n(1), 4: n(1)}, D),
        ("[[2, 1], [1, 2]]", {1: n(1)}, D),                         # incomplete
        ("[[2, 1], [1, 2]]", {1: n(2)}, D),                         # total 2 = size, still wrong
        ("[[0, -1], [1, 0]]", {I: n(1), -I: n(1)}, V),
        ("[[5, 0], [0, 5]]", {5: n(2)}, V),
        ("[[2, 1, 0], [0, 2, 0], [0, 0, 3]]", {2: n(2), 3: n(1)}, V),
        ("[[2, 1, 0], [0, 2, 0], [0, 0, 3]]", {2: n(1), 3: n(2)}, D),  # right values, right total
        ("[[1, 1], [1, 0]]", {(1 + sqrt(5)) / 2: n(1), (1 - sqrt(5)) / 2: n(1)}, V),
        ("[[1, 1], [1, 0]]", {Rational(809016994, 5 * 10**8): n(1), Rational(-309016994, 5 * 10**8): n(1)}, D),
        ("[[sqrt(2), 0], [0, pi]]", {sqrt(2): n(1), symbols("p"): n(1)}, D),
        (COMPANION, {r: n(1) for r in QUINTIC}, V),
        (COMPANION, {**{r: n(1) for r in QUINTIC[:3]}, QUINTIC[3]: n(2)}, D),
        ("[[0, 0], [0, 0]]", {0: n(2)}, V),
    ],
)
def test_eigenvalues(matrix, spectrum, status) -> None:
    answer = tuple((exactly(value), int(m)) for value, m in spectrum.items())
    assert judge(f"eigenvalues {matrix}", answer).status is status


def test_rational_spectrum_with_a_value_listed_twice() -> None:
    """t^2 - 2 has the roots sqrt(2), -sqrt(2). Two spellings of one root hide the other."""
    matrix = "eigenvalues [[0, 2], [1, 0]]"
    raw = Mul(2, Pow(2, Rational(-1, 2), evaluate=False), evaluate=False)  # 2/sqrt(2)
    verdict = judge(matrix, (((sqrt(2), n(1)), (raw, n(1)))))
    assert (verdict.status, verdict.evidence) == (D, Evidence.EXACT)
    assert judge(matrix, ((sqrt(2), n(1)), (sqrt(2), n(1)))).status is D
    assert judge(matrix, ((sqrt(2), n(1)), (-raw, n(1)))).status is V


def test_undecidable_comparison_of_eigenvalues_stays_inconclusive(monkeypatch) -> None:
    monkeypatch.setattr(matrix_check, "different", lambda *_: False)
    monkeypatch.setattr(matrix_check, "same_value", lambda *_: False)
    verdict = judge("eigenvalues [[0, 2], [1, 0]]", ((sqrt(2), n(1)), (-sqrt(2), n(1))))
    assert (verdict.status, verdict.reason) == (U, Reason.UNDECIDED)


def spaces(*items):
    return tuple((exactly(value), n(m), tuple(exactly(v) for v in vectors)) for value, m, vectors in items)


@pytest.mark.parametrize(
    ("matrix", "answer", "status"),
    [
        ("[[2, 0], [0, 5]]", spaces((2, 1, [[1, 0]]), (5, 1, [[0, 1]])), V),
        ("[[2, 0], [0, 5]]", spaces((2, 1, [[7, 0]]), (5, 1, [[0, -1]])), V),        # any nonzero multiple
        ("[[2, 0], [0, 5]]", spaces((2, 1, [[0, 1]]), (5, 1, [[1, 0]])), D),         # swapped
        ("[[2, 0], [0, 5]]", spaces((2, 1, [[0, 0]]), (5, 1, [[0, 1]])), D),         # zero vector
        ("[[2, 0], [0, 5]]", spaces((2, 1, [[1, 0]])), D),                           # one value is missing
        ("[[5, 0], [0, 5]]", spaces((5, 2, [[1, 0], [0, 1]])), V),
        ("[[5, 0], [0, 5]]", spaces((5, 2, [[1, 0], [2, 0]])), D),                   # dependent
        ("[[5, 0], [0, 5]]", spaces((5, 2, [[1, 0]])), D),                           # eigenspace has dimension 2
        ("[[5, 1], [0, 5]]", spaces((5, 2, [[1, 0]])), V),                           # defective
        ("[[0, -1], [1, 0]]", spaces((I, 1, [[I, 1]]), (-I, 1, [[-I, 1]])), V),      # (-1, I) = I*(I, 1)
        ("[[0, -1], [1, 0]]", spaces((I, 1, [[-I, 1]]), (-I, 1, [[I, 1]])), D),
        ("[[2, 0], [0, 5]]", spaces((2, 1, [[1]]), (5, 1, [[0, 1]])), D),            # length
    ],
)
def test_eigenvectors(matrix, answer, status) -> None:
    assert judge(f"eigenvectors {matrix}", answer).status is status


# ---------------------------------------------------------------------------
# Linear systems
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer", "status", "complete"),
    [
        ("[[1, 2], [3, 4]] x = [5; 6]", {x1: -4, x2: Rational(9, 2)}, V, True),
        ("[[1, 2], [3, 4]] x = [5; 6]", {x1: 1, x2: 2}, D, False),                 # first row only
        ("[[1, 1], [1, 1]] x = [2; 2]", {x1: 2 - x2}, V, True),
        ("[[1, 1], [1, 1]] x = [2; 2]", {x1: 1, x2: 1}, V, False),                 # one of many
        ("[[1, 1], [1, 1]] x = [1; 2]", NOTHING, V, True),
        ("[[1, 1], [1, 1]] x = [2; 2]", NOTHING, U, False),
        ("[[1, 2], [3, 4]] x = [5; 6]", NOTHING, U, False),
        ("[[1, 2, 3]] x = [6]", {x1: 6 - 2 * x2 - 3 * x3}, V, True),
        ("[[1], [2]] x = [1; 3]", NOTHING, V, True),
        ("[[0, 0], [0, 0]] x = [0; 0]", {}, V, True),                              # everything
        ("[[0, 0], [0, 0]] x = [0; 1]", NOTHING, V, True),
        ("[[1, 0], [0, 1]] * [[1, 2], [3, 4]] x = [[1, 1], [0, 2]] * [2; 3]", {x1: -4, x2: Rational(9, 2)}, V, True),
    ],
)
def test_linear_systems(text, answer, status, complete) -> None:
    verdict = judge(text, answer)
    assert (verdict.status, verdict.completeness is Completeness.PROVEN) == (status, complete)


# ---------------------------------------------------------------------------
# Parameters: exceptional values are always named
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "answer", "conditions"),
    [
        ("rank [[a, 1], [1, 1]]", "conditional", "2", ["a - 1 != 0"]),
        ("rank [[a, 2*a], [b, 2*b]]", "conditional", "1", ["a != 0"]),
        ("rank [[a, 1], [0, 0]]", "solved", "1", []),                              # the entry 1 is enough
        ("rank [[exp(a), 0], [0, 1]]", "solved", "2", []),                         # exp has no zero
        ("inv [[a, 1], [1, 1]]", "conditional", "[[1/(a - 1), -1/(a - 1)], [-1/(a - 1), a/(a - 1)]]", ["a - 1 != 0"]),
        ("rref [[a, 1], [0, 0]]", "conditional", "[[1, 1/a], [0, 0]]", ["a != 0"]),
        ("[[a, 1], [1, 1]] x = [1; 2]", "conditional", "[[-1/(a - 1)], [(2*a - 1)/(a - 1)]]", ["a - 1 != 0"]),
        ("[[1, 1], [1, 1]] x = [a; b]", "no_solution", "no solution under the listed conditions", ["-a + b != 0"]),
        ("[[a, a], [1, 1]] x = [a; 1]", "parametric", "[[1 - x2], [x2]]", []),
        ("eigenvectors [[1, a], [0, 1]]", "conditional", "1: [[1], [0]]", ["a != 0"]),  # a = 0: the whole plane
        ("eigenvalues [[a, 0], [0, 1]]", "conditional", "a (multiplicity 1); 1 (multiplicity 1)", ["a - 1 != 0"]),
        ("eigenvalues [[a, 0], [0, a]]", "solved", "a (multiplicity 2)", []),
        ("inv [[a, 2*a], [2, 4]]", "does_not_exist", "the matrix is singular and has no inverse", []),
        ("[[a, 1], [1, 1]]", "conditional", "[[a, 1], [1, 1]]", ["a - 1 != 0"]),   # rank and inverse are shown too
    ],
)
def test_parametric_answers_state_and_verify_their_conditions(text, status, answer, conditions) -> None:
    output, data = solve(text)
    assert (output["status"], output["answer"]) == (status, answer)
    assert json.loads(output.get("conditions", "[]")) == conditions
    assert (data["status"], data["assumptions"]) == ("verified", conditions)


def test_a_condition_forgotten_by_the_solver_is_added_by_the_check() -> None:
    assert judge("rank [[a, 1], [1, 1]]", n(2)).assumptions == ("a - 1 != 0",)
    # Vectors with their own pole: at c = 0 the eigenvectors of [[a, b], [c, d]] look different
    output, data = solve("eigenvectors [[a, b], [c, d]]")
    assert data["status"] == "verified" and "c != 0" in json.loads(output["conditions"])


def test_impossible_condition_proves_nothing() -> None:
    never = "1/((a + 1)^2 - a^2 - 2*a - 1)"
    assert judge("rank [[a, 1], [1, 1]]", n(2), stated=never).status is U
    assert judge("[[1, 1], [1, 1]] x = [2; 2]", stated=never).status is U


def test_symbols_are_not_assumed_to_be_real() -> None:
    # a^2 + 1 vanishes at a = I, although it has no real zero
    assert judge("rank [[a, -1], [1, a]]", n(2)).assumptions == ("a**2 + 1 != 0",)
    # sqrt(a^2) = a holds for some a only
    verdict = judge("trace [[sqrt(a^2), 0], [0, 0]]", a)
    assert verdict.status is U
    assert judge("trace [[sqrt(a^2), 0], [0, 0]]", -a).reason is Reason.LOCAL_ONLY


def test_general_symbolic_3x3_is_not_mistaken_for_singular() -> None:
    """Regression: the sample points used to be an arithmetic progression, where every such determinant is 0."""
    output, data = solve("inv [[a, b, c], [d, f, g], [h, k, m]]")
    assert (output["status"], data["status"]) == ("conditional", "verified")


# ---------------------------------------------------------------------------
# Domain and decimals
# ---------------------------------------------------------------------------


def test_cancelled_poles_stay_visible() -> None:
    output, data = solve("det [[x/x, 1], [0, (y - 1)/(y - 1)]]")
    assert (output["answer"], json.loads(output["domain_restrictions"])) == ("1", ["x != 0", "y - 1 != 0"])
    assert (data["status"], data["assumptions"]) == ("verified", ["x != 0", "y - 1 != 0"])
    output, data = solve("[[1, 0], [0, 1]] x = [1/c - 1/c; 2]")
    assert data["assumptions"] == ["c != 0"]


def test_input_that_is_nowhere_defined_is_refused() -> None:
    from mathbridge.parser.limits import UndefinedExpressionError

    with pytest.raises(UndefinedExpressionError):
        solve("det [[0/((x + 1)^2 - x^2 - 2*x - 1), 1], [1, 1]]")


NOWHERE = "1/((t + 1)^2 - t^2 - 2*t - 1)"  # SymPy does not see that this is 1/0


@pytest.mark.parametrize(
    ("text", "status"),
    [
        (f"inv [[{NOWHERE} - {NOWHERE}, 1], [0, 1]]", U),        # the pole is cancelled: singular on paper only
        (f"[[1, 1], [1, 1]] x = [1; 2 + 0*{NOWHERE}]", U),       # in the constants of the system
        (f"[[1, 1], [1, 1 + 0*{NOWHERE}]] x = [1; 2]", U),
        ("inv [[1/t - 1/t, 1], [0, 1]]", V),                     # controls: defined for t != 0
        ("[[1, 1], [1, 1]] x = [1; 2 + 0*(1/t)]", V),
    ],
)
def test_nothing_is_certified_for_input_that_is_nowhere_defined(text, status) -> None:
    assert judge(text).status is status  # the solver is not asked


def test_unknown_domain_prevents_verified(monkeypatch) -> None:
    from mathbridge.parser import matrices

    def broken(*_args):
        raise ValueError

    monkeypatch.setattr(matrices, "node_restrictions", broken)
    for text in ("det [[1, 2], [3, 4]]", "inv [[1, 2], [2, 4]]", "[[1, 1], [1, 1]] x = [1; 2]"):
        assert solve(text)[1]["status"] == "inconclusive"


@pytest.mark.parametrize(
    "text", ["det [[0.5, 1], [1, 1]]", "rank [[0.5*x - 0.5*x, 1], [1, 1]]", "inv [[1.0, 2], [2, 4]]",
             "[[1, 1], [1, 1]] x = [0.1; 0.2]", "eigenvalues [[1e0, 0], [0, 2]]"])
def test_decimals_give_no_verdict(text) -> None:
    output, data = solve(text)
    assert (data["status"], data["reason"]) == ("inconclusive", "decimal") and output["status"] != "rejected"


# ---------------------------------------------------------------------------
# Corrupted solver answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "key", "value"),
    [
        ("det [[1, 2], [3, 4]]", "answer", Integer(777)),
        ("inv [[1, 2], [3, 4]]", "answer", Matrix([[777, 0], [0, 1]])),
        ("rank [[1, 2], [2, 4]]", "answer", 777),
        ("trace [[1, 2], [3, 4]]", "answer", Integer(777)),
        ("transpose [[1, 2], [3, 4]]", "answer", Matrix([[777, 3], [2, 4]])),
        ("rref [[1, 2], [2, 4]]", "answer", Matrix([[1, 777], [0, 0]])),
        ("eigenvalues [[2, 1], [1, 2]]", "answer", {Integer(777): 1, Integer(3): 1}),
        ("eigenvectors [[2, 0], [0, 5]]", "answer",
         [(Integer(2), 1, [Matrix([1, 777])]), (Integer(5), 1, [Matrix([0, 1])])]),
        ("[[1, 2], [3, 4]] x = [5; 6]", "answer", Matrix([777, 1])),
        ("[[1, 2], [3, 4]] + [[1, 1], [1, 1]]", "answer", Matrix([[777, 3], [4, 5]])),
        ("[[1, 2], [2, 4]]", "summary", {"shape": (2, 2), "rank": 777, "det": Integer(0), "trace": Integer(5)}),
    ],
)
def test_corrupted_answers_are_withheld(text, key, value, monkeypatch) -> None:
    real = solver_matrices.solve_matrix_problem
    monkeypatch.setattr(solver_matrices, "solve_matrix_problem", lambda *args: {**real(*args), key: value})
    output, data = solve(text)
    assert (output["status"], data["status"]) == ("rejected", "disproven")
    assert "777" not in json.dumps(output) and not {"solutions", "conditions", "rank", "pivot_columns"} & set(output)


def test_false_no_solution_is_downgraded(monkeypatch) -> None:
    real = solver_matrices.solve_matrix_problem
    monkeypatch.setattr(solver_matrices, "solve_matrix_problem", lambda *args: {**real(*args), "answer": None})
    output, data = solve("[[1, 2], [3, 4]] x = [5; 6]")
    assert (output["status"], output["solutions_complete"]) == ("no_solution_found", "not_guaranteed")
    assert data["status"] == "inconclusive"


# ---------------------------------------------------------------------------
# Limits and real workers
# ---------------------------------------------------------------------------


def test_time_and_memory_failures_keep_the_answer(monkeypatch) -> None:
    def endless(*_args):
        while True:
            pass

    def exhausted(*_args):
        raise MemoryError

    monkeypatch.setattr(soft_deadline, "MAX_SECONDS", 0.3)
    for failure, reason in ((endless, "budget"), (exhausted, "memory")):
        monkeypatch.setattr(exact_check, "exact_zero", failure)
        output, data = solve("det [[1, 2], [3, 4]]")
        assert (output["answer"], data["status"], data["reason"]) == ("-2", "inconclusive", reason)


def test_largest_matrices_stay_within_the_check_budget() -> None:
    """8x8 numeric: Fibonacci-like band matrix with ones; 4x4 symbolic diagonal plus a corner."""
    rows = "; ".join(", ".join("1" if i >= j else "0" for j in range(8)) for i in range(8))
    start = time.monotonic()
    # Lower triangle of ones: the inverse has 1 on the diagonal and -1 below it
    expected = [[1 if i == j else -1 if i == j + 1 else 0 for j in range(8)] for i in range(8)]
    assert judge(f"inv [{rows}]", expected).status is V
    assert judge("det [[a, 0, 0, 1], [0, b, 0, 0], [0, 0, c, 0], [1, 0, 0, d]]", b * c * (a * d - 1)).status is V
    assert time.monotonic() - start < 4


@pytest.mark.parametrize(
    "text",
    ["inv [[q7, 1], [1, 7919]]", "rank [[q7, 7919], [1, 1]]", "[[q7, 1], [1, 1]] x = [7919; 2]",
     "[[q7, 1], [0, 7919]]^3", "[[q7, 1], [1, 7919]]", "inv [[q7, 2*q7], [2, 4]]"],
)
def test_no_legacy_parser_or_generated_code(text) -> None:
    result = run_with(_TRIPWIRE, "solve_text", text)
    assert result.status is ExecutionStatus.OK, (result.status, result.code)
    assert json.loads(result.output["verification"])["status"] == "verified"


def test_fresh_workers_agree() -> None:
    for text in ("eigenvectors [[a, b], [c, d]]", "[[a, b, 1], [c, d, 1]] x = [1; 2]"):
        first, second = (run_with("", "solve_text", text) for _ in range(2))
        assert first.status is ExecutionStatus.OK and first.output == second.output
        assert json.loads(first.output["verification"])["status"] == "verified"


def test_response_limit_with_matrix_conditions() -> None:
    """One byte too little: the conditions of the verdict are dropped, the ones of the answer stay."""
    text = "inv [[a, b, c], [d, f, g], [h, k, m]]"
    full = run_with("", "solve_text", text)
    size = len(encode_response(full))
    assert size > 1024  # the smallest limit that a request can set
    short = run_with("", "solve_text", text, ExecutionLimits(max_response_bytes=size - 1))
    data = json.loads(short.output["verification"])
    assert (data["status"], data["reason"], data["omitted"]) == ("inconclusive", "too_large", 1)
    assert short.output["conditions"] == full.output["conditions"]


@pytest.mark.parametrize(
    "text",
    [
        "eigenvectors [[a, b, c, d], [b, a, d, c], [c, d, a, b], [d, c, b, a]]",
        "rref [[a^30, b^30, 1], [c^30, d^30, 1], [a, b, c]]",
        "inv [[1/(a - b), 1/(b - c), 1], [1/(c - d), 1/(d - a), 1], [a, b, c]]",
        "rank [[exp(a), sin(b), cos(c)], [sin(a), exp(b), sin(c)], [cos(a), cos(b), exp(c)]]",
    ],
)
def test_adversarial_matrices_end_within_the_limits(text) -> None:
    start = time.monotonic()
    result = run_with("", "solve_text", text)
    assert time.monotonic() - start < 20
    assert result.status in (ExecutionStatus.OK, ExecutionStatus.CPU_LIMIT, ExecutionStatus.INPUT_ERROR)
    if result.status is ExecutionStatus.OK:
        assert json.loads(result.output["verification"])["status"] != "disproven"
