"""End-to-end tests of the trusted solver jobs through ``run_job`` (Task 02C-5).

Every problem runs in a real production worker process (fixed registry, isolated bootstrap,
resource limits). Expected answers were derived by hand, not copied from the solver.
"""

import json
import os
import sys
import threading
from pathlib import Path

import pytest

from mathbridge.execution import executor
from mathbridge.execution.executor import MAX_CONCURRENT_WORKERS, quarantined_workers, run_job
from mathbridge.execution.protocol import FIXED_ERRORS, ExecutionLimits, ExecutionStatus
from mathbridge.execution.worker import _BOOTSTRAP, worker_command

S = ExecutionStatus
ROOT = Path(__file__).resolve().parents[1]
IS_LINUX = sys.platform.startswith("linux")
OUTER_TIMEOUT = 60.0


def solved(job: str, text: str) -> dict:
    result = run_job(job, text)
    assert result.status is S.OK, (result.status, result.code)
    return dict(result.output)


def check(output: dict, status: str, answer: str, **fields: str) -> None:
    assert (output["status"], output["answer"]) == (status, answer)
    assert {name: output.get(name) for name in fields} == fields
    assert output["answer_latex"]


# ---------------------------------------------------------------------------
# Correct results: typed text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "answer", "fields"),
    [
        # Expressions and equations
        ("1/3 + 1/6", "solved", "1/2", {"operation": "simplify"}),
        ("simplify sin(x)^2 + cos(x)^2", "solved", "1", {}),
        ("sqrt(8)", "solved", "2*sqrt(2)", {"approx": "2.82842712474619"}),
        ("2^10 = 1024", "true", "true", {"operation": "equality_check"}),
        ("2 + 2 = 5", "false", "false", {}),
        ("x^2 - 5x + 6 = 0", "solved", "x = 2; x = 3", {"solutions": '["2", "3"]', "solutions_complete": "true"}),
        ("solve x^2 + 1 = 0", "solved", "x = -I; x = I", {}),
        ("solve a*x = b for x", "solved", "x = b/a", {}),
        ("solve (x^2 - 1)/(x - 1) = 0", "solved", "x = -1", {}),  # x = 1 is excluded
        ("solve 1/x = 0", "no_solution", "no solution", {"solutions": "[]"}),
        ("solve x = x + 1", "no_solution", "no solution", {}),
        ("solve 2*(x + 1) = 2*x + 2", "identity", "true wherever both sides are defined", {}),
        ("solve sqrt(x) = -1", "no_solution_found", "no solution found", {"solutions_complete": "not_guaranteed"}),
        ("solve sin(x) = 1/2", "solved", "x = pi/6; x = 5*pi/6", {"solutions_complete": "not_guaranteed"}),
        ("solve x + y = 3, x - y = 1", "solved", "x = 2, y = 1", {"solutions": '[{"x": "2", "y": "1"}]'}),
        ("solve x + y = 2, 2x + 2y = 4", "parametric", "x = 2 - y", {}),
        ("solve x + y = 2, x + y = 3", "no_solution", "no solution", {"solutions_complete": "true"}),
        # Derivatives
        ("differentiate x^3", "solved", "3*x**2", {"operation": "derivative"}),
        ("d^2/dx^2 x^5", "solved", "20*x**3", {"variables": "x, x"}),
        ("partial x^2*y^3 wrt x, y", "solved", "6*x*y**2", {"operation": "partial_derivative"}),
        # Single integrals
        ("integrate x^2 dx", "solved", "x**3/3", {"constant_omitted": "true"}),
        ("integrate x^2 dx from 0 to 1", "solved", "1/3", {"operation": "definite_integral"}),
        ("integrate x^2 dx from 1 to 0", "solved", "-1/3", {}),  # reversed bounds change the sign
        ("integrate sqrt(x^2) dx from -1 to 1", "solved", "1", {}),  # |x| on the real axis, not 0
        ("integrate exp(-x^2) dx from -oo to oo", "solved", "sqrt(pi)", {}),
        ("integrate 1/x^2 dx from -1 to 1", "divergent", "oo", {}),  # not -2: pole inside
        ("integrate 1/x dx from -1 to 1", "undefined", "the integral does not converge", {}),
        # Limits
        ("limit sin(x)/x as x -> 0", "solved", "1", {"operation": "limit"}),
        ("limit (1 + 1/x)^x as x -> oo", "solved", "E", {}),
        ("limit 1/x^2 as x -> 0", "infinite", "oo", {}),
        ("limit abs(x)/x as x -> 0", "does_not_exist", "the limit does not exist", {"left": "-1", "right": "1"}),
        # ODEs
        ("y' = y, y(0) = 3", "solved", "y(x) = 3*exp(x)", {"operation": "ode"}),
        ("y'' + y = 0, y(0) = 0, y'(0) = 1", "solved", "y(x) = sin(x)", {"order": "2"}),
        # Matrices
        ("det [[1, 2], [3, 4]]", "solved", "-2", {"operation": "matrix_det"}),
        ("inv [[1, 2], [3, 4]]", "solved", "[[-2, 1], [3/2, -1/2]]", {}),
        ("inv [[1, 2], [2, 4]]", "does_not_exist", "the matrix is singular and has no inverse", {}),
        ("transpose [[1, 2, 3], [4, 5, 6]]", "solved", "[[1, 4], [2, 5], [3, 6]]", {}),
        ("rref [[1, 2], [2, 4]]", "solved", "[[1, 2], [0, 0]]", {"pivot_columns": "[1]"}),
        ("rank [[1, 2], [2, 4]]", "solved", "1", {}),
        ("trace [[a, 2], [3, 4]]", "solved", "a + 4", {}),
        ("[[1, 2], [3, 4]] * [[0, 1], [1, 0]]", "solved", "[[2, 1], [4, 3]]", {"operation": "matrix_arithmetic"}),
        ("[[1, 2], [3, 4]] x = [5; 6]", "solved", "[[-4], [9/2]]", {"variables": "x1, x2"}),
        ("[[1, 1], [1, 1]] x = [1; 2]", "no_solution", "no solution", {}),
        ("[[1, 1], [1, 1]] x = [2; 2]", "parametric", "[[2 - x2], [x2]]", {}),
    ],
)
def test_text_problems(text: str, status: str, answer: str, fields: dict) -> None:
    check(solved("solve_text", text), status, answer, **fields)


def test_eigenvalues_and_vectors() -> None:
    output = solved("solve_text", "eigenvalues [[2, 1], [1, 2]]")
    assert {(e["value"], e["multiplicity"]) for e in json.loads(output["solutions"])} == {("1", 1), ("3", 1)}
    output = solved("solve_text", "eigenvectors [[2, 0], [0, 5]]")
    assert {(e["value"], tuple(e["vectors"])) for e in json.loads(output["solutions"])} == {
        ("2", ("[[1], [0]]",)), ("5", ("[[0], [1]]",))}


def test_general_ode_solution_keeps_its_constants() -> None:
    assert solved("solve_text", "y'' + y = 0")["answer"] == "y(x) = C1*sin(x) + C2*cos(x)"


def test_polynomial_without_radicals_keeps_exact_roots() -> None:
    output = solved("solve_text", "solve x^5 - x - 1 = 0")
    assert len(json.loads(output["solutions"])) == 5 and output["solutions_complete"] == "true"
    # The only real root, by Newton iteration: 1.16730397826142
    assert "1.16730397826142" in json.loads(output["approximations"])


def test_convergence_condition_is_reported_not_dropped() -> None:
    output = solved("solve_text", "integrate exp(-a*x) dx from 0 to oo")
    assert output["status"] == "conditional"
    assert "1/a" in output["answer"] and "Abs(arg(a)) < pi/2" in output["answer"]


def test_integral_without_closed_form_stays_exact_with_an_approximation() -> None:
    output = solved("solve_text", "integrate x^x dx from 0 to 1")
    assert (output["status"], output["answer"]) == ("no_closed_form", "Integral(x**x, (x, 0, 1))")
    # Independent: sum over n >= 1 of (-1)^(n+1) / n^n
    assert float(output["approx"]) == pytest.approx(sum((-1) ** (n + 1) / n**n for n in range(1, 30)), abs=1e-12)


# ---------------------------------------------------------------------------
# Multiple integrals: order and bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "answer", "variables"),
    [
        ("double integrate x*y dx dy", "x**2*y**2/4", "x, y"),
        ("integrate x*y^2 dx dy from 0 to 1, 0 to 2", "4/3", "x, y"),       # 1/2 * 8/3
        ("integrate x*y^2 dy dx from 0 to 1, 0 to 2", "2/3", "y, x"),       # 1/3 * 2: the bounds follow the order
        ("integrate x*y^2 dx dy from 0 to y, 0 to 1", "1/10", "x, y"),      # int y^4/2
        ("double integrate x from y = 0 to x, x = 0 to 1", "1/3", "y, x"),  # int x^2
        ("double integrate 1 dy dx from 0 to sqrt(1-x^2), -1 to 1", "pi/2", "y, x"),  # half disc
        ("triple integrate x*y*z dx dy dz from 0 to y, 0 to z, 0 to 1", "1/48", "x, y, z"),  # int z^5/8
    ],
)
def test_multiple_integral_semantics(text: str, answer: str, variables: str) -> None:
    check(solved("solve_text", text), "solved", answer, variables=variables, integration_order="innermost_first")


def test_conditional_inner_integral_is_never_shown_as_the_whole_answer() -> None:
    output = solved("solve_text", "double integrate exp(-a*x)*y dx dy from 0 to oo, 0 to 1")
    assert output["status"] == "no_closed_form"
    assert output["answer"] == "Integral(y*exp(-a*x), (x, 0, oo), (y, 0, 1))"


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "answer", "operation"),
    [
        (r"\frac{1}{2} + \frac{1}{3}", "solved", "5/6", "simplify"),
        (r"x^2 = 9", "solved", "x = -3; x = 3", "solve"),
        (r"\frac{d}{dx} \sin(x^2)", "solved", "2*x*cos(x**2)", "derivative"),
        (r"\int_{0}^{1} x^{2} \, dx", "solved", "1/3", "definite_integral"),
        (r"\int_{0}^{1} \int_{0}^{x} x y \, dy \, dx", "solved", "1/8", "definite_multiple_integral"),
        (r"\lim_{x \to 0} \frac{\sin x}{x}", "solved", "1", "limit"),
        (r"y'' + y = 0", "solved", "y(x) = C1*sin(x) + C2*cos(x)", "ode"),
        (r"\det \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}", "solved", "-2", "matrix_det"),
    ],
)
def test_latex_problems(text: str, status: str, answer: str, operation: str) -> None:
    output = solved("solve_latex", text)
    check(output, status, answer, operation=operation)
    assert output["interpreted"]


# ---------------------------------------------------------------------------
# Controlled errors: invalid, ambiguous, unsupported, malicious
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job", "text", "code"),
    [
        ("solve_text", "2x +", "syntax_error"),
        ("solve_text", "", "syntax_error"),
        ("solve_text", "x^2y", "ambiguous_notation"),
        ("solve_text", "x + y = 3", "ambiguous_notation"),  # which variable?
        ("solve_text", "double integrate x*y", "ambiguous_notation"),
        ("solve_text", "1/0", "undefined_expression"),
        ("solve_text", "9^9^9", "limit_exceeded"),
        ("solve_text", "det [[1, 2, 3], [4, 5, 6]]", "matrix_dimension"),
        ("solve_text", "taylor sin(x)", "unsupported_problem"),
        ("solve_text", "graph x^2", "unsupported_problem"),
        ("solve_text", "factor x^2 - 1", "unsupported_problem"),
        ("solve_text", "solve cos(x) = x", "unsupported_problem"),   # no closed form for the root
        ("solve_latex", r"\sum_{n=1}^{3} n", "syntax_error"),
        ("solve_latex", r"x^{2}^{3}", "ambiguous_notation"),
    ],
)
def test_controlled_input_errors(job: str, text: str, code: str) -> None:
    result = run_job(job, text)
    assert (result.status, result.code) == (S.INPUT_ERROR, code)
    assert not result.output


MALICIOUS = [
    ("solve_text", "__import__('os').system('touch {marker}')"),
    ("solve_text", "().__class__.__bases__[0].__subclasses__()"),
    ("solve_text", "solve eval('1') = x"),
    ("solve_text", "integrate open('/etc/passwd').read() dx"),
    ("solve_text", "[[__import__('os'), 1], [1, 1]]"),
    ("solve_text", "limit exec('x=1') as x -> 0"),
    ("solve_text", "lambda x: x"),
    ("solve_text", "x.__class__"),
    ("solve_text", "y' = __import__('os').getpid()"),
    ("solve_latex", r"\input{/etc/passwd}"),
    ("solve_latex", r"\immediate\write18{id}"),
    ("solve_latex", r"\int __import__('os') \, dx"),
]


@pytest.mark.parametrize(("job", "text"), MALICIOUS)
def test_malicious_input_is_rejected_without_details(job: str, text: str, tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    result = run_job(job, text.replace("{marker}", str(marker)))
    assert result.status is S.INPUT_ERROR and result.code in {"syntax_error", "ambiguous_notation"}
    assert not marker.exists()
    for leak in ("import", "class", "passwd", "Traceback", "/", "Error"):
        assert leak not in result.message


# ---------------------------------------------------------------------------
# No legacy parser, no dynamic code from user input, no processes (audit hook in the worker)
# ---------------------------------------------------------------------------

# Prepended to the production bootstrap: kills the worker (-> CRASHED) on any forbidden event.
# Dynamic code is allowed only for the exact library functions below AND only with source of the
# expected fixed shape; anything that contains the user's variable name or number is refused.
_TRIPWIRE = r'''
import os as _os, re as _re, sys as _sys
_LEGACY = ("mathbridge.parser.expression_parser", "mathbridge.parser.matrix_parser", "mathbridge.main",
           "mathbridge.classifier.problem_classifier")
_IMPORT = {"_frozen_importlib", "_frozen_importlib_external", "importlib._bootstrap", "importlib._bootstrap_external"}
_SHAPES = {
    ("collections", "namedtuple"): r"lambda _cls, [\w, ]+: _tuple_new\(_cls, \([\w, ]+\)\)",
    ("dataclasses", "add_fns_to_class"): r"def __create_fn__\([\w, ]*\):\n.*",
    ("typing", "__init__"): r"Expr|Symbol",
    ("mpmath.ctx_mp_python", "binary_op"): r"\ndef __[a-z]+__\(self, other\):\n.*",
    ("sympy", "__sympy_debug"): r"False",
    ("sympy.external.importtools", "__sympy_debug"): r"False",
    ("sympy.polys.monomials", "_build"): r"def monomial_[a-z]+\(A, (?:B|k|B, k)\):\n[\w\s(),=+*:<>\[\]-]*",
    ("sympy.parsing.sympy_parser", "parse_expr"): r"from sympy import \*",
    ("sympy.parsing.sympy_parser", "eval_expr"): None,  # by origin, see below
}
_ORIGINS = {  # who may ask SymPy to parse a string, and which strings
    "sympy.physics.units.prefixes": r"Symbol \('[A-Za-z]{1,5}' \)|E ",
    "sympy.integrals.meijerint": r"Integer \(3 \)/Integer \(2 \)",
}
def _audit(event, args, _exit=_os._exit, _frame=_sys._getframe, _match=_re.fullmatch, _all=_re.DOTALL):
    if event == "import" and args[0] in _LEGACY:
        _exit(99)
    if event.split(".")[0] in ("subprocess", "socket", "pty") or event in (
            "os.system", "os.exec", "os.fork", "os.forkpty", "os.posix_spawn", "os.spawn", "code.__new__"):
        _exit(99)
    if event.startswith("ctypes.") and not (event == "ctypes.dlopen" and args[0] is None):
        _exit(99)
    if event not in ("compile", "exec"):
        return
    frame = _frame(1)
    caller = (str(frame.f_globals.get("__name__")), frame.f_code.co_name)
    if caller[0] in _IMPORT:  # real module files only
        name = str(args[1] if event == "compile" else args[0].co_filename)
        if not (name.endswith(".py") or name.startswith("<frozen ")):
            _exit(99)
        return
    if caller not in _SHAPES:
        _exit(99)
    if event == "exec":  # its source was checked when the same function compiled it
        return
    source = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
    if "q7" in source or "7919" in source:
        _exit(99)
    shape = _SHAPES[caller]
    if caller[0] == "sympy.parsing.sympy_parser":
        while frame and str(frame.f_globals.get("__name__")).startswith(
                ("sympy.parsing", "sympy.core.sympify", "sympy.core.cache")):
            frame = frame.f_back
        origin = _ORIGINS.get(str(frame.f_globals.get("__name__")))
        if origin is None:
            _exit(99)
        shape = shape or origin
    if not _match(shape, source, _all):
        _exit(99)
_sys.addaudithook(_audit)
'''


def run_with(prelude: str, job: str, text: str, limits: ExecutionLimits | None = None):
    def argv_for(lifeline_fd: int) -> list[str]:
        argv = worker_command(lifeline_fd)
        argv[argv.index(_BOOTSTRAP)] = prelude + _BOOTSTRAP
        return argv

    return executor._execute(job, text, limits or ExecutionLimits(), argv_for)


@pytest.mark.parametrize(
    ("job", "text"),
    [
        ("solve_text", "(q7 + 1)^2 - q7^2"),
        ("solve_text", "solve q7^2 - 3*q7 + 2 = 0"),
        ("solve_text", "solve sin(q7) = 1/2"),
        ("solve_text", "solve q7 + y = 3, q7 - y = 1"),
        ("solve_text", "differentiate sin(q7)*abs(q7)"),
        ("solve_text", "integrate exp(-q7^2) from 0 to oo wrt q7"),
        ("solve_text", "integrate q7*sin(q7) wrt q7"),
        ("solve_text", "double integrate q7*y wrt q7, y"),
        ("solve_text", "limit sin(q7)/q7 as q7 -> 0"),
        ("solve_text", "y'' + 3*y' + 2*y = 0"),
        ("solve_text", "eigenvalues [[q7, 1], [1, q7]]"),
        ("solve_text", "[[1, 2], [3, 4]] x = [q7; 6]"),
        ("solve_latex", r"\int_{0}^{1} x^{2} \, dx"),
        ("solve_latex", r"\int_{0}^{1} \int_{0}^{x} x y \, dy \, dx"),
        # Further categories; 7919 marks the user's own number where names are single letters
        ("solve_text", "7919 = 7919"),
        ("solve_text", "solve q7 + 1/y = 7919 + 1/y, y = 1"),
        ("solve_text", "solve q7^5 - q7 - 7919 = 0"),
        ("solve_text", "partial q7^2*y^3 wrt q7, y"),
        ("solve_text", "integrate exp(a*q7) from 0 to 1 wrt q7"),
        ("solve_text", "integrate q7^a from 0 to 1 wrt q7"),
        ("solve_text", "double integrate q7*y from q7 = 0 to y, y = 0 to 1"),
        ("solve_text", "y' = 7919*y, y(0) = 1"),
        ("solve_text", "inv [[q7, 1], [1, 7919]]"),
        ("solve_text", "eigenvectors [[7919, 0], [0, q7]]"),
        ("solve_text", "rref [[1, 7919], [2, 4]]"),
        ("solve_latex", r"\frac{d}{dx} \sin(7919 x)"),
        ("solve_latex", r"\lim_{x \to 0} \frac{\sin(7919 x)}{x}"),
        ("solve_latex", r"\begin{pmatrix} 7919 & 2 \\ 3 & 4 \end{pmatrix}"),
        ("solve_latex", r"y'' + 7919 y = 0"),
        ("solve_latex", r"x^2 = 7919"),
        # Equation checks and certificates: parameters, excluded roots, CRootOf, linear systems
        ("solve_text", "solve a*q7^2 + 7919*q7 + c = 0 for q7"),
        ("solve_text", "solve (q7^2 - 1)/(q7 - 1) = 2"),
        ("solve_text", "solve (q7^2 - 2)*(q7^5 - q7 - 1) = 0"),
        ("solve_text", "solve a*q7 + y = 7919, q7 + y = 2 for q7, y"),
    ],
)
def test_no_legacy_parser_or_dynamic_code_from_input(job: str, text: str) -> None:
    result = run_with(_TRIPWIRE, job, text)
    assert result.status is S.OK, (result.status, result.code)


@pytest.mark.parametrize(
    "statement",
    [
        "import mathbridge.parser.expression_parser",
        "import os; os.fork()",
        "import subprocess; subprocess.run(['true'])",
        "import sympy; sympy.sympify('x + 1')",
        "import sympy; sympy.lambdify(sympy.Symbol('x'), sympy.Symbol('x'))",
        "eval('1 + 1')",
        "eval(text)",
        "exec(compile(text, '<user>', 'exec'))",
        "exec(_READY_CODE)",
        "_plain_function.__code__.replace(co_name='other')",
        "import collections; collections.namedtuple('T', 'q7')",
        "from sympy.physics.units.prefixes import Prefix; Prefix('k', 'x + 1', 1)",
        "import ctypes; ctypes.CDLL('/nonexistent/library')",
    ],
    ids=["legacy-parser", "fork", "subprocess", "sympify-string", "lambdify", "eval-constant", "eval-user-text",
         "exec-user-text", "exec-code-object", "code-object", "allowed-function-user-name",
         "allowed-origin-other-string", "ctypes"],
)
def test_tripwire_detects_violations(statement: str) -> None:
    """Negative controls: the hook fires on the statement itself (nothing here is wrapped in exec)."""
    prepared = "_READY_CODE = compile('1', '<x>', 'eval')\n_plain_function = lambda: None\n"
    assert run_with(prepared + _TRIPWIRE + _patched_job(statement), "solve_text", "1 + 1").status is S.CRASHED


def test_tripwire_lets_a_harmless_job_pass() -> None:
    """Control of the controls: the same set-up without a violation is not killed."""
    assert run_with(_TRIPWIRE + _patched_job("pass"), "solve_text", "1 + 1").output["answer"] == "2"


def _patched_job(statement: str) -> str:
    """Prelude that runs ``statement`` inside solve_text's first simplify() call."""
    return f'''
import sys
sys.path.append({str(ROOT)!r})
from mathbridge.execution import worker as _worker
def _job(text):
    from mathbridge.execution import solver_jobs
    def simplify(value):
        {statement}
        return value
    solver_jobs.simplify = simplify
    return solver_jobs.solve_text(text)
_worker.PRODUCTION_JOBS = {{"solve_text": _job}}
'''


def test_unexpected_solver_error_reveals_nothing() -> None:
    result = run_with(_patched_job("raise RuntimeError('API_KEY=sk-test in /Users/me/secret.py')"), "solve_text", "1 + 1")
    assert (result.status, result.code, result.message) == (S.INTERNAL_ERROR, *FIXED_ERRORS[S.INTERNAL_ERROR])


# ---------------------------------------------------------------------------
# Limits, size, concurrency, recovery
# ---------------------------------------------------------------------------

HEAVY = "(1 + x + y + z)^60 - (1 + x + y + z)^59"  # expands to tens of thousands of terms


def test_expensive_problem_is_stopped_and_the_next_one_works() -> None:
    assert run_job("solve_text", HEAVY, ExecutionLimits(wall_seconds=3, cpu_seconds=2)).status is S.CPU_LIMIT
    assert solved("solve_text", "1 + 1")["answer"] == "2"


def test_wall_deadline_applies_to_solver_jobs() -> None:
    waiting = _patched_job("__import__('time').sleep(60)")
    assert run_with(waiting, "solve_text", "1 + 1", ExecutionLimits(wall_seconds=2, cpu_seconds=1)).status is S.TIMEOUT


@pytest.mark.skipif(not IS_LINUX, reason="RLIMIT_AS; run on Linux")
def test_linux_memory_limit_applies_to_solver_jobs() -> None:
    hungry = _patched_job("bytearray(1024 * 2**20)")
    limits = ExecutionLimits(memory_bytes=256 * 2**20)
    assert run_with(hungry, "solve_text", "1 + 1", limits).status is S.MEMORY_LIMIT
    result = run_job("solve_text", "integrate x^2*exp(x)*sin(x) dx", limits)
    assert result.status is S.OK and result.output["status"] == "solved"


def test_oversized_answer_is_refused() -> None:
    # A 4x4 symbolic inverse needs about 9500 characters; the parent accepts 1 KiB here.
    text = "inv [[a, b, c, d], [f, g, h, k], [l, m, n, p], [q, r, s, t]]"
    small = run_job("solve_text", text, ExecutionLimits(max_response_bytes=1024))
    assert (small.status, small.code) == (S.INPUT_ERROR, "limit_exceeded")
    assert "max_answer_size" in small.message
    assert run_job("solve_text", text).status is S.OK


def test_answer_size_limit_is_an_input_error() -> None:
    huge = _patched_job("from sympy import Integer; value = Integer(10)**5000")
    result = run_with(huge, "solve_text", "1 + 1")
    assert (result.status, result.code) == (S.INPUT_ERROR, "limit_exceeded")
    assert "max_answer_size" in result.message


def test_answer_size_check_counts_nodes_digits_and_matrix_entries() -> None:
    from sympy import Add, Integer, Matrix, Symbol

    from mathbridge.execution.solver_jobs import MAX_ANSWER_UNITS, _check_size
    from mathbridge.parser.limits import LimitExceededError

    _check_size(Integer(10) ** 3000)
    _check_size(Matrix(8, 8, lambda i, j: Integer(10) ** 200))  # 64 * 200 digits
    wide = Add(*[Symbol(f"a{i}") for i in range(MAX_ANSWER_UNITS + 1)])
    for value in (Integer(10) ** 5000, 1 / Integer(10) ** 5000, wide, Matrix(8, 8, lambda i, j: Integer(10) ** 400)):
        with pytest.raises(LimitExceededError):
            _check_size(value)


def test_unknown_jobs_are_refused() -> None:
    for job in ("solve", "eval", "solve_text2"):
        assert run_job(job, "1 + 1").status is S.INVALID_REQUEST


def test_concurrent_problems_and_admission() -> None:
    """More callers than slots: every answer is correct for its own input or BUSY, never mixed up."""
    results: dict[int, object] = {}
    barrier = threading.Barrier(MAX_CONCURRENT_WORKERS + 2)

    def call(n: int) -> None:
        barrier.wait(timeout=OUTER_TIMEOUT)
        results[n] = run_job("solve_text", f"{n}^2")

    threads = [threading.Thread(target=call, args=(n,)) for n in range(2, MAX_CONCURRENT_WORKERS + 4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=OUTER_TIMEOUT)
    answered = {n: r for n, r in results.items() if r.status is S.OK}
    assert len(results) == len(threads) and len(answered) >= MAX_CONCURRENT_WORKERS
    assert all(r.output["answer"] == str(n * n) for n, r in answered.items())
    assert all(r.status is S.BUSY for n, r in results.items() if n not in answered)
    assert solved("solve_text", "3 + 4")["answer"] == "7"
    assert quarantined_workers() == 0


def test_solver_modules_load_without_the_legacy_parser() -> None:
    result = run_with(
        _patched_job("import sys; value = __import__('sympy').Integer(sum("
                     "m in sys.modules for m in ('mathbridge.parser.expression_parser', "
                     "'mathbridge.parser.matrix_parser', 'mathbridge.main')))"),
        "solve_text", "1 + 1")
    assert result.output["answer"] == "0"
    assert os.path.exists(ROOT / "mathbridge" / "parser" / "expression_parser.py")  # the names above are real


# ---------------------------------------------------------------------------
# Reported findings (02C-5 review), end to end. More cases: test_execution_solver_semantics.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "status", "answer"),
    [
        ("solve x + 1/y = 2 + 1/y, y = 0", "no_solution", "no solution"),
        ("solve x + 1/(x - 1) = 1 + 1/(x - 1)", "no_solution", "no solution"),
        ("integrate exp(a*x) dx from 0 to 1", "solved", "Piecewise(((exp(a) - 1)/a, Ne(a, 0)), (1, True))"),
        ("integrate x^a dx from 0 to 1", "conditional",
         "Piecewise((1/(a + 1), Ne(a, -1) & (re(a) + 1 > 0)), (Integral(x**a, (x, 0, 1)), Ne(a, -1)), (oo, True))"),
    ],
)
def test_reported_findings(text: str, status: str, answer: str) -> None:
    check(solved("solve_text", text), status, answer)
