"""Isolated worker process: one bounded request in, one bounded response out, then exit (Task 02C-2).

Start it with ``worker_command()`` (never with user-controlled arguments)::

    python -I -B -c <fixed bootstrap> <absolute package root>

``python -I -m mathbridge.execution.worker`` only works when the package is installed:
``-I`` (isolated mode) does not add the current directory to ``sys.path``. The bootstrap keeps
``-I`` and *appends* the parent's own package root, after the standard library and
site-packages, so a file in the repository cannot shadow a standard module. It then checks that
``mathbridge`` was really imported from that root and exits with ``EXIT_SETUP_FAILED`` if not.

Order of work (``main``):

1. Reserve the protocol channel: duplicate fd 1 privately, point fd 1 and fd 2 at /dev/null.
   Accidental ``print``/C-level writes and tracebacks never reach the parent.
2. Signals: SIGINT back to the default action (terminate, no KeyboardInterrupt handling),
   SIGXFSZ ignored (file writes over the limit fail with EFBIG instead of killing the worker),
   SIGALRM ignored (required by ``soft_deadline``: a late alarm must not kill the worker).
3. Baseline resource limits, before the request is read: RLIMIT_CORE 0, RLIMIT_FSIZE 0 (the
   worker writes no files), RLIMIT_NOFILE 64, RLIMIT_CPU at the protocol maximum, and on Linux
   RLIMIT_AS at the protocol maximum. Any failure → fixed INTERNAL_ERROR, nothing is run.
4. Read at most ``MAX_REQUEST_BYTES + 1`` bytes from stdin; decode with the strict protocol.
5. Look up the job in the fixed registry passed to ``main`` (never imported by name).
6. Lower the limits to the request's values: RLIMIT_CPU soft = ``cpu_seconds`` (SIGXCPU),
   hard = ``cpu_hard_seconds`` (SIGKILL); RLIMIT_AS = ``memory_bytes`` on Linux only. Limits
   only ever go down, so a job cannot raise them again. Fail closed on any error.
7. Run the job; map the result or exception to a response (see ``_run``); write it; exit with
   ``os._exit`` so lingering threads or atexit handlers cannot keep the worker alive.

Only this module, the protocol, ``response_budget``, ``soft_deadline`` and the standard library are
imported before step 6; expensive modules (SymPy, the parser) are imported by jobs, after all
limits are applied.

Request limits are trusted parent configuration: the parent must never let public users choose
them. RLIMIT_CPU counts the worker's whole CPU time, including interpreter start-up.

Parent death: the supervisor passes the read end of a "lifeline" pipe and keeps the only write
end. A daemon thread blocks on it; EOF means the parent is gone (the kernel closes its fds when
it dies), and the thread SIGKILLs the worker's own process group. This stops sleeping and
blocked workers. It needs the GIL: native code that holds the GIL without using CPU is not
covered (CPU-bound native code is still stopped by RLIMIT_CPU). Descendants that leave the
process group, or outlive a worker that already exited normally, are not covered.

Limits of the controls:
- RLIMIT_FSIZE = 0 is not a filesystem sandbox: files can still be created empty, truncated,
  deleted and read. Filesystem isolation is a deployment control (read-only root, non-root user).
- MEMORY_LIMIT means "the job raised MemoryError": a best-effort classification of an
  allocation failure, not proof that RLIMIT_AS was exhausted. The reverse also holds: native code
  or an import that fails to allocate may raise something else (SymPy turns it into ImportError)
  or crash, and is then reported as INTERNAL_ERROR or CRASHED. It is not guessed to be memory.
- macOS cannot set RLIMIT_AS: memory is not limited there.
"""

from __future__ import annotations

import math
import os
import re
import signal
import stat
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, NoReturn

try:
    import resource
except ImportError:  # not POSIX: the worker refuses to run jobs (fail closed)
    resource = None  # type: ignore[assignment]

from mathbridge.execution import response_budget, soft_deadline
from mathbridge.execution.protocol import (
    MAX_CPU_SECONDS,
    MAX_MEMORY_BYTES,
    MAX_REQUEST_BYTES,
    MIN_RESPONSE_BYTES,
    ExecutionLimits,
    ExecutionResult,
    ExecutionStatus,
    ProtocolError,
    decode_request,
    encode_response,
)

Job = Callable[[str], Mapping[str, str]]

_STARTED = time.monotonic()  # in a worker process: a little after the parent's own clock started


def _solve_text(text: str) -> Mapping[str, str]:
    from mathbridge.execution.solver_jobs import solve_text  # SymPy: only after all limits are set

    return solve_text(text)


def _solve_latex(text: str) -> Mapping[str, str]:
    from mathbridge.execution.solver_jobs import solve_latex

    return solve_latex(text)


def _explain_text(text: str) -> Mapping[str, str]:
    from mathbridge.execution.solver_jobs import explain_text

    return explain_text(text)


def _explain_latex(text: str) -> Mapping[str, str]:
    from mathbridge.execution.solver_jobs import explain_latex

    return explain_latex(text)


# Production jobs: a fixed allowlist. The legacy parse_expr pipeline must never be registered here.
# Jobs must be fixed, trusted handlers that never start processes: a descendant that calls setsid
# is not contained. Trusted internal use only; not approved for a public API.
PRODUCTION_JOBS: Mapping[str, Job] = MappingProxyType(
    {"solve_text": _solve_text, "solve_latex": _solve_latex,
     "explain_text": _explain_text, "explain_latex": _explain_latex}
)

EXIT_OK = 0              # a complete protocol response was written
EXIT_SETUP_FAILED = 70   # could not even reserve the protocol channel / bootstrap failed
EXIT_WRITE_FAILED = 74   # the response could not be written (parent gone, broken pipe)
EXIT_ABORTED = 75        # a job raised SystemExit/another BaseException: no response written

NOFILE_LIMIT = 64
FSIZE_LIMIT = 0
MEMORY_LIMIT_ENFORCED = sys.platform.startswith("linux")

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

# Fixed responses, encoded once at import so no allocation is needed to report a failure.
# MIN_RESPONSE_BYTES is the smallest response limit a parent can configure.
_INTERNAL_RESPONSE = encode_response(ExecutionResult(ExecutionStatus.INTERNAL_ERROR), MIN_RESPONSE_BYTES)
_INVALID_RESPONSE = encode_response(ExecutionResult(ExecutionStatus.INVALID_REQUEST), MIN_RESPONSE_BYTES)
_MEMORY_RESPONSE = encode_response(ExecutionResult(ExecutionStatus.MEMORY_LIMIT), MIN_RESPONSE_BYTES)

_BOOTSTRAP = (
    "import os, stat, sys\n"
    "if len(sys.argv) != 3 or not sys.argv[2].isdigit() or not sys.argv[2].isascii():\n"
    "    raise SystemExit(70)\n"
    "root, lifeline = sys.argv[1], int(sys.argv[2])\n"
    "if lifeline < 3:\n"
    "    raise SystemExit(70)\n"
    "try:\n"
    "    if not stat.S_ISFIFO(os.fstat(lifeline).st_mode):\n"
    "        raise SystemExit(70)\n"
    "except OSError:\n"
    "    raise SystemExit(70)\n"
    "if not os.path.isabs(root) or not os.path.isfile(os.path.join(root, 'mathbridge', '__init__.py')):\n"
    "    raise SystemExit(70)\n"
    "sys.path.append(root)\n"
    "import mathbridge\n"
    "origin = vars(mathbridge).get('__file__')\n"
    "if type(origin) is not str or not os.path.isabs(origin):\n"
    "    raise SystemExit(70)\n"
    "if os.path.dirname(os.path.dirname(os.path.realpath(origin))) != os.path.realpath(root):\n"
    "    raise SystemExit(70)\n"
    "from mathbridge.execution.worker import PRODUCTION_JOBS, main\n"
    "main(PRODUCTION_JOBS, lifeline_fd=lifeline)\n"
)


def worker_command(lifeline_fd: int, python: str | None = None) -> list[str]:
    """argv that starts a production worker in isolated mode (-I) without writing bytecode (-B).

    ``lifeline_fd`` is the worker-side number of the lifeline pipe's read end (passed with
    ``pass_fds``); the bootstrap exits with ``EXIT_SETUP_FAILED`` unless it is an open pipe.
    """
    if type(lifeline_fd) is not int or lifeline_fd < 3:
        raise ValueError("lifeline_fd must be an int >= 3")
    return [python or sys.executable, "-I", "-B", "-c", _BOOTSTRAP, str(PACKAGE_ROOT), str(lifeline_fd)]


# Enforcement independently verified by MathBridge tests, per platform family. Never inferred
# across platforms. linux evidence (same tests, run in a linux/arm64 container, Stage 02C-4):
# cpu_soft = SIGXCPU, cpu_hard = SIGKILL with SIGXCPU ignored, file_size = EFBIG, open_files =
# EMFILE, memory = MemoryError beyond RLIMIT_AS. core is only configured (no test provokes a dump).
# darwin evidence (tests/test_execution_worker.py): cpu_soft = SIGXCPU kill of a spinning job,
# file_size = EFBIG on write, open_files = EMFILE past the limit. Observed on macOS: no SIGKILL at
# the RLIMIT_CPU hard limit when SIGXCPU is ignored, so cpu_hard is not verified there.
_VERIFIED_ENFORCEMENT: Mapping[str, frozenset[str]] = MappingProxyType(
    {"darwin": frozenset({"cpu_soft", "file_size", "open_files"}),
     "linux": frozenset({"cpu_soft", "cpu_hard", "file_size", "open_files", "memory"})}
)
_CONTROLS = ("cpu_soft", "cpu_hard", "core", "file_size", "open_files", "memory")


def _platform_family() -> str:
    return "linux" if sys.platform.startswith("linux") else sys.platform


def resource_capabilities() -> Mapping[str, Mapping[str, bool]]:
    """Per control: ``supported`` (the platform accepts the limit), ``configured`` (this worker
    applies it here) and ``verified`` (enforcement confirmed by MathBridge tests on this platform
    family). A control can be configured but unverified; nothing is claimed beyond that."""
    posix = resource is not None
    verified = _VERIFIED_ENFORCEMENT.get(_platform_family(), frozenset())
    report = {}
    for control in _CONTROLS:
        supported = posix and (control != "memory" or MEMORY_LIMIT_ENFORCED)
        report[control] = MappingProxyType(
            {"supported": supported, "configured": supported, "verified": supported and control in verified}
        )
    return MappingProxyType(report)


# ---------------------------------------------------------------------------
# Controlled input errors: exact allowlisted exception types → code + fixed template
# ---------------------------------------------------------------------------

_SYNTAX_MESSAGE = "The input is not valid or supported mathematical notation"
_AMBIGUOUS_MESSAGE = "The input uses notation with more than one meaning; please write it more explicitly"
_LIMIT_MESSAGE = "The input is too large or complex to process safely"
_UNDEFINED_MESSAGE = "The expression is undefined, for example because of a division by zero."
_MATRIX_MESSAGE = "The matrix dimensions do not fit this operation."
_UNSUPPORTED_MESSAGE = "This kind of problem, or a method to solve it, is not supported yet."

# limit_name values of the safe parser (checked against mathbridge/parser) and of the solver jobs
# (max_answer_size): only these are echoed.
_KNOWN_LIMIT_NAMES = frozenset(
    {
        "max_answer_size", "max_depth", "max_derivative_order", "max_equations", "max_exponent",
        "max_initial_conditions", "max_input_length", "max_integral_order", "max_latex_commands",
        "max_latex_depth", "max_latex_length", "max_matrix_complexity", "max_matrix_literals",
        "max_matrix_power", "max_matrix_size", "max_number_digits", "max_ode_order",
        "max_result_digits", "max_tokens", "max_variables",
    }
)

# (module, class name, code). Looked up in sys.modules only: if the module was never imported,
# the exception cannot be of that type, and the error path imports nothing.
_INPUT_ERROR_TYPES = (
    ("mathbridge.parser.tokenizer", "MathSyntaxError", "syntax_error"),
    ("mathbridge.parser.tokenizer", "AmbiguousNotationError", "ambiguous_notation"),
    ("mathbridge.parser.limits", "LimitExceededError", "limit_exceeded"),
    ("mathbridge.parser.limits", "UndefinedExpressionError", "undefined_expression"),
    ("mathbridge.parser.matrices", "MatrixDimensionError", "matrix_dimension"),
    ("mathbridge.execution.solver_errors", "UnsupportedProblemError", "unsupported_problem"),
)


def _input_error_code(exc: BaseException) -> str | None:
    """Code for an exception whose type is *exactly* an allowlisted parser error, else None."""
    exc_type = type(exc)
    for module_name, class_name, code in _INPUT_ERROR_TYPES:
        module = sys.modules.get(module_name)
        if module is not None and vars(module).get(class_name) is exc_type:
            return code
    return None


def _position_suffix(exc: BaseException) -> str:
    position = vars(exc).get("position")
    if type(position) is int and 0 <= position < 100_000:
        return f" (at position {position + 1})."
    return "."


def _input_error_message(code: str, exc: BaseException) -> str:
    """Fixed template per code; only an int position or a known limit name is filled in."""
    if code == "syntax_error":
        return _SYNTAX_MESSAGE + _position_suffix(exc)
    if code == "ambiguous_notation":
        return _AMBIGUOUS_MESSAGE + _position_suffix(exc)
    if code == "limit_exceeded":
        name = vars(exc).get("limit_name")
        if type(name) is str and name in _KNOWN_LIMIT_NAMES:
            return f"{_LIMIT_MESSAGE} (limit: {name})."
        return _LIMIT_MESSAGE + "."
    if code == "undefined_expression":
        return _UNDEFINED_MESSAGE
    if code == "unsupported_problem":
        return _UNSUPPORTED_MESSAGE
    return _MATRIX_MESSAGE


_POSITION_RE = r"(?: \(at position [1-9][0-9]{0,5}\))?\."
_APPROVED_INPUT_MESSAGES = MappingProxyType(
    {
        "syntax_error": re.compile(re.escape(_SYNTAX_MESSAGE) + _POSITION_RE),
        "ambiguous_notation": re.compile(re.escape(_AMBIGUOUS_MESSAGE) + _POSITION_RE),
        "limit_exceeded": re.compile(
            re.escape(_LIMIT_MESSAGE)
            + r"(?: \(limit: (?:" + "|".join(sorted(_KNOWN_LIMIT_NAMES)) + r")\))?\."
        ),
        "undefined_expression": re.compile(re.escape(_UNDEFINED_MESSAGE)),
        "matrix_dimension": re.compile(re.escape(_MATRIX_MESSAGE)),
        "unsupported_problem": re.compile(re.escape(_UNSUPPORTED_MESSAGE)),
    }
)


def is_approved_input_message(code: object, message: object) -> bool:
    """True only for a message this worker's templates can produce for ``code``.

    The supervisor applies it to every INPUT_ERROR, so a misbehaving worker cannot forward
    arbitrary text (it can still choose among template values: position digits, limit names).
    """
    pattern = _APPROVED_INPUT_MESSAGES.get(code) if type(code) is str else None
    return pattern is not None and type(message) is str and pattern.fullmatch(message) is not None


# ---------------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------------


class _LimitSetupError(Exception):
    pass


def _as_number(value: int) -> float:
    """RLIM_INFINITY (a huge int on macOS, -1 on Linux) as +inf, so min() works on both."""
    return math.inf if value == resource.RLIM_INFINITY else value


def _set_limit(which: int, soft: int, hard: int) -> None:
    """Lower a limit towards (soft, hard); never raise an inherited soft or hard limit.

    new hard = min(requested hard, inherited hard); new soft = min(requested soft, inherited
    soft, new hard), so soft <= hard always holds. The applied values are read back and
    compared; any difference fails closed.
    """
    current_soft, current_hard = resource.getrlimit(which)
    hard = int(min(hard, _as_number(current_hard)))
    soft = int(min(soft, _as_number(current_soft), hard))
    try:
        resource.setrlimit(which, (soft, hard))
    except (OSError, ValueError) as exc:
        raise _LimitSetupError from exc
    if resource.getrlimit(which) != (soft, hard):
        raise _LimitSetupError


def _apply_baseline_limits() -> None:
    _set_limit(resource.RLIMIT_CORE, 0, 0)
    _set_limit(resource.RLIMIT_FSIZE, FSIZE_LIMIT, FSIZE_LIMIT)
    _set_limit(resource.RLIMIT_NOFILE, NOFILE_LIMIT, NOFILE_LIMIT)
    _set_limit(resource.RLIMIT_CPU, MAX_CPU_SECONDS, MAX_CPU_SECONDS + 1)
    if MEMORY_LIMIT_ENFORCED:
        _set_limit(resource.RLIMIT_AS, MAX_MEMORY_BYTES, MAX_MEMORY_BYTES)


def _apply_request_limits(limits: ExecutionLimits) -> None:
    _set_limit(resource.RLIMIT_CPU, limits.cpu_seconds, limits.cpu_hard_seconds)
    if MEMORY_LIMIT_ENFORCED:
        _set_limit(resource.RLIMIT_AS, limits.memory_bytes, limits.memory_bytes)


# ---------------------------------------------------------------------------
# I/O and job execution
# ---------------------------------------------------------------------------


def _reserve_protocol_fd() -> int:
    protocol_fd = os.dup(1)  # non-inheritable by default
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    os.close(devnull)
    return protocol_fd


def _read_request() -> bytes:
    """Read until EOF, but never more than MAX_REQUEST_BYTES + 1 bytes."""
    chunks = bytearray()
    while len(chunks) <= MAX_REQUEST_BYTES:
        chunk = os.read(0, MAX_REQUEST_BYTES + 1 - len(chunks))
        if not chunk:
            break
        chunks += chunk
    return bytes(chunks)


def _write_all(fd: int, data: bytes) -> int:
    """Write everything or fail. EINTR is retried by os.write itself (PEP 475); a broken pipe or
    any other OSError, and a write that makes no progress, fail without retrying."""
    view = memoryview(data)
    try:
        while view:
            written = os.write(fd, view)
            if type(written) is not int or written <= 0:
                return EXIT_WRITE_FAILED
            view = view[written:]
    except OSError:
        return EXIT_WRITE_FAILED
    return EXIT_OK


def _run(job: Job, text: str, max_response_bytes: int) -> bytes:
    """Run a trusted job and turn every outcome into response bytes.

    - Mapping of str → str within the size limit → OK.
    - An exception of an exact allowlisted parser type → INPUT_ERROR with a fixed template.
    - MemoryError (job or result handling) → fixed MEMORY_LIMIT (pre-encoded bytes).
    - Anything else, including invalid return types and oversized results → fixed INTERNAL_ERROR.
    ``str(exception)`` is never used. BaseExceptions (SystemExit, KeyboardInterrupt) are not
    caught: the worker then exits without a response, which the parent treats as a crash.
    """
    try:
        output = job(text)
    except MemoryError:
        return _MEMORY_RESPONSE
    except Exception as exc:
        code = _input_error_code(exc)
        if code is None:
            return _INTERNAL_RESPONSE
        try:
            message = _input_error_message(code, exc)
            return encode_response(
                ExecutionResult(ExecutionStatus.INPUT_ERROR, code=code, message=message),
                max_response_bytes,
            )
        except MemoryError:
            return _MEMORY_RESPONSE
        except Exception:
            return _INTERNAL_RESPONSE
    try:
        if not isinstance(output, Mapping):
            return _INTERNAL_RESPONSE
        return encode_response(ExecutionResult(ExecutionStatus.OK, output=output), max_response_bytes)
    except MemoryError:
        return _MEMORY_RESPONSE
    except Exception:  # ProtocolError (bad types, too large) or a failing custom mapping
        return _INTERNAL_RESPONSE


def _serve(jobs: Mapping[str, Job], protocol_fd: int) -> int:
    if resource is None:
        return _write_all(protocol_fd, _INTERNAL_RESPONSE)
    try:
        _apply_baseline_limits()
    except _LimitSetupError:
        return _write_all(protocol_fd, _INTERNAL_RESPONSE)

    try:
        data = _read_request()
    except OSError:
        return _write_all(protocol_fd, _INVALID_RESPONSE)
    if len(data) > MAX_REQUEST_BYTES:
        return _write_all(protocol_fd, _INVALID_RESPONSE)
    try:
        request = decode_request(data)
    except ProtocolError:
        return _write_all(protocol_fd, _INVALID_RESPONSE)

    job = jobs.get(request.job)
    if job is None:
        return _write_all(protocol_fd, _INVALID_RESPONSE)
    try:
        _apply_request_limits(request.limits)
    except _LimitSetupError:
        return _write_all(protocol_fd, _INTERNAL_RESPONSE)

    # Only shortens optional work (verification); the parent's deadline is the real limit.
    soft_deadline.set_wall_deadline(_STARTED + request.limits.wall_seconds)
    response_budget.set_max_bytes(request.limits.max_response_bytes)
    response = _run(job, request.text, request.limits.max_response_bytes)
    return _write_all(protocol_fd, response)


def _kill_own_group() -> None:
    """SIGKILL this worker's process group if it leads one (it does when started by the
    supervisor with start_new_session=True); otherwise only this process."""
    if os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), signal.SIGKILL)
    os.kill(os.getpid(), signal.SIGKILL)


def _watch_lifeline(lifeline_fd: int) -> None:
    try:
        while os.read(lifeline_fd, 1):  # the parent never writes: this returns only at EOF
            pass
    except OSError:
        pass
    _kill_own_group()


def _start_lifeline_watchdog(lifeline_fd: int) -> None:
    if type(lifeline_fd) is not int or lifeline_fd < 3 or not stat.S_ISFIFO(os.fstat(lifeline_fd).st_mode):
        raise OSError("lifeline is not a pipe")
    threading.Thread(target=_watch_lifeline, args=(lifeline_fd,), name="lifeline", daemon=True).start()


def main(jobs: Mapping[str, Job], lifeline_fd: int | None = None) -> NoReturn:
    """Serve exactly one request with the given trusted registry, then exit the process.

    With ``lifeline_fd`` (always given by the supervisor), the worker kills its own process
    group as soon as the parent's end of the lifeline pipe is closed.
    """
    try:
        protocol_fd = _reserve_protocol_fd()
        if lifeline_fd is not None:
            _start_lifeline_watchdog(lifeline_fd)
    except (OSError, RuntimeError):
        os._exit(EXIT_SETUP_FAILED)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if hasattr(signal, "SIGXFSZ"):
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
    try:
        code = _serve(jobs, protocol_fd)
    except Exception:  # a defect in the worker itself: fixed response, no details
        code = _write_all(protocol_fd, _INTERNAL_RESPONSE)
    except BaseException:  # SystemExit etc. raised by a job: no response (parent sees a crash)
        code = EXIT_ABORTED
    os._exit(code)  # no atexit handlers, no waiting for threads a job left behind


if __name__ == "__main__":  # only reachable when the package is installed (see module docstring)
    main(PRODUCTION_JOBS)
