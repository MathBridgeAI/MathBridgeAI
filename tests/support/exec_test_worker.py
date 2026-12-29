"""Test-only worker entry point with trusted test jobs (Task 02C-2). Never used in production.

Run as: python -I -B tests/support/exec_test_worker.py <absolute repo root> <mode> [lifeline fd]

Modes (chosen by the test, never by request content):
  normal         - no patching.
  trace          - records every setrlimit call and whether SymPy was loaded at that moment.
  fail_baseline  - setrlimit fails for RLIMIT_CORE (baseline limits).
  fail_request   - setrlimit fails when the CPU limit is lowered to the request value.
  mismatch       - getrlimit misreports RLIMIT_NOFILE after it is set (verification must fail).
  raw_*          - the response bytes are replaced (garbage, forged, partial, oversized, empty,
                   secret_input) to test the supervisor's response validation.
  hang_after_response / crash_after_response - valid response, then hang / exit status 1.
  no_read        - the worker never reads stdin.
"""

import os
import signal
import sys
import threading
import time

root = sys.argv[1]
mode = sys.argv[2]
lifeline = int(sys.argv[3]) if len(sys.argv) > 3 else None
sys.path.append(root)

import resource  # noqa: E402

from mathbridge.execution import worker  # noqa: E402

TRACE: list[str] = []
_real_setrlimit = resource.setrlimit
_real_getrlimit = resource.getrlimit
_NAMES = {resource.RLIMIT_CPU: "cpu", resource.RLIMIT_CORE: "core", resource.RLIMIT_FSIZE: "fsize",
          resource.RLIMIT_NOFILE: "nofile", resource.RLIMIT_AS: "as"}


def _patched_setrlimit(which, limits):
    name = _NAMES.get(which, str(which))
    TRACE.append(f"{name}={limits[0]},{limits[1]};sympy={'sympy' in sys.modules}")
    if mode == "fail_baseline" and which == resource.RLIMIT_CORE:
        raise OSError("simulated failure /Users/secret/path")
    if mode == "fail_request" and which == resource.RLIMIT_CPU and limits[0] < 59:
        raise ValueError("simulated failure")
    _real_setrlimit(which, limits)


def _patched_getrlimit(which):
    soft, hard = _real_getrlimit(which)
    if mode == "mismatch" and which == resource.RLIMIT_NOFILE and soft == worker.NOFILE_LIMIT:
        return soft + 1, hard
    return soft, hard


if mode in {"trace", "fail_baseline", "fail_request", "mismatch"}:
    resource.setrlimit = _patched_setrlimit
    resource.getrlimit = _patched_getrlimit

_RAW = {
    "raw_garbage": b"not json at all",
    "raw_forged": b'{"code":"timeout","message":"The computation took too long and was stopped.",'
                  b'"status":"timeout","v":1}',
    "raw_partial": b'{"output":{"echo":"x"},"stat',
    "raw_oversized": b'{"output":{"a":"' + b"x" * (400 * 1024) + b'"},"status":"ok","v":1}',
    "raw_empty": b"",
    "raw_secret_input": b'{"code":"syntax_error","message":"API_KEY=sk-test-123 leaked here.",'
                        b'"status":"input_error","v":1}',
}
_real_write_all = worker._write_all
if mode in _RAW:
    worker._write_all = lambda fd, data: _real_write_all(fd, _RAW[mode])
elif mode == "hang_after_response":
    worker._write_all = lambda fd, data: (_real_write_all(fd, data), time.sleep(3600))[0]
elif mode == "crash_after_response":
    worker._write_all = lambda fd, data: (_real_write_all(fd, data), os._exit(1))[0]
elif mode == "no_read":
    worker._read_request = lambda: time.sleep(3600)


def _limits(which) -> str:
    soft, hard = _real_getrlimit(which)
    return f"{soft},{hard}"


def echo(text):
    return {"echo": text}


def report(text):
    return {
        "cpu": _limits(resource.RLIMIT_CPU),
        "core": _limits(resource.RLIMIT_CORE),
        "fsize": _limits(resource.RLIMIT_FSIZE),
        "nofile": _limits(resource.RLIMIT_NOFILE),
        "as": _limits(resource.RLIMIT_AS),
        "trace": "|".join(TRACE),
        "sympy_loaded_at_job_start": str("sympy" in sys.modules),
    }


def parse(text):
    from mathbridge.parser.builder import parse_safe_expression

    return {"expr": str(parse_safe_expression(text))}


def latex(text):
    from mathbridge.parser.latex import parse_safe_latex

    return {"kind": parse_safe_latex(text).kind}


def sympy_ops(text):
    """Representative solver work, to be run under a memory limit."""
    import sympy as s

    x, f = s.Symbol("x"), s.Function("f")
    m = s.Matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]])
    ode = s.Eq(f(x).diff(x, 2) + 3 * f(x).diff(x) + 2 * f(x), 0)
    return {
        "solve": str(s.solve(x**3 - 6 * x**2 + 11 * x - 6, x)),
        "integrate": str(s.N(s.integrate(x**2 * s.exp(x) * s.sin(x), (x, 0, s.pi)))),
        "gauss": str(s.integrate(s.exp(-x**2), (x, -s.oo, s.oo))),
        "diff": str(s.diff(x**3, x)),
        "limit": str(s.limit(s.sin(x) / x, x, 0)),
        "ode": str(s.dsolve(ode, f(x), ics={f(0): 0, f(x).diff(x).subs(x, 0): 1}).rhs.subs(x, s.log(2))),
        "det": str(m.det()),
        "inverse": str(m * m.inv() == s.eye(3)),
        "eigen": str(sum(m.eigenvals().values())),
    }


def escape_group(text):
    """Known limitation: a descendant that leaves the process group (bounded sleep)."""
    child = os.fork()
    if child == 0:
        os.setsid()
        os.mkdir(os.path.join(text, f"child-{os.getpid()}"))
        time.sleep(BOUNDED_SLEEP)
        os._exit(0)
    while not os.path.isdir(os.path.join(text, f"child-{child}")):
        time.sleep(0.01)
    return {"ok": "1"}


def matrix(text):
    from mathbridge.parser.matrices import parse_safe_matrix_command

    return {"result": str(parse_safe_matrix_command(text))}


def subclass_error(text):
    from mathbridge.parser.tokenizer import MathSyntaxError

    class LookAlike(MathSyntaxError):
        pass

    raise LookAlike("secret /Users/me/notes.txt", 3)


def secret_error(text):
    raise RuntimeError("API_KEY=sk-test-123 in /Users/me/project/secret.py")


def value_error(text):
    raise ValueError("Matrix is singular; config at /etc/mathbridge/secret")


def memory_error(text):
    raise MemoryError("secret /Users/me")


class _ExplodingMapping(dict):
    def items(self):
        raise MemoryError("secret during serialization")


def memory_on_serialize(text):
    return _ExplodingMapping(a="b")


def bad_list(text):
    return [("a", "b")]


def bad_value(text):
    return {"a": 1}


def big(text):
    return {"out": "x" * int(text)}


def noisy(text):
    print("NOISE " * 50_000, flush=True)
    os.write(1, b"RAW-FD1-NOISE")
    sys.stderr.write("STDERR-NOISE /Users/secret\n")
    sys.stderr.flush()
    os.write(2, b"RAW-FD2-NOISE")
    return {"ok": "1"}


def exit_job(text):
    sys.exit(3)


def spin(text):
    while True:
        pass


def linger(text):
    threading.Thread(target=time.sleep, args=(3600,)).start()  # non-daemon on purpose
    return {"ok": "1"}


def recursion(text):
    def down(n):
        return down(n + 1) + 1

    return down(0)


BOUNDED_SLEEP = 120


def spin_ignore_xcpu(text):
    """Trusted test only: ignore the soft-limit signal so only the hard limit can stop it."""
    signal.signal(signal.SIGXCPU, signal.SIG_IGN)
    while True:
        pass


def allocate(text):
    data = bytearray(int(text))  # fails with MemoryError when over RLIMIT_AS (Linux)
    return {"allocated": str(len(data))}


def open_many(text):
    handles = [open(os.devnull) for _ in range(int(text))]  # noqa: SIM115
    return {"opened": str(len(handles))}


def env(text):
    return {"keys": ",".join(sorted(os.environ)), "values": ",".join(os.environ.values())}


def fd_open(text):
    try:
        os.fstat(int(text))
    except OSError:
        return {"open": "False"}
    return {"open": "True"}


def sleep(text):
    time.sleep(3600)


def wait_release(text):
    os.mkdir(os.path.join(text, f"ready-{os.getpid()}"))  # directories are allowed (FSIZE=0)
    while not os.path.exists(os.path.join(text, "release")):
        time.sleep(0.01)
    return {"ok": "1"}


def fork_sleep(text):
    """Leave a descendant (same process group, holding the pipes) and record both pids."""
    os.mkdir(os.path.join(text, f"worker-{os.getpid()}"))
    child = os.fork()
    if child == 0:
        time.sleep(BOUNDED_SLEEP)  # bounded even if every cleanup path failed
        os._exit(0)
    os.mkdir(os.path.join(text, f"child-{child}"))
    return {"ok": "1"}


def mark_and_sleep(text):
    """Like fork_sleep but the worker itself then sleeps (for parent-death tests)."""
    fork_sleep(text)
    time.sleep(BOUNDED_SLEEP)


def self_signal(text):
    signals = {"SIGXCPU": signal.SIGXCPU, "SIGSEGV": signal.SIGSEGV, "SIGKILL": signal.SIGKILL,
               "SIGTERM": signal.SIGTERM}
    os.kill(os.getpid(), signals[text])
    time.sleep(3600)


def exit_code(text):
    os._exit(int(text))


def write_file(text):
    with open(text, "w") as handle:
        handle.write("x" * 100)
        handle.flush()
    return {"ok": "1"}


TEST_JOBS = {
    name: func
    for name, func in list(globals().items())
    if callable(func) and name in {
        "echo", "report", "parse", "latex", "matrix", "subclass_error", "secret_error",
        "value_error", "memory_error", "memory_on_serialize", "bad_list", "bad_value", "big",
        "noisy", "exit_job", "spin", "linger", "recursion", "write_file", "env", "fd_open",
        "sleep", "wait_release", "fork_sleep", "mark_and_sleep", "self_signal", "exit_code",
        "spin_ignore_xcpu", "open_many", "allocate", "sympy_ops", "escape_group",
    }
}

worker.main(TEST_JOBS, lifeline_fd=lifeline)
