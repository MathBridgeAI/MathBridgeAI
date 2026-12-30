"""Subprocess tests for the isolated execution worker (Task 02C-2).

Every test starts a real worker process (``tests/support/exec_test_worker.py`` for trusted test
jobs, ``worker_command(lifeline_fd)`` for the production entry point) with a generous timeout;
``subprocess.run`` kills and reaps the worker if the timeout is reached. Expected responses are
written out by hand. No real memory exhaustion is attempted.
"""

import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from mathbridge.execution.protocol import (
    MAX_REQUEST_BYTES,
    ExecutionLimits,
    ExecutionRequest,
    ExecutionStatus,
    decode_response,
    encode_request,
)
from mathbridge.execution.worker import (
    EXIT_ABORTED,
    EXIT_SETUP_FAILED,
    NOFILE_LIMIT,
    PRODUCTION_JOBS,
    resource_capabilities,
    worker_command,
)

ROOT = Path(__file__).resolve().parents[1]
TEST_WORKER = ROOT / "tests" / "support" / "exec_test_worker.py"
TIMEOUT = 60.0
IS_LINUX = sys.platform.startswith("linux")

INTERNAL = (b'{"code":"internal_error","message":"An internal error occurred while solving this problem.",'
            b'"status":"internal_error","v":1}')
INVALID = (b'{"code":"invalid_request","message":"The solver could not process this request.",'
           b'"status":"invalid_request","v":1}')
MEMORY = (b'{"code":"memory_limit","message":"The computation used too much memory and was stopped.",'
          b'"status":"memory_limit","v":1}')
_AT_LIMIT = encode_request(ExecutionRequest("echo", "a" * (MAX_REQUEST_BYTES - len(
    encode_request(ExecutionRequest("echo", ""))))))
OVERSIZED = _AT_LIMIT.replace(b'"text":"', b'"text":"' + b"a" * 200)
SECRETS = [b"API_KEY", b"sk-test", b"/Users", b"/etc", b"secret", b"Traceback", b"NOISE"]


def run_worker(payload: bytes, mode: str = "normal", **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-B", str(TEST_WORKER), str(ROOT), mode],
        input=payload, capture_output=True, timeout=TIMEOUT, start_new_session=True, **kwargs,
    )


def request(job: str, text: str = "", limits: ExecutionLimits | None = None) -> bytes:
    return encode_request(ExecutionRequest(job, text, limits or ExecutionLimits()))


def assert_no_leak(proc: subprocess.CompletedProcess) -> None:
    for secret in SECRETS:
        assert secret not in proc.stdout and secret not in proc.stderr
    assert proc.stderr == b""


# ---------------------------------------------------------------------------
# Valid requests, one response, exit
# ---------------------------------------------------------------------------


def test_valid_request_returns_one_response_and_exits() -> None:
    proc = run_worker(request("echo", "∫ x² dx 😀"))
    assert proc.returncode == 0
    assert proc.stdout == '{"output":{"echo":"∫ x² dx 😀"},"status":"ok","v":1}'.encode()
    assert proc.stderr == b""


def test_accidental_stdout_and_stderr_output_never_reach_the_parent() -> None:
    proc = run_worker(request("noisy"))
    assert proc.returncode == 0
    assert proc.stdout == b'{"output":{"ok":"1"},"status":"ok","v":1}'
    assert_no_leak(proc)


def test_worker_exits_even_if_a_job_leaves_a_thread_running() -> None:
    proc = run_worker(request("linger"))  # a 3600 s non-daemon thread would block a normal exit
    assert (proc.returncode, proc.stdout) == (0, b'{"output":{"ok":"1"},"status":"ok","v":1}')


def test_job_calling_sys_exit_produces_no_response() -> None:
    proc = run_worker(request("exit_job"))
    assert (proc.returncode, proc.stdout, proc.stderr) == (EXIT_ABORTED, b"", b"")


# ---------------------------------------------------------------------------
# Invalid requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"{",
        b"not json",
        request("echo") + request("echo"),                       # two requests in one stream
        request("echo", "x")[:-1] + b"\xff}",                    # invalid UTF-8
        request("echo", "x").replace(b'"v":1', b'"v":2'),       # unsupported version
        request("unknown_job"),
        request("echo").replace(b'"job":"echo"', b'"job":"Echo"'),  # invalid job name
        OVERSIZED,                                               # MAX_REQUEST_BYTES + 200
        b"{" + b" " * (1024 * 1024) + b"}",                      # 1 MiB: only MAX + 1 bytes read
    ],
    ids=["empty", "truncated", "not-json", "two-requests", "bad-utf8", "version", "unknown-job",
         "bad-job-name", "oversized", "1MiB"],
)
def test_invalid_requests_get_the_fixed_invalid_request_response(payload: bytes) -> None:
    proc = run_worker(payload)
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, INVALID, b"")


def test_oversized_payload_size_is_over_the_limit() -> None:
    assert len(OVERSIZED) == MAX_REQUEST_BYTES + 200
    assert OVERSIZED.startswith(b'{"job":"echo"') and OVERSIZED.endswith(b'","v":1}')


# ---------------------------------------------------------------------------
# Job results and exceptions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job", "text", "limits"),
    [
        ("bad_list", "", None),
        ("bad_value", "", None),
        ("big", "300000", None),                                    # over 256 KiB
        ("big", "2000", ExecutionLimits(max_response_bytes=1024)),  # over the configured limit
    ],
)
def test_invalid_or_oversized_results_give_internal_error(job, text, limits) -> None:
    proc = run_worker(request(job, text, limits))
    assert (proc.returncode, proc.stdout) == (0, INTERNAL)


def test_result_within_configured_limit_is_returned() -> None:
    proc = run_worker(request("big", "900", ExecutionLimits(max_response_bytes=1024)))
    assert proc.stdout == b'{"output":{"out":"' + b"x" * 900 + b'"},"status":"ok","v":1}'


@pytest.mark.parametrize(
    ("job", "text", "code", "message"),
    [
        ("parse", "x+", "syntax_error",
         "The input is not valid or supported mathematical notation (at position 3)."),
        ("parse", "2x^2y", "ambiguous_notation",
         "The input uses notation with more than one meaning; please write it more explicitly (at position 5)."),
        ("parse", "9^9^9", "limit_exceeded",
         "The input is too large or complex to process safely (limit: max_exponent)."),
        ("parse", "1/0", "undefined_expression",
         "The expression is undefined, for example because of a division by zero."),
        ("matrix", "[[1,2]] + [[1],[2]]", "matrix_dimension",
         "The matrix dimensions do not fit this operation."),
        ("latex", "x^10", "ambiguous_notation",
         "The input uses notation with more than one meaning; please write it more explicitly (at position 2)."),
    ],
)
def test_allowlisted_parser_errors_use_fixed_templates(job, text, code, message) -> None:
    proc = run_worker(request(job, text))
    result = decode_response(proc.stdout)
    assert (result.status, result.code, result.message) == (ExecutionStatus.INPUT_ERROR, code, message)


def test_successful_parser_job() -> None:
    proc = run_worker(request("parse", "x^2 + 1"))
    assert decode_response(proc.stdout).output == {"expr": "x**2 + 1"}


@pytest.mark.parametrize("job", ["secret_error", "value_error", "subclass_error", "recursion"])
def test_other_exceptions_give_generic_internal_error_without_details(job: str) -> None:
    proc = run_worker(request(job))
    assert (proc.returncode, proc.stdout) == (0, INTERNAL)
    assert_no_leak(proc)


@pytest.mark.parametrize("job", ["memory_error", "memory_on_serialize"])
def test_memory_error_gives_fixed_memory_limit(job: str) -> None:
    proc = run_worker(request(job))
    assert (proc.returncode, proc.stdout) == (0, MEMORY)
    assert_no_leak(proc)


# ---------------------------------------------------------------------------
# Resource controls
# ---------------------------------------------------------------------------


def _expected_limit(soft: int, hard: int, which_name: str) -> str:
    import resource

    current_hard = resource.getrlimit(getattr(resource, which_name))[1]
    if current_hard != resource.RLIM_INFINITY:
        hard = min(hard, current_hard)
    return f"{min(soft, hard)},{hard}"


def test_limits_applied_before_the_job_runs() -> None:
    import resource

    limits = ExecutionLimits(wall_seconds=10, cpu_seconds=5, memory_bytes=768 * 2**20)
    output = decode_response(run_worker(request("report", "", limits)).stdout).output
    assert output["cpu"] == "5,6"
    assert output["core"] == "0,0"
    assert output["fsize"] == "0,0"
    assert output["nofile"] == _expected_limit(NOFILE_LIMIT, NOFILE_LIMIT, "RLIMIT_NOFILE")
    if IS_LINUX:
        assert output["as"] == f"{768 * 2**20},{768 * 2**20}"
    else:  # macOS cannot set RLIMIT_AS: left exactly as inherited, never claimed
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        assert output["as"] == f"{soft},{hard}"
    assert output["sympy_loaded_at_job_start"] == "False"


def test_resource_setup_order_and_no_expensive_imports_before_limits() -> None:
    limits = ExecutionLimits(wall_seconds=10, cpu_seconds=7, memory_bytes=2**30)
    trace = decode_response(run_worker(request("report", "", limits), mode="trace").stdout).output["trace"]
    names = [entry.split(";")[0] for entry in trace.split("|")]
    expected = ["core=0,0", "fsize=0,0", f"nofile={NOFILE_LIMIT},{NOFILE_LIMIT}", "cpu=59,60"]
    expected += [f"as={4 * 2**30},{4 * 2**30}"] if IS_LINUX else []
    expected += ["cpu=7,8"]
    expected += [f"as={2**30},{2**30}"] if IS_LINUX else []
    # nofile/cpu may be capped by stricter inherited hard limits; compare names in order.
    assert [n.split("=")[0] for n in names] == [e.split("=")[0] for e in expected]
    assert names[0:2] == expected[0:2] and names[-1] == expected[-1]
    assert all(entry.endswith("sympy=False") for entry in trace.split("|"))


@pytest.mark.parametrize("mode", ["fail_baseline", "fail_request", "mismatch"])
def test_resource_setup_failure_fails_closed(mode: str) -> None:
    proc = run_worker(request("echo", "must not run"), mode=mode)
    assert (proc.returncode, proc.stdout) == (0, INTERNAL)
    assert_no_leak(proc)


def test_cpu_soft_limit_terminates_a_spinning_job() -> None:
    limits = ExecutionLimits(wall_seconds=5, cpu_seconds=1)
    proc = run_worker(request("spin", "", limits))
    assert proc.returncode == -signal.SIGXCPU
    assert proc.stdout == b""


def test_worker_cannot_write_files(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    proc = run_worker(request("write_file", str(target)))
    assert proc.stdout == INTERNAL
    assert not target.exists() or target.stat().st_size == 0


def test_platform_capabilities_distinguish_supported_configured_verified() -> None:
    caps = resource_capabilities()
    assert set(caps) == {"cpu_soft", "cpu_hard", "core", "file_size", "open_files", "memory"}
    for control in ("cpu_soft", "cpu_hard", "core", "file_size", "open_files"):
        assert caps[control]["supported"] and caps[control]["configured"]
    assert caps["memory"]["supported"] is IS_LINUX and caps["memory"]["configured"] is IS_LINUX
    verified = {name for name, flags in caps.items() if flags["verified"]}
    if sys.platform == "darwin":
        # Each entry is backed by a test in this file; cpu_hard is observed NOT to fire on macOS.
        assert verified == {"cpu_soft", "file_size", "open_files"}
    elif IS_LINUX:
        # Each entry is backed by a test in this file, run on Linux; core has no enforcement test.
        assert verified == {"cpu_soft", "cpu_hard", "file_size", "open_files", "memory"}


def test_open_file_limit_is_enforced() -> None:
    assert decode_response(run_worker(request("open_many", "10")).stdout).output == {"opened": "10"}
    proc = run_worker(request("open_many", str(NOFILE_LIMIT + 10)))
    assert (proc.returncode, proc.stdout) == (0, INTERNAL)  # EMFILE -> fixed internal error


# Linux-only enforcement checks (Stage 02C-4). Skipped elsewhere: they must actually run on Linux
# before Linux enforcement is claimed.
linux_only = pytest.mark.skipif(not IS_LINUX, reason="Linux resource enforcement; run on Linux")


@linux_only
def test_linux_cpu_hard_limit_sends_sigkill_when_sigxcpu_is_ignored() -> None:
    proc = run_worker(request("spin_ignore_xcpu", "", ExecutionLimits(wall_seconds=10, cpu_seconds=1)))
    assert (proc.returncode, proc.stdout) == (-signal.SIGKILL, b"")


@linux_only
def test_linux_sympy_works_under_default_memory_budget() -> None:
    proc = run_worker(request("parse", "x^2 + 2*x + 1"))  # imports SymPy under RLIMIT_AS = 512 MiB
    assert decode_response(proc.stdout).output == {"expr": "x**2 + 2*x + 1"}


@linux_only
@pytest.mark.parametrize("mebibytes", [256, 512])
def test_linux_representative_sympy_operations_fit_the_budget(mebibytes: int) -> None:
    limits = ExecutionLimits(wall_seconds=30, cpu_seconds=20, memory_bytes=mebibytes * 2**20)
    output = decode_response(run_worker(request("sympy_ops", "", limits)).stdout).output
    integral = float(output["integrate"])
    # By hand: antiderivative e^x[(x^2-1) sin x - (x-1)^2 cos x]/2, so the value over [0, pi] is
    # (e^pi (pi-1)^2 + 1)/2. ODE: e^-x - e^-2x at log 2 is 1/2 - 1/4. det = 2*3 - 1*2.
    assert integral == pytest.approx((math.exp(math.pi) * (math.pi - 1) ** 2 + 1) / 2)
    assert {k: v for k, v in output.items() if k != "integrate"} == {
        "solve": "[1, 2, 3]", "gauss": "sqrt(pi)", "diff": "3*x**2", "limit": "1", "ode": "1/4",
        "det": "4", "inverse": "True", "eigen": "3",
    }


@linux_only
@pytest.mark.parametrize(
    ("inherited", "expected"),
    [((300 * 2**20, 300 * 2**20), (300 * 2**20, 300 * 2**20)),
     ((300 * 2**20, -1), (300 * 2**20, 512 * 2**20))],
    ids=["soft-and-hard", "soft-only"],
)
def test_linux_inherited_memory_limit_is_never_raised(inherited, expected) -> None:
    import resource

    assert ExecutionLimits().memory_bytes == 512 * 2**20  # what the request asks for
    proc = run_worker(request("report"), preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, inherited))
    assert decode_response(proc.stdout).output["as"] == f"{expected[0]},{expected[1]}"


@linux_only
def test_linux_allocation_beyond_budget_fails_safely() -> None:
    limits = ExecutionLimits(memory_bytes=256 * 2**20)
    proc = run_worker(request("allocate", str(512 * 2**20), limits))  # address space, not RSS
    assert (proc.returncode, proc.stdout) == (0, MEMORY)


# ---------------------------------------------------------------------------
# Production entry point and isolated start-up
# ---------------------------------------------------------------------------


def test_production_registry_is_a_fixed_allowlist() -> None:
    assert set(PRODUCTION_JOBS) == {"solve_text", "solve_latex", "explain_text", "explain_latex"}
    with pytest.raises(TypeError):
        PRODUCTION_JOBS["echo"] = lambda text: {}  # type: ignore[index]


def run_production(edit=None, payload: bytes = b"", **kwargs) -> subprocess.CompletedProcess:
    """Run the production bootstrap with a real lifeline pipe (write end held here)."""
    read_fd, write_fd = os.pipe()
    try:
        cmd = worker_command(read_fd)
        if edit is not None:
            cmd = edit(cmd)
        return subprocess.run(cmd, input=payload, capture_output=True, timeout=TIMEOUT,
                              start_new_session=True, pass_fds=(read_fd,), **kwargs)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_production_worker_starts_isolated_from_any_directory(tmp_path: Path) -> None:
    assert worker_command(5)[1:3] == ["-I", "-B"]
    env = {"PATH": os.defpath, "PYTHONPATH": str(tmp_path), "PYTHONSTARTUP": str(tmp_path / "x.py")}
    (tmp_path / "x.py").write_text("raise SystemExit(99)\n")
    (tmp_path / "json.py").write_text("raise SystemExit(98)\n")  # must not shadow the stdlib
    proc = run_production(payload=request("echo", "x"), cwd=tmp_path, env=env)
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, INVALID, b"")


@pytest.mark.parametrize("bad_root", ["relative/path", "/nonexistent-mathbridge-root"])
def test_bootstrap_rejects_an_invalid_package_root(bad_root: str) -> None:
    proc = run_production(lambda cmd: cmd[:-2] + [bad_root, cmd[-1]])
    assert (proc.returncode, proc.stdout) == (EXIT_SETUP_FAILED, b"")


@pytest.mark.parametrize(
    "edit",
    [lambda cmd: cmd[:-1], lambda cmd: cmd[:-1] + ["x"], lambda cmd: cmd[:-1] + ["0"],
     lambda cmd: cmd[:-1] + ["987"], lambda cmd: cmd + ["extra"]],
    ids=["missing", "not-a-number", "stdin-not-a-pipe", "closed-fd", "extra-argument"],
)
def test_bootstrap_requires_a_valid_lifeline(edit) -> None:
    proc = run_production(edit, payload=request("echo"))
    assert (proc.returncode, proc.stdout) == (EXIT_SETUP_FAILED, b"")


@pytest.mark.parametrize(
    "prelude",
    [
        "m.__file__ = None",                   # namespace-like package: no file origin
        "pass",                                # __file__ missing entirely
        "m.__file__ = 'relative/__init__.py'",
        "m.__file__ = '/tmp/elsewhere/mathbridge/__init__.py'",
    ],
    ids=["file-none", "file-missing", "relative", "other-root"],
)
def test_bootstrap_fails_closed_on_invalid_package_origin(prelude: str) -> None:
    from mathbridge.execution.worker import _BOOTSTRAP

    fake = "import sys, types\nm = types.ModuleType('mathbridge')\n" + prelude + "\nsys.modules['mathbridge'] = m\n"
    proc = run_production(lambda cmd: cmd[:4] + [fake + _BOOTSTRAP] + cmd[5:], payload=request("echo"))
    assert (proc.returncode, proc.stdout, proc.stderr) == (EXIT_SETUP_FAILED, b"", b"")


def test_importing_the_worker_loads_no_expensive_or_legacy_modules() -> None:
    code = (
        "import sys; sys.path.append(sys.argv[1]); import mathbridge.execution.worker; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'sympy', 'mpmath', 'numpy', "
        "'matplotlib', 'cv2'} or m.startswith(('mathbridge.parser', 'mathbridge.solver', "
        "'mathbridge.main', 'mathbridge.steps', 'mathbridge.verification'))))"
    )
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT)], capture_output=True,
                          timeout=TIMEOUT)
    assert (proc.returncode, proc.stdout.strip()) == (0, b"[]")


# ---------------------------------------------------------------------------
# 02C-3 review remediation: inherited limits (A1), write progress (A2)
# ---------------------------------------------------------------------------


def _report_with_inherited(which_name: str, limits: tuple[int, int]) -> dict:
    import resource

    which = {"RLIMIT_CPU": resource.RLIMIT_CPU, "RLIMIT_NOFILE": resource.RLIMIT_NOFILE}[which_name]

    def inherit() -> None:  # test-only: simulate stricter limits set by the environment
        resource.setrlimit(which, limits)

    proc = run_worker(request("report"), preexec_fn=inherit)
    return dict(decode_response(proc.stdout).output)


def test_inherited_cpu_soft_limit_is_never_raised() -> None:
    # Inherited (3, 30): the request asks for (8, 9); the soft limit must stay 3.
    assert _report_with_inherited("RLIMIT_CPU", (3, 30))["cpu"] == "3,9"
    # Inherited hard limit lower than the request: both stay at the inherited values.
    assert _report_with_inherited("RLIMIT_CPU", (4, 5))["cpu"] == "4,5"


def test_inherited_open_file_limits_are_never_raised() -> None:
    assert _report_with_inherited("RLIMIT_NOFILE", (16, 1000))["nofile"] == f"16,{NOFILE_LIMIT}"
    assert _report_with_inherited("RLIMIT_NOFILE", (20, 32))["nofile"] == "20,32"


def test_set_limit_treats_rlim_infinity_as_unlimited(monkeypatch) -> None:
    import resource

    from mathbridge.execution import worker

    state = {"value": (resource.RLIM_INFINITY, resource.RLIM_INFINITY)}
    monkeypatch.setattr(resource, "getrlimit", lambda which: state["value"])
    monkeypatch.setattr(resource, "setrlimit", lambda which, value: state.__setitem__("value", value))
    worker._set_limit(resource.RLIMIT_CPU, 8, 9)
    assert state["value"] == (8, 9)
    state["value"] = (5, resource.RLIM_INFINITY)  # finite soft, unlimited hard
    worker._set_limit(resource.RLIMIT_CPU, 8, 9)
    assert state["value"] == (5, 9)


def test_write_all_rejects_zero_progress(monkeypatch) -> None:
    from mathbridge.execution import worker

    calls = []
    monkeypatch.setattr(worker.os, "write", lambda fd, data: calls.append(1) or 0)
    assert worker._write_all(99, b"abc") == worker.EXIT_WRITE_FAILED
    assert len(calls) == 1


def test_write_all_completes_partial_writes(monkeypatch) -> None:
    from mathbridge.execution import worker

    written = bytearray()

    def one_byte(fd, data):
        written.extend(bytes(data[:1]))
        return 1

    monkeypatch.setattr(worker.os, "write", one_byte)
    assert worker._write_all(99, b"hello") == worker.EXIT_OK
    assert bytes(written) == b"hello"


def test_write_all_fails_on_a_broken_pipe() -> None:
    from mathbridge.execution import worker

    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        assert worker._write_all(write_fd, b"x" * 100) == worker.EXIT_WRITE_FAILED
    finally:
        os.close(write_fd)
