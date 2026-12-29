"""Tests for the parent execution supervisor (Task 02C-3).

All tests use real worker processes: ``tests/support/exec_test_worker.py`` (trusted test jobs)
through the internal ``_execute`` seam, or the production ``run_job``. Timing assertions only
use generous upper bounds; synchronisation uses marker directories, not sleeps. Any process a
test records is SIGKILLed in ``finally`` if it is still alive.
"""

import gc
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from mathbridge.execution import executor
from mathbridge.execution.executor import MAX_CONCURRENT_WORKERS, WORKER_ENVIRONMENT, run_job
from mathbridge.execution.protocol import FIXED_ERRORS, ExecutionLimits, ExecutionStatus
from mathbridge.execution.worker import worker_command

S = ExecutionStatus
ROOT = Path(__file__).resolve().parents[1]
TEST_WORKER = ROOT / "tests" / "support" / "exec_test_worker.py"
PARENT_HELPER = ROOT / "tests" / "support" / "exec_parent_helper.py"
FAST = ExecutionLimits(wall_seconds=2, cpu_seconds=1)
LONG = ExecutionLimits(wall_seconds=30, cpu_seconds=20)
OUTER_TIMEOUT = 30.0


def argv_factory(mode: str = "normal", calls: list | None = None):
    def argv_for(lifeline_fd: int) -> list[str]:
        if calls is not None:
            calls.append(lifeline_fd)
        return [sys.executable, "-I", "-B", str(TEST_WORKER), str(ROOT), mode, str(lifeline_fd)]
    return argv_for


def run(job: str, text: str = "", limits: ExecutionLimits | None = None, mode: str = "normal"):
    return executor._execute(job, text, limits or ExecutionLimits(), argv_factory(mode))


def fixed(status: ExecutionStatus) -> tuple:
    return (status, *FIXED_ERRORS[status])


def as_tuple(result) -> tuple:
    return (result.status, result.code, result.message)


def wait_until(predicate, timeout: float = OUTER_TIMEOUT) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def pid_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def recorded_pids(directory: Path, prefix: str) -> list[int]:
    return [int(p.name.split("-")[1]) for p in directory.iterdir() if p.name.startswith(prefix + "-")]


def kill_quietly(pids) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def capacity_is_full(admission=None) -> bool:
    admission = admission or executor._ADMISSION
    taken = 0
    try:
        while admission.try_acquire():
            taken += 1
    finally:
        for _ in range(taken):
            admission.release()
    return taken == MAX_CONCURRENT_WORKERS and admission.quarantined == 0


# ---------------------------------------------------------------------------
# Success, worker statuses, production entry point
# ---------------------------------------------------------------------------


def test_successful_execution() -> None:
    result = run("echo", "∫ x dx")
    assert result.status is S.OK and dict(result.output) == {"echo": "∫ x dx"}
    assert capacity_is_full()


def test_worker_statuses_pass_through() -> None:
    assert as_tuple(run("unknown_job")) == fixed(S.INVALID_REQUEST)
    assert as_tuple(run("memory_error")) == fixed(S.MEMORY_LIMIT)
    assert as_tuple(run("secret_error")) == fixed(S.INTERNAL_ERROR)
    parsed = run("parse", "x+")
    assert as_tuple(parsed) == (S.INPUT_ERROR, "syntax_error",
                                "The input is not valid or supported mathematical notation (at position 3).")


def test_production_run_job_uses_the_isolated_worker() -> None:
    # "echo" is a test job only: the production worker does not know it.
    assert as_tuple(run_job("echo", "x")) == fixed(S.INVALID_REQUEST)
    assert capacity_is_full()


# ---------------------------------------------------------------------------
# Validation and start-up failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job", "text", "limits"),
    [("echo", "a" * 5000, FAST), ("Echo", "x", FAST), ("echo", 42, FAST), ("echo", "x", {"wall_seconds": 2})],
    ids=["text-too-long", "bad-job-name", "text-not-str", "limits-not-ExecutionLimits"],
)
def test_invalid_request_rejected_before_any_process_starts(job, text, limits) -> None:
    calls: list = []
    result = executor._execute(job, text, limits, argv_factory(calls=calls))
    assert as_tuple(result) == fixed(S.INVALID_REQUEST)
    assert calls == []


def test_worker_start_failure_is_internal_error() -> None:
    result = executor._execute("echo", "x", FAST, lambda fd: ["/nonexistent/mathbridge-python"])
    assert as_tuple(result) == fixed(S.INTERNAL_ERROR)
    assert capacity_is_full()


def test_bootstrap_failure_is_a_crash() -> None:
    def bad_root(fd: int) -> list[str]:
        cmd = worker_command(fd)
        return cmd[:-2] + ["/nonexistent-root", cmd[-1]]

    assert as_tuple(executor._execute("echo", "x", FAST, bad_root)) == fixed(S.CRASHED)


# ---------------------------------------------------------------------------
# Deadline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job", "mode"),
    [("sleep", "normal"), ("echo", "no_read"), ("echo", "hang_after_response")],
    ids=["sleeping-job", "never-reads-stdin", "valid-response-then-hang"],
)
def test_wall_clock_deadline(job: str, mode: str) -> None:
    start = time.monotonic()
    result = run(job, limits=FAST, mode=mode)
    elapsed = time.monotonic() - start
    assert as_tuple(result) == fixed(S.TIMEOUT)
    assert FAST.wall_seconds - 0.05 <= elapsed < FAST.wall_seconds + 10


def test_cpu_bound_job_is_stopped_by_cpu_limit_or_deadline() -> None:
    start = time.monotonic()
    result = run("spin", limits=FAST)
    assert result.status in {S.CPU_LIMIT, S.TIMEOUT}
    assert time.monotonic() - start < FAST.wall_seconds + 10


def test_repeated_timeouts_then_success() -> None:
    for _ in range(3):
        assert run("sleep", limits=FAST).status is S.TIMEOUT
    assert run("echo", "ok").status is S.OK
    assert capacity_is_full()


# ---------------------------------------------------------------------------
# Response validation and classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    ["raw_garbage", "raw_forged", "raw_partial", "raw_empty", "raw_secret_input", "raw_oversized"],
)
def test_invalid_worker_responses(mode: str) -> None:
    result = run("echo", "x", mode=mode)
    assert as_tuple(result) == fixed(S.INVALID_RESPONSE)
    assert b"API_KEY" not in repr(result).encode()


def test_valid_response_followed_by_abnormal_exit_is_a_crash() -> None:
    assert as_tuple(run("echo", "x", mode="crash_after_response")) == fixed(S.CRASHED)


@pytest.mark.parametrize(
    ("job", "text", "expected"),
    [
        ("self_signal", "SIGXCPU", S.CPU_LIMIT),
        ("self_signal", "SIGKILL", S.CRASHED),   # SIGKILL alone proves no CPU/memory cause
        ("self_signal", "SIGTERM", S.CRASHED),
        ("exit_code", "3", S.CRASHED),
        ("exit_code", "0", S.INVALID_RESPONSE),  # clean exit, empty output
        ("exit_job", "", S.CRASHED),
    ],
)
def test_signal_and_exit_classification(job: str, text: str, expected: ExecutionStatus) -> None:
    assert as_tuple(run(job, text, limits=FAST)) == fixed(expected)


@pytest.mark.skipif(sys.platform == "darwin", reason="SIGSEGV opens a macOS CrashReporter dialog; run on Linux")
def test_genuine_crash_signal_is_classified_as_crashed() -> None:
    # The only intentional SIGSEGV in the suite. macOS covers the same path with SIGTERM/SIGKILL above.
    assert as_tuple(run("self_signal", "SIGSEGV", limits=FAST)) == fixed(S.CRASHED)


# ---------------------------------------------------------------------------
# Cleanup, descendants, parent death
# ---------------------------------------------------------------------------


def test_descendants_are_killed_after_success(tmp_path: Path) -> None:
    result = run("fork_sleep", str(tmp_path))  # the descendant still holds stdout open
    children = recorded_pids(tmp_path, "child")
    try:
        assert result.status is S.OK
        assert len(children) == 1
        assert wait_until(lambda: pid_gone(children[0]))
    finally:
        kill_quietly(children)


def test_worker_group_is_killed_on_timeout(tmp_path: Path) -> None:
    result = run("mark_and_sleep", str(tmp_path), limits=FAST)
    pids = recorded_pids(tmp_path, "worker") + recorded_pids(tmp_path, "child")
    try:
        assert result.status is S.TIMEOUT
        assert len(pids) == 2
        assert wait_until(lambda: all(pid_gone(pid) for pid in pids))
    finally:
        kill_quietly(pids)


def test_parent_death_kills_the_worker_group(tmp_path: Path) -> None:
    helper = subprocess.Popen(
        [sys.executable, "-I", "-B", str(PARENT_HELPER), str(ROOT), str(tmp_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    pids: list[int] = []
    try:
        assert wait_until(lambda: len(recorded_pids(tmp_path, "worker")) + len(recorded_pids(tmp_path, "child")) == 2)
        pids = recorded_pids(tmp_path, "worker") + recorded_pids(tmp_path, "child")
        assert not any(pid_gone(pid) for pid in pids)
        helper.kill()  # SIGKILL: the parent gets no chance to clean up
        helper.wait(timeout=OUTER_TIMEOUT)
        assert wait_until(lambda: all(pid_gone(pid) for pid in pids))
    finally:
        helper.kill()
        helper.wait(timeout=OUTER_TIMEOUT)
        kill_quietly(pids)


def test_negative_control_workers_survive_parent_death_without_lifeline(tmp_path: Path) -> None:
    """Same scenario without the lifeline fd: nothing kills the sleeping worker group, which
    shows the positive test above depends on the lifeline (sleeps are bounded to 120 s, and
    every recorded process is SIGKILLed in ``finally``)."""
    helper = subprocess.Popen(
        [sys.executable, "-I", "-B", str(PARENT_HELPER), str(ROOT), str(tmp_path), "no_lifeline"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    pids: list[int] = []
    try:
        assert wait_until(lambda: len(recorded_pids(tmp_path, "worker")) + len(recorded_pids(tmp_path, "child")) == 2)
        pids = recorded_pids(tmp_path, "worker") + recorded_pids(tmp_path, "child")
        helper.kill()
        helper.wait(timeout=OUTER_TIMEOUT)
        # With the lifeline the group dies within milliseconds; give it far longer here.
        assert not wait_until(lambda: any(pid_gone(pid) for pid in pids), timeout=3.0)
    finally:
        helper.kill()
        helper.wait(timeout=OUTER_TIMEOUT)
        kill_quietly(pids)
    assert wait_until(lambda: all(pid_gone(pid) for pid in pids))


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def test_concurrency_limit_returns_busy_and_recovers(tmp_path: Path) -> None:
    assert MAX_CONCURRENT_WORKERS == 2
    results: list = []
    threads = [
        threading.Thread(target=lambda: results.append(run("wait_release", str(tmp_path), limits=LONG)))
        for _ in range(MAX_CONCURRENT_WORKERS)
    ]
    for thread in threads:
        thread.start()
    try:
        assert wait_until(lambda: len(recorded_pids(tmp_path, "ready")) == MAX_CONCURRENT_WORKERS)
        calls: list = []
        busy = executor._execute("echo", "x", LONG, argv_factory(calls=calls))
        assert as_tuple(busy) == fixed(S.BUSY)
        assert calls == []  # no process was started
    finally:
        (tmp_path / "release").mkdir()
        for thread in threads:
            thread.join(timeout=OUTER_TIMEOUT)
    assert [r.status for r in results] == [S.OK] * MAX_CONCURRENT_WORKERS
    assert capacity_is_full()
    assert run("echo", "after").status is S.OK


def test_capacity_released_after_every_failure_kind() -> None:
    for job, text, mode in [("sleep", "", "normal"), ("echo", "", "raw_garbage"),
                            ("self_signal", "SIGTERM", "normal"), ("secret_error", "", "normal")]:
        run(job, text, limits=FAST, mode=mode)
        assert capacity_is_full()
    executor._execute("echo", "x", FAST, lambda fd: ["/nonexistent/mathbridge-python"])
    assert capacity_is_full()


# ---------------------------------------------------------------------------
# Environment and descriptors
# ---------------------------------------------------------------------------


def test_worker_environment_is_scrubbed(monkeypatch) -> None:
    monkeypatch.setenv("MATHBRIDGE_TEST_SECRET", "sk-test-secret-value")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-test-secret-value")
    output = run("env").output
    keys = set(output["keys"].split(","))
    assert keys - {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"} == set(WORKER_ENVIRONMENT)
    assert "secret-value" not in output["values"]


def test_parent_descriptors_are_not_inherited() -> None:
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, True)
    os.set_inheritable(write_fd, True)
    try:
        for fd in (read_fd, write_fd):
            assert run("fd_open", str(fd)).output == {"open": "False"}
    finally:
        os.close(read_fd)
        os.close(write_fd)


# ---------------------------------------------------------------------------
# 02C-4 remediation: cleanup certainty and quarantine (A1), pipe failures (A2)
# ---------------------------------------------------------------------------


def isolated_run(admission, job: str = "echo", text: str = "x"):
    return executor._execute(job, text, ExecutionLimits(), argv_factory(), admission)


def free_slots(admission) -> int:
    taken = 0
    while admission.try_acquire():
        taken += 1
    for _ in range(taken):
        admission.release()
    return taken


@pytest.fixture
def short_group_wait(monkeypatch):
    monkeypatch.setattr(executor, "GROUP_EXIT_TIMEOUT_SECONDS", 0.3)


def test_successful_cleanup_releases_capacity() -> None:
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert isolated_run(admission).status is S.OK
    assert (free_slots(admission), admission.quarantined) == (MAX_CONCURRENT_WORKERS, 0)


def test_esrch_on_sigkill_is_a_clean_outcome(monkeypatch) -> None:
    real_signal = executor._signal_group

    def signal_group(worker, sig):
        if sig == signal.SIGKILL:
            raise ProcessLookupError(3, "No such process")
        return real_signal(worker, sig)

    monkeypatch.setattr(executor, "_signal_group", signal_group)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert isolated_run(admission).status is S.OK
    assert admission.quarantined == 0


@pytest.mark.parametrize(
    "error", [OSError(22, "Invalid argument"), PermissionError(1, "Operation not permitted")],
    ids=["einval", "persistent-eperm"],
)
def test_group_signal_failure_quarantines_capacity(monkeypatch, short_group_wait, error) -> None:
    def signal_group(worker, sig):
        raise error

    monkeypatch.setattr(executor, "_signal_group", signal_group)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    result = isolated_run(admission)
    assert as_tuple(result) == fixed(S.INTERNAL_ERROR)  # never the worker's normal OK
    assert (free_slots(admission), admission.quarantined) == (MAX_CONCURRENT_WORKERS - 1, 1)


def test_reap_timeout_quarantines_capacity(monkeypatch) -> None:
    stuck: list = []

    def never_reaped(self) -> bool:
        if self.proc not in stuck:
            stuck.append(self.proc)
        return False

    monkeypatch.setattr(executor._Worker, "reap_once", never_reaped)
    monkeypatch.setattr(executor, "CLEANUP_TIMEOUT_SECONDS", 0.3)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    try:
        assert as_tuple(isolated_run(admission)) == fixed(S.INTERNAL_ERROR)
        assert admission.quarantined == 1
        assert len(stuck) == 1
    finally:
        monkeypatch.undo()
        for proc in stuck:
            os.waitpid(proc.pid, 0)  # reap the (already killed) worker; Popen no longer does


def test_repeated_cleanup_failures_lead_to_busy_not_more_workers(monkeypatch, short_group_wait) -> None:
    def signal_group(worker, sig):
        raise OSError(22, "Invalid argument")

    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    monkeypatch.setattr(executor, "_signal_group", signal_group)
    for _ in range(MAX_CONCURRENT_WORKERS):
        assert isolated_run(admission).status is S.INTERNAL_ERROR
    monkeypatch.undo()
    calls: list = []
    busy = executor._execute("echo", "x", ExecutionLimits(), argv_factory(calls=calls), admission)
    assert as_tuple(busy) == fixed(S.BUSY) and calls == []
    assert admission.quarantined == MAX_CONCURRENT_WORKERS
    assert capacity_is_full()  # the real admission state was never touched


def test_quarantine_counter_is_exposed_for_health_checks() -> None:
    assert executor.quarantined_workers() == 0


def open_fd_count() -> int:
    return len(os.listdir("/dev/fd"))


def test_lifeline_pipe_failure_is_internal_error(monkeypatch) -> None:
    def no_pipe():
        raise OSError(24, "Too many open files")

    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    before = open_fd_count()
    monkeypatch.setattr(os, "pipe", no_pipe)
    calls: list = []
    result = executor._execute("echo", "x", ExecutionLimits(), argv_factory(calls=calls), admission)
    monkeypatch.undo()
    assert as_tuple(result) == fixed(S.INTERNAL_ERROR) and calls == []
    assert free_slots(admission) == MAX_CONCURRENT_WORKERS and admission.quarantined == 0
    assert open_fd_count() == before


def test_popen_pipe_failure_closes_lifeline_descriptors(monkeypatch) -> None:
    def no_popen(*args, **kwargs):
        raise OSError(23, "Too many open files in system")

    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    before = open_fd_count()
    monkeypatch.setattr(subprocess, "Popen", no_popen)
    result = isolated_run(admission)
    monkeypatch.undo()
    assert as_tuple(result) == fixed(S.INTERNAL_ERROR)
    assert free_slots(admission) == MAX_CONCURRENT_WORKERS
    assert open_fd_count() == before


def test_real_descriptor_exhaustion_is_internal_error() -> None:
    """Real EMFILE in a separate process: only one free descriptor is left, so the lifeline
    pipe (two descriptors) cannot be created."""
    code = f"""
import os, resource, sys
sys.path.append({str(ROOT)!r})
from mathbridge.execution import executor
from mathbridge.execution.protocol import ExecutionLimits
argv = lambda fd: [sys.executable, "-I", "-B", {str(TEST_WORKER)!r}, {str(ROOT)!r}, "normal", str(fd)]
resource.setrlimit(resource.RLIMIT_NOFILE, (256, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
fillers = []
try:
    while True:
        fillers.append(os.open(os.devnull, os.O_RDONLY))
except OSError:
    pass
os.close(fillers.pop())
admission = executor._Admission(2)
first = executor._execute("echo", "x", ExecutionLimits(), argv, admission).status.value
for fd in fillers:
    os.close(fd)
second = executor._execute("echo", "x", ExecutionLimits(), argv, admission).status.value
print(first, second, admission.quarantined)
"""
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, timeout=OUTER_TIMEOUT)
    assert proc.stdout.split() == [b"internal_error", b"ok", b"0"]


# ---------------------------------------------------------------------------
# 02C-4 security review: child ownership (F1), EPERM (F2), escaped descendants (F4)
# ---------------------------------------------------------------------------

IS_LINUX = sys.platform.startswith("linux")
linux_only = pytest.mark.skipif(not IS_LINUX, reason="pidfd process-group signalling; run on Linux")


@pytest.fixture
def kills(monkeypatch):
    """Record numeric group signals. Only probes (signal 0) are delivered: a destructive one is
    recorded, never sent, so no test can hit an unrelated process."""
    recorded: list = []
    real_killpg = os.killpg

    def killpg(pgid, sig):
        if sig != 0:
            recorded.append(sig)
            return None
        return real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", killpg)
    return recorded


def steal(worker) -> None:
    """Act as a competing reaper: wait for the (finished) worker and reap it by pid."""
    assert os.waitpid(worker.proc.pid, 0)[0] == worker.proc.pid


@pytest.mark.parametrize("action", [signal.SIG_IGN, lambda *_: None], ids=["ignored", "handler"])
def test_unsupported_sigchld_action_starts_no_worker(action) -> None:
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    calls: list = []
    before = open_fd_count()
    previous = signal.signal(signal.SIGCHLD, action)
    try:
        result = executor._execute("echo", "x", ExecutionLimits(), argv_factory(calls=calls), admission)
    finally:
        signal.signal(signal.SIGCHLD, previous)
    assert as_tuple(result) == fixed(S.INTERNAL_ERROR) and calls == []
    assert (free_slots(admission), admission.quarantined) == (MAX_CONCURRENT_WORKERS, 0)
    assert open_fd_count() == before
    assert isolated_run(admission).status is S.OK


_REAPER_SCRIPT = """
import os, signal, sys, threading, time
scenario, root, test_worker = sys.argv[1:]
sys.path.append(root)
from mathbridge.execution import executor
from mathbridge.execution.protocol import ExecutionLimits

destructive = []
real_killpg = os.killpg
def killpg(pgid, sig):  # never deliver a numeric destructive signal in this scenario
    if sig:
        destructive.append(sig)
    else:
        real_killpg(pgid, sig)
os.killpg = killpg

stolen = threading.Event()
def reap_everything():
    while True:
        try:
            os.waitpid(-1, 0)
            stolen.set()
        except ChildProcessError:
            time.sleep(0.001)

# If the supervisor happens to reap first, nothing was stolen and "ok" is right. This scenario is
# about the other order, so the (real) competing reaper is given the time to win.
real_cleanup = executor._cleanup
def cleanup_after_theft(worker):
    if scenario == "waitpid-any-thread" and not stolen.wait(10):
        sys.exit("the competing reaper did not reap the worker")
    return real_cleanup(worker)
executor._cleanup = cleanup_after_theft

def argv_for(fd):  # called after the SIGCHLD check, just before the worker starts
    if scenario == "ignored-later":
        signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    else:
        threading.Thread(target=reap_everything, daemon=True).start()
    return [sys.executable, "-I", "-B", test_worker, root, "normal", str(fd)]

admission = executor._Admission(2)
status = executor._execute("echo", "x", ExecutionLimits(), argv_for, admission).status.value
print(status, admission.quarantined, len(destructive))
"""


@pytest.mark.parametrize("scenario", ["ignored-later", "waitpid-any-thread"])
def test_real_competing_reaper_quarantines_and_never_signals_the_pid(scenario: str) -> None:
    proc = subprocess.run([sys.executable, "-I", "-B", "-c", _REAPER_SCRIPT, scenario, str(ROOT), str(TEST_WORKER)],
                          capture_output=True, timeout=OUTER_TIMEOUT)
    assert proc.stdout.split() == [b"internal_error", b"1", b"0"], proc.stderr


def test_echild_during_cleanup_quarantines(monkeypatch, kills) -> None:
    """The worker is reaped by someone else after the group signal, before our own reap."""
    real_signal = executor._signal_group

    def signal_then_steal(worker, sig):
        real_signal(worker, sig)
        if sig == signal.SIGKILL:
            steal(worker)

    monkeypatch.setattr(executor, "_signal_group", signal_then_steal)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert as_tuple(isolated_run(admission)) == fixed(S.INTERNAL_ERROR)
    assert (free_slots(admission), admission.quarantined) == (MAX_CONCURRENT_WORKERS - 1, 1)


def test_reaper_between_check_and_signal(monkeypatch, kills) -> None:
    """The worst case: every ownership check passed, then the worker is reaped, then we signal.

    Linux: the signal goes through the pidfd, so the kernel reports ESRCH and the pid number is
    never used. macOS cannot close this gap (documented): the numeric signal is attempted (here
    recorded, not sent). Both quarantine the slot.
    """
    real_signal = executor._signal_group
    errors: list = []

    def steal_then_signal(worker, sig):
        if sig == signal.SIGKILL:
            steal(worker)
        try:
            real_signal(worker, sig)
        except OSError as exc:
            errors.append(type(exc))
            raise

    monkeypatch.setattr(executor, "_signal_group", steal_then_signal)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert as_tuple(isolated_run(admission)) == fixed(S.INTERNAL_ERROR)
    assert admission.quarantined == 1
    if IS_LINUX:
        assert kills == [] and errors == [ProcessLookupError]
    else:
        assert kills == [signal.SIGKILL]


@linux_only
def test_linux_never_uses_a_pid_number_for_destructive_signals(kills, tmp_path: Path) -> None:
    assert run("echo", "x").status is S.OK
    assert run("sleep", limits=FAST).status is S.TIMEOUT
    assert run("fork_sleep", str(tmp_path)).status is S.OK
    assert kills == [] and capacity_is_full()


@linux_only
def test_linux_descendants_are_killed_even_after_the_worker_was_stolen(monkeypatch, kills, tmp_path: Path) -> None:
    real_signal = executor._signal_group

    def steal_then_signal(worker, sig):
        if sig == signal.SIGKILL:
            steal(worker)
        real_signal(worker, sig)

    monkeypatch.setattr(executor, "_signal_group", steal_then_signal)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    result = isolated_run(admission, "fork_sleep", str(tmp_path))
    children = recorded_pids(tmp_path, "child")
    try:
        assert as_tuple(result) == fixed(S.INTERNAL_ERROR) and admission.quarantined == 1
        assert len(children) == 1 and wait_until(lambda: pid_gone(children[0]))
        assert kills == []
    finally:
        monkeypatch.undo()
        kill_quietly(children)


@linux_only
def test_linux_without_a_pidfd_the_job_is_not_run_and_the_worker_ends_itself(monkeypatch, kills) -> None:
    def no_pidfd(pid):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(os, "pidfd_open", no_pidfd)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert as_tuple(isolated_run(admission)) == fixed(S.INTERNAL_ERROR)
    assert (free_slots(admission), admission.quarantined, kills) == (MAX_CONCURRENT_WORKERS, 0, [])


@linux_only
def test_linux_kernel_without_group_pidfd_signals(monkeypatch, kills, short_group_wait, tmp_path: Path) -> None:
    """Simulates Linux < 6.9: the worker is still killed safely; a surviving descendant is
    detected (quarantine) instead of being signalled by number."""
    real_send = signal.pidfd_send_signal

    def send(pidfd, sig, siginfo=None, flags=0):
        if flags:
            raise OSError(22, "Invalid argument")
        return real_send(pidfd, sig)

    monkeypatch.setattr(signal, "pidfd_send_signal", send)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert isolated_run(admission).status is S.OK
    assert executor._execute("sleep", "", FAST, argv_factory(), admission).status is S.TIMEOUT
    assert admission.quarantined == 0
    try:
        assert as_tuple(isolated_run(admission, "fork_sleep", str(tmp_path))) == fixed(S.INTERNAL_ERROR)
        assert (admission.quarantined, kills) == (1, [])
    finally:
        kill_quietly(recorded_pids(tmp_path, "child"))


def eperm_once(monkeypatch) -> list:
    """The destructive signal is refused once; the group then disappears on its own."""
    real_signal = executor._signal_group
    refused: list = []

    def signal_group(worker, sig):
        if sig == signal.SIGKILL:
            refused.append(sig)
            raise PermissionError(1, "Operation not permitted")
        return real_signal(worker, sig)

    monkeypatch.setattr(executor, "_signal_group", signal_group)
    return refused


def test_transient_eperm_on_an_exited_worker(monkeypatch) -> None:
    refused = eperm_once(monkeypatch)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    result = isolated_run(admission)
    assert refused == [signal.SIGKILL]
    if sys.platform == "darwin":  # its normal answer for a group of exited, unreaped members
        assert (result.status, admission.quarantined) == (S.OK, 0)
    else:  # uncertain even though the group is gone afterwards
        assert as_tuple(result) == fixed(S.INTERNAL_ERROR) and admission.quarantined == 1


def test_eperm_on_a_running_worker_quarantines_on_every_platform(monkeypatch, tmp_path: Path) -> None:
    refused = eperm_once(monkeypatch)
    monkeypatch.setattr(executor, "CLEANUP_TIMEOUT_SECONDS", 0.3)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    result = executor._execute("mark_and_sleep", str(tmp_path), FAST, argv_factory(), admission)
    pids = recorded_pids(tmp_path, "worker") + recorded_pids(tmp_path, "child")
    try:
        assert as_tuple(result) == fixed(S.INTERNAL_ERROR)
        assert (refused, admission.quarantined) == ([signal.SIGKILL], 1)
        # The lifeline closed after the failed cleanup makes the worker kill its own group.
        assert wait_until(lambda: pid_gone(pids[1]))
    finally:
        kill_quietly(pids)
        try:
            os.waitpid(pids[0], 0)
        except ChildProcessError:  # already reaped through subprocess
            pass


def test_known_limitation_setsid_descendant_escapes_cleanup(tmp_path: Path) -> None:
    """Documents the public deployment blocker, not a wanted behaviour: the process group cannot
    contain a descendant that calls setsid. Replace this when workers get a PID namespace/cgroup."""
    result = run("escape_group", str(tmp_path))
    children = recorded_pids(tmp_path, "child")
    try:
        assert result.status is S.OK and len(children) == 1
        assert not pid_gone(children[0])
    finally:
        kill_quietly(children)
    assert wait_until(lambda: pid_gone(children[0]))


def test_popen_never_waits_for_a_quarantined_worker(monkeypatch) -> None:
    """After failed cleanup neither Popen's finalizer nor a later Popen may reap by pid number."""
    pids: list = []

    def never_reaped(self) -> bool:
        pids.append(self.proc.pid)
        return False

    monkeypatch.setattr(executor._Worker, "reap_once", never_reaped)
    monkeypatch.setattr(executor, "CLEANUP_TIMEOUT_SECONDS", 0.1)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    assert isolated_run(admission).status is S.INTERNAL_ERROR
    monkeypatch.undo()
    gc.collect()  # runs Popen.__del__ if anything still referred to it
    subprocess.run([sys.executable, "-I", "-c", ""], check=True, timeout=OUTER_TIMEOUT)  # Popen's own housekeeping
    assert os.waitpid(pids[0], 0)[0] == pids[0]  # still ours: nobody else reaped it


@pytest.mark.parametrize("where", ["identify", "exchange", "cleanup"])
def test_interruption_leaks_no_descriptor_or_worker(monkeypatch, where: str) -> None:
    """KeyboardInterrupt right after the pidfd was opened, while waiting, or during cleanup."""
    owner, name = {"identify": (executor._Worker, "wait"), "exchange": (executor, "_exchange"),
                   "cleanup": (executor, "_cleanup")}[where]
    real = getattr(owner, name)
    workers: list = []

    def interrupted(*args, **kwargs):
        if not workers:
            workers.append(args[0])
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    run("echo", "warm-up")
    before = open_fd_count()
    monkeypatch.setattr(owner, name, interrupted)
    admission = executor._Admission(MAX_CONCURRENT_WORKERS)
    with pytest.raises(KeyboardInterrupt):
        isolated_run(admission, "sleep", "")
    monkeypatch.undo()
    pid = workers[0].proc.pid
    if where == "cleanup":  # cleanup never ran: the closed lifeline ends the worker, we reap it
        assert os.waitpid(pid, 0)[0] == pid
        for stream in (workers[0].proc.stdin, workers[0].proc.stdout):
            stream.close()
    assert wait_until(lambda: pid_gone(pid))
    assert open_fd_count() == before
    assert admission.quarantined == 1  # an interrupted run is never assumed clean


def test_no_descriptor_leak_over_repeated_runs() -> None:
    run("echo", "warm-up")
    before = open_fd_count()
    for job in ("echo", "exit_job", "secret_error"):
        run(job, "x")
    assert open_fd_count() == before
