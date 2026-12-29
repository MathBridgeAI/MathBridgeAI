"""Parent-side supervisor: runs one job in a fresh isolated worker process (Task 02C-3).

Public interface: ``run_job(job, text, limits)`` → ``ExecutionResult`` (never raises for
request, worker or protocol failures; there is no in-process fallback). Requires POSIX and
``os.waitid`` (Linux; macOS from Python 3.13).

Trusted configuration: ``limits`` and ``job`` are chosen by application code, never by public
users; only ``text`` may come from a user. The worker command is fixed (``worker_command``).

Admission: one process-wide ``BoundedSemaphore(MAX_CONCURRENT_WORKERS)``, acquired without
blocking (BUSY when full) and released in ``finally``. It is not configurable per request.
It only covers this Python process: several server processes need a later global control.

Deadline: one ``time.monotonic()`` deadline of ``limits.wall_seconds`` covers starting the
process, writing the request, reading the response and the worker's exit. Pipes are
non-blocking and multiplexed with ``selectors``; at most ``max_response_bytes + 1`` bytes are
kept. ``Popen`` itself (fork/exec) cannot be interrupted: a start that the OS delays is only
noticed when it returns, and then counts against the same deadline.

Process lifetime: the worker leads a new session/process group (``start_new_session``) and its
exit is observed with ``waitid(WNOWAIT)``, which does not reap it. Cleanup SIGKILLs the whole
group, reaps the worker with a bounded wait and confirms that the group is empty. A lifeline pipe
(read end in the worker, only write end here) lets the worker kill its group if this process dies;
see ``mathbridge.execution.worker`` for what that does and does not cover.

Child ownership: a pid only identifies the worker while this supervisor alone may reap it.
- SIGCHLD must have its default action; otherwise nothing is started (INTERNAL_ERROR). An ignored
  SIGCHLD makes the kernel reap children, and a handler may reap them with ``waitpid(-1)``.
- ECHILD from any wait means something else reaped the worker: ownership is lost for good, the
  result is INTERNAL_ERROR and the slot is quarantined.
- Linux: the group is signalled only through a pidfd (``PIDFD_SIGNAL_PROCESS_GROUP``, Linux 6.9+).
  It refers to the kernel's own process-group object, not to a number, so a reaper that acts
  between any check and the signal cannot redirect it. Older kernels: the pidfd kills the worker
  only, and a surviving descendant leads to quarantine. No pidfd: nothing is signalled; the closed
  lifeline makes the worker kill itself.
- macOS (development only) has no such primitive: ownership is checked just before ``killpg``. A
  reaper that runs between the check and the signal is NOT excluded. Closing that gap needs a
  dedicated single-threaded launcher process that is the only parent and reaper of the workers.
- Remaining Linux window: a reaper *and* reuse of the same pid by another child of this process,
  both between fork and ``pidfd_open``. Server rule: no ``waitpid(-1)``/``wait()``, no SIGCHLD
  changes (C code using SA_NOCLDWAIT is not visible in advance, only through ECHILD).

Not covered: a descendant that calls ``setsid`` leaves the group and is neither killed nor
detected. Jobs must be trusted fixed handlers that start no processes. PUBLIC DEPLOYMENT BLOCKER:
needs a PID namespace or cgroup (``cgroup.kill``) per worker; a container PID limit only bounds
the number of such processes, it does not clean them up.

Classification (first match wins):
1. INVALID_REQUEST - the request fails protocol validation (no process started).
2. BUSY - no capacity (no process started).
3. INTERNAL_ERROR - the worker process could not be started, or its ownership was lost.
4. INVALID_RESPONSE - more than ``max_response_bytes`` of output (worker killed at once).
5. TIMEOUT - the deadline passed before the worker exited (any output is discarded).
6. CPU_LIMIT - the worker was killed by SIGXCPU.
7. CRASHED - killed by any other signal (SIGKILL is never read as a CPU/memory cause) or a
   non-zero exit status (any output is discarded).
8. INVALID_RESPONSE - exit status 0 but the output fails ``decode_response`` (empty, malformed,
   forged parent-only status, ...) or an INPUT_ERROR message is not an approved template.
9. Otherwise the worker's own OK / INPUT_ERROR / INVALID_REQUEST / MEMORY_LIMIT /
   INTERNAL_ERROR result.
Every non-OK result carries only the protocol's fixed code and message (or an approved input
template); worker stderr is discarded and never read.
"""

from __future__ import annotations

import errno
import logging
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from types import MappingProxyType
from typing import Callable

from mathbridge.execution.protocol import (
    DEFAULT_EXECUTION_LIMITS,
    ExecutionLimits,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    ProtocolError,
    decode_response,
    encode_request,
)
from mathbridge.execution.worker import is_approved_input_message, worker_command

MAX_CONCURRENT_WORKERS = 2
CLEANUP_TIMEOUT_SECONDS = 5.0      # bounded reap of the worker after SIGKILL
GROUP_EXIT_TIMEOUT_SECONDS = 2.0   # bounded wait for the emptied process group to disappear
_POLL_SECONDS = 0.02
_READ_CHUNK = 65536
_IS_LINUX = sys.platform.startswith("linux")
_IS_MACOS = sys.platform == "darwin"
_PIDFD_SIGNAL_PROCESS_GROUP = 4    # <linux/pidfd.h>, not exported by Python 3.13

# The worker's complete environment. Nothing is inherited from this process.
# (Python itself may add LC_CTYPE for UTF-8 locale coercion, and macOS may add
# __CF_USER_TEXT_ENCODING; neither carries data from this process.)
WORKER_ENVIRONMENT = MappingProxyType({"PATH": "/usr/bin:/bin"})


class _OwnershipLost(Exception):
    """Something other than this supervisor reaped the worker (ECHILD)."""


class _Worker:
    """A started worker with everything that identifies it.

    ``owned`` turns False, and stays False, once a wait reports ECHILD: the pid may then belong
    to any process. ``pidfd`` keeps identifying the worker and its group even after that.
    """

    def __init__(self, proc: subprocess.Popen, lifeline_fd: int) -> None:
        self.proc = proc
        self.owned = True
        self.pidfd: int | None = None
        self._lifeline_fd: int | None = lifeline_fd
        # From here on only this class waits for the worker. Without a return code Popen's
        # finalizer (or any later Popen) would call waitpid with this number, even for a
        # quarantined worker. The value is not used; exit details come from ``wait``.
        proc.returncode = 0

    def identify(self) -> None:
        """Open the pidfd (Linux). Separate from ``__init__`` so that an interruption here still
        finds a worker object to clean up and close."""
        if _IS_LINUX:
            try:
                self.pidfd = os.pidfd_open(self.proc.pid)
            except OSError:  # ESRCH (already reaped by others), EMFILE, not permitted, ...
                pass
            try:
                self.wait(os.WNOHANG | os.WNOWAIT)
            except _OwnershipLost:  # the pidfd may have been opened on a reused pid
                self._close_pidfd()

    def wait(self, options: int):
        """``waitid`` for this worker only: exit details, or None. Raises _OwnershipLost."""
        target = (os.P_PID, self.proc.pid) if self.pidfd is None else (os.P_PIDFD, self.pidfd)
        try:
            if not self.owned:
                raise ChildProcessError
            return os.waitid(*target, os.WEXITED | options)
        except ChildProcessError:
            self.owned = False
            raise _OwnershipLost from None

    def has_exited(self) -> bool:
        """True once the worker has exited; does not reap it. Raises _OwnershipLost."""
        return self.wait(os.WNOHANG | os.WNOWAIT) is not None

    def reap_once(self) -> bool:
        """Reap the worker if it has exited, without blocking. Raises _OwnershipLost."""
        return self.wait(os.WNOHANG) is not None

    def close_lifeline(self) -> None:
        """EOF on the lifeline: a running worker SIGKILLs its own group."""
        fd, self._lifeline_fd = self._lifeline_fd, None
        if fd is not None:
            os.close(fd)

    def _close_pidfd(self) -> None:
        fd, self.pidfd = self.pidfd, None
        if fd is not None:
            os.close(fd)

    def close(self) -> None:
        self._close_pidfd()
        self.close_lifeline()


class _Admission:
    """Process-wide admission: a non-blocking semaphore plus quarantined (never released) slots.

    A slot is quarantined when cleanup could not prove the worker group dead and the worker
    reaped. It then stays taken, so failed cleanups can never let more than
    ``MAX_CONCURRENT_WORKERS`` workers exist. Recovering quarantined capacity needs a controlled
    service restart; ``quarantined_workers()`` exposes the count for health checks.
    """

    def __init__(self, limit: int) -> None:
        self._semaphore = threading.BoundedSemaphore(limit)
        self._lock = threading.Lock()
        self._quarantined = 0

    def try_acquire(self) -> bool:
        return self._semaphore.acquire(blocking=False)

    def release(self) -> None:
        self._semaphore.release()

    def quarantine(self) -> None:
        with self._lock:
            self._quarantined += 1

    @property
    def quarantined(self) -> int:
        with self._lock:
            return self._quarantined


_ADMISSION = _Admission(MAX_CONCURRENT_WORKERS)
_LOG = logging.getLogger(__name__)

ArgvFactory = Callable[[int], list[str]]


def run_job(job: str, text: str, limits: ExecutionLimits = DEFAULT_EXECUTION_LIMITS) -> ExecutionResult:
    """Run a registered production job in a fresh isolated worker. ``limits`` is trusted config."""
    return _execute(job, text, limits, worker_command)


def quarantined_workers() -> int:
    """Admission slots lost to unconfirmed cleanup (for health checks; recovery = restart)."""
    return _ADMISSION.quarantined


def _execute(
    job: str, text: str, limits: ExecutionLimits, argv_for: ArgvFactory, admission: _Admission | None = None
) -> ExecutionResult:
    """Internal seams: ``argv_for(lifeline_fd)`` is the trusted worker command and ``admission``
    an isolated admission state (tests only); production always uses ``_ADMISSION``."""
    admission = _ADMISSION if admission is None else admission
    try:
        payload = encode_request(ExecutionRequest(job, text, limits))
    except ProtocolError:
        return ExecutionResult(ExecutionStatus.INVALID_REQUEST)
    if not admission.try_acquire():
        return ExecutionResult(ExecutionStatus.BUSY)
    clean = False
    try:
        result, clean = _supervise(payload, limits, argv_for)
        # A result is only reported when the worker group is known dead and reaped.
        return result if clean else ExecutionResult(ExecutionStatus.INTERNAL_ERROR)
    finally:
        if clean:
            admission.release()
        else:
            admission.quarantine()
            _LOG.error("MathBridge worker cleanup unconfirmed: one admission slot quarantined.")


def _supervise(
    payload: bytes, limits: ExecutionLimits, argv_for: ArgvFactory
) -> tuple[ExecutionResult, bool]:
    """Returns (result, clean): clean is False only if a started worker could not be confirmed
    killed and reaped."""
    deadline = time.monotonic() + limits.wall_seconds
    if signal.getsignal(signal.SIGCHLD) is not signal.SIG_DFL:
        _LOG.error("MathBridge workers need the default SIGCHLD action; no worker was started.")
        return ExecutionResult(ExecutionStatus.INTERNAL_ERROR), True
    try:
        lifeline_read, lifeline_write = os.pipe()  # atomic: both ends or neither; non-inheritable
    except OSError:  # EMFILE, ENFILE, ...: nothing was allocated
        return ExecutionResult(ExecutionStatus.INTERNAL_ERROR), True
    proc = None
    worker: _Worker | None = None
    result = ExecutionResult(ExecutionStatus.INTERNAL_ERROR)
    clean = False
    try:
        try:
            proc = subprocess.Popen(
                argv_for(lifeline_read),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                pass_fds=(lifeline_read,),
                start_new_session=True,
                env=dict(WORKER_ENVIRONMENT),
                cwd="/",
                shell=False,
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            proc = None  # not started: result stays INTERNAL_ERROR
        finally:
            os.close(lifeline_read)  # only the worker holds the read end now
        if proc is not None:
            worker = _Worker(proc, lifeline_write)
            try:
                worker.identify()
                if _IS_LINUX and worker.owned and worker.pidfd is None:
                    _LOG.error("No pidfd for a MathBridge worker; the job was not run.")
                else:
                    outcome, data, exit_info = _exchange(worker, payload, deadline, limits.max_response_bytes)
                    result = _classify(outcome, data, exit_info, limits.max_response_bytes)
            except _OwnershipLost:  # logged by _cleanup
                pass
            except Exception:  # supervisor defect: fixed result; the worker is still killed below
                _LOG.error("Unexpected error while supervising a MathBridge worker.")
                result = ExecutionResult(ExecutionStatus.INTERNAL_ERROR)
    finally:
        if worker is None:
            clean = proc is None
            os.close(lifeline_write)
        else:
            try:
                clean = _cleanup(worker)
            except Exception:
                clean = False
            finally:
                # Normally closed only now (never an early EOF for a live worker). If cleanup
                # failed or was interrupted, this also asks the worker to kill its own group.
                worker.close()
    return (result, True) if clean else (ExecutionResult(ExecutionStatus.INTERNAL_ERROR), False)


def _drain(fd: int, buffer: bytearray, cap: int) -> bool:
    """Read what is left without blocking. False if more than ``cap`` bytes arrived."""
    while True:
        try:
            chunk = os.read(fd, min(_READ_CHUNK, cap + 1 - len(buffer)))
        except BlockingIOError:  # a descendant may still hold the pipe open
            return True
        except OSError:
            return True
        if not chunk:
            return True
        buffer += chunk
        if len(buffer) > cap:
            return False


def _exchange(worker: _Worker, payload: bytes, deadline: float, cap: int):
    """Write the request and read the response under the deadline.

    Returns ("exited", output, exit_info), ("timeout", b"", None) or ("oversized", b"", None).
    Raises _OwnershipLost.
    """
    proc = worker.proc
    stdin_fd = proc.stdin.fileno()
    stdout_fd = proc.stdout.fileno()
    os.set_blocking(stdin_fd, False)
    os.set_blocking(stdout_fd, False)
    pending = memoryview(payload)
    buffer = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(stdin_fd, selectors.EVENT_WRITE)
        selector.register(stdout_fd, selectors.EVENT_READ)
        stdout_open = True
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", b"", None
            info = worker.wait(os.WNOHANG | os.WNOWAIT)
            if info is not None:
                if stdout_open and not _drain(stdout_fd, buffer, cap):
                    return "oversized", b"", None
                return "exited", bytes(buffer), info
            if not selector.get_map():
                time.sleep(min(_POLL_SECONDS, remaining))
                continue
            for key, _events in selector.select(timeout=min(_POLL_SECONDS, remaining)):
                if key.fd == stdin_fd:
                    try:
                        written = os.write(stdin_fd, pending)
                    except BlockingIOError:
                        continue
                    except OSError:  # worker closed stdin or exited: stop sending
                        written = len(pending)
                    pending = pending[written:] if written > 0 else pending[len(pending):]
                    if not pending:
                        selector.unregister(stdin_fd)
                        proc.stdin.close()
                else:
                    try:
                        chunk = os.read(stdout_fd, min(_READ_CHUNK, cap + 1 - len(buffer)))
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        selector.unregister(stdout_fd)
                        stdout_open = False
                        continue
                    buffer += chunk
                    if len(buffer) > cap:
                        return "oversized", b"", None


def _classify(outcome: str, data: bytes, info, cap: int) -> ExecutionResult:
    if outcome == "oversized":
        return ExecutionResult(ExecutionStatus.INVALID_RESPONSE)
    if outcome == "timeout":
        return ExecutionResult(ExecutionStatus.TIMEOUT)
    if info.si_code in (os.CLD_KILLED, os.CLD_DUMPED):
        if info.si_status == signal.SIGXCPU:
            return ExecutionResult(ExecutionStatus.CPU_LIMIT)
        return ExecutionResult(ExecutionStatus.CRASHED)
    if info.si_code != os.CLD_EXITED or info.si_status != 0:
        return ExecutionResult(ExecutionStatus.CRASHED)
    try:
        result = decode_response(data, cap)
    except ProtocolError:
        return ExecutionResult(ExecutionStatus.INVALID_RESPONSE)
    if result.status is ExecutionStatus.INPUT_ERROR and not is_approved_input_message(result.code, result.message):
        return ExecutionResult(ExecutionStatus.INVALID_RESPONSE)
    return result


def _signal_group(worker: _Worker, sig: int) -> None:
    """Send ``sig`` to the worker's process group (0 = probe only). Raises OSError.

    With a pidfd the target is the original group whatever happened to the pid number since;
    without one the caller must hold ownership for any ``sig`` other than 0.
    """
    if worker.pidfd is None:
        os.killpg(worker.proc.pid, sig)
        return
    try:
        signal.pidfd_send_signal(worker.pidfd, sig, None, _PIDFD_SIGNAL_PROCESS_GROUP)
        return
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
    # Before Linux 6.9: kill the worker only. The numeric probe delivers nothing; at worst a
    # reused number looks like a surviving group (quarantine).
    if sig:
        signal.pidfd_send_signal(worker.pidfd, sig)
    else:
        os.killpg(worker.proc.pid, 0)


def _kill_group(worker: _Worker) -> bool:
    """SIGKILL the worker's group if its identity is certain. False: cleanup is uncertain.

    ESRCH (nothing left) is fine. EPERM is not, with one macOS exception: there it is the normal
    answer when only exiting or exited, unreaped members are left. It is accepted only if the
    worker is then seen to have exited (bounded wait: an exiting process is briefly not yet
    waitable); a live member would still fail the group probe afterwards.
    """
    if worker.pidfd is None:
        if not _IS_MACOS:  # no safe target: let the worker kill its own group
            worker.close_lifeline()
            return worker.owned
        worker.wait(os.WNOHANG | os.WNOWAIT)  # narrows, but does not close, the reaper race
    try:
        _signal_group(worker, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if not _IS_MACOS or not _poll_until(worker.has_exited, GROUP_EXIT_TIMEOUT_SECONDS):
            _LOG.error("Not permitted to signal a MathBridge worker process group.")
            return False
    except OSError:
        _LOG.error("Could not signal a MathBridge worker process group.")
        return False
    return True


def _group_gone(worker: _Worker) -> bool:
    """Signal-0 probe (delivers nothing): True once no process is left in the group."""
    try:
        _signal_group(worker, 0)
    except ProcessLookupError:  # ESRCH
        return True
    except OSError:  # EPERM: macOS reports it while only zombies are left
        return False
    return False


def _poll_until(done: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while not done():
        if time.monotonic() >= end:
            return False
        time.sleep(_POLL_SECONDS)
    return True


def _cleanup(worker: _Worker) -> bool:
    """Close our pipe ends, SIGKILL the worker's group, reap the worker, confirm the group is gone.

    Returns True only when all of that is confirmed within bounded time:
    1. ``_kill_group``: SIGKILL to a group whose identity is certain.
    2. Explicit reaping (``CLEANUP_TIMEOUT_SECONDS``), which detects ECHILD, unlike ``Popen.wait``.
    3. Probe the group until ESRCH (``GROUP_EXIT_TIMEOUT_SECONDS``): killed descendants must also
       be gone (reaped by init/launchd). An unkillable live member keeps answering.
    Lost ownership is never clean. Details are logged without pids or paths; callers only see a
    fixed INTERNAL_ERROR.
    """
    for stream in (worker.proc.stdin, worker.proc.stdout):
        try:
            stream.close()
        except OSError:
            pass
    try:
        certain = _kill_group(worker)
        if not _poll_until(worker.reap_once, CLEANUP_TIMEOUT_SECONDS):
            _LOG.error("A MathBridge worker was not reaped within %.0f s after SIGKILL.", CLEANUP_TIMEOUT_SECONDS)
            return False
    except _OwnershipLost:
        _LOG.error("A MathBridge worker was reaped by other code in this process.")
        return False
    if not _poll_until(lambda: _group_gone(worker), GROUP_EXIT_TIMEOUT_SECONDS):
        _LOG.error("A MathBridge worker process group did not disappear after SIGKILL.")
        return False
    return certain
