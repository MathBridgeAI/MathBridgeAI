"""Soft time budget for optional work inside a worker (Task 03A-2). Standard library only.

``run_bounded`` stops a trusted function after a few seconds so that an answer that is already
computed can still be sent. It is a convenience, not a security control: RLIMIT_CPU and the
parent's wall-clock deadline stay authoritative and are never changed here.

Timer audit. A signal handler that raises can interrupt any Python instruction, so:

- *Where it may raise*: only while armed, and only if the interrupted frame is neither
  ``run_bounded`` itself nor the handler. Every instruction outside the bounded function is
  therefore safe, including the ones that catch the interrupt and restore the old state.
- *Swallowed interrupts*: a few bare ``except:`` in mpmath catch everything. The timer repeats, at
  most ``MAX_TICKS`` times, and once it has fired the result is discarded even if the function
  returns normally: its value may come from such a fallback path.
- *Restoring*: an alarm can still arrive after the timer is stopped (seen on macOS, even after a
  switch to SIG_IGN) and the default action kills the process. So the function is only run if
  SIGALRM is ignored before; that state is restored and a late alarm has no effect. The worker
  ignores SIGALRM from its start. CPython may report the dropped alarm on stderr (/dev/null in a
  worker); it raises nothing.
- *Watchdog*: Python handlers run in the main thread only. The lifeline thread's blocking read is
  restarted by the interpreter (PEP 475), so parent-death detection is not affected.
- *Refused* (the function is not run at all): outside the main thread, without POSIX timers, if
  SIGALRM has the default action or somebody's handler, if a timer is already running, or for a
  duration that is not a positive, finite number of at most ``MAX_TIMER_SECONDS``.

Not covered: one long call into native code delays the interrupt until it returns. The CPU or wall
limit then ends the worker and the answer is lost.
"""

from __future__ import annotations

import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from enum import Enum
from types import FrameType
from typing import Any, Callable

try:
    import resource
except ImportError:  # not POSIX: workers refuse to run there anyway
    resource = None  # type: ignore[assignment]

MAX_SECONDS = 2.0       # most time given to optional work
MIN_SECONDS = 0.25      # less than this is not worth starting
RESERVE_SECONDS = 1.0   # always left for serialization and clean-up
TICK_SECONDS = 0.1
MAX_TIMER_SECONDS = 3600.0  # setitimer overflows for huge finite values
MAX_TICKS = 20

_wall_deadline: float | None = None  # set once per worker process, before its only job


class Failure(Enum):
    EXPIRED = "expired"
    MEMORY = "memory"
    ERROR = "error"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class Bounded:
    value: Any = None
    failure: Failure | None = None


class _Expired(BaseException):
    """Not an ``Exception``: library code that catches ``Exception`` must not swallow it."""


def set_wall_deadline(deadline: float) -> None:
    """``time.monotonic()`` value at which the parent will kill this worker (approximately)."""
    global _wall_deadline
    _wall_deadline = deadline


def available_seconds() -> float:
    """Budget for optional work; 0.0 if too little is left before one of the hard limits."""
    left = [MAX_SECONDS]
    if resource is not None:
        soft, _hard = resource.getrlimit(resource.RLIMIT_CPU)
        if soft != resource.RLIM_INFINITY:
            left.append(soft - time.process_time() - RESERVE_SECONDS)
    if _wall_deadline is not None:
        left.append(_wall_deadline - time.monotonic() - RESERVE_SECONDS)
    if any(map(math.isnan, left)):  # min() would depend on the order
        return 0.0
    seconds = min(left)
    return seconds if seconds >= MIN_SECONDS else 0.0


def run_bounded(function: Callable[[], Any], seconds: float) -> Bounded:
    """Run a trusted Python function for at most about ``seconds`` of wall-clock time.

    Only ``Exception``, ``MemoryError`` and the interrupt become a ``Failure``; ``SystemExit`` and
    ``KeyboardInterrupt`` propagate, after the timer and the handler are restored."""
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        return Bounded(failure=Failure.UNAVAILABLE)
    ignored = signal.getsignal(signal.SIGALRM) is signal.SIG_IGN
    if not 0 < seconds <= MAX_TIMER_SECONDS or not ignored or signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        return Bounded(failure=Failure.UNAVAILABLE)

    owner: FrameType | None = sys._getframe()
    armed = False
    ticks = 0

    def on_alarm(_signum: int, frame: FrameType | None) -> None:
        nonlocal ticks
        if not armed or (frame is not None and frame.f_code is on_alarm.__code__):
            return
        ticks += 1
        if frame is None or frame is owner or ticks > MAX_TICKS:
            return
        raise _Expired

    value, failure = None, None
    signal.signal(signal.SIGALRM, on_alarm)
    try:
        armed = True
        signal.setitimer(signal.ITIMER_REAL, seconds, TICK_SECONDS)
        try:
            value = function()
        except _Expired:
            pass
        except MemoryError:
            failure = Failure.MEMORY
        except Exception:
            failure = Failure.ERROR
    finally:
        armed = False
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        owner = None
    if ticks:
        failure = Failure.EXPIRED
    return Bounded(failure=failure) if failure is not None else Bounded(value)
