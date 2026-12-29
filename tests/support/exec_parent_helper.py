"""Test-only stand-in for a server process, used to test parent-death containment (Task 02C-3).

Run as: python -I -B tests/support/exec_parent_helper.py <absolute repo root> <marker directory> [no_lifeline]

It supervises one ``mark_and_sleep`` test job (worker + forked descendant, both sleeping for a
bounded time) and blocks; the test then SIGKILLs this process and checks that the worker group
dies. With ``no_lifeline`` (negative control) the worker gets no lifeline fd.
"""

import sys

root, marker_dir = sys.argv[1], sys.argv[2]
use_lifeline = len(sys.argv) < 4 or sys.argv[3] != "no_lifeline"
sys.path.append(root)

from mathbridge.execution import executor  # noqa: E402
from mathbridge.execution.protocol import ExecutionLimits  # noqa: E402

TEST_WORKER = f"{root}/tests/support/exec_test_worker.py"


def argv_for(lifeline_fd: int) -> list[str]:
    argv = [sys.executable, "-I", "-B", TEST_WORKER, root, "normal"]
    return argv + [str(lifeline_fd)] if use_lifeline else argv


executor._execute("mark_and_sleep", marker_dir, ExecutionLimits(wall_seconds=60, cpu_seconds=50), argv_for)
