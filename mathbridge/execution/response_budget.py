"""Size limit of the only response of this worker process. Standard library only.

The worker sets it from the request before the job runs, so that a job can shorten optional parts or
refuse an answer itself instead of failing when the response is encoded.
"""

from __future__ import annotations

from mathbridge.execution.protocol import MAX_RESPONSE_BYTES

_max_bytes = MAX_RESPONSE_BYTES


def set_max_bytes(limit: int) -> None:
    global _max_bytes
    _max_bytes = limit


def max_bytes() -> int:
    return _max_bytes
