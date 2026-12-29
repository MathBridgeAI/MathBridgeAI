"""Strict, versioned message protocol between the parent and a solver worker (Task 02C-1).

The parent sends one request and the worker returns one response, both as one compact UTF-8
JSON object. Only plain strings and small integers or floats travel across the process boundary:
no pickle, no eval/exec, no dynamic imports, no SymPy objects.

Request (protocol version 1), at most ``MAX_REQUEST_BYTES``:

    {"job": <job name>, "limits": {"cpu_seconds": int, "max_response_bytes": int,
     "memory_bytes": int, "wall_seconds": number}, "text": <str>, "v": 1}

Response (protocol version 1), at most ``limits.max_response_bytes`` (≤ ``MAX_RESPONSE_BYTES``):

    {"output": {<field name>: <str>, ...}, "status": "ok", "v": 1}
    {"code": <code>, "message": <str>, "status": <worker error status>, "v": 1}

Only the statuses in ``WORKER_STATUSES`` may appear on the wire. The other statuses
(timeout, CPU limit, crash, invalid response, busy) are decided by the parent and never trusted
from a worker.

Decoding checks, in this order and before anything is built: input type, byte size, framing
(exactly one JSON object, no surrounding data), strict UTF-8, nesting depth (linear scan),
then ``json.loads`` with hooks that reject duplicate keys, NaN/Infinity, non-finite or long
numbers, then lone surrogates and the exact schema. A decoded message is re-encoded before it
is returned, so anything ``decode_*`` accepts is also accepted by ``encode_*`` (same rules).

``ProtocolError`` messages are fixed strings: they never repeat payload content or internal
exception text.

Error messages crossing the boundary are untrusted. Every non-OK status except ``input_error``
has one fixed code and one fixed public message (``FIXED_ERRORS``); a worker cannot choose
them. ``input_error`` needs a code from ``INPUT_ERROR_CODES`` and a message that passes
``_check_input_message`` (bounded, one line, no control/format characters, no traceback, file or
memory-address markers). That filter is defence in depth, not a confidentiality guarantee: a
compromised worker can still put data into allowed strings (including ``output``), so the worker
itself must only map allowlisted exception classes and must have no access to secrets.

Allocation guarantees (for objects built by this module; memory already allocated by a caller,
such as a huge ``str`` passed in, is outside its control):
- Constructors check lengths before any other per-character work and never encode strings:
  ``text`` ≤ ``MAX_REQUEST_BYTES`` characters, all output keys + values together ≤
  ``MAX_RESPONSE_BYTES`` characters, at most ``MAX_OUTPUT_FIELDS + 1`` mapping items pulled.
- Encoders reject a payload whose character count alone exceeds the byte limit, then serialize
  incrementally and stop as soon as the byte limit is passed. Peak serialization memory is
  O(limit): at most the limit plus one escaped string (≤ 6 characters per input character).
- Decoders reject input larger than the limit before decoding it.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

PROTOCOL_VERSION = 1

MAX_REQUEST_BYTES = 4 * 1024
MAX_RESPONSE_BYTES = 256 * 1024
MAX_JSON_DEPTH = 2  # deepest valid message: root object + one nested object
MAX_OUTPUT_FIELDS = 16
MAX_MESSAGE_CHARS = 500
MAX_NUMBER_CHARS = 20  # longest JSON number literal accepted (no huge-int conversion work)

# ExecutionLimits bounds (provisional defaults approved for Task 02C).
MIN_WALL_SECONDS = 2.0
MAX_WALL_SECONDS = 60.0
MIN_CPU_SECONDS = 1
MAX_CPU_SECONDS = 59
CPU_HARD_GRACE_SECONDS = 1
# Measured on Linux (Stage 02C-4): SymPy cannot be imported at 96 MiB, some integrals fail at
# 128 MiB, representative operations pass at 256 and 512 MiB. Not a guarantee for every problem.
MIN_MEMORY_BYTES = 256 * 1024 * 1024
MAX_MEMORY_BYTES = 4 * 1024 * 1024 * 1024
MIN_RESPONSE_BYTES = 1024

_JOB_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,31}", re.ASCII)
_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}", re.ASCII)
_OUTPUT_KEY_RE = _JOB_NAME_RE
_JSON_SPECIAL_RE = re.compile(r'["\\\[\]{}]')
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
# Defence-in-depth markers of internal details in input-error messages (not the main control).
_INTERNAL_DETAIL_RE = re.compile(
    r"Traceback|File \"|\.pyc?\b|site-packages|\bat 0x[0-9a-fA-F]|<[A-Za-z_.]+ object"
    r"|(?:^|[\s'\"(=:,])/[\w.-]+/|\b[A-Za-z]:\\[\w.-]"
)

_REQUEST_KEYS = frozenset({"v", "job", "text", "limits"})
_LIMIT_KEYS = frozenset({"wall_seconds", "cpu_seconds", "memory_bytes", "max_response_bytes"})
_OK_KEYS = frozenset({"v", "status", "output"})
_ERROR_KEYS = frozenset({"v", "status", "code", "message"})


class ExecutionStatus(Enum):
    """Outcome of one isolated job."""

    OK = "ok"
    INPUT_ERROR = "input_error"          # controlled maths/parser error; message is user-safe
    INVALID_REQUEST = "invalid_request"  # worker rejected the request (parent bug or tampering)
    MEMORY_LIMIT = "memory_limit"        # worker caught MemoryError under its memory limit
    INTERNAL_ERROR = "internal_error"    # unexpected worker exception; details never sent
    TIMEOUT = "timeout"                  # parent: wall-clock deadline reached, worker killed
    CPU_LIMIT = "cpu_limit"              # parent: worker ended by its CPU-time signal
    CRASHED = "crashed"                  # parent: worker died without a valid response
    INVALID_RESPONSE = "invalid_response"  # parent: response failed protocol validation
    BUSY = "busy"                        # parent: concurrency limit reached, nothing started


WORKER_STATUSES = frozenset(
    {
        ExecutionStatus.OK,
        ExecutionStatus.INPUT_ERROR,
        ExecutionStatus.INVALID_REQUEST,
        ExecutionStatus.MEMORY_LIMIT,
        ExecutionStatus.INTERNAL_ERROR,
    }
)
_WIRE_STATUS = {status.value: status for status in WORKER_STATUSES}

# Every non-OK status except INPUT_ERROR: exactly one code and one public message.
FIXED_ERRORS: Mapping[ExecutionStatus, tuple[str, str]] = MappingProxyType(
    {
        ExecutionStatus.INVALID_REQUEST: ("invalid_request", "The solver could not process this request."),
        ExecutionStatus.MEMORY_LIMIT: ("memory_limit", "The computation used too much memory and was stopped."),
        ExecutionStatus.INTERNAL_ERROR: ("internal_error", "An internal error occurred while solving this problem."),
        ExecutionStatus.TIMEOUT: ("timeout", "The computation took too long and was stopped."),
        ExecutionStatus.CPU_LIMIT: ("cpu_limit", "The computation used too much processing time and was stopped."),
        ExecutionStatus.CRASHED: ("crashed", "The solver stopped unexpectedly."),
        ExecutionStatus.INVALID_RESPONSE: ("invalid_response", "The solver returned an invalid result."),
        ExecutionStatus.BUSY: ("busy", "The solver is busy. Please try again shortly."),
    }
)

# Controlled maths/parser errors whose messages are meant for the user.
INPUT_ERROR_CODES = frozenset(
    {
        "syntax_error",          # MathSyntaxError
        "ambiguous_notation",    # AmbiguousNotationError
        "limit_exceeded",        # LimitExceededError
        "undefined_expression",  # UndefinedExpressionError
        "matrix_dimension",      # MatrixDimensionError
        "unsupported_problem",   # controlled "not supported" errors
    }
)


_REASON_MESSAGES = {
    "not_bytes": "Protocol message must be bytes.",
    "too_large": "Protocol message is too large.",
    "invalid_framing": "Protocol message must be exactly one JSON object.",
    "invalid_utf8": "Protocol message is not valid UTF-8.",
    "too_deep": "Protocol message is nested too deeply.",
    "invalid_json": "Protocol message is not valid JSON.",
    "duplicate_key": "Protocol message contains a duplicate key.",
    "invalid_number": "Protocol message contains an invalid or non-finite number.",
    "invalid_unicode": "Protocol message contains an invalid Unicode character.",
    "unsupported_version": "Unsupported protocol version.",
    "invalid_schema": "Protocol message does not match the schema.",
    "invalid_status": "Protocol message has an invalid status.",
    "invalid_field": "Protocol message has an invalid field value.",
    "invalid_limits": "Invalid execution limits.",
}


class ProtocolError(ValueError):
    """A protocol message or object failed validation.

    ``reason`` is a stable machine-readable code; ``field`` names a schema field (never
    attacker-controlled text) or is None. The message is fixed per reason.
    """

    def __init__(self, reason: str, field: str | None = None) -> None:
        self.reason = reason
        self.field = field
        super().__init__(_REASON_MESSAGES[reason])


# ---------------------------------------------------------------------------
# Field validators (shared by constructors, encoders and decoders)
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return type(value) is int  # bool is rejected on purpose


def _check_str(value: Any, field: str, max_chars: int, reason: str = "invalid_field") -> str:
    """Exact ``str``, length checked first, then no lone surrogates (no encoding, no copy)."""
    if type(value) is not str:
        raise ProtocolError("invalid_schema", field)
    if len(value) > max_chars:
        raise ProtocolError(reason, field)
    if _SURROGATE_RE.search(value) is not None:  # e.g. from an escaped "\\ud800"
        raise ProtocolError("invalid_unicode", field)
    return value


def _check_name(value: Any, field: str, pattern: re.Pattern[str], max_chars: int) -> str:
    _check_str(value, field, max_chars)
    if pattern.fullmatch(value) is None:
        raise ProtocolError("invalid_field", field)
    return value


def _check_input_message(value: Any) -> str:
    _check_str(value, "message", MAX_MESSAGE_CHARS)
    if not value:
        raise ProtocolError("invalid_field", "message")
    # No control, format (bidi overrides, zero-width), unassigned or line/paragraph separators.
    if any(unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in ("Zl", "Zp") for ch in value):
        raise ProtocolError("invalid_field", "message")
    if _INTERNAL_DETAIL_RE.search(value) is not None:
        raise ProtocolError("invalid_field", "message")
    return value


def _check_max_bytes(max_bytes: Any) -> int:
    if not _is_int(max_bytes) or not MIN_RESPONSE_BYTES <= max_bytes <= MAX_RESPONSE_BYTES:
        raise ProtocolError("invalid_limits", "max_response_bytes")
    return max_bytes


# ---------------------------------------------------------------------------
# Immutable, validated value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExecutionLimits:
    """Per-job resource limits. Concurrency is deliberately NOT here (process-wide policy).

    - ``wall_seconds``: the parent's monotonic deadline for the whole job (2–60 s). It is the
      authoritative limit; the CPU limits below only add a second, kernel-enforced bound.
    - ``cpu_seconds``: RLIMIT_CPU *soft* limit (1–59 s, SIGXCPU), strictly below
      ``wall_seconds``. ``cpu_hard_seconds`` = soft + 1 s, after which the kernel sends SIGKILL.
      The hard limit may exceed ``wall_seconds``; the two are not interchangeable.
    - ``memory_bytes``: address-space limit, enforced on Linux only (macOS cannot set it).
      256 MiB is the smallest budget accepted (see ``MIN_MEMORY_BYTES``); hard problems may
      need more.
    - ``max_response_bytes``: largest encoded response the parent accepts (1 KiB–256 KiB).
    """

    wall_seconds: float = 10.0
    cpu_seconds: int = 8
    memory_bytes: int = 512 * 1024 * 1024
    max_response_bytes: int = MAX_RESPONSE_BYTES

    def __post_init__(self) -> None:
        wall = self.wall_seconds
        if type(wall) not in (int, float) or not math.isfinite(wall):
            raise ProtocolError("invalid_limits", "wall_seconds")
        wall = float(wall)
        if not MIN_WALL_SECONDS <= wall <= MAX_WALL_SECONDS:
            raise ProtocolError("invalid_limits", "wall_seconds")
        object.__setattr__(self, "wall_seconds", wall)
        if not _is_int(self.cpu_seconds) or not MIN_CPU_SECONDS <= self.cpu_seconds <= MAX_CPU_SECONDS:
            raise ProtocolError("invalid_limits", "cpu_seconds")
        if self.cpu_seconds >= wall:
            raise ProtocolError("invalid_limits", "cpu_seconds")
        if not _is_int(self.memory_bytes) or not MIN_MEMORY_BYTES <= self.memory_bytes <= MAX_MEMORY_BYTES:
            raise ProtocolError("invalid_limits", "memory_bytes")
        _check_max_bytes(self.max_response_bytes)

    @property
    def cpu_hard_seconds(self) -> int:
        return self.cpu_seconds + CPU_HARD_GRACE_SECONDS


DEFAULT_EXECUTION_LIMITS = ExecutionLimits()


@dataclass(frozen=True)
class ExecutionRequest:
    """One job request. ``job`` is a name looked up in a fixed worker registry, never imported."""

    job: str
    text: str
    limits: ExecutionLimits = DEFAULT_EXECUTION_LIMITS

    def __post_init__(self) -> None:
        _check_name(self.job, "job", _JOB_NAME_RE, 32)
        _check_str(self.text, "text", MAX_REQUEST_BYTES, reason="too_large")
        if type(self.limits) is not ExecutionLimits:
            raise ProtocolError("invalid_schema", "limits")


_EMPTY_OUTPUT: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of one job.

    OK results carry ``output`` (string fields only) and no code/message. Statuses in
    ``FIXED_ERRORS`` carry exactly their fixed code and message (pass neither to get them).
    INPUT_ERROR needs a code from ``INPUT_ERROR_CODES`` and a message passing the input-message
    policy. ``output`` may be any ``Mapping``; at most ``MAX_OUTPUT_FIELDS + 1`` items are pulled
    from it and they are copied into a read-only mapping, so later changes to the caller's
    mapping cannot affect the result.
    """

    status: ExecutionStatus
    output: Mapping[str, str] | None = None
    code: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not ExecutionStatus:
            raise ProtocolError("invalid_status", "status")
        raw = _EMPTY_OUTPUT if self.output is None else self.output
        if not isinstance(raw, Mapping):
            raise ProtocolError("invalid_schema", "output")
        copied: dict[str, str] = {}
        budget = MAX_RESPONSE_BYTES  # characters for all keys + values together
        for count, item in enumerate(itertools.islice(iter(raw.items()), MAX_OUTPUT_FIELDS + 1), 1):
            if count > MAX_OUTPUT_FIELDS or type(item) is not tuple or len(item) != 2:
                raise ProtocolError("invalid_field", "output")
            key, value = item
            _check_name(key, "output", _OUTPUT_KEY_RE, 32)
            budget -= len(key)
            if budget < 0:
                raise ProtocolError("too_large", "output")
            _check_str(value, "output", budget, reason="too_large")
            budget -= len(value)
            if key in copied:
                raise ProtocolError("invalid_field", "output")
            copied[key] = value
        object.__setattr__(self, "output", MappingProxyType(copied))

        status = self.status
        if status is ExecutionStatus.OK:
            if self.code is not None or self.message is not None:
                raise ProtocolError("invalid_schema", "code")
            return
        if copied:
            raise ProtocolError("invalid_schema", "output")
        if status in FIXED_ERRORS:
            fixed_code, fixed_message = FIXED_ERRORS[status]
            if self.code is None and self.message is None:
                object.__setattr__(self, "code", fixed_code)
                object.__setattr__(self, "message", fixed_message)
            elif type(self.code) is not str or self.code != fixed_code:
                raise ProtocolError("invalid_field", "code")
            elif type(self.message) is not str or self.message != fixed_message:
                raise ProtocolError("invalid_field", "message")
            return
        _check_name(self.code, "code", _CODE_RE, 64)
        if self.code not in INPUT_ERROR_CODES:
            raise ProtocolError("invalid_field", "code")
        _check_input_message(self.message)


# ---------------------------------------------------------------------------
# Low-level JSON handling
# ---------------------------------------------------------------------------


class _DuplicateKey(Exception):
    pass


class _BadNumber(Exception):
    pass


def _pairs_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey
        result[key] = value
    return result


def _reject_constant(_name: str) -> Any:
    raise _BadNumber


def _parse_int(text: str) -> int:
    if len(text) > MAX_NUMBER_CHARS:
        raise _BadNumber
    return int(text)


def _parse_float(text: str) -> float:
    if len(text) > MAX_NUMBER_CHARS:
        raise _BadNumber
    value = float(text)
    if not math.isfinite(value):  # e.g. 1e999
        raise _BadNumber
    return value


def _check_depth(text: str) -> None:
    """Linear scan of bracket nesting outside strings, before any recursive parsing.

    Keeps a stack of open brackets (never deeper than MAX_JSON_DEPTH): a closing bracket with
    nothing open (underflow) or of the wrong kind, an unterminated string or unclosed brackets
    are rejected at once, so mismatched delimiters cannot reset the depth count.
    """
    stack: list[str] = []
    in_string = False
    skip = -1
    for match in _JSON_SPECIAL_RE.finditer(text):
        pos = match.start()
        if pos == skip:
            continue
        char = match.group()
        if in_string:
            if char == "\\":
                skip = pos + 1
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            if len(stack) >= MAX_JSON_DEPTH:
                raise ProtocolError("too_deep")
            stack.append(char)
        elif char in "]}":
            if not stack or stack.pop() != ("[" if char == "]" else "{"):
                raise ProtocolError("invalid_json")
    if in_string or stack:
        raise ProtocolError("invalid_json")


def _load(data: Any, max_bytes: int) -> dict[str, Any]:
    if type(data) is not bytes:
        raise ProtocolError("not_bytes")
    if len(data) > max_bytes:
        raise ProtocolError("too_large")
    if not data.startswith(b"{") or not data.endswith(b"}"):
        raise ProtocolError("invalid_framing")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise ProtocolError("invalid_utf8") from None
    _check_depth(text)
    try:
        value = json.loads(
            text,
            object_pairs_hook=_pairs_without_duplicates,
            parse_constant=_reject_constant,
            parse_int=_parse_int,
            parse_float=_parse_float,
        )
    except _DuplicateKey:
        raise ProtocolError("duplicate_key") from None
    except _BadNumber:
        raise ProtocolError("invalid_number") from None
    except (ValueError, RecursionError):  # JSONDecodeError, trailing data, extra documents
        raise ProtocolError("invalid_json") from None
    if type(value) is not dict:
        raise ProtocolError("invalid_framing")
    return value


_ENCODER = json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _dump(obj: dict[str, Any], max_bytes: int, string_chars: int) -> bytes:
    """Serialize with bounded intermediate memory.

    ``string_chars`` is the total length of every string in ``obj``: each character needs at
    least one byte, so a larger total is rejected before serializing. Otherwise chunks are
    encoded one at a time and serialization stops as soon as the byte limit is passed (JSON
    escaping can grow a character to 6 bytes, e.g. NUL → \\u0000).
    """
    if string_chars > max_bytes:
        raise ProtocolError("too_large")
    chunks: list[bytes] = []
    size = 0
    for chunk in _ENCODER.iterencode(obj):
        if len(chunk) > max_bytes - size:  # each character is at least one byte
            raise ProtocolError("too_large")
        data = chunk.encode("utf-8")
        size += len(data)
        if size > max_bytes:
            raise ProtocolError("too_large")
        chunks.append(data)
    return b"".join(chunks)


def _check_keys(obj: dict[str, Any], expected: frozenset[str], field: str | None = None) -> None:
    if obj.keys() != expected:
        raise ProtocolError("invalid_schema", field)


def _check_version(obj: dict[str, Any]) -> None:
    version = obj.get("v")
    if not _is_int(version) or version != PROTOCOL_VERSION:
        raise ProtocolError("unsupported_version", "v")


# ---------------------------------------------------------------------------
# Public encode / decode
# ---------------------------------------------------------------------------


def encode_request(request: ExecutionRequest) -> bytes:
    if type(request) is not ExecutionRequest:
        raise ProtocolError("invalid_schema")
    limits = request.limits
    return _dump(
        {
            "v": PROTOCOL_VERSION,
            "job": request.job,
            "text": request.text,
            "limits": {
                "wall_seconds": limits.wall_seconds,
                "cpu_seconds": limits.cpu_seconds,
                "memory_bytes": limits.memory_bytes,
                "max_response_bytes": limits.max_response_bytes,
            },
        },
        MAX_REQUEST_BYTES,
        len(request.job) + len(request.text),
    )


def decode_request(data: bytes) -> ExecutionRequest:
    obj = _load(data, MAX_REQUEST_BYTES)
    if "v" in obj:
        _check_version(obj)
    _check_keys(obj, _REQUEST_KEYS)
    limits_obj = obj["limits"]
    if type(limits_obj) is not dict:
        raise ProtocolError("invalid_schema", "limits")
    _check_keys(limits_obj, _LIMIT_KEYS, "limits")
    request = ExecutionRequest(
        job=obj["job"],
        text=obj["text"],
        limits=ExecutionLimits(**limits_obj),
    )
    encode_request(request)  # same size rules as the encoder
    return request


def encode_response(result: ExecutionResult, max_bytes: int = MAX_RESPONSE_BYTES) -> bytes:
    _check_max_bytes(max_bytes)
    if type(result) is not ExecutionResult:
        raise ProtocolError("invalid_schema")
    if result.status not in WORKER_STATUSES:
        raise ProtocolError("invalid_status", "status")
    if result.status is ExecutionStatus.OK:
        output = dict(result.output)
        obj = {"v": PROTOCOL_VERSION, "status": result.status.value, "output": output}
        chars = sum(len(key) + len(value) for key, value in output.items())
    else:
        obj = {
            "v": PROTOCOL_VERSION,
            "status": result.status.value,
            "code": result.code,
            "message": result.message,
        }
        chars = len(result.code) + len(result.message)
    return _dump(obj, max_bytes, chars)


def decode_response(data: bytes, max_bytes: int = MAX_RESPONSE_BYTES) -> ExecutionResult:
    _check_max_bytes(max_bytes)
    obj = _load(data, max_bytes)
    if "v" in obj:
        _check_version(obj)
    raw_status = obj.get("status")
    if type(raw_status) is not str or raw_status not in _WIRE_STATUS:
        raise ProtocolError("invalid_status", "status")
    status = _WIRE_STATUS[raw_status]
    if status is ExecutionStatus.OK:
        _check_keys(obj, _OK_KEYS)
        if type(obj["output"]) is not dict:
            raise ProtocolError("invalid_schema", "output")
        result = ExecutionResult(status, output=obj["output"])
    else:
        _check_keys(obj, _ERROR_KEYS)
        result = ExecutionResult(status, code=obj["code"], message=obj["message"])
    encode_response(result, max_bytes)  # same size rules as the encoder
    return result
