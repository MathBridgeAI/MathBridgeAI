"""Tests for the strict parent/worker execution protocol (Task 02C-1).

Payloads are written by hand as bytes (not produced by the encoder) so expected results are
independent of the code under test.
"""

import dataclasses
import enum
import itertools
import json
import tracemalloc
from collections.abc import Mapping

import pytest

from mathbridge.execution.protocol import (
    DEFAULT_EXECUTION_LIMITS,
    FIXED_ERRORS,
    INPUT_ERROR_CODES,
    MAX_OUTPUT_FIELDS,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    WORKER_STATUSES,
    ExecutionLimits,
    ExecutionRequest,
    ExecutionResult,
    ExecutionStatus,
    ProtocolError,
    decode_request,
    decode_response,
    encode_request,
    encode_response,
)

S = ExecutionStatus
LIMITS_JSON = (
    b'{"cpu_seconds":8,"max_response_bytes":262144,"memory_bytes":536870912,"wall_seconds":10.0}'
)
PARENT_ONLY = [S.TIMEOUT, S.CPU_LIMIT, S.CRASHED, S.INVALID_RESPONSE, S.BUSY]
# Public messages, written out independently of the module (the expected contract).
EXPECTED_FIXED = {
    S.INVALID_REQUEST: ("invalid_request", "The solver could not process this request."),
    S.MEMORY_LIMIT: ("memory_limit", "The computation used too much memory and was stopped."),
    S.INTERNAL_ERROR: ("internal_error", "An internal error occurred while solving this problem."),
    S.TIMEOUT: ("timeout", "The computation took too long and was stopped."),
    S.CPU_LIMIT: ("cpu_limit", "The computation used too much processing time and was stopped."),
    S.CRASHED: ("crashed", "The solver stopped unexpectedly."),
    S.INVALID_RESPONSE: ("invalid_response", "The solver returned an invalid result."),
    S.BUSY: ("busy", "The solver is busy. Please try again shortly."),
}


def request_bytes(text: bytes = b"x+1", job: bytes = b"solve", limits: bytes = LIMITS_JSON) -> bytes:
    return b'{"job":"' + job + b'","limits":' + limits + b',"text":"' + text + b'","v":1}'


def reason_of(func, *args, **kwargs) -> str:
    with pytest.raises(ProtocolError) as err:
        func(*args, **kwargs)
    return err.value.reason


# ---------------------------------------------------------------------------
# Defaults, round trips, canonical form
# ---------------------------------------------------------------------------


def test_defaults_match_approved_decisions() -> None:
    limits = DEFAULT_EXECUTION_LIMITS
    assert (limits.wall_seconds, limits.cpu_seconds, limits.cpu_hard_seconds) == (10.0, 8, 9)
    assert limits.memory_bytes == 512 * 1024 * 1024
    assert limits.max_response_bytes == MAX_RESPONSE_BYTES == 256 * 1024
    assert MAX_REQUEST_BYTES == 4 * 1024
    assert not hasattr(limits, "max_concurrency")  # concurrency is a process-wide policy


def test_request_canonical_bytes_and_round_trip() -> None:
    request = ExecutionRequest(job="solve", text="x+1")
    assert encode_request(request) == request_bytes()
    assert decode_request(request_bytes()) == request


def test_request_round_trip_preserves_unicode_and_escapes() -> None:
    text = 'é€😀 "quoted" \\ back\nslash\t\x00 [{'
    request = ExecutionRequest(job="solve_text", text=text, limits=ExecutionLimits(5, 2, 2**28, 4096))
    decoded = decode_request(encode_request(request))
    assert decoded == request and decoded.text == text
    assert decoded.limits.wall_seconds == 5.0 and type(decoded.limits.wall_seconds) is float


@pytest.mark.parametrize("code", sorted(INPUT_ERROR_CODES))
def test_input_error_round_trip(code: str) -> None:
    raw = b'{"code":"' + code.encode() + b'","message":"Division by zero.","status":"input_error","v":1}'
    result = decode_response(raw)
    assert (result.status, result.code, result.message, dict(result.output)) == (
        S.INPUT_ERROR, code, "Division by zero.", {}
    )
    assert encode_response(result) == raw


def test_fixed_error_policy_covers_every_other_status() -> None:
    assert dict(FIXED_ERRORS) == EXPECTED_FIXED
    assert set(FIXED_ERRORS) == set(ExecutionStatus) - {S.OK, S.INPUT_ERROR}


@pytest.mark.parametrize("status", [S.INVALID_REQUEST, S.MEMORY_LIMIT, S.INTERNAL_ERROR])
def test_fixed_worker_error_round_trip(status: ExecutionStatus) -> None:
    code, message = EXPECTED_FIXED[status]
    raw = json.dumps(
        {"code": code, "message": message, "status": status.value, "v": 1}, separators=(",", ":")
    ).encode()
    result = decode_response(raw)
    assert (result.code, result.message) == (code, message)
    assert result == ExecutionResult(status)  # fixed code/message filled in
    assert encode_response(result) == raw


def test_ok_round_trip() -> None:
    raw = '{"output":{"answer":"x = 2","steps":"1. Subtract 2\\n2. Done ∫"},"status":"ok","v":1}'.encode()
    result = decode_response(raw)
    assert result.status is S.OK and result.code is None and result.message is None
    assert dict(result.output) == {"answer": "x = 2", "steps": "1. Subtract 2\n2. Done ∫"}
    assert encode_response(result) == raw
    assert decode_response(b'{"output":{},"status":"ok","v":1}').output == {}


def test_every_status_is_covered() -> None:
    assert WORKER_STATUSES | set(PARENT_ONLY) == set(ExecutionStatus)
    assert WORKER_STATUSES.isdisjoint(PARENT_ONLY)


@pytest.mark.parametrize("status", PARENT_ONLY)
def test_parent_only_statuses_never_travel_on_the_wire(status: ExecutionStatus) -> None:
    result = ExecutionResult(status)
    assert (result.code, result.message) == EXPECTED_FIXED[status]
    assert reason_of(encode_response, result) == "invalid_status"
    code, message = EXPECTED_FIXED[status]
    raw = json.dumps({"code": code, "message": message, "status": status.value, "v": 1}).encode()
    assert reason_of(decode_response, raw) == "invalid_status"


# ---------------------------------------------------------------------------
# Version, status, schema
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("version", [b"2", b"0", b"true", b'"1"', b"1.0", b"null", b"-1"])
def test_invalid_version(version: bytes) -> None:
    assert reason_of(decode_request, request_bytes()[:-2] + version + b"}") == "unsupported_version"
    raw = b'{"output":{},"status":"ok","v":' + version + b"}"
    assert reason_of(decode_response, raw) == "unsupported_version"


def test_missing_version() -> None:
    assert reason_of(decode_request, request_bytes()[: -len(b',"v":1}')] + b"}") == "invalid_schema"
    assert reason_of(decode_response, b'{"output":{},"status":"ok"}') == "invalid_schema"


@pytest.mark.parametrize("status", [b'"OK"', b'"timeout"', b'"unknown"', b"1", b"null", b"true", b'["ok"]'])
def test_invalid_status(status: bytes) -> None:
    assert reason_of(decode_response, b'{"output":{},"status":' + status + b',"v":1}') == "invalid_status"


def test_missing_status() -> None:
    assert reason_of(decode_response, b'{"output":{},"v":1}') == "invalid_status"


@pytest.mark.parametrize(
    "raw",
    [
        b'{"limits":' + LIMITS_JSON + b',"text":"x","v":1}',             # missing job
        b'{"job":"solve","limits":' + LIMITS_JSON + b',"v":1}',          # missing text
        b'{"job":"solve","text":"x","v":1}',                             # missing limits
        request_bytes()[:-1] + b',"extra":1}',                           # unexpected key
        request_bytes(limits=LIMITS_JSON[:-1] + b',"max_concurrency":9}'),  # unexpected nested key
        request_bytes(limits=b'{"cpu_seconds":8,"memory_bytes":536870912,"wall_seconds":10.0}'),
    ],
)
def test_request_missing_or_unexpected_fields(raw: bytes) -> None:
    assert reason_of(decode_request, raw) == "invalid_schema"


@pytest.mark.parametrize(
    "raw",
    [
        b'{"code":"c","output":{},"status":"ok","v":1}',
        b'{"status":"ok","v":1}',
        b'{"code":"c","message":"m","output":{},"status":"input_error","v":1}',
        b'{"message":"m","status":"input_error","v":1}',
        b'{"code":"c","status":"internal_error","v":1}',
    ],
)
def test_status_specific_schema_mismatch(raw: bytes) -> None:
    assert reason_of(decode_response, raw) == "invalid_schema"


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (request_bytes(job=b'"+b"'), "invalid_json"),
        (b'{"job":1,"limits":' + LIMITS_JSON + b',"text":"x","v":1}', "invalid_schema"),
        (b'{"job":"solve","limits":' + LIMITS_JSON + b',"text":null,"v":1}', "invalid_schema"),
        (b'{"job":"solve","limits":[],"text":"x","v":1}', "invalid_schema"),
        (request_bytes(job=b"Solve"), "invalid_field"),
        (request_bytes(job=b"../os"), "invalid_field"),
        (request_bytes(job=b"solve\\n"), "invalid_field"),
        (request_bytes(job=b"a" * 33), "invalid_field"),
        (request_bytes(job=b""), "invalid_field"),
    ],
)
def test_request_field_types_and_job_names(raw: bytes, reason: str) -> None:
    assert reason_of(decode_request, raw) == reason


@pytest.mark.parametrize(
    "output",
    [b'{"answer":1}', b'{"answer":null}', b'{"answer":true}', b'{"Answer":"x"}', b'{"":"x"}', b'[]', b'"x"'],
)
def test_ok_output_must_be_bounded_string_fields(output: bytes) -> None:
    assert reason_of(decode_response, b'{"output":' + output + b',"status":"ok","v":1}') in {
        "invalid_schema", "invalid_field"
    }


def test_output_field_count_bound() -> None:
    fields = {f"f{i}": "v" for i in range(MAX_OUTPUT_FIELDS)}
    assert len(ExecutionResult(S.OK, output=fields).output) == MAX_OUTPUT_FIELDS
    fields["extra"] = "v"
    raw = b'{"output":' + json.dumps(fields).encode() + b',"status":"ok","v":1}'
    assert reason_of(decode_response, raw) == "invalid_field"


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("Bad", "m"), ("1bad", "m"), ("x" * 65, "m"), ("ok\n", "m"), (None, "m"), (1, "m"),
        ("unknown_code", "m"), ("internal_error", "m"), ("timeout", "m"),
        ("syntax_error", ""), ("syntax_error", "m" * 501), ("syntax_error", "line\nbreak"),
        ("syntax_error", "bidi\u202eoverride"), ("syntax_error", "zero\u200bwidth"),
        ("syntax_error", "sep\u2028x"), ("syntax_error", None), ("syntax_error", 1),
    ],
)
def test_error_code_and_message_validation(code, message) -> None:
    with pytest.raises(ProtocolError):
        ExecutionResult(S.INPUT_ERROR, code=code, message=message)
    raw = json.dumps({"code": code, "message": message, "status": "input_error", "v": 1})
    with pytest.raises(ProtocolError):
        decode_response(raw.encode())


def test_result_status_specific_construction() -> None:
    assert ExecutionResult(S.INPUT_ERROR, code="syntax_error", message="m" * 500).message == "m" * 500
    with pytest.raises(ProtocolError):
        ExecutionResult(S.OK, code="c")
    with pytest.raises(ProtocolError):
        ExecutionResult(S.OK, message="m")
    with pytest.raises(ProtocolError):
        ExecutionResult(S.INTERNAL_ERROR, output={"a": "b"}, code="c", message="m")
    with pytest.raises(ProtocolError):
        ExecutionResult("ok")  # type: ignore[arg-type]
    with pytest.raises(ProtocolError):
        ExecutionResult(S.INPUT_ERROR, code="syntax_error", message=b"m")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Duplicate keys, malformed JSON, UTF-8, Unicode, numbers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("func", "raw"),
    [
        (decode_request, request_bytes()[:-1] + b',"v":1}'),
        (decode_request, request_bytes()[:-1] + b',"j\\u006fb":"solve"}'),  # same key, escaped
        (decode_request, request_bytes(limits=LIMITS_JSON[:-1] + b',"cpu_seconds":8}')),
        (decode_response, b'{"output":{"a":"1","a":"2"},"status":"ok","v":1}'),
        (decode_response, b'{"output":{},"status":"ok","status":"ok","v":1}'),
    ],
)
def test_duplicate_keys_rejected_at_every_level(func, raw: bytes) -> None:
    assert reason_of(func, raw) == "duplicate_key"


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (b"", "invalid_framing"),
        (b"[1]", "invalid_framing"),
        (b'"x"', "invalid_framing"),
        (b" " + request_bytes(), "invalid_framing"),
        (request_bytes() + b"\n", "invalid_framing"),
        (b"\xef\xbb\xbf" + request_bytes(), "invalid_framing"),  # BOM
        (request_bytes()[:-1] + b",}", "invalid_json"),          # trailing comma
        (request_bytes() + request_bytes(), "invalid_json"),     # two documents
        (b"{'job':'solve'}", "invalid_json"),
        (b'{"job":"solve" /* c */}', "invalid_json"),
        (b'{"text":"unterminated}', "invalid_json"),
        (b'{"text":"raw\x01control"}', "invalid_json"),
    ],
)
def test_malformed_json_and_framing(raw: bytes, reason: str) -> None:
    assert reason_of(decode_request, raw) == reason


@pytest.mark.parametrize(
    "bad",
    [b"\xff", b"\xc0\xaf", b"\xe2\x82", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\x80"],
    ids=["invalid-byte", "overlong", "truncated", "encoded-surrogate", "above-max", "lone-continuation"],
)
def test_malformed_utf8(bad: bytes) -> None:
    assert reason_of(decode_request, request_bytes(text=b"x" + bad)) == "invalid_utf8"


@pytest.mark.parametrize("escape", [b"\\ud800", b"\\udfff", b"\\ude00\\ud83d", b"\\ud83dx"])
def test_escaped_lone_surrogates_rejected(escape: bytes) -> None:
    assert reason_of(decode_request, request_bytes(text=escape)) == "invalid_unicode"
    raw = b'{"output":{"a":"' + escape + b'"},"status":"ok","v":1}'
    assert reason_of(decode_response, raw) == "invalid_unicode"
    with pytest.raises(ProtocolError):
        ExecutionRequest(job="solve", text=json.loads(b'"' + escape + b'"'))


def test_escaped_surrogate_pair_is_valid() -> None:
    assert decode_request(request_bytes(text=b"\\ud83d\\ude00")).text == "\U0001f600"


@pytest.mark.parametrize("value", [b"NaN", b"Infinity", b"-Infinity", b"1e999", b"-1e999", b"1" * 21])
def test_non_finite_and_long_numbers(value: bytes) -> None:
    for key in (b'"wall_seconds":10.0', b'"memory_bytes":536870912'):
        name = key.split(b":")[0]
        raw = request_bytes(limits=LIMITS_JSON.replace(key, name + b":" + value))
        assert reason_of(decode_request, raw) == "invalid_number"


# ---------------------------------------------------------------------------
# Sizes and nesting
# ---------------------------------------------------------------------------


def _request_of_size(size: int, filler: str) -> bytes:
    overhead = len(request_bytes(text=b""))
    filler_bytes = filler.encode()
    count, rest = divmod(size - overhead, len(filler_bytes))
    return request_bytes(text=filler_bytes * count + b"a" * rest)


@pytest.mark.parametrize("filler", ["a", "é", "€", "😀"])
def test_request_exact_byte_boundary_with_multibyte(filler: str) -> None:
    at_limit = _request_of_size(MAX_REQUEST_BYTES, filler)
    assert len(at_limit) == MAX_REQUEST_BYTES
    request = decode_request(at_limit)
    assert encode_request(request) == at_limit
    over = at_limit[:-len(b'","v":1}')] + b'a","v":1}'
    assert len(over) == MAX_REQUEST_BYTES + 1
    assert reason_of(decode_request, over) == "too_large"
    assert reason_of(encode_request, ExecutionRequest("solve", request.text + "a")) == "too_large"


def test_multibyte_character_crossing_the_limit() -> None:
    under = _request_of_size(MAX_REQUEST_BYTES - 1, "a")
    crossing = under[:-len(b'","v":1}')] + "é".encode() + b'","v":1}'
    assert len(crossing) == MAX_REQUEST_BYTES + 1
    assert reason_of(decode_request, crossing) == "too_large"


def test_oversize_rejected_before_decoding() -> None:
    garbage = b"{" + b"\xff" * MAX_REQUEST_BYTES + b"}"
    assert reason_of(decode_request, garbage) == "too_large"
    garbage = b"{" + b"[" * MAX_RESPONSE_BYTES + b"}"
    assert reason_of(decode_response, garbage) == "too_large"


def test_response_size_bound_is_configurable_but_capped() -> None:
    value = "€" * 328 + "a"  # 39 bytes of framing + 985 bytes of text = 1024
    raw = b'{"output":{"a":"' + value.encode() + b'"},"status":"ok","v":1}'
    assert len(raw) == 1024
    assert decode_response(raw, max_bytes=1024).output["a"] == value
    longer = raw.replace(b'"},', b'a"},')
    assert reason_of(decode_response, longer, max_bytes=1024) == "too_large"
    assert reason_of(encode_response, ExecutionResult(S.OK, output={"a": value + "a"}), 1024) == "too_large"
    for bad in (0, 1023, MAX_RESPONSE_BYTES + 1, True, 2048.0):
        assert reason_of(decode_response, raw, max_bytes=bad) == "invalid_limits"
        assert reason_of(encode_response, ExecutionResult(S.OK), bad) == "invalid_limits"


def test_decode_rejects_what_encode_would_reject() -> None:
    # An integer wall time ("10") decodes to 10.0, which re-encodes 2 bytes longer.
    at_limit = _request_of_size(MAX_REQUEST_BYTES, "a").replace(b'"wall_seconds":10.0', b'"wall_seconds":10')
    at_limit = at_limit.replace(b'","v":1}', b'aa","v":1}')
    assert len(at_limit) == MAX_REQUEST_BYTES
    assert reason_of(decode_request, at_limit) == "too_large"


@pytest.mark.parametrize(
    ("func", "raw"),
    [
        (decode_request, request_bytes(limits=LIMITS_JSON[:-1] + b',"x":{}}')),
        (decode_request, request_bytes(limits=b"[[1]]")),
        (decode_response, b'{"output":{"a":["x"]},"status":"ok","v":1}'),
        (decode_response, b'{"output":' + b"[" * 100_000 + b"]" * 100_000 + b',"status":"ok","v":1}'),
        (decode_response, b'{"a":' + b"{" * 120_000 + b"}"),  # unbalanced, deep
    ],
)
def test_nesting_bounded_before_parsing(func, raw: bytes) -> None:
    assert reason_of(func, raw) == "too_deep"


def test_brackets_and_escaped_quotes_inside_strings_do_not_count() -> None:
    text = b'[[[{{{\\"[[[\\\\\\"{{{'
    assert decode_request(request_bytes(text=text)).text == '[[[{{{"[[[\\"{{{'


def test_adversarial_escape_heavy_payload_is_handled() -> None:
    # Many escaped quotes in an unterminated string: must be rejected, not loop quadratically.
    raw = b'{"output":{"a":"' + b'\\"' * (MAX_RESPONSE_BYTES // 2 - 20) + b"}"
    assert len(raw) <= MAX_RESPONSE_BYTES
    assert reason_of(decode_response, raw) == "invalid_json"


@pytest.mark.parametrize("data", ["{}", bytearray(b"{}"), memoryview(b"{}"), None])
def test_non_bytes_input_rejected(data) -> None:
    assert reason_of(decode_request, data) == "not_bytes"
    assert reason_of(decode_response, data) == "not_bytes"


# ---------------------------------------------------------------------------
# Limits validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"wall_seconds": 0}, "wall_seconds"),
        ({"wall_seconds": 1.99, "cpu_seconds": 1}, "wall_seconds"),
        ({"cpu_seconds": 59, "wall_seconds": 59}, "cpu_seconds"),
        ({"cpu_seconds": 60, "wall_seconds": 60}, "cpu_seconds"),
        ({"wall_seconds": -1.0}, "wall_seconds"),
        ({"wall_seconds": 60.5}, "wall_seconds"),
        ({"wall_seconds": float("nan")}, "wall_seconds"),
        ({"wall_seconds": float("inf")}, "wall_seconds"),
        ({"wall_seconds": True}, "wall_seconds"),
        ({"wall_seconds": "10"}, "wall_seconds"),
        ({"cpu_seconds": 0}, "cpu_seconds"),
        ({"cpu_seconds": 8.0}, "cpu_seconds"),
        ({"cpu_seconds": True}, "cpu_seconds"),
        ({"cpu_seconds": 10}, "cpu_seconds"),  # not below wall_seconds=10
        ({"cpu_seconds": 61, "wall_seconds": 60}, "cpu_seconds"),
        ({"memory_bytes": 64 * 2**20}, "memory_bytes"),  # the former floor: SymPy cannot start
        ({"memory_bytes": 256 * 2**20 - 1}, "memory_bytes"),
        ({"memory_bytes": 4 * 2**30 + 1}, "memory_bytes"),
        ({"memory_bytes": 512.0 * 2**20}, "memory_bytes"),
        ({"max_response_bytes": 1023}, "max_response_bytes"),
        ({"max_response_bytes": MAX_RESPONSE_BYTES + 1}, "max_response_bytes"),
        ({"max_response_bytes": False}, "max_response_bytes"),
    ],
)
def test_invalid_limits(kwargs: dict, field: str) -> None:
    with pytest.raises(ProtocolError) as err:
        ExecutionLimits(**kwargs)
    assert (err.value.reason, err.value.field) == ("invalid_limits", field)


def test_limit_boundaries_accepted() -> None:
    low = ExecutionLimits(wall_seconds=2, cpu_seconds=1, memory_bytes=256 * 2**20, max_response_bytes=1024)
    high = ExecutionLimits(wall_seconds=60, cpu_seconds=59, memory_bytes=4 * 2**30, max_response_bytes=MAX_RESPONSE_BYTES)
    assert (low.wall_seconds, low.cpu_hard_seconds) == (2.0, 2)
    assert (high.wall_seconds, high.cpu_hard_seconds) == (60.0, 60)
    # The CPU hard limit may exceed the wall deadline: they are separate controls.
    assert ExecutionLimits(wall_seconds=8.5, cpu_seconds=8).cpu_hard_seconds == 9


@pytest.mark.parametrize("value", [b"true", b'"8"', b"8.0", b"0", b"-8"])
def test_invalid_limits_on_the_wire(value: bytes) -> None:
    raw = request_bytes(limits=LIMITS_JSON.replace(b'"cpu_seconds":8', b'"cpu_seconds":' + value))
    assert reason_of(decode_request, raw) == "invalid_limits"


# ---------------------------------------------------------------------------
# Immutability and safe errors
# ---------------------------------------------------------------------------


def test_objects_are_immutable_and_defensively_copied() -> None:
    source = {"answer": "x = 2"}
    result = ExecutionResult(S.OK, output=source)
    source["answer"] = "tampered"
    source["extra"] = "added"
    assert dict(result.output) == {"answer": "x = 2"}
    with pytest.raises(TypeError):
        result.output["answer"] = "tampered"  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.status = S.INTERNAL_ERROR  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_EXECUTION_LIMITS.cpu_seconds = 60  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ExecutionRequest("solve", "x").text = "y"  # type: ignore[misc]
    decoded = decode_response(b'{"output":{"a":"1"},"status":"ok","v":1}')
    with pytest.raises(TypeError):
        decoded.output["a"] = "2"  # type: ignore[index]


def test_output_value_subclasses_rejected() -> None:
    class Sneaky(str):
        pass

    with pytest.raises(ProtocolError):
        ExecutionResult(S.OK, output={"a": Sneaky("x")})
    with pytest.raises(ProtocolError):
        ExecutionResult(S.OK, output={Sneaky("a"): "x"})


def test_error_messages_are_fixed_and_leak_nothing() -> None:
    secret = b"SECRET_TOKEN_/etc/passwd"
    payloads = [
        request_bytes(text=secret + b"\\ud800"),
        request_bytes(job=secret),
        request_bytes()[:-1] + b',"' + secret + b'":1}',
        b'{"' + secret + b'":' + secret + b"}",
        request_bytes(text=secret + b"\xff"),
    ]
    for raw in payloads:
        with pytest.raises(ProtocolError) as err:
            decode_request(raw)
        assert b"SECRET" not in str(err.value).encode()
        assert err.value.field in {None, "job", "text", "v", "limits"}
        assert err.value.__suppress_context__ or err.value.__context__ is None
        assert len(str(err.value)) < 80


# ---------------------------------------------------------------------------
# Review remediation (02C-1): allocation bounds, error policy, limits, depth scanner
# ---------------------------------------------------------------------------


def test_oversized_text_rejected_before_any_per_character_work() -> None:
    # Length is checked first: the trailing lone surrogate is never reached.
    huge = "\x00" * 2_000_000 + "\ud800"
    tracemalloc.start()
    try:
        with pytest.raises(ProtocolError) as err:
            ExecutionRequest("solve", huge)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert (err.value.reason, err.value.field) == ("too_large", "text")
    assert peak < 256 * 1024  # secondary check; the reason/field above is the main assertion


def test_escaping_expansion_counted_at_exact_byte_boundary() -> None:
    room = MAX_REQUEST_BYTES - len(request_bytes(text=b""))
    nuls, pad = divmod(room, 6)  # NUL is escaped as \u0000 (6 bytes)
    text = "\x00" * nuls + "a" * pad
    expected = request_bytes(text=b"\\u0000" * nuls + b"a" * pad)
    assert len(expected) == MAX_REQUEST_BYTES
    assert encode_request(ExecutionRequest("solve", text)) == expected
    assert decode_request(expected).text == text
    longer = ExecutionRequest("solve", text + "\x00")  # 1 more character, 6 more bytes
    assert len(longer.text) < MAX_REQUEST_BYTES // 5
    assert reason_of(encode_request, longer) == "too_large"


def test_encoder_stops_early_on_escape_heavy_input() -> None:
    request = ExecutionRequest("solve", "\x00" * MAX_REQUEST_BYTES)  # valid object, 24 KiB escaped
    tracemalloc.start()
    try:
        assert reason_of(encode_request, request) == "too_large"
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 512 * 1024


def test_output_character_budget_is_aggregate() -> None:
    assert reason_of(ExecutionResult, S.OK, {"a": "x" * MAX_RESPONSE_BYTES}) == "too_large"
    share = MAX_RESPONSE_BYTES // MAX_OUTPUT_FIELDS
    fields = {f"f{i:02d}": "x" * (share - 3) for i in range(MAX_OUTPUT_FIELDS)}
    fields["f15"] += "x"  # one character over the shared budget
    assert reason_of(ExecutionResult, S.OK, fields) == "too_large"
    fits = ExecutionResult(S.OK, {"a": "x" * (MAX_RESPONSE_BYTES - 1)})  # object OK, framing too big
    assert reason_of(encode_response, fits) == "too_large"


class _CountingMapping(Mapping):
    def __init__(self, keys) -> None:
        self.keys_source = keys
        self.pulled = 0

    def __getitem__(self, key):
        self.pulled += 1
        return "v"

    def __iter__(self):
        return iter(self.keys_source)

    def __len__(self) -> int:
        return 1  # lies on purpose: must not be trusted


def test_custom_mapping_consumption_is_bounded() -> None:
    big = _CountingMapping(f"k{i}" for i in range(100_000))
    assert reason_of(ExecutionResult, S.OK, big) == "invalid_field"
    assert big.pulled == MAX_OUTPUT_FIELDS + 1
    endless = _CountingMapping(f"k{i}" for i in itertools.count())
    assert reason_of(ExecutionResult, S.OK, endless) == "invalid_field"
    assert endless.pulled == MAX_OUTPUT_FIELDS + 1
    assert reason_of(ExecutionResult, S.OK, _CountingMapping(["a", "a"])) == "invalid_field"
    assert reason_of(ExecutionResult, S.OK, [("a", "b")]) == "invalid_schema"
    assert dict(ExecutionResult(S.OK, _CountingMapping(["a", "b"])).output) == {"a": "v", "b": "v"}


SENSITIVE = [
    'Traceback (most recent call last): File "/srv/app/solver.py", line 3',
    "KeyError in solver.py",
    "failed to open /Users/me/.ssh/id_rsa",
    "see /etc/passwd",
    "path=/srv/mathbridge/config",
    "C:\\Users\\me\\secrets.txt",
    "<sympy.core.symbol.Symbol object at 0x10a2b3c4>",
    "value at 0xdeadbeef",
    "lib/python3.13/site-packages/sympy",
]


@pytest.mark.parametrize("status", [S.INTERNAL_ERROR, S.MEMORY_LIMIT, S.INVALID_REQUEST])
def test_fixed_status_rejects_worker_chosen_text(status: ExecutionStatus) -> None:
    code, message = EXPECTED_FIXED[status]
    for bad_code, bad_message in [(code, SENSITIVE[0]), (code, message + " "), ("syntax_error", message)]:
        with pytest.raises(ProtocolError) as err:
            ExecutionResult(status, code=bad_code, message=bad_message)
        assert err.value.reason == "invalid_field"
        raw = json.dumps({"code": bad_code, "message": bad_message, "status": status.value, "v": 1})
        assert reason_of(decode_response, raw.encode()) == "invalid_field"
    with pytest.raises(ProtocolError):
        ExecutionResult(status, code=code)  # message missing


@pytest.mark.parametrize("message", SENSITIVE)
def test_input_error_rejects_internal_details(message: str) -> None:
    assert reason_of(ExecutionResult, S.INPUT_ERROR, code="syntax_error", message=message) == "invalid_field"
    raw = json.dumps({"code": "syntax_error", "message": message, "status": "input_error", "v": 1})
    assert reason_of(decode_response, raw.encode()) == "invalid_field"


def test_real_parser_messages_pass_the_input_message_policy() -> None:
    from mathbridge.parser.builder import parse_safe_expression
    from mathbridge.parser.latex import parse_safe_latex

    samples = [(parse_safe_expression, "x+"), (parse_safe_expression, "9^9^9"),
               (parse_safe_expression, "__import__('os')"), (parse_safe_latex, "\\text{hi}"),
               (parse_safe_latex, "x^10"), (parse_safe_expression, "1/0")]
    for parse, text in samples:
        with pytest.raises(ValueError) as err:
            parse(text)
        result = ExecutionResult(S.INPUT_ERROR, code="syntax_error", message=str(err.value))
        assert decode_response(encode_response(result)) == result
    for ok in ["Write d/dx before the expression.", "Unsupported LaTeX command \\text.", "1/x/2 is ambiguous."]:
        assert ExecutionResult(S.INPUT_ERROR, code="syntax_error", message=ok).message == ok


class _Int(int):
    pass


class _Float(float):
    pass


class _Enum(enum.IntEnum):
    EIGHT = 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wall_seconds": _Float(10.0)}, {"wall_seconds": _Int(10)}, {"cpu_seconds": _Int(8)},
        {"cpu_seconds": _Enum.EIGHT}, {"memory_bytes": _Int(2**29)}, {"max_response_bytes": _Int(4096)},
    ],
)
def test_numeric_subclasses_rejected(kwargs: dict) -> None:
    assert reason_of(ExecutionLimits, **kwargs) == "invalid_limits"


def test_numeric_subclass_max_bytes_rejected() -> None:
    assert reason_of(encode_response, ExecutionResult(S.OK), _Int(4096)) == "invalid_limits"
    assert reason_of(decode_response, b'{"output":{},"status":"ok","v":1}', _Int(4096)) == "invalid_limits"


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a":1}}{"b":{"c":{"d":1}}}',   # underflow, then re-nesting past the depth limit
        b'{"a":[1}]}',                      # mismatched kinds
        b'{"a":1]}',                        # stray closer inside the object
        b'{"a":[}',                         # unclosed bracket
        b'{"a":"unterminated}',             # unterminated string
        b'{"a":"\\"}',                    # escaped quote: string never closes
    ],
)
def test_depth_scanner_rejects_malformed_nesting(raw: bytes) -> None:
    assert reason_of(decode_response, raw) == "invalid_json"


def test_depth_scanner_handles_escapes_at_string_end() -> None:
    assert decode_request(request_bytes(text=b"a\\\\")).text == "a\\"  # escaped backslash, then "
    assert decode_request(request_bytes(text=b'\\"}]')).text == '"}]'


def test_output_key_length_cannot_overrun_the_budget() -> None:
    # A key that pushes the running budget below zero is rejected, even with an empty value.
    over = {"a": "x" * (MAX_RESPONSE_BYTES - 2), "bb": ""}  # 1 + (MAX - 2) + 2 = MAX + 1 characters
    assert reason_of(ExecutionResult, S.OK, over) == "too_large"
    exact = {"a": "x" * (MAX_RESPONSE_BYTES - 3), "bb": ""}  # exactly MAX characters
    assert sum(len(k) + len(v) for k, v in ExecutionResult(S.OK, exact).output.items()) == MAX_RESPONSE_BYTES
