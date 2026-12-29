"""Runtime information-flow taint tracking (TaintedPHI) and explicit memory zeroization.

Raw PHI/PII is wrapped inside TaintedPHI so accidental str(), repr(), format(), bytes(),
copy/deepcopy, pickle/reduce, logging, JSON serialization, or disk writes raise
PHIExfiltrationViolation unless explicitly released through a cryptographically authorized
SanitizerGate.

IMPORTANT CPython Memory Limitation:
    Python ``str`` (and ``bytes``) objects are immutable and managed by CPython's allocator,
    interning table, and garbage collector. Neither pure Python nor ``ctypes.memset`` can
    guarantee complete RAM erasure of an immutable ``str`` object or any intermediate copies
    created during slicing, decoding, formatting, regex matching, or GC compaction. Only
    mutable ``bytearray`` buffers directly owned by the caller can be overwritten in place via
    ``zeroize_bytearray`` / ``ZeroizedArena`` (and even then, copies previously made into
    immutable ``str``/``bytes`` or OS swap/core dumps are outside this module's control).
"""
from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class PHIExfiltrationViolation(RuntimeError):
    """Raised when raw TaintedPHI attempts to cross an unauthorized sink."""


def is_tainted(obj: Any) -> bool:
    """Recursively determine whether an object or container holds any TaintedPHI instance."""
    seen: set[int] = set()

    def _walk(item: Any) -> bool:
        if isinstance(item, TaintedPHI):
            return True
        if isinstance(item, (dict, list, tuple, set, frozenset)):
            oid = id(item)
            if oid in seen:
                return False
            seen.add(oid)
            if isinstance(item, dict):
                return any(_walk(k) or _walk(v) for k, v in item.items())
            return any(_walk(x) for x in item)
        return False

    return _walk(obj)


class TaintedPHI:
    """Opaque runtime container enforcing zero-leakage-by-construction for raw PHI/PII."""

    __slots__ = ("_raw", "_source_id", "_classification", "_released")

    def __init__(self, raw: Any, source_id: str = "unspecified", classification: str = "PHI") -> None:
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_source_id", str(source_id))
        object.__setattr__(self, "_classification", str(classification))
        object.__setattr__(self, "_released", False)

    @property
    def source_id(self) -> str:
        return object.__getattribute__(self, "_source_id")

    @property
    def classification(self) -> str:
        return object.__getattribute__(self, "_classification")

    def _deny(self, sink: str) -> None:
        raise PHIExfiltrationViolation(
            f"Attempted direct exfiltration of TaintedPHI via {sink} (source={self.source_id})"
        )

    def __str__(self) -> str:
        self._deny("__str__")
        return ""  # unreachable

    def __repr__(self) -> str:
        self._deny("__repr__")
        return ""  # unreachable

    def __format__(self, _format_spec: str) -> str:
        self._deny("__format__")
        return ""  # unreachable

    def __bytes__(self) -> bytes:
        self._deny("__bytes__")
        return b""  # unreachable

    def __reduce__(self):
        self._deny("__reduce__")

    def __reduce_ex__(self, _protocol):
        self._deny("__reduce_ex__")

    def __copy__(self):
        self._deny("__copy__")

    def __deepcopy__(self, _memo: Any):
        self._deny("__deepcopy__")

    def __setattr__(self, _name: str, _value: Any) -> None:
        raise AttributeError("TaintedPHI is immutable")

    def _unwrap_for_gate(self, gate_key: bytes, authorization: bytes) -> Any:
        expected = hmac.new(gate_key, self.source_id.encode("utf-8"), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, authorization):
            raise PHIExfiltrationViolation("Unauthorized SanitizerGate token for TaintedPHI")
        return object.__getattribute__(self, "_raw")


@dataclass(frozen=True)
class SanitizedRelease:
    """Output wrapper proving data exited through an authorized SanitizerGate."""

    value: Any
    gate_digest: str
    source_id: str
    classification: str


class SanitizerGate:
    """Cryptographically authorized release gate converting TaintedPHI into SanitizedRelease."""

    def __init__(self, gate_key: bytes | None = None) -> None:
        self._gate_key = gate_key if gate_key and len(gate_key) >= 16 else os.urandom(32)

    def mint_token(self, source_id: str) -> bytes:
        return hmac.new(self._gate_key, str(source_id).encode("utf-8"), hashlib.sha256).digest()

    def release(
        self,
        tainted: TaintedPHI,
        sanitizer_fn: Callable[[Any], Any],
        gate_token: bytes | None = None,
        secret_bytes: bytes | None = None,
    ) -> SanitizedRelease:
        if not isinstance(tainted, TaintedPHI):
            raise TypeError("SanitizerGate.release expects a TaintedPHI instance")
        token = gate_token if gate_token is not None else self.mint_token(tainted.source_id)
        raw = tainted._unwrap_for_gate(self._gate_key, token)
        cleaned = sanitizer_fn(raw)
        if is_tainted(cleaned):
            raise PHIExfiltrationViolation("Sanitizer output still contains TaintedPHI")
        if secret_bytes:
            probe = cleaned if isinstance(cleaned, str) else json.dumps(cleaned, ensure_ascii=False, default=str)
            if secret_bytes.decode("utf-8", errors="ignore") in probe:
                raise PHIExfiltrationViolation("Sanitizer output leaked active secret material")
        payload_bytes = (
            cleaned.encode("utf-8")
            if isinstance(cleaned, str)
            else cleaned
            if isinstance(cleaned, (bytes, bytearray))
            else json.dumps(cleaned, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        )
        digest = hmac.new(self._gate_key, payload_bytes, hashlib.sha256).hexdigest()
        return SanitizedRelease(
            value=cleaned,
            gate_digest=digest,
            source_id=tainted.source_id,
            classification=tainted.classification,
        )


class TaintedPHILogFilter(logging.Filter):
    """Logging filter that hard-blocks any log record carrying TaintedPHI."""

    def filter(self, record: logging.LogRecord) -> bool:
        if is_tainted(record.msg) or is_tainted(record.args):
            raise PHIExfiltrationViolation("Blocked logging of TaintedPHI")
        return True


def safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """Serialize to JSON only after confirming no TaintedPHI is present anywhere in obj."""
    if is_tainted(obj):
        raise PHIExfiltrationViolation("Blocked JSON serialization of TaintedPHI")
    return json.dumps(obj, **kwargs)


def safe_write_text(path: Path | str, content: Any, encoding: str = "utf-8") -> None:
    """Write text to disk only after confirming content is not TaintedPHI."""
    if is_tainted(content):
        raise PHIExfiltrationViolation("Blocked disk write of TaintedPHI")
    if not isinstance(content, str):
        raise TypeError("safe_write_text expects str content")
    Path(path).write_text(content, encoding=encoding)


def zeroize_bytearray(buf: bytearray) -> None:
    """Overwrite a mutable bytearray in-place with zero bytes via ctypes.memset.

    Note: This only wipes the provided mutable ``bytearray`` buffer. Immutable CPython
    ``str`` and ``bytes`` objects cannot be reliably zeroized in place because CPython may
    intern, share, or copy their backing memory before/after allocation.
    """
    if not isinstance(buf, bytearray):
        raise TypeError("zeroize_bytearray requires a mutable bytearray")
    n = len(buf)
    if n == 0:
        return
    arr = (ctypes.c_char * n).from_buffer(buf)
    ctypes.memset(ctypes.addressof(arr), 0, n)


class ZeroizedArena:
    """Context manager tracking ephemeral mutable bytearray buffers and zeroizing them on exit.

    Note: ``alloc`` copies source bytes into a mutable ``bytearray`` that is wiped via
    ``ctypes.memset`` on exit; it does NOT erase the caller's original immutable ``str`` or
    ``bytes`` object in CPython RAM.
    """

    def __init__(self) -> None:
        self._buffers: list[bytearray] = []

    def alloc(self, data: bytes | bytearray) -> bytearray:
        buf = bytearray(data)
        self._buffers.append(buf)
        return buf

    def wipe_all(self) -> None:
        for buf in self._buffers:
            try:
                zeroize_bytearray(buf)
            except Exception:
                for i in range(len(buf)):
                    buf[i] = 0
        self._buffers.clear()

    def __enter__(self) -> "ZeroizedArena":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.wipe_all()
