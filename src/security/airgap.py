"""Runtime air-gap enforcement and outbound socket firewall self-check."""
from __future__ import annotations

import ipaddress
import os
import socket
import threading
from typing import Any


class AirGapViolation(RuntimeError):
    """Raised when code attempts any outbound non-loopback network connection under Air-Gap mode."""


_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", ""})
_AIRGAP_PATCH_LOCK = threading.RLock()
_AIRGAP_REFCOUNT = 0
_AIRGAP_SAVED_ORIGS: dict[str, Any] | None = None
_AIRGAP_ACTIVE_GUARDS: list["AirGapSocketGuard"] = []
_AIRGAP_THREAD_GUARDS: dict[int, list["AirGapSocketGuard"]] = {}


def _select_effective_guard() -> "AirGapSocketGuard | None":
    tid = threading.get_ident()
    with _AIRGAP_PATCH_LOCK:
        stack = _AIRGAP_THREAD_GUARDS.get(tid)
        if stack:
            return stack[-1]
        if not _AIRGAP_ACTIVE_GUARDS:
            return None
        # For unguarded background threads, prefer the strictest active guard (allow_loopback=False).
        for g in reversed(_AIRGAP_ACTIVE_GUARDS):
            if not g.allow_loopback:
                return g
        return _AIRGAP_ACTIVE_GUARDS[-1]


def _install_global_socket_patch_locked() -> None:
    """Install process-wide socket wrappers once; caller must hold `_AIRGAP_PATCH_LOCK`."""
    global _AIRGAP_SAVED_ORIGS
    origs: dict[str, Any] = {
        "create_connection": socket.create_connection,
        "connect": socket.socket.connect,
        "connect_ex": socket.socket.connect_ex,
        "sendto": socket.socket.sendto,
        "getaddrinfo": socket.getaddrinfo,
    }
    _AIRGAP_SAVED_ORIGS = origs

    def _guarded_create_connection(address, *args, **kwargs):
        eff = _select_effective_guard()
        if eff is not None:
            eff._check_address("create_connection", address)
        return origs["create_connection"](address, *args, **kwargs)

    def _guarded_connect(sock_self, address):
        eff = _select_effective_guard()
        if eff is not None:
            eff._check_address("connect", address)
        return origs["connect"](sock_self, address)

    def _guarded_connect_ex(sock_self, address):
        eff = _select_effective_guard()
        if eff is not None:
            eff._check_address("connect_ex", address)
        return origs["connect_ex"](sock_self, address)

    def _guarded_sendto(sock_self, data, *args):
        eff = _select_effective_guard()
        if eff is not None:
            # socket.sendto(data, address) or socket.sendto(data, flags, address)
            if len(args) == 1:
                eff._check_address("sendto", args[0])
            elif len(args) >= 2:
                eff._check_address("sendto", args[1])
        return origs["sendto"](sock_self, data, *args)

    def _guarded_getaddrinfo(host, port, *args, **kwargs):
        eff = _select_effective_guard()
        if eff is not None and host is not None and not (eff.allow_loopback and is_loopback_host(host)):
            eff._record_and_raise("dns_lookup", host, port)
        return origs["getaddrinfo"](host, port, *args, **kwargs)

    socket.create_connection = _guarded_create_connection  # type: ignore[assignment]
    socket.socket.connect = _guarded_connect  # type: ignore[assignment]
    socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[assignment]
    socket.socket.sendto = _guarded_sendto  # type: ignore[assignment]
    socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]


def _restore_global_socket_patch_locked() -> None:
    """Restore original socket callables when refcount drops to zero; caller holds `_AIRGAP_PATCH_LOCK`."""
    global _AIRGAP_SAVED_ORIGS
    origs = _AIRGAP_SAVED_ORIGS
    if origs is None:
        return
    socket.create_connection = origs["create_connection"]  # type: ignore[assignment]
    socket.socket.connect = origs["connect"]  # type: ignore[assignment]
    socket.socket.connect_ex = origs["connect_ex"]  # type: ignore[assignment]
    socket.socket.sendto = origs["sendto"]  # type: ignore[assignment]
    socket.getaddrinfo = origs["getaddrinfo"]  # type: ignore[assignment]
    _AIRGAP_SAVED_ORIGS = None


def is_loopback_host(host: str | bytes | None) -> bool:
    """Return True strictly for loopback addresses (including IPv4-mapped ::ffff:127.x.x.x) or local bind targets."""
    if host is None:
        return True
    if isinstance(host, bytes):
        try:
            host = host.decode("ascii", errors="strict")
        except UnicodeDecodeError:
            return False
    h = host.strip().lower().strip("[]")
    if h in _LOOPBACK_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(h)
        if addr.is_loopback:
            return True
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped.is_loopback
        return False
    except ValueError:
        return False


class AirGapSocketGuard:
    """Process-scoped outbound socket blocker verifying zero non-loopback egress."""

    def __init__(self, allow_loopback: bool = True) -> None:
        self.allow_loopback = allow_loopback
        self.blocked_attempts: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._owner_thread_id: int | None = None
        self._active = False

    def _record_and_raise(self, op: str, host: str, port: Any) -> None:
        with self._lock:
            self.blocked_attempts.append({"op": op, "host": str(host), "port": port})
        raise AirGapViolation(f"Air-gap blocked outbound {op} to {host}:{port}")

    def _check_address(self, op: str, address: Any) -> None:
        # Unix domain sockets or non-tuple addresses are local-only
        if not isinstance(address, tuple) or not address:
            return
        host = address[0]
        port = address[1] if len(address) > 1 else None
        if self.allow_loopback and is_loopback_host(host):
            return
        self._record_and_raise(op, host, port)

    def __enter__(self) -> "AirGapSocketGuard":
        global _AIRGAP_REFCOUNT
        tid = threading.get_ident()
        with _AIRGAP_PATCH_LOCK:
            if self._active:
                raise RuntimeError("AirGapSocketGuard is already active")
            if _AIRGAP_REFCOUNT == 0:
                _install_global_socket_patch_locked()
            _AIRGAP_REFCOUNT += 1
            _AIRGAP_ACTIVE_GUARDS.append(self)
            _AIRGAP_THREAD_GUARDS.setdefault(tid, []).append(self)
            self._owner_thread_id = tid
            self._active = True
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        global _AIRGAP_REFCOUNT
        with _AIRGAP_PATCH_LOCK:
            if not self._active:
                return
            self._active = False
            owner_tid = self._owner_thread_id
            self._owner_thread_id = None
            if owner_tid is not None and owner_tid in _AIRGAP_THREAD_GUARDS:
                t_stack = _AIRGAP_THREAD_GUARDS[owner_tid]
                for i in range(len(t_stack) - 1, -1, -1):
                    if t_stack[i] is self:
                        t_stack.pop(i)
                        break
                if not t_stack:
                    del _AIRGAP_THREAD_GUARDS[owner_tid]
            for i in range(len(_AIRGAP_ACTIVE_GUARDS) - 1, -1, -1):
                if _AIRGAP_ACTIVE_GUARDS[i] is self:
                    _AIRGAP_ACTIVE_GUARDS.pop(i)
                    break
            if _AIRGAP_REFCOUNT > 0:
                _AIRGAP_REFCOUNT -= 1
            if _AIRGAP_REFCOUNT == 0:
                _restore_global_socket_patch_locked()


def run_airgap_self_check() -> dict[str, Any]:
    """Run deterministic self-check confirming outbound TCP, UDP, and DNS egress are blocked."""
    proxy_vars = {
        k: bool(os.environ.get(k))
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
    }
    tcp_blocked = False
    connect_ex_blocked = False
    sendto_blocked = False
    dns_blocked = False
    ipv4_mapped_loopback_allowed = is_loopback_host("::ffff:127.0.0.1")
    loopback_allowed = (
        is_loopback_host("127.0.0.1")
        and is_loopback_host("::1")
        and ipv4_mapped_loopback_allowed
    )
    with AirGapSocketGuard(allow_loopback=True) as guard:
        try:
            socket.create_connection(("198.51.100.1", 443), timeout=0.1)
        except AirGapViolation:
            tcp_blocked = True
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect_ex(("198.51.100.1", 443))
        except AirGapViolation:
            connect_ex_blocked = True
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(b"probe", ("198.51.100.1", 53))
        except AirGapViolation:
            sendto_blocked = True
        try:
            socket.getaddrinfo("example.invalid", 443)
        except AirGapViolation:
            dns_blocked = True
        blocked_count = len(guard.blocked_attempts)

    return {
        "airgap_verified": bool(
            tcp_blocked and connect_ex_blocked and sendto_blocked and dns_blocked and loopback_allowed
        ),
        "outbound_tcp_blocked": tcp_blocked,
        "outbound_connect_ex_blocked": connect_ex_blocked,
        "outbound_sendto_blocked": sendto_blocked,
        "outbound_dns_blocked": dns_blocked,
        "loopback_allowed": loopback_allowed,
        "ipv4_mapped_loopback_allowed": ipv4_mapped_loopback_allowed,
        "blocked_probe_count": blocked_count,
        "external_proxy_env_present": any(proxy_vars.values()),
        "proxy_env_flags": proxy_vars,
    }
