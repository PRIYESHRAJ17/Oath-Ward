"""Real IETF Prio3-Style Verifiable Distributed Aggregation Function (VDAF) + Polynomial SNIP (FLP)
across 2 Non-Colluding Aggregators (Leader + Helper) — Layer 5 (Pillar #2, A11 Defense).

Protocol mathematics over Mersenne prime field F_p (p = 2^61 - 1) following Corrigan-Gibbs & Boneh
(NSDI 2017) / IETF CFRG VDAF Prio3 Fully Linear Proofs (FLP):
  - Each hospital encodes its daily district disease count vector v in [0, 2^B - 1]^d as exact binary
    wires x_1..x_M in {0, 1} such that v_j = sum_k 2^k * x_{j*B + k + 1}.
  - Let f(t), g(t) be the unique degree-M polynomials interpolating:
      f(0) = blind_f (uniformly random for ZK),  f(m) = x_m       for m = 1..M
      g(0) = blind_g (uniformly random for ZK),  g(m) = x_m - 1   for m = 1..M
  - Define proof polynomial h(t) = f(t) * g(t) of degree <= 2M.
    Iff EVERY wire is binary (x_m in {0, 1}), h(m) = x_m*(x_m - 1) == 0 for all m = 1..M.
  - The client secret-shares the bit wires [x_m], random blinds [f(0)], [g(0)], and ONLY the M+1
    non-zero evaluations of h(t) at t in {0, M+1, ..., 2M}. The verifiers HARD-CODE h(1)=...=h(M)=0!
  - During verification, Leader + Helper pick a VERIFIER-RANDOM challenge r in F_p \\ {0..2M}
    (unpredictable by the client), locally evaluate linear combinations [f(r)], [g(r)], [h(r)],
    and use a VERIFIER-SIDE Beaver triple (A, B, C=A*B) completely outside client control to check:
        Z = f(r)*g(r) - h(r) == 0 (mod p).
  - Unforgeable Soundness (Schwartz-Zippel Lemma): Even a fully Byzantine hospital manipulating EVERY
    field of its submission cannot forge a valid proof for any non-binary wire (cheating prob <= 2M/p < 10^-16).
"""
from __future__ import annotations

import json
import secrets
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Mersenne prime p = 2^61 - 1
FIELD_P = (1 << 61) - 1


def _rand_field() -> int:
    return secrets.randbelow(FIELD_P)


def _mod(x: int) -> int:
    return x % FIELD_P


def _inv(x: int) -> int:
    return pow(x % FIELD_P, FIELD_P - 2, FIELD_P)


def _lagrange_eval_consecutive(ys: list[int], r: int) -> int:
    """Evaluate the unique polynomial through (0, ys[0]), (1, ys[1]), ..., (n-1, ys[n-1]) at x = r in O(n)."""
    n = len(ys)
    if 0 <= r < n:
        return _mod(ys[r])

    # Precompute factorials up to n-1 for barycentric denominator (-1)^(n-1-i) * i! * (n-1-i)!
    fact = [1] * n
    for i in range(1, n):
        fact[i] = _mod(fact[i - 1] * i)
    inv_fact = [1] * n
    inv_fact[n - 1] = _inv(fact[n - 1])
    for i in range(n - 2, -1, -1):
        inv_fact[i] = _mod(inv_fact[i + 1] * (i + 1))

    # Prefix & suffix products of (r - j) for j = 0..n-1
    pref = [1] * (n + 1)
    for i in range(n):
        pref[i + 1] = _mod(pref[i] * (r - i))
    suff = [1] * (n + 1)
    for i in range(n - 1, -1, -1):
        suff[i] = _mod(suff[i + 1] * (r - i))

    acc = 0
    for i in range(n):
        num = _mod(pref[i] * suff[i + 1])
        denom_inv = _mod(inv_fact[i] * inv_fact[n - 1 - i])
        if ((n - 1 - i) & 1) == 1:
            denom_inv = _mod(-denom_inv)
        w_i = _mod(num * denom_inv)
        acc = _mod(acc + w_i * ys[i])
    return acc


@dataclass
class Prio3ClientSubmission:
    hospital_id: str
    bits_per_bucket: int
    n_buckets: int
    # Additive shares of each bit wire: leader_bits[m] + helper_bits[m] == x_{m+1} (mod p)
    leader_bits: list[int]
    helper_bits: list[int]
    # Zero-knowledge random blinding wire shares at t=0: (f0_share, g0_share)
    leader_blind: tuple[int, int]
    helper_blind: tuple[int, int]
    # Additive shares of h(t) = f(t)*g(t) ONLY at t in {0, M+1, M+2, ..., 2M} (length M+1).
    # Evaluations at t = 1..M are strictly forced to 0 by the verifiers!
    leader_h_nonzero: list[int]
    helper_h_nonzero: list[int]


def prio3_client_encode(
    hospital_id: str,
    counts: list[int],
    bits_per_bucket: int = 12,
    *,
    malicious_poison_value: int | None = None,
) -> Prio3ClientSubmission:
    """Hospital client encodes integer counts into secret-shared bit wires + unforgeable Prio3 FLP proof."""
    if isinstance(bits_per_bucket, bool) or not isinstance(bits_per_bucket, int):
        raise ValueError("bits_per_bucket must be an integer in [1, 20].")
    if not counts or bits_per_bucket < 1 or bits_per_bucket > 20:
        raise ValueError("counts must be non-empty and bits_per_bucket in [1, 20].")
    max_val = (1 << bits_per_bucket) - 1
    wires: list[int] = []

    for b_idx, val in enumerate(counts):
        if malicious_poison_value is not None and b_idx == 0:
            # Rogue hospital sets wire 0 directly to malicious_poison_value (not in {0, 1}!)
            wires.extend([int(malicious_poison_value) % FIELD_P] + [0] * (bits_per_bucket - 1))
        else:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Hospital count at bucket {b_idx} must be an integer (got {type(val).__name__})."
                )
            if val < 0 or val > max_val:
                raise ValueError(
                    f"Count overflow for hospital '{hospital_id}' bucket {b_idx}: "
                    f"value {val} outside [0, {max_val}] for bits_per_bucket={bits_per_bucket}."
                )
            wires.extend((val >> k) & 1 for k in range(bits_per_bucket))

    m_wires = len(wires)
    # Random zero-knowledge blinding point at t = 0
    f0 = _rand_field()
    g0 = _rand_field()
    f_pts = [f0] + wires
    g_pts = [g0] + [_mod(w - 1) for w in wires]

    # Evaluate h(t) = f(t) * g(t) at t = 0 and t = M+1 .. 2M
    h_nonzero: list[int] = [_mod(f0 * g0)]
    for t in range(m_wires + 1, 2 * m_wires + 1):
        ft = _lagrange_eval_consecutive(f_pts, t)
        gt = _lagrange_eval_consecutive(g_pts, t)
        h_nonzero.append(_mod(ft * gt))

    # Secret-share bit wires, blinds, and h_nonzero between Leader and Helper
    leader_bits: list[int] = []
    helper_bits: list[int] = []
    for w in wires:
        s0 = _rand_field()
        leader_bits.append(s0)
        helper_bits.append(_mod(w - s0))

    f0_l, g0_l = _rand_field(), _rand_field()
    leader_blind = (f0_l, g0_l)
    helper_blind = (_mod(f0 - f0_l), _mod(g0 - g0_l))

    leader_h_nz: list[int] = []
    helper_h_nz: list[int] = []
    for hv in h_nonzero:
        h0 = _rand_field()
        leader_h_nz.append(h0)
        helper_h_nz.append(_mod(hv - h0))

    return Prio3ClientSubmission(
        hospital_id=hospital_id,
        bits_per_bucket=bits_per_bucket,
        n_buckets=len(counts),
        leader_bits=leader_bits,
        helper_bits=helper_bits,
        leader_blind=leader_blind,
        helper_blind=helper_blind,
        leader_h_nonzero=leader_h_nz,
        helper_h_nonzero=helper_h_nz,
    )


def prio3_verify_submission_snip(sub: Prio3ClientSubmission) -> dict[str, Any]:
    """2-Aggregator (Leader + Helper) unforgeable Prio3 FLP/SNIP verification.

    Uses a verifier-chosen random challenge r in F_p \\ {0..2M} and a verifier-side Beaver triple
    completely outside client control, checking f(r)*g(r) == h(r) where h(1)=...=h(M)=0 is fixed.
    """
    expected_wires = sub.n_buckets * sub.bits_per_bucket
    if (
        isinstance(sub.n_buckets, bool)
        or not isinstance(sub.n_buckets, int)
        or sub.n_buckets < 1
        or isinstance(sub.bits_per_bucket, bool)
        or not isinstance(sub.bits_per_bucket, int)
        or not (1 <= sub.bits_per_bucket <= 20)
        or expected_wires <= 0
        or len(sub.leader_bits) != expected_wires
        or len(sub.helper_bits) != expected_wires
        or len(sub.leader_blind) != 2
        or len(sub.helper_blind) != 2
        or len(sub.leader_h_nonzero) != expected_wires + 1
        or len(sub.helper_h_nonzero) != expected_wires + 1
    ):
        return {
            "hospital_id": sub.hospital_id,
            "snip_valid": False,
            "circuit_check_residual_mod_p": -1,
            "wires_verified": 0,
            "action": "REJECTED_MALFORMED_SHARES",
        }

    m = expected_wires
    # Verifier-generated random evaluation point r outside {0 .. 2M} (unpredictable by client!)
    r = (2 * m + 1) + secrets.randbelow(FIELD_P - (2 * m + 1))

    # Leader local shares of f(0..M), g(0..M), and h(0..2M) with h(1..M) HARD-CODED to 0!
    f_l = [sub.leader_blind[0]] + [_mod(x) for x in sub.leader_bits]
    g_l = [sub.leader_blind[1]] + [_mod(x - 1) for x in sub.leader_bits]
    h_l = [sub.leader_h_nonzero[0]] + ([0] * m) + [_mod(v) for v in sub.leader_h_nonzero[1:]]

    # Helper local shares of f(0..M), g(0..M), and h(0..2M) with h(1..M) HARD-CODED to 0!
    f_h = [sub.helper_blind[0]] + [_mod(x) for x in sub.helper_bits]
    g_h = [sub.helper_blind[1]] + [_mod(x) for x in sub.helper_bits]
    h_h = [sub.helper_h_nonzero[0]] + ([0] * m) + [_mod(v) for v in sub.helper_h_nonzero[1:]]

    # Linear polynomial evaluation at verifier challenge r (each aggregator computes locally!)
    fr0 = _lagrange_eval_consecutive(f_l, r)
    gr0 = _lagrange_eval_consecutive(g_l, r)
    hr0 = _lagrange_eval_consecutive(h_l, r)

    fr1 = _lagrange_eval_consecutive(f_h, r)
    gr1 = _lagrange_eval_consecutive(g_h, r)
    hr1 = _lagrange_eval_consecutive(h_h, r)

    # Verifier-side Beaver triple (A, B, C = A*B) generated strictly between Leader & Helper (NOT client!)
    A = _rand_field()
    B = _rand_field()
    C = _mod(A * B)
    a0, b0, c0 = _rand_field(), _rand_field(), _rand_field()
    a1, b1, c1 = _mod(A - a0), _mod(B - b0), _mod(C - c0)

    # 1-round masked Beaver multiplication of [f(r)] * [g(r)] (zero leakage of f(r), g(r)!)
    d = _mod((fr0 - a0) + (fr1 - a1))
    e = _mod((gr0 - b0) + (gr1 - b1))
    prod0 = _mod(c0 + d * b0 + e * a0 + d * e)
    prod1 = _mod(c1 + d * b1 + e * a1)

    z0 = _mod(prod0 - hr0)
    z1 = _mod(prod1 - hr1)
    z_reconstructed = _mod(z0 + z1)
    valid = z_reconstructed == 0

    return {
        "hospital_id": sub.hospital_id,
        "snip_valid": valid,
        "circuit_check_residual_mod_p": 0 if valid else int(z_reconstructed),
        "wires_verified": m,
        "action": "ACCEPTED_FOR_AGGREGATION" if valid else "REJECTED_BYZANTINE_POISONING",
    }


def prio3_aggregate_submissions(submissions: list[Prio3ClientSubmission]) -> dict[str, Any]:
    """Run full 2-aggregator Prio3 VDAF verification & secure sum over honest hospitals only."""
    if not submissions:
        return {
            "accepted_hospitals": [],
            "rejected_hospitals": [],
            "duplicate_hospitals_rejected": [],
            "aggregate_counts": [],
        }

    n_buckets = submissions[0].n_buckets
    bits = submissions[0].bits_per_bucket
    leader_sum = [0] * n_buckets
    helper_sum = [0] * n_buckets
    accepted: list[str] = []
    rejected: list[dict[str, Any]] = []
    verifications: list[dict[str, Any]] = []
    seen_hospitals: set[str] = set()
    duplicate_hospitals_rejected: list[str] = []

    for sub in submissions:
        hid_key = str(sub.hospital_id).strip()
        if hid_key in seen_hospitals:
            v = {
                "hospital_id": sub.hospital_id,
                "snip_valid": False,
                "circuit_check_residual_mod_p": -1,
                "wires_verified": 0,
                "action": "REJECTED_DUPLICATE_HOSPITAL",
            }
            verifications.append(v)
            rejected.append(v)
            duplicate_hospitals_rejected.append(sub.hospital_id)
            continue
        seen_hospitals.add(hid_key)

        if sub.n_buckets != n_buckets or sub.bits_per_bucket != bits:
            v = {
                "hospital_id": sub.hospital_id,
                "snip_valid": False,
                "circuit_check_residual_mod_p": -1,
                "wires_verified": 0,
                "action": "REJECTED_DIMENSION_MISMATCH",
            }
            verifications.append(v)
            rejected.append(v)
            continue

        v = prio3_verify_submission_snip(sub)
        verifications.append(v)
        if not v["snip_valid"]:
            rejected.append(v)
            continue
        accepted.append(sub.hospital_id)
        # Leader & Helper independently reconstruct bucket shares from verified bit shares
        for b_idx in range(n_buckets):
            l_val = 0
            h_val = 0
            for k in range(bits):
                w = b_idx * bits + k
                l_val = _mod(l_val + (sub.leader_bits[w] << k))
                h_val = _mod(h_val + (sub.helper_bits[w] << k))
            leader_sum[b_idx] = _mod(leader_sum[b_idx] + l_val)
            helper_sum[b_idx] = _mod(helper_sum[b_idx] + h_val)

    # Final aggregate reconstruction: only sum of honest hospitals is revealed
    aggregate = [_mod(leader_sum[j] + helper_sum[j]) for j in range(n_buckets)]
    return {
        "protocol": "IETF-Prio3-VDAF+FLP-SNIP (2 Non-Colluding Aggregators)",
        "field_prime_bits": 61,
        "accepted_hospitals": accepted,
        "rejected_hospitals": [r["hospital_id"] for r in rejected],
        "poisoning_attempts_caught": len(rejected),
        "duplicate_hospitals_rejected": duplicate_hospitals_rejected,
        "aggregate_counts": aggregate,
        "verifications": verifications,
    }


def split_submission_shares(sub: Prio3ClientSubmission) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a Prio3ClientSubmission into separate JSON-serializable Leader and Helper share payloads."""
    leader_payload = {
        "hospital_id": sub.hospital_id,
        "bits_per_bucket": sub.bits_per_bucket,
        "n_buckets": sub.n_buckets,
        "bits": [int(x) for x in sub.leader_bits],
        "blind": [int(sub.leader_blind[0]), int(sub.leader_blind[1])],
        "h_nonzero": [int(x) for x in sub.leader_h_nonzero],
    }
    helper_payload = {
        "hospital_id": sub.hospital_id,
        "bits_per_bucket": sub.bits_per_bucket,
        "n_buckets": sub.n_buckets,
        "bits": [int(x) for x in sub.helper_bits],
        "blind": [int(sub.helper_blind[0]), int(sub.helper_blind[1])],
        "h_nonzero": [int(x) for x in sub.helper_h_nonzero],
    }
    return leader_payload, helper_payload


def _is_valid_field_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 0 <= val < FIELD_P


def _parse_round_id(raw: Any) -> tuple[bool, str]:
    """Validate and normalize an optional round_id; reject non-string non-None values."""
    if raw is None:
        return True, "__default__"
    if not isinstance(raw, str):
        return False, ""
    cleaned = raw.strip()
    return True, (cleaned if cleaned else "__default__")


def _validate_share_payload(data: Any) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "Share payload must be a JSON object."
    hid = data.get("hospital_id")
    if not isinstance(hid, str) or not hid.strip():
        return False, "hospital_id must be a non-empty string."
    bits_per_bucket = data.get("bits_per_bucket")
    n_buckets = data.get("n_buckets")
    if (
        isinstance(bits_per_bucket, bool)
        or not isinstance(bits_per_bucket, int)
        or not (1 <= bits_per_bucket <= 20)
    ):
        return False, "bits_per_bucket must be an integer in [1, 20]."
    if isinstance(n_buckets, bool) or not isinstance(n_buckets, int) or n_buckets < 1:
        return False, "n_buckets must be a positive integer."
    m = n_buckets * bits_per_bucket
    bits = data.get("bits")
    blind = data.get("blind")
    h_nz = data.get("h_nonzero")
    if not isinstance(bits, list) or len(bits) != m or not all(_is_valid_field_int(x) for x in bits):
        return False, f"bits must be a list of {m} field integers in [0, p)."
    if not isinstance(blind, list) or len(blind) != 2 or not all(_is_valid_field_int(x) for x in blind):
        return False, "blind must be a list of 2 field integers in [0, p)."
    if not isinstance(h_nz, list) or len(h_nz) != m + 1 or not all(_is_valid_field_int(x) for x in h_nz):
        return False, f"h_nonzero must be a list of {m + 1} field integers in [0, p)."
    return True, ""


def _accumulate_share_buckets(acc: list[int], share: dict[str, Any]) -> None:
    n_buckets = int(share["n_buckets"])
    bits = int(share["bits_per_bucket"])
    bit_shares = share["bits"]
    for b_idx in range(n_buckets):
        val = 0
        for k in range(bits):
            val = _mod(val + (bit_shares[b_idx * bits + k] << k))
        acc[b_idx] = _mod(acc[b_idx] + val)


def _eval_share_polys(share: dict[str, Any], r: int, *, is_leader: bool) -> tuple[int, int, int]:
    """Evaluate local polynomial shares f(r), g(r), h(r) with h(1..M)=0 hard-coded."""
    m = int(share["n_buckets"]) * int(share["bits_per_bucket"])
    bits = share["bits"]
    blind = share["blind"]
    h_nz = share["h_nonzero"]
    f_pts = [blind[0]] + [_mod(x) for x in bits]
    if is_leader:
        g_pts = [blind[1]] + [_mod(x - 1) for x in bits]
    else:
        g_pts = [blind[1]] + [_mod(x) for x in bits]
    h_pts = [h_nz[0]] + ([0] * m) + [_mod(v) for v in h_nz[1:]]
    return (
        _lagrange_eval_consecutive(f_pts, r),
        _lagrange_eval_consecutive(g_pts, r),
        _lagrange_eval_consecutive(h_pts, r),
    )


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"ok": False, "error": raw}
        return int(exc.code), parsed


class _LoopbackJsonHandler(BaseHTTPRequestHandler):
    """Base JSON HTTP handler with silenced stdout logging."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > 8 * 1024 * 1024:
            raise ValueError("Invalid Content-Length.")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        encoded = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class HelperServer(ThreadingHTTPServer):
    """Local non-colluding Prio3 Helper aggregator HTTP server bound to 127.0.0.1:0.

    Receives ONLY helper shares from hospital clients, participates in 1-round masked
    Beaver SNIP verification with LeaderServer, and reveals ONLY the aggregate sum share
    over verified honest hospitals.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._lock = threading.Lock()
        self._shares: dict[str, dict[str, Any]] = {}
        self._pending_verifications: dict[str, dict[str, Any]] = {}
        self._rounds: dict[str, tuple[tuple[int, int] | None, list[int], set[str]]] = {}
        super().__init__((host, port), self._make_handler())
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> HelperServer:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self.serve_forever, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> HelperServer:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self

        class _HelperHandler(_LoopbackJsonHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "role": "helper"})
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})

            def do_POST(self) -> None:
                try:
                    body = self._read_json()
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return

                if self.path == "/helper/reset":
                    with srv._lock:
                        srv._shares.clear()
                        srv._pending_verifications.clear()
                        srv._rounds.clear()
                    self._send_json(200, {"ok": True})
                    return

                if self.path == "/helper/submit-share":
                    valid, err = _validate_share_payload(body)
                    if not valid:
                        self._send_json(400, {"ok": False, "error": err})
                        return
                    hid = body["hospital_id"].strip()
                    normalized = {**body, "hospital_id": hid}
                    with srv._lock:
                        srv._shares[hid] = normalized
                    self._send_json(200, {"ok": True, "hospital_id": hid, "role": "helper"})
                    return

                if self.path == "/helper/verify-init":
                    hid_raw = body.get("hospital_id")
                    r = body.get("challenge_r")
                    beaver = body.get("beaver_share")
                    round_ok, rkey = _parse_round_id(body.get("round_id"))
                    if not round_ok:
                        self._send_json(400, {"ok": False, "error": "round_id must be a string."})
                        return
                    if not isinstance(hid_raw, str) or not hid_raw.strip() or not _is_valid_field_int(r):
                        self._send_json(400, {"ok": False, "error": "Invalid hospital_id or challenge_r."})
                        return
                    hid = hid_raw.strip()
                    if (
                        not isinstance(beaver, dict)
                        or not all(_is_valid_field_int(beaver.get(k)) for k in ("a1", "b1", "c1"))
                    ):
                        self._send_json(400, {"ok": False, "error": "Invalid beaver_share."})
                        return
                    with srv._lock:
                        share = srv._shares.get(hid)
                    if share is None:
                        self._send_json(404, {"ok": False, "error": f"Unknown helper share for {hid}."})
                        return
                    m = int(share["n_buckets"]) * int(share["bits_per_bucket"])
                    if r <= 2 * m:
                        self._send_json(400, {"ok": False, "error": "challenge_r must exceed 2*M."})
                        return
                    fr1, gr1, hr1 = _eval_share_polys(share, r, is_leader=False)
                    a1, b1, c1 = int(beaver["a1"]), int(beaver["b1"]), int(beaver["c1"])
                    d1 = _mod(fr1 - a1)
                    e1 = _mod(gr1 - b1)
                    verify_id = secrets.token_hex(12)
                    # Snapshot the exact share verified here to prevent TOCTOU swaps before accumulate
                    share_snapshot = {
                        "hospital_id": share["hospital_id"],
                        "bits_per_bucket": int(share["bits_per_bucket"]),
                        "n_buckets": int(share["n_buckets"]),
                        "bits": list(share["bits"]),
                        "blind": list(share["blind"]),
                        "h_nonzero": list(share["h_nonzero"]),
                    }
                    with srv._lock:
                        srv._pending_verifications[verify_id] = {
                            "hr1": hr1,
                            "a1": a1,
                            "b1": b1,
                            "c1": c1,
                            "share": share_snapshot,
                            "verified": False,
                            "round_id": rkey,
                        }
                    self._send_json(200, {"ok": True, "verify_id": verify_id, "d1": d1, "e1": e1})
                    return

                if self.path == "/helper/verify-finish":
                    verify_id = body.get("verify_id")
                    d = body.get("d")
                    e = body.get("e")
                    if not isinstance(verify_id, str) or not _is_valid_field_int(d) or not _is_valid_field_int(e):
                        self._send_json(400, {"ok": False, "error": "Invalid verify_id, d, or e."})
                        return
                    with srv._lock:
                        state = srv._pending_verifications.get(verify_id)
                        if state is None or state.get("verified"):
                            self._send_json(404, {"ok": False, "error": "Unknown or expired verify_id."})
                            return
                        prod1 = _mod(state["c1"] + d * state["b1"] + e * state["a1"])
                        z1 = _mod(prod1 - state["hr1"])
                        state["verified"] = True
                    self._send_json(200, {"ok": True, "z1": z1})
                    return

                if self.path == "/helper/accept-and-accumulate":
                    hid_raw = body.get("hospital_id")
                    verify_id = body.get("verify_id")
                    round_ok, rkey = _parse_round_id(body.get("round_id"))
                    if not round_ok:
                        self._send_json(400, {"ok": False, "error": "round_id must be a string."})
                        return
                    if not isinstance(hid_raw, str) or not hid_raw.strip():
                        self._send_json(400, {"ok": False, "error": "Invalid hospital_id."})
                        return
                    hid = hid_raw.strip()
                    if not isinstance(verify_id, str) or not verify_id.strip():
                        self._send_json(400, {"ok": False, "error": "verify_id is required."})
                        return
                    with srv._lock:
                        state = srv._pending_verifications.get(verify_id)
                        if state is None:
                            self._send_json(403, {"ok": False, "error": "Unknown or expired verify_id."})
                            return
                        if not state.get("verified"):
                            self._send_json(403, {"ok": False, "error": "verify_id has not completed verification."})
                            return
                        if state.get("round_id") != rkey:
                            self._send_json(
                                409,
                                {"ok": False, "error": "verify_id round_id mismatch (cross-round replay rejected)."},
                            )
                            return
                        share = state["share"]
                        if share["hospital_id"] != hid:
                            self._send_json(400, {"ok": False, "error": "verify_id hospital_id mismatch."})
                            return
                        dim = (int(share["n_buckets"]), int(share["bits_per_bucket"]))
                        r_dim, r_sum, r_acc = srv._rounds.get(rkey, (None, [], set()))
                        if r_dim is None:
                            r_dim = dim
                            r_sum = [0] * dim[0]
                        elif r_dim != dim:
                            self._send_json(400, {"ok": False, "error": "Dimension mismatch."})
                            return
                        srv._pending_verifications.pop(verify_id, None)
                        duplicate_hospital = hid in r_acc
                        if not duplicate_hospital:
                            _accumulate_share_buckets(r_sum, share)
                            r_acc.add(hid)
                            srv._rounds[rkey] = (r_dim, r_sum, r_acc)
                    if duplicate_hospital:
                        self._send_json(
                            409,
                            {"ok": False, "error": "Duplicate hospital_id already accepted for round."},
                        )
                        return
                    self._send_json(200, {"ok": True, "hospital_id": hid, "accepted": True, "round_id": rkey})
                    return

                if self.path == "/helper/finalize":
                    round_ok, rkey = _parse_round_id(body.get("round_id"))
                    if not round_ok:
                        self._send_json(400, {"ok": False, "error": "round_id must be a string."})
                        return
                    with srv._lock:
                        _, r_sum, r_acc = srv._rounds.pop(rkey, (None, [], set()))
                        stale_vids = [
                            vid for vid, st in srv._pending_verifications.items()
                            if st.get("round_id") == rkey
                        ]
                        for vid in stale_vids:
                            srv._pending_verifications.pop(vid, None)
                        out = {
                            "ok": True,
                            "round_id": rkey,
                            "accepted_count": len(r_acc),
                            "helper_sum_shares": list(r_sum),
                        }
                    self._send_json(200, out)
                    return

                self._send_json(404, {"ok": False, "error": "Not found"})

        return _HelperHandler


class LeaderServer(ThreadingHTTPServer):
    """Local non-colluding Prio3 Leader aggregator HTTP server bound to 127.0.0.1:0.

    Receives ONLY leader shares from hospital clients and orchestrates 2-server HTTP JSON
    masked Beaver SNIP verification (using a dealer-split Beaver triple) with HelperServer.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, helper_url: str, host: str = "127.0.0.1", port: int = 0) -> None:
        self.helper_url = helper_url.rstrip("/")
        self._lock = threading.Lock()
        self._shares: dict[str, dict[str, Any]] = {}
        super().__init__((host, port), self._make_handler())
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> LeaderServer:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self.serve_forever, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> LeaderServer:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()

    def _run_aggregation(self) -> dict[str, Any]:
        with self._lock:
            items = list(self._shares.items())
            self._shares.clear()
        if not items:
            return {
                "protocol": "IETF-Prio3-VDAF+FLP-SNIP (2-Server HTTP JSON)",
                "field_prime_bits": 61,
                "accepted_hospitals": [],
                "rejected_hospitals": [],
                "poisoning_attempts_caught": 0,
                "aggregate_counts": [],
                "verifications": [],
            }

        first = items[0][1]
        n_buckets = int(first["n_buckets"])
        bits = int(first["bits_per_bucket"])
        round_id = secrets.token_hex(12)
        leader_sum = [0] * n_buckets
        accepted: list[str] = []
        rejected: list[dict[str, Any]] = []
        verifications: list[dict[str, Any]] = []

        for hid, share in items:
            s_nb = int(share["n_buckets"])
            s_bits = int(share["bits_per_bucket"])
            if s_nb != n_buckets or s_bits != bits:
                v = {
                    "hospital_id": hid,
                    "snip_valid": False,
                    "circuit_check_residual_mod_p": -1,
                    "wires_verified": 0,
                    "action": "REJECTED_DIMENSION_MISMATCH",
                }
                verifications.append(v)
                rejected.append(v)
                continue

            m = s_nb * s_bits
            r = (2 * m + 1) + secrets.randbelow(FIELD_P - (2 * m + 1))

            # Beaver triple (dealer-generated for the local 2-server verification round)
            A = _rand_field()
            B = _rand_field()
            C = _mod(A * B)
            a0, b0, c0 = _rand_field(), _rand_field(), _rand_field()
            a1, b1, c1 = _mod(A - a0), _mod(B - b0), _mod(C - c0)

            st_init, init_resp = _http_post_json(
                f"{self.helper_url}/helper/verify-init",
                {
                    "hospital_id": hid,
                    "challenge_r": r,
                    "round_id": round_id,
                    "beaver_share": {"a1": a1, "b1": b1, "c1": c1},
                },
            )
            if st_init != 200 or not init_resp.get("ok"):
                v = {
                    "hospital_id": hid,
                    "snip_valid": False,
                    "circuit_check_residual_mod_p": -1,
                    "wires_verified": 0,
                    "action": "REJECTED_HELPER_ERROR",
                }
                verifications.append(v)
                rejected.append(v)
                continue

            fr0, gr0, hr0 = _eval_share_polys(share, r, is_leader=True)
            d = _mod((fr0 - a0) + int(init_resp["d1"]))
            e = _mod((gr0 - b0) + int(init_resp["e1"]))

            st_fin, fin_resp = _http_post_json(
                f"{self.helper_url}/helper/verify-finish",
                {"verify_id": init_resp["verify_id"], "d": d, "e": e},
            )
            if st_fin != 200 or not fin_resp.get("ok"):
                v = {
                    "hospital_id": hid,
                    "snip_valid": False,
                    "circuit_check_residual_mod_p": -1,
                    "wires_verified": 0,
                    "action": "REJECTED_HELPER_ERROR",
                }
                verifications.append(v)
                rejected.append(v)
                continue

            prod0 = _mod(c0 + d * b0 + e * a0 + d * e)
            z0 = _mod(prod0 - hr0)
            z_reconstructed = _mod(z0 + int(fin_resp["z1"]))
            valid = z_reconstructed == 0

            v = {
                "hospital_id": hid,
                "snip_valid": valid,
                "circuit_check_residual_mod_p": 0 if valid else int(z_reconstructed),
                "wires_verified": m,
                "action": "ACCEPTED_FOR_AGGREGATION" if valid else "REJECTED_BYZANTINE_POISONING",
            }
            verifications.append(v)
            if not valid:
                rejected.append(v)
                continue

            st_acc, acc_resp = _http_post_json(
                f"{self.helper_url}/helper/accept-and-accumulate",
                {
                    "hospital_id": hid,
                    "verify_id": init_resp["verify_id"],
                    "round_id": round_id,
                },
            )
            if st_acc != 200 or not acc_resp.get("ok"):
                v["snip_valid"] = False
                v["action"] = "REJECTED_HELPER_ERROR"
                rejected.append(v)
                continue
            _accumulate_share_buckets(leader_sum, share)
            accepted.append(hid)

        st_final, final_resp = _http_post_json(
            f"{self.helper_url}/helper/finalize",
            {"round_id": round_id},
        )
        if st_final != 200 or not final_resp.get("ok"):
            raise RuntimeError(f"Helper finalize failed with status {st_final}: {final_resp}")
        helper_sum = final_resp.get("helper_sum_shares", [])
        if accepted and len(helper_sum) != n_buckets:
            raise RuntimeError("Helper aggregate share dimension mismatch.")
        aggregate = (
            [_mod(leader_sum[j] + int(helper_sum[j])) for j in range(n_buckets)]
            if accepted
            else [0] * n_buckets
        )

        return {
            "protocol": "IETF-Prio3-VDAF+FLP-SNIP (2-Server HTTP JSON)",
            "field_prime_bits": 61,
            "accepted_hospitals": accepted,
            "rejected_hospitals": [r["hospital_id"] for r in rejected],
            "poisoning_attempts_caught": len(rejected),
            "aggregate_counts": aggregate,
            "verifications": verifications,
        }

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self

        class _LeaderHandler(_LoopbackJsonHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"ok": True, "role": "leader", "helper_url": srv.helper_url})
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})

            def do_POST(self) -> None:
                try:
                    body = self._read_json()
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return

                if self.path == "/leader/reset":
                    with srv._lock:
                        srv._shares.clear()
                    st_reset, reset_resp = _http_post_json(f"{srv.helper_url}/helper/reset", {})
                    if st_reset != 200 or not reset_resp.get("ok"):
                        self._send_json(502, {"ok": False, "error": "Helper reset failed."})
                        return
                    self._send_json(200, {"ok": True})
                    return

                if self.path == "/leader/submit-share":
                    valid, err = _validate_share_payload(body)
                    if not valid:
                        self._send_json(400, {"ok": False, "error": err})
                        return
                    hid = body["hospital_id"].strip()
                    normalized = {**body, "hospital_id": hid}
                    with srv._lock:
                        srv._shares[hid] = normalized
                    self._send_json(200, {"ok": True, "hospital_id": hid, "role": "leader"})
                    return

                if self.path == "/leader/aggregate":
                    try:
                        res = srv._run_aggregation()
                    except RuntimeError as exc:
                        self._send_json(502, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(200, res)
                    return

                self._send_json(404, {"ok": False, "error": "Not found"})

        return _LeaderHandler
