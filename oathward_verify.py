#!/usr/bin/env python3
"""OathWard Standalone Offline Judge Verification CLI (Hardened v2.0).

Independently verifies OathWard release bundles, OMOP CDM exports, and C2PA manifests offline:
  1. Real NIST P-256 Elliptic-Curve Zero-Knowledge Compliance & zk-DP Proofs (PURE STDLIB)
  2. SHA-256 Domain-Separated Merkle Inclusion & Full-Batch Root Binding (PURE STDLIB)
  3. WORM Audit Ledger SHA-256 Hash-Chain Continuity + Mandatory Hybrid PQ Signatures
  4. Hybrid Post-Quantum ML-DSA-65 + Ed25519 Signatures (fails closed if `cryptography` is missing)
  5. Explicit Trusted Key Pinning (`--trusted-key`), Key-ID Matching, and Timestamp Sanity
  6. Broadened Zero-PII Sanity Scan (Aadhaar spaced/unspaced, ABHA, Indian mobile, email, PAN)
  7. OMOP CDM v5.4 Parquet/JSON Schema & PII Leak Verification (`--verify-omop`)
  8. C2PA PQ-Signed Media Provenance Verification (`--verify-c2pa-file`)

Usage:
  python oathward_verify.py --bundle path/to/judge_bundle.json --trusted-key node_public_key.json
  python oathward_verify.py --bundle demo_pack/judge_bundle.json --allow-self-attested-demo
  python oathward_verify.py --verify-omop path/to/omop_dir
  python oathward_verify.py --verify-c2pa-file path/to/asset.png --trusted-key node_public_key.json
"""
from __future__ import annotations

import argparse
import base64
import binascii
import datetime as dt
import hashlib
import json
import re
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

# Pure-stdlib NIST P-256 EC arithmetic for standalone ZK proof verification (ZERO dependencies)
_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_A = _P - 3
_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)

_VERIFIER_VERSION = "standalone-v2.0"
_MAX_SAFE_RANGE_BITS = 64
_ZK_K_RANGE_BITS = 20
_ZK_L_RANGE_BITS = 20
_ZK_DP_RANGE_BITS = 20
_ZK_FAIRNESS_RANGE_BITS = 20
_ED25519_PUB_BYTES = 32
_MLDSA65_PUB_BYTES = 1952
_DEFAULT_MAX_FUTURE_SKEW_SECONDS = 24 * 3600

_MERKLE_LEAF_PREFIX = b"OathWard-Merkle-Leaf-v1|"
_MERKLE_NODE_PREFIX = b"OathWard-Merkle-Node-v1|"

# Known hardcoded placeholder strings & SHA-256 digests forbidden under --strict
_PLACEHOLDER_MARKERS = (
    "synthetic-raw-placeholder",
    "fake-raw-placeholder",
    "dummy-raw-bytes",
    "todo_placeholder",
)
_PLACEHOLDER_SHA256 = {
    hashlib.sha256(b"synthetic-raw-placeholder").hexdigest(): "sha256(synthetic-raw-placeholder)",
}

# Expected OMOP CDM v5.4 tables (aligned with src/clinical_ai/exporters.py)
_OMOP_EXPECTED_TABLES: dict[str, set[str]] = {
    "person": {"person_id", "person_source_value", "gender_concept_id", "age_band", "location_district"},
    "visit_occurrence": {
        "visit_occurrence_id",
        "person_id",
        "visit_concept_id",
        "visit_start_date_shifted",
        "length_of_stay_days",
    },
    "condition_occurrence": {
        "condition_occurrence_id",
        "person_id",
        "icd10_source_value",
        "snomed_concept_code",
        "condition_display",
        "is_rare_disease",
    },
    "measurement": {"measurement_id", "person_id", "loinc_code", "value_as_number", "unit_source_value"},
    "drug_exposure": {"drug_exposure_id", "person_id", "rxnorm_code", "drug_display"},
}

_OMOP_FORBIDDEN_PII_COLUMNS = (
    "patient_name",
    "full_name",
    "first_name",
    "last_name",
    "given_name",
    "family_name",
    "aadhaar",
    "aadhar",
    "abha",
    "mobile",
    "phone",
    "telephone",
    "email",
    "pan_number",
    "pan_card",
    "ssn",
    "address",
    "street",
    "pincode",
    "dob",
    "date_of_birth",
    "birth_date",
    "mrn",
    "uhid",
    "guardian_name",
    "father_name",
    "mother_name",
)

# Pre-mask non-PII structured tokens (hex digests, UUIDs, ISO-8601 timestamps, OathWard IDs) before numeric PII regexes
_HEX_DIGEST_RE = re.compile(
    r"\b0[xX][0-9A-Fa-f]{10,}(?![A-Za-z0-9._%+-]*@)\b"
    r"|(?<![0-9A-Fa-f])[0-9A-Fa-f]{32,128}(?![0-9A-Fa-f])(?![A-Za-z0-9._%+-]*@)"
    r"|\b(?=[0-9A-Fa-f]*[A-Fa-f])(?=[0-9A-Fa-f]*\d)[0-9A-Fa-f]{16,128}(?![A-Za-z0-9._%+-]*@)\b"
)
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_OATHWARD_TOKEN_RE = re.compile(
    r"\b(?:TOMB-[A-Z0-9]+-|ow-[a-z0-9]+-|OW-[A-Z0-9]+-|PSN-|KEY-|HITL-|MIAU-|C2PA-)[A-Za-z0-9_-]{6,}(?![A-Za-z0-9._%+-]*@)\b"
)

_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "aadhaar_spaced": re.compile(r"(?<!\d)[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}(?!\d)"),
    "aadhaar_unspaced": re.compile(r"(?<!\d)(?<!\d\.)[2-9]\d{11}(?!\d)"),
    "abha_formatted": re.compile(r"(?<!\d)\d{2}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)"),
    "abha_unspaced": re.compile(r"(?<!\d)(?<!\d\.)\d{14}(?!\d)"),
    "indian_mobile": re.compile(r"(?<!\d)(?<!\d\.)(?:\+91[\s-]?[6-9]\d{4}[\s-]?\d{5}|(?:\+91[\s-]?)?[6-9]\d{9})(?!\d)"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "pan": re.compile(r"(?<![0-9A-Za-z])[A-Z]{5}\d{4}[A-Z](?![0-9A-Za-z])"),
}


def _scan_pii_text(text: str) -> dict[str, Any]:
    """Scan text for suspected Indian/general PII while avoiding false positives on digests, UUIDs, OathWard tokens, and ISO dates."""
    if not text:
        return {"verified": True, "total_matches": 0, "suspected_raw_id_matches": 0, "categories": {}}

    # Mask known non-PII fixed-format cryptographic/temporal/OathWard tokens so numeric PII regexes do not false-positive
    masked = _ISO_TS_RE.sub(" <TS> ", text)
    masked = _UUID_RE.sub(" <UUID> ", masked)
    masked = _OATHWARD_TOKEN_RE.sub(" <TOKEN> ", masked)
    masked = _HEX_DIGEST_RE.sub(" <HEX> ", masked)

    # Track occupied spans so formatted ABHA/Aadhaar aren't double-counted by shorter sub-patterns
    counts: dict[str, int] = {}
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for name in (
        "abha_formatted",
        "abha_unspaced",
        "aadhaar_spaced",
        "aadhaar_unspaced",
        "indian_mobile",
        "email",
        "pan",
    ):
        pat = _PII_PATTERNS[name]
        for m in pat.finditer(masked):
            s, e = m.span()
            if _overlaps(s, e):
                continue
            occupied.append((s, e))
            cat = (
                "aadhaar"
                if name.startswith("aadhaar")
                else "abha"
                if name.startswith("abha")
                else name
            )
            counts[cat] = counts.get(cat, 0) + 1

    total = sum(counts.values())
    return {
        "verified": total == 0,
        "total_matches": total,
        "suspected_raw_id_matches": total,
        "categories": counts,
    }


def _find_placeholder_markers(obj: Any) -> list[str]:
    """Detect known hardcoded placeholder markers or placeholder SHA-256 digests anywhere in a JSON structure."""
    try:
        blob = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    except Exception:
        blob = str(obj)
    lower = blob.lower()
    found: list[str] = []
    for marker in _PLACEHOLDER_MARKERS:
        if marker in lower:
            found.append(marker)
    for digest, label in _PLACEHOLDER_SHA256.items():
        if digest in lower:
            found.append(label)
    return found


def _validate_iso_timestamp(
    ts: Any,
    label: str,
    max_future_skew_seconds: float = _DEFAULT_MAX_FUTURE_SKEW_SECONDS,
) -> tuple[bool, str | None]:
    """Validate an ISO-8601 timestamp is parseable, timezone-aware, >= year 2000, and not > 24h in the future."""
    if not isinstance(ts, str) or not ts.strip():
        return False, f"{label}: missing_or_empty_timestamp"
    raw = ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(raw)
    except ValueError:
        return False, f"{label}: invalid_iso_timestamp"
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return False, f"{label}: missing_timezone"
    parsed_utc = parsed.astimezone(dt.timezone.utc)
    if parsed_utc.year < 2000:
        return False, f"{label}: implausibly_old_timestamp"
    now_utc = dt.datetime.now(dt.timezone.utc)
    delta = (parsed_utc - now_utc).total_seconds()
    if delta > max_future_skew_seconds:
        return False, f"{label}: far_future_timestamp (+{int(delta)}s)"
    return True, None


def _check_timestamps(
    items: list[tuple[str, Any]],
    max_future_skew_seconds: float = _DEFAULT_MAX_FUTURE_SKEW_SECONDS,
) -> dict[str, Any]:
    errors: list[str] = []
    checked = 0
    for label, val in items:
        checked += 1
        ok, err = _validate_iso_timestamp(val, label, max_future_skew_seconds=max_future_skew_seconds)
        if not ok and err:
            errors.append(err)
    return {
        "verified": len(errors) == 0,
        "timestamps_checked": checked,
        "errors": errors,
    }


def _ec_on_curve(pt: tuple[int, int] | None) -> bool:
    if pt is None:
        return True
    x, y = pt
    return 0 <= x < _P and 0 <= y < _P and (y * y - (x * x * x + _A * x + _B)) % _P == 0


def _ec_neg(pt: tuple[int, int] | None) -> tuple[int, int] | None:
    return None if pt is None else (pt[0], (-pt[1]) % _P)


def _ec_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _P == 0:
            return None
        lam = (3 * x1 * x1 + _A) * pow((2 * y1) % _P, -1, _P) % _P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % _P, -1, _P) % _P
    x3 = (lam * lam - x1 - x2) % _P
    y3 = (lam * (x1 - x3) - y1) % _P
    return (x3, y3)


def _ec_sub(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    return _ec_add(p1, _ec_neg(p2))


def _jac_double(X1: int, Y1: int, Z1: int) -> tuple[int, int, int]:
    if Z1 == 0 or Y1 == 0:
        return (0, 1, 0)
    Y1_sq = (Y1 * Y1) % _P
    S = (4 * X1 * Y1_sq) % _P
    Z1_sq = (Z1 * Z1) % _P
    M = (3 * (X1 - Z1_sq) * (X1 + Z1_sq)) % _P
    X3 = (M * M - 2 * S) % _P
    Y3 = (M * (S - X3) - 8 * Y1_sq * Y1_sq) % _P
    Z3 = (2 * Y1 * Z1) % _P
    return (X3, Y3, Z3)


def _jac_add_affine(X1: int, Y1: int, Z1: int, x2: int, y2: int) -> tuple[int, int, int]:
    if Z1 == 0:
        return (x2, y2, 1)
    Z1_sq = (Z1 * Z1) % _P
    U2 = (x2 * Z1_sq) % _P
    S2 = (y2 * Z1 * Z1_sq) % _P
    H_diff = (U2 - X1) % _P
    R = (S2 - Y1) % _P
    if H_diff == 0:
        if R == 0:
            return _jac_double(X1, Y1, Z1)
        return (0, 1, 0)
    H2 = (H_diff * H_diff) % _P
    H3 = (H2 * H_diff) % _P
    X1H2 = (X1 * H2) % _P
    X3 = (R * R - H3 - 2 * X1H2) % _P
    Y3 = (R * (X1H2 - X3) - Y1 * H3) % _P
    Z3 = (H_diff * Z1) % _P
    return (X3, Y3, Z3)


def _ec_mul(k: int, pt: tuple[int, int] | None) -> tuple[int, int] | None:
    k %= _N
    if k == 0 or pt is None:
        return None
    x0, y0 = pt
    rX, rY, rZ = 0, 1, 0
    for bit_idx in range(k.bit_length() - 1, -1, -1):
        rX, rY, rZ = _jac_double(rX, rY, rZ)
        if (k >> bit_idx) & 1:
            rX, rY, rZ = _jac_add_affine(rX, rY, rZ, x0, y0)
    if rZ == 0:
        return None
    z_inv = pow(rZ, -1, _P)
    z_inv2 = (z_inv * z_inv) % _P
    z_inv3 = (z_inv2 * z_inv) % _P
    return ((rX * z_inv2) % _P, (rY * z_inv3) % _P)


def _h2c(label: bytes) -> tuple[int, int]:
    ctr = 0
    while True:
        h = hashlib.sha256(b"OathWard-ZK-H2C|" + ctr.to_bytes(4, "big") + label).digest()
        x = int.from_bytes(h, "big") % _P
        rhs = (pow(x, 3, _P) + _A * x + _B) % _P
        y = pow(rhs, (_P + 1) // 4, _P)
        if (y * y) % _P == rhs:
            return (x, y)
        ctr += 1


_H = _h2c(b"OathWard-Pedersen-H-v1")


def _parse_hex_uint(val: Any) -> int:
    if not isinstance(val, str) or not val:
        raise ValueError("Expected non-empty hex string.")
    s = val.strip()
    if s.startswith(("+", "-", "0x", "0X")):
        raise ValueError("Non-canonical hex encoding.")
    return int(s, 16)


def _parse_scalar(val: Any) -> int:
    sc = _parse_hex_uint(val)
    if not (0 <= sc < _N):
        raise ValueError("Scalar out of canonical range [0, N).")
    return sc


def _hex_to_pt(val: list[str] | None) -> tuple[int, int] | None:
    if val is None:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError("Invalid point encoding.")
    pt = (_parse_hex_uint(val[0]), _parse_hex_uint(val[1]))
    if not _ec_on_curve(pt):
        raise ValueError("Point not on P-256")
    return pt


def _fs(*items: Any) -> int:
    h = hashlib.sha256(b"OathWard-ZK-FS-v1|")
    for it in items:
        if isinstance(it, tuple) and len(it) == 2 and isinstance(it[0], int):
            h.update(f"{it[0]:064x}{it[1]:064x}|".encode("ascii"))
        elif it is None:
            h.update(b"INF|")
        else:
            h.update(f"{it}|".encode("utf-8"))
    return int.from_bytes(h.digest(), "big") % _N


def _canonical_record_bytes(record: Any) -> bytes:
    if isinstance(record, bytes):
        return record
    if isinstance(record, str):
        return record.encode("utf-8")
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _merkle_root_stdlib(records: list[Any], batch_id: str) -> str:
    if not records:
        raise ValueError("records must be non-empty")
    level = [
        hashlib.sha256(
            _MERKLE_LEAF_PREFIX + batch_id.encode("utf-8") + b"|" + _canonical_record_bytes(rec)
        ).digest()
        for rec in records
    ]
    while len(level) > 1:
        padded = level + [level[-1]] if len(level) % 2 == 1 else level
        level = [
            hashlib.sha256(_MERKLE_NODE_PREFIX + padded[i] + padded[i + 1]).digest()
            for i in range(0, len(padded), 2)
        ]
    return level[0].hex()


def _verify_merkle_inclusion_stdlib(
    proof: dict[str, Any],
    expected_root_sha256: str,
    expected_batch_id: str,
    expected_leaf_count: int,
) -> bool:
    try:
        if proof.get("protocol") != "SHA256-DomainSeparated-Merkle-v1":
            return False
        batch_id = str(proof.get("batch_id") or "")
        if batch_id != expected_batch_id:
            return False
        leaf_count = int(proof["leaf_count"])
        leaf_index = int(proof["leaf_index"])
        if leaf_count < 1 or leaf_count != expected_leaf_count or not (0 <= leaf_index < leaf_count):
            return False
        expected_depth = 0 if leaf_count == 1 else (leaf_count - 1).bit_length()
        auth_path = proof["auth_path"]
        if not isinstance(auth_path, list) or len(auth_path) != expected_depth:
            return False
        if int(proof.get("tree_depth", -1)) != expected_depth:
            return False
        if "sample_record" not in proof:
            return False

        cur = hashlib.sha256(
            _MERKLE_LEAF_PREFIX + batch_id.encode("utf-8") + b"|" + _canonical_record_bytes(proof["sample_record"])
        ).digest()
        if cur.hex() != str(proof.get("leaf_hash_sha256", "")):
            return False

        idx = leaf_index
        for step in auth_path:
            expected_pos = "right" if (idx & 1) == 0 else "left"
            if step.get("position") != expected_pos:
                return False
            sib = bytes.fromhex(str(step["sibling"]))
            if len(sib) != 32:
                return False
            if expected_pos == "right":
                cur = hashlib.sha256(_MERKLE_NODE_PREFIX + cur + sib).digest()
            else:
                cur = hashlib.sha256(_MERKLE_NODE_PREFIX + sib + cur).digest()
            idx >>= 1

        root_hex = cur.hex()
        return root_hex == str(proof.get("merkle_root_sha256", "")) and root_hex == expected_root_sha256
    except Exception:
        return False


def _verify_range(
    proof: dict[str, Any],
    expected_c: tuple[int, int] | None,
    expected_n_bits: int | None = None,
    expected_context: str | None = None,
) -> bool:
    try:
        n_bits = int(proof["n_bits"])
        # Hard soundness guard preventing mod-N wrap-around forgery
        if not (1 <= n_bits <= _MAX_SAFE_RANGE_BITS):
            return False
        if expected_n_bits is not None and n_bits != expected_n_bits:
            return False
        C_tot = _hex_to_pt(proof["commitment"])
        if C_tot != expected_c or not isinstance(proof.get("bit_proofs"), list) or len(proof["bit_proofs"]) != n_bits:
            return False
        ctx = str(proof.get("context", ""))
        if expected_context is not None and ctx != expected_context:
            return False
        agg = None
        for i, bp in enumerate(proof["bit_proofs"]):
            Ci = _hex_to_pt(bp["C"])
            T0 = _hex_to_pt(bp["T0"])
            T1 = _hex_to_pt(bp["T1"])
            if Ci is None or T0 is None or T1 is None:
                return False
            e0 = _parse_scalar(bp["e0"])
            e1 = _parse_scalar(bp["e1"])
            s0 = _parse_scalar(bp["s0"])
            s1 = _parse_scalar(bp["s1"])
            if (e0 + e1) % _N != _fs("bit-or", f"{ctx}:bit:{i}", Ci, T0, T1):
                return False
            if _ec_mul(s0, _H) != _ec_add(T0, _ec_mul(e0, Ci)):
                return False
            if _ec_mul(s1, _H) != _ec_add(T1, _ec_mul(e1, _ec_sub(Ci, _G))):
                return False
            agg = _ec_add(agg, _ec_mul(1 << i, Ci))
        return agg == C_tot
    except Exception:
        return False


def _verify_zero(proof: dict[str, Any], expected_context: str | None = None) -> bool:
    try:
        C = _hex_to_pt(proof["commitment"])
        T = _hex_to_pt(proof["T"])
        if C is None or T is None:
            return False
        s = _parse_scalar(proof["s"])
        ctx = str(proof.get("context", ""))
        if expected_context is not None and ctx != expected_context:
            return False
        e = _fs("zero", ctx, C, T)
        return _ec_mul(s, _H) == _ec_add(T, _ec_mul(e, C))
    except Exception:
        return False


def verify_zk_bundle_stdlib(zk: dict[str, Any]) -> dict[str, Any]:
    try:
        pub = zk["public_statements"]
        comms = zk["commitments"]
        proofs = zk["proofs"]
        batch_id = str(zk.get("batch_id") or "")
        C_k = _hex_to_pt(comms["C_k_min"])
        C_l = _hex_to_pt(comms["C_l_min"])
        C_leaks = _hex_to_pt(comms["C_pii_leaks"])
        C_eps = _hex_to_pt(comms["C_epsilon_spent_milli"])
        C_fair = _hex_to_pt(comms["C_fairness_delta_bps"])
        if C_k is None or C_l is None or C_leaks is None or C_eps is None or C_fair is None:
            return {"verified": False, "error": "degenerate_infinity_commitment"}
        k_thresh = int(pub["k_threshold"])
        l_thresh = int(pub["l_threshold"])
        eps_ceil_milli = int(pub["epsilon_ceiling_milli"])
        fair_thresh_bps = int(pub["fairness_threshold_bps"])
        pub_merkle_root = str(pub["merkle_root_sha256"])
        comm_merkle_root = str(comms["merkle_root_sha256"])
        merkle_leaf_count = int(pub["merkle_leaf_count"])
        if (
            k_thresh < 1
            or l_thresh < 1
            or eps_ceil_milli < 0
            or fair_thresh_bps < 0
            or int(pub.get("pii_leaks_required", -1)) != 0
            or len(pub_merkle_root) != 64
            or pub_merkle_root != comm_merkle_root
            or merkle_leaf_count < 1
        ):
            return {"verified": False, "error": "invalid_public_statements"}
        ctx_prefix = f"{batch_id}:{pub_merkle_root}"
        k_ok = _verify_range(
            proofs["zk_k_anonymity_range"],
            _ec_sub(C_k, _ec_mul(k_thresh, _G)),
            expected_n_bits=_ZK_K_RANGE_BITS,
            expected_context=f"{ctx_prefix}:k",
        )
        l_div_ok = _verify_range(
            proofs["zk_l_diversity_range"],
            _ec_sub(C_l, _ec_mul(l_thresh, _G)),
            expected_n_bits=_ZK_L_RANGE_BITS,
            expected_context=f"{ctx_prefix}:l",
        )
        leak_ok = (
            proofs["zk_zero_leak_schnorr"].get("commitment") == comms["C_pii_leaks"]
            and _verify_zero(proofs["zk_zero_leak_schnorr"], expected_context=f"{ctx_prefix}:leaks")
        )
        dp_ok = _verify_range(
            proofs["zk_dp_budget_range"],
            _ec_sub(_ec_mul(eps_ceil_milli, _G), C_eps),
            expected_n_bits=_ZK_DP_RANGE_BITS,
            expected_context=f"{ctx_prefix}:zkdp",
        )
        fair_ok = _verify_range(
            proofs["zk_fairness_delta_range"],
            _ec_sub(_ec_mul(fair_thresh_bps, _G), C_fair),
            expected_n_bits=_ZK_FAIRNESS_RANGE_BITS,
            expected_context=f"{ctx_prefix}:fairness",
        )
        merkle_ok = _verify_merkle_inclusion_stdlib(
            proofs["merkle_inclusion_proof"],
            expected_root_sha256=pub_merkle_root,
            expected_batch_id=batch_id,
            expected_leaf_count=merkle_leaf_count,
        )
        all_checks = [k_ok, l_div_ok, leak_ok, dp_ok, fair_ok, merkle_ok]
        return {
            "verified": bool(all(all_checks)),
            "k_ok": k_ok,
            "l_ok": l_div_ok,
            "zero_leak_ok": leak_ok,
            "zk_dp_ok": dp_ok,
            "fairness_ok": fair_ok,
            "merkle_ok": merkle_ok,
            "statements_verified_count": sum(1 for c in all_checks if c),
        }
    except Exception as exc:
        return {"verified": False, "error": type(exc).__name__}


def _validate_public_key_dict(pub: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Validate structure and raw byte lengths of an OathWard hybrid public key bundle."""
    if not isinstance(pub, dict):
        return None, "invalid_trusted_key"
    # Accept wrapped exports like {"public_key": {...}} or {"trusted_public_key": {...}}
    if "ed25519_public_b64" not in pub:
        if isinstance(pub.get("public_key"), dict):
            pub = pub["public_key"]
        elif isinstance(pub.get("trusted_public_key"), dict):
            pub = pub["trusted_public_key"]
    ed_b64 = pub.get("ed25519_public_b64")
    pq_b64 = pub.get("mldsa65_public_b64")
    if not isinstance(ed_b64, str) or not ed_b64 or not isinstance(pq_b64, str) or not pq_b64:
        return None, "invalid_trusted_key"
    try:
        ed_raw = base64.b64decode(ed_b64, validate=True)
        pq_raw = base64.b64decode(pq_b64, validate=True)
    except (binascii.Error, ValueError):
        return None, "invalid_trusted_key"
    if len(ed_raw) != _ED25519_PUB_BYTES or len(pq_raw) != _MLDSA65_PUB_BYTES:
        return None, "invalid_trusted_key"
    return pub, None


def load_trusted_key(source: dict[str, Any] | str | Path | None) -> tuple[dict[str, Any] | None, str | None]:
    """Load and validate a trusted hybrid PQ public key from a dict, JSON string, or file path."""
    if source is None:
        return None, None
    raw_obj: Any
    if isinstance(source, dict):
        raw_obj = source
    elif isinstance(source, Path):
        if not source.is_file():
            return None, f"trusted_key_not_found: {source}"
        try:
            raw_obj = json.loads(source.read_text(encoding="utf-8"))
        except Exception:
            return None, "invalid_trusted_key_json"
    elif isinstance(source, str):
        text = source.strip()
        if not text:
            return None, "invalid_trusted_key"
        if text.startswith("{"):
            try:
                raw_obj = json.loads(text)
            except Exception:
                return None, "invalid_trusted_key_json"
        else:
            p = Path(text)
            if not p.is_file():
                return None, f"trusted_key_not_found: {p}"
            try:
                raw_obj = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None, "invalid_trusted_key_json"
    else:
        return None, "invalid_trusted_key"
    return _validate_public_key_dict(raw_obj)


def _public_keys_match(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str | None]:
    """Check key_id (when present on both) and raw Ed25519 + ML-DSA-65 public key material equality."""
    aid, bid = a.get("key_id"), b.get("key_id")
    if aid and bid and str(aid) != str(bid):
        return False, "key_id_mismatch"
    if (
        a.get("ed25519_public_b64") != b.get("ed25519_public_b64")
        or a.get("mldsa65_public_b64") != b.get("mldsa65_public_b64")
    ):
        return False, "signer_key_mismatch"
    return True, None


def verify_pq_sig_if_available(
    obj: Any,
    sig_bundle: dict[str, Any],
    trusted_public_key: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify hybrid ML-DSA-65 + Ed25519 signature over canonical JSON.

    FAILS CLOSED on missing `cryptography` library, missing/empty signature fields,
    key_id mismatch, or signer public key mismatch.
    """
    if not isinstance(sig_bundle, dict) or not sig_bundle:
        return {"verified": False, "error": "missing_signature", "mode": "MISSING_SIGNATURE"}

    ed_sig_b64 = sig_bundle.get("ed25519_sig_b64")
    pq_sig_b64 = sig_bundle.get("mldsa65_sig_b64")
    if not isinstance(ed_sig_b64, str) or not ed_sig_b64.strip() or not isinstance(pq_sig_b64, str) or not pq_sig_b64.strip():
        return {"verified": False, "error": "missing_signature", "mode": "MISSING_SIGNATURE"}

    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    hash_ok = hashlib.sha256(canonical).hexdigest() == sig_bundle.get("message_sha256")

    embedded_pub = sig_bundle.get("public_key")
    if trusted_public_key is not None:
        pub, pk_err = _validate_public_key_dict(trusted_public_key)
        if pk_err or pub is None:
            return {"verified": False, "error": pk_err or "invalid_trusted_key", "mode": "INVALID_TRUSTED_KEY"}
        if pub.get("key_id") and sig_bundle.get("key_id") and str(pub["key_id"]) != str(sig_bundle["key_id"]):
            return {"verified": False, "error": "key_id_mismatch", "mode": "FULL_PQ_MLDSA65+ED25519"}
        if isinstance(embedded_pub, dict):
            ok_match, match_err = _public_keys_match(pub, embedded_pub)
            if not ok_match:
                return {"verified": False, "error": match_err, "mode": "FULL_PQ_MLDSA65+ED25519"}
    else:
        pub, pk_err = _validate_public_key_dict(embedded_pub)
        if pk_err or pub is None:
            return {"verified": False, "error": "missing_trusted_key", "mode": "MISSING_TRUSTED_KEY"}
        if pub.get("key_id") and sig_bundle.get("key_id") and str(pub["key_id"]) != str(sig_bundle["key_id"]):
            return {"verified": False, "error": "key_id_mismatch", "mode": "FULL_PQ_MLDSA65+ED25519"}

    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa
    except ImportError:
        return {
            "verified": False,
            "error": "cryptography_unavailable",
            "mode": "CRYPTOGRAPHY_UNAVAILABLE",
            "hash_verified": bool(hash_ok),
        }

    domain_msg = b"OathWard-HybridSig-v1|" + canonical
    ed_ok = False
    pq_ok = False
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(base64.b64decode(pub["ed25519_public_b64"], validate=True)).verify(
            base64.b64decode(ed_sig_b64, validate=True), domain_msg
        )
        ed_ok = True
    except Exception:
        ed_ok = False

    try:
        mldsa.MLDSA65PublicKey.from_public_bytes(base64.b64decode(pub["mldsa65_public_b64"], validate=True)).verify(
            base64.b64decode(pq_sig_b64, validate=True), domain_msg
        )
        pq_ok = True
    except AttributeError:
        return {
            "verified": False,
            "error": "cryptography_unavailable",
            "mode": "CRYPTOGRAPHY_UNAVAILABLE",
            "hash_verified": bool(hash_ok),
            "ed25519_verified": ed_ok,
        }
    except Exception:
        pq_ok = False

    all_ok = bool(hash_ok and ed_ok and pq_ok)
    res: dict[str, Any] = {
        "verified": all_ok,
        "hash_verified": bool(hash_ok),
        "ed25519_verified": ed_ok,
        "mldsa65_verified": pq_ok,
        "mode": "FULL_PQ_MLDSA65+ED25519",
        "key_id": pub.get("key_id") or sig_bundle.get("key_id"),
    }
    if not all_ok:
        if not hash_ok:
            res["error"] = "message_hash_mismatch"
        elif not ed_ok:
            res["error"] = "ed25519_signature_invalid"
        else:
            res["error"] = "mldsa65_signature_invalid"
    return res


def verify_worm_entries_stdlib(
    entries: list[dict[str, Any]],
    trusted_public_key: dict[str, Any] | None = None,
    *,
    allow_self_attested_demo: bool = False,
    max_future_skew_seconds: float = _DEFAULT_MAX_FUTURE_SKEW_SECONDS,
) -> dict[str, Any]:
    """Verify WORM audit ledger hash-chain continuity, timestamps, and mandatory PQ signatures."""
    if not isinstance(entries, list) or len(entries) == 0:
        return {"verified": False, "reason": "empty_worm_ledger", "entries_verified": 0, "unsigned_entries_count": 0}

    pinned_pub: dict[str, Any] | None = None
    if trusted_public_key is not None:
        pinned_pub, pk_err = _validate_public_key_dict(trusted_public_key)
        if pk_err or pinned_pub is None:
            return {"verified": False, "reason": pk_err or "invalid_trusted_key", "entries_verified": 0}

    prev = "0" * 64
    unsigned_seqs: list[int] = []
    ts_errors: list[str] = []
    first_failure: dict[str, Any] | None = None

    for idx, env in enumerate(entries, start=1):
        if not isinstance(env, dict):
            first_failure = first_failure or {"failed_at_seq": idx, "reason": "malformed_entry"}
            continue
        rec = env.get("record")
        if not isinstance(rec, dict):
            first_failure = first_failure or {"failed_at_seq": idx, "reason": "malformed_record"}
            continue
        if rec.get("seq") != idx or rec.get("prev_hash") != prev:
            first_failure = first_failure or {"failed_at_seq": idx, "reason": "chain_broken"}
        canonical = json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        calc = hashlib.sha256(canonical).hexdigest()
        if calc != env.get("entry_hash"):
            first_failure = first_failure or {"failed_at_seq": idx, "reason": "hash_mismatch"}

        ts_val = rec.get("timestamp_ist") or rec.get("timestamp")
        if ts_val is not None:
            ts_ok, ts_err = _validate_iso_timestamp(
                ts_val, f"worm[{idx}].timestamp", max_future_skew_seconds=max_future_skew_seconds
            )
            if not ts_ok and ts_err:
                ts_errors.append(ts_err)

        sig_b = env.get("pq_signature")
        if (
            not isinstance(sig_b, dict)
            or not sig_b
            or not str(sig_b.get("ed25519_sig_b64") or "").strip()
            or not str(sig_b.get("mldsa65_sig_b64") or "").strip()
        ):
            unsigned_seqs.append(idx)
            first_failure = first_failure or {"failed_at_seq": idx, "reason": "unsigned_worm_entry"}
            prev = calc
            continue

        if pinned_pub is None:
            if allow_self_attested_demo:
                emb, emb_err = _validate_public_key_dict(sig_b.get("public_key"))
                if emb_err or emb is None:
                    first_failure = first_failure or {"failed_at_seq": idx, "reason": "missing_trusted_key"}
                    prev = calc
                    continue
                pinned_pub = emb
            else:
                first_failure = first_failure or {"failed_at_seq": idx, "reason": "missing_trusted_key"}
                prev = calc
                continue

        if isinstance(sig_b.get("public_key"), dict):
            ok_match, match_err = _public_keys_match(pinned_pub, sig_b["public_key"])
            if not ok_match:
                first_failure = first_failure or {"failed_at_seq": idx, "reason": match_err}
                prev = calc
                continue

        sig_r = verify_pq_sig_if_available({"entry_hash": calc, "record": rec}, sig_b, trusted_public_key=pinned_pub)
        if not sig_r["verified"]:
            err = sig_r.get("error")
            reason = (
                "cryptography_unavailable"
                if err == "cryptography_unavailable"
                else "key_id_mismatch"
                if err == "key_id_mismatch"
                else "signer_key_mismatch"
                if err == "signer_key_mismatch"
                else "pq_signature_invalid"
            )
            first_failure = first_failure or {"failed_at_seq": idx, "reason": reason, "error": err}
        prev = calc

    if unsigned_seqs:
        return {
            "verified": False,
            "failed_at_seq": (first_failure or {}).get("failed_at_seq", unsigned_seqs[0]),
            "reason": "unsigned_worm_entry",
            "unsigned_entries_count": len(unsigned_seqs),
            "unsigned_seqs": unsigned_seqs,
            "entries_total": len(entries),
            "timestamp_errors": ts_errors,
        }

    if first_failure is not None:
        return {
            "verified": False,
            **first_failure,
            "unsigned_entries_count": 0,
            "entries_total": len(entries),
            "timestamp_errors": ts_errors,
        }

    if ts_errors:
        return {
            "verified": False,
            "reason": "timestamp_sanity_failed",
            "timestamp_errors": ts_errors,
            "unsigned_entries_count": 0,
            "entries_total": len(entries),
        }

    return {
        "verified": True,
        "entries_verified": len(entries),
        "unsigned_entries_count": 0,
        "signature_mode": "FULL_PQ_MLDSA65+ED25519",
        "key_id": (pinned_pub or {}).get("key_id"),
    }


def _resolve_trust_context(
    *,
    trusted_key: dict[str, Any] | str | Path | None,
    embedded_key: Any,
    has_signed_sections: bool,
    allow_self_attested_demo: bool,
    strict: bool,
) -> tuple[dict[str, Any] | None, str, dict[str, Any], list[str]]:
    """Resolve pinned vs self-attested key trust policy."""
    warnings: list[str] = []
    if trusted_key is not None:
        parsed, err = load_trusted_key(trusted_key)
        if err or parsed is None:
            return (
                None,
                "invalid_trusted_key",
                {"verified": False, "trust_mode": "invalid_trusted_key", "error": err or "invalid_trusted_key"},
                warnings,
            )
        if isinstance(embedded_key, dict):
            ok_match, match_err = _public_keys_match(parsed, embedded_key)
            if not ok_match:
                return (
                    parsed,
                    "pinned_trusted_key",
                    {
                        "verified": False,
                        "trust_mode": "pinned_trusted_key",
                        "error": match_err,
                        "pinned_key_id": parsed.get("key_id"),
                        "bundle_key_id": embedded_key.get("key_id"),
                    },
                    warnings,
                )
        return (
            parsed,
            "pinned_trusted_key",
            {
                "verified": True,
                "trust_mode": "pinned_trusted_key",
                "key_id": parsed.get("key_id"),
            },
            warnings,
        )

    # No explicit --trusted-key provided
    if isinstance(embedded_key, dict):
        parsed_emb, emb_err = _validate_public_key_dict(embedded_key)
        if not allow_self_attested_demo:
            return (
                None,
                "self_attested_untrusted",
                {
                    "verified": False,
                    "trust_mode": "self_attested_untrusted",
                    "error": "self_attested_key_rejected",
                    "bundle_key_id": embedded_key.get("key_id"),
                },
                warnings,
            )
        if strict:
            return (
                None,
                "self_attested_untrusted",
                {
                    "verified": False,
                    "trust_mode": "self_attested_untrusted",
                    "error": "self_attested_key_rejected",
                    "reason": "strict_mode_requires_pinned_trusted_key",
                    "bundle_key_id": embedded_key.get("key_id"),
                },
                warnings,
            )
        if emb_err or parsed_emb is None:
            return (
                None,
                "self_attested_untrusted",
                {"verified": False, "trust_mode": "self_attested_untrusted", "error": emb_err or "invalid_trusted_key"},
                warnings,
            )
        warnings.append(
            "self_attested_untrusted: verifying against bundle-embedded public key without external --trusted-key pinning"
        )
        return (
            parsed_emb,
            "self_attested_untrusted",
            {
                "verified": True,
                "trust_mode": "self_attested_untrusted",
                "key_id": parsed_emb.get("key_id"),
                "warning": "self_attested_key_not_externally_pinned",
            },
            warnings,
        )

    # No trusted key AND no embedded trusted_public_key
    if has_signed_sections and allow_self_attested_demo and not strict:
        warnings.append("self_attested_untrusted: no --trusted-key supplied; using signature-embedded public key")
        return (
            None,
            "self_attested_untrusted",
            {
                "verified": True,
                "trust_mode": "self_attested_untrusted",
                "warning": "self_attested_key_not_externally_pinned",
            },
            warnings,
        )
    return (
        None,
        "missing_trusted_key",
        {
            "verified": False,
            "trust_mode": "missing_trusted_key",
            "error": "missing_trusted_key",
        },
        warnings,
    )


def _check_envelope_key_ids(*ids: Any) -> bool:
    """Return False if any two non-empty key_id values disagree."""
    present = [str(x) for x in ids if x is not None and str(x).strip()]
    return len(set(present)) <= 1


def verify_judge_bundle(
    bundle: dict[str, Any],
    trusted_public_key: dict[str, Any] | str | Path | None = None,
    *,
    trusted_key: dict[str, Any] | str | Path | None = None,
    allow_self_attested_demo: bool = False,
    strict: bool = False,
    max_future_skew_seconds: float = _DEFAULT_MAX_FUTURE_SKEW_SECONDS,
) -> dict[str, Any]:
    """Verify every proof, signature, WORM ledger, C2PA manifest, timestamp, and zero-PII check in a Judge Bundle."""
    if not isinstance(bundle, dict):
        return {
            "oathward_verifier": _VERIFIER_VERSION,
            "overall_verified": False,
            "trust_mode": "invalid_bundle",
            "error": "invalid_bundle_type",
            "strict": bool(strict),
            "warnings": [],
            "checks_run": 0,
            "checks": {},
        }

    content_sections = (
        "zk_compliance_dp_proof",
        "worm_ledger_entries",
        "c2pa_manifest",
        "miau_certificate",
        "sanitized_samples",
    )
    if not any(k in bundle for k in content_sections):
        return {
            "oathward_verifier": _VERIFIER_VERSION,
            "overall_verified": False,
            "trust_mode": "missing_trusted_key" if trusted_public_key is None and trusted_key is None else "pinned_trusted_key",
            "error": "empty_bundle",
            "strict": bool(strict),
            "warnings": [],
            "checks_run": 0,
            "checks": {},
        }

    if trusted_public_key is not None and trusted_key is not None:
        return {
            "oathward_verifier": _VERIFIER_VERSION,
            "overall_verified": False,
            "trust_mode": "invalid_trusted_key",
            "error": "conflicting_trusted_key_arguments",
            "strict": bool(strict),
            "warnings": [],
            "checks_run": 0,
            "checks": {},
        }
    effective_trusted_arg = trusted_public_key if trusted_public_key is not None else trusted_key

    checks: dict[str, Any] = {}
    warnings: list[str] = []
    all_ok = True

    has_signed = any(k in bundle for k in ("worm_ledger_entries", "c2pa_manifest", "miau_certificate"))
    pinned_pub, trust_mode, trust_check, trust_warnings = _resolve_trust_context(
        trusted_key=effective_trusted_arg,
        embedded_key=bundle.get("trusted_public_key"),
        has_signed_sections=has_signed,
        allow_self_attested_demo=allow_self_attested_demo,
        strict=strict,
    )
    warnings.extend(trust_warnings)
    checks["key_trust"] = trust_check
    all_ok = all_ok and bool(trust_check["verified"])

    # If pinned_pub couldn't be resolved and self-attested mode is NOT allowed, avoid double-confusing fallback
    can_use_embedded_sig_key = allow_self_attested_demo and not strict
    # Track first self-attested signature key across sections so rogue key mixing is rejected
    active_sig_key: dict[str, Any] | None = pinned_pub

    def _pin_self_attested_from_sig(sig_obj: Any) -> dict[str, Any] | None:
        nonlocal active_sig_key
        if active_sig_key is not None:
            return active_sig_key
        if can_use_embedded_sig_key and isinstance(sig_obj, dict):
            emb, emb_err = _validate_public_key_dict(sig_obj.get("public_key"))
            if not emb_err and emb is not None:
                active_sig_key = emb
        return active_sig_key

    ts_items: list[tuple[str, Any]] = []

    if "zk_compliance_dp_proof" in bundle:
        r = verify_zk_bundle_stdlib(bundle["zk_compliance_dp_proof"])
        checks["zk_compliance_dp_proof"] = r
        all_ok = all_ok and bool(r["verified"])

    if "worm_ledger_entries" in bundle:
        entries = bundle["worm_ledger_entries"]
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            _pin_self_attested_from_sig(entries[0].get("pq_signature"))
        r = verify_worm_entries_stdlib(
            entries,
            trusted_public_key=active_sig_key,
            allow_self_attested_demo=can_use_embedded_sig_key,
            max_future_skew_seconds=max_future_skew_seconds,
        )
        checks["worm_ledger"] = r
        all_ok = all_ok and bool(r["verified"])
        if isinstance(entries, list):
            for idx, env in enumerate(entries, start=1):
                if isinstance(env, dict) and isinstance(env.get("record"), dict):
                    ts_val = env["record"].get("timestamp_ist") or env["record"].get("timestamp")
                    if ts_val is not None:
                        ts_items.append((f"worm[{idx}].timestamp", ts_val))

    if "c2pa_manifest" in bundle:
        m = bundle["c2pa_manifest"]
        if not isinstance(m, dict) or not isinstance(m.get("claim"), dict):
            r = {"verified": False, "error": "malformed_c2pa_manifest"}
        else:
            claim = m["claim"]
            sig_obj = m.get("signature") or {}
            if claim.get("created_at_ist") is not None:
                ts_items.append(("c2pa.created_at_ist", claim.get("created_at_ist")))
            for i, act in enumerate(claim.get("c2pa_actions") or []):
                if isinstance(act, dict) and act.get("when") is not None:
                    ts_items.append((f"c2pa.actions[{i}].when", act.get("when")))
            if active_sig_key is None and not can_use_embedded_sig_key:
                r = {"verified": False, "error": trust_check.get("error") or "missing_trusted_key"}
            else:
                _pin_self_attested_from_sig(sig_obj)
                if not _check_envelope_key_ids(
                    m.get("key_id"),
                    claim.get("key_id"),
                    sig_obj.get("key_id") if isinstance(sig_obj, dict) else None,
                    (active_sig_key or {}).get("key_id"),
                ):
                    r = {"verified": False, "error": "key_id_mismatch", "mode": "FULL_PQ_MLDSA65+ED25519"}
                else:
                    r = verify_pq_sig_if_available(claim, sig_obj, trusted_public_key=active_sig_key)
        checks["c2pa_manifest"] = r
        all_ok = all_ok and bool(r["verified"])

    if "miau_certificate" in bundle:
        c = bundle["miau_certificate"]
        if not isinstance(c, dict) or not isinstance(c.get("certificate"), dict):
            r = {"verified": False, "error": "malformed_miau_certificate"}
        else:
            cert = c["certificate"]
            sig_obj = c.get("signature") or {}
            if cert.get("erased_at_ist") is not None:
                ts_items.append(("miau.erased_at_ist", cert.get("erased_at_ist")))
            if active_sig_key is None and not can_use_embedded_sig_key:
                r = {"verified": False, "error": trust_check.get("error") or "missing_trusted_key"}
            else:
                _pin_self_attested_from_sig(sig_obj)
                if not _check_envelope_key_ids(
                    c.get("key_id"),
                    cert.get("key_id"),
                    sig_obj.get("key_id") if isinstance(sig_obj, dict) else None,
                    (active_sig_key or {}).get("key_id"),
                ):
                    r = {"verified": False, "error": "key_id_mismatch", "mode": "FULL_PQ_MLDSA65+ED25519"}
                else:
                    r = verify_pq_sig_if_available(cert, sig_obj, trusted_public_key=active_sig_key)
        checks["miau_certificate"] = r
        all_ok = all_ok and bool(r["verified"])

    if ts_items:
        ts_res = _check_timestamps(ts_items, max_future_skew_seconds=max_future_skew_seconds)
        checks["timestamp_sanity"] = ts_res
        all_ok = all_ok and bool(ts_res["verified"])

    # Scan all sanitized/public bundle sections for PII leaks (not only sanitized_samples)
    pii_target: dict[str, Any] = {}
    if "sanitized_samples" in bundle:
        pii_target["sanitized_samples"] = bundle["sanitized_samples"]
    if isinstance(bundle.get("c2pa_manifest"), dict) and isinstance(bundle["c2pa_manifest"].get("claim"), dict):
        pii_target["c2pa_claim"] = bundle["c2pa_manifest"]["claim"]
    if isinstance(bundle.get("miau_certificate"), dict) and isinstance(bundle["miau_certificate"].get("certificate"), dict):
        pii_target["miau_certificate"] = bundle["miau_certificate"]["certificate"]
    if isinstance(bundle.get("zk_compliance_dp_proof"), dict) and isinstance(bundle["zk_compliance_dp_proof"].get("public_statements"), dict):
        pii_target["zk_public_statements"] = bundle["zk_compliance_dp_proof"]["public_statements"]
    if isinstance(bundle.get("worm_ledger_entries"), list):
        pii_target["worm_records"] = [
            env.get("record") for env in bundle["worm_ledger_entries"] if isinstance(env, dict) and isinstance(env.get("record"), dict)
        ]

    if pii_target:
        pii_r = _scan_pii_text(json.dumps(pii_target, ensure_ascii=False))
        checks["zero_pii_sanity"] = pii_r
        all_ok = all_ok and bool(pii_r["verified"])

    if "zk_compliance_dp_proof" in bundle:
        zk_b = bundle["zk_compliance_dp_proof"]
        raw_pub = zk_b.get("public_statements") if isinstance(zk_b, dict) else None
        zk_pub = raw_pub if isinstance(raw_pub, dict) else {}
        leaf_cnt_raw = zk_pub.get("merkle_leaf_count")
        claims_batch = bool(zk_pub.get("merkle_root_sha256")) or (
            isinstance(leaf_cnt_raw, int) and not isinstance(leaf_cnt_raw, bool) and leaf_cnt_raw > 0
        )
        try:
            expected_cnt = int(zk_pub.get("merkle_leaf_count") or -1)
        except (TypeError, ValueError):
            expected_cnt = -1
        expected_root = str(zk_pub.get("merkle_root_sha256") or "")
        if "sanitized_samples" in bundle:
            samples = bundle["sanitized_samples"]
            zk_bid = str(zk_b.get("batch_id") or "") if isinstance(zk_b, dict) else ""
            if isinstance(samples, list) and len(samples) > 0:
                computed_root = _merkle_root_stdlib(samples, zk_bid)
                batch_ok = computed_root == expected_root and len(samples) == expected_cnt
            else:
                computed_root = ""
                batch_ok = False
            checks["merkle_full_batch_binding"] = {
                "verified": bool(batch_ok),
                "computed_merkle_root_sha256": computed_root,
                "committed_merkle_root_sha256": expected_root,
                "samples_count": len(samples) if isinstance(samples, list) else 0,
                "committed_leaf_count": expected_cnt,
            }
            all_ok = all_ok and bool(batch_ok)
        elif strict and claims_batch:
            checks["merkle_full_batch_binding"] = {
                "verified": False,
                "error": "missing_sanitized_samples_for_strict_batch_binding",
                "computed_merkle_root_sha256": "",
                "committed_merkle_root_sha256": expected_root,
                "samples_count": 0,
                "committed_leaf_count": expected_cnt,
            }
            all_ok = False

    # Check for hardcoded placeholder markers across the bundle
    placeholders = _find_placeholder_markers(bundle)
    if placeholders:
        warnings.append(f"placeholder_marker_detected: {', '.join(placeholders)}")
    placeholder_ok = (len(placeholders) == 0) if strict else True
    checks["placeholder_sanity"] = {
        "verified": bool(placeholder_ok),
        "markers_found": placeholders,
    }
    if strict and placeholders:
        all_ok = False

    if strict:
        if trust_mode != "pinned_trusted_key":
            all_ok = False
        if warnings:
            all_ok = False
        if (checks.get("worm_ledger") or {}).get("unsigned_entries_count", 0) > 0:
            all_ok = False

    # Build concise top-level error when verification failed
    top_error: str | None = None
    if not all_ok:
        for name, chk in checks.items():
            if isinstance(chk, dict) and chk.get("verified") is False:
                top_error = chk.get("error") or chk.get("reason") or f"{name}_failed"
                break

    result: dict[str, Any] = {
        "oathward_verifier": _VERIFIER_VERSION,
        "overall_verified": bool(all_ok and len(checks) > 0),
        "trust_mode": trust_mode,
        "strict": bool(strict),
        "warnings": warnings,
        "checks_run": len(checks),
        "checks": checks,
    }
    if top_error:
        result["error"] = top_error
    return result


def _is_forbidden_omop_column(col: str) -> bool:
    cl = col.strip().lower()
    return any(tok == cl or tok in cl for tok in _OMOP_FORBIDDEN_PII_COLUMNS)


def _table_stem_for_omop(name: str) -> str:
    stem = Path(name).stem.lower()
    return stem


def _arrow_type_may_contain_text(pa_type: Any, pa_types: Any) -> bool:
    if (
        pa_types.is_string(pa_type)
        or pa_types.is_large_string(pa_type)
        or pa_types.is_binary(pa_type)
        or pa_types.is_large_binary(pa_type)
        or pa_types.is_fixed_size_binary(pa_type)
    ):
        return True
    is_str_view = getattr(pa_types, "is_string_view", None)
    is_bin_view = getattr(pa_types, "is_binary_view", None)
    if (callable(is_str_view) and is_str_view(pa_type)) or (callable(is_bin_view) and is_bin_view(pa_type)):
        return True
    is_list_view = getattr(pa_types, "is_list_view", None)
    is_large_list_view = getattr(pa_types, "is_large_list_view", None)
    if (
        pa_types.is_dictionary(pa_type)
        or pa_types.is_list(pa_type)
        or pa_types.is_large_list(pa_type)
        or pa_types.is_fixed_size_list(pa_type)
        or (callable(is_list_view) and is_list_view(pa_type))
        or (callable(is_large_list_view) and is_large_list_view(pa_type))
    ):
        return _arrow_type_may_contain_text(pa_type.value_type, pa_types)
    if pa_types.is_struct(pa_type):
        return any(_arrow_type_may_contain_text(child.type, pa_types) for child in pa_type)
    if pa_types.is_map(pa_type):
        return _arrow_type_may_contain_text(pa_type.key_type, pa_types) or _arrow_type_may_contain_text(
            pa_type.item_type, pa_types
        )
    return False


def _extract_arrow_text_fragments(val: Any, out: list[str]) -> None:
    if val is None:
        return
    if isinstance(val, str):
        out.append(val)
    elif isinstance(val, (bytes, bytearray, memoryview)):
        out.append(bytes(val).decode("utf-8", errors="replace"))
    elif isinstance(val, dict):
        for k, v in val.items():
            _extract_arrow_text_fragments(k, out)
            _extract_arrow_text_fragments(v, out)
    elif isinstance(val, (list, tuple)):
        for item in val:
            _extract_arrow_text_fragments(item, out)


def verify_omop_output(
    target: str | Path,
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Verify OMOP CDM v5.4 Parquet/JSON export files exist, match non-PII schemas, and contain no PII leaks."""
    path = Path(target)
    if not path.exists():
        return {"verified": False, "error": f"omop_path_not_found: {path}", "tables_checked": 0}

    files: list[Path] = []
    if path.is_file():
        if path.suffix.lower() not in (".parquet", ".json"):
            return {"verified": False, "error": f"unsupported_omop_file_type: {path.suffix}", "tables_checked": 0}
        files = [path]
    else:
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in (".parquet", ".json")
        )
        if not files:
            return {"verified": False, "error": "no_omop_files_found", "tables_checked": 0}

    warnings: list[str] = []
    forbidden_cols: list[dict[str, str]] = []
    schema_mismatches: list[dict[str, Any]] = []
    pii_hits_by_table: dict[str, dict[str, int]] = {}
    table_details: dict[str, dict[str, Any]] = {}
    found_table_names: set[str] = set()
    total_rows = 0
    total_pii = 0

    pq_mod = None
    pa_types = None
    if any(f.suffix.lower() == ".parquet" for f in files):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_mod = pq
            pa_types = pa.types
        except ImportError:
            return {
                "verified": False,
                "error": "pyarrow_unavailable",
                "tables_checked": 0,
                "warnings": ["pyarrow is required to verify .parquet OMOP files"],
            }

    for f in files:
        if f.suffix.lower() == ".parquet":
            assert pq_mod is not None and pa_types is not None
            try:
                tbl = pq_mod.read_table(f)
            except Exception as exc:
                return {"verified": False, "error": f"parquet_read_failed: {f.name} ({type(exc).__name__})"}
            tname = _table_stem_for_omop(f.name)
            found_table_names.add(tname)
            cols = list(tbl.column_names)
            t_rows = int(tbl.num_rows)
            total_rows += t_rows

            bad_cols = [c for c in cols if _is_forbidden_omop_column(c)]
            for c in bad_cols:
                forbidden_cols.append({"table": f.name, "column": c})

            expected = _OMOP_EXPECTED_TABLES.get(tname)
            missing_cols = sorted(expected - set(cols)) if expected else []
            if missing_cols:
                schema_mismatches.append({"table": f.name, "missing_columns": missing_cols})

            t_cats: dict[str, int] = {}
            for field in tbl.schema:
                if _arrow_type_may_contain_text(field.type, pa_types):
                    col_vals = tbl.column(field.name).to_pylist()
                    fragments: list[str] = []
                    _extract_arrow_text_fragments(col_vals, fragments)
                    if fragments:
                        joined = " | ".join(fragments)
                        scan = _scan_pii_text(joined)
                        if scan["total_matches"] > 0:
                            for cat, cnt in scan["categories"].items():
                                t_cats[cat] = t_cats.get(cat, 0) + cnt
            t_pii = sum(t_cats.values())
            total_pii += t_pii
            if t_pii:
                pii_hits_by_table[f.name] = t_cats
            table_details[f.name] = {
                "rows": t_rows,
                "columns": cols,
                "missing_expected_columns": missing_cols,
                "forbidden_pii_columns": bad_cols,
                "pii_matches": t_pii,
            }
        else:
            # JSON OMOP export (either dict of table->rows, list of row dicts, or single dict)
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception as exc:
                return {"verified": False, "error": f"json_read_failed: {f.name} ({type(exc).__name__})"}
            tables_map: dict[str, list[dict[str, Any]]] = {}
            if isinstance(data, list):
                tables_map[_table_stem_for_omop(f.name)] = [r for r in data if isinstance(r, dict)]
            elif isinstance(data, dict):
                list_vals = {k: v for k, v in data.items() if isinstance(v, list) and all(isinstance(x, dict) for x in v)}
                if list_vals:
                    for k, v in list_vals.items():
                        tables_map[_table_stem_for_omop(k)] = v
                else:
                    # Skip non-OMOP metadata JSON like croissant.json with warning
                    if f.name.lower() in ("croissant.json", "aikosh_card.json", "manifest.json"):
                        warnings.append(f"skipped_non_table_json: {f.name}")
                        continue
                    tables_map[_table_stem_for_omop(f.name)] = [data]

            for tname, rows in tables_map.items():
                found_table_names.add(tname)
                cols_set: set[str] = set()
                for row in rows:
                    cols_set.update(str(k) for k in row.keys())
                cols = sorted(cols_set)
                bad_cols = [c for c in cols if _is_forbidden_omop_column(c)]
                for c in bad_cols:
                    forbidden_cols.append({"table": tname, "column": c})
                expected = _OMOP_EXPECTED_TABLES.get(tname)
                missing_cols = sorted(expected - cols_set) if expected else []
                if missing_cols:
                    schema_mismatches.append({"table": tname, "missing_columns": missing_cols})
                scan = _scan_pii_text(json.dumps(rows, ensure_ascii=False))
                t_pii = scan["total_matches"]
                total_pii += t_pii
                if t_pii:
                    pii_hits_by_table[tname] = scan["categories"]
                total_rows += len(rows)
                table_details[tname] = {
                    "rows": len(rows),
                    "columns": cols,
                    "missing_expected_columns": missing_cols,
                    "forbidden_pii_columns": bad_cols,
                    "pii_matches": t_pii,
                }

    recognized = sorted(found_table_names & set(_OMOP_EXPECTED_TABLES.keys()))
    missing_tables = sorted(set(_OMOP_EXPECTED_TABLES.keys()) - found_table_names) if path.is_dir() else []
    if not recognized:
        warnings.append("no_standard_omop_table_names_detected")
    if missing_tables:
        warnings.append(f"missing_omop_tables: {', '.join(missing_tables)}")
    if schema_mismatches:
        warnings.append(f"omop_schema_mismatches: {len(schema_mismatches)}")

    verified = (
        len(table_details) > 0
        and len(forbidden_cols) == 0
        and total_pii == 0
        and len(schema_mismatches) == 0
    )
    if strict and (missing_tables or not recognized or warnings):
        verified = False

    res: dict[str, Any] = {
        "verified": bool(verified),
        "path": str(path),
        "tables_checked": len(table_details),
        "recognized_omop_tables": recognized,
        "missing_expected_tables": missing_tables,
        "total_rows": total_rows,
        "forbidden_pii_columns": forbidden_cols,
        "schema_mismatches": schema_mismatches,
        "pii_leaks_detected": total_pii,
        "pii_hits_by_table": pii_hits_by_table,
        "warnings": warnings,
        "tables": table_details,
    }
    if not verified:
        if forbidden_cols:
            res["error"] = "forbidden_pii_column_detected"
        elif total_pii > 0:
            res["error"] = "omop_pii_leak_detected"
        elif schema_mismatches:
            res["error"] = "omop_schema_mismatch"
        elif strict and missing_tables:
            res["error"] = "missing_expected_omop_tables"
        else:
            res["error"] = "omop_verification_failed"
    return res


def _safe_zlib_decompress(data: bytes, max_bytes: int = 4 * 1024 * 1024) -> bytes:
    """Decompress zlib stream with a hard upper size limit to guard against decompression bombs."""
    decomp = zlib.decompressobj()
    out = decomp.decompress(data, max_bytes + 1)
    if len(out) > max_bytes or decomp.unconsumed_tail:
        return b""
    return out


def _extract_c2pa_from_png(raw: bytes) -> dict[str, Any] | None:
    """Inspect PNG tEXt/iTXt/zTXt/caBX chunks for an embedded OathWard C2PA JSON manifest."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos = 8
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(raw):
            break
        chunk = raw[data_start:data_end]
        pos = data_end + 4
        if ctype in (b"tEXt", b"iTXt", b"zTXt", b"caBX"):
            candidates: list[bytes] = []
            if ctype == b"tEXt" and b"\x00" in chunk:
                _, val = chunk.split(b"\x00", 1)
                candidates.append(val)
            elif ctype == b"zTXt" and b"\x00" in chunk:
                _, rest = chunk.split(b"\x00", 1)
                if rest and rest[0] == 0:
                    try:
                        dec = _safe_zlib_decompress(rest[1:])
                        if dec:
                            candidates.append(dec)
                    except Exception:
                        pass
            elif ctype == b"iTXt":
                parts = chunk.split(b"\x00", 5)
                if len(parts) == 6:
                    comp_flag = parts[1][:1]
                    text_bytes = parts[5]
                    if comp_flag == b"\x01":
                        try:
                            text_bytes = _safe_zlib_decompress(text_bytes)
                        except Exception:
                            text_bytes = b""
                    if text_bytes:
                        candidates.append(text_bytes)
            else:
                candidates.append(chunk)
            for cand in candidates:
                if b"oathward.c2pa" in cand or (b'"claim"' in cand and b'"signature"' in cand):
                    try:
                        obj = json.loads(cand.decode("utf-8"))
                        if isinstance(obj, dict) and "claim" in obj and "signature" in obj:
                            return obj
                    except Exception:
                        pass
    return None


def _extract_c2pa_from_bytes(raw: bytes) -> dict[str, Any] | None:
    """Best-effort extraction of an embedded OathWard C2PA JSON manifest from PDF/binary bytes."""
    png_hit = _extract_c2pa_from_png(raw)
    if png_hit is not None:
        return png_hit
    needle = b"oathward.c2pa.clinical-provenance/v1"
    decoder = json.JSONDecoder()
    search_pos = 0
    while True:
        idx = raw.find(needle, search_pos)
        if idx == -1:
            return None
        # Walk backwards to nearest '{' starting a manifest dict and attempt balanced JSON decode
        search_start = max(0, idx - 4096)
        for start in range(idx, search_start - 1, -1):
            if raw[start : start + 1] == b"{":
                try:
                    text = raw[start : start + 65536].decode("utf-8", errors="ignore")
                    obj, _ = decoder.raw_decode(text)
                    if isinstance(obj, dict) and "claim" in obj and "signature" in obj:
                        return obj
                except Exception:
                    continue
        search_pos = idx + len(needle)


def verify_c2pa_file(
    target: str | Path,
    *,
    trusted_key: dict[str, Any] | str | Path | None = None,
    allow_self_attested_demo: bool = False,
    strict: bool = False,
    max_future_skew_seconds: float = _DEFAULT_MAX_FUTURE_SKEW_SECONDS,
) -> dict[str, Any]:
    """Verify a C2PA PQ-signed manifest JSON file or a media file (sidecar/embedded manifest)."""
    path = Path(target)
    if not path.is_file():
        return {"verified": False, "error": f"c2pa_file_not_found: {path}"}

    manifest: dict[str, Any] | None = None
    source_kind = "standalone_json"
    media_bytes: bytes | None = None

    if path.suffix.lower() == ".json":
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {"verified": False, "error": "invalid_c2pa_json"}
        if isinstance(manifest, dict) and "c2pa_manifest" in manifest and "claim" not in manifest:
            manifest = manifest["c2pa_manifest"]
    else:
        media_bytes = path.read_bytes()
        sidecar_candidates = [
            Path(str(path) + ".c2pa.json"),
            Path(str(path) + ".manifest.json"),
            path.with_suffix(".c2pa.json"),
        ]
        for sc in sidecar_candidates:
            if sc.is_file():
                try:
                    sc_obj = json.loads(sc.read_text(encoding="utf-8"))
                except Exception:
                    return {"verified": False, "error": f"invalid_c2pa_sidecar_json: {sc.name}"}
                if not isinstance(sc_obj, dict):
                    return {"verified": False, "error": f"invalid_c2pa_sidecar_json: {sc.name}"}
                if "c2pa_manifest" in sc_obj and "claim" not in sc_obj:
                    sc_obj = sc_obj["c2pa_manifest"]
                manifest = sc_obj
                source_kind = f"sidecar:{sc.name}"
                break
        if manifest is None:
            embedded = _extract_c2pa_from_bytes(media_bytes)
            if embedded is not None:
                manifest = embedded
                source_kind = "embedded_metadata"

    if not isinstance(manifest, dict) or not isinstance(manifest.get("claim"), dict):
        return {
            "verified": False,
            "error": "c2pa_manifest_not_found",
            "path": str(path),
        }

    claim = manifest["claim"]
    sig = manifest.get("signature") or {}
    pinned_pub, trust_mode, trust_check, warnings = _resolve_trust_context(
        trusted_key=trusted_key,
        embedded_key=sig.get("public_key") if isinstance(sig, dict) else None,
        has_signed_sections=True,
        allow_self_attested_demo=allow_self_attested_demo,
        strict=strict,
    )

    all_ok = bool(trust_check["verified"])
    if pinned_pub is None and not (allow_self_attested_demo and not strict):
        sig_res: dict[str, Any] = {"verified": False, "error": trust_check.get("error") or "missing_trusted_key"}
    elif not _check_envelope_key_ids(
        manifest.get("key_id"),
        claim.get("key_id"),
        sig.get("key_id") if isinstance(sig, dict) else None,
        (pinned_pub or {}).get("key_id"),
    ):
        sig_res = {"verified": False, "error": "key_id_mismatch", "mode": "FULL_PQ_MLDSA65+ED25519"}
    else:
        sig_res = verify_pq_sig_if_available(claim, sig, trusted_public_key=pinned_pub)
    all_ok = all_ok and bool(sig_res["verified"])

    ts_items: list[tuple[str, Any]] = []
    if claim.get("created_at_ist") is not None:
        ts_items.append(("c2pa.created_at_ist", claim.get("created_at_ist")))
    for i, act in enumerate(claim.get("c2pa_actions") or []):
        if isinstance(act, dict) and act.get("when") is not None:
            ts_items.append((f"c2pa.actions[{i}].when", act.get("when")))
    ts_res = _check_timestamps(ts_items, max_future_skew_seconds=max_future_skew_seconds) if ts_items else {
        "verified": True,
        "timestamps_checked": 0,
        "errors": [],
    }
    all_ok = all_ok and bool(ts_res["verified"])

    # Sidecar media byte binding check (SHA-256 + byte length when declared)
    binding_res: dict[str, Any] = {"checked": False, "verified": True}
    if media_bytes is not None and source_kind.startswith("sidecar:"):
        actual_sha = hashlib.sha256(media_bytes).hexdigest()
        binding_block = claim.get("sanitized_asset_binding") or {}
        expected_sha = str(binding_block.get("sanitized_asset_sha256") or "")
        expected_len = binding_block.get("sanitized_asset_bytes")
        len_ok = expected_len is None or (isinstance(expected_len, int) and not isinstance(expected_len, bool) and expected_len == len(media_bytes))
        match = bool(expected_sha) and actual_sha == expected_sha and len_ok
        binding_res = {
            "checked": True,
            "verified": match,
            "actual_sha256": actual_sha,
            "expected_sha256": expected_sha,
            "actual_bytes": len(media_bytes),
            "expected_bytes": expected_len,
            "length_verified": len_ok,
        }
        all_ok = all_ok and match
    elif media_bytes is not None and source_kind == "embedded_metadata":
        warnings.append("embedded_manifest_raw_byte_binding_not_applicable_after_embedding")

    pii_res = _scan_pii_text(json.dumps(claim, ensure_ascii=False))
    all_ok = all_ok and bool(pii_res["verified"])

    placeholders = _find_placeholder_markers(manifest)
    if placeholders:
        warnings.append(f"placeholder_marker_detected: {', '.join(placeholders)}")
    if strict and (placeholders or warnings or trust_mode != "pinned_trusted_key"):
        all_ok = False

    res: dict[str, Any] = {
        "verified": bool(all_ok),
        "path": str(path),
        "source_kind": source_kind,
        "manifest_id": manifest.get("manifest_id"),
        "asset_type": claim.get("asset_type"),
        "trust_mode": trust_mode,
        "strict": bool(strict),
        "key_trust": trust_check,
        "signature_check": sig_res,
        "timestamp_sanity": ts_res,
        "asset_hash_binding": binding_res,
        "zero_pii_sanity": pii_res,
        "placeholder_markers": placeholders,
        "warnings": warnings,
    }
    if not all_ok:
        res["error"] = (
            sig_res.get("error")
            or trust_check.get("error")
            or (
                "c2pa_asset_length_mismatch"
                if binding_res.get("checked") and not binding_res.get("length_verified", True)
                else "c2pa_asset_hash_mismatch"
                if binding_res.get("checked") and not binding_res.get("verified")
                else None
            )
            or ("timestamp_sanity_failed" if not ts_res["verified"] else None)
            or ("pii_leak_in_c2pa_claim" if not pii_res["verified"] else None)
            or ("placeholder_marker_detected" if strict and placeholders else None)
            or ("strict_mode_warnings_present" if strict and warnings else None)
            or "c2pa_verification_failed"
        )
    return res


def _format_summary_table(report: dict[str, Any]) -> str:
    """Render a crisp, structured human-readable summary table for CLI output."""
    lines: list[str] = []
    width = 84
    sep = "=" * width
    dash = "-" * width
    overall = "PASS" if report.get("overall_verified") else "FAIL"
    trust_mode = str(report.get("trust_mode") or "n/a")
    strict_lbl = "ON" if report.get("strict") else "OFF"

    lines.append(sep)
    lines.append(f"  OATHWARD OFFLINE VERIFIER ({_VERIFIER_VERSION})  |  RESULT: {overall}")
    lines.append(f"  Trust Mode: {trust_mode:<30} |  Strict: {strict_lbl}")
    lines.append(sep)
    lines.append(f"  {'CHECK':<32} {'STATUS':<8} DETAILS")
    lines.append(dash)

    def _row(name: str, status: str, detail: str) -> None:
        lines.append(f"  {name:<32} {status:<8} {detail}")

    bundle_res = report.get("bundle_verification")
    if isinstance(bundle_res, dict):
        for cname, cdata in (bundle_res.get("checks") or {}).items():
            ok = bool(cdata.get("verified"))
            status = "PASS" if ok else "FAIL"
            if ok and cname == "key_trust" and cdata.get("trust_mode") == "self_attested_untrusted":
                status = "WARN"
            elif ok and cname == "placeholder_sanity" and (cdata.get("markers_found") or []):
                status = "WARN"
            detail_parts: list[str] = []
            if cname == "key_trust":
                detail_parts.append(str(cdata.get("trust_mode") or ""))
                if cdata.get("key_id"):
                    detail_parts.append(f"key_id={cdata['key_id']}")
                if cdata.get("error"):
                    detail_parts.append(f"error={cdata['error']}")
            elif cname == "zk_compliance_dp_proof":
                if "statements_verified_count" in cdata:
                    detail_parts.append(f"{cdata['statements_verified_count']}/6 statements")
                if cdata.get("error"):
                    detail_parts.append(f"error={cdata['error']}")
            elif cname == "worm_ledger":
                if "entries_verified" in cdata:
                    detail_parts.append(f"{cdata['entries_verified']} entries (0 unsigned)")
                elif "unsigned_entries_count" in cdata and cdata["unsigned_entries_count"]:
                    detail_parts.append(f"unsigned={cdata['unsigned_entries_count']} seqs={cdata.get('unsigned_seqs')}")
                if cdata.get("reason"):
                    detail_parts.append(f"reason={cdata['reason']}")
            elif cname in ("c2pa_manifest", "miau_certificate"):
                if cdata.get("mode"):
                    detail_parts.append(str(cdata["mode"]))
                if cdata.get("key_id"):
                    detail_parts.append(f"key_id={cdata['key_id']}")
                if cdata.get("error"):
                    detail_parts.append(f"error={cdata['error']}")
            elif cname == "merkle_full_batch_binding":
                detail_parts.append(
                    f"samples={cdata.get('samples_count')}/{cdata.get('committed_leaf_count')}"
                )
            elif cname == "zero_pii_sanity":
                cnt = cdata.get("total_matches", cdata.get("suspected_raw_id_matches", 0))
                cats = cdata.get("categories") or {}
                detail_parts.append(f"matches={cnt}" + (f" ({cats})" if cats else ""))
            elif cname == "timestamp_sanity":
                detail_parts.append(f"checked={cdata.get('timestamps_checked', 0)}")
                if cdata.get("errors"):
                    detail_parts.append(f"errors={len(cdata['errors'])}")
            elif cname == "placeholder_sanity":
                markers = cdata.get("markers_found") or []
                detail_parts.append("clean" if not markers else f"found={', '.join(markers)}")
            _row(cname, status, " | ".join(p for p in detail_parts if p))

    omop_res = report.get("omop_verification")
    if isinstance(omop_res, dict):
        detail = f"tables={omop_res.get('tables_checked', 0)} rows={omop_res.get('total_rows', 0)} pii={omop_res.get('pii_leaks_detected', 0)}"
        if omop_res.get("error"):
            detail += f" | error={omop_res['error']}"
        _row("omop_cdm_export", "PASS" if omop_res.get("verified") else "FAIL", detail)

    c2pa_res = report.get("c2pa_file_verification")
    if isinstance(c2pa_res, dict):
        detail = f"source={c2pa_res.get('source_kind', 'n/a')}"
        if c2pa_res.get("error"):
            detail += f" | error={c2pa_res['error']}"
        elif c2pa_res.get("signature_check", {}).get("mode"):
            detail += f" | {c2pa_res['signature_check']['mode']}"
        _row("c2pa_file", "PASS" if c2pa_res.get("verified") else "FAIL", detail)

    warnings = report.get("warnings") or []
    if warnings:
        lines.append(dash)
        lines.append("  WARNINGS:")
        for w in warnings:
            lines.append(f"    - {w}")

    lines.append(sep)
    if report.get("error"):
        lines.append(f"  ERROR: {report['error']}")
        lines.append(sep)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OathWard Standalone Offline Judge Verification CLI (v2.0)")
    parser.add_argument("--bundle", help="Path to JSON judge verification bundle")
    parser.add_argument("--trusted-key", help="Path to trusted public key JSON file, or inline JSON string")
    parser.add_argument(
        "--allow-self-attested-demo",
        action="store_true",
        help="Opt-in for demo bundles carrying self-attested keys (marks trust_mode=self_attested_untrusted; fails under --strict)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on non-pinned trust_mode, any warning, unsigned WORM entries, or hardcoded placeholder markers",
    )
    parser.add_argument("--verify-omop", help="Verify OMOP CDM v5.4 Parquet/JSON directory or file for schema & PII leaks")
    parser.add_argument("--verify-c2pa-file", help="Verify C2PA PQ-signed manifest JSON or media file (sidecar/embedded)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output structured JSON instead of summary table")
    parser.add_argument(
        "--max-future-skew-hours",
        type=float,
        default=24.0,
        help="Maximum allowed future timestamp skew in hours (default: 24)",
    )
    args = parser.parse_args(argv)

    if not args.bundle and not args.verify_omop and not args.verify_c2pa_file:
        parser.error("Provide at least one of --bundle, --verify-omop, or --verify-c2pa-file.")

    max_skew_s = max(0.0, float(args.max_future_skew_hours) * 3600.0)
    combined_warnings: list[str] = []
    overall_ok = True
    primary_trust_mode: str | None = None
    top_error: str | None = None

    bundle_result: dict[str, Any] | None = None
    omop_result: dict[str, Any] | None = None
    c2pa_result: dict[str, Any] | None = None

    if args.bundle:
        bundle_path = Path(args.bundle)
        if not bundle_path.is_file():
            err_obj = {"ok": False, "overall_verified": False, "error": f"Bundle not found: {bundle_path}"}
            if args.as_json:
                sys.stdout.write(json.dumps(err_obj, indent=2) + "\n")
            else:
                sys.stderr.write(f"ERROR: Bundle not found: {bundle_path}\n")
            return 2
        try:
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        except Exception as exc:
            err_obj = {"ok": False, "overall_verified": False, "error": f"Invalid bundle JSON: {type(exc).__name__}"}
            if args.as_json:
                sys.stdout.write(json.dumps(err_obj, indent=2) + "\n")
            else:
                sys.stderr.write(f"ERROR: Invalid bundle JSON: {type(exc).__name__}\n")
            return 2
        bundle_result = verify_judge_bundle(
            bundle,
            trusted_key=args.trusted_key,
            allow_self_attested_demo=bool(args.allow_self_attested_demo),
            strict=bool(args.strict),
            max_future_skew_seconds=max_skew_s,
        )
        overall_ok = overall_ok and bool(bundle_result["overall_verified"])
        primary_trust_mode = bundle_result.get("trust_mode")
        combined_warnings.extend(bundle_result.get("warnings") or [])
        if not top_error and bundle_result.get("error"):
            top_error = bundle_result["error"]

    if args.verify_omop:
        omop_result = verify_omop_output(args.verify_omop, strict=bool(args.strict))
        overall_ok = overall_ok and bool(omop_result["verified"])
        combined_warnings.extend(omop_result.get("warnings") or [])
        if not top_error and omop_result.get("error"):
            top_error = omop_result["error"]

    if args.verify_c2pa_file:
        c2pa_result = verify_c2pa_file(
            args.verify_c2pa_file,
            trusted_key=args.trusted_key,
            allow_self_attested_demo=bool(args.allow_self_attested_demo),
            strict=bool(args.strict),
            max_future_skew_seconds=max_skew_s,
        )
        overall_ok = overall_ok and bool(c2pa_result["verified"])
        if primary_trust_mode is None:
            primary_trust_mode = c2pa_result.get("trust_mode")
        combined_warnings.extend(c2pa_result.get("warnings") or [])
        if not top_error and c2pa_result.get("error"):
            top_error = c2pa_result["error"]

    if args.strict and combined_warnings:
        overall_ok = False
        top_error = top_error or "strict_mode_warnings_present"

    # Keep top-level schema backward-compatible when only --bundle is invoked with --json
    if bundle_result is not None and omop_result is None and c2pa_result is None:
        out_payload: dict[str, Any] = dict(bundle_result)
        out_payload["overall_verified"] = bool(overall_ok)
        if top_error:
            out_payload["error"] = top_error
    else:
        out_payload = {
            "oathward_verifier": _VERIFIER_VERSION,
            "overall_verified": bool(overall_ok),
            "trust_mode": primary_trust_mode or "not_applicable",
            "strict": bool(args.strict),
            "warnings": combined_warnings,
        }
        if bundle_result is not None:
            out_payload["bundle_verification"] = bundle_result
        if omop_result is not None:
            out_payload["omop_verification"] = omop_result
        if c2pa_result is not None:
            out_payload["c2pa_file_verification"] = c2pa_result
        if top_error:
            out_payload["error"] = top_error

    if args.as_json:
        sys.stdout.write(json.dumps(out_payload, indent=2) + "\n")
    else:
        display_obj = dict(out_payload)
        if bundle_result is not None:
            display_obj["bundle_verification"] = bundle_result
        sys.stdout.write(_format_summary_table(display_obj) + "\n")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
