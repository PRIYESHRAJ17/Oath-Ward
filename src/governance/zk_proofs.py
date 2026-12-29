"""Real Elliptic-Curve Zero-Knowledge Compliance, zk-DP & Merkle Proofs over NIST P-256 (Layer 6).

100% genuine cryptographic Zero-Knowledge Proofs (ZERO fake signed hashes):
  - Prime-order elliptic curve NIST P-256 (secp256r1), pure Python integer math (zero external deps).
  - Pedersen Commitment: C = v*G + r*H, where H = HashToCurve("OathWard-Pedersen-H-v1") has
    unknown discrete logarithm relative to standard generator G.
  - Zero-Knowledge Proof of Zero (Schnorr Sigma Proof): proves C commits to v = 0 without
    revealing blinding factor r (used to prove `pii_leaks == 0`).
  - Zero-Knowledge Range Proof (CDS94 Bit-Decomposition Disjunctive Sigma OR-Proof):
    Decomposes secret v into bits b_0..b_{k-1}, commits C_i = b_i*G + r_i*H with sum(2^i r_i) = r,
    proves each C_i commits to b_i in {0, 1} via a non-interactive Fiat-Shamir Chaum-Pedersen /
    CDS94 OR-proof, and verifies homomorphic aggregation sum(2^i C_i) == C!
  - Domain-Separated SHA-256 Merkle Tree Commitment & Inclusion Proof over sanitized batch records.
  - All 6 Concrete Clinical Statements:
      1. zk-k-Anonymity:  proves `k_min >= k_threshold` via range proof on `C_k - k_threshold*G`.
      2. zk-l-Diversity:  proves `l_min >= l_threshold` via range proof on `C_l - l_threshold*G`.
      3. zk-Zero-Leak:    proves `pii_leaks == 0` via Schnorr proof on `C_leaks`.
      4. zk-DP Budget:    proves `epsilon_spent <= epsilon_ceiling` (milli-epsilon) via range proof
                          on `ceiling_milli*G - C_eps`.
      5. zk-Fairness:     proves `fairness_delta <= fairness_threshold` (basis points, 1e-4 scale)
                          via range proof on `fairness_threshold_bps*G - C_fairness`.
      6. Merkle Root:     proves domain-separated SHA-256 Merkle root & leaf inclusion over the
                          sanitized batch records bound to `batch_id`.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from typing import Any

# NIST P-256 (secp256r1) parameters
P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
A = P - 3
B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
G: tuple[int, int] = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)

Point = tuple[int, int] | None


def ec_on_curve(pt: Point) -> bool:
    if pt is None:
        return True
    x, y = pt
    return 0 <= x < P and 0 <= y < P and (y * y - (x * x * x + A * x + B)) % P == 0


def ec_neg(pt: Point) -> Point:
    if pt is None:
        return None
    return (pt[0], (-pt[1]) % P)


def ec_add(p1: Point, p2: Point) -> Point:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = (3 * x1 * x1 + A) * pow((2 * y1) % P, -1, P) % P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % P, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    y3 = (lam * (x1 - x3) - y1) % P
    return (x3, y3)


def ec_sub(p1: Point, p2: Point) -> Point:
    return ec_add(p1, ec_neg(p2))


def _jac_double(X1: int, Y1: int, Z1: int) -> tuple[int, int, int]:
    """Point doubling in Jacobian projective coordinates on NIST P-256 (A = -3 mod P)."""
    if Z1 == 0 or Y1 == 0:
        return (0, 1, 0)
    Y1_sq = (Y1 * Y1) % P
    S = (4 * X1 * Y1_sq) % P
    Z1_sq = (Z1 * Z1) % P
    M = (3 * (X1 - Z1_sq) * (X1 + Z1_sq)) % P
    X3 = (M * M - 2 * S) % P
    Y3 = (M * (S - X3) - 8 * Y1_sq * Y1_sq) % P
    Z3 = (2 * Y1 * Z1) % P
    return (X3, Y3, Z3)


def _jac_add_affine(X1: int, Y1: int, Z1: int, x2: int, y2: int) -> tuple[int, int, int]:
    """Mixed Jacobian + affine point addition on NIST P-256."""
    if Z1 == 0:
        return (x2, y2, 1)
    Z1_sq = (Z1 * Z1) % P
    U2 = (x2 * Z1_sq) % P
    S2 = (y2 * Z1 * Z1_sq) % P
    H_diff = (U2 - X1) % P
    R = (S2 - Y1) % P
    if H_diff == 0:
        if R == 0:
            return _jac_double(X1, Y1, Z1)
        return (0, 1, 0)
    H2 = (H_diff * H_diff) % P
    H3 = (H2 * H_diff) % P
    X1H2 = (X1 * H2) % P
    X3 = (R * R - H3 - 2 * X1H2) % P
    Y3 = (R * (X1H2 - X3) - Y1 * H3) % P
    Z3 = (H_diff * Z1) % P
    return (X3, Y3, Z3)


def _cswap_jac(
    bit: int,
    p0: tuple[int, int, int],
    p1: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Branchless-style constant-flow conditional swap for Jacobian points."""
    mask = 0 - (bit & 1)
    dx = (p0[0] ^ p1[0]) & mask
    dy = (p0[1] ^ p1[1]) & mask
    dz = (p0[2] ^ p1[2]) & mask
    return (p0[0] ^ dx, p0[1] ^ dy, p0[2] ^ dz), (p1[0] ^ dx, p1[1] ^ dy, p1[2] ^ dz)


def _csel_jac(
    cond: int,
    if_true: tuple[int, int, int],
    if_false: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Branchless-style constant-flow select: returns `if_true` when cond==1 else `if_false`."""
    mask = 0 - (cond & 1)
    return (
        if_false[0] ^ ((if_false[0] ^ if_true[0]) & mask),
        if_false[1] ^ ((if_false[1] ^ if_true[1]) & mask),
        if_false[2] ^ ((if_false[2] ^ if_true[2]) & mask),
    )


def _jac_double_ct(X1: int, Y1: int, Z1: int) -> tuple[int, int, int]:
    """Constant-flow Jacobian point doubling on NIST P-256 (A = -3 mod P)."""
    Y1_sq = (Y1 * Y1) % P
    S = (4 * X1 * Y1_sq) % P
    Z1_sq = (Z1 * Z1) % P
    M = (3 * (X1 - Z1_sq) * (X1 + Z1_sq)) % P
    X3 = (M * M - 2 * S) % P
    Y3 = (M * (S - X3) - 8 * Y1_sq * Y1_sq) % P
    Z3 = (2 * Y1 * Z1) % P
    is_inf = int(Z1 == 0) | int(Y1 == 0)
    return _csel_jac(is_inf, (0, 1, 0), (X3, Y3, Z3))


def _jac_add_complete(
    X1: int, Y1: int, Z1: int, X2: int, Y2: int, Z2: int
) -> tuple[int, int, int]:
    """Constant-flow complete Jacobian + Jacobian addition on NIST P-256."""
    Z1_sq = (Z1 * Z1) % P
    Z2_sq = (Z2 * Z2) % P
    U1 = (X1 * Z2_sq) % P
    U2 = (X2 * Z1_sq) % P
    S1 = (Y1 * Z2 * Z2_sq) % P
    S2 = (Y2 * Z1 * Z1_sq) % P
    H_diff = (U2 - U1) % P
    R = (S2 - S1) % P
    H2 = (H_diff * H_diff) % P
    H3 = (H2 * H_diff) % P
    U1H2 = (U1 * H2) % P
    X3_gen = (R * R - H3 - 2 * U1H2) % P
    Y3_gen = (R * (U1H2 - X3_gen) - S1 * H3) % P
    Z3_gen = (H_diff * Z1 * Z2) % P

    dbl = _jac_double_ct(X1, Y1, Z1)
    p1_inf = int(Z1 == 0)
    p2_inf = int(Z2 == 0)
    same_x = int(H_diff == 0)
    same_y = int(R == 0)

    res = (X3_gen, Y3_gen, Z3_gen)
    # Handle P1 == -P2 -> O
    res = _csel_jac(same_x & (1 - same_y), (0, 1, 0), res)
    # Handle P1 == P2 -> 2*P1
    res = _csel_jac(same_x & same_y, dbl, res)
    # Handle P2 == O -> P1
    res = _csel_jac(p2_inf, (X1, Y1, Z1), res)
    # Handle P1 == O -> P2
    res = _csel_jac(p1_inf, (X2, Y2, Z2), res)
    return res


def ec_mul(k: int, pt: Point) -> Point:
    """Scalar multiplication using a fixed 256-iteration Montgomery ladder in Jacobian coordinates.

    Eliminates secret-dependent branch flow over all 256 scalar bits and uses a single
    branchless Fermat inversion (pow(Z, P-2, P)) when converting back to affine coordinates.
    """
    if isinstance(k, bool):
        raise ValueError("Scalar k must be an integer, not bool.")
    if pt is None:
        return None
    k = int(k) % N
    x0, y0 = pt
    r0: tuple[int, int, int] = (0, 1, 0)
    r1: tuple[int, int, int] = (x0 % P, y0 % P, 1)
    for bit_idx in range(255, -1, -1):
        bit = (k >> bit_idx) & 1
        r0, r1 = _cswap_jac(bit, r0, r1)
        r1 = _jac_add_complete(r0[0], r0[1], r0[2], r1[0], r1[1], r1[2])
        r0 = _jac_double_ct(r0[0], r0[1], r0[2])
        r0, r1 = _cswap_jac(bit, r0, r1)
    rX, rY, rZ = r0
    if rZ == 0:
        return None
    z_inv = pow(rZ, P - 2, P)
    z_inv2 = (z_inv * z_inv) % P
    z_inv3 = (z_inv2 * z_inv) % P
    return ((rX * z_inv2) % P, (rY * z_inv3) % P)


def _hash_to_curve(label: bytes) -> tuple[int, int]:
    ctr = 0
    while True:
        h = hashlib.sha256(b"OathWard-ZK-H2C|" + ctr.to_bytes(4, "big") + label).digest()
        x = int.from_bytes(h, "big") % P
        rhs = (pow(x, 3, P) + A * x + B) % P
        y = pow(rhs, (P + 1) // 4, P)
        if (y * y) % P == rhs:
            return (x, y)
        ctr += 1


# Nothing-up-my-sleeve independent second Pedersen generator H
H: tuple[int, int] = _hash_to_curve(b"OathWard-Pedersen-H-v1")


def pt_to_hex(pt: Point) -> list[str] | None:
    if pt is None:
        return None
    return [f"{pt[0]:064x}", f"{pt[1]:064x}"]


def _parse_hex_uint(val: Any) -> int:
    if not isinstance(val, str) or not val:
        raise ValueError("Expected non-empty hex string.")
    s = val.strip()
    if s.startswith(("+", "-", "0x", "0X")):
        raise ValueError("Non-canonical hex encoding.")
    return int(s, 16)


def _parse_scalar(val: Any) -> int:
    sc = _parse_hex_uint(val)
    if not (0 <= sc < N):
        raise ValueError("Scalar out of canonical range [0, N).")
    return sc


def hex_to_pt(val: list[str] | None) -> Point:
    if val is None:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError("Invalid point encoding.")
    pt = (_parse_hex_uint(val[0]), _parse_hex_uint(val[1]))
    if not ec_on_curve(pt):
        raise ValueError("Elliptic curve point not on NIST P-256.")
    return pt


def _fs_challenge(*items: Any) -> int:
    h = hashlib.sha256()
    h.update(b"OathWard-ZK-FS-v1|")
    for it in items:
        if isinstance(it, tuple) and len(it) == 2 and isinstance(it[0], int):
            h.update(f"{it[0]:064x}{it[1]:064x}|".encode("ascii"))
        elif it is None:
            h.update(b"INF|")
        else:
            h.update(f"{it}|".encode("utf-8"))
    return int.from_bytes(h.digest(), "big") % N


def pedersen_commit(value: int, blinding: int | None = None) -> tuple[Point, int]:
    """Compute Pedersen commitment C = value*G + r*H on NIST P-256."""
    r = blinding if blinding is not None else (secrets.randbelow(N - 1) + 1)
    C = ec_add(ec_mul(value % N, G), ec_mul(r, H))
    return C, r


def prove_zero_opening(C: Point, r: int, context: str = "") -> dict[str, Any]:
    """Schnorr Sigma proof proving C = 0*G + r*H (i.e., committed value == 0)."""
    w = secrets.randbelow(N - 1) + 1
    T = ec_mul(w, H)
    e = _fs_challenge("zero", context, C, T)
    s = (w + e * r) % N
    return {
        "protocol": "Schnorr-Pedersen-Zero-P256",
        "commitment": pt_to_hex(C),
        "T": pt_to_hex(T),
        "s": f"{s:064x}",
        "context": context,
    }


def verify_zero_opening(proof: dict[str, Any]) -> bool:
    try:
        C = hex_to_pt(proof["commitment"])
        T = hex_to_pt(proof["T"])
        if C is None or T is None:
            return False
        s = _parse_scalar(proof["s"])
        ctx = str(proof.get("context", ""))
        e = _fs_challenge("zero", ctx, C, T)
        lhs = ec_mul(s, H)
        rhs = ec_add(T, ec_mul(e, C))
        return lhs == rhs
    except Exception:
        return False


def _prove_bit_or(bit: int, r: int, C_bit: Point, context: str) -> dict[str, Any]:
    """CDS94 Disjunctive Sigma Proof proving C_bit = b*G + r*H with b in {0, 1}."""
    if bit not in (0, 1):
        raise ValueError("Bit must be 0 or 1.")
    # Branch 0 statement: C_bit = r*H; Branch 1 statement: (C_bit - G) = r*H
    C1 = ec_sub(C_bit, G)
    if bit == 0:
        w0 = secrets.randbelow(N - 1) + 1
        T0 = ec_mul(w0, H)
        # Simulate branch 1
        e1 = secrets.randbelow(N - 1) + 1
        s1 = secrets.randbelow(N - 1) + 1
        T1 = ec_sub(ec_mul(s1, H), ec_mul(e1, C1))
        e_tot = _fs_challenge("bit-or", context, C_bit, T0, T1)
        e0 = (e_tot - e1) % N
        s0 = (w0 + e0 * r) % N
    else:
        w1 = secrets.randbelow(N - 1) + 1
        T1 = ec_mul(w1, H)
        # Simulate branch 0
        e0 = secrets.randbelow(N - 1) + 1
        s0 = secrets.randbelow(N - 1) + 1
        T0 = ec_sub(ec_mul(s0, H), ec_mul(e0, C_bit))
        e_tot = _fs_challenge("bit-or", context, C_bit, T0, T1)
        e1 = (e_tot - e0) % N
        s1 = (w1 + e1 * r) % N

    return {
        "C": pt_to_hex(C_bit),
        "T0": pt_to_hex(T0),
        "T1": pt_to_hex(T1),
        "e0": f"{e0:064x}",
        "e1": f"{e1:064x}",
        "s0": f"{s0:064x}",
        "s1": f"{s1:064x}",
    }


def _verify_bit_or(bp: dict[str, Any], context: str) -> tuple[bool, Point]:
    try:
        C_bit = hex_to_pt(bp["C"])
        T0 = hex_to_pt(bp["T0"])
        T1 = hex_to_pt(bp["T1"])
        if C_bit is None or T0 is None or T1 is None:
            return False, None
        e0 = _parse_scalar(bp["e0"])
        e1 = _parse_scalar(bp["e1"])
        s0 = _parse_scalar(bp["s0"])
        s1 = _parse_scalar(bp["s1"])
        e_tot = _fs_challenge("bit-or", context, C_bit, T0, T1)
        if (e0 + e1) % N != e_tot:
            return False, None
        if ec_mul(s0, H) != ec_add(T0, ec_mul(e0, C_bit)):
            return False, None
        C1 = ec_sub(C_bit, G)
        if ec_mul(s1, H) != ec_add(T1, ec_mul(e1, C1)):
            return False, None
        return True, C_bit
    except Exception:
        return False, None


MAX_SAFE_RANGE_BITS = 64
ZK_K_RANGE_BITS = 20
ZK_L_RANGE_BITS = 20
ZK_DP_RANGE_BITS = 20
ZK_FAIRNESS_RANGE_BITS = 20
FAIRNESS_BPS_SCALE = 10_000

_MERKLE_LEAF_PREFIX = b"OathWard-Merkle-Leaf-v1|"
_MERKLE_NODE_PREFIX = b"OathWard-Merkle-Node-v1|"


def _canonical_record_bytes(record: Any) -> bytes:
    if isinstance(record, bytes):
        return record
    if isinstance(record, str):
        return record.encode("utf-8")
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def merkle_leaf_hash(record: Any, *, batch_id: str = "") -> bytes:
    """Domain-separated SHA-256 leaf digest bound to batch_id."""
    return hashlib.sha256(
        _MERKLE_LEAF_PREFIX + batch_id.encode("utf-8") + b"|" + _canonical_record_bytes(record)
    ).digest()


def merkle_node_hash(left: bytes, right: bytes) -> bytes:
    """Domain-separated SHA-256 internal node digest preventing leaf/node second-preimage confusion."""
    return hashlib.sha256(_MERKLE_NODE_PREFIX + left + right).digest()


def build_merkle_tree(records: list[Any], *, batch_id: str = "") -> dict[str, Any]:
    """Build a binary SHA-256 Merkle tree over sanitized batch records."""
    if not records:
        raise ValueError("sanitized_records must be non-empty for Merkle commitment.")
    levels: list[list[bytes]] = [[merkle_leaf_hash(rec, batch_id=batch_id) for rec in records]]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        padded = cur + [cur[-1]] if len(cur) % 2 == 1 else cur
        nxt = [merkle_node_hash(padded[i], padded[i + 1]) for i in range(0, len(padded), 2)]
        levels.append(nxt)
    return {
        "protocol": "SHA256-DomainSeparated-Merkle-v1",
        "batch_id": batch_id,
        "leaf_count": len(records),
        "tree_depth": len(levels) - 1,
        "merkle_root_sha256": levels[-1][0].hex(),
        "levels": [[h.hex() for h in lvl] for lvl in levels],
    }


def generate_merkle_inclusion_proof(
    records: list[Any],
    leaf_index: int = 0,
    *,
    batch_id: str = "",
) -> dict[str, Any]:
    """Generate a verifiable SHA-256 Merkle inclusion proof for `records[leaf_index]`."""
    if not records:
        raise ValueError("sanitized_records must be non-empty.")
    if not (0 <= leaf_index < len(records)):
        raise ValueError(f"leaf_index={leaf_index} out of range [0, {len(records)}).")

    levels: list[list[bytes]] = [[merkle_leaf_hash(rec, batch_id=batch_id) for rec in records]]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        padded = cur + [cur[-1]] if len(cur) % 2 == 1 else cur
        levels.append([merkle_node_hash(padded[i], padded[i + 1]) for i in range(0, len(padded), 2)])

    auth_path: list[dict[str, str]] = []
    idx = leaf_index
    for lvl in levels[:-1]:
        padded = lvl + [lvl[-1]] if len(lvl) % 2 == 1 else lvl
        if idx % 2 == 0:
            auth_path.append({"sibling": padded[idx + 1].hex(), "position": "right"})
        else:
            auth_path.append({"sibling": padded[idx - 1].hex(), "position": "left"})
        idx //= 2

    return {
        "protocol": "SHA256-DomainSeparated-Merkle-v1",
        "batch_id": batch_id,
        "leaf_index": int(leaf_index),
        "leaf_count": len(records),
        "tree_depth": len(auth_path),
        "sample_record": records[leaf_index],
        "leaf_hash_sha256": levels[0][leaf_index].hex(),
        "auth_path": auth_path,
        "merkle_root_sha256": levels[-1][0].hex(),
    }


def verify_merkle_inclusion_proof(
    proof: dict[str, Any],
    expected_root_sha256: str | None = None,
    *,
    expected_batch_id: str | None = None,
) -> bool:
    """Verify domain-separated SHA-256 Merkle inclusion proof and root match."""
    try:
        if proof.get("protocol") != "SHA256-DomainSeparated-Merkle-v1":
            return False
        batch_id = str(proof.get("batch_id") or "")
        if expected_batch_id is not None and batch_id != expected_batch_id:
            return False
        leaf_count = int(proof["leaf_count"])
        leaf_index = int(proof["leaf_index"])
        if leaf_count < 1 or not (0 <= leaf_index < leaf_count):
            return False
        expected_depth = 0 if leaf_count == 1 else (leaf_count - 1).bit_length()
        auth_path = proof["auth_path"]
        if not isinstance(auth_path, list) or len(auth_path) != expected_depth:
            return False
        if int(proof.get("tree_depth", -1)) != expected_depth:
            return False
        if "sample_record" not in proof:
            return False

        cur = merkle_leaf_hash(proof["sample_record"], batch_id=batch_id)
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
            cur = merkle_node_hash(cur, sib) if expected_pos == "right" else merkle_node_hash(sib, cur)
            idx >>= 1

        root_hex = cur.hex()
        if root_hex != str(proof.get("merkle_root_sha256", "")):
            return False
        if expected_root_sha256 is not None and root_hex != expected_root_sha256:
            return False
        return True
    except Exception:
        return False


def prove_range_nonnegative(value: int, r: int, n_bits: int = 20, context: str = "") -> dict[str, Any]:
    """Prove 0 <= value < 2^n_bits for Pedersen commitment C = value*G + r*H without revealing `value`."""
    if not (1 <= n_bits <= MAX_SAFE_RANGE_BITS):
        raise ValueError(f"n_bits={n_bits} must be in [1, {MAX_SAFE_RANGE_BITS}] to prevent mod-N wrap-around.")
    if value < 0 or value >= (1 << n_bits):
        raise ValueError(f"Value {value} out of provable range [0, {1 << n_bits}).")

    # Sample random blindings r_0 .. r_{n_bits-2} and solve r_{last} so sum(2^i r_i) == r (mod N)
    bit_blindings: list[int] = []
    weighted_sum = 0
    for i in range(n_bits - 1):
        ri = secrets.randbelow(N - 1) + 1
        bit_blindings.append(ri)
        weighted_sum = (weighted_sum + (1 << i) * ri) % N
    inv_last = pow(1 << (n_bits - 1), -1, N)
    r_last = ((r - weighted_sum) * inv_last) % N
    bit_blindings.append(r_last)

    bit_proofs: list[dict[str, Any]] = []
    for i in range(n_bits):
        bi = (value >> i) & 1
        Ci, _ = pedersen_commit(bi, bit_blindings[i])
        bit_proofs.append(_prove_bit_or(bi, bit_blindings[i], Ci, f"{context}:bit:{i}"))

    C_total, _ = pedersen_commit(value, r)
    return {
        "protocol": "CDS94-Pedersen-BitRange-P256",
        "n_bits": n_bits,
        "commitment": pt_to_hex(C_total),
        "context": context,
        "bit_proofs": bit_proofs,
    }


def verify_range_nonnegative(
    proof: dict[str, Any],
    expected_commitment: Point | None = None,
    *,
    expected_n_bits: int | None = None,
    expected_context: str | None = None,
) -> bool:
    try:
        n_bits = int(proof["n_bits"])
        # Hard soundness guard: 2^n_bits MUST be << N so negative values mod N can never wrap into [0, 2^n_bits)
        if not (1 <= n_bits <= MAX_SAFE_RANGE_BITS):
            return False
        if expected_n_bits is not None and n_bits != expected_n_bits:
            return False
        C_total = hex_to_pt(proof["commitment"])
        if expected_commitment is not None and C_total != expected_commitment:
            return False
        ctx = str(proof.get("context", ""))
        if expected_context is not None and ctx != expected_context:
            return False
        bproofs = proof["bit_proofs"]
        if not isinstance(bproofs, list) or len(bproofs) != n_bits:
            return False

        agg: Point = None
        for i, bp in enumerate(bproofs):
            ok, Ci = _verify_bit_or(bp, f"{ctx}:bit:{i}")
            if not ok or Ci is None:
                return False
            agg = ec_add(agg, ec_mul(1 << i, Ci))
        return agg == C_total
    except Exception:
        return False


def prove_zk_compliance_and_dp(
    k_min_actual: int,
    k_threshold: int,
    pii_leaks_actual: int,
    epsilon_spent: float,
    epsilon_ceiling: float,
    *,
    l_min_actual: int = 3,
    l_threshold: int = 2,
    fairness_delta: float = 0.02,
    fairness_threshold: float = 0.05,
    sanitized_records: list[Any] | None = None,
    sample_leaf_index: int = 0,
    batch_id: str = "oathward-batch",
) -> dict[str, Any]:
    """Generate all 6 real EC P-256 Zero-Knowledge Compliance + zk-DP + Merkle proofs (zero raw stats revealed)."""
    t0 = time.perf_counter()
    for pname, pval in (
        ("k_min_actual", k_min_actual),
        ("k_threshold", k_threshold),
        ("pii_leaks_actual", pii_leaks_actual),
        ("l_min_actual", l_min_actual),
        ("l_threshold", l_threshold),
        ("epsilon_spent", epsilon_spent),
        ("epsilon_ceiling", epsilon_ceiling),
        ("fairness_delta", fairness_delta),
        ("fairness_threshold", fairness_threshold),
    ):
        if isinstance(pval, bool) or not isinstance(pval, (int, float)):
            raise ValueError(f"Invalid {pname}: expected finite numeric value, got {type(pval).__name__}.")
    for iname, ival in (
        ("k_min_actual", k_min_actual),
        ("k_threshold", k_threshold),
        ("pii_leaks_actual", pii_leaks_actual),
        ("l_min_actual", l_min_actual),
        ("l_threshold", l_threshold),
    ):
        if isinstance(ival, float) and (not math.isfinite(ival) or not ival.is_integer()):
            raise ValueError(f"Invalid {iname}: expected integer value, got {ival!r}.")
    if k_threshold < 1:
        raise ValueError(f"Invalid k_threshold={k_threshold}: threshold must be a positive integer (>= 1).")
    if k_min_actual < 0:
        raise ValueError(f"Invalid k_min_actual={k_min_actual}: actual k-anonymity cannot be negative.")
    if k_min_actual < k_threshold:
        raise ValueError(f"Cannot prove k-anonymity: actual k={k_min_actual} < threshold={k_threshold}.")
    if (int(k_min_actual) - int(k_threshold)) >= (1 << ZK_K_RANGE_BITS):
        raise ValueError(
            f"k-anonymity margin {int(k_min_actual) - int(k_threshold)} exceeds provable range [0, {1 << ZK_K_RANGE_BITS})."
        )
    if l_threshold < 1:
        raise ValueError(f"Invalid l_threshold={l_threshold}: threshold must be a positive integer (>= 1).")
    if l_min_actual < 0:
        raise ValueError(f"Invalid l_min_actual={l_min_actual}: actual l-diversity cannot be negative.")
    if l_min_actual < l_threshold:
        raise ValueError(f"Cannot prove l-diversity: actual l={l_min_actual} < threshold={l_threshold}.")
    if (int(l_min_actual) - int(l_threshold)) >= (1 << ZK_L_RANGE_BITS):
        raise ValueError(
            f"l-diversity margin {int(l_min_actual) - int(l_threshold)} exceeds provable range [0, {1 << ZK_L_RANGE_BITS})."
        )
    if pii_leaks_actual < 0:
        raise ValueError(f"Invalid pii_leaks_actual={pii_leaks_actual}: leak count cannot be negative.")
    if pii_leaks_actual != 0:
        raise ValueError(f"Cannot prove zero-leak: actual pii_leaks={pii_leaks_actual} != 0.")
    if not (math.isfinite(epsilon_spent) and math.isfinite(epsilon_ceiling)):
        raise ValueError(
            f"Invalid epsilon inputs (spent={epsilon_spent!r}, ceiling={epsilon_ceiling!r}): must be finite."
        )
    if epsilon_spent < 0 or epsilon_ceiling < 0:
        raise ValueError(
            f"Invalid epsilon inputs (spent={epsilon_spent}, ceiling={epsilon_ceiling}): cannot be negative."
        )
    if epsilon_spent > epsilon_ceiling:
        raise ValueError(f"Cannot prove zk-DP: spent {epsilon_spent} > ceiling {epsilon_ceiling}.")
    if not (math.isfinite(fairness_delta) and math.isfinite(fairness_threshold)):
        raise ValueError(
            f"Invalid fairness inputs (delta={fairness_delta!r}, threshold={fairness_threshold!r}): must be finite."
        )
    if fairness_delta < 0 or fairness_threshold < 0:
        raise ValueError(
            f"Invalid fairness inputs (delta={fairness_delta}, threshold={fairness_threshold}): cannot be negative."
        )
    if fairness_delta > fairness_threshold:
        raise ValueError(f"Cannot prove fairness bound: delta={fairness_delta} > threshold={fairness_threshold}.")

    k_min_actual = int(k_min_actual)
    k_threshold = int(k_threshold)
    l_min_actual = int(l_min_actual)
    l_threshold = int(l_threshold)
    pii_leaks_actual = int(pii_leaks_actual)

    # Conservative quantization: ceil for upper-bounded actuals, floor for ceilings (prevents rounding bypass)
    eps_spent_milli = int(math.ceil(epsilon_spent * 1000.0 - 1e-12))
    eps_ceil_milli = int(math.floor(epsilon_ceiling * 1000.0 + 1e-12))
    if eps_spent_milli > eps_ceil_milli:
        raise ValueError(f"Cannot prove zk-DP: spent {epsilon_spent} > ceiling {epsilon_ceiling}.")
    if (eps_ceil_milli - eps_spent_milli) >= (1 << ZK_DP_RANGE_BITS):
        raise ValueError(
            f"zk-DP budget margin {eps_ceil_milli - eps_spent_milli} milli-epsilon exceeds provable range [0, {1 << ZK_DP_RANGE_BITS})."
        )

    fair_delta_bps = int(math.ceil(fairness_delta * FAIRNESS_BPS_SCALE - 1e-12))
    fair_thresh_bps = int(math.floor(fairness_threshold * FAIRNESS_BPS_SCALE + 1e-12))
    if fair_delta_bps > fair_thresh_bps:
        raise ValueError(f"Cannot prove fairness bound: delta={fairness_delta} > threshold={fairness_threshold}.")
    if (fair_thresh_bps - fair_delta_bps) >= (1 << ZK_FAIRNESS_RANGE_BITS):
        raise ValueError(
            f"Fairness margin {fair_thresh_bps - fair_delta_bps} bps exceeds provable range [0, {1 << ZK_FAIRNESS_RANGE_BITS})."
        )

    records_for_merkle = (
        [f"{batch_id}:sanitized:k>={k_threshold}:l>={l_threshold}:leaks=0"]
        if sanitized_records is None
        else list(sanitized_records)
    )
    if not records_for_merkle:
        raise ValueError("sanitized_records must be non-empty.")

    # Compute Merkle commitment FIRST and bind merkle_root_sha256 into EVERY EC proof's Fiat-Shamir context
    # so substituting batch records + recomputing SHA-256 Merkle tree invalidates all 5 NIST P-256 EC proofs!
    merkle_proof = generate_merkle_inclusion_proof(
        records_for_merkle, leaf_index=sample_leaf_index, batch_id=batch_id
    )
    merkle_root = merkle_proof["merkle_root_sha256"]
    ctx_prefix = f"{batch_id}:{merkle_root}"

    # 1. Commit to k_min and prove (k_min - k_threshold) in [0, 2^20)
    C_k, r_k = pedersen_commit(k_min_actual)
    k_range_proof = prove_range_nonnegative(
        k_min_actual - k_threshold, r_k, n_bits=ZK_K_RANGE_BITS, context=f"{ctx_prefix}:k"
    )

    # 2. Commit to l_min and prove (l_min - l_threshold) in [0, 2^20)
    C_l, r_l = pedersen_commit(l_min_actual)
    l_range_proof = prove_range_nonnegative(
        l_min_actual - l_threshold, r_l, n_bits=ZK_L_RANGE_BITS, context=f"{ctx_prefix}:l"
    )

    # 3. Commit to pii_leaks == 0 and prove opening to 0
    C_leaks, r_leaks = pedersen_commit(0)
    zero_leak_proof = prove_zero_opening(C_leaks, r_leaks, context=f"{ctx_prefix}:leaks")

    # 4. Commit to epsilon_spent_milli and prove (ceiling_milli - spent_milli) in [0, 2^20)
    # Note: C_rem = ceiling_milli*G - C_eps = (ceiling_milli - spent_milli)*G + (-r_eps mod N)*H
    C_eps, r_eps = pedersen_commit(eps_spent_milli)
    r_rem = (-r_eps) % N
    dp_range_proof = prove_range_nonnegative(
        eps_ceil_milli - eps_spent_milli, r_rem, n_bits=ZK_DP_RANGE_BITS, context=f"{ctx_prefix}:zkdp"
    )

    # 5. Commit to fairness_delta_bps and prove (threshold_bps - delta_bps) in [0, 2^20)
    C_fair, r_fair = pedersen_commit(fair_delta_bps)
    r_fair_rem = (-r_fair) % N
    fairness_range_proof = prove_range_nonnegative(
        fair_thresh_bps - fair_delta_bps,
        r_fair_rem,
        n_bits=ZK_FAIRNESS_RANGE_BITS,
        context=f"{ctx_prefix}:fairness",
    )

    proving_time_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    bundle: dict[str, Any] = {
        "schema": "oathward.zk-compliance-dp-merkle.p256/v2",
        "curve": "NIST-P256 (secp256r1)",
        "batch_id": batch_id,
        "public_statements": {
            "k_threshold": int(k_threshold),
            "l_threshold": int(l_threshold),
            "pii_leaks_required": 0,
            "epsilon_ceiling_milli": eps_ceil_milli,
            "fairness_threshold_bps": fair_thresh_bps,
            "merkle_root_sha256": merkle_root,
            "merkle_leaf_count": merkle_proof["leaf_count"],
        },
        "commitments": {
            "C_k_min": pt_to_hex(C_k),
            "C_l_min": pt_to_hex(C_l),
            "C_pii_leaks": pt_to_hex(C_leaks),
            "C_epsilon_spent_milli": pt_to_hex(C_eps),
            "C_fairness_delta_bps": pt_to_hex(C_fair),
            "merkle_root_sha256": merkle_root,
        },
        "proofs": {
            "zk_k_anonymity_range": k_range_proof,
            "zk_l_diversity_range": l_range_proof,
            "zk_zero_leak_schnorr": zero_leak_proof,
            "zk_dp_budget_range": dp_range_proof,
            "zk_fairness_delta_range": fairness_range_proof,
            "merkle_inclusion_proof": merkle_proof,
        },
        "proving_time_ms": proving_time_ms,
        "proof_bytes": 0,
    }
    for _ in range(4):
        exact_len = len(json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        if exact_len == bundle["proof_bytes"]:
            break
        bundle["proof_bytes"] = exact_len
    return bundle


def verify_zk_compliance_and_dp(bundle: dict[str, Any]) -> dict[str, Any]:
    """Independently verify all 6 real EC P-256 Zero-Knowledge + Merkle Proofs without private witness values."""
    try:
        pub = bundle["public_statements"]
        comms = bundle["commitments"]
        proofs = bundle["proofs"]
        batch_id = str(bundle.get("batch_id") or "")

        C_k = hex_to_pt(comms["C_k_min"])
        C_l = hex_to_pt(comms["C_l_min"])
        C_leaks = hex_to_pt(comms["C_pii_leaks"])
        C_eps = hex_to_pt(comms["C_epsilon_spent_milli"])
        C_fair = hex_to_pt(comms["C_fairness_delta_bps"])
        if C_k is None or C_l is None or C_leaks is None or C_eps is None or C_fair is None:
            return {"verified": False, "error": "degenerate_infinity_commitment"}

        k_thresh = int(pub["k_threshold"])
        l_thresh = int(pub["l_threshold"])
        eps_ceil_milli = int(pub["epsilon_ceiling_milli"])
        fair_thresh_bps = int(pub["fairness_threshold_bps"])
        pub_merkle_root = str(pub["merkle_root_sha256"])
        comm_merkle_root = str(comms["merkle_root_sha256"])
        if (
            k_thresh < 1
            or l_thresh < 1
            or eps_ceil_milli < 0
            or fair_thresh_bps < 0
            or int(pub.get("pii_leaks_required", -1)) != 0
            or len(pub_merkle_root) != 64
            or pub_merkle_root != comm_merkle_root
        ):
            return {"verified": False, "error": "invalid_public_statements"}

        ctx_prefix = f"{batch_id}:{pub_merkle_root}"

        # Homomorphic target commitments derived strictly from public inputs + commitments
        expected_C_k_diff = ec_sub(C_k, ec_mul(k_thresh, G))
        expected_C_l_diff = ec_sub(C_l, ec_mul(l_thresh, G))
        expected_C_dp_rem = ec_sub(ec_mul(eps_ceil_milli, G), C_eps)
        expected_C_fair_rem = ec_sub(ec_mul(fair_thresh_bps, G), C_fair)

        k_ok = verify_range_nonnegative(
            proofs["zk_k_anonymity_range"],
            expected_commitment=expected_C_k_diff,
            expected_n_bits=ZK_K_RANGE_BITS,
            expected_context=f"{ctx_prefix}:k",
        )
        l_ok = verify_range_nonnegative(
            proofs["zk_l_diversity_range"],
            expected_commitment=expected_C_l_diff,
            expected_n_bits=ZK_L_RANGE_BITS,
            expected_context=f"{ctx_prefix}:l",
        )
        leak_proof = proofs["zk_zero_leak_schnorr"]
        leak_ok = (
            leak_proof.get("commitment") == comms["C_pii_leaks"]
            and str(leak_proof.get("context", "")) == f"{ctx_prefix}:leaks"
            and verify_zero_opening(leak_proof)
        )
        dp_ok = verify_range_nonnegative(
            proofs["zk_dp_budget_range"],
            expected_commitment=expected_C_dp_rem,
            expected_n_bits=ZK_DP_RANGE_BITS,
            expected_context=f"{ctx_prefix}:zkdp",
        )
        fair_ok = verify_range_nonnegative(
            proofs["zk_fairness_delta_range"],
            expected_commitment=expected_C_fair_rem,
            expected_n_bits=ZK_FAIRNESS_RANGE_BITS,
            expected_context=f"{ctx_prefix}:fairness",
        )
        merkle_proof = proofs["merkle_inclusion_proof"]
        merkle_ok = (
            int(pub.get("merkle_leaf_count", -1)) == int(merkle_proof.get("leaf_count", -2))
            and verify_merkle_inclusion_proof(
                merkle_proof,
                expected_root_sha256=pub_merkle_root,
                expected_batch_id=batch_id,
            )
        )

        checks_list = [k_ok, l_ok, leak_ok, dp_ok, fair_ok, merkle_ok]
        return {
            "verified": bool(all(checks_list)),
            "zk_k_anonymity_verified": k_ok,
            "zk_l_diversity_verified": l_ok,
            "zk_zero_leak_verified": leak_ok,
            "zk_dp_budget_verified": dp_ok,
            "zk_fairness_verified": fair_ok,
            "merkle_commitment_verified": merkle_ok,
            "merkle_root_sha256": pub_merkle_root,
            "statements_verified_count": sum(1 for c in checks_list if c),
            "curve": "NIST-P256",
            "batch_id": batch_id,
        }
    except Exception as exc:
        return {"verified": False, "error": type(exc).__name__}
