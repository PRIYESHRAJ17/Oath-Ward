"""Real ECDH-OPRF PSI-CA with Chaum-Pedersen DLEQ Proofs & Constant-Time Jacobian Scalar Mul (Layer 5).

Implements genuine Elliptic-Curve Diffie-Hellman Oblivious Pseudorandom Function Private Set
Intersection Cardinality (ECDH-OPRF PSI-CA) over NIST P-256 (`secp256r1`) prime-order group:
  - Reuses curve parameters & Jacobian primitives from `src.governance.zk_proofs` with a
    constant-time 256-bit Jacobian Montgomery ladder for side-channel-resistant scalar multiplication.
  - Zero hardcoded default salts: derives network salt from caller argument, `OATHWARD_MASTER_KEY` /
    `RAKSHA_SECRET` environment secret, or a per-session CSPRNG salt.
  - Hospital A maps each patient's trilingual canonical phonetic key (EN / HI / KN unified)
    to a curve point P = HashToCurve(key), blinds it with random scalar r: B = r * P.
  - Hospital B commits its public key Y_B = k_B * G, evaluates Z = k_B * B = (k_B * r) * P,
    and attaches a non-interactive Fiat-Shamir Chaum-Pedersen DLEQ proof (`prove_dleq`) proving
    log_G(Y_B) == log_B(Z) without revealing k_B.
  - Hospital A verifies every DLEQ proof (`verify_dleq`) against Y_B before unblinding T = r^-1 * Z.
  - Neither hospital ever transmits a raw name, UHID, phone, or unblinded hash!
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Any

from src.governance.zk_proofs import (
    A as _A,
    B as _B,
    G as _G,
    N as _N,
    P as _P,
    ec_add,
    ec_mul as _zk_ec_mul,
    ec_on_curve,
    hex_to_pt,
    pt_to_hex,
)
from src.translit import canonical_latin_name, phonetic_key

_DLEQ_DOMAIN = b"OathWard-ChaumPedersen-DLEQ-v1|"

ECPoint = tuple[int, int] | None


def ec_mul(k: int, p: ECPoint) -> ECPoint:
    """Delegate scalar multiplication to constant-flow Jacobian Montgomery ladder in `zk_proofs`."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("Scalar k must be an integer, not bool.")
    if p is None:
        return None
    if not ec_on_curve(p):
        raise ValueError("Point is not on NIST P-256.")
    return _zk_ec_mul(k, p)


def hash_to_p256_point(data: bytes) -> tuple[int, int]:
    """Try-and-increment deterministic Hash-to-Curve on NIST P-256 (since p ≡ 3 mod 4, sqrt is pow(rhs,(p+1)//4,p))."""
    ctr = 0
    while True:
        h = hashlib.sha256(b"OathWard-P256-H2C-v1|" + ctr.to_bytes(4, "big") + data).digest()
        x = int.from_bytes(h, "big") % _P
        rhs = (pow(x, 3, _P) + _A * x + _B) % _P
        y = pow(rhs, (_P + 1) // 4, _P)
        if (y * y) % _P == rhs:
            return (x, y)
        ctr += 1


def _dleq_challenge(
    base_pt: tuple[int, int],
    blinded_pt: tuple[int, int],
    public_key: tuple[int, int],
    evaluated_pt: tuple[int, int],
    a1: tuple[int, int],
    a2: tuple[int, int],
    context: bytes = b"",
) -> int:
    h = hashlib.sha256()
    h.update(_DLEQ_DOMAIN)
    h.update(len(context).to_bytes(4, "big"))
    h.update(context)
    for pt in (base_pt, blinded_pt, public_key, evaluated_pt, a1, a2):
        h.update(pt[0].to_bytes(32, "big"))
        h.update(pt[1].to_bytes(32, "big"))
    return int.from_bytes(h.digest(), "big") % _N


def prove_dleq(
    secret_k: int,
    blinded_pt: tuple[int, int],
    evaluated_pt: tuple[int, int] | None = None,
    *,
    base_pt: tuple[int, int] | None = None,
    context: bytes = b"",
) -> dict[str, Any]:
    """Generate a non-interactive Fiat-Shamir Chaum-Pedersen DLEQ proof on NIST P-256.

    Proves knowledge of secret scalar `secret_k` such that:
        Y = secret_k * G   AND   Z = secret_k * B
    without revealing `secret_k`.
    """
    if isinstance(secret_k, bool) or not isinstance(secret_k, int) or not (1 <= secret_k < _N):
        raise ValueError("secret_k must be an integer strictly in [1, N).")
    gen = _G if base_pt is None else base_pt
    if gen is None or not ec_on_curve(gen):
        raise ValueError("base_pt must be a valid non-infinity point on NIST P-256.")
    if blinded_pt is None or not ec_on_curve(blinded_pt):
        raise ValueError("blinded_pt must be a valid non-infinity point on NIST P-256.")

    pub_y = ec_mul(secret_k, gen)
    eval_z = ec_mul(secret_k, blinded_pt)
    if pub_y is None or eval_z is None:
        raise ValueError("Degenerate point encountered during DLEQ proof generation.")
    if evaluated_pt is not None and evaluated_pt != eval_z:
        raise ValueError("evaluated_pt does not equal secret_k * blinded_pt.")

    w = secrets.randbelow(_N - 1) + 1
    a1 = ec_mul(w, gen)
    a2 = ec_mul(w, blinded_pt)
    if a1 is None or a2 is None:
        raise ValueError("Degenerate nonce commitment in DLEQ proof.")

    c = _dleq_challenge(gen, blinded_pt, pub_y, eval_z, a1, a2, context=context)
    s = (w + c * secret_k) % _N

    return {
        "protocol": "Chaum-Pedersen-DLEQ (NIST P-256, Fiat-Shamir SHA-256)",
        "public_key": pt_to_hex(pub_y),
        "a1": pt_to_hex(a1),
        "a2": pt_to_hex(a2),
        "challenge": f"{c:064x}",
        "response": f"{s:064x}",
    }


def verify_dleq(
    proof: dict[str, Any],
    public_key: ECPoint,
    blinded_pt: ECPoint,
    evaluated_pt: ECPoint,
    *,
    base_pt: ECPoint | None = None,
    context: bytes = b"",
) -> bool:
    """Verify a Chaum-Pedersen DLEQ proof that log_G(Y) == log_B(Z) on NIST P-256."""
    if not isinstance(proof, dict):
        return False
    gen = _G if base_pt is None else base_pt
    for pt in (gen, public_key, blinded_pt, evaluated_pt):
        if pt is None or not ec_on_curve(pt):
            return False
    assert gen is not None and public_key is not None and blinded_pt is not None and evaluated_pt is not None

    try:
        a1 = hex_to_pt(proof.get("a1"))
        a2 = hex_to_pt(proof.get("a2"))
        if a1 is None or a2 is None:
            return False
        c_hex = proof.get("challenge")
        s_hex = proof.get("response")
        if not isinstance(c_hex, str) or not isinstance(s_hex, str):
            return False
        if len(c_hex) != 64 or len(s_hex) != 64:
            return False
        c = int(c_hex, 16)
        s = int(s_hex, 16)
        if not (0 <= c < _N and 0 <= s < _N):
            return False
        if proof.get("public_key") is not None:
            proof_pk = hex_to_pt(proof.get("public_key"))
            if proof_pk != public_key:
                return False
    except (ValueError, TypeError):
        return False

    c_expected = _dleq_challenge(gen, blinded_pt, public_key, evaluated_pt, a1, a2, context=context)
    if not hmac.compare_digest(f"{c:064x}", f"{c_expected:064x}"):
        return False

    # Check s*G == A1 + c*Y  AND  s*B == A2 + c*Z
    lhs1 = ec_mul(s, gen)
    rhs1 = ec_add(a1, ec_mul(c, public_key))
    if lhs1 is None or rhs1 is None or lhs1 != rhs1:
        return False

    lhs2 = ec_mul(s, blinded_pt)
    rhs2 = ec_add(a2, ec_mul(c, evaluated_pt))
    if lhs2 is None or rhs2 is None or lhs2 != rhs2:
        return False

    return True


def _resolve_network_salt(network_salt: bytes | None) -> tuple[bytes, str]:
    """Resolve network salt from caller, environment master secret, or fresh per-session CSPRNG."""
    if network_salt is not None:
        if not isinstance(network_salt, (bytes, bytearray)) or len(network_salt) == 0:
            raise ValueError("network_salt must be non-empty bytes.")
        return bytes(network_salt), "caller"

    for env_name in ("OATHWARD_MASTER_KEY", "RAKSHA_SECRET"):
        val = os.environ.get(env_name, "").strip()
        if val:
            derived = hashlib.blake2b(
                val.encode("utf-8"),
                person=b"OW-PSI-SALT-V2",
                digest_size=32,
            ).digest()
            return derived, f"env:{env_name}"

    return secrets.token_bytes(32), "ephemeral_csprng"


def trilingual_salted_key(record: dict[str, Any], network_salt: bytes | None = None) -> bytes:
    """Linear-diffusion salted trilingual phonetic identity digest unifying EN/HI/KN referrals."""
    active_salt, _ = _resolve_network_salt(network_salt)
    raw_name = str(record.get("name") or "")
    # Apply phonetic_key per token so Kannada/Hindi trailing-vowel normalization applies to given & family names
    toks = [phonetic_key(t) for t in canonical_latin_name(raw_name).split() if t.strip()]
    name_pk = "_".join(t for t in toks if t)
    sex = str(record.get("sex") or "").strip().upper()[:1]
    birth_year = str(record.get("birth_year") or str(record.get("dob") or "")[:4]).strip()
    canonical = f"{name_pk}|{sex}|{birth_year}"
    return hashlib.blake2b(active_salt + b"|" + canonical.encode("utf-8"), digest_size=32).digest()


def run_ecdh_oprf_psi_ca(
    hospital_a_records: list[dict[str, Any]],
    hospital_b_records: list[dict[str, Any]],
    network_salt: bytes | None = None,
) -> dict[str, Any]:
    """Execute full 3-round ECDH-OPRF PSI-CA with Chaum-Pedersen DLEQ verification across two hospitals."""
    active_salt, salt_source = _resolve_network_salt(network_salt)

    # Hospital B secret OPRF scalar k_B and committed public key Y_B = k_B * G
    k_b = secrets.randbelow(_N - 2) + 1
    y_b = ec_mul(k_b, _G)
    assert y_b is not None

    # Round 1 (Hospital A): hash each EN/HI/KN patient to P-256 and blind with per-record r_i
    a_blinds: list[tuple[int, tuple[int, int]]] = []
    for rec in hospital_a_records:
        key_bytes = trilingual_salted_key(rec, active_salt)
        pt = hash_to_p256_point(key_bytes)
        r_i = secrets.randbelow(_N - 2) + 1
        blinded = ec_mul(r_i, pt)
        assert blinded is not None
        a_blinds.append((r_i, blinded))

    # Round 2 (Hospital B): evaluate OPRF on A's blinded points with DLEQ proofs AND on B's own records
    evaluated_for_a: list[tuple[tuple[int, int], dict[str, Any]]] = []
    for idx, (_, b_pt) in enumerate(a_blinds):
        z_pt = ec_mul(k_b, b_pt)
        assert z_pt is not None
        ctx = f"psi-ca-round2|{idx}".encode("ascii")
        dleq_proof = prove_dleq(k_b, b_pt, z_pt, context=ctx)
        evaluated_for_a.append((z_pt, dleq_proof))

    b_tokens: set[str] = set()
    for rec in hospital_b_records:
        key_bytes = trilingual_salted_key(rec, active_salt)
        pt = hash_to_p256_point(key_bytes)
        tok_pt = ec_mul(k_b, pt)
        assert tok_pt is not None
        b_tokens.add(hashlib.sha256(f"{tok_pt[0]:064x}{tok_pt[1]:064x}".encode("ascii")).hexdigest())

    # Round 3 (Hospital A): verify every DLEQ proof against Y_B BEFORE unblinding with r_i^-1 mod N
    a_unblinded_tokens: set[str] = set()
    dleq_verified_count = 0
    for idx, ((r_i, b_pt), (z_pt, dleq_proof)) in enumerate(zip(a_blinds, evaluated_for_a)):
        ctx = f"psi-ca-round2|{idx}".encode("ascii")
        if not verify_dleq(dleq_proof, y_b, b_pt, z_pt, context=ctx):
            raise ValueError(f"Chaum-Pedersen DLEQ verification failed for record index {idx}.")
        dleq_verified_count += 1
        r_inv = pow(r_i, -1, _N)
        t_pt = ec_mul(r_inv, z_pt)
        assert t_pt is not None
        a_unblinded_tokens.add(hashlib.sha256(f"{t_pt[0]:064x}{t_pt[1]:064x}".encode("ascii")).hexdigest())

    overlap_cardinality = len(a_unblinded_tokens & b_tokens)
    dedup_unique_total = len(a_unblinded_tokens) + len(b_tokens) - overlap_cardinality

    return {
        "protocol": "ECDH-OPRF-PSI-CA+Chaum-Pedersen-DLEQ (NIST P-256)",
        "hospital_a_count": len(hospital_a_records),
        "hospital_b_count": len(hospital_b_records),
        "duplicate_referrals_detected": overlap_cardinality,
        "deduplicated_unique_patients": dedup_unique_total,
        "zero_raw_phi_exchanged": True,
        "trilingual_en_hi_kn_enabled": True,
        "dleq_verified": dleq_verified_count == len(a_blinds),
        "dleq_proofs_verified": dleq_verified_count,
        "hospital_b_public_key": pt_to_hex(y_b),
        "salt_source": salt_source,
    }
