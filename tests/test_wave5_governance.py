"""Wave 5 Governance Hardening Tests (F60, F62, F63, F64, F65, F66).

Covers:
  - F60 (`zk_proofs.py`): constant-time Montgomery ladder edge scalars vs affine reference,
    proving_time_ms / proof_bytes metadata, strict threshold validation, oathward_verify compat.
  - F62 (`break_glass.py`): WORM logging on success & denied attempts + _GLOBAL_WORM hook,
    _zeroized enforcement & persistence across reload, SQLite WAL (no plaintext MRN or unencrypted
    shares), distinct Ed25519 custodian challenge-response signatures, replay & skew rejection.
  - F63 (`watermark.py`): multi-column QIM + Tardos codeword across hba1c/creatinine/platelets/
    systolic_bp, survival vs shuffling, 50% subsampling, round(hba1c, 1) with rounding_stripped
    telemetry, 2-recipient averaging & row-mixing collusion, token-invariant zero-width-free text
    forensic watermark, and legacy v1 demo_pack backward compatibility.
  - F64 (`privacy_passport.py`): zero hardcoded key literal, offline self-verifiable Ed25519 QR
    mini-signature + OpenCV round-trip decode, SQLite WAL persistence & revocation checks.
  - F65–F66 (`dpdp_engine.py`): real HIPAA/GDPR policy-as-code evaluation, real non-hardcoded
    sdf_obligations, unscaled param_l2_delta matching manual unscaling, asymmetric Ed25519/ML-DSA-65
    consent artifacts + revocation list, multi-seed MIAU bootstrap CI, explicit miau_mode, and
    cross-store SQLite cascade tombstone propagation across hitl_queue/break_glass/privacy_passport/
    iomt_defense.
"""
from __future__ import annotations

import ast
import base64
import csv
import datetime as dt
import json
import random
import sqlite3
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from sklearn.linear_model import LogisticRegression

import oathward_verify
from src.clinical_ai.fidelity_causal_fairness import generate_synthetic_clinical_cohort
from src.governance import break_glass as bg_mod
from src.governance.break_glass import (
    CUSTODIANS,
    PQBreakGlassVault,
    sign_custodian_approval,
)
from src.governance.dpdp_engine import (
    cascade_erasure_orchestrator,
    evaluate_policy_and_sdf_dpia,
    execute_rule8_erasure_and_miau_certificate,
    mint_dual_consent_artifact,
    propagate_tombstone_to_sqlite_stores,
    validate_dual_consent_artifact,
)
from src.governance.pq_crypto import HybridKEMKeypair, HybridSigningKeypair
from src.governance.privacy_passport import (
    PrivacyPassportStore,
    generate_privacy_passport,
    is_revoked,
    revoke_passport,
    verify_passport_qr_offline,
)
from src.governance.watermark import (
    detect_watermark,
    embed_recipient_watermark,
    embed_text_forensic_watermark,
    trace_leaked_dataset,
    trace_text_forensic_watermark,
    trace_traitor,
)
from src.governance.worm_ledger import PQWormAuditLedger
from src.governance.zk_proofs import (
    G,
    H,
    N,
    ec_add,
    ec_mul,
    ec_neg,
    ec_on_curve,
    prove_zk_compliance_and_dp,
    verify_zk_compliance_and_dp,
)
from src.indic.hitl_queue import HITLReviewQueue
from src.protocols.iomt_defense import IoMTIntrusionGuard

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ec_mul_affine_ref(k: int, pt: tuple[int, int] | None) -> tuple[int, int] | None:
    """Reference double-and-add affine scalar multiplication for differential testing."""
    if pt is None:
        return None
    k %= N
    if k == 0:
        return None
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = pt
    while k > 0:
        if k & 1:
            res = ec_add(res, addend)
        addend = ec_add(addend, addend)
        k >>= 1
    return res


# ---------------------------------------------------------------------------
# F60: Constant-time Montgomery ladder ec_mul, metadata, validation, verify
# ---------------------------------------------------------------------------

def test_f60_zk_montgomery_ladder_edge_scalars_and_compat(tmp_path: Path) -> None:
    # Differential verification against affine double-and-add reference
    edge_scalars = [0, 1, 2, 3, 7, 255, 256, N - 2, N - 1, N, N + 1, 2 * N + 5]
    rng = random.Random(202605)
    random_scalars = [rng.randrange(1, N) for _ in range(10)]

    for sc in edge_scalars + random_scalars:
        got_g = ec_mul(sc, G)
        ref_g = _ec_mul_affine_ref(sc, G)
        assert got_g == ref_g, f"Mismatch for scalar {sc} on G"
        assert ec_on_curve(got_g)

        got_h = ec_mul(sc, H)
        ref_h = _ec_mul_affine_ref(sc, H)
        assert got_h == ref_h, f"Mismatch for scalar {sc} on H"
        assert ec_on_curve(got_h)

    assert ec_mul(0, G) is None
    assert ec_mul(1, G) == G
    assert ec_mul(2, G) == ec_add(G, G)
    assert ec_mul(N - 1, G) == ec_neg(G)
    assert ec_mul(-1, G) == ec_neg(G)
    assert ec_mul(N, G) is None
    assert ec_mul(12345, None) is None

    # Confirm bool rejected
    with pytest.raises(ValueError, match="not bool"):
        ec_mul(True, G)  # type: ignore[arg-type]

    # Confirm fixed 256-iteration loop present in ec_mul AST
    zk_src = (REPO_ROOT / "src" / "governance" / "zk_proofs.py").read_text(encoding="utf-8")
    assert "range(255, -1, -1)" in zk_src

    # Threshold validation error messages
    for bad_kwargs, match in [
        ({"k_min_actual": 5, "k_threshold": 0, "pii_leaks_actual": 0, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0}, "k_threshold"),
        ({"k_min_actual": -1, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0}, "negative"),
        ({"k_min_actual": 5, "k_threshold": 5, "pii_leaks_actual": -1, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0}, "negative"),
        ({"k_min_actual": 5, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": -0.1, "epsilon_ceiling": 2.0}, "negative"),
        ({"k_min_actual": 5, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": float("nan"), "epsilon_ceiling": 2.0}, "finite"),
        ({"k_min_actual": 5, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0, "l_threshold": 0}, "l_threshold"),
        ({"k_min_actual": 5, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0, "fairness_delta": -0.01}, "negative"),
        ({"k_min_actual": 5.5, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0}, "integer"),
        ({"k_min_actual": True, "k_threshold": 5, "pii_leaks_actual": 0, "epsilon_spent": 1.0, "epsilon_ceiling": 2.0}, "numeric"),
    ]:
        with pytest.raises(ValueError, match=match):
            prove_zk_compliance_and_dp(**bad_kwargs)

    # Generate proof + check proving_time_ms / proof_bytes metadata + full oathward_verify compat
    samples = [{"psn": "PSN-ZK1", "dx": "A90"}, {"psn": "PSN-ZK2", "dx": "E11.9"}]
    proof = prove_zk_compliance_and_dp(
        k_min_actual=9,
        k_threshold=5,
        pii_leaks_actual=0,
        epsilon_spent=1.0,
        epsilon_ceiling=2.0,
        sanitized_records=samples,
        batch_id="w5-zk-compat",
    )
    assert isinstance(proof["proving_time_ms"], float) and proof["proving_time_ms"] >= 0.0
    exact_bytes = len(json.dumps(proof, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    assert proof["proof_bytes"] == exact_bytes
    assert verify_zk_compliance_and_dp(proof)["verified"] is True

    signer = HybridSigningKeypair.generate()
    worm = PQWormAuditLedger(signer=signer)
    worm.append("ZK_PROOF_EMITTED", {"batch_id": "w5-zk-compat"})
    judge_bundle = {
        "zk_compliance_dp_proof": proof,
        "worm_ledger_entries": worm.export_entries(),
        "sanitized_samples": samples,
    }
    jv = oathward_verify.verify_judge_bundle(judge_bundle, trusted_key=signer.public_bundle())
    assert jv["overall_verified"] is True
    assert jv["checks"]["zk_compliance_dp_proof"]["verified"] is True


# ---------------------------------------------------------------------------
# F62: Break-Glass SQLite WAL, WORM logging (success+denied), Ed25519 challenge-response
# ---------------------------------------------------------------------------

def test_f62_break_glass_sqlite_worm_ed25519_and_zeroization(tmp_path: Path) -> None:
    db_file = tmp_path / "bg_vault.sqlite"
    worm = PQWormAuditLedger()

    # Duplicate custodian Ed25519 public key MUST be rejected!
    dup_priv = ed25519.Ed25519PrivateKey.generate()
    with pytest.raises(ValueError, match="distinct Ed25519"):
        PQBreakGlassVault(
            custodian_ed25519_public_keys={r: dup_priv.public_key() for r in CUSTODIANS},
            worm_ledger=worm,
            db_path=db_file,
        )

    cust_privs = {role: ed25519.Ed25519PrivateKey.generate() for role in CUSTODIANS}
    cust_pubs = {role: priv.public_key() for role, priv in cust_privs.items()}

    vault = PQBreakGlassVault(
        worm_ledger=worm,
        db_path=db_file,
        custodian_ed25519_public_keys=cust_pubs,
    )
    try:
        # Check SQLite WAL mode
        conn = sqlite3.connect(str(db_file))
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal"
        finally:
            conn.close()

        vault.seal_patient_record("PSN-BG-99", {"mrn": "SECRET-MRN-9988", "phone": "9845099881"})
        vault.zeroize_sealing_key()
        assert vault.is_zeroized is True

        # Zero plaintext MRN / phone / unencrypted Shamir shares in SQLite file bytes!
        raw_db_text = db_file.read_bytes().decode("latin-1", errors="ignore")
        assert "SECRET-MRN-9988" not in raw_db_text
        assert "9845099881" not in raw_db_text
        assert "y_hex" not in raw_db_text

        # Sealing after zeroization MUST fail closed
        with pytest.raises(RuntimeError):
            vault.seal_patient_record("PSN-AFTER", {"mrn": "BLOCKED"})

        # Denied attempt #1: quorum not met -> logged to WORM!
        d1 = vault.unlock_single_patient("PSN-BG-99", ["CMO"], "Emergency lab alert")
        assert d1["unlocked"] is False
        assert worm.export_entries()[-1]["record"]["event_type"] == "BREAK_GLASS_UNLOCK_DENIED"

        # Denied attempt #2: missing challenge-response signatures when Ed25519 keys configured
        d2 = vault.unlock_single_patient("PSN-BG-99", ["CMO", "DPO"], "Emergency lab alert")
        assert d2["unlocked"] is False and d2["reason"] == "missing_challenge_fields"

        # Denied attempt #3: single-insider spoofing (CMO signs for both CMO and DPO!)
        ch = vault.issue_unlock_challenge("PSN-BG-99")
        spoof_sigs = {
            "CMO": sign_custodian_approval(cust_privs["CMO"], ch["request_id"], ch["psn"], ch["challenge_nonce"], ch["timestamp"]),
            "DPO": sign_custodian_approval(cust_privs["CMO"], ch["request_id"], ch["psn"], ch["challenge_nonce"], ch["timestamp"]),
        }
        d3 = vault.unlock_single_patient(
            "PSN-BG-99", ["CMO", "DPO"], "Emergency lab alert",
            custodian_signatures=spoof_sigs,
            request_id=ch["request_id"],
            challenge_nonce=ch["challenge_nonce"],
            timestamp=ch["timestamp"],
        )
        assert d3["unlocked"] is False and d3["reason"] == "invalid_custodian_signature"

        # Denied attempt #4: expired timestamp
        old_ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)).isoformat()
        old_sigs = {
            role: sign_custodian_approval(cust_privs[role], ch["request_id"], ch["psn"], ch["challenge_nonce"], old_ts)
            for role in ("CMO", "DPO")
        }
        d4 = vault.unlock_single_patient(
            "PSN-BG-99", ["CMO", "DPO"], "Emergency lab alert",
            custodian_signatures=old_sigs,
            request_id=ch["request_id"],
            challenge_nonce=ch["challenge_nonce"],
            timestamp=old_ts,
        )
        assert d4["unlocked"] is False and d4["reason"] == "challenge_timestamp_expired"

        # Valid 2-of-3 Ed25519 challenge-response unlock -> SUCCEEDS & logged to WORM!
        ch_ok = vault.issue_unlock_challenge("PSN-BG-99")
        valid_sigs = {
            role: sign_custodian_approval(cust_privs[role], ch_ok["request_id"], ch_ok["psn"], ch_ok["challenge_nonce"], ch_ok["timestamp"])
            for role in ("CMO", "Ethics_Board")
        }
        ok = vault.unlock_single_patient(
            "PSN-BG-99", ["CMO", "Ethics_Board"], "Critical blood-bank recall alert",
            custodian_signatures=valid_sigs,
            request_id=ch_ok["request_id"],
            challenge_nonce=ch_ok["challenge_nonce"],
            timestamp=ch_ok["timestamp"],
        )
        assert ok["unlocked"] is True
        assert ok["custodian_challenge_verified"] is True
        assert ok["recalled_record"]["mrn"] == "SECRET-MRN-9988"
        last_worm = worm.export_entries()[-1]["record"]
        assert last_worm["event_type"] == "BREAK_GLASS_SINGLE_PATIENT_UNLOCK"
        assert "SECRET-MRN-9988" not in json.dumps(last_worm)
        assert "9845099881" not in json.dumps(last_worm)

        # Replay of same nonce MUST be rejected!
        replay = vault.unlock_single_patient(
            "PSN-BG-99", ["CMO", "Ethics_Board"], "Critical blood-bank recall alert",
            custodian_signatures=valid_sigs,
            request_id=ch_ok["request_id"],
            challenge_nonce=ch_ok["challenge_nonce"],
            timestamp=ch_ok["timestamp"],
        )
        assert replay["unlocked"] is False and replay["reason"] == "challenge_nonce_replay"
    finally:
        vault.close()

    # Reload persisted vault: zeroized=1, Ed25519 enforcement, and used nonces persist!
    reloaded = PQBreakGlassVault(db_path=db_file)
    try:
        assert reloaded.is_zeroized is True
        with pytest.raises(RuntimeError):
            reloaded.seal_patient_record("PSN-RELOAD-SEAL", {"mrn": "NO"})
        # Cannot silently downgrade to legacy_quorum_only after reload!
        down = reloaded.unlock_single_patient(
            "PSN-BG-99", ["CMO", "DPO"], "Attempt unsigned after reload", require_signatures=False
        )
        assert down["unlocked"] is False and down["reason"] == "missing_challenge_fields"
    finally:
        reloaded.close()

    # Substituting custodian Ed25519 keys on reload MUST raise ValueError
    rogue_privs = {role: ed25519.Ed25519PrivateKey.generate() for role in CUSTODIANS}
    with pytest.raises(ValueError, match="do not match persisted"):
        PQBreakGlassVault(
            db_path=db_file,
            custodian_ed25519_public_keys={r: p.public_key() for r, p in rogue_privs.items()},
        )

    # Full reload + decrypt round-trip WITH persisted KEMs + concurrent nonce race + tampered share fail-closed
    race_db = tmp_path / "bg_race.sqlite"
    race_worm = PQWormAuditLedger()
    kems = {role: HybridKEMKeypair.generate(key_id=f"kem-{role.lower()}") for role in CUSTODIANS}
    rprivs = {role: ed25519.Ed25519PrivateKey.generate() for role in CUSTODIANS}
    rpubs = {role: p.public_key() for role, p in rprivs.items()}
    rv = PQBreakGlassVault(
        worm_ledger=race_worm,
        db_path=race_db,
        custodian_ed25519_public_keys=rpubs,
        custodian_kems=kems,
    )
    rv.seal_patient_record("PSN-RACE", {"mrn": "RACE-MRN-1"})
    rv.zeroize_sealing_key()
    ch_race = rv.issue_unlock_challenge("PSN-RACE")
    sigs_race = {
        r: sign_custodian_approval(rprivs[r], ch_race["request_id"], ch_race["psn"], ch_race["challenge_nonce"], ch_race["timestamp"])
        for r in ("CMO", "DPO")
    }
    barrier = threading.Barrier(4)
    race_outcomes: list[tuple[bool, str | None]] = []
    race_lock = threading.Lock()

    def _race_worker() -> None:
        barrier.wait()
        res = rv.unlock_single_patient(
            "PSN-RACE",
            ["CMO", "DPO"],
            "Concurrent nonce replay probe",
            custodian_signatures=sigs_race,
            request_id=ch_race["request_id"],
            challenge_nonce=ch_race["challenge_nonce"],
            timestamp=ch_race["timestamp"],
        )
        with race_lock:
            race_outcomes.append((res["unlocked"], res.get("reason")))

    threads = [threading.Thread(target=_race_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for ok, _ in race_outcomes if ok) == 1
    assert sum(1 for ok, rsn in race_outcomes if not ok and rsn == "challenge_nonce_replay") == 3
    rv.close()

    rv_reload = PQBreakGlassVault(worm_ledger=race_worm, db_path=race_db, custodian_kems=kems)
    try:
        ch_rel = rv_reload.issue_unlock_challenge("PSN-RACE")
        sigs_rel = {
            r: sign_custodian_approval(rprivs[r], ch_rel["request_id"], ch_rel["psn"], ch_rel["challenge_nonce"], ch_rel["timestamp"])
            for r in ("CMO", "DPO")
        }
        rel_ok = rv_reload.unlock_single_patient(
            "PSN-RACE",
            ["CMO", "DPO"],
            "Reloaded KEM decrypt check",
            custodian_signatures=sigs_rel,
            request_id=ch_rel["request_id"],
            challenge_nonce=ch_rel["challenge_nonce"],
            timestamp=ch_rel["timestamp"],
        )
        assert rel_ok["unlocked"] is True and rel_ok["recalled_record"]["mrn"] == "RACE-MRN-1"

        # Tamper sealed share -> fails closed and logs BREAK_GLASS_UNLOCK_DENIED to WORM
        rv_reload._sealed_shares["CMO"]["ciphertext_b64"] = "AAAA"
        ch_bad = rv_reload.issue_unlock_challenge("PSN-RACE")
        sigs_bad = {
            r: sign_custodian_approval(rprivs[r], ch_bad["request_id"], ch_bad["psn"], ch_bad["challenge_nonce"], ch_bad["timestamp"])
            for r in ("CMO", "DPO")
        }
        rel_bad = rv_reload.unlock_single_patient(
            "PSN-RACE",
            ["CMO", "DPO"],
            "Tampered share check",
            custodian_signatures=sigs_bad,
            request_id=ch_bad["request_id"],
            challenge_nonce=ch_bad["challenge_nonce"],
            timestamp=ch_bad["timestamp"],
        )
        assert rel_bad["unlocked"] is False and rel_bad["reason"] == "decryption_failed"
        assert race_worm.export_entries()[-1]["record"]["event_type"] == "BREAK_GLASS_UNLOCK_DENIED"
    finally:
        rv_reload.close()

    # Test _GLOBAL_WORM hook
    global_worm = PQWormAuditLedger()
    bg_mod.set_global_worm_ledger(global_worm)
    try:
        gv = PQBreakGlassVault()
        gv.seal_patient_record("PSN-GW", {"mrn": "GW-1"})
        gv.unlock_single_patient("PSN-GW", ["CMO"], "denied single custodian")
        assert len(global_worm.export_entries()) == 1
        assert global_worm.export_entries()[0]["record"]["event_type"] == "BREAK_GLASS_UNLOCK_DENIED"
    finally:
        bg_mod.set_global_worm_ledger(None)

    assert worm.verify_integrity()["verified"] is True


# ---------------------------------------------------------------------------
# F63: Multi-column QIM + Tardos Collusion-Resistant & Token-Invariant Text Watermark
# ---------------------------------------------------------------------------

def test_f63_watermark_shuffle_subsample_round_collusion_and_text() -> None:
    secret = b"wave5-watermark-master-key-32b!!"
    rng = random.Random(2026)
    base_rows = [
        {
            "psn": f"PSN-W{i:04d}",
            "hba1c": round(5.5 + (i % 50) * 0.1, 2),
            "creatinine": round(0.7 + (i % 25) * 0.05, 2),
            "platelets": 150 + (i % 120),
            "systolic_bp": 110 + (i % 45),
        }
        for i in range(160)
    ]
    candidates = ["LAB_A", "LAB_B", "LAB_C", "LAB_D", "LAB_E"]

    wm_b, meta_b = embed_recipient_watermark(base_rows, "LAB_B", secret, watermark_headers=True)
    wm_d, _ = embed_recipient_watermark(base_rows, "LAB_D", secret)
    assert meta_b["scheme"] == "v2_multicolumn_qim_tardos"
    assert set(meta_b["columns_watermarked"]) == {"platelets", "systolic_bp", "creatinine", "hba1c"}
    assert meta_b["header_order_watermarked"] is True

    # Clinical perturbations strictly bounded and format-preserving (no 8.201!)
    for orig, mod in zip(base_rows, wm_b):
        assert abs(mod["platelets"] - orig["platelets"]) <= 1 and isinstance(mod["platelets"], int)
        assert abs(mod["systolic_bp"] - orig["systolic_bp"]) <= 1 and isinstance(mod["systolic_bp"], int)
        assert abs(mod["creatinine"] - orig["creatinine"]) <= 0.011
        assert abs(mod["hba1c"] - orig["hba1c"]) <= 0.011
        assert round(mod["hba1c"], 2) == mod["hba1c"]

    # 1. Row shuffling + 50% random row subsampling + round(hba1c, 1)!
    attacked = [dict(r) for r in wm_b]
    rng.shuffle(attacked)
    attacked = attacked[:80]
    for r in attacked:
        r["hba1c"] = round(r["hba1c"], 1)

    res_round = detect_watermark(attacked, candidates, secret)
    assert res_round["trace_confirmed"] is True
    assert res_round["traitor_identified"] == "LAB_B"
    assert res_round["confidence_z_score"] > 5.0
    assert "hba1c" in res_round["rounding_stripped"]
    assert res_round["per_column_survival"]["hba1c"]["rounding_stripped"] is True
    assert res_round["per_column_survival"]["platelets"]["usable"] is True
    assert res_round["per_column_survival"]["systolic_bp"]["usable"] is True
    assert res_round["per_column_survival"]["creatinine"]["usable"] is True
    assert res_round["header_order_traitor"] == "LAB_B"

    # 1b. Partial rounding (60% of hba1c rounded to 1 decimal) flagged in telemetry
    partial_round = [dict(r) for r in wm_b]
    for i in range(96):
        partial_round[i]["hba1c"] = round(partial_round[i]["hba1c"], 1)
    res_part = trace_leaked_dataset(partial_round, candidates, secret)
    assert res_part["traitor_identified"] == "LAB_B"
    assert res_part["per_column_survival"]["hba1c"]["partial_rounding_detected"] is True

    # 1c. Header-order permutation alone attributes traitor when numeric values are stripped
    stripped_only = [
        {k: (None if k != "psn" else v) for k, v in r.items()}
        for r in wm_b[:20]
    ]
    res_hdr = trace_leaked_dataset(stripped_only, candidates, secret)
    assert res_hdr["traitor_identified"] == "LAB_B"
    assert res_hdr["header_order_traitor"] == "LAB_B"

    # 2. 2-recipient averaging collusion (LAB_B + LAB_D) WITH round(hba1c, 1)
    avg_colluded = []
    for rb, rd in zip(wm_b, wm_d):
        avg_colluded.append({
            "psn": rb["psn"],
            "hba1c": round((rb["hba1c"] + rd["hba1c"]) / 2.0, 1),
            "creatinine": round((rb["creatinine"] + rd["creatinine"]) / 2.0, 2),
            "platelets": round((rb["platelets"] + rd["platelets"]) / 2.0),
            "systolic_bp": round((rb["systolic_bp"] + rd["systolic_bp"]) / 2.0),
        })
    rng.shuffle(avg_colluded)
    res_avg = trace_traitor(avg_colluded, candidates, secret)
    assert res_avg["collusion_detected"] is True
    assert {"LAB_B", "LAB_D"}.issubset(set(res_avg["suspected_colluders"]))
    assert "LAB_A" not in res_avg["suspected_colluders"]
    assert "LAB_C" not in res_avg["suspected_colluders"]
    assert "LAB_E" not in res_avg["suspected_colluders"]

    # 3. 2-recipient row-mixing collusion (50% rows from LAB_B + 50% rows from LAB_D)
    mix_colluded = wm_b[:80] + wm_d[80:]
    rng.shuffle(mix_colluded)
    res_mix = trace_leaked_dataset(mix_colluded, candidates, secret)
    assert res_mix["collusion_detected"] is True
    assert {"LAB_B", "LAB_D"}.issubset(set(res_mix["suspected_colluders"]))

    # 4. Token-invariant, zero-width-free, synonym-free whitespace text forensic watermark
    clinical_text = (
        "Patient presented with acute febrile illness and thrombocytopenia consistent with dengue "
        "fever requiring intravenous crystalloid hydration serial hematocrit monitoring platelet "
        "count surveillance electrolyte correction antipyretic therapy avoidance of nonsteroidal "
        "antiinflammatory medications close hemodynamic observation and daily outpatient follow up "
        "after defervescence with warning sign counseling for mucosal bleeding persistent vomiting "
        "abdominal tenderness lethargy restlessness and rising hematocrit values on laboratory panels."
    )
    wm_text, tmeta = embed_text_forensic_watermark(clinical_text, "LAB_D", secret)
    assert tmeta["zero_width_chars_used"] is False
    assert tmeta["token_invariant"] is True
    assert wm_text.split() == clinical_text.split()
    t_res = trace_text_forensic_watermark(wm_text, candidates, secret)
    assert t_res["trace_confirmed"] is True
    assert t_res["traitor_identified"] == "LAB_D"

    # Leading/trailing excerpt trimming must STILL attribute LAB_D!
    trimmed_text = " ".join(wm_text.split(" ")[3:-3])
    t_trim = trace_text_forensic_watermark(trimmed_text, candidates, secret)
    assert t_trim["trace_confirmed"] is True
    assert t_trim["traitor_identified"] == "LAB_D"

    # 5. Regenerated demo_pack leak CSV uses v2 watermarking & traces cleanly to RES-02
    demo_dir = REPO_ROOT / "demo_pack" / "act4_governance_verify"
    if (demo_dir / "darkweb_watermarked_leak_RES02.csv").is_file():
        wm_meta = json.loads((demo_dir / "watermark_trace_request.json").read_text(encoding="utf-8"))
        rows_demo = []
        with (demo_dir / "darkweb_watermarked_leak_RES02.csv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for num_col in ("hba1c", "creatinine", "platelets", "systolic_bp"):
                    if num_col in row and row[num_col] != "":
                        row[num_col] = float(row[num_col])
                rows_demo.append(row)
        traced_demo = trace_leaked_dataset(rows_demo, wm_meta["candidates"], wm_meta["demo_watermark_secret_utf8"].encode("utf-8"))
        assert traced_demo["scheme"] == "v2_multicolumn_qim_tardos"
        assert traced_demo["traitor_identified"] == "RES-02"
        assert traced_demo["trace_confirmed"] is True

    # 6. Backward compatibility with inline v1 legacy ±0.001 hba1c parity watermark
    from src.governance.watermark import _row_watermark_bit

    v1_secret = b"v1-legacy-compat-secret-32bytes!"
    v1_rows = []
    for i in range(60):
        rid = f"P{i:03d}"
        bit = _row_watermark_bit(v1_secret, "RES-02", rid)
        base_tenth = 65 + (i % 25)
        v1_rows.append({"psn": rid, "hba1c": round(base_tenth / 10.0 + (0.001 if bit else 0.0), 3)})
    legacy = trace_leaked_dataset(v1_rows, ["RES-01", "RES-02", "RES-03"], v1_secret)
    assert legacy["scheme"] == "v1_legacy_hba1c_milli"
    assert legacy["traitor_identified"] == "RES-02"


# ---------------------------------------------------------------------------
# F64: Privacy Passport — zero hardcoded key, offline Ed25519 QR, SQLite revoke
# ---------------------------------------------------------------------------

def test_f64_privacy_passport_no_hardcoded_key_offline_qr_and_sqlite_revoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pp_src = (REPO_ROOT / "src" / "governance" / "privacy_passport.py").read_text(encoding="utf-8")
    assert "oathward-passport-gate-key-32b!!" not in pp_src

    db_file = tmp_path / "passports.sqlite"
    monkeypatch.delenv("OATHWARD_MASTER_KEY", raising=False)
    monkeypatch.delenv("RAKSHA_SECRET", raising=False)

    # Works with zero env vars & no explicit signing_key (CSPRNG fallback!)
    pp = generate_privacy_passport(
        "PSN-QR-77",
        patient_age=41,
        active_consents=[{"artifact_id": "CONS-1", "purpose": "research", "abdm_hi_types": ["DiagnosticReport"]}],
        access_log=[{"accessor_role": "Clinician", "facility": "KMC", "purpose": "care"}],
        db_path=db_file,
    )
    assert pp["qr_offline_verified"] is True
    assert pp["qr_payload"].startswith("OWP2|")

    # Round-trip OpenCV decode + offline Ed25519 signature verification
    png = base64.b64decode(pp["qr_png_base64"])
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert decoded == pp["qr_payload"]
    off_ok = verify_passport_qr_offline(decoded, expected_pubkey_b64u=pp["qr_ed25519_pubkey_b64u"])
    assert off_ok["verified"] is True
    assert off_ok["patient_psn"] == "PSN-QR-77"

    # Tampered QR payload MUST fail offline Ed25519 verification
    tampered = decoded.replace("AI=1", "AI=0") if "AI=1" in decoded else decoded.replace("AI=0", "AI=1")
    assert verify_passport_qr_offline(tampered)["verified"] is False
    # Wrong pinned pubkey MUST fail
    assert verify_passport_qr_offline(decoded, expected_pubkey_b64u="A" * 43)["verified"] is False

    # Forged QR with mismatched key_id_short / bad proof_prefix / bad date / bad sec9_code MUST fail
    atk = ed25519.Ed25519PrivateKey.generate()
    b64u = lambda b: base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")
    atk_pub = atk.public_key().public_bytes_raw()
    bad_body = "OWP2|PSN-FAKE|ZZZZZZZZZZZZZZZZZZZZZZZZ|not-a-date|AI=1|XX|deadbeef"
    bad_sig = atk.sign(b"OathWard-Passport-QR-v2|" + bad_body.encode("utf-8"))
    assert verify_passport_qr_offline(f"{bad_body}|{b64u(atk_pub)}|{b64u(bad_sig)}")["verified"] is False
    # Valid claims format but mismatched key_id_short MUST fail
    kid_mismatch_body = "OWP2|PSN-FAKE|" + "a" * 24 + "|2026-12-27|AI=1|AD|deadbeef"
    kid_sig = atk.sign(b"OathWard-Passport-QR-v2|" + kid_mismatch_body.encode("utf-8"))
    assert verify_passport_qr_offline(f"{kid_mismatch_body}|{b64u(atk_pub)}|{b64u(kid_sig)}")["verified"] is False

    # is_revoked on non-existent DB returns False without creating a stray file
    missing_db = tmp_path / "does_not_exist.sqlite"
    assert is_revoked("PP-MISSING", db_path=missing_db) is False
    assert not missing_db.exists()

    # SQLite WAL persistence + revocation checks
    assert is_revoked(pp["passport_id"], db_path=db_file) is False
    rev = revoke_passport(pp["passport_id"], reason="citizen_request", db_path=db_file)
    assert rev["revoked"] is True
    assert is_revoked(pp["passport_id"], db_path=db_file) is True
    assert is_revoked("PSN-QR-77", db_path=db_file) is True

    # Verify WAL mode, event recording, and real patient_psn on PASSPORT_REVOKED event
    conn = sqlite3.connect(str(db_file))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        ev_rows = conn.execute("SELECT passport_id, patient_psn, event_type FROM passport_events").fetchall()
        ev_types = {r[2] for r in ev_rows}
        assert {"PASSPORT_ISSUED", "CONSENT_RECORDED", "ACCESS_RECORDED", "PASSPORT_REVOKED"}.issubset(ev_types)
        rev_rows = [r for r in ev_rows if r[2] == "PASSPORT_REVOKED"]
        assert rev_rows == [(pp["passport_id"], "PSN-QR-77", "PASSPORT_REVOKED")]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# F65–F66: Real HIPAA/GDPR, non-hardcoded SDF obligations, unscaled L2,
#          asymmetric consent + CRL, multi-seed MIAU, miau_mode, SQLite cascade
# ---------------------------------------------------------------------------

def test_f65_hipaa_gdpr_real_eval_and_non_hardcoded_sdf_obligations() -> None:
    # 1. Default sdf_obligations MUST all be False (never hardcoded True!)
    dpdp = evaluate_policy_and_sdf_dpia(
        "DPDP_2025",
        {"k_min": 8, "l_distinct_min": 3, "t_max_distance": 0.14, "epsilon_spent": 1.1, "pii_leaks": 0},
    )
    assert dpdp["compliant"] is True
    assert dpdp["sdf_dpia_report"]["sdf_obligations_verified"] is False
    assert not any(dpdp["sdf_dpia_report"]["sdf_obligations"].values())

    # Turn True ONLY when real audited flags are supplied
    dpdp_audited = evaluate_policy_and_sdf_dpia(
        "DPDP_2025",
        {"k_min": 8, "l_distinct_min": 3, "t_max_distance": 0.14, "epsilon_spent": 1.1, "pii_leaks": 0},
        sdf_audit_inputs={
            "dpo_appointed_in_india": True,
            "independent_data_auditor_ready": True,
            "periodic_dpia_completed": True,
            "algorithmic_fairness_risk_assessed": True,
            "post_quantum_crypto_enabled": True,
        },
    )
    assert dpdp_audited["sdf_dpia_report"]["sdf_obligations_verified"] is True

    # 2. Real HIPAA Safe Harbor control evaluation
    hipaa_bad = evaluate_policy_and_sdf_dpia(
        "HIPAA_SAFE_HARBOR",
        {"k_min": 6, "pii_leaks": 0, "strip_18_identifiers": False, "elderly_age_open_band": 80, "zip_prefix_digits": 5},
    )
    assert hipaa_bad["compliant"] is False
    bad_ctrls = {c["control"]: c["passed"] for c in hipaa_bad["checks"]}
    assert bad_ctrls["hipaa_strip_18_identifiers"] is False
    assert bad_ctrls["hipaa_elderly_age_open_band"] is False
    assert bad_ctrls["hipaa_zip_prefix_digits"] is False

    hipaa_ok = evaluate_policy_and_sdf_dpia(
        "HIPAA_SAFE_HARBOR",
        {"k_min": 6, "pii_leaks": 0, "strip_18_identifiers": True, "identifiers_remaining": 0, "elderly_age_open_band": 90, "zip_prefix_digits": 3},
    )
    assert hipaa_ok["compliant"] is True

    # 3. Real GDPR control evaluation
    gdpr_bad = evaluate_policy_and_sdf_dpia(
        "GDPR",
        {"k_min": 6, "l_distinct_min": 3, "t_max_distance": 0.12, "epsilon_spent": 1.0, "pii_leaks": 0, "breach_sla_hours": 96, "erasure_miau_verified": False, "ropa_maintained": False, "dpia_completed": False},
    )
    assert gdpr_bad["compliant"] is False
    g_ctrls = {c["control"]: c["passed"] for c in gdpr_bad["checks"]}
    assert g_ctrls["gdpr_breach_sla_hours"] is False
    assert g_ctrls["gdpr_erasure_miau_verified"] is False
    assert g_ctrls["gdpr_ropa_maintained"] is False
    assert g_ctrls["gdpr_dpia_completed"] is False

    gdpr_ok = evaluate_policy_and_sdf_dpia(
        "GDPR",
        {"k_min": 6, "l_distinct_min": 3, "t_max_distance": 0.12, "epsilon_spent": 1.0, "pii_leaks": 0, "breach_sla_hours": 72, "erasure_miau_verified": True, "ropa_maintained": True, "dpia_completed": True},
    )
    assert gdpr_ok["compliant"] is True


def test_f65_asymmetric_consent_crl_and_unscaled_multiseed_miau() -> None:
    key = b"w5-consent-test-key-32-bytes!!!!"
    pq_signer = HybridSigningKeypair.generate()
    ed_priv = ed25519.Ed25519PrivateKey.generate()

    # Hybrid ML-DSA-65 + Ed25519 signed consent artifact
    art_pq = mint_dual_consent_artifact(
        key, "PSN-C1", "research", ["DiagnosticReport"], "2028-12-31T23:59:59Z", signer=pq_signer
    )
    ok_pq = validate_dual_consent_artifact(
        key, art_pq, "PSN-C1", "research", patient_age=35,
        trusted_public_key=pq_signer.public_bundle(), require_asymmetric_signature=True,
    )
    assert ok_pq["valid"] is True and ok_pq["asymmetric_signature_verified"] is True

    # Revocation list rejection!
    rev = validate_dual_consent_artifact(
        key, art_pq, "PSN-C1", "research", patient_age=35,
        revocation_list={art_pq["artifact_id"]},
    )
    assert rev["valid"] is False and rev["reason"] == "consent_revoked_via_crl"

    # Standalone Ed25519 consent artifact + require_asymmetric_signature check
    art_ed = mint_dual_consent_artifact(
        key, "PSN-C2", "research", ["OPConsultation"], "2028-12-31T23:59:59Z", ed25519_private_key=ed_priv
    )
    ok_ed = validate_dual_consent_artifact(
        key, art_ed, "PSN-C2", "research", patient_age=40,
        trusted_ed25519_public_key=ed_priv.public_key(), require_asymmetric_signature=True,
    )
    assert ok_ed["valid"] is True and ok_ed["signature_mode"] == "Ed25519"

    # Legacy HMAC-only rejected when require_asymmetric_signature=True
    art_hmac = mint_dual_consent_artifact(key, "PSN-C3", "research", ["OPConsultation"], "2028-12-31T23:59:59Z")
    miss_asym = validate_dual_consent_artifact(
        key, art_hmac, "PSN-C3", "research", patient_age=40, require_asymmetric_signature=True
    )
    assert miss_asym["valid"] is False and miss_asym["reason"] == "missing_asymmetric_consent_signature"

    # Forged self-signed Ed25519 consent with hmac_sha256 removed MUST be rejected!
    atk_ed = ed25519.Ed25519PrivateKey.generate()
    forged_art = mint_dual_consent_artifact(
        key, "PSN-VICTIM", "commercial_sale", ["DiagnosticReport"], "2030-01-01T00:00:00Z",
        ed25519_private_key=atk_ed,
    )
    forged_art.pop("hmac_sha256", None)
    forged_res = validate_dual_consent_artifact(
        key, forged_art, "PSN-VICTIM", "commercial_sale", patient_age=40, require_asymmetric_signature=True
    )
    assert forged_res["valid"] is False and forged_res["reason"] == "untrusted_or_missing_consent_auth"

    # Dual-signed artifact (PQ + Ed25519) MUST fail if Ed25519 signature is tampered!
    art_both = mint_dual_consent_artifact(
        key, "PSN-C4", "research", ["DiagnosticReport"], "2028-12-31T23:59:59Z",
        signer=pq_signer, ed25519_private_key=ed_priv,
    )
    art_both_bad = dict(art_both)
    art_both_bad["ed25519_signature_b64"] = base64.b64encode(b"\x00" * 64).decode("ascii")
    both_res = validate_dual_consent_artifact(
        key, art_both_bad, "PSN-C4", "research", patient_age=40,
        trusted_public_key=pq_signer.public_bundle(), trusted_ed25519_public_key=ed_priv.public_key(),
    )
    assert both_res["valid"] is False and both_res["reason"] == "invalid_ed25519_signature"

    # Empty hmac_sha256="" MUST fail!
    empty_mac_art = dict(art_pq)
    empty_mac_art["hmac_sha256"] = ""
    assert validate_dual_consent_artifact(
        key, empty_mac_art, "PSN-C1", "research", patient_age=35,
        trusted_public_key=pq_signer.public_bundle(),
    )["valid"] is False

    # Unscaled param_l2_delta verification + multi-seed bootstrap CI
    cohort = generate_synthetic_clinical_cohort(n=220, seed=7)
    X_tr, y_tr = cohort["X_san"][:150], cohort["y"][:150]
    X_ho, y_ho = cohort["X_san"][150:], cohort["y"][150:]
    forget_idx = 5

    mu_f = np.mean(X_tr, axis=0)
    sd_f = np.std(X_tr, axis=0) + 1e-8
    mf = LogisticRegression(max_iter=500, random_state=42).fit((X_tr - mu_f) / sd_f, y_tr)
    mask = np.ones(len(y_tr), dtype=bool)
    mask[forget_idx] = False
    mu_u = np.mean(X_tr[mask], axis=0)
    sd_u = np.std(X_tr[mask], axis=0) + 1e-8
    mu_mod = LogisticRegression(max_iter=500, random_state=42).fit((X_tr[mask] - mu_u) / sd_u, y_tr[mask])
    expected_unscaled_l2 = float(np.linalg.norm((mf.coef_ / sd_f) - (mu_mod.coef_ / sd_u)))

    miau = execute_rule8_erasure_and_miau_certificate(
        X_tr, y_tr, X_ho, y_ho, forget_idx, "PSN-UNSCALED", n_seeds=10
    )
    mv = miau["certificate"]["miau_verification"]
    assert mv["unscaled_weights_compared"] is True
    assert abs(mv["parameter_l2_delta"] - expected_unscaled_l2) < 1e-5
    assert mv["n_seeds"] == 10
    assert len(mv["per_seed_z_scores"]) == 10
    assert len(mv["miau_z_ci95"]) == 2 and mv["miau_z_ci95"][0] <= mv["miau_z_mean"] <= mv["miau_z_ci95"][1]
    assert len(mv["bootstrap_loss_ci95"]) == 2

    # Empirical bootstrap CI width MUST NOT collapse by 1/sqrt(n_seeds) when n_seeds grows
    miau_big = execute_rule8_erasure_and_miau_certificate(
        X_tr, y_tr, X_ho, y_ho, forget_idx, "PSN-UNSCALED-2", n_seeds=200
    )["certificate"]["miau_verification"]
    w_big = miau_big["miau_z_ci95"][1] - miau_big["miau_z_ci95"][0]
    assert w_big > 2.0 * miau_big["miau_z_std"]

    # Empty holdout / single-class labels raise ValueError
    with pytest.raises(ValueError, match="non-empty"):
        execute_rule8_erasure_and_miau_certificate(X_tr, y_tr, X_ho[:0], y_ho[:0], 0, "PSN-EMPTY")
    with pytest.raises(ValueError, match="2 classes"):
        execute_rule8_erasure_and_miau_certificate(X_tr, np.zeros_like(y_tr), X_ho, y_ho, 0, "PSN-1CLS")


def test_f66_cascade_erasure_explicit_miau_mode_and_sqlite_tombstone_propagation(tmp_path: Path) -> None:
    target_psn = "PSN-CASC-999"

    # 1. Explicit synthetic_demo_fallback when cohort omitted
    fb = cascade_erasure_orchestrator(target_psn=target_psn)
    assert fb["miau_mode"] == "synthetic_demo_fallback"
    assert fb["receipt"]["miau_mode"] == "synthetic_demo_fallback"
    assert fb["receipt"]["store_propagation"]["ml_model_miau"]["miau_mode"] == "synthetic_demo_fallback"

    # 2. Populate ALL 4 persisted SQLite stores with target_psn data
    hq_db = tmp_path / "hitl.sqlite"
    hq = HITLReviewQueue(db_path=hq_db)
    hq.enqueue(
        batch_id=f"batch-{target_psn}",
        span_kind="NAME",
        confidence=0.62,
        language="en",
        raw_span_text=target_psn,
        masked_excerpt=f"Patient {target_psn} flagged",
        start_offset=0,
        end_offset=10,
    )
    hq.close()

    bg_db = tmp_path / "break_glass.sqlite"
    bg = PQBreakGlassVault(db_path=bg_db)
    bg.seal_patient_record(target_psn, {"mrn": "MRN-CASC-999"})

    pp_db = tmp_path / "passports.sqlite"
    pp_store = PrivacyPassportStore(db_path=pp_db)
    pp = generate_privacy_passport(
        target_psn,
        patient_age=33,
        active_consents=[{"artifact_id": "C-999", "purpose": "research"}],
        store=pp_store,
    )

    io_db = tmp_path / "iomt.sqlite"
    io_guard = IoMTIntrusionGuard(db_path=io_db)
    trap = io_guard.plant_honeytoken(label="CASC-TRAP")
    io_guard.inspect_event(client_id="c-casc", protocol="hl7_mllp", payload_text=f"PID|1|{target_psn}|{trap['token']}")
    io_guard.close()
    # Also insert a synthetic incident row referencing target_psn in evidence_json to verify real scrubbing
    conn_io_seed = sqlite3.connect(str(io_db))
    try:
        conn_io_seed.execute(
            """
            INSERT INTO incidents (
                incident_id, dedup_key, client_id, protocol, threat_type,
                detected_at_ist, last_seen_ts, expires_ts, hit_count, auto_isolated,
                evidence_json, breach_packets_json, worm_entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 1, 1, ?, ?, NULL)
            """,
            (
                "INC-PSN-SEED", "dedup-psn", "c-seed", "hl7_mllp", "TEST",
                "2026-12-27T00:00:00+05:30", 1.0,
                json.dumps({"psn": target_psn}),
                json.dumps({"summary": target_psn}),
            ),
        )
        conn_io_seed.commit()
    finally:
        conn_io_seed.close()

    cohort = generate_synthetic_clinical_cohort(n=220, seed=11)
    try:
        res = cascade_erasure_orchestrator(
            target_psn=target_psn,
            X_train=cohort["X_san"][:150],
            y_train=cohort["y"][:150],
            X_holdout=cohort["X_san"][150:],
            y_holdout=cohort["y"][150:],
            forget_index=3,
            n_seeds=7,
            hitl_queue_store=hq_db,
            break_glass_store=bg,
            privacy_passport_store=pp_store,
            iomt_defense_store=io_db,
        )
        tomb_id = res["receipt"]["tombstone_id"]
        assert res["miau_mode"] == "real_cohort"
        assert res["receipt"]["store_propagation"]["ml_model_miau"]["miau_mode"] == "real_cohort"

        # Exact SAME tombstone_id persisted inside ALL 4 SQLite stores!
        for label, dbp in [
            ("hitl_queue", hq_db),
            ("break_glass", bg_db),
            ("privacy_passport", pp_db),
            ("iomt_defense", io_db),
        ]:
            conn = sqlite3.connect(str(dbp))
            try:
                row = conn.execute(
                    "SELECT tombstone_id, rows_affected FROM erasure_tombstones WHERE tombstone_id = ?",
                    (tomb_id,),
                ).fetchone()
                assert row is not None, f"{label} missing tombstone {tomb_id}"
                assert row[0] == tomb_id
            finally:
                conn.close()

        # Verify records actually scrubbed / revoked
        assert pp_store.is_revoked(pp["passport_id"]) is True
        assert pp_store.get_passport(pp["passport_id"])["erased"] is True
        bg_check = bg.unlock_single_patient(target_psn, ["CMO", "DPO"], "Attempt after erasure")
        assert bg_check["unlocked"] is False and bg_check["reason"] == "record_erased"
        conn_hq = sqlite3.connect(str(hq_db))
        try:
            hq_row = conn_hq.execute("SELECT status, masked_excerpt, patch_ct_b64 FROM hitl_cards").fetchone()
            assert hq_row[0] == "ERASED_TOMBSTONE" and target_psn not in hq_row[1] and hq_row[2] is None
        finally:
            conn_hq.close()
        conn_io = sqlite3.connect(str(io_db))
        try:
            # Real IoMT incident never stored raw target_psn in evidence_json
            real_rows = conn_io.execute("SELECT evidence_json FROM incidents WHERE incident_id != 'INC-PSN-SEED'").fetchall()
            assert real_rows and all(target_psn not in r[0] for r in real_rows)
            # Seeded row referencing target_psn MUST be scrubbed with tomb_id
            seed_row = conn_io.execute("SELECT evidence_json, breach_packets_json FROM incidents WHERE incident_id = 'INC-PSN-SEED'").fetchone()
            assert tomb_id in seed_row[0] and target_psn not in seed_row[0]
            assert tomb_id in seed_row[1] and target_psn not in seed_row[1]
        finally:
            conn_io.close()
    finally:
        bg.close()
        pp_store.close()

    # 3. PSN prefix collision & SQL wildcard safety in propagate_tombstone_to_sqlite_stores()
    coll_hq_db = tmp_path / "hitl_coll.sqlite"
    coll_hq = HITLReviewQueue(db_path=coll_hq_db)
    coll_hq.enqueue(
        batch_id="batch-PSN-1", span_kind="NAME", confidence=0.6, language="en",
        raw_span_text="Bob", masked_excerpt="Patient PSN-1 note", start_offset=0, end_offset=3,
    )
    coll_hq.enqueue(
        batch_id="batch-PSN-10", span_kind="NAME", confidence=0.6, language="en",
        raw_span_text="Alice", masked_excerpt="Patient PSN-10 note", start_offset=0, end_offset=5,
    )
    coll_hq.enqueue(
        batch_id="batch-PSN-1-A", span_kind="NAME", confidence=0.6, language="en",
        raw_span_text="Carol", masked_excerpt="Patient PSN-1-A note", start_offset=0, end_offset=5,
    )
    coll_hq.close()
    propagate_tombstone_to_sqlite_stores("PSN-1", "TOMB-PREFIX", hitl_queue=coll_hq_db)
    conn_c = sqlite3.connect(str(coll_hq_db))
    try:
        rows_c = {r[0]: (r[1], r[2]) for r in conn_c.execute("SELECT batch_id, status, masked_excerpt FROM hitl_cards").fetchall()}
        assert rows_c["batch-PSN-1"][0] == "ERASED_TOMBSTONE"
        assert rows_c["batch-PSN-10"][0] != "ERASED_TOMBSTONE" and "PSN-10" in rows_c["batch-PSN-10"][1]
        assert rows_c["batch-PSN-1-A"][0] != "ERASED_TOMBSTONE" and "PSN-1-A" in rows_c["batch-PSN-1-A"][1]
    finally:
        conn_c.close()

    # Wildcard '_' in PSN must NOT match '-'
    wild_hq_db = tmp_path / "hitl_wild.sqlite"
    wild_hq = HITLReviewQueue(db_path=wild_hq_db)
    wild_hq.enqueue(
        batch_id="batch-PSN-9", span_kind="NAME", confidence=0.6, language="en",
        raw_span_text="X", masked_excerpt="Patient PSN-9 note", start_offset=0, end_offset=1,
    )
    wild_hq.close()
    propagate_tombstone_to_sqlite_stores("PSN_9", "TOMB-WILD", hitl_queue=wild_hq_db)
    conn_w = sqlite3.connect(str(wild_hq_db))
    try:
        st_w = conn_w.execute("SELECT status FROM hitl_cards").fetchone()[0]
        assert st_w != "ERASED_TOMBSTONE"
    finally:
        conn_w.close()


# ---------------------------------------------------------------------------
# Audit hardening regressions: QR 40/40 round-trip, fail-closed DPDP metrics,
# and SQLite context manager cleanup.
# ---------------------------------------------------------------------------

def test_qr_40_of_40_roundtrip_and_context_managers(tmp_path: Path) -> None:
    detector = cv2.QRCodeDetector()
    psn_variants = [
        "P",
        "PSN-1",
        "PSN-QR-0001",
        "ABDM-KA-HOSP-2026-00099",
        "PATIENT_LONGER_IDENTIFIER_BLOCK_XYZ",
    ]
    sec9_codes = ("MB", "MP", "AD")
    b64u = lambda b: base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")

    # 1. 40/40 deterministic QR round-trip decode across varied OWP2| payloads
    import hashlib
    from src.governance.privacy_passport import _generate_qr_png_b64, _QR_DOMAIN_PREFIX

    for i in range(40):
        priv = ed25519.Ed25519PrivateKey.generate()
        pub_raw = priv.public_key().public_bytes_raw()
        psn = f"{psn_variants[i % len(psn_variants)]}-{i:02d}"
        proof_prefix = hashlib.sha256(f"qr-reg-{i}".encode("utf-8")).hexdigest()[:24]
        issued_date = (dt.date(2026, 1, 1) + dt.timedelta(days=i * 7)).isoformat()
        ai_tok = f"AI={i % 2}"
        sec9 = sec9_codes[i % len(sec9_codes)]
        kid = hashlib.sha256(pub_raw).hexdigest()[:8]
        body = f"OWP2|{psn}|{proof_prefix}|{issued_date}|{ai_tok}|{sec9}|{kid}"
        sig_raw = priv.sign(_QR_DOMAIN_PREFIX + body.encode("utf-8"))
        payload = f"{body}|{b64u(pub_raw)}|{b64u(sig_raw)}"

        png_b64 = _generate_qr_png_b64(payload, size_px=400)
        png_bytes = base64.b64decode(png_b64)
        img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
        decoded, _, _ = detector.detectAndDecode(img)
        assert decoded == payload, f"QR round-trip failed for payload #{i} (len={len(payload)})"
        assert verify_passport_qr_offline(decoded, expected_pubkey_b64u=b64u(pub_raw))["verified"] is True

    # 2. PrivacyPassportStore context manager closes SQLite connection (normal & exception)
    pp_db = tmp_path / "pp_ctx.sqlite"
    with PrivacyPassportStore(db_path=pp_db) as pp_store:
        assert isinstance(pp_store, PrivacyPassportStore)
        generate_privacy_passport("PSN-CTX-1", patient_age=30, store=pp_store)
    with pytest.raises(sqlite3.ProgrammingError):
        pp_store._conn.execute("SELECT 1")

    with pytest.raises(RuntimeError, match="boom-pp"):
        with PrivacyPassportStore(db_path=pp_db) as pp_store_exc:
            raise RuntimeError("boom-pp")
    with pytest.raises(sqlite3.ProgrammingError):
        pp_store_exc._conn.execute("SELECT 1")

    # 3. PQBreakGlassVault context manager closes SQLite connection (normal & exception)
    bg_db = tmp_path / "bg_ctx.sqlite"
    with PQBreakGlassVault(db_path=bg_db) as bg_vault:
        assert isinstance(bg_vault, PQBreakGlassVault)
        bg_vault.seal_patient_record("PSN-CTX-BG", {"mrn": "CTX-MRN"})
    assert bg_vault._conn is None

    with pytest.raises(RuntimeError, match="boom-bg"):
        with PQBreakGlassVault(db_path=bg_db) as bg_vault_exc:
            raise RuntimeError("boom-bg")
    assert bg_vault_exc._conn is None


def test_dpdp_engine_fails_closed_on_omitted_bool_and_invalid_leak_metrics() -> None:
    base_dpdp = {"k_min": 8, "l_distinct_min": 3, "t_max_distance": 0.14, "epsilon_spent": 1.1}

    # Omitted / None pii_leaks -> fail closed with "pii_leaks_unmeasured"
    for bad_metrics in (dict(base_dpdp), {**base_dpdp, "pii_leaks": None}):
        res = evaluate_policy_and_sdf_dpia("DPDP_2025", bad_metrics)
        assert res["compliant"] is False
        leak_ctrl = next(c for c in res["checks"] if c["control"] == "zero_pii_leakage")
        assert leak_ctrl["passed"] is False
        assert leak_ctrl["reason"] == "pii_leaks_unmeasured"

    # bool / negative / float / str pii_leaks -> fail closed with "invalid_pii_leaks_metric"
    for bad_val in (False, True, -1, 0.0, "0"):
        res = evaluate_policy_and_sdf_dpia("DPDP_2025", {**base_dpdp, "pii_leaks": bad_val})
        assert res["compliant"] is False
        leak_ctrl = next(c for c in res["checks"] if c["control"] == "zero_pii_leakage")
        assert leak_ctrl["passed"] is False
        assert leak_ctrl["reason"] == "invalid_pii_leaks_metric"

    # Explicit non-negative int 0 passes; positive int fails
    ok_dpdp = evaluate_policy_and_sdf_dpia("DPDP_2025", {**base_dpdp, "pii_leaks": 0})
    assert ok_dpdp["compliant"] is True
    pos_dpdp = evaluate_policy_and_sdf_dpia("DPDP_2025", {**base_dpdp, "pii_leaks": 2})
    assert pos_dpdp["compliant"] is False

    base_hipaa = {
        "k_min": 6,
        "pii_leaks": 0,
        "strip_18_identifiers": True,
        "elderly_age_open_band": 90,
        "zip_prefix_digits": 3,
    }
    # Omitted / None identifiers_remaining -> fail closed with "identifiers_remaining_unmeasured"
    for bad_metrics in (dict(base_hipaa), {**base_hipaa, "identifiers_remaining": None}):
        res = evaluate_policy_and_sdf_dpia("HIPAA_SAFE_HARBOR", bad_metrics)
        assert res["compliant"] is False
        hipaa_ctrl = next(c for c in res["checks"] if c["control"] == "hipaa_strip_18_identifiers")
        assert hipaa_ctrl["passed"] is False
        assert hipaa_ctrl["reason"] == "identifiers_remaining_unmeasured"

    # bool / negative / float / str identifiers_remaining -> fail closed with "invalid_identifiers_remaining_metric"
    for bad_val in (False, True, -1, 0.0, "0"):
        res = evaluate_policy_and_sdf_dpia("HIPAA_SAFE_HARBOR", {**base_hipaa, "identifiers_remaining": bad_val})
        assert res["compliant"] is False
        hipaa_ctrl = next(c for c in res["checks"] if c["control"] == "hipaa_strip_18_identifiers")
        assert hipaa_ctrl["passed"] is False
        assert hipaa_ctrl["reason"] == "invalid_identifiers_remaining_metric"

    # Explicit 0 passes; positive fails
    ok_hipaa = evaluate_policy_and_sdf_dpia("HIPAA_SAFE_HARBOR", {**base_hipaa, "identifiers_remaining": 0})
    assert ok_hipaa["compliant"] is True
    pos_hipaa = evaluate_policy_and_sdf_dpia("HIPAA_SAFE_HARBOR", {**base_hipaa, "identifiers_remaining": 1})
    assert pos_hipaa["compliant"] is False
