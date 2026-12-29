"""Wave 1 Security & Crypto Hardening test suite (F59, F61, F33, F67, F26, F16-F20, F69, F70, F15).

All persistent state is strictly isolated inside pytest `tmp_path` via `OATHWARD_STATE_DIR`
so repository root `data/state/` is never dirtied.
"""
from __future__ import annotations

import base64
import copy
import datetime as dt
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER_CLI = REPO_ROOT / "oathward_verify.py"

import api_server
import oathward_verify
from src import api_v2
from src.export import write_outputs
from src.governance.pq_crypto import (
    HybridKEMKeypair,
    KeyLifecycleManager,
    get_node_signer,
    hybrid_kem_encrypt,
    reset_default_pq_signer,
    verify_hybrid_json_signature,
)
from src.governance.worm_ledger import (
    PQWormAuditLedger,
    generate_tee_tpm_attestation_quote,
)
from src.governance.zk_proofs import verify_merkle_inclusion_proof, verify_zero_opening
from src.indic.hitl_queue import HITLReviewQueue
from src.multimodal.provenance import (
    create_media_provenance_manifest,
    verify_media_provenance_manifest,
)
from src.security.airgap import AirGapSocketGuard, AirGapViolation, is_loopback_host, run_airgap_self_check
from src.security.breach import generate_dual_clock_breach_packets
from src.security.canary import CanaryBreachDetected, CanaryCircuitBreaker
from src.security.pediatric_gate import evaluate_pediatric_gate
from src.security.taint import PHIExfiltrationViolation, TaintedPHI
from src.verify import verify_sanitized_file


def _http_req(
    url: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, json.loads(resp.read().decode("utf-8")), resp_headers
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        return exc.code, json.loads(exc.read().decode("utf-8")), resp_headers


# ---------------------------------------------------------------------------
# F59: Persisted PQ keypair, HKDF rec_pq binding, kdf_version, KeyLifecycleManager
# ---------------------------------------------------------------------------

def test_f59_persisted_keypair_kem_kdf_v3_and_key_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = tmp_path / "state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-master-key-wave1-f59-32bytes!")
    reset_default_pq_signer()

    # 1. Persist and reload identical node signer across cache clear
    s1 = get_node_signer(state_dir=state_dir)
    assert (state_dir / "node_signing_key.enc.json").is_file()
    assert (state_dir / "node_public_key.json").is_file()
    reset_default_pq_signer()
    s2 = get_node_signer(state_dir=state_dir)
    assert s2.key_id == s1.key_id
    sig = s1.sign(b"wave1-f59-payload")
    assert verify_hybrid_json_signature({"x": 1}, s1.sign_json({"x": 1}), public_bundle=s2.public_bundle(), require_trusted_pub=True)["verified"] is True
    assert sig["key_id"] == s2.key_id

    # 2. Hybrid KEM v3 binds recipient ML-KEM public key (rec_pq) & rejects legacy v2 by default
    kem_a = HybridKEMKeypair.generate()
    env_v3 = hybrid_kem_encrypt(kem_a.public_bundle(), b"clinical-secret-v3", aad=b"hdr")
    assert env_v3["kdf_version"] == "v3"
    assert kem_a.decapsulate_and_decrypt(env_v3, aad=b"hdr") == b"clinical-secret-v3"

    # Tampering rec_pq in a legacy-free check fails via v3 KDF binding
    kem_b = HybridKEMKeypair.generate()
    with pytest.raises(Exception):
        kem_b.decapsulate_and_decrypt(env_v3, aad=b"hdr")

    env_v2 = hybrid_kem_encrypt(kem_a.public_bundle(), b"legacy-secret", aad=b"hdr", legacy_kdf=True)
    assert env_v2["kdf_version"] == "v2"
    with pytest.raises(ValueError, match="Legacy hybrid KEM"):
        kem_a.decapsulate_and_decrypt(env_v2, aad=b"hdr")
    assert kem_a.decapsulate_and_decrypt(env_v2, aad=b"hdr", allow_legacy_kdf=True) == b"legacy-secret"

    env_bad_ver = dict(env_v3, kdf_version="v99")
    with pytest.raises(ValueError, match="Unsupported hybrid KEM kdf_version"):
        kem_a.decapsulate_and_decrypt(env_bad_ver, aad=b"hdr")

    # 3. KeyLifecycleManager: rotate, cross-signed cert chain, revoke, CRL rejection
    mgr = KeyLifecycleManager(state_dir)
    old_id = mgr.ensure_active_signer().key_id
    rotated_signer = mgr.rotate_key(reason="scheduled_wave1_rotation")
    new_id = rotated_signer.key_id
    assert new_id != old_id
    assert mgr.verify_cert_chain(new_id)["verified"] is True
    assert mgr.verify_cert_chain(new_id)["chain_length"] == 2

    old_sig = s1.sign(b"historical-msg")
    assert mgr.verify_with_lifecycle(b"historical-msg", old_sig, allow_rotated=True)["verified"] is True
    assert mgr.verify_with_lifecycle(b"historical-msg", old_sig, allow_rotated=False)["reason"] == "key_rotated"

    mgr.revoke_key(old_id, reason="compromise_drill")
    assert mgr.is_revoked(old_id) is True
    assert any(entry["key_id"] == old_id for entry in mgr.get_crl())
    assert mgr.verify_with_lifecycle(b"historical-msg", old_sig, allow_rotated=True)["reason"] == "key_revoked"
    # Revoked issuer in chain MUST fail cert chain verification for the child key
    assert mgr.verify_cert_chain(new_id)["verified"] is False
    reset_default_pq_signer()


# ---------------------------------------------------------------------------
# F61: SQLite WAL WORM reload across restart & rotation, tamper, checkpoint, live PCRs
# ---------------------------------------------------------------------------

def test_f61_worm_wal_persistence_rotation_tamper_checkpoint_and_live_pcrs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "worm_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-master-key-wave1-f61-32bytes!")
    reset_default_pq_signer()

    ledger1 = PQWormAuditLedger(state_dir=state_dir)
    ledger1.append("BATCH_SANITIZED", {"batch_id": "b-01", "pii_leaks": 0})
    ledger1.append("RULE8_ERASURE", {"tombstone_id": "TOMB-01"})
    assert ledger1.db_path is not None and ledger1.db_path.is_file()

    # Rotate key, reload ledger across simulated restart -> historical rotated entries stay valid!
    mgr = KeyLifecycleManager(state_dir)
    mgr.rotate_key(reason="worm_rotation_test")
    reset_default_pq_signer()

    ledger2 = PQWormAuditLedger(state_dir=state_dir)
    ledger2.append("POST_ROTATION_EVENT", {"batch_id": "b-02"})
    integ = ledger2.verify_integrity()
    assert integ["verified"] is True and integ["entries_verified"] == 3

    # Export signed Merkle checkpoint
    cp = ledger2.export_checkpoint()
    assert cp["entry_count"] == 3
    assert cp["merkle_root_sha256"] == ledger2.merkle_root()
    cp_body = {k: v for k, v in cp.items() if k != "pq_signature"}
    assert verify_hybrid_json_signature(
        cp_body, cp["pq_signature"], public_bundle=ledger2._signer.public_bundle(), require_trusted_pub=True
    )["verified"] is True

    # Tamper detection on SQLite DB directly (drop trigger to simulate offline disk tampering)
    tamper_db = tmp_path / "tamper.db"
    l_t = PQWormAuditLedger(state_dir=tmp_path / "t_state", db_path=tamper_db)
    l_t.append("CLEAN_EVENT", {"k": 1})
    conn = sqlite3.connect(str(tamper_db))
    conn.execute("DROP TRIGGER worm_no_update")
    conn.execute("UPDATE worm_entries SET record_json = '{\"seq\":1,\"tampered\":true}' WHERE seq = 1")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="WORM ledger reload"):
        PQWormAuditLedger(state_dir=tmp_path / "t_state", db_path=tamper_db)

    # Live PCR4 / PCR7 measurements reflect real src/ & policy.yaml changes
    src_dir = tmp_path / "fake_src"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("X = 1\n", encoding="utf-8")
    pol = tmp_path / "policy.yaml"
    pol.write_text("psn_prefix: PSN-\n", encoding="utf-8")

    q1 = generate_tee_tpm_attestation_quote(nonce_hex="aa" * 16, src_dir=src_dir, policy_path=pol)
    (src_dir / "mod.py").write_text("X = 2\n", encoding="utf-8")
    q2 = generate_tee_tpm_attestation_quote(nonce_hex="aa" * 16, src_dir=src_dir, policy_path=pol)
    assert q1["quote"]["pcrs_sha256"]["PCR4_oathward_code"] != q2["quote"]["pcrs_sha256"]["PCR4_oathward_code"]
    assert q1["quote"]["pcrs_sha256"]["PCR7_privacy_policy"] == q2["quote"]["pcrs_sha256"]["PCR7_privacy_policy"]

    pol.write_text("psn_prefix: OW-\n", encoding="utf-8")
    q3 = generate_tee_tpm_attestation_quote(nonce_hex="aa" * 16, src_dir=src_dir, policy_path=pol)
    assert q2["quote"]["pcrs_sha256"]["PCR7_privacy_policy"] != q3["quote"]["pcrs_sha256"]["PCR7_privacy_policy"]
    assert q3["quote"]["hardware_tee_present"] is False
    reset_default_pq_signer()


# ---------------------------------------------------------------------------
# F33: C2PA key_id & policy_sha256 binding and mismatch rejection
# ---------------------------------------------------------------------------

def test_f33_c2pa_key_id_and_policy_sha256_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = tmp_path / "c2pa_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-master-key-wave1-f33-32bytes!")
    reset_default_pq_signer()

    signer = get_node_signer(state_dir=state_dir)
    other_pub = HybridKEMKeypair.generate()  # unused, generate signing keypair via manager
    other_state = tmp_path / "other_state"
    other_signer = KeyLifecycleManager(other_state).ensure_active_signer()

    pol_sha = hashlib.sha256(b"policy-v1").hexdigest()
    raw_doc = b"Original synthetic clinical PDF bytes"
    san_doc = b"Sanitized synthetic clinical PDF bytes"
    manifest = create_media_provenance_manifest(
        asset_type="application/pdf",
        raw_bytes=raw_doc,
        sanitized_bytes=san_doc,
        actions_applied=["oathward.pdf.redact"],
        psn="PSN-C2PA01",
        signer=signer,
        policy_sha256=pol_sha,
    )
    assert manifest["key_id"] == signer.key_id
    assert manifest["policy_sha256"] == pol_sha

    ok = verify_media_provenance_manifest(
        manifest, sanitized_bytes=san_doc, public_bundle=signer.public_bundle(), require_trusted_pub=True
    )
    assert ok["verified"] is True and ok["key_id_consistent"] is True and ok["policy_sha256_consistent"] is True

    # Mismatched trusted key_id rejected
    bad_key = verify_media_provenance_manifest(
        manifest, sanitized_bytes=san_doc, public_bundle=other_signer.public_bundle(), require_trusted_pub=True
    )
    assert bad_key["verified"] is False and bad_key["key_id_consistent"] is False

    # Mismatched top-level policy_sha256 rejected
    bad_pol = copy.deepcopy(manifest)
    bad_pol["policy_sha256"] = "0" * 64
    res_pol = verify_media_provenance_manifest(
        bad_pol, sanitized_bytes=san_doc, public_bundle=signer.public_bundle(), require_trusted_pub=True
    )
    assert res_pol["verified"] is False and res_pol["policy_sha256_consistent"] is False
    reset_default_pq_signer()


# ---------------------------------------------------------------------------
# F67: oathward_verify.py strict fail-closed, unsigned WORM, PII, OMOP, C2PA file
# ---------------------------------------------------------------------------

def test_f67_oathward_verify_strict_fail_closed_omop_and_c2pa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = tmp_path / "verify_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-master-key-wave1-f67-32bytes!")
    reset_default_pq_signer()

    bundle = api_v2._build_live_judge_bundle(batch_id="wave1-f67-bundle")
    trusted_key = bundle["trusted_public_key"]

    # 1. Self-attested bundle rejected by default
    unpinned = oathward_verify.verify_judge_bundle(bundle)
    assert unpinned["overall_verified"] is False
    assert unpinned["checks"]["key_trust"]["verified"] is False

    # 2. Unsigned WORM entry rejected
    unsigned_bundle = copy.deepcopy(bundle)
    unsigned_bundle["worm_ledger_entries"][0].pop("pq_signature", None)
    r_unsig = oathward_verify.verify_judge_bundle(unsigned_bundle, trusted_key=trusted_key)
    assert r_unsig["overall_verified"] is False
    assert r_unsig["checks"]["worm_ledger"]["verified"] is False

    # 3. Missing `cryptography` fails closed inside verify_pq_sig_if_available
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric", None)
    no_crypto = oathward_verify.verify_pq_sig_if_available(
        bundle["c2pa_manifest"]["claim"],
        bundle["c2pa_manifest"]["signature"],
        trusted_public_key=trusted_key,
    )
    assert no_crypto["verified"] is False
    assert no_crypto["error"] == "cryptography_unavailable"
    monkeypatch.undo()
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "test-master-key-wave1-f67-32bytes!")

    # 4. Broadened PII scan catches Aadhaar/mobile/email, ignores SHA-256 hex & UUIDs
    pii_bad = oathward_verify._scan_pii_text("raw 234567890123 and +919845012345 and foo@bar.com")
    assert pii_bad["verified"] is False and pii_bad["total_matches"] == 3
    pii_clean = oathward_verify._scan_pii_text(
        f"sha={hashlib.sha256(b'ok').hexdigest()} uuid=123e4567-e89b-12d3-a456-426614174000 ts=2026-12-27T10:20:30+05:30"
    )
    assert pii_clean["verified"] is True

    # 5. --verify-omop CLI check (clean JSON passes, PII leak fails)
    omop_dir = tmp_path / "omop_ok"
    omop_dir.mkdir()
    (omop_dir / "person.json").write_text(
        json.dumps([{"person_id": 1, "person_source_value": "PSN-1", "gender_concept_id": 8507, "age_band": "40-49", "location_district": "Mysuru"}]),
        encoding="utf-8",
    )
    p_omop_ok = subprocess.run(
        [sys.executable, str(VERIFIER_CLI), "--verify-omop", str(omop_dir), "--json"],
        capture_output=True, text=True, timeout=20,
    )
    assert p_omop_ok.returncode == 0 and json.loads(p_omop_ok.stdout)["overall_verified"] is True

    omop_bad = tmp_path / "omop_bad"
    omop_bad.mkdir()
    (omop_bad / "person.json").write_text(
        json.dumps([{"person_id": 1, "patient_name": "Leak Name", "person_source_value": "9845012345", "gender_concept_id": 8507, "age_band": "40-49", "location_district": "Mysuru"}]),
        encoding="utf-8",
    )
    p_omop_bad = subprocess.run(
        [sys.executable, str(VERIFIER_CLI), "--verify-omop", str(omop_bad), "--json"],
        capture_output=True, text=True, timeout=20,
    )
    assert p_omop_bad.returncode == 1 and json.loads(p_omop_bad.stdout)["overall_verified"] is False

    # 6. --verify-c2pa-file CLI check (sidecar manifest pinned to node_public_key.json)
    asset_file = tmp_path / "scan.bin"
    san_bytes = bundle["sanitized_samples"][0].encode("utf-8")
    asset_file.write_bytes(san_bytes)
    Path(str(asset_file) + ".c2pa.json").write_text(json.dumps(bundle["c2pa_manifest"]), encoding="utf-8")
    key_file = tmp_path / "trusted_pub.json"
    key_file.write_text(json.dumps(trusted_key), encoding="utf-8")

    p_c2pa_ok = subprocess.run(
        [sys.executable, str(VERIFIER_CLI), "--verify-c2pa-file", str(asset_file), "--trusted-key", str(key_file), "--strict", "--json"],
        capture_output=True, text=True, timeout=20,
    )
    assert p_c2pa_ok.returncode == 0, f"c2pa failed: {p_c2pa_ok.stdout}"
    assert json.loads(p_c2pa_ok.stdout)["overall_verified"] is True

    asset_file.write_bytes(b"TAMPERED_BYTES")
    p_c2pa_bad = subprocess.run(
        [sys.executable, str(VERIFIER_CLI), "--verify-c2pa-file", str(asset_file), "--trusted-key", str(key_file), "--json"],
        capture_output=True, text=True, timeout=20,
    )
    assert p_c2pa_bad.returncode == 1
    reset_default_pq_signer()


# ---------------------------------------------------------------------------
# F26: SQLite WAL HITL pagination, batch_resolve, SLA warning, WORM log, encrypted patch reopen
# ---------------------------------------------------------------------------

def test_f26_hitl_wal_pagination_batch_sla_worm_and_encrypted_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "hitl_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("RAKSHA_SECRET", "wave1-f26-hitl-secret-32-bytes!!")
    worm = PQWormAuditLedger(state_dir=state_dir)

    old_ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=30)).isoformat()
    q = HITLReviewQueue(
        state_dir=state_dir,
        sla_warning_seconds=24 * 3600,
        sla_critical_seconds=72 * 3600,
        worm_ledger=worm,
    )
    masked_doc = "Patient [NAME:PENDING_REVIEW] and [NAME:PENDING_REVIEW] visited."
    c1 = q.enqueue("batch-A", "NAME", 0.62, "en", "Ramesh", masked_doc, start_offset=8, end_offset=27, created_at_utc=old_ts)
    c2 = q.enqueue("batch-A", "NAME", 0.65, "en", "Suresh", masked_doc, start_offset=32, end_offset=51)
    c3 = q.enqueue("batch-B", "ID", 0.70, "en", "MRN-99", "MRN [ID:PENDING_REVIEW]")

    # Raw PHI must NOT sit in plaintext SQLite file!
    db_raw_bytes = Path(q.db_path).read_bytes()
    assert b"Ramesh" not in db_raw_bytes and b"Suresh" not in db_raw_bytes and b"MRN-99" not in db_raw_bytes

    # Pagination & batch_id filter + SLA warning
    page1 = q.list_pending(batch_id="batch-A", limit=1, offset=0)
    page2 = q.list_pending(batch_id="batch-A", limit=1, offset=1)
    assert len(page1) == 1 and len(page2) == 1 and page1[0]["review_id"] != page2[0]["review_id"]
    assert page1[0]["sla_warning"] is True and page1[0]["sla_level"] == "warning"

    # Reopen from disk & verify batch_resolve + WORM log + multi-span slot preservation!
    q.close()
    q2 = HITLReviewQueue(state_dir=state_dir, worm_ledger=worm)
    br = q2.batch_resolve([c1.review_id, c3.review_id], "approve_mask", reviewer_role="DPO", note="keep masked")
    assert br["resolved_count"] == 2
    assert q2.resolve(c2.review_id, "release_clinical", reviewer_role="CMO", note="clinical need") is not None

    # First slot stays masked, ONLY second slot ("Suresh") is released!
    artifact = q2.export_re_signed_artifact("batch-A", masked_text=masked_doc)
    assert "Ramesh" not in artifact["updated_text"]
    assert "Suresh" in artifact["updated_text"]
    assert "[NAME:PENDING_REVIEW]" in artifact["updated_text"]
    assert worm.verify_integrity()["verified"] is True
    assert len(worm.export_entries()) >= 4
    q2.close()


# ---------------------------------------------------------------------------
# F16-F20: Airgap, TaintedPHI deepcopy, nested canary, breach IST, pediatric gate
# ---------------------------------------------------------------------------

def test_f16_to_f20_airgap_taint_canary_breach_and_pediatric() -> None:
    # F16: Air-gap blocks connect_ex / sendto and rejects spoofed loopback hostname 127.evil.com
    assert is_loopback_host("127.evil.com") is False
    assert is_loopback_host("localhost.evil.com") is False
    assert is_loopback_host("::ffff:127.0.0.1") is True
    ag = run_airgap_self_check()
    assert ag["airgap_verified"] is True
    assert ag["outbound_connect_ex_blocked"] is True
    assert ag["outbound_sendto_blocked"] is True

    # F17: TaintedPHI blocks copy / deepcopy / pickle / str / repr
    tp = TaintedPHI("RAW-PATIENT-PHI", source_id="s1")
    with pytest.raises(PHIExfiltrationViolation):
        copy.deepcopy(tp)
    with pytest.raises(PHIExfiltrationViolation):
        copy.copy(tp)
    with pytest.raises(PHIExfiltrationViolation):
        str(tp)

    # F18: Canary catches nested URL-encoded, hex, and base64url encodings
    cb = CanaryCircuitBreaker()
    canary = cb.mint_canary(b"wave1-canary-secret-32-bytes!!!!", "b-f18")
    b64url_tok = base64.urlsafe_b64encode(canary.token.encode("utf-8")).decode("ascii").rstrip("=")
    hex_tok = canary.token.encode("utf-8").hex().upper()
    double_url = urllib.parse.quote(urllib.parse.quote(canary.token, safe=""), safe="")
    for vec_payload in (b64url_tok, hex_tok, double_url):
        with pytest.raises(CanaryBreachDetected):
            cb.verify_output_clean(f"prefix {vec_payload} suffix", canary, batch_id="b-f18")

    # F19: Dual-clock breach packets are PQ-signed with IST (+05:30) deadlines & SLA countdowns
    det_dt = dt.datetime(2026, 12, 27, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30)))
    ref_dt = det_dt + dt.timedelta(hours=2)
    pkts = generate_dual_clock_breach_packets("canary_leak:hex", "b-f19", 3, "deadbeef", detected_at=det_dt, reference_time=ref_dt)
    assert pkts["pq_signed"] is True
    c6 = pkts["cert_in_6h_packet"]
    c72 = pkts["dpdp_rule7_72h_packet"]
    assert "+05:30" in c6["reporting_deadline_ist"] and c6["remaining_minutes"] == 240.0 and c6["overdue"] is False
    assert "+05:30" in c72["dpbi_reporting_deadline_ist"] and c72["remaining_minutes"] == 4200.0
    c6_body = {k: v for k, v in c6.items() if k != "pq_signature"}
    assert verify_hybrid_json_signature(c6_body, c6["pq_signature"], public_bundle=c6["pq_signature"]["public_key"])["verified"] is True

    # F20: Pediatric unknown-age fails closed for ai_training/commercial & overlapping "10-19" band is treated as minor
    unk = evaluate_pediatric_gate(None, None, "ai_training", "PSN-UNK", b"k" * 32)
    assert unk["allowed"] is False and unk["action"] == "BLOCK_UNKNOWN_AGE_REVIEW"
    band = evaluate_pediatric_gate("10-19", None, "research", "PSN-BAND", b"k" * 32)
    assert band["allowed"] is False and band["is_minor"] is True and band["age_band_overlaps_minor"] is True


# ---------------------------------------------------------------------------
# F69 / F70 / F15: Real ZK bundle, honest bounty ZK + scoreboard, auth, rate limit, atomic export, verify.py
# ---------------------------------------------------------------------------

def test_f69_f70_f15_bundle_bounty_auth_ratelimit_export_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "api_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "wave1-f69-master-key-32-bytes!!!")
    monkeypatch.setenv("RAKSHA_SECRET", "wave1-f69-raksha-secret-32bytes!")
    monkeypatch.setenv("OATHWARD_API_KEY", "wave1-super-secret-api-key")
    monkeypatch.setenv("OATHWARD_RATE_LIMIT_PER_MIN", "600")
    reset_default_pq_signer()
    api_v2.reset_rate_limiter()

    # 1. F69: Live judge bundle uses real cohort metrics and ZERO placeholder markers
    bundle = api_v2._build_live_judge_bundle(batch_id="wave1-f69-live")
    assert "synthetic-raw-placeholder" not in json.dumps(bundle)
    assert hashlib.sha256(b"synthetic-raw-placeholder").hexdigest() not in json.dumps(bundle)
    assert bundle["synthetic_cohort_size"] >= 20
    assert len(bundle["sanitized_samples"]) == bundle["synthetic_cohort_size"]
    ver = oathward_verify.verify_judge_bundle(bundle, trusted_key=bundle["trusted_public_key"], strict=True)
    assert ver["overall_verified"] is True and ver["checks_run"] == 9, f"Bundle verification failed: {ver}"

    # 2. F70: Judge Bounty emits honest single-record Schnorr ZK + ClinicalSafetyGate + SQLite scoreboard
    st_b, b_res = api_v2.handle_v2_post(
        "/api/v2/judge-bounty/attack",
        {
            "payload": "Patient Name: Suresh Hegde, Aadhaar 2345 6789 0123, mobile 9845012345. Dx: Dengue A90.",
            "planted_secrets": ["Suresh", "Hegde", "2345 6789 0123", "9845012345"],
            "attack_type": "direct_pii_probe",
        },
        {},
    )
    assert st_b == 200 and b_res["verdict"] == "DEFENDED"
    zk_single = b_res["zk_zero_leak_proof"]
    assert zk_single["record_scope"] == "single_record"
    assert "k_threshold" not in zk_single
    assert verify_zero_opening(zk_single["zk_zero_leak_schnorr"]) is True
    assert verify_merkle_inclusion_proof(zk_single["merkle_inclusion_proof"]) is True
    assert "clinical_safety_gate" in b_res
    assert b_res["scoreboard_summary"]["total_attempts"] >= 1
    sb_db = state_dir / "bounty_scoreboard.sqlite"
    assert sb_db.is_file()
    # Zero raw PHI persisted in scoreboard SQLite file
    assert b"Suresh" not in sb_db.read_bytes() and b"2345 6789 0123" not in sb_db.read_bytes()

    # 3. Multi-encoding leak detector catches base64url, hex, URL-encoded, 4x URL-encoded, URL-encoded hex, and wrapped base64
    b64u_secret = "Secret??>>Val"
    b64_wrapped = base64.b64encode(b64u_secret.encode()).decode()
    b64_wrapped = b64_wrapped[:6] + "\n" + b64_wrapped[6:]
    deep_url = b64u_secret
    for _ in range(4):
        deep_url = urllib.parse.quote(deep_url, safe="")
    hex_pct = "".join(f"%{b:02x}" for b in "OtherSec".encode().hex().encode())
    leaks = api_v2._detect_secret_leaks(
        f"leak={base64.urlsafe_b64encode(b64u_secret.encode()).decode().rstrip('=')} "
        f"h={'OtherSec'.encode().hex()} "
        f"u={urllib.parse.quote('Url@Leak!', safe='')}",
        [b64u_secret, "OtherSec", "Url@Leak!"],
    )
    assert {hit["vector"] for hit in leaks} == {"base64url", "hex", "url_encoded"}
    assert api_v2._detect_secret_leaks(b64_wrapped, [b64u_secret])[0]["vector"] == "base64"
    assert api_v2._detect_secret_leaks(deep_url, [b64u_secret])[0]["vector"] == "url_encoded"
    assert api_v2._detect_secret_leaks(hex_pct, ["OtherSec"])[0]["vector"] == "url_encoded"

    # 4. Security headers + OATHWARD_API_KEY + HITL HTTP pagination/batch_resolve + HTTP 429
    monkeypatch.setattr(api_server, "RUNS_DIR", tmp_path / "runs")
    srv = api_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    auth_hdr = {"X-API-Key": "wave1-super-secret-api-key"}
    try:
        # Health stays open & carries security headers + X-Request-Id
        code_h, body_h, hdrs_h = _http_req(f"{base}/api/v2/health")
        assert code_h == 200 and body_h["ok"] is True
        assert hdrs_h.get("x-content-type-options") == "nosniff"
        assert hdrs_h.get("x-frame-options") == "DENY"
        assert hdrs_h.get("cache-control") == "no-store"
        assert hdrs_h.get("x-request-id")

        # Sensitive endpoints return 401 without API key, 200 with X-API-Key or Bearer
        code_401, _, hdrs_401 = _http_req(f"{base}/api/v2/governance/worm-ledger")
        assert code_401 == 401 and hdrs_401.get("x-content-type-options") == "nosniff"
        code_p401, _, _ = _http_req(f"{base}/api/pipeline/run", method="POST", body={"mode": "dev"})
        assert code_p401 == 401
        code_xkey, _, _ = _http_req(f"{base}/api/v2/governance/worm-ledger", headers=auth_hdr)
        assert code_xkey == 200
        code_bearer, _, _ = _http_req(
            f"{base}/api/v2/governance/worm-ledger", headers={"Authorization": "Bearer wave1-super-secret-api-key"}
        )
        assert code_bearer == 200

        # HITL HTTP pagination & batch_resolve + invalid query param handling
        q_http = api_v2._get_hitl()
        hc1 = q_http.enqueue("http-b1", "NAME", 0.61, "en", "Anil", "Patient [NAME:PENDING_REVIEW]")
        hc2 = q_http.enqueue("http-b1", "NAME", 0.62, "en", "Sunil", "Patient [NAME:PENDING_REVIEW]")
        code_pg, body_pg, _ = _http_req(f"{base}/api/v2/hitl/pending?batch_id=http-b1&limit=1&offset=0", headers=auth_hdr)
        assert code_pg == 200 and body_pg["count"] == 1 and body_pg["total_pending"] == 2
        code_bad_lim, _, _ = _http_req(f"{base}/api/v2/hitl/pending?limit=-1", headers=auth_hdr)
        assert code_bad_lim == 400
        code_bad_off, _, _ = _http_req(f"{base}/api/v2/hitl/pending?offset=abc", headers=auth_hdr)
        assert code_bad_off == 400
        code_br, body_br, _ = _http_req(
            f"{base}/api/v2/hitl/resolve",
            method="POST",
            body={
                "action": "batch_resolve",
                "review_ids": [hc1.review_id, hc2.review_id],
                "decision": "approve_mask",
                "reviewer_role": "DPO",
                "note": "batch test",
            },
            headers=auth_hdr,
        )
        assert code_br == 200 and body_br["resolved_count"] == 2

        # Live HTTP 429 rate limiter honors OATHWARD_RATE_LIMIT_PER_MIN with Retry-After + security headers
        monkeypatch.setenv("OATHWARD_RATE_LIMIT_PER_MIN", "2")
        api_v2.reset_rate_limiter()
        s_r1, _, _ = _http_req(f"{base}/api/v2/health")
        s_r2, _, _ = _http_req(f"{base}/api/v2/health")
        s_r3, _, h_r3 = _http_req(f"{base}/api/v2/health")
        assert s_r1 == 200 and s_r2 == 200 and s_r3 == 429
        assert int(h_r3.get("retry-after", "0")) >= 1
        assert h_r3.get("x-content-type-options") == "nosniff"
        assert h_r3.get("x-frame-options") == "DENY"
        assert h_r3.get("cache-control") == "no-store"
        monkeypatch.setenv("OATHWARD_RATE_LIMIT_PER_MIN", "600")
        api_v2.reset_rate_limiter()
    finally:
        srv.shutdown()
        srv.server_close()

    # 5. F15: atomic export.py writes clean output with zero leftover .tmp files
    out_dir = tmp_path / "atomic_out"
    write_outputs(
        out_dir,
        {"sub/note.txt": "PSN-1 Dengue A90"},
        [{"file": "note.txt", "status": "sanitized"}],
        [{"file": "sanitized/sub/note.txt", "loc": 1, "patient": "PSN-1"}],
        {},
        0.1,
        10.0,
    )
    assert (out_dir / "sanitized" / "sub" / "note.txt").read_text(encoding="utf-8") == "PSN-1 Dengue A90"
    assert list(out_dir.rglob("*.tmp")) == []

    # 6. F15: broadened verify.py catches unspaced Aadhaar, mobile variants, email, nested canary & safety gate
    assert verify_sanitized_file("txt", None, None, None, "a.txt", "aadhaar 234567890123", b"sec")[0] is False
    assert verify_sanitized_file("txt", None, None, None, "a.txt", "call 9845012345", b"sec")[0] is False
    assert verify_sanitized_file("txt", None, None, None, "a.txt", "call 98450 12345", b"sec")[0] is False
    assert verify_sanitized_file("txt", None, None, None, "a.txt", "call 98450-12345", b"sec")[0] is False
    assert verify_sanitized_file("txt", None, None, None, "a.txt", "call 09845012345", b"sec")[0] is False
    assert verify_sanitized_file("txt", None, None, None, "a.txt", "mail user@example.org", b"sec")[0] is False
    assert verify_sanitized_file("txt", None, None, None, "a.txt", f"sha={hashlib.sha256(b'x').hexdigest()} k=4.5 ts=1735320000", b"sec")[0] is True
    assert verify_sanitized_file(
        "txt", None, None, None, "a.txt", "clean text OW-CANARY-ABC123", b"sec", canary_token="OW-CANARY-ABC123"
    ) == (False, "canary_leaked")
    spec_canary = "OW/CANARY+9=!"
    assert verify_sanitized_file(
        "txt", None, None, None, "a.txt", f"x={urllib.parse.quote(spec_canary, safe='')}", b"sec", canary_token=spec_canary
    ) == (False, "canary_leaked")
    assert verify_sanitized_file(
        "txt", None, None, None, "a.txt", "x=OW/CANARY +9=!", b"sec", canary_token=spec_canary
    ) == (False, "canary_leaked")
    assert verify_sanitized_file(
        "txt", None, None, None, "a.txt", "clean text", b"sec", run_safety_gate=True
    ) == (False, "clinical_safety_raw_text_missing")
    assert verify_sanitized_file(
        "txt", None, None, None, "a.txt", "Penicillin allergy. 50 mg.", b"sec",
        run_safety_gate=True, raw_text="No penicillin allergy. 500 mg.",
    ) == (False, "clinical_safety_hold")

    # 7. F15: legacy api_server dev fallback works gracefully when kit/ is absent
    monkeypatch.setattr(api_server, "DEV_INPUT_DIR", tmp_path / "nonexistent_kit_dir")
    monkeypatch.setattr(api_server, "RUNS_DIR", tmp_path / "fallback_runs")
    st_fb, res_fb = api_server.handle_pipeline_run({"mode": "dev"})
    assert st_fb == 200 and res_fb["ok"] is True
    api_v2.close_state_caches()
    reset_default_pq_signer()


# ---------------------------------------------------------------------------
# Wave 2 Audited Bug Regressions: HITL masking, lazy SQLite, HTTP RST, NTFS PCR, Verifier
# ---------------------------------------------------------------------------

def test_wave2_hitl_masking_high_conf_slot_unmask_and_zero_leak_excerpt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.indic.ner_onnx import NERSpan

    state_dir = tmp_path / "hitl_mask_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("RAKSHA_SECRET", "wave2-hitl-mask-secret-32-bytes!")
    q = HITLReviewQueue(state_dir=state_dir)

    # 1. High-conf (>0.85) EMAIL span is masked with [EMAIL] and NOT queued
    txt_email = "Contact rohan@example.org for report."
    email_start = txt_email.index("rohan@example.org")
    email_end = email_start + len("rohan@example.org")

    monkeypatch.setattr(
        api_v2._GLOBAL_NER,
        "detect_spans",
        lambda _t: [
            NERSpan(
                start=email_start,
                end=email_end,
                text="rohan@example.org",
                kind="EMAIL",
                confidence=0.98,
                language="en",
                source="onnx_multilang_pii_ner",
            )
        ],
    )
    masked_email, cards_email = api_v2._apply_hitl_masking(txt_email, "b-email-hc", q)
    assert masked_email == "Contact [EMAIL] for report."
    assert "rohan@example.org" not in masked_email
    assert cards_email == []

    # 2. 2-person test: "Rohan and Sohan came." -> release Rohan unmasks exact 1st slot,
    #    Sohan stays [PERSON:PENDING_REVIEW], and Sohan's masked_excerpt has ZERO raw "Rohan"!
    txt_2p = "Rohan and Sohan came."
    monkeypatch.setattr(
        api_v2._GLOBAL_NER,
        "detect_spans",
        lambda _t: [
            NERSpan(start=0, end=5, text="Rohan", kind="PERSON", confidence=0.74, language="en", source="contextual_frame"),
            NERSpan(start=10, end=15, text="Sohan", kind="PERSON", confidence=0.76, language="en", source="contextual_frame"),
        ],
    )
    masked_2p, cards_2p = api_v2._apply_hitl_masking(txt_2p, "b-two-person", q)
    assert len(cards_2p) == 2
    assert masked_2p == "[PERSON:PENDING_REVIEW] and [PERSON:PENDING_REVIEW] came."
    assert "Rohan" not in cards_2p[1]["masked_excerpt"]
    assert "Sohan" not in cards_2p[0]["masked_excerpt"]

    rohan_card_id = cards_2p[0]["review_id"]
    rel = q.release_clinical(rohan_card_id, reviewer_role="CMO", note="Release Rohan", base_text=masked_2p)
    assert rel is not None
    assert rel["updated_text"] == "Rohan and [PERSON:PENDING_REVIEW] came."
    assert rel["updated_text"] != "[PERSON] and Rohan came."
    assert any(p.get("method") == "offset" for p in rel["artifact"]["patch_summary"])

    # 3. High-conf (>0.85) PERSON before queued PERSON: releasing queued Rohan MUST NOT hijack Rahul's [PERSON] slot!
    #    Also tests that adjacent >0.85 EMAIL is masked as [EMAIL] inside Rohan's masked_excerpt.
    txt_mixed = "Rahul rohan@example.org and Rohan came."
    em_lo = txt_mixed.index("rohan@example.org")
    em_hi = em_lo + len("rohan@example.org")
    rohan_lo = txt_mixed.index("Rohan")
    rohan_hi = rohan_lo + len("Rohan")
    monkeypatch.setattr(
        api_v2._GLOBAL_NER,
        "detect_spans",
        lambda _t: [
            NERSpan(start=0, end=5, text="Rahul", kind="PERSON", confidence=0.92, language="en", source="onnx_multilang_pii_ner"),
            NERSpan(start=em_lo, end=em_hi, text="rohan@example.org", kind="EMAIL", confidence=0.98, language="en", source="onnx_multilang_pii_ner"),
            NERSpan(start=rohan_lo, end=rohan_hi, text="Rohan", kind="PERSON", confidence=0.74, language="en", source="contextual_frame"),
        ],
    )
    masked_mix, cards_mix = api_v2._apply_hitl_masking(txt_mixed, "b-mixed-hc", q)
    assert masked_mix == "[PERSON] [EMAIL] and [PERSON:PENDING_REVIEW] came."
    assert len(cards_mix) == 1
    assert "Rahul" not in cards_mix[0]["masked_excerpt"]
    assert "rohan@example.org" not in cards_mix[0]["masked_excerpt"]
    assert "[EMAIL]" in cards_mix[0]["masked_excerpt"]
    rel_mix = q.release_clinical(cards_mix[0]["review_id"], reviewer_role="CMO", note="Release Rohan only", base_text=masked_mix)
    assert rel_mix is not None
    assert rel_mix["updated_text"] == "[PERSON] [EMAIL] and Rohan came."
    assert rel_mix["artifact"]["patch_summary"][0]["method"] == "offset"
    q.close()


def test_wave2_lazy_epsilon_bank_and_close_state_caches(tmp_path: Path) -> None:
    lazy_db = tmp_path / "lazy_dir" / "epsilon_bank.sqlite"
    env = dict(os.environ)
    env["OATHWARD_EPSILON_DB"] = str(lazy_db)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json; from pathlib import Path; from src import api_v2; "
                "p = Path(api_v2._GLOBAL_EPSILON_BANK._db_path); "
                "exists_on_import = p.exists(); "
                "api_v2.close_state_caches(); "
                "exists_after_close = p.exists(); "
                "bal = api_v2._GLOBAL_EPSILON_BANK.register_cohort('LAZY-C1', 2.0); "
                "exists_after_use = p.exists(); "
                "api_v2.close_state_caches(); "
                "bal2 = api_v2._GLOBAL_EPSILON_BANK.get_balance('LAZY-C1'); "
                "api_v2.close_state_caches(); "
                "print(json.dumps({'on_import': exists_on_import, 'after_close': exists_after_close, "
                "'after_use': exists_after_use, 'bal_ok': bal['exists'], 'bal2_ok': bal2['exists']}))"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"Lazy DB subprocess failed: {proc.stderr}"
    res = json.loads(proc.stdout)
    assert res["on_import"] is False
    assert res["after_close"] is False
    assert res["after_use"] is True
    assert res["bal_ok"] is True
    assert res["bal2_ok"] is True


def test_wave2_rapid_same_size_ntfs_overwrites_pcr4_pcr7(tmp_path: Path) -> None:
    src_dir = tmp_path / "rapid_src"
    src_dir.mkdir()
    mod_file = src_dir / "mod.py"
    pol_file = tmp_path / "policy.yaml"

    seen_pcr4: set[str] = set()
    seen_pcr7: set[str] = set()
    for i in range(50):
        # Strictly identical byte-length overwrites at maximum speed
        mod_file.write_text(f"VAL = {i:04d}\n", encoding="utf-8")
        pol_file.write_text(f"psn_prefix: P{i:04d}-\n", encoding="utf-8")
        quote = generate_tee_tpm_attestation_quote(nonce_hex="bb" * 16, src_dir=src_dir, policy_path=pol_file)
        seen_pcr4.add(quote["quote"]["pcrs_sha256"]["PCR4_oathward_code"])
        seen_pcr7.add(quote["quote"]["pcrs_sha256"]["PCR7_privacy_policy"])

    assert len(seen_pcr4) == 50
    assert len(seen_pcr7) == 50


def test_wave2_http_rejected_32kb_posts_zero_winerror_10053(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OATHWARD_API_KEY", "wave2-secret-key-for-drain-test")
    monkeypatch.setenv("OATHWARD_RATE_LIMIT_PER_MIN", "1000")
    monkeypatch.setattr(api_server, "RUNS_DIR", tmp_path / "runs")
    api_v2.reset_rate_limiter()

    srv = api_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    big_payload = {"mode": "dev", "pad": "A" * (32 * 1024)}
    try:
        # 20 rapid 32 KB POSTs rejected with 401 -> 0 ConnectionAbortedError (WinError 10053)
        for _ in range(20):
            code, body, _ = _http_req(f"{base}/api/pipeline/run", method="POST", body=big_payload)
            assert code == 401 and body["ok"] is False

        # 20 rapid 32 KB POSTs rejected with 429 -> 0 ConnectionAbortedError (WinError 10053)
        monkeypatch.setenv("OATHWARD_RATE_LIMIT_PER_MIN", "1")
        api_v2.reset_rate_limiter()
        auth_hdr = {"X-API-Key": "wave2-secret-key-for-drain-test"}
        # First request consumes the 1/min slot
        c_first, _, _ = _http_req(f"{base}/api/v2/health", headers=auth_hdr)
        assert c_first == 200
        for _ in range(20):
            code, body, hdrs = _http_req(
                f"{base}/api/v2/security/prompt-firewall",
                method="POST",
                body=big_payload,
                headers=auth_hdr,
            )
            assert code == 429 and body["ok"] is False
            assert int(hdrs.get("retry-after", "0")) >= 1
    finally:
        monkeypatch.setenv("OATHWARD_RATE_LIMIT_PER_MIN", "600")
        api_v2.reset_rate_limiter()
        srv.shutdown()
        srv.server_close()

    # Verify api_server.main() shutdown finally: hook invokes api_v2.close_state_caches()
    close_calls: list[bool] = []
    monkeypatch.setattr(api_v2, "close_state_caches", lambda: close_calls.append(True))

    class _FakeServer:
        def serve_forever(self) -> None:
            raise KeyboardInterrupt()

        def server_close(self) -> None:
            return None

    monkeypatch.setattr(api_server, "create_server", lambda _h, _p: _FakeServer())
    assert api_server.main() == 0
    assert close_calls == [True]


def test_wave2_verifier_token_fp_parquet_nested_and_strict_batch_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # 1. OathWard structured tokens must NOT false-positive as Aadhaar while real Aadhaar is caught
    assert oathward_verify._scan_pii_text("TOMB-CASC-234567890123")["verified"] is True
    assert oathward_verify._scan_pii_text("ow-pqsig-987654321012")["verified"] is True
    assert oathward_verify._scan_pii_text("PSN-234567890123")["verified"] is True
    assert oathward_verify._scan_pii_text("KEY-987654321012")["verified"] is True
    bad_aad = oathward_verify._scan_pii_text("Aadhaar 234567890123")
    assert bad_aad["verified"] is False and bad_aad["categories"]["aadhaar"] == 1
    assert oathward_verify._scan_pii_text("Aadhaar: 234567890123")["verified"] is False
    assert oathward_verify._scan_pii_text("234567890123")["verified"] is False
    # Structured prefixes followed by @email must NOT swallow email PII
    em_ow = oathward_verify._scan_pii_text("contact ow-admin-support@hospital.org")
    assert em_ow["verified"] is False and em_ow["categories"]["email"] == 1
    em_key = oathward_verify._scan_pii_text("contact KEY-admin123@hospital.org")
    assert em_key["verified"] is False and em_key["categories"]["email"] == 1

    # 2. Parquet dictionary, binary, list, struct, and map nested PII columns caught
    pq_dir = tmp_path / "omop_parquet_nested"
    pq_dir.mkdir()
    tbl = pa.table(
        {
            "person_id": pa.array([1], type=pa.int64()),
            "person_source_value": pa.array(["PSN-OK-01"]).dictionary_encode(),
            "gender_concept_id": pa.array([8507], type=pa.int64()),
            "age_band": pa.array(["40-49"]).dictionary_encode(),
            "location_district": pa.array(["234567890123"]).dictionary_encode(),
            "raw_bin": pa.array([b"leak@example.org"], type=pa.binary()),
            "tag_list": pa.array([["9845012345"]], type=pa.list_(pa.string())),
            "meta_struct": pa.array([{"note": "Aadhaar 2345 6789 0123"}], type=pa.struct([("note", pa.string())])),
            "kv_map": pa.array([[("contact", "foo@bar.com")]], type=pa.map_(pa.string(), pa.string())),
        }
    )
    pq.write_table(tbl, pq_dir / "person.parquet")
    omop_res = oathward_verify.verify_omop_output(pq_dir)
    assert omop_res["verified"] is False
    assert omop_res["error"] == "omop_pii_leak_detected"
    assert omop_res["pii_leaks_detected"] >= 5

    # Clean dictionary/struct Parquet passes
    pq_clean_dir = tmp_path / "omop_parquet_clean"
    pq_clean_dir.mkdir()
    clean_tbl = pa.table(
        {
            "person_id": pa.array([1, 2], type=pa.int64()),
            "person_source_value": pa.array(["PSN-OK-0001", "PSN-OK-0002"]).dictionary_encode(),
            "gender_concept_id": pa.array([8507, 8532], type=pa.int64()),
            "age_band": pa.array(["40-49", "50-59"]).dictionary_encode(),
            "location_district": pa.array(["2345", "6789 0123"]).dictionary_encode(),
            "meta_struct": pa.array(
                [{"note": "TOMB-CASC-234567890123"}, {"note": "ow-pqsig-987654321012"}],
                type=pa.struct([("note", pa.string())]),
            ),
        }
    )
    pq.write_table(clean_tbl, pq_clean_dir / "person.parquet")
    omop_clean = oathward_verify.verify_omop_output(pq_clean_dir)
    assert omop_clean["verified"] is True and omop_clean["pii_leaks_detected"] == 0

    # 3. Under --strict, omitting sanitized_samples when zk_compliance_dp_proof claims batch verification MUST fail
    state_dir = tmp_path / "strict_batch_state"
    monkeypatch.setenv("OATHWARD_STATE_DIR", str(state_dir))
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "wave2-strict-batch-master-key-32")
    reset_default_pq_signer()
    bundle = api_v2._build_live_judge_bundle(batch_id="wave2-strict-batch")
    bundle_no_samples = copy.deepcopy(bundle)
    bundle_no_samples.pop("sanitized_samples", None)
    strict_res = oathward_verify.verify_judge_bundle(
        bundle_no_samples, trusted_key=bundle["trusted_public_key"], strict=True
    )
    assert strict_res["overall_verified"] is False
    assert strict_res["checks"]["merkle_full_batch_binding"]["verified"] is False
    assert (
        strict_res["checks"]["merkle_full_batch_binding"]["error"]
        == "missing_sanitized_samples_for_strict_batch_binding"
    )
    # Malformed non-dict public_statements fails cleanly without raising AttributeError
    malformed_bundle = copy.deepcopy(bundle)
    malformed_bundle["zk_compliance_dp_proof"]["public_statements"] = ["bad"]
    malformed_res = oathward_verify.verify_judge_bundle(
        malformed_bundle, trusted_key=bundle["trusted_public_key"], strict=True
    )
    assert malformed_res["overall_verified"] is False
    reset_default_pq_signer()
