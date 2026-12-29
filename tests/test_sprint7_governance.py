"""Sprint 7 comprehensive tests: Real Hybrid PQ (ML-KEM-768+X25519, ML-DSA-65+Ed25519),
Real NIST P-256 EC Pedersen/Range/Schnorr zk-Compliance & zk-DP Proofs (with tamper rejection),
Shamir 2-of-3 PQ Break-Glass Recall Vault (single-patient scoped), Recipient Watermarking &
Dark-Web Traitor Tracing (shuffled + 40% subsampled), DPDP Rules 2025 Policy-as-Code +
Dual ABDM/DPDP Consent Manager + Rule 8 Erasure Tombstone & MIAU Unlearning Certificate,
PQ-Signed Hash-Chained WORM Audit Ledger + TEE/TPM Quote, and Standalone `oathward_verify.py` CLI.
"""
from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
from pathlib import Path

from src.clinical_ai.fidelity_causal_fairness import generate_synthetic_clinical_cohort
from src.governance.break_glass import PQBreakGlassVault
from src.governance.dpdp_engine import (
    evaluate_policy_and_sdf_dpia,
    execute_rule8_erasure_and_miau_certificate,
    mint_dual_consent_artifact,
    validate_dual_consent_artifact,
)
from src.governance.pq_crypto import (
    HybridKEMKeypair,
    HybridSigningKeypair,
    hybrid_kem_encrypt,
    verify_hybrid_signature,
)
from src.governance.watermark import embed_recipient_watermark, trace_leaked_dataset
from src.governance.worm_ledger import PQWormAuditLedger, generate_tee_tpm_attestation_quote
from src.governance.zk_proofs import prove_zk_compliance_and_dp, verify_zk_compliance_and_dp


def test_real_hybrid_pq_mlkem768_and_mldsa65() -> None:
    # 1. Hybrid ML-KEM-768 + X25519 encryption/decryption
    kem = HybridKEMKeypair.generate()
    pub = kem.public_bundle()
    assert pub["mlkem768_public_bytes"] == 1184
    env = hybrid_kem_encrypt(pub, b"Zero-PHI clinical payload", aad=b"oathward-aad")
    assert env["mlkem768_ciphertext_bytes"] == 1088
    pt = kem.decapsulate_and_decrypt(env, aad=b"oathward-aad")
    assert pt == b"Zero-PHI clinical payload"

    # 2. Hybrid ML-DSA-65 + Ed25519 signature & tamper detection
    signer = HybridSigningKeypair.generate()
    sig = signer.sign(b"OathWard audit digest")
    assert sig["mldsa65_sig_bytes"] == 3309
    ok = verify_hybrid_signature(b"OathWard audit digest", sig)
    assert ok["verified"] is True and ok["mldsa65_verified"] is True and ok["ed25519_verified"] is True
    bad = verify_hybrid_signature(b"Tampered digest", sig)
    assert bad["verified"] is False


def test_real_ec_p256_zk_compliance_and_zk_dp_proofs_with_tamper_rejection() -> None:
    import oathward_verify

    # Prove ALL 6 statements WITHOUT revealing private witness values:
    #   1. k_min=11 >= 5
    #   2. l_min=4 >= 2
    #   3. pii_leaks == 0
    #   4. epsilon_spent=1.25 <= 2.0
    #   5. fairness_delta=0.018 <= 0.05
    #   6. Domain-separated SHA-256 Merkle root + inclusion proof over 5 sanitized batch records
    sanitized_batch = [
        {"psn": "PSN-001", "dx": "A90", "age_band": "45-49"},
        {"psn": "PSN-002", "dx": "E11.9", "age_band": "50-54"},
        {"psn": "PSN-003", "dx": "I10", "age_band": "35-39"},
        {"psn": "PSN-004", "dx": "J45.9", "age_band": "40-44"},
        {"psn": "PSN-005", "dx": "B50.9", "age_band": "60-64"},
    ]
    proof = prove_zk_compliance_and_dp(
        k_min_actual=11,
        k_threshold=5,
        pii_leaks_actual=0,
        epsilon_spent=1.25,
        epsilon_ceiling=2.0,
        l_min_actual=4,
        l_threshold=2,
        fairness_delta=0.018,
        fairness_threshold=0.05,
        sanitized_records=sanitized_batch,
        sample_leaf_index=2,
        batch_id="batch-zk-99",
    )
    res = verify_zk_compliance_and_dp(proof)
    assert res["verified"] is True
    assert res["zk_k_anonymity_verified"] is True
    assert res["zk_l_diversity_verified"] is True
    assert res["zk_zero_leak_verified"] is True
    assert res["zk_dp_budget_verified"] is True
    assert res["zk_fairness_verified"] is True
    assert res["merkle_commitment_verified"] is True
    assert res["statements_verified_count"] == 6

    std_res = oathward_verify.verify_zk_bundle_stdlib(proof)
    assert std_res["verified"] is True
    assert std_res["statements_verified_count"] == 6

    # Tamper 1 (k-anonymity): claim stricter k_threshold=15 -> MUST FAIL!
    tampered_k = copy.deepcopy(proof)
    tampered_k["public_statements"]["k_threshold"] = 15
    assert verify_zk_compliance_and_dp(tampered_k)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_k)["verified"] is False

    # Tamper 2 (l-diversity): claim stricter l_threshold=6 -> MUST FAIL!
    tampered_l = copy.deepcopy(proof)
    tampered_l["public_statements"]["l_threshold"] = 6
    assert verify_zk_compliance_and_dp(tampered_l)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_l)["verified"] is False

    # Tamper 3 (zero-leak): flip a bit in Schnorr zero-leak response -> MUST FAIL!
    tampered_leak = copy.deepcopy(proof)
    s_hex = tampered_leak["proofs"]["zk_zero_leak_schnorr"]["s"]
    tampered_leak["proofs"]["zk_zero_leak_schnorr"]["s"] = ("0" if s_hex[0] != "0" else "1") + s_hex[1:]
    assert verify_zk_compliance_and_dp(tampered_leak)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_leak)["verified"] is False

    # Tamper 4 (zk-DP budget): claim tighter epsilon ceiling=0.5 -> MUST FAIL!
    tampered_dp = copy.deepcopy(proof)
    tampered_dp["public_statements"]["epsilon_ceiling_milli"] = 500
    assert verify_zk_compliance_and_dp(tampered_dp)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_dp)["verified"] is False

    # Tamper 5 (fairness_delta): claim tighter fairness_threshold_bps=100 (0.01 < 0.018) -> MUST FAIL!
    tampered_fair = copy.deepcopy(proof)
    tampered_fair["public_statements"]["fairness_threshold_bps"] = 100
    assert verify_zk_compliance_and_dp(tampered_fair)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_fair)["verified"] is False

    # Tamper 6a (Merkle sample record modified): -> MUST FAIL!
    tampered_rec = copy.deepcopy(proof)
    tampered_rec["proofs"]["merkle_inclusion_proof"]["sample_record"]["dx"] = "FORGED"
    assert verify_zk_compliance_and_dp(tampered_rec)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_rec)["verified"] is False

    # Tamper 6b (Merkle auth_path sibling bit flipped): -> MUST FAIL!
    tampered_path = copy.deepcopy(proof)
    sib0 = tampered_path["proofs"]["merkle_inclusion_proof"]["auth_path"][0]["sibling"]
    tampered_path["proofs"]["merkle_inclusion_proof"]["auth_path"][0]["sibling"] = (
        ("0" if sib0[0] != "0" else "1") + sib0[1:]
    )
    assert verify_zk_compliance_and_dp(tampered_path)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_path)["verified"] is False

    # Tamper 6c (Merkle root forged): -> MUST FAIL!
    tampered_root = copy.deepcopy(proof)
    tampered_root["public_statements"]["merkle_root_sha256"] = "f" * 64
    tampered_root["commitments"]["merkle_root_sha256"] = "f" * 64
    assert verify_zk_compliance_and_dp(tampered_root)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(tampered_root)["verified"] is False


def test_shamir_2of3_pq_break_glass_vault_single_patient_scope() -> None:
    vault = PQBreakGlassVault()
    vault.seal_patient_record("PSN-ALPHA", {"name": "Patient Alpha", "phone": "9845000001"})
    vault.seal_patient_record("PSN-BETA", {"name": "Patient Beta", "phone": "9845000002"})
    # Wipe master sealing key from RAM: ONLY 2-of-3 PQ custodian shares can reconstruct!
    vault.zeroize_sealing_key()

    # Single custodian DENIED
    deny = vault.unlock_single_patient("PSN-ALPHA", ["CMO"], "Critical lab alert")
    assert deny["unlocked"] is False

    # 2 of 3 custodians (CMO + Ethics_Board) unlock ONLY PSN-ALPHA
    ok = vault.unlock_single_patient("PSN-ALPHA", ["CMO", "Ethics_Board"], "Critical blood-bank recall for PSN-ALPHA")
    assert ok["unlocked"] is True
    assert ok["recalled_record"]["name"] == "Patient Alpha"
    assert "Patient Beta" not in json.dumps(ok)
    assert ok["scoped_single_patient_only"] is True
    assert len(vault.unlock_audit_log) == 1


def test_recipient_watermark_and_dark_web_traitor_tracing() -> None:
    secret = b"oathward-watermark-key-32bytes!!"
    base_rows = [{"psn": f"PSN-{i:04d}", "hba1c": round(6.0 + (i % 40) * 0.1, 2)} for i in range(120)]
    wm_rows, meta = embed_recipient_watermark(base_rows, "RESEARCHER_LAB_B", secret)
    assert meta["rows_watermarked"] == 120

    # Simulate dark-web leak: shuffle rows & drop 45% of rows!
    rng = random.Random(2026)
    leaked = list(wm_rows)
    rng.shuffle(leaked)
    leaked_sub = leaked[:66]

    trace = trace_leaked_dataset(
        leaked_sub,
        ["RESEARCHER_LAB_A", "RESEARCHER_LAB_B", "RESEARCHER_LAB_C", "RESEARCHER_LAB_D"],
        secret,
    )
    assert trace["trace_confirmed"] is True
    assert trace["traitor_identified"] == "RESEARCHER_LAB_B"
    assert trace["confidence_z_score"] > 5.0


def test_dpdp_2025_consent_miau_erasure_worm_ledger_and_standalone_cli(tmp_path: Path) -> None:
    key = b"dpdp-consent-key-32bytes-oathwd!"
    art = mint_dual_consent_artifact(
        key, "PSN-DPDP1", "research", ["DiagnosticReport", "OPConsultation"], "2027-12-31T23:59:59Z"
    )
    val = validate_dual_consent_artifact(key, art, "PSN-DPDP1", "research", patient_age=35)
    assert val["valid"] is True

    # Purpose violation & minor without parental token rejected
    assert validate_dual_consent_artifact(key, art, "PSN-DPDP1", "commercial", patient_age=35)["valid"] is False
    assert validate_dual_consent_artifact(key, art, "PSN-DPDP1", "research", patient_age=12)["valid"] is False

    # Rule 8 Erasure Tombstone + Real MIAU Unlearning Certificate
    cohort = generate_synthetic_clinical_cohort(n=240, seed=7)
    miau = execute_rule8_erasure_and_miau_certificate(
        cohort["X_san"][:160],
        cohort["y"][:160],
        cohort["X_san"][160:],
        cohort["y"][160:],
        forget_index=5,
        target_psn="PSN-FORGET-5",
    )
    assert miau["signature_verified"] is True
    assert miau["certificate"]["miau_verification"]["indistinguishable_from_nonmember"] is True

    # Policy-as-Code + SDF DPIA
    dpia = evaluate_policy_and_sdf_dpia(
        "DPDP_2025",
        {"k_min": 8, "l_distinct_min": 3, "t_max_distance": 0.14, "epsilon_spent": 1.1, "pii_leaks": 0},
    )
    assert dpia["compliant"] is True

    # PQ-Signed Hash-Chained WORM Audit Ledger + tamper detection
    ledger = PQWormAuditLedger()
    ledger.append("BATCH_SANITIZED", {"batch_id": "b1", "pii_leaks": 0})
    ledger.append("RULE8_ERASURE", {"tombstone_id": miau["certificate"]["tombstone_id"]})
    assert ledger.verify_integrity()["verified"] is True

    # TEE/TPM 2.0 Quote (honest hardware_tee_present flag)
    quote = generate_tee_tpm_attestation_quote(b"policy:dpdp2025", "a" * 64, "b" * 32)
    assert quote["quote"]["hardware_tee_present"] is False
    assert len(quote["quote"]["pcrs_sha256"]) == 3

    # Build Standalone Judge Bundle & run `oathward_verify.py` CLI end-to-end!
    sanitized_samples = ["PSN-001 Dengue A90 HbA1c 7.8%"]
    zk_proof = prove_zk_compliance_and_dp(
        8, 5, 0, 1.1, 2.0, sanitized_records=sanitized_samples, batch_id="judge-bundle-1"
    )
    bundle = {
        "zk_compliance_dp_proof": zk_proof,
        "worm_ledger_entries": ledger.export_entries(),
        "miau_certificate": miau,
        "sanitized_samples": sanitized_samples,
    }
    bundle_path = tmp_path / "judge_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    trusted_key_path = tmp_path / "node_public_key.json"
    trusted_key_path.write_text(json.dumps(ledger._signer.public_bundle()), encoding="utf-8")

    cli_path = Path(__file__).resolve().parent.parent / "oathward_verify.py"
    # Strict v2.0 rejects bundles without pinned --trusted-key
    proc_unpinned = subprocess.run(
        [sys.executable, str(cli_path), "--bundle", str(bundle_path), "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_unpinned.returncode == 1
    assert json.loads(proc_unpinned.stdout)["overall_verified"] is False

    proc = subprocess.run(
        [
            sys.executable,
            str(cli_path),
            "--bundle",
            str(bundle_path),
            "--trusted-key",
            str(trusted_key_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr} {proc.stdout}"
    cli_out = json.loads(proc.stdout)
    assert cli_out["overall_verified"] is True
    assert cli_out["trust_mode"] == "pinned_trusted_key"
    assert cli_out["checks"]["zk_compliance_dp_proof"]["verified"] is True
    assert cli_out["checks"]["merkle_full_batch_binding"]["verified"] is True
    assert cli_out["checks"]["worm_ledger"]["verified"] is True
    assert cli_out["checks"]["miau_certificate"]["verified"] is True
    assert cli_out["checks"]["zero_pii_sanity"]["verified"] is True
