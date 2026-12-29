"""Adversarial Hardening & Cryptographic Soundness Regression Tests.

Directly encodes every real exploit/bug found during brutal audit so none can ever regress:
  1. ZK Range Proof mod-N wrap-around forgery (k_min=0 < 5, eps=100 > 1) rejected by both
     `verify_zk_compliance_and_dp` and standalone `oathward_verify.verify_zk_bundle_stdlib`.
  2. Prio3 Byzantine Hospital FLP-SNIP forgery (tampering with h_evals/blinds alongside poison=999999)
     deterministically rejected by verifier-random challenge & verifier-side Beaver triple.
  3. Epsilon Bank negative/zero/NaN debit bypass blocked + concurrent thread safety verified.
  4. Break-Glass Vault refuses sealing after `zeroize_sealing_key()` (never uses all-zero key).
  5. WORM Ledger rejects rogue keypair signature replacement (both in-process & `oathward_verify.py`).
  6. `_apply_hitl_masking` masks MULTIPLE non-overlapping uncertain spans (not just the first!).
  7. Audio PII word-boundary bleeping catches short names ("Ram") even when "milligram" appears.
  8. Clinical ontology normalizer uses word boundaries ("academic outbreak" does NOT diagnose TB/CAD).
  9. Copilot Proxy blocks ABAC cross-clinician session hijacking + supports HI/KN labeled names.
 10. ZeroExportResearcherSandbox blocks `SELECT name, phone FROM patients` row exfiltration.
 11. WatchedFolderDaemon quarantines encrypted DOCX/PDF and blocked pediatric FHIR without crashing.
 12. 16-bit hospital DICOM CXR preserves full dynamic range (>255) & scrubs nested SQ tags.
 13. `/api/v2/governance/export-judge-bundle` produces a bundle verified 100% offline by `oathward_verify.py`.
"""
from __future__ import annotations

import hashlib
import io
import json
import threading
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

import oathward_verify
from src.api_v2 import _apply_hitl_masking, handle_v2_get, handle_v2_post
from src.clinical_ai.copilot_mcp import SafeClinicalCopilotProxy, evaluate_clinical_mcp_gateway
from src.clinical_ai.ontology import normalize_clinical_concepts
from src.governance.break_glass import PQBreakGlassVault
from src.governance.pq_crypto import HybridSigningKeypair
from src.governance.worm_ledger import PQWormAuditLedger
from src.governance.zk_proofs import (
    generate_merkle_inclusion_proof,
    pedersen_commit,
    prove_range_nonnegative,
    prove_zk_compliance_and_dp,
    verify_zero_opening,
    verify_zk_compliance_and_dp,
)
from src.indic.hitl_queue import HITLReviewQueue
from src.multimodal.audio_pipeline import sanitize_clinical_audio, synthesize_test_clinical_wav
from src.multimodal.medical_imaging import scrub_dicom_bytes, synthesize_test_dicom
from src.privacy_engine.formal_privacy import (
    EpsilonBank,
    PrivacyBudgetExhaustedError,
    ZeroExportResearcherSandbox,
    audit_k_l_t_anonymity,
)
from src.protocols.watched_folder import WatchedFolderDaemon
from src.surveillance.prio3_vdaf import (
    Prio3ClientSubmission,
    _mod,
    prio3_aggregate_submissions,
    prio3_client_encode,
    prio3_verify_submission_snip,
)


def test_zk_range_proof_blocks_mod_n_wraparound_and_cross_batch_replay():
    # Prove n_bits > 64 is rejected at generation AND verification
    C_k, r_k = pedersen_commit(0)
    with pytest.raises(ValueError):
        prove_range_nonnegative(1, r_k, n_bits=256)

    # Craft a tampered proof claiming n_bits=256 and cross-batch context replay
    valid = prove_zk_compliance_and_dp(9, 5, 0, 1.0, 2.0, batch_id="batch-A")
    assert verify_zk_compliance_and_dp(valid)["verified"] is True
    assert oathward_verify.verify_zk_bundle_stdlib(valid)["verified"] is True

    # Cross-batch replay attack (changing batch_id without re-proving context) must fail!
    replayed = json.loads(json.dumps(valid))
    replayed["batch_id"] = "batch-B"
    assert verify_zk_compliance_and_dp(replayed)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(replayed)["verified"] is False

    # Wrong n_bits claim must fail immediately
    bad_bits = json.loads(json.dumps(valid))
    bad_bits["proofs"]["zk_k_anonymity_range"]["n_bits"] = 256
    assert verify_zk_compliance_and_dp(bad_bits)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(bad_bits)["verified"] is False

    # Infinity commitment must fail (including new C_l_min & C_fairness_delta_bps)
    for comm_key in ("C_pii_leaks", "C_l_min", "C_fairness_delta_bps"):
        inf_comm = json.loads(json.dumps(valid))
        inf_comm["commitments"][comm_key] = None
        assert verify_zk_compliance_and_dp(inf_comm)["verified"] is False
        assert oathward_verify.verify_zk_bundle_stdlib(inf_comm)["verified"] is False

    # Empty sanitized_records and invalid l/fairness bounds rejected at prove time
    with pytest.raises(ValueError):
        prove_zk_compliance_and_dp(9, 5, 0, 1.0, 2.0, sanitized_records=[])
    with pytest.raises(ValueError):
        prove_zk_compliance_and_dp(9, 5, 0, 1.0, 2.0, l_min_actual=1, l_threshold=2)
    with pytest.raises(ValueError):
        prove_zk_compliance_and_dp(9, 5, 0, 1.0, 2.0, fairness_delta=0.09, fairness_threshold=0.05)

    # Merkle position flip & truncated auth_path rejected by both verifiers
    multi = prove_zk_compliance_and_dp(
        9, 5, 0, 1.0, 2.0, sanitized_records=["rec-0", "rec-1", "rec-2", "rec-3"], sample_leaf_index=1, batch_id="b-m"
    )
    assert verify_zk_compliance_and_dp(multi)["verified"] is True
    assert oathward_verify.verify_zk_bundle_stdlib(multi)["verified"] is True

    flip_pos = json.loads(json.dumps(multi))
    flip_pos["proofs"]["merkle_inclusion_proof"]["auth_path"][0]["position"] = "right"
    assert verify_zk_compliance_and_dp(flip_pos)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(flip_pos)["verified"] is False

    trunc_path = json.loads(json.dumps(multi))
    trunc_path["proofs"]["merkle_inclusion_proof"]["auth_path"] = []
    assert verify_zk_compliance_and_dp(trunc_path)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(trunc_path)["verified"] is False

    # Full Merkle tree substitution attack without re-proving EC proofs MUST fail (Fiat-Shamir root binding!)
    forged_merkle = json.loads(json.dumps(multi))
    fake_mp = generate_merkle_inclusion_proof(["EVIL-0", "EVIL-1", "EVIL-2", "EVIL-3"], leaf_index=1, batch_id="b-m")
    forged_merkle["public_statements"]["merkle_root_sha256"] = fake_mp["merkle_root_sha256"]
    forged_merkle["commitments"]["merkle_root_sha256"] = fake_mp["merkle_root_sha256"]
    forged_merkle["proofs"]["merkle_inclusion_proof"] = fake_mp
    assert verify_zk_compliance_and_dp(forged_merkle)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(forged_merkle)["verified"] is False

    # Float rounding bypass (2.0004 > 2.0, 0.05004 > 0.05) & bool inputs MUST be rejected
    with pytest.raises(ValueError):
        prove_zk_compliance_and_dp(9, 5, 0, 2.0004, 2.0, batch_id="b-round-eps")
    with pytest.raises(ValueError):
        prove_zk_compliance_and_dp(9, 5, 0, 1.0, 2.0, fairness_delta=0.05004, fairness_threshold=0.05, batch_id="b-round-fair")
    with pytest.raises(ValueError):
        prove_zk_compliance_and_dp(True, 5, 0, 1.0, 2.0, batch_id="b-bool")  # type: ignore[arg-type]

    # Degenerate infinity zero proof and negative hex scalar MUST fail
    assert verify_zero_opening({"commitment": None, "T": None, "s": "0", "context": ""}) is False
    neg_scalar = json.loads(json.dumps(valid))
    neg_scalar["proofs"]["zk_zero_leak_schnorr"]["s"] = "-01"
    assert verify_zk_compliance_and_dp(neg_scalar)["verified"] is False
    assert oathward_verify.verify_zk_bundle_stdlib(neg_scalar)["verified"] is False


def test_prio3_flp_snip_defeats_fully_byzantine_forger():
    honest_a = prio3_client_encode("KMC_Mysuru", [12, 7, 3])
    honest_b = prio3_client_encode("KGMU_Lucknow", [8, 5, 4])
    assert prio3_verify_submission_snip(honest_a)["snip_valid"] is True
    assert prio3_verify_submission_snip(honest_b)["snip_valid"] is True

    # Fully Byzantine hospital sets poison=999999 AND manipulates h_nonzero & blinds arbitrarily!
    rogue = prio3_client_encode("Byzantine_Forger", [1, 0, 0], malicious_poison_value=999999)
    rogue.leader_h_nonzero[0] = _mod(rogue.leader_h_nonzero[0] + 1234567)
    rogue.helper_h_nonzero[-1] = _mod(rogue.helper_h_nonzero[-1] + 7654321)
    assert prio3_verify_submission_snip(rogue)["snip_valid"] is False

    # Malformed share dimension attack rejected cleanly without crash
    malformed = Prio3ClientSubmission(
        hospital_id="Malformed_Hospital",
        bits_per_bucket=8,
        n_buckets=3,
        leader_bits=[0, 1],
        helper_bits=[0, 0],
        leader_blind=(1, 2),
        helper_blind=(3, 4),
        leader_h_nonzero=[0],
        helper_h_nonzero=[0],
    )
    agg = prio3_aggregate_submissions([honest_a, honest_b, rogue, malformed])
    assert agg["poisoning_attempts_caught"] == 2
    assert agg["accepted_hospitals"] == ["KMC_Mysuru", "KGMU_Lucknow"]
    assert agg["aggregate_counts"] == [20, 12, 7]


def test_epsilon_bank_blocks_negative_nan_and_handles_concurrency():
    with EpsilonBank(":memory:") as eb:
        eb.register_cohort("C-SEC", epsilon_ceiling=1.0)
        eb.debit("C-SEC", "r1", "legit", 0.5)

        for bad in (-1.0, 0.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError):
                eb.debit("C-SEC", "attacker", "bypass", bad)

        assert eb.get_balance("C-SEC")["epsilon_spent"] == 0.5

        # Concurrent multi-threaded debit stress test
        eb.register_cohort("C-CONC", epsilon_ceiling=1.0)
        ok_cnt = 0
        lock = threading.Lock()

        def _worker(i: int) -> None:
            nonlocal ok_cnt
            try:
                eb.debit("C-CONC", f"r{i}", f"q{i}", 0.3)
                with lock:
                    ok_cnt += 1
            except PrivacyBudgetExhaustedError:
                pass

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        bal = eb.get_balance("C-CONC")
        assert ok_cnt == 3
        assert bal["epsilon_spent"] <= 1.0 + 1e-9
        assert bal["locked_out"] is True
        assert bal["chain_verified"] is True

        # ZeroExportResearcherSandbox blocks arbitrary SELECT column projection
        sb = ZeroExportResearcherSandbox(eb, "C-SEC", [{"hba1c": 7.5}] * 10)
        blocked = sb.execute_dp_query("r1", "count", raw_sql_attempt="SELECT name, phone FROM patients")
        assert blocked["allowed"] is False
        assert blocked["blocked_reason"] == "zero_export_row_exfiltration_blocked"

    # audit_k_l_t_anonymity handles all-None sensitive values without crash
    klt = audit_k_l_t_anonymity([{"age": "40-49", "dx": None}] * 6, ["age"], "dx")
    assert klt["total_records"] == 6


def test_break_glass_refuses_sealing_after_zeroization():
    bg = PQBreakGlassVault()
    bg.seal_patient_record("PSN-BEFORE", {"uhid": "KMC-1"})
    bg.zeroize_sealing_key()
    with pytest.raises(RuntimeError):
        bg.seal_patient_record("PSN-AFTER", {"uhid": "KMC-2"})
    # Previously sealed record still unlocks via 2-of-3 PQ custodians
    un = bg.unlock_single_patient("PSN-BEFORE", ["CMO", "Ethics_Board"], "Critical lab recall")
    assert un["unlocked"] is True and un["recalled_record"]["uhid"] == "KMC-1"


def test_worm_ledger_rejects_rogue_keypair_replacement():
    wl = PQWormAuditLedger()
    wl.append("EVENT_1", {"ok": True})
    wl.append("EVENT_2", {"ok": True})
    assert wl.verify_integrity()["verified"] is True

    # Attacker re-signs entry 2 with a fresh rogue ML-DSA-65 + Ed25519 keypair
    rogue = HybridSigningKeypair.generate()
    rec = wl._entries[1]["record"]
    rec["payload_summary"] = {"tampered": True}
    eh = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    wl._entries[1]["entry_hash"] = eh
    wl._entries[1]["pq_signature"] = rogue.sign_json({"entry_hash": eh, "record": rec})

    # Both PQWormAuditLedger AND standalone oathward_verify.py MUST detect rogue signer!
    assert wl.verify_integrity()["verified"] is False
    assert oathward_verify.verify_worm_entries_stdlib(wl.export_entries())["verified"] is False


def test_hitl_masking_covers_multiple_spans_and_audio_word_boundaries():
    q = HITLReviewQueue()
    try:
        txt = "Brought by Suresh Kumar and Mr. Rajesh Nair from Mysuru."
        masked, cards = _apply_hitl_masking(txt, "b-multi", q)
        assert len(cards) == 2
        assert "Suresh Kumar" not in masked and "Rajesh Nair" not in masked
    finally:
        q.close()

    wav = synthesize_test_clinical_wav(1.0, 16000)
    ares = sanitize_clinical_audio(
        wav,
        "PSN-AUD",
        transcript="Patient Name: Ram\nGive 500 milligram paracetamol.",
        word_timestamps=[{"word": "Ram", "start": 0.2, "end": 0.4}],
    )
    assert ares["bleeped_spans_count"] == 1


def test_ontology_word_boundaries_and_copilot_abac_session_isolation():
    ont = normalize_clinical_concepts("Academic outbreak study with no disease mentioned.")
    assert ont["conditions"] == []

    cp = SafeClinicalCopilotProxy()
    out1 = cp.sanitize_outbound("Patient Name: Ramesh Rao, Dengue A90", "DR-A", "PSN-1", session_id="S-ABAC")
    assert "Ramesh" not in out1["safe_outbound_prompt"]
    # Different clinician attempting to hijack session_id="S-ABAC" MUST be blocked!
    with pytest.raises(PermissionError):
        cp.sanitize_outbound("Patient Name: Sunita Devi, Malaria", "DR-B", "PSN-2", session_id="S-ABAC")

    # Trilingual Kannada labeled name rehydration works for authorized clinician
    out_kn = cp.sanitize_outbound("ರೋಗಿಯ ಹೆಸರು: ಬಸವರಾಜು ಗೌಡ\nDx: Dengue A90", "DR-KN", "PSN-KN1", session_id="S-KN")
    assert out_kn["tokens_vaulted"] == 1
    in_kn = cp.rehydrate_inbound("Plan for [[OW_PAT_1]]: hydration.", "S-KN", "DR-KN", "PSN-KN1")
    assert in_kn["authorized"] is True and "ಬಸವರಾಜು ಗೌಡ" in in_kn["response_text"]

    mcp = evaluate_clinical_mcp_gateway("PSN-1", [], [{"tool": "get_lab_trends", "arguments": {"email": "a@b.com"}}])
    assert len(mcp["mcp_tools_blocked"]) == 1


def test_watched_folder_quarantines_encrypted_and_pediatric_and_16bit_dicom(tmp_path: Path):
    inbox = tmp_path / "in"
    outbox = tmp_path / "out"
    inbox.mkdir()
    secret = b"oathward-watched-folder-32bytes!"

    # Encrypted DOCX (OLE2 header) + pediatric FHIR under research policy + clean CSV
    (inbox / "locked.docx").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    (inbox / "minor.json").write_text(
        json.dumps({"resourceType": "Patient", "id": "K1", "name": [{"text": "Aarav"}], "birthDate": "2018-04-10"}),
        encoding="utf-8",
    )
    (inbox / "labs.csv").write_text("patient_name,dx\nRamesh Rao,Dengue A90\n", encoding="utf-8")

    with WatchedFolderDaemon(inbox, outbox, secret, policy={"default_fhir_purpose": "research"}) as daemon:
        items = daemon.scan_once()
    assert len(items) == 3
    by_mod = {i["modality"]: i for i in items}
    assert by_mod["docx"]["quarantined"] is True
    assert by_mod["fhir_r4"]["quarantined"] is True
    assert by_mod["csv"]["output_file"].endswith(".csv")
    assert by_mod["csv"]["legacy_modality"] == "tabular_or_text"
    assert by_mod["csv"]["sanitizer"] == "src.sanitize.csv_tsv.sanitize_csv_tsv"

    # 16-bit hospital DICOM CXR preserves >255 dynamic range AND scrubs nested SQ PHI tags
    dcm_b = synthesize_test_dicom(modality="DX")
    ds = pydicom.dcmread(io.BytesIO(dcm_b))
    arr16 = ds.pixel_array.astype(np.uint16) * 16  # 0..4000
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelData = arr16.tobytes()
    sub_ds = Dataset()
    sub_ds.ReferringPhysicianName = "Dr. Nested Secret"
    ds.RequestAttributesSequence = Sequence([sub_ds])
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)

    res = scrub_dicom_bytes(buf.getvalue(), "PSN-16B", apply_cxr_biometric_defense=True)
    ds2 = pydicom.dcmread(io.BytesIO(res["sanitized_dicom_bytes"]))
    assert int(ds2.pixel_array.max()) > 1000
    assert "ReferringPhysicianName" not in ds2.RequestAttributesSequence[0]


def test_export_judge_bundle_endpoint_passes_standalone_verifier():
    st, data = handle_v2_get("/api/v2/governance/export-judge-bundle")
    assert st == 200 and data["ok"] is True
    bundle = data["bundle"]

    # Fail-closed check: omitting trusted_key MUST be rejected in strict v2.0
    ver_unpinned = oathward_verify.verify_judge_bundle(bundle)
    assert ver_unpinned["overall_verified"] is False
    assert ver_unpinned["checks"]["key_trust"]["verified"] is False

    # Pinned verification with strict=True MUST pass all 9 checks with zero placeholders
    ver = oathward_verify.verify_judge_bundle(
        bundle, trusted_key=bundle["trusted_public_key"], strict=True
    )
    assert ver["overall_verified"] is True
    assert ver["trust_mode"] == "pinned_trusted_key"
    assert ver["checks_run"] == 9
    assert ver["checks"]["merkle_full_batch_binding"]["verified"] is True
    assert ver["checks"]["placeholder_sanity"]["verified"] is True

    # Replacing ANY unchecked sample record in sanitized_samples MUST break full-batch Merkle verification!
    swapped = json.loads(json.dumps(bundle))
    swapped["sanitized_samples"][1] = "FORGED RECORD NOT COMMITTED IN MERKLE ROOT"
    swapped_ver = oathward_verify.verify_judge_bundle(
        swapped, trusted_key=swapped["trusted_public_key"], strict=True
    )
    assert swapped_ver["overall_verified"] is False
    assert swapped_ver["checks"]["merkle_full_batch_binding"]["verified"] is False

    # Invalid ZK prove request returns clean 400 (not unhandled 500)
    st_bad, err_bad = handle_v2_post("/api/v2/governance/zk-prove", {"k_min_actual": 2, "k_threshold": 5}, {})
    assert st_bad == 400 and err_bad["ok"] is False


def test_epsilon_bank_multiprocess_concurrency_preserves_hash_chain(tmp_path: Path):
    import subprocess
    import sys

    db_file = tmp_path / "mp_race_epsilon.sqlite"
    init_bank = EpsilonBank(db_file)
    init_bank.register_cohort("MP-RACE-1", epsilon_ceiling=1.0)
    init_bank.close()

    worker_code = (
        "import json, sys; "
        "from src.privacy_engine.formal_privacy import EpsilonBank, PrivacyBudgetExhaustedError; "
        "b = EpsilonBank(sys.argv[1]); ok = 0; lock = 0; errs = []; "
        "\nfor i in range(6):\n"
        "  try:\n"
        "    b.debit('MP-RACE-1', f'p{sys.argv[2]}', f'q{i}', 0.3)\n"
        "    ok += 1\n"
        "  except PrivacyBudgetExhaustedError:\n"
        "    lock += 1\n"
        "  except Exception as e:\n"
        "    errs.append(f'{type(e).__name__}: {e}')\n"
        "b.close(); print(json.dumps({'ok': ok, 'lock': lock, 'errs': errs}))"
    )
    repo_root = Path(__file__).resolve().parent.parent
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(db_file), str(p)],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for p in range(6)
    ]
    total_ok = 0
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, f"Worker crashed: {err}"
        res = json.loads(out)
        assert res["errs"] == [], f"Unexpected SQLite errors: {res['errs']}"
        total_ok += res["ok"]

    assert total_ok == 3
    check_bank = EpsilonBank(db_file)
    try:
        bal = check_bank.get_balance("MP-RACE-1")
        assert bal["epsilon_spent"] <= 1.0 + 1e-9
        assert bal["locked_out"] is True
        assert bal["chain_verified"] is True
    finally:
        check_bank.close()


def test_dp_mechanisms_csprng_defaults_validation_and_zero_budget_drain(tmp_path: Path, monkeypatch):
    import inspect
    from src import api_v2
    from src.clinical_ai.federated_trials import match_federated_clinical_trial
    from src.clinical_ai.synthetic_twin import generate_dp_synthetic_twin
    from src.surveillance.aberration import run_dp_ears_c1_c2_c3
    from src.surveillance.amr_pvpi import run_federated_amr_radar

    # 1. All 5 production DP mechanisms MUST default to seed=None (CSPRNG, never hardcoded seed)
    for fn in (
        ZeroExportResearcherSandbox.execute_dp_query,
        match_federated_clinical_trial,
        generate_dp_synthetic_twin,
        run_dp_ears_c1_c2_c3,
        run_federated_amr_radar,
    ):
        assert inspect.signature(fn).parameters["seed"].default is None, f"{fn.__qualname__} must default to CSPRNG seed=None"

    # 2. Rejected / malformed sandbox queries MUST NOT drain or DoS-lock EpsilonBank
    eb = EpsilonBank(":memory:")
    try:
        with pytest.raises(ValueError):
            eb.register_cohort("C-BOOL", epsilon_ceiling=True)  # type: ignore[arg-type]
        eb.register_cohort("C-NODRAIN", epsilon_ceiling=1.0)
        sb = ZeroExportResearcherSandbox(eb, "C-NODRAIN", [{"district": "Mysuru", "hba1c": 7.8}] * 20)

        bad_q = sb.execute_dp_query("r1", "median", epsilon=0.6)
        assert bad_q["allowed"] is False and bad_q["epsilon_debited"] == 0.0
        bad_g = sb.execute_dp_query("r1", "group_count", group_by=None, epsilon=0.6)
        assert bad_g["allowed"] is False and bad_g["epsilon_debited"] == 0.0
        for bad_bounds in ((20.0, 0.0), (10.0, 10.0), (float("nan"), 10.0), (0.0, float("inf"))):
            with pytest.raises(ValueError):
                sb.execute_dp_query("r1", "mean", epsilon=0.6, clip_bounds=bad_bounds)

        bal = eb.get_balance("C-NODRAIN")
        assert bal["epsilon_spent"] == 0.0 and bal["locked_out"] is False
    finally:
        eb.close()

    # 3. Unseeded CSPRNG draws produce fresh non-constant DP noise while explicit seeds stay reproducible
    cohorts = {"H1": [{"icd10": "E11.9", "age_band": "45-49", "hba1c": 8.5, "creatinine": 1.0}] * 25}
    trial_draws = [
        match_federated_clinical_trial(cohorts, {"inclusion_icd10": ["E11.9"]}, dp_epsilon=0.25)["total_dp_eligible_patients"]
        for _ in range(8)
    ]
    assert len(set(trial_draws)) >= 2
    assert (
        match_federated_clinical_trial(cohorts, {"inclusion_icd10": ["E11.9"]}, dp_epsilon=1.0, seed=42)["total_dp_eligible_patients"]
        == match_federated_clinical_trial(cohorts, {"inclusion_icd10": ["E11.9"]}, dp_epsilon=1.0, seed=42)["total_dp_eligible_patients"]
    )

    X = np.tile([7.5, 180.0, 1.0], (40, 1)) + np.linspace(0.0, 2.0, 40)[:, None]
    s1, _ = generate_dp_synthetic_twin(X, epsilon=1.5)
    s2, _ = generate_dp_synthetic_twin(X, epsilon=1.5)
    assert not np.array_equal(s1, s2)
    sd1, _ = generate_dp_synthetic_twin(X, epsilon=1.5, seed=42)
    sd2, _ = generate_dp_synthetic_twin(X, epsilon=1.5, seed=42)
    assert np.array_equal(sd1, sd2)

    daily = [5.0] * 15 + [30.0, 35.0, 40.0]
    e1 = run_dp_ears_c1_c2_c3(daily, dp_epsilon=1.0)["c1_series"]
    e2 = run_dp_ears_c1_c2_c3(daily, dp_epsilon=1.0)["c1_series"]
    assert e1 != e2
    assert run_dp_ears_c1_c2_c3(daily, dp_epsilon=1.0, seed=42)["c1_series"] == run_dp_ears_c1_c2_c3(daily, dp_epsilon=1.0, seed=42)["c1_series"]

    amr_in = {"H1": [{"pathogen": "K.pneumoniae", "antibiotic": "Meropenem", "resistant_isolates": 28, "tested_isolates": 50}]}
    amr_draws = [run_federated_amr_radar(amr_in, dp_epsilon=0.5)["antibiogram_summary"][0]["resistance_rate_pct"] for _ in range(8)]
    assert len(set(amr_draws)) >= 2
    assert run_federated_amr_radar(amr_in, dp_epsilon=1.0, seed=42) == run_federated_amr_radar(amr_in, dp_epsilon=1.0, seed=42)

    # 4. Invalid epsilon (negative, 0, NaN, Inf, bool) rejected cleanly with ValueError & HTTP 400
    for bad_eps in (-1.0, 0.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            match_federated_clinical_trial(cohorts, {"inclusion_icd10": ["E11.9"]}, dp_epsilon=bad_eps)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            generate_dp_synthetic_twin(X, epsilon=bad_eps)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            run_dp_ears_c1_c2_c3(daily, dp_epsilon=bad_eps)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            run_federated_amr_radar(amr_in, dp_epsilon=bad_eps)  # type: ignore[arg-type]

    test_bank = EpsilonBank(tmp_path / "dp_http_guard.sqlite")
    monkeypatch.setattr(api_v2, "_GLOBAL_EPSILON_BANK", test_bank)
    try:
        for ep, body in (
            ("/api/v2/ai-pipeline/evaluate", {"dp_epsilon": -1.0}),
            ("/api/v2/ai-pipeline/evaluate", {"dp_epsilon": True}),
            ("/api/v2/trials/match", {"dp_epsilon": -1.0}),
            ("/api/v2/trials/match", {"dp_epsilon": True}),
            ("/api/v2/surveillance/federated-run", {"dp_epsilon": -1.0}),
            ("/api/v2/surveillance/amr-pvpi", {"dp_epsilon": -1.0}),
            ("/api/v2/surveillance/amr-pvpi", {"dp_epsilon": True}),
            ("/api/v2/privacy/sandbox", {"cohort_id": "HTTP-BAD", "query_type": "mean", "clip_bounds": [20.0, 0.0]}),
            ("/api/v2/privacy/sandbox", {"cohort_id": "HTTP-BAD", "query_type": "count", "epsilon": True}),
        ):
            st, res = handle_v2_post(ep, body, {})
            assert st == 400 and res["ok"] is False, f"{ep} with {body} expected 400, got {st}: {res}"
        # Confirm HTTP-BAD was never debited
        assert test_bank.get_balance("HTTP-BAD")["exists"] is False
    finally:
        test_bank.close()
