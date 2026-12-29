"""Sprint 1 comprehensive tests: TaintedPHI, AirGap, Canary Dual-Clock Breach,
DPDP Section 9 Pediatric Gate, deep EN/HI/KN sanitization, 3-way cross-script linkage,
SORV/HIPS-v2 surrogates, fail-closed HITL queue, and /api/v2/* endpoints.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import logging
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import api_server
from main import run_pipeline
from src.indic.hitl_queue import HITLReviewQueue
from src.indic.ner_onnx import IndicNEREngine
from src.indic.surrogate import SORVSurrogateEngine, infer_primary_script
from src.indic.trilingual import detect_languages, link_trilingual_identities, normalize_indic_dates
from src.security.airgap import AirGapSocketGuard, AirGapViolation, is_loopback_host, run_airgap_self_check
from src.security.canary import CanaryBreachDetected, CanaryCircuitBreaker
from src.security.pediatric_gate import (
    evaluate_pediatric_gate,
    mint_parental_consent_token,
    verify_parental_consent_token,
)
from src.security.taint import (
    PHIExfiltrationViolation,
    SanitizerGate,
    TaintedPHI,
    TaintedPHILogFilter,
    ZeroizedArena,
    is_tainted,
    safe_json_dumps,
    safe_write_text,
    zeroize_bytearray,
)
from src.textnorm import fold_digits
from src.translit import full_names_match, has_kannada, phonetic_key, transliterate_to_latin


def test_tainted_phi_blocks_all_direct_sinks_and_releases_via_gate(tmp_path: Path) -> None:
    raw = "Patient: Raghavendra Rao, Aadhaar 2345 6789 0123"
    t = TaintedPHI(raw, source_id="unit-1", classification="PHI")
    assert is_tainted(t) is True
    assert is_tainted({"nested": [t]}) is True

    with pytest.raises(PHIExfiltrationViolation):
        _ = str(t)
    with pytest.raises(PHIExfiltrationViolation):
        _ = repr(t)
    with pytest.raises(PHIExfiltrationViolation):
        _ = f"{t}"
    with pytest.raises(PHIExfiltrationViolation):
        _ = bytes(t)
    with pytest.raises(PHIExfiltrationViolation):
        safe_json_dumps({"data": t})
    with pytest.raises(PHIExfiltrationViolation):
        safe_write_text(tmp_path / "leak.txt", t)

    flt = TaintedPHILogFilter()
    rec = logging.LogRecord("ow", logging.INFO, __file__, 1, "msg %s", (t,), None)
    with pytest.raises(PHIExfiltrationViolation):
        flt.filter(rec)

    gate = SanitizerGate()
    with pytest.raises(PHIExfiltrationViolation):
        gate.release(t, lambda s: s, gate_token=b"\x00" * 32)

    rel = gate.release(t, lambda s: s.replace("Raghavendra Rao", "[PERSON]").replace("2345 6789 0123", "[AADHAAR]"))
    assert "Raghavendra" not in rel.value
    assert "[PERSON]" in rel.value
    assert len(rel.gate_digest) == 64
    assert is_tainted(rel.value) is False

    # Memory zeroization verification
    buf = bytearray(b"SUPER_SENSITIVE_PATIENT_SECRET_BYTES")
    zeroize_bytearray(buf)
    assert all(b == 0 for b in buf)

    with ZeroizedArena() as arena:
        a = arena.alloc(b"ephemeral-phi-1")
        b = arena.alloc(b"ephemeral-phi-2")
        assert a == b"ephemeral-phi-1"
    assert all(x == 0 for x in a) and all(x == 0 for x in b)


def test_airgap_socket_guard_and_self_check() -> None:
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("198.51.100.1") is False

    with AirGapSocketGuard(allow_loopback=True) as guard:
        with pytest.raises(AirGapViolation):
            socket.create_connection(("198.51.100.1", 443), timeout=0.1)
        with pytest.raises(AirGapViolation):
            socket.getaddrinfo("example.invalid", 443)
        assert len(guard.blocked_attempts) == 2

    res = run_airgap_self_check()
    assert res["airgap_verified"] is True
    assert res["outbound_tcp_blocked"] is True
    assert res["outbound_dns_blocked"] is True
    assert res["loopback_allowed"] is True


def test_canary_circuit_breaker_and_dual_clock_breach_packets() -> None:
    breaker = CanaryCircuitBreaker()
    secret = b"oathward-canary-unit-secret"
    canary = breaker.mint_canary(secret, "batch-42")
    assert canary.token.startswith("OW-CANARY-")

    ok = breaker.verify_output_clean("All clean clinical notes: Dengue A90.", canary)
    assert ok["canary_verified_clean"] is True
    assert ok["canary_leaks"] == 0

    b64_tok = base64.b64encode(canary.token.encode("utf-8")).decode("ascii")
    for leak_payload in (
        f"leak raw {canary.token}",
        f"leak rev {canary.token[::-1]}",
        f"leak b64 {b64_tok}",
    ):
        with pytest.raises(CanaryBreachDetected) as exc_info:
            breaker.verify_output_clean(leak_payload, canary, batch_id="batch-42", affected_files_count=3)
        pkts = exc_info.value.breach_packets
        # Raw canary token must NEVER appear inside breach notification packets
        serialized = json.dumps(pkts)
        assert canary.token not in serialized
        assert pkts["zero_phi_verified"] is True

        ci = pkts["cert_in_6h_packet"]
        dp = pkts["dpdp_rule7_72h_packet"]
        assert ci["sla_hours"] == 6
        assert ci["cert_in_min_retention_days"] == 180
        assert ci["dpdp_min_retention_days"] == 365
        assert ci["log_retention_days"] == 365
        assert ci["consent_manager_audit_retention_days"] == 2555
        assert ci["legal_gazette_ref"] == "G.S.R. 846(E)"
        assert ci["log_residency"] == "IN"
        t_det = dt.datetime.fromisoformat(ci["detected_at_ist"])
        t_ci = dt.datetime.fromisoformat(ci["reporting_deadline_ist"])
        t_dp = dt.datetime.fromisoformat(dp["dpbi_reporting_deadline_ist"])
        assert (t_ci - t_det) == dt.timedelta(hours=6)
        assert (t_dp - t_det) == dt.timedelta(hours=72)
        assert set(dp["trilingual_notice_templates"].keys()) == {"en", "hi", "kn"}


def test_dpdp_section9_pediatric_smart_gate() -> None:
    key = b"pediatric-gate-signing-key-32b!!"
    now = dt.datetime(2026, 12, 27, 12, 0, tzinfo=dt.timezone.utc)

    # Adult always allowed for research
    r_adult = evaluate_pediatric_gate(34, None, "research", "PSN-ADULT1", key, now_utc=now)
    assert r_adult["allowed"] is True and r_adult["is_minor"] is False

    # Minor allowed for clinical care under Rule 12 / Fourth Schedule (no AI export!)
    r_clin = evaluate_pediatric_gate(10, None, "clinical_care", "PSN-CHILD1", key, now_utc=now)
    assert r_clin["allowed"] is True
    assert r_clin["is_minor"] is True
    assert r_clin["ai_export_permitted"] is False
    assert r_clin["behavioral_tracking_prohibited"] is True
    assert "Fourth Schedule" in r_clin["legal_basis"]

    # Minor HARD-BLOCKED for AI training without Rule 10 token
    r_blk = evaluate_pediatric_gate(12, None, "ai_training", "PSN-CHILD1", key, now_utc=now)
    assert r_blk["allowed"] is False and r_blk["action"] == "HARD_BLOCK"

    # Valid Rule 10 token unlocks AI training for bound child PSN & purpose
    tok = mint_parental_consent_token(
        key, "PSN-CHILD1", "sha256-guardian-abc", "ai_training", "2027-12-27T12:00:00Z"
    )
    ok_v, msg_v = verify_parental_consent_token(key, tok, "PSN-CHILD1", "ai_training", now_utc=now)
    assert ok_v is True and msg_v == "valid"

    r_ok = evaluate_pediatric_gate(12, None, "ai_training", "PSN-CHILD1", key, parental_consent_token=tok, now_utc=now)
    assert r_ok["allowed"] is True and r_ok["action"] == "ALLOW_WITH_RULE10_CONSENT"

    # Tampered signature, wrong PSN, wrong purpose, and expired token rejected
    bad_tok = dict(tok, guardian_id_hash="tampered")
    assert verify_parental_consent_token(key, bad_tok, "PSN-CHILD1", "ai_training", now_utc=now)[0] is False
    assert verify_parental_consent_token(key, tok, "PSN-OTHER", "ai_training", now_utc=now)[0] is False
    assert verify_parental_consent_token(key, tok, "PSN-CHILD1", "commercial", now_utc=now)[0] is False
    exp_tok = mint_parental_consent_token(
        key, "PSN-CHILD1", "sha256-guardian-abc", "ai_training", "2025-01-01T00:00:00Z"
    )
    assert verify_parental_consent_token(key, exp_tok, "PSN-CHILD1", "ai_training", now_utc=now)[1] == "token_expired"


def test_trilingual_kannada_digits_translit_and_pipeline(tmp_path: Path, monkeypatch) -> None:
    assert fold_digits("೯೮೭೬೫೪೩೨೧೦") == "9876543210"
    assert has_kannada("ಬಸವರಾಜು ಗೌಡ") is True
    assert transliterate_to_latin("ಬಸವರಾಜು ಗೌಡ") != "ಬಸವರಾಜು ಗೌಡ"
    assert phonetic_key("Basavaraj") == phonetic_key("बसवराज") == phonetic_key("ಬಸವರಾಜು")
    assert full_names_match("Basavaraj Gowda", "बसवराज गौड़ा") is True
    assert full_names_match("Basavaraj Gowda", "ಬಸವರಾಜು ಗೌಡ") is True
    assert full_names_match("ಬಸವರಾಜು ಗೌಡ", "बसवराज गौड़ा") is True

    norm_d = normalize_indic_dates("ದಿನಾಂಕ: ೧೫ ಆಗಸ್ಟ್ ೨೦೨೬")
    assert "15" in norm_d and "August" in norm_d and "2026" in norm_d

    lang_info = detect_languages("ರೋಗಿಯ ಹೆಸರು: ಬಸವರಾಜು ಗೌಡ, age 45, bukhar x 3 days")
    assert set(lang_info["languages"]) == {"en", "hi", "kn"}
    assert lang_info["is_code_mixed"] is True

    # End-to-end pipeline across EN + HI + KN files with cross-script linkage and clinical probe preservation
    monkeypatch.setenv("RAKSHA_SECRET", "trilingual-unit-secret-1")
    inp = tmp_path / "inp"
    out = tmp_path / "out"
    inp.mkdir()

    (inp / "en_reg.csv").write_text(
        "uhid,patient_name,sex,dob,phone,district,diagnosis\n"
        "KMC-26-71001,Basavaraj Gowda,M,1980-04-10,9845012345,Mysuru,Dengue fever (A90)\n"
        "KMC-26-71002,Suresh Gowda,M,1980-04-10,9845099999,Mysuru,Typhoid (A01.0)\n",
        encoding="utf-8",
    )
    (inp / "hi_note.txt").write_text(
        "मरीज का नाम: बसवराज गौड़ा\nआयु: 46 वर्ष / पुरुष\nमोबाइल: 9845012345\n"
        "डॉ. महेश वर्मा ने सलाह दी: Tab Paracetamol 500 mg OD. आशा कार्यकर्ता द्वारा रेफर।\n",
        encoding="utf-8",
    )
    (inp / "kn_note.txt").write_text(
        "ರೋಗಿಯ ಹೆಸರು: ಬಸವರಾಜು ಗೌಡ\nವಯಸ್ಸು: ೪೬ ವರ್ಷ / ಪುರುಷ\nಮೊಬೈಲ್: ೯೮೪೫೦೧೨೩೪೫\n"
        "ಗ್ರಾಮ: ಕೆಆರ್‌ನಗರ\nಪಿನ್ ಕೋಡ್: ೫೭೧೬೦೨\n"
        "ಡಾ. ರಮೇಶ್ ಭಟ್ ಪರೀಕ್ಷಿಸಿದರು. ಆಶಾ ಕಾರ್ಯಕರ್ತೆ ಕಳುಹಿಸಿದರು. BP 120/80. Dengue (A90).\n",
        encoding="utf-8",
    )

    assert run_pipeline(inp, out) == 0
    kn_out = (out / "sanitized" / "kn_note.txt").read_text(encoding="utf-8")
    hi_out = (out / "sanitized" / "hi_note.txt").read_text(encoding="utf-8")
    assert "ಬಸವರಾಜು" not in kn_out and "ಗೌಡ" not in kn_out
    assert "೯೮೪೫೦೧೨೩೪೫" not in kn_out and "೫೭೧೬೦೨" not in kn_out
    assert "ಡಾ. ರಮೇಶ್ ಭಟ್" in kn_out
    assert "ಆಶಾ ಕಾರ್ಯಕರ್ತೆ" in kn_out
    assert "A90" in kn_out and "120/80" in kn_out

    assert "बसवराज" not in hi_out and "गौड़ा" not in hi_out
    assert "डॉ. महेश वर्मा" in hi_out
    assert "आशा कार्यकर्ता" in hi_out
    assert "Paracetamol 500 mg OD" in hi_out

    # 3-way linkage API helper test: EN + HI + KN unify, twin/different given name NOT merged!
    linked = link_trilingual_identities([
        {"name": "Basavaraj Gowda", "sex": "M", "dob": "1980-04-10", "district": "Mysuru", "mrn": "BLR-10001"},
        {"name": "बसवराज गौड़ा", "sex": "M", "dob": "1980-04-10", "district": "Mysuru"},
        {"name": "ಬಸವರಾಜು ಗೌಡ", "sex": "M", "dob": "1980-04-10", "district": "Mysuru"},
        {"name": "Suresh Gowda", "sex": "M", "dob": "1980-04-10", "district": "Mysuru", "mrn": "BLR-10002"},
    ])
    assert linked["linked_clusters"] == 2
    assert linked["cross_script_clusters"] == 1
    sizes = sorted(len(c["record_indices"]) for c in linked["clusters"])
    assert sizes == [1, 3]


def test_sorv_surrogate_and_hitl_queue() -> None:
    s1 = SORVSurrogateEngine(b"secret-alpha")
    s2 = SORVSurrogateEngine(b"secret-beta")

    redacted = "Patient: [PERSON], Phone: [PHONE], ID: [ID], Village: [VILLAGE]"
    out_kn, map_kn = s1.replace_placeholders(redacted, "PSN-1", primary_script="kn")
    assert "[PERSON]" not in out_kn and "[PHONE]" not in out_kn
    assert has_kannada(out_kn) is True
    assert len(map_kn) == 4

    out_kn_repeat, _ = s1.replace_placeholders(redacted, "PSN-1", primary_script="kn")
    assert out_kn == out_kn_repeat

    out_kn_alt, _ = s2.replace_placeholders(redacted, "PSN-1", primary_script="kn")
    assert out_kn != out_kn_alt
    assert infer_primary_script("ರೋಗಿ") == "kn"
    assert infer_primary_script("मरीज") == "hi"
    assert infer_primary_script("patient") == "en"

    ner = IndicNEREngine()
    spans = ner.detect_spans("Mr. Kiran Hegde presented with cough. IPS officer posted in Mysuru was treated.")
    assert len(spans) >= 1

    q = HITLReviewQueue()
    try:
        card = q.enqueue("b1", "PERSON", 0.72, "kn", "Kiran Hegde", "Patient Kiran Hegde presented")
        assert "Kiran Hegde" not in card.masked_excerpt
        assert len(q.list_pending("b1")) == 1
        resolved = q.resolve(card.review_id, "approve_mask", reviewer_role="DPO", note="Confirmed PII")
        assert resolved is not None and resolved["status"] == "approved_mask"
        assert len(q.list_pending("b1")) == 0
    finally:
        q.close()


def _http_req(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_api_v2_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAKSHA_SECRET", "oathward-api-v2-unit-secret")
    monkeypatch.setattr(api_server, "RUNS_DIR", tmp_path / "runs")
    srv = api_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        code, health = _http_req(f"{base}/api/v2/health")
        assert code == 200 and health["api_version"] == "2.0"
        assert health["supported_languages"] == ["en", "hi", "kn"]

        # Air-gap live check
        code, ag = _http_req(f"{base}/api/v2/security/airgap-check", "POST", {})
        assert code == 200 and ag["airgap_verified"] is True

        # Canary drill emitting CERT-In 6h + DPDP Rule 7 72h packets
        code, cd = _http_req(f"{base}/api/v2/security/canary-test", "POST", {"batch_id": "drill-1"})
        assert code == 200 and cd["release_status"] == "HARD_ABORTED"
        assert cd["breach_packets"]["cert_in_6h_packet"]["sla_hours"] == 6
        assert cd["breach_packets"]["dpdp_rule7_72h_packet"]["sla_hours"] == 72

        # Pediatric gate hard-blocks AI training for minor without Rule 10 token
        code, blk = _http_req(
            f"{base}/api/v2/sanitize/trilingual",
            "POST",
            {"text": "Patient: Aarav Rao\nDx: Asthma J45.9", "age": 11, "purpose": "ai_training"},
        )
        assert code == 403 and blk["blocked_by"] == "pediatric_section9_gate"

        # Same minor allowed for clinical care (Fourth Schedule)
        code, ok_clin = _http_req(
            f"{base}/api/v2/sanitize/trilingual",
            "POST",
            {"text": "Patient: Aarav Rao\nDx: Asthma J45.9", "age": 11, "purpose": "clinical_care"},
        )
        assert code == 200 and ok_clin["pediatric_gate"]["action"] == "ALLOW_CLINICAL_ONLY"
        assert "Aarav Rao" not in ok_clin["sanitized_text"] and "J45.9" in ok_clin["sanitized_text"]

        # Kannada surrogate mode
        code, sur = _http_req(
            f"{base}/api/v2/sanitize/trilingual",
            "POST",
            {
                "text": "ರೋಗಿಯ ಹೆಸರು: ವಿನಯ್ ಕುಮಾರ್\nಮೊಬೈಲ್: ೯೮೪೫೦೧೧೨೨೩\nDx: Dengue A90",
                "mode": "surrogate",
                "purpose": "research",
            },
        )
        assert code == 200 and sur["mode"] == "surrogate"
        assert "ವಿನಯ್" not in sur["sanitized_text"] and "A90" in sur["sanitized_text"]
        assert sur["canary_status"]["canary_verified_clean"] is True
        assert has_kannada(sur["sanitized_text"]) is True

        # 3-way linkage endpoint
        code, lk = _http_req(
            f"{base}/api/v2/linkage/trilingual",
            "POST",
            {
                "records": [
                    {"name": "Basavaraj Gowda", "sex": "M", "dob": "1980-04-10", "mrn": "MYS-10001"},
                    {"name": "बसवराज गौड़ा", "sex": "M", "dob": "1980-04-10"},
                    {"name": "ಬಸವರಾಜು ಗೌಡ", "sex": "M", "dob": "1980-04-10"},
                ]
            },
        )
        assert code == 200 and lk["linked_clusters"] == 1 and lk["cross_script_clusters"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
