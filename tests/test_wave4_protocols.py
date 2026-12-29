"""Wave 4 Protocol Hardening & Verification Suite (F34-F39).

Covers:
  - F34: `src/protocols/abdm_fhir_proxy.py` (no hardcoded secrets, SSRF allowlist, GET/PUT/POST relay,
         Bearer forwarding, redirect blocking, TLS context, contained[]/RelatedPerson scrub, FHIR delegation)
  - F35: `src/protocols/hl7_mllp.py` (GT1/ORC/TXA/PD1/AL1/DG1/MRG, Unicode EN/HI/KN names, HH:MM:SS coarsening,
         custom HL7 v2.5.1 delimiters & escaping, max_frame_bytes, idle_timeout_s, live TCP loopback)
  - F36: `src/protocols/orthanc_dicom.py` (strict CR/DX/XR CXR gating — never CT/MR/US, PDU_ASSOC_RJ,
         PDV stripping, C-ECHO/C-STORE, Presentation Context negotiation, pynetdicom DIMSE loopback)
  - F37: `src/protocols/watched_folder.py` (structured CSV/TSV/NDJSON/JSONL/JSON/FHIR routing, recursive scan,
         PyAV audio formats, atomic writes, SQLite WAL seen_hashes, dead-letter queue, active AirGapSocketGuard,
         cross-file Pass-1/Pass-2 cohort linkage, PQ-signed batch manifest)
  - F38: `src/protocols/iomt_defense.py` (safe JSON/UTF-8 escape decoder, OATHWARD_ALLOWED_AE_TITLES,
         SQLite WAL persistence, TTL expiration, alert deduplication)
  - F39: `src/protocols/nhcx_shield.py` (unbundled_hits positive_items symmetry, 3-month rolling window,
         SQLite WAL OPRF persistence, 50+ HBP-2022 packages, rural district coarsening, PreAuthBundle validation)
"""
from __future__ import annotations

import ast
import io
import json
import math
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import pytest

from src.governance.pq_crypto import verify_hybrid_json_signature
from src.multimodal.medical_imaging import synthesize_test_dicom
from src.protocols import abdm_fhir_proxy, hl7_mllp, iomt_defense, nhcx_shield, orthanc_dicom, watched_folder
from src.protocols.abdm_fhir_proxy import (
    ABDMFHIRProxyServer,
    SSRFBlockedError,
    _build_ssl_context,
    sanitize_fhir_r4_payload,
    validate_upstream_url,
)
from src.protocols.hl7_mllp import HL7MLLPServer, MLLP_START, sanitize_hl7_v2_message, send_mllp_message
from src.protocols.iomt_defense import IoMTIntrusionGuard, _safe_decode_escapes
from src.protocols.nhcx_shield import (
    DEFAULT_STG_SCHEDULE,
    adjudicate_nhcx_claim_shield,
    validate_preauth_bundle,
)
from src.protocols.orthanc_dicom import (
    DICOMCStoreServer,
    EXPLICIT_VR_LE_UID,
    PDU_ASSOC_RJ,
    PDU_ASSOC_RQ,
    _build_assoc_rq_body,
    _pack_pdu,
    _recv_exact,
    handle_orthanc_webhook,
    send_dicom_cecho,
    send_dicom_cstore,
)
from src.protocols.watched_folder import WatchedFolderDaemon, _airgap_guard_context, run_usb_kiosk_batch
from src.security.airgap import AirGapViolation

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_req(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/fhir+json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def _synth_pyav_audio(fmt: str) -> bytes:
    """Synthesize a short clean mono audio clip in any PyAV-supported format (mp3/flac/ogg/wav)."""
    import av

    sr = 16000
    duration = 0.25
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    wave = (0.3 * np.sin(2 * math.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    codec_map = {
        "mp3": ("mp3", "libmp3lame", 16000),
        "flac": ("flac", "flac", 16000),
        "ogg": ("ogg", "libopus", 16000),
        "m4a": ("ipod", "aac", 16000),
        "wav": ("wav", "pcm_s16le", 16000),
    }
    mux_fmt, codec_name, enc_sr = codec_map[fmt]
    with av.open(buf, mode="w", format=mux_fmt) as container:
        stream = container.add_stream(codec_name, rate=enc_sr, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            wave.reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate = enc_sr
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# F34: ABDM FHIR R4 Reverse Proxy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "ftp://example.com/fhir",
        "javascript:alert(1)",
        "http://user:pass@fhir.example.com/r4",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.0.10/fhir",
        "http://100.100.100.200/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[::ffff:169.254.169.254]/",
        "http://2852039166/latest/meta-data/",
        "http://0xa9fea9fe/",
        "http://0.0.0.0:8080/",
        "http://10.0.0.5/fhir",
        "http://192.168.1.20/fhir",
        "http://172.16.0.9/fhir",
        "http://127.0.0.1:8042/fhir",
        "http://localhost:8042/fhir",
    ],
)
def test_f34_ssrf_blocks_adversarial_urls(bad_url: str) -> None:
    with pytest.raises(SSRFBlockedError):
        validate_upstream_url(bad_url, allow_private_targets=False, resolve_dns=False)


def test_f34_ssrf_allowlist_and_secret_derivation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Metadata stays blocked even if allowlisted!
    with pytest.raises(SSRFBlockedError):
        validate_upstream_url(
            "http://169.254.169.254/latest",
            allow_private_targets=True,
            allowed_hosts={"169.254.169.254"},
            resolve_dns=False,
        )
    # Explicit private target works when allow_private_targets=True or allowlisted
    assert validate_upstream_url("http://127.0.0.1:8042/fhir", allow_private_targets=True, resolve_dns=False)
    assert validate_upstream_url(
        "http://orthanc.local:8042/fhir",
        allowed_hosts={"orthanc.local"},
        resolve_dns=False,
    )
    with pytest.raises(SSRFBlockedError):
        validate_upstream_url(
            "https://evil.example.org/fhir",
            allowed_hosts={"orthanc.local"},
            resolve_dns=False,
        )

    # Secret derivation from OATHWARD_MASTER_KEY is deterministic; no hardcoded literals
    monkeypatch.setenv("OATHWARD_MASTER_KEY", "wave4-master-key-test-value-1234")
    s1 = abdm_fhir_proxy._resolve_secret()
    s2 = abdm_fhir_proxy._resolve_secret()
    assert s1 == s2 and len(s1) == 32
    monkeypatch.delenv("OATHWARD_MASTER_KEY", raising=False)
    monkeypatch.delenv("RAKSHA_SECRET", raising=False)
    r1 = abdm_fhir_proxy._resolve_secret()
    r2 = abdm_fhir_proxy._resolve_secret()
    assert r1 != r2 and len(r1) == 32
    assert _build_ssl_context() is None


def test_f34_get_put_post_relay_bearer_and_contained_relatedperson() -> None:
    seen: list[dict[str, Any]] = []

    class _Upstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            seen.append({"method": "GET", "auth": self.headers.get("Authorization"), "path": self.path})
            if self.path.startswith("/redirect"):
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
                return
            body = {
                "resourceType": "Patient",
                "id": "up-pat-1",
                "name": [{"text": "Deepak Hegde"}],
                "telecom": [{"system": "phone", "value": "9845011223"}],
                "contained": [
                    {
                        "resourceType": "RelatedPerson",
                        "id": "rel1",
                        "name": [{"text": "Sunita Hegde"}],
                        "telecom": [{"value": "9845044556"}],
                        "address": [{"line": ["77 Cross Road"]}],
                    }
                ],
            }
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/fhir+json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_PUT(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            seen.append({"method": "PUT", "auth": self.headers.get("Authorization"), "body": raw})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"updated"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            seen.append({"method": "POST", "auth": self.headers.get("Authorization"), "body": raw})
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"created"}')

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    up_port = up_srv.server_address[1]
    t = threading.Thread(target=up_srv.serve_forever, daemon=True)
    t.start()

    proxy = ABDMFHIRProxyServer(
        "127.0.0.1",
        0,
        secret_key="wave4-fhir-proxy-key",
        upstream_url=f"http://127.0.0.1:{up_port}",
        allow_private_upstream=True,
    )
    proxy.start()
    base = f"http://{proxy.host}:{proxy.port}"
    try:
        # GET relays, forwards Bearer, and scrubs top-level + contained RelatedPerson
        st, got = _http_req(f"{base}/Patient/up-pat-1", "GET", headers={"Authorization": "Bearer tok-xyz-999"})
        assert st == 200 and got["bearer_forwarded"] is True and got["method"] == "GET"
        blob = json.dumps(got["sanitized_fhir"])
        for secret in ("Deepak", "Hegde", "9845011223", "Sunita", "9845044556", "77 Cross Road"):
            assert secret not in blob

        # Redirect pivot is fail-closed blocked by SSRF _NoRedirectHandler
        st_red, red_body = _http_req(f"{base}/redirect", "GET")
        assert st_red == 403 and red_body["blocked_by"] == "ssrf_allowlist_guard"

        # PUT & POST forward sanitized JSON + Bearer token
        payload = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "resource": {
                        "resourceType": "RelatedPerson",
                        "id": "rp-top",
                        "name": [{"text": "Kavya Shetty"}],
                        "telecom": [{"value": "9900112233"}],
                        "birthDate": "1978-09-01",
                        "patient": {"reference": "Patient/raw-1", "display": "Mohan Shetty"},
                    }
                },
                {
                    "resource": {
                        "resourceType": "Claim",
                        "id": "c-1",
                        "contained": [
                            {
                                "resourceType": "Patient",
                                "id": "cp-1",
                                "name": [{"text": "Mohan Shetty"}],
                                "telecom": [{"value": "9988776655"}],
                            }
                        ],
                        "patient": {"reference": "#cp-1", "display": "Mohan Shetty"},
                        "supportingInfo": [{"valueString": "Call Mohan Shetty at 9988776655"}],
                    }
                },
            ],
        }
        st_put, put_res = _http_req(f"{base}/Bundle/b1", "PUT", payload, headers={"Authorization": "Bearer put-tok"})
        assert st_put == 200 and put_res["method"] == "PUT" and put_res["bearer_forwarded"] is True
        st_post, post_res = _http_req(f"{base}/Bundle", "POST", payload, headers={"Authorization": "Bearer post-tok"})
        assert st_post == 200 and post_res["method"] == "POST" and post_res["bearer_forwarded"] is True

        for ev in seen:
            if ev["method"] in ("PUT", "POST"):
                assert "Kavya" not in ev["body"] and "Mohan" not in ev["body"]
                assert "9900112233" not in ev["body"] and "9988776655" not in ev["body"]
        assert any(ev["auth"] == "Bearer put-tok" for ev in seen)
        assert any(ev["auth"] == "Bearer post-tok" for ev in seen)
    finally:
        proxy.stop()
        up_srv.shutdown()
        up_srv.server_close()


def test_f34_direct_sanitize_contained_relatedperson() -> None:
    obj = {
        "resourceType": "Claim",
        "id": "CLM-1",
        "contained": [
            {
                "resourceType": "Patient",
                "id": "p1",
                "name": [{"text": "Radha Krishnan"}],
                "telecom": [{"value": "9444012345"}],
            },
            {
                "resourceType": "RelatedPerson",
                "id": "r1",
                "name": [{"text": "Sita Krishnan"}],
                "telecom": [{"value": "9444098765"}],
                "birthDate": "1962-11-12",
            },
        ],
        "patient": {"reference": "#p1", "display": "Radha Krishnan"},
    }
    res = sanitize_fhir_r4_payload(obj, secret_key="direct-test-key")
    assert res["allowed"] is True
    out_s = json.dumps(res["sanitized_fhir"])
    for tok in ("Radha", "Sita", "9444012345", "9444098765", "1962-11-12"):
        assert tok not in out_s


# ---------------------------------------------------------------------------
# F35: HL7 v2.5.1 MLLP Shield
# ---------------------------------------------------------------------------

def test_f35_hl7_all_segments_unicode_names_coarsen_hms_and_custom_delims() -> None:
    # 1. Standard delimiters covering GT1, ORC, TXA, PD1, AL1, DG1, MRG + HI/KN names + HH:MM:SS
    msg = (
        "MSH|^~\\&|HIS|KMC|OW|OW|20260412143752+0530||ADT^A40|CTRL77|P|2.5.1\r"
        "PID|1||MRN-77||Gowda^ಬಸವರಾಜು||19850615|M|||12 Temple St^^Mysuru^KA^570001||9845012345\r"
        "PD1|||SmallClinicXYZ|सीता शर्मा|||||||||20260412143752|SECRET-14\r"
        "NK1|1|शर्मा^सीता^अरविंद|SPO|Addr|9811199999\r"
        "GT1|1|G-9988|Reddy^Suresh|Reddy^Lata|45 Hill Rd^^Bengaluru^KA|9900112233||19790304||||234567890123|20260412112233|||EmployerCorp\r"
        "ORC|NW|PL-100|FL-200|GRP-300|||||20260412164512|||||9988776655\r"
        "TXA|1|DS|TX|20260412182344|ಬಸವರಾಜು|20260412182344|20260412182344|||||DOC-991|PDOC-992|ORD-993||note_rajesh.pdf\r"
        "AL1|1|DA|Penicillin allergy noted for ಬಸವರಾಜು|SV|Rash seen with सीता|20260412091522\r"
        "DG1|1|I10|A90^Dengue fever^I10|Dengue in Suresh Reddy and अरविंद शर्मा, phone 9900112233|20260412143752\r"
        "MRG|OLD-MRN-1|OLD-ALT-2|OLD-ACCT-3|OLD-ID-4|OLD-V5|OLD-V6|Gowda^ಬಸವರಾಜು\r"
    )
    res = sanitize_hl7_v2_message(msg, secret_key="wave4-hl7-key")
    san = res["sanitized_hl7"]
    for leaked in (
        "ಬಸವರಾಜು",
        "अरविंद",
        "सीता",
        "Suresh",
        "Lata",
        "234567890123",
        "9900112233",
        "9845012345",
        "9988776655",
        "SmallClinicXYZ",
        "EmployerCorp",
        "OLD-MRN-1",
        "OLD-ACCT-3",
        "DOC-991",
        "note_rajesh.pdf",
        "143752",
        "164512",
        "182344",
    ):
        assert leaked not in san, f"HL7 leaked {leaked!r} in {san}"
    # Preserve clinical utility
    assert "A90^Dengue fever^I10" in san
    assert "Penicillin" in san
    # Coarsened timestamps preserve hour + timezone while zeroing MMSS
    assert "140000+0530" in san
    assert "160000" in san

    # 2. Custom HL7 v2.5.1 field separator & escaping (`!` and `$~@*`, `@F@`, `@.br@`)
    custom = (
        "MSH!$~@*!HIS!KMC!OW!OW!20260412104533!!ORU$R01!C88!P!2.5.1\r"
        "PID!1!!MRN-88!!Nair$Kavitha!!19910202!F\r"
        "OBX!1!TX!NOTE!!Pt Kavitha Nair@.br@Phone@F@9845077665 Dx@S@Malaria B50.9\r"
    )
    rc = sanitize_hl7_v2_message(custom, secret_key="wave4-hl7-custom")
    assert "Kavitha" not in rc["sanitized_hl7"]
    assert "9845077665" not in rc["sanitized_hl7"]
    assert "Malaria B50.9" in rc["sanitized_hl7"]
    assert "MSA!AA!C88!" in rc["ack_hl7"]


def test_f35_mllp_server_max_frame_and_idle_timeout() -> None:
    # 1. max_frame_bytes enforcement
    srv1 = HL7MLLPServer("127.0.0.1", 0, secret_key="mllp-limit-key", max_frame_bytes=1024, idle_timeout_s=1.0)
    srv1.start()
    try:
        huge = "MSH|^~\\&|H|H|O|O|20260412||ADT^A01|M1|P|2.5.1\rOBX|1|TX|X||" + ("A" * 2048)
        ack = send_mllp_message(srv1.host, srv1.port, huge, timeout=3.0)
        assert "MSA|AR|" in ack and "max_frame_bytes" in ack
    finally:
        srv1.stop()

    # 2. idle_timeout_s enforcement on truncated frame (missing FS+CR terminator)
    srv2 = HL7MLLPServer("127.0.0.1", 0, secret_key="mllp-idle-key", idle_timeout_s=0.35)
    srv2.start()
    try:
        with socket.create_connection((srv2.host, srv2.port), timeout=3.0) as sock:
            sock.settimeout(3.0)
            sock.sendall(MLLP_START + b"MSH|^~\\&|HIS|H|O|O|20260412||ADT^A01|M2|P|2.5.1")
            resp = sock.recv(4096)
            assert b"MSA|AR|" in resp and b"idle_timeout_s" in resp
    finally:
        srv2.stop()


# ---------------------------------------------------------------------------
# F36: Orthanc / DICOM Upper-Layer + CXR Modality Gating + pynetdicom
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("modality,expect_cxr", [("DX", True), ("CR", True), ("CT", False), ("MR", False), ("US", False)])
def test_f36_cxr_biometric_strictly_gated_to_cxr_modalities(modality: str, expect_cxr: bool) -> None:
    dcm = synthesize_test_dicom(patient_name="Modality Patient", patient_id=f"MOD-{modality}", modality=modality)
    # Even when caller explicitly asks for apply_cxr_biometric_defense=True, CT/MR/US MUST NOT run it!
    res = handle_orthanc_webhook(
        dcm,
        secret_key="wave4-dicom-key",
        instance_id=f"inst-{modality}",
        apply_cxr_biometric_defense=True,
    )
    assert res["modality"] == modality
    assert res["cxr_biometric_applied"] is expect_cxr
    assert bool(res["pixel_report"].get("cxr_biometric_applied", False)) is expect_cxr


def test_f36_pure_python_dicom_cecho_cstore_and_assoc_rj() -> None:
    srv = DICOMCStoreServer("127.0.0.1", 0, secret_key="wave4-scp-key", backend="pure_python")
    srv.start()
    try:
        # C-ECHO loopback
        echo = send_dicom_cecho(srv.host, srv.port)
        assert echo["accepted"] is True and echo["echo_status"] == 0x0000 and echo["released"] is True
        assert srv.echo_count == 1

        # Presentation context rejection (unsupported abstract syntax -> A-ASSOCIATE-RJ)
        with socket.create_connection((srv.host, srv.port), timeout=5.0) as sock:
            bad_rq = _build_assoc_rq_body("TEST_SCU", "OATHWARD_SCP", [(1, "1.2.3.4.5.9999", (EXPLICIT_VR_LE_UID,))])
            sock.sendall(_pack_pdu(PDU_ASSOC_RQ, bad_rq))
            hdr = _recv_exact(sock, 6)
            ptype, _, plen = struct.unpack(">BBI", hdr)
            _ = _recv_exact(sock, plen)
            assert ptype == PDU_ASSOC_RJ

        # C-STORE PDV-framed loopback with CT (must NOT apply CXR perturbation)
        ct_dcm = synthesize_test_dicom(patient_name="CT Patient", patient_id="CT-77", modality="CT")
        st = send_dicom_cstore(srv.host, srv.port, ct_dcm)
        assert st["accepted"] is True and st["cstore_status"] == 0x0000 and st["released"] is True
        assert len(srv.received_studies) == 1
        assert srv.received_studies[0]["cxr_biometric_applied"] is False
    finally:
        srv.stop()


def test_f36_pynetdicom_dimse_cecho_and_cstore_loopback() -> None:
    srv = DICOMCStoreServer("127.0.0.1", 0, secret_key="wave4-pynet-key", backend="pynetdicom")
    srv.start()
    try:
        echo = send_dicom_cecho(srv.host, srv.port, use_pynetdicom=True)
        assert echo["accepted"] is True and echo["echo_status"] == 0x0000 and echo["released"] is True
        assert srv.echo_count == 1

        dx_dcm = synthesize_test_dicom(patient_name="DX Pynet Patient", patient_id="DX-99", modality="DX")
        tx = send_dicom_cstore(srv.host, srv.port, dx_dcm, use_pynetdicom=True)
        assert tx["accepted"] is True and tx["cstore_status"] == 0x0000 and tx["released"] is True
        assert len(srv.received_studies) == 1
        ds_out = pydicom.dcmread(io.BytesIO(srv.received_studies[0]["sanitized_dicom_bytes"]), force=True)
        assert "DX Pynet" not in str(ds_out.PatientName)
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# F37: Watched-Folder Structured Routing, Recursive Scan, PyAV, SQLite, Dead-Letter, Cohort & PQ Manifest
# ---------------------------------------------------------------------------

def test_f37_structured_routing_recursive_audio_ledger_deadletter_cohort_and_manifest(tmp_path: Path) -> None:
    secret = b"wave4-watched-folder-secret-32b!"
    inbox = tmp_path / "inbox"
    outbox = tmp_path / "outbox"
    sub = inbox / "ward_a" / "nested"
    sub.mkdir(parents=True)

    # CSV (structured!)
    (inbox / "patients.csv").write_text(
        "name,aadhaar,phone,diagnosis\n"
        "Ramesh Kumar,234567890123,9845012345,Dengue A90\n",
        encoding="utf-8",
    )
    # TSV (structured!)
    (inbox / "labs.tsv").write_text(
        "patient_name\tphone\ttest\n"
        "Geetha Rao\t9845099887\tHbA1c 7.4\n",
        encoding="utf-8",
    )
    # NDJSON / JSONL (structured!)
    (inbox / "events.ndjson").write_text(
        '{"patient_name":"Vikram Shetty","phone":"9900112233","diagnosis":"Malaria B50.9"}\n'
        'MALFORMED_NOT_JSON\n',
        encoding="utf-8",
    )
    # Non-FHIR JSON (structured!)
    (sub / "export.json").write_text(
        json.dumps({"patient_name": "Meera Nair", "phone": "9444012345", "diagnosis": "Asthma J45.9"}),
        encoding="utf-8",
    )
    # Same patient as patients.csv linked via Aadhaar across files!
    (sub / "linked_note.txt").write_text(
        "Aadhaar: 2345 6789 0123\nDx: Dengue A90 follow-up",
        encoding="utf-8",
    )
    # PyAV audio formats (.mp3, .flac, .ogg, .m4a)
    for fmt in ("mp3", "flac", "ogg", "m4a"):
        (inbox / f"clip.{fmt}").write_bytes(_synth_pyav_audio(fmt))
    # Corrupt JSON -> dead-letter queue
    (inbox / "corrupt.json").write_text("{broken json!!!", encoding="utf-8")
    # Pediatric minor blocked for research/ai_training -> dead-letter queue
    (inbox / "minor.json").write_text(
        json.dumps({"resourceType": "Patient", "id": "child-1", "name": [{"text": "Tiny Kid"}], "birthDate": "2018-04-01"}),
        encoding="utf-8",
    )

    daemon = WatchedFolderDaemon(
        inbox,
        outbox,
        secret,
        policy={"default_fhir_purpose": "ai_training", "audio_auto_transcribe": False},
    )
    try:
        items = daemon.scan_once()
        assert len(items) == 11
        by_mod = {it.get("modality"): it for it in items if not it.get("quarantined")}
        assert by_mod["csv"]["sanitizer"] == "src.sanitize.csv_tsv.sanitize_csv_tsv"
        assert by_mod["tsv"]["sanitizer"] == "src.sanitize.csv_tsv.sanitize_csv_tsv"
        assert by_mod["ndjson"]["sanitizer"] == "src.sanitize.json_tree.sanitize_ndjson_text"
        assert by_mod["json"]["sanitizer"] == "src.sanitize.json_tree.sanitize_json_doc"

        # Structured outputs preserve format and remove PII
        csv_out = (outbox / by_mod["csv"]["output_file"]).read_text(encoding="utf-8")
        assert "name,aadhaar,phone,diagnosis" in csv_out and "Ramesh Kumar" not in csv_out and "Dengue A90" in csv_out

        nd_lines = (outbox / by_mod["ndjson"]["output_file"]).read_text(encoding="utf-8").strip().splitlines()
        assert len(nd_lines) == 2
        assert "Vikram" not in nd_lines[0] and "Malaria B50.9" in nd_lines[0]
        assert json.loads(nd_lines[1])["_quarantined"] is True

        # Recursive path preserved under outbox
        assert by_mod["json"]["output_file"].startswith("ward_a/nested/")

        # Cross-file cohort linkage linked patients.csv + ward_a/nested/linked_note.txt into same PSN!
        csv_psn = by_mod["csv"]["psn"]
        note_psn = by_mod["text"]["psn"]
        assert csv_psn == note_psn
        assert daemon.last_cohort_clusters >= 1

        # PyAV audio clips decoded and emitted as .wav + .c2pa.json
        audio_items = [it for it in items if it.get("modality") == "audio"]
        assert len(audio_items) == 4
        for ai in audio_items:
            assert ai["output_file"].endswith(".wav")
            assert (outbox / ai["output_file"]).is_file()

        # Dead-letter queue captured both corrupt.json and minor.json
        quarantined = [it for it in items if it.get("quarantined")]
        assert len(quarantined) == 2
        for q in quarantined:
            assert (daemon.dead_letter_dir / q["dead_letter_file"]).is_file()

        # No leftover atomic .tmp files anywhere
        assert list(outbox.rglob("*.tmp")) == []

        # PQ-signed batch manifest verified
        manifest = json.loads((outbox / "batch_manifest.json").read_text(encoding="utf-8"))
        assert manifest["verified"] is True
        assert manifest["claim"]["airgap_guard_active"] is True
        assert verify_hybrid_json_signature(manifest["claim"], manifest["signature"])["verified"] is True
        assert "Ramesh" not in json.dumps(manifest)

        # Restart daemon pointing at same SQLite WAL ledger -> 0 files re-processed!
        assert daemon.seen_hashes_count() == 11
    finally:
        daemon.stop()

    daemon2 = WatchedFolderDaemon(inbox, outbox, secret, policy={"audio_auto_transcribe": False})
    try:
        assert daemon2.scan_once() == []
    finally:
        daemon2.stop()


def test_f37_airgap_guard_active_during_scan(tmp_path: Path) -> None:
    with _airgap_guard_context():
        with pytest.raises(AirGapViolation):
            socket.getaddrinfo("example.com", 443)

    # Also verify USB kiosk batch produces signed receipt + manifest
    u_in = tmp_path / "k_in"
    u_out = tmp_path / "k_out"
    u_in.mkdir()
    (u_in / "note.txt").write_text("Patient: Anita Rao\nDx: Fever R50.9", encoding="utf-8")
    rec = run_usb_kiosk_batch(u_in, u_out, b"wave4-kiosk-secret-32-bytes!!!!!")
    assert rec["ok"] is True
    assert rec["airgap_guard_active"] is True
    assert rec["batch_manifest_verified"] is True
    assert (u_out / "batch_manifest.json").is_file()


# ---------------------------------------------------------------------------
# F38: IoMT Defense (safe decoder, env AE allowlist, SQLite WAL, TTL, dedup)
# ---------------------------------------------------------------------------

def test_f38_safe_escape_decoder_and_env_ae_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _safe_decode_escapes(r"\u0048\x4f\U0000004eEY") == "HONEY"
    # Malformed escapes and lone surrogates never crash
    for weird in (r"\uZZZ", r"\u12", r"\x", r"\ud800", r"\U99999999", r"trailing\\"):
        out = _safe_decode_escapes(weird)
        assert isinstance(out, str)

    monkeypatch.delenv("OATHWARD_ALLOWED_AE_TITLES", raising=False)
    g_open = IoMTIntrusionGuard()
    assert g_open.allowed_ae_titles is None
    assert g_open.inspect_event(client_id="c1", protocol="dicom_cstore", ae_title="ANY_SCU")["allowed"] is True
    g_open.close()

    monkeypatch.setenv("OATHWARD_ALLOWED_AE_TITLES", "trusted_ct, kmc_mri ")
    g_env = IoMTIntrusionGuard()
    try:
        assert g_env.allowed_ae_titles == {"TRUSTED_CT", "KMC_MRI"}
        assert g_env.inspect_event(client_id="c2", protocol="dicom_cstore", ae_title="TRUSTED_CT")["allowed"] is True
        bad = g_env.inspect_event(client_id="c3", protocol="dicom_cstore", ae_title="ROGUE_AE")
        assert bad["allowed"] is False and bad["threat_type"] == "UNAUTHORIZED_AE_TITLE"
    finally:
        g_env.close()


def test_f38_sqlite_wal_persistence_ttl_and_alert_dedup(tmp_path: Path) -> None:
    db_file = tmp_path / "iomt.sqlite"
    g1 = IoMTIntrusionGuard(db_path=db_file, alert_dedup_window_sec=60.0)
    tok = g1.plant_honeytoken(label="PERSIST-TRAP", custom_token="HONEY-MRN-PERSIST1")["token"]
    inc1 = g1.inspect_event(client_id="rogue-1", protocol="hl7_mllp", payload_text=f"PID|1||{tok}")
    assert inc1["allowed"] is False and inc1["incident"]["deduplicated"] is False
    # Release and re-trigger inside dedup window -> deduplicated incident (no flood)
    assert g1.release_client("rogue-1", "Controlled drill release") is True
    inc2 = g1.inspect_event(client_id="rogue-1", protocol="hl7_mllp", payload_text=f"PID|1||{tok}")
    assert inc2["allowed"] is False and inc2["incident"]["deduplicated"] is True
    assert inc2["incident"]["hit_count"] == 2
    assert g1.status()["suppressed_duplicate_alerts"] == 1
    assert g1.status()["incidents_count"] == 1
    g1.close()

    # Restart guard against same SQLite WAL DB -> honeytoken, isolation, and incident persist!
    g2 = IoMTIntrusionGuard(db_path=db_file, seed_default_honeytoken=False)
    try:
        assert g2.is_isolated("rogue-1") is True
        assert g2.status()["sqlite_wal_persisted"] is True
        assert g2.status()["incidents_count"] == 1
        assert len(g2.list_honeytoken_hashes()) >= 1
    finally:
        g2.close()

    # Short TTL expiration clears honeytoken, isolation, and incident cleanly
    g_ttl = IoMTIntrusionGuard(
        db_path=tmp_path / "iomt_ttl.sqlite",
        isolation_ttl_sec=0.15,
        incident_ttl_sec=0.15,
        honeytoken_ttl_sec=0.15,
        seed_default_honeytoken=False,
    )
    try:
        tt = g_ttl.plant_honeytoken(label="TEMP", custom_token="HONEY-MRN-TTL1")["token"]
        g_ttl.inspect_event(client_id="ttl-cli", protocol="abdm_fhir", payload_text=tt)
        assert g_ttl.is_isolated("ttl-cli") is True
        time.sleep(0.25)
        assert g_ttl.is_isolated("ttl-cli") is False
        assert g_ttl.status()["honeytokens_active"] == 0
        assert g_ttl.status()["incidents_count"] == 0
    finally:
        g_ttl.close()


# ---------------------------------------------------------------------------
# F39: NHCX Shield (50+ HBP-2022, symmetry, 3-month rolling, SQLite OPRF, rural coarsening, PreAuth)
# ---------------------------------------------------------------------------

def test_f39_hbp_packages_symmetry_rolling_window_sqlite_and_rural_coarsening(tmp_path: Path) -> None:
    secret = b"wave4-nhcx-shield-secret-32byte!"
    assert len(DEFAULT_STG_SCHEDULE) >= 50
    specialties = {v["specialty"] for v in DEFAULT_STG_SCHEDULE.values()}
    assert len(specialties) >= 8

    def _make_claim(start_date: str, district: str = "Kodagu", items: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Patient",
                        "id": "P-RURAL",
                        "name": [{"text": "Shankar Bhat"}],
                        "gender": "male",
                        "birthDate": "1981-02-03",
                        "address": [{"district": district, "city": "Kuppalli", "state": "Karnataka", "postalCode": "571201"}],
                    }
                },
                {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "A90"}]}}},
                {"resource": {"resourceType": "Encounter", "period": {"start": start_date, "end": start_date}}},
                {
                    "resource": {
                        "resourceType": "Claim",
                        "note": [{"text": "Admitted from village Kuppalli, Kodagu"}],
                        "item": items or [
                            {"productOrService": {"coding": [{"code": "PMJAY_BM001"}]}, "category": {"coding": [{"code": "package"}]}, "net": {"value": 12000}},
                        ],
                    }
                },
            ],
        }

    # 1. Rural district/village coarsening (Kodagu pop ~554k -> [RURAL_DISTRICT]; metro Bengaluru kept)
    r_rural = adjudicate_nhcx_claim_shield(_make_claim("2026-05-10", district="Kodagu"), secret)
    rural_blob = json.dumps(r_rural["zero_phi_claim_bundle"])
    assert "Kodagu" not in rural_blob and "Kuppalli" not in rural_blob
    assert "[RURAL_DISTRICT]" in rural_blob
    assert r_rural["zero_phi_verified"] is True

    r_metro = adjudicate_nhcx_claim_shield(_make_claim("2026-05-10", district="Bengaluru"), secret)
    assert "Bengaluru" in json.dumps(r_metro["zero_phi_claim_bundle"])

    # 2. unbundled_hits symmetry: negative credit item matching bundled code must NOT trigger UNBUNDLED_PROCEDURES
    r_neg_unb = adjudicate_nhcx_claim_shield(
        _make_claim(
            "2026-05-10",
            items=[
                {"productOrService": {"coding": [{"code": "PMJAY_BM001"}]}, "net": {"value": 15000}},
                {"productOrService": {"coding": [{"code": "CBC"}]}, "net": {"value": -500}},
            ],
        ),
        secret,
    )
    rules_neg = {v["rule"] for v in r_neg_unb["violations"]}
    assert "NEGATIVE_LINE_ITEM_CREDIT_OFFSET" in rules_neg
    assert "UNBUNDLED_PROCEDURES" not in rules_neg

    # 3. 3-month rolling window + SQLite WAL persistence
    oprf_db = tmp_path / "nhcx_oprf.sqlite"
    c_mar = adjudicate_nhcx_claim_shield(_make_claim("2026-03-10"), secret, db_path=oprf_db)
    assert c_mar["oprf_persisted"] is True and c_mar["duplicate_claim_detected"] is False
    # May claim is within 3-month rolling window [2026-05, 2026-04, 2026-03] -> CAUGHT via SQLite!
    c_may = adjudicate_nhcx_claim_shield(_make_claim("2026-05-20"), secret, db_path=oprf_db)
    assert c_may["duplicate_claim_detected"] is True
    # Jan claim vs May claim (outside 3-month rolling window)
    c_jan = adjudicate_nhcx_claim_shield(_make_claim("2026-01-05"), secret)
    c_may_fresh = adjudicate_nhcx_claim_shield(_make_claim("2026-05-20"), secret, prior_oprf_tokens=[c_jan["oprf_duplicate_token"]])
    assert c_may_fresh["duplicate_claim_detected"] is False


def test_f39_preauth_bundle_validation() -> None:
    secret = b"wave4-nhcx-preauth-secret-32b!!!"
    bad_preauth = {
        "resourceType": "Bundle",
        "type": "collection",
        "meta": {"profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/PreAuthBundle"]},
        "entry": [
            {
                "resource": {
                    "resourceType": "Claim",
                    "use": "preauthorization",
                    "item": [
                        {
                            "productOrService": {"coding": [{"code": "PMJAY_X1"}]},
                            "net": {"value": 0, "currency": "USD"},
                        }
                    ],
                }
            }
        ],
    }
    rep = validate_preauth_bundle(bad_preauth)
    assert rep["valid"] is False
    err_rules = {e["rule"] for e in rep["errors"]}
    assert {
        "PREAUTH_MISSING_PATIENT",
        "PREAUTH_MISSING_COVERAGE",
        "PREAUTH_MISSING_DIAGNOSIS_ICD10",
        "PREAUTH_MISSING_PERIOD",
        "PREAUTH_INVALID_CURRENCY",
        "PREAUTH_NON_POSITIVE_ESTIMATE",
    }.issubset(err_rules)

    adj = adjudicate_nhcx_claim_shield(bad_preauth, secret)
    assert adj["preauth_validation"]["valid"] is False
    assert adj["adjudication_decision"] == "REJECT_FRAUD_SUSPECTED"


# ---------------------------------------------------------------------------
# Wave 4 Review Regression Tests (F34-F39 Deep Edge Cases & Cross-Interop)
# ---------------------------------------------------------------------------

def test_f34_cgnat_multipatient_gate_obs_leak_and_path_host_swap() -> None:
    # CGNAT (RFC 6598) blocked when allow_private_targets=False
    with pytest.raises(SSRFBlockedError):
        validate_upstream_url("http://100.64.0.1/fhir", allow_private_targets=False, resolve_dns=False)

    # Multi-patient Bundle: adult at entry[0], minor at entry[1] MUST still be blocked for ai_training
    mp_bundle = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {"resource": {"resourceType": "Patient", "id": "a1", "name": [{"text": "Adult One"}], "birthDate": "1980-01-01"}},
            {"resource": {"resourceType": "Patient", "id": "c1", "name": [{"text": "Child One"}], "birthDate": "2018-06-01"}},
        ],
    }
    res_mp = sanitize_fhir_r4_payload(mp_bundle, secret_key="mp-gate-key", purpose="ai_training")
    assert res_mp["allowed"] is False and res_mp["blocked_by"] == "pediatric_section9_gate"

    # Declared patient name in Observation.valueString and DiagnosticReport.conclusion must be scrubbed
    obs_bundle = {
        "resourceType": "Bundle",
        "type": "collection",
        "entry": [
            {"resource": {"resourceType": "Patient", "id": "p1", "name": [{"text": "Zorawar Khandelwal"}]}},
            {"resource": {"resourceType": "Observation", "valueString": "Discussed with Zorawar Khandelwal today"}},
            {"resource": {"resourceType": "DiagnosticReport", "conclusion": "Report reviewed for Zorawar Khandelwal"}},
        ],
    }
    res_obs = sanitize_fhir_r4_payload(obs_bundle, secret_key="obs-scrub-key")
    assert res_obs["allowed"] is True
    blob = json.dumps(res_obs["sanitized_fhir"])
    assert "Zorawar" not in blob and "Khandelwal" not in blob

    # Proxy must block raw absolute-URL / protocol-relative host swap in request path
    class _EchoUp(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            body = json.dumps({"resourceType": "Patient", "id": "ok1"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/fhir+json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _EchoUp)
    ut = threading.Thread(target=up.serve_forever, daemon=True)
    ut.start()
    proxy = ABDMFHIRProxyServer(
        "127.0.0.1",
        0,
        secret_key="swap-guard-key",
        upstream_url=f"http://127.0.0.1:{up.server_address[1]}",
        allow_private_upstream=True,
    )
    proxy.start()
    try:
        import http.client

        conn = http.client.HTTPConnection(proxy.host, proxy.port, timeout=5)
        conn.request("GET", "http://attacker.example/exfil")
        resp = conn.getresponse()
        body = json.loads(resp.read())
        conn.close()
        assert resp.status == 403 and body["blocked_by"] == "ssrf_allowlist_guard"
    finally:
        proxy.stop()
        up.shutdown()
        up.server_close()


def test_f34_mtls_https_upstream_relay(tmp_path: Path) -> None:
    import datetime as _dt
    import ipaddress as _ip
    import ssl as _ssl
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    now = _dt.datetime.now(_dt.timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "OathWard Test CA")])
    ca_pub = ca_key.public_key()
    ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_pub)
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_pub)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - _dt.timedelta(minutes=5))
        .not_valid_after(now + _dt.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(ca_ski, critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_pub), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    def _issue_leaf(cn: str, is_server: bool) -> tuple[Path, Path]:
        k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        b = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)]))
            .issuer_name(ca_name)
            .public_key(k.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - _dt.timedelta(minutes=5))
            .not_valid_after(now + _dt.timedelta(hours=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    content_commitment=False,
                    key_encipherment=True,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(k.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_pub), critical=False)
        )
        if is_server:
            b = b.add_extension(
                x509.SubjectAlternativeName([x509.IPAddress(_ip.ip_address("127.0.0.1"))]),
                critical=False,
            )
        cert = b.sign(ca_key, hashes.SHA256())
        cp = tmp_path / f"{cn}.crt"
        kp = tmp_path / f"{cn}.key"
        cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        kp.write_bytes(
            k.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        return cp, kp

    ca_path = tmp_path / "ca.crt"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    srv_crt, srv_key = _issue_leaf("server", is_server=True)
    cli_crt, cli_key = _issue_leaf("client", is_server=False)

    class _TLSUp(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            raw = json.dumps({"resourceType": "Patient", "id": "tls-p1", "name": [{"text": "TLS Secret"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/fhir+json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _TLSUp)
    srv_ctx = _ssl.SSLContext(_ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(str(srv_crt), str(srv_key))
    srv_ctx.load_verify_locations(str(ca_path))
    srv_ctx.verify_mode = _ssl.CERT_REQUIRED
    up.socket = srv_ctx.wrap_socket(up.socket, server_side=True)
    ut = threading.Thread(target=up.serve_forever, daemon=True)
    ut.start()

    proxy = ABDMFHIRProxyServer(
        "127.0.0.1",
        0,
        secret_key="mtls-proxy-key",
        upstream_url=f"https://127.0.0.1:{up.server_address[1]}",
        allow_private_upstream=True,
        tls_ca_cert=ca_path,
        tls_client_cert=cli_crt,
        tls_client_key=cli_key,
    )
    proxy.start()
    try:
        st, body = _http_req(f"http://{proxy.host}:{proxy.port}/Patient/tls-p1", "GET")
        assert st == 200 and body["upstream_status"] == 200
        assert "TLS Secret" not in json.dumps(body["sanitized_fhir"])
    finally:
        proxy.stop()
        up.shutdown()
        up.server_close()


def test_f35_single_pass_escape_dr_prefix_and_extra_segment_fields() -> None:
    assert hl7_mllp._unescape_hl7_text(r"A\E\F\E\B", "|", "^", "~", "\\", "&") == r"A\F\B"
    msg = (
        "MSH|^~\\&|HIS|H|O|O|20260412143752||ORU^R01|1|P|2.5.1\r"
        "PID|1||MRN1||Sharma^Rajesh^^^DR||19800101|M\r"
        "NK1|1|Sharma^Anita|SPO|Addr|9999988888|||||||||||19820512\r"
        "GT1|1|G1|Sharma^Mohan||Addr|9999977777||19750101||||||||||EMP-99887\r"
        "OBX|1|TX|NOTE||Dr ordered CBC at 14:37:52. Fever resolved.|||||||||20260412143752|||||20260412154422\r"
    )
    san = sanitize_hl7_v2_message(msg, secret_key="f35-reg-key")["sanitized_hl7"]
    assert "Dr ordered CBC" in san
    assert "14:37:52" not in san and "14:00:00" in san
    assert "19820512" not in san
    assert "154422" not in san and "150000" in san


def test_f36_cross_backend_dimse_interop_cecho_and_cstore() -> None:
    dx_dcm = synthesize_test_dicom(patient_name="Cross Interop", patient_id="X-01", modality="DX")

    # pynetdicom SCU -> pure_python SCP
    srv_pp = DICOMCStoreServer("127.0.0.1", 0, secret_key="cross-1", backend="pure_python")
    srv_pp.start()
    try:
        assert send_dicom_cecho(srv_pp.host, srv_pp.port, use_pynetdicom=True)["echo_status"] == 0x0000
        tx1 = send_dicom_cstore(srv_pp.host, srv_pp.port, dx_dcm, use_pynetdicom=True)
        assert tx1["accepted"] is True and tx1["cstore_status"] == 0x0000
        assert len(srv_pp.received_studies) == 1
    finally:
        srv_pp.stop()

    # pure_python SCU -> pynetdicom SCP
    srv_pn = DICOMCStoreServer("127.0.0.1", 0, secret_key="cross-2", backend="pynetdicom")
    srv_pn.start()
    try:
        assert send_dicom_cecho(srv_pn.host, srv_pn.port, use_pynetdicom=False)["echo_status"] == 0x0000
        tx2 = send_dicom_cstore(srv_pn.host, srv_pn.port, dx_dcm, use_pynetdicom=False)
        assert tx2["accepted"] is True and tx2["cstore_status"] == 0x0000
        assert len(srv_pn.received_studies) == 1
    finally:
        srv_pn.stop()


def test_f37_cohort_collision_prevention_and_linked_fhir_gate(tmp_path: Path) -> None:
    in_d = tmp_path / "in"
    out_d = tmp_path / "out"
    in_d.mkdir()
    (in_d / "visit1.txt").write_text("Aadhaar: 2345 6789 0123\nFirst visit Dengue", encoding="utf-8")
    (in_d / "visit2.txt").write_text("Aadhaar: 2345 6789 0123\nSecond visit follow-up", encoding="utf-8")
    # Custom-delimiter HL7 linked via same Aadhaar
    (in_d / "feed.hl7").write_text(
        "MSH!$~@*!HIS!H!O!O!20260412!!ADT$A01!1!P!2.5.1\r"
        "PID!1!!MRN-C1!!Rao$Kiran!!19850101!M!!!!!!!!!!!234567890123\r",
        encoding="utf-8",
    )
    # Multi-patient FHIR bundle linked via adult's Aadhaar, containing a minor -> MUST be quarantined!
    (in_d / "mp_fhir.json").write_text(
        json.dumps(
            {
                "resourceType": "Bundle",
                "type": "collection",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "Patient",
                            "id": "a1",
                            "identifier": [{"system": "https://uidai.gov.in/aadhaar", "value": "234567890123"}],
                            "birthDate": "1985-01-01",
                        }
                    },
                    {"resource": {"resourceType": "Patient", "id": "m1", "birthDate": "2018-06-01"}},
                ],
            }
        ),
        encoding="utf-8",
    )
    daemon = WatchedFolderDaemon(in_d, out_d, b"wf-reg-secret-32-bytes!!!!!!!!!!", policy={"default_fhir_purpose": "ai_training"})
    try:
        items = daemon.scan_once()
        txts = [it for it in items if it.get("modality") == "text"]
        assert len(txts) == 2
        assert txts[0]["psn"] == txts[1]["psn"]
        assert txts[0]["output_file"] != txts[1]["output_file"]
        assert all((out_d / t["output_file"]).is_file() for t in txts)
        fhir_items = [it for it in items if it.get("modality") == "fhir_r4"]
        assert len(fhir_items) == 1 and fhir_items[0]["quarantined"] is True
        assert fhir_items[0]["blocked_by"] == "pediatric_section9_gate"
    finally:
        daemon.stop()


def test_f38_double_encoded_honeytoken_and_escaped_backslash() -> None:
    assert _safe_decode_escapes(r"\\u0048ONEY") == r"\u0048ONEY"
    g = IoMTIntrusionGuard(seed_default_honeytoken=False)
    try:
        g.plant_honeytoken(label="DBL", custom_token="HONEY-DBL")
        res = g.inspect_event(client_id="c-dbl", protocol="abdm_fhir", payload_text=r"\u005cu0048ONEY-DBL")
        assert res["allowed"] is False and res["threat_type"] == "HONEYTOKEN_CANARY_TRIGGERED"
    finally:
        g.close()


def test_f39_symmetric_rolling_window_and_location_coarsening(tmp_path: Path) -> None:
    secret = b"f39-sym-secret-32-bytes!!!!!!!!!"
    db = tmp_path / "oprf_sym.sqlite"

    def _mk(dt_s: str) -> dict[str, Any]:
        return {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Patient",
                        "id": "P1",
                        "name": [{"text": "Sym Patient"}],
                        "gender": "male",
                        "birthDate": "1980-01-01",
                        "address": [{"district": "Kodagu", "state": "Karnataka"}],
                    }
                },
                {
                    "resource": {
                        "resourceType": "Location",
                        "name": "PHC",
                        "address": {"district": "Kodagu", "city": "Kuppalli", "state": "Karnataka", "postalCode": "571201"},
                    }
                },
                {"resource": {"resourceType": "Condition", "code": {"coding": [{"code": "A90"}]}}},
                {"resource": {"resourceType": "Encounter", "period": {"start": dt_s, "end": dt_s}}},
                {"resource": {"resourceType": "Claim", "item": [{"productOrService": {"coding": [{"code": "PMJAY_BM001"}]}, "net": {"value": 10000}}]}},
            ],
        }

    # Reverse-order submission (May first, backdated March second) MUST still be caught!
    r_may = adjudicate_nhcx_claim_shield(_mk("2026-05-20"), secret, db_path=db)
    assert r_may["duplicate_claim_detected"] is False
    assert "Kodagu" not in json.dumps(r_may["zero_phi_claim_bundle"])
    assert "Kuppalli" not in json.dumps(r_may["zero_phi_claim_bundle"])
    r_mar = adjudicate_nhcx_claim_shield(_mk("2026-03-10"), secret, db_path=db)
    assert r_mar["duplicate_claim_detected"] is True


# ---------------------------------------------------------------------------
# AST Hygiene Check Across All 6 Protocol Modules
# ---------------------------------------------------------------------------

def test_wave4_protocol_modules_ast_hygiene_and_no_hardcoded_secrets() -> None:
    proto_dir = REPO_ROOT / "src" / "protocols"
    banned_literals = (
        "oathward-fhir-proxy-secret",
        "oathward-mllp-default-secret",
        "oathward-dicom-default-secret",
    )
    for py_file in sorted(proto_dir.glob("*.py")):
        src_text = py_file.read_text(encoding="utf-8")
        for lit in banned_literals:
            assert lit not in src_text, f"Hardcoded secret literal {lit!r} in {py_file.name}"
        tree = ast.parse(src_text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {py_file.name}:{node.lineno}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"print() in {py_file.name}:{node.lineno}"
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name != "tools" and not a.name.startswith("tools.")
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "tools" and not node.module.startswith("tools.")
