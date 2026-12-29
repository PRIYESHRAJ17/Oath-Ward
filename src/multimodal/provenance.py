"""C2PA-Style Signed Clinical Media Provenance Manifests (Add-on #6).

Attaches a verifiable, post-quantum signed provenance manifest (`ML-DSA-65 + Ed25519`)
to every sanitized image, PDF, DICOM, or clinical audio asset proving:
  - cryptographic SHA-256 link between raw input digest and sanitized output digest (zero raw PHI stored),
  - exact de-identification actions applied (OCR redaction, DICOM tag scrub, cranial defacing,
    QR link-before-destroy, VoicePrivacy DSP, LSB steganography neutralization),
  - IST timestamp & node identity, verifiable offline via `oathward_verify.py`.

Supports embedding & extraction roundtrips for:
  - PNG `tEXt` / `zTXt` chunks (keyword `oathward_c2pa`)
  - PDF XMP metadata stream + `oathward_c2pa.json` embedded file attachment
  - DICOM JSON sidecars (`<file>.c2pa.json`)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import struct
import threading
import zlib
from pathlib import Path
from typing import Any

from src.governance.pq_crypto import (
    HybridSigningKeypair,
    get_node_signer,
    verify_hybrid_json_signature,
)

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
C2PA_PNG_KEYWORD = "oathward_c2pa"
C2PA_PDF_ATTACHMENT_NAME = "oathward_c2pa.json"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_ZLIB_DECOMPRESS_BYTES = 4 * 1024 * 1024
_PDF_XMP_TAG_RE = re.compile(
    r"<oathward:C2PAManifest>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</oathward:C2PAManifest>",
    re.DOTALL,
)
_REPO_ROOT = Path(__file__).resolve().parents[2]
_POLICY_CACHE_LOCK = threading.Lock()
_POLICY_HASH_CACHE: dict[str, tuple[tuple[int, int], str]] = {}


def _compute_policy_sha256(policy_path: str | Path | None = None) -> str | None:
    """Compute SHA-256 hex digest of `config/policy.yaml` if present (stat-keyed cache)."""
    target = Path(policy_path) if policy_path is not None else (_REPO_ROOT / "config" / "policy.yaml")
    if not target.is_file():
        return None
    resolved = target.resolve()
    st = resolved.stat()
    fingerprint = (st.st_mtime_ns, st.st_size)
    cache_key = str(resolved)
    with _POLICY_CACHE_LOCK:
        cached = _POLICY_HASH_CACHE.get(cache_key)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    with _POLICY_CACHE_LOCK:
        _POLICY_HASH_CACHE[cache_key] = (fingerprint, digest)
    return digest


def _serialize_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    """Canonical compact ASCII-safe JSON encoding for embedded manifests (valid PNG tEXt/zTXt & PDF)."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("claim"), dict) or not isinstance(manifest.get("signature"), dict):
        raise ValueError("Malformed C2PA manifest: expected dict with 'claim' and 'signature'.")
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _safe_zlib_decompress(data: bytes, max_bytes: int = _MAX_ZLIB_DECOMPRESS_BYTES) -> bytes:
    decomp = zlib.decompressobj()
    out = decomp.decompress(data, max_bytes + 1)
    if len(out) > max_bytes or decomp.unconsumed_tail:
        raise ValueError("Compressed C2PA chunk exceeds maximum allowed size.")
    return out


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    if len(chunk_type) != 4:
        raise ValueError("PNG chunk type must be 4 bytes.")
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def create_media_provenance_manifest(
    asset_type: str,
    raw_bytes: bytes,
    sanitized_bytes: bytes,
    actions_applied: list[str],
    psn: str,
    facility_id: str = "OathWard-Local-Node",
    extra_assertions: dict[str, Any] | None = None,
    signer: HybridSigningKeypair | None = None,
    *,
    policy_sha256: str | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build and hybrid PQ-sign a C2PA-style clinical media provenance manifest.

    Binds the persisted node signer (or explicit `signer`), its `key_id`, and the
    SHA-256 digest of `config/policy.yaml` (when present) into the signed claim so
    offline verifiers (`oathward_verify.py`) can match against `node_public_key.json`.
    """
    active_signer = signer or get_node_signer()
    effective_policy_sha = (
        policy_sha256 if policy_sha256 is not None else _compute_policy_sha256(policy_path)
    )
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    san_sha = hashlib.sha256(sanitized_bytes).hexdigest()
    now_ist = dt.datetime.now(IST).isoformat()

    claim = {
        "spec": "oathward.c2pa.clinical-provenance/v1",
        "claim_generator": "OathWard Multimodal Zero-Trust Shield 2.0",
        "facility_id": facility_id,
        "key_id": active_signer.key_id,
        "signer_suite": "HYBRID-ML-DSA-65+Ed25519",
        "policy_sha256": effective_policy_sha,
        "asset_type": asset_type,
        "psn_assigned": psn,
        "created_at_ist": now_ist,
        "ingredient_assertion": {
            "relationship": "parentOf",
            "raw_asset_sha256": raw_sha,
            "raw_asset_bytes": len(raw_bytes),
        },
        "sanitized_asset_binding": {
            "sanitized_asset_sha256": san_sha,
            "sanitized_asset_bytes": len(sanitized_bytes),
            "hash_algorithm": "SHA-256",
        },
        "c2pa_actions": [
            {"action": act, "softwareAgent": "OathWard-2.0", "when": now_ist}
            for act in actions_applied
        ],
        "clinical_assertions": extra_assertions or {},
        "zero_raw_phi_in_manifest": True,
    }
    signature = active_signer.sign_json(claim)
    return {
        "manifest_id": "urn:oathward:c2pa:" + hashlib.sha256((raw_sha + san_sha).encode("ascii")).hexdigest()[:16],
        "key_id": active_signer.key_id,
        "policy_sha256": effective_policy_sha,
        "claim": claim,
        "signature": signature,
    }


def verify_media_provenance_manifest(
    manifest: dict[str, Any],
    sanitized_bytes: bytes | None = None,
    *,
    public_bundle: dict[str, Any] | None = None,
    require_trusted_pub: bool = False,
) -> dict[str, Any]:
    """Verify hybrid ML-DSA-65 + Ed25519 signature, key_id consistency, and optional asset byte binding."""
    claim = manifest.get("claim")
    sig = manifest.get("signature")
    if not isinstance(claim, dict) or not isinstance(sig, dict):
        return {"verified": False, "error": "malformed_manifest"}

    top_kid = manifest.get("key_id")
    claim_kid = claim.get("key_id")
    sig_kid = sig.get("key_id")
    key_id_consistent = True
    if top_kid is not None and claim_kid is not None and top_kid != claim_kid:
        key_id_consistent = False
    if claim_kid is not None and sig_kid is not None and claim_kid != sig_kid:
        key_id_consistent = False
    if top_kid is not None and sig_kid is not None and top_kid != sig_kid:
        key_id_consistent = False
    if public_bundle is not None and public_bundle.get("key_id"):
        expected_kid = str(public_bundle["key_id"])
        for observed in (top_kid, claim_kid, sig_kid):
            if observed is not None and str(observed) != expected_kid:
                key_id_consistent = False

    policy_sha_consistent = True
    if "policy_sha256" in manifest and "policy_sha256" in claim:
        if manifest.get("policy_sha256") != claim.get("policy_sha256"):
            policy_sha_consistent = False

    sig_res = verify_hybrid_json_signature(
        claim,
        sig,
        public_bundle=public_bundle,
        require_trusted_pub=require_trusted_pub,
    )
    binding_ok = True
    if sanitized_bytes is not None:
        actual_sha = hashlib.sha256(sanitized_bytes).hexdigest()
        expected_sha = (claim.get("sanitized_asset_binding") or {}).get("sanitized_asset_sha256")
        binding_ok = actual_sha == expected_sha

    return {
        "verified": bool(
            sig_res["verified"] and binding_ok and key_id_consistent and policy_sha_consistent
        ),
        "signature_check": sig_res,
        "key_id_consistent": key_id_consistent,
        "policy_sha256_consistent": policy_sha_consistent,
        "asset_hash_binding_verified": binding_ok,
        "manifest_id": manifest.get("manifest_id"),
        "asset_type": claim.get("asset_type"),
        "key_id": claim_kid or top_kid or sig_kid,
        "policy_sha256": claim.get("policy_sha256", manifest.get("policy_sha256")),
    }


# ---------------------------------------------------------------------------
# Embedding, extraction, and roundtrip verification helpers (F33 L2)
# ---------------------------------------------------------------------------

def embed_c2pa_in_png(
    png_bytes: bytes,
    manifest: dict[str, Any],
    *,
    compress: bool = False,
    keyword: str = C2PA_PNG_KEYWORD,
) -> bytes:
    """Embed a PQ-signed C2PA manifest into a PNG `tEXt` or `zTXt` chunk (before `IEND`).

    Compatible with `oathward_verify.verify_c2pa_file()` extraction using keyword `oathward_c2pa`.
    """
    if not png_bytes.startswith(_PNG_SIGNATURE):
        raise ValueError("Input bytes are not a valid PNG image.")
    kw_bytes = keyword.encode("latin-1")
    if not kw_bytes or b"\x00" in kw_bytes or len(kw_bytes) > 79:
        raise ValueError("PNG text chunk keyword must be 1..79 non-NUL Latin-1 bytes.")

    payload = _serialize_manifest_bytes(manifest)
    if compress:
        chunk = _make_png_chunk(b"zTXt", kw_bytes + b"\x00\x00" + zlib.compress(payload, level=6))
    else:
        chunk = _make_png_chunk(b"tEXt", kw_bytes + b"\x00" + payload)

    out = bytearray(_PNG_SIGNATURE)
    pos = len(_PNG_SIGNATURE)
    inserted = False
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > len(png_bytes):
            raise ValueError("Truncated PNG chunk encountered while embedding C2PA manifest.")
        cdata = png_bytes[data_start:data_end]
        # Replace any existing text chunk (tEXt/zTXt/iTXt) with the same keyword for idempotent re-embedding
        if ctype in (b"tEXt", b"zTXt", b"iTXt") and cdata.startswith(kw_bytes + b"\x00"):
            pos = crc_end
            continue
        if ctype == b"IEND" and not inserted:
            out.extend(chunk)
            inserted = True
        out.extend(png_bytes[pos:crc_end])
        pos = crc_end

    if not inserted:
        raise ValueError("PNG image is missing an IEND chunk.")
    return bytes(out)


def extract_c2pa_from_png(
    png_bytes: bytes,
    *,
    keyword: str = C2PA_PNG_KEYWORD,
) -> dict[str, Any] | None:
    """Extract an embedded OathWard C2PA manifest from PNG `tEXt`, `zTXt`, or `iTXt` chunks."""
    if not png_bytes.startswith(_PNG_SIGNATURE):
        return None
    kw_bytes = keyword.encode("latin-1")
    pos = len(_PNG_SIGNATURE)
    fallback: dict[str, Any] | None = None
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(png_bytes):
            break
        cdata = png_bytes[data_start:data_end]
        stored_crc = struct.unpack(">I", png_bytes[data_end : data_end + 4])[0]
        pos = data_end + 4
        if ctype not in (b"tEXt", b"zTXt", b"iTXt") or b"\x00" not in cdata:
            continue
        if (zlib.crc32(ctype + cdata) & 0xFFFFFFFF) != stored_crc:
            continue

        chunk_kw, rest = cdata.split(b"\x00", 1)
        val: bytes | None = None
        if ctype == b"tEXt":
            val = rest
        elif ctype == b"zTXt":
            if rest and rest[0] == 0:
                try:
                    val = _safe_zlib_decompress(rest[1:])
                except Exception:
                    val = None
        elif ctype == b"iTXt":
            parts = cdata.split(b"\x00", 5)
            if len(parts) == 6:
                comp_flag = parts[1][:1]
                raw_txt = parts[5]
                if comp_flag == b"\x01":
                    try:
                        raw_txt = _safe_zlib_decompress(raw_txt)
                    except Exception:
                        raw_txt = b""
                val = raw_txt if raw_txt else None
        if not val:
            continue
        try:
            obj = json.loads(val.decode("utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("claim"), dict) and isinstance(obj.get("signature"), dict):
            if chunk_kw == kw_bytes:
                return obj
            if fallback is None:
                fallback = obj
    return fallback


def embed_c2pa_in_pdf(
    pdf_bytes: bytes,
    manifest: dict[str, Any],
    *,
    attachment_name: str = C2PA_PDF_ATTACHMENT_NAME,
) -> bytes:
    """Embed a PQ-signed C2PA manifest into a PDF via uncompressed XMP metadata and embedded attachment.

    Uses PyMuPDF lazily so core boot overhead stays minimal. The uncompressed XMP XML stream
    ensures compatibility with both `extract_c2pa_from_pdf()` and `oathward_verify.verify_c2pa_file()`.
    """
    import pymupdf  # noqa: PLC0415

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Input bytes are not a valid PDF document.")
    payload_bytes = _serialize_manifest_bytes(manifest)
    payload_str = payload_bytes.decode("utf-8").replace("]]>", "]]\\u003e")

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        # Remove prior C2PA attachment with the same name for idempotency
        if attachment_name in doc.embfile_names():
            doc.embfile_del(attachment_name)
        doc.embfile_add(
            attachment_name,
            payload_bytes,
            filename=attachment_name,
            ufilename=attachment_name,
            desc="OathWard C2PA PQ-Signed Clinical Provenance Manifest",
        )

        # Build / merge XMP metadata packet containing raw JSON inside CDATA
        existing_xmp = doc.get_xml_metadata() or ""
        node_xml = f"<oathward:C2PAManifest><![CDATA[{payload_str}]]></oathward:C2PAManifest>"
        if _PDF_XMP_TAG_RE.search(existing_xmp):
            new_xmp = _PDF_XMP_TAG_RE.sub(lambda _m: node_xml, existing_xmp, count=1)
        elif "</rdf:RDF>" in existing_xmp:
            snippet = (
                '  <rdf:Description rdf:about="" xmlns:oathward="https://oathward.local/ns/c2pa/1.0/">\n'
                f"    {node_xml}\n"
                "  </rdf:Description>\n"
            )
            new_xmp = existing_xmp.replace("</rdf:RDF>", snippet + "</rdf:RDF>", 1)
        else:
            new_xmp = (
                '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
                '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
                '  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
                '    <rdf:Description rdf:about="" xmlns:oathward="https://oathward.local/ns/c2pa/1.0/">\n'
                f"      {node_xml}\n"
                "    </rdf:Description>\n"
                "  </rdf:RDF>\n"
                "</x:xmpmeta>\n"
                '<?xpacket end="w"?>'
            )
        doc.set_xml_metadata(new_xmp)
        return doc.tobytes(garbage=3, deflate=False)
    finally:
        doc.close()


def extract_c2pa_from_pdf(
    pdf_bytes: bytes,
    *,
    attachment_name: str = C2PA_PDF_ATTACHMENT_NAME,
) -> dict[str, Any] | None:
    """Extract an OathWard C2PA manifest from a PDF embedded file attachment or XMP metadata."""
    if not pdf_bytes.startswith(b"%PDF-"):
        return None
    try:
        import pymupdf  # noqa: PLC0415

        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        try:
            if attachment_name in doc.embfile_names():
                raw_att = doc.embfile_get(attachment_name)
                obj = json.loads(raw_att.decode("utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("claim"), dict) and isinstance(obj.get("signature"), dict):
                    return obj
            xmp = doc.get_xml_metadata() or ""
            m = _PDF_XMP_TAG_RE.search(xmp)
            if m:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and isinstance(obj.get("claim"), dict) and isinstance(obj.get("signature"), dict):
                    return obj
        finally:
            doc.close()
    except Exception:
        pass

    # Fallback raw-byte scan matching oathward_verify._extract_c2pa_from_bytes
    needle = b"oathward.c2pa.clinical-provenance/v1"
    decoder = json.JSONDecoder()
    search_pos = 0
    while True:
        idx = pdf_bytes.find(needle, search_pos)
        if idx == -1:
            return None
        search_start = max(0, idx - 4096)
        for start in range(idx, search_start - 1, -1):
            if pdf_bytes[start : start + 1] == b"{":
                try:
                    text = pdf_bytes[start : start + 65536].decode("utf-8", errors="ignore")
                    obj, _ = decoder.raw_decode(text)
                    if isinstance(obj, dict) and isinstance(obj.get("claim"), dict) and isinstance(obj.get("signature"), dict):
                        return obj
                except Exception:
                    continue
        search_pos = idx + len(needle)


def write_dicom_c2pa_sidecar(
    dicom_path: str | Path,
    manifest: dict[str, Any],
    *,
    sidecar_path: str | Path | None = None,
) -> Path:
    """Atomically write a DICOM C2PA JSON sidecar (`<dicom_path>.c2pa.json` by default)."""
    target = Path(sidecar_path) if sidecar_path is not None else Path(f"{dicom_path}.c2pa.json")
    payload = _serialize_manifest_bytes(manifest)
    _atomic_write_text(target, json.dumps(json.loads(payload.decode("utf-8")), indent=2, ensure_ascii=False))
    return target


def read_dicom_c2pa_sidecar(
    dicom_path: str | Path,
    *,
    sidecar_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read and minimally validate a DICOM C2PA JSON sidecar matching `oathward_verify.py` lookup order."""
    p = Path(dicom_path)
    candidates = (
        [Path(sidecar_path)]
        if sidecar_path is not None
        else [
            Path(f"{p}.c2pa.json"),
            Path(f"{p}.manifest.json"),
            p.with_suffix(".c2pa.json"),
        ]
    )
    found: Path | None = None
    for cand in candidates:
        if cand.is_file():
            found = cand
            break
    if found is None:
        raise FileNotFoundError(f"No C2PA sidecar found for {p}")

    obj = json.loads(found.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and "c2pa_manifest" in obj and "claim" not in obj:
        obj = obj["c2pa_manifest"]
    if not isinstance(obj, dict) or not isinstance(obj.get("claim"), dict) or not isinstance(obj.get("signature"), dict):
        raise ValueError(f"Invalid C2PA sidecar manifest: {found}")
    return obj


def verify_embedded_provenance(
    asset: bytes | str | Path,
    *,
    asset_type: str | None = None,
    sidecar_path: str | Path | None = None,
    public_bundle: dict[str, Any] | None = None,
    require_trusted_pub: bool = False,
    verify_sanitized_bytes: bool = False,
) -> dict[str, Any]:
    """Extract and verify an embedded (PNG/PDF) or sidecar (DICOM) PQ-signed C2PA manifest."""
    manifest: dict[str, Any] | None = None
    source_kind = "unknown"
    raw_bytes: bytes | None = None
    is_sidecar = False

    if isinstance(asset, (str, Path)):
        path = Path(asset)
        if not path.is_file():
            return {"verified": False, "error": f"asset_not_found: {path}", "source_kind": source_kind}
        suffix = path.suffix.lower()
        norm_type = (asset_type or "").lower()
        if sidecar_path is not None or norm_type in ("dicom", "application/dicom") or suffix in (".dcm", ".dicom"):
            try:
                manifest = read_dicom_c2pa_sidecar(path, sidecar_path=sidecar_path)
                source_kind = "dicom_sidecar"
                is_sidecar = True
                raw_bytes = path.read_bytes()
            except FileNotFoundError as exc:
                return {"verified": False, "error": str(exc), "source_kind": "dicom_sidecar"}
            except Exception as exc:
                return {"verified": False, "error": f"invalid_sidecar: {type(exc).__name__}", "source_kind": "dicom_sidecar"}
        else:
            raw_bytes = path.read_bytes()
            if norm_type in ("png", "image/png") or raw_bytes.startswith(_PNG_SIGNATURE):
                manifest = extract_c2pa_from_png(raw_bytes)
                source_kind = "png_chunk"
            elif norm_type in ("pdf", "application/pdf") or raw_bytes.startswith(b"%PDF-"):
                manifest = extract_c2pa_from_pdf(raw_bytes)
                source_kind = "pdf_embedded"
            else:
                # Fallback to sidecar lookup for arbitrary file types
                try:
                    manifest = read_dicom_c2pa_sidecar(path)
                    source_kind = "sidecar"
                    is_sidecar = True
                except FileNotFoundError:
                    manifest = None
                    source_kind = "unknown"
    else:
        raw_bytes = bytes(asset)
        norm_type = (asset_type or "").lower()
        if norm_type in ("png", "image/png") or raw_bytes.startswith(_PNG_SIGNATURE):
            manifest = extract_c2pa_from_png(raw_bytes)
            source_kind = "png_chunk"
        elif norm_type in ("pdf", "application/pdf") or raw_bytes.startswith(b"%PDF-"):
            manifest = extract_c2pa_from_pdf(raw_bytes)
            source_kind = "pdf_embedded"

    if manifest is None:
        return {"verified": False, "error": "c2pa_manifest_not_found", "source_kind": source_kind}

    # Sidecar manifests MUST bind to the exact asset bytes; embedded containers rewrite bytes on embed.
    check_bytes = raw_bytes if (is_sidecar or verify_sanitized_bytes) else None
    ver = verify_media_provenance_manifest(
        manifest,
        sanitized_bytes=check_bytes,
        public_bundle=public_bundle,
        require_trusted_pub=require_trusted_pub,
    )
    return {
        "verified": bool(ver["verified"]),
        "source_kind": source_kind,
        "manifest": manifest,
        "verification": ver,
        "key_id": ver.get("key_id"),
        "policy_sha256": ver.get("policy_sha256"),
        "asset_hash_binding_checked": check_bytes is not None,
        "asset_hash_binding_verified": ver.get("asset_hash_binding_verified", False),
        "error": None if ver["verified"] else (ver.get("error") or ver.get("signature_check", {}).get("error") or "verification_failed"),
    }
