"""Live Orthanc PACS Webhook & DICOM Upper-Layer C-STORE / C-ECHO Interceptor (Layer 1 — Protocol Shield).

Provides:
  1. Orthanc PACS REST Webhook interceptor (`handle_orthanc_webhook`) receiving DICOM payloads
     on `OnStoredInstance`, executing 53-tag PS3.15 scrub + HKDF UID remap + burned-in pixel
     OCR scrub + STRICT modality-gated CXR A14 protection (`CR`/`DX`/`XR` ONLY — never `CT`/`MR`/`US`)
     + C2PA PQ-signed provenance manifest.
  2. Live DICOM Upper-Layer TCP C-STORE / C-ECHO SCP (`DICOMCStoreServer`) implementing
     real PS3.8 PDU negotiation (`A-ASSOCIATE-RQ` 0x01 -> `A-ASSOCIATE-AC` 0x02 / `A-ASSOCIATE-RJ` 0x03,
     Presentation Context negotiation, `P-DATA-TF` 0x04 PDV header stripping, DIMSE `C-ECHO-RQ`/`C-ECHO-RSP`
     and `C-STORE-RQ`/`C-STORE-RSP`, `A-RELEASE-RQ` 0x05 -> `A-RELEASE-RP` 0x06, `A-ABORT` 0x07),
     plus optional lazy `pynetdicom` DIMSE SCP/SCU backend (`backend="pynetdicom"`).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import logging
import os
import secrets
import socket
import socketserver
import struct
import threading
from typing import Any

from src.multimodal.medical_imaging import CXR_MODALITIES, scrub_dicom_bytes
from src.privacy import shift_days_for_key
from src.protocols.iomt_defense import IoMTIntrusionGuard
from src.pseudonym import issue_psn
from src.secure import derive_keys

_LOGGER = logging.getLogger(__name__)

PDU_ASSOC_RQ = 0x01
PDU_ASSOC_AC = 0x02
PDU_ASSOC_RJ = 0x03
PDU_P_DATA_TF = 0x04
PDU_RELEASE_RQ = 0x05
PDU_RELEASE_RP = 0x06
PDU_ABORT = 0x07

VERIFICATION_SOP_CLASS_UID = "1.2.840.10008.1.1"
APP_CONTEXT_UID = "1.2.840.10008.3.1.1.1"
IMPLICIT_VR_LE_UID = "1.2.840.10008.1.2"
EXPLICIT_VR_LE_UID = "1.2.840.10008.1.2.1"
EXPLICIT_VR_BE_UID = "1.2.840.10008.1.2.2"
OATHWARD_IMPL_CLASS_UID = "1.2.826.0.1.3680043.10.1024"

SUPPORTED_TRANSFER_SYNTAXES: tuple[str, ...] = (
    EXPLICIT_VR_LE_UID,
    IMPLICIT_VR_LE_UID,
    EXPLICIT_VR_BE_UID,
)
MAX_DICOM_PDU_BYTES = 64 * 1024 * 1024


def _hkdf_sha256(ikm: bytes, info: bytes, length: int = 32) -> bytes:
    prk = hmac.new(b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def _resolve_secret(
    secret_bytes: bytes | None = None,
    secret_key: bytes | str | None = None,
    *,
    purpose: str = "orthanc-dicom",
) -> bytes:
    """Resolve explicit secret or derive via HKDF from env, else fresh CSPRNG (zero hardcoded literals)."""
    if secret_bytes is not None:
        return bytes(secret_bytes)
    if secret_key is not None:
        raw = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
        if not raw:
            raise ValueError("secret_key must not be empty.")
        return raw
    env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
    env_raksha = os.environ.get("RAKSHA_SECRET", "").strip()
    base = (env_master or env_raksha).encode("utf-8") if (env_master or env_raksha) else None
    if base is not None:
        return _hkdf_sha256(base, f"OathWard-Protocol-{purpose}-v1".encode("utf-8"), length=32)
    return secrets.token_bytes(32)


def _is_supported_abstract_syntax(uid: str) -> bool:
    clean = uid.strip("\x00 ").strip()
    if clean == VERIFICATION_SOP_CLASS_UID:
        return True
    # Standard DICOM Storage SOP Class UIDs
    if clean.startswith("1.2.840.10008.5.1.4.1.1."):
        return True
    return False


def handle_orthanc_webhook(
    dicom_bytes: bytes,
    secret_bytes: bytes | None = None,
    *,
    secret_key: bytes | str | None = None,
    instance_id: str = "orthanc-inst",
    apply_cranial_defacing: bool = False,
    apply_cxr_biometric_defense: bool | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Intercept an Orthanc PACS stored DICOM instance and return zero-PHI sanitized DICOM + C2PA manifest.

    CXR biometric perturbation is STRICTLY gated to `CR`/`DX`/`XR` modalities (never run on `CT`/`MR`/`US`).
    """
    import pydicom  # noqa: PLC0415

    resolved_secret = _resolve_secret(secret_bytes, secret_key, purpose="orthanc-dicom-webhook")
    keys = derive_keys(resolved_secret)
    eff_policy = dict(policy or {})

    ds_hdr = pydicom.dcmread(io.BytesIO(dicom_bytes), stop_before_pixels=True, force=True)
    modality = str(getattr(ds_hdr, "Modality", "OT")).strip().upper() or "OT"
    is_cxr = modality in CXR_MODALITIES
    effective_cxr = is_cxr if apply_cxr_biometric_defense is None else (bool(apply_cxr_biometric_defense) and is_cxr)

    psn = issue_psn(
        keys.pseudonym,
        f"orthanc:{instance_id}",
        set(),
        prefix=str(eff_policy.get("psn_prefix", "PSN-")),
        n_chars=int(eff_policy.get("psn_chars", 10)),
    )
    shift_days = shift_days_for_key(keys.dateshift, f"orthanc:{instance_id}", min_days=30, max_days=365)
    res = scrub_dicom_bytes(
        dicom_bytes,
        psn=psn,
        shift_days=shift_days,
        scrub_burned_in_pixels=True,
        apply_cranial_defacing=apply_cranial_defacing,
        apply_cxr_biometric_defense=effective_cxr,
        uid_secret=keys.pseudonym,
    )
    return {
        "source": "orthanc_pacs_webhook",
        "instance_id": instance_id,
        "psn_assigned": psn,
        "modality": res["modality"],
        "cxr_biometric_applied": bool(res["pixel_report"].get("cxr_biometric_applied", False)),
        "tags_scrubbed_count": res["tags_scrubbed_count"],
        "private_tags_removed": res["private_tags_removed"],
        "dates_shifted": res["dates_shifted"],
        "pixel_report": res["pixel_report"],
        "sanitized_dicom_b64": base64.b64encode(res["sanitized_dicom_bytes"]).decode("ascii"),
        "sanitized_dicom_bytes": res["sanitized_dicom_bytes"],
        "provenance_manifest": res["provenance_manifest"],
    }


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _pack_pdu(pdu_type: int, payload: bytes) -> bytes:
    return struct.pack(">BBI", pdu_type, 0, len(payload)) + payload


def _pack_item(item_type: int, data: bytes) -> bytes:
    return struct.pack(">BBH", item_type, 0, len(data)) + data


def _pack_pdv_pdu(ctx_id: int, msg_ctrl: int, data: bytes) -> bytes:
    pdv = struct.pack(">IBB", 2 + len(data), ctx_id, msg_ctrl) + data
    return _pack_pdu(PDU_P_DATA_TF, pdv)


def _parse_pdv_items(payload: bytes) -> list[tuple[int, int, bytes]] | None:
    """Parse PS3.8 P-DATA-TF PDV items (`pdv_len + ctx_id + msg_ctrl_hdr + fragment`)."""
    if len(payload) < 6:
        return None
    pdvs: list[tuple[int, int, bytes]] = []
    off = 0
    while off < len(payload):
        if off + 6 > len(payload):
            return None
        pdv_len = struct.unpack(">I", payload[off : off + 4])[0]
        if pdv_len < 2 or off + 4 + pdv_len > len(payload):
            return None
        ctx_id = payload[off + 4]
        msg_ctrl = payload[off + 5]
        if (msg_ctrl & 0xFC) != 0:
            return None
        frag = payload[off + 6 : off + 4 + pdv_len]
        pdvs.append((ctx_id, msg_ctrl, frag))
        off += 4 + pdv_len
    return pdvs if pdvs and off == len(payload) else None


def _decode_dimse_command(cmd_bytes: bytes) -> dict[int, bytes]:
    """Decode Implicit VR Little Endian DIMSE command group (0x0000) elements."""
    elems: dict[int, bytes] = {}
    off = 0
    while off + 8 <= len(cmd_bytes):
        grp, elem, val_len = struct.unpack("<HHI", cmd_bytes[off : off + 8])
        off += 8
        if off + val_len > len(cmd_bytes):
            break
        if grp == 0x0000:
            elems[elem] = cmd_bytes[off : off + val_len]
        off += val_len
    return elems


def _encode_dimse_command(elems: dict[int, bytes]) -> bytes:
    """Encode Implicit VR Little Endian DIMSE command group (0x0000) with CommandGroupLength."""
    body = bytearray()
    for tag in sorted(k for k in elems if k != 0x0000):
        val = elems[tag]
        if len(val) % 2 == 1:
            pad_byte = b"\x00" if tag in (0x0002, 0x1000) else b" "
            val = val + pad_byte
        body.extend(struct.pack("<HHI", 0x0000, tag, len(val)))
        body.extend(val)
    hdr = struct.pack("<HHII", 0x0000, 0x0000, 4, len(body))
    return hdr + bytes(body)


def _uid_bytes(uid: str) -> bytes:
    b = uid.strip("\x00 ").encode("ascii")
    return b + (b"\x00" if len(b) % 2 == 1 else b"")


def _build_dimse_cecho_rq(msg_id: int = 1) -> bytes:
    return _encode_dimse_command(
        {
            0x0002: _uid_bytes(VERIFICATION_SOP_CLASS_UID),
            0x0100: struct.pack("<H", 0x0030),
            0x0110: struct.pack("<H", msg_id),
            0x0800: struct.pack("<H", 0x0101),
        }
    )


def _build_dimse_cecho_rsp(msg_id: int, sop_class_uid: str = VERIFICATION_SOP_CLASS_UID) -> bytes:
    return _encode_dimse_command(
        {
            0x0002: _uid_bytes(sop_class_uid),
            0x0100: struct.pack("<H", 0x8030),
            0x0120: struct.pack("<H", msg_id),
            0x0800: struct.pack("<H", 0x0101),
            0x0900: struct.pack("<H", 0x0000),
        }
    )


def _build_dimse_cstore_rq(sop_class_uid: str, sop_instance_uid: str, msg_id: int = 1) -> bytes:
    return _encode_dimse_command(
        {
            0x0002: _uid_bytes(sop_class_uid),
            0x0100: struct.pack("<H", 0x0001),
            0x0110: struct.pack("<H", msg_id),
            0x0700: struct.pack("<H", 0x0000),
            0x0800: struct.pack("<H", 0x0000),
            0x1000: _uid_bytes(sop_instance_uid),
        }
    )


def _build_dimse_cstore_rsp(
    msg_id: int,
    sop_class_uid: str,
    sop_instance_uid: str,
    status: int = 0x0000,
) -> bytes:
    elems: dict[int, bytes] = {
        0x0002: _uid_bytes(sop_class_uid),
        0x0100: struct.pack("<H", 0x8001),
        0x0120: struct.pack("<H", msg_id),
        0x0800: struct.pack("<H", 0x0101),
        0x0900: struct.pack("<H", status),
    }
    if sop_instance_uid:
        elems[0x1000] = _uid_bytes(sop_instance_uid)
    return _encode_dimse_command(elems)


def _parse_assoc_rq(payload: bytes) -> dict[str, Any]:
    """Parse PS3.8 A-ASSOCIATE-RQ (and legacy compact 20-byte test frames)."""
    if len(payload) < 68:
        calling_ae = payload[4:20].decode("ascii", errors="replace").strip("\x00 ") if len(payload) >= 20 else "UNKNOWN_SCU"
        return {
            "legacy_compact": True,
            "called_ae": "",
            "calling_ae": calling_ae or "UNKNOWN_SCU",
            "presentation_contexts": [],
            "max_pdu_len": MAX_DICOM_PDU_BYTES,
        }

    called_ae = payload[4:20].decode("ascii", errors="replace").strip("\x00 ")
    calling_ae = payload[20:36].decode("ascii", errors="replace").strip("\x00 ")
    contexts: list[dict[str, Any]] = []
    max_pdu_len = 16384

    off = 68
    while off + 4 <= len(payload):
        itype = payload[off]
        ilen = struct.unpack(">H", payload[off + 2 : off + 4])[0]
        off += 4
        if off + ilen > len(payload):
            break
        idata = payload[off : off + ilen]
        off += ilen
        if itype == 0x20 and len(idata) >= 4:
            ctx_id = idata[0]
            abs_uid = ""
            ts_uids: list[str] = []
            soff = 4
            while soff + 4 <= len(idata):
                stype = idata[soff]
                slen = struct.unpack(">H", idata[soff + 2 : soff + 4])[0]
                soff += 4
                if soff + slen > len(idata):
                    break
                sdata = idata[soff : soff + slen]
                soff += slen
                if stype == 0x30:
                    abs_uid = sdata.decode("ascii", errors="replace").strip("\x00 ")
                elif stype == 0x40:
                    ts_uids.append(sdata.decode("ascii", errors="replace").strip("\x00 "))
            contexts.append({"ctx_id": ctx_id, "abstract_syntax": abs_uid, "transfer_syntaxes": ts_uids})
        elif itype == 0x50:
            soff = 0
            while soff + 4 <= len(idata):
                stype = idata[soff]
                slen = struct.unpack(">H", idata[soff + 2 : soff + 4])[0]
                soff += 4
                if soff + slen > len(idata):
                    break
                sdata = idata[soff : soff + slen]
                soff += slen
                if stype == 0x51 and len(sdata) >= 4:
                    max_pdu_len = struct.unpack(">I", sdata[:4])[0]

    return {
        "legacy_compact": False,
        "called_ae": called_ae,
        "calling_ae": calling_ae or "UNKNOWN_SCU",
        "presentation_contexts": contexts,
        "max_pdu_len": max_pdu_len,
    }


def _negotiate_presentation_contexts(
    contexts: list[dict[str, Any]],
) -> tuple[list[tuple[int, int, str]], dict[int, tuple[str, str]]]:
    """Negotiate PS3.8 presentation contexts -> (ac_items, accepted_ctx_map)."""
    ac_items: list[tuple[int, int, str]] = []
    accepted: dict[int, tuple[str, str]] = {}
    for ctx in contexts:
        ctx_id = int(ctx["ctx_id"])
        abs_uid = str(ctx["abstract_syntax"])
        ts_list = list(ctx["transfer_syntaxes"])
        if not _is_supported_abstract_syntax(abs_uid):
            ac_items.append((ctx_id, 3, ts_list[0] if ts_list else IMPLICIT_VR_LE_UID))
            continue
        chosen_ts = ""
        for pref in SUPPORTED_TRANSFER_SYNTAXES:
            if pref in ts_list:
                chosen_ts = pref
                break
        if not chosen_ts:
            ac_items.append((ctx_id, 4, ts_list[0] if ts_list else IMPLICIT_VR_LE_UID))
            continue
        ac_items.append((ctx_id, 0, chosen_ts))
        accepted[ctx_id] = (abs_uid, chosen_ts)
    return ac_items, accepted


def _build_assoc_ac_body(
    called_ae: str,
    calling_ae: str,
    ac_items: list[tuple[int, int, str]],
    *,
    legacy_compact: bool = False,
    server_ae: str = "OATHWARD_SCP",
) -> bytes:
    if legacy_compact:
        return struct.pack(">HH", 1, 0) + server_ae.encode("ascii", errors="replace")[:16].ljust(16, b" ")
    hdr = struct.pack(
        ">HH16s16s32s",
        1,
        0,
        (called_ae or server_ae).encode("ascii", errors="replace")[:16].ljust(16, b" "),
        (calling_ae or "SCU").encode("ascii", errors="replace")[:16].ljust(16, b" "),
        b"\x00" * 32,
    )
    app_ctx = _pack_item(0x10, APP_CONTEXT_UID.encode("ascii"))
    pres_items = bytearray()
    for ctx_id, result, ts_uid in ac_items:
        ts_sub = _pack_item(0x40, ts_uid.encode("ascii"))
        pc_body = struct.pack(">BBBB", ctx_id & 0xFF, 0, result & 0xFF, 0) + ts_sub
        pres_items.extend(_pack_item(0x21, pc_body))
    user_info_sub = (
        _pack_item(0x51, struct.pack(">I", 65536))
        + _pack_item(0x52, OATHWARD_IMPL_CLASS_UID.encode("ascii"))
        + _pack_item(0x55, b"OATHWARD_2_0")
    )
    user_info = _pack_item(0x50, user_info_sub)
    return hdr + app_ctx + bytes(pres_items) + user_info


def _build_assoc_rq_body(
    calling_ae: str,
    called_ae: str,
    contexts: list[tuple[int, str, tuple[str, ...]]],
) -> bytes:
    hdr = struct.pack(
        ">HH16s16s32s",
        1,
        0,
        called_ae.encode("ascii", errors="replace")[:16].ljust(16, b" "),
        calling_ae.encode("ascii", errors="replace")[:16].ljust(16, b" "),
        b"\x00" * 32,
    )
    app_ctx = _pack_item(0x10, APP_CONTEXT_UID.encode("ascii"))
    pres_items = bytearray()
    for ctx_id, abs_uid, ts_uids in contexts:
        subs = _pack_item(0x30, abs_uid.encode("ascii"))
        for ts in ts_uids:
            subs += _pack_item(0x40, ts.encode("ascii"))
        pres_items.extend(_pack_item(0x20, struct.pack(">BBBB", ctx_id & 0xFF, 0, 0, 0) + subs))
    user_info_sub = (
        _pack_item(0x51, struct.pack(">I", 65536))
        + _pack_item(0x52, OATHWARD_IMPL_CLASS_UID.encode("ascii"))
        + _pack_item(0x55, b"OATHWARD_SCU")
    )
    return hdr + app_ctx + bytes(pres_items) + _pack_item(0x50, user_info_sub)


def _parse_assoc_ac_contexts(payload: bytes) -> dict[int, tuple[int, str]]:
    """Parse PS3.8 A-ASSOCIATE-AC Presentation Context Result items (0x21) -> {ctx_id: (result, ts_uid)}."""
    accepted: dict[int, tuple[int, str]] = {}
    if len(payload) < 68:
        return accepted
    off = 68
    while off + 4 <= len(payload):
        itype = payload[off]
        ilen = struct.unpack(">H", payload[off + 2 : off + 4])[0]
        off += 4
        if off + ilen > len(payload):
            break
        idata = payload[off : off + ilen]
        off += ilen
        if itype == 0x21 and len(idata) >= 4:
            ctx_id = idata[0]
            result = idata[2]
            ts_uid = ""
            soff = 4
            while soff + 4 <= len(idata):
                stype = idata[soff]
                slen = struct.unpack(">H", idata[soff + 2 : soff + 4])[0]
                soff += 4
                if soff + slen > len(idata):
                    break
                sdata = idata[soff : soff + slen]
                soff += slen
                if stype == 0x40:
                    ts_uid = sdata.decode("ascii", errors="replace").strip("\x00 ")
            accepted[ctx_id] = (result, ts_uid)
    return accepted


def _encode_dataset_for_ts(ds: Any, transfer_syntax_uid: str) -> bytes:
    """Encode a pydicom Dataset body (no File Meta / no Group 0000) in the negotiated Transfer Syntax."""
    from pydicom.filebase import DicomBytesIO  # noqa: PLC0415
    from pydicom.filewriter import write_dataset  # noqa: PLC0415

    bio = DicomBytesIO()
    bio.is_implicit_VR = transfer_syntax_uid == IMPLICIT_VR_LE_UID
    bio.is_little_endian = transfer_syntax_uid != EXPLICIT_VR_BE_UID
    # Filter out any stray command group (0x0000) or file meta group (0x0002) elements
    clean_ds = ds.copy()
    for grp_tag in [t for t in list(clean_ds.keys()) if t.group in (0x0000, 0x0002)]:
        del clean_ds[grp_tag]
    write_dataset(bio, clean_ds)
    return bio.getvalue()


def _wrap_raw_dataset_as_part10(
    raw_bytes: bytes,
    *,
    transfer_syntax_uid: str = EXPLICIT_VR_LE_UID,
    sop_class_uid: str = "",
    sop_instance_uid: str = "",
) -> bytes:
    """Ensure raw DIMSE C-STORE dataset bytes carry valid DICOM Part-10 File Meta for pydicom 3.x."""
    if len(raw_bytes) >= 132 and raw_bytes[128:132] == b"DICM":
        return raw_bytes
    from pydicom.dataset import FileMetaDataset  # noqa: PLC0415
    from pydicom.filewriter import write_file_meta_info  # noqa: PLC0415
    from pydicom.uid import UID, generate_uid  # noqa: PLC0415

    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = UID(sop_class_uid or "1.2.840.10008.5.1.4.1.1.7")
    fm.MediaStorageSOPInstanceUID = UID(sop_instance_uid or generate_uid())
    fm.TransferSyntaxUID = UID(transfer_syntax_uid or EXPLICIT_VR_LE_UID)
    fm.ImplementationClassUID = UID(OATHWARD_IMPL_CLASS_UID)

    out = io.BytesIO()
    out.write(b"\x00" * 128)
    out.write(b"DICM")
    write_file_meta_info(out, fm)
    out.write(raw_bytes)
    part10 = out.getvalue()

    # If SOPClass/SOPInstance weren't passed in DIMSE header, fill them from decoded body when available
    if not sop_class_uid or not sop_instance_uid:
        import pydicom  # noqa: PLC0415

        try:
            ds_parsed = pydicom.dcmread(io.BytesIO(part10), stop_before_pixels=True, force=True)
            sc = sop_class_uid or str(getattr(ds_parsed, "SOPClassUID", "") or "")
            si = sop_instance_uid or str(getattr(ds_parsed, "SOPInstanceUID", "") or "")
            if sc or si:
                fm2 = FileMetaDataset()
                fm2.MediaStorageSOPClassUID = UID(sc or "1.2.840.10008.5.1.4.1.1.7")
                fm2.MediaStorageSOPInstanceUID = UID(si or str(fm.MediaStorageSOPInstanceUID))
                fm2.TransferSyntaxUID = UID(transfer_syntax_uid or EXPLICIT_VR_LE_UID)
                fm2.ImplementationClassUID = UID(OATHWARD_IMPL_CLASS_UID)
                out2 = io.BytesIO()
                out2.write(b"\x00" * 128)
                out2.write(b"DICM")
                write_file_meta_info(out2, fm2)
                out2.write(raw_bytes)
                return out2.getvalue()
        except Exception as exc:
            _LOGGER.debug("DICOM FileMeta repack fallback skipped: %s", exc)
    return part10


class DICOMCStoreServer:
    """Live DICOM Upper-Layer TCP C-STORE / C-ECHO SCP sanitizing DICOM streams on arrival."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        ae_title: str = "OATHWARD_SCP",
        secret_bytes: bytes | None = None,
        intrusion_guard: IoMTIntrusionGuard | None = None,
        *,
        secret_key: bytes | str | None = None,
        backend: str = "pure_python",
    ) -> None:
        self.ae_title = ae_title
        self.secret_bytes = _resolve_secret(secret_bytes, secret_key, purpose="orthanc-dicom-scp")
        self.backend = str(backend or "pure_python").strip().lower()
        if self.backend not in ("pure_python", "pynetdicom"):
            raise ValueError(f"Unsupported DICOM SCP backend: {backend!r}")
        self._owns_guard = intrusion_guard is None
        self.intrusion_guard = intrusion_guard if intrusion_guard is not None else IoMTIntrusionGuard()
        self.received_studies: list[dict[str, Any]] = []
        self._study_seq: int = 0
        self.echo_count: int = 0
        self._lock = threading.Lock()
        self._pynet_server: Any = None
        self._server: Any = None
        self._thread: threading.Thread | None = None

        try:
            if self.backend == "pynetdicom":
                self._init_pynetdicom(host, port)
            else:
                self._init_pure_python(host, port)
        except Exception:
            if self._owns_guard and self.intrusion_guard is not None:
                self.intrusion_guard.close()
            raise

    def _process_received_dicom(
        self,
        dcm_bytes: bytes,
        *,
        client_ip: str,
        transfer_syntax_uid: str = EXPLICIT_VR_LE_UID,
        sop_class_uid: str = "",
        sop_instance_uid: str = "",
    ) -> bool:
        part10_bytes = _wrap_raw_dataset_as_part10(
            dcm_bytes,
            transfer_syntax_uid=transfer_syntax_uid,
            sop_class_uid=sop_class_uid,
            sop_instance_uid=sop_instance_uid,
        )
        raw_scan = part10_bytes.decode("latin-1", errors="ignore")
        canary_chk = self.intrusion_guard.inspect_event(
            client_id=client_ip,
            protocol="dicom_cstore",
            payload_text=raw_scan,
            allow_binary_nulls=True,
            count_burst=False,
        )
        if not canary_chk["allowed"]:
            return False
        try:
            with self._lock:
                self._study_seq += 1
                inst_seq = self._study_seq
            res = handle_orthanc_webhook(
                part10_bytes,
                self.secret_bytes,
                instance_id=f"cstore-{inst_seq}",
            )
        except Exception:
            self.intrusion_guard.inspect_event(
                client_id=client_ip,
                protocol="dicom_cstore",
                payload_text="\x00malformed_dicom_body",
                count_burst=False,
            )
            return False
        res["source"] = "dicom_cstore_tcp"
        with self._lock:
            self.received_studies.append(res)
        return True

    def _init_pure_python(self, host: str, port: int) -> None:
        parent = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(4.0)
                client_ip = str(self.client_address[0]) if self.client_address else "unknown"
                dcm_chunks = bytearray()
                cmd_chunks = bytearray()
                pending_cstore: dict[str, Any] | None = None
                accepted_ctx: dict[int, tuple[str, str]] = {}
                last_data_ctx_id: int | None = None

                while True:
                    hdr = _recv_exact(self.request, 6)
                    if len(hdr) < 6:
                        break
                    pdu_type, _resv, pdu_len = struct.unpack(">BBI", hdr)
                    pdu_chk = parent.intrusion_guard.inspect_event(
                        client_id=client_ip,
                        protocol="dicom_cstore",
                        dicom_pdu_type=pdu_type,
                        dicom_pdu_len=pdu_len,
                        count_burst=(pdu_type == PDU_ASSOC_RQ),
                    )
                    if not pdu_chk["allowed"]:
                        if pdu_type == PDU_ASSOC_RQ:
                            self.request.sendall(_pack_pdu(PDU_ASSOC_RJ, b"\x00\x01\x01\x03"))
                        break
                    if pdu_len > MAX_DICOM_PDU_BYTES:
                        break
                    payload = _recv_exact(self.request, pdu_len)
                    if len(payload) < pdu_len:
                        break

                    if pdu_type == PDU_ASSOC_RQ:
                        arq = _parse_assoc_rq(payload)
                        calling_ae = arq["calling_ae"]
                        ae_chk = parent.intrusion_guard.inspect_event(
                            client_id=client_ip,
                            protocol="dicom_cstore",
                            ae_title=calling_ae,
                            count_burst=False,
                        )
                        if not ae_chk["allowed"]:
                            self.request.sendall(_pack_pdu(PDU_ASSOC_RJ, b"\x00\x01\x01\x03"))
                            break

                        if arq["legacy_compact"]:
                            ac_body = _build_assoc_ac_body(
                                arq["called_ae"], calling_ae, [], legacy_compact=True, server_ae=parent.ae_title
                            )
                            self.request.sendall(_pack_pdu(PDU_ASSOC_AC, ac_body))
                        else:
                            ac_items, accepted_ctx = _negotiate_presentation_contexts(arq["presentation_contexts"])
                            if arq["presentation_contexts"] and not accepted_ctx:
                                # Reject association when zero Presentation Contexts are acceptable
                                self.request.sendall(_pack_pdu(PDU_ASSOC_RJ, b"\x00\x01\x01\x01"))
                                break
                            ac_body = _build_assoc_ac_body(
                                arq["called_ae"], calling_ae, ac_items, legacy_compact=False, server_ae=parent.ae_title
                            )
                            self.request.sendall(_pack_pdu(PDU_ASSOC_AC, ac_body))

                    elif pdu_type == PDU_P_DATA_TF:
                        pdvs = _parse_pdv_items(payload)
                        if pdvs is None:
                            # Backward-compatible raw stream fallback when not PDV-framed
                            dcm_chunks.extend(payload)
                            continue

                        for ctx_id, msg_ctrl, frag in pdvs:
                            is_cmd = bool(msg_ctrl & 0x01)
                            is_last = bool(msg_ctrl & 0x02)
                            if is_cmd:
                                cmd_chunks.extend(frag)
                                if not is_last:
                                    continue
                                cmd_elems = _decode_dimse_command(bytes(cmd_chunks))
                                cmd_chunks.clear()
                                cmd_field = (
                                    struct.unpack("<H", cmd_elems[0x0100][:2])[0]
                                    if 0x0100 in cmd_elems and len(cmd_elems[0x0100]) >= 2
                                    else 0
                                )
                                msg_id = (
                                    struct.unpack("<H", cmd_elems[0x0110][:2])[0]
                                    if 0x0110 in cmd_elems and len(cmd_elems[0x0110]) >= 2
                                    else 1
                                )
                                sop_cls = (
                                    cmd_elems[0x0002].decode("ascii", errors="replace").strip("\x00 ")
                                    if 0x0002 in cmd_elems
                                    else ""
                                )
                                sop_inst = (
                                    cmd_elems[0x1000].decode("ascii", errors="replace").strip("\x00 ")
                                    if 0x1000 in cmd_elems
                                    else ""
                                )

                                if cmd_field == 0x0030:  # C-ECHO-RQ
                                    with parent._lock:
                                        parent.echo_count += 1
                                    rsp = _build_dimse_cecho_rsp(msg_id, sop_cls or VERIFICATION_SOP_CLASS_UID)
                                    self.request.sendall(_pack_pdv_pdu(ctx_id, 0x03, rsp))
                                elif cmd_field == 0x0001:  # C-STORE-RQ
                                    pending_cstore = {
                                        "ctx_id": ctx_id,
                                        "msg_id": msg_id,
                                        "sop_class_uid": sop_cls,
                                        "sop_instance_uid": sop_inst,
                                    }
                                    dcm_chunks.clear()
                            else:
                                last_data_ctx_id = ctx_id
                                dcm_chunks.extend(frag)
                                if is_last and pending_cstore is not None:
                                    _, ts_uid = accepted_ctx.get(
                                        pending_cstore["ctx_id"], ("", EXPLICIT_VR_LE_UID)
                                    )
                                    ok = parent._process_received_dicom(
                                        bytes(dcm_chunks),
                                        client_ip=client_ip,
                                        transfer_syntax_uid=ts_uid,
                                        sop_class_uid=pending_cstore["sop_class_uid"],
                                        sop_instance_uid=pending_cstore["sop_instance_uid"],
                                    )
                                    dcm_chunks.clear()
                                    rsp = _build_dimse_cstore_rsp(
                                        pending_cstore["msg_id"],
                                        pending_cstore["sop_class_uid"],
                                        pending_cstore["sop_instance_uid"],
                                        status=0x0000 if ok else 0xC000,
                                    )
                                    self.request.sendall(_pack_pdv_pdu(pending_cstore["ctx_id"], 0x03, rsp))
                                    pending_cstore = None

                    elif pdu_type == PDU_RELEASE_RQ:
                        self.request.sendall(_pack_pdu(PDU_RELEASE_RP, b"\x00\x00\x00\x00"))
                        break
                    elif pdu_type == PDU_ABORT:
                        break

                if dcm_chunks and pending_cstore is None:
                    _, ts_uid = accepted_ctx.get(last_data_ctx_id or -1, ("", EXPLICIT_VR_LE_UID))
                    parent._process_received_dicom(
                        bytes(dcm_chunks),
                        client_ip=client_ip,
                        transfer_syntax_uid=ts_uid,
                    )

        class _TCPServer(socketserver.ThreadingTCPServer):
            allow_reuse_address = True

        self._server = _TCPServer((host, port), _Handler)
        self.host, self.port = self._server.server_address[:2]

    def _init_pynetdicom(self, host: str, port: int) -> None:
        from pynetdicom import AE, AllStoragePresentationContexts, VerificationPresentationContexts, evt  # noqa: PLC0415

        parent = self
        ae = AE(ae_title=self.ae_title)
        ae.supported_contexts = list(VerificationPresentationContexts) + list(AllStoragePresentationContexts)

        def _on_assoc_req(event: Any) -> None:
            client_ip = str(getattr(event.assoc.requestor, "address", "unknown"))
            calling_ae = str(getattr(event.assoc.requestor, "ae_title", "UNKNOWN_SCU")).strip()
            chk1 = parent.intrusion_guard.inspect_event(
                client_id=client_ip, protocol="dicom_cstore", dicom_pdu_type=PDU_ASSOC_RQ, count_burst=True
            )
            chk2 = parent.intrusion_guard.inspect_event(
                client_id=client_ip, protocol="dicom_cstore", ae_title=calling_ae, count_burst=False
            )
            if not (chk1["allowed"] and chk2["allowed"]):
                event.assoc.abort()

        def _on_echo(event: Any) -> int:
            with parent._lock:
                parent.echo_count += 1
            return 0x0000

        def _on_store(event: Any) -> int:
            client_ip = str(getattr(event.assoc.requestor, "address", "unknown"))
            ds = event.dataset
            ds.file_meta = event.file_meta
            buf = io.BytesIO()
            ds.save_as(buf, enforce_file_format=True)
            ok = parent._process_received_dicom(buf.getvalue(), client_ip=client_ip)
            return 0x0000 if ok else 0xC000

        self._pynet_ae = ae
        self._pynet_handlers = [
            (evt.EVT_REQUESTED, _on_assoc_req),
            (evt.EVT_C_ECHO, _on_echo),
            (evt.EVT_C_STORE, _on_store),
        ]
        self._pynet_bind = (host, port)
        self.host = host
        self.port = port

    def start(self) -> None:
        if self.backend == "pynetdicom":
            try:
                self._pynet_server = self._pynet_ae.start_server(
                    self._pynet_bind,
                    block=False,
                    evt_handlers=self._pynet_handlers,
                )
            except Exception:
                if self._owns_guard and self.intrusion_guard is not None:
                    self.intrusion_guard.close()
                raise
            addr = self._pynet_server.server_address
            self.host, self.port = str(addr[0]), int(addr[1])
            return
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        try:
            with self._lock:
                pynet_srv = self._pynet_server
                self._pynet_server = None
                tcp_srv = self._server
                self._server = None
                th = self._thread
                self._thread = None
            if pynet_srv is not None:
                pynet_srv.shutdown()
                pynet_srv.server_close()
            elif tcp_srv is not None:
                if th is not None:
                    tcp_srv.shutdown()
                    th.join(timeout=1.0)
                tcp_srv.server_close()
        finally:
            if self._owns_guard and self.intrusion_guard is not None:
                self.intrusion_guard.close()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> DICOMCStoreServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def send_dicom_cecho(
    host: str,
    port: int,
    calling_ae: str = "HOSP_SCU",
    called_ae: str = "OATHWARD_SCP",
    *,
    use_pynetdicom: bool = False,
) -> dict[str, Any]:
    """Send a DICOM DIMSE C-ECHO verification request over PS3.8 PDUs (or pynetdicom SCU)."""
    if use_pynetdicom:
        from pynetdicom import AE  # noqa: PLC0415
        from pynetdicom.sop_class import Verification  # noqa: PLC0415

        ae = AE(ae_title=calling_ae)
        ae.add_requested_context(Verification)
        assoc = ae.associate(host, port, ae_title=called_ae)
        if not assoc.is_established:
            return {"accepted": False, "rejected": assoc.is_rejected, "echo_status": None, "released": False}
        status = assoc.send_c_echo()
        assoc.release()
        code = int(getattr(status, "Status", -1)) if status is not None else -1
        return {"accepted": True, "rejected": False, "echo_status": code, "released": True}

    with socket.create_connection((host, port), timeout=5.0) as sock:
        rq_body = _build_assoc_rq_body(
            calling_ae,
            called_ae,
            [(1, VERIFICATION_SOP_CLASS_UID, (EXPLICIT_VR_LE_UID, IMPLICIT_VR_LE_UID))],
        )
        sock.sendall(_pack_pdu(PDU_ASSOC_RQ, rq_body))
        hdr = _recv_exact(sock, 6)
        if len(hdr) < 6:
            return {"accepted": False, "rejected": False, "echo_status": None, "released": False}
        pdu_type, _, pdu_len = struct.unpack(">BBI", hdr)
        _ = _recv_exact(sock, pdu_len)
        if pdu_type == PDU_ASSOC_RJ:
            return {"accepted": False, "rejected": True, "pdu_type": PDU_ASSOC_RJ, "echo_status": None, "released": False}
        if pdu_type != PDU_ASSOC_AC:
            return {"accepted": False, "rejected": False, "pdu_type": pdu_type, "echo_status": None, "released": False}

        sock.sendall(_pack_pdv_pdu(1, 0x03, _build_dimse_cecho_rq(msg_id=1)))
        rhdr = _recv_exact(sock, 6)
        echo_status = None
        if len(rhdr) == 6:
            ptype, _, plen = struct.unpack(">BBI", rhdr)
            ppay = _recv_exact(sock, plen)
            if ptype == PDU_P_DATA_TF:
                pdvs = _parse_pdv_items(ppay) or []
                cmd_bytes = b"".join(frag for _cid, flags, frag in pdvs if flags & 0x01)
                elems = _decode_dimse_command(cmd_bytes)
                if 0x0900 in elems and len(elems[0x0900]) >= 2:
                    echo_status = struct.unpack("<H", elems[0x0900][:2])[0]

        sock.sendall(_pack_pdu(PDU_RELEASE_RQ, b"\x00\x00\x00\x00"))
        rel_hdr = _recv_exact(sock, 6)
        released = False
        if len(rel_hdr) == 6:
            rp_type, _, rp_len = struct.unpack(">BBI", rel_hdr)
            _ = _recv_exact(sock, rp_len)
            released = rp_type == PDU_RELEASE_RP
        return {"accepted": True, "rejected": False, "echo_status": echo_status, "released": released}


def send_dicom_cstore(
    host: str,
    port: int,
    dicom_bytes: bytes,
    calling_ae: str = "HOSP_SCU",
    called_ae: str = "OATHWARD_SCP",
    *,
    use_pynetdicom: bool = False,
) -> dict[str, Any]:
    """Transmit DICOM bytes over real PS3.8 PDVs + DIMSE C-STORE-RQ (or pynetdicom SCU)."""
    import pydicom  # noqa: PLC0415

    ds = pydicom.dcmread(io.BytesIO(dicom_bytes), force=True)
    sop_class = str(getattr(ds, "SOPClassUID", "1.2.840.10008.5.1.4.1.1.1.1"))
    sop_inst = str(getattr(ds, "SOPInstanceUID", "1.2.826.0.1.3680043.10.1024.1"))
    ts_uid = (
        str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", EXPLICIT_VR_LE_UID))
        or EXPLICIT_VR_LE_UID
    )

    if use_pynetdicom:
        from pynetdicom import AE  # noqa: PLC0415

        ae = AE(ae_title=calling_ae)
        ae.add_requested_context(sop_class, [ts_uid, EXPLICIT_VR_LE_UID, IMPLICIT_VR_LE_UID])
        assoc = ae.associate(host, port, ae_title=called_ae)
        if not assoc.is_established:
            return {"accepted": False, "rejected": assoc.is_rejected, "released": False}
        status = assoc.send_c_store(ds)
        assoc.release()
        code = int(getattr(status, "Status", -1)) if status is not None else -1
        return {
            "accepted": True,
            "rejected": False,
            "released": True,
            "cstore_status": code,
            "bytes_sent": len(dicom_bytes),
        }

    with socket.create_connection((host, port), timeout=5.0) as sock:
        rq_body = _build_assoc_rq_body(
            calling_ae,
            called_ae,
            [(1, sop_class, (ts_uid, EXPLICIT_VR_LE_UID, IMPLICIT_VR_LE_UID))],
        )
        sock.sendall(_pack_pdu(PDU_ASSOC_RQ, rq_body))
        hdr = _recv_exact(sock, 6)
        if len(hdr) < 6:
            return {"accepted": False, "rejected": False, "released": False}
        pdu_type, _, pdu_len = struct.unpack(">BBI", hdr)
        ac_payload = _recv_exact(sock, pdu_len)
        if pdu_type == PDU_ASSOC_RJ:
            return {"accepted": False, "rejected": True, "pdu_type": PDU_ASSOC_RJ, "released": False}
        if pdu_type != PDU_ASSOC_AC:
            return {"accepted": False, "rejected": False, "pdu_type": pdu_type, "released": False}

        # Encode dataset strictly in the Transfer Syntax negotiated by the SCP in A-ASSOCIATE-AC
        ac_ctxs = _parse_assoc_ac_contexts(ac_payload)
        neg_res, neg_ts = ac_ctxs.get(1, (0, ts_uid))
        if ac_ctxs and neg_res != 0:
            sock.sendall(_pack_pdu(PDU_RELEASE_RQ, b"\x00\x00\x00\x00"))
            return {"accepted": False, "rejected": True, "released": False, "ctx_result": neg_res}
        effective_ts = neg_ts or ts_uid
        wire_dataset = _encode_dataset_for_ts(ds, effective_ts)

        # Send DIMSE C-STORE-RQ command PDV (ctx=1, cmd+last=0x03)
        sock.sendall(_pack_pdv_pdu(1, 0x03, _build_dimse_cstore_rq(sop_class, sop_inst, msg_id=1)))

        # Stream dataset bytes in 16 KiB PDV-framed P-DATA-TF chunks
        chunk_sz = 16384
        total_len = len(wire_dataset)
        for off in range(0, total_len, chunk_sz):
            is_last = (off + chunk_sz) >= total_len
            sock.sendall(_pack_pdv_pdu(1, 0x02 if is_last else 0x00, wire_dataset[off : off + chunk_sz]))

        # Wait for C-STORE-RSP P-DATA-TF before A-RELEASE-RQ
        cstore_status = None
        shdr = _recv_exact(sock, 6)
        if len(shdr) == 6:
            stype, _, slen = struct.unpack(">BBI", shdr)
            spay = _recv_exact(sock, slen)
            if stype == PDU_P_DATA_TF:
                pdvs = _parse_pdv_items(spay) or []
                cmd_bytes = b"".join(frag for _cid, flags, frag in pdvs if flags & 0x01)
                elems = _decode_dimse_command(cmd_bytes)
                if 0x0900 in elems and len(elems[0x0900]) >= 2:
                    cstore_status = struct.unpack("<H", elems[0x0900][:2])[0]

        sock.sendall(_pack_pdu(PDU_RELEASE_RQ, b"\x00\x00\x00\x00"))
        rhdr = _recv_exact(sock, 6)
        if len(rhdr) < 6:
            return {
                "accepted": True,
                "rejected": False,
                "released": False,
                "aborted": True,
                "cstore_status": cstore_status,
                "bytes_sent": len(wire_dataset),
            }
        rp_type, _, rp_len = struct.unpack(">BBI", rhdr)
        _ = _recv_exact(sock, rp_len)
        return {
            "accepted": True,
            "rejected": False,
            "released": rp_type == PDU_RELEASE_RP,
            "cstore_status": cstore_status,
            "bytes_sent": len(wire_dataset),
        }
