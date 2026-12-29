"""OathWard Live Hospital Protocol Shield (HL7 v2 MLLP, Orthanc/DICOM C-STORE, ABDM/NHCX FHIR Proxy, Watched Folder & USB Kiosk)."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "ABDMFHIRProxyServer": "src.protocols.abdm_fhir_proxy",
    "DEFAULT_STG_SCHEDULE": "src.protocols.nhcx_shield",
    "DICOMCStoreServer": "src.protocols.orthanc_dicom",
    "HL7MLLPServer": "src.protocols.hl7_mllp",
    "IoMTIntrusionGuard": "src.protocols.iomt_defense",
    "WatchedFolderDaemon": "src.protocols.watched_folder",
    "adjudicate_nhcx_claim_shield": "src.protocols.nhcx_shield",
    "frame_mllp": "src.protocols.hl7_mllp",
    "handle_orthanc_webhook": "src.protocols.orthanc_dicom",
    "process_single_drop_file": "src.protocols.watched_folder",
    "run_usb_kiosk_batch": "src.protocols.watched_folder",
    "sanitize_fhir_r4_payload": "src.protocols.abdm_fhir_proxy",
    "sanitize_hl7_v2_message": "src.protocols.hl7_mllp",
    "send_dicom_cstore": "src.protocols.orthanc_dicom",
    "send_mllp_message": "src.protocols.hl7_mllp",
    "unframe_mllp": "src.protocols.hl7_mllp",
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
