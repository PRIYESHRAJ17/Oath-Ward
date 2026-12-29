"""OathWard Multimodal Zero-Trust Shield (Images/Rx, PDFs, DICOM, CXR/ECG Biometrics, Audio, Entity Graph, C2PA)."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "CrossModalEntityGraph": "src.multimodal.entity_graph",
    "clean_crumpled_rx_image": "src.multimodal.document_pipeline",
    "create_media_provenance_manifest": "src.multimodal.provenance",
    "deidentify_12lead_ecg": "src.multimodal.medical_imaging",
    "deidentify_cxr_biometrics": "src.multimodal.medical_imaging",
    "detect_and_destroy_qr_barcodes": "src.multimodal.document_pipeline",
    "sanitize_clinical_audio": "src.multimodal.audio_pipeline",
    "sanitize_clinical_image": "src.multimodal.document_pipeline",
    "sanitize_clinical_pdf": "src.multimodal.document_pipeline",
    "scrub_dicom_bytes": "src.multimodal.medical_imaging",
    "synthesize_test_12lead_ecg": "src.multimodal.medical_imaging",
    "synthesize_test_clinical_wav": "src.multimodal.audio_pipeline",
    "synthesize_test_dicom": "src.multimodal.medical_imaging",
    "verify_media_provenance_manifest": "src.multimodal.provenance",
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
