"""OathWard Pillar #2 — Cross-Hospital Federated Disease Surveillance, Disease X Radar, AMR & PvPI."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "Prio3ClientSubmission": "src.surveillance.prio3_vdaf",
    "build_signed_ihip_idsp_alert": "src.surveillance.ihip_export",
    "detect_disease_x_novelty": "src.surveillance.disease_x",
    "prio3_aggregate_submissions": "src.surveillance.prio3_vdaf",
    "prio3_client_encode": "src.surveillance.prio3_vdaf",
    "prio3_verify_submission_snip": "src.surveillance.prio3_vdaf",
    "run_cusum_detector": "src.surveillance.aberration",
    "run_dp_ears_c1_c2_c3": "src.surveillance.aberration",
    "run_ecdh_oprf_psi_ca": "src.surveillance.psi_dedup",
    "run_federated_amr_radar": "src.surveillance.amr_pvpi",
    "run_federated_pvpi_adr_radar": "src.surveillance.amr_pvpi",
    "run_flexible_farrington_monsoon": "src.surveillance.aberration",
    "run_spacetime_scan_statistic": "src.surveillance.aberration",
    "verify_ihip_idsp_alert": "src.surveillance.ihip_export",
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
