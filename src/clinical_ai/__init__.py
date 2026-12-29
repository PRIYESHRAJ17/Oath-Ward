"""OathWard Pillar #1 — Privacy-Safe Data Pipeline for Indian Clinical AI."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "SafeClinicalCopilotProxy": "src.clinical_ai.copilot_mcp",
    "audit_causal_treatment_effect": "src.clinical_ai.fidelity_causal_fairness",
    "audit_fairness_and_rare_disease": "src.clinical_ai.fidelity_causal_fairness",
    "evaluate_clinical_mcp_gateway": "src.clinical_ai.copilot_mcp",
    "evaluate_ml_fidelity_twin": "src.clinical_ai.fidelity_causal_fairness",
    "export_abdm_nrces_fhir_bundle": "src.clinical_ai.exporters",
    "export_omop_cdm_parquet": "src.clinical_ai.exporters",
    "generate_cdsco_samd_and_ropa_dossier": "src.clinical_ai.exporters",
    "generate_croissant_and_aikosh_cards": "src.clinical_ai.exporters",
    "generate_dp_synthetic_twin": "src.clinical_ai.synthetic_twin",
    "generate_synthetic_clinical_cohort": "src.clinical_ai.fidelity_causal_fairness",
    "match_federated_clinical_trial": "src.clinical_ai.federated_trials",
    "normalize_clinical_concepts": "src.clinical_ai.ontology",
    "run_dlg_gradient_leakage_attack": "src.clinical_ai.federated_ml",
    "run_mia_ept_audit": "src.clinical_ai.synthetic_twin",
    "shift_ist_timestamps_preserving_intervals": "src.clinical_ai.ontology",
    "train_federated_3hospital_dp_ml": "src.clinical_ai.federated_ml",
    "verify_clinical_safety_invariants": "src.clinical_ai.safety_gate",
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
