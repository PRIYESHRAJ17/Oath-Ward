"""OathWard Post-Quantum Cryptographic Governance & DPDP Rules 2025 Engine (Layer 6)."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "POLICY_PRESETS": "src.governance.dpdp_engine",
    "STATUTORY_RETENTION_CARVE_OUTS": "src.governance.dpdp_engine",
    "HybridKEMKeypair": "src.governance.pq_crypto",
    "HybridSigningKeypair": "src.governance.pq_crypto",
    "PQBreakGlassVault": "src.governance.break_glass",
    "PQWormAuditLedger": "src.governance.worm_ledger",
    "cascade_erasure_orchestrator": "src.governance.dpdp_engine",
    "embed_recipient_watermark": "src.governance.watermark",
    "evaluate_policy_and_sdf_dpia": "src.governance.dpdp_engine",
    "execute_rule8_erasure_and_miau_certificate": "src.governance.dpdp_engine",
    "generate_privacy_passport": "src.governance.privacy_passport",
    "generate_tee_tpm_attestation_quote": "src.governance.worm_ledger",
    "get_default_pq_signer": "src.governance.pq_crypto",
    "hybrid_kem_encrypt": "src.governance.pq_crypto",
    "mint_dual_consent_artifact": "src.governance.dpdp_engine",
    "pedersen_commit": "src.governance.zk_proofs",
    "prove_range_nonnegative": "src.governance.zk_proofs",
    "prove_zero_opening": "src.governance.zk_proofs",
    "prove_zk_compliance_and_dp": "src.governance.zk_proofs",
    "shamir_reconstruct_2_of_3": "src.governance.break_glass",
    "shamir_split_2_of_3": "src.governance.break_glass",
    "trace_leaked_dataset": "src.governance.watermark",
    "validate_dual_consent_artifact": "src.governance.dpdp_engine",
    "verify_hybrid_json_signature": "src.governance.pq_crypto",
    "verify_hybrid_signature": "src.governance.pq_crypto",
    "verify_range_nonnegative": "src.governance.zk_proofs",
    "verify_zero_opening": "src.governance.zk_proofs",
    "verify_zk_compliance_and_dp": "src.governance.zk_proofs",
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
