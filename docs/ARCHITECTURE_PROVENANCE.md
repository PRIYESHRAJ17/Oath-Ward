# OathWard — Judge Claims, Provenance & Limitations Matrix

**Team:** Knight Rebels  
**System:** OathWard Sovereign Clinical Privacy, Clinical AI Governance & Federated Outbreak Surveillance Engine  
**Compliance Target:** Digital Personal Data Protection (DPDP) Act 2023 & DPDP Rules 2025 (**Gazette G.S.R. 846(E)**), CERT-In 2022 Directions, ABDM/NHCX FHIR R4, CDSCO SaMD  
**API Surface:** `42` `/api/v2/*` endpoints (`5 GET`, `37 POST` across `41` unique paths; see `docs/OATHWARD_API_V2_OPENAPI.json` and `docs/OathWard_Postman_Collection.json`)  
**Offline Model Cache:** `12` local files (`391,937,709` bytes / `373.78 MiB`, SHA-256 verified in `models/manifest.json`)

> **Verification Ethos:** Every claim below maps directly to real source code and executable pytest suites in this repository. Zero fabricated benchmarks, zero silent software-vs-hardware conflation, and explicit disclosure of every laptop/lab limitation.

---

## 1. End-to-End Architecture Diagram (Layers 0–9)

```mermaid
flowchart TB
    subgraph L0["Layer 0 — Zero-Trust Runtime & Egress Boundary"]
        A0["AirGapSocketGuard + TaintedPHI / SanitizerGate\nsrc/security/airgap.py · src/security/taint.py"]
        A1["Encrypted/Unreadable Pre-Decode Reject + Key Derivation\nsrc/ingest.py · src/secure.py"]
        A2["Canary Circuit Breaker + Dual-Clock CERT-In 6h / DPDP 72h\nsrc/security/canary.py · src/security/breach.py"]
    end

    subgraph L1["Layer 1 — Live Hospital Protocols & IoMT Defense"]
        P1["HL7 v2.5.1 MLLP TCP Interceptor\nsrc/protocols/hl7_mllp.py"]
        P2["ABDM/NHCX FHIR R4 Proxy (HTTPS/mTLS + SSRF Guard)\nsrc/protocols/abdm_fhir_proxy.py"]
        P3["Orthanc DICOM Webhook & pynetdicom DIMSE C-STORE/C-ECHO\nsrc/protocols/orthanc_dicom.py"]
        P4["Zero-PHI NHCX Claim Fraud/STG Shield (ECDH-OPRF)\nsrc/protocols/nhcx_shield.py"]
        P5["AIIMS-Defense Honeytoken & IoMT Intrusion Tripwire\nsrc/protocols/iomt_defense.py"]
        P6["Watched Folder Daemon & USB Kiosk\nsrc/protocols/watched_folder.py"]
    end

    subgraph L2["Layer 2 — Offline Multimodal & Trilingual (EN/HI/KN) Core"]
        M1["Offline Neural Models (Lazy-Loaded, models/manifest.json)\nWhisper tiny · XLM-R INT8 PII NER · PP-OCRv3 HI/KN"]
        M2["DICOM PS3.15 + Pixel HUD + CXR/12-Lead ECG A14\nsrc/multimodal/medical_imaging.py"]
        M3["Audio Bleep/Mute + VoicePrivacy DSP\nsrc/multimodal/audio_pipeline.py"]
        M4["PDF Vector + DOCX/XLSX + QR/Stamp + Stego A15\nsrc/multimodal/document_pipeline.py · src/security/prompt_firewall.py"]
        M5["Trilingual Sanitizer, SORV, DIRI, Pediatric Sec 9 & HITL\nsrc/indic/trilingual.py · src/indic/ner_onnx.py · src/indic/contextual_firewall.py · src/indic/hitl_queue.py · src/indic/surrogate.py · src/security/pediatric_gate.py"]
        M6["C2PA-Style PQ Media Provenance\nsrc/multimodal/provenance.py"]
    end

    subgraph L3["Layer 3 — Pillar #1 Clinical AI Pipeline & Safety Gate"]
        C1["Clinical Ontology Normalization & IST Interval Shift\nsrc/clinical_ai/ontology.py"]
        C2["ML Fidelity Twin, Doubly-Robust AIPW ATE (A16) & Fairness (A13)\nsrc/clinical_ai/fidelity_causal_fairness.py"]
        C3["DP Synthetic Twin & MIA-EPT (A12)\nsrc/clinical_ai/synthetic_twin.py"]
        C4["Clinical Safety Invariant Gate (Negation/Dose/Allergy/Panic Labs)\nsrc/clinical_ai/safety_gate.py"]
        C5["Safe Copilot Proxy & MCP/RAG Firewall (A17)\nsrc/clinical_ai/copilot_mcp.py"]
        C6["3-Hospital DP-SGD Federated ML + A19 DLG/iDLG Defense\nsrc/clinical_ai/federated_ml.py"]
        C7["OMOP CDM v5.4 Parquet · Croissant 1.0 · AIKosh/MIDAS/BODH · CDSCO RoPA\nsrc/clinical_ai/exporters.py"]
    end

    subgraph L4["Layer 4 — Formal Privacy & 19-Attack Red-Team Lab"]
        F1["k/l/t Audit · FFT-PLD Gaussian DP · 3D Pareto\nsrc/privacy_engine/formal_privacy.py"]
        F2["SQLite HMAC-Chained EpsilonBank & Zero-Export Sandbox (429 Lockout)\nsrc/privacy_engine/formal_privacy.py"]
        F3["Automated 19-Attack Adversarial Suite (A1–A19)\nsrc/redteam/suite.py"]
    end

    subgraph L5["Layer 5 — Pillar #2 Federated Surveillance & Disease X"]
        S1["ECDH-OPRF PSI-CA + Chaum-Pedersen DLEQ\nsrc/surveillance/psi_dedup.py"]
        S2["IETF Prio3 VDAF + FLP-SNIP Byzantine Defense (A18)\nsrc/surveillance/prio3_vdaf.py"]
        S3["DP-EARS C1/C2/C3 · CUSUM · Farrington Monsoon · Space-Time Scan\nsrc/surveillance/aberration.py"]
        S4["Disease-X Novelty · AMR/PvPI Radar · Signed IHIP-IDSP Export\nsrc/surveillance/disease_x.py · src/surveillance/amr_pvpi.py · src/surveillance/ihip_export.py"]
    end

    subgraph L6["Layer 6 — Post-Quantum Governance, ZK Proofs & DPDP 2025"]
        G1["Hybrid FIPS 203 ML-KEM-768+X25519 & FIPS 204 ML-DSA-65+Ed25519\nsrc/governance/pq_crypto.py"]
        G2["6-Statement NIST P-256 ZK Proofs (Pedersen / Schnorr / CDS94 / Merkle)\nsrc/governance/zk_proofs.py"]
        G3["PQ-Signed SQLite WORM Ledger & PCR/TPM Quote\nsrc/governance/worm_ledger.py"]
        G4["2-of-3 Quorum Break-Glass Vault (ML-KEM-768 + AES-256-GCM)\nsrc/governance/break_glass.py"]
        G5["QIM + Tardos Collusion-Resistant & Forensic Watermarks\nsrc/governance/watermark.py"]
        G6["DPDP G.S.R. 846(E) Rule 8 Cascade Erasure + MIAU & Consent Engine\nsrc/governance/dpdp_engine.py"]
        G7["Trilingual Privacy Passport + Offline OWP2 QR PNG\nsrc/governance/privacy_passport.py"]
    end

    subgraph L7["Layer 7–9 — API v2, Benchmarks, Stage Orchestrator & Offline Verification"]
        V1["API v2 Router (42 Routes, Rate Limit & Optional API Key)\nsrc/api_v2.py"]
        V2["IndicMedPriv-3L vs Real Microsoft Presidio\nbenchmarks/indicmedpriv_3l/leaderboard.py"]
        V3["5-Act Stage Demo Orchestrator & demo_pack/\nssrc/demo_orchestrator.py · demo_pack/manifest.json"]
        V4["Standalone CLI & Zero-Network HTML Verifier\noathward_verify.py · oathward_offline_verifier.html"]
    end

    L0 --> L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> L7
    M1 -.-> M2 & M3 & M4 & M5
    G1 -.-> G3 & G4 & G6 & G7 & S4 & P4 & M6 & V1
    G2 -.-> V1 & V4
```

---

## 2. Claim → Code → Test → Caveats Provenance Table

| # | Product Capability / Claim | Exact Code File & Function(s) | Verification Test(s) | Honest Caveats / Scope |
|---|---|---|---|---|
| 1 | **Hybrid Post-Quantum Crypto** (`ML-KEM-768` + `X25519` FIPS 203; `ML-DSA-65` + `Ed25519` FIPS 204) | `src/governance/pq_crypto.py` — `HybridSigningKeypair`, `HybridKEMKeypair`, `hybrid_kem_encrypt`, `verify_hybrid_json_signature`, `KeyLifecycleManager` | `tests/test_wave1_security_crypto.py`, `tests/test_sprint7_governance.py`, `tests/test_wave5_governance.py` | Uses native OpenSSL-backed `cryptography` (`50.0.1` / `OpenSSL 4.0.2`) `MLDSA65PrivateKey` / `MLKEM768PrivateKey` bindings (no mock fallback); local node key persisted in state dir rather than a physical HSM/KMS. |
| 2 | **6-Statement NIST P-256 Zero-Knowledge Proofs** (`k >= thr`, `l >= thr`, `pii_leaks == 0`, `eps <= ceil`, `fairness_delta <= thr`, Merkle root/inclusion) | `src/governance/zk_proofs.py` — `pedersen_commit`, `prove_zero_opening`, `prove_range_nonnegative`, `prove_zk_compliance_and_dp`, `verify_zk_compliance_and_dp`, `generate_merkle_inclusion_proof` | `tests/test_sprint7_governance.py`, `tests/test_wave5_governance.py`, `tests/test_block45_deep_reality.py` | Pure-Python integer EC math (`secp256r1`). Judge Bounty (`/api/v2/judge-bounty/attack`) emits an honest single-record zero-leak Schnorr + Merkle proof (never fakes cohort `k`-anonymity for 1 prompt). Subject to CPython bignum timing caveat (Section 3). |
| 3 | **IETF `Prio3` VDAF + Polynomial FLP-SNIP** Byzantine Hospital Defense (`A18`) | `src/surveillance/prio3_vdaf.py` — `prio3_client_encode`, `prio3_verify_submission_snip`, `prio3_aggregate_submissions`, `split_submission_shares`, `HelperServer`, `LeaderServer` | `tests/test_sprint6_surveillance.py`, `tests/test_wave5_surveillance.py`, `tests/test_block45_deep_reality.py` | Demonstrated in-process across simulated hospital submissions (`KMC_Mysuru`, `KGMU_Lucknow`, `Rogue_Hospital`); production requires independent multi-org TLS-isolated helper/leader servers. |
| 4 | **ECDH-OPRF PSI-CA + Chaum-Pedersen DLEQ Proofs** (Cross-Script Deduplication) | `src/surveillance/psi_dedup.py` — `hash_to_p256_point`, `prove_dleq`, `verify_dleq`, `trilingual_salted_key`, `run_ecdh_oprf_psi_ca` | `tests/test_sprint6_surveillance.py`, `tests/test_wave5_surveillance.py` | Uses a 256-bit Jacobian Montgomery ladder for algorithmic uniformity, but CPython big-integer operations are not hardware constant-time (see Section 3). |
| 5 | **Object-Capability Taint Isolation** (`TaintedPHI`, `SanitizerGate`, `ZeroizedArena`) | `src/security/taint.py` — `TaintedPHI`, `SanitizedRelease`, `SanitizerGate`, `TaintedPHILogFilter`, `safe_json_dumps`, `zeroize_bytearray`, `ZeroizedArena` | `tests/test_sprint1_security_indic.py`, `tests/test_wave1_security_crypto.py` | Language-level guardrail in Python; `bytearray` zeroization cannot guarantee erasure of immutable CPython `str`/`bytes` interned copies in memory. |
| 6 | **19-Attack Automated Adversarial Red-Team Suite (`A1`–`A19`)** | `src/redteam/suite.py` — `ALL_ATTACK_IDS`, `run_single_attack`, `run_full_redteam_suite` | `tests/test_sprint5_privacy_redteam.py`, `tests/test_wave5_privacy_redteam.py` | Real adversarial payloads executed against real OathWard modules (not mocked pass flags). Covers EN/HI/KN leaks, homoglyphs, `k/l/t`, dates, SORV, twins, trajectory, stylometry, cross-modal, surprisal, MIA-EPT, fairness, CXR/ECG `A14`, prompt/stego `A15`, causal `A16`, MCP/RAG `A17`, Prio3 `A18`, and DLG/iDLG `A19`. |
| 7 | **Live Hospital Protocols: `pynetdicom` DIMSE, mTLS ABDM FHIR R4 Proxy & HL7 v2 MLLP** | `src/protocols/orthanc_dicom.py` (`DICOMCStoreServer`, `handle_orthanc_webhook`, `send_dicom_cecho`, `send_dicom_cstore`), `src/protocols/abdm_fhir_proxy.py` (`ABDMFHIRProxyServer`, `validate_upstream_url`, `sanitize_fhir_r4_payload`), `src/protocols/hl7_mllp.py` (`HL7MLLPServer`, `sanitize_hl7_v2_message`, `frame_mllp`) | `tests/test_sprint3_protocols.py`, `tests/test_wave4_protocols.py` | `pynetdicom` `3.0.4` DIMSE backend tested over local loopback TCP (`C-ECHO`/`C-STORE`) alongside pure-Python PS3.8 fallback. Not yet certified against a live hospital production PACS or ABDM production gateway. |
| 8 | **Offline EN/HI/KN Whisper ASR, PP-OCRv3 ONNX & XLM-RoBERTa INT8 PII NER** | `src/multimodal/audio_pipeline.py` (`transcribe_clinical_audio_offline`, `sanitize_clinical_audio`, `voiceprivacy_anonymize`), `src/multimodal/document_pipeline.py` (`run_multilingual_indic_ocr`, `sanitize_clinical_image`), `src/indic/ner_onnx.py` (`IndicNEREngine`), `models/manifest.json`, `tools/download_models.py` | `tests/test_block45_deep_reality.py`, `tests/test_sprint2_multimodal.py`, `tests/test_sprint1_security_indic.py` | Whisper `tiny` (75.5 MB `model.bin`) and ~9 MB PP-OCRv3 ONNX models trade accuracy on accented/noisy speech and cursive handwriting for offline CPU footprint; see Section 3. Graceful fallback works when `models/` is absent. |
| 9 | **12-Lead ECG / CXR / DICOM `A14` Biometric Defense & PS3.15 Scrub** | `src/multimodal/medical_imaging.py` — `scrub_dicom_bytes`, `remap_dicom_uid`, `deidentify_cxr_biometrics`, `deidentify_12lead_ecg`, `mask_face_and_tattoo_regions` | `tests/test_sprint2_multimodal.py`, `tests/test_wave4_protocols.py`, `tests/test_block45_deep_reality.py` | CXR biometric defense is strictly modality-gated (`CR`/`DX`/`XR` only — never `CT`/`MR`/`US`). ECG perturbation/de-ID evaluated on synthetic 12-lead signals, not clinically validated on multi-center hospital ECG registries. |
| 10 | **`A15` Prompt Injection, Hidden Unicode/PDF & LSB Steganography ML Firewall** | `src/security/prompt_firewall.py` — `classify_prompt_injection`, `evaluate_classifier_cv`, `scan_and_neutralize_text`, `detect_lsb_steganography`, `scrub_image_steganography`; `src/multimodal/document_pipeline.py` (`sanitize_clinical_pdf`, `sanitize_clinical_docx`, `sanitize_clinical_xlsx`) | `tests/test_sprint1_security_indic.py`, `tests/test_sprint2_multimodal.py`, `tests/test_block45_deep_reality.py`, `tests/test_adversarial_hardening.py` | Combines heuristic rules + offline `scikit-learn` `TfidfVectorizer` (`word` + `char_wb`) + `LinearSVC` classifier and 2-bit LSB scrubbing. Cannot prove immunity to all adaptive natural-language jailbreaks or semantic image steganography. |
| 11 | **OMOP CDM v5.4 Parquet, Croissant 1.0, AIKosh / ICMR MIDAS / BODH & CDSCO SaMD RoPA** | `src/clinical_ai/exporters.py` — `export_omop_cdm_parquet`, `export_abdm_nrces_fhir_bundle`, `generate_croissant_and_aikosh_cards`, `validate_fhir_and_omop_dqd`, `generate_cdsco_samd_and_ropa_dossier`, `render_cdsco_samd_html_dossier` | `tests/test_sprint4_clinical_ai.py`, `tests/test_wave4_ontology_exporters.py` | Generates structurally valid, DQD-checked exports and regulatory dossiers (`pyarrow` `27.0.0`). Does not constitute formal CDSCO regulatory filing approval. |
| 12 | **Doubly-Robust AIPW Causal ATE (`A16`), ML Fidelity Twin & Rare-Disease Fairness (`A13`)** | `src/clinical_ai/fidelity_causal_fairness.py` — `evaluate_ml_fidelity_twin`, `audit_causal_treatment_effect`, `audit_fairness_and_rare_disease`, `apply_adaptive_kanon_policy`; `src/clinical_ai/synthetic_twin.py` (`generate_dp_synthetic_twin`, `run_mia_ept_audit`) | `tests/test_sprint4_clinical_ai.py`, `tests/test_wave4_ml_copilot.py` | Evaluated on deterministic synthetic Indian clinical cohorts (`generate_synthetic_clinical_cohort`); real-world causal validity depends on unmeasured confounding assumptions (ignorability/positivity). |
| 13 | **3-Hospital DP-SGD Federated ML + Byzantine Median + `A19` DLG/iDLG Control** | `src/clinical_ai/federated_ml.py` — `run_dlg_gradient_leakage_attack`, `run_idlg_blind_label_attack`, `train_federated_3hospital_dp_ml` | `tests/test_block46_49_mvps.py`, `tests/test_wave4_ml_copilot.py`, `tests/test_wave5_privacy_redteam.py` | Includes unprotected raw-gradient control (`control_batch_size`) proving DLG/iDLG succeeds without DP-SGD and fails under clipping + Gaussian noise (`default noise_multiplier=7.5`, `clip_norm=1.2`). Simulated 3-hospital in-process loop. |
| 14 | **Multi-Column QIM + Tardos Collusion-Resistant & Forensic Text Watermarking** | `src/governance/watermark.py` — `embed_recipient_watermark`, `trace_leaked_dataset`, `detect_watermark`, `trace_traitor`, `embed_text_forensic_watermark`, `trace_text_forensic_watermark` | `tests/test_sprint7_governance.py`, `tests/test_wave5_governance.py`, `tests/test_block45_deep_reality.py` | Demonstrated robust traitor-tracing (`RES-02`) on shuffled & 65%-subsampled `demo_pack/act4_governance_verify/darkweb_watermarked_leak_RES02.csv`; extreme rounding/aggregation or column dropping reduces watermark SNR. |
| 15 | **Trilingual Privacy Passport (`EN`/`HI`/`KN`) + Offline `OWP2\|` QR PNG** | `src/governance/privacy_passport.py` — `generate_privacy_passport`, `verify_passport_qr_offline`, `PrivacyPassportStore`, `revoke_passport`, `is_revoked` | `tests/test_block46_49_mvps.py`, `tests/test_wave5_governance.py` | Uses OpenCV (`cv2`) QR generation (no external `qrcode` package) embedding a compact self-verifiable Ed25519 mini-signature + SHA-256 PQ proof hash; SQLite WAL store tracks revocation locally. |
| 16 | **DPDP Rules 2025 (`G.S.R. 846(E)`): 365d/7y Retention, Rule 8 Cascade Erasure & Section 9 Pediatric Gate** | `src/governance/dpdp_engine.py` (`cascade_erasure_orchestrator`, `execute_rule8_erasure_and_miau_certificate`, `evaluate_policy_and_sdf_dpia`, `mint_dual_consent_artifact`, `validate_dual_consent_artifact`), `src/security/pediatric_gate.py` (`evaluate_pediatric_gate`, `mint_parental_consent_token`), `src/security/breach.py` (`generate_dual_clock_breach_packets`) | `tests/test_block46_49_mvps.py`, `tests/test_wave5_governance.py`, `tests/test_sprint1_security_indic.py` | Encodes legal policy constraints (365d effective security log retention, 2555d/7y consent audit trail, statutory holds, CERT-In 6h / DPDP 72h dual-clock packets). Not a substitute for legal counsel or external DPO sign-off. |
| 17 | **Standalone Offline Verifiers** (`oathward_verify.py` CLI & `oathward_offline_verifier.html`) | `oathward_verify.py` (`verify_judge_bundle`, `verify_zk_bundle_stdlib`, `verify_worm_entries_stdlib`, `verify_pq_sig_if_available`, `verify_omop_output`, `verify_c2pa_file`), `oathward_offline_verifier.html` | `tests/test_block45_deep_reality.py`, `tests/test_wave5_governance.py`, `tests/test_sprint8_benchmark_api_v2.py` | `oathward_verify.py` enforces pinned-key trust mode (unpinned bundles fail closed with exit code `1`). `oathward_offline_verifier.html` verifies ZK/PQ/WORM/C2PA bundles offline in browser; OMOP Parquet checks (`verify_omop_output`) require the Python CLI. |
| 18 | **`IndicMedPriv-3L` Benchmark vs Real External Microsoft Presidio** | `benchmarks/indicmedpriv_3l/leaderboard.py` — `build_indicmedpriv_3l_corpus`, `run_indicmedpriv_3l_leaderboard` | `tests/test_block45_deep_reality.py`, `tests/test_sprint8_benchmark_api_v2.py` | Runs real `presidio-analyzer` (`2.2.366`) + spaCy `en_core_web_sm` head-to-head. Caveat: benchmark corpus is a curated synthetic trilingual suite (`IndicMedPriv-3L`), not a large multi-institution licensed hospital gold corpus. |
| 19 | **Zero-PHI NHCX Fraud/STG Shield & AIIMS-Defense IoMT Honeytoken Tripwire** | `src/protocols/nhcx_shield.py` (`adjudicate_nhcx_claim_shield`, `NHCXOPRFStore`, `validate_preauth_bundle`), `src/protocols/iomt_defense.py` (`IoMTIntrusionGuard`) | `tests/test_block46_49_mvps.py`, `tests/test_wave4_protocols.py` | Uses synthetic PM-JAY/STG rule checks & in-node honeytoken/PDU rate tripwires; live hospital firewall integration requires network-plane placement (SPAN/reverse-proxy/firewall ACLs). |
| 20 | **Clinical Safety Invariant Gate, Safe Copilot & MCP/RAG Firewall (`A17`)** | `src/clinical_ai/safety_gate.py` (`verify_clinical_safety_invariants`, `enforce_clinical_safety_release`), `src/clinical_ai/copilot_mcp.py` (`SafeClinicalCopilotProxy`, `evaluate_clinical_mcp_gateway`) | `tests/test_block46_49_mvps.py`, `tests/test_wave4_ml_copilot.py`, `tests/test_sprint4_clinical_ai.py` | Guards EN/HI/KN negation, drug doses/units, critical allergies & panic labs (optional `enforce_safety_hold` returns HTTP `422`), plus cross-patient RAG bleed & unsafe MCP tool args. Deterministic rule/token checks complement, not replace, clinician judgment. |
| 21 | **Persistent `EpsilonBank`, Zero-Export Sandbox, `HITLReviewQueue` & Break-Glass Vault** | `src/privacy_engine/formal_privacy.py` (`EpsilonBank`, `ZeroExportResearcherSandbox`, `fft_pld_compose_gaussian`, `audit_k_l_t_anonymity`), `src/indic/hitl_queue.py` (`HITLReviewQueue`), `src/governance/break_glass.py` (`PQBreakGlassVault`, `shamir_split_2_of_3`) | `tests/test_sprint5_privacy_redteam.py`, `tests/test_wave5_privacy_redteam.py`, `tests/test_wave5_governance.py`, `tests/test_sprint1_security_indic.py` | Backed by single-node SQLite WAL files with HMAC hash chains (`429` permanent cohort lockout on epsilon exhaustion). Production multi-node deployments require replicated consensus storage. |
| 22 | **Core Privacy Firewall, Encrypted Input Rejection & 5-Act Stage Demo Pack** | `src/ingest.py`, `src/kanon.py`, `src/linkage.py`, `src/privacy.py`, `src/pseudonym.py`, `src/sanitize/text.py`, `src/sanitize/fhir.py`, `src/sanitize/csv_tsv.py`, `src/sanitize/json_tree.py`, `src/demo_orchestrator.py`, `demo_pack/manifest.json`, `demo_pack/judge_bundle.json` | `tests/test_phase3_modules.py`, `tests/test_mutation_suite.py`, `tests/test_adversarial_hardening.py`, `tests/test_block46_49_mvps.py`, `tests/test_block45_deep_reality.py` | All `demo_pack/` assets are 100% synthetic (`synthetic_zero_real_patients: true`). Immediate encrypted rejection returns HTTP `422` (`rejected_encrypted: true`) for password-protected PDF/DOCX/XLSX/ZIP. |
| 23 | **API v2 Route Parity, Offline Model Manifest & Claims Grounding** | `src/api_v2.py`, `tools/generate_api_docs.py`, `docs/OATHWARD_API_V2_OPENAPI.json`, `docs/OathWard_Postman_Collection.json`, `models/manifest.json`, `docs/BACKEND_CONTRACT.md` | `tests/test_route_parity_and_manifests.py`, `tests/test_block45_deep_reality.py` | Enforces automated 100% parity across `42` routes (incl. accepted body/query keys, status codes & OpenAPI `securitySchemes`), exact SHA-256 & byte counts across `12` model files, and disk/AST verification of every path & symbol cited in this matrix. |

---

## 3. Honest Hardware / Lab Limitations

We deliberately highlight these real-world limitations rather than hiding them:

1. **No Hardware TEE/TPM on Developer Laptop (`hardware_tee_present: False`):**
   - `generate_tee_tpm_attestation_quote()` in `src/governance/worm_ledger.py` explicitly emits `"hardware_tee_present": false` and `"attestation_mode": "SOFTWARE_TPM_PCR_EMULATION_WITH_PQ_SIGNING"` on non-SGX/SEV/TDX developer machines. It measures all `79` Python files in `src/` and `config/policy.yaml` into emulated PCRs signed with `ML-DSA-65 + Ed25519`, **not** a hardware-rooted Intel TDX / AMD SEV-SNP / TPM 2.0 quote.
2. **CPython Bignum Timing Side-Channel Caveat:**
   - Although both `src/surveillance/psi_dedup.py` and `src/governance/zk_proofs.py` implement a 256-bit Jacobian Montgomery ladder for algorithmic uniformity, **pure-Python big-integer arithmetic in CPython is NOT hardware-guaranteed constant-time** against microarchitectural/cache/power timing side-channels. Production deployments must replace pure-Python P-256 math in `src/governance/zk_proofs.py` and `src/surveillance/psi_dedup.py` with audited constant-time C/Rust cryptographic libraries (e.g., BoringSSL/OpenSSL EVP, `liboqs`, or Rust `p256`).
3. **Offline `faster-whisper-tiny` Accuracy vs Larger Models:**
   - The bundled offline ASR model (`models/whisper_tiny/model.bin`, `75,538,270` bytes, CTranslate2 INT8) prioritizes < 100 MB disk footprint and fast CPU latency over transcription accuracy. On heavily accented, noisy, code-switched Hinglish/Kanglish clinical dictation, word-error rates (WER) and missed spoken names will be significantly higher than `whisper-small`/`medium`/`large-v3-turbo` or fine-tuned Indic ASR models.
4. **Pre-Trained PP-OCRv3 Indic Recognition CER & Handwriting:**
   - `models/ocr_indic/devanagari_rec.onnx` (`8.98 MB`) and `models/ocr_indic/kannada_rec.onnx` (`8.99 MB`) are pre-trained general PP-OCRv3 recognition models — **not** fine-tuned on Indian hospital handwritten prescriptions. Complex Indic conjuncts/ligatures, doctor cursive, skew, creases, and poor smartphone lighting degrade Character Error Rate (CER). OathWard mitigates this with fail-closed header/stamp masking (`fail_closed_handwritten=True`), which trades recall-safety for occasional over-redaction.
5. **Multilingual PII NER Model Scope (`multilang_pii_ner`):**
   - `models/multilang_pii_ner/model_int8.onnx` (`278.68 MB`, INT8 quantized `Ar86Bat/multilang-pii-ner`) provides zero-shot multilingual coverage verified locally on Latin (EN) and Devanagari (HI) sentences, but Kannada (KN) NER still relies heavily on OathWard's contextual rules/frames and HITL queue rather than a Kannada-fine-tuned clinical transformer.
6. **Lab-Simulated Federation & Hospital Integrations:**
   - Multi-hospital workflows (3-hospital `Prio3` VDAF, ECDH-OPRF PSI-CA, 3-hospital DP-SGD Federated ML, clinical trial matching, HL7 MLLP, `pynetdicom` DIMSE, ABDM FHIR R4 proxy, NHCX claim shield) are exercised on loopback TCP / in-process simulations with **100% synthetic cohorts**. Live hospital deployment requires external ABDM/NHCX sandbox certifications, production mTLS CA trust stores, and separate organizational compute boundaries.
7. **Software Air-Gap Guard vs OS-Level Isolation:**
   - `AirGapSocketGuard` (`src/security/airgap.py`) enforces non-loopback socket denial inside Python. Hardened production hospitals should pair it with OS/container network namespaces, `iptables`/eBPF egress deny-all rules, and physical air-gap VLANs.
8. **Single-Node SQLite Persistence & Local Key Material:**
   - WORM ledger, `HITLReviewQueue`, `EpsilonBank`, `PrivacyPassportStore`, and the Judge Bounty scoreboard use single-node SQLite WAL files and a local state-dir master key. Production hospital clusters require HSM/KMS-backed key wrapping, external tamper-evident log shipping (for 365d/7y G.S.R. 846(E) retention), and distributed replication.
9. **C2PA-Style Manifests vs Accredited Trust List:**
   - `src/multimodal/provenance.py` produces C2PA-inspired JSON manifests signed with hybrid `ML-DSA-65 + Ed25519` (`oathward.*` schema), not full ISO/C2PA X.509 certificate chains rooted in an external commercial trust list.
10. **Python Verifier vs Browser HTML Verifier Scope:**
    - `oathward_offline_verifier.html` verifies ZK proofs, PQ signatures, WORM chains, and C2PA manifests completely offline in a browser, but **does not inspect OMOP Parquet files**; use `oathward_verify.py` (`verify_omop_output`) for Parquet verification.
