# Oath Ward

> **The Hippocratic Oath, Enforced in Cryptography.**  
> *India’s air-gapped, post-quantum sovereign clinical privacy operating system, clinical AI factory, and zero-surveillance epidemic radar — engineered for English, Hindi, and Kannada healthcare records.*

---

## Live Deployment
- **Live Website (Vercel):** [https://oath-ward.vercel.app](https://oath-ward.vercel.app)
- **Live API (Render):** [https://oath-ward-api.onrender.com](https://oath-ward-api.onrender.com) (`GET /api/v2/health` verified `200 OK` directly and via Vercel proxy)
- **Command Console:** [https://oath-ward.vercel.app/console](https://oath-ward.vercel.app/console) *(all 42 `/api/v2/*` endpoints across 10 workspaces)*
- **Offline Cryptographic Verifier:** [https://oath-ward.vercel.app/offline-verifier](https://oath-ward.vercel.app/offline-verifier) *(zero-network browser verifier with `CSP: connect-src 'none'`)*

> **Deployment Note:** The cloud-hosted preview runs the lightweight CPU rules, formal privacy, cryptographic governance, federated surveillance, and 42-endpoint API stack (`OATHWARD_WARMUP=0` to stay within Render Free Tier memory limits). Full offline neural ONNX models (`AI4Bharat IndicConformer-KN`, `PP-OCRv3 Devanagari/Kannada`, `Whisper`, and `XLM-R INT8 PII NER`, ~969 MB) run locally via Docker or on hospital workstations using `tools/download_models.py`.

---

## Problem Statement

Indian hospitals account for **over 21% of recorded national cyberattacks** and face steep obligations under the **Digital Personal Data Protection (DPDP) Act 2023 & DPDP Rules 2025 (`G.S.R. 846(E)`)** — including up to **₹250 crore** penalties for safeguard failures, **72-hour DPBI breach notifications**, **CERT-In 6-hour incident reporting**, verifiable **Rule 8 right-to-erasure**, and **Section 9 / Rule 10** pediatric parental consent gates.

At the same time, hospitals must unlock messy **English, Hindi (Devanagari + Hinglish), and Kannada (ಕನ್ನಡ + Kanglish)** clinical notes, prescriptions, scans, and audio dictations to power clinical AI and cross-hospital outbreak detection. Existing cloud APIs and English-centric regex/NER tools (such as Microsoft Presidio) break on Indian scripts, indirect identifiers, medical imaging/audio, and modern re-identification attacks — forcing healthcare institutions to choose between risking patient privacy or blinding life-saving AI and epidemic radar.

**Oath Ward removes that tradeoff.**

---

## What Oath Ward Does (Three Core Missions)

1. **Sovereign Privacy Shield (DPDP 2025 & ABDM):** Intercepts structured records, live hospital protocols (**HL7 v2.5.1 MLLP**, **ABDM/NHCX FHIR R4**, **Orthanc DICOM / `pynetdicom` DIMSE**), crumpled handwritten prescriptions, PDFs, DICOM/X-Ray/12-lead ECGs, and clinical audio with **zero raw PHI leaving the hospital boundary**.
2. **Privacy-Safe Clinical AI Factory:** Transforms clinical cohorts into **ABDM NRCeS FHIR R4**, **OHDSI OMOP CDM v5.4 Parquet**, **MLCommons Croissant 1.0**, and **AIKosh / ICMR MIDAS / BODH / CDSCO SaMD RoPA** artifacts while preserving downstream ML accuracy (`ΔAUROC`), causal treatment effects (`ΔATE`), rare-disease fairness, and clinical safety invariants (negations, doses, allergies, panic labs).
3. **Zero-Surveillance Cross-Hospital Outbreak & Disease-X Radar:** Deduplicates referrals across EN/HI/KN hospitals via **ECDH-OPRF PSI-CA** (with Chaum-Pedersen DLEQ proofs), blocks rogue hospital poisoning via **IETF `Prio3` VDAF + FLP-SNIPs**, runs monsoon-adjusted **DP-EARS / CUSUM / Flexible Farrington / Space-Time Scan**, detects novel **Disease-X** and **AMR / PvPI ADR** signals, and exports PQ-signed **IHIP-IDSP** alerts.

---

## How Oath Ward Is Better — `IndicMedPriv-3L` Verified Benchmarks

Reproducible head-to-head comparison on **`IndicMedPriv-3L`** (`90` synthetic EN/HI/KN documents, `5` cross-script linkage clusters + `10` hard negative traps, `1,000` bootstrap resamples, seed `2026`):

| Rank | System | Composite (95% CI) | PII Recall | Leak Rate | Clinical Ret. | Linkage F1 | DIRI / A15 / MM / MIA |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **Oath Ward Full (Rules + INT8 ONNX)** | **100.00** (100.0–100.0) | **100.00%** | **0.00%** | **100.00%** | **100.00%** (0 FP) | **100% / 100% / 100% / 100%** |
| 2 | Oath Ward (Rules-Only Ablation) | 98.67 (97.8–99.3) | 93.33% | 6.67% | 100.00% | 100.00% | 100% / 100% / 100% / 100% |
| 3 | Naive HIPS Surrogate Baseline | 42.57 (39.9–44.8) | 50.56% | 49.44% | 63.94% | 63.16% (21 FP) | 0% / 0% / 14.3% / 75.0% |
| 4 | **Microsoft Presidio (`v2.2.366`)** | **36.11** (33.7–39.3) | 64.44% | **35.56%** | 58.18% | **10.00%** | 0% / 0% / 14.3% / 72.4% |
| 5 | Standard Regex + EN NER | 31.64 (30.8–32.5) | 26.94% | 73.06% | 100.00% | 0.00% | 0% / 0% / 0% / 75.0% |

### Per-Language Leak Rate & Real-Cohort Clinical AI Metrics
- **Leak Rate (Oath Ward vs Microsoft Presidio):** EN **0.00%** vs 26.39% · HI (Devanagari) **0.00%** vs 57.58% · Hinglish **0.00%** vs 15.38% · KN (ಕನ್ನಡ) **0.00%** vs 60.61% · Kanglish **0.00%** vs 24.36%.
- **Clinical Utility & Privacy:** Fields preserved **100.0%** vs 83.9% · `ΔAUROC` **0.0029** vs 0.0423 · Doubly-Robust AIPW `ΔATE` **0.0001** vs 0.0297 · `MIA-EPT` advantage **0.0230 (100% resistant)** vs 1.0000 (0% resistant).
- **Hard 40-Doc Bare-Indic Stress Split (Out-of-Distribution, Zero Honorifics):** Oath Ward achieves **45.00% recall** (`+18.33 pp` ONNX neural lift over rules-only) with **100.00% clinical retention**, **0 destroyed drugs**, and **0/40 role-word FPs** — vs Presidio's 36.67% recall, **46 destroyed clinical drugs**, and 5/40 role-word FPs.

---

## Core Innovations & 10-Layer Architecture

1. **Cross-Modal Trilingual Privacy Firewall + `TaintedPHI` Kernel:** Object-capability taint isolation preventing un-sanitized stringification/logging/serialization, `AirGapSocketGuard`, `CanaryCircuitBreaker`, dual-clock **CERT-In 6h / DPDP 72h** breach packets, `A15` prompt-injection & LSB steganography firewall, QR link-before-destroy, cursive signature blackout, `A14` CXR/ECG biometric defense, and `VoicePrivacy` audio anonymization (`AI4Bharat IndicConformer-KN` + `Whisper`).
2. **Causal-, Safety- & Fairness-Preserving Clinical AI:** ICD-10/LOINC/SNOMED-CT/RxNorm normalization, IST (`+05:30`) date shifting, Clinical Safety Invariant Gate, Safe Copilot Proxy & MCP/RAG Firewall (`A17`), 3-hospital DP-SGD Federated ML + Byzantine median + `A19` DLG/iDLG defense, and federated clinical trial matching.
3. **Byzantine-Safe Outbreak & Disease-X Radar (`A18`):** ECDH-OPRF PSI-CA cross-script deduplication, IETF `Prio3` VDAF + FLP-SNIPs, DP-EARS/CUSUM/Farrington Monsoon, Space-Time Scan, Disease-X Mahalanobis/cosine novelty detection, AMR/PvPI radar, and PQ-signed IHIP-IDSP alerts.
4. **Post-Quantum Verifiable Governance (`G.S.R. 846(E)`):** Hybrid **FIPS 203 `ML-KEM-768 + X25519`** and **FIPS 204 `ML-DSA-65 + Ed25519`**, **6-statement NIST P-256 Zero-Knowledge Proofs** (Pedersen, Schnorr, CDS94 OR-proof, Merkle inclusion), **Shamir 2-of-3 Break-Glass Recall Vault**, **QIM + Tardos collusion-resistant watermarking**, **Rule 8 Cascade Erasure + `MIAU` certificate** (5/5 OMOP tables), **Trilingual Privacy Passport (`OWP2|` QR)**, and **standalone offline verifiers** (`oathward_verify.py` CLI + `/offline-verifier`).

### Interactive Frontend
- **3D WebGL Sovereign City Showcase (`/`):** Scroll-driven 5-stage visual story leading to a 3D healthcare city featuring 4 clickable hospital wards (`Sanjeevani Hospital`, `Arogya Kendra`, `Jeevan Jyoti Hospital`, `District HQ Hospital (DHH)`), the **DSATM Campus**, the glowing central dome 5-item menu, and **Oath Ward HQ**.
- **Oath Ward HQ Sovereign Command Console (`/console`):** Luminous mint-ivory editorial console wiring all **42 `/api/v2/*` endpoints** across 10 dropdown workspaces (5-Act Demo, Trilingual Privacy, Multimodal Shield, Clinical AI & NHCX, Outbreak & Disease-X, 19-Attack Red-Team & FedML, PQ/ZK & DPDP 2025, Live Bounty & Benchmarks, API Key Access, and embedded Offline Verifier).
- **Sea-Glass Green Offline Verifier (`/offline-verifier`):** Zero-network browser verifier (`CSP: connect-src 'none'`) validating exported `judge_bundle.json` + `node_public_key.json` via WebCrypto Ed25519, SHA-256 Merkle binding, WORM chains, and NIST P-256 ZK proofs.

---

## Included Curated Samples (`Samples/`)
Ready-to-upload real test assets organized in [`Samples/`](Samples/README.md):
- **`Samples/audio/`** — EN clinical consult & dictation audio (`.wav`, `.mp3`)
- **`Samples/dicom/`** — Real `CT_small.dcm` + synthetic `DX` chest X-ray DICOM files
- **`Samples/documents/`** — Crumpled trilingual prescription (`en`/`hi`/`kn` + QR), `A15` hidden-injection PDF, fail-closed encrypted PDF/ZIP, LSB stego PNG, ABDM FHIR R4 bundle, clinical cohort CSV, watermarked leak CSV (`RES-02`), and pediatric minor record
- **`Samples/verification/`** — Signed `judge_bundle.json`, `node_public_key.json`, API OpenAPI 3.1 / Postman v2.1 specs, and benchmark SVGs

---

## Local Quickstart

```powershell
# 1. Backend API (port 8000)
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-oathward.txt
$env:RAKSHA_SECRET = "change-me-local-secret"
$env:OATHWARD_WARMUP = "1"   # Optional: pre-warm offline ONNX/OCR/ASR models
.\.venv\Scripts\python.exe api_server.py --port 8000

# 2. Frontend Web Server & Proxy (port 3000)
cd frontend
$env:PORT = "3000"
$env:BACKEND_URL = "http://127.0.0.1:8000"
node server.mjs

# 3. Optional: Download full offline EN/HI/KN neural models (SHA-256 verified)
.\.venv\Scripts\python.exe tools\download_models.py

# 4. Run offline cryptographic verifier CLI
.\.venv\Scripts\python.exe oathward_verify.py --strict --trusted-key demo_pack\node_public_key.json --bundle demo_pack\judge_bundle.json

# 5. Reproduce IndicMedPriv-3L leaderboard
.\.venv\Scripts\python.exe -m benchmarks.indicmedpriv_3l.leaderboard --seed 2026 --n-bootstrap 1000 --include-stress
```

---

## Docker (Air-Gapped Offline Appliance)

```bash
docker build -t oath-ward-api .
docker run --rm --network none -p 8000:8000 -e RAKSHA_SECRET=local-key oath-ward-api
```

---

## Honest Architecture & Scope Notes
- Developer laptops lack hardware Intel TDX / AMD SEV / TPM 2.0 (`hardware_tee_present: false`); attestation uses software PCR emulation signed with hybrid `ML-DSA-65 + Ed25519`.
- Pure-Python P-256 arithmetic in CPython is algorithmically uniform but not hardware-guaranteed constant-time; production deployments swap in audited C/Rust crypto backends (`liboqs`/BoringSSL/`p256`).
- Multi-hospital federation and hospital protocol integrations are validated over loopback/in-process synthetic cohorts.
- See [`docs/JUDGE_CLAIMS_MATRIX.md`](docs/JUDGE_CLAIMS_MATRIX.md) for the complete capability → code → test → caveat provenance matrix.

---

**Team:** Knight Rebels · **API Spec:** [`docs/OATHWARD_API_V2_OPENAPI.json`](docs/OATHWARD_API_V2_OPENAPI.json) · **Postman Collection:** [`docs/OathWard_Postman_Collection.json`](docs/OathWard_Postman_Collection.json)
