# Oath Ward

<p align="center">
  <img src="docs/assets/oathward_hero.jpg" alt="Oath Ward — Sovereign Clinical Privacy Operating System" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/PRIYESHRAJ17/Oath-Ward/actions/workflows/ci.yml"><img src="https://github.com/PRIYESHRAJ17/Oath-Ward/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white" alt="Python 3.11-3.13" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2EA043" alt="License: Apache-2.0" /></a>
  <a href="https://github.com/PRIYESHRAJ17/Oath-Ward/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/release-v1.0.0-0969DA" alt="Release v1.0.0" /></a>
  <a href="https://oath-ward.vercel.app/console"><img src="https://img.shields.io/badge/live%20demo-Command%20Console-0F766E" alt="Live Demo" /></a>
</p>

> **The Hippocratic Oath, Enforced in Cryptography.**  
> Air-gapped, post-quantum clinical privacy firewall, offline cryptographic verifier, and trilingual (**English / Hindi / Kannada**) healthcare benchmark suite aligned with India's **DPDP Act 2023 & DPDP Rules 2025 (`G.S.R. 846(E)`)**.

---

## Live Preview & Release Film

- **Instant Demo :** [https://oath-ward.vercel.app](https://oath-ward.vercel.app)

- **Command Console:** [https://oath-ward.vercel.app/console](https://oath-ward.vercel.app/console) *(all 42 `/api/v2/*` endpoints across 10 workspaces)*

- **Zero-Network Offline Verifier:** [https://oath-ward.vercel.app/offline-verifier](https://oath-ward.vercel.app/offline-verifier) *(browser verifier with `CSP: connect-src 'none'`)*
- **Live Cloud API (Render):** [https://oath-ward-api.onrender.com/api/v2/health](https://oath-ward-api.onrender.com/api/v2/health)
- **Launch Film (`v1.0.0` Release Asset, 1080p H.264/AAC):** [Download / Stream `OathWard_Launch_Film.mp4`](https://github.com/PRIYESHRAJ17/Oath-Ward/releases/download/v1.0.0/OathWard_Launch_Film.mp4)

> **Cloud Preview Scope:** The hosted preview runs on Render Free Tier (512 MB RAM, `0.1 vCPU`) with `OATHWARD_WARMUP=0` and per-act subprocess memory isolation (`OATHWARD_ISOLATE_DEMO_ACTS=1`). Optional neural weights (`IndicConformer-KN`, `PP-OCRv3 HI/KN`, `Whisper`, `XLM-R INT8 PII NER`, ~969 MB) run locally via Docker or hospital workstations using `tools/download_models.py`.

---

## Architecture — Three Core Pillars

```mermaid
flowchart LR
    subgraph IN["Hospital Inputs & Protocols"]
        I1["Notes · CSV/TSV/JSON · FHIR R4\nHL7 v2.5.1 · DICOM · PDF · Rx · Audio"]
    end

    subgraph P1["Pillar 1 — Trilingual Multimodal Shield"]
        S1["TaintedPHI Kernel & AirGap Guard\nEN / HI / KN + Hinglish / Kanglish"]
        S2["DICOM PS3.15 · CXR/ECG · Audio DSP\nPDF A15 Scrub · QR Destroy · Safety Gate"]
        S3["DPDP 2025 · NHCX Shield · IoMT Trap\n19-Attack Red-Team · DP-SGD FedML"]
    end

    subgraph P2["Pillar 2 — Offline Cryptographic Verifier"]
        V1["Hybrid ML-DSA-65 + Ed25519\nHybrid ML-KEM-768 + X25519"]
        V2["6-Statement NIST P-256 ZK Proofs\nWORM Chain · Rule 8 Erasure · Watermarks"]
        V3["Standalone Verifiers\noathward verify · offline-verifier.html"]
    end

    subgraph P3["Pillar 3 — IndicMedPriv-3L Benchmark"]
        B1["90-Doc EN/HI/KN Synthetic Corpus\n+ Cross-Script Linkage & Hard Traps"]
        B2["40-Doc Bare-Indic Stress Split\n(Zero Honorifics, OOD Evaluation)"]
        B3["Head-to-Head vs Presidio v2.2.366\n1,000 Bootstrap Resamples (seed 2026)"]
    end

    IN --> S1 --> S2 --> S3
    S3 --> V1 --> V2 --> V3
    S1 --> B1 --> B2 --> B3
```

---

## `IndicMedPriv-3L` Benchmark Results & Honest Tradeoffs

Reproducible head-to-head evaluation against real **Microsoft Presidio (`v2.2.366`)** + `en_core_web_sm` (`seed=2026`, `1,000` bootstrap resamples):

| Rank | System | Composite (95% CI) | PII Recall | Leak Rate | Clinical Ret. | Linkage F1 |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **Oath Ward Full (Rules + INT8 ONNX)** | **100.00** (100.00–100.00) | **100.00%** | **0.00%** | **100.00%** | **100.00%** |
| 2 | Oath Ward (Rules-Only Ablation) | 98.67 (97.85–99.35) | 93.33% | 6.67% | 100.00% | 100.00% |
| 3 | Naive HIPS Surrogate Baseline | 42.57 (39.92–44.79) | 50.56% | 49.44% | 63.94% | 63.16% |
| 4 | **Microsoft Presidio (`v2.2.366`)** | **36.11** (33.73–39.26) | 64.44% | **35.56%** | 58.18% | **10.00%** |
| 5 | Standard Regex + EN NER | 31.64 (30.81–32.53) | 26.94% | 73.06% | 100.00% | 0.00% |

### Honest Engineering Tradeoffs (Read Alongside the Scores Above)

- **Hard 40-Doc Bare-Indic Stress Split (Out-of-Distribution, Zero Honorifics):** When every contextual cue (`Patient:`, `S/o`, honorifics) is stripped and OCR typos / SMS abbreviations are injected, Oath Ward Full drops to **45.00% PII recall** (`55.00%` leak rate; `+18.33 pp` neural ONNX lift over rules-only's `26.67%`). It still preserves **100.00% clinical retention** with **0 destroyed drugs** and **0/40 role-word false positives**. By comparison, Naive HIPS reaches `48.33%` raw recall only by destroying **40 clinical drug mentions** (`66.67%` retention), and Presidio gets `36.67%` recall while destroying **46 clinical drug mentions** (`61.67%` retention) and triggering `5/40` role-word false positives.
- **Offline `whisper-tiny` & Kannada ASR Limits:** Bundled `models/whisper_tiny/model.bin` (75.5 MB) prioritizes offline CPU footprint over WER. Heavily accented, noisy, or code-switched Hinglish/Kanglish dictation degrades accuracy relative to larger server-grade ASR models.
- **Handwritten Cursive & Signatures:** General pre-trained PP-OCRv3 Devanagari/Kannada recognizers (`~9 MB` each) are not fine-tuned on hospital cursive prescriptions. Cursive regions and signatures rely on fail-closed visual blackout (`fail_closed_handwritten=True`), favoring privacy safety over partial readability.
- **Hardware TEE Emulation:** Workstations without Intel TDX / AMD SEV-SNP / TPM 2.0 emit `"hardware_tee_present": false` and sign emulated PCR measurements with hybrid `ML-DSA-65 + Ed25519`.
- **CPython Side-Channel Scope:** Pure-Python NIST P-256 math is algorithmically uniform but not hardware-guaranteed constant-time; production deployments should substitute audited C/Rust crypto libraries (`liboqs`, BoringSSL, Rust `p256`).
- **Synthetic Evaluation:** Both `IndicMedPriv-3L` and multi-hospital federations run on synthetic cohorts over loopback/in-process simulation. See [`docs/ARCHITECTURE_PROVENANCE.md`](docs/ARCHITECTURE_PROVENANCE.md) for the full provenance table.

### Benchmark Charts

| Composite Score (95% CI) | Per-Language Leak Rate |
| :---: | :---: |
| ![Composite Score with 95% CIs](frontend/benchmark-charts/composite_score_ci.svg) | ![Per-Language Leak Rate](frontend/benchmark-charts/per_language_leak_rate.svg) |

| PII Recall vs Clinical Retention | Bare-Indic Out-of-Distribution Stress Split |
| :---: | :---: |
| ![PII Recall vs Clinical Retention](frontend/benchmark-charts/pii_recall_vs_clinical_retention.svg) | ![Hard Bare-Indic Stress Split](frontend/benchmark-charts/stress_split_bare_indic.svg) |

---

## Install & CLI Usage

```bash
# Install editable package + lightweight API dependencies
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-render.txt
pip install --no-deps -e .

# 1. Sanitize a directory of clinical records
oathward sanitize --input path/to/input --output path/to/output

# 2. Verify an exported bundle strictly offline (pinned public key required)
oathward verify --strict \
  --trusted-key demo_pack/node_public_key.json \
  --bundle demo_pack/judge_bundle.json

# 3. Reproduce the IndicMedPriv-3L leaderboard
oathward benchmark --seed 2026 --n-bootstrap 1000 --include-stress

# 4. Serve the HTTP API locally
RAKSHA_SECRET=change-me-local-secret oathward serve --host 127.0.0.1 --port 8000
```

Download the optional offline EN/HI/KN neural models (SHA-256 verified) with `python tools/download_models.py`, or run the air-gapped Docker container:

```bash
docker build -t oath-ward-api .
docker run --rm --network none -p 8000:8000 -e RAKSHA_SECRET=local-key oath-ward-api
```

---

## Release `v1.0.0` Artifacts

Downloadable directly from [GitHub Releases `v1.0.0`](https://github.com/PRIYESHRAJ17/Oath-Ward/releases/tag/v1.0.0):

| Artifact | Purpose |
| :--- | :--- |
| [`OathWard_Launch_Film.mp4`](https://github.com/PRIYESHRAJ17/Oath-Ward/releases/download/v1.0.0/OathWard_Launch_Film.mp4) | 1080p H.264/AAC launch film (117s) |
| [`oathward_offline_verifier.html`](https://github.com/PRIYESHRAJ17/Oath-Ward/releases/download/v1.0.0/oathward_offline_verifier.html) | Standalone zero-network browser verifier |
| [`judge_bundle.json`](https://github.com/PRIYESHRAJ17/Oath-Ward/releases/download/v1.0.0/judge_bundle.json) | Canonical PQ-signed + ZK-proven verification bundle |
| [`node_public_key.json`](https://github.com/PRIYESHRAJ17/Oath-Ward/releases/download/v1.0.0/node_public_key.json) | Pinned hybrid `ML-DSA-65 + Ed25519` public key |

---

## Repository Docs & Licensing

- **Built by Knight Rebels:**
  - Priyesh Raj
  - Shrinidhi Hebbar
  - Yuktha S
  - Mokshi R
- **License:** [Apache-2.0](LICENSE)
- **Security Policy:** [`SECURITY.md`](SECURITY.md) · **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **API Specs:** [`docs/OATHWARD_API_V2_OPENAPI.json`](docs/OATHWARD_API_V2_OPENAPI.json) · [`docs/OathWard_Postman_Collection.json`](docs/OathWard_Postman_Collection.json)
- **Curated Test Assets:** [`Samples/`](Samples/README.md) · **Architecture & Provenance Matrix:** [`docs/ARCHITECTURE_PROVENANCE.md`](docs/ARCHITECTURE_PROVENANCE.md)
