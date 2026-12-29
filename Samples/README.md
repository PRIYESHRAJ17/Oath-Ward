# Oath Ward — Curated Test & Verification Samples

Every asset below has been verified through the real Oath Ward pipelines.

## 1. Audio (`Samples/audio/`) — Workspace `03 · Multimodal`
| File | Result | Best Use |
|---|---|---|
| `clinical_consult_female_en.wav` | Redacts Name (`PSN-SAMPLE01`) & Mobile (`[PHONE]`) · Preserves Dengue & Paracetamol · VoicePrivacy `218.3 → 279.1 Hz (+4.25 st)` | Primary EN audio upload |
| `clinical_consult_female_en.mp3` | Clean EN redaction + VoicePrivacy `+3.98 st` | Multi-format MP3 verification |
| `clinical_dictation_en.wav` / `.mp3` | Redacts Name + Phone · Preserves Malaria diagnosis | Secondary dictation tests |

## 2. DICOM Imaging (`Samples/dicom/`) — Workspace `03 · Multimodal`
| File | Result | Best Use |
|---|---|---|
| `CT_small.dcm` | Modality `CT` · `16` PHI tags scrubbed · `179` private vendor tags removed · `4` UIDs remapped · `4` dates shifted | Real CT de-identification |
| `chest_xray_burned_hud.dcm` | Modality `DX` · `5` PHI tags scrubbed · `3` UIDs remapped · `1` private tag removed | CXR HUD + `A14` defense |
| `patient_dx_synthetic.dcm` | Synthetic DX companion sample | Backup DX copy |

## 3. Documents & Images (`Samples/documents/`)
| File | Result | Workspace |
|---|---|---|
| `crumpled_rx_en_hi_kn_qr.png` | `15` OCR lines (`en`/`hi`/`kn`) · Redacts PII & prompt injection | `03 · Multimodal` |
| `discharge_summary_a15_hidden.pdf` | `2` pages · `12` vector redactions · `2` hidden spans removed · `6` prompt-injection threats detected | `03 · Multimodal` |
| `encrypted_chart.pdf` | Fail-closed `EncryptedDocumentError` (`HTTP 422`) | `03 · Multimodal` / `08 · Bounty` |
| `encrypted_patient_archive.zip` | Immediate `<=16 KB` encrypted archive rejection | `03` / Firewall drawer |
| `adversarial_lsb_stego.png` | 2-bit LSB steganography scrub | `03 · Multimodal` |
| `abdm_fhir_cohort_bundle.json` | ABDM NRCeS FHIR R4 cohort bundle | `04 · Clinical AI` / Firewall |
| `indian_clinical_cohort.csv` | Synthetic Indian cohort CSV | `04 · Clinical AI` |
| `darkweb_watermarked_leak_RES02.csv` | Traces leaked dataset back to `RES-02` | `07 · Watermark` |
| `pediatric_minor_record.json` | Triggers DPDP Section 9 / Rule 10 minor gate | `02 · Trilingual` |

## 4. Offline Cryptographic Verification (`Samples/verification/`)
- Includes signed `judge_bundle.json`, `node_public_key.json`, OpenAPI 3.1 / Postman v2.1 specs, and `IndicMedPriv-3L` SVG charts.
- **CLI check:** `python oathward_verify.py --strict --trusted-key Samples/verification/tested_documents/demo_verification/node_public_key.json --bundle Samples/verification/tested_documents/demo_verification/judge_bundle.json` → **PASS `9/9`**.
- **Browser check:** Drop both files into `/offline-verifier` (`CSP: connect-src 'none'`).
