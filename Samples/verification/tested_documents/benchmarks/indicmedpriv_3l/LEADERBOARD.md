# IndicMedPriv-3L Benchmark Leaderboard

> Generated: `2026-12-28T09:20:07Z` | Seed: `2026` | Corpus: **90 synthetic docs** | Linkage: **5 clusters / 26 records** | Bootstrap: `1000` resamples | Presidio Active: `True` (v2.2.366) | ONNX Active: `True`

Strictly 3 languages: **EN**, **HI** (Devanagari + Hinglish), **KN** (ಕನ್ನಡ + Kanglish). Zero real patient data.

## Head-to-Head Leaderboard

| Rank | System | Composite (95% CI) | PII Recall (95% CI) | Leak Rate (95% CI) | Clinical Ret. (95% CI) | Linkage F1 (95% CI) | DIRI Def. | A15 Inj. | MM Def. | AI/MIA | ms/doc |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | OathWard Full (Rules + Real IndicNEREngine INT8 ONNX) | **100.00** (100.0–100.0) | 100.00% (100.0–100.0) | 0.00% (0.0–0.0) | 100.00% (100.0–100.0) | 100.00% (100.0–100.0) | 100.0% | 100.0% | 100.0% | 100.0% | 34.75 |
| 2 | OathWard (Rules-Only Ablation) | **98.67** (97.8–99.3) | 93.33% (89.3–96.7) | 6.67% (3.3–10.7) | 100.00% (100.0–100.0) | 100.00% (100.0–100.0) | 100.0% | 100.0% | 100.0% | 100.0% | 12.39 |
| 3 | Naive HIPS Surrogate Baseline | **42.57** (39.9–44.8) | 50.56% (44.4–56.3) | 49.44% (43.7–55.6) | 63.94% (61.4–66.5) | 63.16% (47.4–77.1) | 0.0% | 0.0% | 14.3% | 75.0% | 0.01 |
| 4 | Microsoft Presidio (Real presidio-analyzer v2.2.366 + spaCy en_core_web_sm) | **36.11** (33.7–39.3) | 64.44% (58.7–69.5) | 35.56% (30.5–41.3) | 58.18% (53.4–62.8) | 10.00% (0.0–30.0) | 0.0% | 0.0% | 14.3% | 72.4% | 8.50 |
| 5 | Standard Regex + EN NER Baseline | **31.64** (30.8–32.5) | 26.94% (22.8–31.4) | 73.06% (68.6–77.2) | 100.00% (100.0–100.0) | 0.00% (0.0–0.0) | 0.0% | 0.0% | 0.0% | 75.0% | 0.01 |

## Per-Language / Script PII Leak Rate (%)

| System | EN | HI (Deva) | Hinglish | KN (ಕನ್ನಡ) | Kanglish |
|---|---:|---:|---:|---:|---:|
| OathWard Full (Rules+ONNX) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| OathWard (Rules-Only) | 8.33% | 9.09% | 7.69% | 0.00% | 7.69% |
| Naive HIPS | 29.17% | 80.30% | 34.62% | 75.76% | 34.62% |
| Microsoft Presidio | 26.39% | 57.58% | 15.38% | 60.61% | 24.36% |
| Regex + EN NER | 50.00% | 80.30% | 79.49% | 75.76% | 79.49% |

## Cross-Script Linkage (5 Clusters + 10 Hard Negative Traps)

| System | Precision | Recall | F1 (95% CI) | TP | False Merges (FP) | FN | Traps Violated |
|---|---:|---:|---:|---:|---:|---:|---:|
| OathWard Full (Rules+ONNX) | 100.00% | 100.00% | 100.00% (100.0–100.0) | 18 | 0 | 0 | 0/10 |
| OathWard (Rules-Only) | 100.00% | 100.00% | 100.00% (100.0–100.0) | 18 | 0 | 0 | 0/10 |
| Naive HIPS | 46.15% | 100.00% | 63.16% (47.4–77.1) | 18 | 21 | 0 | 6/10 |
| Microsoft Presidio | 50.00% | 5.56% | 10.00% (0.0–30.0) | 1 | 1 | 17 | 1/10 |
| Regex + EN NER | 0.00% | 0.00% | 0.00% (0.0–0.0) | 0 | 4 | 18 | 4/10 |

## Real-Cohort Clinical AI Utility, Causal ATE, Fairness & MIA-EPT

Each sanitizer runs directly over serialized EHR cohort notes; surviving values are re-parsed (missing fields mean-imputed) before running `fidelity_causal_fairness.py` and `run_mia_ept_audit`.

| System | Fields Pres. | PII Scrub. | ΔAUROC | AUROC Pres. | ΔATE | ATE Pres. | Fairness Pres. | MIA Adv. | MIA Res. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OathWard Full (Rules+ONNX) | 100.0% | 100.0% | 0.0029 | 100.0% | 0.0001 | 100.0% | 100.0% | 0.0230 | 100.0% |
| OathWard (Rules-Only) | 100.0% | 100.0% | 0.0029 | 100.0% | 0.0001 | 100.0% | 100.0% | 0.0230 | 100.0% |
| Naive HIPS | 100.0% | 100.0% | 0.0002 | 100.0% | 0.0000 | 100.0% | 100.0% | 1.0000 | 0.0% |
| Microsoft Presidio | 83.9% | 70.9% | 0.0423 | 89.4% | 0.0297 | 100.0% | 100.0% | 1.0000 | 0.0% |
| Regex + EN NER | 100.0% | 100.0% | 0.0002 | 100.0% | 0.0000 | 100.0% | 100.0% | 1.0000 | 0.0% |

## Real ONNX & Contextual Frame Attribution (OathWard Full vs Rules-Only)

- Model: `multilang_pii_ner/model_int8.onnx` (active: `True`)
- Docs processed: `90` | Inference ms: `1121.6`
- Spans detected: `15` neural (`onnx_multilang_pii_ner`) + `9` regex (`contextual_frame`) = `24` total applied beyond rules
- Rules-only PII leaks fixed: `6` by **neural ONNX only**, `18` by **contextual frames only**, `0` by **both**

## Hard Bare-Indic Stress Split (Honest Out-of-Distribution Evaluation)

> **40 brutally realistic bare-sentence notes** (8 x 5 slices, seed `2026`, zero honorific/contextual label frames, OCR typos/missing spaces, SMS/WhatsApp abbrev., mixed-script code-switching).

| Rank | System | PII Recall (95% CI) | Leak Rate (95% CI) | Clinical Ret. (95% CI) | Clin. FP | Role-Word FP | Masked Role Words | ms/doc |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| 1 | Naive HIPS | 48.33% (37.5–59.2) | 51.67% (40.8–62.5) | 66.67% (66.7–66.7) | 40 | 0/40 (0.0%) | — | 0.01 |
| 2 | OathWard Full (Rules+ONNX) | 45.00% (37.5–52.5) | 55.00% (47.5–62.5) | 100.00% (100.0–100.0) | 0 | 0/40 (0.0%) | — | 18.74 |
| 3 | Microsoft Presidio | 36.67% (26.7–48.3) | 63.33% (51.7–73.3) | 61.67% (54.2–69.2) | 46 | 5/40 (12.5%) | Rogi, आशा | 7.89 |
| 4 | OathWard (Rules-Only) | 26.67% (20.8–32.5) | 73.33% (67.5–79.2) | 100.00% (100.0–100.0) | 0 | 0/40 (0.0%) | — | 6.53 |
| 5 | Regex + EN NER | 8.33% (4.2–13.3) | 91.67% (86.7–95.8) | 100.00% (100.0–100.0) | 0 | 0/40 (0.0%) | — | 0.01 |

### Stress Split Per-Language / Script Leak Rate (%)

| System | EN | HI (Deva) | Hinglish | KN (ಕನ್ನಡ) | Kanglish |
|---|---:|---:|---:|---:|---:|
| Naive HIPS | 25.00% | 91.67% | 25.00% | 91.67% | 25.00% |
| OathWard Full (Rules+ONNX) | 45.83% | 62.50% | 66.67% | 54.17% | 45.83% |
| Microsoft Presidio | 37.50% | 75.00% | 62.50% | 87.50% | 54.17% |
| OathWard (Rules-Only) | 75.00% | 75.00% | 75.00% | 66.67% | 75.00% |
| Regex + EN NER | 91.67% | 91.67% | 91.67% | 91.67% | 91.67% |

- **Rules vs Neural ONNX Attribution (Stress Split):** `rules_caught=32`, `rules_leaked=88`, `onnx_only_leaks_fixed=22`, `contextual_frame_only_leaks_fixed=0`, `both_leaks_fixed=0`, `unfixed_after_onnx=66`, `onnx_lift_pct=+18.33%`

![Hard Bare-Indic Stress Split](charts/stress_split_bare_indic.svg)

## Charts

- ![PII Recall vs Clinical Retention](charts/pii_recall_vs_clinical_retention.svg)
- ![Composite Score with 95% CIs](charts/composite_score_ci.svg)
- ![Per-Language Leak Rate](charts/per_language_leak_rate.svg)
- ![Hard Bare-Indic Stress Split](charts/stress_split_bare_indic.svg)

## Reproducibility

```powershell
.\.venv\Scripts\python.exe -m benchmarks.indicmedpriv_3l.leaderboard --seed 2026 --n-bootstrap 1000 --include-stress --export-json benchmarks/indicmedpriv_3l/latest_leaderboard.json --export-md benchmarks/indicmedpriv_3l/LEADERBOARD.md --export-charts benchmarks/indicmedpriv_3l/charts
```
