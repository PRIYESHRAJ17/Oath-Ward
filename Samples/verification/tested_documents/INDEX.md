# OathWard — Tested Documents Archive

**Directory:** `C:\Users\Lenovo\Downloads\OathWard\OathWard\tested_documents\`
**Source:** Copied (originals preserved) from `C:\Users\Lenovo\Downloads\OathWard\OathWard\` (extracted from `OathWard.zip`).
**Last Verification Run:** 2026-12-29 using `.venv_local` (Python 3.14, 64-bit).

## Contents

- `docs/` — Contract, judge claims matrix, project brief PDF/MD, OpenAPI spec, Postman collection
- `benchmarks/indicmedpriv_3l/` — `LEADERBOARD.md`, `latest_leaderboard.json`, and 4 benchmark SVG charts
- `README.md (root)` — `METRICS.md`, `STATE.md`, `DECISIONS.md`, `RECON.md`, `SPEC_ERRATA.md`, `README.md`
- `demo_verification/` — `judge_bundle.json`, `manifest.json`, `node_public_key.json`, `README.md`
- `run_results/` — Fresh output from running local verification checks with `.venv_local`:
  - `oathward_verify_report.txt` & `oathward_verify_report.json` — **PASS (9/9 checks, exit 0)**
  - `stage_preflight_report.txt` & `stage_preflight_report.json` — **6/7 gates PASS** (Gates 1–6 PASS, including all 5/5 live acts; Gate 7 fails only because `git` and `node` CLIs are not installed on this machine)

## Latest Verification Summary

### 1. Offline Verifier (`oathward_verify.py --strict`) — **PASS (9/9)**
- `key_trust`: PASS (`pinned_trusted_key | key_id=ow-pqsig-ded76b5139a4`)
- `zk_compliance_dp_proof`: PASS (`6/6 statements`)
- `worm_ledger`: PASS (`1 entries (0 unsigned)`)
- `c2pa_manifest`: PASS (`FULL_PQ_MLDSA65+ED25519 | key_id=ow-pqsig-ded76b5139a4`)
- `miau_certificate`: PASS (`FULL_PQ_MLDSA65+ED25519 | key_id=ow-pqsig-ded76b5139a4`)
- `timestamp_sanity`: PASS (`checked=5`)
- `zero_pii_sanity`: PASS (`matches=0`)
- `merkle_full_batch_binding`: PASS (`samples=36/36`)
- `placeholder_sanity`: PASS (`clean`)

### 2. Stage Pre-Flight (`tools/stage_preflight.py`) — **6/7 Gates PASS**
- `[PASS]` 1. Cold boot (<2.0s): `0.678s`
- `[PASS]` 2. Base RSS (<512 MB): `43.2 MB`
- `[PASS]` 3. Air-gap self-check: `blocked_probes=4`
- `[PASS]` 4. `demo_pack` manifest: `20/20 sha256 ok | bundles=['judge_bundle.json']`
- `[PASS]` 5. `oathward_verify --strict`: `exit=0 trust=pinned_trusted_key (1044.67 ms)`
- `[PASS]` 6. Live 5-Act Orchestrator: `5/5 passed | 44784.45 ms | act4_miau=real_cohort | omop_erased=5 (5/5 tables)`
  - `act1`: PASS (`24418.99 ms`)
  - `act2`: PASS (`6675.21 ms`)
  - `act3`: PASS (`223.39 ms`)
  - `act4`: PASS (`3293.44 ms`)
  - `act5`: PASS (`10166.09 ms`)
- `[FAIL]` 7. Frontend & git guardrails: `missing=0`, `ext_cdn=0`, `head=83e6dcf` (read from `.git/refs/heads/master`). Fails only because `git` and `node` are not installed on PATH (unmodified `tools/stage_preflight.py` raises `FileNotFoundError` calling `git log -1 --oneline`).

## Local Environment (`.venv_local`)

Created at `C:\Users\Lenovo\Downloads\OathWard\OathWard\.venv_local` using Python 3.14 (since the bundled `.venv` references `C:\Users\Priyesh Raj\...`).
Installed packages include:
- Core (`requirements.txt`): `cryptography==50.0.1`, `PyYAML==6.0.3`, `regex==2026.9.29`
- Multimodal / 5-Act runtime: `numpy`, `scipy`, `pydicom`, `pymupdf`, `pillow`, `pyarrow`, `scikit-learn`, `opencv-python-headless`, `onnxruntime`, `rapidocr-onnxruntime==1.2.3` (`--no-deps` + `pyclipper`, `shapely`, `six`), `duckdb`, `faster-whisper`, `tokenizers`

## Git Status

- Existing repository preserved at `C:\Users\Lenovo\Downloads\OathWard\OathWard\.git` (not overwritten).
- Branch: `master` | Commit: `83e6dcf8812f8afb869c08afd51a3bae125a7f0a`
- Remote: `upstream-secret-wards` -> `https://github.com/PRIYESHRAJ17/Secret-Wards`
- `tested_documents/` is **not** ignored by `.gitignore`.

## To Reach 7/7 Pre-Flight Gates & Re-Run Anytime

1. Install Git and Node.js (optional, needed only for Gate 7):
   ```powershell
   winget install --id Git.Git -e
   winget install --id OpenJS.NodeJS.LTS -e
   ```
2. Re-run checks with `.venv_local`:
   ```powershell
   cd C:\Users\Lenovo\Downloads\OathWard\OathWard
   .\.venv_local\Scripts\python.exe oathward_verify.py --strict --trusted-key demo_pack\node_public_key.json --bundle demo_pack\judge_bundle.json | Tee-Object tested_documents\run_results\oathward_verify_report.txt
   .\.venv_local\Scripts\python.exe oathward_verify.py --strict --trusted-key demo_pack\node_public_key.json --bundle demo_pack\judge_bundle.json --json | Set-Content tested_documents\run_results\oathward_verify_report.json -Encoding UTF8
   .\.venv_local\Scripts\python.exe tools\stage_preflight.py --json | Tee-Object tested_documents\run_results\stage_preflight_report.json
   ```
