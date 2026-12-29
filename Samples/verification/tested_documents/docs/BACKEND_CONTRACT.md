# Secret Wards — Backend Integration Contract (v1)

**Status:** FROZEN (Backend Contract for Frontend Integration)  
**Team:** Knight Rebels (`raksha.toml`)  
**Scope:** Authoritative CLI, I/O, schema, exit-code, quarantine, determinism, performance, and configuration contract for integrating a frontend or orchestrator on top of the Secret Wards privacy firewall.

---

## 1. CLI Entry Point & Arguments

The backend exposes a single offline CLI entry point at the repository root (`main.py`), matching `raksha.toml`:

```bash
python main.py --input <INPUT_DIR> --output <OUTPUT_DIR>
```

| Argument | Required | Type | Description |
|---|---|---|---|
| `--input` | Yes | Directory path | Existing, readable directory tree containing raw hospital export files. **Read-only** — the backend never modifies, creates, or deletes anything inside `--input`. |
| `--output` | Yes | Directory path | Target output directory. Created automatically if absent; if reusing an existing directory, the caller should pass a fresh directory per job so stale files from prior runs do not remain in `sanitized/`. |

**Notes:**
- `RAKSHA_SECRET` is passed **exclusively via environment variable**, never as a CLI flag (prevents leakage in process listings / shell history).
- No other CLI flags exist in the frozen submission contract. Custom policy files can be passed only via the Python API (`run_pipeline(inp_dir, out_dir, policy_path=...)`) or by editing `config/policy.yaml`.
- On Windows, single-quoted POSIX paths produced by `shlex.quote` are normalized automatically by `_normalize_cli_path()`.

---

## 2. Expected Input Directory Structure

Any arbitrary nested directory tree under `--input` is walked deterministically in sorted UTF-8 POSIX relative path order (`followlinks=False`).

### Supported Formats & Encodings
| Format | Extensions / Sniffing | Encodings Accepted | Behavior |
|---|---|---|---|
| **CSV / TSV / Pipe / Semicolon** | `.csv`, `.tsv` (auto-sniffs `,`, `\|`, `\t`, `;` requiring consistent column count) | UTF-8, UTF-8 with BOM, UTF-16 (LE/BE with BOM), validated `cp1252` | Preserves delimiter, column count, row count, and UTF-8 output; renames PII headers to `col_i`. |
| **JSON** | `.json` (and JSON objects/arrays inside `.txt`/`.md`/`.log`) | UTF-8, UTF-8-BOM, UTF-16-BOM, validated `cp1252` | Preserves key order, value types, top-level arrays, arbitrary-depth nested patient arrays, and single-patient docs; scrubs PII keys, metadata, and base64 payloads (up to 4 nested layers). |
| **FHIR R4 Bundle** | JSON with `"resourceType": "Bundle"` | Same as JSON | Preserves R4 structural validity; remaps `id`/`fullUrl`/`reference` via HMAC UUIDv4; supports single-patient (`doc`), multi-patient (`/entry/N`), `RelatedPerson`, `contained[]` (per-entry scoped `#id`), nested `extension[].extension[]`, XHTML narratives, and `DocumentReference` base64 attachments. |
| **Plain Text** | `.txt`, `.md`, `.log`, or extensionless UTF-8 text | Same as JSON | Preserves line structure and newline style (`\n` / `\r\n`), pipe-delimited & whitespace-aligned OPD tables, embedded JSON/KV snippets, English/Hindi/Hinglish text, and clinical values. |

### Limits & Naming
- **Filenames:** Arbitrary subdirectories, spaces, special characters, and Unicode names are supported. Any directory or filename component containing PII (names, MRNs, phones, Aadhaar, ABHA, PAN, email, PMJAY) is deterministically renamed to `rec_<12-hex-hmac><ext>` and mapped in `report.json` (`input_sha256` -> `output`).
- **Max file size:** `52,428,800` bytes (`50 MB`, configurable in `config/policy.yaml` via `max_file_bytes`). Larger files are quarantined (`too_large`).
- **Max JSON nesting depth:** `100` (configurable via `max_json_depth`). Deeper JSON files are quarantined (`too_large`) iteratively without hitting Python recursion limits.
- **Empty input directory (0 files):** Valid. Succeeds with exit code `0`, empty `sanitized/`, empty `records.jsonl`, and `files_total: 0`.

---

## 3. Output Directory Structure

On exit code `0`, `{output}` contains **strictly three top-level entries**:

```text
{output}/
├── sanitized/       # Mirror of input directory tree (UTF-8, PII-renamed paths where needed)
├── report.json      # Processing manifest, counts, timing, peak RSS (schema: raksha-report/1)
└── records.jsonl    # Per-record patient pseudonym index (one JSON object per line)
```

**Strict guarantees:**
- Quarantined files are **never** copied into `sanitized/` and no `quarantine/` folder is written (zero raw-copy risk).
- No `logs/` folder or temp files are left in `{output}`, `TMPDIR`, or `HOME`.
- `records.jsonl` and `report.json` are written atomically via sibling temp files + `os.replace`, with automatic temp-file cleanup on failure so a partial/corrupt `report.json` is never left behind.
- All text files in `sanitized/` are written as strict UTF-8.

---

## 4. Structured Output Schemas

### 4.1 `report.json` (`raksha-report/1`)

```json
{
  "schema": "raksha-report/1",
  "files": [
    {
      "input_sha256": "9f2c...64-hex-chars...",
      "output": "sanitized/discharge/doc_0007.txt",
      "status": "sanitized"
    },
    {
      "input_sha256": "51aa...64-hex-chars...",
      "output": null,
      "status": "quarantined",
      "reason": "unsupported_format"
    }
  ],
  "counts": {
    "files_total": 200,
    "files_sanitized": 192,
    "files_quarantined": 8,
    "records_processed": 816,
    "identifiers_detected": 3030,
    "records_linked": 770,
    "records_generalized": 2164,
    "records_suppressed": 0,
    "records_quarantined": 0
  },
  "timing": {
    "seconds": 1.597
  },
  "resources": {
    "peak_rss_mb": 41.0
  }
}
```

| Field | Type | Constraints / Semantics |
|---|---|---|
| `schema` | `string` | Always `"raksha-report/1"`. |
| `files` | `array<object>` | Exactly one entry per discovered input file in deterministic POSIX sort order. Input files are identified **only** by raw byte `input_sha256` (never raw filenames, which may contain PII). |
| `files[].input_sha256` | `string` | Lowercase 64-char SHA-256 hex digest of raw input file bytes. |
| `files[].output` | `string \| null` | Relative path `"sanitized/..."` when `status == "sanitized"`; `null` when `status == "quarantined"`. |
| `files[].status` | `string` | `"sanitized"` or `"quarantined"`. |
| `files[].reason` | `string` (optional) | Present when `status == "quarantined"` (see Section 8 for exact enum). |
| `counts.files_total` | `integer` | Equals `files_sanitized + files_quarantined == len(files)`. |
| `counts.files_sanitized` | `integer` | Exact count of files written under `sanitized/`. |
| `counts.files_quarantined` | `integer` | Exact count of quarantined files. |
| `counts.records_processed` | `integer` | Exact line count of `records.jsonl`. |
| `counts.identifiers_detected` | `integer` | Total PII entity/surface replacements across all sanitized files. |
| `counts.records_linked` | `integer` | Count of `records.jsonl` entries where `patient != null`. |
| `counts.records_generalized` | `integer` | Total privacy generalizations (date shifts, age bands, DOB generalisations, PIN/address coarsening). |
| `counts.records_suppressed` | `integer` | Currently `0` (record-level suppression is not used; quasi-identifier widening/DOB suppression preserves 100% record retention). |
| `counts.records_quarantined` | `integer` | Currently `0` (quarantine operates at file granularity). |
| `timing.seconds` | `number` | Monotonic wall-clock execution time in seconds (rounded to 3 decimals). |
| `resources.peak_rss_mb` | `number` | Peak resident set size in megabytes (`ru_maxrss` on Linux/macOS, `PeakWorkingSetSize` on Windows). |

### 4.2 `records.jsonl`

Newline-delimited JSON (`\n`), sorted deterministically by `(file, loc)`, keys sorted alphabetically:

```json
{"file": "sanitized/registration/reg.csv", "loc": "row:0", "patient": "PSN-7Q2K9D4M2A"}
{"file": "sanitized/opd/visits.json", "loc": "/visits/0", "patient": "PSN-7Q2K9D4M2A"}
{"file": "sanitized/top_array.json", "loc": "/0", "patient": "PSN-7Q2K9D4M2A"}
{"file": "sanitized/fhir/multi.json", "loc": "/entry/1", "patient": "PSN-9B4X2H7K1P"}
{"file": "sanitized/notes/ambiguous.txt", "loc": "doc", "patient": null}
```

| Field | Type | Semantics |
|---|---|---|
| `file` | `string` | Output path relative to `{output}`, always prefixed with `"sanitized/"`. |
| `loc` | `string` | Input record locator: `"row:N"` (0-based CSV/TSV data row, header excluded), RFC 6901 JSON Pointer (`"/visits/3"`, `"/0"`, `"/entry/1"`), or `"doc"` (whole plain-text note, single-patient FHIR Bundle, or single-object JSON). |
| `patient` | `string \| null` | Keyed Crockford Base32 pseudonym (`PSN-` + 10 chars from `[0-9A-HJKMNP-TV-Z]`) guaranteed to appear inside the exported record, or `null` when evidence is non-patient or ambiguous (zero-false-merge floor). |

---

## 5. Exit Codes, Stdout & Stderr Contract

The backend installs safe exception handlers (`install_safe_error_handlers()`) that suppress raw Python tracebacks, filenames, and cell contents from stderr so **zero PII or secrets can ever leak via process output**.

| Exit Code | Meaning | Stdout | Stderr | Output Dir State |
|---:|---|---|---|---|
| **`0`** | **Success** (including runs where some or all files were cleanly quarantined) | Single counter line: `files <T> sanitized <S> quarantined <Q> records <R>` | Empty | Complete valid 3-entry output (`sanitized/`, `report.json`, `records.jsonl`). |
| **`2`** | **Invalid CLI arguments** (`argparse` error, e.g., missing `--input` or `--output`) | Empty | `usage: main.py ...` | Untouched. |
| **`3`** | **Missing or empty `RAKSHA_SECRET`** (`MissingSecretError`) | Empty | `ERROR: RAKSHA_SECRET is missing or empty` | Untouched (fail-closed). |
| **`4`** | **Missing or invalid `--input`** (`FileNotFoundError` / `NotADirectoryError`) | Empty | `ERROR: Input directory does not exist or is not a directory` | Untouched (fail-closed). |
| **`5`** | **Permission / filesystem I/O error** (`PermissionError`, `IsADirectoryError`, `OSError` including `ENOSPC` disk full) | Empty | `ERROR: Filesystem error (<ExcClassName>)` | No corrupt/partial `report.json` left behind. |
| **`1`** | **Other fatal runtime error** (e.g., `MemoryError` or unexpected exception) | Empty | `ERROR: <ExcClassName>` | No `report.json` written. |

### External Contract Validation Exit Codes (`validate_output.py`)
If the frontend optionally invokes `validate_output.py --input <IN> --output <OUT>`:
- Exit `0` + `"CONTRACT OK"` on stdout = valid output contract.
- Exit `1` + `"CONTRACT PROBLEMS FOUND"` on stdout = validation failure (missing `sanitized/`/`report.json`, non-UTF-8 file, silent drop, or invalid `records.jsonl`).

---

## 6. Environment Variables

| Variable | Required | Valid Format / Constraints | Behavior |
|---|---|---|---|
| `RAKSHA_SECRET` | **Yes** | Any non-empty UTF-8 string (ASCII, symbols, Unicode, up to OS env limit — verified up to 16 KB). Recommended: >= 32 random hex/base64 chars per release. | Key material for HKDF-SHA256 deriving 4 domain-separated 256-bit subkeys (`pseudonym`, `dateshift`, `filename`, `scratch`). Empty/unset fails closed with exit code `3`. Never written to stdout, stderr, logs, or output files. |
| `PYTHONUTF8` | Recommended (`"1"`) | `"1"` | Ensures UTF-8 default I/O on Windows consoles. |
| `RAKSHA_INPUT` / `RAKSHA_OUTPUT` | Optional | Directory paths | Ignored when `--input`/`--output` CLI flags are supplied; safe to pass per competition runner convention. |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | Optional | `"1"` | Backend makes zero network calls regardless; safe to set for offline enforcement. |
| `TZ`, `LC_ALL`, `PYTHONHASHSEED` | Optional | Any | Output is strictly invariant across timezone, locale, and hash-seed settings. |

---

## 7. Runtime Requirements

- **Python:** Python `3.10`–`3.13` (tested on Python `3.13.14` Windows and `ubuntu-latest` Linux CI + offline Docker).
- **Dependencies (`requirements.txt`):**
  - `PyYAML==6.0.3`
  - `cryptography==50.0.1`
  - `regex==2026.9.29`
- **Network:** **None** (100% offline; zero model downloads, zero external API calls).
- **Hardware:** CPU-only (1–2 vCPUs). Default processing is RAM-only with peak RSS ~`35–70 MB` up to `10,000` records (well under the `4,096 MB` sandbox limit).

---

## 8. Quarantine Behavior & Encrypted-Input Rejection

A file is quarantined whenever safe, format-preserving sanitization cannot be guaranteed. **Encrypted, password-protected, and unreadable inputs are rejected immediately** via bounded `<= 16 KB` head/tail magic-byte, armor-header, and encoding-readability checks (`_detect_encrypted_or_unreadable()` in `src/ingest.py`) **before** any full-file decoding, CSV sniffing, JSON parsing, OCR, text extraction, or base64 decoding is attempted. Quarantined files are **never copied into `sanitized/`**; instead they appear in `report.json -> files[]` with `"status": "quarantined"`, `"output": null`, `"input_sha256": "<sha256>"`, and `"reason"`.

| `reason` Value | Trigger Conditions | Frontend Display Recommendation |
|---|---|---|
| `encrypted_or_unreadable` | Encrypted/password-protected containers (ZIP GP bit 0/6 or AES/Office `EncryptedPackage`, PDF `/Encrypt` dictionary, encrypted `.gpg`/`.pgp`/`.age`/`.enc`/`.p7m`/`.p7c`/`.kdbx`), ASCII-armored ciphertext (`-----BEGIN PGP MESSAGE-----`, OpenSSL `Salted__` / Base64 `U2FsdGVkX1...`, `age-encryption.org/v1`, `PKCS7`/`CMS`/`ENCRYPTED PRIVATE KEY`, JWE compact tokens), or random/corrupt binary / undecodable non-text byte streams (`corrupted_encoding` at full-file decode also maps here). **Detected via bounded header/magic check first; zero decryption, OCR, extraction, or sanitization is ever attempted.** | "Encrypted, password-protected, or unreadable file — rejected before processing and excluded from release. Decrypt upstream before re-running if clinical export is intended." |
| `unsupported_format` | Unencrypted binary/unsupported formats (`.pdf` without `/Encrypt`, `.zip`/Office without encryption flags, `.jpg`/`.png`/`.gif`/`.bmp`/`.webp`, `.xml`/`.hl7`/HTML, non-plaintext extensions) or JSON disguised under `.csv`/`.tsv`. | "Unsupported unencrypted file format (not exported to release; manual review/OCR required)." |
| `empty_file` | 0-byte or whitespace-only files. | "Empty file skipped (not exported)." |
| `malformed_structure` | Unparseable JSON, inconsistent/ragged CSV column counts across rows, or unexpected sanitizer structural failure. | "Malformed CSV/JSON structure (quarantined safely)." |
| `too_large` | File size exceeds `max_file_bytes` (default `50 MB`) OR JSON nesting depth exceeds `max_json_depth` (default `100`). | "File exceeded safety size/nesting limit (quarantined)." |
| `unsafe_path` | Symlink escaping the `--input` root directory. | "Blocked unsafe symlink outside input root." |
| `unreadable_file` | OS `stat()` failure while discovering input file. | "Unreadable input file (permission or I/O error)." |
| `verification_failed` | Post-sanitization gate (`src/verify.py`) detected non-UTF-8 output, secret echo, surviving strong direct ID (ABHA/PAN/PMJAY in plain or base64), CSV row/col mismatch, invalid JSON, or broken FHIR R4 reference. | "Failed post-sanitization safety verification (blocked from export)." |

- **Exit code on encrypted/quarantined files:** Remains **`0`** for the overall batch (assuming remaining readable files succeed), because quarantine is a safe non-fatal disposition recorded per file in `report.json` while `counts.files_quarantined` increments and `records.jsonl` omits quarantined files.
- **Mapping quarantined SHA-256 back to UI filenames:** Because `report.json` intentionally omits raw filenames, paths, headers, and metadata (an encrypted file's name/metadata may leak PII), the frontend — which holds the local pre-run file list inside the trusted hospital environment — can precompute `SHA-256(file_bytes)` before invoking the backend and join `report.json.files[].input_sha256` locally in-memory to show the operator which local file was rejected, **without writing that mapping into the sanitized release**.
- **What the frontend must NOT do (Encrypted-Input Safety Rules):**
  1. Never attempt client-side decryption, password prompting/cracking, or brute-forcing on quarantined encrypted files.
  2. Never display raw encrypted bytes, armored blocks, ciphertext headers, or raw quarantined filenames inside the sanitized release UI/export archive.
  3. Never treat a quarantined file (`status: "quarantined"`, `output: null`) as sanitized or bundle its original bytes into the exported output directory.

---

## 9. Determinism & Unlinkability Guarantees

- **Byte-for-byte determinism:** Given identical `--input` bytes, `config/policy.yaml`, and `RAKSHA_SECRET`, repeated runs produce **byte-identical** `sanitized/` trees and `records.jsonl` across:
  - Repeated invocations
  - Different working directories
  - Different `PYTHONHASHSEED` values (`0`, `42`, `999999`)
  - Different timezones (`UTC`, `Pacific/Kiritimati`, `America/New_York`, `Asia/Kolkata`) and locales (`LC_ALL=C`)
  - Different wall-clock dates (`faketime`)
  - Concurrent parallel runs reading the same input directory
  *(Note: `report.json` `timing.seconds` and `resources.peak_rss_mb` naturally vary slightly per run; `report.json` `files` and `counts` are deterministic.)*
- **Cross-release unlinkability:** Changing `RAKSHA_SECRET` deterministically rotates all `PSN-...` pseudonyms (HMAC-SHA256), all renamed `rec_...` filenames (HMAC-SHA256), all FHIR UUIDs (HMAC-SHA256), and all per-patient date shifts (`±[30, 1095]` days) while preserving 100% of within-patient date intervals and stay lengths.

---

## 10. Measured Performance Bounds

Measured on local CPU (Python 3.13, Windows) across practice-data, generated-data, and synthetic stress workloads:

| Workload | Files | Records | Wall Time | Peak RSS |
|---|---:|---:|---:|---:|
| Generated `HELD-OUT-SHIFT` (24 pts) | 29 | 67 | `~0.26s` | `35.5 MB` |
| Generated `HELD-OUT-SHIFT` (500 pts) | 29 | 543 | `~0.49s` | `38.0 MB` |
| Practice `kit/dev/input` (48 pts, mixed formats) | 200 | 816 | `~1.60s` | `41.0 MB` |
| Synthetic Scale Batch (600 pts x 2 formats) | 2 | 1,200 | `~2.0s` | `~42 MB` |
| Synthetic Many-Files Batch (1,050 TXT notes) | 1,050 | 1,050 | `~20s` | `~48 MB` |
| Synthetic Large Table (10,000-row CSV) | 1 | 10,000 | `~16.3s` | `68.0 MB` |
| Synthetic Large Base64 Attachment (~1.2 MB / 17k lines) | 1 | 1 | `~7.5s` | `~55 MB` |

**Scaling guidance for frontend timeouts:** Set job timeout to `max(60s, 0.01s * records + 0.05s * files)` (hard ceiling `900s` matching competition limit). Linkage is O(N) phonetically blocked; Pass-2 registry lookup is O(1) hash/deletion-indexed.

---

## 11. Known Limitations

1. **No OCR / binary content parsing:** Scanned PDFs, JPEGs/PNGs, Office docs, archives, and HL7 CDA XML are quarantined safely (`unsupported_format`) rather than text-extracted.
2. **Non-Latin / non-Devanagari scripts:** Latin and Devanagari have full transliteration, phonetic, and fuzzy matching. Other regional Indic scripts (Tamil, Bengali, Telugu, Gurmukhi, etc.) are scrubbed via structured columns, labeled fields (`Patient Name:`, etc.), and Pass-1 cross-file/intra-doc exact propagation — **unlabeled** names in those scripts that never appear in any structured field or label in the batch are not detected.
3. **Zero-false-merge homonym floor:** Records lacking a strong ID, corroborated phone, or unique `(name + DOB/relative/village+age+sex)` anchor intentionally emit `"patient": null` rather than guessing across homonyms.
4. **Residual targeted attack (`A5`) on preserved clinical fields:** Diagnoses, ICD-10/LOINC codes, hospitals, wards, districts, medications, and exact stay lengths are preserved verbatim (`probes_kept_rate = 1.000`). If an external adversary already knows a patient's rare diagnosis + hospital + exact length of stay, residual targeted inference remains even after hierarchical `k`-anonymity (`10yr -> 20yr -> 30yr/60+` age bands + DOB suppression).
5. **Single-run RAM model:** The default CLI processes the batch in RAM (peak ~`68 MB` at `10k` rows). While `src/secure.py` ships a tested `AES-256-GCM` `EncryptedScratchSpill` class, the CLI does not automatically spill multi-gigabyte batches to disk.

---

## 12. Recommended Frontend Invocation Pattern

### Recommended: Subprocess Isolation (Preferred for Web/Desktop UIs)

Run `main.py` as a child process with `shell=False`, a fresh per-job output directory, and an explicit environment dictionary:

```python
import json, os, subprocess, sys
from pathlib import Path

def run_firewall_job(repo_root: Path, input_dir: Path, output_dir: Path, secret: str, timeout_s: int = 900) -> dict:
    if not secret:
        raise ValueError("RAKSHA_SECRET must be non-empty")
    env = {
        **os.environ,
        "RAKSHA_SECRET": secret,
        "PYTHONUTF8": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    proc = subprocess.run(
        [sys.executable, str(repo_root / "main.py"), "--input", str(input_dir), "--output", str(output_dir)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        return {"ok": False, "exit_code": proc.returncode, "error": proc.stderr.strip()}
    report = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
    return {"ok": True, "exit_code": 0, "summary": proc.stdout.strip(), "report": report}
```

**Why subprocess over direct import:**
- Guarantees process-level `peak_rss_mb` accuracy and full memory reclamation between jobs.
- Prevents `install_safe_error_handlers()` (which mutates `sys.excepthook` and `warnings`) from affecting the frontend web server process.
- Isolates `RAKSHA_SECRET` per job without mutating global `os.environ` across concurrent requests.

### Optional: Direct Python Import (Single-Tenant Scripts Only)
`from main import run_pipeline` -> `rc = run_pipeline(Path(inp), Path(out), policy_path=Path("custom_policy.yaml"))`. Requires `os.environ["RAKSHA_SECRET"]` to be set before invocation and raises typed Python exceptions (`MissingSecretError`, `FileNotFoundError`, `NotADirectoryError`, `OSError`) instead of returning exit codes `3`/`4`/`5`.

---

## 13. Frontend UI Guidance: Progress, Errors & Quarantine Events

- **Progress display:** The backend is a batch two-pass pipeline (Pass 1 must scan all files before Pass 2 writes any output) and emits no mid-run stdout lines (to prevent side-channel leaks). The frontend should display an **indeterminate progress indicator** with pre-computed file count (`"Scanning & sanitizing N files (Pass 1 -> Pass 2 -> Verification)..."`), transitioning to the full KPI dashboard once exit code `0` returns and `report.json` is parsed.
- **KPI cards from `report.json`:** Display `files_sanitized / files_total`, `files_quarantined`, `records_processed`, `records_linked` (and unlinked `records_processed - records_linked`), `identifiers_detected`, `records_generalized`, `timing.seconds`, and `resources.peak_rss_mb`.
- **Quarantine banner & table:** Whenever `counts.files_quarantined > 0`, highlight a non-blocking warning banner ("N files quarantined and excluded from sanitized release") and render a table of quarantined items showing `input_sha256[:12]` (or locally matched pre-run filename in-memory only) and human-readable `reason` from Section 8 (for `reason == "encrypted_or_unreadable"`, display a locked-file / encrypted-input alert telling the operator the file was rejected before processing and must be decrypted upstream before re-uploading; never attempt decryption or preview raw encrypted bytes in the UI).
- **Error mapping:** Map exit codes `3` -> prompt user to enter/generate a release secret; `4` -> invalid/missing input folder message; `5` -> disk/permission check message; `1` -> unexpected engine error (`stderr` is guaranteed safe to display directly to the user).
- **Security hygiene in the UI:** Never persist `RAKSHA_SECRET` to browser `localStorage`, URL query strings, or log files; treat it as an ephemeral per-release password field (with an optional "Generate 256-bit secret" button).

---

## 14. Frontend-Facing Configuration (`config/policy.yaml`)

All tunable backend policy parameters reside in `config/policy.yaml`:

```yaml
age_band_years: 10
elderly_open_band: 85
date_shift_min_days: 30
date_shift_max_days: 1095
dob_policy: year_only
pin_prefix_digits: 3
psn_prefix: "PSN-"
psn_chars: 10
max_file_bytes: 52428800
max_json_depth: 100
regex_timeout_sec: 0.25
min_group_size: 5
```

| Key | Default | Safe Range | Effect & Frontend Guardrail |
|---|---:|---|---|
| `age_band_years` | `10` | `5`, `10`, `20` | Base disjoint age band width for dense (`k >= min_group_size`) cells. Smaller = higher utility, higher `A4` risk. |
| `elderly_open_band` | `85` | `60`–`90` | Open-ended upper age cap (e.g., `85+`). |
| `date_shift_min_days` | `30` | `7`–`90` | Minimum absolute per-patient shift offset in days (must be `< date_shift_max_days`). |
| `date_shift_max_days` | `1095` | `365`–`1825` | Maximum absolute shift offset (`±3` yrs minimizes cross-visit `A7` collisions while preserving all stay lengths). |
| `dob_policy` | `"year_only"` | `"year_only"` | Base DOB generalization (`YYYY`) when cell satisfies `k >= min_group_size`; sparse cells automatically suppress to `[DOB]` (omitted in FHIR). |
| `pin_prefix_digits` | `3` | `2`–`3` | Leading digits kept on 6-digit Indian PIN codes (`NNN***`). Do not set `> 3`. |
| `psn_prefix` | `"PSN-"` | Short ASCII prefix | Prefix for issued pseudonyms (`[A-Z0-9-]{1,8}`). |
| `psn_chars` | `10` | `8`–`12` | Crockford Base32 characters following prefix (10 chars = 50 bits entropy; PAN shapes automatically avoided). |
| `min_group_size` | `5` | `1`–`20` | Empirical `k`-anonymity threshold on `(district, age_band, sex)`. Values `< min_group_size` suppress DOB and widen age bands (`10yr -> 20yr -> 30yr/60+`). Setting `1` disables adaptive widening. |
| `max_file_bytes` | `52428800` | `1 MB`–`200 MB` | Quarantine threshold (`too_large`) per input file. |
| `max_json_depth` | `100` | `20`–`500` | Iterative JSON nesting guard (`too_large`) preventing stack exhaustion. |
| `regex_timeout_sec` | `0.25` | `0.1`–`2.0` | Per-pattern ReDoS timeout in `regex` engine. |

**Contract invariance warning:** The frontend must **never** expose toggles to disable PII scrubbing, enable clinical-field suppression, or weaken hard linkage conflict vetoes — those invariants are hardcoded floors in the backend.
