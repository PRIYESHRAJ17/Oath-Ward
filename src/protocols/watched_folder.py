"""Hospital Watched-Folder Daemon & Air-Gapped USB Kiosk Mode (Layer 1 — Zero-Trust Ingestion).

Supports unattended hospital drop-folder ingestion AND offline Air-Gapped USB Kiosk mode:
  - Enforces startup `run_airgap_self_check()` and keeps `AirGapSocketGuard()` active during scans
  - Recursive subdirectory scanning (preserving relative output subpaths safely)
  - Proper structured sanitizer routing:
      * `.csv` / `.tsv` -> `src/sanitize/csv_tsv.py` (`sanitize_csv_tsv`)
      * `.ndjson` / `.jsonl` -> `src/sanitize/json_tree.py` (`sanitize_ndjson_text`)
      * `.json` (non-FHIR) -> `src/sanitize/json_tree.py` (`sanitize_json_doc`)
      * `.json` (FHIR R4) -> `src/sanitize/fhir.py` (`sanitize_fhir_bundle` / `abdm_fhir_proxy`)
      * `.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac` -> `src/multimodal/audio_pipeline.py` (PyAV)
  - Cross-file cohort Pass-1/Pass-2 linkage via `src/linkage.py` (`build_strong_clusters`)
  - Atomic temp-file + `os.replace` writes across all sanitized outputs, manifests, and receipts
  - SQLite WAL `seen_hashes` ledger avoiding re-processing unchanged files across restarts
  - Dead-letter queue folder for failed/corrupt/encrypted/pediatric-blocked inputs
  - PQ-signed (`ML-DSA-65 + Ed25519`) zero-PHI batch manifest (`batch_manifest.json`)
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from src.governance.pq_crypto import get_node_signer, verify_hybrid_json_signature
from src.linkage import RecordProfile, build_strong_clusters
from src.multimodal.audio_pipeline import sanitize_clinical_audio
from src.multimodal.document_pipeline import (
    EncryptedDocumentError,
    sanitize_clinical_docx,
    sanitize_clinical_image,
    sanitize_clinical_pdf,
    sanitize_clinical_xlsx,
)
from src.multimodal.medical_imaging import scrub_dicom_bytes
from src.privacy import shift_days_for_key
from src.protocols.abdm_fhir_proxy import sanitize_fhir_r4_payload
from src.protocols.hl7_mllp import sanitize_hl7_v2_message
from src.pseudonym import issue_psn
from src.sanitize.csv_tsv import sanitize_csv_tsv
from src.sanitize.fhir import sanitize_fhir_bundle
from src.sanitize.json_tree import find_json_record_arrays, sanitize_json_doc, sanitize_ndjson_text
from src.sanitize.text import sanitize_text_doc
from src.secure import derive_keys
from src.security.airgap import AirGapSocketGuard, run_airgap_self_check
from src.security.pediatric_gate import evaluate_pediatric_gate
from src.security.prompt_firewall import scan_and_neutralize_text

AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".flac"})
_SQLITE_SIDE_SUFFIXES: tuple[str, ...] = (".sqlite", ".sqlite-wal", ".sqlite-shm", ".db-wal", ".db-shm")

_AIRGAP_LOCK = threading.Lock()
_AIRGAP_DEPTH = 0
_AIRGAP_GUARD: AirGapSocketGuard | None = None

_AADHAAR_RE = re.compile(r"\b(\d{4}[\s-]?\d{4}[\s-]?\d{4})\b")
_ABHA_RE = re.compile(r"\b(\d{2}-\d{4}-\d{4}-\d{4})\b")
_PHONE_RE = re.compile(r"(?:\+91[\s-]?)?\b([6-9]\d{9})\b")
_MRN_RE = re.compile(r"(?i)\b(?:MRN|UHID|IPD|PAT[-_ ]?ID)\s*[:=#]?\s*([A-Z0-9][A-Z0-9\-/]{3,20})\b")


@contextlib.contextmanager
def _airgap_guard_context() -> Iterator[AirGapSocketGuard]:
    """Reference-counted thread-safe wrapper keeping `AirGapSocketGuard()` active across scans."""
    global _AIRGAP_DEPTH, _AIRGAP_GUARD
    with _AIRGAP_LOCK:
        if _AIRGAP_DEPTH == 0:
            guard = AirGapSocketGuard(allow_loopback=True)
            guard.__enter__()
            _AIRGAP_GUARD = guard
        _AIRGAP_DEPTH += 1
        active = _AIRGAP_GUARD
    assert active is not None
    try:
        yield active
    finally:
        with _AIRGAP_LOCK:
            _AIRGAP_DEPTH -= 1
            if _AIRGAP_DEPTH == 0 and _AIRGAP_GUARD is not None:
                _AIRGAP_GUARD.__exit__(None, None, None)
                _AIRGAP_GUARD = None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write binary content via temp file in same directory + fsync + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    _atomic_write_bytes(path, text.encode(encoding))


def _sha256_file(path: Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class _SeenHashesLedger:
    """SQLite WAL ledger preventing re-processing of unchanged files across daemon restarts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_hashes (
                    sha256 TEXT PRIMARY KEY,
                    rel_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    psn TEXT,
                    modality TEXT,
                    output_file TEXT,
                    quarantined INTEGER NOT NULL DEFAULT 0,
                    processed_at_utc TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def has_hash(self, file_sha256: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM seen_hashes WHERE sha256 = ?",
                (file_sha256,),
            ).fetchone()
            return row is not None

    def record(
        self,
        *,
        file_sha256: str,
        rel_path: str,
        size_bytes: int,
        mtime_ns: int,
        psn: str | None,
        modality: str,
        output_file: str | None,
        quarantined: bool,
    ) -> None:
        now_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO seen_hashes
                    (sha256, rel_path, size_bytes, mtime_ns, psn, modality, output_file, quarantined, processed_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_sha256,
                    rel_path,
                    int(size_bytes),
                    int(mtime_ns),
                    psn,
                    modality,
                    output_file,
                    1 if quarantined else 0,
                    now_utc,
                ),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM seen_hashes").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "_SeenHashesLedger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _safe_rel_output_name(rel_subdir: Path, filename: str) -> str:
    if rel_subdir == Path(".") or not str(rel_subdir).strip():
        return filename
    return (rel_subdir / filename).as_posix()


def _safe_out_path(out_dir: Path, rel_subdir: Path, filename: str) -> Path:
    base = out_dir.resolve()
    target = (base / rel_subdir / filename).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Output path escapes outbox_dir: {rel_subdir}") from exc
    return target


def _write_dead_letter(
    dead_letter_dir: Path,
    src_path: Path,
    file_sha256: str,
    reason: str,
    *,
    error_detail: str = "",
    modality: str = "unknown",
) -> str:
    """Persist failed/corrupt/encrypted/pediatric-blocked item metadata + raw copy to dead-letter queue."""
    dead_letter_dir.mkdir(parents=True, exist_ok=True)
    short_hash = file_sha256[:16]
    ext = src_path.suffix.lower() or ".bin"
    quarantined_name = f"{short_hash}{ext}.quarantined"
    meta_name = f"{short_hash}.error.json"
    if src_path.is_file():
        try:
            _atomic_write_bytes(dead_letter_dir / quarantined_name, src_path.read_bytes())
        except OSError:
            quarantined_name = ""
    meta = {
        "schema": "oathward.watched-folder.dead-letter/v1",
        "sha256": file_sha256,
        "modality": modality,
        "reason": reason,
        "error_detail": error_detail[:240] if error_detail else "",
        "quarantined_file": quarantined_name or None,
        "quarantined_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _atomic_write_text(dead_letter_dir / meta_name, json.dumps(meta, indent=2, ensure_ascii=False))
    return meta_name


def _populate_profile_from_dict(prof: RecordProfile, obj: dict[str, Any]) -> None:
    for k, v in obj.items():
        if v is None:
            continue
        kl = str(k).strip().casefold()
        s = str(v).strip()
        if not s or isinstance(v, (dict, list)):
            continue
        if kl in ("aadhaar", "aadhar", "aadhaar_no", "uidai") and not prof.aadhaar:
            digits = re.sub(r"\D+", "", s)
            if len(digits) == 12:
                prof.aadhaar = digits
        elif kl in ("abha", "abha_no", "abha_id", "health_id") and not prof.abha:
            prof.abha = s
        elif kl in ("abha_addr", "abha_address") and not prof.abha_addr:
            prof.abha_addr = s
        elif kl in ("pan", "pan_no") and not prof.pan:
            prof.pan = s.upper()
        elif kl in ("email", "e_mail") and not prof.email:
            prof.email = s.lower()
        elif kl in ("insurance_id", "policy_no", "subscriber_id") and not prof.insurance_id:
            prof.insurance_id = s
        elif kl in ("mrn", "uhid", "patient_id", "pat_id", "reg_no", "ipd_no"):
            prof.mrns.add(s)
        elif kl in ("phone", "mobile", "contact", "callback") and not prof.phone:
            prof.phone = s
        elif kl in ("patient_name", "name", "full_name", "rogi_naam") and not prof.name:
            prof.name = s
        elif kl in ("sex", "gender", "ling") and not prof.sex:
            prof.sex = s
        elif kl in ("dob", "birthdate", "birth_date", "date_of_birth") and not prof.dob_exact:
            prof.dob_exact = s[:10]
            if len(s) >= 4 and s[:4].isdigit():
                prof.birth_year = int(s[:4])
                prof.birth_year_exact = True
        elif kl in ("district", "city", "jila", "zila") and not prof.district:
            prof.district = s


def _populate_profile_from_text(prof: RecordProfile, text: str) -> None:
    if not text:
        return
    m_a = _AADHAAR_RE.search(text)
    if m_a and not prof.aadhaar:
        prof.aadhaar = re.sub(r"\D+", "", m_a.group(1))
    m_ab = _ABHA_RE.search(text)
    if m_ab and not prof.abha:
        prof.abha = m_ab.group(1)
    m_ph = _PHONE_RE.search(text)
    if m_ph and not prof.phone:
        prof.phone = m_ph.group(1)
    m_m = _MRN_RE.search(text)
    if m_m:
        prof.mrns.add(m_m.group(1))


def _extract_profiles_for_file(file_path: Path, rel_key: str) -> list[RecordProfile]:
    """Pass-1 cohort extractor scanning dropped files into `RecordProfile` objects."""
    suffix = file_path.suffix.lower()
    profiles: list[RecordProfile] = []
    try:
        if suffix in (".csv", ".tsv"):
            delim = "\t" if suffix == ".tsv" else ","
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            rows = list(csv.reader(io.StringIO(raw), delimiter=delim))
            if len(rows) >= 2:
                header = rows[0]
                for ri, row in enumerate(rows[1:]):
                    prof = RecordProfile(file_rel=rel_key, loc=f"row:{ri}")
                    row_map = {header[ci]: row[ci] for ci in range(min(len(header), len(row)))}
                    _populate_profile_from_dict(prof, row_map)
                    if not (prof.aadhaar or prof.abha or prof.mrns):
                        _populate_profile_from_text(prof, " ".join(row))
                    profiles.append(prof)
            return profiles

        if suffix in (".ndjson", ".jsonl"):
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(raw.splitlines()):
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    prof = RecordProfile(file_rel=rel_key, loc=f"/line/{idx}")
                    _populate_profile_from_dict(prof, obj)
                    profiles.append(prof)
            return profiles

        if suffix == ".json":
            obj = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and obj.get("resourceType"):
                prof = RecordProfile(file_rel=rel_key, loc="fhir")
                entries = (
                    [e["resource"] for e in obj.get("entry") or [] if isinstance(e, dict) and isinstance(e.get("resource"), dict)]
                    if obj.get("resourceType") == "Bundle"
                    else [obj]
                )
                for res in entries:
                    if res.get("resourceType") == "Patient":
                        for ident in res.get("identifier") or []:
                            if isinstance(ident, dict) and ident.get("value"):
                                val = str(ident["value"]).strip()
                                sys_s = str(ident.get("system") or "").lower()
                                if "abha" in sys_s or _ABHA_RE.fullmatch(val):
                                    prof.abha = val
                                elif "aadhaar" in sys_s or "uidai" in sys_s or re.fullmatch(r"\d{12}", re.sub(r"\D+", "", val)):
                                    prof.aadhaar = re.sub(r"\D+", "", val)
                                else:
                                    prof.mrns.add(val)
                        for n0 in res.get("name") or []:
                            if isinstance(n0, dict) and n0.get("text"):
                                prof.name = str(n0["text"]).strip()
                                break
                        for tel in res.get("telecom") or []:
                            if isinstance(tel, dict) and tel.get("value"):
                                prof.phone = str(tel["value"]).strip()
                                break
                        if res.get("gender"):
                            prof.sex = str(res["gender"])
                        if res.get("birthDate"):
                            bd = str(res["birthDate"])
                            prof.dob_exact = bd[:10]
                            if len(bd) >= 4 and bd[:4].isdigit():
                                prof.birth_year = int(bd[:4])
                                prof.birth_year_exact = True
                        break
                profiles.append(prof)
                return profiles
            rec_arrays = find_json_record_arrays(obj)
            if rec_arrays:
                for arr_path, arr_items in rec_arrays:
                    prefix = "/" + "/".join(str(seg) for seg in arr_path) if arr_path else ""
                    for idx, item in enumerate(arr_items):
                        if isinstance(item, dict):
                            prof = RecordProfile(file_rel=rel_key, loc=f"{prefix}/{idx}")
                            _populate_profile_from_dict(prof, item)
                            profiles.append(prof)
            elif isinstance(obj, dict):
                prof = RecordProfile(file_rel=rel_key, loc="doc")
                _populate_profile_from_dict(prof, obj)
                profiles.append(prof)
            return profiles

        if suffix == ".hl7":
            from src.protocols.hl7_mllp import _parse_hl7_delimiters, _unescape_hl7_text  # noqa: PLC0415

            raw = file_path.read_text(encoding="utf-8", errors="replace")
            segs = [s for s in raw.replace("\r\n", "\r").replace("\n", "\r").split("\r") if s.strip()]
            delims = _parse_hl7_delimiters(segs)
            fsep, csep = delims[0], delims[1]
            prof = RecordProfile(file_rel=rel_key, loc="hl7")
            for seg in segs:
                fields = seg.split(fsep)
                if fields and fields[0].upper() == "PID":
                    if len(fields) > 3 and fields[3]:
                        prof.mrns.add(_unescape_hl7_text(fields[3].split(csep)[0], *delims).strip())
                    if len(fields) > 5 and fields[5]:
                        prof.name = _unescape_hl7_text(fields[5].replace(csep, " "), *delims).strip()
                    if len(fields) > 7 and fields[7] and len(fields[7]) >= 4 and fields[7][:4].isdigit():
                        prof.birth_year = int(fields[7][:4])
                        prof.birth_year_exact = True
                    if len(fields) > 8 and fields[8]:
                        prof.sex = fields[8].strip()
                    if len(fields) > 13 and fields[13]:
                        prof.phone = _unescape_hl7_text(fields[13], *delims).strip()
                    if len(fields) > 19 and fields[19]:
                        digits = re.sub(r"\D+", "", _unescape_hl7_text(fields[19], *delims))
                        if len(digits) == 12:
                            prof.aadhaar = digits
                    break
            profiles.append(prof)
            return profiles

        if suffix in (".txt", ".md", ".note"):
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            prof = RecordProfile(file_rel=rel_key, loc="doc")
            _populate_profile_from_text(prof, raw)
            if prof.aadhaar or prof.abha or prof.mrns or prof.phone:
                profiles.append(prof)
            return profiles
    except Exception:
        return []
    return profiles


def _collect_fhir_patient_ages(obj: dict[str, Any]) -> list[tuple[int | None, str | None]]:
    """Collect (age, dob_iso) across ALL Patient resources (top-level, Bundle.entry, and contained[])."""
    from src.protocols.abdm_fhir_proxy import _collect_all_resources  # noqa: PLC0415

    ages: list[tuple[int | None, str | None]] = []
    for res in _collect_all_resources(obj):
        if res.get("resourceType") == "Patient" and res.get("birthDate"):
            bd = str(res["birthDate"]).strip()
            age = max(0, dt.date.today().year - int(bd[:4])) if (len(bd) >= 4 and bd[:4].isdigit()) else None
            ages.append((age, bd))
    return ages


def _build_batch_manifest(
    items: list[dict[str, Any]],
    *,
    airgap_guard_active: bool,
    cohort_linked_clusters: int,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Emit a PQ-signed zero-PHI batch provenance manifest (no raw PHI or raw input filenames)."""
    signer = get_node_signer()
    bid = batch_id or f"batch-{secrets.token_hex(6)}"
    sanitized_items = [
        {
            "sha256": it.get("sha256"),
            "psn": it.get("psn"),
            "modality": it.get("modality"),
            "output_file": it.get("output_file"),
            "quarantined": bool(it.get("quarantined", False)),
            "dead_letter_file": it.get("dead_letter_file"),
        }
        for it in items
    ]
    claim = {
        "schema": "oathward.watched-folder.batch-manifest/v1",
        "batch_id": bid,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "key_id": signer.key_id,
        "signer_suite": "HYBRID-ML-DSA-65+Ed25519",
        "airgap_guard_active": bool(airgap_guard_active),
        "cohort_linked_clusters": int(cohort_linked_clusters),
        "files_processed": len(sanitized_items),
        "quarantined_count": sum(1 for x in sanitized_items if x["quarantined"]),
        "items": sanitized_items,
    }
    signature = signer.sign_json(claim)
    return {
        "claim": claim,
        "signature": signature,
        "verified": verify_hybrid_json_signature(claim, signature)["verified"],
    }


def process_single_drop_file(
    src_path: Path,
    out_dir: Path,
    secret_bytes: bytes,
    policy: dict[str, Any] | None = None,
    *,
    rel_subdir: Path | None = None,
    linked_psn: str | None = None,
    linked_loc_psns: dict[str, str | None] | None = None,
    collision_suffix: str | None = None,
) -> dict[str, Any]:
    """Process a single multi-format clinical file atomically into `out_dir` with zero raw PHI."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = rel_subdir if rel_subdir is not None else Path(".")
    eff_policy = dict(policy or {})
    keys = derive_keys(secret_bytes)
    suffix = src_path.suffix.lower()
    psn = linked_psn or issue_psn(
        keys.pseudonym,
        f"drop:{src_path.name}",
        set(),
        prefix=str(eff_policy.get("psn_prefix", "PSN-")),
        n_chars=int(eff_policy.get("psn_chars", 10)),
    )
    shift_days = shift_days_for_key(keys.dateshift, f"drop:{psn}", min_days=30, max_days=365)
    safe_stem = f"{psn}_{collision_suffix}" if collision_suffix else psn

    def _shift_fn(k: str) -> int:
        return shift_days_for_key(keys.dateshift, f"drop:{k}", min_days=30, max_days=365)

    def _write_out(fname: str, content: str | bytes) -> str:
        target = _safe_out_path(out_dir, sub, fname)
        if isinstance(content, bytes):
            _atomic_write_bytes(target, content)
        else:
            _atomic_write_text(target, content)
        return _safe_rel_output_name(sub, fname)

    if suffix in (".txt", ".md", ".note"):
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        fw = scan_and_neutralize_text(raw)
        cleaned, _, idents, gen = sanitize_text_doc(
            fw.sanitized_text, src_path.name, psn, lambda _k: shift_days, eff_policy
        )
        out_name = _write_out(f"{safe_stem}{suffix}", cleaned)
        return {
            "modality": "text",
            "legacy_modality": "tabular_or_text",
            "psn": psn,
            "output_file": out_name,
            "identifiers_detected": idents,
            "fields_generalized": gen,
            "prompt_threats": fw.threats_detected,
        }

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(raw), delimiter=delim))
        row_psns: dict[int, str | None] = {}
        for ri in range(max(0, len(rows) - 1)):
            lk = f"row:{ri}"
            if linked_loc_psns and lk in linked_loc_psns:
                row_psns[ri] = linked_loc_psns[lk]
            else:
                row_psns[ri] = issue_psn(
                    keys.pseudonym,
                    f"drop:{src_path.name}:{lk}",
                    set(),
                    prefix=str(eff_policy.get("psn_prefix", "PSN-")),
                    n_chars=int(eff_policy.get("psn_chars", 10)),
                )
        cleaned_csv, _recs, idents, gen = sanitize_csv_tsv(
            rows,
            delim,
            src_path.name,
            row_psns,
            _shift_fn,
            eff_policy,
        )
        out_name = _write_out(f"{safe_stem}{suffix}", cleaned_csv)
        return {
            "modality": "csv" if suffix == ".csv" else "tsv",
            "legacy_modality": "tabular_or_text",
            "sanitizer": "src.sanitize.csv_tsv.sanitize_csv_tsv",
            "psn": row_psns.get(0) or psn,
            "rows_processed": max(0, len(rows) - 1),
            "output_file": out_name,
            "identifiers_detected": idents,
            "fields_generalized": gen,
        }

    if suffix in (".ndjson", ".jsonl"):
        raw = src_path.read_text(encoding="utf-8", errors="replace")

        def _ndjson_psn(_item: dict[str, Any], idx: int) -> str:
            lk = f"/line/{idx}"
            if linked_loc_psns and linked_loc_psns.get(lk):
                return str(linked_loc_psns[lk])
            return issue_psn(
                keys.pseudonym,
                f"drop:{src_path.name}:{lk}",
                set(),
                prefix=str(eff_policy.get("psn_prefix", "PSN-")),
                n_chars=int(eff_policy.get("psn_chars", 10)),
            )

        cleaned_nd, recs, idents, gen = sanitize_ndjson_text(
            raw,
            src_path.name,
            _shift_fn,
            eff_policy,
            loc_psns=linked_loc_psns,
            psn_fn=_ndjson_psn,
        )
        out_name = _write_out(f"{safe_stem}{suffix}", cleaned_nd)
        first_psn = next((r["patient"] for r in recs if r.get("patient")), psn)
        return {
            "modality": "ndjson",
            "legacy_modality": "tabular_or_text",
            "sanitizer": "src.sanitize.json_tree.sanitize_ndjson_text",
            "psn": first_psn,
            "records_processed": len(recs),
            "output_file": out_name,
            "identifiers_detected": idents,
            "fields_generalized": gen,
        }

    if suffix == ".hl7":
        raw = src_path.read_text(encoding="utf-8", errors="replace")
        res = sanitize_hl7_v2_message(raw, secret_bytes, eff_policy)
        san_hl7 = res["sanitized_hl7"]
        out_psn = res["psn_assigned"]
        if linked_psn and linked_psn != out_psn:
            san_hl7 = san_hl7.replace(out_psn, linked_psn)
            out_psn = linked_psn
        hl7_stem = f"{out_psn}_{collision_suffix}" if collision_suffix else out_psn
        out_name = _write_out(f"{hl7_stem}.hl7", san_hl7)
        return {
            "modality": "hl7_v2",
            "psn": out_psn,
            "output_file": out_name,
            "fields_scrubbed": res["fields_scrubbed"],
        }

    if suffix == ".json":
        obj = json.loads(src_path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and obj.get("resourceType"):
            purpose = str(eff_policy.get("default_fhir_purpose", "clinical_care"))
            if linked_psn:
                from src.protocols.abdm_fhir_proxy import (  # noqa: PLC0415
                    _collect_all_resources,
                    _collect_declared_phi_tokens,
                    _post_scrub_protocol_resources,
                )

                ages_to_check = _collect_fhir_patient_ages(obj) or [(None, None)]
                for pat_age, pat_dob in ages_to_check:
                    ped_gate = evaluate_pediatric_gate(
                        age=pat_age,
                        dob_iso=pat_dob,
                        purpose=purpose,
                        child_psn=linked_psn,
                        signing_key=keys.pseudonym,
                    )
                    if not ped_gate["allowed"]:
                        return {
                            "modality": "fhir_r4",
                            "psn": linked_psn,
                            "quarantined": True,
                            "blocked_by": "pediatric_section9_gate",
                            "output_file": None,
                        }
                declared_tokens = _collect_declared_phi_tokens(_collect_all_resources(obj))
                is_bundle = obj.get("resourceType") == "Bundle" and isinstance(obj.get("entry"), list)
                wrapped = obj if is_bundle else {"resourceType": "Bundle", "type": "collection", "entry": [{"resource": obj}]}
                san_str, _recs, idents, gen = sanitize_fhir_bundle(
                    wrapped,
                    src_path.name,
                    linked_psn,
                    keys.pseudonym,
                    lambda _k: shift_days,
                    eff_policy,
                    apply_prompt_firewall=True,
                    apply_pediatric_gate=False,
                )
                san_bundle = json.loads(san_str)
                san_obj = san_bundle if is_bundle else san_bundle["entry"][0]["resource"]
                post_hits = 0
                if is_bundle:
                    for ent in san_obj.get("entry") or []:
                        if isinstance(ent, dict) and isinstance(ent.get("resource"), dict):
                            post_hits += _post_scrub_protocol_resources(
                                ent["resource"], linked_psn, shift_days, eff_policy, declared_tokens=declared_tokens
                            )
                else:
                    post_hits += _post_scrub_protocol_resources(
                        san_obj, linked_psn, shift_days, eff_policy, declared_tokens=declared_tokens
                    )
                fhir_stem = f"{linked_psn}_{collision_suffix}" if collision_suffix else linked_psn
                out_name = _write_out(
                    f"{fhir_stem}.fhir.json",
                    json.dumps(san_obj, indent=2, ensure_ascii=False),
                )
                return {
                    "modality": "fhir_r4",
                    "sanitizer": "src.sanitize.fhir.sanitize_fhir_bundle",
                    "psn": linked_psn,
                    "output_file": out_name,
                    "fields_scrubbed": int(idents) + post_hits,
                    "dates_shifted": int(gen),
                }

            res = sanitize_fhir_r4_payload(obj, secret_bytes, purpose=purpose, policy=eff_policy)
            if not res.get("allowed"):
                return {
                    "modality": "fhir_r4",
                    "psn": res.get("psn_assigned", psn),
                    "quarantined": True,
                    "blocked_by": res.get("blocked_by", "policy_gate"),
                    "output_file": None,
                }
            fhir_stem = f"{res['psn_assigned']}_{collision_suffix}" if collision_suffix else res["psn_assigned"]
            out_name = _write_out(
                f"{fhir_stem}.fhir.json",
                json.dumps(res["sanitized_fhir"], indent=2, ensure_ascii=False),
            )
            return {
                "modality": "fhir_r4",
                "sanitizer": "src.sanitize.fhir.sanitize_fhir_bundle",
                "psn": res["psn_assigned"],
                "output_file": out_name,
                "fields_scrubbed": res["fields_scrubbed"],
            }

        # Non-FHIR JSON: ALWAYS route through structured `sanitize_json_doc`
        loc_psns: dict[str, str | None] = dict(linked_loc_psns or {})
        rec_arrays = find_json_record_arrays(obj)
        if not rec_arrays:
            loc_psns.setdefault("doc", psn)
        else:
            for arr_path, arr_items in rec_arrays:
                prefix = "/" + "/".join(str(seg) for seg in arr_path) if arr_path else ""
                for idx in range(len(arr_items)):
                    lk = f"{prefix}/{idx}"
                    if not loc_psns.get(lk):
                        loc_psns[lk] = issue_psn(
                            keys.pseudonym,
                            f"drop:{src_path.name}:{lk}",
                            set(),
                            prefix=str(eff_policy.get("psn_prefix", "PSN-")),
                            n_chars=int(eff_policy.get("psn_chars", 10)),
                        )
        cleaned_json, recs, idents, gen = sanitize_json_doc(
            obj,
            src_path.name,
            loc_psns,
            _shift_fn,
            eff_policy,
        )
        first_psn = next((r["patient"] for r in recs if r.get("patient")), psn)
        json_stem = f"{first_psn}_{collision_suffix}" if collision_suffix else first_psn
        out_name = _write_out(f"{json_stem}.json", cleaned_json)
        return {
            "modality": "json",
            "sanitizer": "src.sanitize.json_tree.sanitize_json_doc",
            "psn": first_psn,
            "output_file": out_name,
            "identifiers_detected": idents,
            "fields_generalized": gen,
        }

    if suffix == ".pdf":
        res = sanitize_clinical_pdf(src_path.read_bytes(), psn, keys.pseudonym, policy=eff_policy)
        out_name = _write_out(f"{safe_stem}.pdf", res["sanitized_pdf_bytes"])
        _write_out(f"{safe_stem}.c2pa.json", json.dumps(res["provenance_manifest"], indent=2))
        return {
            "modality": "pdf",
            "psn": psn,
            "output_file": out_name,
            "vector_redactions": res["vector_redactions_count"],
        }

    if suffix == ".docx":
        res = sanitize_clinical_docx(src_path.read_bytes(), psn, policy=eff_policy)
        out_name = _write_out(f"{safe_stem}.docx", res["sanitized_docx_bytes"])
        _write_out(f"{safe_stem}.c2pa.json", json.dumps(res["provenance_manifest"], indent=2))
        return {
            "modality": "docx",
            "psn": psn,
            "output_file": out_name,
            "xml_nodes_sanitized": res["xml_text_nodes_sanitized"],
        }

    if suffix == ".xlsx":
        res = sanitize_clinical_xlsx(src_path.read_bytes(), psn, policy=eff_policy)
        out_name = _write_out(f"{safe_stem}.xlsx", res["sanitized_xlsx_bytes"])
        _write_out(f"{safe_stem}.c2pa.json", json.dumps(res["provenance_manifest"], indent=2))
        return {
            "modality": "xlsx",
            "psn": psn,
            "output_file": out_name,
            "xml_nodes_sanitized": res["xml_text_nodes_sanitized"],
        }

    if suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        res = sanitize_clinical_image(src_path.read_bytes(), psn, keys.pseudonym, policy=eff_policy)
        out_name = _write_out(f"{safe_stem}.png", res["sanitized_png_bytes"])
        _write_out(f"{safe_stem}.c2pa.json", json.dumps(res["provenance_manifest"], indent=2))
        return {
            "modality": "image",
            "psn": psn,
            "output_file": out_name,
            "redacted_boxes": res["redacted_boxes_count"],
        }

    if suffix == ".dcm":
        res = scrub_dicom_bytes(src_path.read_bytes(), psn, shift_days=shift_days, uid_secret=keys.pseudonym)
        out_name = _write_out(f"{safe_stem}.dcm", res["sanitized_dicom_bytes"])
        _write_out(f"{safe_stem}.c2pa.json", json.dumps(res["provenance_manifest"], indent=2))
        return {
            "modality": "dicom",
            "psn": psn,
            "output_file": out_name,
            "tags_scrubbed": res["tags_scrubbed_count"],
        }

    if suffix in AUDIO_EXTENSIONS:
        auto_tr = bool(eff_policy.get("audio_auto_transcribe", True))
        res = sanitize_clinical_audio(
            src_path.read_bytes(),
            psn,
            enable_voiceprivacy=True,
            auto_transcribe=auto_tr,
            policy=eff_policy,
        )
        out_name = _write_out(f"{safe_stem}.wav", res["sanitized_wav_bytes"])
        _write_out(f"{safe_stem}.c2pa.json", json.dumps(res["provenance_manifest"], indent=2))
        return {
            "modality": "audio",
            "audio_format_in": res.get("audio_format"),
            "psn": psn,
            "output_file": out_name,
            "voiceprivacy_anonymized": res["voiceprivacy"]["speaker_anonymized"],
        }

    return {"modality": "unsupported", "psn": psn, "skipped": True}


class WatchedFolderDaemon:
    """Recursive polling watched-folder daemon with SQLite WAL ledger, cohort linkage, dead-letter & Air-Gap guard."""

    def __init__(
        self,
        inbox_dir: Path,
        outbox_dir: Path,
        secret_bytes: bytes,
        poll_interval_sec: float = 0.2,
        policy: dict[str, Any] | None = None,
        *,
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
        dead_letter_dir: str | Path | None = None,
        enable_cohort_linkage: bool = True,
        emit_batch_manifest: bool = True,
    ) -> None:
        self.inbox_dir = Path(inbox_dir)
        self.outbox_dir = Path(outbox_dir)
        self.secret_bytes = secret_bytes
        self.poll_interval_sec = poll_interval_sec
        self.policy = dict(policy or {})
        self.enable_cohort_linkage = bool(enable_cohort_linkage)
        self.emit_batch_manifest = bool(emit_batch_manifest)

        if dead_letter_dir is not None:
            self.dead_letter_dir = Path(dead_letter_dir)
        else:
            self.dead_letter_dir = self.outbox_dir / "_dead_letter"

        if db_path is not None:
            ledger_path = Path(db_path)
        elif state_dir is not None:
            ledger_path = Path(state_dir) / "watched_folder.sqlite"
        else:
            ledger_path = self.outbox_dir / ".oathward_watched.sqlite"

        self.ledger_path = ledger_path
        self._ledger = _SeenHashesLedger(self.ledger_path)
        self.processed: list[dict[str, Any]] = []
        self.last_batch_manifest: dict[str, Any] | None = None
        self.last_cohort_clusters: int = 0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def seen_hashes_count(self) -> int:
        return self._ledger.count()

    def close(self) -> None:
        self._ledger.close()

    def __enter__(self) -> "WatchedFolderDaemon":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _discover_files(self) -> list[tuple[Path, str, Path]]:
        inbox_res = self.inbox_dir.resolve()
        outbox_res = self.outbox_dir.resolve()
        dl_res = self.dead_letter_dir.resolve()
        discovered: list[tuple[Path, str, Path]] = []
        for fp in sorted(self.inbox_dir.rglob("*")):
            if not fp.is_file():
                continue
            try:
                fp_res = fp.resolve()
                rel = fp_res.relative_to(inbox_res)
            except ValueError:
                continue
            # Skip hidden files/dirs or SQLite sidecars
            if any(part.startswith(".") for part in rel.parts):
                continue
            low_name = fp.name.lower()
            if any(low_name.endswith(sfx) for sfx in _SQLITE_SIDE_SUFFIXES):
                continue
            # Never recurse into outbox or dead-letter if placed inside inbox
            try:
                fp_res.relative_to(outbox_res)
                continue
            except ValueError:
                pass
            try:
                fp_res.relative_to(dl_res)
                continue
            except ValueError:
                pass
            discovered.append((fp, rel.as_posix(), rel.parent))
        return discovered

    def scan_once(self) -> list[dict[str, Any]]:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        newly: list[dict[str, Any]] = []
        keys = derive_keys(self.secret_bytes)
        psn_prefix = str(self.policy.get("psn_prefix", "PSN-"))
        psn_chars = int(self.policy.get("psn_chars", 10))

        with _airgap_guard_context():
            candidates: list[tuple[Path, str, Path, str, os.stat_result]] = []
            for fp, rel_key, rel_parent in self._discover_files():
                try:
                    st = fp.stat()
                    file_hash = _sha256_file(fp)
                except OSError:
                    continue
                if self._ledger.has_hash(file_hash):
                    continue
                candidates.append((fp, rel_key, rel_parent, file_hash, st))

            if not candidates:
                return []

            # Pass 1: Cross-file cohort linkage across all new files in this scan
            file_linked_psn: dict[str, str] = {}
            file_linked_loc_psns: dict[str, dict[str, str | None]] = {}
            linked_clusters_count = 0
            if self.enable_cohort_linkage and len(candidates) >= 1:
                all_profiles: list[RecordProfile] = []
                for fp, rel_key, _rel_parent, _fhash, _st in candidates:
                    all_profiles.extend(_extract_profiles_for_file(fp, rel_key))
                if all_profiles:
                    cluster_map = build_strong_clusters(all_profiles)
                    distinct_anchors = sorted(set(cluster_map.values()))
                    anchor_to_psn = {
                        anc: issue_psn(
                            keys.pseudonym,
                            f"cohort:{anc}",
                            set(),
                            prefix=psn_prefix,
                            n_chars=psn_chars,
                        )
                        for anc in distinct_anchors
                    }
                    # Count clusters that actually link > 1 distinct file
                    anchor_files: dict[str, set[str]] = {}
                    for (frel, loc), anc in cluster_map.items():
                        psn_val = anchor_to_psn[anc]
                        file_linked_loc_psns.setdefault(frel, {})[loc] = psn_val
                        file_linked_psn.setdefault(frel, psn_val)
                        anchor_files.setdefault(anc, set()).add(frel)
                    linked_clusters_count = sum(1 for fs in anchor_files.values() if len(fs) > 1)
            self.last_cohort_clusters = linked_clusters_count

            # Pass 2: Sanitize each file atomically using linked cohort PSNs (avoid same-stem overwrite collisions)
            used_stem_exts: set[tuple[str, str, str]] = set()
            for fp, rel_key, rel_parent, file_hash, st in candidates:
                dead_letter_file: str | None = None
                lpsn = file_linked_psn.get(rel_key)
                col_sfx: str | None = None
                if lpsn:
                    ext_norm = fp.suffix.lower()
                    if ext_norm in AUDIO_EXTENSIONS:
                        ext_norm = ".wav"
                    elif ext_norm in (".png", ".jpg", ".jpeg", ".bmp"):
                        ext_norm = ".png"
                    key_3 = (rel_parent.as_posix(), lpsn, ext_norm)
                    if key_3 in used_stem_exts:
                        col_sfx = file_hash[:8]
                    else:
                        used_stem_exts.add(key_3)
                try:
                    rec = process_single_drop_file(
                        fp,
                        self.outbox_dir,
                        self.secret_bytes,
                        self.policy,
                        rel_subdir=rel_parent,
                        linked_psn=lpsn,
                        linked_loc_psns=file_linked_loc_psns.get(rel_key),
                        collision_suffix=col_sfx,
                    )
                    if rec.get("quarantined"):
                        dead_letter_file = _write_dead_letter(
                            self.dead_letter_dir,
                            fp,
                            file_hash,
                            str(rec.get("blocked_by") or rec.get("reason") or "policy_blocked"),
                            modality=str(rec.get("modality") or "unknown"),
                        )
                        rec["dead_letter_file"] = dead_letter_file
                except EncryptedDocumentError as exc:
                    dead_letter_file = _write_dead_letter(
                        self.dead_letter_dir,
                        fp,
                        file_hash,
                        "encrypted_document_rejected",
                        error_detail=type(exc).__name__,
                        modality=fp.suffix.lower().lstrip(".") or "unknown",
                    )
                    rec = {
                        "modality": fp.suffix.lower().lstrip(".") or "unknown",
                        "quarantined": True,
                        "reason": "encrypted_document_rejected",
                        "error": type(exc).__name__,
                        "output_file": None,
                        "dead_letter_file": dead_letter_file,
                    }
                except Exception as exc:
                    dead_letter_file = _write_dead_letter(
                        self.dead_letter_dir,
                        fp,
                        file_hash,
                        f"malformed_input:{type(exc).__name__}",
                        error_detail=type(exc).__name__,
                        modality=fp.suffix.lower().lstrip(".") or "unknown",
                    )
                    rec = {
                        "modality": fp.suffix.lower().lstrip(".") or "unknown",
                        "quarantined": True,
                        "reason": f"malformed_input:{type(exc).__name__}",
                        "output_file": None,
                        "dead_letter_file": dead_letter_file,
                    }

                rec["sha256"] = file_hash
                self._ledger.record(
                    file_sha256=file_hash,
                    rel_path=rel_key,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    psn=rec.get("psn"),
                    modality=str(rec.get("modality") or "unknown"),
                    output_file=rec.get("output_file"),
                    quarantined=bool(rec.get("quarantined", False)),
                )
                self.processed.append(rec)
                newly.append(rec)

            if self.emit_batch_manifest and newly:
                manifest = _build_batch_manifest(
                    newly,
                    airgap_guard_active=True,
                    cohort_linked_clusters=linked_clusters_count,
                )
                self.last_batch_manifest = manifest
                _atomic_write_text(
                    self.outbox_dir / "batch_manifest.json",
                    json.dumps(manifest, indent=2, ensure_ascii=False),
                )
        return newly

    def start(self) -> None:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self._stop_evt.clear()

        def _loop() -> None:
            while not self._stop_evt.is_set():
                self.scan_once()
                time.sleep(self.poll_interval_sec)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.close()


def run_usb_kiosk_batch(
    usb_input_dir: Path,
    usb_output_dir: Path,
    secret_bytes: bytes,
    policy: dict[str, Any] | None = None,
    *,
    db_path: str | Path | None = None,
    dead_letter_dir: str | Path | None = None,
    enable_cohort_linkage: bool = True,
) -> dict[str, Any]:
    """Air-Gapped USB Kiosk Mode: enforces mandatory Air-Gap Self-Check + active socket guard."""
    airgap = run_airgap_self_check()
    if not airgap["airgap_verified"]:
        return {
            "ok": False,
            "airgap_self_check": airgap,
            "error": "USB Kiosk Mode refused to run: Air-Gap Self-Check failed.",
        }

    out_dir = Path(usb_output_dir)
    daemon = WatchedFolderDaemon(
        usb_input_dir,
        out_dir,
        secret_bytes,
        policy=policy,
        db_path=db_path,
        dead_letter_dir=dead_letter_dir,
        enable_cohort_linkage=enable_cohort_linkage,
        emit_batch_manifest=True,
    )
    try:
        with _airgap_guard_context():
            results = daemon.scan_once()
        manifest = daemon.last_batch_manifest or _build_batch_manifest(
            results,
            airgap_guard_active=True,
            cohort_linked_clusters=daemon.last_cohort_clusters,
        )
        _atomic_write_text(
            out_dir / "batch_manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
        )
        receipt = {
            "ok": True,
            "mode": "AIR_GAPPED_USB_KIOSK",
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "airgap_self_check": airgap,
            "airgap_guard_active": True,
            "cohort_linked_clusters": daemon.last_cohort_clusters,
            "files_processed": len(results),
            "quarantined_count": sum(1 for r in results if r.get("quarantined")),
            "batch_manifest_verified": bool(manifest.get("verified", False)),
            "batch_manifest_file": "batch_manifest.json",
            "batch_manifest": manifest,
            "items": results,
        }
        _atomic_write_text(out_dir / "kiosk_receipt.json", json.dumps(receipt, indent=2, ensure_ascii=False))
        return receipt
    finally:
        daemon.close()
