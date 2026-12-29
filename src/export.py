"""Contract output writer for sanitized/, records.jsonl, and report.json (R-140..R-144)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def _write_text_atomic(dest: Path, content: str) -> None:
    """Write UTF-8 text atomically via unique sibling temp file + fsync + os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def write_outputs(
    out_dir: Path,
    sanitized_blobs: dict[str, str],
    file_entries: list[dict],
    records: list[dict],
    counts: dict[str, int],
    seconds: float,
    rss_mb: float,
) -> None:
    """Write strictly sanitized/, report.json, and records.jsonl into out_dir."""
    san_root = out_dir / "sanitized"
    san_root.mkdir(parents=True, exist_ok=True)

    for rel_out in sorted(sanitized_blobs):
        dest = san_root / rel_out
        dest.parent.mkdir(parents=True, exist_ok=True)
        _write_text_atomic(dest, sanitized_blobs[rel_out])

    exported_set = {f"sanitized/{rel}" for rel in sanitized_blobs}
    filtered_records = [r for r in records if r["file"] in exported_set]
    filtered_records.sort(key=lambda r: (r["file"], r["loc"]))

    records_text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in filtered_records)
    _write_text_atomic(out_dir / "records.jsonl", records_text)

    n_san = sum(1 for e in file_entries if e["status"] == "sanitized")
    n_quar = sum(1 for e in file_entries if e["status"] == "quarantined")
    assert len(file_entries) == n_san + n_quar
    counts["files_total"] = len(file_entries)
    counts["files_sanitized"] = n_san
    counts["files_quarantined"] = n_quar
    counts["records_processed"] = len(filtered_records)
    counts["records_linked"] = sum(1 for r in filtered_records if r["patient"] is not None)

    report = {
        "schema": "raksha-report/1",
        "files": file_entries,
        "counts": counts,
        "timing": {"seconds": round(seconds, 3)},
        "resources": {"peak_rss_mb": rss_mb},
    }
    _write_text_atomic(out_dir / "report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
