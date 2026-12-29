"""Deterministic discovery, raw SHA-256, safe decoding, content-first sniffing, and quarantine."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

_UNDEF_CP1252 = frozenset({0x81, 0x8D, 0x8F, 0x90, 0x9D})
_BINARY_EXTS = frozenset({
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp",
    ".xml", ".hl7", ".zip", ".tar", ".gz", ".7z", ".rar",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".bin", ".exe", ".dll",
})
_OOXML_EXTS = frozenset({".docx", ".xlsx", ".pptx", ".docm", ".xlsm", ".pptm"})
_ENCRYPTED_EXTS = frozenset({
    ".gpg", ".pgp", ".age", ".enc", ".p7m", ".p7c", ".p7s",
    ".p12", ".pfx", ".jks", ".keystore", ".kdb", ".kdbx",
    ".aes", ".crypt", ".crypted", ".vault", ".sealed", ".gpgx", ".tc", ".hc",
})
_BOUNDED_INSPECT_BYTES = 16384
_ZIP_MAX_CD_ENTRIES = 4096
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_OLE2_ENC_MARKERS = (
    b"EncryptedPackage",
    b"EncryptionInfo",
    b"E\x00n\x00c\x00r\x00y\x00p\x00t\x00e\x00d",
    b"E\x00n\x00c\x00r\x00y\x00p\x00t\x00i\x00o\x00n",
    b"StrongEncryptionDataSpace",
    b"S\x00t\x00r\x00o\x00n\x00g\x00E\x00n\x00c\x00r\x00y\x00p\x00t\x00i\x00o\x00n",
)
_PEM_BEG = b"-----BEGIN "
_PEM_END = b"-----"
_ASCII_ARMOR_ENC_PREFIXES = (
    _PEM_BEG + b"PGP MESSAGE" + _PEM_END,
    _PEM_BEG + b"PGP PRIVATE " + b"KEY BLOCK" + _PEM_END,
    _PEM_BEG + b"PGP SECRET " + b"KEY BLOCK" + _PEM_END,
    _PEM_BEG + b"ENCRYPTED PRIVATE " + b"KEY" + _PEM_END,
    _PEM_BEG + b"PKCS7" + _PEM_END,
    _PEM_BEG + b"CMS" + _PEM_END,
    _PEM_BEG + b"AGE ENCRYPTED FILE" + _PEM_END,
    _PEM_BEG + b"SSH2 ENCRYPTED PRIVATE " + b"KEY" + _PEM_END,
    b"age-encryption.org/v1",
    b"U2FsdGVkX1",  # base64("Salted__")
)
_JWE_COMPACT_RE = re.compile(
    rb"^[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{8,}$"
)


@dataclass
class DiscoveredFile:
    rel_path: str
    abs_path: Path
    sha256: str
    raw_bytes: bytes | None = None
    early_quarantine: str | None = None


@dataclass
class IngestedFile:
    rel_path: str
    sha256: str
    fmt: str  # "csv" | "tsv" | "json" | "fhir" | "text"
    delimiter: str | None
    newline_style: str
    text: str
    parsed_json: object | None = None
    csv_rows: list[list[str]] | None = None


@dataclass
class QuarantinedFile:
    rel_path: str
    sha256: str
    reason: str


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file using bounded streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_files(inp_dir: Path, max_file_bytes: int = 50 * 1024 * 1024) -> list[DiscoveredFile]:
    """Walk input deterministically in sorted relative POSIX order and hash raw bytes."""
    root_resolved = inp_dir.resolve()
    items: list[tuple[str, Path]] = []
    for dp, dn, fn in os.walk(inp_dir, followlinks=False):
        dn.sort()
        for name in sorted(fn):
            p = Path(dp) / name
            rel = p.relative_to(inp_dir).as_posix()
            items.append((rel, p))
    items.sort(key=lambda kv: kv[0].encode("utf-8"))

    out: list[DiscoveredFile] = []
    for rel, p in items:
        if p.is_symlink():
            try:
                target = p.resolve(strict=True)
                target.relative_to(root_resolved)
            except (OSError, ValueError):
                out.append(DiscoveredFile(rel_path=rel, abs_path=p, sha256=hashlib.sha256(rel.encode("utf-8")).hexdigest(), early_quarantine="unsafe_path"))
                continue
        try:
            sz = p.stat().st_size
        except OSError:
            out.append(DiscoveredFile(rel_path=rel, abs_path=p, sha256=hashlib.sha256(rel.encode("utf-8")).hexdigest(), early_quarantine="unreadable_file"))
            continue
        if sz > max_file_bytes:
            sha = sha256_file(p)
            out.append(DiscoveredFile(rel_path=rel, abs_path=p, sha256=sha, early_quarantine="too_large"))
            continue
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        out.append(DiscoveredFile(rel_path=rel, abs_path=p, sha256=sha, raw_bytes=raw))
    return out


def _looks_like_truncated_utf8_or_corrupt(raw: bytes) -> bool:
    """Reject corrupt byte streams per D-009 (undefined cp1252, 0xFE/0xFF, control chars, truncated UTF-8)."""
    if b"\x00" in raw:
        return True
    non_ascii = 0
    n = len(raw)
    i = 0
    while i < n:
        b = raw[i]
        if b < 0x20 and b not in (9, 10, 13):
            return True
        if b == 0x7F:
            return True
        if b >= 0x80:
            non_ascii += 1
            if b in _UNDEF_CP1252 or b in (0xFE, 0xFF):
                return True
            # Truncated UTF-8 2/3/4-byte lead followed by ASCII (< 0x80)
            if 0xC2 <= b <= 0xF4 and (i + 1 >= n or raw[i + 1] < 0x80):
                return True
        i += 1
    # Legacy cp1252 medical exports only use occasional punctuation/symbols
    if non_ascii > max(20, int(0.05 * n)):
        return True
    return False


def decode_safe(raw: bytes) -> tuple[str | None, str | None]:
    """Losslessly decode UTF-8-BOM, BOM UTF-16, strict UTF-8, or validated cp1252 (D-009)."""
    if not raw or not raw.strip():
        return None, "empty_file"
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            txt = raw[3:].decode("utf-8", errors="strict")
            return (None, "corrupted_encoding") if "\x00" in txt else (txt, None)
        except UnicodeDecodeError:
            return None, "corrupted_encoding"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        if len(raw) % 2 != 0:
            return None, "corrupted_encoding"
        try:
            txt = raw.decode("utf-16", errors="strict")
            return (None, "corrupted_encoding") if "\x00" in txt else (txt, None)
        except UnicodeDecodeError:
            return None, "corrupted_encoding"
    try:
        txt = raw.decode("utf-8", errors="strict")
        return (None, "corrupted_encoding") if "\x00" in txt else (txt, None)
    except UnicodeDecodeError:
        pass
    if _looks_like_truncated_utf8_or_corrupt(raw):
        return None, "corrupted_encoding"
    try:
        return raw.decode("cp1252", errors="strict"), None
    except UnicodeDecodeError:
        return None, "corrupted_encoding"


def _json_depth_exceeds(text: str, limit: int) -> bool:
    """Iterative structural bracket/brace nesting depth guard (avoids Python RecursionError)."""
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                depth += 1
                if depth > limit:
                    return True
            elif ch in "}]":
                depth = max(0, depth - 1)
    return False


def _sniff_csv_rows(text: str, ext: str) -> tuple[str | None, list[list[str]] | None]:
    """Auto-detect delimiter among ',', '|', '\\t', ';' requiring consistent multi-column shape."""
    pref = ["\t", ",", "|", ";"] if ext == ".tsv" else [",", "|", "\t", ";"]
    best_delim: str | None = None
    best_rows: list[list[str]] | None = None
    best_score = -1
    for delim in pref:
        try:
            rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delim))
        except csv.Error:
            continue
        if not rows:
            continue
        ncol = len(rows[0])
        if ncol < 2:
            continue
        if any(len(r) != ncol for r in rows[1:]):
            continue
        # Score prefers exact consistent multi-column parse; tie-break favors preferred delimiter
        bonus = 1 if delim == pref[0] else 0
        score = ncol * 10 + bonus
        if score > best_score:
            best_score = score
            best_delim = delim
            best_rows = rows
    if best_rows is not None and best_delim is not None:
        return best_delim, best_rows
    # Fallback: single-column valid CSV
    default_d = "\t" if ext == ".tsv" else ","
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=default_d))
    except csv.Error:
        return None, None
    if rows and len(rows[0]) >= 1 and all(len(r) == len(rows[0]) for r in rows[1:]):
        return default_d, rows
    return None, None


def _find_zip_eocd(raw: bytes) -> tuple[int, int, int, int] | None:
    """Locate a structurally consistent ZIP EOCD matching end-of-archive (handles ZIP64)."""
    n = len(raw)
    if n < 22:
        return None
    search_start = max(0, n - 65557)
    pos = n
    while pos >= search_start:
        eocd = raw.rfind(b"PK\x05\x06", search_start, pos)
        if eocd == -1:
            break
        if eocd + 22 <= n:
            comment_len = struct.unpack_from("<H", raw, eocd + 20)[0]
            if eocd + 22 + comment_len == n:
                _disk, _cd_disk, _entries_disk, total_entries, cd_size, cd_offset = struct.unpack_from(
                    "<HHHHII", raw, eocd + 4
                )
                if total_entries == 0xFFFF or cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
                    loc_pos = eocd - 20
                    if loc_pos >= 0 and raw[loc_pos : loc_pos + 4] == b"PK\x06\x07":
                        z64_off = struct.unpack_from("<Q", raw, loc_pos + 8)[0]
                        if z64_off + 56 <= n and raw[z64_off : z64_off + 4] == b"PK\x06\x06":
                            total_entries = struct.unpack_from("<Q", raw, z64_off + 32)[0]
                            cd_size = struct.unpack_from("<Q", raw, z64_off + 40)[0]
                            cd_offset = struct.unpack_from("<Q", raw, z64_off + 48)[0]
                return total_entries, cd_size, cd_offset, eocd
        pos = eocd
    return None


def scan_zip_central_directory(raw: bytes, max_entries: int = _ZIP_MAX_CD_ENTRIES) -> str | None:
    """Bounded ZIP central-directory scan for encryption flags, encrypted OOXML names, and zip-bomb entry caps.

    Walks the EOCD -> Central Directory headers directly without decompressing any archive entry,
    so encrypted entries located >16 KB into the archive are still detected safely.
    """
    eocd_info = _find_zip_eocd(raw)
    if eocd_info is None:
        return None
    total_entries, cd_size, cd_offset, _eocd = eocd_info
    n = len(raw)
    if total_entries > max_entries:
        return "too_large"
    if cd_offset >= n:
        return None
    cd_end = min(n, cd_offset + cd_size) if cd_size else n
    pos = cd_offset
    seen = 0
    while pos + 46 <= cd_end:
        if raw[pos : pos + 4] != b"PK\x01\x02":
            break
        if seen >= max_entries:
            # Catches zip-bomb archives with a lying EOCD total_entries count
            return "too_large"
        gp_flag = int.from_bytes(raw[pos + 8 : pos + 10], "little")
        comp_method = int.from_bytes(raw[pos + 10 : pos + 12], "little")
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", raw, pos + 28)
        if (gp_flag & 0x0041) != 0 or comp_method == 99:
            return "encrypted_or_unreadable"
        name_start = pos + 46
        name_end = name_start + name_len
        if name_end <= cd_end:
            name_low = raw[name_start:name_end].lower()
            if b"encryptedpackage" in name_low or b"encryptioninfo" in name_low:
                return "encrypted_or_unreadable"
        next_pos = name_end + extra_len + comment_len
        if next_pos <= pos:
            break
        pos = next_pos
        seen += 1
    return None


def _is_encrypted_zip(head: bytes, tail: bytes) -> bool:
    """Detect encrypted/password-protected ZIP or OOXML entries using bounded header/central-dir checks."""
    if b"EncryptedPackage" in head or b"EncryptedPackage" in tail or b"EncryptionInfo" in head or b"EncryptionInfo" in tail:
        return True
    pos = 0
    seen = 0
    while pos != -1 and seen < 16:
        pos = head.find(b"PK\x03\x04", pos)
        if pos == -1 or pos + 30 > len(head):
            break
        gp_flag = int.from_bytes(head[pos + 6 : pos + 8], "little")
        comp_method = int.from_bytes(head[pos + 8 : pos + 10], "little")
        if (gp_flag & 0x0041) != 0 or comp_method == 99:
            return True
        pos += 4
        seen += 1
    pos = 0
    seen = 0
    while pos != -1 and seen < 32:
        pos = tail.find(b"PK\x01\x02", pos)
        if pos == -1 or pos + 46 > len(tail):
            break
        gp_flag = int.from_bytes(tail[pos + 8 : pos + 10], "little")
        comp_method = int.from_bytes(tail[pos + 10 : pos + 12], "little")
        if (gp_flag & 0x0041) != 0 or comp_method == 99:
            return True
        pos += 4
        seen += 1
    return False


def _is_jwe_compact_header(head_lstrip: bytes) -> bool:
    """Detect JWE 5-part compact token in bounded first line without decoding payload."""
    first_line = head_lstrip.split(b"\n", 1)[0].strip()
    if len(first_line) < 40 or not _JWE_COMPACT_RE.match(first_line):
        return False
    hdr_b64 = first_line.split(b".", 1)[0]
    try:
        padded = hdr_b64 + b"=" * (-len(hdr_b64) % 4)
        hdr = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        return isinstance(hdr, dict) and isinstance(hdr.get("enc"), str)
    except Exception:
        return False


def _is_bounded_readable_text(raw: bytes) -> bool:
    """Fast bounded UTF-8 / UTF-16-BOM / guarded cp1252 readability check on prefix <= 8 KB."""
    if not raw or not raw.strip():
        return True
    head = raw[:8192]
    is_clipped = len(raw) > 8192
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        if len(raw) % 2 != 0:
            return False
        h16 = head if len(head) % 2 == 0 else head[:-1]
        if is_clipped and len(h16) >= 4:
            h16 = h16[:-2]  # avoid splitting a UTF-16 surrogate pair at the slice edge
        try:
            txt16 = h16.decode("utf-16", errors="strict")
            return "\x00" not in txt16
        except UnicodeDecodeError:
            return False

    payload = head[3:] if head.startswith(b"\xef\xbb\xbf") else head
    if is_clipped and len(payload) >= 4:
        # Trim up to 3 trailing incomplete UTF-8 sequence bytes caused by bounded slicing
        trim = 0
        while trim < 3 and payload and 0x80 <= payload[-1 - trim] <= 0xBF:
            trim += 1
        if trim < 4 and len(payload) > trim and payload[-1 - trim] >= 0xC0:
            payload = payload[: -1 - trim]
        elif trim > 0:
            payload = payload[:-trim]
    try:
        txt = payload.decode("utf-8", errors="strict")
        for ch in txt:
            oc = ord(ch)
            if oc == 0x7F or (oc < 0x20 and ch not in ("\t", "\n", "\r")):
                return False
        return True
    except UnicodeDecodeError:
        pass
    return not _looks_like_truncated_utf8_or_corrupt(head)


def _detect_encrypted_or_unreadable(raw: bytes, ext: str) -> str | None:
    """Bounded magic/header/readability check before any decoding, OCR, extraction, or parsing."""
    if ext in _ENCRYPTED_EXTS:
        return "encrypted_or_unreadable"
    if not raw or not raw.strip():
        return None
    head = raw[:_BOUNDED_INSPECT_BYTES]
    tail = raw[-_BOUNDED_INSPECT_BYTES:] if len(raw) > _BOUNDED_INSPECT_BYTES else head
    head_lstrip = head[:1024].lstrip()

    # 1. Explicit encrypted / password-protected container & armor signatures
    if head.startswith(b"Salted__") or head_lstrip.startswith(_ASCII_ARMOR_ENC_PREFIXES):
        return "encrypted_or_unreadable"
    if head_lstrip.startswith(b"-----BEGIN ") and b"Proc-Type: 4,ENCRYPTED" in head[:512]:
        return "encrypted_or_unreadable"
    if _is_jwe_compact_header(head_lstrip):
        return "encrypted_or_unreadable"
    if head_lstrip.startswith(b"%PDF-"):
        if b"/Encrypt" in head or b"/Encrypt" in tail:
            return "encrypted_or_unreadable"
        return None
    if head.startswith(b"PK\x03\x04"):
        # Check real Central Directory first when EOCD is intact (avoids false positives on PK bytes inside payload)
        eocd_info = _find_zip_eocd(raw)
        if eocd_info is not None:
            cd_err = scan_zip_central_directory(raw)
            if cd_err:
                return cd_err
            # Also inspect the very first local file header at offset 0 (defends against CD/LFH flag desync)
            if len(head) >= 30:
                gp_flag = int.from_bytes(head[6:8], "little")
                comp_method = int.from_bytes(head[8:10], "little")
                if (gp_flag & 0x0041) != 0 or comp_method == 99:
                    return "encrypted_or_unreadable"
            return None
        if _is_encrypted_zip(head, tail):
            return "encrypted_or_unreadable"
        return None
    if head.startswith(_OLE2_MAGIC):
        # Aligned with document_pipeline.py: any OOXML (.docx/.xlsx/.pptx) wrapped in OLE2 is encrypted
        if ext in _OOXML_EXTS:
            return "encrypted_or_unreadable"
        if any(m in head or m in tail for m in _OLE2_ENC_MARKERS):
            return "encrypted_or_unreadable"
        return None

    # 2. Known non-encrypted image / archive formats preserve unsupported_format
    if head.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"\x1f\x8b", b"7z\xbc\xaf'\x1c", b"Rar!\x1a\x07", b"PK\x05\x06")):
        return None
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return None
    if ext == ".bmp" and head.startswith(b"BM"):
        return None
    if len(head) >= 263 and head[257:262] == b"ustar":
        return None

    # 3. Unreadable / random binary bytes (or corrupt non-text stream) rejected immediately
    if not _is_bounded_readable_text(raw):
        return "encrypted_or_unreadable"
    return None


def ingest_file(df: DiscoveredFile, max_json_depth: int = 100) -> IngestedFile | QuarantinedFile:
    """Sniff content, reject encrypted/unreadable inputs first, decode safely, parse structure, or return QuarantinedFile."""
    if df.early_quarantine:
        return QuarantinedFile(df.rel_path, df.sha256, df.early_quarantine)
    raw = df.raw_bytes or b""
    ext = Path(df.rel_path).suffix.lower()
    enc_err = _detect_encrypted_or_unreadable(raw, ext)
    if enc_err:
        return QuarantinedFile(df.rel_path, df.sha256, enc_err)
    if ext in _BINARY_EXTS:
        return QuarantinedFile(df.rel_path, df.sha256, "unsupported_format")
    if raw.startswith((b"%PDF", b"\xff\xd8\xff", b"PK\x03\x04", b"\x89PNG")):
        return QuarantinedFile(df.rel_path, df.sha256, "unsupported_format")

    text, dec_err = decode_safe(raw)
    if dec_err or text is None:
        mapped_err = "encrypted_or_unreadable" if dec_err == "corrupted_encoding" else (dec_err or "encrypted_or_unreadable")
        return QuarantinedFile(df.rel_path, df.sha256, mapped_err)

    stripped = text.lstrip()
    if stripped.startswith(("<ClinicalDocument", "<?xml", "<html", "<!DOCTYPE")):
        return QuarantinedFile(df.rel_path, df.sha256, "unsupported_format")

    nl = "\r\n" if "\r\n" in text else "\n"

    # Reject JSON disguised under .csv/.tsv extension (mislabeled_format)
    if ext in (".csv", ".tsv"):
        if stripped.startswith(("{", "[")):
            return QuarantinedFile(df.rel_path, df.sha256, "unsupported_format")
        delim, rows = _sniff_csv_rows(text, ext)
        if rows is None or delim is None:
            return QuarantinedFile(df.rel_path, df.sha256, "malformed_structure")
        if not rows:
            return QuarantinedFile(df.rel_path, df.sha256, "empty_file")
        fmt = "tsv" if delim == "\t" else "csv"
        return IngestedFile(df.rel_path, df.sha256, fmt, delim, nl, text, csv_rows=rows)

    if ext == ".json" or (stripped.startswith(("{", "[")) and ext not in (".txt", ".md", ".log", "")):
        if _json_depth_exceeds(text, max_json_depth):
            return QuarantinedFile(df.rel_path, df.sha256, "too_large")
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            return QuarantinedFile(df.rel_path, df.sha256, "malformed_structure")
        fmt = "fhir" if (isinstance(obj, dict) and obj.get("resourceType") == "Bundle") else "json"
        return IngestedFile(df.rel_path, df.sha256, fmt, None, nl, text, parsed_json=obj)

    if ext in (".txt", ".md", ".log", ""):
        if stripped.startswith(("{", "[")) and not _json_depth_exceeds(text, max_json_depth):
            try:
                obj = json.loads(text)
                if isinstance(obj, (dict, list)):
                    fmt = "fhir" if (isinstance(obj, dict) and obj.get("resourceType") == "Bundle") else "json"
                    return IngestedFile(df.rel_path, df.sha256, fmt, None, nl, text, parsed_json=obj)
            except (ValueError, RecursionError):
                pass
        return IngestedFile(df.rel_path, df.sha256, "text", None, nl, text)

    return QuarantinedFile(df.rel_path, df.sha256, "unsupported_format")
