"""Post-sanitization verification (R-51): zero-secret, UTF-8, structural, and FHIR checks."""
from __future__ import annotations

import base64
import binascii
import csv
import io
import json
import urllib.parse

import regex as re

_B64_RE = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX_DIGEST_RE = re.compile(
    r"\b0[xX][0-9A-Fa-f]{10,}\b"
    r"|(?<![0-9A-Fa-f])[0-9A-Fa-f]{32,128}(?![0-9A-Fa-f])"
    r"|\b(?=[0-9A-Fa-f]*[A-Fa-f])(?=[0-9A-Fa-f]*\d)[0-9A-Fa-f]{16,128}\b"
)
_STRONG_SURVIVOR_RE = re.compile(
    r"(?<!\d)91-\d{4}-\d{4}-\d{4}(?!\d)|"
    r"(?<!\d)[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}(?!\d)|"
    r"(?<!\d)(?<!\d\.)[2-9]\d{11}(?!\d)(?!\.\d)|"
    r"(?<!\d)(?<!\d\.)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)(?!\.\d)|"
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|"
    r"(?<!PSN-)(?<![A-Za-z0-9-])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])PMJAY-[A-Z]{2}-\d{6,12}(?![A-Za-z0-9])"
)


def _mask_non_pii_tokens(text: str) -> str:
    """Mask fixed-format timestamps, UUIDs, and hex digests to avoid numeric false positives."""
    masked = _ISO_TS_RE.sub(" <TS> ", text)
    masked = _UUID_RE.sub(" <UUID> ", masked)
    return _HEX_DIGEST_RE.sub(" <HEX> ", masked)


def _decode_b64_runs(text: str) -> str:
    extras = []
    for m in _B64_RE.finditer(text):
        tok = m.group(0)
        try:
            extras.append(base64.b64decode(tok + "=" * (-len(tok) % 4)).decode("utf-8", errors="ignore"))
        except (binascii.Error, ValueError):
            pass
    return text + "\n" + "\n".join(extras) if extras else text


def _fhir_refs_resolve(obj: dict) -> bool:
    if obj.get("resourceType") != "Bundle" or not isinstance(obj.get("entry"), list):
        return False
    known: set[str] = set()
    for ent in obj["entry"]:
        if not isinstance(ent, dict) or not isinstance(ent.get("resource"), dict):
            return False
        res = ent["resource"]
        if not res.get("resourceType") or not res.get("id"):
            return False
        if ent.get("fullUrl"):
            known.add(str(ent["fullUrl"]))
        known.add(f"{res['resourceType']}/{res['id']}")

    def check(node) -> bool:
        if isinstance(node, dict):
            ref = node.get("reference")
            if isinstance(ref, str) and ref.startswith(("urn:uuid:", "Patient/", "Practitioner/", "Encounter/")):
                if ref not in known:
                    return False
            return all(check(v) for v in node.values())
        if isinstance(node, list):
            return all(check(x) for x in node)
        return True

    return check(obj)


def _canary_token_leaked(content: str, out_rel: str, canary_token: str) -> bool:
    if not canary_token:
        return False
    tok_bytes = canary_token.encode("utf-8")
    b64_tok = base64.b64encode(tok_bytes).decode("ascii").rstrip("=")
    b64url_tok = base64.urlsafe_b64encode(tok_bytes).decode("ascii").rstrip("=")
    hex_tok = tok_bytes.hex()
    tok_folded = canary_token.casefold()
    tok_compact = re.sub(r"[\s\-_]+", "", canary_token).casefold()
    url_pct_lower = "".join(f"%{b:02x}" for b in tok_bytes)
    url_quoted = urllib.parse.quote(canary_token, safe="").casefold()

    combined = f"{content}\n{out_rel}"
    combined_folded = combined.casefold()
    combined_compact = re.sub(r"[\s\-_]+", "", combined).casefold()
    combined_ws = re.sub(r"\s+", "", combined)

    if (
        tok_folded in combined_folded
        or (tok_compact and tok_compact in combined_compact)
        or (b64_tok and (b64_tok in combined or b64_tok in combined_ws))
        or (b64url_tok and (b64url_tok in combined or b64url_tok in combined_ws))
        or (hex_tok in combined_folded)
        or (url_pct_lower in combined_folded)
        or (url_quoted in combined_folded)
    ):
        return True

    if "%" in combined:
        cur_u = combined
        cur_up = combined
        for _ in range(8):
            nxt_u = urllib.parse.unquote(cur_u)
            nxt_up = urllib.parse.unquote_plus(cur_up)
            changed = False
            for nxt, is_u in ((nxt_u, True), (nxt_up, False)):
                prev = cur_u if is_u else cur_up
                if nxt != prev:
                    changed = True
                    nf = nxt.casefold()
                    n_compact = re.sub(r"[\s\-_]+", "", nxt).casefold()
                    if (
                        tok_folded in nf
                        or (tok_compact and tok_compact in n_compact)
                        or (b64_tok and b64_tok in nxt)
                        or (b64url_tok and b64url_tok in nxt)
                        or (hex_tok in nf)
                    ):
                        return True
                    if is_u:
                        cur_u = nxt
                    else:
                        cur_up = nxt
            if not changed:
                break
    return False


def verify_sanitized_file(
    fmt: str,
    delimiter: str | None,
    expected_rows: int | None,
    expected_cols: int | None,
    out_rel: str,
    content: str,
    secret_bytes: bytes,
    *,
    canary_token: str | None = None,
    run_safety_gate: bool = False,
    raw_text: str | None = None,
) -> tuple[bool, str | None]:
    """Verify sanitized output before writing; return (ok, reason_if_failed)."""
    try:
        raw_utf8 = content.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        return False, "verification_failed"
    if secret_bytes and (secret_bytes in raw_utf8 or secret_bytes.decode("utf-8", errors="ignore") in out_rel):
        return False, "verification_failed"
    if canary_token and _canary_token_leaked(content, out_rel, canary_token):
        return False, "canary_leaked"

    expanded = _mask_non_pii_tokens(_decode_b64_runs(content))
    masked_rel = _mask_non_pii_tokens(out_rel)
    if _STRONG_SURVIVOR_RE.search(expanded) or _STRONG_SURVIVOR_RE.search(masked_rel):
        return False, "verification_failed"

    if fmt in ("csv", "tsv") and delimiter:
        try:
            rows = list(csv.reader(io.StringIO(content, newline=""), delimiter=delimiter))
        except csv.Error:
            return False, "verification_failed"
        if expected_rows is not None and len(rows) != expected_rows:
            return False, "verification_failed"
        if expected_cols is not None and (not rows or any(len(r) != expected_cols for r in rows)):
            return False, "verification_failed"

    elif fmt in ("json", "fhir"):
        try:
            obj = json.loads(content)
        except ValueError:
            return False, "verification_failed"
        if fmt == "fhir" and not (isinstance(obj, dict) and _fhir_refs_resolve(obj)):
            return False, "verification_failed"

    if run_safety_gate:
        if raw_text is None:
            return False, "clinical_safety_raw_text_missing"
        from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

        safety = verify_clinical_safety_invariants(raw_text, content, source_transform=f"verify:{fmt}")
        if not safety["safe_to_release"]:
            return False, "clinical_safety_hold"

    return True, None
