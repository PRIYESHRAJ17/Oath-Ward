"""HMAC-SHA256 Crockford Base32 pseudonym generator with deterministic collision handling (D-008)."""
from __future__ import annotations

import hashlib
import hmac
import re

from src.textnorm import fold_digits

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford Base32 (no I, L, O, U)
_PAN_SHAPE_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")

# Standard Verhoeff tables for optional Aadhaar checksum validation
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def _verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][ord(ch) - 48]]
    return c == 0


_AADHAAR_ALLOWED_RE = re.compile(r"^[0-9\s-]+$")
_PHONE_ALLOWED_RE = re.compile(r"^[0-9\s\-().+]+$")


def extract_digits(raw: str) -> str:
    """Fold Indic digits (Devanagari/Bengali/Kannada) and keep only ASCII 0-9 characters."""
    return "".join(ch for ch in fold_digits(raw) if "0" <= ch <= "9")


def normalize_aadhaar(raw: str, *, check_verhoeff: bool = False) -> str | None:
    """Return canonical 12-digit Aadhaar string if valid, else None."""
    folded = fold_digits(raw).strip()
    if not folded or not _AADHAAR_ALLOWED_RE.match(folded):
        return None
    dig = "".join(ch for ch in folded if "0" <= ch <= "9")
    if len(dig) != 12 or dig[0] not in "23456789" or len(set(dig)) == 1:
        return None
    if check_verhoeff and not _verhoeff_valid(dig):
        return None
    return dig


def validate_aadhaar_digits(raw: str, *, check_verhoeff: bool = False) -> bool:
    """Validate digit-only (or spaced/hyphenated/Indic-digit) Indian Aadhaar number."""
    return normalize_aadhaar(raw, check_verhoeff=check_verhoeff) is not None


def normalize_indian_phone(raw: str) -> str | None:
    """Return canonical 10-digit Indian mobile number starting with 6-9, else None."""
    folded = fold_digits(raw).strip()
    if not folded or not _PHONE_ALLOWED_RE.match(folded):
        return None
    if "+" in folded and not folded.startswith("+"):
        return None
    if folded.count("+") > 1:
        return None
    dig = "".join(ch for ch in folded if "0" <= ch <= "9")
    if len(dig) == 12 and dig.startswith("91"):
        dig = dig[2:]
    elif len(dig) == 14 and dig.startswith("0091"):
        dig = dig[4:]
    elif len(dig) == 11 and dig.startswith("0"):
        dig = dig[1:]
    if len(dig) != 10 or dig[0] not in "6789" or len(set(dig)) == 1:
        return None
    return dig


def validate_phone_digits(raw: str) -> bool:
    """Validate digit-only (or formatted/Indic-digit) Indian mobile phone number."""
    return normalize_indian_phone(raw) is not None


def issue_psn(
    psn_key: bytes,
    canonical_anchor: str,
    used_psns: set[str],
    prefix: str = "PSN-",
    n_chars: int = 10,
    tenant_id: str | None = None,
    domain_tag: str | None = None,
) -> str:
    """Issue a non-reversible, deterministic PSN with collision & PAN-shape avoidance.

    Default (`tenant_id=None, domain_tag=None`) preserves legacy `v1|{anchor}` HMAC derivation verbatim.
    When `tenant_id` or a custom `domain_tag` is supplied, length-prefixed domain separation is applied
    so two tenants or domains can never derive identical PSNs for the same anchor.
    """
    use_legacy = not tenant_id and (domain_tag is None or domain_tag == "v1")
    if use_legacy:
        base_msg = f"v1|{canonical_anchor}"
    else:
        tag = domain_tag if domain_tag else "v1"
        tid = tenant_id or ""
        base_msg = f"d:{len(tag)}:{tag}|t:{len(tid)}:{tid}|{canonical_anchor}"
    counter = 0
    while True:
        msg = base_msg if counter == 0 else f"{base_msg}#{counter}"
        digest = hmac.new(psn_key, msg.encode("utf-8"), hashlib.sha256).digest()
        val = int.from_bytes(digest[:8], "big")
        code = "".join(_ALPHABET[(val >> (5 * i)) & 31] for i in range(n_chars))
        if _PAN_SHAPE_RE.match(code):
            counter += 1
            continue
        psn = f"{prefix}{code}"
        if psn not in used_psns:
            used_psns.add(psn)
            return psn
        counter += 1
