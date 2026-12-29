"""Unicode normalization, stealth-tag stripping, Indic digit folding, homoglyph skeleton, and exact offset mapping."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

_ZW_CHARS = frozenset(
    "\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad\u034f\u061c\u180e"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2060\u2061\u2062\u2063\u2064\u2066\u2067\u2068\u2069\u206a\u206b\u206c\u206d\u206e\u206f"
    "\ufff9\ufffa\ufffb"
)
_INDIC_DIGIT_MAP = str.maketrans(
    "०१२३४५६७८९০১২৩৪৫৬৭৮৯೦೧೨೩೪೫೬೭೮೯",
    "012345678901234567890123456789",
)

# Cyrillic homoglyphs visually identical to Latin ASCII characters (never touches Devanagari/Kannada)
_CYRILLIC_CONFUSABLES: dict[str, str] = {
    "\u0410": "A", "\u0430": "a",  # А, а
    "\u0412": "B", "\u0432": "b",  # В, в
    "\u0421": "C", "\u0441": "c",  # С, с
    "\u0415": "E", "\u0435": "e",  # Е, е
    "\u0401": "E", "\u0451": "e",  # Ё, ё
    "\u0404": "E", "\u0454": "e",  # Є, є
    "\u041d": "H", "\u043d": "h",  # Н, н
    "\u0406": "I", "\u0456": "i",  # І, і
    "\u0408": "J", "\u0458": "j",  # Ј, ј
    "\u041a": "K", "\u043a": "k",  # К, к
    "\u041c": "M", "\u043c": "m",  # М, м
    "\u041e": "O", "\u043e": "o",  # О, о
    "\u0420": "P", "\u0440": "p",  # Р, р
    "\u0405": "S", "\u0455": "s",  # Ѕ, ѕ
    "\u0422": "T", "\u0442": "t",  # Т, т
    "\u0423": "Y", "\u0443": "y",  # У, у
    "\u04ae": "Y", "\u04af": "y",  # Ү, ү
    "\u0425": "X", "\u0445": "x",  # Х, х
    "\u0501": "d", "\u050c": "G", "\u050d": "g",
    "\u051a": "Q", "\u051b": "q",
    "\u051c": "W", "\u051d": "w",
    "\u04cf": "l", "\u04c0": "I",
}

# Greek uppercase + unambiguous Latin lookalikes (safe alongside clinical μg, β-blocker, α, γ, Δ, Ω)
_GREEK_CONFUSABLES_SAFE: dict[str, str] = {
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ (note: lowercase μ U+03BC and micro µ U+00B5 are preserved!)
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
    "\u03bf": "o",  # ο
    "\u03b9": "i",  # ι
    "\u03bd": "v",  # ν
    "\u03c1": "p",  # ρ
}

# Additional lowercase Greek confusables ONLY folded when preserve_clinical_greek=False
_GREEK_CONFUSABLES_AGGRESSIVE: dict[str, str] = {
    "\u03b1": "a",  # α
    "\u03b2": "b",  # β
    "\u03b5": "e",  # ε
    "\u03b7": "n",  # η
    "\u03ba": "k",  # κ
    "\u03bc": "u",  # μ
    "\u00b5": "u",  # µ
    "\u03c4": "t",  # τ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
}

_CONFUSABLE_MAP_SAFE = str.maketrans({**_CYRILLIC_CONFUSABLES, **_GREEK_CONFUSABLES_SAFE})
_CONFUSABLE_MAP_AGGRESSIVE = str.maketrans({
    **_CYRILLIC_CONFUSABLES,
    **_GREEK_CONFUSABLES_SAFE,
    **_GREEK_CONFUSABLES_AGGRESSIVE,
})


def _is_invisible_or_tag(ch: str) -> bool:
    if ch in _ZW_CHARS:
        return True
    oc = ord(ch)
    # Unicode Tags block (U+E0000..U+E007F) used for invisible prompt smuggling (A15)
    if 0xE0000 <= oc <= 0xE007F:
        return True
    # Soft C0/C1 controls excluding tab, LF, CR
    if oc == 0x7F or (0x80 <= oc <= 0x9F) or (oc < 0x20 and ch not in ("\t", "\n", "\r")):
        return True
    return False


@dataclass(frozen=True)
class NormText:
    original: str
    normalized: str
    orig_spans: list[tuple[int, int]]  # normalized[i] came from original[start:end]


def strip_invisible(text: str) -> str:
    """Strip zero-width characters, bidi overrides, Unicode Tags (U+E0000-U+E007F), and soft controls."""
    if not text:
        return text
    return "".join(ch for ch in text if not _is_invisible_or_tag(ch))


def fold_digits(text: str) -> str:
    """Fold Devanagari, Bengali, and Kannada digits to ASCII."""
    return text.translate(_INDIC_DIGIT_MAP)


def fold_confusables(text: str, *, preserve_clinical_greek: bool = True) -> str:
    """Fold Cyrillic and Greek homoglyphs to Latin ASCII without corrupting Devanagari/Kannada.

    When `preserve_clinical_greek=True` (default), clinical symbols such as `μg`, `µL`,
    `β-blocker`, `α`, `γ`, `δ`, `Δ`, and `Ω` are preserved verbatim.
    """
    if not text:
        return text
    table = _CONFUSABLE_MAP_SAFE if preserve_clinical_greek else _CONFUSABLE_MAP_AGGRESSIVE
    return text.translate(table)


def normalize_with_offsets(text: str) -> NormText:
    """Produce NFKC + digit-folded + ZW/tag-stripped matching string with char map back to original."""
    out_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(text):
        if _is_invisible_or_tag(ch):
            continue
        mapped = unicodedata.normalize("NFKC", ch).translate(_INDIC_DIGIT_MAP)
        if not mapped:
            continue
        for mch in mapped:
            out_chars.append(mch)
            spans.append((idx, idx + 1))
    return NormText(original=text, normalized="".join(out_chars), orig_spans=spans)


def fold_confusables_with_offsets(text: str, *, preserve_clinical_greek: bool = True) -> NormText:
    """Normalize (NFKC + digit fold + ZW/tag strip) AND fold homoglyphs while preserving exact offsets.

    Devanagari, Kannada, and (by default) clinical Greek symbols like `μg` / `β-blocker` / `α`
    are preserved without corruption.
    """
    table = _CONFUSABLE_MAP_SAFE if preserve_clinical_greek else _CONFUSABLE_MAP_AGGRESSIVE
    out_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(text):
        if _is_invisible_or_tag(ch):
            continue
        # Preserve micro sign U+00B5 before NFKC converts it to Greek mu U+03BC when requested
        if preserve_clinical_greek and ch == "\u00b5":
            out_chars.append(ch)
            spans.append((idx, idx + 1))
            continue
        mapped = unicodedata.normalize("NFKC", ch).translate(_INDIC_DIGIT_MAP).translate(table)
        if not mapped:
            continue
        for mch in mapped:
            out_chars.append(mch)
            spans.append((idx, idx + 1))
    return NormText(original=text, normalized="".join(out_chars), orig_spans=spans)


def homoglyph_skeleton(text: str, *, preserve_clinical_greek: bool = True) -> str:
    """Return NFKC + ZW/tag-stripped + digit-folded + homoglyph-folded skeleton string.

    Preserves Devanagari, Kannada, and (by default) clinical Greek symbols (`μg`, `β-blocker`, `α`).
    """
    if not text:
        return text
    return fold_confusables_with_offsets(text, preserve_clinical_greek=preserve_clinical_greek).normalized


def map_span_to_original(norm_text: NormText, n_start: int, n_end: int) -> tuple[int, int]:
    """Map [n_start, n_end) in normalized text back to exact [orig_start, orig_end) in original."""
    if n_start >= n_end or not norm_text.orig_spans:
        return (0, 0)
    s_idx = max(0, min(n_start, len(norm_text.orig_spans) - 1))
    e_idx = max(0, min(n_end - 1, len(norm_text.orig_spans) - 1))
    return (norm_text.orig_spans[s_idx][0], norm_text.orig_spans[e_idx][1])
