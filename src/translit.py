"""Deterministic Devanagari->Latin transliteration, Indian phonetic keys, and fuzzy name matching."""
from __future__ import annotations

import functools
import unicodedata

import regex as re

# Devanagari independent vowels
_DEVA_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}

# Devanagari dependent vowel signs (matras)
_DEVA_MATRAS: dict[str, str] = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}

# Devanagari consonants (including precomposed nukta forms)
_DEVA_CONSONANTS: dict[str, str] = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f",
}

_NUKTA_BASE: dict[str, str] = {
    "क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f",
}

_HALANT = "्"
_NUKTA = "़"
_ANUSVARA = "ं"
_CHANDRABINDU = "ँ"
_VISARGA = "ः"

# Kannada (\u0c80-\u0cff) independent vowels, matras, and consonants
_KN_VOWELS: dict[str, str] = {
    "ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ee", "ಉ": "u", "ಊ": "oo",
    "ಋ": "ri", "ಎ": "e", "ಏ": "e", "ಐ": "ai", "ಒ": "o", "ಓ": "o", "ಔ": "au",
}
_KN_MATRAS: dict[str, str] = {
    "ಾ": "a", "ಿ": "i", "ೀ": "i", "ು": "u", "ೂ": "u", "ೃ": "ri", "ೄ": "ri",
    "ೆ": "e", "ೇ": "e", "ೈ": "ai", "ೊ": "o", "ೋ": "o", "ೌ": "au",
}
_KN_CONSONANTS: dict[str, str] = {
    "ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "ng",
    "ಚ": "ch", "ಛ": "chh", "ಜ": "j", "ಝ": "jh", "ಞ": "n",
    "ಟ": "t", "ಠ": "th", "ಡ": "d", "ಢ": "dh", "ಣ": "n",
    "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh", "ನ": "n",
    "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m",
    "ಯ": "y", "ರ": "r", "ಱ": "r", "ಲ": "l", "ಳ": "l", "ವ": "v",
    "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h",
}
_KN_HALANT = "್"
_KN_ANUSVARA = "ಂ"
_KN_VISARGA = "ಃ"

_DEVA_CHAR_RE = re.compile(r"[\u0900-\u097f]")
_KN_CHAR_RE = re.compile(r"[\u0c80-\u0cff]")

# Structural titles & kinship honorifics (linguistic only; zero dataset names)
HONORIFIC_PREFIXES = frozenset({
    "mr", "mrs", "ms", "miss", "shri", "shree", "sri", "smt", "shrimati", "km", "kumari",
    "master", "baby", "late", "md", "mohd", "mohammad", "mohammed", "muhammad", "muhammed",
    "श्री", "श्रीमती", "सुश्री", "कु", "मो", "मोहम्मद", "मुहम्मद",
    "ಶ್ರೀ", "ಶ್ರೀಮತಿ", "ಕುಮಾರಿ", "ಕು",
})

# Canonical abbreviations for Indian clinical titles/middle-name tokens
TITLE_ABBREV_ALIASES: dict[str, str] = {
    "md": "mohammad",
    "mohd": "mohammad",
    "mohammed": "mohammad",
    "muhammad": "mohammad",
    "muhammed": "mohammad",
    "kr": "kumar",
    "kmr": "kumar",
    "kum": "kumar",
    "sri": "shri",
    "shree": "shri",
    "smt": "shrimati",
    "km": "kumari",
    "dr": "doctor",
}

# Canonical Indian clinical surname aliases (spelling variants only; distinct surnames stay separate!)
CLINICAL_SURNAME_ALIASES: dict[str, str] = {
    "gowda": "gowda", "gauda": "gowda", "gouda": "gowda", "gowdar": "gowda", "goudar": "gowda",
    "reddy": "reddy", "reddi": "reddy", "reddiar": "reddy", "redi": "reddy",
    "nair": "nair", "nayar": "nair", "naayar": "nair",
    "patel": "patel", "pateel": "patel",
    "patil": "patil", "paatil": "patil",
    "desai": "desai", "desayi": "desai", "desae": "desai",
    "rao": "rao", "raov": "rao", "raw": "rao", "raav": "rao", "rav": "rao",
    "iyer": "iyer", "aiyer": "iyer", "ayyar": "iyer", "ayar": "iyer",
    "bhat": "bhat", "bhatt": "bhat", "bhatta": "bhat",
    "kulkarni": "kulkarni", "kulakarni": "kulkarni",
    "shetty": "shetty", "shetti": "shetty", "shety": "shetty", "setti": "shetty",
}

# Hindi/Kannada medial schwa-deletion pairs frequently seen in clinical records
_MEDIAL_SCHWA_PAIRS = (
    ("avar", "avr"),
    ("amal", "aml"),
    ("agar", "agr"),
    ("akas", "aks"),
    ("akal", "akl"),
    ("alak", "alk"),
    ("aran", "arn"),
    ("ulak", "ulk"),
)

HONORIFIC_SUFFIXES = frozenset({
    "ji", "jee", "sahab", "saheb", "sab", "bhai", "bhaiya", "bhaiyaa",
    "behenji", "bahanji", "bahenji", "behen", "didi", "chacha", "chachu",
    "chachi", "mama", "mami", "tau", "tai", "dada", "dadi", "nana", "nani",
    "amma", "bhabhi", "uncle", "aunty", "auntie", "beta", "beti",
    "avaru", "avara", "anna", "akka", "appa", "garu", "sir",
    "जी", "साहब", "साहेब", "भाई", "भैया", "बहनजी", "दीदी", "चाचा", "चाचू", "अम्मा", "भाभी",
    "ಅವರು", "ಅವರ", "ಅಣ್ಣ", "ಅಕ್ಕ", "ಅಮ್ಮ", "ಅಪ್ಪ", "ಸರ್", "ಜಿ",
})

# Short title/honorific tokens that must never match standalone as a person's given name
GENERIC_NAME_TOKENS = HONORIFIC_PREFIXES | HONORIFIC_SUFFIXES


def has_devanagari(text: str) -> bool:
    return bool(_DEVA_CHAR_RE.search(text))


def has_kannada(text: str) -> bool:
    return bool(_KN_CHAR_RE.search(text))


def has_indic_script(text: str) -> bool:
    return bool(_DEVA_CHAR_RE.search(text) or _KN_CHAR_RE.search(text))


def _transliterate_deva_word(word: str) -> str:
    out: list[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        if ch in _DEVA_VOWELS:
            out.append(_DEVA_VOWELS[ch])
            i += 1
            continue
        if ch in _DEVA_CONSONANTS:
            base = _DEVA_CONSONANTS[ch]
            j = i + 1
            if j < n and word[j] == _NUKTA:
                base = _NUKTA_BASE.get(ch, base)
                j += 1
            out.append(base)
            if j < n and word[j] == _HALANT:
                i = j + 1
                continue
            if j < n and word[j] in _DEVA_MATRAS:
                out.append(_DEVA_MATRAS[word[j]])
                i = j + 1
                continue
            # Inherent schwa 'a', deleted at word end or in word-final C+a+C+matra/final-stop
            # (unless single consonant or after halant cluster ending in r/y/v)
            is_end = (j >= n) or (word[j] not in _DEVA_CONSONANTS and word[j] not in _DEVA_VOWELS and word[j] not in (_ANUSVARA, _CHANDRABINDU, _VISARGA))
            prev_is_halant_cluster = i >= 2 and word[i - 1] == _HALANT
            if not is_end or len(out) == 1 or (prev_is_halant_cluster and ch in ("य", "र", "व", "ल")):
                out.append("a")
            i = j
            continue
        if ch in (_ANUSVARA, _CHANDRABINDU):
            out.append("n")
            i += 1
            continue
        if ch == _VISARGA:
            out.append("h")
            i += 1
            continue
        if ch in _DEVA_MATRAS:
            out.append(_DEVA_MATRAS[ch])
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _transliterate_kannada_word(word: str) -> str:
    out: list[str] = []
    n = len(word)
    i = 0
    while i < n:
        ch = word[i]
        if ch in _KN_VOWELS:
            out.append(_KN_VOWELS[ch])
            i += 1
            continue
        if ch in _KN_CONSONANTS:
            out.append(_KN_CONSONANTS[ch])
            j = i + 1
            if j < n and word[j] == _KN_HALANT:
                i = j + 1
                continue
            if j < n and word[j] in _KN_MATRAS:
                out.append(_KN_MATRAS[word[j]])
                i = j + 1
                continue
            # Inherent vowel 'a' unless word-final on multi-char word (preserved after halant cluster)
            is_end = (j >= n) or (
                word[j] not in _KN_CONSONANTS
                and word[j] not in _KN_VOWELS
                and word[j] not in (_KN_ANUSVARA, _KN_VISARGA)
            )
            prev_is_halant_cluster = i >= 2 and word[i - 1] == _KN_HALANT
            if not is_end or len(out) == 1 or (prev_is_halant_cluster and ch in ("ಯ", "ರ", "ವ", "ಲ")):
                out.append("a")
            i = j
            continue
        if ch == _KN_ANUSVARA:
            out.append("n")
            i += 1
            continue
        if ch == _KN_VISARGA:
            out.append("h")
            i += 1
            continue
        if ch in _KN_MATRAS:
            out.append(_KN_MATRAS[ch])
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


@functools.lru_cache(maxsize=8192)
def transliterate_to_latin(text: str) -> str:
    """Deterministically transliterate Devanagari and Kannada characters to Latin while preserving ASCII."""
    if not text or not has_indic_script(text):
        return text
    parts: list[str] = []
    buf: list[str] = []
    mode = ""
    for ch in text:
        if "\u0900" <= ch <= "\u097f":
            if mode and mode != "hi":
                parts.append(_transliterate_kannada_word("".join(buf)))
                buf.clear()
            mode = "hi"
            buf.append(ch)
        elif "\u0c80" <= ch <= "\u0cff":
            if mode and mode != "kn":
                parts.append(_transliterate_deva_word("".join(buf)))
                buf.clear()
            mode = "kn"
            buf.append(ch)
        else:
            if buf:
                parts.append(_transliterate_deva_word("".join(buf)) if mode == "hi" else _transliterate_kannada_word("".join(buf)))
                buf.clear()
                mode = ""
            parts.append(ch)
    if buf:
        parts.append(_transliterate_deva_word("".join(buf)) if mode == "hi" else _transliterate_kannada_word("".join(buf)))
    return "".join(parts)


def strip_diacritics_latin(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


@functools.lru_cache(maxsize=8192)
def canonical_latin_name(name: str) -> str:
    """Convert Latin, Devanagari, or Kannada name into normalized lowercase space-separated Latin tokens."""
    norm_in = name.replace("ड़", "ड").replace("ड\u093c", "ड").replace("ढ़", "ढ").replace("ढ\u093c", "ढ")
    t = transliterate_to_latin(norm_in)
    t = strip_diacritics_latin(t).casefold()
    # Handle "Last, First" -> "First Last"
    if "," in t:
        parts = [p.strip() for p in t.split(",") if p.strip()]
        if len(parts) == 2 and all(re.fullmatch(r"[a-z.\s-]+", p) for p in parts):
            t = f"{parts[1]} {parts[0]}"
    t = re.sub(r"[^a-z\s]", " ", t)
    toks = [w for w in t.split() if w]
    return " ".join(toks)


_REL_MARKER_PREFIX_RE = re.compile(
    r"^(?:[sdwcbfm]/o\.?\s+|(?:s/o|d/o|w/o|c/o|b/o|f/o|m/o)\s+|"
    r"(?:father|mother|husband|wife|guardian|spouse|पिता|माता|पति|पत्नी|पुत्र|पुत्री|"
    r"ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಪೋಷಕರು|tande|tayi|patni|magalu|maga)(?:\s+(?:का|की|के)\s+नाम|\s+ಹೆಸರು)?\s*[:.-]?\s+)+",
    re.I,
)


def normalize_name_tokens(name: str, strip_honorifics: bool = True) -> list[str]:
    """Return normalized Latin tokens for a name, stripping relation prefixes (S/o, W/o), expanding Mohd/Md, and optionally stripping honorifics."""
    cleaned_in = _REL_MARKER_PREFIX_RE.sub("", name.strip()) if strip_honorifics else name
    raw = canonical_latin_name(cleaned_in)
    if not raw:
        return []
    toks = raw.split()
    out: list[str] = []
    for idx, w in enumerate(toks):
        if w in ("md", "mohd", "mohammad", "mohammed", "muhammad", "muhammed"):
            if not strip_honorifics or len(toks) <= 2:
                out.append("mohammad")
            continue
        if w in ("kr", "kmr", "kum"):
            out.append("kumar")
            continue
        if strip_honorifics:
            if idx == 0 and w in HONORIFIC_PREFIXES and len(toks) > 1:
                continue
            if idx == len(toks) - 1 and w in HONORIFIC_SUFFIXES and len(toks) > 1:
                continue
        if w in TITLE_ABBREV_ALIASES and not strip_honorifics:
            out.append(TITLE_ABBREV_ALIASES[w])
            continue
        out.append(CLINICAL_SURNAME_ALIASES.get(w, w))
    return out


@functools.lru_cache(maxsize=8192)
def phonetic_key(token: str) -> str:
    """Indian-name phonetic normalization key (works on Latin, Devanagari, and Kannada)."""
    # Normalize Devanagari retroflex flap ड़/ढ़ to ड/ढ in phonetic space so गौड़ा <-> Gowda <-> ಗೌಡ align
    token_norm = token.replace("ड़", "ड").replace("ड\u093c", "ड").replace("ढ़", "ढ").replace("ढ\u093c", "ढ")
    t = strip_diacritics_latin(transliterate_to_latin(token_norm)).casefold()
    t = re.sub(r"[^a-z]", "", t)
    if not t:
        return ""
    if t in ("md", "mohd", "mohammad", "mohammed", "muhammad", "muhammed"):
        return "mhmd"
    if t in ("kr", "kmr", "kum"):
        t = "kumar"
    if t in CLINICAL_SURNAME_ALIASES:
        t = CLINICAL_SURNAME_ALIASES[t]
    # Non-initial y -> i BEFORE vowel digraph folding (so nayadu/naidu, priyanka/prianka align)
    if len(t) > 1:
        t = t[0] + t[1:].replace("y", "i")
    # Fold 'ow' -> 'o' BEFORE 'w' -> 'v' so Gowda <-> Gauda <-> ಗೌಡ <-> गौड़ा unify!
    t = t.replace("ow", "o")
    # Common Indian consonant/vowel equivalence rules
    t = t.replace("ph", "f").replace("sh", "s").replace("chh", "ch")
    t = t.replace("bh", "b").replace("gh", "g").replace("kh", "k")
    t = t.replace("dh", "d").replace("th", "t").replace("jh", "j")
    t = t.replace("ck", "k").replace("q", "k").replace("z", "j").replace("w", "v")
    t = t.replace("ee", "i").replace("oo", "u").replace("aa", "a")
    t = t.replace("aia", "e").replace("aya", "e").replace("ei", "i").replace("ai", "e").replace("au", "o").replace("ou", "o")
    # Normalize common Hindi/Kannada medial schwa-deletion variants (e.g., kamalesh <-> kamlesh, kulakarni <-> kulkarni)
    if len(t) >= 6:
        for full_seq, short_seq in _MEDIAL_SCHWA_PAIRS:
            if full_seq in t:
                t = t.replace(full_seq, short_seq)
    # Drop trailing silent 'a' or 'h', plus Dravidian epenthetic '-u' (e.g., Basavaraju <-> Basavaraj)
    if len(t) >= 4 and t[-1] in ("a", "h"):
        t = t[:-1]
    elif len(t) >= 5 and t[-1] == "u" and t[-2] not in "aeiou":
        t = t[:-1]
    # Collapse consecutive duplicate characters
    collapsed: list[str] = []
    for ch in t:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    return "".join(collapsed)


def _extract_syllables(word: str) -> list[str]:
    """Split a phonetic Latin token into approximate CV/C syllables for bigram similarity."""
    if not word:
        return []
    vowels = set("aeiou")
    sylls: list[str] = []
    buf: list[str] = []
    for ch in word:
        buf.append(ch)
        if ch in vowels:
            sylls.append("".join(buf))
            buf.clear()
    if buf:
        if sylls:
            sylls[-1] += "".join(buf)
        else:
            sylls.append("".join(buf))
    return sylls


def syllable_bigram_similarity(a: str, b: str) -> float:
    """Return Dice coefficient (0.0..1.0) over phonetic syllable bigrams for cross-script/spelling matching."""
    pa = phonetic_key(a)
    pb = phonetic_key(b)
    if not pa or not pb:
        return 0.0
    if pa == pb:
        return 1.0
    sa = _extract_syllables(pa)
    sb = _extract_syllables(pb)
    # Fall back to character bigrams when tokens have fewer than 2 syllables
    if len(sa) < 2 or len(sb) < 2:
        ba = {pa[i : i + 2] for i in range(max(0, len(pa) - 1))}
        bb = {pb[i : i + 2] for i in range(max(0, len(pb) - 1))}
    else:
        ba = {f"{sa[i]}-{sa[i + 1]}" for i in range(len(sa) - 1)}
        bb = {f"{sb[i]}-{sb[i + 1]}" for i in range(len(sb) - 1)}
    if not ba or not bb:
        return 0.0
    inter = len(ba & bb)
    return round((2.0 * inter) / (len(ba) + len(bb)), 4)


def consonant_skeleton(token: str) -> str:
    pk = phonetic_key(token)
    if not pk:
        return ""
    # Keep first char + non-vowel consonants
    return pk[0] + "".join(ch for ch in pk[1:] if ch not in "aeiou")


def edit_distance_leq(a: str, b: str, max_d: int = 1) -> bool:
    """Fast bounded Levenshtein distance check (True iff distance(a, b) <= max_d)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return False
    if max_d <= 0:
        return False
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [max_d + 1] * lb
        lo = max(1, i - max_d)
        hi = min(lb, i + max_d)
        row_min = max_d + 1
        for j in range(lo, hi + 1):
            cost = 0 if ca == b[j - 1] else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_d:
            return False
        prev = curr
    return prev[lb] <= max_d


def tokens_match_phonetic(a: str, b: str, allow_fuzzy: bool = True) -> bool:
    """True if two name tokens match identically, phonetically, or within tight edit distance."""
    la = re.sub(r"[^a-z]", "", strip_diacritics_latin(transliterate_to_latin(a)).casefold())
    lb = re.sub(r"[^a-z]", "", strip_diacritics_latin(transliterate_to_latin(b)).casefold())
    if not la or not lb:
        return False
    if la == lb:
        return True
    pa, pb = phonetic_key(a), phonetic_key(b)
    if pa and pb and pa == pb:
        return True
    if not allow_fuzzy:
        return False
    # Tight fuzzy check: require same initial phoneme and length >= 4 for edit<=1, >= 7 for edit<=2
    if pa and pb and pa[0] == pb[0]:
        if min(len(pa), len(pb)) >= 4 and edit_distance_leq(pa, pb, 1):
            return True
        if min(len(la), len(lb)) >= 7 and edit_distance_leq(pa, pb, 2):
            return True
        # Conservative syllable-bigram fallback for long multi-syllable names (prevents short twin false merges)
        if min(len(pa), len(pb)) >= 7 and syllable_bigram_similarity(pa, pb) >= 0.78:
            return True
    return False


def full_names_match(name_a: str, name_b: str, require_both_parts: bool = True) -> bool:
    """Check whether two full names refer to the same person across spelling/script variants.

    Guards against merging twins (different given names, same surname) by requiring given names
    to match explicitly.
    """
    ta = normalize_name_tokens(name_a, strip_honorifics=True)
    tb = normalize_name_tokens(name_b, strip_honorifics=True)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    # Single-token check
    if len(ta) == 1 or len(tb) == 1:
        if require_both_parts:
            return False
        return tokens_match_phonetic(ta[0], tb[0])
    # Check both forward order (First Last) and reversed order (Last First)
    def _pair_match(x: list[str], y: list[str]) -> bool:
        # First token (given name) must match closely
        if not tokens_match_phonetic(x[0], y[0]):
            return False
        # Last token (surname) must match closely
        if not tokens_match_phonetic(x[-1], y[-1]):
            return False
        return True

    if _pair_match(ta, tb):
        return True
    # Handle "Surname Firstname" vs "Firstname Surname"
    if len(ta) == 2 and len(tb) == 2 and _pair_match(ta, [tb[1], tb[0]]):
        return True
    # Handle 3-token names with prefix token (e.g. "Mohammad <Given> <Last>" vs "<Given> <Last>")
    if ta[0] == "mohammad" and len(ta) >= 2 and len(tb) >= 2 and tb[0] != "mohammad":
        if _pair_match(ta[1:], tb):
            return True
    if tb[0] == "mohammad" and len(tb) >= 2 and len(ta) >= 2 and ta[0] != "mohammad":
        if _pair_match(ta, tb[1:]):
            return True
    return False
