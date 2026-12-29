"""Multi-stage deterministic zero-false-merge patient record linkage (Agent B, O(N) blocked).

Linking hierarchy (strictly enforcing ZERO false merges; unsure -> null):
  Tier 1: Unambiguous strong IDs (Aadhaar, ABHA, ABHA address, PAN, Email, Insurance ID, MRN/UHID/IPD/ADM)
  Tier 2: Shared 10-digit phone + identity confirmation (compatible name OR matching sex + birth year)
  Tier 3: Full name (exact/phonetic/cross-script) + strong corroborator (blocked by phonetic key):
          (a) exact DOB, OR
          (b) matching relative name + compatible sex/birth-year, OR
          (c) unique candidate cluster with matching village + compatible sex + birth-year, OR
          (d) unique candidate cluster with matching age(±1)+sex+district
  Tier 4: Cross-script & phonetic single-cluster attachment (strictly unique candidate, zero ambiguity)

Hard conflict vetoes block any merge across conflicting sex, Aadhaar, ABHA, PAN, exact DOB,
incompatible birth years, conflicting Aadhaar-last4, conflicting full names (on soft tiers),
or conflicting relative names.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import regex as re

from src.translit import (
    full_names_match,
    normalize_name_tokens,
    phonetic_key,
    strip_diacritics_latin,
    tokens_match_phonetic,
    transliterate_to_latin,
)


@dataclass
class RecordProfile:
    file_rel: str
    loc: str
    hospital: str = ""
    aadhaar: str = ""
    aadhaar_last4: str = ""
    abha: str = ""
    abha_addr: str = ""
    pan: str = ""
    email: str = ""
    insurance_id: str = ""
    mrns: set[str] = field(default_factory=set)
    phone: str = ""
    name: str = ""
    relative_name: str = ""
    sex: str = ""
    dob_exact: str = ""  # normalized YYYY-MM-DD when known
    birth_year: int | None = None
    birth_year_exact: bool = False  # True if from DOB, False if estimated from age
    district: str = ""
    village: str = ""
    is_non_patient: bool = False  # e.g. clean/, ambulance, census

    @property
    def mrn(self) -> str:
        return min(self.mrns) if self.mrns else ""

    @mrn.setter
    def mrn(self, value: str) -> None:
        v = value.strip()
        if v:
            self.mrns.add(v)


@dataclass(frozen=True)
class AmbiguousPair:
    """Zero-PHI borderline pair routed for human-in-the-loop review."""

    left_index: int
    right_index: int
    score: float
    reasons: tuple[str, ...]
    vetoes: tuple[str, ...] = ()
    decision: str = "HITL_REVIEW"


@dataclass
class LinkageDiagnostics:
    """Structured zero-PHI linkage counters, cluster reason codes, and HITL review queue."""

    reason_counts: dict[str, int] = field(default_factory=dict)
    veto_counts: dict[str, int] = field(default_factory=dict)
    cluster_reasons: dict[str, dict[str, int]] = field(default_factory=dict)
    ambiguous_hitl_pairs: list[AmbiguousPair] = field(default_factory=list)


_DISTRICT_PREFIX_RE = re.compile(
    r"^(?:distt?|district|zila|jila|जिला|ಜಿಲ್ಲೆ)[\s.:,-]+",
    re.IGNORECASE,
)
_DISTRICT_SUFFIX_RE = re.compile(
    r"[\s.:,-]+(?:distt?\.?|district|zila|jila|जिला|ಜಿಲ್ಲೆ)$",
    re.IGNORECASE,
)
_DISTRICT_TAIL_PIN_RE = re.compile(r"\s*[-–]\s*\d{6}\s*$")
_DISTRICT_TAIL_STATE_PAREN_RE = re.compile(r"\s*\([A-Za-z]{2,3}\)\s*$")
_DISTRICT_ONLY_WORDS = frozenset({"dist", "dist.", "district", "zila", "jila", "जिला", "ಜಿಲ್ಲೆ"})
_DISTRICT_ALIASES: dict[str, str] = {
    "mysuru": "mysuru",
    "mysore": "mysuru",
    "maisuru": "mysuru",
    "maisuroo": "mysuru",
    "maisur": "mysuru",
    "bengaluru": "bengaluru",
    "bangalore": "bengaluru",
    "bengalooru": "bengaluru",
    "bangaluru": "bengaluru",
    "bangalaur": "bengaluru",
    "bangalor": "bengaluru",
    "belagavi": "belagavi",
    "belgaum": "belagavi",
    "belagam": "belagavi",
    "gurugram": "gurugram",
    "gurgaon": "gurugram",
    "gudaganv": "gurugram",
    "gudgaon": "gurugram",
    "prayagraj": "prayagraj",
    "prayagaraj": "prayagraj",
    "allahabad": "prayagraj",
    "ilaahaabaad": "prayagraj",
    "ilahabad": "prayagraj",
    "kalaburagi": "kalaburagi",
    "kalaburgi": "kalaburagi",
    "gulbarga": "kalaburagi",
    "gulabarga": "kalaburagi",
    "shivamogga": "shivamogga",
    "shivamogg": "shivamogga",
    "shimoga": "shivamogga",
    "shimogg": "shivamogga",
    "mangaluru": "mangaluru",
    "mangalore": "mangaluru",
    "mangalaur": "mangaluru",
    "mangalor": "mangaluru",
    "hubballi": "hubballi",
    "hubli": "hubballi",
    "hubali": "hubballi",
    "tumakuru": "tumakuru",
    "tumkur": "tumakuru",
    "tumakur": "tumakuru",
    "coorg": "kodagu",
    "koorg": "kodagu",
    "kurg": "kodagu",
    "kodagu": "kodagu",
    "lucknow": "lucknow",
    "lakhanaoo": "lucknow",
    "lakhanau": "lucknow",
    "bijnor": "bijnor",
    "bijanaur": "bijnor",
    "meerut": "meerut",
    "merath": "meerut",
    "bareilly": "bareilly",
    "bareli": "bareilly",
    "agra": "agra",
    "aagara": "agra",
    "varanasi": "varanasi",
    "banaras": "varanasi",
    "benares": "varanasi",
    "pune": "pune",
    "poona": "pune",
    "ballari": "ballari",
    "bellary": "ballari",
    "vijayapura": "vijayapura",
    "bijapur": "vijayapura",
    "chikkamagaluru": "chikkamagaluru",
    "chikmagalur": "chikkamagaluru",
    "davanagere": "davanagere",
    "davangere": "davanagere",
    "mandya": "mandya",
}


def _norm_id(s: str) -> str:
    return re.sub(r"\s+", "", s.strip()).casefold()


def _norm_district(s: str) -> str:
    raw = s.strip()
    if not raw or raw.casefold() in _DISTRICT_ONLY_WORDS:
        return ""
    cleaned = _DISTRICT_TAIL_PIN_RE.sub("", raw)
    cleaned = _DISTRICT_TAIL_STATE_PAREN_RE.sub("", cleaned)
    if "," in cleaned:
        cleaned = cleaned.split(",", 1)[0]
    cleaned = _DISTRICT_PREFIX_RE.sub("", cleaned.strip())
    cleaned = _DISTRICT_SUFFIX_RE.sub("", cleaned).strip()
    if not cleaned or cleaned.casefold() in _DISTRICT_ONLY_WORDS:
        return ""
    lat = strip_diacritics_latin(transliterate_to_latin(cleaned)).casefold()
    compact = re.sub(r"[^a-z0-9]+", "", lat)
    if not compact:
        return ""
    return _DISTRICT_ALIASES.get(compact, compact)


def _districts_match(d1: str, d2: str) -> bool:
    n1 = _norm_district(d1)
    n2 = _norm_district(d2)
    return bool(n1 and n2 and n1 == n2)


def _clusters_share_strong_id(c1: list[int], c2: list[int], profiles: list[RecordProfile]) -> bool:
    def _strong_ids(idxs: list[int]) -> set[str]:
        ids: set[str] = set()
        for i in idxs:
            p = profiles[i]
            if p.aadhaar:
                ids.add(f"aadhaar:{_norm_id(p.aadhaar)}")
            if p.abha:
                ids.add(f"abha:{_norm_id(p.abha)}")
            if p.abha_addr:
                ids.add(f"abha_addr:{_norm_id(p.abha_addr)}")
            if p.pan:
                ids.add(f"pan:{_norm_id(p.pan)}")
            if p.email:
                ids.add(f"email:{_norm_id(p.email)}")
            if p.insurance_id:
                ids.add(f"ins:{_norm_id(p.insurance_id)}")
            for m in p.mrns:
                nm = _norm_id(m)
                if len(nm) >= 5:
                    ids.add(f"mrn:{nm}")
        return ids

    s1 = _strong_ids(c1)
    if not s1:
        return False
    return bool(s1 & _strong_ids(c2))


def _norm_phone(s: str) -> str:
    dig = "".join(c for c in s if c.isdigit())
    if len(dig) >= 10:
        cand = dig[-10:]
        if cand[0] in "6789":
            return cand
    return ""


def _evaluate_vetoes(
    c1: list[int],
    c2: list[int],
    profiles: list[RecordProfile],
    name_toks: list[list[str]],
    check_names: bool = False,
) -> list[str]:
    """Return structured hard-conflict veto codes blocking a merge between c1 and c2."""
    vetoes: list[str] = []
    merged = c1 + c2

    sexes = {profiles[i].sex.strip().upper() for i in merged if profiles[i].sex and profiles[i].sex.strip()}
    if len(sexes) > 1:
        vetoes.append("VETO_SEX_CONFLICT")

    aadhaars = {_norm_id(profiles[i].aadhaar) for i in merged if profiles[i].aadhaar}
    if len(aadhaars) > 1:
        vetoes.append("VETO_AADHAAR_CONFLICT")
    abhas = {_norm_id(profiles[i].abha) for i in merged if profiles[i].abha}
    if len(abhas) > 1:
        vetoes.append("VETO_ABHA_CONFLICT")
    pans = {_norm_id(profiles[i].pan) for i in merged if profiles[i].pan}
    if len(pans) > 1:
        vetoes.append("VETO_PAN_CONFLICT")
    last4s = set()
    for i in merged:
        if profiles[i].aadhaar:
            na = _norm_id(profiles[i].aadhaar)
            if len(na) >= 4:
                last4s.add(na[-4:])
        if profiles[i].aadhaar_last4:
            nl = _norm_id(profiles[i].aadhaar_last4)
            if nl:
                last4s.add(nl)
    if len(last4s) > 1:
        vetoes.append("VETO_AADHAAR_LAST4_CONFLICT")

    dobs = {profiles[i].dob_exact for i in merged if profiles[i].dob_exact}
    if len(dobs) > 1:
        vetoes.append("VETO_EXACT_DOB_CONFLICT")

    exact_years = [profiles[i].birth_year for i in merged if profiles[i].birth_year is not None and profiles[i].birth_year_exact]
    all_years = [profiles[i].birth_year for i in merged if profiles[i].birth_year is not None]
    if exact_years and (max(exact_years) - min(exact_years)) > 0:
        vetoes.append("VETO_EXACT_BIRTH_YEAR_CONFLICT")
    if all_years and (max(all_years) - min(all_years)) > 2:
        vetoes.append("VETO_BIRTH_YEAR_GAP")

    rels1 = [profiles[i].relative_name for i in c1 if profiles[i].relative_name]
    rels2 = [profiles[i].relative_name for i in c2 if profiles[i].relative_name]
    if rels1 and rels2:
        if not any(full_names_match(r1, r2, require_both_parts=False) for r1 in rels1 for r2 in rels2):
            vetoes.append("VETO_RELATIVE_CONFLICT")

    # Conflicting home village vetoes soft-tier merges unless exact DOB matches
    if check_names:
        v1s = [profiles[i].village for i in c1 if profiles[i].village]
        v2s = [profiles[i].village for i in c2 if profiles[i].village]
        if v1s and v2s and not _clusters_share_village(c1, c2, profiles):
            d1_ex = {profiles[i].dob_exact for i in c1 if profiles[i].dob_exact}
            d2_ex = {profiles[i].dob_exact for i in c2 if profiles[i].dob_exact}
            if not (d1_ex and d2_ex and (d1_ex & d2_ex)):
                vetoes.append("VETO_VILLAGE_CONFLICT")

    # Conflicting district vetoes non-strong-ID demographic/name merges when both sides specify a district
    if check_names and not _clusters_share_strong_id(c1, c2, profiles):
        d1s = [_norm_district(profiles[i].district) for i in c1 if _norm_district(profiles[i].district)]
        d2s = [_norm_district(profiles[i].district) for i in c2 if _norm_district(profiles[i].district)]
        if d1s and d2s and not _clusters_share_district(c1, c2, profiles):
            vetoes.append("VETO_DISTRICT_CONFLICT")

    names1 = [profiles[i].name for i in c1 if len(name_toks[i]) >= 2]
    names2 = [profiles[i].name for i in c2 if len(name_toks[i]) >= 2]
    if names1 and names2:
        if not any(full_names_match(n1, n2, require_both_parts=True) for n1 in names1 for n2 in names2):
            if check_names:
                vetoes.append("VETO_FULL_NAME_CONFLICT")
            else:
                shared_nat = (
                    ({_norm_id(profiles[i].aadhaar) for i in c1 if profiles[i].aadhaar} & {_norm_id(profiles[i].aadhaar) for i in c2 if profiles[i].aadhaar})
                    or ({_norm_id(profiles[i].abha) for i in c1 if profiles[i].abha} & {_norm_id(profiles[i].abha) for i in c2 if profiles[i].abha})
                    or ({_norm_id(profiles[i].pan) for i in c1 if profiles[i].pan} & {_norm_id(profiles[i].pan) for i in c2 if profiles[i].pan})
                )
                if not shared_nat:
                    # Require matching given name (not merely shared surname like Kumar/Devi across reused hospital MRNs)
                    def _given_toks(idxs: list[int]) -> list[str]:
                        gs: list[str] = []
                        for i in idxs:
                            ts = name_toks[i]
                            if len(ts) >= 2:
                                gs.append(ts[1] if ts[0] == "mohammad" and len(ts) >= 3 else ts[0])
                        return gs

                    g1, g2 = _given_toks(c1), _given_toks(c2)
                    if not g1 or not g2 or not any(tokens_match_phonetic(a, b, allow_fuzzy=True) for a in g1 for b in g2):
                        vetoes.append("VETO_GIVEN_NAME_CONFLICT")

    else:
        # Also veto conflicting multi-char single-token names on soft tiers (e.g. twins "Rohan" vs "Sohan")
        if check_names:
            sn1 = [profiles[i].name for i in c1 if len(name_toks[i]) == 1 and len(name_toks[i][0]) >= 3]
            sn2 = [profiles[i].name for i in c2 if len(name_toks[i]) == 1 and len(name_toks[i][0]) >= 3]
            all_n1 = [profiles[i].name for i in c1 if profiles[i].name]
            all_n2 = [profiles[i].name for i in c2 if profiles[i].name]
            if (sn1 or sn2) and all_n1 and all_n2:
                if not any(full_names_match(n1, n2, require_both_parts=False) for n1 in all_n1 for n2 in all_n2):
                    vetoes.append("VETO_GIVEN_NAME_CONFLICT")

    return vetoes


def _clusters_compatible(
    c1: list[int],
    c2: list[int],
    profiles: list[RecordProfile],
    name_toks: list[list[str]],
    check_names: bool = False,
    veto_counts: dict[str, int] | None = None,
) -> bool:
    """Hard conflict vetoes: return False if merging c1 and c2 violates ANY invariant."""
    vetoes = _evaluate_vetoes(c1, c2, profiles, name_toks, check_names=check_names)
    if vetoes and veto_counts is not None:
        for code in vetoes:
            veto_counts[code] = veto_counts.get(code, 0) + 1
    return not vetoes


def compute_pair_match_score(
    p1: RecordProfile,
    p2: RecordProfile,
    *,
    auto_link_threshold: float = 8.0,
    hitl_threshold: float = 3.0,
) -> dict[str, Any]:
    """Compute a calibrated Fellegi-Sunter-style log2 likelihood ratio score for a record pair.

    Returns strictly zero-PHI structured evidence (`score`, `decision`, `reasons`, `vetoes`,
    `field_weights`). Hard conflict vetoes ALWAYS override the numeric score (`decision == "VETO"`).
    """
    t1 = normalize_name_tokens(p1.name, strip_honorifics=True)
    t2 = normalize_name_tokens(p2.name, strip_honorifics=True)
    vetoes = _evaluate_vetoes([0], [1], [p1, p2], [t1, t2], check_names=True)
    reasons: list[str] = []
    weights: dict[str, float] = {}

    def _add(field_name: str, weight: float, reason: str | None = None) -> None:
        weights[field_name] = weight
        if reason:
            reasons.append(reason)

    # Strong deterministic identifiers (calibrated log2(m/u) vs log2((1-m)/(1-u)))
    if p1.aadhaar and p2.aadhaar:
        if _norm_id(p1.aadhaar) == _norm_id(p2.aadhaar):
            _add("aadhaar", 12.0, "FS_MATCH_AADHAAR")
        else:
            _add("aadhaar", -15.0)
    if p1.abha and p2.abha:
        if _norm_id(p1.abha) == _norm_id(p2.abha):
            _add("abha", 11.0, "FS_MATCH_ABHA")
        else:
            _add("abha", -14.0)
    if p1.pan and p2.pan:
        if _norm_id(p1.pan) == _norm_id(p2.pan):
            _add("pan", 10.0, "FS_MATCH_PAN")
        else:
            _add("pan", -13.0)
    if p1.abha_addr and p2.abha_addr and _norm_id(p1.abha_addr) == _norm_id(p2.abha_addr):
        _add("abha_addr", 9.0, "FS_MATCH_ABHA_ADDR")
    if p1.email and p2.email and _norm_id(p1.email) == _norm_id(p2.email):
        _add("email", 8.0, "FS_MATCH_EMAIL")
    if p1.insurance_id and p2.insurance_id and _norm_id(p1.insurance_id) == _norm_id(p2.insurance_id):
        _add("insurance_id", 8.0, "FS_MATCH_INSURANCE")
    if p1.mrns and p2.mrns:
        m1 = {_norm_id(m) for m in p1.mrns if len(_norm_id(m)) >= 5}
        m2 = {_norm_id(m) for m in p2.mrns if len(_norm_id(m)) >= 5}
        if m1 and m2 and (m1 & m2):
            _add("mrn", 7.0, "FS_MATCH_MRN")

    # Quasi-identifiers
    ph1, ph2 = _norm_phone(p1.phone), _norm_phone(p2.phone)
    if ph1 and ph2:
        if ph1 == ph2:
            _add("phone", 4.5, "FS_MATCH_PHONE")
        else:
            _add("phone", -1.5)

    if len(t1) >= 2 and len(t2) >= 2:
        if full_names_match(p1.name, p2.name, require_both_parts=True):
            _add("name", 4.0, "FS_MATCH_FULL_NAME")
        elif full_names_match(p1.name, p2.name, require_both_parts=False):
            _add("name", 1.8, "FS_MATCH_PARTIAL_NAME")
        else:
            _add("name", -5.0)
    elif p1.name and p2.name:
        if full_names_match(p1.name, p2.name, require_both_parts=False):
            _add("name", 1.8, "FS_MATCH_PARTIAL_NAME")
        else:
            _add("name", -3.0)

    if p1.dob_exact and p2.dob_exact:
        if p1.dob_exact == p2.dob_exact:
            _add("dob_exact", 5.5, "FS_MATCH_EXACT_DOB")
        else:
            _add("dob_exact", -10.0)
    elif p1.birth_year is not None and p2.birth_year is not None:
        gap = abs(p1.birth_year - p2.birth_year)
        if gap == 0:
            _add("birth_year", 2.0, "FS_MATCH_BIRTH_YEAR")
        elif gap <= 2:
            _add("birth_year", 1.0, "FS_NEAR_BIRTH_YEAR")
        else:
            _add("birth_year", -6.0)

    if p1.sex and p2.sex:
        if p1.sex.strip().upper() == p2.sex.strip().upper():
            _add("sex", 1.0, "FS_MATCH_SEX")
        else:
            _add("sex", -10.0)

    if p1.relative_name and p2.relative_name:
        if full_names_match(p1.relative_name, p2.relative_name, require_both_parts=False):
            _add("relative_name", 3.5, "FS_MATCH_RELATIVE")
        else:
            _add("relative_name", -6.0)

    if p1.village and p2.village:
        if tokens_match_phonetic(p1.village, p2.village, allow_fuzzy=True):
            _add("village", 2.2, "FS_MATCH_VILLAGE")
        else:
            _add("village", -3.0)

    if _norm_district(p1.district) and _norm_district(p2.district):
        if _districts_match(p1.district, p2.district):
            _add("district", 0.8, "FS_MATCH_DISTRICT")
        else:
            _add("district", -1.8)

    score = round(sum(weights.values()), 3)
    if vetoes:
        decision = "VETO"
    elif score >= auto_link_threshold:
        decision = "AUTO_LINK"
    elif score >= hitl_threshold:
        decision = "HITL_REVIEW"
    else:
        decision = "NON_MATCH"

    return {
        "score": score,
        "decision": decision,
        "reasons": reasons,
        "vetoes": vetoes,
        "field_weights": weights,
    }


def _clusters_share_full_name(c1: list[int], c2: list[int], profiles: list[RecordProfile], name_toks: list[list[str]]) -> bool:
    n1s = [profiles[i].name for i in c1 if len(name_toks[i]) >= 2]
    n2s = [profiles[i].name for i in c2 if len(name_toks[i]) >= 2]
    if not n1s or not n2s:
        return False
    return any(full_names_match(a, b, require_both_parts=True) for a in n1s for b in n2s)


def _clusters_share_any_name(c1: list[int], c2: list[int], profiles: list[RecordProfile]) -> bool:
    n1s = [profiles[i].name for i in c1 if profiles[i].name]
    n2s = [profiles[i].name for i in c2 if profiles[i].name]
    if not n1s or not n2s:
        return False
    return any(full_names_match(a, b, require_both_parts=False) for a in n1s for b in n2s)


def _clusters_share_relative(c1: list[int], c2: list[int], profiles: list[RecordProfile]) -> bool:
    r1s = [profiles[i].relative_name for i in c1 if profiles[i].relative_name]
    r2s = [profiles[i].relative_name for i in c2 if profiles[i].relative_name]
    return any(full_names_match(a, b, require_both_parts=False) for a in r1s for b in r2s)


def _clusters_share_village(c1: list[int], c2: list[int], profiles: list[RecordProfile]) -> bool:
    v1s = [profiles[i].village for i in c1 if profiles[i].village]
    v2s = [profiles[i].village for i in c2 if profiles[i].village]
    return any(tokens_match_phonetic(a, b, allow_fuzzy=True) for a in v1s for b in v2s)


def _clusters_share_district(c1: list[int], c2: list[int], profiles: list[RecordProfile]) -> bool:
    d1s = [profiles[i].district for i in c1 if _norm_district(profiles[i].district)]
    d2s = [profiles[i].district for i in c2 if _norm_district(profiles[i].district)]
    return any(_districts_match(a, b) for a in d1s for b in d2s)


def _clusters_agree_age_sex(c1: list[int], c2: list[int], profiles: list[RecordProfile], max_year_diff: int = 2) -> bool:
    y1 = [profiles[i].birth_year for i in c1 if profiles[i].birth_year is not None]
    y2 = [profiles[i].birth_year for i in c2 if profiles[i].birth_year is not None]
    if not y1 or not y2:
        return False
    if max(y1 + y2) - min(y1 + y2) > max_year_diff:
        return False
    s1 = {profiles[i].sex.strip().upper() for i in c1 if profiles[i].sex and profiles[i].sex.strip()}
    s2 = {profiles[i].sex.strip().upper() for i in c2 if profiles[i].sex and profiles[i].sex.strip()}
    if s1 and s2 and s1 != s2:
        return False
    return True


def _name_block_keys(toks: list[str]) -> set[str]:
    """Phonetic blocking keys (first-char + phonetic prefix) so matching runs in O(N) instead of O(N^2)."""
    if len(toks) < 2:
        return set()
    p0 = phonetic_key(toks[0])
    p1 = phonetic_key(toks[-1])
    keys: set[str] = set()
    if p0 and p1:
        keys.add(f"p:{p0[:3]}:{p1[:3]}")
        keys.add(f"p:{p1[:3]}:{p0[:3]}")
        keys.add(f"i:{p0[0]}:{p1[0]}")
    if toks[0] == "mohammad" and len(toks) >= 3:
        pm = phonetic_key(toks[1])
        if pm and p1:
            keys.add(f"p:{pm[:3]}:{p1[:3]}")
            keys.add(f"i:{pm[0]}:{p1[0]}")
    return keys


def build_strong_clusters(
    profiles: list[RecordProfile],
    diagnostics: LinkageDiagnostics | None = None,
) -> dict[tuple[str, str], str]:
    """Multi-stage O(N) blocked zero-false-merge linker returning {(file_rel, loc): canonical_anchor}.

    When `diagnostics` is supplied, records strictly zero-PHI reason counts, veto counts,
    per-cluster reason codes (keyed by opaque `cluster_<root>`), and borderline pairs routed
    to `diagnostics.ambiguous_hitl_pairs`.
    """
    n = len(profiles)
    if n == 0:
        return {}

    name_toks = [normalize_name_tokens(p.name, strip_honorifics=True) for p in profiles]
    phones = [_norm_phone(p.phone) for p in profiles]

    parent = list(range(n))
    clusters: dict[int, list[int]] = {i: [i] for i in range(n) if not profiles[i].is_non_patient}
    cluster_reason_map: dict[int, dict[str, int]] = {}
    veto_counts = diagnostics.veto_counts if diagnostics is not None else None

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int, reason_code: str = "") -> bool:
        r1, r2 = find(a), find(b)
        if r1 == r2:
            return False
        if r1 > r2:
            r1, r2 = r2, r1
        parent[r2] = r1
        clusters[r1].extend(clusters.pop(r2))
        if diagnostics is not None and reason_code:
            diagnostics.reason_counts[reason_code] = diagnostics.reason_counts.get(reason_code, 0) + 1
            dest = cluster_reason_map.setdefault(r1, {})
            src = cluster_reason_map.pop(r2, None)
            if src:
                for rk, rv in src.items():
                    dest[rk] = dest.get(rk, 0) + rv
            dest[reason_code] = dest.get(reason_code, 0) + 1
        return True

    # TIER 1: Exact Strong IDs
    by_id: dict[str, list[int]] = {}
    for idx, prof in enumerate(profiles):
        if prof.is_non_patient:
            continue
        sids: list[str] = []
        if prof.aadhaar:
            sids.append(f"aadhaar:{_norm_id(prof.aadhaar)}")
        if prof.abha:
            sids.append(f"abha:{_norm_id(prof.abha)}")
        if prof.abha_addr:
            sids.append(f"abha_addr:{_norm_id(prof.abha_addr)}")
        if prof.pan:
            sids.append(f"pan:{_norm_id(prof.pan)}")
        if prof.email:
            sids.append(f"email:{_norm_id(prof.email)}")
        if prof.insurance_id:
            sids.append(f"ins:{_norm_id(prof.insurance_id)}")
        for m in sorted(prof.mrns):
            nm = _norm_id(m)
            if len(nm) >= 5:
                sids.append(f"mrn:{nm}")
        for sid in sids:
            by_id.setdefault(sid, []).append(idx)

    _t1_code_map = {
        "aadhaar": "TIER1_STRONG_AADHAAR",
        "abha": "TIER1_STRONG_ABHA",
        "abha_addr": "TIER1_STRONG_ABHA_ADDR",
        "pan": "TIER1_STRONG_PAN",
        "email": "TIER1_STRONG_EMAIL",
        "ins": "TIER1_STRONG_INSURANCE",
        "mrn": "TIER1_STRONG_MRN",
    }
    for sid in sorted(by_id):
        idxs = by_id[sid]
        if len(idxs) < 2:
            continue
        sid_prefix = sid.split(":", 1)[0]
        rc = _t1_code_map.get(sid_prefix, "TIER1_STRONG_ID")
        base = idxs[0]
        for other in idxs[1:]:
            r1, r2 = find(base), find(other)
            if r1 != r2 and _clusters_compatible(clusters[r1], clusters[r2], profiles, name_toks, check_names=False, veto_counts=veto_counts):
                union(r1, r2, reason_code=rc)

    # TIER 2: Shared 10-digit Phone + Identity Confirmation
    by_phone: dict[str, list[int]] = {}
    for idx, ph in enumerate(phones):
        if ph and not profiles[idx].is_non_patient:
            by_phone.setdefault(ph, []).append(idx)

    for ph in sorted(by_phone):
        idxs = by_phone[ph]
        if len(idxs) < 2:
            continue
        for i_pos in range(len(idxs)):
            for j_pos in range(i_pos + 1, len(idxs)):
                r1, r2 = find(idxs[i_pos]), find(idxs[j_pos])
                if r1 == r2:
                    continue
                m1, m2 = clusters[r1], clusters[r2]
                if not _clusters_compatible(m1, m2, profiles, name_toks, check_names=True, veto_counts=veto_counts):
                    continue
                has_n1 = any(profiles[i].name for i in m1)
                has_n2 = any(profiles[i].name for i in m2)
                if has_n1 and has_n2:
                    if _clusters_share_any_name(m1, m2, profiles):
                        union(r1, r2, reason_code="TIER2_PHONE_NAME")
                else:
                    if _clusters_agree_age_sex(m1, m2, profiles, max_year_diff=2):
                        union(r1, r2, reason_code="TIER2_PHONE_AGE_SEX")

    # Helper: build phonetic name blocks over current cluster roots
    def _build_name_blocks() -> tuple[dict[str, set[int]], dict[int, set[str]]]:
        blk_to_roots: dict[str, set[int]] = {}
        root_to_blks: dict[int, set[str]] = {}
        for r, members in clusters.items():
            bks: set[str] = set()
            for i in members:
                bks.update(_name_block_keys(name_toks[i]))
            if bks:
                root_to_blks[r] = bks
                for bk in bks:
                    blk_to_roots.setdefault(bk, set()).add(r)
        return blk_to_roots, root_to_blks

    # TIER 3: Full Name + Strong Corroborator (blocked O(N)!)
    _t3_code_map = {
        "exact_dob": "TIER3_NAME_EXACT_DOB",
        "relative": "TIER3_NAME_RELATIVE",
        "village": "TIER3_NAME_VILLAGE",
        "unique_name_age_sex": "TIER3_NAME_UNIQUE_AGE_SEX",
    }

    def _run_name_corroborated_pass(mode: str) -> None:
        blk_to_roots, root_to_blks = _build_name_blocks()
        rc = _t3_code_map[mode]
        for r1 in sorted(root_to_blks):
            if r1 not in clusters:
                continue
            cand_pool: set[int] = set()
            for bk in root_to_blks[r1]:
                cand_pool.update(blk_to_roots.get(bk, ()))
            m1 = clusters[r1]
            cands: list[int] = []
            for rx in sorted(cand_pool):
                r2 = find(rx)
                if r2 <= r1 or r2 not in clusters or r2 in cands:
                    continue
                m2 = clusters[r2]
                if not _clusters_share_full_name(m1, m2, profiles, name_toks):
                    continue
                if not _clusters_compatible(m1, m2, profiles, name_toks, check_names=True, veto_counts=veto_counts):
                    continue
                if mode == "exact_dob":
                    d1 = {profiles[i].dob_exact for i in m1 if profiles[i].dob_exact}
                    d2 = {profiles[i].dob_exact for i in m2 if profiles[i].dob_exact}
                    if d1 and d2 and (d1 & d2):
                        cands.append(r2)
                elif mode == "relative":
                    if _clusters_share_relative(m1, m2, profiles):
                        cands.append(r2)
                elif mode == "village":
                    if _clusters_share_village(m1, m2, profiles) and _clusters_agree_age_sex(m1, m2, profiles, max_year_diff=2):
                        cands.append(r2)
                elif mode == "unique_name_age_sex":
                    if _clusters_agree_age_sex(m1, m2, profiles, max_year_diff=1):
                        d1 = {_norm_district(profiles[i].district) for i in m1 if _norm_district(profiles[i].district)}
                        d2 = {_norm_district(profiles[i].district) for i in m2 if _norm_district(profiles[i].district)}
                        if d1 and d2 and not _clusters_share_district(m1, m2, profiles):
                            continue
                        cands.append(r2)
            if mode in ("exact_dob", "relative"):
                for r2 in cands:
                    ra, rb = find(r1), find(r2)
                    if ra != rb and _clusters_compatible(clusters[ra], clusters[rb], profiles, name_toks, check_names=True, veto_counts=veto_counts):
                        union(ra, rb, reason_code=rc)
            elif len(cands) == 1:
                r2 = find(cands[0])
                if r2 != r1 and r2 in clusters:
                    # Verify no OTHER cluster in the same phonetic block shares full name + age/sex window
                    others = {
                        find(rx) for rx in cand_pool
                        if find(rx) not in (r1, r2)
                        and find(rx) in clusters
                        and _clusters_share_full_name(clusters[r1], clusters[find(rx)], profiles, name_toks)
                        and _clusters_agree_age_sex(clusters[r1], clusters[find(rx)], profiles, max_year_diff=2)
                    }
                    if not others:
                        union(r1, r2, reason_code=rc)

    _run_name_corroborated_pass("exact_dob")
    _run_name_corroborated_pass("relative")
    _run_name_corroborated_pass("village")
    _run_name_corroborated_pass("unique_name_age_sex")

    # TIER 4: Attach unlinked single-record docs to strictly ONE anchored cluster (blocked O(N)!)
    def _has_strong_id(members: list[int]) -> bool:
        return any(
            profiles[i].aadhaar or profiles[i].abha or profiles[i].abha_addr
            or profiles[i].pan or profiles[i].email or profiles[i].insurance_id or profiles[i].mrns
            for i in members
        )

    blk_to_roots, root_to_blks = _build_name_blocks()
    anchored_set = {r for r, ms in clusters.items() if _has_strong_id(ms)}
    unanchored_list = sorted(r for r in clusters if r not in anchored_set)

    for ur in unanchored_list:
        if ur not in clusters or ur not in root_to_blks:
            continue
        um = clusters[ur]
        cand_pool: set[int] = set()
        for bk in root_to_blks[ur]:
            cand_pool.update(blk_to_roots.get(bk, ()))
        anchored_cands = sorted({find(rx) for rx in cand_pool if find(rx) in anchored_set and find(rx) in clusters})
        same_name_anchored = [
            ar for ar in anchored_cands
            if _clusters_share_full_name(um, clusters[ar], profiles, name_toks)
        ]
        if len(same_name_anchored) != 1:
            continue
        ar = same_name_anchored[0]
        am = clusters[ar]
        if not _clusters_compatible(um, am, profiles, name_toks, check_names=True, veto_counts=veto_counts):
            continue
        # Guard against unanchored homonyms in the same name block that conflict with `ar`
        has_homonym_conflict = any(
            find(rx) not in (ur, ar)
            and find(rx) in clusters
            and _clusters_share_full_name(um, clusters[find(rx)], profiles, name_toks)
            and not _clusters_compatible(clusters[find(rx)], am, profiles, name_toks, check_names=True)
            for rx in cand_pool
        )
        if has_homonym_conflict:
            continue
        has_sec = (
            _clusters_share_village(um, am, profiles)
            or _clusters_share_relative(um, am, profiles)
            or _clusters_agree_age_sex(um, am, profiles, max_year_diff=2)
            or bool({phones[i] for i in um if phones[i]} & {phones[i] for i in am if phones[i]})
        )
        if has_sec:
            union(ur, ar, reason_code="TIER4_ANCHORED_UNIQUE_NAME")

    # TIER 4b: Attach single-given-name free-text notes (e.g. "<First>, W/o <FullRel>" or "<First> sahab + C/O <FullRel>")
    # strictly when (given_name + multi-token relative_name) uniquely matches ONE anchored cluster across the entire dataset
    anchored_set = {r for r, ms in clusters.items() if _has_strong_id(ms)}
    unanchored_list = sorted(r for r in clusters if r not in anchored_set)
    for ur in unanchored_list:
        if ur not in clusters:
            continue
        um = clusters[ur]
        ugivens = [name_toks[i][0] for i in um if len(name_toks[i]) == 1 and len(name_toks[i][0]) >= 3]
        urels = [profiles[i].relative_name for i in um if len(normalize_name_tokens(profiles[i].relative_name, strip_honorifics=True)) >= 2]
        if not ugivens or not urels:
            continue
        ug = ugivens[0]

        def _given_and_rel_match(cand_members: list[int]) -> bool:
            cgivens = [
                (name_toks[j][1] if name_toks[j][0] == "mohammad" and len(name_toks[j]) >= 3 else name_toks[j][0])
                for j in cand_members if name_toks[j]
            ]
            if not any(tokens_match_phonetic(ug, cg, allow_fuzzy=True) for cg in cgivens):
                return False
            crels = [profiles[j].relative_name for j in cand_members if profiles[j].relative_name]
            return any(full_names_match(ur_rel, cr_rel, require_both_parts=True) for ur_rel in urels for cr_rel in crels)

        matched_roots = [r for r, ms in clusters.items() if r != ur and _given_and_rel_match(ms)]
        anchored_matches = [r for r in matched_roots if r in anchored_set]
        if len(anchored_matches) == 1 and len(matched_roots) == 1:
            ar = anchored_matches[0]
            if _clusters_compatible(um, clusters[ar], profiles, name_toks, check_names=True, veto_counts=veto_counts):
                union(ur, ar, reason_code="TIER4B_UNIQUE_GIVEN_RELATIVE")

    # Optional diagnostics: populate opaque zero-PHI cluster reasons & borderline HITL review queue
    if diagnostics is not None:
        for root, rmap in sorted(cluster_reason_map.items()):
            diagnostics.cluster_reasons[f"cluster_{root}"] = dict(rmap)
        seen_pairs: set[tuple[int, int]] = set()
        blk_to_roots, root_to_blks = _build_name_blocks()
        candidate_pairs: list[tuple[int, int]] = []
        for r1 in sorted(root_to_blks):
            if r1 not in clusters:
                continue
            pool: set[int] = set()
            for bk in root_to_blks[r1]:
                pool.update(blk_to_roots.get(bk, ()))
            for rx in sorted(pool):
                r2 = find(rx)
                if r2 > r1 and r2 in clusters:
                    for i in clusters[r1]:
                        for j in clusters[r2]:
                            a, b = (i, j) if i < j else (j, i)
                            if (a, b) not in seen_pairs:
                                seen_pairs.add((a, b))
                                candidate_pairs.append((a, b))
        for idxs in by_phone.values():
            for i_pos in range(len(idxs)):
                for j_pos in range(i_pos + 1, len(idxs)):
                    r1, r2 = find(idxs[i_pos]), find(idxs[j_pos])
                    if r1 != r2:
                        a, b = sorted((idxs[i_pos], idxs[j_pos]))
                        if (a, b) not in seen_pairs:
                            seen_pairs.add((a, b))
                            candidate_pairs.append((a, b))
        # Also include single-token given-name pairs blocked by phonetic given key
        given_to_roots: dict[str, set[int]] = {}
        single_token_roots: set[int] = set()
        for r, members in clusters.items():
            for i in members:
                ts = name_toks[i]
                if not ts:
                    continue
                if len(ts) == 1:
                    single_token_roots.add(r)
                gk = phonetic_key(ts[1] if ts[0] == "mohammad" and len(ts) >= 3 else ts[0])
                if gk:
                    given_to_roots.setdefault(gk, set()).add(r)
        for sr in sorted(single_token_roots):
            if sr not in clusters:
                continue
            s_gks = {
                phonetic_key(name_toks[i][0])
                for i in clusters[sr]
                if len(name_toks[i]) == 1 and phonetic_key(name_toks[i][0])
            }
            for gk in sorted(s_gks):
                for cr in sorted(given_to_roots.get(gk, ())):
                    if cr == sr or cr not in clusters:
                        continue
                    for i in clusters[sr]:
                        for j in clusters[cr]:
                            a, b = (i, j) if i < j else (j, i)
                            if (a, b) not in seen_pairs:
                                seen_pairs.add((a, b))
                                candidate_pairs.append((a, b))
        for a, b in sorted(candidate_pairs)[:5000]:
            if len(diagnostics.ambiguous_hitl_pairs) >= 500:
                break
            fs = compute_pair_match_score(profiles[a], profiles[b])
            if fs["decision"] == "HITL_REVIEW" and not fs["vetoes"]:
                diagnostics.ambiguous_hitl_pairs.append(
                    AmbiguousPair(
                        left_index=a,
                        right_index=b,
                        score=float(fs["score"]),
                        reasons=tuple(fs["reasons"]),
                        vetoes=tuple(fs["vetoes"]),
                        decision="HITL_REVIEW",
                    )
                )

    # Assign deterministic canonical anchors (keyed only by stable patient identifiers, never file paths)
    # Guarantee two distinct clusters NEVER collide onto the same anchor string (e.g. reused local MRN across hospitals)
    raw_anchors: dict[int, str] = {}
    anchor_counts: dict[str, int] = {}
    for root, members in sorted(clusters.items()):
        strong_tokens: list[str] = []
        for i in members:
            p = profiles[i]
            if p.aadhaar:
                strong_tokens.append(f"01_aadhaar:{_norm_id(p.aadhaar)}")
            if p.abha:
                strong_tokens.append(f"02_abha:{_norm_id(p.abha)}")
            if p.abha_addr:
                strong_tokens.append(f"02b_abha_addr:{_norm_id(p.abha_addr)}")
            if p.pan:
                strong_tokens.append(f"03_pan:{_norm_id(p.pan)}")
            if p.email:
                strong_tokens.append(f"04_email:{_norm_id(p.email)}")
            if p.insurance_id:
                strong_tokens.append(f"05_ins:{_norm_id(p.insurance_id)}")
            for m in sorted(p.mrns):
                strong_tokens.append(f"06_mrn:{_norm_id(m)}")
        cand_anchor = ""
        if strong_tokens:
            cand_anchor = min(strong_tokens)
        elif len(members) >= 2:
            soft_tokens: list[str] = []
            for i in members:
                p = profiles[i]
                if phones[i]:
                    soft_tokens.append(f"07_phone:{phones[i]}")
                if len(name_toks[i]) >= 2:
                    soft_tokens.append(f"08_name:{' '.join(name_toks[i])}:{p.sex}:{p.birth_year or ''}")
            if soft_tokens:
                cand_anchor = min(soft_tokens)
        if cand_anchor:
            raw_anchors[root] = cand_anchor
            anchor_counts[cand_anchor] = anchor_counts.get(cand_anchor, 0) + 1

    anchors: dict[int, str] = {}
    used_final: set[str] = set()
    for root, cand in sorted(raw_anchors.items()):
        if anchor_counts[cand] == 1:
            anchors[root] = cand
            used_final.add(cand)
        else:
            members = clusters[root]
            sigs = sorted(
                f"{' '.join(name_toks[i])}:{profiles[i].sex}:{profiles[i].birth_year or ''}:{profiles[i].hospital}"
                for i in members
            )
            disamb = f"{cand}|div:{sigs[0]}"
            idx_c = 1
            while disamb in used_final:
                disamb = f"{cand}|div:{sigs[0]}#{idx_c}"
                idx_c += 1
            anchors[root] = disamb
            used_final.add(disamb)

    out: dict[tuple[str, str], str] = {}
    for i, prof in enumerate(profiles):
        if prof.is_non_patient:
            continue
        r = find(i)
        if r in anchors:
            out[(prof.file_rel, prof.loc)] = anchors[r]
    return out


def build_clusters_with_diagnostics(
    profiles: list[RecordProfile],
) -> tuple[dict[tuple[str, str], str], LinkageDiagnostics]:
    """Convenience wrapper returning both canonical clusters and zero-PHI LinkageDiagnostics."""
    diag = LinkageDiagnostics()
    anchor_map = build_strong_clusters(profiles, diagnostics=diag)
    return anchor_map, diag
