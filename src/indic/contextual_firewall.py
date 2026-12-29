"""Offline Local Contextual Privacy Firewall & DIRI (Demographic Indirect Re-Identification) Engine.

Computes empirical population uniqueness (`1 in N`) for indirect quasi-identifier combinations
in clinical narratives (rare public office / occupation, unusual multi-birth / disaster / media
event, tiny-village + rare-rank combinations) and surgically abstracts ONLY the identifying
contextual phrase while preserving 100% of clinical facts (diagnoses, ICD-10, labs, dosages).
"""
from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Fallback population ONLY when no known Indian district appears in text and caller omits district_population
_DEFAULT_DISTRICT_POP = 1_500_000
_CENSUS_DATA_PATH = Path(__file__).resolve().parent / "data" / "india_districts_census.json"
_CENSUS_LOCK = threading.RLock()
_CENSUS_CACHE: dict[str, Any] | None = None
_DISTRICT_INDEX_CACHE: dict[str, Any] | None = None

_SHORT_AMBIGUOUS_DISTRICTS = frozenset({
    "leh", "diu", "una", "mau", "mon", "gaya", "dhar", "kota", "puri", "tonk",
    "mandi", "beed", "sagar", "anand", "vaishali", "banka", "kullu", "moga",
    "guna", "damoh", "durg", "pali", "dewas",
})
_PERSON_NAME_DISTRICTS = frozenset({"sagar", "vaishali", "anand"})
_WEEKDAY_MON_RE = re.compile(
    r"^(?:\s*,?\s*(?:\d{1,2}\b|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|am\b|pm\b)|\s*:)",
    re.IGNORECASE,
)
_HONORIFIC_PREFIX_RE = re.compile(
    r"(?i)(?:\b(?:patient|pt\.?|mr\.?|mrs\.?|ms\.?|dr\.?|name|son of|daughter of|wife of)\s*:?\s*)$"
)
_DISTRICT_LOCAL_CTX_RE = re.compile(r"(?i)(?:dist(?:rict)?\.?|taluk|जिला|ज़िला|ಜಿಲ್ಲೆ|ತಾಲೂಕು)")


def load_district_census() -> dict[str, Any]:
    """Lazily load offline Indian districts Census 2011 reference dataset (zero startup cost)."""
    global _CENSUS_CACHE
    if _CENSUS_CACHE is not None:
        return _CENSUS_CACHE
    with _CENSUS_LOCK:
        if _CENSUS_CACHE is not None:
            return _CENSUS_CACHE
        if _CENSUS_DATA_PATH.is_file():
            _CENSUS_CACHE = json.loads(_CENSUS_DATA_PATH.read_text(encoding="utf-8"))
        else:
            _CENSUS_CACHE = {"meta": {}, "states": {}, "districts": [], "aliases": {}}
        return _CENSUS_CACHE


def _get_district_index() -> dict[str, Any]:
    """Build cached lookup structures and compiled matchers lazily from india_districts_census.json."""
    global _DISTRICT_INDEX_CACHE
    if _DISTRICT_INDEX_CACHE is not None:
        return _DISTRICT_INDEX_CACHE
    with _CENSUS_LOCK:
        if _DISTRICT_INDEX_CACHE is not None:
            return _DISTRICT_INDEX_CACHE
        data = load_district_census()
        states: dict[str, str] = data.get("states") or {}
        by_canonical: dict[str, list[dict[str, Any]]] = {}
        for row in data.get("districts") or []:
            d_name = str(row["d"])
            s_code = str(row["s"])
            pop = int(row["p"])
            entry = {
                "district": d_name,
                "state_code": s_code,
                "state": states.get(s_code, s_code),
                "population": pop,
            }
            by_canonical.setdefault(d_name.casefold(), []).append(entry)

        # Conservative default for duplicate district names across states: smallest pop unless state named
        for entries in by_canonical.values():
            entries.sort(key=lambda e: e["population"])

        term_to_canonicals: dict[str, list[str]] = {}
        for ck in by_canonical:
            term_to_canonicals.setdefault(ck, []).append(ck)
        for alias, target in (data.get("aliases") or {}).items():
            a_cf = str(alias).casefold()
            t_cf = str(target).casefold()
            if t_cf in by_canonical:
                bucket = term_to_canonicals.setdefault(a_cf, [])
                if t_cf not in bucket:
                    bucket.append(t_cf)

        # Build fast word-boundary regexes split into ASCII vs Indic scripts (longest first)
        ascii_terms = sorted((t for t in term_to_canonicals if t.isascii()), key=len, reverse=True)
        indic_terms = sorted((t for t in term_to_canonicals if not t.isascii()), key=len, reverse=True)
        ascii_re = (
            re.compile(r"(?i)(?<![A-Za-z])(?:" + "|".join(re.escape(t) for t in ascii_terms) + r")(?![A-Za-z])")
            if ascii_terms
            else None
        )
        indic_re = (
            re.compile("|".join(re.escape(t) for t in indic_terms))
            if indic_terms
            else None
        )
        state_patterns = [
            (code, re.compile(r"(?i)(?<![A-Za-z])" + re.escape(sname) + r"(?![A-Za-z])"))
            for code, sname in states.items()
            if len(sname) >= 4
        ]
        _DISTRICT_INDEX_CACHE = {
            "by_canonical": by_canonical,
            "term_to_canonicals": term_to_canonicals,
            "ascii_re": ascii_re,
            "indic_re": indic_re,
            "state_patterns": state_patterns,
        }
        return _DISTRICT_INDEX_CACHE


def _is_ambiguous_false_match(text: str, start: int, end: int, raw: str, state_patterns: list[tuple[str, re.Pattern[str]]]) -> bool:
    raw_cf = raw.casefold()
    if raw_cf not in _SHORT_AMBIGUOUS_DISTRICTS:
        return False
    nearby = text[max(0, start - 32) : min(len(text), end + 32)]
    has_geo_ctx = bool(_DISTRICT_LOCAL_CTX_RE.search(nearby)) or any(spat.search(nearby) for _code, spat in state_patterns)
    if has_geo_ctx:
        return False
    # Guard lowercase matches (e.g. Hinglish verb "gaya", generic nouns like "dhar"/"kota")
    if raw == raw.lower():
        return True
    # Guard weekday abbreviation "Mon 12 May", "Mon,", "Mon:"
    if raw_cf == "mon" and _WEEKDAY_MON_RE.match(text[end : end + 16]):
        return True
    # Guard common first names immediately preceded by honorific/patient labels ("Patient Sagar")
    if raw_cf in _PERSON_NAME_DISTRICTS and _HONORIFIC_PREFIX_RE.search(text[max(0, start - 20) : start]):
        return True
    return False


def lookup_district_population(text_or_name: str) -> dict[str, Any] | None:
    """Resolve an Indian district name/alias/EN/HI/KN mention to its Census reference population."""
    if not text_or_name:
        return None
    idx = _get_district_index()
    by_canonical: dict[str, list[dict[str, Any]]] = idx["by_canonical"]
    term_to_canonicals: dict[str, list[str]] = idx["term_to_canonicals"]

    def _pick_entry(canonical_keys: list[str], context: str, matched_raw: str) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for ck in canonical_keys:
            for cand in by_canonical.get(ck, []):
                pair = (cand["district"], cand["state_code"])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    candidates.append(cand)
        candidates.sort(key=lambda e: e["population"])
        chosen = candidates[0]
        if len(candidates) > 1:
            for code, spat in idx["state_patterns"]:
                if spat.search(context):
                    for cand in candidates:
                        if cand["state_code"] == code:
                            chosen = cand
                            break
        return {
            "district": chosen["district"],
            "state": chosen["state"],
            "state_code": chosen["state_code"],
            "population": chosen["population"],
            "matched_term": matched_raw,
        }

    # Fast exact lookup first (handles direct calls like lookup_district_population("Mysore"))
    exact_cf = text_or_name.strip().casefold()
    if exact_cf in term_to_canonicals:
        return _pick_entry(term_to_canonicals[exact_cf], text_or_name, text_or_name.strip())

    # Scan narrative text for Indic district aliases/names first, then ASCII (longest match wins)
    indic_re = idx["indic_re"]
    if indic_re is not None:
        m = indic_re.search(text_or_name)
        if m:
            raw = m.group(0)
            keys = term_to_canonicals.get(raw.casefold())
            if keys:
                return _pick_entry(keys, text_or_name, raw)

    ascii_re = idx["ascii_re"]
    if ascii_re is not None:
        for m in ascii_re.finditer(text_or_name):
            raw = m.group(0)
            if _is_ambiguous_false_match(text_or_name, m.start(), m.end(), raw, idx["state_patterns"]):
                continue
            keys = term_to_canonicals.get(raw.casefold())
            if keys:
                return _pick_entry(keys, text_or_name, raw)
    return None


# PLFS / NCO-informed rare occupation & contextual quasi-identifier prevalence p(feature | district)
# (Never matches common clinical roles like doctor, nurse, ASHA, pharmacist, physician, surgeon.)
_RARE_CONTEXT_RULES: list[tuple[str, re.Pattern[str], float, str]] = [
    (
        "rare_public_office",
        re.compile(
            r"(?i)\b(?:retired\s+|former\s+|sitting\s+|acting\s+|ex-?)?"
            r"(?:IAS|IPS|IFS|IRS|MLA|MP|MLC|DGP|DIG|IGP|DSP|SSP|"
            r"governor|ambassador|diplomat|lokayukta|attorney\s+general|solicitor\s+general|"
            r"district\s+collector|district\s+magistrate|district\s+judge|sessions\s+judge|"
            r"superintendent\s+of\s+police|chief\s+justice|supreme\s+court\s+judge|"
            r"high\s+court\s+judge|civil\s+judge|magistrate|"
            r"mayor|municipal\s+commissioner|village\s+sarpanch|gram\s+pradhan|"
            r"tehsildar|block\s+development\s+officer)\b"
        ),
        1.0 / 250_000.0,
        "[PUBLIC_OFFICE_ROLE]",
    ),
    (
        "rare_public_office_indic",
        re.compile(
            r"(?:जिलाधिकारी|कलेक्टर|सरपंच|ग्राम\s+प्रधान|विधायक|सांसद|राज्यपाल|राजदूत|"
            r"न्यायाधीश|मुख्य\s+न्यायाधीश|मजिस्ट्रेट|तहसीलदार|पुलिस\s+अधीक्षक|महापौर|"
            r"लोकायुक्त|आईएएस|आईपीएस|आईएफएस|"
            r"ಜಿಲ್ಲಾಧಿಕಾರಿ|ಶಾಸಕರು|ಸಂಸದರು|ರಾಜ್ಯಪಾಲರು|ರಾಯಭಾರಿ|ನ್ಯಾಯಾಧೀಶರು|"
            r"ಮುಖ್ಯ\s+ನ್ಯಾಯಾಧೀಶರು|ಗ್ರಾಮ\s+ಪಂಚಾಯತ್\s+ಅಧ್ಯಕ್ಷ|ತಹಶೀಲ್ದಾರ್|ಮೇಯರ್|"
            r"ಲೋಕಾಯುಕ್ತ|ಐಎಎಸ್|ಐಪಿಎಸ್|ಪೊಲೀಸ್\s+ಅಧೀಕ್ಷಕ)"
        ),
        1.0 / 250_000.0,
        "[PUBLIC_OFFICE_ROLE]",
    ),
    (
        "rare_nco_defense_aviation_science",
        re.compile(
            r"(?i)\b(?:fighter\s+pilot|test\s+pilot|wing\s+commander|air\s+marshal|"
            r"air\s+commodore|group\s+captain|rear\s+admiral|vice\s+admiral|admiral|"
            r"major\s+general|lieutenant\s+general|brigadier|astronaut|"
            r"ISRO\s+scientist|chief\s+scientist|nobel\s+laureate)\b|"
            r"(?:लड़ाकू\s+विमान\s+पायलट|अंतरिक्ष\s+यात्री|इसरो\s+वैज्ञानिक|"
            r"ಯುದ್ಧ\s+ವಿಮಾನ\s+ಪೈಲಟ್|ಗಗನಯಾತ್ರಿ|ಇಸ್ರೋ\s+ವಿಜ್ಞಾನಿ)"
        ),
        1.0 / 500_000.0,
        "[RARE_OCCUPATION_ROLE]",
    ),
    (
        "rare_sports_arts_awardee",
        re.compile(
            r"(?i)\b(?:olympian|olympic\s+medalist|paralympian|arjuna\s+awardee|"
            r"khel\s+ratna|padma\s+(?:shri|bhushan|vibhushan)(?:\s+awardee)?|"
            r"bharat\s+ratna|national\s+award\s+winner|chief\s+editor|"
            r"film\s+director|playback\s+singer)\b|"
            r"(?:ओलंपियन|ओलंपिक\s+पदक\s+विजेता|पद्म\s+श्री|पद्म\s+भूषण|पद्म\s+विभूषण|अर्जुन\s+पुरस्कार|"
            r"ಒಲಿಂಪಿಯನ್|ಒಲಿಂಪಿಕ್\s+ಪದಕ\s+ವಿಜೇತ|ಪದ್ಮಶ್ರೀ|ಪದ್ಮಭೂಷಣ|ಪದ್ಮವಿಭೂಷಣ|ಅರ್ಜುನ\s+ಪ್ರಶಸ್ತಿ)"
        ),
        1.0 / 750_000.0,
        "[RARE_PUBLIC_RECOGNITION]",
    ),
    (
        "unique_specialist_in_locality",
        re.compile(
            r"(?i)\b(?:the\s+)?(?:only|sole|lone|first|first\s+female|youngest)\s+"
            r"(?:[A-Za-z-]+\s+){1,4}in\s+(?:the\s+)?"
            r"(?:district|town|taluk|city|village|state|region|[A-Z][a-z]+(?:\s+district)?)\b"
        ),
        1.0 / 1_000_000.0,
        "[UNIQUE_LOCAL_ROLE]",
    ),
    (
        "rare_institutional_head",
        re.compile(
            r"(?i)\b(?:vice[- ]chancellor|chancellor|principal|dean|headmaster|"
            r"station\s+house\s+officer|ceo|founder|managing\s+director|chairman)\s+of\s+"
            r"[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,4}|"
            r"\b(?:retired\s+|former\s+|sitting\s+)?(?:vice[- ]chancellor|chancellor)\b|"
            r"(?:कुलपति|उपकुलपति|ಕುಲಪತಿ)"
        ),
        1.0 / 350_000.0,
        "[INSTITUTIONAL_LEADERSHIP]",
    ),
    (
        "rare_media_or_event_context",
        re.compile(
            r"(?i)\b(?:quadruplet|quintuplet|conjoined\s+twin[s]?|sole\s+survivor\s+of|"
            r"bus\s+accident\s+on\s+NH-?\d+|train\s+derailment\s+near\s+[A-Z][a-z]+|"
            r"plane\s+crash\s+near\s+[A-Z][a-z]+|kumbh\s+mela\s+stampede|"
            r"dasara\s+procession\s+(?:injury|participant|accident)|"
            r"flood\s+survivor\s+from\s+[A-Z][a-z]+)\b"
        ),
        1.0 / 800_000.0,
        "[RARE_PUBLIC_EVENT]",
    ),
    (
        "rare_indic_event_festival_pediatric",
        re.compile(
            r"(?:रेल\s+दुर्घटना|विमान\s+दुर्घटना|बस\s+दुर्घटना|कुंभ\s+मेला\s+(?:भगदड़|हादसा)|"
            r"दशहरा\s+जुलूस\s+(?:हादसा|घायल)|बाढ़\s+पीड़ित|चार\s+बच्चे\s+एक\s+साथ|संयुक्त\s+जुड़वाँ|"
            r"ರೈಲು\s+ಅಪಘಾತ|ವಿಮಾನ\s+ಅಪಘಾತ|ಬಸ್\s+ಅಪಘಾತ|ದಸರಾ\s+ಮೆರವಣಿಗೆ\s+(?:ಅಪಘಾತ|ಗಾಯ)|"
            r"ಪ್ರವಾಹ\s+ಸಂತ್ರಸ್ತ|ಕಂಬಳ\s+(?:ಅಪಘಾತ|ಸ್ಪರ್ಧಿ)|ತ್ರಿವಳಿ\s+ಮಕ್ಕಳು|ನಾಲ್ಕು\s+ಮಕ್ಕಳು|ಸಂಯುಕ್ತ\s+ಅವಳಿ)"
        ),
        1.0 / 700_000.0,
        "[RARE_PUBLIC_EVENT]",
    ),
    (
        "extreme_age_outlier",
        re.compile(
            r"(?i)(?:\b(?:10[0-9]|11[0-9])\s*(?:-\s*year\s*-\s*old|years?\s+old|yrs?\s+old|y/o)\b|"
            r"\b(?:10[0-9]|11[0-9])\s*(?:वर्षीय|वर्ष|साल|ವರ್ಷ(?:ದ|ಗಳ)?|ವಯಸ್ಸಿನ)|"
            r"\bcentenarian\b|"
            r"(?:१०[०-९]|११[०-९])\s*(?:वर्षीय|वर्ष|साल)|शतायु|सौ\s+वर्ष\s+से\s+अधिक|"
            r"(?:೧೦[೦-೯]|೧೧[೦-೯])\s*(?:ವರ್ಷ(?:ದ|ಗಳ)?|ವಯಸ್ಸಿನ)|ಶತಾಯುಷಿ|ನೂರು\s+ವರ್ಷ)"
        ),
        1.0 / 80_000.0,
        "90+ years old",
    ),
]

# Contextual demographic amplifiers already in text (age/sex/district mention)
_DISTRICT_CUE_RE = re.compile(r"(?i)\b(?:dist(?:rict)?\.?|taluk|जिला|ज़िला|ಜಿಲ್ಲೆ|ತಾಲೂಕು)\b")
_SEX_CUE_RE = re.compile(r"(?i)\b(?:male|female|man|woman|पुरुष|महिला|ಪುರುಷ|ಮಹಿಳೆ)\b")


@dataclass
class ContextualMatch:
    rule: str
    matched_text: str
    replacement: str
    estimated_prevalence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "replacement": self.replacement,
            "estimated_prevalence": self.estimated_prevalence,
            "char_length": len(self.matched_text),
        }


@dataclass
class DIRIResult:
    sanitized_text: str
    uniqueness_1_in_n_before: int
    uniqueness_1_in_n_after: int
    diri_risk_before: float
    diri_risk_after: float
    abstracted_count: int
    abstractions: list[ContextualMatch] = field(default_factory=list)
    resolved_district: str | None = None
    district_population_used: int = _DEFAULT_DISTRICT_POP
    clinical_safety_gate: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sanitized_text": self.sanitized_text,
            "uniqueness_1_in_n_before": self.uniqueness_1_in_n_before,
            "uniqueness_1_in_n_after": self.uniqueness_1_in_n_after,
            "diri_risk_before": round(self.diri_risk_before, 4),
            "diri_risk_after": round(self.diri_risk_after, 4),
            "abstracted_count": self.abstracted_count,
            "abstractions": [a.to_dict() for a in self.abstractions],
            "resolved_district": self.resolved_district,
            "district_population_used": self.district_population_used,
        }
        if self.clinical_safety_gate is not None:
            out["clinical_safety_gate"] = self.clinical_safety_gate
        return out


def compute_diri_uniqueness(
    text: str,
    district_population: int | None = None,
    singling_out_threshold_n: int = 50_000,
    *,
    verify_clinical_safety: bool = False,
) -> DIRIResult:
    """Compute DIRI indirect-PII uniqueness (`1 in N`) and surgically abstract rare contextual phrases.

    When `district_population` is omitted (None), resolves the district dynamically from
    `src/indic/data/india_districts_census.json` (Census 2011 reference). Falls back to
    `_DEFAULT_DISTRICT_POP` only when no known Indian district appears in `text`.
    """
    matched_district = lookup_district_population(text) if text else None
    resolved_name = matched_district["district"] if matched_district else None
    if district_population is not None:
        eff_pop = max(1, int(district_population))
    elif matched_district is not None:
        eff_pop = max(1, int(matched_district["population"]))
    else:
        eff_pop = _DEFAULT_DISTRICT_POP

    if not text:
        return DIRIResult(
            sanitized_text=text,
            uniqueness_1_in_n_before=1,
            uniqueness_1_in_n_after=1,
            diri_risk_before=0.0,
            diri_risk_after=0.0,
            abstracted_count=0,
            resolved_district=resolved_name,
            district_population_used=eff_pop,
        )

    joint_prob_before = 1.0
    if _SEX_CUE_RE.search(text):
        joint_prob_before *= 0.5
    if matched_district is not None or _DISTRICT_CUE_RE.search(text):
        joint_prob_before *= 0.12

    baseline_prob = joint_prob_before
    matches: list[tuple[int, int, ContextualMatch]] = []

    for rule_name, pat, prev, repl in _RARE_CONTEXT_RULES:
        for m in pat.finditer(text):
            joint_prob_before *= prev
            matches.append(
                (
                    m.start(),
                    m.end(),
                    ContextualMatch(
                        rule=rule_name,
                        matched_text=m.group(0),
                        replacement=repl,
                        estimated_prevalence=prev,
                    ),
                )
            )

    n_before = max(1, int(round(1.0 / max(joint_prob_before, 1e-12))))
    expected_peers_before = max(1e-9, eff_pop * joint_prob_before)
    diri_risk_before = float(1.0 / (1.0 + expected_peers_before)) if matches else min(0.05, 1.0 / max(1.0, expected_peers_before))

    sanitized = text
    applied: list[ContextualMatch] = []
    if matches and (n_before >= singling_out_threshold_n or diri_risk_before >= 0.15):
        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        chosen: list[tuple[int, int, ContextualMatch]] = []
        last_end = -1
        for st, en, cm in matches:
            if st < last_end:
                continue
            chosen.append((st, en, cm))
            last_end = en

        buf = text
        for st, en, cm in sorted(chosen, key=lambda x: x[0], reverse=True):
            buf = buf[:st] + cm.replacement + buf[en:]
            applied.append(cm)
        applied.reverse()
        sanitized = buf
        joint_prob_after = baseline_prob * math.pow(0.25, min(1, len(applied)))
    else:
        joint_prob_after = joint_prob_before

    n_after = max(1, int(round(1.0 / max(joint_prob_after, 1e-12))))
    expected_peers_after = max(1e-9, eff_pop * joint_prob_after)
    diri_risk_after = float(1.0 / (1.0 + expected_peers_after))

    safety_verdict: dict[str, Any] | None = None
    if verify_clinical_safety:
        from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

        safety_verdict = verify_clinical_safety_invariants(
            text,
            sanitized,
            source_transform="contextual_firewall_diri",
        )

    return DIRIResult(
        sanitized_text=sanitized,
        uniqueness_1_in_n_before=n_before,
        uniqueness_1_in_n_after=n_after,
        diri_risk_before=diri_risk_before,
        diri_risk_after=diri_risk_after,
        abstracted_count=len(applied),
        abstractions=applied,
        resolved_district=resolved_name,
        district_population_used=eff_pop,
        clinical_safety_gate=safety_verdict,
    )


def compute_narrative_surprisal(
    text: str,
    district_population: int | None = None,
    surprisal_bits_threshold: float = 15.0,
) -> dict[str, Any]:
    """Compute information-theoretic surprisal I = -log2(P) (bits) for free-text narrative combinations (A11)."""
    matched_district = lookup_district_population(text) if text else None
    resolved_name = matched_district["district"] if matched_district else None
    if district_population is not None:
        eff_pop = max(2, int(district_population))
    elif matched_district is not None:
        eff_pop = max(2, int(matched_district["population"]))
    else:
        eff_pop = _DEFAULT_DISTRICT_POP

    if not text:
        return {
            "surprisal_bits_before": 0.0,
            "surprisal_bits_after": 0.0,
            "surprisal_reduction_bits": 0.0,
            "population_entropy_bits": round(math.log2(eff_pop), 3),
            "threshold_bits": surprisal_bits_threshold,
            "high_surprisal_flagged": False,
            "defended_below_threshold": True,
            "abstracted_count": 0,
            "feature_bits": [],
            "sanitized_text": text,
            "resolved_district": resolved_name,
            "district_population_used": eff_pop,
        }

    feature_bits: list[dict[str, Any]] = []
    baseline_prob = 1.0
    if _SEX_CUE_RE.search(text):
        baseline_prob *= 0.5
        feature_bits.append({"feature": "sex_cue", "prevalence": 0.5, "surprisal_bits": round(-math.log2(0.5), 3)})
    if matched_district is not None or _DISTRICT_CUE_RE.search(text):
        baseline_prob *= 0.12
        feature_bits.append({"feature": "district_cue", "prevalence": 0.12, "surprisal_bits": round(-math.log2(0.12), 3)})

    raw_spans: list[tuple[int, int, str, float]] = []
    for rule_name, pat, prev, _repl in _RARE_CONTEXT_RULES:
        for m in pat.finditer(text):
            raw_spans.append((m.start(), m.end(), rule_name, prev))
    raw_spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    dedup_spans: list[tuple[int, int, str, float]] = []
    last_end = -1
    for st, en, rname, prev in raw_spans:
        if st < last_end:
            continue
        dedup_spans.append((st, en, rname, prev))
        last_end = en

    for _st, _en, rule_name, prev in dedup_spans:
        feature_bits.append(
            {
                "feature": rule_name,
                "prevalence": prev,
                "surprisal_bits": round(-math.log2(max(prev, 1e-12)), 3),
            }
        )

    bits_before = sum(f["surprisal_bits"] for f in feature_bits)
    pop_entropy = math.log2(eff_pop)
    flagged = bits_before >= surprisal_bits_threshold

    thresh_n = max(2, int(round(math.pow(2.0, min(40.0, max(1.0, surprisal_bits_threshold))))))
    diri = compute_diri_uniqueness(
        text,
        district_population=eff_pop,
        singling_out_threshold_n=thresh_n,
    )
    if diri.abstracted_count > 0:
        joint_prob_after = baseline_prob * 0.25
        bits_after = -math.log2(max(joint_prob_after, 1e-12))
    else:
        bits_after = bits_before

    return {
        "surprisal_bits_before": round(bits_before, 3),
        "surprisal_bits_after": round(bits_after, 3),
        "surprisal_reduction_bits": round(max(0.0, bits_before - bits_after), 3),
        "population_entropy_bits": round(pop_entropy, 3),
        "threshold_bits": surprisal_bits_threshold,
        "high_surprisal_flagged": bool(flagged),
        "defended_below_threshold": bool(bits_after < surprisal_bits_threshold),
        "abstracted_count": diri.abstracted_count,
        "feature_bits": feature_bits,
        "sanitized_text": diri.sanitized_text,
        "resolved_district": resolved_name,
        "district_population_used": eff_pop,
    }


_LAB_VAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("HbA1c", re.compile(r"(?i)\bhba1c\s*[:=]?\s*(\d+(?:\.\d+)?\s*%)")),
    ("Platelet", re.compile(r"(?i)\bplatelet[s]?\s*[:=]?\s*(\d{3,6}(?:\s*/uL|\s*k/uL)?)")),
    ("K+", re.compile(r"(?i)(?<![A-Za-z])(?:K\+|potassium)\s*[:=\-]?\s*(\d+(?:\.\d+)?)")),
    ("Na+", re.compile(r"(?i)(?<![A-Za-z])(?:Na\+|sodium)\s*[:=\-]?\s*(\d+(?:\.\d+)?)")),
    ("BP", re.compile(r"(?i)\bbp\s*[:=]?\s*(\d{2,3}/\d{2,3}(?:\s*mmHg)?)")),
    ("SpO2", re.compile(r"(?i)\bspo2\s*[:=]?\s*(\d{2,3}\s*%)")),
    ("Creatinine", re.compile(r"(?i)\bcreatinine\s*[:=]?\s*(\d+(?:\.\d+)?(?:\s*mg/dL)?)")),
    ("Hemoglobin", re.compile(r"(?i)\b(?:hemoglobin|hb)\s*[:=]?\s*(\d+(?:\.\d+)?(?:\s*g/dL)?)")),
    ("INR", re.compile(r"(?i)\binr\s*[:=]?\s*(\d+(?:\.\d+)?)")),
    ("Lactate", re.compile(r"(?i)\blactate\s*[:=]?\s*(\d+(?:\.\d+)?)")),
    ("Troponin", re.compile(r"(?i)\btroponin(?:-[IT])?\s*[:=]?\s*(\d+(?:\.\d+)?)")),
    ("eGFR", re.compile(r"(?i)\begfr\s*[:=]?\s*(\d+(?:\.\d+)?)")),
    ("WBC", re.compile(r"(?i)\bwbc\s*[:=]?\s*(\d{3,6}(?:\s*/uL)?)")),
    ("CRP", re.compile(r"(?i)\bcrp\s*[:=]?\s*(\d+(?:\.\d+)?(?:\s*mg/L)?)")),
    ("Bilirubin", re.compile(r"(?i)\bbilirubin\s*[:=]?\s*(\d+(?:\.\d+)?(?:\s*mg/dL)?)")),
    ("Glucose", re.compile(r"(?i)\b(?:glucose|fbs|rbs)\s*[:=]?\s*(\d+(?:\.\d+)?(?:\s*mg/dL)?)")),
    ("Temp", re.compile(r"(?i)\btemp(?:erature)?\s*[:=]?\s*(\d{2,3}(?:\.\d+)?\s*(?:°?[FC]))")),
    ("Pulse", re.compile(r"(?i)\b(?:pulse|hr)\s*[:=]?\s*(\d{2,3}(?:\s*bpm)?)")),
    ("RR", re.compile(r"(?i)\brr\s*[:=]?\s*(\d{1,2}(?:\s*/min)?)")),
]

_MED_REGIMEN_RE = re.compile(
    r"(?i)\b(?:tab(?:let)?\.?|cap(?:sule)?\.?|inj(?:ection)?\.?|syp\.?|syrup|iv)\s+"
    r"([A-Za-z][A-Za-z0-9-]{2,28})"
    r"(?:\s+(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|units?))"
    r"(?:\s+(OD|BD|TDS|QID|HS|PRN|STAT|SOS|daily|twice\s+daily))?)?"
)


_ALLERGY_CLAUSE_RE = re.compile(
    r"(?i)(?:"
    r"\bno\s+known\s+(?:drug\s+)?allerg(?:y|ies)\b|\bnkda\b|\bnka\b|"
    r"\b(?:no|not|denies|denied|without|negative\s+for)\s+(?:any\s+|known\s+|history\s+of\s+)?[A-Za-z0-9-]+\s+allerg(?:y|ies|ic)\b|"
    r"\b(?:allergic\s+to|allergy\s+to|history\s+of\s+allergy\s+to)\s+[A-Za-z0-9-]+(?:\s+[A-Za-z0-9-]+){0,2}|"
    r"\b(?:known|severe|mild|documented)\s+[A-Za-z0-9-]+\s+allerg(?:y|ies)\b|"
    r"\banaphylax(?:is|tic)\b|"
    r"[^\n.;!?।]*(?:एलर्जी|एनाफिलेक्सिस|ಅಲರ್ಜಿ|ಅನಾಫಿಲ್ಯಾಕ್ಸಿಸ್)[^\n.;!?।]*"
    r")"
)
_CLAUSE_SPLIT_RE = re.compile(r"[\n\r.;!?।]+")
_PANIC_LAB_DISPLAY_MAP: dict[str, str] = {
    "potassium_k": "K+",
    "sodium_na": "Na+",
    "hemoglobin_hb": "Hb",
    "platelet": "Platelet",
    "glucose": "Glucose",
    "creatinine": "Creatinine",
    "inr": "INR",
    "lactate": "Lactate",
    "troponin": "Troponin",
    "spo2": "SpO2",
}


def canonicalize_clinical_stylometry(
    text: str,
    psn: str,
    *,
    verify_safety: bool = False,
) -> str:
    """Neutralize clinician writing-style fingerprints (A9) into a uniform ontology-canonical summary.

    Strips author-specific greetings, punctuation bursts, formatting quirks, abbreviations, and
    signature blocks while preserving 100% of normalized clinical conditions, numeric lab/vital
    readings, and medication regimens (including dosages and non-ontology drugs).
    When `verify_safety=True`, runs `verify_clinical_safety_invariants` lazily and retains any
    dropped allergy/dose/panic-lab clauses so clinical safety invariants never regress.
    """
    from src.clinical_ai.ontology import DRUG_RXNORM_ONTOLOGY, normalize_clinical_concepts

    ont = normalize_clinical_concepts(text)
    conds = sorted({f"{c['display']} ({c['icd10']})" for c in ont["conditions"]})

    # Capture structured medication regimens with dosages (ontology + non-ontology drugs)
    med_entries: dict[str, str] = {}
    for m in _MED_REGIMEN_RE.finditer(text):
        drug_raw = m.group(1).strip()
        drug_key = drug_raw.casefold()
        dose = re.sub(r"\s+", " ", m.group(2).strip()) if m.group(2) else ""
        freq = m.group(3).strip().upper() if m.group(3) else ""
        rx_meta = DRUG_RXNORM_ONTOLOGY.get(drug_key)
        base_name = f"{rx_meta['display']} [RxNorm:{rx_meta['rxnorm']}]" if rx_meta else drug_raw.capitalize()
        regimen = " ".join(p for p in (base_name, dose, freq) if p)
        med_entries[drug_key] = regimen
    for m in ont["medications"]:
        matched_key = next((k for k, v in DRUG_RXNORM_ONTOLOGY.items() if v["rxnorm"] == m["rxnorm"]), m["display"].casefold())
        if matched_key not in med_entries:
            med_entries[matched_key] = f"{m['display']} [RxNorm:{m['rxnorm']}]"
    meds = sorted(med_entries.values())

    # Capture exact numeric lab/vital readings first, then append any remaining LOINC-only mentions
    labs: list[str] = []
    seen_lab_names: set[str] = set()
    for label, pat in _LAB_VAL_PATTERNS:
        m = pat.search(text)
        if m:
            val_clean = re.sub(r"\s+", " ", m.group(1).strip())
            labs.append(f"{label}={val_clean}")
            seen_lab_names.add(label.casefold())
    for lb in ont["labs"]:
        disp_low = lb["display"].casefold()
        if not any(s in disp_low for s in seen_lab_names):
            labs.append(f"{lb['display']} [LOINC:{lb['loinc']}]")
    labs = sorted(set(labs))

    canonical = (
        f"RECORD_PSN: {psn} | "
        f"CONDITIONS: {', '.join(conds) if conds else 'NONE'} | "
        f"LABS: {', '.join(labs) if labs else 'NONE'} | "
        f"MEDICATIONS: {', '.join(meds) if meds else 'NONE'}"
    )

    if not verify_safety:
        return canonical

    from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

    gate = verify_clinical_safety_invariants(text, canonical, source_transform="stylometry")
    if gate.get("verdict") == "CLINICAL_SAFETY_PASS":
        return canonical

    preserved_extras: list[str] = []
    for viol in gate.get("violations") or []:
        code = str(viol.get("code") or "")
        if "ALLERGY" in code or "NEGATION" in code:
            for am in _ALLERGY_CLAUSE_RE.finditer(text):
                clause = re.sub(r"\s+", " ", am.group(0).strip(" \t.;!?।"))
                if clause and clause not in preserved_extras:
                    preserved_extras.append(clause)
            if code in ("NEGATION_MARKER_DROPPED", "NEGATION_SCOPE_SWAP"):
                for raw_cl in _CLAUSE_SPLIT_RE.split(text):
                    for sub_cl in raw_cl.split(","):
                        cl = sub_cl.strip()
                        if not cl:
                            continue
                        if re.search(r"(?i)\b(?:no|not|denies|denied|without|nil|never|negative\s+for)\b|नहीं|नही|बिना|ಇಲ್ಲ|ಇಲ್ಲದೆ", cl):
                            if re.search(r"(?i)\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|units?|tablets?|capsules?)\b", cl):
                                continue
                            if cl not in preserved_extras:
                                preserved_extras.append(cl)
        elif "DOSE" in code:
            dose_tok = str(viol.get("expected_dose") or "").strip()
            if dose_tok and dose_tok not in preserved_extras:
                preserved_extras.append(dose_tok)
        elif "PANIC_LAB" in code:
            analyte = str(viol.get("analyte") or "").strip()
            val_str = str(viol.get("expected_value") or "").strip()
            if analyte and val_str:
                disp = _PANIC_LAB_DISPLAY_MAP.get(analyte, analyte)
                item = f"{disp} {val_str}"
                if item not in preserved_extras:
                    preserved_extras.append(item)
    if preserved_extras:
        # Use sentence delimiter "." so empty-field "NONE" markers cannot leak negation polarity across clauses
        canonical = f"{canonical}. SAFETY_PRESERVED: {'. '.join(preserved_extras)}."
    return canonical


def canonicalize_clinical_stylometry_verified(text: str, psn: str) -> dict[str, Any]:
    """Canonicalize stylometry AND attach a signed ClinicalSafetyGate verification verdict."""
    from src.clinical_ai.safety_gate import verify_clinical_safety_invariants  # noqa: PLC0415

    canonical = canonicalize_clinical_stylometry(text, psn, verify_safety=True)
    gate = verify_clinical_safety_invariants(text, canonical, source_transform="stylometry")
    return {
        "canonical_text": canonical,
        "clinical_safety_gate": gate,
        "safe_to_release": bool(gate.get("safe_to_release")),
        "verdict": str(gate.get("verdict") or "HARD_HOLD"),
    }


def detect_neural_contextual_entities(text: str) -> list[dict[str, Any]]:
    """Run lazy-loaded offline INT8 ONNX Multilingual PII NER for unlabeled EN/HI/KN entity discovery."""
    from src.indic.ner_onnx import IndicNEREngine

    engine = IndicNEREngine()
    spans = engine.detect_spans(text, use_onnx=True)
    return [
        {
            "start": sp.start,
            "end": sp.end,
            "kind": sp.kind,
            "confidence": sp.confidence,
            "language": sp.language,
            "source": sp.source,
            "char_length": sp.end - sp.start,
        }
        for sp in spans
    ]
