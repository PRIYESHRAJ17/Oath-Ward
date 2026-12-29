"""Trilingual (English / Hindi+Hinglish / Kannada+Kanglish) language detection, date folding & cross-script linkage."""
from __future__ import annotations

from typing import Any

import regex as re

from src.linkage import RecordProfile, build_strong_clusters
from src.textnorm import fold_digits
from src.translit import full_names_match, has_devanagari, has_kannada, phonetic_key

_HINGLISH_CUES = frozenset({
    # Core identity / kinship / demographic cues (Hindi-Roman)
    "naam", "rogi", "mareez", "mariz", "umar", "aayu", "ling", "purush", "mahila", "stri",
    "pita", "mata", "pati", "patni", "beti", "bhai", "behen", "behenji", "dada",
    "dadi", "nana", "nani", "chacha", "chachi", "mami", "sahab", "saheb", "parivar",
    "parivaar", "bacha", "bachcha", "bachchi", "shishu", "vriddh", "bujurg", "buzurg",
    "garbhavati", "garbh", "prasav",
    # Location / address / administrative cues
    "gaon", "kasba", "shehar", "shahar", "jila", "zila", "tehsil", "thana", "pata",
    "mohalla", "gali", "makan", "aspatal", "chikitsalaya", "dawakhana",
    # Clinical symptoms / complaints / diagnoses
    "bukhar", "dard", "khansi", "jukaam", "jukam", "sardi", "ulti", "matli", "dast",
    "pechis", "chakkar", "kamzori", "thakan", "sujan", "khujli", "daane", "saans",
    "ghabrahat", "bechaini", "behoshi", "khoon", "rakt", "peshab", "pishaab", "kabz",
    "qabz", "piliya", "madhumeh", "bimar", "bimari", "takleef", "taklif", "dikkat",
    "pareshani", "seena", "chhati", "kamar", "haath", "ghutna", "jodon", "aankh",
    "kaan", "naak", "kaf", "balgam",
    # Medications / treatment / workflow cues
    "dawai", "dava", "goli", "khurak", "ilaj", "upchar", "jaanch", "pariksha", "nidaan",
    "parcha", "parchi", "nuskha", "salah", "aaram", "teeka", "tika", "bharti", "chutti",
    # Temporal & function words (strictly non-English)
    "subah", "shaam", "dopahar", "raat", "khana", "khane", "pehle", "baad", "hafte",
    "mahina", "mahine", "saal", "varsh", "tarikh", "dinank", "hai", "hain", "nahi",
    "nahin", "hota", "hoti", "raha", "rahi", "bataya", "batayi", "aaya", "aayi",
})
_KANGLISH_CUES = frozenset({
    # Core identity / kinship / demographic cues (Kannada-Roman)
    "hesaru", "rogiya", "vayassu", "vayasu", "avaru", "avara", "avarige", "avanu", "avalu",
    "tande", "tayi", "thaayi", "magalu", "maga", "putra", "putri", "ganda", "hendati",
    "hendathi", "akka", "tamma", "tangi", "ajja", "ajji", "kutumba", "maneyavaru",
    "purusha", "mahile", "hengasu", "gandasu", "magu", "makkalu", "baalaka", "baalaki",
    "garbhini", "herige", "vruddha", "hiriya", "sankramana",
    # Location / address / administrative cues
    "ooru", "grama", "halli", "taluku", "hobli", "jille", "vilaasa", "vilasa", "beedi",
    "raste", "badavane", "aaspate", "aaspatre", "chikitse",
    # Clinical symptoms / complaints / diagnoses
    "jvara", "jwara", "kemmu", "negadi", "sheeta", "novu", "talenovu", "hottenovu",
    "edeyanovu", "kaalunovu", "kainovu", "bennunovu", "vaanti", "vanti", "bhedi",
    "malabaddhate", "mootra", "rakta", "sustu", "ayasa", "taletiruguvike", "ushna",
    "chali", "gaaya", "oova", "usirata", "usiraata", "kemmuthide", "novide", "jvaravide",
    "sakkare", "kaayile", "kayile", "kafada", "kavu", "tola", "tala", "kanna", "kivi",
    "mugu", "gantalu", "ede", "hotte", "bennu", "kaalu", "kai",
    # Medications / treatment / workflow cues
    "maatre", "matre", "gulige", "aushadhi", "aushadha", "sooji", "kashaya", "vaidya",
    "vaidyaru", "dakhale", "daakhale", "parikshe", "varadi", "salahe", "upachara",
    # Temporal & function words (strictly non-English)
    "dinanka", "samaya", "oota", "tindi", "beligge", "belagge", "madhyahna", "sanje",
    "raatri", "ratri", "vaara", "tingalu", "varsha", "munche", "nantara", "moolaka",
    "illa", "aagide", "agide", "bandaru", "bandiddare", "bandiddaru", "kottaru",
    "helidaru", "nodedaru",
})

_INDIC_MONTH_TO_EN: dict[str, str] = {
    # Hindi / Devanagari
    "जनवरी": "January", "फ़रवरी": "February", "फरवरी": "February", "मार्च": "March",
    "अप्रैल": "April", "मई": "May", "जून": "June", "जुलाई": "July", "अगस्त": "August",
    "सितंबर": "September", "सितम्बर": "September", "अक्टूबर": "October",
    "नवंबर": "November", "नवम्बर": "November", "दिसंबर": "December", "दिसम्बर": "December",
    # Kannada
    "ಜನವರಿ": "January", "ಫೆಬ್ರವರಿ": "February", "ಮಾರ್ಚ್": "March", "ಏಪ್ರಿಲ್": "April",
    "ಮೇ": "May", "ಜೂನ್": "June", "ಜುಲೈ": "July", "ಆಗಸ್ಟ್": "August",
    "ಸೆಪ್ಟೆಂಬರ್": "September", "ಅಕ್ಟೋಬರ್": "October", "ನವೆಂಬರ್": "November", "ಡಿಸೆಂಬರ್": "December",
}
_INDIC_MONTH_RE = re.compile("|".join(re.escape(k) for k in sorted(_INDIC_MONTH_TO_EN, key=len, reverse=True)))
_LATIN_WORD_RE = re.compile(r"\b[a-z]{2,}\b", re.I)


def detect_languages(text: str) -> dict[str, Any]:
    """Detect presence of the 3 OathWard target languages (en, hi, kn + Hinglish/Kanglish)."""
    if not text:
        return {"primary": "en", "languages": [], "scripts": {}, "is_code_mixed": False}

    deva_chars = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    kn_chars = sum(1 for c in text if "\u0c80" <= c <= "\u0cff")
    lat_chars = sum(1 for c in text if ("a" <= c.lower() <= "z"))

    latin_tokens = {m.group(0).casefold() for m in _LATIN_WORD_RE.finditer(text)}
    hinglish_hits = sorted(latin_tokens & _HINGLISH_CUES)
    kanglish_hits = sorted(latin_tokens & _KANGLISH_CUES)

    langs: list[str] = []
    if lat_chars > 0:
        langs.append("en")
    if deva_chars > 0:
        langs.append("hi")
    elif hinglish_hits:
        langs.append("hi")
    if kn_chars > 0:
        langs.append("kn")
    elif kanglish_hits:
        langs.append("kn")

    scores = {
        "en": lat_chars,
        "hi": deva_chars + len(hinglish_hits) * 6,
        "kn": kn_chars + len(kanglish_hits) * 6,
    }
    primary = max(scores, key=lambda k: scores[k]) if any(scores.values()) else "en"
    return {
        "primary": primary,
        "languages": sorted(set(langs)),
        "scripts": {"latin": lat_chars, "devanagari": deva_chars, "kannada": kn_chars},
        "hinglish_cues": hinglish_hits,
        "kanglish_cues": kanglish_hits,
        "is_code_mixed": len(set(langs)) >= 2,
    }


def detect_line_languages(text: str) -> dict[str, Any]:
    """Classify each non-empty line into en/hi/kn/hinglish/kanglish/mixed with mismatch diagnostics.

    Diagnostics contain only line numbers, labels, and reason codes (zero raw line PHI echoed).
    """
    if not text:
        return {
            "lines": [],
            "line_counts": {"en": 0, "hi": 0, "kn": 0, "hinglish": 0, "kanglish": 0, "mixed": 0},
            "document_primary": "en",
            "mismatch_diagnostics": [],
            "has_code_switching": False,
        }

    doc_info = detect_languages(text)
    doc_primary = str(doc_info.get("primary") or "en")
    counts: dict[str, int] = {"en": 0, "hi": 0, "kn": 0, "hinglish": 0, "kanglish": 0, "mixed": 0}
    lines_out: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        deva_chars = sum(1 for c in line if "\u0900" <= c <= "\u097f")
        kn_chars = sum(1 for c in line if "\u0c80" <= c <= "\u0cff")
        lat_chars = sum(1 for c in line if ("a" <= c.lower() <= "z"))

        latin_tokens = {m.group(0).casefold() for m in _LATIN_WORD_RE.finditer(line)}
        hinglish_hits = sorted(latin_tokens & _HINGLISH_CUES)
        kanglish_hits = sorted(latin_tokens & _KANGLISH_CUES)

        active_scripts = int(deva_chars > 0) + int(kn_chars > 0) + int(lat_chars > 0)
        langs: list[str] = []
        if lat_chars > 0:
            langs.append("en")
        if deva_chars > 0 or hinglish_hits:
            langs.append("hi")
        if kn_chars > 0 or kanglish_hits:
            langs.append("kn")

        mismatch_reason: str | None = None
        if active_scripts >= 2:
            label = "mixed"
            if deva_chars > 0 and kn_chars > 0:
                mismatch_reason = "dual_indic_script_mix"
            else:
                mismatch_reason = "script_code_switch"
        elif deva_chars > 0:
            label = "hi"
        elif kn_chars > 0:
            label = "kn"
        elif hinglish_hits and kanglish_hits:
            label = "mixed"
            mismatch_reason = "both_hinglish_and_kanglish_cues"
        elif hinglish_hits:
            label = "hinglish"
        elif kanglish_hits:
            label = "kanglish"
        else:
            label = "en"

        # Detect mismatch relative to document primary language
        line_root = "hi" if label in ("hi", "hinglish") else "kn" if label in ("kn", "kanglish") else label
        is_mismatch = False
        if label == "mixed":
            is_mismatch = True
        elif line_root != doc_primary and (deva_chars + kn_chars + lat_chars) > 0:
            is_mismatch = True
            mismatch_reason = mismatch_reason or f"line_{label}_vs_doc_{doc_primary}"

        counts[label] += 1
        entry: dict[str, Any] = {
            "line_number": line_no,
            "language": label,
            "languages": sorted(set(langs)),
            "scripts": {"latin": lat_chars, "devanagari": deva_chars, "kannada": kn_chars},
            "hinglish_cues": hinglish_hits,
            "kanglish_cues": kanglish_hits,
            "char_length": len(line),
            "mismatch": is_mismatch,
            "mismatch_reason": mismatch_reason,
        }
        lines_out.append(entry)
        if is_mismatch:
            diagnostics.append(
                {
                    "line_number": line_no,
                    "line_language": label,
                    "document_primary": doc_primary,
                    "reason": mismatch_reason or "language_mismatch",
                }
            )

    distinct_active = sum(1 for k, v in counts.items() if v > 0 and k != "mixed")
    return {
        "lines": lines_out,
        "line_counts": counts,
        "document_primary": doc_primary,
        "mismatch_diagnostics": diagnostics,
        "has_code_switching": bool(counts["mixed"] > 0 or distinct_active >= 2),
    }


def _norm_sex(raw: str) -> str:
    s = (raw or "").strip().casefold()
    if s in ("m", "male", "purush", "purusha", "पुरुष", "ಪುರುಷ"):
        return "M"
    if s in ("f", "female", "mahila", "mahile", "महिला", "ಮಹಿಳೆ"):
        return "F"
    if s and s[0] in ("m", "f", "o", "t", "u"):
        return s[0].upper()
    return ""


def normalize_indic_dates(text: str) -> str:
    """Normalize Devanagari/Kannada digits and month names to ASCII/English forms."""
    folded = fold_digits(text)
    return _INDIC_MONTH_RE.sub(lambda m: _INDIC_MONTH_TO_EN[m.group(0)], folded)


def link_trilingual_identities(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run deterministic 3-way cross-script (EN <-> HI <-> KN) linkage with hard conflict vetoes."""
    profiles: list[RecordProfile] = []
    for idx, rec in enumerate(records):
        p = RecordProfile(
            file_rel=str(rec.get("file_rel") or f"rec_{idx}"),
            loc=str(rec.get("loc") or f"row:{idx}"),
            hospital=str(rec.get("hospital") or "default"),
            aadhaar=str(rec.get("aadhaar") or ""),
            aadhaar_last4=str(rec.get("aadhaar_last4") or ""),
            abha=str(rec.get("abha") or ""),
            abha_addr=str(rec.get("abha_addr") or ""),
            pan=str(rec.get("pan") or ""),
            email=str(rec.get("email") or ""),
            insurance_id=str(rec.get("insurance_id") or ""),
            mrns={str(m) for m in (rec.get("mrns") or []) if m},
            phone=str(rec.get("phone") or ""),
            name=str(rec.get("name") or ""),
            relative_name=str(rec.get("relative_name") or ""),
            sex=str(rec.get("sex") or ""),
            dob_exact=str(rec.get("dob") or rec.get("dob_exact") or ""),
            birth_year=rec.get("birth_year"),
            birth_year_exact=bool(rec.get("dob") or rec.get("dob_exact") or rec.get("birth_year_exact")),
            district=str(rec.get("district") or ""),
            village=str(rec.get("village") or ""),
        )
        if rec.get("mrn"):
            p.mrns.add(str(rec["mrn"]))
        profiles.append(p)

    anchor_map = build_strong_clusters(profiles)
    by_anchor: dict[str, list[int]] = {}
    unlinked: list[int] = []
    for idx, prof in enumerate(profiles):
        anc = anchor_map.get((prof.file_rel, prof.loc))
        if anc:
            by_anchor.setdefault(anc, []).append(idx)
        else:
            unlinked.append(idx)

    # Secondary cross-script fallback blocked by (sex, dob_exact) to avoid O(N^2) scans and false merges
    remaining_unlinked: list[int] = []
    demo_clusters: list[list[int]] = []
    blocks: dict[tuple[str, str], list[int]] = {}
    for idx in unlinked:
        p = profiles[idx]
        sex_key = _norm_sex(p.sex)
        dob_key = p.dob_exact.strip()
        if not (p.name and dob_key and sex_key):
            remaining_unlinked.append(idx)
            continue
        block_key = (sex_key, dob_key)
        candidate_cluster_ids = blocks.get(block_key, [])
        placed = False
        for cid in candidate_cluster_ids:
            cl = demo_clusters[cid]
            rep = profiles[cl[0]]
            # Enforce district consistency across the cluster (prevent false merges with any conflicting member)
            if p.district:
                p_dist = p.district.strip().casefold()
                if any(
                    profiles[m].district and profiles[m].district.strip().casefold() != p_dist
                    for m in cl
                ):
                    continue
            if full_names_match(rep.name, p.name):
                cl.append(idx)
                placed = True
                break
        if not placed:
            new_cid = len(demo_clusters)
            demo_clusters.append([idx])
            blocks.setdefault(block_key, []).append(new_cid)

    for c_i, cl in enumerate(demo_clusters):
        by_anchor[f"DEMO_3L:{c_i}"] = cl

    clusters_out: list[dict[str, Any]] = []
    cross_script_links = 0
    for anc, idxs in sorted(by_anchor.items()):
        scripts_seen: set[str] = set()
        names = [profiles[i].name for i in idxs if profiles[i].name]
        for nm in names:
            if has_devanagari(nm):
                scripts_seen.add("devanagari")
            elif has_kannada(nm):
                scripts_seen.add("kannada")
            else:
                scripts_seen.add("latin")
        if len(scripts_seen) >= 2:
            cross_script_links += 1
        clusters_out.append({
            "anchor": anc,
            "record_indices": idxs,
            "names": names,
            "scripts": sorted(scripts_seen),
            "phonetic_keys": sorted({phonetic_key(w) for nm in names for w in nm.split() if phonetic_key(w)}),
        })

    return {
        "total_records": len(records),
        "linked_clusters": len(clusters_out),
        "cross_script_clusters": cross_script_links,
        "unlinked_indices": remaining_unlinked,
        "clusters": clusters_out,
    }
