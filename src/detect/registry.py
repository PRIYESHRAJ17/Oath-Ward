"""Two-pass deterministic Dataset Registry for names, relatives, MRNs, villages, and safe districts/doctors.

Built strictly from structured fields and explicit label cues in the input dataset itself
(ZERO hardcoded dev/truth.json names, places, or IDs). Used in Pass 2 to scrub free text,
OPD/lab notes, FHIR Composition narratives, base64 payloads, filenames, headers, and metadata
via exact, spelling-variant, fuzzy, phonetic, and honorific-aware matching.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import regex as re

from src.detect.clinical import CandidateSpan
from src.detect.rules import is_non_patient_name_context
from src.ingest import IngestedFile
from src.schema_infer import classify_columns
from src.textnorm import fold_digits
from src.translit import (
    GENERIC_NAME_TOKENS,
    HONORIFIC_SUFFIXES,
    canonical_latin_name,
    edit_distance_leq,
    has_devanagari,
    has_kannada,
    normalize_name_tokens,
    phonetic_key,
    strip_diacritics_latin,
    transliterate_to_latin,
)

# Common English/Hindi/clinical words that must NEVER be treated as standalone single-token person names
_STOP_AND_CLINICAL_WORDS = frozenset({
    # Clinical / hospital / medical
    "patient", "patients", "doctor", "nurse", "ward", "room", "bed", "hospital", "clinic", "health",
    "center", "centre", "medical", "medicine", "medicines", "drug", "drugs", "tablet", "tablets",
    "capsule", "capsules", "syrup", "injection", "cream", "ointment", "drops", "inhaler", "powder",
    "dose", "daily", "twice", "thrice", "night", "morning", "evening", "after", "before", "food",
    "meal", "meals", "water", "days", "weeks", "months", "years", "hours", "mins", "minutes",
    "fever", "cough", "cold", "pain", "ache", "headache", "chest", "abdomen", "abdominal", "back",
    "joint", "throat", "breathing", "breathless", "breathlessness", "shortness", "weakness", "fatigue",
    "vomiting", "nausea", "diarrhea", "diarrhoea", "loose", "stools", "constipation", "dizziness",
    "giddiness", "swelling", "rash", "itching", "bleeding", "burning", "urine", "urinary", "stool",
    "blood", "sugar", "glucose", "pressure", "pulse", "heart", "rate", "temp", "temperature",
    "oxygen", "normal", "high", "low", "mild", "moderate", "severe", "acute", "chronic", "stable",
    "improved", "improving", "discharged", "discharge", "admitted", "admission", "referred", "follow",
    "followup", "review", "report", "reports", "result", "results", "test", "tests", "panel", "sample",
    "collected", "reported", "diagnosis", "diagnosed", "history", "complaint", "complaints", "advice",
    "advised", "prescribed", "continue", "stop", "start", "take", "avoid", "rest", "diet", "fluids",
    "diabetes", "diabetic", "hypertension", "hypertensive", "asthma", "dengue", "malaria", "typhoid",
    "tuberculosis", "anemia", "anaemia", "pneumonia", "infection", "viral", "bacterial", "gastritis",
    "ulcer", "kidney", "renal", "liver", "hepatic", "cardiac", "thyroid", "stroke", "seizure",
    "fracture", "surgery", "surgical", "delivery", "pregnant", "pregnancy", "antenatal", "postnatal",
    "child", "infant", "adult", "elderly", "male", "female", "other", "gender", "age", "sex",
    "asha", "worker", "workers", "protocol", "guideline", "guidelines", "management", "treatment",
    "therapy", "care", "support", "fluid", "oral", "intravenous", "paracetamol", "metformin",
    "amlodipine", "atorvastatin", "omeprazole", "pantoprazole", "amoxicillin", "azithromycin",
    "ceftriaxone", "ciprofloxacin", "metronidazole", "losartan", "telmisartan", "atenolol",
    "aspirin", "clopidogrel", "insulin", "salbutamol", "budesonide", "prednisolone", "cetirizine",
    "ondansetron", "diclofenac", "ibuprofen", "tramadol", "calcium", "iron", "folic", "vitamin",
    "zinc", "ors", "lactulose", "ranitidine", "domperidone", "levocetirizine", "montelukast",
    "hemoglobin", "haemoglobin", "platelet", "platelets", "leukocyte", "wbc", "rbc", "esr", "crp",
    "creatinine", "urea", "bilirubin", "sgot", "sgpt", "ast", "alt", "alkaline", "albumin",
    "cholesterol", "triglycerides", "hba1c", "tsh", "sodium", "potassium", "chloride", "urine",
    "cbc", "lft", "rft", "kft", "ecg", "usg", "abg", "vbg", "tft", "loinc", "snomed", "egfr",
    "fbs", "ppbs", "rbs", "ogtt", "bun", "ggt", "ldh", "cpk", "bnp", "hrct", "cxr", "pft",
    "elisa", "widal", "mantoux", "cbnaat", "genexpert", "procalcitonin", "ferritin", "uacr",
    "rabeprazole", "esomeprazole", "cefixime", "rifampicin", "isoniazid",
    "hydroxyurea", "meropenem", "doxycycline", "glimepiride", "rosuvastatin", "furosemide",
    "torsemide", "spironolactone", "artesunate", "albendazole", "fluconazole", "enoxaparin",
    "warfarin", "digoxin", "gabapentin", "pregabalin", "levetiracetam", "escitalopram",
    "sertraline", "dexamethasone", "hydrocortisone", "fexofenadine", "aceclofenac", "dolo", "crocin",
    "complete", "count", "profile", "function", "lipid", "electrolytes", "fasting", "random",
    "general", "medicine", "pediatrics", "paediatrics", "gynaecology", "gynecology", "obstetrics",
    "orthopaedics", "orthopedics", "cardiology", "neurology", "dermatology", "ophthalmology",
    "ent", "emergency", "casualty", "intensive", "unit", "outpatient", "inpatient", "pathology",
    "radiology", "pharmacy", "laboratory", "district", "tehsil", "village", "block", "state",
    "uttar", "pradesh", "bihar", "madhya", "rajasthan", "maharashtra", "gujarat", "karnataka",
    "tamil", "nadu", "kerala", "punjab", "haryana", "delhi", "bengal", "odisha", "assam",
    # Common English/Hinglish prose words
    "the", "and", "for", "with", "from", "that", "this", "have", "has", "had", "was", "were",
    "are", "been", "being", "will", "would", "could", "should", "can", "may", "might", "must",
    "not", "but", "all", "any", "some", "more", "most", "very", "also", "only", "just", "now",
    "then", "when", "where", "who", "what", "which", "how", "why", "here", "there", "today",
    "yesterday", "tomorrow", "next", "last", "first", "second", "third", "same", "good", "well",
    "better", "worse", "still", "again", "back", "home", "come", "came", "coming", "went", "gone",
    "given", "giving", "told", "said", "asked", "called", "seen", "checked", "done", "made",
    "note", "notes", "summary", "letter", "form", "sheet", "file", "record", "records", "index",
    "name", "address", "phone", "mobile", "contact", "email", "number", "code", "date", "time",
    "status", "active", "pending", "approved", "paid", "closed", "open", "urgent", "routine",
    "bukhar", "dard", "khansi", "ulti", "chakkar", "dawai", "goli", "subah", "shaam", "raat",
    "jwara", "kemmu", "usirata", "kudre", "phoolna", "vanti", "bhedi", "sustu", "novu", "seene",
    "khana", "khane", "pehle", "baad", "pani", "din", "hafte", "mahine", "saal", "baras",
    "aaye", "aayi", "gaye", "gayi", "bol", "bola", "boli", "kaha", "kahi", "raha", "rahi", "rahe",
    "hai", "hain", "tha", "thi", "the", "nahi", "nahin", "bahut", "thoda", "zyada", "kam", "abhi",
    "kal", "aaj", "parso", "ghar", "gaon", "shahar", "zila", "jila", "aspatal", "daktar", "nars",
    "marij", "mariz", "rogi", "pet", "sir", "sar", "pair", "haath", "seena", "gala", "aankh",
    "kaan", "naak", "muh", "dast", "qabz", "sujan", "khujli", "neend", "bhookh", "pyaas",
    "तारीख", "दिनांक", "मरीज", "मरीज़", "रोगी", "नाम", "आयु", "उम्र", "वर्ष", "साल", "दिन",
    "ग्राम", "गाँव", "गांव", "पता", "जिला", "तहसील", "मोबाइल", "पुरुष", "महिला", "बुखार",
    "दर्द", "खांसी", "उल्टी", "चक्कर", "दवाई", "गोली", "सुबह", "शाम", "रात", "खाना", "पानी",
    "भर्ती", "छुट्टी", "इलाज", "जांच", "रिपोर्ट", "अस्पताल", "डॉक्टर", "सलाह", "लक्षण",
    # Kannada clinical / stop words
    "ರೋಗಿ", "ರೋಗಿಯ", "ಹೆಸರು", "ವಯಸ್ಸು", "ಲಿಂಗ", "ಪುರುಷ", "ಮಹಿಳೆ", "ಜ್ವರ", "ಕೆಮ್ಮು", "ನೋವು",
    "ತಲೆನೋವು", "ವಾಂತಿ", "ರಕ್ತದೊತ್ತಡ", "ಮಧುಮೇಹ", "ಮಾತ್ರೆ", "ಔಷಧಿ", "ಆಸ್ಪತ್ರೆ", "ವೈದ್ಯರು",
    "ದಿನಾಂಕ", "ಗ್ರಾಮ", "ಊರು", "ತಾಲೂಕು", "ಜಿಲ್ಲೆ", "ವಿಳಾಸ", "ವರ್ಷ", "ದಿನ", "ವರದಿ", "ಪರೀಕ್ಷೆ",
    "ಮೊಬೈಲ್", "ಸಂಖ್ಯೆ", "ನೋಂದಣಿ", "ಪಿನ್", "ಕೋಡ್", "ಆಶಾ", "ಕಾರ್ಯಕರ್ತೆ",
})

_WORD_LATIN_RE = re.compile(r"(?<![\p{Latin}0-9])\p{Latin}[\p{Latin}\p{Mn}'.-]{1,40}(?![\p{Latin}0-9])")
_WORD_DEVA_RE = re.compile(r"[\u0900-\u097f]{2,30}")
_WORD_KN_RE = re.compile(r"[\u0c80-\u0cff]{2,36}")
_WORD_OTHER_SCRIPT_RE = re.compile(r"(?:(?![\p{Latin}\p{Devanagari}\p{Kannada}])\p{L})(?:(?![\p{Latin}\p{Devanagari}\p{Kannada}])[\p{L}\p{M}]){1,40}")
_HONORIFIC_LATIN_SET = frozenset({
    "ji", "jee", "sahab", "saheb", "sab", "bhai", "bhaiya", "bhaiyaa",
    "behenji", "bahanji", "bahenji", "behen", "didi", "chacha", "chachu",
    "chachi", "mama", "mami", "tau", "tai", "dada", "dadi", "nana", "nani",
    "amma", "bhabhi", "uncle", "aunty", "auntie", "avaru", "avara", "anna", "akka", "appa",
})
_HONORIFIC_DEVA_SET = frozenset({
    "जी", "साहब", "साहेब", "भाई", "भैया", "बहनजी", "दीदी", "चाचा", "चाचू", "अम्मा", "भाभी",
})
_HONORIFIC_KN_SET = frozenset({
    "ಅವರು", "ಅವರ", "ಅವರಿಗೆ", "ಅಣ್ಣ", "ಅಕ್ಕ", "ಅಮ್ಮ", "ಅಪ್ಪ", "ಸರ್", "ಜಿ",
})

# Regexes to extract structured names/villages/MRNs from text files in Pass 1
_SENT_PERIOD_STOP = r"(?<!(?-i:\b[A-Z]))(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bSt)(?<!\bSmt)(?<!\bKm)\.(?=\s|$)"
_TXT_NAME_LBL_RE = re.compile(
    r"""(?i)(?:patient[\s_]*name|full[\s_]*name|rogi[\s_]*(?:ka[\s_]*)?naam|rogiya[\s_]*hesaru|hesaru|pt\.?[\s_]*name|\bpt\.?|\bpatient\b|name|naam|मरीज़\s*का\s*नाम|मरीज\s*का\s*नाम|रोगी\s*का\s*नाम|नाम|ರೋಗಿಯ\s*ಹೆಸರು|ರೋಗಿ\s*ಹೆಸರು|ಹೆಸರು)(?:["']?\s*[:=]\s*["']?|\s+-\s+)"""
    r"""([^\n,;|।॥()"'\{\[\}]+?)(?=\s{2,}|\t|\n|,|;|\||।|॥|\(|"|'|\}|\]|$|""" + _SENT_PERIOD_STOP + r"""|\s+(?:Age|Sex|DOB|UHID|MRN|Mob|Date|आयु|उम्र|लिंग|पता|ग्राम|तारीख|मोबाइल|ವಯಸ್ಸು|ಲಿಂಗ|ವಿಳಾಸ|ಗ್ರಾಮ|ಊರು|ತಾಲೂಕು|ಜಿಲ್ಲೆ|ದಿನಾಂಕ|ಮೊಬೈಲ್)(?=\s|[:=]|$))"""
)
_CLINICAL_STATUS_GUARD_RE = re.compile(
    r"^(?:stable|afebrile|conscious|oriented|referred|admitted|discharged|doing\s+well|improved|no\s+history|no\b|normal|c/o|h/o|r/o|reviewed)\b"
)
_TXT_REL_LBL_RE = re.compile(
    r"(?i)(?:\b(?:S/o|D/o|W/o|B/o|F/H\s*(?:name)?|Father\s*/\s*Husband(?:\s*name)?|Guardian|Relative|Attendant|पिता\s*का\s*नाम|पति\s*का\s*नाम|पत्नी\s*का\s*नाम|पिता|पति|पत्नी|पुत्र|पुत्री|ತಂದೆ\s*ಹೆಸರು|ತಾಯಿ\s*ಹೆಸರು|ಪತಿ\s*ಹೆಸರು|ಪತ್ನಿ\s*ಹೆಸರು|ಪೋಷಕರ\s*ಹೆಸರು|ತಂದೆ|ತಾಯಿ|ಪತಿ|ಪತ್ನಿ|ಮಗ|ಮಗಳು|ಪೋಷಕರು)(?:\s*[:=]?\s*|\s+-\s+))"
    r"([A-Za-z\u0900-\u097f\u0c80-\u0cff][^\n,;|।॥()]{1,42}?)(?=\s{2,}|\t|\n|,|;|\||।|॥|\(|$|\s+(?:Age|Sex|DOB|UHID|Mob|आयु|उम्र|पता|ग्राम|ವಯಸ್ಸು|ಲಿಂಗ|ವಿಳಾಸ|ಗ್ರಾಮ|ಊರು|ತಾಲೂಕು|ಜಿಲ್ಲೆ)(?=\s|[:=]|$))"
)
_TXT_VILLAGE_LBL_RE = re.compile(
    r"(?i)(?:ग्राम|गाँव|गांव|ಗ್ರಾಮ|ಊರು|ತಾಲೂಕು|Vill(?:age)?\.?|Mohalla)\s*[:=]?\s*([\u0900-\u097f\u0c80-\u0cffA-Za-z][^\n,;|।॥()]{1,35}?)(?=\s{2,}|\t|\n|,|;|\||।|॥|\(|$|\s+(?:Tehsil|Dist|तहसील|जिला|पिन|PIN|आयु|तारीख|ಜಿಲ್ಲೆ|ಪಿನ್|ವಯಸ್ಸು|ದಿನಾಂಕ)(?=\s|[:=]|$))"
)
_TXT_DIST_LBL_RE = re.compile(
    r"(?i)\b(?:District|Distt?|जिला|Jila|Zila|ಜಿಲ್ಲೆ)\b\.?\s*[:=]?\s*"
    r"(?!Hospital\b|Health\b|Medical\b|Centre\b|Center\b)"
    r"([\u0900-\u097f\u0c80-\u0cffA-Za-z][^\n,;|()-]{1,30}?)(?=\s{2,}|\t|\n|,|;|\||\(|\s*-\s*\d|$)"
)
_MRN_TOKEN_SCAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9][A-Za-z0-9/_-]{3,28}[A-Za-z0-9](?![A-Za-z0-9])")
_TXT_MRN_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"[A-Za-z]{2,6}[-/]\d{2,4}[-/]\d{4,}|"
    r"[A-Za-z]{2,6}[-/][A-Za-z]{2,4}[-/]\d{4,}|"
    r"[A-Za-z]{2,6}[-/]\d{5,}|"
    r"[A-Za-z]{2,6}\d{4}[-/]\d{4,}|"
    r"(?:ADM|IPD|OPD|UHID|MRN|PAT|REG|PID|HID)[-_]?\d{4,}"
    r")(?![A-Za-z0-9])",
    re.I,
)
_NON_MRN_PFX = frozenset({"icd", "loinc", "covid", "bill", "smp", "pkg", "hbp", "trip", "ref", "lab", "bed", "ward", "room", "psn"})


@dataclass
class DatasetRegistry:
    """Deterministic dataset-wide entity registry built in Pass 1."""

    # Normalized multi-word full names (Latin lowercase space-separated, including transliterated Deva)
    full_names_latin: set[str] = field(default_factory=set)
    # Full names as phonetic token tuples: (pk1, pk2) -> canonical_name
    full_name_phonetic_pairs: set[tuple[str, str]] = field(default_factory=set)
    # Distinctive given/first name tokens (Latin lowercase) & phonetic index
    given_tokens_latin: set[str] = field(default_factory=set)
    given_phonetic_map: dict[str, set[str]] = field(default_factory=dict)
    # All name tokens (given + surname, excluding generic/stop) for paired/honorific/header matching
    all_name_tokens_latin: set[str] = field(default_factory=set)
    all_token_phonetic_map: dict[str, set[str]] = field(default_factory=dict)
    # Devanagari full names & distinctive tokens
    full_names_deva: set[str] = field(default_factory=set)
    given_tokens_deva: set[str] = field(default_factory=set)
    # Kannada full names & distinctive tokens
    full_names_kn: set[str] = field(default_factory=set)
    given_tokens_kn: set[str] = field(default_factory=set)
    places_kn: set[str] = field(default_factory=set)
    safe_districts_kn: set[str] = field(default_factory=set)
    # Non-Latin / non-Devanagari Indic & Unicode script names (Tamil, Bengali, Telugu, Gurmukhi, etc.)
    other_script_phrases: set[str] = field(default_factory=set)
    other_script_tokens: set[str] = field(default_factory=set)
    # Relative names (same matching structure, labeled [RELATIVE] when only relative)
    relative_full_latin: set[str] = field(default_factory=set)
    relative_given_latin: set[str] = field(default_factory=set)
    # Fast lookup indices built in finalize() for O(1) fuzzy lookup at scale
    given_by_first_char: dict[str, tuple[str, ...]] = field(default_factory=dict)
    given_del1_map: dict[str, set[str]] = field(default_factory=dict)
    _given_cache: dict[tuple[str, bool], bool] = field(default_factory=dict)
    # Villages / localities / landmarks (excluding safe districts)
    places_latin: set[str] = field(default_factory=set)
    places_deva: set[str] = field(default_factory=set)
    # Exact MRN/UHID/IPD/ADM codes (casefolded)
    mrns: set[str] = field(default_factory=set)
    # Safe preservation sets (NEVER treat as patient/village PII)
    safe_districts: set[str] = field(default_factory=set)
    safe_districts_deva: set[str] = field(default_factory=set)
    safe_doctors: set[str] = field(default_factory=set)
    # Surface tokens for filenames/headers/keys (lowercase >= 4 chars)
    surface_tokens: set[str] = field(default_factory=set)

    def add_district(self, val: str) -> None:
        v = val.strip()
        if not v or len(v) < 2:
            return
        if has_devanagari(v):
            self.safe_districts_deva.add(v)
            lat = canonical_latin_name(v)
            if lat:
                self.safe_districts.add(lat)
        elif has_kannada(v):
            self.safe_districts_kn.add(v)
            lat = canonical_latin_name(v)
            if lat:
                self.safe_districts.add(lat)
        else:
            lat = canonical_latin_name(v)
            if lat:
                self.safe_districts.add(lat)

    def add_doctor(self, val: str) -> None:
        v = re.sub(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?)\s*", "", val.strip(), flags=re.I)
        lat = canonical_latin_name(v)
        if lat:
            self.safe_doctors.add(lat)

    def add_mrn(self, val: str) -> None:
        v = fold_digits(val.strip())
        if len(v) < 5:
            return
        pfx = re.split(r"[-/\d]", v, maxsplit=1)[0].casefold()
        if pfx in _NON_MRN_PFX:
            return
        if sum(1 for c in v if c.isdigit()) >= 4:
            self.mrns.add(v.casefold())

    def add_place(self, val: str) -> None:
        v = val.strip(" .,;:-")
        if not v or len(v) < 3:
            return
        if has_devanagari(v):
            if v not in _STOP_AND_CLINICAL_WORDS and v not in self.safe_districts_deva:
                self.places_deva.add(v)
        elif has_kannada(v):
            if v not in _STOP_AND_CLINICAL_WORDS and v not in self.safe_districts_kn:
                self.places_kn.add(v)
        lat = canonical_latin_name(v)
        if lat and len(lat) >= 4 and lat not in _STOP_AND_CLINICAL_WORDS and lat not in self.safe_districts:
            self.places_latin.add(lat)

    def add_person_name(self, raw_name: str, is_relative: bool = False) -> None:
        v = raw_name.strip(" .,;:-")
        if not v or len(v) < 2:
            return
        if re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?|ಡಾ\.?)\b", v, re.I):
            self.add_doctor(v)
            return
        if has_devanagari(v):
            deva_words = _WORD_DEVA_RE.findall(v)
            if deva_words:
                clean_deva = " ".join(deva_words)
                self.full_names_deva.add(clean_deva)
                first_d = deva_words[0]
                if len(first_d) >= 3 and first_d not in _STOP_AND_CLINICAL_WORDS and first_d not in _HONORIFIC_DEVA_SET:
                    self.given_tokens_deva.add(first_d)
        if has_kannada(v):
            kn_words = [w for w in _WORD_KN_RE.findall(v) if w not in _HONORIFIC_KN_SET]
            if kn_words:
                self.full_names_kn.add(" ".join(kn_words))
                first_k = kn_words[0]
                if len(first_k) >= 3 and first_k not in _STOP_AND_CLINICAL_WORDS:
                    self.given_tokens_kn.add(first_k)
        other_words = _WORD_OTHER_SCRIPT_RE.findall(v)
        if other_words:
            if len(other_words) >= 2:
                self.other_script_phrases.add(" ".join(other_words))
            for ow in other_words:
                if len(ow) >= 2:
                    self.other_script_tokens.add(ow)
                    self.surface_tokens.add(ow)
        toks = normalize_name_tokens(v, strip_honorifics=True)
        if not toks:
            return
        full = " ".join(toks)
        if len(toks) >= 2:
            if is_relative:
                self.relative_full_latin.add(full)
            else:
                self.full_names_latin.add(full)
            p_first = phonetic_key(toks[0])
            p_last = phonetic_key(toks[-1])
            if p_first and p_last:
                self.full_name_phonetic_pairs.add((p_first, p_last))
                self.full_name_phonetic_pairs.add((p_last, p_first))
            # Handle Mohd/Md + middle + last (e.g. "Mohammad <Given> <Last>" -> also pair (<given>, <last>) and ("mhmd", <given>))
            if toks[0] == "mohammad" and len(toks) >= 3:
                p_mid = phonetic_key(toks[1])
                if p_mid:
                    self.full_name_phonetic_pairs.add((p_mid, p_last))
                    self.full_name_phonetic_pairs.add(("mhmd", p_mid))

        # Index distinctive given name(s)
        given_candidates = [toks[0]]
        if toks[0] == "mohammad" and len(toks) >= 2:
            given_candidates.append(toks[1])
        for tok in given_candidates:
            if len(tok) >= 3 and tok not in _STOP_AND_CLINICAL_WORDS and tok not in GENERIC_NAME_TOKENS and tok not in self.safe_districts:
                if is_relative:
                    self.relative_given_latin.add(tok)
                else:
                    self.given_tokens_latin.add(tok)
                    pk = phonetic_key(tok)
                    if pk and len(pk) >= 3:
                        self.given_phonetic_map.setdefault(pk, set()).add(tok)
                    if len(tok) >= 4:
                        self.surface_tokens.add(tok)
            elif tok == "asha" and not is_relative:
                # Explicitly allow patient first name 'asha' (ASHA acronym is protected by clinical.py!)
                self.given_tokens_latin.add("asha")
                self.given_phonetic_map.setdefault(phonetic_key("asha"), set()).add("asha")
                self.surface_tokens.add("asha")

        for tok in toks:
            if len(tok) >= 3 and tok not in _STOP_AND_CLINICAL_WORDS:
                self.all_name_tokens_latin.add(tok)
                pk = phonetic_key(tok)
                if pk and len(pk) >= 2:
                    self.all_token_phonetic_map.setdefault(pk, set()).add(tok)

    def finalize(self) -> None:
        """Remove any safe district names that accidentally entered place/name sets and build fast indices."""
        self.places_latin -= self.safe_districts
        self.places_deva -= self.safe_districts_deva
        self.places_kn -= self.safe_districts_kn
        for d in self.safe_districts:
            for w in d.split():
                self.given_tokens_latin.discard(w)
                self.relative_given_latin.discard(w)
                self.surface_tokens.discard(w)
        # Index distinctive relative given names into phonetic map too so relatives in free text/FHIR/notes are caught
        for rtok in self.relative_given_latin:
            if len(rtok) >= 4 and rtok not in _STOP_AND_CLINICAL_WORDS and rtok not in GENERIC_NAME_TOKENS:
                pk = phonetic_key(rtok)
                if pk and len(pk) >= 3:
                    self.given_phonetic_map.setdefault(pk, set()).add(rtok)
        all_given = self.given_tokens_latin | {t for t in self.relative_given_latin if len(t) >= 4}
        by_fc: dict[str, list[str]] = {}
        del1: dict[str, set[str]] = {}
        for tok in sorted(all_given):
            if tok:
                by_fc.setdefault(tok[0], []).append(tok)
                if len(tok) >= 4:
                    del1.setdefault(tok, set()).add(tok)
                    for idx in range(len(tok)):
                        d = tok[:idx] + tok[idx + 1:]
                        del1.setdefault(d, set()).add(tok)
        self.given_by_first_char = {k: tuple(v) for k, v in by_fc.items()}
        self.given_del1_map = del1
        self._given_cache.clear()


def _walk_json_for_registry(node: object, parent_key: str, reg: DatasetRegistry, in_clinical_sub: bool = False) -> None:
    if isinstance(node, dict):
        # Check if this dict is a non-patient entity (facility, panel, practitioner, etc.)
        rt = node.get("resourceType")
        if rt == "Practitioner":
            for nm in node.get("name") or []:
                if isinstance(nm, dict):
                    if isinstance(nm.get("text"), str):
                        reg.add_doctor(nm["text"])
                    parts = (nm.get("given") or []) + ([nm["family"]] if isinstance(nm.get("family"), str) else [])
                    if parts:
                        reg.add_doctor(" ".join(str(x) for x in parts))
            return
        if rt in ("Patient", "RelatedPerson"):
            is_rel = rt == "RelatedPerson"
            for nm in node.get("name") or []:
                if isinstance(nm, dict):
                    if isinstance(nm.get("text"), str):
                        reg.add_person_name(nm["text"], is_relative=is_rel)
                    parts = [str(x) for x in (nm.get("given") or []) if x]
                    if isinstance(nm.get("family"), str) and nm["family"]:
                        parts.append(nm["family"])
                    if parts:
                        reg.add_person_name(" ".join(parts), is_relative=is_rel)
            for ct in node.get("contact") or []:
                if isinstance(ct, dict) and isinstance(ct.get("name"), dict):
                    cn = ct["name"]
                    if isinstance(cn.get("text"), str):
                        reg.add_person_name(cn["text"], is_relative=True)
                    parts = [str(x) for x in (cn.get("given") or []) if x]
                    if isinstance(cn.get("family"), str) and cn["family"]:
                        parts.append(cn["family"])
                    if parts:
                        reg.add_person_name(" ".join(parts), is_relative=True)
            if not is_rel:
                for ident in node.get("identifier") or []:
                    if isinstance(ident, dict) and isinstance(ident.get("value"), str):
                        reg.add_mrn(ident["value"])
            for addr in node.get("address") or []:
                if isinstance(addr, dict):
                    if isinstance(addr.get("district"), str):
                        reg.add_district(addr["district"])
                    if isinstance(addr.get("city"), str):
                        reg.add_place(addr["city"])
            if isinstance(node.get("contained"), list):
                _walk_json_for_registry(node["contained"], "contained", reg, in_clinical_sub=False)
            return
        if isinstance(node.get("contained"), list):
            _walk_json_for_registry(node["contained"], "contained", reg, in_clinical_sub=False)

        # Standard non-FHIR JSON dicts
        pk_low = parent_key.casefold()
        is_deep_clin = in_clinical_sub or pk_low in ("panels", "results", "drugs", "tests", "vitals", "medications", "procedures")
        is_shallow_container = pk_low in ("facility", "wards", "hospital", "hospitals", "departments", "regions")
        # Handle structured name object: {"first": ..., "last": ..., "local": ...}
        if pk_low in ("name", "patient_name") and ("first" in node or "last" in node or "local" in node):
            parts = [str(node[k]).strip() for k in ("first", "middle", "last") if isinstance(node.get(k), str) and node[k].strip()]
            if parts:
                reg.add_person_name(" ".join(parts))
            if isinstance(node.get("local"), str) and node["local"].strip():
                reg.add_person_name(node["local"])
            return
        # Handle index dicts (by_name / by_uhid)
        if pk_low in ("by_name", "by_patient"):
            for k in node:
                if isinstance(k, str):
                    reg.add_person_name(k)
        elif pk_low in ("by_uhid", "by_mrn"):
            for k in node:
                if isinstance(k, str):
                    reg.add_mrn(k)

        node_keys_low = {k.casefold() for k in node if isinstance(k, str)}
        is_patient_shaped = bool(node_keys_low & {"mrn", "uhid", "patient_id", "pat_id", "dob", "birth_date", "birthdate", "phone", "mobile", "aadhaar", "aadhar", "abha", "age", "gender", "sex"})
        for k, v in node.items():
            kl = k.casefold()
            if isinstance(v, str) and v.strip():
                if kl in ("district", "jila", "zila"):
                    reg.add_district(v)
                elif kl in ("doctor", "referred_by", "ref_doctor", "consultant"):
                    reg.add_doctor(v)
                elif not is_deep_clin:
                    if kl in ("patient_name", "patient", "rogi", "full_name", "rogi_naam", "naam") or (
                        kl == "name" and not is_shallow_container and (pk_low in ("", "patient", "patients", "cases", "records", "visits", "rows", "items") or is_patient_shaped)
                    ):
                        reg.add_person_name(v)
                    elif kl in ("relative_name", "guardian", "guardian_name", "abhibhavak"):
                        reg.add_person_name(v, is_relative=True)
                    elif kl in ("uhid", "mrn", "patient_ref", "patient_id", "hospital_uhid", "reg_no", "pat_id"):
                        reg.add_mrn(v)
                    elif kl in ("village", "city", "town", "mohalla", "locality"):
                        reg.add_place(v)
            elif isinstance(v, (dict, list)):
                _walk_json_for_registry(v, k, reg, in_clinical_sub=is_deep_clin)
    elif isinstance(node, list):
        for item in node:
            _walk_json_for_registry(item, parent_key, reg, in_clinical_sub=in_clinical_sub)


def build_dataset_registry(ingested: list[IngestedFile]) -> DatasetRegistry:
    """Pass 1: Deterministically build dataset-wide name/MRN/place/district registry from structured fields."""
    reg = DatasetRegistry()
    # Pass 1A: Collect safe districts and doctors first so they are never polluted
    for inf in ingested:
        if inf.fmt in ("csv", "tsv") and inf.csv_rows and len(inf.csv_rows) >= 2:
            hdr, body = inf.csv_rows[0], inf.csv_rows[1:]
            ctypes = classify_columns(hdr, body)
            for ci, ct in enumerate(ctypes):
                if ct == "district":
                    for row in body:
                        if ci < len(row) and row[ci].strip():
                            reg.add_district(row[ci])
                elif ct == "doctor":
                    for row in body:
                        if ci < len(row) and row[ci].strip():
                            reg.add_doctor(row[ci])
        elif inf.fmt in ("json", "fhir") and inf.parsed_json is not None:
            _walk_json_for_registry(inf.parsed_json, "", reg)
        elif inf.fmt == "text":
            for m in _TXT_DIST_LBL_RE.finditer(inf.text):
                reg.add_district(m.group(1))

    # Pass 1B: Collect structured patient names, relatives, MRNs, and villages from CSV/TSV & text labels
    for inf in ingested:
        if inf.fmt in ("csv", "tsv") and inf.csv_rows and len(inf.csv_rows) >= 2:
            hdr, body = inf.csv_rows[0], inf.csv_rows[1:]
            ctypes = classify_columns(hdr, body)
            first_idx = [i for i, ct in enumerate(ctypes) if ct == "first_name"]
            last_idx = [i for i, ct in enumerate(ctypes) if ct == "last_name"]
            for row in body:
                if first_idx and last_idx:
                    fi, li = first_idx[0], last_idx[0]
                    fn = row[fi].strip() if fi < len(row) else ""
                    ln = row[li].strip() if li < len(row) else ""
                    if fn or ln:
                        reg.add_person_name(f"{fn} {ln}".strip())
                for ci, ct in enumerate(ctypes):
                    if ci >= len(row):
                        continue
                    val = row[ci].strip()
                    if not val:
                        continue
                    if ct == "name":
                        reg.add_person_name(val)
                    elif ct == "relative":
                        reg.add_person_name(val, is_relative=True)
                    elif ct == "mrn":
                        reg.add_mrn(val)
                    elif ct == "village":
                        reg.add_place(val)
        elif inf.fmt == "text":
            folded = fold_digits(inf.text)
            for m in _TXT_NAME_LBL_RE.finditer(folded):
                cand = m.group(1).strip(" .,;:-")
                if cand and not (cand[0].islower() and _CLINICAL_STATUS_GUARD_RE.match(cand)) and not is_non_patient_name_context(folded, m.start(1), cand):
                    reg.add_person_name(cand)
            for m in _TXT_REL_LBL_RE.finditer(folded):
                reg.add_person_name(m.group(1), is_relative=True)
            for m in _TXT_VILLAGE_LBL_RE.finditer(folded):
                reg.add_place(m.group(1))
            for m in _TXT_MRN_RE.finditer(folded):
                reg.add_mrn(m.group(1))

    reg.finalize()
    return reg


def extract_doc_local_names(text: str) -> tuple[set[str], set[str]]:
    """Extract labeled Devanagari and Latin names from a single document for intra-doc propagation."""
    deva_names: set[str] = set()
    latin_names: set[str] = set()
    folded = fold_digits(text)
    for pat in (_TXT_NAME_LBL_RE, _TXT_REL_LBL_RE):
        for m in pat.finditer(folded):
            val = m.group(1).strip(" .,;:-")
            if not val or re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?)\b", val, re.I):
                continue
            if pat is _TXT_NAME_LBL_RE and (
                (val[0].islower() and _CLINICAL_STATUS_GUARD_RE.match(val))
                or is_non_patient_name_context(folded, m.start(1), val)
            ):
                continue
            if has_devanagari(val):
                words = _WORD_DEVA_RE.findall(val)
                if words:
                    deva_names.add(" ".join(words))
                    for w in words:
                        if len(w) >= 3 and w not in _STOP_AND_CLINICAL_WORDS and w not in _HONORIFIC_DEVA_SET:
                            deva_names.add(w)
            else:
                other_words = _WORD_OTHER_SCRIPT_RE.findall(val)
                if other_words:
                    deva_names.add(" ".join(other_words))
                    for ow in other_words:
                        if len(ow) >= 2:
                            deva_names.add(ow)
                toks = normalize_name_tokens(val, strip_honorifics=True)
                if toks:
                    latin_names.add(" ".join(toks))
                    if len(toks[0]) >= 3 and toks[0] not in _STOP_AND_CLINICAL_WORDS and toks[0] not in GENERIC_NAME_TOKENS:
                        latin_names.add(toks[0])
    return deva_names, latin_names


def _token_matches_given(word_low: str, reg: DatasetRegistry, fuzzy: bool = True) -> bool:
    """Check whether a lowercase Latin word matches a known distinctive patient/relative given name (O(1) cached)."""
    cache_key = (word_low, fuzzy)
    cached = reg._given_cache.get(cache_key)
    if cached is not None:
        return cached
    res = _token_matches_given_uncached(word_low, reg, fuzzy)
    reg._given_cache[cache_key] = res
    return res


def _token_matches_given_uncached(word_low: str, reg: DatasetRegistry, fuzzy: bool = True) -> bool:
    if not word_low or word_low in _STOP_AND_CLINICAL_WORDS or word_low in GENERIC_NAME_TOKENS:
        if word_low != "asha":
            return False
    if word_low in reg.given_tokens_latin or (len(word_low) >= 4 and word_low in reg.relative_given_latin):
        return True
    if not fuzzy or len(word_low) < 4:
        return False
    pk = phonetic_key(word_low)
    if pk in reg.given_phonetic_map:
        if len(pk) >= 4:
            return True
        for cand in reg.given_phonetic_map[pk]:
            if edit_distance_leq(word_low, cand, 1):
                return True
    # Tight fuzzy check using O(len(word)) 1-edit deletion index (edit distance <= 1 on length >= 5, same first char)
    if len(word_low) >= 5 and pk:
        if reg.given_del1_map:
            fc = word_low[0]
            # Check exact deletion (cand is 1 char longer) + 1-char deletion of word_low (sub or cand 1 char shorter)
            cands = reg.given_del1_map.get(word_low)
            if cands:
                for cand in cands:
                    if cand[0] == fc and abs(len(cand) - len(word_low)) <= 1 and edit_distance_leq(word_low, cand, 1):
                        return True
            for idx in range(len(word_low)):
                d = word_low[:idx] + word_low[idx + 1:]
                cands = reg.given_del1_map.get(d)
                if cands:
                    for cand in cands:
                        if cand[0] == fc and abs(len(cand) - len(word_low)) <= 1 and edit_distance_leq(word_low, cand, 1):
                            return True
        else:
            for cand in reg.given_by_first_char.get(word_low[0], ()):
                if abs(len(cand) - len(word_low)) <= 1 and edit_distance_leq(word_low, cand, 1):
                    return True
    return False


def _token_matches_any_name_part(word_low: str, reg: DatasetRegistry) -> bool:
    if not word_low or word_low in _STOP_AND_CLINICAL_WORDS:
        if word_low != "asha":
            return False
    if word_low in reg.all_name_tokens_latin:
        return True
    pk = phonetic_key(word_low)
    if pk and pk in reg.all_token_phonetic_map and len(pk) >= 3:
        return True
    return False


def find_registry_spans(
    norm_text: str,
    reg: DatasetRegistry | None,
    doc_local_deva: set[str] | None = None,
    doc_local_latin: set[str] | None = None,
) -> list[CandidateSpan]:
    """Scan normalized text against DatasetRegistry + doc-local names using exact, fuzzy, phonetic, and honorific matching."""
    spans: list[CandidateSpan] = []
    if reg is None and not doc_local_deva and not doc_local_latin:
        return spans

    # 1. Exact MRNs from registry (O(len(text)) token scan + O(1) hash lookup; handles underscore sub-tokens)
    if reg and reg.mrns and any(ch.isdigit() for ch in norm_text):
        for m in _MRN_TOKEN_SCAN_RE.finditer(norm_text):
            raw_tok = m.group(0)
            if not any(ch.isdigit() for ch in raw_tok):
                continue
            low_tok = raw_tok.casefold()
            if low_tok in reg.mrns:
                spans.append(CandidateSpan(m.start(), m.end(), "MRN", 0.96, "PII", replacement="[ID]", source="registry"))
                continue
            if "_" in low_tok:
                pos = m.start()
                for part in raw_tok.split("_"):
                    if part and part.casefold() in reg.mrns:
                        spans.append(CandidateSpan(pos, pos + len(part), "MRN", 0.96, "PII", replacement="[ID]", source="registry"))
                    pos += len(part) + 1

    # 2. Devanagari matching (doc-local + dataset registry full names, given tokens, places, + honorifics)
    if has_devanagari(norm_text):
        deva_tokens = list(_WORD_DEVA_RE.finditer(norm_text))
        n_d = len(deva_tokens)
        i = 0
        local_deva = doc_local_deva or set()
        reg_full_d = reg.full_names_deva if reg else set()
        reg_given_d = reg.given_tokens_deva if reg else set()
        reg_places_d = reg.places_deva if reg else set()

        while i < n_d:
            matched = False
            # Try 3-word and 2-word Devanagari phrases (full names + optional honorific suffix)
            for k in (3, 2):
                if i + k <= n_d:
                    # Ensure adjacent words (only whitespace between)
                    gap_ok = all(norm_text[deva_tokens[j].end():deva_tokens[j + 1].start()].strip() == "" for j in range(i, i + k - 1))
                    if not gap_ok:
                        continue
                    phrase = " ".join(deva_tokens[j].group(0) for j in range(i, i + k))
                    if phrase in local_deva or phrase in reg_full_d:
                        s_pos = deva_tokens[i].start()
                        e_pos = deva_tokens[i + k - 1].end()
                        # Extend over trailing Devanagari honorific (जी/साहब/भाई/बहनजी)
                        if i + k < n_d and norm_text[e_pos:deva_tokens[i + k].start()].strip() == "" and deva_tokens[i + k].group(0) in _HONORIFIC_DEVA_SET:
                            e_pos = deva_tokens[i + k].end()
                            i += k + 1
                        else:
                            i += k
                        spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.91, "PII", replacement="[PERSON]", source="registry"))
                        matched = True
                        break
                    # Check transliterated 2-word phonetic match against Latin registry!
                    if k == 2 and reg:
                        w1, w2 = deva_tokens[i].group(0), deva_tokens[i + 1].group(0)
                        if w1 not in _STOP_AND_CLINICAL_WORDS and w2 not in _STOP_AND_CLINICAL_WORDS:
                            p1, p2 = phonetic_key(w1), phonetic_key(w2)
                            if (p1, p2) in reg.full_name_phonetic_pairs:
                                s_pos = deva_tokens[i].start()
                                e_pos = deva_tokens[i + 1].end()
                                spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.90, "PII", replacement="[PERSON]", source="registry"))
                                i += 2
                                matched = True
                                break
            if matched:
                continue

            # Single Devanagari word: doc-local, registry given name, transliterated given name, or village
            w = deva_tokens[i].group(0)
            s_pos, e_pos = deva_tokens[i].start(), deva_tokens[i].end()
            next_is_hon = (
                i + 1 < n_d
                and norm_text[e_pos:deva_tokens[i + 1].start()].strip() == ""
                and deva_tokens[i + 1].group(0) in _HONORIFIC_DEVA_SET
            )
            if w in local_deva or w in reg_given_d or (reg and len(w) >= 3 and _token_matches_given(canonical_latin_name(w), reg, fuzzy=True)):
                if next_is_hon:
                    e_pos = deva_tokens[i + 1].end()
                    i += 2
                else:
                    i += 1
                spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.87, "PII", replacement="[PERSON]", source="registry"))
                continue
            if w in reg_places_d:
                spans.append(CandidateSpan(s_pos, e_pos, "VILLAGE", 0.84, "PII", replacement="[VILLAGE]", source="registry"))
            i += 1

    # 2a. Kannada matching (full names, 3-way transliterated phonetic EN<->HI<->KN, given tokens, places, honorifics)
    if has_kannada(norm_text):
        kn_tokens = list(_WORD_KN_RE.finditer(norm_text))
        n_k = len(kn_tokens)
        i = 0
        local_kn = doc_local_deva or set()
        reg_full_k = reg.full_names_kn if reg else set()
        reg_given_k = reg.given_tokens_kn if reg else set()
        reg_places_k = reg.places_kn if reg else set()

        while i < n_k:
            matched_k = False
            for k in (3, 2):
                if i + k <= n_k:
                    gap_ok = all(norm_text[kn_tokens[j].end():kn_tokens[j + 1].start()].strip() == "" for j in range(i, i + k - 1))
                    if not gap_ok:
                        continue
                    phrase = " ".join(kn_tokens[j].group(0) for j in range(i, i + k))
                    if phrase in local_kn or phrase in reg_full_k:
                        s_pos = kn_tokens[i].start()
                        e_pos = kn_tokens[i + k - 1].end()
                        if i + k < n_k and norm_text[e_pos:kn_tokens[i + k].start()].strip() == "" and kn_tokens[i + k].group(0) in _HONORIFIC_KN_SET:
                            e_pos = kn_tokens[i + k].end()
                            i += k + 1
                        else:
                            i += k
                        spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.91, "PII", replacement="[PERSON]", source="registry"))
                        matched_k = True
                        break
                    if k == 2 and reg:
                        w1, w2 = kn_tokens[i].group(0), kn_tokens[i + 1].group(0)
                        if w1 not in _STOP_AND_CLINICAL_WORDS and w2 not in _STOP_AND_CLINICAL_WORDS:
                            p1, p2 = phonetic_key(w1), phonetic_key(w2)
                            if (p1, p2) in reg.full_name_phonetic_pairs:
                                s_pos = kn_tokens[i].start()
                                e_pos = kn_tokens[i + 1].end()
                                spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.90, "PII", replacement="[PERSON]", source="registry"))
                                i += 2
                                matched_k = True
                                break
            if matched_k:
                continue

            kw = kn_tokens[i].group(0)
            s_pos, e_pos = kn_tokens[i].start(), kn_tokens[i].end()
            next_is_hon_k = (
                i + 1 < n_k
                and norm_text[e_pos:kn_tokens[i + 1].start()].strip() == ""
                and kn_tokens[i + 1].group(0) in _HONORIFIC_KN_SET
            )
            if kw in local_kn or kw in reg_given_k or (reg and kw not in _STOP_AND_CLINICAL_WORDS and kw not in _HONORIFIC_KN_SET and len(kw) >= 3 and _token_matches_given(canonical_latin_name(kw), reg, fuzzy=True)):
                if next_is_hon_k:
                    e_pos = kn_tokens[i + 1].end()
                    i += 2
                else:
                    i += 1
                spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.87, "PII", replacement="[PERSON]", source="registry"))
                continue
            if kw in reg_places_k:
                spans.append(CandidateSpan(s_pos, e_pos, "VILLAGE", 0.84, "PII", replacement="[VILLAGE]", source="registry"))
            i += 1

    # 2b. Non-Latin / non-Devanagari / non-Kannada Unicode script exact propagation
    has_other_reg = bool(reg and (reg.other_script_tokens or reg.other_script_phrases))
    local_other = {x for x in (doc_local_deva or set()) if not has_devanagari(x) and not has_kannada(x)}
    if (has_other_reg or local_other) and any(ord(ch) >= 0x80 and not ("\u0900" <= ch <= "\u097f") and not ("\u0c80" <= ch <= "\u0cff") for ch in norm_text):
        other_tokens = list(_WORD_OTHER_SCRIPT_RE.finditer(norm_text))
        n_o = len(other_tokens)
        reg_oph = reg.other_script_phrases if reg else set()
        reg_otk = reg.other_script_tokens if reg else set()
        oi = 0
        while oi < n_o:
            matched_o = False
            for k in (3, 2):
                if oi + k <= n_o:
                    gap_ok = all(norm_text[other_tokens[j].end():other_tokens[j + 1].start()].strip() == "" for j in range(oi, oi + k - 1))
                    if not gap_ok:
                        continue
                    phr = " ".join(other_tokens[j].group(0) for j in range(oi, oi + k))
                    if phr in reg_oph or phr in local_other:
                        spans.append(CandidateSpan(other_tokens[oi].start(), other_tokens[oi + k - 1].end(), "PATIENT_NAME", 0.90, "PII", replacement="[PERSON]", source="registry"))
                        oi += k
                        matched_o = True
                        break
            if matched_o:
                continue
            ow = other_tokens[oi].group(0)
            if ow in reg_otk or ow in local_other:
                spans.append(CandidateSpan(other_tokens[oi].start(), other_tokens[oi].end(), "PATIENT_NAME", 0.87, "PII", replacement="[PERSON]", source="registry"))
            oi += 1

    # 3. Latin / Hinglish token-window scanning (full names, Mohd/Md variants, honorifics, fuzzy/phonetic)
    latin_tokens = list(_WORD_LATIN_RE.finditer(norm_text))
    n_l = len(latin_tokens)
    local_lat = doc_local_latin or set()
    i = 0
    while i < n_l:
        tok_raw = latin_tokens[i].group(0)
        tok_clean = re.sub(r"[^a-z]", "", strip_diacritics_latin(tok_raw).casefold())
        if not tok_clean:
            i += 1
            continue

        # Protect ALL-CAPS "ASHA" when not part of a known 2-word patient name
        is_allcaps_asha = (tok_raw == "ASHA")

        # Try 3-word and 2-word multi-token person names (exact, phonetic, Mohd/Md prefix, Last First)
        matched_multi = False
        if reg or local_lat:
            for k in (3, 2):
                if i + k > n_l:
                    continue
                # Adjacent tokens separated only by whitespace, comma, or dot-space
                gap_ok = all(
                    re.fullmatch(r"[\s,.-]{1,3}", norm_text[latin_tokens[j].end():latin_tokens[j + 1].start()]) is not None
                    for j in range(i, i + k - 1)
                )
                if not gap_ok:
                    continue
                raw_words = [latin_tokens[j].group(0) for j in range(i, i + k)]
                clean_words = [re.sub(r"[^a-z]", "", strip_diacritics_latin(w).casefold()) for w in raw_words]
                if any(not w for w in clean_words):
                    continue
                # Normalize Mohd/Md -> mohammad for lookup
                norm_words = ["mohammad" if w in ("md", "mohd", "mohammad", "mohammed", "muhammad", "muhammed") else w for w in clean_words]
                phrase = " ".join(norm_words)

                hit_kind = None
                if phrase in local_lat or (reg and phrase in reg.full_names_latin):
                    hit_kind = ("PATIENT_NAME", "[PERSON]", 0.92)
                elif reg and phrase in reg.relative_full_latin:
                    hit_kind = ("RELATIVE_NAME", "[RELATIVE]", 0.90)
                elif reg and k == 2:
                    # Check phonetic pair match (handles spelling variants & Mohd./Md. + name!)
                    p1, p2 = phonetic_key(norm_words[0]), phonetic_key(norm_words[1])
                    if (p1, p2) in reg.full_name_phonetic_pairs:
                        # Guard: don't match two stop/clinical words
                        if not (clean_words[0] in _STOP_AND_CLINICAL_WORDS and clean_words[1] in _STOP_AND_CLINICAL_WORDS):
                            if not (raw_words[0] == "ASHA" and clean_words[1] in ("worker", "workers", "karmi", "didi", "referral")):
                                hit_kind = ("PATIENT_NAME", "[PERSON]", 0.90)
                    # Check <KnownGiven> + <Honorific> (e.g. "<Given> ji", "<Given> behenji", "<Given> sahab")
                    if hit_kind is None and clean_words[1] in _HONORIFIC_LATIN_SET:
                        if _token_matches_given(norm_words[0], reg, fuzzy=True) or norm_words[0] in local_lat or norm_words[0] in reg.relative_given_latin:
                            if not (raw_words[0] == "ASHA" and clean_words[1] in ("didi", "worker", "workers")):
                                hit_kind = ("PATIENT_NAME", "[PERSON]", 0.90)
                    # Check fuzzy 2-word match against full_names_latin (both tokens within edit<=1)
                    if hit_kind is None and len(clean_words[0]) >= 3 and len(clean_words[1]) >= 3:
                        if _token_matches_given(norm_words[0], reg, fuzzy=True) and _token_matches_any_name_part(norm_words[1], reg):
                            hit_kind = ("PATIENT_NAME", "[PERSON]", 0.89)
                elif reg and k == 3 and norm_words[0] == "mohammad":
                    p1, p2 = phonetic_key(norm_words[1]), phonetic_key(norm_words[2])
                    if (p1, p2) in reg.full_name_phonetic_pairs or ("mhmd", p1) in reg.full_name_phonetic_pairs:
                        hit_kind = ("PATIENT_NAME", "[PERSON]", 0.91)

                if hit_kind is not None:
                    s_pos = latin_tokens[i].start()
                    e_pos = latin_tokens[i + k - 1].end()
                    # Extend over trailing honorific (e.g., "<First> <Last> ji")
                    if i + k < n_l:
                        gap_h = norm_text[e_pos:latin_tokens[i + k].start()]
                        next_w = re.sub(r"[^a-z]", "", latin_tokens[i + k].group(0).casefold())
                        if gap_h.strip() == "" and next_w in _HONORIFIC_LATIN_SET:
                            e_pos = latin_tokens[i + k].end()
                            i += k + 1
                        else:
                            i += k
                    else:
                        i += k
                    spans.append(CandidateSpan(s_pos, e_pos, hit_kind[0], hit_kind[2], "PII", replacement=hit_kind[1], source="registry"))
                    matched_multi = True
                    break

            if matched_multi:
                continue

        # Single Latin token match:
        # Must NOT be all-caps ASHA, must be distinctive given name (exact, doc-local, or tight fuzzy/phonetic)
        if not is_allcaps_asha:
            s_pos, e_pos = latin_tokens[i].start(), latin_tokens[i].end()
            # Check if token is followed by a trailing honorific already handled above; here check standalone
            # Standalone single token requires:
            # (a) in doc_local_latin, OR
            # (b) in reg.given_tokens_latin (exact or tight phonetic/fuzzy) AND length >= 4 (or Capitalized len >= 3)
            is_cap = tok_raw[0].isupper()
            if tok_clean in local_lat and tok_clean not in _STOP_AND_CLINICAL_WORDS:
                spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.87, "PII", replacement="[PERSON]", source="registry"))
                i += 1
                continue
            if reg and (len(tok_clean) >= 4 or (is_cap and len(tok_clean) >= 3)):
                if _token_matches_given(tok_clean, reg, fuzzy=(len(tok_clean) >= 5 or is_cap)):
                    # Extra guard for lowercase "asha": redact patient "Asha" (Title case) or "asha" with patient cue, never all-caps ASHA
                    if tok_clean == "asha" and not is_cap:
                        pass
                    else:
                        spans.append(CandidateSpan(s_pos, e_pos, "PATIENT_NAME", 0.85, "PII", replacement="[PERSON]", source="registry"))
                        i += 1
                        continue
            # Also check exact multi/single-word places_latin (only when >= 5 chars and Title-cased or after village/locality cue)
            if reg and len(tok_clean) >= 5 and is_cap and tok_clean in reg.places_latin and tok_clean not in _STOP_AND_CLINICAL_WORDS:
                spans.append(CandidateSpan(s_pos, e_pos, "VILLAGE", 0.82, "PII", replacement="[VILLAGE]", source="registry"))
                i += 1
                continue

        i += 1

    return spans
