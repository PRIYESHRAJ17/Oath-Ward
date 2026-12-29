"""Clinical & non-PII preserve span extraction (R-82, R-84, R-85, R-86, Challenge-2 traps)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import regex as re

_TIMEOUT = 0.25

# Concise offline fallback list of common unitless Indian clinical drugs (NLEM / OTC).
# Never include ambiguous short tokens such as "pan" (collides with PAN ID).
_BASE_INDIAN_DRUGS: tuple[str, ...] = (
    "paracetamol", "acetaminophen", "metformin", "amlodipine", "azithromycin",
    "cefixime", "rifampicin", "isoniazid", "insulin", "atorvastatin",
    "hydroxyurea", "pantoprazole", "omeprazole", "rabeprazole", "esomeprazole",
    "amoxicillin", "amoxycillin", "clavulanate", "augmentin", "ceftriaxone",
    "cefuroxime", "cefpodoxime", "ciprofloxacin", "levofloxacin", "ofloxacin",
    "metronidazole", "doxycycline", "losartan", "telmisartan", "olmesartan",
    "atenolol", "metoprolol", "bisoprolol", "nebivolol", "ramipril", "enalapril",
    "furosemide", "frusemide", "torsemide", "spironolactone", "aspirin",
    "ecosprin", "clopidogrel", "rosuvastatin", "glimepiride", "glipizide",
    "sitagliptin", "vildagliptin", "empagliflozin", "dapagliflozin",
    "salbutamol", "levosalbutamol", "budesonide", "montelukast", "prednisolone",
    "dexamethasone", "hydrocortisone", "cetirizine", "levocetirizine",
    "fexofenadine", "ondansetron", "domperidone", "diclofenac", "aceclofenac",
    "ibuprofen", "naproxen", "tramadol", "dolo", "crocin", "combiflam",
    "calpol", "lactulose", "ranitidine", "famotidine", "thyroxine",
    "levothyroxine", "ethambutol", "pyrazinamide", "artesunate", "artemether",
    "lumefantrine", "chloroquine", "primaquine", "albendazole", "ivermectin",
    "fluconazole", "acyclovir", "meropenem", "piperacillin", "tazobactam",
    "vancomycin", "linezolid", "heparin", "enoxaparin", "warfarin", "digoxin",
    "amiodarone", "nitroglycerin", "sorbitrate", "isosorbide", "gabapentin",
    "pregabalin", "levetiracetam", "phenytoin", "carbamazepine", "escitalopram",
    "sertraline", "alprazolam", "clonazepam", "cholecalciferol", "folic acid",
    "ferrous sulfate", "cyanocobalamin",
)


@lru_cache(maxsize=1)
def _get_drug_pattern() -> re.Pattern[str]:
    """Lazily compile unitless Indian drug regex, augmenting from clinical ontology if available."""
    terms: set[str] = set(_BASE_INDIAN_DRUGS)
    try:
        from src.clinical_ai.ontology import DRUG_RXNORM_ONTOLOGY

        for k in DRUG_RXNORM_ONTOLOGY:
            tok = k.strip().casefold()
            if tok and len(tok) >= 4 and tok != "pan":
                terms.add(tok)
    except (ImportError, AttributeError):
        pass
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"(?i)(?<![A-Za-z])(?:" + "|".join(re.escape(t) for t in ordered) + r")(?![A-Za-z])")


# Protected clinical patterns (evaluated on normalized text)
_CLINICAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Clinician with Dr./Doctor/Prof./डॉ./ಡಾ. title (Latin + optional initials + Devanagari + Kannada)
    ("CLINICIAN", re.compile(r"(?<![A-Za-z])(?:Dr\.?|Doctor|Prof\.?)\s+(?:[A-Z]\.\s*){0,3}[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}")),
    ("CLINICIAN", re.compile(r"डॉ\.?\s*[\u0900-\u097f]+(?:\s+[\u0900-\u097f]+){0,2}")),
    ("CLINICIAN", re.compile(r"ಡಾ\.?\s*[\u0c80-\u0cff]+(?:\s+[\u0c80-\u0cff]+){0,2}")),
    # Clinical slash-abbreviations + following clinical phrase (never relation markers)
    ("CLIN_ABBREV", re.compile(r"(?i)\b(?:K/C/O|K/c/o|H/[oO]|R/[oO]|A/W|O/E|N/K/D/A|P/R)\b(?:\s+[^\n.;,]{1,40})?")),
    # C/O followed by symptom/clinical words (lowercase or known clinical nouns)
    ("CO_COMPLAINT", re.compile(
        r"(?i)\bC/O\s+(?:fever|cough|pain|chest\s+pain|abdominal\s+pain|body\s*ache|vomiting|nausea|"
        r"headache|diarrhoea|diarrhea|loose\s+stools?|breathlessness|dyspnoea|dyspnea|weakness|"
        r"giddiness|dizziness|swelling|edema|oedema|rash|itching|bleeding|burning|palpitations|"
        r"sob|uti|lrti|urti|bukhar|dard|khansi|ulti|chakkar|kamzori|sujan|pet\s+dard|sir\s+dard|"
        r"sans\s+phoolna|saans\s+phoolna|seene\s+me(?:in)?\s+dard|jwara|kemmu|usirata|tale\s+novu|kudre)(?:\s+[^\n.;,]{0,30})?"
    )),
    # Hinglish & Kanglish standalone symptom phrases (safe non-name clinical vocabulary)
    ("SYMPTOM_PHRASE", re.compile(
        r"(?i)(?<![A-Za-z])(?:"
        r"sa?ans\s+phoolna|sa?ans\s+phool\s+rahi(?:\s+hai)?|sa?ans\s+lene\s+me(?:in)?\s+takleef|"
        r"seene\s+me(?:in)?\s+dard|pet\s+dard|sir\s+dard|sar\s+dard|kamar\s+dard|badan\s+dard|gala\s+dard|"
        r"peshab\s+me(?:in)?\s+jalan|chakkar\s+aana|bhookh\s+nahi|neend\s+nahi|"
        r"bukhar|chakkar|khansi|kamzori|behoshi|jukham|zukam|"
        r"tale\s+novu|tala\s+novu|hotte\s+novu|edegalu\s+novu|ede\s+novu|angai\s+novu|kalu\s+novu|sharira\s+novu|"
        r"usirata\s+tondare|usirata|jwara|kemmu|vanti|bhedi|sustu|kudre"
        r")(?![A-Za-z])"
    )),
    # Eponyms (never person PII): English + Hindi + Kannada spellings
    ("EPONYM", re.compile(
        r"(?i)\b(?:Parkinson'?s|Addison'?s|Alzheimer'?s|Hodgkin'?s?|Non-?Hodgkin'?s?|Guillain-?Barre|"
        r"Crohn'?s|Down'?s?\s+syndrome|Graves'?\s+disease|Cushing'?s|Bell'?s\s+palsy|Huntington'?s|"
        r"Hashimoto'?s|Wilson'?s\s+disease|Kawasaki\s+disease|Raynaud'?s|Sjogren'?s|Babinski|"
        r"Kernig'?s|Brudzinski'?s|Murphy'?s\s+sign|McBurney'?s|Apgar|Glasgow\s+coma)(?:\s+disease|\s+syndrome)?\b"
    )),
    ("EPONYM", re.compile(
        r"(?<![\u0900-\u097f])(?:"
        r"पार्किंस(?:न(?:्स)?|ंस)|अल्(?:ज़|ज)ाइमर|एडिसन|नॉन-?हॉजकिन|हॉजकिन|गुइलेन-?बैरे|गिलेन-?बैरे|"
        r"क्रोहन|डाउन\s+सिंड्रोम|ग्रेव्स|कुशिंग|बेल्स?\s+पाल्सी|हंटिंगटन|हाशिमोटो|कावासाकी|"
        r"रेनॉड|शोग्रेन|बाबिनस्की|कर्निग|ब्रुड(?:ज़|ज)िंस्की|मर्फी\s+साइन|मैकबर्नी|अपगर|ग्लासगो\s+कोमा|"
        r"विल्सन\s+(?:रोग|बीमारी|सिंड्रोम|डिजीज)"
        r")(?:\s+(?:रोग|सिंड्रोम|बीमारी))?(?![\u0900-\u097f])"
    )),
    ("EPONYM", re.compile(
        r"(?<![\u0c80-\u0cff])(?:"
        r"ಪಾರ್ಕಿನ್ಸನ್|ಅಲ್\u200c?ಝೈಮರ್|ಅಲ್ಜೈಮರ್|ಎಡಿಸನ್|ಹಾಡ್ಜ್ಕಿನ್|ಗಿಲೆನ್-?ಬ್ಯಾರೆ|ಕ್ರೋನ್|"
        r"ಡೌನ್\s+ಸಿಂಡ್ರೋಮ್|ಗ್ರೇವ್ಸ್|ಕುಶಿಂಗ್|ಬೆಲ್ಸ್?\s+ಪಾಲ್ಸಿ|ಹಂಟಿಂಗ್ಟನ್|ಹಾಶಿಮೊಟೊ|"
        r"ಕವಾಸಾಕಿ|ರೇನಾಡ್|ಬ್ಯಾಬಿನ್ಸ್ಕಿ|ಕರ್ನಿಗ್|ಬ್ರುಡ್ಜಿನ್ಸ್ಕಿ|ಮರ್ಫಿ\s+ಸೈನ್|ಅಪ್ಗರ್|ಗ್ಲಾಸ್ಗೋ\s+ಕೋಮಾ|"
        r"ವಿಲ್ಸನ್\s+(?:ರೋಗ|ಕಾಯಿಲೆ|ಸಿಂಡ್ರೋಮ್)"
        r")(?:\s+(?:ರೋಗ|ಸಿಂಡ್ರೋಮ್|ಕಾಯಿಲೆ))?(?![\u0c80-\u0cff])"
    )),
    # Community health acronym ASHA ONLY in clinical/public-health context (NEVER a patient named "Asha")
    ("CONTEXT", re.compile(
        r"\bASHA\s+(?:workers?|karmi|didi|volunteers?|facilitators?|sangini|referrals?|follow-?ups?|register|programme|program|network|team|unit|kit|incentive|\(Accredited)\b|"
        r"\b(?:referred\s+by|brought\s+by|accompanied\s+by|via|through|with|from|local|village|by|and|or)\s+ASHA\b|"
        r"आशा\s*(?:कार्यकर्ता|बहू|दीदी|सहयोगिनी)|"
        r"ಆಶಾ\s*(?:ಕಾರ್ಯಕರ್ತೆ|ಕಾರ್ಯಕರ್ತೆಯರು|ಸಹಾಯಕಿ)|"
        r"\b(?:ICD-?10|ICD-?11|LOINC|SNOMED(?:-?CT)?|WHO|NVBDCP|NTEP|RNTCP|PMJAY|ABDM)\b"
    )),
    # LOINC/SNOMED numeric codes (context-prefixed) & canonical clinical panel headers
    ("PANEL_HEADER", re.compile(
        r"(?i)\b(?:LOINC\s*[:=#]?\s*\d{4,5}-\d|SNOMED(?:-?CT)?\s*[:=#]?\s*\d{6,18}|"
        r"HbA1c|Lipid\s+profile|Renal\s+function\s+test|Liver\s+function\s+test|"
        r"Thyroid\s+function\s+test|Complete\s+blood\s+count|NT-?proBNP|RT-?PCR|PT/INR|D-?dimer|"
        r"CBNAAT|GeneXpert|eGFR|UACR|HBsAg|Procalcitonin|Ferritin|Widal|Mantoux)\b"
    )),
    ("PANEL_HEADER", re.compile(
        r"(?<![A-Za-z])(?:CBC|LFT|RFT|KFT|ECG|USG|ABG|VBG|TFT|ESR|CRP|INR|APTT|VDRL|"
        r"HIV|HCV|TSH|FBS|PPBS|RBS|OGTT|BUN|SGOT|SGPT|ALP|GGT|LDH|CPK|BNP|"
        r"ECHO|EEG|EMG|NCV|HRCT|MRI|CXR|PFT|ELISA|NS1|AFB|GBP)(?![A-Za-z])"
    )),
    # Doses, frequencies, vitals, labs with units or explicit lab count labels, clinical ward/bed/room numbers
    ("FREQ", re.compile(r"(?<!\d)[01]-[01]-[01](?:-[01])?(?!\d)|(?i)\b(?:OD|BD|TDS|QID|HS|SOS|STAT|PRN)(?:\s*x\s*\d+\s*(?:days?|d|wks?|weeks?|months?))?\b")),
    ("DOSE_UNIT", re.compile(
        r"(?i)\b\d+(?:\.\d+)?\s*(?:"
        r"mg/dL|mmol/L|mEq/L|g/dL|gm/dL|ng/mL|pg/mL|U/L|IU/L|"
        r"milligrams?|micrograms?|millilit(?:er|re)s?|kilograms?|grams?|lit(?:er|re)s?|"
        r"international\s+units?|tablets?|capsules?|drops?|puffs?|percent|"
        r"mg|mcg|ug|ml|mL|IU|%|mmHg|bpm|/min|/uL|/cumm|lakhs?|g|F|C|°F|°C)\b"
        r"(?!\s+(?:Road|Rd|Marg|Street|St|Lane|Avenue|Ave|Cross|Layout)\b)"
    )),
    ("VITAL", re.compile(r"(?i)\b(?:BP\s*[:=]?\s*\d{2,3}/\d{2,3}|SpO2\s*[:=]?\s*\d{2,3}%?|Pulse\s*[:=]?\s*\d{2,3}(?:/min)?|PR\s*[:=]?\s*\d{2,3}|RR\s*[:=]?\s*\d{1,2}|Temp\s*[:=]?\s*\d{2,3}(?:\.\d+)?\s*°?[FC]?|Hb\s*[:=]?\s*\d{1,2}(?:\.\d+)?\s*g/dL|RBS\s*[:=]?\s*\d{2,4}\s*mg/dL|FBS\s*[:=]?\s*\d{2,4})")),
    ("LAB_VALUE", re.compile(r"(?i)\b(?:Platelet(?:s|\s+count)?|PLT|WBC|RBC|TLC)\s*[:=#-]?\s*\d{1,3}(?:,\d{3})+|\b(?:Platelet(?:s|\s+count)?|PLT|WBC|RBC|TLC)\s*[:=#-]?\s*\d{2,7}(?:\.\d+)?\b")),
    ("WARD", re.compile(r"(?i)\b(?:Ward|Room|Bed|ICU|NICU|PICU|CCU|OPD|IPD)\s*[A-Z]?-?\d+(?:\s*\([^)]+\))?")),
    ("ICD_CODE", re.compile(r"\b[A-TV-Z]\d{2}(?:\.\d{1,2})?\b")),
]


@dataclass(frozen=True)
class CandidateSpan:
    start: int
    end: int
    kind: str
    confidence: float
    family: str  # "CLINICAL" or "PII"
    replacement: str = ""
    checksum_valid: bool | None = None
    source: str = ""


def find_clinical_spans(norm_text: str) -> list[CandidateSpan]:
    """Return protected CLINICAL-KEEP candidate spans on normalized text."""
    spans: list[CandidateSpan] = []
    for kind, pat in _CLINICAL_PATTERNS:
        try:
            for m in pat.finditer(norm_text, timeout=_TIMEOUT):
                spans.append(CandidateSpan(m.start(), m.end(), kind, 0.95, "CLINICAL", source="clinical"))
        except TimeoutError:
            continue
    try:
        drug_pat = _get_drug_pattern()
        for m in drug_pat.finditer(norm_text, timeout=_TIMEOUT):
            spans.append(CandidateSpan(m.start(), m.end(), "CLIN_DRUG", 0.93, "CLINICAL", source="clinical_drug"))
    except TimeoutError:
        pass
    return spans
