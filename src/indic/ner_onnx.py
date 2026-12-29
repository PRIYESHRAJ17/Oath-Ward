"""Lazy-loaded INT8 ONNX Multilingual PII NER (`XLM-RoBERTa`) + always-on EN/HI/KN Contextual Frame NER.

Core boots in 0ms with zero heavy model download or `onnxruntime`/`tokenizers` import at startup.
When cached INT8 ONNX weights exist under `models/multilang_pii_ner/` (or `models/gliner_int8.onnx` /
`models/indicner_int8.onnx`), they are loaded lazily on first inference call with strict CPU execution,
clinical-span protection (never redacting Dr./ASHA/drugs/ICD-10/vitals), and calibrated confidences.
Degrades gracefully to deterministic EN/HI/KN contextual frame NER if weights are absent.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re

from src.detect.clinical import find_clinical_spans

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_WINDOW_TOKENS = 480
DEFAULT_WINDOW_STRIDE = 384
DEFAULT_TEMPERATURE = 1.0
_HIGH_PRECISION_UNCAPPED_KINDS = frozenset({"EMAIL", "ID", "PHONE"})
_UNAMBIGUOUS_CONF_THRESHOLD = 0.95

_GLOBAL_ONNX_CACHE_LOCK = threading.Lock()
_GLOBAL_ONNX_INFER_LOCK = threading.Lock()
_GLOBAL_ONNX_CACHE: dict[Path, tuple[Any, Any, dict[int, str], int, Any, Any]] = {}
_DYNAMIC_CLINICAL_CACHE_LOCK = threading.Lock()
_DYNAMIC_CLINICAL_WORDS_CACHE: frozenset[str] | None = None

_ONTOLOGY_STOPWORDS = frozenset({
    "in", "of", "by", "on", "at", "to", "or", "an", "as", "is", "no", "for", "and",
    "the", "per", "with", "without", "mass", "volume", "total", "presence", "panel",
    "serum", "plasma", "blood", "arterial", "pulse", "rate", "sq", "disease", "fever",
    "virus", "cell", "type", "syndrome", "essential", "chronic", "pulmonary",
})

_INDIAN_PIN_RE = re.compile(r"^[1-9\u0967-\u096f\u0ce7-\u0cef][0-9\u0966-\u096f\u0ce6-\u0cef]{5}$")
_LAB_PREFIX_RE = re.compile(r"(?i)(?:platelet[s]?|wbc|rbc|tlc|count|cells|plt|hb|hba1c|fbs|rbs|glucose|dose|mg|ml|ul)\s*[:=#-]?\s*$")
_DOSE_SUFFIX_RE = re.compile(
    r"(?i)^\s*(?:mg/dL|mmol/L|mEq/L|g/dL|gm/dL|ng/mL|pg/mL|U/L|IU/L|"
    r"milligrams?|micrograms?|millilit(?:er|re)s?|kilograms?|grams?|lit(?:er|re)s?|"
    r"international\s+units?|tablets?|capsules?|drops?|puffs?|percent|"
    r"mg|mcg|ug|ml|iu|mmhg|bpm)\b"
)
_PSN_TOKEN_RE = re.compile(r"\b(PSN-)([A-Za-z0-9]{4,24})\b")
_TRAILING_SURNAME_RE = re.compile(r" ([A-Z][a-z]{2,22})(?![A-Za-z0-9_]*[:=])")
_NON_SURNAME_WORDS = frozenset(
    {
        "the", "and", "with", "from", "near", "lives", "presented", "admitted", "diagnosed",
        "prescribed", "complaints", "history", "mobile", "phone", "age", "sex", "male", "female",
        "address", "district", "state", "hospital", "clinic", "ward", "room", "bed", "doctor",
        "dr", "mr", "mrs", "ms", "prof", "asha", "dengue", "malaria", "typhoid", "asthma",
        "diabetes", "hypertension", "tuberculosis", "fever", "cough", "pain", "platelet", "platelets",
        "tab", "tablet", "cap", "capsule", "inj", "injection", "syrup", "paracetamol", "metformin",
        "insulin", "amlodipine", "cefixime", "hydroxyurea", "rifampicin", "isoniazid", "dx", "rx", "bp",
    }
)


@dataclass(frozen=True)
class NERSpan:
    start: int
    end: int
    text: str
    kind: str
    confidence: float
    language: str
    source: str  # "onnx_multilang_pii_ner" | "onnx_gliner" | "onnx_indicner" | "contextual_frame"
    raw_conf: float | None = None
    onnx_ms: float | None = None


# Map XLM-RoBERTa multilingual PII NER labels -> canonical OathWard span kinds.
# Note: CITY/District is intentionally NOT masked here so epidemiological district-level
# surveillance geography (e.g. Mysuru, Bengaluru, Lucknow) is preserved per clinical policy.
_PII_LABEL_MAP: dict[str, str] = {
    "GIVENNAME": "PERSON",
    "SURNAME": "PERSON",
    "TELEPHONENUM": "PHONE",
    "EMAIL": "EMAIL",
    "IDCARDNUM": "ID",
    "SOCIALNUM": "ID",
    "TAXNUM": "ID",
    "DRIVERLICENSENUM": "ID",
    "PASSPORTNUM": "ID",
    "CREDITCARDNUMBER": "ID",
    "STREET": "ADDRESS",
    "BUILDINGNUM": "ADDRESS",
    "ZIPCODE": "PINCODE",
}

# Clinical/medical words that a general-domain multilingual NER must NEVER falsely flag as PII
_PROTECTED_CLINICAL_WORDS = frozenset(
    {
        "dengue", "malaria", "typhoid", "asthma", "diabetes", "hypertension", "tuberculosis",
        "paracetamol", "metformin", "insulin", "amlodipine", "rifampicin", "isoniazid",
        "cefixime", "hydroxyurea", "meropenem", "platelet", "platelets", "hba1c", "spo2",
        "hemoglobin", "creatinine", "bilirubin", "glucose", "patient", "doctor", "asha",
        "hospital", "clinic", "ward", "room", "bed", "male", "female", "fever", "cough",
        "pain", "syndrome", "disease", "sickle", "cell", "pulmonary", "essential", "type",
        "tab", "tablet", "cap", "capsule", "inj", "injection", "syrup", "dx", "rx", "bp",
        "psn", "redacted", "person", "phone", "aadhaar", "pan", "abha", "uhid", "mrn", "name",
        # Generic EN/HI/KN clinical role nouns (never personal names; avoid masking "Asha" which can be a given name)
        "pt", "nurse", "sister", "attendant", "paramedic", "clinician", "physician", "surgeon",
        "pharmacist", "technician", "midwife", "guardian", "relative",
        "rogi", "rogiya", "rogiyige", "mareez", "mareej", "mariz", "marij",
        "vaidya", "vaidyaru", "daktar", "beemar", "bimar", "parivar", "swajan",
        "रोगी", "रोगियों", "मरीज", "मरीज़", "डॉक्टर", "चिकित्सक", "नर्स", "परिजन", "सहायक",
        "ರೋಗಿ", "ರೋಗಿಯ", "ರೋಗಿಗೆ", "ವೈದ್ಯ", "ವೈದ್ಯರು", "ನರ್ಸ್", "ದಾದಿ",
        "डेंगू", "बुखार", "मलेरिया", "मधुमेह", "उपचार", "चिकित्सा", "दवा", "गोली", "खांसी", "दर्द",
        "ಜ್ವರ", "ಮಧುಮೇಹ", "ಚಿಕಿತ್ಸೆ", "ಡೆಂಗ್ಯೂ", "ಮಲೇರಿಯಾ", "ಔಷಧಿ", "ಮಾತ್ರೆ", "ಕೆಮ್ಮು", "ನೋವು",
    }
)

# Unlabeled trilingual contextual frames targeting unseen names without requiring explicit "Name:" labels
_CONTEXTUAL_FRAMES: list[tuple[str, str, float, re.Pattern[str]]] = [
    # English / Hinglish subject + clinical event frame (calibrated 0.74 -> HITL masked-by-default)
    (
        "PERSON",
        "en",
        0.74,
        re.compile(
            r"(?m)(?<![A-Za-z])(?:Mr\.?|Mrs\.?|Ms\.?|Patient|Pt\.?|Presented by|Brought by|Called by)\s+"
            r"(?!Dr\.?|Doctor|ASHA|Ward|Room|Hospital|Clinic|Name\b)([A-Z][a-z]{2,20}(?:\s+[A-Z][a-z]{2,20}){0,2})"
        ),
    ),
    (
        "PERSON",
        "hi",
        0.78,
        re.compile(
            r"(?<![\u0900-\u0963\u0966-\u096f\u0971-\u097f])(?!(?:डॉ|आशा|रोगी|मरीज|मरीज़|अस्पताल|वार्ड))([\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,20}(?:\s+[\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,20}){0,1})"
            r"(?=\s+(?:जी\s+को|को\s+(?:[\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,20}\s+)?(?:बुखार|दर्द|खांसी|मधुमेह|डेंगू|मलेरिया|अस्थमा|तपेदिक|संक्रमण)|ने\s+बताया|भर्ती\s+हुए|भर्ती\s+हुईं))"
        ),
    ),
    (
        "PERSON",
        "kn",
        0.78,
        re.compile(
            r"(?<![\u0c80-\u0cff])(?!(?:ಡಾ|ಆಶಾ|ರೋಗಿ|ಆಸ್ಪತ್ರೆ|ವೈದ್ಯರು))([\u0c80-\u0cff]{2,24}(?:\s+[\u0c80-\u0cff]{2,24}){0,1})"
            r"(?=\s+(?:ಅವರಿಗೆ\s+(?:[\u0c80-\u0cff]{2,20}\s+)?(?:ಜ್ವರ|ನೋವು|ಡೆಂಗ್ಯೂ|ಮಧುಮೇಹ|ಮಲೇರಿಯಾ|ಕೆಮ್ಮು)|ಅವರು\s+ಆಸ್ಪತ್ರೆಗೆ|ಅವರು\s+ಬಂದರು|ಅವರು\s+ದಾಖಲಾಗಿದ್ದಾರೆ))"
        ),
    ),
    # Kanglish / Hinglish honorific frame (calibrated 0.76 -> HITL masked-by-default)
    (
        "PERSON",
        "kn",
        0.76,
        re.compile(
            r"(?<![A-Za-z])(?!Dr|Doctor|Patient|Hospital|Clinic|Sister|Nurse|ASHA)"
            r"([A-Z][a-z]{2,22}(?:\s+[A-Z][a-z]{2,22}){0,1})\s+(?:avaru|avara|avarige)\b"
        ),
    ),
    (
        "PERSON",
        "hi",
        0.75,
        re.compile(
            r"(?<![A-Za-z])(?!Dr|Doctor|Patient|Hospital|Clinic|Sister|Nurse|ASHA)"
            r"([A-Z][a-z]{2,22}(?:\s+[A-Z][a-z]{2,22}){0,1})\s+(?:ji|sahab|saheb|behenji)\b"
        ),
    ),
    # Explicit bare-label Kannada/Hindi fallback frames (defense-in-depth when XLM-R emits 'O' on Indic names)
    (
        "PERSON",
        "kn",
        0.86,
        re.compile(
            r"(?:(?<![\u0c80-\u0cff])(?:ರೋಗಿಯ\s*ಹೆಸರು|ರೋಗಿ\s*ಹೆಸರು|ರೋಗಿ)|(?<!(?:ಆಸ್ಪತ್ರೆಯ?|ಔಷಧಿಯ?|ಕ್ಲಿನಿಕ್|ವೈದ್ಯರು|ವೈದ್ಯರ?)\s+)ಹೆಸರು)\s*[:=]\s*"
            r"(?!ಡಾ\.?|ವೈದ್ಯ|ಆಸ್ಪತ್ರೆ|[\d\[])"
            r"([\u0c80-\u0cff]{2,24}"
            r"(?:\s+(?!(?:ಅವರು|ಅವರ|ಅವರಿಗೆ|ವಯಸ್ಸು|ಲಿಂಗ|ವಿಳಾಸ|ಜ್ವರ|ಮೊಬೈಲ್)(?=$|[\s,.;:|।\u0964\u0965\u0970()]))"
            r"[\u0c80-\u0cff]{2,24}){0,2})"
        ),
    ),
    (
        "PERSON",
        "hi",
        0.86,
        re.compile(
            r"(?:(?<![\u0900-\u0963\u0966-\u096f\u0971-\u097f])(?:मरीज़\s*का\s*नाम|मरीज\s*का\s*नाम|रोगी\s*का\s*नाम|मरीज़|मरीज|रोगी)|(?<!(?:अस्पताल|चिकित्सालय|दवा|दवाई|डॉक्टर)(?:\s+(?:का|की|के))?\s+)नाम)\s*[:=]\s*"
            r"(?!डॉ\.?|चिकित्सक|अस्पताल|[\d\[])"
            r"([\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,20}"
            r"(?:\s+(?!(?:उम्र|आयु|लिंग|पता|मोबाइल|को|ने|के|की|का|है|था|थी|थे)(?=$|[\s,.;:|।\u0964\u0965\u0970()]))"
            r"[\u0900-\u0963\u0966-\u096f\u0971-\u097f]{2,20}){0,2})"
        ),
    ),
    # Uncertain standalone indirect identifier clue (occupation/unique role marker)
    (
        "INDIRECT_CLUE",
        "en",
        0.62,
        re.compile(
            r"(?i)\b(?:IPS|IAS|IFS|MLA|MP|DSP|SSP|judge|magistrate|mayor|commissioner|sarpanch)\s+(?:officer\s+)?(?:posted\s+in|of|from)\s+[A-Z][a-z]{3,20}\b"
        ),
    ),
]


def _resolve_ort_threads() -> int:
    """Resolve safe intra-op CPU thread count honoring OATHWARD_ORT_THREADS env override."""
    cpu_cnt = max(1, os.cpu_count() or 2)
    raw = os.environ.get("OATHWARD_ORT_THREADS", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed >= 1:
                return min(parsed, cpu_cnt)
        except ValueError:
            pass
    return min(4, max(1, cpu_cnt // 2))


def _get_protected_clinical_words() -> frozenset[str]:
    """Lazily merge static clinical guards with terms from ontology.py and clinical.py."""
    global _DYNAMIC_CLINICAL_WORDS_CACHE
    if _DYNAMIC_CLINICAL_WORDS_CACHE is not None:
        return _DYNAMIC_CLINICAL_WORDS_CACHE
    with _DYNAMIC_CLINICAL_CACHE_LOCK:
        if _DYNAMIC_CLINICAL_WORDS_CACHE is not None:
            return _DYNAMIC_CLINICAL_WORDS_CACHE
        merged = set(_PROTECTED_CLINICAL_WORDS)
        try:
            from src.clinical_ai.ontology import (  # noqa: PLC0415
                CONDITION_ONTOLOGY,
                DRUG_RXNORM_ONTOLOGY,
                LAB_LOINC_ONTOLOGY,
            )

            for table in (CONDITION_ONTOLOGY, LAB_LOINC_ONTOLOGY, DRUG_RXNORM_ONTOLOGY):
                for key, meta in table.items():
                    for tok in re.split(r"[\s/,;:()-]+", str(key)):
                        t = tok.strip().casefold()
                        if len(t) >= 3 and t not in _ONTOLOGY_STOPWORDS:
                            merged.add(t)
                    disp = str(meta.get("display") or "")
                    for tok in re.split(r"[\s/,;:()-]+", disp):
                        t = tok.strip().casefold()
                        if len(t) >= 3 and t not in _ONTOLOGY_STOPWORDS:
                            merged.add(t)
        except Exception:
            pass
        # Dynamically merge base Indian drug list from src/detect/clinical.py (no hardcoded copy)
        try:
            from src.detect.clinical import _BASE_INDIAN_DRUGS  # noqa: PLC0415

            for term in _BASE_INDIAN_DRUGS:
                for tok in re.split(r"[\s/-]+", str(term)):
                    t = tok.strip().casefold()
                    if len(t) >= 3 and t not in _ONTOLOGY_STOPWORDS:
                        merged.add(t)
        except Exception:
            pass
        merged.update({"bp", "dx", "rx", "tb"})
        # Merge curated safe eponym/symptom/acronym tokens matching src.detect.clinical patterns
        merged.update(
            {
                "parkinson", "addison", "alzheimer", "hodgkin", "guillain", "barre",
                "crohn", "graves", "cushing", "huntington", "hashimoto", "kawasaki",
                "raynaud", "sjogren", "babinski", "kernig", "brudzinski", "murphy",
                "mcburney", "apgar", "glasgow", "bukhar", "dard", "khansi", "ulti",
                "chakkar", "kamzori", "sujan", "dyspnea", "dyspnoea", "diarrhea",
                "diarrhoea", "edema", "oedema", "palpitations", "breathlessness",
                "vomiting", "nausea", "headache", "weakness", "giddiness", "dizziness",
                "itching", "bleeding", "nvbdcp", "ntep", "rntcp", "pmjay", "abdm",
                "snomed", "loinc",
            }
        )
        _DYNAMIC_CLINICAL_WORDS_CACHE = frozenset(merged)
        return _DYNAMIC_CLINICAL_WORDS_CACHE


def _calibrate_span_confidence(kind: str, raw_prob: float) -> float:
    """Keep unambiguous >0.95 EMAIL/ID/PHONE uncapped so only uncertain spans force HITL review."""
    if kind in _HIGH_PRECISION_UNCAPPED_KINDS and raw_prob > _UNAMBIGUOUS_CONF_THRESHOLD:
        return round(min(0.9999, max(0.0, raw_prob)), 4)
    return round(min(0.84, max(0.55, raw_prob * 0.85)), 3)


def calibrate_temperature(
    logits: Any,
    labels: Any,
    *,
    min_temp: float = 0.2,
    max_temp: float = 5.0,
    num_grid: int = 97,
) -> float:
    """Fit scalar temperature T > 0 minimizing multi-class NLL via coarse-to-fine grid search."""
    import numpy as np  # noqa: PLC0415

    lg = np.asarray(logits, dtype=np.float64)
    lb = np.asarray(labels, dtype=np.int64).reshape(-1)
    if lg.ndim == 3:
        lg = lg.reshape(-1, lg.shape[-1])
    if lg.ndim != 2 or len(lb) != lg.shape[0] or len(lb) == 0:
        raise ValueError("logits must have shape (N, C) matching labels of length N")

    valid_mask = (lb >= 0) & (lb < lg.shape[1])
    lg = lg[valid_mask]
    lb = lb[valid_mask]
    if len(lb) == 0:
        return 1.0

    row_idx = np.arange(len(lb))

    def _nll(temp: float) -> float:
        scaled = lg / temp
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        log_z = np.log(np.sum(np.exp(shifted), axis=-1))
        return float(-np.mean(shifted[row_idx, lb] - log_z))

    lo = max(0.05, float(min_temp))
    hi = max(lo + 0.05, float(max_temp))
    best_t = 1.0
    best_nll = _nll(1.0)

    # Stage 1: coarse linear grid
    grid = np.linspace(lo, hi, max(9, int(num_grid)))
    for cand in grid:
        val = _nll(float(cand))
        if val < best_nll:
            best_nll = val
            best_t = float(cand)

    # Stage 2: local refinement around best temperature
    step = (hi - lo) / max(1, len(grid) - 1)
    for _ in range(3):
        sub_lo = max(lo, best_t - step)
        sub_hi = min(hi, best_t + step)
        for cand in np.linspace(sub_lo, sub_hi, 25):
            val = _nll(float(cand))
            if val < best_nll:
                best_nll = val
                best_t = float(cand)
        step = (sub_hi - sub_lo) / 24.0

    return round(best_t, 4)


def evaluate_calibration(
    logits: Any,
    labels: Any,
    *,
    temperature: float = 1.0,
    num_bins: int = 10,
) -> dict[str, float]:
    """Compute NLL, accuracy, and Expected Calibration Error (ECE) at the given temperature."""
    import numpy as np  # noqa: PLC0415

    lg = np.asarray(logits, dtype=np.float64)
    lb = np.asarray(labels, dtype=np.int64).reshape(-1)
    if lg.ndim == 3:
        lg = lg.reshape(-1, lg.shape[-1])
    valid_mask = (lb >= 0) & (lb < lg.shape[1])
    lg = lg[valid_mask]
    lb = lb[valid_mask]
    if len(lb) == 0:
        return {"nll": 0.0, "ece": 0.0, "accuracy": 0.0, "temperature": float(temperature)}

    temp = max(0.05, float(temperature))
    scaled = lg / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    preds = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)
    accs = (preds == lb).astype(np.float64)
    row_idx = np.arange(len(lb))
    nll = float(-np.mean(np.log(np.clip(probs[row_idx, lb], 1e-12, 1.0))))

    ece = 0.0
    bins = np.linspace(0.0, 1.0, max(2, int(num_bins)) + 1)
    for b_i in range(len(bins) - 1):
        lo_b, hi_b = bins[b_i], bins[b_i + 1]
        in_bin = (confs >= lo_b) & (confs <= hi_b) if b_i == 0 else (confs > lo_b) & (confs <= hi_b)
        if np.any(in_bin):
            ece += (float(np.sum(in_bin)) / len(lb)) * abs(float(np.mean(accs[in_bin])) - float(np.mean(confs[in_bin])))

    return {
        "nll": round(nll, 5),
        "ece": round(ece, 5),
        "accuracy": round(float(np.mean(accs)), 5),
        "temperature": round(temp, 4),
    }


def _infer_span_lang(val: str) -> str:
    if any("\u0900" <= ch <= "\u097f" for ch in val):
        return "hi"
    if any("\u0c80" <= ch <= "\u0cff" for ch in val):
        return "kn"
    return "en"


class IndicNEREngine:
    """Zero-cold-start trilingual NER with real lazy-loaded INT8 ONNX Multilingual PII NER."""

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self.temperature = max(0.05, float(temperature))
        self.last_onnx_ms: float = 0.0
        self._lock = threading.Lock()
        self._pii_session: Any = None
        self._pii_tokenizer: Any = None
        self._pii_id2label: dict[int, str] = {}
        self._pii_pad_id: int = 1
        self._gliner_session: Any = None
        self._indicner_session: Any = None
        self._attempted_load = False

    def available_backends(self) -> dict[str, bool]:
        pii_dir = self.models_dir / "multilang_pii_ner"
        pii_exists = (
            (pii_dir / "model_int8.onnx").is_file()
            and (pii_dir / "tokenizer.json").is_file()
            and (pii_dir / "config.json").is_file()
        )
        gliner_exists = (self.models_dir / "gliner_int8.onnx").is_file()
        indic_exists = (self.models_dir / "indicner_int8.onnx").is_file()
        return {
            "contextual_frame": True,
            "onnx_multilang_pii_ner": pii_exists,
            "onnx_gliner": gliner_exists,
            "onnx_indicner": indic_exists,
        }

    def _lazy_load_onnx(self) -> None:
        if self._attempted_load:
            return
        with self._lock:
            if self._attempted_load:
                return
            try:
                cache_key = self.models_dir.resolve()
                with _GLOBAL_ONNX_CACHE_LOCK:
                    if cache_key in _GLOBAL_ONNX_CACHE:
                        (
                            self._pii_session,
                            self._pii_tokenizer,
                            self._pii_id2label,
                            self._pii_pad_id,
                            self._gliner_session,
                            self._indicner_session,
                        ) = _GLOBAL_ONNX_CACHE[cache_key]
                        return
                    try:
                        import onnxruntime as ort  # noqa: PLC0415
                    except ImportError:
                        return

                    ort_threads = _resolve_ort_threads()
                    sess_opts = ort.SessionOptions()
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    sess_opts.inter_op_num_threads = 1
                    sess_opts.intra_op_num_threads = ort_threads
                    sess_opts.log_severity_level = 3

                    pii_session: Any = None
                    pii_tokenizer: Any = None
                    pii_id2label: dict[int, str] = {}
                    pii_pad_id = 1
                    gliner_session: Any = None
                    indicner_session: Any = None

                    # 1. Real XLM-RoBERTa INT8 ONNX Multilingual PII NER (EN/HI/KN)
                    pii_dir = self.models_dir / "multilang_pii_ner"
                    model_file = pii_dir / "model_int8.onnx"
                    tok_file = pii_dir / "tokenizer.json"
                    cfg_file = pii_dir / "config.json"
                    if model_file.is_file() and tok_file.is_file() and cfg_file.is_file():
                        try:
                            from tokenizers import Tokenizer  # noqa: PLC0415

                            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                            id2label_raw = cfg.get("id2label") or {}
                            pii_id2label = {int(k): str(v) for k, v in id2label_raw.items()}
                            pii_pad_id = int(cfg.get("pad_token_id", 1))
                            pii_tokenizer = Tokenizer.from_file(str(tok_file))
                            pii_tokenizer.no_truncation()
                            pii_session = ort.InferenceSession(
                                str(model_file),
                                sess_options=sess_opts,
                                providers=["CPUExecutionProvider"],
                            )
                        except Exception:
                            pii_session = None
                            pii_tokenizer = None

                    # 2. Optional drop-in GLiNER / IndicNER ONNX models
                    gliner_path = self.models_dir / "gliner_int8.onnx"
                    if gliner_path.is_file():
                        try:
                            gliner_session = ort.InferenceSession(
                                str(gliner_path),
                                sess_options=sess_opts,
                                providers=["CPUExecutionProvider"],
                            )
                        except Exception:
                            gliner_session = None
                    indic_path = self.models_dir / "indicner_int8.onnx"
                    if indic_path.is_file():
                        try:
                            indicner_session = ort.InferenceSession(
                                str(indic_path),
                                sess_options=sess_opts,
                                providers=["CPUExecutionProvider"],
                            )
                        except Exception:
                            indicner_session = None

                    _GLOBAL_ONNX_CACHE[cache_key] = (
                        pii_session,
                        pii_tokenizer,
                        pii_id2label,
                        pii_pad_id,
                        gliner_session,
                        indicner_session,
                    )
                    self._pii_session = pii_session
                    self._pii_tokenizer = pii_tokenizer
                    self._pii_id2label = pii_id2label
                    self._pii_pad_id = pii_pad_id
                    self._gliner_session = gliner_session
                    self._indicner_session = indicner_session
            finally:
                # Publish completion ONLY after all sessions/tokenizers are assigned (thread-safe DCL).
                self._attempted_load = True

    def _chunk_token_sequence(
        self,
        all_ids: list[int],
        all_offsets: list[tuple[int, int]],
        window_size: int = DEFAULT_WINDOW_TOKENS,
        stride: int = DEFAULT_WINDOW_STRIDE,
    ) -> list[tuple[list[int], list[tuple[int, int]]]]:
        """Split a full non-truncated token sequence into overlapping sliding windows (<=480 tokens)."""
        if not all_ids:
            return []
        win = max(16, min(512, int(window_size)))
        step = max(8, min(win - 2, int(stride)))
        if len(all_ids) <= win:
            return [(all_ids, all_offsets)]

        bos_id = all_ids[0]
        eos_id = all_ids[-1]
        body_ids = all_ids[1:-1] if len(all_ids) > 2 else all_ids
        body_offsets = all_offsets[1:-1] if len(all_offsets) > 2 else all_offsets
        inner_win = win - 2
        chunks: list[tuple[list[int], list[tuple[int, int]]]] = []
        pos = 0
        while pos < len(body_ids):
            chunk_ids = [bos_id] + body_ids[pos : pos + inner_win] + [eos_id]
            chunk_offsets = [(0, 0)] + body_offsets[pos : pos + inner_win] + [(0, 0)]
            chunks.append((chunk_ids, chunk_offsets))
            if pos + inner_win >= len(body_ids):
                break
            pos += step
        return chunks

    def _decode_window_logits(
        self,
        logits: Any,
        win_offsets: list[tuple[int, int]],
        text_len: int,
    ) -> list[tuple[int, int, str, list[float]]]:
        """Apply temperature-scaled softmax + BIO decoding on one window's logits."""
        import numpy as np  # noqa: PLC0415

        scaled = logits / self.temperature
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        pred_ids = np.argmax(probs, axis=-1)
        pred_scores = np.max(probs, axis=-1)

        out: list[tuple[int, int, str, list[float]]] = []
        cur_start = -1
        cur_end = -1
        cur_kind = ""
        cur_scores: list[float] = []

        def _flush() -> None:
            nonlocal cur_start, cur_end, cur_kind, cur_scores
            if cur_kind and 0 <= cur_start < cur_end <= text_len:
                out.append((cur_start, cur_end, cur_kind, list(cur_scores)))
            cur_start, cur_end, cur_kind, cur_scores = -1, -1, "", []

        for tok_idx, (st, en) in enumerate(win_offsets):
            if st == en:
                _flush()
                continue
            label = self._pii_id2label.get(int(pred_ids[tok_idx]), "O")
            score = float(pred_scores[tok_idx])
            if label == "O" or "-" not in label:
                _flush()
                continue
            prefix, raw_type = label.split("-", 1)
            mapped_kind = _PII_LABEL_MAP.get(raw_type)
            if not mapped_kind:
                _flush()
                continue
            if prefix == "B" or mapped_kind != cur_kind or st > cur_end + 2:
                _flush()
                cur_start = st
                cur_end = en
                cur_kind = mapped_kind
                cur_scores = [score]
            else:
                cur_end = en
                cur_scores.append(score)
        _flush()
        return out

    def _postprocess_raw_entities(
        self,
        text: str,
        raw_entities: list[tuple[int, int, str, list[float]]],
        clinical_ranges: list[tuple[int, int]],
        min_confidence: float,
        onnx_ms: float,
    ) -> list[NERSpan]:
        """Expand subwords, merge adjacent spans, enforce clinical/PIN guards, and attach timings."""
        if not raw_entities:
            return []
        protected_words = _get_protected_clinical_words()
        raw_entities.sort(key=lambda item: (item[0], item[1]))

        def _is_word_char(ch: str) -> bool:
            if ch in "\u0964\u0965\u0970":
                return False
            return ch.isalnum() or ("\u0900" <= ch <= "\u097f") or ("\u0c80" <= ch <= "\u0cff")

        def _is_email_char(ch: str) -> bool:
            return ch.isalnum() or ch in "._%+-@"

        expanded_entities: list[tuple[int, int, str, float]] = []
        for st, en, kind, scores in raw_entities:
            avg_sc = float(sum(scores) / max(1, len(scores)))
            if kind == "EMAIL":
                es, ee = st, en
                while es > 0 and _is_email_char(text[es - 1]):
                    es -= 1
                while ee < len(text) and _is_email_char(text[ee]):
                    ee += 1
                while ee > es and text[ee - 1] in ".,;:!?)":
                    ee -= 1
                while es < ee and text[es] in ".,;:!?(":
                    es += 1
                if "@" in text[es:ee]:
                    st, en = es, ee
                else:
                    while st > 0 and _is_word_char(text[st - 1]):
                        st -= 1
                    while en < len(text) and _is_word_char(text[en]):
                        en += 1
            else:
                while st > 0 and _is_word_char(text[st - 1]):
                    st -= 1
                while en < len(text) and _is_word_char(text[en]):
                    en += 1
                while en > st and text[en - 1] in "\u0964\u0965\u0970":
                    en -= 1
                while st < en and text[st] in "\u0964\u0965\u0970":
                    st += 1
            if kind == "PERSON" and avg_sc >= 0.70:
                m_sur = _TRAILING_SURNAME_RE.match(text, en)
                if m_sur:
                    sur_tok = m_sur.group(1)
                    sur_st, sur_en = m_sur.start(1), m_sur.end(1)
                    if (
                        sur_tok.casefold() not in _NON_SURNAME_WORDS
                        and sur_tok.casefold() not in protected_words
                        and not any(not (sur_en <= cs or sur_st >= ce) for cs, ce in clinical_ranges)
                    ):
                        en = sur_en
            expanded_entities.append((st, en, kind, avg_sc))

        merged: list[tuple[int, int, str, float]] = []
        for st, en, kind, avg_sc in expanded_entities:
            if (
                merged
                and kind == merged[-1][2]
                and (
                    st <= merged[-1][1]
                    or (
                        kind == "PERSON"
                        and 0 <= st - merged[-1][1] <= 2
                        and text[merged[-1][1] : st].strip() == ""
                    )
                )
            ):
                prev_st, prev_en, prev_kind, prev_sc = merged[-1]
                merged[-1] = (prev_st, max(prev_en, en), prev_kind, max(prev_sc, avg_sc))
            else:
                merged.append((st, en, kind, avg_sc))

        spans: list[NERSpan] = []
        rounded_ms = round(onnx_ms, 3)
        for st, en, kind, conf in merged:
            if conf < min_confidence:
                continue
            val = text[st:en].strip()
            if len(val) < 2 or "[" in val or "]" in val:
                continue
            if val.upper().startswith("PSN-"):
                continue
            if any(not (en <= cs or st >= ce) for cs, ce in clinical_ranges):
                continue
            if re.fullmatch(r"[0-9\u0966-\u096f\u0ce6-\u0cef.,/\s-]+", val):
                prefix_ctx = text[max(0, st - 28) : st]
                suffix_ctx = text[en : min(len(text), en + 28)]
                if _LAB_PREFIX_RE.search(prefix_ctx) or _DOSE_SUFFIX_RE.search(suffix_ctx):
                    continue
            if kind == "PINCODE":
                compact_pin = re.sub(r"[\s-]+", "", val)
                if not _INDIAN_PIN_RE.match(compact_pin):
                    continue
            low_tokens = {w.strip(".,:;()").casefold() for w in val.split()}
            if low_tokens and low_tokens.issubset(protected_words):
                continue
            calibrated_conf = _calibrate_span_confidence(kind, conf)
            spans.append(
                NERSpan(
                    start=st,
                    end=en,
                    text=val,
                    kind=kind,
                    confidence=calibrated_conf,
                    language=_infer_span_lang(val),
                    source="onnx_multilang_pii_ner",
                    raw_conf=round(conf, 4),
                    onnx_ms=rounded_ms,
                )
            )
        return spans

    def _run_onnx_pii_batch(
        self,
        texts: list[str],
        clinical_ranges_list: list[list[tuple[int, int]]],
        *,
        min_confidence: float = 0.55,
        window_size: int = DEFAULT_WINDOW_TOKENS,
        stride: int = DEFAULT_WINDOW_STRIDE,
        batch_size: int = 8,
    ) -> list[list[NERSpan]]:
        """Run batched sliding-window INT8 ONNX XLM-R token classification with zero truncation."""
        if self._pii_session is None or self._pii_tokenizer is None or not texts:
            return [[] for _ in texts]
        import numpy as np  # noqa: PLC0415

        t_start = time.perf_counter()
        window_records: list[tuple[int, list[int], list[tuple[int, int]]]] = []
        with _GLOBAL_ONNX_INFER_LOCK:
            for doc_idx, text in enumerate(texts):
                if not text or not text.strip():
                    continue
                onnx_input_text = _PSN_TOKEN_RE.sub(lambda m: m.group(1) + ("0" * len(m.group(2))), text)
                full_enc = self._pii_tokenizer.encode(onnx_input_text)
                for chunk_ids, chunk_offsets in self._chunk_token_sequence(
                    full_enc.ids,
                    full_enc.offsets,
                    window_size=window_size,
                    stride=stride,
                ):
                    window_records.append((doc_idx, chunk_ids, chunk_offsets))

        if not window_records:
            return [[] for _ in texts]

        # Length-sort windows to minimize padding waste and dynamic-INT8 activation quantization drift
        window_records.sort(key=lambda item: len(item[1]))
        feed_names = {inp.name for inp in self._pii_session.get_inputs()}
        per_doc_raw: list[list[tuple[int, int, str, list[float]]]] = [[] for _ in texts]
        bs = max(1, int(batch_size))

        for start_i in range(0, len(window_records), bs):
            sub_batch = window_records[start_i : start_i + bs]
            max_len = max(len(item[1]) for item in sub_batch)
            b_size = len(sub_batch)
            input_ids = np.full((b_size, max_len), self._pii_pad_id, dtype=np.int64)
            attn_mask = np.zeros((b_size, max_len), dtype=np.int64)
            for row_i, (_doc_idx, c_ids, _c_offs) in enumerate(sub_batch):
                seq_len = len(c_ids)
                input_ids[row_i, :seq_len] = c_ids
                attn_mask[row_i, :seq_len] = 1
            feed: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
            }
            if "token_type_ids" in feed_names:
                feed["token_type_ids"] = np.zeros((b_size, max_len), dtype=np.int64)

            with _GLOBAL_ONNX_INFER_LOCK:
                batch_logits = self._pii_session.run(None, feed)[0]  # [B, seq_len, num_labels]

            for row_i, (doc_idx, c_ids, c_offs) in enumerate(sub_batch):
                doc_logits = batch_logits[row_i, : len(c_ids)]
                per_doc_raw[doc_idx].extend(
                    self._decode_window_logits(doc_logits, c_offs, len(texts[doc_idx]))
                )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self.last_onnx_ms = round(total_ms, 3)
        active_doc_count = len({doc_idx for doc_idx, _c_ids, _c_offs in window_records})
        per_doc_ms = total_ms / max(1, active_doc_count)

        results: list[list[NERSpan]] = []
        for doc_idx, text in enumerate(texts):
            results.append(
                self._postprocess_raw_entities(
                    text,
                    per_doc_raw[doc_idx],
                    clinical_ranges_list[doc_idx],
                    min_confidence=min_confidence,
                    onnx_ms=per_doc_ms,
                )
            )
        return results

    def _detect_onnx_pii_spans(
        self,
        text: str,
        clinical_ranges: list[tuple[int, int]],
        min_confidence: float = 0.55,
    ) -> list[NERSpan]:
        """Run real INT8 ONNX XLM-RoBERTa token classification with 480-token sliding windows."""
        return self._run_onnx_pii_batch(
            [text],
            [clinical_ranges],
            min_confidence=min_confidence,
        )[0]

    def _contextual_spans_for_text(
        self,
        text: str,
        clinical_ranges: list[tuple[int, int]],
    ) -> list[NERSpan]:
        spans: list[NERSpan] = []
        seen: set[tuple[int, int]] = set()
        for kind, lang, conf, pat in _CONTEXTUAL_FRAMES:
            for m in pat.finditer(text):
                grp = 1 if m.lastindex and m.lastindex >= 1 else 0
                s, e = m.start(grp), m.end(grp)
                if s >= e or (s, e) in seen:
                    continue
                if any(not (e <= cs or s >= ce) for cs, ce in clinical_ranges):
                    continue
                val = text[s:e].strip()
                if not val or val.startswith("["):
                    continue
                seen.add((s, e))
                spans.append(
                    NERSpan(
                        start=s,
                        end=e,
                        text=val,
                        kind=kind,
                        confidence=conf,
                        language=lang,
                        source="contextual_frame",
                        raw_conf=conf,
                        onnx_ms=None,
                    )
                )
        return spans

    def predict_batch(
        self,
        texts: list[str],
        *,
        use_onnx: bool = True,
        batch_size: int = 8,
        window_size: int = DEFAULT_WINDOW_TOKENS,
        stride: int = DEFAULT_WINDOW_STRIDE,
        min_confidence: float = 0.55,
    ) -> list[list[NERSpan]]:
        """Batch-windowed trilingual NER across multiple documents respecting 480-token windows."""
        if not texts:
            return []
        if use_onnx:
            self._lazy_load_onnx()

        clinical_ranges_list = [
            [(cs.start, cs.end) for cs in find_clinical_spans(t)] if t else []
            for t in texts
        ]
        onnx_batch: list[list[NERSpan]]
        if use_onnx and self._pii_session is not None:
            onnx_batch = self._run_onnx_pii_batch(
                texts,
                clinical_ranges_list,
                min_confidence=min_confidence,
                window_size=window_size,
                stride=stride,
                batch_size=batch_size,
            )
        else:
            onnx_batch = [[] for _ in texts]

        all_results: list[list[NERSpan]] = []
        for idx, text in enumerate(texts):
            if not text:
                all_results.append([])
                continue
            spans = self._contextual_spans_for_text(text, clinical_ranges_list[idx])
            for nsp in onnx_batch[idx]:
                if any(not (nsp.end <= ex.start or nsp.start >= ex.end) for ex in spans):
                    continue
                spans.append(nsp)
            spans.sort(key=lambda sp: (sp.start, -(sp.end - sp.start)))
            all_results.append(spans)
        return all_results

    def detect_spans(self, text: str, *, use_onnx: bool = True) -> list[NERSpan]:
        """Return calibrated candidate NER spans combining ONNX neural NER + EN/HI/KN contextual frames."""
        if not text:
            return []
        return self.predict_batch([text], use_onnx=use_onnx)[0]
