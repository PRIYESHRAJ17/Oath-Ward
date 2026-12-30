"""Zero-Trust Multimodal Document Pipeline:
  - Crumpled camera-photo & handwritten Rx OpenCV cleaner (deskew, shadow removal, CLAHE)
  - Offline RapidOCR (EN/HI/KN) with lazy ONNX loading
  - Fail-closed handwritten header, stamp, letterhead, KMC/NMC reg & signature masking
  - QR/Barcode Link-Before-Destroy (extract UHID/ABHA -> link to PSN -> physically black-box)
  - True PyMuPDF vector + rasterized PDF redaction (strips hidden/invisible A15 text & XMP metadata)
  - LSB steganography scrubbing (A15) & C2PA PQ-signed Media Provenance Manifest (Add-on #6)
"""
from __future__ import annotations

import base64
import binascii
import difflib
import hashlib
import hmac
import importlib.util
import io
import logging
import math
import posixpath
import re
import secrets
import threading
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from src.indic.contextual_firewall import compute_diri_uniqueness
from src.multimodal.provenance import create_media_provenance_manifest
from src.sanitize.text import sanitize_embedded_text, sanitize_text_doc
from src.security.prompt_firewall import scan_and_neutralize_text, scrub_image_steganography

logger = logging.getLogger(__name__)
_INVISIBLE_TR_RE = re.compile(rb"(?<![0-9.])0*(?:3|7)\s+Tr\b")
_PDF_NUM = rb"[-+]?(?:\d+\.?\d*|\.\d+)"
_CM_OP_RE = re.compile(
    rb"(?<![0-9A-Za-z_])("
    + _PDF_NUM + rb")\s+("
    + _PDF_NUM + rb")\s+("
    + _PDF_NUM + rb")\s+("
    + _PDF_NUM + rb")\s+("
    + _PDF_NUM + rb")\s+("
    + _PDF_NUM + rb")\s+cm\b"
)
_CLIP_RECT_OP_RE = re.compile(
    rb"(?<![0-9A-Za-z_])"
    + _PDF_NUM + rb"\s+"
    + _PDF_NUM + rb"\s+("
    + _PDF_NUM + rb")\s+("
    + _PDF_NUM + rb")\s+re\s+W\*?\b"
)
_BT_BLOCK_RE = re.compile(rb"\bBT\b(.*?)\bET\b", re.DOTALL)
_TEXT_OP_RE = re.compile(
    rb"(?:"
    rb"(?P<td_x>" + _PDF_NUM + rb")\s+(?P<td_y>" + _PDF_NUM + rb")\s+T[dD]\b"
    rb"|(?P<tm_a>" + _PDF_NUM + rb")\s+(?P<tm_b>" + _PDF_NUM + rb")\s+"
    rb"(?P<tm_c>" + _PDF_NUM + rb")\s+(?P<tm_d>" + _PDF_NUM + rb")\s+"
    rb"(?P<tm_e>" + _PDF_NUM + rb")\s+(?P<tm_f>" + _PDF_NUM + rb")\s+Tm\b"
    rb"|(?P<draw>(?:[\)>]\s*(?:Tj|'|\"(?=\s|$))|\]\s*TJ))"
    rb")"
)


def _stream_has_hidden_pdf_ops(stream_bytes: bytes) -> bool:
    """Detect hidden PDF drawing ops: 3/7 Tr, degenerate/zero cm matrix, or zero-area clip rect."""
    if not stream_bytes:
        return False
    if _INVISIBLE_TR_RE.search(stream_bytes):
        return True
    for m in _CM_OP_RE.finditer(stream_bytes):
        a, b, c, d = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        det = abs(a * d - b * c)
        sx = math.hypot(a, b)
        sy = math.hypot(c, d)
        if det < 1e-4 or sx < 0.05 or sy < 0.05:
            return True
    for m in _CLIP_RECT_OP_RE.finditer(stream_bytes):
        w_val, h_val = abs(float(m.group(1))), abs(float(m.group(2)))
        if w_val < 0.5 or h_val < 0.5:
            return True
    return False


def _xobject_stream_text_outside_bbox(
    stream_bytes: bytes,
    bbox: tuple[float, float, float, float],
    *,
    tol: float = 2.0,
) -> bool:
    """Return True if a Form XObject places text draw operations strictly outside its own /BBox."""
    if not stream_bytes or b"BT" not in stream_bytes:
        return False
    bx0, by0, bx1, by1 = bbox
    lo_x, hi_x = min(bx0, bx1) - tol, max(bx0, bx1) + tol
    lo_y, hi_y = min(by0, by1) - tol, max(by0, by1) + tol
    for blk in _BT_BLOCK_RE.finditer(stream_bytes):
        lm_x = 0.0
        lm_y = 0.0
        for op in _TEXT_OP_RE.finditer(blk.group(1)):
            if op.group("td_x") is not None:
                lm_x += float(op.group("td_x"))
                lm_y += float(op.group("td_y"))
            elif op.group("tm_e") is not None:
                lm_x = float(op.group("tm_e"))
                lm_y = float(op.group("tm_f"))
            elif op.group("draw") is not None:
                if lm_x < lo_x or lm_x > hi_x or lm_y < lo_y or lm_y > hi_y:
                    return True
    return False


class EncryptedDocumentError(ValueError):
    """Raised immediately (fail-closed) when an encrypted / password-protected PDF, DOCX, or XLSX is ingested."""


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_OCR_LOCK = threading.Lock()
_OCR_INFER_LOCK = threading.Lock()
_OCR_ENGINE: Any = None
_INDIC_REC_CACHE: dict[Path, dict[str, _IndicONNXTextRecognizer]] = {}
_DOC_NER_LOCK = threading.Lock()
_DOC_NER_ENGINE: Any = None

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_KANNADA_RE = re.compile(r"[\u0c80-\u0cff]")
_INDIC_CLINICAL_STEM_RE = re.compile(
    r"(?:डेंग|बुख|मलेर|मधुम|रक्तचाप|उपच|चिकि|दवा|गोली|इंजेक्शन|खांस|दर्द|अस्पताल|वार्ड|तपेदिक|दमा|"
    r"ಜ್ವರ|ಮಧು|ಚಿಕಿ|ಡೆಂಗ|ಮಲೇ|ಔಷಧ|ಮಾತ್ರೆ|ರಕ್ತ|ಕೆಮ್ಮು|ನೋವು|ಆಸ್ಪತ್ರೆ|ವಾರ್ಡ್|ಕ್ಷಯ|ಅಸ್ತಮ|"
    r"डॉ\.?|ಡಾ\.?|आशा|ಆಶಾ)"
)


def _get_doc_ner_engine() -> Any:
    global _DOC_NER_ENGINE
    if _DOC_NER_ENGINE is None:
        with _DOC_NER_LOCK:
            if _DOC_NER_ENGINE is None:
                from src.indic.ner_onnx import IndicNEREngine  # noqa: PLC0415

                _DOC_NER_ENGINE = IndicNEREngine()
    return _DOC_NER_ENGINE


def _apply_ner_and_diri(text: str) -> tuple[str, int]:
    """Apply offline INT8 ONNX NER + DIRI indirect-PII abstraction to a text span."""
    ner_spans = _get_doc_ner_engine().detect_spans(text, use_onnx=True)
    buf = text
    hits = 0
    if ner_spans:
        accepted = []
        for sp in ner_spans:
            if accepted and sp.start < accepted[-1].end:
                continue
            accepted.append(sp)
        for sp in sorted(accepted, key=lambda s: s.start, reverse=True):
            buf = buf[: sp.start] + f"[{sp.kind}]" + buf[sp.end :]
            hits += 1
    diri = compute_diri_uniqueness(buf)
    if diri.abstracted_count > 0:
        buf = diri.sanitized_text
        hits += diri.abstracted_count
    return buf, hits

_STAMP_LETTERHEAD_RE = re.compile(
    r"(?i)\b(?:kmc|nmc|mci|reg\.?\s*no|registration\s*no|stamp|signature|signed\s+by|"
    r"letterhead|gstin|cin\b|license\s*no|ph\.?\s*no|mob\.?\s*no|tel\.?\s*no|"
    r"uhid|mrn|abha|aadhaar|patient\s+name|name\s*:|address\s*:|w/o|s/o|d/o)\b|"
    r"(?:ರೋಗಿ?ಯ?\s*ಹೆಸರು|ಹೆಸರು\s*[:ಃ]|ಮೊಬೈಲ್|ವೊಬ[^\s:]{0,4}\s*[:ಃ]|ವಿಳಾಸ|ಆಧಾರ್|"
    r"मरीज\s*का\s*नाम|रोगी\s*का\s*नाम|नाम\s*[:ः]|मोबाइल|पता\s*[:ः]|आधार)|"
    r"(?:[0-9\u0966-\u096f\u0ce6-\u0cef]{8,14})"
)
_QR_ID_RE = re.compile(
    r"(?i)(?:uhid|mrn|abha|id|patient_id)\s*[:=]\s*([A-Za-z0-9/_-]{4,32})|"
    r"\b(\d{2}-\d{4}-\d{4}-\d{4}|\d{14}|[A-Z]{2,5}-\d{2,4}-\d{4,8})\b"
)
_WORD_CHAR_CLASS = r"0-9A-Za-z_\u0900-\u097f\u0c80-\u0cff"

# Standard Code-128 module widths (bar, space, bar, space, bar, space[, bar] for Stop=106).
_CODE128_PATTERNS: tuple[str, ...] = (
    "212222", "222122", "222221", "121223", "121322", "131222", "122213", "122312", "132212", "221213",
    "221312", "231212", "112232", "122132", "122231", "113222", "123122", "123221", "223211", "221132",
    "221231", "213212", "223112", "312131", "311222", "321122", "321221", "312212", "322112", "322211",
    "212123", "212321", "232121", "111323", "131123", "131321", "112313", "132113", "132311", "211313",
    "231113", "231311", "112133", "112331", "132131", "113123", "113321", "133121", "313121", "211331",
    "231131", "213113", "213311", "213131", "311123", "311321", "331121", "312113", "312311", "332111",
    "314111", "221411", "431111", "111224", "111422", "121124", "121421", "141122", "141221", "112214",
    "112412", "122114", "122411", "142112", "142211", "241211", "221114", "413111", "241112", "134111",
    "111242", "121142", "121241", "114212", "124112", "124211", "411212", "421112", "421211", "212141",
    "214121", "412121", "111143", "111341", "131141", "114113", "114311", "411113", "411311", "113141",
    "114131", "311141", "411131", "211412", "211214", "211232", "2331112",
)
_CODE128_MAP: dict[tuple[int, ...], int] = {
    tuple(int(c) for c in pat): idx for idx, pat in enumerate(_CODE128_PATTERNS[:106])
}
_CODE128_STOP: tuple[int, ...] = tuple(int(c) for c in _CODE128_PATTERNS[106])

# Standard Code-39 patterns (9 elements: 5 bars, 4 spaces; 0=narrow, 1=wide).
_CODE39_PATTERNS: dict[str, str] = {
    "0": "000110100", "1": "100100001", "2": "001100001", "3": "101100000", "4": "000110001",
    "5": "100110000", "6": "001110000", "7": "000100101", "8": "100100100", "9": "001100100",
    "A": "100001001", "B": "001001001", "C": "101001000", "D": "000011001", "E": "100011000",
    "F": "001011000", "G": "000001101", "H": "100001100", "I": "001001100", "J": "000011100",
    "K": "100000011", "L": "001000011", "M": "101000010", "N": "000010011", "O": "100010010",
    "P": "001010010", "Q": "000000111", "R": "100000110", "S": "001000110", "T": "000010110",
    "U": "110000001", "V": "011000001", "W": "111000000", "X": "010010001", "Y": "110010000",
    "Z": "011010000", "-": "010000101", ".": "110000100", " ": "011000100", "$": "010101000",
    "/": "010100010", "+": "010001010", "%": "000101010", "*": "010010100",
}
_CODE39_REV: dict[str, str] = {v: k for k, v in _CODE39_PATTERNS.items()}

# Standard EAN-13 L/G/R module-run encodings (4 runs summing to 7 modules).
_EAN13_L: dict[tuple[int, int, int, int], str] = {
    (3, 2, 1, 1): "0", (2, 2, 2, 1): "1", (2, 1, 2, 2): "2", (1, 4, 1, 1): "3", (1, 1, 3, 2): "4",
    (1, 2, 3, 1): "5", (1, 1, 1, 4): "6", (1, 3, 1, 2): "7", (1, 2, 1, 3): "8", (3, 1, 1, 2): "9",
}
_EAN13_G: dict[tuple[int, int, int, int], str] = {k[::-1]: v for k, v in _EAN13_L.items()}
_EAN13_R: dict[tuple[int, int, int, int], str] = dict(_EAN13_L)
_EAN13_PARITY: dict[str, str] = {
    "LLLLLL": "0", "LLGLGG": "1", "LLGGLG": "2", "LLGGGL": "3", "LGLLGG": "4",
    "LGGLLG": "5", "LGGGLL": "6", "LGLGLG": "7", "LGLGGL": "8", "LGGLGL": "9",
}


class _IndicONNXTextRecognizer:
    """Lightweight offline PaddleOCR PP-OCRv3 ONNX text-line recognizer for Devanagari (HI) & Kannada (KN)."""

    def __init__(self, onnx_path: Path, dict_path: Path, script: str) -> None:
        import onnxruntime as ort  # noqa: PLC0415

        self.script = script
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        self.img_height = int(in_shape[2]) if len(in_shape) >= 3 and isinstance(in_shape[2], int) else 48
        out_shape = self.session.get_outputs()[0].shape
        num_classes = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else 0

        raw_chars = dict_path.read_text(encoding="utf-8").splitlines()
        # Index 0 is CTC blank; append trailing space class when model uses_space_char=True (num_classes == len+2)
        self.charset = ["<blank>"] + raw_chars
        if num_classes == len(self.charset) + 1:
            self.charset.append(" ")

    def _preprocess_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        import cv2  # noqa: PLC0415

        img_h = self.img_height
        max_wh = max((c.shape[1] / max(1.0, float(c.shape[0])) for c in crops), default=1.0)
        target_w = max(32, min(1600, int(math.ceil(img_h * max_wh))))
        batch = np.zeros((len(crops), 3, img_h, target_w), dtype=np.float32)
        for idx, crop in enumerate(crops):
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            h, w = crop.shape[:2]
            rw = max(1, min(target_w, int(math.ceil(img_h * (w / max(1.0, float(h)))))))
            resized = cv2.resize(crop, (rw, img_h), interpolation=cv2.INTER_CUBIC)
            norm = (resized.astype(np.float32).transpose(2, 0, 1) / 255.0 - 0.5) / 0.5
            batch[idx, :, :, :rw] = norm
        return batch

    def __call__(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        batch = self._preprocess_batch(crops)
        preds = self.session.run(None, {self.input_name: batch})[0]
        results: list[tuple[str, float]] = []
        n_chars = len(self.charset)
        for sample in preds:
            indices = np.argmax(sample, axis=-1)
            probs = np.max(sample, axis=-1)
            chars: list[str] = []
            confs: list[float] = []
            prev = -1
            for t_idx, cls_id in enumerate(indices):
                cid = int(cls_id)
                if cid != 0 and cid != prev and cid < n_chars:
                    chars.append(self.charset[cid])
                    confs.append(float(probs[t_idx]))
                prev = cid
            text = "".join(chars).strip()
            mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
            results.append((text, mean_conf))
        return results


def get_indic_ocr_status(models_dir: Path | None = None) -> dict[str, bool]:
    """Check whether offline Devanagari (HI) and Kannada (KN) ONNX OCR models are cached locally."""
    ocr_dir = (models_dir or MODELS_DIR) / "ocr_indic"
    rapid_present = importlib.util.find_spec("rapidocr_onnxruntime") is not None
    return {
        "rapidocr_en": rapid_present,
        "onnx_devanagari_hi": (ocr_dir / "devanagari_rec.onnx").is_file() and (ocr_dir / "devanagari_dict.txt").is_file(),
        "onnx_kannada_kn": (ocr_dir / "kannada_rec.onnx").is_file() and (ocr_dir / "kannada_dict.txt").is_file(),
    }


def _get_ocr_engine() -> Any:
    """Lazy-load offline RapidOCR ONNX engine on first multimodal call (returns None if uninstalled)."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                except ImportError as exc:
                    logger.debug("rapidocr_onnxruntime not installed; OCR skipped: %s", exc)
                    return None

                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _get_indic_recognizers(models_dir: Path | None = None) -> dict[str, _IndicONNXTextRecognizer]:
    """Lazy-load offline Devanagari (HI) & Kannada (KN) PP-OCRv3 ONNX recognizers if cached (path-keyed)."""
    ocr_dir = ((models_dir or MODELS_DIR) / "ocr_indic").resolve()
    if ocr_dir in _INDIC_REC_CACHE:
        return _INDIC_REC_CACHE[ocr_dir]
    with _OCR_LOCK:
        if ocr_dir in _INDIC_REC_CACHE:
            return _INDIC_REC_CACHE[ocr_dir]
        loaded: dict[str, _IndicONNXTextRecognizer] = {}
        for lang_code, prefix in (("hi", "devanagari"), ("kn", "kannada")):
            m_path = ocr_dir / f"{prefix}_rec.onnx"
            d_path = ocr_dir / f"{prefix}_dict.txt"
            if m_path.is_file() and d_path.is_file():
                try:
                    loaded[lang_code] = _IndicONNXTextRecognizer(m_path, d_path, script=lang_code)
                except Exception as exc:
                    logger.debug("Failed to load Indic OCR recognizer %s: %s", lang_code, exc)
                    continue
        _INDIC_REC_CACHE[ocr_dir] = loaded
        return loaded


def _score_ocr_candidate(text: str, conf: float, script: str) -> float:
    """Rank EN / HI (Devanagari) / KN (Kannada) candidates per detected text box (zero Chinese false hits)."""
    cleaned = text.strip()
    if not cleaned:
        return -1.0
    n_tot = max(1, len(cleaned))
    cjk_count = len(_CJK_RE.findall(cleaned))
    hi_count = len(_DEVANAGARI_RE.findall(cleaned))
    kn_count = len(_KANNADA_RE.findall(cleaned))
    ascii_alnum = sum(1 for ch in cleaned if ch.isascii() and ch.isalnum())

    if script == "en":
        # OathWard strictly supports EN/HI/KN; CJK output from ch_PP-OCRv3 means it misread an Indic line!
        if cjk_count > 0:
            return conf * (0.12 if cjk_count >= 2 else 0.35)
        if ascii_alnum / n_tot >= 0.45:
            return conf + 0.18
        return conf

    if script == "hi":
        if hi_count >= 2 and conf >= 0.50:
            return conf + 0.20 * min(1.0, hi_count / 4.0)
        return conf * 0.65

    if script == "kn":
        if kn_count >= 2 and conf >= 0.50:
            return conf + 0.20 * min(1.0, kn_count / 4.0)
        return conf * 0.65

    return conf


def run_multilingual_indic_ocr(
    image_bgr: np.ndarray,
    *,
    models_dir: Path | None = None,
) -> tuple[list[tuple[Any, str, float, str]], dict[str, bool]]:
    """Run offline 3-script OCR (English + Devanagari Hindi + Kannada) on an image.

    Detects text boxes once via RapidOCR DBNet (skipping the Chinese 180-deg angle classifier
    which mis-flips Devanagari shirorekha top-bars), then scores each crop across English,
    Devanagari ONNX, and Kannada ONNX recognizers.
    """
    ocr = _get_ocr_engine()
    if ocr is None:
        return [], {
            "rapidocr_en": False,
            "onnx_devanagari_hi": False,
            "onnx_kannada_kn": False,
        }
    indic_recs = _get_indic_recognizers(models_dir=models_dir)
    active_models = {
        "rapidocr_en": True,
        "onnx_devanagari_hi": "hi" in indic_recs,
        "onnx_kannada_kn": "kn" in indic_recs,
    }

    with _OCR_INFER_LOCK:
        dt_boxes, _ = ocr.text_detector(image_bgr)
        if dt_boxes is None or len(dt_boxes) < 1:
            return [], active_models

        dt_boxes = ocr.sorted_boxes(dt_boxes)
        crops = ocr.get_crop_img_list(image_bgr, dt_boxes)

        en_res, _ = ocr.text_recognizer(crops)
        hi_res = indic_recs["hi"](crops) if "hi" in indic_recs else None
        kn_res = indic_recs["kn"](crops) if "kn" in indic_recs else None

    merged: list[tuple[Any, str, float, str]] = []
    for idx, box in enumerate(dt_boxes):
        en_txt, en_conf = str(en_res[idx][0]), float(en_res[idx][1])
        candidates: list[tuple[float, str, float, str]] = [
            (_score_ocr_candidate(en_txt, en_conf, "en"), en_txt, en_conf, "en")
        ]
        if hi_res is not None:
            hi_txt, hi_conf = hi_res[idx]
            candidates.append((_score_ocr_candidate(hi_txt, hi_conf, "hi"), hi_txt, hi_conf, "hi"))
        if kn_res is not None:
            kn_txt, kn_conf = kn_res[idx]
            candidates.append((_score_ocr_candidate(kn_txt, kn_conf, "kn"), kn_txt, kn_conf, "kn"))

        best_score, best_txt, best_conf, best_script = max(candidates, key=lambda c: c[0])
        if best_txt.strip() and best_conf >= 0.25:
            merged.append((box.tolist() if hasattr(box, "tolist") else box, best_txt.strip(), best_conf, best_script))
    return merged, active_models


def _indic_box_padding(box_h: int, script: str, text_val: str) -> tuple[int, int, int, int]:
    """Compute script-aware (left, top, right, bottom) padding to protect shirorekha, matras & ottakshara."""
    has_kn = script == "kn" or bool(_KANNADA_RE.search(text_val))
    has_hi = script == "hi" or bool(_DEVANAGARI_RE.search(text_val))
    if has_kn:
        px = max(5, int(math.ceil(box_h * 0.10)))
        pt = max(6, int(math.ceil(box_h * 0.25)))
        pb = max(10, int(math.ceil(box_h * 0.38)))
        return (px, pt, px, pb)
    if has_hi:
        px = max(5, int(math.ceil(box_h * 0.10)))
        pt = max(6, int(math.ceil(box_h * 0.25)))
        pb = max(8, int(math.ceil(box_h * 0.30)))
        return (px, pt, px, pb)
    return (4, 4, 4, 4)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 quadrilateral vertices as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _quad_interior_angles_ok(quad: np.ndarray, min_deg: float = 45.0, max_deg: float = 135.0) -> bool:
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            return False
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = math.degrees(math.acos(cos_a))
        if not (min_deg <= deg <= max_deg):
            return False
    return True


def normalize_image_dpi(
    image_bgr: np.ndarray,
    *,
    target_long_edge: int = 1600,
    min_long_edge: int = 900,
    max_upscale: float = 2.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize image resolution for OCR consistency without distorting clean mid-res scans."""
    import cv2  # noqa: PLC0415

    h, w = image_bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= 0:
        return image_bgr.copy(), {"dpi_normalized": False, "scale_factor": 1.0, "src_size": [int(w), int(h)], "dst_size": [int(w), int(h)]}

    scale = 1.0
    interp = cv2.INTER_CUBIC
    if long_edge < min_long_edge:
        scale = min(max_upscale, float(min_long_edge) / float(long_edge))
        interp = cv2.INTER_CUBIC
    elif long_edge > int(target_long_edge * 1.5):
        scale = float(target_long_edge) / float(long_edge)
        interp = cv2.INTER_AREA

    if abs(scale - 1.0) < 0.05:
        return image_bgr.copy(), {
            "dpi_normalized": False,
            "scale_factor": 1.0,
            "src_size": [int(w), int(h)],
            "dst_size": [int(w), int(h)],
        }

    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=interp)
    return resized, {
        "dpi_normalized": True,
        "scale_factor": round(scale, 3),
        "src_size": [int(w), int(h)],
        "dst_size": [int(nw), int(nh)],
    }


def dewarp_document_perspective(
    image_bgr: np.ndarray,
    *,
    min_area_ratio: float = 0.20,
    max_area_ratio: float = 0.94,
) -> tuple[np.ndarray, dict[str, Any]]:
    """4-point perspective dewarp with strict area-ratio & geometry guards so flat scans aren't warped."""
    import cv2  # noqa: PLC0415

    h, w = image_bgr.shape[:2]
    img_area = float(max(1, h * w))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Candidate edge maps: Canny edges first, then Otsu foreground sheet mask (bright page on dark background)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border_vals = np.concatenate([otsu[0, :], otsu[-1, :], otsu[:, 0], otsu[:, -1]])
    otsu_candidate = otsu if float(np.mean(border_vals)) < 127.0 else None

    best_quad: np.ndarray | None = None
    best_ratio = 0.0
    masks_to_try = [edges] + ([otsu_candidate] if otsu_candidate is not None else [])
    for mask in masks_to_try:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            ratio = area / img_area
            if not (min_area_ratio <= ratio <= max_area_ratio):
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            ordered = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
            if not _quad_interior_angles_ok(ordered):
                continue
            # Require the quad to represent a non-axis-aligned / inset photographed sheet
            frame_corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            max_corner_shift = float(np.max(np.linalg.norm(ordered - frame_corners, axis=1)))
            if max_corner_shift < 0.025 * min(h, w):
                continue
            # Reject printed rectangular border boxes inside flat white scans:
            # if all 4 edges are nearly axis-aligned AND paper outside the box matches bright interior,
            # cropping/warping would chop off letterheads/margins outside the printed box.
            edge_angles = []
            for ei in range(4):
                dv = ordered[(ei + 1) % 4] - ordered[ei]
                ang_e = abs(math.degrees(math.atan2(float(dv[1]), float(dv[0])))) % 90.0
                edge_angles.append(min(ang_e, 90.0 - ang_e))
            if max(edge_angles) < 2.0:
                q_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(q_mask, ordered.astype(np.int32), 255)
                pad_px = max(6, int(min(h, w) * 0.02))
                k_out = cv2.getStructuringElement(cv2.MORPH_RECT, (pad_px * 2 + 1, pad_px * 2 + 1))
                outer_ring = cv2.subtract(cv2.dilate(q_mask, k_out, iterations=1), q_mask)
                inner_vals = gray[q_mask > 0]
                outer_vals = gray[outer_ring > 0]
                if inner_vals.size > 0 and outer_vals.size > 0:
                    m_in = float(np.mean(inner_vals))
                    m_out = float(np.mean(outer_vals))
                    if m_out > 190.0 and abs(m_out - m_in) < 28.0:
                        continue
            if ratio > best_ratio:
                best_ratio = ratio
                best_quad = ordered
        if best_quad is not None:
            break

    if best_quad is None:
        return image_bgr.copy(), {
            "perspective_dewarped": False,
            "quad_area_ratio": 0.0,
            "quad_points": None,
            "perspective_matrix": None,
        }

    tl, tr, br, bl = best_quad
    width_top = float(np.linalg.norm(tr - tl))
    width_bot = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))
    dst_w = max(1, int(round(max(width_top, width_bot))))
    dst_h = max(1, int(round(max(height_left, height_right))))
    if dst_w < 100 or dst_h < 100:
        return image_bgr.copy(), {
            "perspective_dewarped": False,
            "quad_area_ratio": round(best_ratio, 4),
            "quad_points": None,
            "perspective_matrix": None,
        }

    dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(best_quad, dst)
    warped = cv2.warpPerspective(image_bgr, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, {
        "perspective_dewarped": True,
        "quad_area_ratio": round(best_ratio, 4),
        "quad_points": [[round(float(px), 1), round(float(py), 1)] for px, py in best_quad],
        "perspective_matrix": [[float(v) for v in row] for row in mat],
        "dst_size": [int(dst_w), int(dst_h)],
    }


def _shirorekha_upright_score(gray: np.ndarray) -> tuple[float, int, float]:
    """Measure upper-vs-lower horizontal bar peak across text bands (positive => upright, negative => inverted 180 deg)."""
    import cv2  # noqa: PLC0415

    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_f = (ink > 127).astype(np.float32)
    row_sum = np.sum(ink_f, axis=1)
    max_r = float(np.max(row_sum)) if row_sum.size else 0.0
    if max_r < 8.0:
        return 0.0, 0, 1.0

    active = row_sum > max(4.0, 0.08 * max_r)
    bands: list[tuple[int, int]] = []
    start: int | None = None
    for y_idx, val in enumerate(active):
        if val and start is None:
            start = y_idx
        elif not val and start is not None:
            if y_idx - start >= 10:
                bands.append((start, y_idx))
            start = None
    if start is not None and len(active) - start >= 10:
        bands.append((start, len(active)))

    if not bands:
        return 0.0, 0, 1.0

    upright_votes = 0
    upper_peaks: list[float] = []
    lower_peaks: list[float] = []
    for y0, y1 in bands:
        bh = y1 - y0
        band_proj = row_sum[y0:y1]
        u_lo, u_hi = max(0, int(bh * 0.06)), max(1, int(bh * 0.44))
        l_lo, l_hi = min(bh - 1, int(bh * 0.56)), bh
        u_peak = float(np.max(band_proj[u_lo:u_hi])) if u_hi > u_lo else 0.0
        l_peak = float(np.max(band_proj[l_lo:l_hi])) if l_hi > l_lo else 0.0
        upper_peaks.append(u_peak)
        lower_peaks.append(l_peak)
        if u_peak > l_peak * 1.15:
            upright_votes += 1
        elif l_peak > u_peak * 1.15:
            upright_votes -= 1

    mean_u = float(np.mean(upper_peaks))
    mean_l = float(np.mean(lower_peaks))
    ratio_l_over_u = mean_l / max(1.0, mean_u)
    score = (mean_u - mean_l) / max(1.0, max(mean_u, mean_l))
    return score, len(bands), ratio_l_over_u


def detect_document_orientation(
    image_bgr: np.ndarray,
    *,
    allow_ocr_tiebreak: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect 0/90/180/270-deg page orientation with shirorekha & projection-profile guards."""
    import cv2  # noqa: PLC0415

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_f = (ink > 127).astype(np.float32)
    row_proj = np.sum(ink_f, axis=1)
    col_proj = np.sum(ink_f, axis=0)
    var_h = float(np.var(row_proj)) / max(1.0, float(np.mean(row_proj)) ** 2)
    var_v = float(np.var(col_proj)) / max(1.0, float(np.mean(col_proj)) ** 2)

    axis_ratio = max(var_h, var_v) / max(1e-6, min(var_h, var_v))
    detected_angle = 0
    rotation_applied = 0
    method = "projection_upright_guard"
    best_img = image_bgr.copy()

    def _ocr_mean_score(cand_bgr: np.ndarray) -> float:
        res, _ = run_multilingual_indic_ocr(cand_bgr)
        if not res:
            return 0.0
        return float(sum(_score_ocr_candidate(t, c, s) for _, t, c, s in res)) / float(len(res))

    if var_v > var_h * 1.45:
        # Text lines are vertical => page is rotated 90° or 270°
        rot_90_cw = cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
        rot_270_cw = cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        s90, bands90, _ = _shirorekha_upright_score(cv2.cvtColor(rot_90_cw, cv2.COLOR_BGR2GRAY))
        s270, bands270, _ = _shirorekha_upright_score(cv2.cvtColor(rot_270_cw, cv2.COLOR_BGR2GRAY))
        if allow_ocr_tiebreak and (bands90 < 2 or abs(s90 - s270) < 0.12):
            o90 = _ocr_mean_score(rot_90_cw)
            o270 = _ocr_mean_score(rot_270_cw)
            if o90 >= o270:
                best_img, detected_angle, rotation_applied = rot_90_cw, 270, 90
            else:
                best_img, detected_angle, rotation_applied = rot_270_cw, 90, 270
            method = "projection_plus_ocr_tiebreak"
        else:
            if s90 >= s270:
                best_img, detected_angle, rotation_applied = rot_90_cw, 270, 90
            else:
                best_img, detected_angle, rotation_applied = rot_270_cw, 90, 270
            method = "projection_90_270_shirorekha"
    else:
        # Horizontal lines (0° vs 180°): strict supermajority guard so upright EN/HI/KN is never flipped!
        score_0, n_bands, ratio_l_over_u = _shirorekha_upright_score(gray)
        flip_180 = False
        if n_bands >= 3 and score_0 < -0.18 and ratio_l_over_u >= 1.35:
            # Verify inverted image genuinely improves upright score
            rot_180 = cv2.rotate(image_bgr, cv2.ROTATE_180)
            score_180, _, _ = _shirorekha_upright_score(cv2.cvtColor(rot_180, cv2.COLOR_BGR2GRAY))
            if score_180 > 0.15 and score_180 > score_0 + 0.30:
                flip_180 = True
                method = "shirorekha_180_guard"
        if not flip_180 and allow_ocr_tiebreak and n_bands >= 2 and score_0 < 0.22:
            rot_180 = cv2.rotate(image_bgr, cv2.ROTATE_180)
            o0 = _ocr_mean_score(image_bgr)
            o180 = _ocr_mean_score(rot_180)
            if o180 > 0.35 and o180 >= o0 + 0.12:
                flip_180 = True
                method = "shirorekha_plus_ocr_180"
        if flip_180:
            best_img = cv2.rotate(image_bgr, cv2.ROTATE_180)
            detected_angle = 180
            rotation_applied = 180

    return best_img, {
        "detected_angle_deg": detected_angle,
        "rotation_applied_deg": rotation_applied,
        "axis_ratio": round(axis_ratio, 3),
        "var_h": round(var_h, 3),
        "var_v": round(var_v, 3),
        "method": method,
    }


def detect_and_mask_stamps_and_signatures(
    image_bgr: np.ndarray,
    *,
    mask_stamps: bool = True,
    mask_signatures: bool = True,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mask circular/oval blue/red/purple stamps (preserving charts/logos) & bottom-25% ink signatures."""
    import cv2  # noqa: PLC0415

    out = image_bgr.copy()
    h, w = out.shape[:2]
    stamps_masked = 0
    signatures_masked = 0
    stamp_bboxes: list[list[int]] = []
    signature_bboxes: list[list[int]] = []
    already_masked = exclude_mask.copy() if exclude_mask is not None else np.zeros((h, w), dtype=bool)

    if mask_stamps:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        # Target genuine stamp ink hues: red/maroon (0-14, 166-179) and blue/indigo/purple (100-165),
        # including slightly faded stamp impressions (S >= 45) guarded by ring/circularity/edge checks.
        red_lo = cv2.inRange(hsv, np.array([0, 45, 35]), np.array([14, 255, 245]))
        red_hi = cv2.inRange(hsv, np.array([166, 45, 35]), np.array([179, 255, 245]))
        blue_purple = cv2.inRange(hsv, np.array([100, 45, 35]), np.array([165, 255, 245]))
        ink_mask = cv2.bitwise_or(cv2.bitwise_or(red_lo, red_hi), blue_purple)
        if np.any(already_masked):
            ink_mask[already_masked] = 0

        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        grouped = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, close_k)
        cnts, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        gray_for_edges = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

        for c in cnts:
            sx, sy, sw, sh = cv2.boundingRect(c)
            area_bbox = sw * sh
            if area_bbox < 600 or sw < 24 or sh < 24:
                continue
            aspect = max(sw, sh) / max(1.0, float(min(sw, sh)))
            if aspect > 2.3:
                continue

            roi_ink = ink_mask[sy : sy + sh, sx : sx + sw]
            ink_px = int(np.count_nonzero(roi_ink))
            if ink_px < 120:
                continue
            ink_fill = ink_px / float(area_bbox)
            # Stamps are hollow rings + text inside; reject solid chart bars/pie wedges/solid circles!
            if not (0.04 <= ink_fill <= 0.56):
                continue

            # Circularity of the convex hull distinguishes round/oval stamps from jagged/linear plots
            hull = cv2.convexHull(c)
            hull_area = float(cv2.contourArea(hull))
            hull_peri = float(cv2.arcLength(hull, True))
            if hull_peri < 1e-3:
                continue
            hull_circ = (4.0 * math.pi * hull_area) / (hull_peri * hull_peri)
            if hull_circ < 0.62:
                continue

            # Single-hue consistency: stamps are monochrome blue OR red OR purple (not multi-color charts!)
            roi_h = hsv[sy : sy + sh, sx : sx + sw, 0][roi_ink > 0].astype(np.float32)
            angles_rad = roi_h * (2.0 * math.pi / 180.0)
            mean_angle = math.atan2(float(np.mean(np.sin(angles_rad))), float(np.mean(np.cos(angles_rad))))
            ang_diff = np.abs(np.arctan2(np.sin(angles_rad - mean_angle), np.cos(angles_rad - mean_angle)))
            single_hue_frac = float(np.mean(ang_diff <= math.radians(44.0)))
            if single_hue_frac < 0.72:
                continue

            # Ring angular coverage & hollow interior check (normalized ellipse around bbox center)
            ys_i, xs_i = np.nonzero(roi_ink)
            rx = max(1.0, sw / 2.0)
            ry = max(1.0, sh / 2.0)
            ux = (xs_i.astype(np.float32) - rx) / rx
            uy = (ys_i.astype(np.float32) - ry) / ry
            rr = np.sqrt(ux * ux + uy * uy)
            ring_sel = (rr >= 0.55) & (rr <= 1.25)
            inner_sel = rr < 0.52
            if int(np.count_nonzero(ring_sel)) < 40:
                continue
            ring_theta = np.arctan2(uy[ring_sel], ux[ring_sel])
            sector_bins = np.floor((ring_theta + math.pi) / (2.0 * math.pi) * 16.0).astype(np.int32)
            sector_bins = np.clip(sector_bins, 0, 15)
            ring_coverage = len(set(sector_bins.tolist())) / 16.0
            if ring_coverage < 0.68:
                continue

            inner_area_est = max(1.0, math.pi * (0.52 * rx) * (0.52 * ry))
            inner_fill = float(np.count_nonzero(inner_sel)) / inner_area_est
            if inner_fill > 0.62:
                continue

            # Stroke/edge density inside ROI confirms fine stamped lettering/rings vs smooth solid graphics/donuts
            roi_edges = cv2.Canny(gray_for_edges[sy : sy + sh, sx : sx + sw], 60, 160)
            edge_px = int(np.count_nonzero(roi_edges))
            edge_density = float(edge_px) / float(area_bbox)
            edge_to_ink = float(edge_px) / float(max(1, ink_px))
            if edge_density < 0.045 or edge_to_ink < 0.18:
                continue

            pad_s = 4
            bx0, by0 = max(0, sx - pad_s), max(0, sy - pad_s)
            bx1, by1 = min(w, sx + sw + pad_s), min(h, sy + sh + pad_s)
            cv2.rectangle(out, (bx0, by0), (bx1 - 1, by1 - 1), (0, 0, 0), -1)
            already_masked[by0:by1, bx0:bx1] = True
            stamps_masked += 1
            stamp_bboxes.append([int(bx0), int(by0), int(bx1), int(by1)])

    if mask_signatures:
        # Bottom-25% dark/black-ink (and dark blue) cursive signature detector
        y_start = int(h * 0.75)
        roi_bgr = out[y_start:h, 0:w]
        if roi_bgr.size > 0:
            roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            # Dark/black ink pixels (< 175 catches anti-aliased/light-pen cursive signatures) excluding black-box masks!
            dark_mask = (roi_gray < 175).astype(np.uint8) * 255
            # Also catch bright blue cursive signatures in bottom 25% (e.g. pen ink)
            roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            blue_pen = cv2.inRange(roi_hsv, np.array([98, 70, 35]), np.array([140, 255, 255]))
            sig_ink = cv2.bitwise_or(dark_mask, blue_pen)
            if np.any(already_masked[y_start:h, 0:w]):
                sig_ink[already_masked[y_start:h, 0:w]] = 0

            # Exclude long straight horizontal/vertical rules (table lines / underlines)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sig_ink, connectivity=8)
            min_sig_w = max(42, int(w * 0.07))
            max_sig_h = max(36, int(h * 0.22))
            seed_boxes: list[tuple[int, int, int, int]] = []
            for lbl in range(1, num_labels):
                cx = int(stats[lbl, cv2.CC_STAT_LEFT])
                cy = int(stats[lbl, cv2.CC_STAT_TOP])
                cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                c_area = int(stats[lbl, cv2.CC_STAT_AREA])
                bbox_area = cw * ch
                if cw < min_sig_w or ch < 14 or ch > max_sig_h or c_area < 60:
                    continue
                aspect = cw / max(1.0, float(ch))
                if not (1.4 <= aspect <= 9.5):
                    continue
                density = c_area / float(max(1, bbox_area))
                if not (0.02 <= density <= 0.36):
                    continue
                comp_mask = (labels[cy : cy + ch, cx : cx + cw] == lbl).astype(np.uint8) * 255
                pts = np.column_stack(np.where(comp_mask > 0))
                if pts.shape[0] < 10:
                    continue
                hull = cv2.convexHull(pts[:, ::-1].astype(np.int32))
                hull_area = float(cv2.contourArea(hull))
                if hull_area < 1.0:
                    continue
                solidity = float(c_area) / hull_area
                # Cursive signatures have open flourishes/loops -> low solidity (< 0.56)
                if solidity > 0.56:
                    continue
                # Diagonal stroke check (rejects pure horizontal/vertical table borders)
                gx = cv2.Sobel(comp_mask, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(comp_mask, cv2.CV_32F, 0, 1, ksize=3)
                mag = np.sqrt(gx * gx + gy * gy)
                strong = mag > 20.0
                if int(np.count_nonzero(strong)) > 0:
                    ang = np.abs(np.arctan2(gy[strong], gx[strong]))
                    diag = ((ang > 0.25) & (ang < 1.32)) | ((ang > 1.82) & (ang < 2.89))
                    if float(np.mean(diag)) < 0.18:
                        continue
                seed_boxes.append((cx, y_start + cy, cx + cw, y_start + cy + ch))

            # Same-baseline pen-lift adjacency expansion: absorb lifted-pen initials/flourishes
            # (e.g. "S" "O" adjacent to "riemw") without dropping below dividers onto printed names.
            max_gap_x = max(20, int(w * 0.018))
            max_merged_w = int(w * 0.35)
            max_comp_w = int(w * 0.25)
            expanded_seed_boxes: list[tuple[int, int, int, int]] = []
            for bx0, by0, bx1, by1 in seed_boxes:
                sx0, sy0, sx1, sy1 = bx0, by0 - y_start, bx1, by1 - y_start
                for _ in range(5):
                    changed = False
                    seed_h = max(1, sy1 - sy0)
                    for lbl in range(1, num_labels):
                        cx = int(stats[lbl, cv2.CC_STAT_LEFT])
                        cy = int(stats[lbl, cv2.CC_STAT_TOP])
                        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                        c_area = int(stats[lbl, cv2.CC_STAT_AREA])
                        if cx >= sx0 and cy >= sy0 and (cx + cw) <= sx1 and (cy + ch) <= sy1:
                            continue
                        if ch < 8 or cw < 8 or cw > max_comp_w or ch > max_sig_h or c_area < 35:
                            continue
                        if (cw / max(1.0, float(ch))) > 10.0:
                            continue
                        if (c_area / float(max(1, cw * ch))) > 0.45:
                            continue
                        if min(sy1, cy + ch) < max(sy0, cy) - 10:
                            continue
                        if (cy + ch) > sy1 + 14 or cy < sy0 - max(24, int(0.9 * seed_h)):
                            continue
                        if cx > sx1 + max_gap_x or (cx + cw) < sx0 - max_gap_x:
                            continue
                        nx0, nx1 = min(sx0, cx), max(sx1, cx + cw)
                        if (nx1 - nx0) > max_merged_w:
                            continue
                        ny0, ny1 = min(sy0, cy), max(sy1, cy + ch)
                        if (nx0, ny0, nx1, ny1) != (sx0, sy0, sx1, sy1):
                            sx0, sy0, sx1, sy1 = nx0, ny0, nx1, ny1
                            changed = True
                    if not changed:
                        break
                expanded_seed_boxes.append((sx0, y_start + sy0, sx1, y_start + sy1))

            for bx0, by0, bx1, by1 in expanded_seed_boxes:
                pad_sig = 4
                px0, py0 = max(0, bx0 - pad_sig), max(0, by0 - pad_sig)
                px1, py1 = min(w, bx1 + pad_sig), min(h, by1 + pad_sig)
                cv2.rectangle(out, (px0, py0), (px1 - 1, py1 - 1), (0, 0, 0), -1)
                already_masked[py0:py1, px0:px1] = True
                signatures_masked += 1
                signature_bboxes.append([int(px0), int(py0), int(px1), int(py1)])

            # Second pass: catch fragmented / lifted-pen cursive signatures (2-6 narrow strokes grouped together)
            rem_ink = sig_ink.copy()
            if np.any(already_masked[y_start:h, 0:w]):
                rem_ink[already_masked[y_start:h, 0:w]] = 0
            grp_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
            grouped_sig = cv2.morphologyEx(rem_ink, cv2.MORPH_CLOSE, grp_k)
            g_num, _, g_stats, _ = cv2.connectedComponentsWithStats(grouped_sig, connectivity=8)
            for lbl in range(1, g_num):
                gx0 = int(g_stats[lbl, cv2.CC_STAT_LEFT])
                gy0 = int(g_stats[lbl, cv2.CC_STAT_TOP])
                gw = int(g_stats[lbl, cv2.CC_STAT_WIDTH])
                gh = int(g_stats[lbl, cv2.CC_STAT_HEIGHT])
                if gw < max(55, int(w * 0.09)) or gh < 18 or gh > max_sig_h:
                    continue
                g_aspect = gw / max(1.0, float(gh))
                if not (1.8 <= g_aspect <= 8.0):
                    continue
                roi_raw = rem_ink[gy0 : gy0 + gh, gx0 : gx0 + gw]
                raw_area = int(np.count_nonzero(roi_raw))
                if raw_area < 80:
                    continue
                raw_density = raw_area / float(max(1, gw * gh))
                if not (0.02 <= raw_density <= 0.30):
                    continue
                # Reject long printed text lines (many small uniform character components)
                sub_n, _, sub_stats, _ = cv2.connectedComponentsWithStats(roi_raw, connectivity=8)
                sig_parts = sum(
                    1
                    for sl in range(1, sub_n)
                    if int(sub_stats[sl, cv2.CC_STAT_AREA]) >= 12
                )
                if not (2 <= sig_parts <= 6):
                    continue
                pts_r = np.column_stack(np.where(roi_raw > 0))
                hull_r = cv2.convexHull(pts_r[:, ::-1].astype(np.int32))
                hull_area_r = float(cv2.contourArea(hull_r))
                if hull_area_r < 1.0 or (float(raw_area) / hull_area_r) > 0.48:
                    continue
                sx_g = cv2.Sobel(roi_raw, cv2.CV_32F, 1, 0, ksize=3)
                sy_g = cv2.Sobel(roi_raw, cv2.CV_32F, 0, 1, ksize=3)
                mag_g = np.sqrt(sx_g * sx_g + sy_g * sy_g)
                strong_g = mag_g > 20.0
                if int(np.count_nonzero(strong_g)) > 0:
                    ang_g = np.abs(np.arctan2(sy_g[strong_g], sx_g[strong_g]))
                    diag_g = ((ang_g > 0.25) & (ang_g < 1.32)) | ((ang_g > 1.82) & (ang_g < 2.89))
                    if float(np.mean(diag_g)) < 0.28:
                        continue
                pad_sig = 4
                px0, py0 = max(0, gx0 - pad_sig), max(0, y_start + gy0 - pad_sig)
                px1, py1 = min(w, gx0 + gw + pad_sig), min(h, y_start + gy0 + gh + pad_sig)
                cv2.rectangle(out, (px0, py0), (px1 - 1, py1 - 1), (0, 0, 0), -1)
                already_masked[py0:py1, px0:px1] = True
                signatures_masked += 1
                signature_bboxes.append([int(px0), int(py0), int(px1), int(py1)])

    return out, {
        "stamps_masked_count": stamps_masked,
        "signatures_masked_count": signatures_masked,
        "stamp_bboxes": stamp_bboxes,
        "signature_bboxes": signature_bboxes,
        "masked_bool_array": already_masked,
    }


def clean_crumpled_rx_image(
    image_bgr: np.ndarray,
    *,
    apply_perspective_dewarp: bool = True,
    normalize_dpi: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """OpenCV crumpled prescription / camera-photo cleaner: optional dewarp/DPI, shadow removal, deskew, CLAHE."""
    import cv2

    img = image_bgr.copy()
    persp_meta: dict[str, Any] = {"perspective_dewarped": False, "quad_area_ratio": 0.0, "perspective_matrix": None}
    if apply_perspective_dewarp:
        img, persp_meta = dewarp_document_perspective(img)

    dpi_meta: dict[str, Any] = {"dpi_normalized": False, "scale_factor": 1.0}
    if normalize_dpi:
        img, dpi_meta = normalize_image_dpi(img)

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()

    # 1. Estimate skew angle from foreground ink contours
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    angle_deg = 0.0
    if coords.shape[0] > 50:
        rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
        raw_angle = float(rect[-1])
        if raw_angle < -45.0:
            raw_angle += 90.0
        elif raw_angle > 45.0:
            raw_angle -= 90.0
        # Only correct genuine document skew (between 0.5 and 18 degrees)
        if 0.5 <= abs(raw_angle) <= 18.0:
            angle_deg = raw_angle
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
            img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # 2. Shadow / uneven illumination removal via morphological background division
    if img.ndim == 3:
        channels = cv2.split(img)
        norm_channels = []
        for ch in channels:
            dilated = cv2.dilate(ch, np.ones((7, 7), np.uint8))
            bg = cv2.medianBlur(dilated, 21)
            diff = 255 - cv2.absdiff(ch, bg)
            norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
            norm_channels.append(norm)
        shadow_removed = cv2.merge(norm_channels)
        lab = cv2.cvtColor(shadow_removed, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    else:
        dilated = cv2.dilate(img, np.ones((7, 7), np.uint8))
        bg = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(img, bg)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX))

    return enhanced, {
        "deskew_angle_deg": round(angle_deg, 2),
        "shadow_removal_applied": True,
        "clahe_contrast_applied": True,
        "perspective_dewarped": bool(persp_meta.get("perspective_dewarped", False)),
        "quad_area_ratio": float(persp_meta.get("quad_area_ratio", 0.0)),
        "perspective_matrix": persp_meta.get("perspective_matrix"),
        "dpi_normalized": bool(dpi_meta.get("dpi_normalized", False)),
        "scale_factor": float(dpi_meta.get("scale_factor", 1.0)),
        "dimensions": [int(w), int(h)],
    }


def _rle_binary_row(row_is_bar: np.ndarray) -> list[tuple[bool, int]]:
    """Run-length encode a 1D boolean bar array (True=dark bar, False=white space)."""
    if row_is_bar.size == 0:
        return []
    changes = np.flatnonzero(row_is_bar[1:] != row_is_bar[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [row_is_bar.size]))
    runs: list[tuple[bool, int]] = [(bool(row_is_bar[s]), int(e - s)) for s, e in zip(starts, ends)]
    # Trim leading/trailing quiet zones (white runs)
    while runs and not runs[0][0]:
        runs.pop(0)
    while runs and not runs[-1][0]:
        runs.pop()
    return runs


def _normalize_module_widths(widths: list[int], total_modules: int) -> tuple[int, ...] | None:
    s = float(sum(widths))
    if s <= 0.0:
        return None
    mod = s / float(total_modules)
    norm_f = [w / mod for w in widths]
    rounded = tuple(int(round(v)) for v in norm_f)
    if sum(rounded) != total_modules or any(v < 1 for v in rounded):
        return None
    if max(abs(a - b) for a, b in zip(norm_f, rounded)) > 0.55:
        return None
    return rounded


def _decode_code128_runs(widths: list[int]) -> str | None:
    """Decode Code-128 (subsets A/B/C) bar/space widths with mandatory modulo-103 checksum."""
    n = len(widths)
    # Minimal valid Code-128: Start(6) + Data(6) + Check(6) + Stop(7) = 25 runs; stride 6 + 7 => (n - 7) % 6 == 0
    if n < 25 or (n - 7) % 6 != 0:
        return None
    stop_pat = _normalize_module_widths(widths[-7:], 13)
    if stop_pat != _CODE128_STOP:
        return None

    symbols: list[int] = []
    for i in range(0, n - 7, 6):
        pat = _normalize_module_widths(widths[i : i + 6], 11)
        if pat is None or pat not in _CODE128_MAP:
            return None
        symbols.append(_CODE128_MAP[pat])

    if len(symbols) < 3:
        return None
    start_code = symbols[0]
    if start_code not in (103, 104, 105):
        return None
    check_sym = symbols[-1]
    data_syms = symbols[1:-1]
    calc_check = (start_code + sum(idx * val for idx, val in enumerate(data_syms, start=1))) % 103
    if calc_check != check_sym:
        return None

    mode = {103: "A", 104: "B", 105: "C"}[start_code]
    out_chars: list[str] = []
    shift_next = False
    for sym in data_syms:
        if mode == "C":
            if 0 <= sym <= 99:
                out_chars.append(f"{sym:02d}")
            elif sym == 100:
                mode = "B"
            elif sym == 101:
                mode = "A"
            elif sym == 102:
                continue
            else:
                return None
            continue

        cur_mode = ("B" if mode == "A" else "A") if shift_next else mode
        shift_next = False
        if cur_mode == "B":
            if 0 <= sym <= 94:
                out_chars.append(chr(sym + 32))
            elif sym == 95:
                out_chars.append("\x7f")
            elif sym == 98:
                shift_next = True
            elif sym == 99:
                mode = "C"
            elif sym == 101:
                mode = "A"
            elif sym in (96, 97, 100, 102):
                continue
            else:
                return None
        else:  # mode == "A"
            if 0 <= sym <= 63:
                out_chars.append(chr(sym + 32))
            elif 64 <= sym <= 95:
                out_chars.append(chr(sym - 64))
            elif sym == 98:
                shift_next = True
            elif sym == 99:
                mode = "C"
            elif sym == 100:
                mode = "B"
            elif sym in (96, 97, 101, 102):
                continue
            else:
                return None

    val = "".join(out_chars)
    return val if val else None


def _decode_code39_runs(widths: list[int]) -> str | None:
    """Decode Code-39 bar/space widths (9 elements/char + 1 inter-char narrow space, bounded by '*')."""
    n = len(widths)
    # Minimal valid Code-39: *(9) + gap(1) + data(9) + gap(1) + *(9) = 29; (n + 1) % 10 == 0
    if n < 29 or (n + 1) % 10 != 0:
        return None
    chars: list[str] = []
    for i in range(0, n, 10):
        seg = widths[i : i + 9]
        if len(seg) != 9:
            return None
        sorted_seg = sorted(seg)
        max_narrow = float(sorted_seg[5])
        min_wide = float(sorted_seg[6])
        if max_narrow <= 0.0 or min_wide < max_narrow * 1.35:
            return None
        thresh = (max_narrow + min_wide) * 0.5
        bits = "".join("1" if w > thresh else "0" for w in seg)
        ch = _CODE39_REV.get(bits)
        if ch is None:
            return None
        chars.append(ch)
    if len(chars) < 3 or chars[0] != "*" or chars[-1] != "*":
        return None
    if "*" in chars[1:-1]:
        return None
    return "".join(chars[1:-1])


def _decode_ean13_runs(widths: list[int]) -> str | None:
    """Decode EAN-13 (59 runs) with L/G/R parity first digit and GS1 modulo-10 check digit."""
    if len(widths) != 59:
        return None
    # Guard bars check: left 3 runs ~ 1:1:1, center 5 runs ~ 1:1:1:1:1, right 3 runs ~ 1:1:1
    if _normalize_module_widths(widths[0:3], 3) != (1, 1, 1):
        return None
    if _normalize_module_widths(widths[27:32], 5) != (1, 1, 1, 1, 1):
        return None
    if _normalize_module_widths(widths[56:59], 3) != (1, 1, 1):
        return None

    left_digits: list[str] = []
    parity_bits: list[str] = []
    for d in range(6):
        off = 3 + d * 4
        pat = _normalize_module_widths(widths[off : off + 4], 7)
        if pat is None:
            return None
        if pat in _EAN13_L:
            left_digits.append(_EAN13_L[pat])
            parity_bits.append("L")
        elif pat in _EAN13_G:
            left_digits.append(_EAN13_G[pat])
            parity_bits.append("G")
        else:
            return None

    first_digit = _EAN13_PARITY.get("".join(parity_bits))
    if first_digit is None:
        return None

    right_digits: list[str] = []
    for d in range(6):
        off = 32 + d * 4
        pat = _normalize_module_widths(widths[off : off + 4], 7)
        if pat is None or pat not in _EAN13_R:
            return None
        right_digits.append(_EAN13_R[pat])

    code = first_digit + "".join(left_digits) + "".join(right_digits)
    if len(code) != 13 or not code.isdigit():
        return None
    total = sum(int(code[i]) * (1 if i % 2 == 0 else 3) for i in range(12))
    check = (10 - (total % 10)) % 10
    if check != int(code[12]):
        return None
    return code


def decode_1d_barcode_scanline(roi_gray: np.ndarray) -> dict[str, Any] | None:
    """Pure-Python (NumPy/stdlib) 1D barcode scanline decoder supporting Code-128 (A/B/C), Code-39, and EAN-13."""
    if roi_gray.ndim == 3:
        roi_gray = roi_gray.mean(axis=2).astype(np.uint8)
    rh, rw = roi_gray.shape[:2]
    if rh < 6 or rw < 40:
        return None

    # Sample evenly spaced horizontal scanlines + mean projection row across the middle band
    ys = np.linspace(int(rh * 0.25), max(int(rh * 0.25), int(rh * 0.75) - 1), num=min(9, max(3, rh // 4))).astype(int)
    rows: list[np.ndarray] = [roi_gray[int(y), :].astype(np.float32) for y in ys]
    mid_lo, mid_hi = int(rh * 0.25), max(int(rh * 0.25) + 1, int(rh * 0.75))
    rows.append(np.mean(roi_gray[mid_lo:mid_hi, :], axis=0).astype(np.float32))

    # Try Otsu-like threshold and +/- contrast offsets per row
    for row_vals in rows:
        lo, hi = float(np.min(row_vals)), float(np.max(row_vals))
        if hi - lo < 25.0:
            continue
        base_thr = 0.5 * (lo + hi)
        for thr in (base_thr, base_thr - 0.12 * (hi - lo), base_thr + 0.12 * (hi - lo)):
            is_bar = row_vals < thr
            runs = _rle_binary_row(is_bar)
            if len(runs) < 25 or not runs[0][0] or not runs[-1][0]:
                continue
            widths = [length for _, length in runs]
            for cand_w in (widths, widths[::-1]):
                val128 = _decode_code128_runs(cand_w)
                if val128 is not None:
                    return {"symbology": "CODE128", "value": val128}
                val13 = _decode_ean13_runs(cand_w)
                if val13 is not None:
                    return {"symbology": "EAN13", "value": val13}
                val39 = _decode_code39_runs(cand_w)
                if val39 is not None:
                    return {"symbology": "CODE39", "value": val39}
    return None


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


def _looks_like_qr_roi(gray: np.ndarray, bbox: list[int]) -> bool:
    """Confirm a payload-less QR candidate quad actually has dense isotropic 2D module texture."""
    import cv2  # noqa: PLC0415

    x0, y0, x1, y1 = bbox
    roi = gray[y0:y1, x0:x1]
    if roi.size < 256:
        return False
    _, bin_r = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark_frac = float(np.mean(bin_r == 0))
    if not (0.20 <= dark_frac <= 0.80):
        return False
    h_trans = float(np.mean(np.sum(np.abs(np.diff((bin_r > 127).astype(np.int8), axis=1)) > 0, axis=1)))
    v_trans = float(np.mean(np.sum(np.abs(np.diff((bin_r > 127).astype(np.int8), axis=0)) > 0, axis=0)))
    if h_trans < 6.0 or v_trans < 6.0:
        return False
    ratio = max(h_trans, v_trans) / max(1e-3, min(h_trans, v_trans))
    return ratio <= 2.3


def _qr_detect_multiscale(image_bgr: np.ndarray, detector: Any) -> list[tuple[str, list[int]]]:
    """Multi-scale, sharpened, CLAHE, and adaptive-threshold QR retry loop."""
    import cv2  # noqa: PLC0415

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)
    clahe_g = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)

    candidates: list[tuple[np.ndarray, float]] = [
        (image_bgr, 1.0),
        (sharpened, 1.0),
        (clahe_g, 1.0),
        (adapt, 1.0),
    ]
    if max(h, w) <= 1800:
        candidates.append((cv2.resize(sharpened, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), 1.5))
    if max(h, w) <= 1000:
        candidates.append((cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), 2.0))
    if min(h, w) >= 400:
        candidates.append((cv2.resize(gray, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA), 0.75))

    found: list[tuple[str, list[int]]] = []
    for view_idx, (view, scale) in enumerate(candidates):
        hits_here: list[tuple[str, list[int]]] = []
        try:
            retval, decoded_list, points, _ = detector.detectAndDecodeMulti(view)
        except Exception:
            retval, decoded_list, points = False, (), None
        if retval and points is not None:
            for idx, pts in enumerate(points):
                payload = str(decoded_list[idx]).strip() if idx < len(decoded_list) and decoded_list[idx] else ""
                pts_int = np.round(pts.reshape(-1, 2) / scale).astype(np.int32)
                x0 = max(0, int(np.min(pts_int[:, 0])))
                y0 = max(0, int(np.min(pts_int[:, 1])))
                x1 = min(w - 1, int(np.max(pts_int[:, 0])))
                y1 = min(h - 1, int(np.max(pts_int[:, 1])))
                bw, bh = x1 - x0, y1 - y0
                if bw <= 12 or bh <= 12:
                    continue
                # Real QR codes are square-ish and smaller than half the document page.
                aspect = bw / max(1.0, float(bh))
                if not (0.65 <= aspect <= 1.55) or (bw * bh) > 0.55 * float(w * h):
                    continue
                # On enhanced/scaled retry views, require a genuine decoded payload to avoid false quads on text.
                if not payload and (view_idx > 0 or not _looks_like_qr_roi(gray, [x0, y0, x1, y1])):
                    continue
                hits_here.append((payload, [x0, y0, x1, y1]))
        if not hits_here:
            try:
                data, pts, _ = detector.detectAndDecode(view)
            except Exception:
                data, pts = "", None
            if pts is not None and len(pts) > 0:
                payload = str(data or "").strip()
                pts_int = np.round(pts.reshape(-1, 2) / scale).astype(np.int32)
                x0 = max(0, int(np.min(pts_int[:, 0])))
                y0 = max(0, int(np.min(pts_int[:, 1])))
                x1 = min(w - 1, int(np.max(pts_int[:, 0])))
                y1 = min(h - 1, int(np.max(pts_int[:, 1])))
                bw, bh = x1 - x0, y1 - y0
                aspect = bw / max(1.0, float(bh))
                if (
                    bw > 12
                    and bh > 12
                    and (0.65 <= aspect <= 1.55)
                    and (bw * bh) <= 0.55 * float(w * h)
                    and (bool(payload) or (view_idx == 0 and _looks_like_qr_roi(gray, [x0, y0, x1, y1])))
                ):
                    hits_here.append((payload, [x0, y0, x1, y1]))

        for payload, bbox in hits_here:
            dup_idx = next((i for i, (_, eb) in enumerate(found) if _bbox_iou(eb, bbox) > 0.35), None)
            if dup_idx is None:
                found.append((payload, bbox))
            elif payload and not found[dup_idx][0]:
                found[dup_idx] = (payload, bbox)

        # Stop early once we have decoded payload(s) on this pass
        if any(p for p, _ in found):
            break

    return found


def detect_and_destroy_qr_barcodes(
    image_bgr: np.ndarray,
    psn: str,
    hmac_key: bytes,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """QR/Barcode Link-Before-Destroy: multi-scale QR + pure-Python 1D decode -> PSN link -> mask -> verify."""
    import cv2

    out = image_bgr.copy()
    linked_items: list[dict[str, Any]] = []
    detector = cv2.QRCodeDetector()

    # 1. Multi-scale / adaptive / sharpened QR retry loop
    qr_hits = _qr_detect_multiscale(out, detector)
    for payload, bbox in qr_hits:
        x0, y0, x1, y1 = bbox
        pad = 6
        cv2.rectangle(
            out,
            (max(0, x0 - pad), max(0, y0 - pad)),
            (min(out.shape[1] - 1, x1 + pad), min(out.shape[0] - 1, y1 + pad)),
            (0, 0, 0),
            thickness=-1,
        )
        extracted_id = ""
        link_hash: str | None = None
        if payload:
            m = _QR_ID_RE.search(payload)
            extracted_id = (m.group(1) or m.group(2)) if m else payload[:64]
            link_hash = hmac.new(
                hmac_key,
                f"qr-link|{extracted_id}".encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()[:24]
        linked_items.append(
            {
                "type": "QR_CODE",
                "linked_psn": psn,
                "decoded": bool(payload),
                "extracted_id_hmac": link_hash,
                "payload_detected": bool(payload),
                "destroyed_bbox": [x0, y0, x1, y1],
                "post_scrub_readable": False,
            }
        )

    # 2. 1D Barcode morphological gradient detector + genuine pure-Python scanline decode
    #    Handles both horizontal and 90-deg vertical barcodes, plus deskews tilted ROIs via minAreaRect.
    def _detect_1d_pass(work_img: np.ndarray, *, map_from_90cw: bool = False) -> None:
        orig_h, orig_w = out.shape[:2]
        gray_src = cv2.cvtColor(work_img, cv2.COLOR_BGR2GRAY) if work_img.ndim == 3 else work_img.copy()
        grad_x = cv2.Sobel(gray_src, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_src, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.convertScaleAbs(cv2.subtract(np.abs(grad_x), np.abs(grad_y)))
        blurred = cv2.blur(grad, (7, 5))
        _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 5))
        closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
        closed = cv2.erode(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, bw_w, bw_h = cv2.boundingRect(cnt)
            aspect = bw_w / max(1.0, float(bw_h))
            area = bw_w * bw_h
            if aspect >= 1.8 and area >= 2400 and bw_h >= 32:
                ex0 = max(0, x - 6)
                ex1 = min(gray_src.shape[1], x + bw_w + 6)
                roi = gray_src[y : y + bw_h, ex0:ex1]
                if roi.size == 0:
                    continue
                _, roi_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                mid_lo = max(0, int(bw_h * 0.2))
                mid_hi = min(bw_h, int(bw_h * 0.8))
                mid = (roi_bin[mid_lo:mid_hi, :] > 127).astype(np.float32)
                if mid.shape[0] < 6 or mid.shape[1] < 40:
                    continue
                white_frac = float(np.mean(mid))
                if not (0.15 <= white_frac <= 0.85):
                    continue
                vertical_variation = float(np.mean(np.std(mid, axis=0)))
                mid_row = mid[mid.shape[0] // 2, :]
                transitions = int(np.sum(np.abs(np.diff(mid_row)) > 0.5))
                if transitions < 12:
                    continue

                qz = 16
                dec_roi = gray_src[y : y + bw_h, max(0, ex0 - qz) : min(gray_src.shape[1], ex1 + qz)]
                decoded_1d: dict[str, Any] | None = None
                if vertical_variation <= 0.14:
                    decoded_1d = decode_1d_barcode_scanline(dec_roi)
                else:
                    # Attempt deskew for slightly tilted 1D barcodes (e.g. 2-18 deg) before rejecting as text
                    ink_pts = np.column_stack(np.where(roi_bin == 0))
                    if ink_pts.shape[0] >= 50:
                        mrect = cv2.minAreaRect(ink_pts[:, ::-1].astype(np.float32))
                        ang = float(mrect[-1])
                        if ang < -45.0:
                            ang += 90.0
                        elif ang > 45.0:
                            ang -= 90.0
                        if 1.0 <= abs(ang) <= 22.0:
                            dh_r, dw_r = dec_roi.shape[:2]
                            rmat = cv2.getRotationMatrix2D((dw_r / 2.0, dh_r / 2.0), ang, 1.0)
                            deskewed = cv2.warpAffine(
                                dec_roi, rmat, (dw_r, dh_r), flags=cv2.INTER_LINEAR, borderValue=255
                            )
                            _, db = cv2.threshold(deskewed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                            dm_lo, dm_hi = max(0, int(dh_r * 0.25)), min(dh_r, int(dh_r * 0.75))
                            d_mid = (db[dm_lo:dm_hi, :] > 127).astype(np.float32)
                            d_vv = float(np.mean(np.std(d_mid, axis=0))) if d_mid.size else 1.0
                            if d_vv <= 0.18:
                                decoded_1d = decode_1d_barcode_scanline(deskewed)
                            else:
                                continue
                        else:
                            continue
                    else:
                        continue
                    if vertical_variation > 0.14 and decoded_1d is None:
                        continue

                if map_from_90cw:
                    # rot[yr, xr] == orig[orig_h - 1 - xr, yr]
                    ox0 = max(0, min(orig_w - 1, int(y)))
                    ox1 = max(0, min(orig_w - 1, int(y + bw_h)))
                    oy0 = max(0, min(orig_h - 1, int(orig_h - 1 - ex1)))
                    oy1 = max(0, min(orig_h - 1, int(orig_h - 1 - ex0)))
                    if ox1 < ox0:
                        ox0, ox1 = ox1, ox0
                    if oy1 < oy0:
                        oy0, oy1 = oy1, oy0
                else:
                    ox0, oy0, ox1, oy1 = int(ex0), int(y), int(ex1), int(y + bw_h)

                pad_bc = 6
                bx0 = max(0, ox0 - pad_bc)
                by0 = max(0, oy0 - pad_bc)
                bx1 = min(orig_w - 1, ox1 + pad_bc)
                by1 = min(orig_h - 1, oy1 + pad_bc)
                cv2.rectangle(out, (bx0, by0), (bx1, by1), (0, 0, 0), -1)
                if decoded_1d is not None:
                    link_hash = hmac.new(
                        hmac_key,
                        f"bc-link|{decoded_1d['value']}".encode("utf-8"),
                        hashlib.sha256,
                    ).hexdigest()[:24]
                    linked_items.append(
                        {
                            "type": "BARCODE_1D",
                            "linked_psn": psn,
                            "decoded": True,
                            "symbology": decoded_1d["symbology"],
                            "extracted_id_hmac": link_hash,
                            "payload_detected": True,
                            "destroyed_bbox": [ox0, oy0, ox1, oy1],
                            "post_scrub_readable": False,
                        }
                    )
                else:
                    # Never fabricate a decoded value or pretend a bbox hash is an extracted barcode ID
                    linked_items.append(
                        {
                            "type": "BARCODE_1D",
                            "linked_psn": psn,
                            "decoded": False,
                            "symbology": None,
                            "extracted_id_hmac": None,
                            "payload_detected": False,
                            "destroyed_bbox": [ox0, oy0, ox1, oy1],
                            "post_scrub_readable": False,
                        }
                    )

    _detect_1d_pass(out, map_from_90cw=False)
    _detect_1d_pass(cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE), map_from_90cw=True)

    # 3. Post-scrub re-decode verification (if anything remains readable, expand mask once & re-verify)
    if linked_items:
        out_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
        qr_remaining = _qr_detect_multiscale(out, detector)
        for item in linked_items:
            x0, y0, x1, y1 = item["destroyed_bbox"]
            if item["type"] == "QR_CODE":
                still_hit = any(p or _bbox_iou(eb, [x0, y0, x1, y1]) > 0.25 for p, eb in qr_remaining)
                if still_hit:
                    cv2.rectangle(
                        out,
                        (max(0, x0 - 16), max(0, y0 - 16)),
                        (min(out.shape[1] - 1, x1 + 16), min(out.shape[0] - 1, y1 + 16)),
                        (0, 0, 0),
                        -1,
                    )
                    recheck = _qr_detect_multiscale(out, detector)
                    still_hit = any(p for p, _ in recheck)
                item["post_scrub_readable"] = bool(still_hit)
            elif item["type"] == "BARCODE_1D":
                crop_post = out_gray[max(0, y0 - 6) : min(out_gray.shape[0], y1 + 6), max(0, x0 - 12) : min(out_gray.shape[1], x1 + 12)]
                still_bc = decode_1d_barcode_scanline(crop_post) is not None
                if not still_bc and crop_post.shape[0] > crop_post.shape[1]:
                    still_bc = decode_1d_barcode_scanline(cv2.rotate(crop_post, cv2.ROTATE_90_CLOCKWISE)) is not None
                item["post_scrub_readable"] = still_bc

    return out, linked_items


def sanitize_clinical_image(
    image_bytes: bytes,
    psn: str,
    hmac_key: bytes,
    *,
    fail_closed_handwritten: bool = True,
    clean_crumpled: bool = True,
    mask_stamp_signature: bool = True,
    scrub_stego: bool = True,
    auto_orient: bool = False,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Full multimodal image / crumpled Rx sanitization pipeline with C2PA provenance."""
    import cv2

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode image bytes.")

    actions: list[str] = []
    preproc_meta: dict[str, Any] = {}

    # 1. Link-Before-Destroy QR/Barcodes BEFORE heavy preprocessing degrades finder patterns
    img, qr_links = detect_and_destroy_qr_barcodes(img, psn, hmac_key)
    if qr_links:
        actions.append("oathward.image.qr_barcode_link_before_destroy")

    # Track already-black-boxed regions so bottom-25% signature detector never re-flags redaction boxes
    masked_tracker = np.zeros(img.shape[:2], dtype=bool)
    for item in qr_links:
        bx0, by0, bx1, by1 = item["destroyed_bbox"]
        px0, py0 = max(0, bx0 - 6), max(0, by0 - 6)
        px1, py1 = min(img.shape[1], bx1 + 7), min(img.shape[0], by1 + 7)
        masked_tracker[py0:py1, px0:px1] = True

    # Optional orientation correction (guarded against mis-rotating upright EN/HI/KN text)
    orient_meta: dict[str, Any] = {}
    if auto_orient:
        img, orient_meta = detect_document_orientation(img)
        rot_deg = int(orient_meta.get("rotation_applied_deg", 0))
        if rot_deg == 90:
            masked_tracker = np.rot90(masked_tracker, k=-1)
        elif rot_deg == 180:
            masked_tracker = np.rot90(masked_tracker, k=2)
        elif rot_deg == 270:
            masked_tracker = np.rot90(masked_tracker, k=1)
        if rot_deg != 0:
            actions.append("oathward.image.orientation_corrected")

    # 2. Optional crumpled Rx cleaner (apply identical perspective & deskew transform to redacted_img!)
    ocr_input = img
    redacted_img = img.copy()
    if clean_crumpled:
        ocr_input, preproc_meta = clean_crumpled_rx_image(img)
        persp_mat = preproc_meta.get("perspective_matrix")
        if preproc_meta.get("perspective_dewarped") and persp_mat is not None:
            dw, dh = preproc_meta["dimensions"]
            mat_p = np.array(persp_mat, dtype=np.float32)
            redacted_img = cv2.warpPerspective(
                redacted_img, mat_p, (int(dw), int(dh)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            masked_tracker = cv2.warpPerspective(
                masked_tracker.astype(np.uint8), mat_p, (int(dw), int(dh)), flags=cv2.INTER_NEAREST
            ) > 0
            actions.append("oathward.image.perspective_dewarp")
        angle_deg = float(preproc_meta.get("deskew_angle_deg", 0.0))
        if abs(angle_deg) >= 0.5:
            ih, iw = redacted_img.shape[:2]
            mat = cv2.getRotationMatrix2D((iw / 2.0, ih / 2.0), angle_deg, 1.0)
            redacted_img = cv2.warpAffine(
                redacted_img, mat, (iw, ih), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            masked_tracker = cv2.warpAffine(
                masked_tracker.astype(np.uint8), mat, (iw, ih), flags=cv2.INTER_NEAREST
            ) > 0
        actions.append("oathward.image.opencv_deskew_shadow_clahe")
    if orient_meta:
        preproc_meta["orientation"] = orient_meta

    # Snapshot pre-OCR image & tracker so OCR redaction boxes never slice cursive signatures
    work_img = redacted_img.copy()
    pre_ocr_tracker = masked_tracker.copy()

    # 3. Offline Multilingual Indic OCR (EN + Devanagari HI + Kannada KN) + PII/stamp/letterhead redaction
    ocr_result, indic_ocr_active = run_multilingual_indic_ocr(ocr_input)
    extracted_lines: list[str] = []
    sanitized_line_outputs: list[str] = []
    scripts_detected: set[str] = set()
    redacted_boxes = 0
    preserved_clinical_boxes = 0
    low_conf_boxes = 0
    idents_tot = 0
    gen_tot = 0

    if ocr_result:
        if indic_ocr_active.get("onnx_devanagari_hi") or indic_ocr_active.get("onnx_kannada_kn"):
            actions.append("oathward.image.indic_en_hi_kn_onnx_ocr")
        psn_header_prefix = f"Patient: {psn}\n"
        # Pre-compute same-row value-box indices paired with bare PII demographic labels
        # (handles multi-column OCR tables where "DOB:" and "1961-03-23" are separate boxes).
        _row_label_re = re.compile(
            r"(?i)^(?:dob|d\.o\.b\.?|date\s+of\s+birth|birth\s*date|patient\s*name|name|"
            r"mrn|uhid|ipd|phone|mobile|mob|tel|email|e-?mail|address|addr|url|website|"
            r"जन्म\s*तिथि|नाम|पता|मोबाइल|ಹುಟ್ಟಿದ\s*ದಿನಾಂಕ|ಹೆಸರು|ವಿಳಾಸ|ಮೊಬೈಲ್)\s*[:=-]?$"
        )
        parsed_geom: list[tuple[int, int, int, int, float, float]] = []
        for box, _tv, _cf, _sc in ocr_result:
            pts_g = np.round(np.array(box)).astype(np.int32)
            bx0, by0 = int(np.min(pts_g[:, 0])), int(np.min(pts_g[:, 1]))
            bx1, by1 = int(np.max(pts_g[:, 0])), int(np.max(pts_g[:, 1]))
            parsed_geom.append((bx0, by0, bx1, by1, 0.5 * (by0 + by1), float(max(1, by1 - by0))))
        paired_pii_indices: set[int] = set()
        img_w_val = float(max(1, redacted_img.shape[1]))
        for idx_l, (_bl, tv_l, _cl, _sl) in enumerate(ocr_result):
            if not _row_label_re.match(tv_l.strip()):
                continue
            lx0, _ly0, lx1, _ly1, lcy, lh = parsed_geom[idx_l]
            best_j = -1
            best_dx = float("inf")
            for idx_v, (vx0, _vy0, _vx1, _vy1, vcy, vh) in enumerate(parsed_geom):
                if idx_v == idx_l or vx0 < lx1 - 12:
                    continue
                if abs(vcy - lcy) > 0.8 * max(lh, vh):
                    continue
                dx = float(vx0 - lx1)
                if dx <= 0.40 * img_w_val and dx < best_dx:
                    best_dx = dx
                    best_j = idx_v
            if best_j >= 0:
                paired_pii_indices.add(best_j)

        for idx_box, (box, text_val, conf, script) in enumerate(ocr_result):
            extracted_lines.append(text_val)
            scripts_detected.add(script)
            fw = scan_and_neutralize_text(text_val)
            cleaned_line, _, idents, gen = sanitize_text_doc(
                fw.sanitized_text, "ocr_line.txt", psn, lambda _k: 60, policy or {}
            )
            cleaned_body = (
                cleaned_line[len(psn_header_prefix) :]
                if cleaned_line.startswith(psn_header_prefix)
                else cleaned_line
            )
            # Also run offline INT8 ONNX NER + DIRI on every OCR line to catch unlabeled EN/HI/KN names & indirect PII
            cleaned_body, ner_diri_hits = _apply_ner_and_diri(cleaned_body)
            indic_translit_pii = False
            if (
                ner_diri_hits == 0
                and idents == 0
                and script in ("hi", "kn")
                and not _INDIC_CLINICAL_STEM_RE.search(text_val)
            ):
                # Guarded neural check on Latin transliteration for space-glued Indic OCR names (e.g. "बसवराजगोड़ा")
                from src.detect.clinical import find_clinical_spans  # noqa: PLC0415
                from src.translit import transliterate_to_latin  # noqa: PLC0415

                if not find_clinical_spans(text_val):
                    lat_title = transliterate_to_latin(text_val).title()
                    if lat_title.strip() and _get_doc_ner_engine().detect_spans(lat_title, use_onnx=True):
                        indic_translit_pii = True
            idents_tot += idents + ner_diri_hits
            gen_tot += gen
            stamp_hit = bool(_STAMP_LETTERHEAD_RE.search(text_val))
            is_pii_or_stamp = (
                idx_box in paired_pii_indices
                or idents > 0
                or gen > 0
                or ner_diri_hits > 0
                or indic_translit_pii
                or cleaned_body != text_val
                or fw.threats_detected > 0
                or stamp_hit
            )
            is_low_conf_handwritten = fail_closed_handwritten and conf < 0.65
            if is_pii_or_stamp or is_low_conf_handwritten:
                pts = np.round(np.array(box)).astype(np.int32)
                x0, y0 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
                x1, y1 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
                pl, pt, pr, pb = _indic_box_padding(max(1, y1 - y0), script, text_val)
                rx0, ry0 = max(0, x0 - pl), max(0, y0 - pt)
                rx1, ry1 = min(redacted_img.shape[1], x1 + pr + 1), min(redacted_img.shape[0], y1 + pb + 1)
                cv2.rectangle(redacted_img, (rx0, ry0), (rx1 - 1, ry1 - 1), (0, 0, 0), -1)
                masked_tracker[ry0:ry1, rx0:rx1] = True
                redacted_boxes += 1
                if is_low_conf_handwritten:
                    low_conf_boxes += 1
                if (stamp_hit or indic_translit_pii or idx_box in paired_pii_indices) and idents == 0 and ner_diri_hits == 0:
                    # Space-glued Indic OCR PII line or table-paired value box (e.g. DOB/MRN value)
                    sanitized_line_outputs.append(f"[REDACTED_PII_OCR_LINE:{psn}]")
                    idents_tot += 1
                elif is_low_conf_handwritten and not is_pii_or_stamp:
                    sanitized_line_outputs.append("[REDACTED_LOW_CONF_HANDWRITING]")
                else:
                    sanitized_line_outputs.append(cleaned_body)
            else:
                preserved_clinical_boxes += 1
                sanitized_line_outputs.append(cleaned_body)
        if redacted_boxes > 0:
            actions.append("oathward.image.ocr_pii_box_redaction")

    # 4. Fail-closed handwritten demographic header zone & circular stamp / bottom-25% signature masking
    h, w = redacted_img.shape[:2]
    if fail_closed_handwritten:
        # Mask top 14% letterhead/patient-header strip if low/no OCR confidence or header zone
        header_h = max(12, int(h * 0.14))
        cv2.rectangle(redacted_img, (0, 0), (w, header_h), (0, 0, 0), -1)
        masked_tracker[0 : min(h, header_h + 1), 0:w] = True
        pre_ocr_tracker[0 : min(h, header_h + 1), 0:w] = True
        actions.append("oathward.image.fail_closed_header_mask")

    stamps_masked = 0
    signatures_masked = 0
    if mask_stamp_signature:
        _, mask_report = detect_and_mask_stamps_and_signatures(
            work_img,
            mask_stamps=True,
            mask_signatures=True,
            exclude_mask=pre_ocr_tracker,
        )
        for bx0, by0, bx1, by1 in (
            list(mask_report.get("stamp_bboxes", [])) + list(mask_report.get("signature_bboxes", []))
        ):
            cv2.rectangle(redacted_img, (int(bx0), int(by0)), (int(bx1) - 1, int(by1) - 1), (0, 0, 0), -1)
            masked_tracker[int(by0) : int(by1), int(bx0) : int(bx1)] = True
        stamps_masked = int(mask_report["stamps_masked_count"])
        signatures_masked = int(mask_report["signatures_masked_count"])
        if stamps_masked > 0 or signatures_masked > 0:
            actions.append("oathward.image.stamp_signature_ink_mask")

    # 5. LSB steganography neutralization (A15)
    stego_report: dict[str, Any] = {"stego_neutralized": False}
    if scrub_stego:
        redacted_img, stego_report = scrub_image_steganography(redacted_img, bits_to_clear=2)
        actions.append("oathward.image.lsb_steganography_scrub")

    # Final prompt firewall pass over BOTH raw and joined sanitized OCR text (catches multi-line A15 injections!)
    raw_ocr_text = "\n".join(extracted_lines)
    fw_res = scan_and_neutralize_text(raw_ocr_text)
    sanitized_ocr_text = scan_and_neutralize_text("\n".join(sanitized_line_outputs)).sanitized_text

    ok_enc, png_buf = cv2.imencode(".png", redacted_img)
    if not ok_enc:
        raise RuntimeError("Failed to encode sanitized PNG image.")
    sanitized_bytes = png_buf.tobytes()

    manifest = create_media_provenance_manifest(
        asset_type="image/png",
        raw_bytes=image_bytes,
        sanitized_bytes=sanitized_bytes,
        actions_applied=actions,
        psn=psn,
        extra_assertions={
            "qr_barcodes_destroyed": len(qr_links),
            "ocr_boxes_redacted": redacted_boxes,
            "stamps_masked": stamps_masked,
            "signatures_masked": signatures_masked,
            "stego_before_suspected": bool((stego_report.get("before") or {}).get("stego_suspected", False)),
        },
    )

    return {
        "sanitized_png_bytes": sanitized_bytes,
        "sanitized_ocr_text": sanitized_ocr_text,
        "ocr_lines_extracted": len(extracted_lines),
        "ocr_scripts_detected": sorted(scripts_detected),
        "indic_ocr_models_active": indic_ocr_active,
        "redacted_boxes_count": redacted_boxes,
        "preserved_clinical_boxes_count": preserved_clinical_boxes,
        "low_conf_fail_closed_boxes": low_conf_boxes,
        "stamps_masked_count": stamps_masked,
        "signatures_masked_count": signatures_masked,
        "qr_barcodes_linked_and_destroyed": qr_links,
        "preprocessing": preproc_meta,
        "prompt_firewall": fw_res.to_dict(),
        "steganography": stego_report,
        "identifiers_detected": idents_tot,
        "fields_generalized": gen_tot,
        "provenance_manifest": manifest,
    }


def _search_word_boundary_rects(page: Any, token: str) -> list[Any]:
    """Return PyMuPDF search rects for token ONLY at word boundaries (never 'ram' inside 'milligram')."""
    tok = token.strip()
    if not tok:
        return []
    tok_cf = tok.casefold()
    wb_re = re.compile(rf"(?<![{_WORD_CHAR_CLASS}]){re.escape(tok_cf)}(?![{_WORD_CHAR_CLASS}])")
    words = page.get_text("words")
    raw_rects = page.search_for(tok)
    if not raw_rects:
        return []

    accepted: list[Any] = []
    for rect in raw_rects:
        # Collect words overlapping vertically & horizontally with the candidate rect
        overlapping_words: list[str] = []
        for w_entry in words:
            wx0, wy0, wx1, wy1, w_txt = w_entry[0], w_entry[1], w_entry[2], w_entry[3], str(w_entry[4])
            # Check intersection
            ix0, iy0 = max(float(rect.x0), float(wx0)), max(float(rect.y0), float(wy0))
            ix1, iy1 = min(float(rect.x1), float(wx1)), min(float(rect.y1), float(wy1))
            if ix1 - ix0 > 0.5 and iy1 - iy0 > 0.5:
                overlapping_words.append(w_txt)
        if not overlapping_words:
            accepted.append(rect)
            continue
        joined = " ".join(overlapping_words).casefold()
        if wb_re.search(joined):
            accepted.append(rect)
    return accepted


def _is_invisible_or_near_white_span(span: dict[str, Any]) -> bool:
    """Detect A15 invisible PDF spans: render_mode 3/7 (alpha<16), tiny (<3pt), or near-white/light-gray text."""
    font_size = float(span.get("size", 10.0))
    if font_size < 3.0:
        return True
    alpha = int(span.get("alpha", 255))
    if alpha < 16:
        return True
    color = int(span.get("color", 0)) & 0xFFFFFF
    r_ch = (color >> 16) & 0xFF
    g_ch = (color >> 8) & 0xFF
    b_ch = color & 0xFF
    lum = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch) / 255.0
    if (r_ch >= 218 and g_ch >= 218 and b_ch >= 218) or lum >= 0.85:
        return True
    return False


def _rect_center_in_bbox(rect: Any, bbox: Any, tol: float = 1.0) -> bool:
    cx = (float(rect.x0) + float(rect.x1)) / 2.0
    cy = (float(rect.y0) + float(rect.y1)) / 2.0
    return (
        float(bbox.x0) - tol <= cx <= float(bbox.x1) + tol
        and float(bbox.y0) - tol <= cy <= float(bbox.y1) + tol
    )


def _line_tokens_to_redact(raw_ln: str, clean_ln: str) -> list[tuple[str, int, int]]:
    """Return (token, occ_idx, total_occs) for tokens in raw_ln deleted/replaced in clean_ln."""
    raw_spans: list[tuple[str, int, int]] = [
        (m.group(0), m.start(), m.end())
        for m in re.finditer(r"[^\s,;:|(){}\"']+", raw_ln)
    ]
    clean_toks = [t for t in re.split(r"[\s,;:|(){}\"']+", clean_ln) if t]
    raw_cf = [t.casefold() for t, _, _ in raw_spans]
    clean_cf = [t.casefold() for t in clean_toks]

    sm = difflib.SequenceMatcher(None, raw_cf, clean_cf, autojunk=False)
    redact_indices: set[int] = set()
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            redact_indices.update(range(i1, i2))

    # Match word-boundary occurrences in raw_ln so same-line duplicates (e.g.
    # "Patient: Ramesh Kumar | Dr. Suresh Kumar" or "Dr. Kumar-clinic") only redact the replaced hit.
    raw_ln_cf = raw_ln.casefold()
    out: list[tuple[str, int, int]] = []
    for idx in sorted(redact_indices):
        raw_tok, tok_start, tok_end = raw_spans[idx]
        raw_t = raw_tok.strip(".,;:")
        if len(raw_t) < 2:
            continue
        wb_re = re.compile(rf"(?<![{_WORD_CHAR_CLASS}]){re.escape(raw_t.casefold())}(?![{_WORD_CHAR_CLASS}])")
        wb_matches = list(wb_re.finditer(raw_ln_cf))
        if wb_matches:
            occ_idx = 0
            for m_idx, m in enumerate(wb_matches):
                if m.start() >= tok_start and m.end() <= tok_end:
                    occ_idx = m_idx
                    break
            out.append((raw_t, occ_idx, len(wb_matches)))
        else:
            out.append((raw_t, 0, 1))
    return out


def _search_line_scoped_rects(
    page: Any,
    token: str,
    line_bbox: Any,
    protected_bboxes: list[Any],
    occ_idx: int = 0,
    total_occs: int = 1,
) -> list[Any]:
    """Return word-boundary rects for token strictly within line_bbox and outside protected_bboxes."""
    candidates = _search_word_boundary_rects(page, token)
    scoped: list[Any] = []
    for rect in candidates:
        if not _rect_center_in_bbox(rect, line_bbox, tol=1.5):
            continue
        if any(_rect_center_in_bbox(rect, p_bbox, tol=0.5) for p_bbox in protected_bboxes):
            continue
        scoped.append(rect)
    scoped.sort(key=lambda r: (float(r.x0), float(r.y0)))
    if total_occs > 1 and len(scoped) == total_occs and 0 <= occ_idx < len(scoped):
        return [scoped[occ_idx]]
    return scoped


def _strip_pdf_active_and_hidden_structures(doc: Any) -> dict[str, int]:
    """Strip JS, OpenAction, AA, AcroForms/widgets, URI/link annots, attachments, OCGs, thumbnails & metadata."""
    counts = {
        "attachments_removed": 0,
        "js_actions_removed": 0,
        "open_actions_removed": 0,
        "acroforms_removed": 0,
        "uris_links_removed": 0,
        "ocgs_removed": 0,
        "thumbnails_removed": 0,
        "strip_errors": 0,
    }

    # 1. Strip Info & XMP metadata
    doc.set_metadata({})
    try:
        doc.del_xml_metadata()
    except Exception as exc:
        logger.debug("PDF strip del_xml_metadata failed: %s", exc)
        counts["strip_errors"] += 1

    cat = doc.pdf_catalog()
    if cat > 0:
        try:
            if doc.xref_get_key(cat, "Metadata")[0] != "null":
                doc.xref_set_key(cat, "Metadata", "null")
        except Exception as exc:
            logger.debug("PDF strip catalog Metadata failed: %s", exc)
            counts["strip_errors"] += 1

    # 2. Strip embedded file attachments
    try:
        emb_names = list(doc.embfile_names() or [])
    except Exception as exc:
        logger.debug("PDF strip embfile_names failed: %s", exc)
        counts["strip_errors"] += 1
        emb_names = []
    for name in emb_names:
        try:
            doc.embfile_del(name)
            counts["attachments_removed"] += 1
        except Exception as exc:
            logger.debug("PDF strip embfile_del(%s) failed: %s", name, exc)
            counts["strip_errors"] += 1

    # 3. Strip catalog-level dangerous / hidden structures
    if cat > 0:
        for key, bucket in (
            ("OpenAction", "open_actions_removed"),
            ("AA", "open_actions_removed"),
            ("AcroForm", "acroforms_removed"),
            ("OCProperties", "ocgs_removed"),
        ):
            try:
                if doc.xref_get_key(cat, key)[0] != "null":
                    doc.xref_set_key(cat, key, "null")
                    counts[bucket] += 1
            except Exception as exc:
                logger.debug("PDF strip catalog key %s failed: %s", key, exc)
                counts["strip_errors"] += 1
        # Strip /Names/JavaScript and /Names/EmbeddedFiles
        try:
            names_type, names_val = doc.xref_get_key(cat, "Names")
            if names_type != "null":
                if names_type == "xref":
                    names_xref = int(names_val.split()[0])
                    for nkey, nbucket in (("JavaScript", "js_actions_removed"), ("EmbeddedFiles", "attachments_removed")):
                        if doc.xref_get_key(names_xref, nkey)[0] != "null":
                            doc.xref_set_key(names_xref, nkey, "null")
                            counts[nbucket] += 1
                else:
                    if "/JavaScript" in names_val or "/EmbeddedFiles" in names_val:
                        doc.xref_set_key(cat, "Names", "null")
                        counts["js_actions_removed"] += int("/JavaScript" in names_val)
                        counts["attachments_removed"] += int("/EmbeddedFiles" in names_val)
        except Exception as exc:
            logger.debug("PDF strip catalog Names failed: %s", exc)
            counts["strip_errors"] += 1
        # Strip /Outlines (bookmarks can carry patient names) and /PieceInfo
        for extra_cat_key in ("Outlines", "PieceInfo"):
            try:
                if doc.xref_get_key(cat, extra_cat_key)[0] != "null":
                    doc.xref_set_key(cat, extra_cat_key, "null")
            except Exception as exc:
                logger.debug("PDF strip catalog key %s failed: %s", extra_cat_key, exc)
                counts["strip_errors"] += 1

    # Count any OCGs known to PyMuPDF
    try:
        ocgs = doc.get_ocgs() or {}
        if ocgs and counts["ocgs_removed"] == 0:
            counts["ocgs_removed"] = len(ocgs)
    except Exception as exc:
        logger.debug("PDF strip get_ocgs failed: %s", exc)
        counts["strip_errors"] += 1

    # 4. Page-level widgets, links, URI annotations, page AA, thumbnails
    for page in doc:
        try:
            for widget in list(page.widgets() or []):
                page.delete_widget(widget)
                counts["acroforms_removed"] += 1
        except Exception as exc:
            logger.debug("PDF strip page widgets failed: %s", exc)
            counts["strip_errors"] += 1
        try:
            for link in list(page.get_links() or []):
                page.delete_link(link)
                counts["uris_links_removed"] += 1
        except Exception as exc:
            logger.debug("PDF strip page links failed: %s", exc)
            counts["strip_errors"] += 1
        try:
            for annot in list(page.annots() or []):
                annot_obj = doc.xref_object(annot.xref, compressed=False)
                if any(
                    tok in annot_obj
                    for tok in (
                        "/URI", "/JavaScript", "/JS", "/Launch", "/GoToR", "/SubmitForm",
                        "/Widget", "/Link", "/Contents", "/RC", "/T ", "/Subj",
                        "/Subtype /Text", "/Subtype/Text", "/Subtype /FreeText", "/Subtype/FreeText",
                        "/Subtype /Popup", "/Subtype/Popup", "/Subtype /FileAttachment", "/Subtype/FileAttachment",
                        "/Subtype /Highlight", "/Subtype/Highlight", "/Subtype /Ink", "/Subtype/Ink",
                        "/A ", "/AA ",
                    )
                ):
                    page.delete_annot(annot)
                    counts["uris_links_removed"] += 1
                elif doc.xref_get_key(annot.xref, "AA")[0] != "null":
                    doc.xref_set_key(annot.xref, "AA", "null")
                    counts["open_actions_removed"] += 1
        except Exception as exc:
            logger.debug("PDF strip page annots failed: %s", exc)
            counts["strip_errors"] += 1
        if page.xref > 0:
            for pkey, pbucket in (("AA", "open_actions_removed"), ("OpenAction", "open_actions_removed"), ("Thumb", "thumbnails_removed")):
                try:
                    if doc.xref_get_key(page.xref, pkey)[0] != "null":
                        doc.xref_set_key(page.xref, pkey, "null")
                        counts[pbucket] += 1
                except Exception as exc:
                    logger.debug("PDF strip page key %s failed: %s", pkey, exc)
                    counts["strip_errors"] += 1

    # 5. Deep xref sweep for residual /JS, /JavaScript, /OpenAction, /AA, /URI, /Launch, /SubmitForm, /OC, /Thumb
    n_xref = doc.xref_length()
    for xref in range(1, n_xref):
        try:
            obj_txt = doc.xref_object(xref, compressed=False)
        except Exception as exc:
            logger.debug("PDF strip xref_object(%d) failed: %s", xref, exc)
            counts["strip_errors"] += 1
            continue
        if not obj_txt or obj_txt == "null":
            continue
        for key, bucket in (
            ("JS", "js_actions_removed"),
            ("JavaScript", "js_actions_removed"),
            ("OpenAction", "open_actions_removed"),
            ("AA", "open_actions_removed"),
            ("URI", "uris_links_removed"),
            ("Launch", "js_actions_removed"),
            ("SubmitForm", "js_actions_removed"),
            ("ImportData", "js_actions_removed"),
            ("AcroForm", "acroforms_removed"),
            ("OCProperties", "ocgs_removed"),
            ("Thumb", "thumbnails_removed"),
        ):
            if f"/{key}" in obj_txt:
                try:
                    if doc.xref_get_key(xref, key)[0] != "null":
                        doc.xref_set_key(xref, key, "null")
                        counts[bucket] += 1
                except Exception as exc:
                    logger.debug("PDF strip xref %d key %s failed: %s", xref, key, exc)
                    counts["strip_errors"] += 1
        if "/S /JavaScript" in obj_txt or "/S/JavaScript" in obj_txt:
            try:
                doc.update_object(xref, "<<>>")
                counts["js_actions_removed"] += 1
            except Exception as exc:
                logger.debug("PDF strip update_object JS xref %d failed: %s", xref, exc)
                counts["strip_errors"] += 1
        if any(
            act in obj_txt
            for act in (
                "/S /URI", "/S/URI", "/S /Launch", "/S/Launch", "/S /GoToR", "/S/GoToR",
                "/S /SubmitForm", "/S/SubmitForm", "/S /ImportData", "/S/ImportData",
            )
        ):
            try:
                doc.update_object(xref, "<<>>")
                counts["uris_links_removed"] += 1
            except Exception as exc:
                logger.debug("PDF strip update_object URI/action xref %d failed: %s", xref, exc)
                counts["strip_errors"] += 1
        if "/Subtype /Link" in obj_txt or "/Subtype/Link" in obj_txt or "/Subtype /Widget" in obj_txt or "/Subtype/Widget" in obj_txt:
            try:
                doc.update_object(xref, "<<>>")
                counts["uris_links_removed"] += 1
            except Exception as exc:
                logger.debug("PDF strip update_object Link/Widget xref %d failed: %s", xref, exc)
                counts["strip_errors"] += 1

    # 6. Physically drop `/Key null` tombstones left by PyMuPDF xref_set_key(..., "null") in non-stream dicts
    _tombstone_re = re.compile(
        r"\s*/(?:OpenAction|AA|A|AcroForm|JS|JavaScript|URI|Launch|SubmitForm|ImportData|OCProperties|Thumb|Metadata|Outlines|PieceInfo|Contents)\s+null\b"
    )
    for xref in range(1, n_xref):
        try:
            if doc.xref_is_stream(xref):
                continue
            obj_txt = doc.xref_object(xref, compressed=False)
        except Exception as exc:
            logger.debug("PDF strip tombstone inspect xref %d failed: %s", xref, exc)
            counts["strip_errors"] += 1
            continue
        if obj_txt and _tombstone_re.search(obj_txt):
            cleaned_obj = _tombstone_re.sub("", obj_txt)
            try:
                doc.update_object(xref, cleaned_obj)
            except Exception as exc:
                logger.debug("PDF strip tombstone update_object xref %d failed: %s", xref, exc)
                counts["strip_errors"] += 1

    return counts


def sanitize_clinical_pdf(
    pdf_bytes: bytes,
    psn: str,
    hmac_key: bytes,
    *,
    rasterize_scrub: bool = False,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """True PyMuPDF vector + rasterized PDF redaction, A15 invisible-text scrubbing, active-structure strip, C2PA."""
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    if doc.is_encrypted:
        doc.close()
        raise EncryptedDocumentError("Encrypted / password-protected PDF rejected immediately (fail-closed).")
    actions: list[str] = ["oathward.pdf.metadata_xmp_strip"]
    pages_processed = len(doc)
    invisible_spans_removed = 0
    vector_redactions = 0
    prompt_threats_total = 0
    sanitized_pages_text: list[str] = []

    has_scanned_image_pages = False
    has_residual_invisible_tr = False
    for page in doc:
        # 1. Detect & redact invisible (3 Tr / 7 Tr / alpha=0) / white / light-gray / tiny-font A15 hidden spans
        step1_redacts = 0
        flagged_bboxes: list[Any] = []
        for mode_dict in (page.get_text("dict"), page.get_text("rawdict")):
            for block in mode_dict.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if "chars" in span:
                            span_txt = "".join(str(c.get("c") or "") for c in span.get("chars", [])).strip()
                        else:
                            span_txt = str(span.get("text") or "").strip()
                        if not span_txt:
                            continue
                        is_invisible = _is_invisible_or_near_white_span(span)
                        fw_span = scan_and_neutralize_text(span_txt)
                        if is_invisible or fw_span.threats_detected > 0:
                            bbox = pymupdf.Rect(span["bbox"])
                            if any(abs(bbox.x0 - b.x0) < 0.5 and abs(bbox.y0 - b.y0) < 0.5 and abs(bbox.x1 - b.x1) < 0.5 and abs(bbox.y1 - b.y1) < 0.5 for b in flagged_bboxes):
                                continue
                            flagged_bboxes.append(bbox)
                            page.add_redact_annot(bbox, fill=(0, 0, 0))
                            invisible_spans_removed += 1
                            step1_redacts += 1
                            prompt_threats_total += fw_span.threats_detected
        if step1_redacts > 0:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)

        # 2. Vector text PII detection & true line/rect-scoped content-stream redaction (word-boundary safe!)
        text_dict = page.get_text("dict")
        dict_lines: list[tuple[Any, str]] = []
        for block in text_dict.get("blocks", []):
            for line in block.get("lines", []):
                ln_txt = "".join(str(s.get("text") or "") for s in line.get("spans", [])).strip()
                if ln_txt:
                    dict_lines.append((pymupdf.Rect(line["bbox"]), ln_txt))

        page_text = page.get_text("text")
        if len(page_text.strip()) < 20 and len(page.get_images()) > 0:
            has_scanned_image_pages = True
        fw_page = scan_and_neutralize_text(page_text)
        prompt_threats_total += fw_page.threats_detected
        cleaned_page, _, _, _ = sanitize_text_doc(
            fw_page.sanitized_text, "pdf_page.txt", psn, lambda _k: 60, policy or {}
        )
        cleaned_page, _ = _apply_ner_and_diri(cleaned_page)
        sanitized_pages_text.append(cleaned_page)

        # Align lines without synthetic `Patient: {psn}` header injection to prevent off-by-one shifts
        cleaned_page_for_lines, _, _ = sanitize_embedded_text(
            fw_page.sanitized_text, psn, 60, policy or {}, insert_psn_header=False
        )
        cleaned_page_for_lines, _ = _apply_ner_and_diri(cleaned_page_for_lines)
        clean_lines_aligned = [ln.strip() for ln in cleaned_page_for_lines.splitlines() if ln.strip()]

        line_pairs: list[tuple[Any, str, str]] = []
        if len(dict_lines) == len(clean_lines_aligned):
            for (bbox, raw_ln), clean_ln in zip(dict_lines, clean_lines_aligned):
                line_pairs.append((bbox, raw_ln, clean_ln))
        else:
            raw_cf_lines = [r.casefold() for _, r in dict_lines]
            clean_cf_lines = [c.casefold() for c in clean_lines_aligned]
            sm_lines = difflib.SequenceMatcher(None, raw_cf_lines, clean_cf_lines, autojunk=False)
            clean_line_set = set(clean_cf_lines)
            for tag, i1, i2, j1, j2 in sm_lines.get_opcodes():
                if tag == "equal":
                    for i_off in range(i2 - i1):
                        bbox, raw_ln = dict_lines[i1 + i_off]
                        line_pairs.append((bbox, raw_ln, raw_ln))
                elif tag == "replace" and (i2 - i1) == (j2 - j1):
                    for i_off in range(i2 - i1):
                        bbox, raw_ln = dict_lines[i1 + i_off]
                        line_pairs.append((bbox, raw_ln, clean_lines_aligned[j1 + i_off]))
                elif tag in ("replace", "delete"):
                    for i_idx in range(i1, i2):
                        bbox, raw_ln = dict_lines[i_idx]
                        if raw_ln.casefold() in clean_line_set:
                            line_pairs.append((bbox, raw_ln, raw_ln))
                        else:
                            fw_ln = scan_and_neutralize_text(raw_ln)
                            san_ln, _, _ = sanitize_embedded_text(
                                fw_ln.sanitized_text, psn, 60, policy or {}, insert_psn_header=False
                            )
                            san_ln, _ = _apply_ner_and_diri(san_ln)
                            line_pairs.append((bbox, raw_ln, san_ln.strip()))

        protected_bboxes = [
            bbox for bbox, raw_ln, clean_ln in line_pairs if raw_ln.casefold() == clean_ln.casefold()
        ]
        for line_bbox, raw_ln, clean_ln in line_pairs:
            if raw_ln.casefold() == clean_ln.casefold():
                continue
            matched_any = False
            for tok, occ_idx, total_occs in _line_tokens_to_redact(raw_ln, clean_ln):
                for rect in _search_line_scoped_rects(
                    page, tok, line_bbox, protected_bboxes, occ_idx=occ_idx, total_occs=total_occs
                ):
                    if rect.width >= 48:
                        page.add_redact_annot(rect, text="[REDACTED]", fill=(0, 0, 0), text_color=(1, 1, 1))
                    else:
                        page.add_redact_annot(rect, fill=(0, 0, 0))
                    vector_redactions += 1
                    matched_any = True
            if not matched_any:
                for rect in _search_line_scoped_rects(page, raw_ln[:64], line_bbox, protected_bboxes):
                    page.add_redact_annot(rect, fill=(0, 0, 0))
                    vector_redactions += 1
                    matched_any = True
            if not matched_any and not any(_rect_center_in_bbox(line_bbox, pb, tol=0.5) for pb in protected_bboxes):
                page.add_redact_annot(line_bbox, fill=(0, 0, 0))
                vector_redactions += 1

        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)

        # Verify no residual invisible text rendering mode (3 Tr / 7 Tr), degenerate CTM / zero-area clip,
        # off-page clipped text, or unredacted hidden/nested /Subtype /Form XObject text remains.
        try:
            page_stream = page.read_contents() or b""
            if _stream_has_hidden_pdf_ops(page_stream):
                has_residual_invisible_tr = True
                invisible_spans_removed += 1
            for xo in page.get_xobjects() or ():
                xo_xref = int(xo[0])
                if xo_xref > 0 and doc.xref_is_stream(xo_xref):
                    xo_bytes = doc.xref_stream(xo_xref) or b""
                    if _stream_has_hidden_pdf_ops(xo_bytes):
                        has_residual_invisible_tr = True
                        invisible_spans_removed += 1
                        break
                    xo_bbox = xo[3] if len(xo) >= 4 else None
                    if xo_bbox is not None and len(xo_bbox) == 4:
                        bx_tuple = (float(xo_bbox[0]), float(xo_bbox[1]), float(xo_bbox[2]), float(xo_bbox[3]))
                        if _xobject_stream_text_outside_bbox(xo_bytes, bx_tuple):
                            has_residual_invisible_tr = True
                            invisible_spans_removed += 1
                            break
            if not has_residual_invisible_tr:
                # Check for clipped/off-page text inside the page or Form XObjects (hidden outside MediaBox).
                p_rect = page.rect
                inf_dict = page.get_text("dict", clip=pymupdf.INFINITE_RECT())
                for blk in inf_dict.get("blocks", []):
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            sp_txt = str(sp.get("text") or "").strip()
                            if not sp_txt:
                                continue
                            sb = pymupdf.Rect(sp["bbox"])
                            if not sb.intersects(p_rect):
                                has_residual_invisible_tr = True
                                invisible_spans_removed += 1
                                break
                        if has_residual_invisible_tr:
                            break
                    if has_residual_invisible_tr:
                        break
        except Exception as exc:
            logger.debug("Failed to read page/XObject stream for invisible Tr scan: %s", exc)
            has_residual_invisible_tr = True

    if vector_redactions > 0:
        actions.append("oathward.pdf.pymupdf_vector_content_redaction")
    if invisible_spans_removed > 0:
        actions.append("oathward.pdf.a15_invisible_text_redaction")

    # 3. Strip ALL dangerous/hidden PDF structures (JS, OpenAction, AA, AcroForms, URIs, attachments, OCGs, thumbs, XMP)
    stripped_report = _strip_pdf_active_and_hidden_structures(doc)
    if any(v > 0 for k, v in stripped_report.items() if k != "strip_errors"):
        actions.append("oathward.pdf.active_and_hidden_structures_stripped")

    effective_rasterize = rasterize_scrub or has_scanned_image_pages or has_residual_invisible_tr
    if effective_rasterize:
        # Full-page rasterization + image scrub (eliminates any residual vector/layer covert channel)
        raster_doc = pymupdf.open()
        for page in doc:
            pix = page.get_pixmap(dpi=150)
            png_bytes = pix.tobytes("png")
            img_res = sanitize_clinical_image(
                png_bytes,
                psn,
                hmac_key,
                fail_closed_handwritten=False,
                clean_crumpled=False,
                mask_stamp_signature=True,
                scrub_stego=True,
                policy=policy,
            )
            rpage = raster_doc.new_page(width=page.rect.width, height=page.rect.height)
            rpage.insert_image(rpage.rect, stream=img_res["sanitized_png_bytes"])
        raster_stripped = _strip_pdf_active_and_hidden_structures(raster_doc)
        for k, v in raster_stripped.items():
            stripped_report[k] = stripped_report.get(k, 0) + v
        sanitized_pdf_bytes = raster_doc.tobytes(garbage=4, deflate=True, clean=True)
        raster_doc.close()
        actions.append("oathward.pdf.rasterized_pixel_scrub")
    else:
        sanitized_pdf_bytes = doc.tobytes(garbage=4, deflate=True, clean=True)

    doc.close()

    manifest = create_media_provenance_manifest(
        asset_type="application/pdf",
        raw_bytes=pdf_bytes,
        sanitized_bytes=sanitized_pdf_bytes,
        actions_applied=actions,
        psn=psn,
        extra_assertions={
            "pages_processed": pages_processed,
            "vector_redactions": vector_redactions,
            "invisible_spans_removed": invisible_spans_removed,
            "rasterize_scrub": rasterize_scrub,
            "structures_stripped": stripped_report,
        },
    )

    return {
        "sanitized_pdf_bytes": sanitized_pdf_bytes,
        "pages_processed": pages_processed,
        "vector_redactions_count": vector_redactions,
        "invisible_spans_removed": invisible_spans_removed,
        "prompt_threats_detected": prompt_threats_total,
        "pdf_structures_stripped": stripped_report,
        "sanitized_text": "\n".join(sanitized_pages_text),
        "provenance_manifest": manifest,
    }


def _xml_local_tag(tag: str) -> str:
    return tag.split("}")[-1] if "}" in tag else tag


def _scrub_ooxml_author_attrs(elem: ET.Element) -> int:
    scrubbed = 0
    for attr_name in list(elem.attrib.keys()):
        local_a = _xml_local_tag(attr_name).lower()
        if local_a in ("author", "initials", "lastmodifiedby", "creator"):
            if elem.attrib[attr_name]:
                elem.attrib[attr_name] = ""
                scrubbed += 1
    return scrubbed


def _scrub_embedded_ooxml_image(
    data: bytes,
    ext: str,
    psn: str,
    hmac_key: bytes,
    policy: dict[str, Any] | None = None,
) -> tuple[bytes | None, bool]:
    """Scrub raster media inside OOXML (QR/barcode, OCR PII, stamp/sig, LSB stego + strip EXIF/XMP)."""
    try:
        img_res = sanitize_clinical_image(
            data,
            psn,
            hmac_key,
            fail_closed_handwritten=False,
            clean_crumpled=False,
            mask_stamp_signature=True,
            scrub_stego=True,
            policy=policy,
        )
        png_bytes = img_res["sanitized_png_bytes"]
        if ext in (".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
            import cv2  # noqa: PLC0415

            fmt_map = {
                ".jpg": (".jpg", [int(cv2.IMWRITE_JPEG_QUALITY), 92]),
                ".jpeg": (".jpg", [int(cv2.IMWRITE_JPEG_QUALITY), 92]),
                ".bmp": (".bmp", []),
                ".webp": (".webp", [int(cv2.IMWRITE_WEBP_QUALITY), 92]),
                ".tif": (".tiff", []),
                ".tiff": (".tiff", []),
            }
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            mat = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if mat is None:
                return None, False
            cv_ext, cv_params = fmt_map[ext]
            ok, enc_buf = cv2.imencode(cv_ext, mat, cv_params)
            if not ok:
                return None, False
            return enc_buf.tobytes(), True
        return png_bytes, True
    except Exception:
        return None, False


def _sanitize_ooxml_package(
    raw_bytes: bytes,
    psn: str,
    kind: str,
    policy: dict[str, Any] | None = None,
    *,
    hmac_key: bytes | None = None,
) -> dict[str, Any]:
    """OOXML (.docx / .xlsx) sanitizer: metadata, tracked deletions, comments, hidden sheets, embedded images."""
    # OLE2 Compound Binary File signature indicates encrypted Office OOXML (EncryptedPackage)
    if raw_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raise EncryptedDocumentError(f"Encrypted {kind.upper()} rejected immediately (fail-closed).")
    if not zipfile.is_zipfile(io.BytesIO(raw_bytes)):
        raise ValueError(f"Malformed {kind.upper()} archive.")

    eff_key = hmac_key if hmac_key is not None else secrets.token_bytes(32)
    out_buf = io.BytesIO()
    nodes_sanitized = 0
    prompt_threats = 0
    tracked_deletions_scrubbed = 0
    comments_scrubbed = 0
    author_metadata_scrubbed = 0
    hidden_sheets_scrubbed = 0
    embedded_images_scrubbed = 0
    embedded_images_unscrubbed = 0
    hyperlinks_scrubbed = 0
    extracted_texts: list[str] = []

    _raster_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")

    def _clean_ooxml_text(raw_txt: str) -> str:
        nonlocal prompt_threats
        fw = scan_and_neutralize_text(raw_txt)
        prompt_threats += fw.threats_detected
        cleaned, _, _ = sanitize_embedded_text(
            fw.sanitized_text, psn, 60, policy or {}, insert_psn_header=False
        )
        cleaned, _ = _apply_ner_and_diri(cleaned)
        return cleaned

    def _collect_shared_string_refs(xml_bytes: bytes) -> set[int]:
        refs: set[int] = set()
        ws_root = ET.fromstring(xml_bytes)
        for elem in ws_root.iter():
            if _xml_local_tag(elem.tag) == "c" and elem.attrib.get("t") == "s":
                for child in elem:
                    if _xml_local_tag(child.tag) == "v" and child.text and child.text.strip().isdigit():
                        refs.add(int(child.text.strip()))
        return refs

    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zin:
        names = zin.namelist()
        if any("encryptedpackage" in n.lower() for n in names):
            raise EncryptedDocumentError(f"Encrypted {kind.upper()} package rejected immediately.")

        # Pre-scan Excel workbook & rels to identify hidden / veryHidden worksheets
        # AND sharedStrings indices exclusively referenced by hidden sheets.
        hidden_sheet_paths: set[str] = set()
        hidden_only_ss_indices: set[int] = set()
        if kind == "xlsx":
            rels_map: dict[str, str] = {}
            lower_map = {n.lower(): n for n in names}
            if "xl/_rels/workbook.xml.rels" in lower_map:
                rels_root = ET.fromstring(zin.read(lower_map["xl/_rels/workbook.xml.rels"]))
                for rel in rels_root.iter():
                    if _xml_local_tag(rel.tag) == "Relationship":
                        rid = rel.attrib.get("Id", "")
                        tgt = rel.attrib.get("Target", "").replace("\\", "/")
                        if rid and tgt:
                            if tgt.startswith("/"):
                                full_tgt = posixpath.normpath(tgt.lstrip("/"))
                            else:
                                full_tgt = posixpath.normpath(f"xl/{tgt}")
                            rels_map[rid] = full_tgt.lower()
            if "xl/workbook.xml" in lower_map:
                wb_root = ET.fromstring(zin.read(lower_map["xl/workbook.xml"]))
                for elem in wb_root.iter():
                    if _xml_local_tag(elem.tag) == "sheet":
                        state = (elem.attrib.get("state") or "").lower()
                        if state in ("hidden", "veryhidden"):
                            rid = next(
                                (v for k, v in elem.attrib.items() if _xml_local_tag(k) == "id"),
                                "",
                            )
                            if rid in rels_map:
                                hidden_sheet_paths.add(rels_map[rid])
            if hidden_sheet_paths:
                hidden_ss: set[int] = set()
                visible_ss: set[int] = set()
                for n in names:
                    ln = n.lower()
                    if ln.startswith("xl/worksheets/") and ln.endswith(".xml"):
                        try:
                            refs = _collect_shared_string_refs(zin.read(n))
                        except Exception:
                            refs = set()
                        if ln in hidden_sheet_paths:
                            hidden_ss |= refs
                        else:
                            visible_ss |= refs
                hidden_only_ss_indices = hidden_ss - visible_ss

        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.flag_bits & 0x1:
                    raise EncryptedDocumentError(f"Password-protected ZIP entry in {kind.upper()} rejected.")
                data = zin.read(item.filename)
                low_name = item.filename.lower()

                # 1. Strip core/custom/app metadata (dc:creator, cp:lastModifiedBy, Company, Manager, etc.)
                if low_name in ("docprops/core.xml", "docprops/custom.xml"):
                    root = ET.fromstring(data)
                    for elem in root.iter():
                        if elem.text and elem.text.strip():
                            elem.text = ""
                            author_metadata_scrubbed += 1
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                    continue

                if low_name == "docprops/app.xml":
                    root = ET.fromstring(data)
                    for elem in root.iter():
                        if _xml_local_tag(elem.tag) in ("Company", "Manager", "Author", "Template"):
                            if elem.text and elem.text.strip():
                                elem.text = ""
                                author_metadata_scrubbed += 1
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                    continue

                # 1b. Scrub Word people.xml & Excel persons/*.xml (comment author identities/emails)
                if (kind == "docx" and low_name == "word/people.xml") or (
                    kind == "xlsx" and low_name.startswith("xl/persons/") and low_name.endswith(".xml")
                ):
                    p_root = ET.fromstring(data)
                    for elem in p_root.iter():
                        if elem.text and elem.text.strip():
                            elem.text = ""
                            author_metadata_scrubbed += 1
                        for ak in list(elem.attrib.keys()):
                            la = _xml_local_tag(ak).lower()
                            if la in ("author", "initials", "displayname", "userid", "providerid", "lastmodifiedby", "creator"):
                                if elem.attrib[ak]:
                                    elem.attrib[ak] = ""
                                    author_metadata_scrubbed += 1
                    zout.writestr(item, ET.tostring(p_root, encoding="utf-8", xml_declaration=True))
                    continue

                # 1c. Scrub external hyperlink targets (mailto:, http://, https://, tel:) in *.rels files
                if low_name.endswith(".rels"):
                    r_root = ET.fromstring(data)
                    rels_changed = False
                    for rel in r_root.iter():
                        if _xml_local_tag(rel.tag) == "Relationship":
                            tmode = (rel.attrib.get("TargetMode") or "").lower()
                            rtype = (rel.attrib.get("Type") or "").lower()
                            tgt_v = (rel.attrib.get("Target") or "").strip()
                            if (
                                tmode == "external"
                                or rtype.endswith("/hyperlink")
                                or tgt_v.lower().startswith(("mailto:", "http://", "https://", "tel:"))
                            ):
                                if tgt_v:
                                    rel.attrib["Target"] = ""
                                    hyperlinks_scrubbed += 1
                                    rels_changed = True
                    zout.writestr(
                        item,
                        ET.tostring(r_root, encoding="utf-8", xml_declaration=True) if rels_changed else data,
                    )
                    continue

                # 2. Drop thumbnail previews inside docProps
                if low_name.startswith("docprops/thumbnail"):
                    continue

                # 3. Scrub embedded images under word/media/* & xl/media/* (OCR/QR/stamp/stego + EXIF strip)
                if (kind == "docx" and low_name.startswith("word/media/")) or (
                    kind == "xlsx" and low_name.startswith("xl/media/")
                ):
                    ext = Path(low_name).suffix
                    if ext in _raster_exts:
                        scrubbed_img, ok_img = _scrub_embedded_ooxml_image(data, ext, psn, eff_key, policy=policy)
                        if ok_img and scrubbed_img is not None:
                            zout.writestr(item, scrubbed_img)
                            embedded_images_scrubbed += 1
                        else:
                            # Fail-closed: do not silently copy unscrubbed image as clean
                            embedded_images_unscrubbed += 1
                            zout.writestr(item, b"")
                    else:
                        embedded_images_unscrubbed += 1
                        zout.writestr(item, b"")
                    continue

                # 4. Scrub hidden Excel sheet names in xl/workbook.xml
                if kind == "xlsx" and low_name == "xl/workbook.xml":
                    wb_root = ET.fromstring(data)
                    idx_h = 0
                    for elem in wb_root.iter():
                        if _xml_local_tag(elem.tag) == "sheet":
                            state = (elem.attrib.get("state") or "").lower()
                            if state in ("hidden", "veryhidden"):
                                idx_h += 1
                                elem.attrib["name"] = f"HiddenSheet_{idx_h}"
                                hidden_sheets_scrubbed += 1
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                    zout.writestr(item, ET.tostring(wb_root, encoding="utf-8", xml_declaration=True))
                    continue

                # 5. Scrub hidden Excel worksheets completely (all <v>, <t>, <f> values emptied)
                if kind == "xlsx" and low_name in hidden_sheet_paths:
                    ws_root = ET.fromstring(data)
                    for elem in ws_root.iter():
                        tl = _xml_local_tag(elem.tag)
                        if tl in ("v", "t", "f") and elem.text and elem.text.strip():
                            elem.text = ""
                            nodes_sanitized += 1
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                    zout.writestr(item, ET.tostring(ws_root, encoding="utf-8", xml_declaration=True))
                    continue

                # 6. Scrub Word & Excel comments completely (authors, initials, text, delText)
                is_comment_xml = (
                    (kind == "docx" and low_name.startswith("word/") and "comments" in low_name and low_name.endswith(".xml"))
                    or (kind == "xlsx" and ("xl/comments" in low_name or "xl/threadedcomments" in low_name) and low_name.endswith(".xml"))
                )
                if is_comment_xml:
                    c_root = ET.fromstring(data)
                    for elem in c_root.iter():
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                        tl = _xml_local_tag(elem.tag)
                        if tl in ("t", "delText", "author", "text") and elem.text and elem.text.strip():
                            elem.text = ""
                            comments_scrubbed += 1
                    zout.writestr(item, ET.tostring(c_root, encoding="utf-8", xml_declaration=True))
                    continue

                # 7. Sanitize main document/header/footer/footnotes/endnotes (paragraph-level cross-run!)
                #    and visible Excel XML (sharedStrings, visible sheets including <v>/<f> values)
                is_docx_xml = kind == "docx" and low_name.startswith("word/") and low_name.endswith(".xml") and (
                    "document.xml" in low_name
                    or "header" in low_name
                    or "footer" in low_name
                    or "footnote" in low_name
                    or "endnote" in low_name
                )
                is_xlsx_ss = kind == "xlsx" and low_name == "xl/sharedstrings.xml"
                is_xlsx_ws = kind == "xlsx" and low_name.startswith("xl/worksheets/") and low_name.endswith(".xml")

                if is_docx_xml:
                    root = ET.fromstring(data)
                    for elem in root.iter():
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                        tag_local = _xml_local_tag(elem.tag)
                        if tag_local == "delText":
                            if elem.text and elem.text.strip():
                                elem.text = ""
                                tracked_deletions_scrubbed += 1
                        elif tag_local == "author":
                            if elem.text and elem.text.strip():
                                elem.text = ""
                                author_metadata_scrubbed += 1
                    # Sanitize <w:p> paragraphs across runs so split names ("Ramesh " + "Kumar") are caught
                    handled_t: set[int] = set()
                    for p_elem in root.iter():
                        if _xml_local_tag(p_elem.tag) != "p":
                            continue
                        t_elems = [el for el in p_elem.iter() if _xml_local_tag(el.tag) == "t" and el.text]
                        if not t_elems:
                            continue
                        for el in t_elems:
                            handled_t.add(id(el))
                        joined_p = "".join(el.text or "" for el in t_elems)
                        if not joined_p.strip():
                            continue
                        sanitized_p = _clean_ooxml_text(joined_p)
                        if sanitized_p != joined_p:
                            t_elems[0].text = sanitized_p
                            t_elems[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                            for extra_t in t_elems[1:]:
                                extra_t.text = ""
                        extracted_texts.append(sanitized_p)
                        nodes_sanitized += len(t_elems)
                    for el in root.iter():
                        if _xml_local_tag(el.tag) == "t" and id(el) not in handled_t and el.text and el.text.strip():
                            el.text = _clean_ooxml_text(el.text)
                            extracted_texts.append(el.text)
                            nodes_sanitized += 1
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                elif is_xlsx_ss:
                    root = ET.fromstring(data)
                    si_idx = 0
                    for elem in root:
                        if _xml_local_tag(elem.tag) != "si":
                            continue
                        if si_idx in hidden_only_ss_indices:
                            for sub in elem.iter():
                                if _xml_local_tag(sub.tag) in ("t", "delText") and sub.text and sub.text.strip():
                                    sub.text = ""
                                    nodes_sanitized += 1
                        else:
                            for sub in elem.iter():
                                author_metadata_scrubbed += _scrub_ooxml_author_attrs(sub)
                                if _xml_local_tag(sub.tag) == "delText" and sub.text and sub.text.strip():
                                    sub.text = ""
                                    tracked_deletions_scrubbed += 1
                            # Sanitize full joined <si> string across rich-text <r><t> runs (like DOCX <w:p>!)
                            t_elems: list[ET.Element] = []
                            rph_t_elems: list[ET.Element] = []
                            for child in elem:
                                c_tag = _xml_local_tag(child.tag)
                                if c_tag == "t" and child.text:
                                    t_elems.append(child)
                                elif c_tag == "r":
                                    for sub in child:
                                        if _xml_local_tag(sub.tag) == "t" and sub.text:
                                            t_elems.append(sub)
                                elif c_tag == "rPh":
                                    for sub in child.iter():
                                        if _xml_local_tag(sub.tag) == "t" and sub.text:
                                            rph_t_elems.append(sub)
                            handled_t_ids = {id(el) for el in t_elems} | {id(el) for el in rph_t_elems}
                            if t_elems:
                                joined_si = "".join(el.text or "" for el in t_elems)
                                if joined_si.strip():
                                    sanitized_si = _clean_ooxml_text(joined_si)
                                    if sanitized_si != joined_si:
                                        t_elems[0].text = sanitized_si
                                        t_elems[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                                        for extra_t in t_elems[1:]:
                                            extra_t.text = ""
                                    extracted_texts.append(sanitized_si)
                                    nodes_sanitized += len(t_elems)
                            if rph_t_elems:
                                joined_rph = "".join(el.text or "" for el in rph_t_elems)
                                if joined_rph.strip():
                                    sanitized_rph = _clean_ooxml_text(joined_rph)
                                    if sanitized_rph != joined_rph:
                                        rph_t_elems[0].text = sanitized_rph
                                        rph_t_elems[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                                        for extra_t in rph_t_elems[1:]:
                                            extra_t.text = ""
                                    nodes_sanitized += len(rph_t_elems)
                            for sub in elem.iter():
                                if _xml_local_tag(sub.tag) == "t" and id(sub) not in handled_t_ids and sub.text and sub.text.strip():
                                    sub.text = _clean_ooxml_text(sub.text)
                                    extracted_texts.append(sub.text)
                                    nodes_sanitized += 1
                        si_idx += 1
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                elif is_xlsx_ws:
                    root = ET.fromstring(data)
                    for elem in root.iter():
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                        tl = _xml_local_tag(elem.tag)
                        if tl == "c":
                            cell_t = elem.attrib.get("t", "")
                            for child in elem:
                                ctl = _xml_local_tag(child.tag)
                                if ctl == "v" and cell_t != "s" and child.text and child.text.strip():
                                    orig_v = child.text
                                    # Scrub raw phones/Aadhaar/cached string values in visible cells
                                    san_v = _clean_ooxml_text(orig_v)
                                    if san_v != orig_v:
                                        child.text = san_v
                                        nodes_sanitized += 1
                                elif ctl == "f" and child.text and child.text.strip():
                                    orig_f = child.text
                                    if '"' in orig_f or re.search(r"\d{8,}", orig_f):
                                        san_f = _clean_ooxml_text(orig_f)
                                        if san_f != orig_f:
                                            child.text = ""
                                            nodes_sanitized += 1
                                elif ctl == "is":
                                    is_t_elems = [
                                        sub for sub in child.iter()
                                        if _xml_local_tag(sub.tag) == "t" and sub.text
                                    ]
                                    if is_t_elems:
                                        joined_is = "".join(el.text or "" for el in is_t_elems)
                                        if joined_is.strip():
                                            sanitized_is = _clean_ooxml_text(joined_is)
                                            if sanitized_is != joined_is:
                                                is_t_elems[0].text = sanitized_is
                                                is_t_elems[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                                                for extra_t in is_t_elems[1:]:
                                                    extra_t.text = ""
                                            extracted_texts.append(sanitized_is)
                                            nodes_sanitized += len(is_t_elems)
                        elif tl == "delText" and elem.text and elem.text.strip():
                            elem.text = ""
                            tracked_deletions_scrubbed += 1
                        elif tl == "author" and elem.text and elem.text.strip():
                            elem.text = ""
                            author_metadata_scrubbed += 1
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                elif low_name.endswith(".xml") and (
                    (kind == "docx" and (low_name.startswith("word/diagrams/") or low_name.startswith("word/charts/")))
                    or (kind == "xlsx" and low_name.startswith("xl/charts/"))
                ):
                    root = ET.fromstring(data)
                    for elem in root.iter():
                        author_metadata_scrubbed += _scrub_ooxml_author_attrs(elem)
                        tl = _xml_local_tag(elem.tag)
                        if tl == "delText" and elem.text and elem.text.strip():
                            elem.text = ""
                            tracked_deletions_scrubbed += 1
                        elif tl == "t" and elem.text and elem.text.strip():
                            elem.text = _clean_ooxml_text(elem.text)
                            nodes_sanitized += 1
                    zout.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                else:
                    zout.writestr(item, data)

    sanitized_bytes = out_buf.getvalue()
    mime = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if kind == "docx"
        else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    actions_list = [f"oathward.{kind}.ooxml_xml_sanitization", f"oathward.{kind}.core_metadata_strip"]
    if tracked_deletions_scrubbed > 0:
        actions_list.append(f"oathward.{kind}.tracked_deletions_scrubbed")
    if comments_scrubbed > 0:
        actions_list.append(f"oathward.{kind}.comments_scrubbed")
    if hidden_sheets_scrubbed > 0:
        actions_list.append(f"oathward.{kind}.hidden_sheets_scrubbed")
    if embedded_images_scrubbed > 0:
        actions_list.append(f"oathward.{kind}.embedded_media_scrubbed")
    manifest = create_media_provenance_manifest(
        asset_type=mime,
        raw_bytes=raw_bytes,
        sanitized_bytes=sanitized_bytes,
        actions_applied=actions_list,
        psn=psn,
        extra_assertions={
            "xml_text_nodes_sanitized": nodes_sanitized,
            "prompt_threats_neutralized": prompt_threats,
            "tracked_deletions_scrubbed": tracked_deletions_scrubbed,
            "comments_scrubbed": comments_scrubbed,
            "author_metadata_scrubbed": author_metadata_scrubbed,
            "hidden_sheets_scrubbed": hidden_sheets_scrubbed,
            "embedded_images_scrubbed": embedded_images_scrubbed,
            "embedded_images_unscrubbed": embedded_images_unscrubbed,
            "hyperlinks_scrubbed": hyperlinks_scrubbed,
        },
    )
    return {
        f"sanitized_{kind}_bytes": sanitized_bytes,
        "xml_text_nodes_sanitized": nodes_sanitized,
        "prompt_threats_neutralized": prompt_threats,
        "tracked_deletions_scrubbed": tracked_deletions_scrubbed,
        "comments_scrubbed": comments_scrubbed,
        "author_metadata_scrubbed": author_metadata_scrubbed,
        "hidden_sheets_scrubbed": hidden_sheets_scrubbed,
        "embedded_images_scrubbed": embedded_images_scrubbed,
        "embedded_images_unscrubbed": embedded_images_unscrubbed,
        "hyperlinks_scrubbed": hyperlinks_scrubbed,
        "sanitized_text": "\n".join(extracted_texts),
        "provenance_manifest": manifest,
    }


def sanitize_clinical_docx(
    docx_bytes: bytes,
    psn: str,
    policy: dict[str, Any] | None = None,
    *,
    hmac_key: bytes | None = None,
) -> dict[str, Any]:
    """Sanitize a Microsoft Word (.docx) clinical report with encrypted-file fail-closed rejection."""
    return _sanitize_ooxml_package(docx_bytes, psn, kind="docx", policy=policy, hmac_key=hmac_key)


def sanitize_clinical_xlsx(
    xlsx_bytes: bytes,
    psn: str,
    policy: dict[str, Any] | None = None,
    *,
    hmac_key: bytes | None = None,
) -> dict[str, Any]:
    """Sanitize a Microsoft Excel (.xlsx) clinical register with encrypted-file fail-closed rejection."""
    return _sanitize_ooxml_package(xlsx_bytes, psn, kind="xlsx", policy=policy, hmac_key=hmac_key)


def _decode_pdf_ascii85(data: bytes) -> bytes:
    stripped = data.strip()
    if stripped.startswith(b"<~"):
        return base64.a85decode(stripped, adobe=True)
    if stripped.endswith(b"~>"):
        stripped = stripped[:-2].strip()
    return base64.a85decode(stripped, adobe=False)


def _decode_pdf_asciihex(data: bytes) -> bytes:
    cleaned = re.sub(rb"\s+", b"", data)
    if b">" in cleaned:
        cleaned = cleaned.split(b">", 1)[0]
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    return bytes.fromhex(cleaned.decode("ascii"))


def _decode_pdf_lzw(data: bytes, early_change: int = 1) -> bytes:
    if not data:
        return b""
    bitbuf = 0
    bitlen = 0
    pos = 0

    def _read_code(width: int) -> int | None:
        nonlocal bitbuf, bitlen, pos
        while bitlen < width:
            if pos >= len(data):
                return None
            bitbuf = (bitbuf << 8) | data[pos]
            pos += 1
            bitlen += 8
        bitlen -= width
        code = (bitbuf >> bitlen) & ((1 << width) - 1)
        bitbuf &= (1 << bitlen) - 1
        return code

    table: list[bytes] = [bytes([i]) for i in range(256)] + [b"", b""]
    bits = 9
    out = bytearray()
    prev: bytes | None = None

    while True:
        code = _read_code(bits)
        if code is None or code == 257:
            break
        if code == 256:
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            bits = 9
            prev = None
            continue
        if code < len(table):
            entry = table[code]
        elif code == len(table) and prev is not None:
            entry = prev + prev[:1]
        else:
            raise ValueError(f"Corrupt PDF LZW code {code}")
        out.extend(entry)
        if prev is not None and len(table) < 4096:
            table.append(prev + entry[:1])
            if len(table) + early_change >= (1 << bits) and bits < 12:
                bits += 1
        prev = entry
    return bytes(out)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _undo_pdf_predictor(
    data: bytes,
    *,
    predictor: int,
    columns: int = 1,
    colors: int = 1,
    bits_per_component: int = 8,
) -> bytes:
    """Reverse PDF Flate/LZW post-decompression predictor (TIFF Predictor 2, PNG Predictors 10-15)."""
    if predictor <= 1 or not data:
        return data
    if columns < 1 or colors < 1 or bits_per_component not in (1, 2, 4, 8, 16):
        raise ValueError(
            f"Invalid PDF /DecodeParms predictor settings: predictor={predictor}, "
            f"columns={columns}, colors={colors}, bpc={bits_per_component}"
        )

    row_bytes = (columns * colors * bits_per_component + 7) // 8
    bpp = max(1, (colors * bits_per_component + 7) // 8)

    if predictor == 2:
        if row_bytes <= 0:
            raise ValueError("Invalid TIFF Predictor 2 row width.")
        if len(data) % row_bytes != 0:
            raise ValueError(
                f"TIFF Predictor 2 stream length {len(data)} is not a multiple of row_bytes {row_bytes}."
            )
        out = bytearray(data)
        if bits_per_component == 8:
            for row_start in range(0, len(out), row_bytes):
                for i in range(colors, row_bytes):
                    idx = row_start + i
                    out[idx] = (out[idx] + out[idx - colors]) & 0xFF
        elif bits_per_component == 16:
            sample_count = columns * colors
            for row_start in range(0, len(out), row_bytes):
                for s in range(colors, sample_count):
                    off = row_start + s * 2
                    prev_off = off - colors * 2
                    cur_v = (out[off] << 8) | out[off + 1]
                    prev_v = (out[prev_off] << 8) | out[prev_off + 1]
                    val = (cur_v + prev_v) & 0xFFFF
                    out[off] = (val >> 8) & 0xFF
                    out[off + 1] = val & 0xFF
        else:
            raise ValueError(f"Unsupported BitsPerComponent={bits_per_component} for TIFF Predictor 2.")
        return bytes(out)

    if 10 <= predictor <= 15:
        stride = row_bytes + 1
        if len(data) % stride != 0:
            raise ValueError(
                f"PNG Predictor {predictor} stream length {len(data)} is not a multiple of stride {stride}."
            )
        out = bytearray()
        prev_row = bytearray(row_bytes)
        for row_start in range(0, len(data), stride):
            flt = data[row_start]
            row_in = data[row_start + 1 : row_start + stride]
            cur_row = bytearray(row_bytes)
            if flt == 0:  # None
                cur_row[:] = row_in
            elif flt == 1:  # Sub
                for i in range(row_bytes):
                    left = cur_row[i - bpp] if i >= bpp else 0
                    cur_row[i] = (row_in[i] + left) & 0xFF
            elif flt == 2:  # Up
                for i in range(row_bytes):
                    cur_row[i] = (row_in[i] + prev_row[i]) & 0xFF
            elif flt == 3:  # Average
                for i in range(row_bytes):
                    left = cur_row[i - bpp] if i >= bpp else 0
                    up = prev_row[i]
                    cur_row[i] = (row_in[i] + ((left + up) >> 1)) & 0xFF
            elif flt == 4:  # Paeth
                for i in range(row_bytes):
                    left = cur_row[i - bpp] if i >= bpp else 0
                    up = prev_row[i]
                    up_left = prev_row[i - bpp] if i >= bpp else 0
                    cur_row[i] = (row_in[i] + _paeth_predictor(left, up, up_left)) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG row filter byte {flt} in PDF stream.")
            out.extend(cur_row)
            prev_row = cur_row
        return bytes(out)

    raise ValueError(f"Unsupported PDF /Predictor value: {predictor}")


def _extract_balanced_token(data: bytes, start_pos: int, open_tok: bytes, close_tok: bytes) -> bytes | None:
    if start_pos < 0 or not data.startswith(open_tok, start_pos):
        return None
    depth = 0
    pos = start_pos
    step_open = len(open_tok)
    step_close = len(close_tok)
    while pos < len(data):
        if data.startswith(open_tok, pos):
            depth += 1
            pos += step_open
            continue
        if data.startswith(close_tok, pos):
            depth -= 1
            pos += step_close
            if depth == 0:
                return data[start_pos:pos]
            continue
        pos += 1
    return None


def _parse_single_decode_parms(dp_dict: bytes | None) -> dict[str, int]:
    if not dp_dict:
        return {}
    out: dict[str, int] = {}
    for key in (b"Predictor", b"Columns", b"Colors", b"BitsPerComponent", b"EarlyChange"):
        m = re.search(rb"/" + key + rb"\s+(\d+)", dp_dict)
        if m:
            out[key.decode("ascii")] = int(m.group(1))
    return out


def _extract_decode_parms_list(
    dict_bytes: bytes,
    n_filters: int,
    filters: list[bytes] | None = None,
) -> list[dict[str, int]]:
    dp_m = re.search(rb"/DecodeParms\s*", dict_bytes)
    if not dp_m:
        return [{} for _ in range(n_filters)]
    pos = dp_m.end()
    if pos >= len(dict_bytes):
        return [{} for _ in range(n_filters)]
    if dict_bytes.startswith(b"<<", pos):
        dp_dict = _extract_balanced_token(dict_bytes, pos, b"<<", b">>")
        parsed = _parse_single_decode_parms(dp_dict)
        out = [{} for _ in range(max(1, n_filters))]
        if n_filters <= 1:
            out[0] = parsed
        elif filters:
            # Apply a single /DecodeParms dict to the last decompression filter (handles
            # both [/ASCII85Decode /FlateDecode] and [/FlateDecode /FlateDecode]).
            target_idx = n_filters - 1
            for i in range(n_filters - 1, -1, -1):
                if filters[i] in (b"FlateDecode", b"Fl", b"LZWDecode", b"LZW"):
                    target_idx = i
                    break
            out[target_idx] = parsed
        else:
            out[-1] = parsed
        return out
    if dict_bytes.startswith(b"[", pos):
        arr_raw = _extract_balanced_token(dict_bytes, pos, b"[", b"]")
        if not arr_raw:
            return [{} for _ in range(n_filters)]
        inner = arr_raw[1:-1]
        items: list[dict[str, int]] = []
        i = 0
        while i < len(inner):
            if inner[i : i + 1].isspace():
                i += 1
                continue
            if inner.startswith(b"<<", i):
                sub = _extract_balanced_token(inner, i, b"<<", b">>")
                if sub is None:
                    break
                items.append(_parse_single_decode_parms(sub))
                i += len(sub)
                continue
            if inner.startswith(b"null", i):
                items.append({})
                i += 4
                continue
            i += 1
        while len(items) < n_filters:
            items.append({})
        return items[:n_filters]
    return [{} for _ in range(n_filters)]


def _decode_pdf_stream_bytes(raw_stream: bytes, dict_bytes: bytes | None) -> bytes:
    """Decode PDF stream bytes according to /Filter and /DecodeParms (/Predictor 2, 10-15)."""
    if dict_bytes is None:
        return zlib.decompress(raw_stream)

    filters: list[bytes] = []
    arr_m = re.search(rb"/Filter\s*\[([^\]]+)\]", dict_bytes)
    if arr_m:
        filters = re.findall(rb"/([A-Za-z0-9]+)", arr_m.group(1))
    else:
        name_m = re.search(rb"/Filter\s*/([A-Za-z0-9]+)", dict_bytes)
        if name_m:
            filters = [name_m.group(1)]

    if not filters:
        return raw_stream

    ec_m = re.search(rb"/EarlyChange\s+(\d+)", dict_bytes)
    default_early_change = int(ec_m.group(1)) if ec_m else 1
    decode_parms_list = _extract_decode_parms_list(dict_bytes, len(filters), filters=filters)

    cur = raw_stream
    for idx, flt in enumerate(filters):
        parms = decode_parms_list[idx] if idx < len(decode_parms_list) else {}
        if flt in (b"FlateDecode", b"Fl"):
            cur = zlib.decompress(cur)
            pred = int(parms.get("Predictor", 1))
            if pred > 1:
                cur = _undo_pdf_predictor(
                    cur,
                    predictor=pred,
                    columns=int(parms.get("Columns", 1)),
                    colors=int(parms.get("Colors", 1)),
                    bits_per_component=int(parms.get("BitsPerComponent", 8)),
                )
        elif flt in (b"ASCII85Decode", b"A85"):
            cur = _decode_pdf_ascii85(cur)
        elif flt in (b"ASCIIHexDecode", b"AHx"):
            cur = _decode_pdf_asciihex(cur)
        elif flt in (b"LZWDecode", b"LZW"):
            ec = int(parms.get("EarlyChange", default_early_change))
            cur = _decode_pdf_lzw(cur, early_change=ec)
            pred = int(parms.get("Predictor", 1))
            if pred > 1:
                cur = _undo_pdf_predictor(
                    cur,
                    predictor=pred,
                    columns=int(parms.get("Columns", 1)),
                    colors=int(parms.get("Colors", 1)),
                    bits_per_component=int(parms.get("BitsPerComponent", 8)),
                )
        else:
            raise ValueError(f"Unsupported PDF stream filter: {flt.decode('ascii', errors='replace')}")
    return cur


def _extract_preceding_pdf_dict(header_slice: bytes) -> bytes | None:
    """Extract the balanced outer `<< ... >>` PDF stream dictionary immediately preceding `stream`."""
    trimmed = header_slice.rstrip()
    if not trimmed.endswith(b">>"):
        d_end = header_slice.rfind(b">>")
        if d_end == -1:
            return None
        trimmed = header_slice[: d_end + 2]
    depth = 0
    pos = len(trimmed) - 2
    while pos >= 0:
        if trimmed[pos : pos + 2] == b">>":
            depth += 1
            pos -= 2
            continue
        if trimmed[pos : pos + 2] == b"<<":
            depth -= 1
            if depth == 0:
                return trimmed[pos:]
            pos -= 2
            continue
        pos -= 1
    return None


def verify_raw_bytes_no_phi(
    artifact_bytes: bytes,
    phi_terms: list[str],
    *,
    filetype: str = "auto",
    fail_closed_on_unreadable: bool = True,
) -> dict[str, Any]:
    """Verify output PDF / OOXML / raw bytes contain zero surviving PHI terms (fail-closed on unreadable streams)."""
    clean_terms = [t for t in phi_terms if t and t.strip()]
    survivors: list[dict[str, str]] = []
    streams_decompressed = 0
    streams_unreadable = 0

    def _scan_blob(blob: bytes, location: str) -> None:
        blob_lower = blob.lower()
        for term in clean_terms:
            hit = False
            for enc in ("utf-8", "utf-16-le", "utf-16-be"):
                needle = term.lower().encode(enc, errors="ignore")
                if needle and needle in blob_lower:
                    hit = True
                    break
            if hit:
                survivors.append({"term": term, "location": location})

    _scan_blob(artifact_bytes, "raw_bytes")

    ftype = filetype.lower()
    if ftype == "auto":
        if artifact_bytes.startswith(b"%PDF-"):
            ftype = "pdf"
        elif zipfile.is_zipfile(io.BytesIO(artifact_bytes)):
            ftype = "ooxml"
        else:
            ftype = "raw"

    if ftype == "pdf":
        # 1. Decode raw PDF stream blocks (FlateDecode, ASCII85Decode, ASCIIHexDecode, LZWDecode)
        for idx, m in enumerate(re.finditer(rb"stream(?:\r\n|\n)(.*?)(?:\r\n|\n|\r)?endstream", artifact_bytes, re.DOTALL)):
            raw_stream = m.group(1)
            header_slice = artifact_bytes[max(0, m.start() - 8192) : m.start()]
            dict_bytes = _extract_preceding_pdf_dict(header_slice)
            try:
                inflated = _decode_pdf_stream_bytes(raw_stream, dict_bytes)
                streams_decompressed += 1
                _scan_blob(inflated, f"pdf_raw_stream_{idx}")
            except (zlib.error, ValueError, binascii.Error) as exc:
                logger.debug("PDF raw stream %d unreadable: %s", idx, exc)
                streams_unreadable += 1

        # 2. Check PyMuPDF extracted text, metadata, XML metadata, xref objects & decoded xref streams
        try:
            import pymupdf  # noqa: PLC0415

            pdoc = pymupdf.open(stream=artifact_bytes, filetype="pdf")
            try:
                meta_blob = " ".join(f"{k}:{v}" for k, v in (pdoc.metadata or {}).items() if v)
                if meta_blob:
                    _scan_blob(meta_blob.encode("utf-8", errors="ignore"), "pdf_metadata")
                xml_meta = pdoc.get_xml_metadata() or ""
                if xml_meta:
                    _scan_blob(xml_meta.encode("utf-8", errors="ignore"), "pdf_xmp_metadata")
                for p_idx, pg in enumerate(pdoc):
                    pg_txt = pg.get_text("text") or ""
                    if pg_txt:
                        _scan_blob(pg_txt.encode("utf-8", errors="ignore"), f"pdf_page_{p_idx}_text")
                for xref in range(1, pdoc.xref_length()):
                    try:
                        obj_txt = pdoc.xref_object(xref, compressed=False)
                        if obj_txt:
                            _scan_blob(obj_txt.encode("utf-8", errors="ignore"), f"pdf_xref_{xref}")
                        if pdoc.xref_is_stream(xref):
                            x_stream = pdoc.xref_stream(xref)
                            if x_stream:
                                _scan_blob(x_stream, f"pdf_xref_{xref}_stream")
                    except Exception as exc:
                        logger.debug("PDF xref %d inspection failed: %s", xref, exc)
                        streams_unreadable += 1
            finally:
                pdoc.close()
        except Exception as exc:
            logger.debug("PyMuPDF open failed in verify_raw_bytes_no_phi: %s", exc)
            streams_unreadable += 1

    elif ftype == "ooxml":
        try:
            with zipfile.ZipFile(io.BytesIO(artifact_bytes), "r") as zf:
                for entry in zf.infolist():
                    try:
                        entry_data = zf.read(entry.filename)
                        streams_decompressed += 1
                        _scan_blob(entry_data, f"ooxml_entry:{entry.filename}")
                    except Exception as exc:
                        logger.debug("OOXML entry %s unreadable: %s", entry.filename, exc)
                        streams_unreadable += 1
        except Exception as exc:
            logger.debug("OOXML ZipFile open failed: %s", exc)
            streams_unreadable += 1

    is_clean = len(survivors) == 0 and (not fail_closed_on_unreadable or streams_unreadable == 0)
    return {
        "clean": is_clean,
        "survivors": survivors,
        "checked_terms_count": len(clean_terms),
        "raw_bytes_scanned": len(artifact_bytes),
        "streams_decompressed": streams_decompressed,
        "streams_unreadable": streams_unreadable,
        "fail_closed_on_unreadable": fail_closed_on_unreadable,
        "filetype_detected": ftype,
    }

