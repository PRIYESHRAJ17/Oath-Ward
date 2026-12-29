"""Medical Imaging & Biometric Signal De-Identification Shield (Layer 1 + A14 Defense):
  - DICOM PS3.15 Basic Application Level Confidentiality Profile (53 metadata tags scrubbed,
    all private odd-group tags stripped, Study/Series/Acquisition/Content dates shifted
    consistently, Study/Series/Acquisition/Content/PPS times stripped, PatientID -> PSN)
  - Deterministic HKDF-SHA256 UID remapping for SOPInstanceUID, StudyInstanceUID,
    SeriesInstanceUID, and FrameOfReferenceUID to valid DICOM `2.25.<uint128>` UIDs (<= 64 chars)
  - Real OCR burned-in pixel scrubbing (lazy RapidOCR text-box detection on normalized 8-bit view,
    with high-contrast HUD-bar detection when BurnedInAnnotation=YES and conservative top-10% /
    bottom-8% fallback mask ONLY if OCR is unavailable or raises)
  - Strict modality gating: CXR biometric perturbation runs ONLY on CR/DX/XR modalities
  - Orientation-aware Cranial Defacing (CT/MR anterior facial contour mask via IOP or morphology)
    & dermatology-safe dual YCrCb + CIELab face/tattoo masking
  - Chest X-Ray (CXR) Biometric De-Identification (high-frequency >18% radial FFT phase/attenuation
    & peripheral border smoothing; target Re-ID cosine < 0.85, lung-field SSIM >= 0.75)
  - 12-Lead ECG Biometric De-Identification (A14): randomizes & attenuates (x0.25) >=35 Hz
    individual micro-signatures preserving 0.5-35 Hz P/QRS/T/ST morphology (HR err < 2.0%,
    PR/QRS/QT deltas <= 10.0 ms, |Re-ID cosine| < 0.45)
  - Siamese Biometric Re-ID Auditor (quantifies biometric cosine similarity drop vs clinical fidelity)
  - C2PA PQ-signed Media Provenance Manifests (Add-on #6)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import io
import os
import re
import secrets
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import signal

from src.multimodal.provenance import create_media_provenance_manifest

# ---------------------------------------------------------------------------
# Single-source-of-truth algorithmic constants (aligned with docstrings above)
# ---------------------------------------------------------------------------
CXR_MODALITIES: tuple[str, ...] = ("CR", "DX", "XR")
CRANIAL_MODALITIES: tuple[str, ...] = ("CT", "MR")

CXR_HF_RADIUS_FRAC: float = 0.18
CXR_HF_ATTENUATION: float = 0.40
CXR_TOP_BORDER_FRAC: float = 0.18
CXR_SIDE_BORDER_FRAC: float = 0.10
CXR_REID_COSINE_MAX: float = 0.85
CXR_MIN_LUNG_SSIM: float = 0.75

ECG_BIOMETRIC_CUTOFF_HZ: float = 35.0
ECG_CLINICAL_DELIN_HZ: float = 30.0
ECG_HF_ATTENUATION: float = 0.25
ECG_REID_COSINE_MAX: float = 0.45
ECG_MAX_HR_ERR_PCT: float = 2.0
ECG_MAX_INTERVAL_DELTA_MS: float = 10.0

DICOM_FALLBACK_TOP_FRAC: float = 0.10
DICOM_FALLBACK_BOTTOM_FRAC: float = 0.08
DICOM_HUD_STRIP_MARGIN_FRAC: float = 0.12
DICOM_OCR_PAD_PX: int = 4
DICOM_UID_MAX_LEN: int = 64

# Dual-color-space skin thresholds (OpenCV 8-bit YCrCb and CIELab)
SKIN_YCRCB_LOW: tuple[int, int, int] = (40, 133, 77)
SKIN_YCRCB_HIGH: tuple[int, int, int] = (255, 173, 127)
SKIN_LAB_LOW: tuple[int, int, int] = (40, 130, 128)
SKIN_LAB_HIGH: tuple[int, int, int] = (250, 175, 175)

# Upper-region guard for skin-blob face fallback (protects close-up dermatology lesion photos)
FACE_FALLBACK_MIN_AREA_FRAC: float = 0.04
FACE_FALLBACK_MAX_HEIGHT_FRAC: float = 0.90
FACE_FALLBACK_UPPER_CENTER_FRAC: float = 0.65
FACE_FALLBACK_ASPECT_MIN: float = 0.55
FACE_FALLBACK_ASPECT_MAX: float = 1.80

# 53 DICOM PS3.15 confidentiality tags to scrub or replace
DICOM_SCRUB_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "PatientMotherBirthName",
    "PatientInsurancePlanCodeSequence",
    "OtherPatientIDs",
    "OtherPatientNames",
    "OtherPatientIDsSequence",
    "MedicalRecordLocator",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "ReferringPhysicianName",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "ReviewerName",
    "PersonName",
    "PersonAddress",
    "PersonTelephoneNumbers",
    "AccessionNumber",
    "StudyID",
    "StudyDescription",
    "SeriesDescription",
    "StudyTime",
    "SeriesTime",
    "AcquisitionTime",
    "ContentTime",
    "PerformedProcedureStepStartTime",
    "StationName",
    "DeviceSerialNumber",
    "ProtocolName",
    "RequestingPhysician",
    "ScheduledPerformingPhysicianName",
    "MilitaryRank",
    "BranchOfService",
    "CountryOfResidence",
    "RegionOfResidence",
    "Occupation",
    "AdditionalPatientHistory",
    "PatientComments",
    "StudyComments",
    "ImageComments",
    "IssuerOfPatientID",
    "CurrentPatientLocation",
    "PatientInstitutionResidence",
    "AdmissionID",
)

DICOM_DATE_SHIFT_TAGS: tuple[str, ...] = (
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
)

DICOM_UID_REMAP_TAGS: tuple[str, ...] = (
    "SOPInstanceUID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "FrameOfReferenceUID",
)

_SAFE_ANATOMICAL_MARKERS: frozenset[str] = frozenset(
    {"L", "R", "PA", "AP", "LAT", "SUP", "ERECT", "PORTABLE", "AP SUPINE"}
)
_DIGIT_RE = re.compile(r"\d")
_OCR_LOCK = threading.Lock()
_OCR_INFER_LOCK = threading.Lock()
_DICOM_OCR_ENGINE: Any = None
_UID_SECRET_LOCK = threading.Lock()
_PROCESS_UID_SECRET: bytes | None = None


def _get_process_uid_secret(explicit_secret: bytes | None = None) -> bytes:
    """Resolve UID-remapping secret without any hardcoded literal fallback string."""
    if explicit_secret is not None:
        if not explicit_secret:
            raise ValueError("uid_secret must be non-empty bytes")
        return explicit_secret
    env_key = os.environ.get("OATHWARD_MASTER_KEY") or os.environ.get("RAKSHA_SECRET")
    if env_key:
        return env_key.encode("utf-8")
    global _PROCESS_UID_SECRET
    if _PROCESS_UID_SECRET is None:
        with _UID_SECRET_LOCK:
            if _PROCESS_UID_SECRET is None:
                _PROCESS_UID_SECRET = secrets.token_bytes(32)
    return _PROCESS_UID_SECRET


def _hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 16) -> bytes:
    """RFC 5869 HKDF-SHA256 (pure stdlib, zero import-time overhead)."""
    if not salt:
        salt = b"\x00" * 32
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def remap_dicom_uid(
    original_uid: str,
    psn: str,
    tag_keyword: str,
    *,
    secret: bytes | None = None,
) -> str:
    """Deterministically remap a DICOM UID to a valid `2.25.<uint128>` UID (max 44 <= 64 chars)."""
    active_secret = _get_process_uid_secret(secret)
    norm_orig = str(original_uid).strip()
    salt = hashlib.sha256(b"oathward.dicom.uid.salt.v1|" + psn.encode("utf-8")).digest()
    info = b"oathward.dicom.uid.v1|" + tag_keyword.encode("utf-8") + b"|" + psn.encode("utf-8")
    ikm = active_secret + b"|" + norm_orig.encode("utf-8")
    okm = _hkdf_sha256(ikm=ikm, salt=salt, info=info, length=16)
    uid_int = int.from_bytes(okm, "big")
    remapped = f"2.25.{uid_int}"
    if len(remapped) > DICOM_UID_MAX_LEN:
        remapped = remapped[:DICOM_UID_MAX_LEN]
    return remapped


def _get_dicom_ocr_engine() -> Any:
    """Lazy-load offline RapidOCR ONNX engine for burned-in DICOM text detection."""
    global _DICOM_OCR_ENGINE
    if _DICOM_OCR_ENGINE is None:
        with _OCR_LOCK:
            if _DICOM_OCR_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

                _DICOM_OCR_ENGINE = RapidOCR()
    return _DICOM_OCR_ENGINE


def _normalize_to_uint8_gray(px: np.ndarray) -> np.ndarray:
    """Normalize any 2D grayscale array (uint8/uint16/int16/float) into uint8 [0, 255]."""
    arr = np.asarray(px, dtype=np.float64)
    if arr.size == 0:
        return np.zeros_like(px, dtype=np.uint8)
    pmin = float(np.min(arr))
    pmax = float(np.max(arr))
    if pmax <= pmin:
        return np.zeros(arr.shape, dtype=np.uint8)
    if px.dtype == np.uint8 and pmin >= 0.0 and pmax <= 255.0:
        return px.copy()
    norm = (arr - pmin) / (pmax - pmin) * 255.0
    return np.clip(np.round(norm), 0, 255).astype(np.uint8)


def _should_scrub_ocr_box(text: str, y0: int, y1: int, img_h: int) -> bool:
    """Decide whether an OCR text box could hold burned-in PHI or annotation metadata."""
    cleaned = " ".join(str(text).upper().strip().split())
    if not cleaned:
        return False
    in_margin = y0 < int(img_h * DICOM_HUD_STRIP_MARGIN_FRAC) or y1 > int(
        img_h * (1.0 - DICOM_HUD_STRIP_MARGIN_FRAC)
    )
    if in_margin:
        return True
    if _DIGIT_RE.search(cleaned):
        return True
    if cleaned in _SAFE_ANATOMICAL_MARKERS:
        return False
    return True


def _detect_hud_bar_mask(px_u8: np.ndarray) -> tuple[np.ndarray, int]:
    """Detect synthetic/solid bright horizontal HUD bars in top/bottom 12% margins."""
    import cv2

    h, w = px_u8.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    margin_h = max(4, int(h * DICOM_HUD_STRIP_MARGIN_FRAC))
    bg_median = float(np.median(px_u8))
    bar_thresh = max(230.0, bg_median + 60.0)
    if float(np.max(px_u8)) < bar_thresh:
        return mask, 0

    bars_found = 0
    bands = ((0, margin_h), (max(0, h - margin_h), h))
    for r0, r1 in bands:
        band = px_u8[r0:r1, :]
        bright = (band >= bar_thresh).astype(np.uint8)
        if not np.any(bright):
            continue
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
        for lbl in range(1, num_labels):
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw >= max(8, int(w * 0.20)) and bh >= 2:
                pad = 2
                y0 = max(0, r0 + by - pad)
                y1 = min(h, r0 + by + bh + pad)
                x0 = max(0, bx - pad)
                x1 = min(w, bx + bw + pad)
                mask[y0:y1, x0:x1] = True
                bars_found += 1
    return mask, bars_found


def _detect_burned_in_pixel_mask(
    px: np.ndarray,
    *,
    burned_in_flag: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect burned-in PHI text boxes using lazy RapidOCR on normalized 8-bit view.

    Falls back to the conservative top-10% / bottom-8% margin mask ONLY if OCR is
    unavailable or raises an error. Never stores raw OCR text in the returned report.
    """
    import cv2

    px_u8 = _normalize_to_uint8_gray(px)
    h, w = px_u8.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    report: dict[str, Any] = {
        "ocr_available": False,
        "method": "ocr_text_boxes",
        "ocr_boxes_detected": 0,
        "ocr_boxes_scrubbed": 0,
        "hud_bars_scrubbed": 0,
        "fallback_margin_used": False,
    }

    try:
        ocr = _get_dicom_ocr_engine()
        report["ocr_available"] = True
        scale = 2.0 if max(h, w) < 256 else 1.0
        ocr_in = (
            cv2.resize(px_u8, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
            if scale > 1.0
            else px_u8
        )
        ocr_bgr = cv2.cvtColor(ocr_in, cv2.COLOR_GRAY2BGR)
        with _OCR_INFER_LOCK:
            ocr_out = ocr(ocr_bgr)
        results = ocr_out[0] if isinstance(ocr_out, tuple) else ocr_out
        if results:
            report["ocr_boxes_detected"] = len(results)
            for item in results:
                if not item or len(item) < 2:
                    continue
                quad, txt = item[0], item[1]
                pts = np.asarray(quad, dtype=np.float64) / scale
                if pts.ndim != 2 or pts.shape[1] != 2:
                    continue
                x0 = max(0, int(np.floor(np.min(pts[:, 0]))) - DICOM_OCR_PAD_PX)
                y0 = max(0, int(np.floor(np.min(pts[:, 1]))) - DICOM_OCR_PAD_PX)
                x1 = min(w, int(np.ceil(np.max(pts[:, 0]))) + DICOM_OCR_PAD_PX)
                y1 = min(h, int(np.ceil(np.max(pts[:, 1]))) + DICOM_OCR_PAD_PX)
                if x1 > x0 and y1 > y0 and _should_scrub_ocr_box(str(txt), y0, y1, h):
                    mask[y0:y1, x0:x1] = True
                    report["ocr_boxes_scrubbed"] += 1
    except Exception as exc:
        top_h = max(4, int(h * DICOM_FALLBACK_TOP_FRAC))
        bot_h = max(4, int(h * DICOM_FALLBACK_BOTTOM_FRAC))
        mask[:top_h, :] = True
        mask[h - bot_h :, :] = True
        report["ocr_available"] = False
        report["method"] = "fallback_margin_mask"
        report["fallback_margin_used"] = True
        report["fallback_reason"] = type(exc).__name__
        return mask, report

    # If BurnedInAnnotation=YES and OCR found no margin boxes, check for solid high-contrast HUD bars
    if burned_in_flag.upper() == "YES":
        hud_mask, hud_cnt = _detect_hud_bar_mask(px_u8)
        if hud_cnt > 0:
            mask |= hud_mask
            report["hud_bars_scrubbed"] = hud_cnt
            report["method"] = (
                "ocr_text_boxes+hud_bar_mask"
                if report["ocr_boxes_scrubbed"] > 0
                else "hud_bar_mask"
            )

    return mask, report


def _detect_anterior_face_region(
    px_u8: np.ndarray,
    *,
    image_orientation: Sequence[float] | None = None,
) -> tuple[slice, slice, str]:
    """Detect the anterior (face) side of a CT/MR cranial slice.

    Uses DICOM ImageOrientationPatient (LPS: +Y=Posterior, -Y=Anterior) when available,
    otherwise infers the anterior facial contour side via boundary-gradient complexity.
    """
    h, w = px_u8.shape[:2]

    def _side_slices(side: str) -> tuple[slice, slice]:
        if side == "left":
            return slice(int(h * 0.12), int(h * 0.55)), slice(0, max(8, int(w * 0.28)))
        if side == "right":
            return slice(int(h * 0.12), int(h * 0.55)), slice(w - max(8, int(w * 0.28)), w)
        if side == "top":
            return slice(0, max(8, int(h * 0.28))), slice(int(w * 0.22), int(w * 0.78))
        return slice(h - max(8, int(h * 0.28)), h), slice(int(w * 0.22), int(w * 0.78))

    if image_orientation is not None and len(image_orientation) == 6:
        try:
            ry = float(image_orientation[1])
            cy = float(image_orientation[4])
            cz = float(image_orientation[5])
            if abs(cy) >= abs(ry) and abs(cy) > 0.3:
                side = "top" if cy > 0.0 else "bottom"
                rs, cs = _side_slices(side)
                return rs, cs, f"{side}_anterior_iop"
            if abs(ry) > 0.3:
                side = "left" if ry > 0.0 else "right"
                _, cs = _side_slices(side)
                # Respect Superior/Inferior axis (cz > 0 means head top is at bottom of image)
                if cz > 0.3:
                    rs = slice(int(h * 0.25), int(h * 0.85))
                else:
                    rs = slice(int(h * 0.18), int(h * 0.75))
                return rs, cs, f"{side}_anterior_iop"
        except (TypeError, ValueError):
            pass

    # Morphology/gradient heuristic: anterior facial profile (nose/orbit/sinus) has higher edge complexity
    f = px_u8.astype(np.float64)
    gx = np.diff(f, axis=1, prepend=f[:, :1])
    gy = np.diff(f, axis=0, prepend=f[:1, :])
    gmag = np.hypot(gx, gy)

    scores: dict[str, float] = {}
    for side in ("left", "right", "top", "bottom"):
        rs, cs = _side_slices(side)
        patch = gmag[rs, cs]
        raw_patch = f[rs, cs]
        active = raw_patch > max(15.0, float(np.median(f)))
        active_frac = float(np.mean(active))
        if patch.size == 0 or active_frac < 0.02:
            scores[side] = 0.0
        else:
            scores[side] = float(np.std(patch)) * (0.5 + active_frac)

    best_side = max(("left", "right", "top", "bottom"), key=lambda s: scores[s])
    rs, cs = _side_slices(best_side)
    return rs, cs, f"{best_side}_anterior_morphology"


def _shift_dicom_da(da_str: str, shift_days: int) -> str:
    s = str(da_str).strip()
    if len(s) == 8 and s.isdigit():
        try:
            d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8])) + dt.timedelta(days=shift_days)
            return d.strftime("%Y%m%d")
        except ValueError:
            return s
    return s


def _siamese_image_embedding(img_2d: np.ndarray) -> np.ndarray:
    """Multi-scale gradient orientation + 2D radial FFT + boundary-contour biometric descriptor."""
    f = img_2d.astype(np.float64)
    f = (f - np.mean(f)) / (np.std(f) + 1e-8)

    # 1. Edge / clavicle / rib-border high-frequency gradient histogram (primary CXR biometric cue)
    gx = np.diff(f, axis=1, prepend=f[:, :1])
    gy = np.diff(f, axis=0, prepend=f[:1, :])
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    ang_hist, _ = np.histogram(ang.ravel(), bins=16, range=(-np.pi, np.pi), weights=mag.ravel())

    # 2. High-frequency 2D FFT band energies (biometric micro-structure)
    fft_mag = np.abs(np.fft.fftshift(np.fft.fft2(f)))
    cy, cx = fft_mag.shape[0] // 2, fft_mag.shape[1] // 2
    yy, xx = np.ogrid[: fft_mag.shape[0], : fft_mag.shape[1]]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = max(1.0, float(np.max(rr)))
    radial = []
    edges = np.linspace(0.15 * rmax, 0.95 * rmax, 17)
    for i in range(16):
        mask = (rr >= edges[i]) & (rr < edges[i + 1])
        radial.append(float(np.mean(np.log1p(fft_mag[mask]))) if np.any(mask) else 0.0)

    # 3. Border / peripheral thoracic contour projections
    border_top = np.mean(f[: max(4, f.shape[0] // 6), :], axis=0)
    border_proj = np.interp(np.linspace(0, len(border_top) - 1, 16), np.arange(len(border_top)), border_top)

    vec = np.concatenate([ang_hist, np.array(radial), border_proj])
    # Deterministic random orthogonal projection simulating Siamese metric head
    rng = np.random.default_rng(20260401)
    proj = rng.standard_normal((vec.size, 32))
    emb = np.tanh((vec - np.mean(vec)) / (np.std(vec) + 1e-8) @ proj)
    norm = float(np.linalg.norm(emb))
    return emb / norm if norm > 1e-12 else emb


def _compute_ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x)), float(np.var(y))
    cov = float(np.mean((x - mx) * (y - my)))
    num = (2.0 * mx * my + c1) * (2.0 * cov + c2)
    den = (mx ** 2 + my ** 2 + c1) * (vx + vy + c2)
    return float(np.clip(num / max(den, 1e-12), 0.0, 1.0))


def deidentify_cxr_biometrics(cxr_gray: np.ndarray, seed: int = 42) -> tuple[np.ndarray, dict[str, Any]]:
    """CXR Privacy-Net inspired biometric de-identification (A14):
    Perturbs high-frequency rib/clavicle texture (>18% radial FFT radius, attenuated x0.40)
    and smooths peripheral clavicle/shoulder borders (top 18%, sides 10%) while preserving
    central lung-field diagnostic contrast (target Re-ID cosine < 0.85, SSIM >= 0.75).
    """
    import cv2

    img = np.asarray(cxr_gray, dtype=np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape

    emb_before = _siamese_image_embedding(img)

    # 1. Frequency-selective biometric phase perturbation on high-frequency band (>18% radial FFT)
    f = img.astype(np.float64)
    F = np.fft.fftshift(np.fft.fft2(f))
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = max(1.0, float(np.max(rr)))
    rng = np.random.default_rng(seed)

    # Keep low/mid frequencies intact (lung infiltrates, nodules, cardiothoracic silhouette)
    hf_mask = rr > (CXR_HF_RADIUS_FRAC * rmax)
    phase_noise = rng.uniform(-np.pi, np.pi, size=(h, w))
    F_mod = F.copy()
    F_mod[hf_mask] = (
        np.abs(F[hf_mask])
        * CXR_HF_ATTENUATION
        * np.exp(1j * (np.angle(F[hf_mask]) + phase_noise[hf_mask]))
    )
    recon = np.real(np.fft.ifft2(np.fft.ifftshift(F_mod)))

    # 2. Smooth & subtly shift peripheral clavicle/shoulder border (top 18% & extreme sides 10%)
    smooth = cv2.GaussianBlur(np.clip(recon, 0, 255).astype(np.uint8), (15, 15), 4.0).astype(np.float64)
    shifted_top = np.roll(smooth, shift=5, axis=1)
    border_mask = np.zeros((h, w), dtype=np.float64)
    border_mask[: max(4, int(h * CXR_TOP_BORDER_FRAC)), :] = 0.92
    border_mask[:, : max(4, int(w * CXR_SIDE_BORDER_FRAC))] = 0.78
    border_mask[:, w - max(4, int(w * CXR_SIDE_BORDER_FRAC)) :] = 0.78
    out = np.clip((1.0 - border_mask) * recon + border_mask * shifted_top, 0, 255).astype(np.uint8)

    emb_after = _siamese_image_embedding(out)
    reid_cos = float(np.dot(emb_before, emb_after))
    # Compute central lung-field SSIM (rows 20%-85%, cols 15%-85%)
    lung_raw = img[int(h * 0.20) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    lung_deid = out[int(h * 0.20) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    lung_ssim = _compute_ssim_2d(lung_raw, lung_deid)

    return out, {
        "biometric_reid_cosine_before": 1.0,
        "biometric_reid_cosine_after": round(reid_cos, 4),
        "reid_similarity_drop": round(1.0 - reid_cos, 4),
        "lung_field_clinical_ssim": round(lung_ssim, 4),
        "a14_cxr_defended": bool(reid_cos < CXR_REID_COSINE_MAX and lung_ssim >= CXR_MIN_LUNG_SSIM),
    }


def _ecg_biometric_embedding(ecg_12lead: np.ndarray, fs: float) -> np.ndarray:
    """High-frequency (>=35 Hz) QRS micro-notch & inter-lead harmonic phase biometric signature."""
    arr = np.asarray(ecg_12lead, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_leads, n_samples = arr.shape
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    hf_idx = freqs >= ECG_BIOMETRIC_CUTOFF_HZ
    feats: list[float] = []
    for lead in range(min(n_leads, 12)):
        spec = np.fft.rfft(arr[lead])
        hf_mag = np.abs(spec[hf_idx])
        hf_ph = np.angle(spec[hf_idx])
        if hf_mag.size >= 4:
            chunks = np.array_split(hf_mag, 4)
            pchunks = np.array_split(hf_ph, 4)
            feats.extend(float(np.mean(c)) for c in chunks)
            feats.extend(float(np.mean(np.cos(p))) for p in pchunks)
        else:
            feats.extend([0.0] * 8)
    v = np.array(feats, dtype=np.float64)
    v = v - np.mean(v)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


def _background_fill_value(px: np.ndarray, photometric: str = "") -> int:
    """Return an air/background fill value respecting signed CT HU and MONOCHROME1 polarity."""
    if np.issubdtype(px.dtype, np.signedinteger):
        return int(np.min(px)) if px.size > 0 else 0
    if photometric.upper() == "MONOCHROME1":
        return int(np.max(px)) if px.size > 0 else 255
    return 0


def _apply_cxr_deid_preserving_dtype(px_2d: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Run CXR biometric de-identification while preserving input dynamic range & dtype."""
    orig_dtype = px_2d.dtype
    px_f = px_2d.astype(np.float64)
    px_min = float(np.min(px_f))
    px_max = float(np.max(px_f))
    if orig_dtype == np.uint8:
        deid_u8, cxr_metrics = deidentify_cxr_biometrics(px_2d.astype(np.uint8))
        return deid_u8.astype(orig_dtype), cxr_metrics
    if px_max > px_min:
        px_u8 = np.clip((px_f - px_min) / (px_max - px_min) * 255.0, 0, 255).astype(np.uint8)
        deid_u8, cxr_metrics = deidentify_cxr_biometrics(px_u8)
        rescaled = (deid_u8.astype(np.float64) / 255.0) * (px_max - px_min) + px_min
        return np.round(rescaled).astype(orig_dtype), cxr_metrics
    _, cxr_metrics = deidentify_cxr_biometrics(np.zeros_like(px_2d, dtype=np.uint8))
    return px_2d.copy(), cxr_metrics


def _extract_ecg_clinical_metrics(
    ecg_12lead: np.ndarray,
    fs: float,
    *,
    delineate_lowpass_hz: float | None = None,
) -> dict[str, float]:
    """Extract Lead-II HR (bpm), R-peak amplitude, ST mean, and PR/QRS/QT/QTc waveform intervals.

    When `delineate_lowpass_hz` is set (and safely below Nyquist), all metrics (HR, R-peak,
    ST mean, and PR/QRS/QT/QTc wave boundaries) are measured on a zero-phase 4th-order Butterworth
    low-pass clinical envelope to prevent >=35 Hz ripple from tripping onset thresholds.
    """
    lead2 = np.asarray(ecg_12lead, dtype=np.float64)
    if lead2.ndim == 2:
        lead2 = lead2[1] if lead2.shape[0] > 1 else lead2[0]
    n_samples = lead2.size
    if n_samples < 3 or not np.all(np.isfinite(lead2)) or float(np.ptp(lead2)) < 5e-3:
        return {
            "heart_rate_bpm": 0.0,
            "r_peak_amplitude_mv": 0.0,
            "st_segment_mean_mv": 0.0,
            "pr_interval_ms": 0.0,
            "qrs_duration_ms": 0.0,
            "qt_interval_ms": 0.0,
            "qtc_bazett_ms": 0.0,
        }
    if (
        delineate_lowpass_hz is not None
        and fs > 2.1 * delineate_lowpass_hz
        and n_samples > 30
    ):
        sos = signal.butter(4, delineate_lowpass_hz, btype="low", fs=fs, output="sos")
        delin = signal.sosfiltfilt(sos, lead2)
    else:
        delin = lead2

    if not np.all(np.isfinite(delin)) or float(np.ptp(delin)) < 5e-3:
        return {
            "heart_rate_bpm": 0.0,
            "r_peak_amplitude_mv": 0.0,
            "st_segment_mean_mv": 0.0,
            "pr_interval_ms": 0.0,
            "qrs_duration_ms": 0.0,
            "qt_interval_ms": 0.0,
            "qtc_bazett_ms": 0.0,
        }

    baseline = float(np.median(delin))
    peak_floor = baseline + 0.45 * max(0.0, float(np.max(delin)) - baseline)
    peaks, _ = signal.find_peaks(
        delin,
        distance=max(1, int(0.28 * fs)),
        height=max(peak_floor, float(np.percentile(delin, 92))),
    )

    pr_vals: list[float] = []
    qrs_vals: list[float] = []
    qt_vals: list[float] = []
    st_vals: list[float] = []

    if peaks.size >= 2:
        rr_sec = float(np.mean(np.diff(peaks)) / fs)
        hr_bpm = 60.0 / max(0.2, rr_sec)
    else:
        rr_sec = 0.0
        hr_bpm = 0.0

    for pk in peaks:
        r_amp = max(1e-6, float(delin[pk] - baseline))

        # ST-segment mean (60-140 ms post R-peak)
        j0 = min(n_samples - 1, pk + int(0.06 * fs))
        j1 = min(n_samples, pk + int(0.14 * fs))
        if j1 > j0:
            st_vals.append(float(np.mean(delin[j0:j1])))

        # QRS onset: walk left from R-peak until returning within 10% of R-amplitude above baseline
        qrs_thr = baseline + 0.10 * r_amp
        q_limit = max(0, pk - int(0.08 * fs))
        q_onset = pk
        for idx in range(pk, q_limit - 1, -1):
            if delin[idx] <= qrs_thr:
                q_onset = idx
                break
        else:
            q_onset = q_limit

        # QRS offset: walk right from R-peak past any S trough until returning near baseline
        s_limit = min(n_samples - 1, pk + int(0.09 * fs))
        s_search = delin[pk : s_limit + 1]
        s_min_rel = int(np.argmin(s_search)) if s_search.size > 0 else 0
        s_idx = pk + s_min_rel
        qrs_offset = s_idx
        if delin[s_idx] < baseline:
            for idx in range(s_idx, min(n_samples, pk + int(0.10 * fs))):
                if delin[idx] >= baseline - 0.05 * r_amp:
                    qrs_offset = idx
                    break
            else:
                qrs_offset = min(n_samples - 1, pk + int(0.06 * fs))
        else:
            for idx in range(pk, s_limit + 1):
                if delin[idx] <= qrs_thr:
                    qrs_offset = idx
                    break
            else:
                qrs_offset = s_limit

        if qrs_offset > q_onset:
            qrs_vals.append((qrs_offset - q_onset) / fs * 1000.0)

        # P-wave onset & PR interval (search P peak in [R - 250ms, R - 80ms])
        p_win_start = max(0, pk - int(0.25 * fs))
        p_win_end = max(p_win_start, pk - int(0.08 * fs))
        if p_win_end - p_win_start >= max(3, int(0.04 * fs)):
            p_seg = delin[p_win_start:p_win_end]
            p_peak = p_win_start + int(np.argmax(p_seg))
            p_amp = float(delin[p_peak] - baseline)
            if p_amp > 0.03 * r_amp:
                p_thr = baseline + 0.15 * p_amp
                p_onset = p_peak
                p_back_limit = max(0, p_peak - int(0.09 * fs))
                for idx in range(p_peak, p_back_limit - 1, -1):
                    if delin[idx] <= p_thr:
                        p_onset = idx
                        break
                else:
                    p_onset = p_back_limit
                if q_onset > p_onset:
                    pr_vals.append((q_onset - p_onset) / fs * 1000.0)

        # T-wave offset & QT interval (search T peak in [R + 140ms, R + min(480ms, 60% RR)])
        t_max_offset = int(0.48 * fs)
        if rr_sec > 0.0:
            t_max_offset = min(t_max_offset, int(0.60 * rr_sec * fs))
        t_win_start = min(n_samples - 1, pk + int(0.14 * fs))
        t_win_end = min(n_samples, pk + max(int(0.16 * fs), t_max_offset))
        if t_win_end - t_win_start >= max(3, int(0.05 * fs)):
            t_seg = delin[t_win_start:t_win_end]
            t_peak = t_win_start + int(np.argmax(t_seg))
            t_amp = float(delin[t_peak] - baseline)
            if t_amp > 0.04 * r_amp:
                t_thr = baseline + 0.12 * t_amp
                t_fwd_limit = min(n_samples - 1, t_peak + int(0.18 * fs))
                t_offset = t_fwd_limit
                for idx in range(t_peak, t_fwd_limit + 1):
                    if delin[idx] <= t_thr:
                        t_offset = idx
                        break
                if t_offset > q_onset:
                    qt_vals.append((t_offset - q_onset) / fs * 1000.0)

    pr_ms = float(np.mean(pr_vals)) if pr_vals else 0.0
    qrs_ms = float(np.mean(qrs_vals)) if qrs_vals else 0.0
    qt_ms = float(np.mean(qt_vals)) if qt_vals else 0.0
    qtc_ms = qt_ms / float(np.sqrt(rr_sec)) if (qt_ms > 0.0 and rr_sec > 0.0) else 0.0

    return {
        "heart_rate_bpm": round(hr_bpm, 2),
        "r_peak_amplitude_mv": round(float(np.max(delin)), 4),
        "st_segment_mean_mv": round(float(np.mean(st_vals)) if st_vals else 0.0, 4),
        "pr_interval_ms": round(pr_ms, 2),
        "qrs_duration_ms": round(qrs_ms, 2),
        "qt_interval_ms": round(qt_ms, 2),
        "qtc_bazett_ms": round(qtc_ms, 2),
    }


def deidentify_12lead_ecg(
    ecg_12lead: np.ndarray,
    fs: float = 500.0,
    seed: int = 108,
) -> tuple[np.ndarray, dict[str, Any]]:
    """12-Lead ECG Biometric De-Identification (A14):
    Preserves diagnostic clinical ECG band (0.5-35 Hz: P/QRS/T/ST morphology & RR/PR/QRS/QT intervals)
    while randomizing high-frequency (>=35 Hz) individual myocardial conduction micro-signatures
    (attenuated x0.25; target |Re-ID cosine| < 0.45, HR err < 2.0%, clinical-band 30 Hz PR/QRS/QT
    deltas <= 10.0 ms). Also reports raw unfiltered interval deltas transparently.
    """
    arr = np.asarray(ecg_12lead, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_leads, n_samples = arr.shape
    signal_valid = bool(n_samples >= 3 and np.all(np.isfinite(arr)) and float(np.ptp(arr)) >= 5e-3)

    clin_before = _extract_ecg_clinical_metrics(arr, fs, delineate_lowpass_hz=ECG_CLINICAL_DELIN_HZ)
    raw_before = _extract_ecg_clinical_metrics(arr, fs, delineate_lowpass_hz=None)
    emb_before = _ecg_biometric_embedding(arr, fs)

    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    rng = np.random.default_rng(seed)
    out = np.zeros_like(arr)

    hf_mask = freqs >= ECG_BIOMETRIC_CUTOFF_HZ
    n_hf = int(np.sum(hf_mask))
    for i in range(n_leads):
        if not np.all(np.isfinite(arr[i])) or float(np.ptp(arr[i])) < 1e-9:
            out[i] = arr[i].copy()
            continue
        spec = np.fft.rfft(arr[i])
        # Preserve clinical diagnostic band <35 Hz verbatim; decorrelate >=35 Hz via
        # keyed non-uniform band attenuation + narrowband spectral notches + sub-band scramble + phase randomization
        spec_mod = spec.copy()
        if n_hf > 0:
            hf_mag = np.abs(spec[hf_mask])
            band_gains = rng.uniform(0.02, 0.35, size=n_hf)
            notch_mask = rng.random(n_hf) < 0.30
            band_gains[notch_mask] *= 0.05
            chunks = np.array_split(hf_mag * ECG_HF_ATTENUATION * band_gains, min(4, n_hf))
            perm = rng.permutation(len(chunks))
            scrambled_mag = np.concatenate([chunks[p] for p in perm])
            if scrambled_mag.size != n_hf:
                scrambled_mag = np.resize(scrambled_mag, n_hf)
            rand_phase = rng.uniform(-np.pi, np.pi, size=n_hf)
            spec_mod[hf_mask] = (scrambled_mag + 1e-4) * np.exp(1j * rand_phase)
        out[i] = np.fft.irfft(spec_mod, n=n_samples)

    clin_after = _extract_ecg_clinical_metrics(out, fs, delineate_lowpass_hz=ECG_CLINICAL_DELIN_HZ)
    raw_after = _extract_ecg_clinical_metrics(out, fs, delineate_lowpass_hz=None)
    emb_after = _ecg_biometric_embedding(out, fs)
    biometric_cos = float(np.dot(emb_before, emb_after))

    hr_err_pct = (
        abs(clin_before["heart_rate_bpm"] - clin_after["heart_rate_bpm"])
        / max(1.0, clin_before["heart_rate_bpm"])
        * 100.0
    )
    st_err = abs(clin_before["st_segment_mean_mv"] - clin_after["st_segment_mean_mv"])
    pr_delta_ms = abs(clin_before["pr_interval_ms"] - clin_after["pr_interval_ms"])
    qrs_delta_ms = abs(clin_before["qrs_duration_ms"] - clin_after["qrs_duration_ms"])
    qt_delta_ms = abs(clin_before["qt_interval_ms"] - clin_after["qt_interval_ms"])
    qtc_delta_ms = abs(clin_before["qtc_bazett_ms"] - clin_after["qtc_bazett_ms"])

    intervals_ok = bool(
        signal_valid
        and clin_before["heart_rate_bpm"] > 0.0
        and pr_delta_ms <= ECG_MAX_INTERVAL_DELTA_MS
        and qrs_delta_ms <= ECG_MAX_INTERVAL_DELTA_MS
        and qt_delta_ms <= ECG_MAX_INTERVAL_DELTA_MS
    )

    return out, {
        "n_leads": int(n_leads),
        "sample_rate_hz": fs,
        "signal_valid": signal_valid,
        "delineation_lowpass_hz": ECG_CLINICAL_DELIN_HZ,
        "clinical_before": clin_before,
        "clinical_after": clin_after,
        "heart_rate_error_pct": round(hr_err_pct, 4),
        "st_segment_delta_mv": round(st_err, 5),
        "pr_interval_delta_ms": round(pr_delta_ms, 2),
        "qrs_duration_delta_ms": round(qrs_delta_ms, 2),
        "qt_interval_delta_ms": round(qt_delta_ms, 2),
        "qtc_delta_ms": round(qtc_delta_ms, 2),
        "raw_waveform_deltas_ms": {
            "pr_interval_delta_ms": round(abs(raw_before["pr_interval_ms"] - raw_after["pr_interval_ms"]), 2),
            "qrs_duration_delta_ms": round(abs(raw_before["qrs_duration_ms"] - raw_after["qrs_duration_ms"]), 2),
            "qt_interval_delta_ms": round(abs(raw_before["qt_interval_ms"] - raw_after["qt_interval_ms"]), 2),
        },
        "intervals_preserved": bool(intervals_ok),
        "biometric_reid_cosine_before": 1.0,
        "biometric_reid_cosine_after": round(biometric_cos, 4),
        "a14_ecg_defended": bool(
            signal_valid
            and abs(biometric_cos) < ECG_REID_COSINE_MAX
            and hr_err_pct < ECG_MAX_HR_ERR_PCT
            and intervals_ok
        ),
    }


def synthesize_test_12lead_ecg(fs: float = 500.0, duration_sec: float = 4.0, hr_bpm: float = 72.0) -> np.ndarray:
    """Generate a realistic 12-lead ECG array with clinical P/QRS/T/ST waves + individual >=35 Hz micro-signature."""
    n = int(fs * duration_sec)
    t = np.arange(n, dtype=np.float64) / fs
    rr = 60.0 / hr_bpm
    ecg = np.zeros((12, n), dtype=np.float64)
    rng = np.random.default_rng(77)
    for lead in range(12):
        scale = 0.8 + 0.08 * lead
        sig = np.zeros(n, dtype=np.float64)
        beat_t = 0.4
        while beat_t < duration_sec - 0.3:
            # P wave, QRS complex, ST elevation, T wave
            sig += 0.15 * np.exp(-0.5 * ((t - (beat_t - 0.16)) / 0.025) ** 2)
            sig += 1.20 * scale * np.exp(-0.5 * ((t - beat_t) / 0.015) ** 2)
            sig -= 0.25 * np.exp(-0.5 * ((t - (beat_t + 0.025)) / 0.012) ** 2)
            sig += 0.12 * np.exp(-0.5 * ((t - (beat_t + 0.10)) / 0.035) ** 2)  # ST
            sig += 0.35 * np.exp(-0.5 * ((t - (beat_t + 0.24)) / 0.045) ** 2)  # T
            beat_t += rr
        # Individual-specific high-frequency biometric conduction harmonics (48-110 Hz)
        bio = (
            0.045 * np.sin(2.0 * np.pi * (52.0 + 3.1 * lead) * t + rng.uniform(0, 6.28))
            + 0.035 * np.sin(2.0 * np.pi * (83.0 + 2.4 * lead) * t + rng.uniform(0, 6.28))
        )
        ecg[lead] = sig + bio
    return ecg


def scrub_dicom_bytes(
    dicom_bytes: bytes,
    psn: str,
    *,
    shift_days: int = 60,
    scrub_burned_in_pixels: bool = True,
    apply_cranial_defacing: bool = True,
    apply_cxr_biometric_defense: bool = True,
    uid_secret: bytes | None = None,
) -> dict[str, Any]:
    """Full DICOM PS3.15 tag scrubber + deterministic HKDF `2.25.*` UID remapping + OCR burned-in
    pixel scrubbing + modality-gated CXR A14 defense + orientation-aware cranial defacing + C2PA."""
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(dicom_bytes), force=True)
    actions: list[str] = ["oathward.dicom.ps315_tag_scrub"]
    scrubbed_tags: list[str] = []
    uids_remapped: list[str] = []

    # 1. Scrub 53 standard HIPAA/DICOM confidentiality tags & deterministically remap UIDs (recursive across SQ)
    scrub_set = set(DICOM_SCRUB_TAGS)
    uid_remap_set = set(DICOM_UID_REMAP_TAGS)
    active_uid_secret = _get_process_uid_secret(uid_secret)

    def _scrub_dataset_recursive(dataset: Any) -> tuple[int, int]:
        priv_cnt = 0
        seq_scrub_cnt = 0
        for elem in list(dataset):
            if elem.tag.is_private:
                del dataset[elem.tag]
                priv_cnt += 1
                continue
            if elem.VR == "SQ" and elem.value:
                for item_ds in elem.value:
                    p_sub, s_sub = _scrub_dataset_recursive(item_ds)
                    priv_cnt += p_sub
                    seq_scrub_cnt += s_sub
                continue
            kw = elem.keyword
            if kw in uid_remap_set and elem.value:
                new_uid = remap_dicom_uid(str(elem.value), psn, kw, secret=active_uid_secret)
                dataset[elem.tag].value = new_uid
                if kw not in uids_remapped:
                    uids_remapped.append(kw)
                continue
            if kw in scrub_set:
                if kw == "PatientName":
                    dataset.PatientName = psn
                else:
                    del dataset[elem.tag]
                scrubbed_tags.append(kw)
                seq_scrub_cnt += 1
        return priv_cnt, seq_scrub_cnt

    private_removed, _ = _scrub_dataset_recursive(ds)

    # Keep FileMeta MediaStorageSOPInstanceUID aligned with remapped SOPInstanceUID
    if hasattr(ds, "file_meta") and ds.file_meta is not None:
        if "SOPInstanceUID" in ds and getattr(ds, "SOPInstanceUID", None):
            ds.file_meta.MediaStorageSOPInstanceUID = str(ds.SOPInstanceUID)
        elif "MediaStorageSOPInstanceUID" in ds.file_meta and ds.file_meta.MediaStorageSOPInstanceUID:
            ds.file_meta.MediaStorageSOPInstanceUID = remap_dicom_uid(
                str(ds.file_meta.MediaStorageSOPInstanceUID),
                psn,
                "SOPInstanceUID",
                secret=active_uid_secret,
            )

    if uids_remapped:
        actions.append("oathward.dicom.hkdf_uid_remap")

    ds.PatientID = psn
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "OathWard-PS3.15-ZeroTrust-v2"

    # 2. Consistent date shift on Study/Series/Acquisition/Content dates
    shifted_dates = 0
    for dtag in DICOM_DATE_SHIFT_TAGS:
        if dtag in ds and getattr(ds, dtag, None):
            setattr(ds, dtag, _shift_dicom_da(str(getattr(ds, dtag)), shift_days))
            shifted_dates += 1

    if private_removed > 0:
        actions.append("oathward.dicom.private_tags_removed")

    # 3. Pixel array scrubbing (OCR before blur, modality-gated CXR A14, orientation-aware defacing)
    pixel_report: dict[str, Any] = {"has_pixels": False}
    modality = str(getattr(ds, "Modality", "OT")).upper()
    burned_in_flag = str(getattr(ds, "BurnedInAnnotation", "")).upper()
    iop_raw = getattr(ds, "ImageOrientationPatient", None)
    iop: list[float] | None = None
    if iop_raw is not None and len(iop_raw) == 6:
        try:
            iop = [float(v) for v in iop_raw]
        except (TypeError, ValueError):
            iop = None

    if "PixelData" in ds:
        px = ds.pixel_array.copy()
        pixel_report["has_pixels"] = True
        pixel_report["shape"] = list(px.shape)
        photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
        bg_fill = _background_fill_value(px, photometric)
        is_cxr = modality in CXR_MODALITIES
        is_cranial = modality in CRANIAL_MODALITIES
        should_run_cxr = bool(apply_cxr_biometric_defense) and is_cxr
        should_run_deface = bool(apply_cranial_defacing) and is_cranial

        if px.ndim == 2:
            # Step A: Detect burned-in text/HUD mask on ORIGINAL unperturbed pixels first
            ocr_mask: np.ndarray | None = None
            if scrub_burned_in_pixels:
                ocr_mask, ocr_report = _detect_burned_in_pixel_mask(px, burned_in_flag=burned_in_flag)
                pixel_report["ocr_scrub_report"] = ocr_report

            # Step B: Strict modality-gated CXR biometric perturbation (CR/DX/XR ONLY, honoring explicit False)
            if should_run_cxr:
                px, cxr_metrics = _apply_cxr_deid_preserving_dtype(px)
                actions.append("oathward.dicom.a14_cxr_biometric_deid")
                pixel_report["cxr_biometric_applied"] = True
                pixel_report["cxr_biometric_audit"] = cxr_metrics
            elif is_cxr:
                pixel_report["cxr_biometric_applied"] = False
            elif apply_cxr_biometric_defense:
                pixel_report["cxr_biometric_applied"] = False
                pixel_report["cxr_biometric_skipped"] = True
                pixel_report["cxr_biometric_skip_reason"] = f"modality_not_cxr:{modality}"
                actions.append("oathward.dicom.a14_cxr_skipped_non_cxr_modality")

            # Step C: Orientation-aware cranial defacing (CT/MR by default unless False, or explicit opt-in)
            if should_run_deface:
                rs, cs, side_label = _detect_anterior_face_region(
                    _normalize_to_uint8_gray(px),
                    image_orientation=iop,
                )
                px[rs, cs] = bg_fill
                actions.append("oathward.dicom.cranial_defacing_mask")
                pixel_report["cranial_defacing_applied"] = True
                pixel_report["cranial_defacing_side"] = side_label
                pixel_report["cranial_defacing_fill_value"] = bg_fill
            else:
                pixel_report["cranial_defacing_applied"] = False

            # Step D: Apply burned-in OCR/HUD mask AFTER blurring transforms using background fill value
            if ocr_mask is not None and np.any(ocr_mask):
                px[ocr_mask] = bg_fill
                actions.append("oathward.dicom.burned_in_pixel_ocr_scrub")
                pixel_report["burned_in_hud_scrubbed"] = True
                pixel_report["burned_in_fill_value"] = bg_fill
            elif scrub_burned_in_pixels:
                pixel_report["burned_in_hud_scrubbed"] = False

            ds.PixelData = px.tobytes()
            ds.BurnedInAnnotation = "NO"
        elif px.ndim == 3 and px.shape[2] in (3, 4):
            # Single-frame RGB/RGBA DICOM (e.g., US, SC, endoscopy)
            gray = _normalize_to_uint8_gray(np.mean(px[:, :, :3].astype(np.float64), axis=2))
            ocr_mask = None
            if scrub_burned_in_pixels:
                ocr_mask, ocr_report = _detect_burned_in_pixel_mask(gray, burned_in_flag=burned_in_flag)
                pixel_report["ocr_scrub_report"] = ocr_report

            if apply_cxr_biometric_defense and not is_cxr:
                pixel_report["cxr_biometric_applied"] = False
                pixel_report["cxr_biometric_skipped"] = True
                pixel_report["cxr_biometric_skip_reason"] = f"modality_not_cxr:{modality}"
                actions.append("oathward.dicom.a14_cxr_skipped_non_cxr_modality")
            elif not apply_cxr_biometric_defense:
                pixel_report["cxr_biometric_applied"] = False

            if should_run_deface:
                rs, cs, side_label = _detect_anterior_face_region(gray, image_orientation=iop)
                px[rs, cs, :] = bg_fill
                actions.append("oathward.dicom.cranial_defacing_mask")
                pixel_report["cranial_defacing_applied"] = True
                pixel_report["cranial_defacing_side"] = side_label
                pixel_report["cranial_defacing_fill_value"] = bg_fill
            else:
                pixel_report["cranial_defacing_applied"] = False

            if ocr_mask is not None and np.any(ocr_mask):
                px[ocr_mask, :] = bg_fill
                actions.append("oathward.dicom.burned_in_pixel_ocr_scrub")
                pixel_report["burned_in_hud_scrubbed"] = True
                pixel_report["burned_in_fill_value"] = bg_fill
            elif scrub_burned_in_pixels:
                pixel_report["burned_in_hud_scrubbed"] = False

            ds.PixelData = px.tobytes()
            ds.BurnedInAnnotation = "NO"
        elif px.ndim == 3:
            # Multi-frame grayscale volume (N, H, W)
            n_frames = px.shape[0]
            total_boxes = 0
            total_scrubbed = 0
            total_hud = 0
            any_fallback = False
            ocr_any = False
            frame_masks: list[np.ndarray | None] = []
            if scrub_burned_in_pixels:
                for fi in range(n_frames):
                    fmask, frep = _detect_burned_in_pixel_mask(px[fi], burned_in_flag=burned_in_flag)
                    frame_masks.append(fmask)
                    total_boxes += int(frep.get("ocr_boxes_detected", 0))
                    total_scrubbed += int(frep.get("ocr_boxes_scrubbed", 0))
                    total_hud += int(frep.get("hud_bars_scrubbed", 0))
                    any_fallback = any_fallback or bool(frep.get("fallback_margin_used", False))
                    ocr_any = ocr_any or bool(frep.get("ocr_available", False))
                pixel_report["ocr_scrub_report"] = {
                    "ocr_available": ocr_any,
                    "method": "fallback_margin_mask" if any_fallback else "multiframe_ocr_text_boxes",
                    "frames_scanned": n_frames,
                    "ocr_boxes_detected": total_boxes,
                    "ocr_boxes_scrubbed": total_scrubbed,
                    "hud_bars_scrubbed": total_hud,
                    "fallback_margin_used": any_fallback,
                }

            if should_run_cxr:
                last_audit: dict[str, Any] = {}
                for fi in range(n_frames):
                    px[fi], last_audit = _apply_cxr_deid_preserving_dtype(px[fi])
                actions.append("oathward.dicom.a14_cxr_biometric_deid")
                pixel_report["cxr_biometric_applied"] = True
                pixel_report["cxr_biometric_audit"] = last_audit
            elif is_cxr:
                pixel_report["cxr_biometric_applied"] = False
            elif apply_cxr_biometric_defense:
                pixel_report["cxr_biometric_applied"] = False
                pixel_report["cxr_biometric_skipped"] = True
                pixel_report["cxr_biometric_skip_reason"] = f"modality_not_cxr:{modality}"
                actions.append("oathward.dicom.a14_cxr_skipped_non_cxr_modality")

            if should_run_deface:
                mid = px[n_frames // 2]
                rs, cs, side_label = _detect_anterior_face_region(
                    _normalize_to_uint8_gray(mid),
                    image_orientation=iop,
                )
                px[:, rs, cs] = bg_fill
                actions.append("oathward.dicom.cranial_defacing_mask")
                pixel_report["cranial_defacing_applied"] = True
                pixel_report["cranial_defacing_side"] = side_label
                pixel_report["cranial_defacing_fill_value"] = bg_fill
            else:
                pixel_report["cranial_defacing_applied"] = False

            if scrub_burned_in_pixels:
                any_scrubbed = False
                for fi, fmask in enumerate(frame_masks):
                    if fmask is not None and np.any(fmask):
                        px[fi][fmask] = bg_fill
                        any_scrubbed = True
                if any_scrubbed:
                    actions.append("oathward.dicom.burned_in_pixel_ocr_scrub")
                    pixel_report["burned_in_fill_value"] = bg_fill
                pixel_report["burned_in_hud_scrubbed"] = any_scrubbed

            ds.PixelData = px.tobytes()
            ds.BurnedInAnnotation = "NO"
        elif apply_cxr_biometric_defense and not is_cxr:
            pixel_report["cxr_biometric_applied"] = False
            pixel_report["cxr_biometric_skipped"] = True
            pixel_report["cxr_biometric_skip_reason"] = f"modality_not_cxr:{modality}"

    out_buf = io.BytesIO()
    ds.save_as(out_buf, enforce_file_format=True)
    sanitized_dicom_bytes = out_buf.getvalue()

    manifest = create_media_provenance_manifest(
        asset_type="application/dicom",
        raw_bytes=dicom_bytes,
        sanitized_bytes=sanitized_dicom_bytes,
        actions_applied=actions,
        psn=psn,
        extra_assertions={
            "modality": modality,
            "tags_scrubbed_count": len(scrubbed_tags),
            "uids_remapped_count": len(uids_remapped),
            "private_tags_removed": private_removed,
            "dates_shifted": shifted_dates,
            "pixel_report": pixel_report,
        },
    )

    return {
        "sanitized_dicom_bytes": sanitized_dicom_bytes,
        "modality": modality,
        "psn_assigned": psn,
        "tags_scrubbed": scrubbed_tags,
        "tags_scrubbed_count": len(scrubbed_tags),
        "uids_remapped": uids_remapped,
        "uids_remapped_count": len(uids_remapped),
        "private_tags_removed": private_removed,
        "dates_shifted": shifted_dates,
        "pixel_report": pixel_report,
        "provenance_manifest": manifest,
    }


def synthesize_test_dicom(
    patient_name: str = "Raghavendra Rao",
    patient_id: str = "BLR-26-99102",
    modality: str = "DX",
    institution: str = "Victoria Hospital Bengaluru",
) -> bytes:
    """Create a valid in-memory DICOM file with realistic PHI tags, private tag, and 128x128 pixel array."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.DigitalXRayImageStorageForPresentation
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset("test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()

    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19810514"
    ds.PatientAddress = "42 MG Road, Mysuru 570001"
    ds.InstitutionName = institution
    ds.ReferringPhysicianName = "Dr. Mahesh Kulkarni"
    ds.StudyDate = "20260412"
    ds.Modality = modality
    ds.BurnedInAnnotation = "YES"
    # Private odd-group tag simulating vendor PHI leak
    ds.add_new((0x0011, 0x1010), "LO", "VENDOR_LEAK_AADHAAR_234567890123")

    # 128x128 synthetic chest radiograph-like image with burned-in top-bar HUD & rib/lung structure
    yy, xx = np.mgrid[0:128, 0:128]
    img = (
        90
        + 45 * np.exp(-((xx - 44) ** 2 + (yy - 66) ** 2) / 500.0)
        + 45 * np.exp(-((xx - 84) ** 2 + (yy - 66) ** 2) / 500.0)
        + 18 * np.sin(yy * 0.45) * np.cos(xx * 0.12)
    )
    img = np.clip(img, 0, 255).astype(np.uint8)
    # Burned-in bright HUD strip at top
    img[2:10, 10:115] = 250

    ds.Rows, ds.Columns = img.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = img.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def mask_face_and_tattoo_regions(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect and heavily blur human faces (Haar + guarded upper-region YCrCb/CIELab skin-blob
    fallback) and dark/cool skin tattoos while preserving bright erythematous clinical lesions."""
    import cv2

    out = image_bgr.copy()
    h_img, w_img = out.shape[:2]
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    faces_masked = 0
    face_fallback_used = False
    tattoos_masked = 0
    lesions_preserved = 0

    # 1. Haar frontal-face detection (OpenCV 4 & OpenCV 5 compatible)
    cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(
        getattr(cv2, "objdetect", None), "CascadeClassifier", None
    )
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    cascade_path = f"{cascade_dir}haarcascade_frontalface_default.xml" if cascade_dir else ""
    if cascade_cls is not None and cascade_path:
        clf = cascade_cls(cascade_path)
        if not clf.empty():
            faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            for x, y, w, h in faces:
                roi = out[y : y + h, x : x + w]
                out[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (31, 31), 15)
                faces_masked += 1

    # 2. Multi-threshold YCrCb + CIELab dual skin mask for face fallback and tattoo masking
    if out.ndim == 3:
        ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        ycrcb_mask = cv2.inRange(ycrcb, np.array(SKIN_YCRCB_LOW), np.array(SKIN_YCRCB_HIGH))
        lab_mask = cv2.inRange(lab, np.array(SKIN_LAB_LOW), np.array(SKIN_LAB_HIGH))
        skin_mask = cv2.bitwise_and(ycrcb_mask, lab_mask)

        # Guarded largest-blob + upper-region fallback for profile/occluded faces when Haar finds none
        if faces_masked == 0:
            open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            skin_clean = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, open_k)
            skin_cnts, _ = cv2.findContours(skin_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if skin_cnts:
                largest = max(skin_cnts, key=cv2.contourArea)
                fx, fy, fw, fh = cv2.boundingRect(largest)
                area_frac = cv2.contourArea(largest) / max(1.0, float(h_img * w_img))
                height_frac = fh / max(1.0, float(h_img))
                center_y_frac = (fy + fh * 0.5) / max(1.0, float(h_img))
                aspect = fw / max(1.0, float(fh))
                if (
                    area_frac >= FACE_FALLBACK_MIN_AREA_FRAC
                    and height_frac < FACE_FALLBACK_MAX_HEIGHT_FRAC
                    and center_y_frac <= FACE_FALLBACK_UPPER_CENTER_FRAC
                    and FACE_FALLBACK_ASPECT_MIN <= aspect <= FACE_FALLBACK_ASPECT_MAX
                ):
                    roi = out[fy : fy + fh, fx : fx + fw]
                    out[fy : fy + fh, fx : fx + fw] = cv2.GaussianBlur(roi, (31, 31), 15)
                    faces_masked += 1
                    face_fallback_used = True

        # High-contrast dark/cool tattoo-ink contour detection inside skin, preserving bright red lesions
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
        skin_closed = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, close_k)
        enclosed_ink = cv2.subtract(skin_closed, skin_mask)
        cnts, _ = cv2.findContours(enclosed_ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h >= 180 and w >= 10 and h >= 10:
                blob_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(blob_mask, [c - np.array([[[x, y]]])], -1, 255, thickness=-1)
                lab_roi = lab[y : y + h, x : x + w]
                sel = blob_mask > 0
                if not np.any(sel):
                    continue
                mean_l = float(np.mean(lab_roi[:, :, 0][sel]))
                mean_a = float(np.mean(lab_roi[:, :, 1][sel]))
                # Preserve bright erythematous/vascular dermatology lesions (high L* and high red a*)
                if mean_l > 100.0 and mean_a > 148.0:
                    lesions_preserved += 1
                    continue
                pad = 12
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(w_img, x + w + pad)
                y1 = min(h_img, y + h + pad)
                roi = out[y0:y1, x0:x1]
                out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (31, 31), 16)
                tattoos_masked += 1

    return out, {
        "faces_masked": faces_masked,
        "face_fallback_used": face_fallback_used,
        "tattoo_regions_masked": tattoos_masked,
        "lesions_preserved_count": lesions_preserved,
        "skin_mask_method": "ycrcb_cielab_dual",
        "privacy_blur_applied": bool(faces_masked > 0 or tattoos_masked > 0),
    }
