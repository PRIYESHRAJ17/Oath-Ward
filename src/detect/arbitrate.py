"""Deterministic overlap arbitration between CLINICAL-KEEP, structural PII, DatasetRegistry, and NER spans (R-83)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.detect.clinical import CandidateSpan, find_clinical_spans
from src.detect.registry import DatasetRegistry, find_registry_spans
from src.detect.rules import find_pii_spans
from src.textnorm import map_span_to_original, normalize_with_offsets

_STRONG_DIRECT_TYPES = frozenset({
    "AADHAAR", "AADHAAR_MASKED", "ABHA_NUMBER", "ABHA_ADDRESS",
    "EMAIL", "URL", "PAN", "INSURANCE_ID", "MRN", "PHONE", "PHONE_MASKED",
    "EPIC", "DRIVING_LICENCE", "PASSPORT", "GSTIN", "IFSC", "UPI_ID",
})

_MEDIUM_PII_TYPES = frozenset({
    "PATIENT_NAME", "RELATIVE_NAME", "PERSON_CUE", "PERSON",
    "VILLAGE", "ADDRESS", "PIN", "PINCODE", "ID",
})

_NUMERIC_CLINICAL_KINDS = frozenset({"DOSE_UNIT", "VITAL", "FREQ", "LAB_VALUE"})

_PROTECTED_CLINICAL_KINDS = frozenset({
    "CLINICIAN", "CO_COMPLAINT", "CLIN_ABBREV", "EPONYM", "CONTEXT",
    "DOSE_UNIT", "VITAL", "FREQ", "WARD", "ICD_CODE",
    "CLIN_DRUG", "SYMPTOM_PHRASE", "PANEL_HEADER", "LAB_VALUE",
})

_KIND_TO_REPLACEMENT: dict[str, str] = {
    "PERSON": "[PERSON]",
    "PATIENT_NAME": "[PERSON]",
    "PERSON_CUE": "[PERSON]",
    "RELATIVE_NAME": "[RELATIVE]",
    "PHONE": "[PHONE]",
    "PHONE_MASKED": "[PHONE]",
    "EMAIL": "[EMAIL]",
    "URL": "[URL]",
    "ADDRESS": "[ADDRESS]",
    "VILLAGE": "[VILLAGE]",
    "PIN": "[PIN]",
    "PINCODE": "[PIN]",
    "ID": "[ID]",
    "MRN": "[ID]",
    "AADHAAR": "[AADHAAR]",
    "AADHAAR_MASKED": "[AADHAAR]",
    "ABHA_NUMBER": "[ABHA]",
    "ABHA_ADDRESS": "[ABHA_ADDR]",
    "PAN": "[PAN]",
    "INSURANCE_ID": "[INSURANCE_ID]",
    "EPIC": "[EPIC]",
    "DRIVING_LICENCE": "[DL]",
    "PASSPORT": "[PASSPORT]",
    "GSTIN": "[GSTIN]",
    "IFSC": "[IFSC]",
    "UPI_ID": "[UPI]",
}


def _overlaps(a: CandidateSpan, b: CandidateSpan) -> bool:
    return a.start < b.end and b.start < a.end


def _pii_tier(sp: CandidateSpan) -> int:
    if sp.kind in _STRONG_DIRECT_TYPES:
        return 3
    if sp.kind in _MEDIUM_PII_TYPES:
        return 2
    return 1


def _trace_event(
    trace: list[dict[str, Any]] | None,
    sp: CandidateSpan,
    decision: str,
    blocked_by_kind: str | None = None,
) -> None:
    """Append a strictly zero-PHI arbitration record (never logs raw text or substrings)."""
    if trace is None:
        return
    entry: dict[str, Any] = {
        "kind": sp.kind,
        "start": sp.start,
        "end": sp.end,
        "source": sp.source or "unspecified",
        "confidence": round(float(sp.confidence), 4),
        "decision": decision,
    }
    if sp.checksum_valid is not None:
        entry["checksum_valid"] = sp.checksum_valid
    if blocked_by_kind is not None:
        entry["blocked_by_kind"] = blocked_by_kind
    trace.append(entry)


def _coerce_external_span(sp: Any, text_len: int) -> CandidateSpan | None:
    """Convert an external/ONNX NER span (`NERSpan` or `CandidateSpan`) without copying raw text."""
    try:
        s = int(sp.start)
        e = int(sp.end)
        kind = str(sp.kind).upper()
        conf = float(sp.confidence)
    except (AttributeError, TypeError, ValueError):
        return None
    if s < 0 or e <= s or e > text_len:
        return None
    if getattr(sp, "family", "PII") == "CLINICAL":
        return None
    repl = getattr(sp, "replacement", "") or _KIND_TO_REPLACEMENT.get(kind, "[REDACTED]")
    source = str(getattr(sp, "source", "") or "external_ner")
    csum = getattr(sp, "checksum_valid", None)
    return CandidateSpan(
        start=s,
        end=e,
        kind=kind,
        confidence=max(0.0, min(1.0, conf)),
        family="PII",
        replacement=repl,
        checksum_valid=csum if isinstance(csum, bool) else None,
        source=source,
    )


def arbitrate_spans(
    norm_text: str,
    pii_cands: list[CandidateSpan],
    clin_cands: list[CandidateSpan],
    external_spans: Sequence[Any] | None = None,
    ner_spans: Sequence[Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> list[CandidateSpan]:
    """Resolve overlaps deterministically per R-83 precedence:
    1. Confirmed strong direct identifier beats any clinical candidate (except doses/vitals/freq/lab counts overlapping numbers).
    2. Title-bound clinician names (`Dr. ...`, `डॉ. ...`, `ಡಾ. ...`), drugs, eponyms, symptoms, panel headers, and clinical probes beat soft PII/registry/NER cues.
    3. Overlapping PII candidates resolve by: precedence tier desc, span length desc (preserves full names), calibrated confidence desc (deterministic tie-breaker), then `(start, kind, source)`.
    4. Optional `external_spans` / `ner_spans` (e.g. `IndicNEREngine` ONNX `NERSpan` objects) fuse in the same single arbitration pass.
    5. Optional `trace` collects zero-PHI decision records (`kind`, `start`, `end`, `source`, `confidence`, `decision`).
    """
    all_pii: list[CandidateSpan] = list(pii_cands)
    text_len = len(norm_text)
    for ext_seq in (external_spans, ner_spans):
        if not ext_seq:
            continue
        for ext in ext_seq:
            coerced = _coerce_external_span(ext, text_len)
            if coerced is not None:
                all_pii.append(coerced)

    kept_pii: list[CandidateSpan] = []
    for p in all_pii:
        blocked_by: str | None = None
        for c in clin_cands:
            if not _overlaps(p, c):
                continue
            if p.kind in _STRONG_DIRECT_TYPES and c.kind not in _NUMERIC_CLINICAL_KINDS:
                continue
            if c.kind in _PROTECTED_CLINICAL_KINDS:
                blocked_by = c.kind
                break
        if blocked_by is not None:
            _trace_event(trace, p, "blocked_by_clinical", blocked_by_kind=blocked_by)
        else:
            kept_pii.append(p)

    # Sort deterministically: precedence tier desc, longest span first (full name over single token),
    # calibrated confidence desc tie-breaker, then start/kind/source for total determinism.
    kept_pii.sort(
        key=lambda sp: (
            -_pii_tier(sp),
            -(sp.end - sp.start),
            -round(float(sp.confidence), 6),
            sp.start,
            sp.kind,
            sp.source,
        )
    )
    selected: list[CandidateSpan] = []
    for sp in kept_pii:
        if any(_overlaps(sp, prev) for prev in selected):
            _trace_event(trace, sp, "overridden_by_overlap")
            continue
        selected.append(sp)
        _trace_event(trace, sp, "selected")
    selected.sort(key=lambda sp: sp.start)
    return selected


def clean_text_with_arbitration(
    text: str,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    doc_local_deva: set[str] | None = None,
    doc_local_latin: set[str] | None = None,
    external_spans: Sequence[Any] | None = None,
    ner_spans: Sequence[Any] | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> tuple[str, int]:
    """Normalize text with offset mapping, detect + arbitrate, and rewrite exact original spans."""
    if not text:
        return text, 0
    nt = normalize_with_offsets(text)
    clin = find_clinical_spans(nt.normalized)
    pii = find_pii_spans(nt.normalized)
    if registry is not None or doc_local_deva or doc_local_latin:
        pii.extend(find_registry_spans(nt.normalized, registry, doc_local_deva=doc_local_deva, doc_local_latin=doc_local_latin))
    chosen = arbitrate_spans(
        nt.normalized,
        pii,
        clin,
        external_spans=external_spans,
        ner_spans=ner_spans,
        trace=trace,
    )
    if not chosen:
        return text, 0

    orig_edits: list[tuple[int, int, str]] = []
    for sp in chosen:
        os_, oe_ = map_span_to_original(nt, sp.start, sp.end)
        if os_ < oe_:
            orig_edits.append((os_, oe_, sp.replacement))
    # Deduplicate overlapping original edits deterministically
    orig_edits.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out_parts: list[str] = []
    cursor = 0
    count = 0
    for os_, oe_, repl in orig_edits:
        if os_ < cursor:
            continue
        out_parts.append(text[cursor:os_])
        out_parts.append(repl)
        cursor = oe_
        count += 1
    out_parts.append(text[cursor:])
    return "".join(out_parts), count
