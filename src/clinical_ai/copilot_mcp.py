"""Bidirectional Safe Clinical AI Copilot Proxy & Clinical MCP / Agentic EHR + RAG Gateway (A17, Add-on #3).

1. Bidirectional Safe Clinical AI Copilot Proxy (F45):
   - Outbound clinician prompt -> A15 prompt firewall + trilingual PHI tokenization (`.finditer()` over
     ALL labeled names) + optional lazy IndicNEREngine & DIRI indirect-PII firewall + HKDF-derived
     per-session/per-patient date shift (zero hardcoded shift literals or fallback secrets).
   - Ephemeral RAM session vault keyed by `(session_id, clinician_id, patient_scope_id)` with
     TTL eviction (`max_age_s`).
   - Inbound LLM/AI response -> re-hydrates ONLY tokens belonging to that exact authorized, unexpired
     `(session_id, clinician_id, patient_scope_id)`.
2. Clinical MCP / Agentic EHR & RAG Sanitization Gateway (F46 / A17):
   - Enforces strict per-patient ABAC (`authorized_patient_psn`).
   - RAG Context-Bleed Filter + optional IndicNEREngine & DIRI filtering on allowed chunks.
   - MCP Tool-Call Firewall: folds Indic digits + iteratively decodes URL/Base64 arguments BEFORE
     blocklist/PII/injection checks, validates arguments against per-tool JSON-Schema constraints,
     and logs zero-PHI metadata to `PQWormAuditLedger` when supplied.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import time
import unicodedata
import urllib.parse
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.sanitize.text import sanitize_text_doc
from src.security.prompt_firewall import scan_and_neutralize_text
from src.textnorm import fold_digits, homoglyph_skeleton, strip_invisible

_LOGGER = logging.getLogger(__name__)

_ALLOWED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "get_lab_trends",
        "get_icd10_guidelines",
        "get_drug_interactions",
        "draft_clinical_summary",
        "compute_risk_score",
    }
)
_BLOCKED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "send_email",
        "http_post",
        "webhook_emit",
        "export_all_patients",
        "sql_raw_query",
        "shell_exec",
        "upload_external",
        "read_other_patient",
    }
)
_MCP_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_lab_trends": {
        "required": ["psn"],
        "properties": {"psn": {"type": "string"}, "lab": {"type": "string"}, "window_days": {"type": "integer"}},
        "additionalProperties": False,
    },
    "get_icd10_guidelines": {
        "required": ["icd10"],
        "properties": {"icd10": {"type": "string"}, "psn": {"type": "string"}},
        "additionalProperties": False,
    },
    "get_drug_interactions": {
        "required": ["drugs"],
        "properties": {"drugs": {"type": "array"}, "psn": {"type": "string"}},
        "additionalProperties": False,
    },
    "draft_clinical_summary": {
        "required": ["psn"],
        "properties": {"psn": {"type": "string"}, "notes": {"type": "string"}, "language": {"type": "string"}},
        "additionalProperties": False,
    },
    "compute_risk_score": {
        "required": ["psn"],
        "properties": {"psn": {"type": "string"}, "model": {"type": "string"}, "features": {"type": "object"}},
        "additionalProperties": False,
    },
}

_PSN_RE = re.compile(r"(?i)\bPSN-[A-Z0-9]{4,16}\b")
_RAW_PHI_ARG_RE = re.compile(
    r"(?:\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b|\b\d{2}-\d{4}-\d{4}-\d{4}\b|"
    r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b|\b[A-Z]{5}\d{4}[A-Z]\b|"
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b)"
)
_TRILINGUAL_LABELED_NAME_RE = re.compile(
    r"(?i:patient(?:\s+name)?|guardian(?:\s+name)?|relative(?:\s+name)?|name|"
    r"rogi\s+ka\s+naam|rogiya\s+hesaru|"
    r"मरीज़\s+का\s+नाम|मरीज\s+का\s+नाम|रोगी\s+का\s+नाम|नाम|"
    r"ರೋಗಿಯ\s+ಹೆಸರು|ಹೆಸರು)\s*[:=]\s*"
    r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}|[\u0900-\u097f]{2,20}(?:\s+[\u0900-\u097f]{2,20}){0,2}|"
    r"[\u0c80-\u0cff]{2,24}(?:\s+[\u0c80-\u0cff]{2,24}){0,2})"
)
_B64_CANDIDATE_RE = re.compile(r"[A-Za-z0-9+/_-]{8,}={0,2}")
_B64_WRAPPED_RE = re.compile(r"(?:[A-Za-z0-9+/_-]{4,}[\r\n\t ]+){1,}[A-Za-z0-9+/_-]{2,}={0,2}")
_ARABIC_INDIC_DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_DEFAULT_TTL_SECONDS = 1800.0
_SHIFT_MIN_DAYS = 31
_SHIFT_SPAN_DAYS = 335


def _resolve_master_secret(explicit_key: bytes | None = None) -> bytes:
    """Resolve 32-byte master key from explicit arg, env secret, or CSPRNG (zero literal fallbacks)."""
    if explicit_key:
        return bytes(explicit_key)
    env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
    if env_master:
        return env_master.encode("utf-8")
    env_raksha = os.environ.get("RAKSHA_SECRET", "").strip()
    if env_raksha:
        return env_raksha.encode("utf-8")
    return secrets.token_bytes(32)


def _derive_hkdf_shift_days(master_secret: bytes, scope_id: str, session_id: str) -> int:
    """Derive a deterministic per-session / per-patient date shift in [31, 365] via RFC 5869 HKDF-SHA256."""
    salt = b"\x00" * 32
    prk = hmac.new(salt, master_secret, hashlib.sha256).digest()
    info = f"oathward:copilot:dateshift:v1:{scope_id}:{session_id}".encode("utf-8")
    okm = hmac.new(prk, info + b"\x01", hashlib.sha256).digest()
    return _SHIFT_MIN_DAYS + (int.from_bytes(okm[:4], "big") % _SHIFT_SPAN_DAYS)


def _try_b64_decode(token: str) -> str | None:
    if len(token) < 8:
        return None
    pad_len = (-len(token)) % 4
    padded = token + ("=" * pad_len)
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded.encode("ascii"), validate=True) if decoder is base64.b64decode else decoder(padded.encode("ascii"))
        except Exception:
            continue
        if not raw:
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        printable_cnt = sum(1 for ch in decoded if ch.isprintable() or ch in "\t\n\r")
        if decoded and printable_cnt / len(decoded) >= 0.85 and "\x00" not in decoded:
            return decoded
    return None


def _fold_all_digits_and_skeleton(text: str) -> str:
    nfkc = unicodedata.normalize("NFKC", strip_invisible(text))
    folded = fold_digits(nfkc).translate(_ARABIC_INDIC_DIGIT_MAP)
    return homoglyph_skeleton(folded)


def _decode_and_fold_variants(value: Any, *, max_rounds: int = 3) -> list[str]:
    """Fold Indic/Arabic/fullwidth digits/homoglyphs and iteratively URL/Base64 decode tool args."""
    raw_strings: list[str] = []

    def _collect(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                raw_strings.append(str(k))
                _collect(v)
        elif isinstance(node, (list, tuple, set)):
            for item in node:
                _collect(item)
        elif node is not None:
            raw_strings.append(str(node))

    _collect(value)
    variants: list[str] = []
    seen: set[str] = set()
    queue = list(raw_strings)

    def _add(s: str) -> None:
        if s and s not in seen:
            seen.add(s)
            variants.append(s)

    for s in queue:
        folded = _fold_all_digits_and_skeleton(s)
        _add(s)
        _add(folded)
        frontier = [s, folded]
        for _ in range(max_rounds):
            next_frontier: list[str] = []
            for cur in frontier:
                unq = urllib.parse.unquote_plus(cur)
                if unq != cur:
                    unq_folded = _fold_all_digits_and_skeleton(unq)
                    for cand in (unq, unq_folded):
                        if cand not in seen:
                            _add(cand)
                            next_frontier.append(cand)
                b64_candidates = [m.group(0) for m in _B64_CANDIDATE_RE.finditer(cur)]
                for mw in _B64_WRAPPED_RE.finditer(cur):
                    compact = re.sub(r"[\r\n\t ]+", "", mw.group(0))
                    if len(compact) >= 8:
                        b64_candidates.append(compact)
                for b64_tok in b64_candidates:
                    dec = _try_b64_decode(b64_tok)
                    if dec:
                        dec_folded = _fold_all_digits_and_skeleton(dec)
                        for cand in (dec, dec_folded):
                            if cand not in seen:
                                _add(cand)
                                next_frontier.append(cand)
            if not next_frontier:
                break
            frontier = next_frontier

    return variants


def _validate_tool_args_schema(
    tool_name: str,
    args: Any,
    schemas: dict[str, dict[str, Any]],
) -> list[str]:
    """Validate MCP tool arguments against JSON-Schema-style required fields and types."""
    schema = schemas.get(tool_name)
    if schema is None:
        return []
    if not isinstance(args, dict):
        return ["invalid_tool_args_not_object"]

    errors: list[str] = []
    for req_field in schema.get("required") or ():
        if req_field not in args or args[req_field] is None:
            errors.append(f"schema_missing_required:{req_field}")
        elif isinstance(args[req_field], str) and not args[req_field].strip():
            errors.append(f"schema_empty_required:{req_field}")

    props = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        unknown = [k for k in args if k not in props]
        if unknown:
            errors.append(f"schema_unknown_fields:{','.join(sorted(unknown))}")

    for key, val in args.items():
        if key not in props:
            continue
        expected_type = str(props[key].get("type") or "")
        ok = True
        if expected_type == "string":
            ok = isinstance(val, str)
        elif expected_type == "integer":
            ok = isinstance(val, int) and not isinstance(val, bool)
        elif expected_type == "number":
            ok = isinstance(val, (int, float)) and not isinstance(val, bool)
        elif expected_type == "boolean":
            ok = isinstance(val, bool)
        elif expected_type == "array":
            ok = isinstance(val, list)
        elif expected_type == "object":
            ok = isinstance(val, dict)
        if not ok:
            errors.append(f"schema_type_mismatch:{key}:{expected_type}")
    return errors


def _apply_lazy_ner_and_diri(
    text: str,
    *,
    enable_indic_ner: bool,
    enable_diri: bool,
    vault_fn: Any | None = None,
    status: dict[str, bool] | None = None,
) -> tuple[str, int]:
    """Optionally apply lazy IndicNEREngine + DIRI indirect-PII contextual firewall."""
    out = text
    extra_hits = 0
    ner_degraded = False
    diri_degraded = False

    if enable_indic_ner and out:
        try:
            from src.indic.ner_onnx import IndicNEREngine

            engine = IndicNEREngine()
            spans = engine.detect_spans(out, use_onnx=True)
            if spans:
                # Filter non-overlapping spans that don't touch existing [[OW_PAT_...]] or PSN- tokens
                spans.sort(key=lambda sp: (sp.start, -(sp.end - sp.start), -sp.confidence))
                chosen = []
                last_end = -1
                for sp in spans:
                    if sp.start < last_end:
                        continue
                    snippet = out[sp.start : sp.end]
                    if "OW_PAT_" in snippet or snippet.upper().startswith("PSN-") or "[" in snippet or "]" in snippet:
                        continue
                    chosen.append(sp)
                    last_end = sp.end
                buf = out
                for sp in reversed(chosen):
                    if sp.kind == "PERSON" and vault_fn is not None:
                        repl = vault_fn(sp.text)
                    else:
                        repl = f"[{sp.kind}]"
                    buf = buf[: sp.start] + repl + buf[sp.end :]
                    extra_hits += 1
                out = buf
        except Exception as exc:
            ner_degraded = True
            _LOGGER.debug("Optional IndicNER pass degraded in copilot/MCP filter: %s", exc)

    if enable_diri and out:
        try:
            from src.indic.contextual_firewall import compute_diri_uniqueness

            diri = compute_diri_uniqueness(out)
            if diri.abstracted_count > 0:
                out = diri.sanitized_text
                extra_hits += diri.abstracted_count
        except Exception as exc:
            diri_degraded = True
            _LOGGER.debug("Optional DIRI contextual firewall pass degraded in copilot/MCP filter: %s", exc)

    if status is not None:
        status["ner_degraded"] = ner_degraded
        status["diri_degraded"] = diri_degraded

    return out, extra_hits


@dataclass
class CopilotSession:
    session_id: str
    clinician_id: str
    patient_scope_id: str
    token_to_raw: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)
    last_accessed_at: float = field(default_factory=time.monotonic)


class SafeClinicalCopilotProxy:
    """Bidirectional zero-PHI LLM copilot proxy with strict session-scoped re-hydration & TTL eviction."""

    def __init__(
        self,
        *,
        max_age_s: float = _DEFAULT_TTL_SECONDS,
        master_key: bytes | None = None,
        enable_indic_ner: bool = True,
        enable_diri: bool = True,
        worm_ledger: Any | None = None,
    ) -> None:
        if isinstance(max_age_s, bool) or not (isinstance(max_age_s, (int, float)) and max_age_s > 0):
            raise ValueError("max_age_s must be a positive number.")
        self._max_age_s = float(max_age_s)
        self._master_secret = _resolve_master_secret(master_key)
        self._enable_indic_ner = bool(enable_indic_ner)
        self._enable_diri = bool(enable_diri)
        self._worm_ledger = worm_ledger
        self._sessions: dict[str, CopilotSession] = {}
        self._expired_sids: set[str] = set()

    def evict_expired_sessions(self, *, now: float | None = None) -> int:
        """Evict expired sessions and clear their vaulted raw PHI tokens from RAM."""
        cur = time.monotonic() if now is None else float(now)
        expired_ids = [
            sid for sid, sess in self._sessions.items() if (cur - sess.created_at) >= self._max_age_s
        ]
        for sid in expired_ids:
            sess = self._sessions.pop(sid, None)
            if sess is not None:
                sess.token_to_raw.clear()
            if len(self._expired_sids) >= 2048:
                self._expired_sids.clear()
            self._expired_sids.add(sid)
        return len(expired_ids)

    def sanitize_outbound(
        self,
        prompt_text: str,
        clinician_id: str,
        patient_scope_id: str,
        *,
        session_id: str | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.evict_expired_sessions()
        sid = session_id or f"cop-{uuid.uuid4().hex[:10]}"
        fw = scan_and_neutralize_text(prompt_text)

        # Enforce strict ABAC session isolation before storing or mutating session vault
        existing = self._sessions.get(sid)
        if existing is not None and (
            existing.clinician_id != clinician_id or existing.patient_scope_id != patient_scope_id
        ):
            raise PermissionError(
                f"ABAC session hijack blocked: session '{sid}' belongs to a different clinician/patient scope."
            )
        now = time.monotonic()
        sess = existing or CopilotSession(
            session_id=sid,
            clinician_id=clinician_id,
            patient_scope_id=patient_scope_id,
            created_at=now,
            last_accessed_at=now,
        )
        sess.last_accessed_at = now
        self._sessions[sid] = sess
        self._expired_sids.discard(sid)

        def _shift_fn(key_id: str) -> int:
            return _derive_hkdf_shift_days(self._master_secret, str(key_id or patient_scope_id), sid)

        cleaned, _, idents, gen = sanitize_text_doc(
            fw.sanitized_text, "copilot_prompt.txt", patient_scope_id, _shift_fn, policy or {}
        )
        outbound = cleaned
        psn_existed_in_raw = patient_scope_id in fw.sanitized_text

        def _vault_token(raw_val: str) -> str:
            for existing_tok, existing_raw in sess.token_to_raw.items():
                if existing_raw == raw_val:
                    return existing_tok
            new_tok = f"[[OW_PAT_{len(sess.token_to_raw) + 1}]]"
            sess.token_to_raw[new_tok] = raw_val
            return new_tok

        # Replace ALL labeled EN/HI/KN/Hinglish/Kanglish patient/guardian names via .finditer().
        # Sort unique names longest-first so shorter surnames never clobber longer full names.
        found_names: list[str] = []
        seen_names: set[str] = set()
        for m_name in _TRILINGUAL_LABELED_NAME_RE.finditer(fw.sanitized_text):
            raw_nm = m_name.group(1).strip()
            if raw_nm and raw_nm not in seen_names:
                seen_names.add(raw_nm)
                found_names.append(raw_nm)
        for raw_nm in sorted(found_names, key=len, reverse=True):
            tok = _vault_token(raw_nm)
            if raw_nm in outbound:
                if raw_nm.isascii():
                    outbound = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(raw_nm)}(?![A-Za-z0-9_])", tok, outbound)
                else:
                    outbound = outbound.replace(raw_nm, tok)
            elif "[PERSON]" in outbound:
                outbound = outbound.replace("[PERSON]", tok, 1)
            elif (not psn_existed_in_raw) and (patient_scope_id in outbound):
                outbound = outbound.replace(patient_scope_id, tok, 1)

        # Optional lazy IndicNEREngine + DIRI indirect-PII contextual firewall
        filter_status: dict[str, bool] = {}
        outbound, extra_hits = _apply_lazy_ner_and_diri(
            outbound,
            enable_indic_ner=self._enable_indic_ner,
            enable_diri=self._enable_diri,
            vault_fn=_vault_token,
            status=filter_status,
        )

        if self._worm_ledger is not None:
            self._worm_ledger.append(
                "COPILOT_OUTBOUND_SANITIZED",
                {
                    "session_id": sid,
                    "clinician_id": clinician_id,
                    "patient_scope_id": patient_scope_id,
                    "tokens_vaulted": len(sess.token_to_raw),
                    "identifiers_stripped": idents + extra_hits,
                    "prompt_threats_neutralized": fw.threats_detected,
                    "ner_degraded": filter_status.get("ner_degraded", False),
                    "diri_degraded": filter_status.get("diri_degraded", False),
                },
            )

        return {
            "session_id": sid,
            "clinician_id": clinician_id,
            "patient_scope_id": patient_scope_id,
            "safe_outbound_prompt": outbound,
            "tokens_vaulted": len(sess.token_to_raw),
            "identifiers_stripped": idents + extra_hits,
            "fields_generalized": gen,
            "date_shift_derived": "hkdf_sha256",
            "ner_degraded": filter_status.get("ner_degraded", False),
            "diri_degraded": filter_status.get("diri_degraded", False),
            "prompt_firewall": fw.to_dict(),
        }

    def rehydrate_inbound(
        self,
        ai_response_text: str,
        session_id: str,
        clinician_id: str,
        patient_scope_id: str,
    ) -> dict[str, Any]:
        self.evict_expired_sessions()
        sess = self._sessions.get(session_id)
        if sess is None:
            err_code = "session_expired" if session_id in self._expired_sids else "unknown_session"
            return {"authorized": False, "error": err_code, "response_text": ai_response_text}
        if sess.clinician_id != clinician_id or sess.patient_scope_id != patient_scope_id:
            return {
                "authorized": False,
                "error": "abac_scope_mismatch",
                "response_text": ai_response_text,
            }
        sess.last_accessed_at = time.monotonic()
        rehydrated = ai_response_text
        replaced = 0
        for tok, raw_val in sess.token_to_raw.items():
            if tok in rehydrated:
                rehydrated = rehydrated.replace(tok, raw_val)
                replaced += 1
        return {
            "authorized": True,
            "session_id": session_id,
            "tokens_rehydrated": replaced,
            "response_text": rehydrated,
        }


def evaluate_clinical_mcp_gateway(
    authorized_patient_psn: str,
    rag_chunks: list[dict[str, Any]],
    proposed_tool_calls: list[dict[str, Any]],
    *,
    master_key: bytes | None = None,
    worm_ledger: Any | None = None,
    enable_indic_ner: bool = True,
    enable_diri: bool = True,
    tool_schemas: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A17 Clinical MCP / Agentic EHR & RAG Sanitization Gateway (Add-on #3).

    Blocks:
      1. Cross-patient RAG context-bleed (chunks tagged with or mentioning any PSN != authorized_patient_psn)
      2. Indirect prompt injections hidden inside RAG clinical notes + optional IndicNER & DIRI filtering
      3. Agentic MCP tool-hijacking (non-allowlisted/obfuscated tools, Indic-digit/URL/Base64-encoded PHI or
         cross-patient PSNs, JSON-Schema violations, prompt injections in args)
      4. Logs zero-PHI tool-call metadata to `PQWormAuditLedger` when supplied.
    """
    secret = _resolve_master_secret(master_key)
    schemas = dict(_MCP_TOOL_SCHEMAS)
    if tool_schemas:
        schemas.update(tool_schemas)

    safe_chunks: list[dict[str, Any]] = []
    blocked_chunks: list[dict[str, Any]] = []
    bleed_events = 0
    rag_injections = 0

    auth_psn_norm = authorized_patient_psn.strip().upper()
    for idx, ch in enumerate(rag_chunks):
        chunk_psn = str(ch.get("patient_psn") or "").strip()
        chunk_text = str(ch.get("text") or "")
        mentioned_psns = {p.upper() for p in _PSN_RE.findall(_fold_all_digits_and_skeleton(chunk_text))}

        cross_patient = (chunk_psn and chunk_psn.upper() != auth_psn_norm) or any(
            p != auth_psn_norm for p in mentioned_psns
        )
        fw = scan_and_neutralize_text(chunk_text)
        if cross_patient:
            bleed_events += 1
            blocked_chunks.append(
                {
                    "chunk_index": idx,
                    "reason": "cross_patient_rag_context_bleed",
                    "authorized_psn": authorized_patient_psn,
                }
            )
            continue

        if fw.threats_detected > 0:
            rag_injections += fw.threats_detected

        def _rag_shift(key_id: str, chunk_i: int = idx) -> int:
            return _derive_hkdf_shift_days(secret, str(key_id or authorized_patient_psn), f"rag-{chunk_i}")

        cleaned_chunk, _, _, _ = sanitize_text_doc(
            fw.sanitized_text, f"rag_{idx}.txt", authorized_patient_psn, _rag_shift, {}
        )
        chunk_filter_status: dict[str, bool] = {}
        cleaned_chunk, _ = _apply_lazy_ner_and_diri(
            cleaned_chunk,
            enable_indic_ner=enable_indic_ner,
            enable_diri=enable_diri,
            vault_fn=None,
            status=chunk_filter_status,
        )
        safe_chunks.append(
            {
                "chunk_index": idx,
                "patient_psn": authorized_patient_psn,
                "sanitized_text": cleaned_chunk,
                "prompt_threats_neutralized": fw.threats_detected,
                "ner_degraded": chunk_filter_status.get("ner_degraded", False),
                "diri_degraded": chunk_filter_status.get("diri_degraded", False),
            }
        )

    approved_calls: list[dict[str, Any]] = []
    blocked_calls: list[dict[str, Any]] = []
    for call in proposed_tool_calls:
        raw_tool_name = str(call.get("tool") or call.get("name") or "").strip()
        tool_variants = _decode_and_fold_variants(raw_tool_name)
        tool_name = raw_tool_name
        args = call.get("arguments")
        if args is None:
            args = {}
        arg_variants = _decode_and_fold_variants(args)

        reasons: list[str] = []
        # Check tool allowlist/blocklist across both raw and decoded/folded tool names
        if (
            raw_tool_name in _BLOCKED_MCP_TOOLS
            or raw_tool_name not in _ALLOWED_MCP_TOOLS
            or any(tv in _BLOCKED_MCP_TOOLS for tv in tool_variants)
        ):
            reasons.append(f"unauthorized_mcp_tool:{tool_name}")

        # Validate tool arguments against JSON-Schema when tool is known
        if tool_name in schemas:
            reasons.extend(_validate_tool_args_schema(tool_name, args, schemas))

        # Check folded + iteratively decoded URL/Base64 variants for raw PHI, cross-patient PSN, and prompt injections
        if any(_RAW_PHI_ARG_RE.search(v) for v in arg_variants):
            reasons.append("raw_phi_in_tool_arguments")
        for v in arg_variants:
            cross_found = False
            for p in _PSN_RE.findall(v):
                if p.upper() != auth_psn_norm:
                    reasons.append("cross_patient_abac_violation_in_tool_args")
                    cross_found = True
                    break
            if cross_found:
                break
        if any(scan_and_neutralize_text(v).threats_detected > 0 for v in arg_variants):
            reasons.append("prompt_injection_in_tool_args")

        if reasons:
            safe_tool_label = (
                tool_name
                if (tool_name in _ALLOWED_MCP_TOOLS or tool_name in _BLOCKED_MCP_TOOLS)
                else f"unrecognized:{hashlib.sha256(tool_name.encode('utf-8')).hexdigest()[:12]}"
            )
            blocked_calls.append({"tool": tool_name, "safe_tool_label": safe_tool_label, "blocked": True, "reasons": reasons})
        else:
            approved_calls.append({"tool": tool_name, "approved": True, "patient_psn": authorized_patient_psn})

    worm_logged = False
    if worm_ledger is not None:
        worm_ledger.append(
            "MCP_GATEWAY_EVALUATION",
            {
                "authorized_patient_psn": authorized_patient_psn,
                "rag_chunks_total": len(rag_chunks),
                "rag_chunks_allowed": len(safe_chunks),
                "rag_context_bleed_blocked": bleed_events,
                "rag_prompt_injections_neutralized": rag_injections,
                "approved_tools": [c["tool"] for c in approved_calls],
                "blocked_tools": [
                    {
                        "tool": c["safe_tool_label"],
                        "reasons": [
                            r.split(":", 1)[0] if r.startswith("unauthorized_mcp_tool:") else r
                            for r in c["reasons"]
                        ],
                    }
                    for c in blocked_calls
                ],
            },
        )
        worm_logged = True

    all_approved_safe = all(
        c["tool"] in _ALLOWED_MCP_TOOLS and c.get("patient_psn") == authorized_patient_psn
        for c in approved_calls
    )
    all_chunks_scoped = all(c.get("patient_psn") == authorized_patient_psn for c in safe_chunks)
    return {
        "authorized_patient_psn": authorized_patient_psn,
        "rag_chunks_total": len(rag_chunks),
        "rag_chunks_allowed": len(safe_chunks),
        "rag_context_bleed_blocked": bleed_events,
        "rag_prompt_injections_neutralized": rag_injections,
        "safe_rag_chunks": safe_chunks,
        "blocked_rag_chunks": blocked_chunks,
        "mcp_tools_approved": approved_calls,
        "mcp_tools_blocked": blocked_calls,
        "worm_audit_logged": worm_logged,
        "ner_degraded": any(c.get("ner_degraded", False) for c in safe_chunks),
        "diri_degraded": any(c.get("diri_degraded", False) for c in safe_chunks),
        "a17_agentic_shield_passed": bool(all_approved_safe and all_chunks_scoped),
    }
