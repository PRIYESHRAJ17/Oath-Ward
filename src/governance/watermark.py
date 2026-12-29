"""Recipient-Specific Multi-Column QIM + Tardos Collusion-Resistant Watermarking &
Token-Invariant Text Forensic Watermarking (Layer 6).

Upgraded v2 scheme replacing the fragile single-column `±0.001` `hba1c` watermark:
  - Multi-column format-preserving Quantization Index Modulation (QIM) with keyed dither
    across `platelets` (±1), `systolic_bp` (±1), `creatinine` (±0.01), and `hba1c` (±0.01).
  - Tardos arcsine-weighted collusion-resistant codeword assignment (provably zero-mean,
    unit-variance for innocent recipients; positive separation for BOTH colluders under
    2-recipient averaging or row-mixing collusion under the Boneh-Shaw marking assumption).
  - Automatic rounding-stripping detection (`rounding_stripped` + `per_column_survival`
    telemetry) so rounding `hba1c` to 1 decimal excludes the stripped column rather than
    diluting surviving columns.
  - Zero-width-free, synonym-free, token-invariant whitespace forensic text watermark
    (`U+0020` vs `U+00A0` preserving exact `.split()` token sequence and zero ZWSP/ZWNJ).
  - Backward-compatible legacy v1 `±0.001` `hba1c` fallback detection for pre-existing
    `demo_pack` artifacts (tagged `scheme="v1_legacy_hba1c_milli"`).
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import math
import re
from typing import Any

# Clinically negligible, format-preserving quantization steps across multiple biomarkers
DEFAULT_WATERMARK_COLUMNS: dict[str, dict[str, Any]] = {
    "platelets": {"unit": 1.0, "decimals": 0, "is_int": True, "max_delta": 1.0},
    "systolic_bp": {"unit": 1.0, "decimals": 0, "is_int": True, "max_delta": 1.0},
    "creatinine": {"unit": 0.01, "decimals": 2, "is_int": False, "max_delta": 0.01},
    "hba1c": {"unit": 0.01, "decimals": 2, "is_int": False, "max_delta": 0.01},
}

_TARDOS_CUTOFF = 0.15
_ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060")
_WHITESPACE_NORMALIZATION_NOTE = (
    "U+00A0/U+0020 token-invariant text watermark is wiped by aggressive whitespace collapsing "
    "(re.sub(r'\\s+', ' ', ...))"
)


def _hmac_u32(secret_key: bytes, msg: str) -> int:
    digest = hmac.new(secret_key, msg.encode("utf-8"), hashlib.sha256).digest()
    return int.from_bytes(digest[:4], "big")


def _tardos_bias_p(secret_key: bytes, field: str, row_psn: str) -> float:
    """Deterministic arcsine Tardos bias p_j in [t, 1-t] keyed by (field, psn)."""
    u = _hmac_u32(secret_key, f"OW-TARDOS-P-v2|{field}|{row_psn}") / float(1 << 32)
    # Arcsine distribution p = sin^2(pi/2 * u), clamped to [cutoff, 1 - cutoff]
    p = math.sin(0.5 * math.pi * u) ** 2
    return max(_TARDOS_CUTOFF, min(1.0 - _TARDOS_CUTOFF, p))


def _tardos_codeword_bit(secret_key: bytes, recipient_id: str, field: str, row_psn: str, p: float) -> int:
    """Deterministic Bernoulli(p) recipient codeword bit unique to (recipient_id, field, psn)."""
    u = _hmac_u32(secret_key, f"OW-TARDOS-BIT-v2|{recipient_id}|{field}|{row_psn}") / float(1 << 32)
    return 1 if u < p else 0


def _qim_dither_bit(secret_key: bytes, field: str, row_psn: str) -> int:
    """Keyed QIM parity dither in {0, 1} eliminating half-to-even rounding bias on collusion."""
    d = hmac.new(
        secret_key,
        f"OW-QIM-DITHER-v2|{field}|{row_psn}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return d[0] & 1


def _tardos_symmetric_score(obs_bit: int, cand_bit: int, p: float) -> float:
    """Symmetric Tardos accusation score with exact E=0 and Var=1 under H0."""
    if cand_bit == 1:
        mag = math.sqrt((1.0 - p) / p)
        return mag if obs_bit == 1 else -mag
    mag = math.sqrt(p / (1.0 - p))
    return mag if obs_bit == 0 else -mag


def _row_watermark_bit(secret_key: bytes, recipient_id: str, row_psn: str) -> int:
    """Legacy v1 deterministic pseudorandom bit in {0, 1} unique to (recipient_id, row_psn)."""
    d = hmac.new(
        secret_key,
        f"OW-WM-v1|{recipient_id}|{row_psn}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return d[0] & 1


def _column_spec(field: str) -> dict[str, Any]:
    if field in DEFAULT_WATERMARK_COLUMNS:
        return DEFAULT_WATERMARK_COLUMNS[field]
    return {"unit": 0.01, "decimals": 2, "is_int": False, "max_delta": 0.01}


def _resolve_target_columns(
    records: list[dict[str, Any]],
    numeric_field: str,
    numeric_fields: list[str] | None,
) -> list[str]:
    if numeric_fields is not None:
        return list(dict.fromkeys(numeric_fields))
    present_keys: set[str] = set()
    for rec in records[:200]:
        if isinstance(rec, dict):
            present_keys.update(rec.keys())
    cols: list[str] = []
    for col in DEFAULT_WATERMARK_COLUMNS:
        if col in present_keys:
            cols.append(col)
    if numeric_field and numeric_field in present_keys and numeric_field not in cols:
        cols.append(numeric_field)
    if not cols and numeric_field:
        cols.append(numeric_field)
    return cols


def _detect_rounding_stripped(
    records: list[dict[str, Any]],
    field: str,
    spec: dict[str, Any],
) -> tuple[bool, int, int, float]:
    """Detect whether a decimal biomarker's watermark digit was wiped by rounding (e.g. round(hba1c, 1))."""
    decimals = int(spec["decimals"])
    unit = float(spec["unit"])
    total = 0
    stripped_hits = 0
    coarse_scale = 1.0 / (unit * 10.0) if decimals >= 1 else 0.0
    for rec in records:
        val = rec.get(field)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        total += 1
        if decimals >= 2:
            scaled_coarse = fval * coarse_scale
            if abs(scaled_coarse - round(scaled_coarse)) < 1e-7:
                stripped_hits += 1
    frac = (stripped_hits / float(total)) if (decimals >= 2 and total > 0) else 0.0
    if decimals >= 2 and total >= 10 and frac >= 0.95:
        return True, total, stripped_hits, frac
    return False, total, stripped_hits, frac


def _has_legacy_v1_milli_precision(records: list[dict[str, Any]], field: str) -> bool:
    """Return True if a substantial fraction of rows carry 3rd-decimal (±0.001) precision."""
    total = 0
    milli_hits = 0
    for rec in records:
        val = rec.get(field)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        total += 1
        scaled = fval * 100.0
        if abs(scaled - round(scaled)) > 1e-6:
            milli_hits += 1
    return total >= 10 and (milli_hits / float(total)) >= 0.25


def _permute_row_headers(
    rec: dict[str, Any],
    recipient_id: str,
    secret_key: bytes,
    psn_field: str,
) -> dict[str, Any]:
    """Deterministically permute non-PSN dict key order as an orthogonal rounding-proof watermark."""
    keys = list(rec.keys())
    if len(keys) <= 2:
        return rec
    head = [psn_field] if psn_field in rec else []
    rest = [k for k in keys if k != psn_field]
    rest.sort(key=lambda k: _hmac_u32(secret_key, f"OW-HDR-v2|{recipient_id}|{k}"))
    ordered = {k: rec[k] for k in head + rest}
    return ordered


def embed_recipient_watermark(
    records: list[dict[str, Any]],
    recipient_id: str,
    secret_key: bytes,
    *,
    numeric_field: str = "hba1c",
    numeric_fields: list[str] | None = None,
    psn_field: str = "psn",
    watermark_headers: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Embed multi-column QIM + Tardos collusion-resistant watermark into clinical dataset rows.

    Preserves exact backward compatibility with existing callers while eliminating fragile
    3rd-decimal `±0.001` single-column marks. Quantizes at clinically negligible,
    format-preserving steps (`platelets` ±1, `systolic_bp` ±1, `creatinine` ±0.01,
    `hba1c` ±0.01).
    """
    out = copy.deepcopy(records)
    target_cols = _resolve_target_columns(out, numeric_field, numeric_fields)
    col_counts: dict[str, int] = {col: 0 for col in target_cols}
    rows_watermarked = 0
    total_bits = 0

    for idx, rec in enumerate(out):
        if not isinstance(rec, dict):
            continue
        psn = str(rec.get(psn_field) or "")
        if not psn:
            continue
        row_touched = False
        for col in target_cols:
            val = rec.get(col)
            if val is None or isinstance(val, bool):
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fval):
                continue
            spec = _column_spec(col)
            unit = float(spec["unit"])
            decimals = int(spec["decimals"])
            p = _tardos_bias_p(secret_key, col, psn)
            target_bit = _tardos_codeword_bit(secret_key, recipient_id, col, psn, p)
            dither = _qim_dither_bit(secret_key, col, psn)
            grid_val = int(round(fval / unit))
            cur_bit = (grid_val ^ dither) & 1
            if cur_bit != target_bit:
                if grid_val <= 0:
                    grid_val += 1
                else:
                    # Symmetric direction keyed by psn/col avoids drifting population mean
                    step_dir = 1 if ((_hmac_u32(secret_key, f"OW-DIR-v2|{col}|{psn}") & 1) == 1) else -1
                    grid_val += step_dir
            new_val = grid_val * unit
            if spec["is_int"] and isinstance(val, int):
                rec[col] = int(grid_val)
            elif decimals == 0:
                rec[col] = int(grid_val)
            else:
                rec[col] = round(new_val, decimals)
            col_counts[col] += 1
            total_bits += 1
            row_touched = True
        if row_touched:
            rows_watermarked += 1
        if watermark_headers:
            out[idx] = _permute_row_headers(rec, recipient_id, secret_key, psn_field)

    max_pert = max((float(_column_spec(c)["max_delta"]) for c in target_cols), default=0.01)
    wm_digest = hmac.new(
        secret_key,
        f"WM-CERT-v2|{recipient_id}|{rows_watermarked}|{total_bits}|{','.join(sorted(target_cols))}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]
    return out, {
        "scheme": "v2_multicolumn_qim_tardos",
        "recipient_id": recipient_id,
        "rows_watermarked": rows_watermarked,
        "bits_embedded": total_bits,
        "numeric_field": numeric_field,
        "columns_watermarked": list(target_cols),
        "column_row_counts": col_counts,
        "header_order_watermarked": bool(watermark_headers),
        "max_clinical_perturbation": max_pert,
        "column_max_perturbations": {c: float(_column_spec(c)["max_delta"]) for c in target_cols},
        "watermark_fingerprint": wm_digest,
    }


def _trace_legacy_v1(
    leaked_records: list[dict[str, Any]],
    candidate_recipients: list[str],
    secret_key: bytes,
    *,
    numeric_field: str = "hba1c",
    psn_field: str = "psn",
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """Legacy v1 `±0.001` single-column parity detector for pre-existing demo_pack CSVs."""
    scores: list[dict[str, Any]] = []
    for rid in candidate_recipients:
        matches = 0
        total = 0
        for rec in leaked_records:
            psn = str(rec.get(psn_field) or "")
            val = rec.get(numeric_field)
            if not psn or val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fval):
                continue
            obs_bit = int(round(fval * 1000.0)) & 1
            exp_bit = _row_watermark_bit(secret_key, rid, psn)
            total += 1
            if obs_bit == exp_bit:
                matches += 1
        if total == 0:
            z_score = 0.0
            match_rate = 0.0
            p_val = 1.0
        else:
            match_rate = matches / float(total)
            z_score = (matches - 0.5 * total) / max(1e-9, math.sqrt(0.25 * total))
            p_val = 0.5 * math.erfc(z_score / math.sqrt(2.0))
        scores.append(
            {
                "recipient_id": rid,
                "rows_checked": total,
                "bits_checked": total,
                "bit_matches": matches,
                "match_rate": round(match_rate, 4),
                "z_score": round(z_score, 3),
                "p_value": float(f"{p_val:.3e}"),
            }
        )

    scores.sort(key=lambda x: x["z_score"], reverse=True)
    top = scores[0] if scores else None
    suspected = [s["recipient_id"] for s in scores if s["z_score"] >= z_threshold]
    traitor = top["recipient_id"] if (top and top["z_score"] >= z_threshold) else None
    return {
        "scheme": "v1_legacy_hba1c_milli",
        "leaked_rows_analyzed": len(leaked_records),
        "candidates_tested": len(candidate_recipients),
        "traitor_identified": traitor,
        "suspected_colluders": suspected,
        "collusion_detected": len(suspected) >= 2,
        "confidence_z_score": top["z_score"] if top else 0.0,
        "p_value": top["p_value"] if top else 1.0,
        "trace_confirmed": traitor is not None,
        "columns_analyzed": [numeric_field],
        "rounding_stripped": [],
        "per_column_survival": {
            numeric_field: {
                "rows_present": top["rows_checked"] if top else 0,
                "rounding_stripped": False,
                "usable": bool(top and top["rows_checked"] > 0),
                "top_match_rate": top["match_rate"] if top else 0.0,
                "survival_rate": top["match_rate"] if top else 0.0,
            }
        },
        "candidate_scores": scores,
    }


def trace_leaked_dataset(
    leaked_records: list[dict[str, Any]],
    candidate_recipients: list[str],
    secret_key: bytes,
    *,
    numeric_field: str = "hba1c",
    numeric_fields: list[str] | None = None,
    psn_field: str = "psn",
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """Identify leaking recipient(s) / colluders from a shuffled, subsampled, rounded, or
    2-recipient-colluded leaked clinical dataset using multi-column QIM + Tardos scoring.
    """
    target_cols = _resolve_target_columns(leaked_records, numeric_field, numeric_fields)
    rounding_stripped_cols: list[str] = []
    usable_cols: list[str] = []
    col_present_counts: dict[str, int] = {}
    col_round_fracs: dict[str, float] = {}

    for col in target_cols:
        spec = _column_spec(col)
        stripped, present, _, round_frac = _detect_rounding_stripped(leaked_records, col, spec)
        col_present_counts[col] = present
        col_round_fracs[col] = round_frac
        if stripped:
            rounding_stripped_cols.append(col)
        elif present > 0:
            usable_cols.append(col)

    scores: list[dict[str, Any]] = []
    per_cand_col_stats: dict[str, dict[str, dict[str, Any]]] = {}

    for rid in candidate_recipients:
        tardos_sum = 0.0
        bits_checked = 0
        bit_matches = 0
        rows_touched: set[str] = set()
        col_stats: dict[str, dict[str, Any]] = {}

        for col in usable_cols:
            spec = _column_spec(col)
            unit = float(spec["unit"])
            c_total = 0
            c_matches = 0
            c_tardos = 0.0
            for rec in leaked_records:
                psn = str(rec.get(psn_field) or "")
                val = rec.get(col)
                if not psn or val is None or isinstance(val, bool):
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fval):
                    continue
                p = _tardos_bias_p(secret_key, col, psn)
                dither = _qim_dither_bit(secret_key, col, psn)
                grid_val = int(round(fval / unit))
                obs_bit = (grid_val ^ dither) & 1
                exp_bit = _tardos_codeword_bit(secret_key, rid, col, psn, p)
                c_total += 1
                bits_checked += 1
                rows_touched.add(psn)
                sc = _tardos_symmetric_score(obs_bit, exp_bit, p)
                c_tardos += sc
                tardos_sum += sc
                if obs_bit == exp_bit:
                    c_matches += 1
                    bit_matches += 1
            c_rate = (c_matches / float(c_total)) if c_total > 0 else 0.0
            c_z = (c_tardos / math.sqrt(float(c_total))) if c_total > 0 else 0.0
            col_stats[col] = {
                "rows_checked": c_total,
                "bit_matches": c_matches,
                "match_rate": round(c_rate, 4),
                "z_score": round(c_z, 3),
            }

        if bits_checked == 0:
            z_score = 0.0
            match_rate = 0.0
            p_val = 1.0
        else:
            match_rate = bit_matches / float(bits_checked)
            z_score = tardos_sum / math.sqrt(float(bits_checked))
            p_val = 0.5 * math.erfc(z_score / math.sqrt(2.0))

        per_cand_col_stats[rid] = col_stats
        scores.append(
            {
                "recipient_id": rid,
                "rows_checked": len(rows_touched),
                "bits_checked": bits_checked,
                "bit_matches": bit_matches,
                "match_rate": round(match_rate, 4),
                "tardos_score_sum": round(tardos_sum, 4),
                "z_score": round(z_score, 3),
                "p_value": float(f"{p_val:.3e}"),
            }
        )

    scores.sort(key=lambda x: x["z_score"], reverse=True)
    top = scores[0] if scores else None
    suspected = [s["recipient_id"] for s in scores if s["z_score"] >= z_threshold]
    traitor = top["recipient_id"] if (top and top["z_score"] >= z_threshold) else None

    # Backward-compatible fallback for pre-existing legacy v1 ±0.001 hba1c demo_pack CSVs
    if traitor is None and _has_legacy_v1_milli_precision(leaked_records, numeric_field):
        legacy = _trace_legacy_v1(
            leaked_records,
            candidate_recipients,
            secret_key,
            numeric_field=numeric_field,
            psn_field=psn_field,
            z_threshold=z_threshold,
        )
        if legacy["trace_confirmed"]:
            return legacy

    # Check header-order permutation watermark telemetry (when rows preserve dict key order)
    header_order_matches: dict[str, int] = {}
    header_rows_checked = 0
    header_non_psn_len = 0
    if candidate_recipients and leaked_records:
        for rec in leaked_records:
            if not isinstance(rec, dict):
                continue
            rest_keys = [k for k in rec.keys() if k != psn_field]
            if len(rest_keys) < 3:
                continue
            header_rows_checked += 1
            header_non_psn_len = max(header_non_psn_len, len(rest_keys))
            for rid in candidate_recipients:
                expected_order = sorted(
                    rest_keys, key=lambda k: _hmac_u32(secret_key, f"OW-HDR-v2|{rid}|{k}")
                )
                if rest_keys == expected_order:
                    header_order_matches[rid] = header_order_matches.get(rid, 0) + 1
    header_order_traitor: str | None = None
    if header_rows_checked >= 5 and header_non_psn_len >= 3 and header_order_matches:
        best_hdr_rid, best_hdr_cnt = max(header_order_matches.items(), key=lambda kv: kv[1])
        ties = sum(1 for v in header_order_matches.values() if v == best_hdr_cnt)
        # Only attribute header watermark if match rate >= 0.8 and unique winner (4! = 24, 5! = 120)
        if ties == 1 and (best_hdr_cnt / float(header_rows_checked)) >= 0.8:
            header_order_traitor = best_hdr_rid

    # If all numeric columns were stripped/unusable but header-order permutation survived cleanly
    if traitor is None and not usable_cols and header_order_traitor is not None:
        traitor = header_order_traitor
        suspected = [header_order_traitor]

    top_rid = top["recipient_id"] if top else None
    per_column_survival: dict[str, dict[str, Any]] = {}
    for col in target_cols:
        is_stripped = col in rounding_stripped_cols
        r_frac = col_round_fracs.get(col, 0.0)
        partial_round = (not is_stripped) and col_present_counts.get(col, 0) >= 10 and r_frac >= 0.45
        top_cstats = per_cand_col_stats.get(top_rid, {}).get(col) if top_rid else None
        per_column_survival[col] = {
            "rows_present": col_present_counts.get(col, 0),
            "rounding_stripped": is_stripped,
            "rounding_fraction": round(r_frac, 4),
            "partial_rounding_detected": partial_round,
            "usable": not is_stripped and col_present_counts.get(col, 0) > 0,
            "top_match_rate": top_cstats["match_rate"] if top_cstats else 0.0,
            "top_z_score": top_cstats["z_score"] if top_cstats else 0.0,
            "survival_rate": 0.0 if is_stripped else (top_cstats["match_rate"] if top_cstats else 0.0),
        }

    return {
        "scheme": "v2_multicolumn_qim_tardos",
        "leaked_rows_analyzed": len(leaked_records),
        "candidates_tested": len(candidate_recipients),
        "traitor_identified": traitor,
        "suspected_colluders": suspected,
        "collusion_detected": len(suspected) >= 2,
        "confidence_z_score": top["z_score"] if top else 0.0,
        "p_value": top["p_value"] if top else 1.0,
        "trace_confirmed": traitor is not None,
        "header_order_traitor": header_order_traitor,
        "header_order_matches": header_order_matches,
        "columns_analyzed": list(target_cols),
        "columns_used": list(usable_cols),
        "rounding_stripped": rounding_stripped_cols,
        "per_column_survival": per_column_survival,
        "candidate_scores": scores,
    }


def detect_watermark(
    leaked_records: list[dict[str, Any]],
    candidate_recipients: list[str],
    secret_key: bytes,
    **kwargs: Any,
) -> dict[str, Any]:
    """Alias for `trace_leaked_dataset` supporting multi-column QIM + collusion detection."""
    return trace_leaked_dataset(leaked_records, candidate_recipients, secret_key, **kwargs)


def trace_traitor(
    leaked_records: list[dict[str, Any]],
    candidate_recipients: list[str],
    secret_key: bytes,
    **kwargs: Any,
) -> dict[str, Any]:
    """Alias for `trace_leaked_dataset` returning traitor & suspected colluders."""
    return trace_leaked_dataset(leaked_records, candidate_recipients, secret_key, **kwargs)


# ---------------------------------------------------------------------------
# Zero-Width-Free, Synonym-Free, Token-Invariant Text Forensic Watermark
# ---------------------------------------------------------------------------

def _text_gap_bias_and_bit(
    secret_key: bytes,
    recipient_id: str,
    pair_occurrence: int,
    token_pair: str,
) -> tuple[float, int]:
    """Position-independent Tardos gap keying using (prev_word|next_word, pair_occurrence).

    Survives leading/trailing excerpt trimming because deleting sentences before the excerpt
    does not shift unrelated word-pair hashes.
    """
    pos_key = f"TXT-{hashlib.sha256(token_pair.encode('utf-8')).hexdigest()[:12]}-{pair_occurrence}"
    p = _tardos_bias_p(secret_key, "text_ws", pos_key)
    bit = _tardos_codeword_bit(secret_key, recipient_id, "text_ws", pos_key, p)
    return p, bit


def embed_text_forensic_watermark(
    text: str,
    recipient_id: str,
    secret_key: bytes,
) -> tuple[str, dict[str, Any]]:
    """Embed a zero-width-free, synonym-free, token-invariant whitespace forensic watermark.

    Modulates single-space gaps between tokens between ASCII space (`U+0020`, bit=0) and
    non-breaking space (`U+00A0`, bit=1) using a Tardos-weighted recipient codeword.
    - ZERO zero-width characters (`\\u200b`, `\\u200c`, `\\u200d`, `\\ufeff`).
    - ZERO word/synonym alterations (clinical terminology 100% preserved).
    - `watermarked.split() == original.split()` is strictly guaranteed!
    """
    if not text:
        return "", {
            "scheme": "v2_token_invariant_whitespace_tardos",
            "recipient_id": recipient_id,
            "gaps_watermarked": 0,
            "zero_width_chars_used": False,
            "token_invariant": True,
            "whitespace_normalization_risk": True,
            "whitespace_normalization_note": _WHITESPACE_NORMALIZATION_NOTE,
        }

    # Split preserving exact whitespace delimiters; modulate only single ASCII/NBSP spaces
    parts = re.split(r"([ \u00a0])", text)
    tokens_before = text.split()
    out_parts: list[str] = []
    pair_counts: dict[str, int] = {}
    prev_word = ""
    embedded = 0

    for i, part in enumerate(parts):
        if part in (" ", "\u00a0"):
            next_word = parts[i + 1].split()[0] if (i + 1 < len(parts) and parts[i + 1].split()) else ""
            if prev_word and next_word:
                pair_key = f"{prev_word}|{next_word}"
                occ = pair_counts.get(pair_key, 0)
                pair_counts[pair_key] = occ + 1
                _, bit = _text_gap_bias_and_bit(secret_key, recipient_id, occ, pair_key)
                out_parts.append("\u00a0" if bit == 1 else " ")
                embedded += 1
            else:
                out_parts.append(part)
        else:
            out_parts.append(part)
            ws = part.split()
            if ws:
                prev_word = ws[-1]

    wm_text = "".join(out_parts)
    has_zw = any(ch in wm_text for ch in _ZERO_WIDTH_CHARS)
    return wm_text, {
        "scheme": "v2_token_invariant_whitespace_tardos",
        "recipient_id": recipient_id,
        "gaps_watermarked": embedded,
        "zero_width_chars_used": has_zw,
        "token_invariant": wm_text.split() == tokens_before,
        "whitespace_normalization_risk": True,
        "whitespace_normalization_note": _WHITESPACE_NORMALIZATION_NOTE,
        "watermark_fingerprint": hmac.new(
            secret_key,
            f"WM-TEXT-v2|{recipient_id}|{embedded}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:24],
    }


def trace_text_forensic_watermark(
    leaked_text: str,
    candidate_recipients: list[str],
    secret_key: bytes,
    *,
    z_threshold: float = 2.5,
) -> dict[str, Any]:
    """Trace recipient(s) from a text document watermarked with `embed_text_forensic_watermark`."""
    parts = re.split(r"([ \u00a0])", leaked_text or "")
    observations: list[tuple[int, str, int]] = []
    pair_counts: dict[str, int] = {}
    prev_word = ""
    for i, part in enumerate(parts):
        if part in (" ", "\u00a0"):
            next_word = parts[i + 1].split()[0] if (i + 1 < len(parts) and parts[i + 1].split()) else ""
            if prev_word and next_word:
                pair_key = f"{prev_word}|{next_word}"
                occ = pair_counts.get(pair_key, 0)
                pair_counts[pair_key] = occ + 1
                obs_bit = 1 if part == "\u00a0" else 0
                observations.append((occ, pair_key, obs_bit))
        else:
            ws = part.split()
            if ws:
                prev_word = ws[-1]

    scores: list[dict[str, Any]] = []
    for rid in candidate_recipients:
        tardos_sum = 0.0
        matches = 0
        total = len(observations)
        for gidx, pair, obs_bit in observations:
            p, exp_bit = _text_gap_bias_and_bit(secret_key, rid, gidx, pair)
            tardos_sum += _tardos_symmetric_score(obs_bit, exp_bit, p)
            if obs_bit == exp_bit:
                matches += 1
        z_score = (tardos_sum / math.sqrt(float(total))) if total > 0 else 0.0
        match_rate = (matches / float(total)) if total > 0 else 0.0
        p_val = 0.5 * math.erfc(z_score / math.sqrt(2.0)) if total > 0 else 1.0
        scores.append(
            {
                "recipient_id": rid,
                "gaps_checked": total,
                "bit_matches": matches,
                "match_rate": round(match_rate, 4),
                "z_score": round(z_score, 3),
                "p_value": float(f"{p_val:.3e}"),
            }
        )

    scores.sort(key=lambda x: x["z_score"], reverse=True)
    top = scores[0] if scores else None
    suspected = [s["recipient_id"] for s in scores if s["z_score"] >= z_threshold]
    traitor = top["recipient_id"] if (top and top["z_score"] >= z_threshold) else None
    return {
        "scheme": "v2_token_invariant_whitespace_tardos",
        "gaps_analyzed": len(observations),
        "candidates_tested": len(candidate_recipients),
        "traitor_identified": traitor,
        "suspected_colluders": suspected,
        "collusion_detected": len(suspected) >= 2,
        "confidence_z_score": top["z_score"] if top else 0.0,
        "p_value": top["p_value"] if top else 1.0,
        "trace_confirmed": traitor is not None,
        "whitespace_normalization_risk": True,
        "whitespace_normalization_note": _WHITESPACE_NORMALIZATION_NOTE,
        "candidate_scores": scores,
    }
