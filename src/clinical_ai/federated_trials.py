"""Zero-PII Federated Clinical Trial Matching (Layer 3 — Pillar #1, F48).

Evaluates trial inclusion/exclusion criteria locally inside each hospital enclave over
sanitized clinical summaries, emitting only DP-noised eligible counts, DP-noised cohort
size bands (`0`, `1-9`, `10-49`, `50+`), and optional Prio3 VDAF secure-sum totals with
zero patient rows or identifiers leaving any site.

Security & Privacy Guarantees:
  - Hierarchical ICD-10 prefix matching (e.g., query "E11" matches "E11.9", "E11.65", "E11*").
  - Explicit pediatric `<18` band handling linked to DPDP Act 2023 Section 9 / Rules 2025
    Rule 10 & Rule 12 (`src.security.pediatric_gate.evaluate_pediatric_gate`).
  - Mandatory `EpsilonBank` privacy budget debit (fails closed when budget is exhausted or
    when `require_registered_cohort=True` and cohort is unregistered / bank omitted).
  - Optional 2-aggregator Prio3 VDAF SNIP-verified secure-sum cross-site total.
"""
from __future__ import annotations

import math
import re
import secrets
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.privacy_engine.formal_privacy import EpsilonBank

_AGE_RANGE_RE = re.compile(r"^(\d{1,3})\s*(?:[-–—]|to)\s*(\d{1,3})$", re.IGNORECASE)
_AGE_LT_RE = re.compile(r"^(<=?)\s*(\d{1,3})$")
_AGE_PLUS_RE = re.compile(r"^(\d{1,3})\s*\+$")
_EXEMPT_PEDIATRIC_PURPOSES = frozenset({"clinical_care", "emergency"})


def _cohort_size_band(dp_size: int) -> str:
    if dp_size <= 0:
        return "0"
    if dp_size <= 9:
        return "1-9"
    if dp_size <= 49:
        return "10-49"
    return "50+"


def _parse_age_bounds(age_band: str) -> tuple[int, int] | None:
    s = str(age_band or "").strip()
    if not s:
        return None
    m_lt = _AGE_LT_RE.match(s)
    if m_lt:
        bound = int(m_lt.group(2))
        hi = bound - 1 if m_lt.group(1) == "<" else bound
        return (0, max(0, hi))
    m_plus = _AGE_PLUS_RE.match(s)
    if m_plus:
        return (int(m_plus.group(1)), 120)
    m_range = _AGE_RANGE_RE.match(s)
    if m_range:
        lo, hi = int(m_range.group(1)), int(m_range.group(2))
        return (min(lo, hi), max(lo, hi))
    if s.isdigit():
        v = int(s)
        return (v, v)
    try:
        vf = float(s)
        if math.isfinite(vf) and 0.0 <= vf <= 125.0:
            vi = int(math.floor(vf))
            return (vi, vi)
    except ValueError:
        pass
    return None


def _age_band_overlaps(age_band: str, min_age: int, max_age: int) -> bool:
    bounds = _parse_age_bounds(age_band)
    if bounds is None:
        return False
    lo, hi = bounds
    return hi >= min_age and lo <= max_age


def _icd10_matches(patient_codes: set[str], query_patterns: set[str]) -> bool:
    """Exact or hierarchical ICD-10 prefix match (e.g., 'E11' -> 'E11.9'/'E110', 'E11.6' -> 'E11.65')."""
    for q in query_patterns:
        q_raw = q.strip().upper()
        if not q_raw:
            continue
        is_wild = q_raw.endswith("*")
        q_norm = q_raw.rstrip("*").rstrip(".")
        if not q_norm:
            continue
        for c in patient_codes:
            c_norm = c.strip().upper()
            if not c_norm:
                continue
            if c_norm == q_norm:
                return True
            if is_wild and c_norm.startswith(q_norm):
                return True
            if "." in q_norm:
                # Hierarchical subcategory match (e.g., "E11.6" matches "E11.65", "E11.649")
                if c_norm.startswith(q_norm) and len(c_norm) > len(q_norm):
                    return True
            else:
                if c_norm.startswith(q_norm + "."):
                    return True
                if "." not in c_norm and c_norm.startswith(q_norm) and len(c_norm) > len(q_norm):
                    return True
    return False


def _age_from_dob(dob_val: Any) -> int | None:
    if not dob_val:
        return None
    try:
        import datetime as dt

        dob = dt.date.fromisoformat(str(dob_val).strip()[:10])
        today = dt.date.today()
        return max(0, today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day)))
    except ValueError:
        return None


def _extract_patient_icd10_codes(rec: dict[str, Any]) -> set[str]:
    raw = rec.get("icd10_codes")
    if isinstance(raw, (list, tuple, set)):
        return {str(c).strip().upper() for c in raw if str(c).strip()}
    single = str(rec.get("icd10") or "").strip().upper()
    return {single} if single else set()


def match_federated_clinical_trial(
    hospital_cohorts: dict[str, list[dict[str, Any]]],
    criteria: dict[str, Any],
    *,
    dp_epsilon: float = 1.0,
    min_cell_k: int = 3,
    seed: int | None = None,
    epsilon_bank: "EpsilonBank | None" = None,
    cohort_id: str | None = None,
    researcher_id: str = "federated_trial_coordinator",
    require_registered_cohort: bool = False,
    use_prio3_secure_sum: bool = False,
    prio3_bits_per_bucket: int = 12,
    pediatric_purpose: str = "research",
    pediatric_signing_key: bytes | None = None,
    emit_exact_dp_count: bool = True,
) -> dict[str, Any]:
    """Run zero-PII federated clinical trial eligibility matching across multiple hospitals.

    Enforces:
      - Hierarchical ICD-10 prefix matching on inclusion and exclusion criteria.
      - Pediatric (`<18`) DPDP Section 9 / Rule 10 & Rule 12 consent/exemption gating.
      - Mandatory `EpsilonBank` budget debit before emitting any counts.
      - DP-noised cohort size bands (`0`, `1-9`, `10-49`, `50+`) and optional exact DP count.
      - Optional Prio3 VDAF 2-aggregator SNIP-verified secure-sum aggregate total.
    """
    import numpy as np
    from src.privacy_engine.formal_privacy import EpsilonBank as _EpsilonBank
    from src.security.pediatric_gate import evaluate_pediatric_gate

    if (
        isinstance(dp_epsilon, bool)
        or not (isinstance(dp_epsilon, (int, float)) and math.isfinite(dp_epsilon) and dp_epsilon > 0.0)
    ):
        raise ValueError("dp_epsilon must be finite and strictly positive.")
    if isinstance(min_cell_k, bool) or not isinstance(min_cell_k, int) or min_cell_k < 0:
        raise ValueError("min_cell_k must be a non-negative integer.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("seed must be an integer or None.")
    if isinstance(prio3_bits_per_bucket, bool) or not (1 <= int(prio3_bits_per_bucket) <= 20):
        raise ValueError("prio3_bits_per_bucket must be an integer in [1, 20].")

    eps_f = float(dp_epsilon)
    trial_id = str(criteria.get("trial_id") or "CTRI-2026-IND-001")
    eff_cohort_id = str(cohort_id or f"trial:{trial_id}")
    eff_purpose = str(criteria.get("purpose") or pediatric_purpose or "research").strip().lower()
    min_age = int(criteria.get("min_age", 18))
    max_age = int(criteria.get("max_age", 85))
    if min_age > max_age:
        raise ValueError(f"min_age ({min_age}) must be <= max_age ({max_age}).")

    # Mandatory EpsilonBank budget debit BEFORE evaluating or emitting any noisy counts
    persistent_bank = epsilon_bank is not None
    if epsilon_bank is None:
        if require_registered_cohort:
            raise ValueError("epsilon_bank is required when require_registered_cohort=True.")
        bank = _EpsilonBank(":memory:")
        bank.register_cohort(eff_cohort_id, epsilon_ceiling=max(3.0, eps_f + 1.0))
    else:
        bank = epsilon_bank

    try:
        if persistent_bank and require_registered_cohort:
            bal_check = bank.get_balance(eff_cohort_id)
            if not bal_check.get("exists"):
                raise ValueError(f"Cohort '{eff_cohort_id}' is not registered in EpsilonBank.")

        query_desc = (
            f"federated_trial:{trial_id}|sites={len(hospital_cohorts)}|eps={eps_f:.4f}|"
            f"min_age={min_age}|max_age={max_age}"
        )
        debit_info = bank.debit(
            cohort_id=eff_cohort_id,
            researcher_id=researcher_id,
            query_description=query_desc,
            eps_cost=eps_f,
            delta_cost=0.0,
        )
    finally:
        if not persistent_bank:
            bank.close()

    inc_icd = {str(c).strip().upper() for c in (criteria.get("inclusion_icd10") or []) if str(c).strip()}
    exc_icd = {str(c).strip().upper() for c in (criteria.get("exclusion_icd10") or []) if str(c).strip()}
    criteria_includes_minors = min_age < 18
    min_hba1c = criteria.get("min_hba1c")
    max_creatinine = criteria.get("max_creatinine")

    # Strict sequential epsilon split inside each disjoint site (parallel composition across sites)
    if criteria_includes_minors:
        eps_elig = 0.55 * eps_f
        eps_size = 0.20 * eps_f
        eps_ped = 0.25 * eps_f
    else:
        eps_elig = 0.75 * eps_f
        eps_size = 0.25 * eps_f
        eps_ped = 0.0

    rng = np.random.default_rng(seed if seed is not None else secrets.randbits(128))
    site_results: list[dict[str, Any]] = []
    site_reported_counts: list[tuple[str, int]] = []
    total_dp_eligible = 0
    total_dp_ped_allowed = 0
    total_dp_ped_blocked = 0
    ped_signing_key = pediatric_signing_key or b""

    for site_name, patients in hospital_cohorts.items():
        local_eligible = 0
        local_ped_allowed = 0
        local_ped_blocked = 0
        for rec in patients:
            codes = _extract_patient_icd10_codes(rec)
            if inc_icd and not _icd10_matches(codes, inc_icd):
                continue
            if exc_icd and _icd10_matches(codes, exc_icd):
                continue
            if rec.get("age_band") is not None:
                age_repr = str(rec.get("age_band"))
            elif rec.get("age") is not None:
                age_repr = str(rec.get("age"))
            else:
                dob_age = _age_from_dob(rec.get("dob"))
                age_repr = str(dob_age) if dob_age is not None else ""
            if not _age_band_overlaps(age_repr, min_age, max_age):
                continue
            if min_hba1c is not None:
                raw_hba = rec.get("hba1c")
                if raw_hba is None:
                    continue
                try:
                    if float(raw_hba) < float(min_hba1c):
                        continue
                except (TypeError, ValueError):
                    continue
            if max_creatinine is not None:
                raw_cr = rec.get("creatinine")
                if raw_cr is None:
                    continue
                try:
                    if float(raw_cr) > float(max_creatinine):
                        continue
                except (TypeError, ValueError):
                    continue

            # Explicit DPDP Section 9 / Rules 2025 Rule 10 & Rule 12 pediatric check
            bounds = _parse_age_bounds(age_repr)
            is_minor_candidate = bool(bounds is not None and bounds[0] < 18)
            if is_minor_candidate:
                child_psn = str(rec.get("psn") or rec.get("child_psn") or f"{site_name}:anon")
                token = rec.get("parental_consent_token")
                ped_res = evaluate_pediatric_gate(
                    age=rec.get("age"),
                    dob_iso=rec.get("dob"),
                    age_band=rec.get("age_band") or (age_repr if not age_repr.isdigit() else None),
                    purpose=eff_purpose,
                    parental_consent_token=token,
                    signing_key=ped_signing_key,
                    child_psn=child_psn,
                )
                if not ped_res["allowed"]:
                    local_ped_blocked += 1
                    continue
                if ped_res.get("is_minor"):
                    local_ped_allowed += 1

            local_eligible += 1

        # Calibrated Laplace DP noise (sensitivity = 1) for eligible count & cohort size band
        dp_size = max(0, int(round(len(patients) + float(rng.laplace(0.0, 1.0 / eps_size)))))
        size_band = _cohort_size_band(dp_size)

        noise = float(rng.laplace(0.0, 1.0 / eps_elig))
        dp_count = max(0, int(round(local_eligible + noise)))
        suppressed = dp_count < min_cell_k
        reported_count = 0 if suppressed else dp_count
        total_dp_eligible += reported_count
        site_reported_counts.append((site_name, reported_count))

        ped_site_meta: dict[str, Any] = {
            "criteria_includes_minors": criteria_includes_minors,
            "purpose": eff_purpose,
            "exemption_applied": bool(criteria_includes_minors and eff_purpose in _EXEMPT_PEDIATRIC_PURPOSES),
            "consent_required": bool(criteria_includes_minors and eff_purpose not in _EXEMPT_PEDIATRIC_PURPOSES),
            "behavioral_tracking_prohibited": bool(criteria_includes_minors),
            "legal_basis": (
                "DPDP Rules 2025 Rule 12 / Fourth Schedule (Healthcare Exemption)"
                if eff_purpose in _EXEMPT_PEDIATRIC_PURPOSES
                else "DPDP Act 2023 Section 9 + Rules 2025 Rule 10 (Verifiable Parental Consent)"
            ),
        }
        if criteria_includes_minors and eps_ped > 0.0:
            dp_pa = max(0, int(round(local_ped_allowed + float(rng.laplace(0.0, 1.0 / eps_ped)))))
            dp_pb = max(0, int(round(local_ped_blocked + float(rng.laplace(0.0, 1.0 / eps_ped)))))
            ped_site_meta["dp_pediatric_allowed_count"] = 0 if dp_pa < min_cell_k else dp_pa
            ped_site_meta["dp_pediatric_blocked_count"] = 0 if dp_pb < min_cell_k else dp_pb
            ped_site_meta["pediatric_gate_enforced"] = True
            total_dp_ped_allowed += ped_site_meta["dp_pediatric_allowed_count"]
            total_dp_ped_blocked += ped_site_meta["dp_pediatric_blocked_count"]

        site_entry: dict[str, Any] = {
            "hospital_site": site_name,
            "cohort_size_band": size_band,
            "cohort_size_band_dp_noised": True,
            "dp_eligible_count": reported_count if emit_exact_dp_count else None,
            "dp_eligible_band": _cohort_size_band(reported_count),
            "small_cell_suppressed": suppressed,
            "pediatric_section9": ped_site_meta,
            "zero_pii_exported": True,
        }
        site_results.append(site_entry)

    prio3_meta: dict[str, Any] = {"enabled": False}
    if use_prio3_secure_sum and site_reported_counts:
        from src.surveillance.prio3_vdaf import prio3_aggregate_submissions, prio3_client_encode

        max_val = (1 << int(prio3_bits_per_bucket)) - 1
        for s_name, cnt in site_reported_counts:
            if int(cnt) > max_val:
                raise ValueError(
                    f"Prio3 bucket overflow for site '{s_name}': count {cnt} exceeds max {max_val} "
                    f"for prio3_bits_per_bucket={prio3_bits_per_bucket}. Increase prio3_bits_per_bucket."
                )
        submissions = [
            prio3_client_encode(
                hospital_id=s_name,
                counts=[max(0, int(cnt))],
                bits_per_bucket=int(prio3_bits_per_bucket),
            )
            for s_name, cnt in site_reported_counts
        ]
        agg = prio3_aggregate_submissions(submissions)
        agg_total = int(agg["aggregate_counts"][0]) if agg.get("aggregate_counts") else 0
        total_dp_eligible = agg_total
        prio3_meta = {
            "enabled": True,
            "protocol": "prio3_vdaf_flp_snip",
            "bits_per_bucket": int(prio3_bits_per_bucket),
            "accepted_hospitals": agg.get("accepted_hospitals", []),
            "rejected_hospitals": agg.get("rejected_hospitals", []),
            "verified": len(agg.get("rejected_hospitals", [])) == 0,
            "aggregate_total": agg_total,
        }

    return {
        "trial_id": trial_id,
        "cohort_id": eff_cohort_id,
        "dp_epsilon": eps_f,
        "epsilon_split": {
            "composition": "parallel_disjoint_sites_sequential_per_site",
            "eps_eligible_count": round(eps_elig, 5),
            "eps_cohort_size_band": round(eps_size, 5),
            "eps_pediatric_section9": round(eps_ped, 5),
        },
        "epsilon_bank_debit": {
            **debit_info,
            "eps_debited": eps_f,
            "persistent_bank_supplied": persistent_bank,
        },
        "min_cell_k": min_cell_k,
        "icd10_matching_mode": "hierarchical_prefix",
        "sites_evaluated": len(site_results),
        "total_dp_eligible_patients": total_dp_eligible,
        "total_dp_eligible_band": _cohort_size_band(total_dp_eligible),
        "pediatric_section9": {
            "criteria_includes_minors": criteria_includes_minors,
            "purpose": eff_purpose,
            "exemption_applied": bool(criteria_includes_minors and eff_purpose in _EXEMPT_PEDIATRIC_PURPOSES),
            "consent_required": bool(criteria_includes_minors and eff_purpose not in _EXEMPT_PEDIATRIC_PURPOSES),
            "behavioral_tracking_prohibited": bool(criteria_includes_minors),
            "legal_basis": (
                "DPDP Rules 2025 Rule 12 / Fourth Schedule (Healthcare Exemption)"
                if eff_purpose in _EXEMPT_PEDIATRIC_PURPOSES
                else "DPDP Act 2023 Section 9 + Rules 2025 Rule 10 (Verifiable Parental Consent)"
            ),
            "dp_pediatric_allowed_total": total_dp_ped_allowed,
            "dp_pediatric_blocked_total": total_dp_ped_blocked,
        },
        "prio3_secure_sum": prio3_meta,
        "site_summaries": site_results,
        "zero_raw_patient_ids_shared": True,
    }
