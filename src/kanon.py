"""Pass-1 hierarchical empirical k-anonymity cell analyzer over linked patient cohorts.

Enforces `min_group_size` from `config/policy.yaml` on quasi-identifiers without ever modifying
preserved clinical fields (diagnoses, hospitals, wards, ICD-10/LOINC codes, medications, dates,
stay lengths, or districts). When a linked cluster's empirical demographic cell
`(district, age_band, sex)` falls below `min_group_size`:
  - Exact-year DOB precision (`YYYY`) is suppressed (`[DOB]` in CSV/JSON/text; omitted in FHIR R4)
    so an attacker cannot bypass age bands via ±2-year birth-year narrowing.
  - In multi-patient releases (`N >= min_group_size`), age bands climb a truthful disjoint
    generalization hierarchy (`10yr -> 20yr [0-19..60-79, 80+] -> 30yr [0-29, 30-59, 60+]`)
    until the empirical cell reaches `min_group_size`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re

from src.linkage import RecordProfile

_POLICY_PATH = Path(__file__).resolve().parents[1] / "config" / "policy.yaml"
_REF_YEAR_LINE_RE = re.compile(r"^\s*ref_year\s*:\s*(\d{4})\b", re.MULTILINE)
_DEFAULT_FALLBACK_YEAR = 2026


def resolve_ref_year(
    profiles: list[RecordProfile] | None = None,
    policy: dict | None = None,
    policy_path: Path | None = None,
    default_fallback: int = _DEFAULT_FALLBACK_YEAR,
) -> int:
    """Resolve cohort reference year from explicit policy, config/policy.yaml, cohort max year, or fallback."""
    if policy and isinstance(policy.get("ref_year"), int) and not isinstance(policy.get("ref_year"), bool) and 1990 <= policy["ref_year"] <= 2100:
        return int(policy["ref_year"])
    pp = policy_path or _POLICY_PATH
    try:
        if pp.exists():
            txt = pp.read_text(encoding="utf-8")
            m = _REF_YEAR_LINE_RE.search(txt)
            if m:
                yr = int(m.group(1))
                if 1990 <= yr <= 2100:
                    return yr
    except OSError:
        pass
    if profiles:
        years: list[int] = []
        for p in profiles:
            for attr in ("visit_year", "event_year", "ref_year"):
                val = getattr(p, attr, None)
                if isinstance(val, int) and not isinstance(val, bool) and 2000 <= val <= 2040:
                    years.append(val)
        if years:
            return max(years)
    return default_fallback


@dataclass
class KAnonPlan:
    suppress_dob_locs: set[tuple[str, str]] = field(default_factory=set)
    suppress_fhir_text_dob_locs: set[tuple[str, str]] = field(default_factory=set)
    age_spec_by_loc: dict[tuple[str, str], tuple[int, int]] = field(default_factory=dict)
    l_diversity_escalated_locs: set[tuple[str, str]] = field(default_factory=set)
    suppress_district_locs: set[tuple[str, str]] = field(default_factory=set)
    ref_year_used: int = _DEFAULT_FALLBACK_YEAR


def compute_kanon_plan(
    profiles: list[RecordProfile],
    anchor_map: dict[tuple[str, str], str],
    min_group_size: int = 5,
    ref_year: int | None = None,
    min_l_diversity: int = 1,
    diagnosis_by_loc: dict[tuple[str, str], str] | None = None,
    policy: dict | None = None,
) -> KAnonPlan:
    """Compute per-record hierarchical k-anonymity + optional l-diversity plan from Pass-1 linked clusters."""
    eff_ref_year = ref_year if ref_year is not None else resolve_ref_year(profiles=profiles, policy=policy)
    plan = KAnonPlan(ref_year_used=eff_ref_year)
    if min_group_size <= 1 and min_l_diversity <= 1:
        return plan

    clusters: dict[str, dict] = {}
    for p in profiles:
        if p.is_non_patient:
            continue
        key = (p.file_rel, p.loc)
        cid = anchor_map.get(key) or f"S:{p.file_rel}:{p.loc}"
        entry = clusters.setdefault(cid, {"dist": "", "sex": "", "by": None, "keys": [], "dxs": set()})
        entry["keys"].append(key)
        if not entry["dist"] and p.district:
            entry["dist"] = p.district.strip().casefold()
        if not entry["sex"] and p.sex:
            entry["sex"] = p.sex.strip().upper()[:1]
        if entry["by"] is None and p.birth_year is not None:
            entry["by"] = p.birth_year
        dx = ""
        if diagnosis_by_loc and key in diagnosis_by_loc:
            dx = str(diagnosis_by_loc[key]).strip().casefold()
        else:
            dx = str(getattr(p, "diagnosis", "") or getattr(p, "sensitive_value", "")).strip().casefold()
        if dx:
            entry["dxs"].add(dx)

    cell10_dist: Counter[tuple[str, int, str]] = Counter()
    cell10_nodist: Counter[tuple[int, str]] = Counter()
    cell20_dist: Counter[tuple[str, int, str]] = Counter()
    cell20_nodist: Counter[tuple[int, str]] = Counter()
    cell30_dist: Counter[tuple[str, int, str]] = Counter()
    cell30_nodist: Counter[tuple[int, str]] = Counter()

    dx10_dist: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    dx10_nodist: dict[tuple[int, str], set[str]] = defaultdict(set)
    dx20_dist: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    dx20_nodist: dict[tuple[int, str], set[str]] = defaultdict(set)
    dx30_dist: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    dx30_nodist: dict[tuple[int, str], set[str]] = defaultdict(set)

    cluster_cells: dict[str, tuple[str, int | None, int | None, int | None, str]] = {}

    for cid, entry in clusters.items():
        by = entry["by"]
        if by is None:
            cluster_cells[cid] = (entry["dist"], None, None, None, entry["sex"])
            continue
        age_approx = max(0, eff_ref_year - int(by))
        dec10 = min(8, age_approx // 10)
        band20 = min(4, age_approx // 20)
        band30 = min(2, age_approx // 30)
        dist = entry["dist"]
        sex = entry["sex"]
        dxs = entry["dxs"]
        cluster_cells[cid] = (dist, dec10, band20, band30, sex)
        if dist:
            cell10_dist[(dist, dec10, sex)] += 1
            cell20_dist[(dist, band20, sex)] += 1
            cell30_dist[(dist, band30, sex)] += 1
            if dxs:
                dx10_dist[(dist, dec10, sex)].update(dxs)
                dx20_dist[(dist, band20, sex)].update(dxs)
                dx30_dist[(dist, band30, sex)].update(dxs)
        else:
            cell10_nodist[(dec10, sex)] += 1
            cell20_nodist[(band20, sex)] += 1
            cell30_nodist[(band30, sex)] += 1
            if dxs:
                dx10_nodist[(dec10, sex)].update(dxs)
                dx20_nodist[(band20, sex)].update(dxs)
                dx30_nodist[(band30, sex)].update(dxs)

    has_cohort_scale = len(clusters) >= min_group_size
    for cid, (dist, dec10, band20, band30, sex) in cluster_cells.items():
        if dec10 is None or band20 is None or band30 is None:
            continue
        keys = clusters[cid]["keys"]
        cnt10 = cell10_dist[(dist, dec10, sex)] if dist else cell10_nodist[(dec10, sex)]
        if min_group_size > 1 and cnt10 < min_group_size:
            plan.suppress_dob_locs.update(keys)
            if has_cohort_scale:
                plan.suppress_fhir_text_dob_locs.update(keys)
                cnt20 = cell20_dist[(dist, band20, sex)] if dist else cell20_nodist[(band20, sex)]
                spec = (20, 80) if cnt20 >= min_group_size else (30, 60)
                for k in keys:
                    plan.age_spec_by_loc[k] = spec

        # l-diversity escalation for homogeneous/single-diagnosis equivalence classes
        if min_l_diversity > 1:
            dx10 = dx10_dist[(dist, dec10, sex)] if dist else dx10_nodist[(dec10, sex)]
            if dx10 and len(dx10) < min_l_diversity:
                plan.suppress_dob_locs.update(keys)
                plan.suppress_fhir_text_dob_locs.update(keys)
                plan.l_diversity_escalated_locs.update(keys)
                dx20 = dx20_dist[(dist, band20, sex)] if dist else dx20_nodist[(band20, sex)]
                dx30 = dx30_dist[(dist, band30, sex)] if dist else dx30_nodist[(band30, sex)]
                if len(dx20) >= min_l_diversity:
                    target_spec = (20, 80)
                elif len(dx30) >= min_l_diversity:
                    target_spec = (30, 60)
                else:
                    target_spec = (30, 60)
                    if dist:
                        plan.suppress_district_locs.update(keys)
                for k in keys:
                    existing = plan.age_spec_by_loc.get(k)
                    if existing is None or target_spec[0] > existing[0]:
                        plan.age_spec_by_loc[k] = target_spec
    return plan


def compute_suppress_dob_locs(
    profiles: list[RecordProfile],
    anchor_map: dict[tuple[str, str], str],
    min_group_size: int = 5,
    ref_year: int | None = None,
    min_l_diversity: int = 1,
    diagnosis_by_loc: dict[tuple[str, str], str] | None = None,
    policy: dict | None = None,
) -> set[tuple[str, str]]:
    """Return `(file_rel, loc)` pairs whose cohort cell falls below `min_group_size` or `min_l_diversity`."""
    return compute_kanon_plan(
        profiles,
        anchor_map,
        min_group_size=min_group_size,
        ref_year=ref_year,
        min_l_diversity=min_l_diversity,
        diagnosis_by_loc=diagnosis_by_loc,
        policy=policy,
    ).suppress_dob_locs
