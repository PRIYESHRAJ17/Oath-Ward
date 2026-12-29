"""Order-preserving JSON tree sanitizer (metadata, keys, integer PII, base64, dates, ages, addresses)."""
from __future__ import annotations

import io
import json
from typing import Callable, Iterable, TextIO

import regex as re

from src.detect.arbitrate import clean_text_with_arbitration
from src.detect.registry import DatasetRegistry
from src.privacy import (
    band_age,
    band_ages_in_text,
    detect_text_date_order,
    dob_to_year,
    generalize_address_line,
    generalize_pin,
    shift_date_token,
    shift_dates_in_text,
)
from src.sanitize.text import sanitize_embedded_text
from src.surfaces import component_has_pii, decode_and_sanitize_base64, sanitize_metadata_str
from src.textnorm import fold_digits

_INT_PII_KEY_RE = re.compile(r"(?i)(?:aadha?r|phone|mobile|abha|uhid|mrn|pin|zip)")
_PIN_KEY_RE = re.compile(r"(?i)^(?:pin|pincode|pin_code|postalcode|zip)$")
_DOB_KEY_RE = re.compile(r"(?i)^(?:dob|birth_?date|date_of_birth|janm_?tithi|janm_?dinank)$")
_AGE_KEY_RE = re.compile(r"(?i)^(?:age|umar)$")
_DATE_KEY_RE = re.compile(
    r"(?i)(?:date|collected|reported|registered|visit_date|admission|discharge|"
    r"generated_at|exported_at|^generated$|timestamp|created_at|updated_at)"
)
_NAME_KEY_RE = re.compile(r"(?i)^(?:patient_?name|patient|rogi_?naam|rogi|naam|name|first|last|first_name|last_name|full_name|local)$")
_REL_KEY_RE = re.compile(r"(?i)(?:relative|guardian|abhibhavak)")
_TEHSIL_KEY_RE = re.compile(r"(?i)^(?:tehsil|taluka|block)$")
_VILLAGE_KEY_RE = re.compile(r"(?i)^(?:village|city|town|gaon|gram)$")
_ADDR_KEY_RE = re.compile(r"(?i)^(?:address|address_note|pata|line|street|mohalla|locality|landmark|house|house_no)$")
_DISTRICT_KEY_RE = re.compile(r"(?i)^(?:district|jila|zila)$")
_DOCTOR_KEY_RE = re.compile(r"(?i)^(?:doctor|referred_by|ref_doctor|consultant|physician)$")
_MRN_KEY_RE = re.compile(r"(?i)^(?:uhid|mrn|patient_ref|patient_id|hospital_uhid|reg_no|pat_id)$")
_PHONE_KEY_RE = re.compile(r"(?i)^(?:phone|mobile|callback|contact|sampark)$")
_PII_INDEX_DICT_KEY_RE = re.compile(r"(?i)^(?:by_name|by_patient|by_uhid|by_mrn|by_phone|by_aadha?r|patients_by_.*)$")
_META_DICT_KEYS = frozenset({"_export_meta", "export_meta", "meta", "metadata", "audit_header", "export_header", "file_header", "doc_header"})
_META_LEAF_KEYS = frozenset({"source_path", "source_uri", "file_path", "source", "exported_by", "operator", "created_by", "generated_by"})
_SAFE_META_LEAF_KEYS = frozenset({"system", "hospital", "schema", "type", "state", "version", "format", "facility"})
_CLINICAL_CONTAINER_KEYS = frozenset({"facility", "panels", "wards", "drugs", "tests", "rx", "vitals", "medications", "procedures"})
_NON_COLLECTION_ARRAY_KEYS = frozenset({"panels", "wards", "drugs", "tests", "rx", "medications", "procedures"})
_BASE64_KEY_RE = re.compile(r"(?i)^(?:data|payload|b64|base64|encoded|attachment_?data|file_?data|raw_?b64)$")
_BASE64_VAL_RE = re.compile(r"^[A-Za-z0-9+/_-]{24,}={0,2}$")


def _detect_json_date_order(obj: object) -> str:
    """Scan JSON string leaves to detect MDY vs DMY across the whole document."""
    samples: list[str] = []

    def _walk(n: object) -> None:
        if len(samples) >= 300:
            return
        if isinstance(n, str) and ("/" in n or "-" in n):
            samples.append(n)
        elif isinstance(n, dict):
            for v in n.values():
                _walk(v)
        elif isinstance(n, list):
            for x in n[:50]:
                _walk(x)

    _walk(obj)
    return detect_text_date_order("\n".join(samples)) if samples else "dmy"


_RECORD_ARRAY_KEYS = frozenset({
    "patients", "visits", "records", "cases", "admissions", "encounters", "entries", "clients", "subjects",
})
_PATIENT_REC_INDICATOR_KEYS = frozenset({
    "patient_name", "rogi_naam", "full_name", "mrn", "uhid", "patient_ref", "patient_id",
    "hospital_uhid", "reg_no", "pat_id", "dob", "birth_date", "birthdate", "aadhaar", "aadhar",
    "abha", "abha_no", "phone", "mobile",
})
_PATIENT_DEMO_SIBLING_KEYS = frozenset({
    "age", "umar", "gender", "sex", "ling", "address", "district", "village", "diagnosis", "guardian", "relative",
})


def _looks_like_patient_record_list(lst: list) -> bool:
    """True when a list of dicts clearly holds patient/visit records even under an arbitrary unseen key."""
    if not lst or not all(isinstance(x, dict) for x in lst):
        return False
    for item in lst[:5]:
        keys_low = {k.casefold() for k in item if isinstance(k, str)}
        if keys_low & _PATIENT_REC_INDICATOR_KEYS:
            return True
        if isinstance(item.get("patient"), (dict, str)) or isinstance(item.get("ids"), dict):
            return True
        if "name" in keys_low and (keys_low & _PATIENT_DEMO_SIBLING_KEYS):
            return True
    return False


def _escape_ptr(seg: str) -> str:
    return seg.replace("~", "~0").replace("/", "~1")


def _node_has_nested_record_array(node: object, depth: int = 0) -> bool:
    """Recursively check whether `node` wraps an inner patient/visit record array at arbitrary depth."""
    if depth > 12:
        return False
    if isinstance(node, dict):
        for ck, cv in node.items():
            ckl = ck.casefold()
            if ckl in _META_DICT_KEYS or ckl in ("patient", "attachment", "vitals", "labs"):
                continue
            if isinstance(cv, list) and cv and all(isinstance(x, dict) for x in cv):
                if ckl in _RECORD_ARRAY_KEYS or (ckl not in _NON_COLLECTION_ARRAY_KEYS and _looks_like_patient_record_list(cv)):
                    return True
            if isinstance(cv, (dict, list)) and _node_has_nested_record_array(cv, depth + 1):
                return True
    elif isinstance(node, list):
        for x in node[:20]:
            if isinstance(x, (dict, list)) and _node_has_nested_record_array(x, depth + 1):
                return True
    return False


def find_json_record_arrays(obj: object) -> list[tuple[tuple[str | int, ...], list[dict]]]:
    """Locate multi-record patient/visit arrays (top-level list, top-level key, or arbitrarily nested containers)."""
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj) and _looks_like_patient_record_list(obj):
            return [((), obj)]
        return []
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("patient"), dict) or isinstance(obj.get("attachment"), dict):
        return []

    out: list[tuple[tuple[str | int, ...], list[dict]]] = []

    def _walk(node: object, path: tuple[str | int, ...]) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                kl = k.casefold()
                if kl in _META_DICT_KEYS or kl in ("patient", "attachment", "vitals", "labs"):
                    continue
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    # If array items wrap inner record arrays at any depth (e.g. regions[*].hospitals[*].wards[*].cases[*]), recurse!
                    if any(_node_has_nested_record_array(item) for item in v):
                        for idx, item in enumerate(v):
                            _walk(item, path + (k, idx))
                    elif kl in _NON_COLLECTION_ARRAY_KEYS:
                        continue
                    elif not path or kl in _RECORD_ARRAY_KEYS or _looks_like_patient_record_list(v):
                        out.append((path + (k,), v))
                elif isinstance(v, dict) and not isinstance(v.get("patient"), dict):
                    _walk(v, path + (k,))

    _walk(obj, ())
    return out


def is_record_collection_json(obj: object) -> bool:
    """True iff JSON wraps one or more patient/visit record arrays (flat or nested)."""
    return bool(find_json_record_arrays(obj))


def _clean_json_node(
    node,
    parent_key: str,
    psn: str | None,
    sdays: int,
    policy: dict,
    counts: list[int],  # [ident_count, gen_count]
    registry: DatasetRegistry | None,
    extra_tokens: set[str] | None,
    in_meta: bool = False,
    in_clinical: bool = False,
    date_order: str = "dmy",
    suppress_dob: bool = False,
    age_spec: tuple[int, int] | None = None,
):
    surf_tokens = (extra_tokens or set()) | (registry.surface_tokens if registry else set())
    reg_mrns = registry.mrns if registry else None
    known_d = registry.safe_districts if registry else None
    known_d_deva = registry.safe_districts_deva if registry else None
    width = age_spec[0] if age_spec else int(policy.get("age_band_years", 5))
    elderly = age_spec[1] if age_spec else int(policy.get("elderly_open_band", 85))
    pin_pfx = int(policy.get("pin_prefix_digits", 3))

    if isinstance(node, dict):
        out: dict = {}
        key_remap_idx = 0
        pk_low = parent_key.casefold()
        is_pii_index = bool(_PII_INDEX_DICT_KEY_RE.match(parent_key))
        child_in_meta = in_meta or (pk_low in _META_DICT_KEYS)
        child_in_clinical = in_clinical or (pk_low in _CLINICAL_CONTAINER_KEYS)

        for k, v in node.items():
            kl = k.casefold()
            # Clean PII-bearing JSON keys (R-68), preventing sibling key collision overwrites
            kc, kh = clean_text_with_arbitration(k, registry=registry)
            if is_pii_index or kh > 0 or component_has_pii(k, extra_tokens=surf_tokens, mrns=reg_mrns):
                new_k = f"key_{key_remap_idx}" if (is_pii_index or kh == 0) else kc
                if new_k in out:
                    while f"key_{key_remap_idx}" in out:
                        key_remap_idx += 1
                    new_k = f"key_{key_remap_idx}"
                key_remap_idx += 1
                counts[0] += max(1, kh)
            else:
                new_k = k

            # Base64 attachment payloads (known keys or base64-shaped values decoding to readable text)
            if isinstance(v, str) and len(v) >= 16 and (_BASE64_KEY_RE.match(k) or (len(v) >= 24 and _BASE64_VAL_RE.match(v.strip()))):
                def _clean_b64_txt(raw_txt: str) -> tuple[str, int]:
                    ct, ih, gh = sanitize_embedded_text(
                        raw_txt, psn, sdays, policy, registry=registry, insert_psn_header=False,
                        suppress_dob=suppress_dob, age_spec=age_spec,
                    )
                    counts[1] += gh
                    return ct, ih

                b64_clean, ok, bh = decode_and_sanitize_base64(v, _clean_b64_txt)
                if ok and (_BASE64_KEY_RE.match(k) or bh > 0):
                    counts[0] += bh
                    out[new_k] = b64_clean
                    continue

            # Inside _export_meta / meta: sanitize ALL metadata string fields (except safe hospital/system/schema)!
            if child_in_meta and isinstance(v, str):
                if kl in _SAFE_META_LEAF_KEYS:
                    out[new_k] = v
                elif _DATE_KEY_RE.search(k):
                    counts[1] += 1
                    out[new_k] = shift_date_token(v, sdays, order_hint=date_order)
                else:
                    mc, mh = sanitize_metadata_str(
                        v,
                        lambda s: clean_text_with_arbitration(s, registry=registry),
                        extra_tokens=surf_tokens,
                        mrns=reg_mrns,
                    )
                    counts[0] += mh
                    out[new_k] = mc
                continue

            if kl in _META_LEAF_KEYS and isinstance(v, str):
                mc, mh = sanitize_metadata_str(
                    v,
                    lambda s: clean_text_with_arbitration(s, registry=registry),
                    extra_tokens=surf_tokens,
                    mrns=reg_mrns,
                )
                counts[0] += mh
                out[new_k] = mc
                continue

            out[new_k] = _clean_json_node(
                v, k, psn, sdays, policy, counts, registry, extra_tokens,
                in_meta=child_in_meta, in_clinical=child_in_clinical, date_order=date_order,
                suppress_dob=suppress_dob, age_spec=age_spec,
            )
        return out

    if isinstance(node, list):
        child_in_clinical = in_clinical or (parent_key.casefold() in _CLINICAL_CONTAINER_KEYS)
        return [
            _clean_json_node(
                item, parent_key, psn, sdays, policy, counts, registry, extra_tokens,
                in_meta=in_meta, in_clinical=child_in_clinical, date_order=date_order,
                suppress_dob=suppress_dob, age_spec=age_spec,
            )
            for item in node
        ]

    if isinstance(node, int) and not isinstance(node, bool):
        if _PIN_KEY_RE.match(parent_key) and 100000 <= node <= 999999:
            counts[1] += 1
            return generalize_pin(str(node), pin_pfx)
        if _AGE_KEY_RE.match(parent_key) and 0 <= node <= 120:
            counts[1] += 1
            return band_age(node, width, elderly)
        if abs(node) >= 10**9 or (_INT_PII_KEY_RE.search(parent_key) and abs(node) >= 10**6):
            counts[0] += 1
            return None
        return node

    if isinstance(node, str):
        val = node.strip()
        if not val:
            return node
        # Metadata strings nested inside metadata lists/sub-objects
        if in_meta:
            pk_low_s = parent_key.casefold()
            if pk_low_s in _SAFE_META_LEAF_KEYS:
                return node
            if _DATE_KEY_RE.search(parent_key):
                counts[1] += 1
                return shift_date_token(val, sdays, order_hint=date_order)
            mc, mh = sanitize_metadata_str(
                node,
                lambda s: clean_text_with_arbitration(s, registry=registry),
                extra_tokens=surf_tokens,
                mrns=reg_mrns,
            )
            counts[0] += mh
            return mc
        # Safe clinical & preservation keys
        if _DISTRICT_KEY_RE.match(parent_key):
            return node
        if _DOCTOR_KEY_RE.match(parent_key):
            return node
        if parent_key.casefold() == "reviewed_by" and re.match(r"^(?:Dr\.?|Doctor|Prof\.?|डॉ\.?)\b", val, re.I):
            return node
        if _DOB_KEY_RE.match(parent_key):
            counts[0] += 1
            counts[1] += 1
            return "[DOB]" if suppress_dob else dob_to_year(val)
        if _PIN_KEY_RE.match(parent_key):
            counts[1] += 1
            return generalize_pin(val, pin_pfx)
        if _AGE_KEY_RE.match(parent_key):
            fval = fold_digits(val)
            if fval.isdigit():
                counts[1] += 1
                return band_age(int(fval), width, elderly)
            banded, na = band_ages_in_text(node, width=width, elderly_open=elderly)
            counts[1] += na
            return banded
        if _DATE_KEY_RE.search(parent_key):
            counts[1] += 1
            return shift_date_token(val, sdays, order_hint=date_order)
        if _MRN_KEY_RE.match(parent_key):
            counts[0] += 1
            return psn if psn else "[ID]"
        if _NAME_KEY_RE.match(parent_key) and not in_clinical:
            counts[0] += 1
            return psn if psn else "[PERSON]"
        if _REL_KEY_RE.search(parent_key) and parent_key.casefold() != "relation":
            counts[0] += 1
            return "[RELATIVE]"
        if _PHONE_KEY_RE.match(parent_key):
            counts[0] += 1
            return "[PHONE]"
        if _TEHSIL_KEY_RE.match(parent_key):
            counts[0] += 1
            counts[1] += 1
            return "[TEHSIL]"
        if _VILLAGE_KEY_RE.match(parent_key):
            counts[0] += 1
            counts[1] += 1
            return "[VILLAGE]"
        if _ADDR_KEY_RE.match(parent_key):
            counts[0] += 1
            counts[1] += 1
            return generalize_address_line(val, known_districts=known_d, known_districts_deva=known_d_deva)

        # Clinical structured leaf (panel name, test name, drug name, unit, ref range) -> preserve!
        if in_clinical and parent_key.casefold() in ("name", "test", "unit", "range", "ref_range", "reference_range", "drug", "dose", "freq", "frequency", "route", "ward", "hospital", "department", "code", "icd", "loinc"):
            return node

        # General string / free-text field (notes, remarks, complaints, history, etc.)
        cleaned, hits = clean_text_with_arbitration(node, registry=registry)
        cleaned, na = band_ages_in_text(cleaned, width=width, elderly_open=elderly)
        row_ord = detect_text_date_order(cleaned)
        eff_ord = row_ord if row_ord == "mdy" else date_order
        cleaned, nd = shift_dates_in_text(cleaned, sdays, order_hint=eff_ord)
        counts[0] += hits
        counts[1] += na + nd
        return cleaned

    return node


def sanitize_json_doc(
    obj: object,
    rel_out: str,
    loc_psns: dict[str, str | None],
    shift_fn: Callable[[str], int],
    policy: dict,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    suppress_dob_locs: set[str] | None = None,
    loc_age_specs: dict[str, tuple[int, int]] | None = None,
) -> tuple[str, list[dict], int, int]:
    """Sanitize a non-FHIR JSON document preserving structure, nested record pointers, and key order."""
    counts = [0, 0]
    records_out: list[dict] = []
    json_date_order = _detect_json_date_order(obj)
    rec_arrays = find_json_record_arrays(obj)

    if not rec_arrays:
        psn = loc_psns.get("doc")
        sdays = shift_fn(psn if psn else f"json|{rel_out}|doc")
        sup = bool(suppress_dob_locs and "doc" in suppress_dob_locs)
        aspec = loc_age_specs.get("doc") if loc_age_specs else None
        cleaned_obj = _clean_json_node(
            obj, "", psn, sdays, policy, counts, registry, extra_tokens,
            date_order=json_date_order, suppress_dob=sup, age_spec=aspec,
        )
        records_out.append({"file": f"sanitized/{rel_out}", "loc": "doc", "patient": psn})
        return json.dumps(cleaned_obj, ensure_ascii=False, indent=2) + "\n", records_out, counts[0], counts[1]

    array_paths = {arr_path for arr_path, _ in rec_arrays}
    nested_container_paths = {arr_path[:i] for arr_path in array_paths for i in range(1, len(arr_path))}

    if () in array_paths and isinstance(obj, list):
        new_root = []
        for idx, item in enumerate(obj):
            loc = f"/{idx}"
            psn = loc_psns.get(loc)
            sdays = shift_fn(psn if psn else f"json|{rel_out}|{loc}")
            sup = bool(suppress_dob_locs and loc in suppress_dob_locs)
            aspec = loc_age_specs.get(loc) if loc_age_specs else None
            new_root.append(
                _clean_json_node(
                    item, "", psn, sdays, policy, counts, registry, extra_tokens,
                    date_order=json_date_order, suppress_dob=sup, age_spec=aspec,
                )
            )
            records_out.append({"file": f"sanitized/{rel_out}", "loc": loc, "patient": psn})
        return json.dumps(new_root, ensure_ascii=False, indent=2) + "\n", records_out, counts[0], counts[1]

    surf_tokens = (extra_tokens or set()) | (registry.surface_tokens if registry else set())
    reg_mrns = registry.mrns if registry else None

    def _walk_collection(node: object, path: tuple[str | int, ...], pkey: str, out_path: tuple[str | int, ...] = ()):
        if isinstance(node, dict):
            out_dict: dict = {}
            key_remap_idx = 0
            is_pii_index = bool(_PII_INDEX_DICT_KEY_RE.match(pkey))
            for k, v in node.items():
                kc, kh = clean_text_with_arbitration(k, registry=registry)
                if is_pii_index or kh > 0 or component_has_pii(k, extra_tokens=surf_tokens, mrns=reg_mrns):
                    new_k = f"key_{key_remap_idx}" if (is_pii_index or kh == 0) else kc
                    if new_k in out_dict:
                        while f"key_{key_remap_idx}" in out_dict:
                            key_remap_idx += 1
                        new_k = f"key_{key_remap_idx}"
                    key_remap_idx += 1
                    counts[0] += max(1, kh)
                else:
                    new_k = k
                cur_path = path + (k,)
                cur_out_path = out_path + (new_k,)
                if cur_path in array_paths and isinstance(v, list):
                    pk_prefix = "/" + "/".join(_escape_ptr(str(seg)) for seg in cur_path)
                    out_pk_prefix = "/" + "/".join(_escape_ptr(str(seg)) for seg in cur_out_path)
                    new_list = []
                    for idx, item in enumerate(v):
                        loc = f"{pk_prefix}/{idx}"
                        out_loc = f"{out_pk_prefix}/{idx}"
                        psn = loc_psns.get(loc)
                        sdays = shift_fn(psn if psn else f"json|{rel_out}|{out_loc}")
                        sup = bool(suppress_dob_locs and loc in suppress_dob_locs)
                        aspec = loc_age_specs.get(loc) if loc_age_specs else None
                        new_list.append(
                            _clean_json_node(
                                item, k, psn, sdays, policy, counts, registry, extra_tokens,
                                date_order=json_date_order, suppress_dob=sup, age_spec=aspec,
                            )
                        )
                        records_out.append({"file": f"sanitized/{rel_out}", "loc": out_loc, "patient": psn})
                    out_dict[new_k] = new_list
                elif cur_path in nested_container_paths:
                    out_dict[new_k] = _walk_collection(v, cur_path, k, cur_out_path)
                else:
                    sdays = shift_fn(f"json_meta|{rel_out}|{new_k}")
                    out_dict[new_k] = _clean_json_node(
                        v, k, None, sdays, policy, counts, registry, extra_tokens, date_order=json_date_order
                    )
            return out_dict
        if isinstance(node, list):
            return [_walk_collection(item, path + (idx,), pkey, out_path + (idx,)) for idx, item in enumerate(node)]
        return _clean_json_node(
            node, pkey, None, shift_fn(f"json_meta|{rel_out}|{pkey}"),
            policy, counts, registry, extra_tokens, date_order=json_date_order,
        )

    out_root = _walk_collection(obj, (), "")
    return json.dumps(out_root, ensure_ascii=False, indent=2) + "\n", records_out, counts[0], counts[1]


def sanitize_ndjson_stream(
    in_stream: Iterable[str],
    out_stream: TextIO,
    rel_out: str,
    shift_fn: Callable[[str], int],
    policy: dict,
    *,
    loc_psns: dict[str, str | None] | None = None,
    psn_fn: Callable[[dict, int], str | None] | None = None,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    suppress_dob_locs: set[str] | None = None,
    loc_age_specs: dict[str, tuple[int, int]] | None = None,
    on_error: str = "quarantine_line",
) -> tuple[list[dict], int, int]:
    """Stream-sanitize NDJSON/JSONL records line-by-line in O(1) memory, preserving compact one-JSON-per-line output.

    When `on_error="quarantine_line"` (default, fail-closed), malformed JSON lines are replaced by a
    PII-free quarantine tombstone so raw unredacted text can never pass through.
    """
    counts = [0, 0]
    records_out: list[dict] = []
    for idx, raw_line in enumerate(in_stream):
        if idx == 0 and raw_line.startswith("\ufeff"):
            raw_line = raw_line[1:]
        stripped = raw_line.strip()
        if not stripped:
            continue
        loc = f"/line/{idx}"
        try:
            item = json.loads(stripped)
        except (ValueError, RecursionError):
            if on_error == "raise":
                raise ValueError(f"Malformed NDJSON at line {idx}") from None
            tombstone = {"_quarantined": True, "reason": "malformed_json", "line": idx}
            out_stream.write(json.dumps(tombstone, ensure_ascii=False, separators=(",", ":")) + "\n")
            records_out.append({"file": f"sanitized/{rel_out}", "loc": loc, "patient": None, "quarantined": True})
            continue
        psn: str | None = loc_psns.get(loc) if loc_psns else None
        if psn is None and psn_fn is not None and isinstance(item, dict):
            psn = psn_fn(item, idx)
        sdays = shift_fn(psn if psn else f"ndjson|{rel_out}|{loc}")
        sup = bool(suppress_dob_locs and loc in suppress_dob_locs)
        aspec = loc_age_specs.get(loc) if loc_age_specs else None
        line_order = _detect_json_date_order(item)
        cleaned = _clean_json_node(
            item, "", psn, sdays, policy, counts, registry, extra_tokens,
            date_order=line_order, suppress_dob=sup, age_spec=aspec,
        )
        out_stream.write(json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")) + "\n")
        records_out.append({"file": f"sanitized/{rel_out}", "loc": loc, "patient": psn})
    return records_out, counts[0], counts[1]


def sanitize_ndjson_text(
    text: str,
    rel_out: str,
    shift_fn: Callable[[str], int],
    policy: dict,
    *,
    loc_psns: dict[str, str | None] | None = None,
    psn_fn: Callable[[dict, int], str | None] | None = None,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    suppress_dob_locs: set[str] | None = None,
    loc_age_specs: dict[str, tuple[int, int]] | None = None,
    on_error: str = "quarantine_line",
) -> tuple[str, list[dict], int, int]:
    """Convenience wrapper around `sanitize_ndjson_stream` operating on an in-memory NDJSON string."""
    buf = io.StringIO()
    records_out, ident_count, gen_count = sanitize_ndjson_stream(
        io.StringIO(text),
        buf,
        rel_out,
        shift_fn,
        policy,
        loc_psns=loc_psns,
        psn_fn=psn_fn,
        extra_tokens=extra_tokens,
        registry=registry,
        suppress_dob_locs=suppress_dob_locs,
        loc_age_specs=loc_age_specs,
        on_error=on_error,
    )
    return buf.getvalue(), records_out, ident_count, gen_count
