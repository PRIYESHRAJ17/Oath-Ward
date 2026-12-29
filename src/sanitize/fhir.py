"""Raw JSON-tree FHIR R4 Bundle sanitizer (Patient.contact, narratives, base64, dates, R4 refs)."""
from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from typing import Callable

import regex as re

from src.detect.arbitrate import clean_text_with_arbitration
from src.detect.registry import DatasetRegistry
from src.privacy import band_ages_in_text, dob_to_year, generalize_pin, shift_dates_in_text, shift_iso_str
from src.sanitize.text import sanitize_embedded_text
from src.surfaces import component_has_pii, decode_and_sanitize_base64, sanitize_metadata_str

_FHIR_DATE_KEYS = frozenset({
    "lastUpdated", "timestamp", "date", "start", "end",
    "effectiveDateTime", "authoredOn", "recordedDate", "issued",
    "onsetDateTime", "performedDateTime", "occurrenceDateTime",
    "abatementDateTime", "assertedDate", "created",
})
_XHTML_DIV_RE = re.compile(r"^(<div\b[^>]*>)(.*)(</div>)$", re.S | re.I)


def _hmac_uuid(psn_key: bytes, raw_id: str) -> str:
    d = hmac.new(psn_key, b"fhir-id|" + raw_id.encode("utf-8"), hashlib.sha256).digest()[:16]
    return str(uuid.UUID(bytes=d, version=4))


def _remap_references(node, id_map: dict[str, str]):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in ("reference", "fullUrl", "id") and isinstance(v, str) and v in id_map:
                out[k] = id_map[v]
            else:
                out[k] = _remap_references(v, id_map)
        return out
    if isinstance(node, list):
        return [_remap_references(x, id_map) for x in node]
    return node


def _shift_fhir_dates(node, days: int):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k in _FHIR_DATE_KEYS and isinstance(v, str):
                out[k] = shift_iso_str(v, days)
            else:
                out[k] = _shift_fhir_dates(v, days)
        return out
    if isinstance(node, list):
        return [_shift_fhir_dates(x, days) for x in node]
    return node


def _apply_fw(text: str, enabled: bool) -> tuple[str, int]:
    """Lazily run A15 prompt-injection & stealth-Unicode firewall when enabled."""
    if not enabled or not text:
        return text, 0
    from src.security.prompt_firewall import scan_and_neutralize_text  # noqa: PLC0415
    fw = scan_and_neutralize_text(text)
    return fw.sanitized_text, fw.threats_detected


def _scrub_xhtml_div(
    div: str,
    psn: str | None,
    sdays: int,
    policy: dict,
    registry: DatasetRegistry | None,
    suppress_dob: bool = False,
    apply_prompt_firewall: bool = False,
) -> tuple[str, int, int]:
    """Scrub narrative text inside XHTML <div ...>...</div> preserving valid XHTML wrapper."""
    fw_hits = 0
    work = div
    if apply_prompt_firewall:
        m_pre = _XHTML_DIV_RE.match(div.strip())
        if m_pre:
            san_inner, fw_hits = _apply_fw(m_pre.group(2), True)
            work = f"{m_pre.group(1)}{san_inner}{m_pre.group(3)}"
        else:
            work, fw_hits = _apply_fw(div, True)
    m = _XHTML_DIV_RE.match(work.strip())
    if m:
        open_tag, inner, close_tag = m.group(1), m.group(2), m.group(3)
        cleaned, ih, gh = sanitize_embedded_text(
            inner, psn, sdays, policy, registry=registry, insert_psn_header=False, suppress_dob=suppress_dob
        )
        return f"{open_tag}{cleaned}{close_tag}", ih + fw_hits, gh
    cleaned, ih, gh = sanitize_embedded_text(
        work, psn, sdays, policy, registry=registry, insert_psn_header=False, suppress_dob=suppress_dob
    )
    return cleaned, ih + fw_hits, gh


def _scrub_nested_narratives_and_notes(
    node,
    psn: str | None,
    psn_token: str,
    sdays: int,
    policy: dict,
    registry: DatasetRegistry | None,
    patient_ref_tokens: dict[str, str],
    counts: list[int],
    in_practitioner: bool = False,
    suppress_dob: bool = False,
    apply_prompt_firewall: bool = False,
) -> None:
    """Recursively scrub text.div (including Composition.section[].text.div), note[].text, and patient Reference.display."""
    if isinstance(node, dict):
        rt = node.get("resourceType", "")
        is_prac = in_practitioner or rt in ("Practitioner", "Organization")
        if is_prac:
            return

        # Patient Reference.display anywhere inside resource (uses exact patient's PSN in multi-patient Bundles)
        ref_val = node.get("reference")
        if isinstance(ref_val, str) and ref_val in patient_ref_tokens:
            if "display" in node:
                node["display"] = patient_ref_tokens[ref_val]
                counts[0] += 1

        # XHTML narrative text.div (top-level or Composition.section[].text.div)
        if isinstance(node.get("text"), dict) and isinstance(node["text"].get("div"), str):
            if rt == "Patient":
                node["text"]["div"] = f'<div xmlns="http://www.w3.org/1999/xhtml">{psn_token}</div>'
                counts[0] += 1
            else:
                cdiv, ih, gh = _scrub_xhtml_div(
                    node["text"]["div"], psn, sdays, policy, registry,
                    suppress_dob=suppress_dob, apply_prompt_firewall=apply_prompt_firewall,
                )
                node["text"]["div"] = cdiv
                counts[0] += ih
                counts[1] += gh

        # Clinical notes array: note[].text
        if isinstance(node.get("note"), list):
            for nt in node["note"]:
                if isinstance(nt, dict) and isinstance(nt.get("text"), str):
                    src_txt = nt["text"]
                    fw_hits = 0
                    if apply_prompt_firewall:
                        from src.security.prompt_firewall import scan_and_neutralize_text  # noqa: PLC0415
                        fw = scan_and_neutralize_text(src_txt)
                        src_txt = fw.sanitized_text
                        fw_hits = fw.threats_detected
                    ct, ih, gh = sanitize_embedded_text(
                        src_txt, psn, sdays, policy, registry=registry, insert_psn_header=False, suppress_dob=suppress_dob
                    )
                    nt["text"] = ct
                    counts[0] += ih + fw_hits
                    counts[1] += gh

        # Composition title / section titles if they embed patient name or prompt injections
        if rt == "Composition":
            if isinstance(node.get("title"), str):
                title_txt, fw_hits = _apply_fw(node["title"], apply_prompt_firewall)
                ct, ih = clean_text_with_arbitration(title_txt, registry=registry)
                ct, nd = shift_dates_in_text(ct, sdays, order_hint="dmy")
                node["title"] = ct
                counts[0] += ih + fw_hits
                counts[1] += nd
            if isinstance(node.get("section"), list):
                for sec in node["section"]:
                    if isinstance(sec, dict) and isinstance(sec.get("title"), str):
                        sec_txt, fw_hits = _apply_fw(sec["title"], apply_prompt_firewall)
                        ct, ih = clean_text_with_arbitration(sec_txt, registry=registry)
                        node_sec_title, nd = shift_dates_in_text(ct, sdays, order_hint="dmy")
                        sec["title"] = node_sec_title
                        counts[0] += ih + fw_hits
                        counts[1] += nd

        # Free-text clinical value/conclusion/description fields when prompt firewall is enabled
        if apply_prompt_firewall:
            for fw_key in ("valueString", "conclusion", "description"):
                if isinstance(node.get(fw_key), str) and rt not in ("Extension",):
                    san_val, fw_hits = _apply_fw(node[fw_key], True)
                    if fw_hits:
                        node[fw_key] = san_val
                        counts[0] += fw_hits

        for k, v in node.items():
            if k in ("text", "note"):
                continue
            if isinstance(v, (dict, list)):
                _scrub_nested_narratives_and_notes(
                    v, psn, psn_token, sdays, policy, registry, patient_ref_tokens, counts,
                    in_practitioner=is_prac, suppress_dob=suppress_dob,
                    apply_prompt_firewall=apply_prompt_firewall,
                )
    elif isinstance(node, list):
        for item in node:
            _scrub_nested_narratives_and_notes(
                item, psn, psn_token, sdays, policy, registry, patient_ref_tokens, counts,
                in_practitioner=in_practitioner, suppress_dob=suppress_dob,
                apply_prompt_firewall=apply_prompt_firewall,
            )


def _find_patient_ref_in_node(node, ref_map: dict[str, tuple[str | None, str, int]]) -> tuple[str | None, str, int] | None:
    """Locate the patient context referenced by a resource (via subject/patient/nested reference)."""
    if isinstance(node, dict):
        for rk in ("subject", "patient"):
            sub = node.get(rk)
            if isinstance(sub, dict) and isinstance(sub.get("reference"), str) and sub["reference"] in ref_map:
                return ref_map[sub["reference"]]
        ref = node.get("reference")
        if isinstance(ref, str) and ref in ref_map:
            return ref_map[ref]
        for v in node.values():
            if isinstance(v, (dict, list)):
                found = _find_patient_ref_in_node(v, ref_map)
                if found is not None:
                    return found
    elif isinstance(node, list):
        for item in node:
            found = _find_patient_ref_in_node(item, ref_map)
            if found is not None:
                return found
    return None


def _generalize_fhir_address(addr: dict, pin_pfx: int) -> tuple[int, int]:
    """Keep district/state/country; strip line, city, text; generalize postalCode."""
    ih = 0
    gh = 0
    for k in ("line", "city", "text"):
        if k in addr:
            addr.pop(k, None)
            ih += 1
    if isinstance(addr.get("postalCode"), str):
        addr["postalCode"] = generalize_pin(addr["postalCode"], prefix_digits=pin_pfx)
        gh += 1
    return ih, gh


_EXT_REL_RE = re.compile(r"(?i)(?:mother|father|maiden|guardian|relative|attendant|spouse|husband|wife|kin)")
_EXT_PII_RE = re.compile(r"(?i)(?:name|birthplace|address|village|locality|mohalla|phone|telecom|contact|aadhaa?r|abha|pan|uid|mrn)")


def _sanitize_fhir_extensions(
    ext_list: list,
    policy: dict,
    registry: DatasetRegistry | None,
    pin_pfx: int,
    counts: list[int],
    depth: int = 0,
    apply_prompt_firewall: bool = False,
) -> None:
    """Recursively sanitize FHIR extensions (including complex nested extension[].extension[])."""
    if depth > 12:
        return
    for ext in ext_list:
        if not isinstance(ext, dict):
            continue
        url = str(ext.get("url", ""))
        if isinstance(ext.get("valueString"), str):
            if _EXT_REL_RE.search(url):
                ext["valueString"] = "[RELATIVE]"
                counts[0] += 1
            elif _EXT_PII_RE.search(url):
                ext["valueString"] = "[REDACTED]"
                counts[0] += 1
            else:
                src_ext, fw_hits = _apply_fw(ext["valueString"], apply_prompt_firewall)
                ce, ih = clean_text_with_arbitration(src_ext, registry=registry)
                ce, na = band_ages_in_text(ce, int(policy.get("age_band_years", 5)), int(policy.get("elderly_open_band", 85)))
                ext["valueString"] = ce
                counts[0] += ih + fw_hits
                counts[1] += na
        if isinstance(ext.get("valueHumanName"), dict):
            ext["valueHumanName"] = {"text": "[RELATIVE]" if _EXT_REL_RE.search(url) else "[PERSON]"}
            counts[0] += 1
        if isinstance(ext.get("valueAddress"), dict):
            ih, gh = _generalize_fhir_address(ext["valueAddress"], pin_pfx)
            counts[0] += ih
            counts[1] += gh
        if isinstance(ext.get("valueContactPoint"), dict) and "value" in ext["valueContactPoint"]:
            ext["valueContactPoint"]["value"] = "[CONTACT]"
            counts[0] += 1
        if isinstance(ext.get("valueIdentifier"), dict) and "value" in ext["valueIdentifier"]:
            ext["valueIdentifier"]["value"] = "[ID]"
            counts[0] += 1
        if isinstance(ext.get("extension"), list):
            _sanitize_fhir_extensions(
                ext["extension"], policy, registry, pin_pfx, counts,
                depth=depth + 1, apply_prompt_firewall=apply_prompt_firewall,
            )


def _sanitize_fhir_person_fields(
    res: dict,
    rt: str,
    cur_token: str,
    policy: dict,
    registry: DatasetRegistry | None,
    pin_pfx: int,
    counts: list[int],
    suppress_dob: bool = False,
) -> None:
    """Scrub PII fields on a FHIR Patient or RelatedPerson resource (top-level or contained)."""
    is_rel = rt == "RelatedPerson"
    if "name" in res:
        res["name"] = [{"text": "[RELATIVE]" if is_rel else cur_token}]
        counts[0] += 1
    if "identifier" in res and isinstance(res["identifier"], list):
        res["identifier"] = [{"value": "[RELATIVE_ID]"}] if is_rel else [{"system": "https://raksha.local/psn", "value": cur_token}]
        counts[0] += 1
    if "telecom" in res:
        res["telecom"] = []
        counts[0] += 1
    if "photo" in res:
        res["photo"] = []
        counts[0] += 1
    if isinstance(res.get("birthDate"), str):
        if suppress_dob:
            res.pop("birthDate", None)
        else:
            res["birthDate"] = dob_to_year(res["birthDate"])
        counts[0] += 1
        counts[1] += 1
    if isinstance(res.get("address"), list):
        for addr in res["address"]:
            if isinstance(addr, dict):
                ih, gh = _generalize_fhir_address(addr, pin_pfx)
                counts[0] += ih
                counts[1] += gh
    if not is_rel and isinstance(res.get("contact"), list):
        for ct in res["contact"]:
            if not isinstance(ct, dict):
                continue
            if "name" in ct:
                ct["name"] = {"text": "[RELATIVE]"}
                counts[0] += 1
            if "telecom" in ct:
                ct["telecom"] = []
                counts[0] += 1
            if isinstance(ct.get("address"), dict):
                ih, gh = _generalize_fhir_address(ct["address"], pin_pfx)
                counts[0] += ih
                counts[1] += gh


def _sanitize_fhir_resource(
    res: dict,
    cur_psn: str | None,
    cur_token: str,
    cur_sdays: int,
    policy: dict,
    registry: DatasetRegistry | None,
    pin_pfx: int,
    patient_ref_tokens: dict[str, str],
    surf_tokens: set[str],
    reg_mrns: set[str] | None,
    counts: list[int],
    suppress_dob: bool = False,
    apply_prompt_firewall: bool = False,
) -> dict:
    """Sanitize a FHIR resource and any contained child resources recursively."""
    res = _shift_fhir_dates(res, cur_sdays)
    rt = res.get("resourceType", "")
    _scrub_nested_narratives_and_notes(
        res, cur_psn, cur_token, cur_sdays, policy, registry, patient_ref_tokens, counts,
        suppress_dob=suppress_dob, apply_prompt_firewall=apply_prompt_firewall,
    )

    if isinstance(res.get("meta"), dict) and isinstance(res["meta"].get("source"), str):
        res["meta"]["source"], mh = sanitize_metadata_str(
            res["meta"]["source"],
            lambda s: clean_text_with_arbitration(s, registry=registry),
            extra_tokens=surf_tokens,
            mrns=reg_mrns,
        )
        counts[0] += mh

    if rt not in ("Practitioner", "Organization") and isinstance(res.get("extension"), list):
        _sanitize_fhir_extensions(
            res["extension"], policy, registry, pin_pfx, counts,
            apply_prompt_firewall=apply_prompt_firewall,
        )

    if rt in ("Patient", "RelatedPerson"):
        _sanitize_fhir_person_fields(res, rt, cur_token, policy, registry, pin_pfx, counts, suppress_dob=suppress_dob)
    elif rt == "Encounter":
        if "identifier" in res:
            res["identifier"] = [{"value": "[IPD]"}]
            counts[0] += 1
    elif rt == "DocumentReference":
        for cont in res.get("content") or []:
            att = cont.get("attachment") if isinstance(cont, dict) else None
            if isinstance(att, dict) and isinstance(att.get("data"), str):
                def _clean_docref(raw_txt: str, _psn=cur_psn, _sd=cur_sdays, _sup=suppress_dob, _fw=apply_prompt_firewall) -> tuple[str, int]:
                    src_txt = raw_txt
                    fw_hits = 0
                    if _fw:
                        from src.security.prompt_firewall import scan_and_neutralize_text  # noqa: PLC0415
                        fw = scan_and_neutralize_text(src_txt)
                        src_txt = fw.sanitized_text
                        fw_hits = fw.threats_detected
                    ct, ih, gh = sanitize_embedded_text(
                        src_txt, _psn, _sd, policy, registry=registry, insert_psn_header=False, suppress_dob=_sup
                    )
                    counts[1] += gh
                    return ct, ih + fw_hits

                b64_c, ok, bh = decode_and_sanitize_base64(att["data"], _clean_docref)
                if ok:
                    att["data"] = b64_c
                    counts[0] += bh

    if isinstance(res.get("contained"), list):
        res["contained"] = [
            _sanitize_fhir_resource(
                cres, cur_psn, cur_token, cur_sdays, policy, registry, pin_pfx,
                patient_ref_tokens, surf_tokens, reg_mrns, counts,
                suppress_dob=suppress_dob, apply_prompt_firewall=apply_prompt_firewall,
            )
            if isinstance(cres, dict) else cres
            for cres in res["contained"]
        ]
    return res


def sanitize_fhir_bundle(
    bundle: dict,
    rel_out: str,
    psn: str | None,
    psn_key: bytes,
    shift_fn: Callable[[str], int],
    policy: dict,
    extra_tokens: set[str] | None = None,
    registry: DatasetRegistry | None = None,
    patient_psns: dict[str, str | None] | None = None,
    suppress_dob_locs: set[str] | None = None,
    loc_age_specs: dict[str, tuple[int, int]] | None = None,
    apply_prompt_firewall: bool = False,
    apply_pediatric_gate: bool = False,
    pediatric_purpose: str = "research",
    parental_consent_tokens: dict[str, dict] | None = None,
) -> tuple[str, list[dict], int, int]:
    """Sanitize single-patient or multi-patient FHIR R4 Bundle via raw JSON tree walk preserving R4 validity.

    Optional lazy-loaded hooks (default False for fast cold boot and backward compatibility):
      - `apply_prompt_firewall`: runs A15 prompt-injection & stealth-Unicode firewall on narrative/note/attachment text.
      - `apply_pediatric_gate`: evaluates DPDP Section 9 / Rule 10 pediatric gate on Patient entries before DOB stripping
        and tags blocked minor entries with `meta.security` + `dpdp-pediatric-gate` extension.
    """
    bundle_sdays = shift_fn(psn if psn else f"fhir|{rel_out}")
    counts = [0, 0]  # [ident_count, gen_count]
    pin_pfx = int(policy.get("pin_prefix_digits", 3))
    default_psn_token = psn if psn else "[PERSON]"
    surf_tokens = (extra_tokens or set()) | (registry.surface_tokens if registry else set())
    reg_mrns = registry.mrns if registry else None

    # Build deterministic HMAC id/reference map across Bundle + entry resources
    id_map: dict[str, str] = {}
    if isinstance(bundle.get("id"), str):
        id_map[bundle["id"]] = _hmac_uuid(psn_key, f"bundle:{bundle['id']}")
    for ent in bundle.get("entry") or []:
        if not isinstance(ent, dict):
            continue
        res = ent.get("resource")
        if isinstance(res, dict) and isinstance(res.get("id"), str):
            old_id = res["id"]
            new_id = _hmac_uuid(psn_key, old_id)
            rt = res.get("resourceType", "")
            id_map[old_id] = new_id
            id_map[f"urn:uuid:{old_id}"] = f"urn:uuid:{new_id}"
            if rt:
                id_map[f"{rt}/{old_id}"] = f"{rt}/{new_id}"
        if isinstance(ent.get("fullUrl"), str) and ent["fullUrl"] not in id_map:
            fu = ent["fullUrl"]
            if fu.startswith("urn:uuid:"):
                id_map[fu] = f"urn:uuid:{_hmac_uuid(psn_key, fu)}"

    # Deep copy + remap IDs/refs
    out = _remap_references(json.loads(json.dumps(bundle)), id_map)

    # Identify all Patient entries to support both single-patient (loc='doc') and multi-patient (loc='/entry/N') Bundles
    entries = out.get("entry") or []
    pt_indices = [
        idx for idx, ent in enumerate(entries)
        if isinstance(ent, dict) and isinstance(ent.get("resource"), dict) and ent["resource"].get("resourceType") == "Patient"
    ]
    is_multi = len(pt_indices) >= 2

    # Build per-patient context: (pt_psn, pt_token, pt_sdays) keyed by entry index AND by remapped Patient references
    entry_pt_ctx: dict[int, tuple[str | None, str, int]] = {}
    ref_to_pt_ctx: dict[str, tuple[str | None, str, int]] = {}
    patient_ref_tokens: dict[str, str] = {}

    for idx in pt_indices:
        ent = entries[idx]
        res = ent["resource"]
        if is_multi:
            loc = f"/entry/{idx}"
            pt_psn = patient_psns.get(loc) if patient_psns else None
            pt_token = pt_psn if pt_psn else "[PERSON]"
            pt_sdays = shift_fn(pt_psn if pt_psn else f"fhir|{rel_out}|{loc}")
        else:
            pt_psn = psn
            pt_token = default_psn_token
            pt_sdays = bundle_sdays
        ctx = (pt_psn, pt_token, pt_sdays)
        entry_pt_ctx[idx] = ctx
        if ent.get("fullUrl"):
            ref_to_pt_ctx[str(ent["fullUrl"])] = ctx
            patient_ref_tokens[str(ent["fullUrl"])] = pt_token
        if res.get("id"):
            ref_to_pt_ctx[f"Patient/{res['id']}"] = ctx
            patient_ref_tokens[f"Patient/{res['id']}"] = pt_token

    # Remap contained[] local IDs deterministically per entry (eliminates PII in contained.id & prevents cross-entry #id collisions)
    def _remap_hash_refs(node, ref_map: dict[str, str]):
        if not ref_map:
            return node
        if isinstance(node, dict):
            for rk, rv in list(node.items()):
                if rk == "reference" and isinstance(rv, str) and rv in ref_map:
                    node[rk] = ref_map[rv]
                elif isinstance(rv, (dict, list)):
                    _remap_hash_refs(rv, ref_map)
        elif isinstance(node, list):
            for x in node:
                _remap_hash_refs(x, ref_map)
        return node

    cid_counts: dict[str, int] = {}
    for ent in entries:
        res = ent.get("resource") if isinstance(ent, dict) else None
        if not isinstance(res, dict):
            continue
        seen_in_entry: set[str] = set()
        for cres in res.get("contained") or []:
            if isinstance(cres, dict) and isinstance(cres.get("id"), str) and cres["id"].strip():
                cid = cres["id"].strip().lstrip("#")
                if cid not in seen_in_entry:
                    seen_in_entry.add(cid)
                    cid_counts[cid] = cid_counts.get(cid, 0) + 1

    entry_local_ref_map: dict[int, dict[str, str]] = {}
    entry_local_tokens: dict[int, dict[str, str]] = {}
    unique_contained_ref_map: dict[str, str] = {}
    unique_contained_tokens: dict[str, str] = {}
    for idx, ent in enumerate(entries):
        res = ent.get("resource") if isinstance(ent, dict) else None
        if not isinstance(res, dict):
            continue
        parent_ctx = entry_pt_ctx.get(idx) or (psn, default_psn_token, bundle_sdays)
        l_ref_map: dict[str, str] = {}
        l_tokens: dict[str, str] = {}
        for cidx, cres in enumerate(res.get("contained") or []):
            if not isinstance(cres, dict) or not isinstance(cres.get("id"), str) or not cres["id"].strip():
                continue
            old_cid = cres["id"].strip().lstrip("#")
            has_cid_pii = component_has_pii(old_cid, extra_tokens=surf_tokens, mrns=reg_mrns) or (
                clean_text_with_arbitration(old_cid, registry=registry)[1] > 0
            )
            if has_cid_pii:
                new_cid = f"c-{_hmac_uuid(psn_key, f'contained:{idx}:{cidx}:{old_cid}')[:12]}"
                cres["id"] = new_cid
                l_ref_map[f"#{old_cid}"] = f"#{new_cid}"
                counts[0] += 1
            else:
                new_cid = old_cid
            crt = cres.get("resourceType")
            tok: str | None = None
            if crt == "Patient":
                tok = parent_ctx[1]
            elif crt == "RelatedPerson":
                tok = "[RELATIVE]"
            if tok is not None:
                l_tokens[f"#{new_cid}"] = tok
            if cid_counts.get(old_cid, 0) == 1:
                if has_cid_pii:
                    unique_contained_ref_map[f"#{old_cid}"] = f"#{new_cid}"
                if tok is not None:
                    unique_contained_tokens[f"#{new_cid}"] = tok
                if crt == "Patient":
                    ref_to_pt_ctx[f"#{new_cid}"] = parent_ctx
        if l_ref_map:
            entry_local_ref_map[idx] = l_ref_map
        if l_tokens:
            entry_local_tokens[idx] = l_tokens

    # Shift top-level Bundle dates (timestamp, meta.lastUpdated)
    for dk in _FHIR_DATE_KEYS:
        if isinstance(out.get(dk), str):
            out[dk] = shift_iso_str(out[dk], bundle_sdays)
    if isinstance(out.get("meta"), dict):
        if isinstance(out["meta"].get("lastUpdated"), str):
            out["meta"]["lastUpdated"] = shift_iso_str(out["meta"]["lastUpdated"], bundle_sdays)
        for mk, mv in list(out["meta"].items()):
            if mk in ("lastUpdated", "versionId", "profile", "security", "tag"):
                continue
            if isinstance(mv, str):
                out["meta"][mk], mh = sanitize_metadata_str(
                    mv,
                    lambda s: clean_text_with_arbitration(s, registry=registry),
                    extra_tokens=surf_tokens,
                    mrns=reg_mrns,
                )
                counts[0] += mh
    if isinstance(out.get("identifier"), dict) and isinstance(out["identifier"].get("value"), str):
        out["identifier"]["value"] = out.get("id", "[ID]")
        counts[0] += 1

    blocked_pt_decisions: dict[str, dict] = {}
    blocked_loc_decisions: dict[str, dict] = {}
    for idx, ent in enumerate(entries):
        if not isinstance(ent, dict):
            continue
        res = ent.get("resource")
        if not isinstance(res, dict):
            continue
        rt = res.get("resourceType", "")

        eff_hash_map = {**unique_contained_ref_map, **entry_local_ref_map.get(idx, {})}
        if eff_hash_map:
            _remap_hash_refs(res, eff_hash_map)

        # Resolve per-entry patient context (supports multi-patient Bundles!)
        if idx in entry_pt_ctx:
            cur_psn, cur_token, cur_sdays = entry_pt_ctx[idx]
            cur_loc = f"/entry/{idx}" if is_multi else "doc"
        elif is_multi:
            found_ctx = _find_patient_ref_in_node(res, ref_to_pt_ctx)
            cur_psn, cur_token, cur_sdays = found_ctx if found_ctx is not None else (None, "[PERSON]", bundle_sdays)
            cur_loc = next((f"/entry/{pi}" for pi, pctx in entry_pt_ctx.items() if pctx is found_ctx), "doc") if found_ctx else "doc"
        else:
            cur_psn, cur_token, cur_sdays = psn, default_psn_token, bundle_sdays
            cur_loc = "doc"

        cur_sup = bool(suppress_dob_locs and cur_loc in suppress_dob_locs)
        cur_aspec = loc_age_specs.get(cur_loc) if loc_age_specs else None
        eff_policy = (
            {**policy, "age_band_years": cur_aspec[0], "elderly_open_band": cur_aspec[1]}
            if cur_aspec else policy
        )
        eff_ref_tokens = {**patient_ref_tokens, **unique_contained_tokens, **entry_local_tokens.get(idx, {})}

        # Evaluate DPDP Section 9 Pediatric Gate BEFORE birthDate is generalized/suppressed
        ped_decision: dict | None = None
        if apply_pediatric_gate and rt == "Patient":
            from src.security.pediatric_gate import evaluate_pediatric_gate  # noqa: PLC0415
            raw_dob = res.get("birthDate") if isinstance(res.get("birthDate"), str) else None
            consent_tok = None
            if parental_consent_tokens:
                consent_tok = parental_consent_tokens.get(cur_psn or "") or parental_consent_tokens.get(cur_token)
            ped_decision = evaluate_pediatric_gate(
                age=None,
                dob_iso=raw_dob,
                purpose=pediatric_purpose,
                child_psn=cur_token,
                signing_key=psn_key,
                parental_consent_token=consent_tok,
            )
            if not ped_decision["allowed"]:
                blocked_loc_decisions[cur_loc] = ped_decision
                if isinstance(res.get("id"), str):
                    blocked_pt_decisions[f"Patient/{res['id']}"] = ped_decision

        ent["resource"] = _sanitize_fhir_resource(
            res, cur_psn, cur_token, cur_sdays, eff_policy, registry, pin_pfx,
            eff_ref_tokens, surf_tokens, reg_mrns, counts,
            suppress_dob=cur_sup, apply_prompt_firewall=apply_prompt_firewall,
        )

        if ped_decision is not None:
            r_out = ent["resource"]
            meta = r_out.setdefault("meta", {})
            sec = meta.setdefault("security", [])
            if isinstance(sec, list):
                sec.append({
                    "system": "https://raksha.local/dpdp-pediatric-gate",
                    "code": ped_decision["action"],
                    "display": ped_decision["reason"],
                })
            exts = r_out.setdefault("extension", [])
            if isinstance(exts, list):
                exts.append({
                    "url": "https://raksha.local/fhir/StructureDefinition/dpdp-pediatric-gate",
                    "valueString": f"{ped_decision['action']}:{ped_decision['reason']}",
                })
            if not ped_decision["allowed"]:
                r_out.pop("text", None)
                r_out.pop("birthDate", None)
                counts[0] += 1

    # Propagate pediatric HARD_BLOCK tags to sibling resources referencing blocked minors
    if blocked_pt_decisions or blocked_loc_decisions:
        def _ref_hits_blocked(node) -> dict | None:
            if isinstance(node, dict):
                ref = node.get("reference")
                if isinstance(ref, str) and ref in blocked_pt_decisions:
                    return blocked_pt_decisions[ref]
                for v in node.values():
                    if isinstance(v, (dict, list)):
                        hit = _ref_hits_blocked(v)
                        if hit is not None:
                            return hit
            elif isinstance(node, list):
                for item in node:
                    hit = _ref_hits_blocked(item)
                    if hit is not None:
                        return hit
            return None

        for ent in entries:
            if not isinstance(ent, dict):
                continue
            r_out = ent.get("resource")
            if not isinstance(r_out, dict) or r_out.get("resourceType") == "Patient":
                continue
            b_dec = _ref_hits_blocked(r_out)
            if b_dec is None and not is_multi and "doc" in blocked_loc_decisions:
                b_dec = blocked_loc_decisions["doc"]
            if b_dec is not None:
                meta = r_out.setdefault("meta", {})
                sec = meta.setdefault("security", [])
                if isinstance(sec, list):
                    sec.append({
                        "system": "https://raksha.local/dpdp-pediatric-gate",
                        "code": b_dec["action"],
                        "display": b_dec["reason"],
                    })
                exts = r_out.setdefault("extension", [])
                if isinstance(exts, list):
                    exts.append({
                        "url": "https://raksha.local/fhir/StructureDefinition/dpdp-pediatric-gate",
                        "valueString": f"{b_dec['action']}:{b_dec['reason']}",
                    })

    if is_multi:
        records_out = [
            {"file": f"sanitized/{rel_out}", "loc": f"/entry/{idx}", "patient": entry_pt_ctx[idx][0]}
            for idx in pt_indices
        ]
    else:
        records_out = [{"file": f"sanitized/{rel_out}", "loc": "doc", "patient": psn}]
    return json.dumps(out, ensure_ascii=False, indent=2) + "\n", records_out, counts[0], counts[1]
