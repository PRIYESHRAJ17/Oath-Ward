"""Transparent ABDM HIP/HIU, Bahmni/e-Hospital & NHCX Claims FHIR R4 Reverse Proxy (Layer 1).

Intercepts live FHIR R4 HTTP JSON requests (`GET`, `PUT`, `POST`) across `Bundle`, `Patient`,
`RelatedPerson`, `Encounter`, `Claim`, `DiagnosticReport`, `Condition`, and `Observation`,
enforces DPDP Section 9 pediatric smart gate, delegates core FHIR R4 scrubbing (including
`contained[]`, `RelatedPerson`, base64 attachments, narratives, and A15 prompt firewall) to
`src/sanitize/fhir.py`, enforces an SSRF allowlist guard on `upstream_url`, and optionally
relays sanitized payloads over HTTPS/mTLS with `Authorization: Bearer` forwarding.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import socket
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.privacy import shift_days_for_key
from src.protocols.iomt_defense import IoMTIntrusionGuard
from src.pseudonym import issue_psn
from src.sanitize.fhir import sanitize_fhir_bundle
from src.sanitize.text import sanitize_embedded_text
from src.secure import derive_keys
from src.security.pediatric_gate import evaluate_pediatric_gate
from src.security.prompt_firewall import scan_and_neutralize_text

_LOGGER = logging.getLogger(__name__)

_CLOUD_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "100.100.100.200",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "fd00:ec2::254",
})
_CLOUD_METADATA_IPS = frozenset({
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("100.100.100.200"),
    ipaddress.ip_address("fd00:ec2::254"),
})
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


class SSRFBlockedError(ValueError):
    """Raised when an upstream URL violates the SSRF allowlist or network-safety guard."""


def _hkdf_sha256(ikm: bytes, info: bytes, length: int = 32) -> bytes:
    prk = hmac.new(b"\x00" * 32, ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def _resolve_secret(
    secret_bytes: bytes | None = None,
    secret_key: bytes | str | None = None,
    *,
    purpose: str = "abdm-fhir-proxy",
) -> bytes:
    """Resolve explicit secret or derive via HKDF from env, else fresh CSPRNG (zero hardcoded literals)."""
    if secret_bytes is not None:
        return bytes(secret_bytes)
    if secret_key is not None:
        raw = secret_key.encode("utf-8") if isinstance(secret_key, str) else bytes(secret_key)
        if not raw:
            raise ValueError("secret_key must not be empty.")
        return raw
    env_master = os.environ.get("OATHWARD_MASTER_KEY", "").strip()
    env_raksha = os.environ.get("RAKSHA_SECRET", "").strip()
    base = (env_master or env_raksha).encode("utf-8") if (env_master or env_raksha) else None
    if base is not None:
        return _hkdf_sha256(base, f"OathWard-Protocol-{purpose}-v1".encode("utf-8"), length=32)
    return secrets.token_bytes(32)


def _parse_allowed_hosts(allowed_hosts: set[str] | list[str] | tuple[str, ...] | None) -> set[str]:
    out: set[str] = set()
    if allowed_hosts:
        for h in allowed_hosts:
            norm = str(h).strip().lower().strip("[]").rstrip(".")
            if norm:
                out.add(norm)
    env_raw = os.environ.get("OATHWARD_FHIR_ALLOWED_UPSTREAMS", "").strip()
    if env_raw:
        for part in env_raw.split(","):
            norm = part.strip().lower().strip("[]").rstrip(".")
            if norm:
                out.add(norm)
    return out


def _check_ip_safety(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    host_label: str,
    allow_private_targets: bool,
    explicitly_allowlisted: bool,
) -> None:
    effective_ip: ipaddress.IPv4Address | ipaddress.IPv6Address = ip_obj
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        effective_ip = ip_obj.ipv4_mapped

    if effective_ip in _CLOUD_METADATA_IPS or ip_obj in _CLOUD_METADATA_IPS:
        raise SSRFBlockedError(f"SSRF blocked cloud metadata IP: {host_label}")
    if effective_ip.is_link_local or ip_obj.is_link_local:
        raise SSRFBlockedError(f"SSRF blocked link-local address: {host_label}")
    if effective_ip.is_multicast or effective_ip.is_unspecified:
        raise SSRFBlockedError(f"SSRF blocked non-routable address: {host_label}")
    is_cgnat = isinstance(effective_ip, ipaddress.IPv4Address) and effective_ip in _CGNAT_NETWORK
    if effective_ip.is_private or effective_ip.is_loopback or effective_ip.is_reserved or is_cgnat:
        if not (allow_private_targets or explicitly_allowlisted):
            raise SSRFBlockedError(
                f"SSRF blocked private/loopback target '{host_label}'; pass allow_private_upstream=True or allowlist explicitly."
            )


def validate_upstream_url_with_metadata(
    url: str,
    *,
    allow_private_targets: bool = False,
    allowed_hosts: set[str] | list[str] | tuple[str, ...] | None = None,
    resolve_dns: bool = True,
    strict_dns: bool = False,
) -> dict[str, Any]:
    """Validate an upstream FHIR URL against SSRF rules and return honest DNS-check metadata.

    When `strict_dns=False` (default for air-gapped hospitals), DNS resolution failures on
    `(socket.gaierror, OSError)` are logged and reported transparently via
    `dns_check_skipped=True` and `dns_status="skipped_offline"`.
    When `strict_dns=True`, DNS resolution failures raise `SSRFBlockedError`.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFBlockedError("upstream_url must be a non-empty http/https URL.")
    raw = url.strip()
    if any(ch.isspace() or ord(ch) < 0x20 for ch in raw):
        raise SSRFBlockedError("upstream_url contains whitespace or control characters.")

    parsed = urllib.parse.urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise SSRFBlockedError(f"SSRF blocked unsupported URL scheme '{scheme or '<empty>'}'.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SSRFBlockedError("SSRF blocked embedded credentials in upstream_url.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("upstream_url is missing a valid hostname.")
    if "%" in host:
        raise SSRFBlockedError("SSRF blocked IPv6 zone identifier in upstream_url.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise SSRFBlockedError("upstream_url contains an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise SSRFBlockedError("upstream_url port out of range.")

    allow_set = _parse_allowed_hosts(allowed_hosts)
    explicitly_allowlisted = host in allow_set

    if host in _CLOUD_METADATA_HOSTS:
        raise SSRFBlockedError(f"SSRF blocked cloud metadata host '{host}'.")

    # If an explicit host allowlist was configured, reject unlisted hosts before any network resolution
    if allow_set and not explicitly_allowlisted:
        raise SSRFBlockedError(f"Host '{host}' is not in the configured upstream allowlist.")

    if host == "localhost" or host.endswith(".localhost"):
        if not (allow_private_targets or explicitly_allowlisted):
            raise SSRFBlockedError(
                f"SSRF blocked loopback host '{host}'; pass allow_private_upstream=True or allowlist explicitly."
            )
        return {
            "url": raw,
            "dns_check_skipped": False,
            "dns_status": "not_required_localhost",
            "resolved_ips": [],
            "strict_dns": bool(strict_dns),
        }

    # Check IP literals directly (standard IPv4/IPv6 plus legacy decimal/hex/octal IPv4)
    try:
        ip_obj = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        _check_ip_safety(
            ip_obj,
            host_label=host,
            allow_private_targets=allow_private_targets,
            explicitly_allowlisted=explicitly_allowlisted,
        )
        return {
            "url": raw,
            "dns_check_skipped": False,
            "dns_status": "not_required_ip_literal",
            "resolved_ips": [str(ip_obj)],
            "strict_dns": bool(strict_dns),
        }

    try:
        packed_v4 = socket.inet_aton(host)
    except OSError:
        packed_v4 = None
    if packed_v4 is not None:
        ip_v4 = ipaddress.IPv4Address(packed_v4)
        _check_ip_safety(
            ip_v4,
            host_label=f"{host}->{ip_v4}",
            allow_private_targets=allow_private_targets,
            explicitly_allowlisted=explicitly_allowlisted,
        )
        return {
            "url": raw,
            "dns_check_skipped": False,
            "dns_status": "not_required_ip_literal",
            "resolved_ips": [str(ip_v4)],
            "strict_dns": bool(strict_dns),
        }

    # Optional DNS resolution check to catch domains resolving to metadata/link-local/RFC1918
    if not resolve_dns:
        return {
            "url": raw,
            "dns_check_skipped": True,
            "dns_status": "disabled_by_caller",
            "resolved_ips": [],
            "strict_dns": bool(strict_dns),
        }

    resolved_ips: list[str] = []
    try:
        infos = socket.getaddrinfo(host, port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
        for _fam, _stype, _proto, _canon, sockaddr in infos:
            if isinstance(sockaddr, tuple) and sockaddr:
                res_ip_str = str(sockaddr[0]).split("%", 1)[0]
                try:
                    res_ip = ipaddress.ip_address(res_ip_str)
                except ValueError:
                    continue
                _check_ip_safety(
                    res_ip,
                    host_label=f"{host}->{res_ip_str}",
                    allow_private_targets=allow_private_targets,
                    explicitly_allowlisted=explicitly_allowlisted,
                )
                if res_ip_str not in resolved_ips:
                    resolved_ips.append(res_ip_str)
    except SSRFBlockedError:
        raise
    except (socket.gaierror, OSError) as exc:
        if strict_dns:
            raise SSRFBlockedError(f"SSRF strict DNS check failed for host '{host}': {exc}") from exc
        # Offline / airgapped / unresolvable DNS name passes syntactic & allowlist checks transparently
        _LOGGER.debug("Offline/unresolvable DNS check skipped for %s: %s", host, exc)
        return {
            "url": raw,
            "dns_check_skipped": True,
            "dns_status": "skipped_offline",
            "resolved_ips": [],
            "strict_dns": False,
        }

    if not resolved_ips:
        if strict_dns:
            raise SSRFBlockedError(f"SSRF strict DNS check returned no IP addresses for host '{host}'.")
        return {
            "url": raw,
            "dns_check_skipped": True,
            "dns_status": "skipped_empty_dns",
            "resolved_ips": [],
            "strict_dns": False,
        }

    return {
        "url": raw,
        "dns_check_skipped": False,
        "dns_status": "resolved",
        "resolved_ips": resolved_ips,
        "strict_dns": bool(strict_dns),
    }


def validate_upstream_url(
    url: str,
    *,
    allow_private_targets: bool = False,
    allowed_hosts: set[str] | list[str] | tuple[str, ...] | None = None,
    resolve_dns: bool = True,
    strict_dns: bool = False,
) -> str:
    """Validate an upstream FHIR URL against SSRF rules (scheme, creds, link-local, metadata, RFC1918)."""
    meta = validate_upstream_url_with_metadata(
        url,
        allow_private_targets=allow_private_targets,
        allowed_hosts=allowed_hosts,
        resolve_dns=resolve_dns,
        strict_dns=strict_dns,
    )
    return str(meta["url"])


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail closed on HTTP redirects so upstream 3xx cannot pivot into metadata/SSRF targets."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise SSRFBlockedError(f"SSRF blocked HTTP {code} redirect from upstream.")


def _build_ssl_context(
    *,
    tls_ca_cert: str | Path | None = None,
    tls_client_cert: str | Path | None = None,
    tls_client_key: str | Path | None = None,
) -> ssl.SSLContext | None:
    if tls_ca_cert is None and tls_client_cert is None and tls_client_key is None:
        return None
    ctx = ssl.create_default_context(cafile=str(tls_ca_cert) if tls_ca_cert else None)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if tls_client_cert:
        ctx.load_cert_chain(
            certfile=str(tls_client_cert),
            keyfile=str(tls_client_key) if tls_client_key else None,
        )
    return ctx


def _estimate_age_from_dob(birth_date: str, ref_year: int | None = None) -> int | None:
    s = str(birth_date or "").strip()
    if len(s) >= 4 and s[:4].isdigit():
        yr = ref_year if ref_year is not None else dt.date.today().year
        return max(0, yr - int(s[:4]))
    return None


def _collect_all_resources(root: dict[str, Any]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    if root.get("resourceType") == "Bundle" and isinstance(root.get("entry"), list):
        bases = [
            e["resource"]
            for e in root["entry"]
            if isinstance(e, dict) and isinstance(e.get("resource"), dict)
        ]
    else:
        bases = [root]
    for res in bases:
        collected.append(res)
        if isinstance(res.get("contained"), list):
            for cres in res["contained"]:
                if isinstance(cres, dict):
                    collected.append(cres)
    return collected


def _collect_declared_phi_tokens(resources: list[dict[str, Any]]) -> list[str]:
    """Collect declared Patient/RelatedPerson names, phones, and identifiers across top-level & contained[]."""
    import regex as re  # noqa: PLC0415

    tokens: set[str] = set()
    for res in resources:
        rtype = res.get("resourceType", "")
        if rtype not in ("Patient", "RelatedPerson"):
            continue
        for n_item in res.get("name") or []:
            if not isinstance(n_item, dict):
                continue
            full = str(n_item.get("text") or "").strip()
            if not full:
                parts = [str(g) for g in (n_item.get("given") or [])]
                if n_item.get("family"):
                    parts.append(str(n_item["family"]))
                full = " ".join(parts).strip()
            if len(full) >= 3:
                tokens.add(full)
            for tok in re.split(r"[\s,]+", full):
                ts = tok.strip()
                if len(ts) >= 3:
                    tokens.add(ts)
        for tel in res.get("telecom") or []:
            if isinstance(tel, dict) and tel.get("value"):
                tv = str(tel["value"]).strip()
                if len(tv) >= 5:
                    tokens.add(tv)
        for ident in res.get("identifier") or []:
            if isinstance(ident, dict) and ident.get("value"):
                iv = str(ident["value"]).strip()
                if len(iv) >= 5:
                    tokens.add(iv)
    return sorted(tokens, key=len, reverse=True)


def _scrub_declared_tokens(text: str, declared_tokens: list[str] | None) -> tuple[str, int]:
    if not text or not declared_tokens:
        return text, 0
    import regex as re  # noqa: PLC0415

    out = text
    hits = 0
    for tok in declared_tokens:
        pat = re.compile(r"(?i)(?<![\p{L}\p{M}\p{N}])" + re.escape(tok) + r"(?![\p{L}\p{M}\p{N}])")
        if pat.search(out):
            out = pat.sub("[PERSON]", out)
            hits += 1
    return out, hits


def _post_scrub_protocol_resources(
    res: dict[str, Any],
    psn: str,
    shift_days: int,
    policy: dict[str, Any],
    declared_tokens: list[str] | None = None,
) -> int:
    """Protocol-level NHCX Claim/Coverage/RelatedPerson post-scrub on top of `src/sanitize/fhir.py`."""
    scrubbed = 0
    rtype = res.get("resourceType", "")

    if rtype == "Patient":
        if "id" not in res or not str(res["id"]).strip():
            res["id"] = psn
        if "name" in res:
            res["name"] = [{"text": "[PERSON]"}]
            scrubbed += 1
        if "telecom" in res:
            res.pop("telecom", None)
            scrubbed += 1
        if "contact" in res:
            res.pop("contact", None)
            scrubbed += 1
        if "photo" in res:
            res.pop("photo", None)
            scrubbed += 1
    elif rtype == "RelatedPerson":
        res["id"] = f"REL-{psn}"
        if "name" in res:
            res["name"] = [{"text": "[RELATIVE]"}]
            scrubbed += 1
        for drop_k in ("telecom", "address", "photo", "birthDate", "identifier"):
            if drop_k in res:
                res.pop(drop_k, None)
                scrubbed += 1
        if isinstance(res.get("patient"), dict):
            res["patient"] = {"reference": f"Patient/{psn}"}
            scrubbed += 1
    elif rtype == "Coverage":
        res["id"] = f"COV-{psn}"
        for k in ("subscriberId", "identifier"):
            if k in res:
                res[k] = (
                    [{"system": "https://oathward.in/nhcx-coverage", "value": f"COV-{psn}"}]
                    if k == "identifier"
                    else f"COV-{psn}"
                )
                scrubbed += 1
        for rk in ("beneficiary", "subscriber", "policyHolder"):
            if isinstance(res.get(rk), dict):
                res[rk] = {"reference": f"Patient/{psn}"}
                scrubbed += 1
    elif rtype == "Claim":
        if "identifier" in res:
            res["identifier"] = [{"system": "https://oathward.in/nhcx-claim", "value": f"CLM-{psn}"}]
            scrubbed += 1
        if isinstance(res.get("insurance"), list):
            for ins in res["insurance"]:
                if isinstance(ins, dict):
                    if "coverage" in ins:
                        ins["coverage"] = {"reference": f"Coverage/COV-{psn}"}
                        scrubbed += 1
                    if "preAuthRef" in ins:
                        ins["preAuthRef"] = [f"PRE-{psn}"]
                        scrubbed += 1
        if isinstance(res.get("supportingInfo"), list):
            for si in res["supportingInfo"]:
                if isinstance(si, dict) and isinstance(si.get("valueString"), str):
                    fw = scan_and_neutralize_text(si["valueString"])
                    cleaned, _, _ = sanitize_embedded_text(
                        fw.sanitized_text, psn, shift_days, policy, insert_psn_header=False
                    )
                    cleaned, tok_hits = _scrub_declared_tokens(cleaned, declared_tokens)
                    si["valueString"] = cleaned
                    scrubbed += 1 + tok_hits

    if isinstance(res.get("note"), list):
        for nt in res["note"]:
            if isinstance(nt, dict) and isinstance(nt.get("text"), str):
                cleaned_n, tok_hits = _scrub_declared_tokens(nt["text"], declared_tokens)
                if tok_hits:
                    nt["text"] = cleaned_n
                    scrubbed += tok_hits

    if isinstance(res.get("text"), dict) and isinstance(res["text"].get("div"), str):
        cleaned_d, tok_hits = _scrub_declared_tokens(res["text"]["div"], declared_tokens)
        if tok_hits:
            res["text"]["div"] = cleaned_d
            scrubbed += tok_hits

    if rtype not in ("Patient", "RelatedPerson", "Practitioner", "Organization"):
        for ftxt_key in ("valueString", "conclusion", "description"):
            if isinstance(res.get(ftxt_key), str):
                cleaned_f, tok_hits = _scrub_declared_tokens(res[ftxt_key], declared_tokens)
                if tok_hits:
                    res[ftxt_key] = cleaned_f
                    scrubbed += tok_hits
        if isinstance(res.get("code"), dict) and isinstance(res["code"].get("text"), str):
            cleaned_c, tok_hits = _scrub_declared_tokens(res["code"]["text"], declared_tokens)
            if tok_hits:
                res["code"]["text"] = cleaned_c
                scrubbed += tok_hits

    for ref_key in ("subject", "patient", "beneficiary"):
        if isinstance(res.get(ref_key), dict) and ("reference" in res[ref_key] or "display" in res[ref_key]):
            ref_s = str(res[ref_key].get("reference") or "")
            if not ref_s.startswith("#"):
                res[ref_key] = {"reference": f"Patient/{psn}"}
            elif "display" in res[ref_key]:
                res[ref_key]["display"] = psn
            scrubbed += 1

    if isinstance(res.get("contained"), list):
        for cres in res["contained"]:
            if isinstance(cres, dict):
                scrubbed += _post_scrub_protocol_resources(
                    cres, psn, shift_days, policy, declared_tokens=declared_tokens
                )

    return scrubbed


def sanitize_fhir_r4_payload(
    fhir_obj: dict[str, Any],
    secret_bytes: bytes | None = None,
    *,
    secret_key: bytes | str | None = None,
    purpose: str = "clinical_care",
    parental_consent_token: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sanitize an ABDM/NHCX/Bahmni FHIR R4 resource or Bundle in-flight via `src/sanitize/fhir.py`."""
    if not isinstance(fhir_obj, dict):
        raise ValueError("fhir_obj must be a JSON object.")
    resolved_secret = _resolve_secret(secret_bytes, secret_key, purpose="abdm-fhir-sanitize")
    keys = derive_keys(resolved_secret)
    eff_policy = dict(policy or {})
    out = copy.deepcopy(fhir_obj)

    resources = _collect_all_resources(out)
    declared_phi_tokens = _collect_declared_phi_tokens(resources)

    # Identify primary patient anchor & evaluate DPDP Section 9 gate across ALL Patient resources (incl. contained[])
    anchor = "fhir-anon"
    patients_to_check: list[tuple[str | None, int | None]] = []
    for res in resources:
        if res.get("resourceType") == "Patient":
            if anchor == "fhir-anon":
                ids = res.get("identifier") or []
                if isinstance(ids, list) and ids and isinstance(ids[0], dict) and ids[0].get("value"):
                    anchor = f"fhir:{ids[0]['value']}"
                elif res.get("id"):
                    anchor = f"fhir:{res['id']}"
            dob_val = str(res["birthDate"]) if res.get("birthDate") else None
            age_val = _estimate_age_from_dob(dob_val) if dob_val else None
            patients_to_check.append((dob_val, age_val))

    psn = issue_psn(
        keys.pseudonym,
        anchor,
        set(),
        prefix=str(eff_policy.get("psn_prefix", "PSN-")),
        n_chars=int(eff_policy.get("psn_chars", 10)),
    )
    if not patients_to_check:
        patients_to_check.append((None, None))
    ped_gate: dict[str, Any] | None = None
    for patient_dob, patient_age in patients_to_check:
        gate = evaluate_pediatric_gate(
            age=patient_age,
            dob_iso=patient_dob,
            purpose=purpose,
            child_psn=psn,
            signing_key=keys.pseudonym,
            parental_consent_token=parental_consent_token,
        )
        if not gate["allowed"]:
            return {
                "allowed": False,
                "blocked_by": "pediatric_section9_gate",
                "psn_assigned": psn,
                "pediatric_gate": gate,
                "sanitized_fhir": None,
            }
        if ped_gate is None:
            ped_gate = gate
    assert ped_gate is not None

    shift_days = shift_days_for_key(keys.dateshift, anchor, min_days=30, max_days=365)

    def _shift_fn(_k: str) -> int:
        return shift_days

    is_bundle = out.get("resourceType") == "Bundle" and isinstance(out.get("entry"), list)
    wrapped_bundle = out if is_bundle else {"resourceType": "Bundle", "type": "collection", "entry": [{"resource": out}]}

    san_json_str, _recs, ident_hits, gen_hits = sanitize_fhir_bundle(
        wrapped_bundle,
        "abdm_proxy.fhir.json",
        psn,
        keys.pseudonym,
        _shift_fn,
        eff_policy,
        apply_prompt_firewall=True,
        apply_pediatric_gate=False,
    )
    san_bundle = json.loads(san_json_str)
    sanitized_out = san_bundle if is_bundle else san_bundle["entry"][0]["resource"]

    # Post-scrub NHCX Claim/Coverage/RelatedPerson specifics across top-level, entries, and contained[]
    post_hits = 0
    if is_bundle:
        for ent in sanitized_out.get("entry") or []:
            if isinstance(ent, dict) and isinstance(ent.get("resource"), dict):
                post_hits += _post_scrub_protocol_resources(
                    ent["resource"], psn, shift_days, eff_policy, declared_tokens=declared_phi_tokens
                )
    else:
        post_hits += _post_scrub_protocol_resources(
            sanitized_out, psn, shift_days, eff_policy, declared_tokens=declared_phi_tokens
        )

    return {
        "allowed": True,
        "psn_assigned": psn,
        "resources_processed": len(resources),
        "fields_scrubbed": int(ident_hits) + post_hits,
        "dates_shifted": int(gen_hits),
        "pediatric_gate": ped_gate,
        "sanitized_fhir": sanitized_out,
    }


class ABDMFHIRProxyServer:
    """Live HTTP/HTTPS Reverse Proxy for ABDM HIP/HIU, Bahmni, and NHCX FHIR R4 (`GET`/`PUT`/`POST`)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        secret_bytes: bytes | None = None,
        upstream_url: str | None = None,
        intrusion_guard: IoMTIntrusionGuard | None = None,
        *,
        secret_key: bytes | str | None = None,
        allowed_upstream_hosts: set[str] | list[str] | tuple[str, ...] | None = None,
        allow_private_upstream: bool = False,
        tls_ca_cert: str | Path | None = None,
        tls_client_cert: str | Path | None = None,
        tls_client_key: str | Path | None = None,
        forward_bearer_auth: bool = True,
        strict_dns: bool = False,
    ) -> None:
        self.secret_bytes = _resolve_secret(secret_bytes, secret_key, purpose="abdm-fhir-server")
        self.allowed_upstream_hosts = allowed_upstream_hosts
        self.allow_private_upstream = bool(allow_private_upstream)
        self.forward_bearer_auth = bool(forward_bearer_auth)
        self.strict_dns = bool(strict_dns)
        self._ssl_context = _build_ssl_context(
            tls_ca_cert=tls_ca_cert,
            tls_client_cert=tls_client_cert,
            tls_client_key=tls_client_key,
        )
        self.last_dns_check_skipped: bool = False
        self.dns_status: str = "no_upstream"
        if upstream_url is not None:
            url_meta = validate_upstream_url_with_metadata(
                upstream_url,
                allow_private_targets=self.allow_private_upstream,
                allowed_hosts=self.allowed_upstream_hosts,
                strict_dns=self.strict_dns,
            )
            self.upstream_url: str | None = str(url_meta["url"])
            self.last_dns_check_skipped = bool(url_meta["dns_check_skipped"])
            self.dns_status = str(url_meta["dns_status"])
        else:
            self.upstream_url = None
        self._owns_guard = intrusion_guard is None
        self.intrusion_guard = intrusion_guard if intrusion_guard is not None else IoMTIntrusionGuard()
        self.intercepted: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _ProxyHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _build_upstream_target(self) -> tuple[str, dict[str, Any]]:
                assert parent.upstream_url is not None
                u_parts = urllib.parse.urlsplit(parent.upstream_url)
                raw_req_path = self.path or "/"
                # Block absolute URLs, scheme injections, protocol-relative //, or backslash host pivots
                if "://" in raw_req_path or raw_req_path.startswith("//") or "\\" in raw_req_path:
                    raise SSRFBlockedError("SSRF blocked absolute/protocol-relative request path.")
                r_parts = urllib.parse.urlsplit(raw_req_path)
                if r_parts.scheme or r_parts.netloc:
                    raise SSRFBlockedError("SSRF blocked scheme/host override in request path.")
                req_path_only = r_parts.path or "/"
                req_query = r_parts.query
                base_path = u_parts.path or ""
                if not base_path or base_path == "/":
                    final_path = "/" + req_path_only.lstrip("/")
                elif req_path_only == "/" or base_path.rstrip("/").endswith(req_path_only.rstrip("/")):
                    final_path = base_path
                else:
                    final_path = base_path.rstrip("/") + "/" + req_path_only.lstrip("/")
                final_query = req_query if req_query else u_parts.query
                target = urllib.parse.urlunsplit((u_parts.scheme, u_parts.netloc, final_path, final_query, ""))
                try:
                    url_meta = validate_upstream_url_with_metadata(
                        target,
                        allow_private_targets=parent.allow_private_upstream,
                        allowed_hosts=parent.allowed_upstream_hosts,
                        strict_dns=parent.strict_dns,
                    )
                except SSRFBlockedError as exc:
                    if "strict DNS" in str(exc):
                        with parent._lock:
                            parent.last_dns_check_skipped = False
                            parent.dns_status = "failed_strict_dns"
                    raise
                with parent._lock:
                    parent.last_dns_check_skipped = bool(url_meta["dns_check_skipped"])
                    parent.dns_status = str(url_meta["dns_status"])
                validated = str(url_meta["url"])
                t_parts = urllib.parse.urlsplit(validated)
                u_port = u_parts.port or (443 if u_parts.scheme.lower() == "https" else 80)
                t_port = t_parts.port or (443 if t_parts.scheme.lower() == "https" else 80)
                if (
                    t_parts.scheme.lower() != u_parts.scheme.lower()
                    or (t_parts.hostname or "").lower().rstrip(".") != (u_parts.hostname or "").lower().rstrip(".")
                    or t_port != u_port
                ):
                    raise SSRFBlockedError("SSRF blocked upstream origin mismatch.")
                return validated, url_meta

            def _forward_headers(self, *, has_body: bool) -> tuple[dict[str, str], bool]:
                hdrs: dict[str, str] = {}
                if has_body:
                    hdrs["Content-Type"] = "application/fhir+json"
                else:
                    hdrs["Accept"] = "application/fhir+json, application/json"
                bearer_fwd = False
                if parent.forward_bearer_auth:
                    raw_auth = str(self.headers.get("Authorization") or "").strip()
                    if raw_auth.lower().startswith("bearer ") and len(raw_auth) > 7:
                        hdrs["Authorization"] = raw_auth
                        bearer_fwd = True
                return hdrs, bearer_fwd

            def _open_upstream(self, req: urllib.request.Request) -> tuple[int, bytes]:
                # Disable env proxy variables (HTTP_PROXY/HTTPS_PROXY) so SSRF checks cannot be bypassed
                handlers: list[Any] = [urllib.request.ProxyHandler({}), _NoRedirectHandler()]
                if parent._ssl_context is not None:
                    handlers.append(urllib.request.HTTPSHandler(context=parent._ssl_context))
                opener = urllib.request.build_opener(*handlers)
                with opener.open(req, timeout=5) as uresp:
                    return int(uresp.status), uresp.read()

            def _handle_write(self, method: str) -> None:
                client_ip = str(self.client_address[0]) if self.client_address else "unknown"
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send(400, {"ok": False, "error": "Invalid Content-Length header."})
                    return
                if length < 0 or length > 16 * 1024 * 1024:
                    self._send(413, {"ok": False, "error": "FHIR payload size exceeds 16 MiB limit."})
                    return
                raw = self.rfile.read(length)
                raw_text = raw.decode("utf-8", errors="replace")
                guard_res = parent.intrusion_guard.inspect_event(
                    client_id=client_ip,
                    protocol="abdm_fhir",
                    payload_text=raw_text,
                )
                if not guard_res["allowed"]:
                    self._send(403, {"ok": False, "blocked_by": "aiims_defense_iomt_tripwire", **guard_res})
                    return
                try:
                    payload = json.loads(raw_text)
                except Exception:
                    self._send(400, {"ok": False, "error": "Invalid JSON FHIR payload."})
                    return

                purpose = self.headers.get("X-OathWard-Purpose", "clinical_care")
                res = sanitize_fhir_r4_payload(payload, parent.secret_bytes, purpose=purpose)
                if not res["allowed"]:
                    self._send(403, {"ok": False, **res})
                    return

                with parent._lock:
                    parent.intercepted.append(res)

                upstream_status = None
                bearer_forwarded = False
                req_dns_skipped = False
                req_dns_status = "no_upstream"
                if parent.upstream_url:
                    try:
                        target_url, url_meta = self._build_upstream_target()
                        req_dns_skipped = bool(url_meta["dns_check_skipped"])
                        req_dns_status = str(url_meta["dns_status"])
                        fwd_headers, bearer_forwarded = self._forward_headers(has_body=True)
                        req = urllib.request.Request(
                            target_url,
                            data=json.dumps(res["sanitized_fhir"]).encode("utf-8"),
                            headers=fwd_headers,
                            method=method,
                        )
                        upstream_status, _ = self._open_upstream(req)
                    except SSRFBlockedError as exc:
                        err_dns_status = "failed_strict_dns" if "strict DNS" in str(exc) else parent.dns_status
                        self._send(
                            403,
                            {
                                "ok": False,
                                "blocked_by": "ssrf_allowlist_guard",
                                "error": str(exc),
                                "dns_check_skipped": False,
                                "dns_status": err_dns_status,
                            },
                        )
                        return
                    except urllib.error.HTTPError as exc:
                        self._send(exc.code, {"ok": False, "upstream_status": exc.code, "error": "Upstream FHIR error."})
                        return
                    except Exception as exc:
                        self._send(502, {"ok": False, "error": f"Upstream relay failed: {type(exc).__name__}"})
                        return

                self._send(
                    200,
                    {
                        "ok": True,
                        "method": method,
                        "proxy_mode": "relay" if parent.upstream_url else "intercept_local",
                        "upstream_status": upstream_status,
                        "bearer_forwarded": bearer_forwarded,
                        "dns_check_skipped": req_dns_skipped,
                        "dns_status": req_dns_status,
                        **res,
                    },
                )

            def do_POST(self) -> None:
                self._handle_write("POST")

            def do_PUT(self) -> None:
                self._handle_write("PUT")

            def do_GET(self) -> None:
                client_ip = str(self.client_address[0]) if self.client_address else "unknown"
                guard_res = parent.intrusion_guard.inspect_event(
                    client_id=client_ip,
                    protocol="abdm_fhir",
                    payload_text=self.path or "/",
                )
                if not guard_res["allowed"]:
                    self._send(403, {"ok": False, "blocked_by": "aiims_defense_iomt_tripwire", **guard_res})
                    return

                if not parent.upstream_url:
                    with parent._lock:
                        recent = list(parent.intercepted[-10:])
                        total = len(parent.intercepted)
                    self._send(
                        200,
                        {
                            "ok": True,
                            "method": "GET",
                            "proxy_mode": "intercept_local",
                            "path": self.path,
                            "intercepted_count": total,
                            "dns_check_skipped": False,
                            "dns_status": "no_upstream",
                            "items": recent,
                        },
                    )
                    return

                try:
                    target_url, url_meta = self._build_upstream_target()
                    req_dns_skipped = bool(url_meta["dns_check_skipped"])
                    req_dns_status = str(url_meta["dns_status"])
                    fwd_headers, bearer_forwarded = self._forward_headers(has_body=False)
                    req = urllib.request.Request(target_url, headers=fwd_headers, method="GET")
                    upstream_status, upstream_raw = self._open_upstream(req)
                except SSRFBlockedError as exc:
                    err_dns_status = "failed_strict_dns" if "strict DNS" in str(exc) else parent.dns_status
                    self._send(
                        403,
                        {
                            "ok": False,
                            "blocked_by": "ssrf_allowlist_guard",
                            "error": str(exc),
                            "dns_check_skipped": False,
                            "dns_status": err_dns_status,
                        },
                    )
                    return
                except urllib.error.HTTPError as exc:
                    self._send(exc.code, {"ok": False, "upstream_status": exc.code, "error": "Upstream FHIR error."})
                    return
                except Exception as exc:
                    self._send(502, {"ok": False, "error": f"Upstream relay failed: {type(exc).__name__}"})
                    return

                try:
                    upstream_obj = json.loads(upstream_raw.decode("utf-8", errors="strict"))
                except Exception:
                    self._send(502, {"ok": False, "error": "Upstream returned non-JSON response."})
                    return
                if not isinstance(upstream_obj, dict):
                    self._send(502, {"ok": False, "error": "Upstream returned non-object JSON."})
                    return

                purpose = self.headers.get("X-OathWard-Purpose", "clinical_care")
                res = sanitize_fhir_r4_payload(upstream_obj, parent.secret_bytes, purpose=purpose)
                if not res["allowed"]:
                    self._send(403, {"ok": False, **res})
                    return
                with parent._lock:
                    parent.intercepted.append(res)
                self._send(
                    200,
                    {
                        "ok": True,
                        "method": "GET",
                        "proxy_mode": "relay",
                        "upstream_status": upstream_status,
                        "bearer_forwarded": bearer_forwarded,
                        "dns_check_skipped": req_dns_skipped,
                        "dns_status": req_dns_status,
                        **res,
                    },
                )

            def _send(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        try:
            self._server = ThreadingHTTPServer((host, port), _ProxyHandler)
        except Exception:
            if self._owns_guard and self.intrusion_guard is not None:
                self.intrusion_guard.close()
            raise
        self.host, self.port = self._server.server_address[:2]
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        try:
            with self._lock:
                srv = self._server
                self._server = None
                th = self._thread
                self._thread = None
            if srv is not None:
                if th is not None:
                    srv.shutdown()
                    th.join(timeout=1.0)
                srv.server_close()
        finally:
            if self._owns_guard and self.intrusion_guard is not None:
                self.intrusion_guard.close()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> ABDMFHIRProxyServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
