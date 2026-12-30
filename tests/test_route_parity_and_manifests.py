"""Automated route parity, model manifest integrity, claims matrix & STATE.md checks (F72)."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
API_V2_PATH = REPO_ROOT / "src" / "api_v2.py"
OPENAPI_PATH = REPO_ROOT / "docs" / "OATHWARD_API_V2_OPENAPI.json"
POSTMAN_PATH = REPO_ROOT / "docs" / "OathWard_Postman_Collection.json"
MODELS_DIR = REPO_ROOT / "models"
MODELS_MANIFEST_PATH = MODELS_DIR / "manifest.json"
CLAIMS_MATRIX_PATH = REPO_ROOT / "docs" / "ARCHITECTURE_PROVENANCE.md"
STATE_PATH = REPO_ROOT / "STATE.md"


def _extract_api_v2_routes() -> set[tuple[str, str]]:
    src = API_V2_PATH.read_text(encoding="utf-8")
    get_section, post_section = src.split("def handle_v2_post(", 1)
    routes = {("GET", m.group(1)) for m in re.finditer(r'path\s*==\s*"(/api/v2/[^"]+)"', get_section)}
    routes |= {("POST", m.group(1)) for m in re.finditer(r'path\s*==\s*"(/api/v2/[^"]+)"', post_section)}
    return routes


def test_api_v2_openapi_postman_exact_route_parity() -> None:
    impl_routes = _extract_api_v2_routes()
    assert len(impl_routes) == 42

    oa = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    assert oa["openapi"] == "3.1.0"
    oa_routes = {(method.upper(), path) for path, ops in oa["paths"].items() for method in ops.keys()}
    assert oa_routes == impl_routes, f"OpenAPI drift: missing={impl_routes - oa_routes} extra={oa_routes - impl_routes}"

    pm = json.loads(POSTMAN_PATH.read_text(encoding="utf-8"))
    assert "v2.1.0" in pm["info"]["schema"]
    pm_routes: set[tuple[str, str]] = set()
    pm_items_by_route: dict[tuple[str, str], dict] = {}
    for folder in pm["item"]:
        for req_item in folder["item"]:
            method = req_item["request"]["method"].upper()
            path = "/" + "/".join(req_item["request"]["url"]["path"])
            key = (method, path)
            assert key not in pm_routes, f"Duplicate Postman entry for {key}"
            pm_routes.add(key)
            pm_items_by_route[key] = req_item
    assert pm_routes == impl_routes, f"Postman drift: missing={impl_routes - pm_routes} extra={pm_routes - impl_routes}"

    # Verify parameter & default updates are reflected in BOTH OpenAPI & Postman
    hitl_get_oa = oa["paths"]["/api/v2/hitl/pending"]["get"]
    oa_qparams = {p["name"] for p in hitl_get_oa.get("parameters", []) if p.get("in") == "query"}
    assert {"batch_id", "limit", "offset"} <= oa_qparams

    pm_qparams = {q["key"] for q in pm_items_by_route[("GET", "/api/v2/hitl/pending")]["request"]["url"].get("query", [])}
    assert {"batch_id", "limit", "offset"} <= pm_qparams

    hitl_resolve_ex = oa["paths"]["/api/v2/hitl/resolve"]["post"]["requestBody"]["content"]["application/json"]["example"]
    assert hitl_resolve_ex.get("action") == "batch_resolve"
    assert isinstance(hitl_resolve_ex.get("review_ids"), list) and len(hitl_resolve_ex["review_ids"]) >= 1

    fedml_ex = oa["paths"]["/api/v2/clinical/federated-ml"]["post"]["requestBody"]["content"]["application/json"]["example"]
    assert fedml_ex["noise_multiplier"] == 7.5

    # Verify OpenAPI securitySchemes for optional OATHWARD_API_KEY
    sec_schemes = oa.get("components", {}).get("securitySchemes", {})
    assert {"ApiKeyAuth", "BearerAuth"} <= set(sec_schemes.keys())

    # Verify every accepted payload/query key and HTTP status code in src/api_v2.py is documented
    api_src = API_V2_PATH.read_text(encoding="utf-8")
    for func_name, method in (("handle_v2_get", "GET"), ("handle_v2_post", "POST")):
        start = api_src.index(f"def {func_name}(")
        m_end = re.search(r"\ndef [a-zA-Z_]", api_src[start + 10 :])
        body = api_src[start : start + 10 + m_end.start()] if m_end else api_src[start:]
        splits = list(re.finditer(r'    if path == "(/api/v2/[^"]+)":', body))
        for idx, match in enumerate(splits):
            route_path = match.group(1)
            seg = body[match.start() : splits[idx + 1].start() if idx + 1 < len(splits) else len(body)]
            payload_keys = set(re.findall(r'payload\.get\("([^"]+)"', seg))
            payload_keys |= set(re.findall(r'payload\["([^"]+)"\]', seg))
            qp_keys = set(re.findall(r'_qp\("([^"]+)"\)', seg))
            status_codes = set(re.findall(r"return\s+(\d{3})\s*,", seg))
            for pair in re.findall(r"return\s*\(\s*(\d{3})\s+if\s+.*?\s+else\s+(\d{3})\s*\)", seg):
                status_codes.update(pair)
            for pair in re.findall(r"status_code\s*=\s*(\d{3})\s+if\s+.*?\s+else\s+(\d{3})", seg):
                status_codes.update(pair)

            oa_op = oa["paths"][route_path][method.lower()]
            oa_qparams = {p["name"] for p in oa_op.get("parameters", []) if p.get("in") == "query"}
            rb_schema = oa_op.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
            oa_props = set(rb_schema.get("properties", {}).keys())
            assert set(rb_schema.get("required", [])) <= oa_props, f"Required key missing in properties for {method} {route_path}"
            assert (payload_keys | qp_keys) <= (oa_props | oa_qparams), (
                f"Undocumented keys for {method} {route_path}: {(payload_keys | qp_keys) - (oa_props | oa_qparams)}"
            )
            oa_resps = set(oa_op.get("responses", {}).keys())
            assert status_codes <= oa_resps, f"Undocumented status codes for {method} {route_path}: {status_codes - oa_resps}"

    # Verify Postman raw JSON bodies parse cleanly and test assertions allow 409 & 503
    for req_item in pm_items_by_route.values():
        raw_body = req_item["request"].get("body", {})
        if raw_body.get("mode") == "raw":
            json.loads(raw_body["raw"])
        script_lines = "\n".join(req_item["event"][0]["script"]["exec"])
        assert "409" in script_lines and "503" in script_lines


def test_models_manifest_matches_disk_sha256_and_sizes() -> None:
    assert MODELS_MANIFEST_PATH.is_file()
    manifest = json.loads(MODELS_MANIFEST_PATH.read_text(encoding="utf-8"))

    disk_files = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in MODELS_DIR.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    )
    entries = manifest.get("files")
    assert isinstance(entries, list) and len(entries) > 0

    manifest_paths = [e["path"] for e in entries]
    assert len(manifest_paths) == len(set(manifest_paths)), "Duplicate paths in models/manifest.json"
    assert sorted(manifest_paths) == disk_files, (
        f"models/manifest.json drift: unlisted={set(disk_files) - set(manifest_paths)} "
        f"missing={set(manifest_paths) - set(disk_files)}"
    )

    total_bytes = 0
    required_fields = {"path", "sha256", "size_bytes", "license", "provenance_url", "task", "language_scope"}
    for entry in entries:
        assert required_fields <= set(entry.keys()), f"Missing fields in {entry.get('path')}"
        fpath = REPO_ROOT / entry["path"]
        raw = fpath.read_bytes()
        assert len(raw) == entry["size_bytes"], f"size_bytes mismatch for {entry['path']}"
        actual_sha = hashlib.sha256(raw).hexdigest()
        assert actual_sha == entry["sha256"], f"sha256 mismatch for {entry['path']}"
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), f"Invalid sha256 format for {entry['path']}"
        assert isinstance(entry["license"], str) and entry["license"].strip()
        assert isinstance(entry["provenance_url"], str) and entry["provenance_url"].startswith("https://")
        assert isinstance(entry["task"], str) and entry["task"].strip()
        assert isinstance(entry["language_scope"], str) and entry["language_scope"].strip()
        total_bytes += len(raw)

    assert manifest["total_files"] == len(disk_files)
    assert manifest["total_size_bytes"] == total_bytes
    for flag in ("whisper_tiny", "multilang_pii_ner_int8", "ocr_devanagari", "ocr_kannada"):
        assert manifest[flag] is True


def test_judge_claims_matrix_exists_and_all_cited_paths_exist() -> None:
    assert CLAIMS_MATRIX_PATH.is_file()
    text = CLAIMS_MATRIX_PATH.read_text(encoding="utf-8")
    assert "flowchart TB" in text
    assert "Honest Hardware / Lab Limitations" in text
    assert "hardware_tee_present" in text

    # Extract every repository-relative file path cited in the matrix (backticked or bare in Mermaid nodes)
    path_pattern = re.compile(
        r"\b(?:src|tests|docs|tools|benchmarks|models|demo_pack)/[A-Za-z0-9_./-]+\.(?:py|json|md|html|yaml|txt|onnx|bin|yml|csv)\b"
        r"|\b(?:oathward_verify\.py|oathward_offline_verifier\.html|api_server\.py|main\.py)\b"
    )
    cited = sorted(set(path_pattern.findall(text)))
    assert len(cited) >= 40, f"Expected broad module coverage, got only {len(cited)} cited paths"
    missing = [rel for rel in cited if not (REPO_ROOT / rel).is_file()]
    assert missing == [], f"ARCHITECTURE_PROVENANCE.md cites non-existent files: {missing}"

    # Verify every function/class/constant symbol cited in table code cells exists via AST
    missing_symbols: list[tuple[str, str]] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.split("|")[1:-1]]
        if len(cols) != 5 or cols[0] in ("#", "---"):
            continue
        for seg in cols[2].split(";"):
            fpaths = re.findall(r"`([A-Za-z0-9_./-]+\.py)`", seg)
            if not fpaths:
                continue
            defs: set[str] = set()
            for fp in fpaths:
                tree = ast.parse((REPO_ROOT / fp).read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        defs.add(node.name)
                    elif isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name):
                                defs.add(tgt.id)
                    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        defs.add(node.target.id)
            for sym in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", seg):
                if sym not in defs:
                    missing_symbols.append((cols[0], sym))
    assert missing_symbols == [], f"ARCHITECTURE_PROVENANCE.md cites missing symbols: {missing_symbols}"


def test_readme_is_current_oathward_without_stale_59_claims() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    text = readme_path.read_text(encoding="utf-8")
    assert "Oath Ward" in text
    assert "G.S.R. 846(E)" in text
    assert "59/59" not in text
    assert "59 / 59" not in text
