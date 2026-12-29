"""Block 5 Frontend Rebrand, Route Parity, Air-Gap Assets & Live Proxy Tests."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
OPENAPI_PATH = REPO_ROOT / "docs" / "OATHWARD_API_V2_OPENAPI.json"
V2_CLIENT_PATH = FRONTEND_DIR / "assets" / "oathward-v2-api.js"

NODE_SYNTAX_FILES = (
    FRONTEND_DIR / "server.mjs",
    FRONTEND_DIR / "assets" / "secret-wards-api.js",
    FRONTEND_DIR / "assets" / "oathward-v2-api.js",
    FRONTEND_DIR / "assets" / "oathward-console.js",
    FRONTEND_DIR / "assets" / "main-BYq3OzcY.js",
)

HTML_FILES = (
    FRONTEND_DIR / "index.html",
    FRONTEND_DIR / "console.html",
)

REBRAND_CHECK_FILES = (
    FRONTEND_DIR / "index.html",
    FRONTEND_DIR / "console.html",
    FRONTEND_DIR / "server.mjs",
    FRONTEND_DIR / "package.json",
    FRONTEND_DIR / "assets" / "secret-wards-api.js",
    FRONTEND_DIR / "assets" / "oathward-v2-api.js",
    FRONTEND_DIR / "assets" / "main-BYq3OzcY.js",
    FRONTEND_DIR / "assets" / "oathward-console.js",
)

_EXTERNAL_TAG_URL_RE = re.compile(
    r"""<(?:link|script)\b[^>]*\b(?:href|src)\s*=\s*["'](https?://[^"']+)["']""",
    re.IGNORECASE,
)
_EXTERNAL_FONT_CDN_RE = re.compile(
    r"""https?://(?:fonts\.googleapis\.com|fonts\.gstatic\.com|unpkg\.com|www\.gstatic\.com|cdn\.jsdelivr\.net)""",
    re.IGNORECASE,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_request(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "*/*"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _wait_for_url(url: str, proc: subprocess.Popen, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise AssertionError(f"Server exited early ({proc.returncode}): stdout={out!r} stderr={err!r}")
        try:
            code, _, _ = _http_request(url, timeout=2.0)
            if code in (200, 204):
                return
        except Exception as exc:
            last_err = exc
            time.sleep(0.2)
    raise AssertionError(f"Timed out waiting for {url} (last error: {last_err})")


def test_frontend_js_syntax_with_node_check() -> None:
    node_exe = shutil.which("node")
    assert node_exe, "node executable is required on PATH for frontend syntax checks"
    for fp in NODE_SYNTAX_FILES:
        assert fp.is_file(), f"Missing expected frontend file: {fp}"
        proc = subprocess.run(
            [node_exe, "--check", str(fp)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc.returncode == 0, f"node --check failed for {fp}: {proc.stderr}\n{proc.stdout}"


def test_v2_client_exact_42_route_parity_with_openapi() -> None:
    openapi = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    expected_routes = {
        (method.upper(), path)
        for path, methods in openapi["paths"].items()
        for method in methods
        if method.lower() in ("get", "post", "put", "patch", "delete")
    }
    assert len(expected_routes) == 42

    js = V2_CLIENT_PATH.read_text(encoding="utf-8")
    matches = re.findall(
        r"""\{\s*method:\s*['"]([A-Z]+)['"]\s*,\s*path:\s*['"](/api/v2/[^'"]+)['"]\s*,\s*name:\s*['"]([A-Za-z0-9_]+)['"]\s*\}""",
        js,
    )
    assert len(matches) == 42, f"Expected 42 API_V2_ROUTE_REGISTRY entries, got {len(matches)}"
    client_routes = {(m, p) for m, p, _ in matches}
    assert client_routes == expected_routes, (
        f"Missing from client: {sorted(expected_routes - client_routes)}; "
        f"Extra in client: {sorted(client_routes - expected_routes)}"
    )

    method_names = [name for _, _, name in matches]
    assert len(set(method_names)) == 42, "Duplicate wrapper method names found"
    for name in method_names:
        assert re.search(rf"\b{re.escape(name)}\s*\(", js), f"Wrapper method {name} missing in oathWardV2Api"


def test_html_has_zero_external_cdn_or_font_urls() -> None:
    for fp in HTML_FILES:
        assert fp.is_file(), f"Missing HTML file: {fp}"
        html = fp.read_text(encoding="utf-8")
        tag_hits = _EXTERNAL_TAG_URL_RE.findall(html)
        assert not tag_hits, f"External <link>/<script> URLs found in {fp.name}: {tag_hits}"
        cdn_hits = _EXTERNAL_FONT_CDN_RE.findall(html)
        assert not cdn_hits, f"External CDN/font URLs found in {fp.name}: {cdn_hits}"


def test_zero_stale_secret_wards_branding() -> None:
    for fp in REBRAND_CHECK_FILES:
        assert fp.is_file(), f"Missing file for rebrand audit: {fp}"
        text = fp.read_text(encoding="utf-8")
        # Catch "Secret Wards" (with space) case-insensitively everywhere
        spaced_hits = re.findall(r"secret\s+wards", text, re.IGNORECASE)
        assert not spaced_hits, f"Stale 'Secret Wards' found in {fp.name}: {spaced_hits}"
        # Catch "secret-wards" outside the intentionally preserved module filename `secret-wards-api.js`
        sanitized = re.sub(r"secret-wards-api\.js", "", text, flags=re.IGNORECASE)
        dashed_hits = re.findall(r"secret-wards", sanitized, re.IGNORECASE)
        assert not dashed_hits, f"Stale 'secret-wards' found in {fp.name}: {dashed_hits}"


def test_package_json_rebranded() -> None:
    pkg = json.loads((FRONTEND_DIR / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "oath-ward-frontend"
    assert pkg["version"] == "2.0.0"


def test_no_floating_launcher_and_stage5_oathward_hq_pin() -> None:
    console_js = (FRONTEND_DIR / "assets" / "oathward-console.js").read_text(encoding="utf-8")
    console_css = (FRONTEND_DIR / "assets" / "oathward-console.css").read_text(encoding="utf-8")
    main_js = (FRONTEND_DIR / "assets" / "main-BYq3OzcY.js").read_text(encoding="utf-8")

    # No floating bottom-right launcher created/appended on `/`
    assert "this.launcherEl = document.createElement" not in console_js
    assert "document.body.appendChild(this.launcherEl)" not in console_js
    assert "this.launcherEl.className" not in console_js
    assert "this.launcherEl = null;" in console_js
    assert re.search(r"\.ow-launcher\s*\{[^}]*display:\s*none\s*!important", console_css)

    # Overlay open channels + pointer bleed-through protection (NO pointermove stopPropagation so custom cursor works)
    assert 'window.addEventListener("oathward:openConsole", () => this.open())' in console_js
    assert 'this.overlayEl = document.createElement("div")' in console_js
    assert 'this.overlayEl.addEventListener("pointerdown", stopBg)' in console_js
    assert 'this.overlayEl.addEventListener("pointermove", stopBg)' not in console_js
    assert 'this.overlayEl.addEventListener("pointerup", stopBg)' in console_js
    assert "if (this.isOpen) this.refreshHealth(true);" in console_js

    # Img 8-style unified editorial dropdown replacing 8-tab strip, topbar API Key popover, and Verifier pill
    assert 'class="ow-page-select"' in console_js
    assert 'id="ow-page-select-trigger"' in console_js
    assert 'id="ow-page-select-menu"' in console_js
    assert 'id: "tab_apikey"' in console_js
    assert 'id: "tab_verifier"' in console_js
    assert 'ow-tabs' not in console_js
    assert 'ow-apikey-popover' not in console_js
    assert 'z-index: 160;' in console_css
    assert ".ow-page-select" in console_css
    assert ".ow-select-menu" in console_css

    # Stage 5 5th pin: Oath Ward HQ building -> native white hospital pop-up card -> Open Oath Ward HQ
    assert "wardKey:`oathward_console`" in main_js
    assert "name:`Oath Ward HQ`" in main_js
    assert "code:`OW`" in main_js
    assert "isConsole:!0" in main_js
    assert "isConsole:!!e.isConsole" in main_js
    assert "{x:.233,y:-.279}" in main_js
    assert "isOW=code===`OW`" in main_js
    assert "Open Oath Ward HQ" in main_js
    assert "!(t.isConsole||t.wardKey===`oathward_console`)&&t.wardKey&&SW_API.getWard(t.wardKey)" in main_js
    assert "wk===`oathward_console`?window.dispatchEvent(new CustomEvent(`oathward:openConsole`)):window.dispatchEvent(new CustomEvent(`zero:openWaitlist`,{detail:{mode:`ward`,ward:wk}}))" in main_js
    # Bottom-center "=" menu shortcut & HUD dropdown label
    assert "{label:`Oath Ward HQ`,href:`#oathward-hq`,action:`console`}" in main_js
    assert "ac===`console`?window.dispatchEvent(new CustomEvent(`oathward:openConsole`))" in main_js
    assert "{label:`Oath Ward HQ`,href:`#console`,action:`console`}" in main_js
    # Bypass removed so clicking or D-pad selecting Oath Ward HQ opens the native pop-up card
    assert "if(t&&(t.isConsole||t.wardKey===`oathward_console`))" not in main_js
    assert "if(a.data&&(a.data.isConsole||a.data.wardKey===`oathward_console`))" not in main_js
    # Pointer listeners ignore events while the console overlay is open
    assert "document.querySelector(`.ow-overlay.is-open`)" in main_js

    # World hospitals atlas dimensions and zero PayPal blue on ALL 4 patched regions
    import cv2
    import numpy as np
    from PIL import Image

    atlas_path = FRONTEND_DIR / "assets" / "atlases" / "world_hospitals.webp"
    assert atlas_path.is_file(), f"Missing atlas: {atlas_path}"
    with Image.open(atlas_path) as im:
        assert im.size == (4096, 2048), f"Unexpected atlas dimensions: {im.size}"
        arr = np.array(im.convert("RGB"), dtype=np.int16)

    cx0, cy0 = 2830, 1430
    regions = (
        ("rooftop", [(148, 151), (190, 151), (190, 187), (148, 187)]),
        ("left_sign", [(124, 224), (166, 248), (166, 266), (124, 242)]),
        ("right_sign", [(185, 247), (221, 223), (221, 241), (185, 265)]),
        ("corner", [(263, 182), (275, 177), (275, 200), (263, 205)]),
    )
    for label, poly in regions:
        gpoly = np.array([(cx0 + x, cy0 + y) for x, y in poly], dtype=np.int32)
        mask = np.zeros(arr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [gpoly], 255)
        paypal_blue = (
            (mask > 0)
            & (arr[:, :, 2] - arr[:, :, 0] > 28)
            & (arr[:, :, 2] - arr[:, :, 1] > 18)
            & (arr[:, :, 2] > 90)
        )
        assert int(paypal_blue.sum()) == 0, f"Residual PayPal-blue pixels in {label}: {int(paypal_blue.sum())}"


def test_live_proxy_roundtrip_and_static_routes(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    assert node_exe, "node executable is required on PATH"

    backend_port = _find_free_port()
    frontend_port = _find_free_port()
    dead_port = _find_free_port()
    dead_fe_port = _find_free_port()
    backend_url = f"http://127.0.0.1:{backend_port}"
    frontend_url = f"http://127.0.0.1:{frontend_port}"
    dead_fe_url = f"http://127.0.0.1:{dead_fe_port}"

    be_env = {
        **os.environ,
        "BACKEND_HOST": "127.0.0.1",
        "BACKEND_PORT": str(backend_port),
        "RAKSHA_SECRET": os.environ.get("RAKSHA_SECRET") or "test-secret-for-block5-proxy-roundtrip",
        "OATHWARD_STATE_DIR": str(tmp_path / "state"),
    }
    fe_env = {
        **os.environ,
        "HOST": "127.0.0.1",
        "PORT": str(frontend_port),
        "BACKEND_URL": backend_url,
    }
    fe_dead_env = {
        **os.environ,
        "HOST": "127.0.0.1",
        "PORT": str(dead_fe_port),
        "BACKEND_URL": f"http://127.0.0.1:{dead_port}",
    }

    be_proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "api_server.py")],
        cwd=str(REPO_ROOT),
        env=be_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    fe_proc = subprocess.Popen(
        [node_exe, str(FRONTEND_DIR / "server.mjs")],
        cwd=str(FRONTEND_DIR),
        env=fe_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    fe_dead_proc = subprocess.Popen(
        [node_exe, str(FRONTEND_DIR / "server.mjs")],
        cwd=str(FRONTEND_DIR),
        env=fe_dead_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        _wait_for_url(f"{backend_url}/api/v2/health", be_proc)
        _wait_for_url(f"{frontend_url}/", fe_proc)
        _wait_for_url(f"{dead_fe_url}/", fe_dead_proc)

        # 1. GET / — strict security headers + local CSP, NO global ACAO: *
        code, headers, body = _http_request(f"{frontend_url}/")
        assert code == 200
        assert "Oath Ward" in body.decode("utf-8", errors="replace")
        assert "access-control-allow-origin" not in headers
        assert headers.get("x-content-type-options", "").lower() == "nosniff"
        assert headers.get("referrer-policy", "").lower() == "no-referrer"
        assert headers.get("x-frame-options", "").upper() == "SAMEORIGIN"
        csp = headers.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "'wasm-unsafe-eval'" in csp
        assert "img-src 'self' data: blob:" in csp
        assert "media-src 'self' data: blob:" in csp
        assert "connect-src 'self'" in csp
        assert "object-src 'none'" in csp

        # 1b. OPTIONS preflight allowed on /api/*, rejected on static routes
        code, headers, _ = _http_request(f"{frontend_url}/api/v2/health", method="OPTIONS")
        assert code == 204
        assert headers.get("access-control-allow-origin") == "*"
        assert "x-oathward-key" in headers.get("access-control-allow-headers", "").lower()
        code_static_opt, opt_headers, _ = _http_request(f"{frontend_url}/", method="OPTIONS")
        assert code_static_opt == 405
        assert "access-control-allow-origin" not in opt_headers

        # 2. GET /console.html, /console, and /CONSOLE.HTML — same security headers + CSP, NO ACAO: *
        for route in ("/console.html", "/console", "/CONSOLE.HTML"):
            code, c_headers, body = _http_request(f"{frontend_url}{route}")
            assert code == 200, f"{route} returned {code}"
            assert "Oath Ward" in body.decode("utf-8", errors="replace")
            assert "access-control-allow-origin" not in c_headers
            assert c_headers.get("x-content-type-options", "").lower() == "nosniff"
            assert c_headers.get("referrer-policy", "").lower() == "no-referrer"
            assert c_headers.get("x-frame-options", "").upper() == "SAMEORIGIN"
            assert "default-src 'self'" in c_headers.get("content-security-policy", "")

        # 3. GET /offline-verifier with CSP connect-src 'none', NO ACAO: *
        code, headers, body = _http_request(f"{frontend_url}/offline-verifier")
        assert code == 200
        assert "access-control-allow-origin" not in headers
        assert headers.get("x-content-type-options", "").lower() == "nosniff"
        assert headers.get("referrer-policy", "").lower() == "no-referrer"
        assert headers.get("x-frame-options", "").upper() == "SAMEORIGIN"
        assert "connect-src 'none'" in headers.get("content-security-policy", "")
        assert len(body) > 100

        # 4. GET /benchmark-charts/stress_split_bare_indic.svg + traversal/invalid/missing checks
        code, headers, body = _http_request(f"{frontend_url}/benchmark-charts/stress_split_bare_indic.svg")
        assert code == 200
        assert "access-control-allow-origin" not in headers
        assert headers.get("x-content-type-options", "").lower() == "nosniff"
        assert "image/svg+xml" in headers.get("content-type", "")
        assert b"<svg" in body
        for bad in ("..%2Fsecrets.svg", "UPPER.svg", "nested/a.svg", "a.txt"):
            bad_code, _, _ = _http_request(f"{frontend_url}/benchmark-charts/{bad}")
            assert bad_code in (400, 403), f"{bad} returned {bad_code}"
        miss_code, _, _ = _http_request(f"{frontend_url}/benchmark-charts/does_not_exist.svg")
        assert miss_code == 404

        # 4b. Static Range requests & null-byte crash regression
        code, headers, body = _http_request(f"{frontend_url}/", extra_headers={"Range": "bytes=0-19"})
        assert code == 206
        assert headers.get("content-range", "").startswith("bytes 0-19/")
        assert len(body) == 20
        for bad_range in ("bytes=-", "bytes=9999999-"):
            r_code, _, _ = _http_request(f"{frontend_url}/", extra_headers={"Range": bad_range})
            assert r_code == 416, f"Range {bad_range!r} returned {r_code}"
        nb_code, _, _ = _http_request(f"{frontend_url}/index.html%00.png")
        assert nb_code == 400, f"Null-byte path returned {nb_code}"
        alive_code, _, _ = _http_request(f"{frontend_url}/")
        assert alive_code == 200, "Server crashed or stopped responding after null-byte request"

        # 5. GET /api/v2/health proxied (CORS strictly kept on /api/* + new offline models)
        code, headers, body = _http_request(f"{frontend_url}/api/v2/health")
        assert code == 200
        assert headers.get("access-control-allow-origin") == "*"
        assert "x-oathward-key" in headers.get("access-control-allow-headers", "").lower()
        health = json.loads(body.decode("utf-8"))
        assert health.get("ok") is True
        models = health.get("offline_neural_models", {})
        assert models.get("indic_conformer_kn") is True
        assert models.get("whisper_small_asr") is True

        # 5b. POST /api/v2/ingest/multimodal returns sanitized_audio_b64 and redacted_image_b64
        import base64
        code, _, body = _http_request(
            f"{frontend_url}/api/v2/ingest/multimodal",
            method="POST",
            payload={
                "modality": "audio",
                "enable_voiceprivacy": False,
                "auto_transcribe": False,
                "transcript": "Patient: Ramesh Rao, phone 9845012345, Dengue A90.",
            },
            timeout=30.0,
        )
        assert code == 200, f"audio ingest failed {code}: {body[:300]!r}"
        audio_res = json.loads(body.decode("utf-8"))
        assert audio_res.get("ok") is True
        assert audio_res.get("sanitized_audio_mime") == "audio/wav"
        wav_bytes = base64.b64decode(audio_res["sanitized_audio_b64"])
        assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"

        import cv2
        import numpy as np
        canvas = np.full((180, 420, 3), 245, dtype=np.uint8)
        cv2.putText(canvas, "Patient: Kiran Rao", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        cv2.putText(canvas, "Dx: Dengue A90", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
        ok_png, png_buf = cv2.imencode(".png", canvas)
        assert ok_png
        code, _, body = _http_request(
            f"{frontend_url}/api/v2/ingest/multimodal",
            method="POST",
            payload={
                "modality": "image",
                "content_b64": base64.b64encode(png_buf.tobytes()).decode("ascii"),
            },
            timeout=60.0,
        )
        assert code == 200, f"image ingest failed {code}: {body[:300]!r}"
        img_res = json.loads(body.decode("utf-8"))
        assert img_res.get("ok") is True
        assert img_res.get("redacted_image_mime") == "image/png"
        out_png = base64.b64decode(img_res["redacted_image_b64"])
        assert out_png[:8] == b"\x89PNG\r\n\x1a\n"

        # 6. POST /api/v2/judge-bounty/attack proxied
        code, _, body = _http_request(
            f"{frontend_url}/api/v2/judge-bounty/attack",
            method="POST",
            payload={
                "payload": "Patient Ramesh Kumar Aadhaar 2345 6789 0123 phone 9876543210",
                "planted_secrets": ["2345 6789 0123", "9876543210"],
            },
        )
        assert code == 200, f"Unexpected status {code}: {body[:300]!r}"
        bounty = json.loads(body.decode("utf-8"))
        assert bounty.get("ok") is True
        assert "bounty_triggered" in bounty
        assert "sanitized_output" in bounty

        # 7. Offline backend proxy returns 502 with Oath Ward branding
        code, _, body = _http_request(f"{dead_fe_url}/api/v2/health")
        assert code == 502
        offline = json.loads(body.decode("utf-8"))
        assert offline.get("offline") is True
        assert "Oath Ward API unavailable" in offline.get("error", "")
    finally:
        for proc in (fe_dead_proc, fe_proc, be_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()


def test_authenticated_proxy_roundtrip_with_api_key(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    assert node_exe, "node executable is required on PATH"
    backend_port = _find_free_port()
    frontend_port = _find_free_port()
    api_key = "block5-stage-api-key-test"

    be_proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "api_server.py")],
        cwd=str(REPO_ROOT),
        env={
            **os.environ,
            "BACKEND_HOST": "127.0.0.1",
            "BACKEND_PORT": str(backend_port),
            "RAKSHA_SECRET": os.environ.get("RAKSHA_SECRET") or "test-secret-for-block5-auth-roundtrip",
            "OATHWARD_API_KEY": api_key,
            "OATHWARD_STATE_DIR": str(tmp_path / "state"),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    fe_proc = subprocess.Popen(
        [node_exe, str(FRONTEND_DIR / "server.mjs")],
        cwd=str(FRONTEND_DIR),
        env={
            **os.environ,
            "HOST": "127.0.0.1",
            "PORT": str(frontend_port),
            "BACKEND_URL": f"http://127.0.0.1:{backend_port}",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        fe_url = f"http://127.0.0.1:{frontend_port}"
        _wait_for_url(f"http://127.0.0.1:{backend_port}/api/v2/health", be_proc)
        _wait_for_url(f"{fe_url}/", fe_proc)

        code, _, _ = _http_request(f"{fe_url}/api/v2/governance/worm-ledger")
        assert code == 401
        code, _, _ = _http_request(f"{fe_url}/api/v2/governance/worm-ledger", extra_headers={"X-API-Key": api_key})
        assert code == 200
        code, _, _ = _http_request(
            f"{fe_url}/api/v2/governance/worm-ledger",
            extra_headers={"Authorization": f"Bearer {api_key}"},
        )
        assert code == 200
    finally:
        for proc in (fe_proc, be_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()


def test_v2_client_runtime_behavior() -> None:
    node_exe = shutil.which("node")
    assert node_exe, "node executable is required on PATH"
    script = f"""
import assert from 'node:assert/strict';
import {{ getStoredApiKey, setStoredApiKey, apiV2Fetch, API_V2_ROUTE_REGISTRY, oathWardV2Api }} from {json.dumps(V2_CLIENT_PATH.as_uri())};

const store = new Map();
globalThis.sessionStorage = {{
  getItem: (k) => store.has(k) ? store.get(k) : null,
  setItem: (k, v) => store.set(k, String(v)),
  removeItem: (k) => store.delete(k),
}};

assert.equal(API_V2_ROUTE_REGISTRY.length, 42);
for (const entry of API_V2_ROUTE_REGISTRY) {{
  assert.equal(typeof oathWardV2Api[entry.name], 'function');
}}

setStoredApiKey('  my-key  ');
assert.equal(getStoredApiKey(), 'my-key');

let lastCall = null;
globalThis.fetch = async (url, init) => {{
  lastCall = {{ url, init }};
  return new Response(JSON.stringify({{ ok: true, echo: url }}), {{ status: 200 }});
}};

const r1 = await oathWardV2Api.getHitlPending({{ batch_id: 'b1', limit: 5, empty: '', skip: null }});
assert.equal(r1.ok, true);
assert.equal(lastCall.url, '/api/v2/hitl/pending?batch_id=b1&limit=5');
assert.equal(lastCall.init.headers['X-API-Key'], 'my-key');
assert.equal(lastCall.init.headers['X-OathWard-Key'], 'my-key');

setStoredApiKey('');
assert.equal(getStoredApiKey(), '');
await oathWardV2Api.getHealth();
assert.equal(lastCall.init.headers['X-API-Key'], undefined);

for (const status of [403, 422, 429]) {{
  globalThis.fetch = async () => new Response(JSON.stringify({{ ok: false, error: `blocked-${{status}}` }}), {{ status }});
  const r = await oathWardV2Api.sanitizeTrilingual({{ text: 'x' }});
  assert.equal(r.ok, false);
  assert.equal(r.status, status);
  assert.equal(r.offline, false);
  assert.equal(r.error, `blocked-${{status}}`);
}}

globalThis.fetch = async () => new Response(JSON.stringify({{ ok: false, offline: true, error: 'down' }}), {{ status: 502 }});
const r502 = await apiV2Fetch('GET', '/api/v2/health');
assert.equal(r502.ok, false);
assert.equal(r502.offline, true);

globalThis.fetch = async () => new Response('plain-text-error', {{ status: 500 }});
const r500 = await apiV2Fetch('GET', '/api/v2/health');
assert.equal(r500.ok, false);
assert.equal(r500.data.raw, 'plain-text-error');

globalThis.fetch = async () => {{ throw new TypeError('fetch failed'); }};
const rNet = await apiV2Fetch('GET', '/api/v2/health');
assert.equal(rNet.ok, false);
assert.equal(rNet.status, 0);
assert.equal(rNet.offline, true);
"""
    proc = subprocess.run(
        [node_exe, "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"v2 client runtime test failed:\n{proc.stderr}\n{proc.stdout}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 launcher")
def test_launch_oathward_ps1_handles_spaces_in_repo_path() -> None:
    be_port = _find_free_port()
    fe_port = _find_free_port()
    ps_script = REPO_ROOT / "tools" / "launch_oathward.ps1"
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_script),
            "-BackendPort",
            str(be_port),
            "-FrontendPort",
            str(fe_port),
            "-HealthTimeoutSec",
            "20",
            "-NoWait",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=35,
    )
    pids: list[int] = []
    m = re.search(r"Backend PID:\s*(\d+)\s*\|\s*Frontend PID:\s*(\d+)", proc.stdout)
    if m:
        pids = [int(m.group(1)), int(m.group(2))]
    try:
        assert proc.returncode == 0, f"launch_oathward.ps1 failed:\n{proc.stdout}\n{proc.stderr}"
        assert "Oath Ward Stage Stack READY" in proc.stdout
        code, _, body = _http_request(f"http://127.0.0.1:{fe_port}/api/v2/health")
        assert code == 200
        assert json.loads(body.decode("utf-8")).get("ok") is True
    finally:
        for pid in pids:
            subprocess.run(
                ["taskkill.exe", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
            )


def test_bare_and_colonless_indic_patient_name_rules_and_danda_exclusion() -> None:
    from src.detect.rules import find_pii_spans
    from src.indic.ner_onnx import IndicNEREngine

    # Bare labels (Kannada, Kanglish, Hinglish)
    cases = [
        ("ರೋಗಿ: ಕವಿತಾ ಶೆಟ್ಟಿ. Dx: Dengue A90", "ಕವಿತಾ ಶೆಟ್ಟಿ"),
        ("Rogi: Kavitha Shetty. Dx: Dengue A90", "Kavitha Shetty"),
        ("Mareez: Rajesh Sharma. Dx: Dengue A90", "Rajesh Sharma"),
        ("Mareej: Vikram Patel. Dx: Dengue A90", "Vikram Patel"),
        ("Mariz: Anita Nair. Dx: Dengue A90", "Anita Nair"),
        # Colonless explicit multi-word name cues
        ("Rogi hesaru Harish Shetty, mob 9900112233, Mysuru district.", "Harish Shetty"),
        ("Rogi hesaru Harish Shetty-42M", "Harish Shetty"),
        ("rogiya hesaru Deepa Gowda ge jwara ide", "Deepa Gowda"),
        ("Mareez ka naam Suresh Verma, umar 42", "Suresh Verma"),
        ("rogi ka naam Mohan Lal hai", "Mohan Lal"),
        ("Patient name Ramesh Rao was admitted", "Ramesh Rao"),
        ("Patient name Ramesh Rao is stable", "Ramesh Rao"),
        ("Patient name Ramesh Rao has fever", "Ramesh Rao"),
        ("Rogi ka naam Suresh Verma ko bukhar hai", "Suresh Verma"),
        ("Mareez ka naam Suresh Verma ne bataya", "Suresh Verma"),
        ("मरीज: राजेश शर्मा॰ Dx: Dengue A90", "राजेश शर्मा"),
    ]
    for text, expected_name in cases:
        spans = find_pii_spans(text)
        matched = [text[s.start : s.end] for s in spans if s.kind == "PATIENT_NAME"]
        assert expected_name in matched, f"Expected {expected_name!r} in {matched!r} for {text!r}"

    # Negative guards: MRN label, facility/drug/doctor labels, clinical status & stopword/meta clauses
    non_name_cases = [
        "ರೋಗಿ ಸಂಖ್ಯೆ: 123456. Dx: Dengue A90",
        "ಆಸ್ಪತ್ರೆ ಹೆಸರು: ಕೆಎಂಸಿ ಆಸ್ಪತ್ರೆ",
        "ಆಸ್ಪತ್ರೆಯ ಹೆಸರು: ಅಪೋಲೋ",
        "ಔಷಧಿ ಹೆಸರು: ಪ್ಯಾರಾಸಿಟಮಾಲ್",
        "ವೈದ್ಯ ಹೆಸರು: ಪ್ರಕಾಶ್",
        "Hospital hesaru: Apollo",
        "अस्पताल का नाम: एम्स",
        "Rogi: Stable",
        "Mareez: Afebrile",
        "Rogi: No complaints",
        "Patient name is stable",
        "Patient name was admitted yesterday",
        "Patient name has been redacted",
        "Patient name must be verified",
        "Rogi hesaru is unknown",
        "Mareez ka naam hai",
        "Rogi hesaru: stable",
    ]
    for text in non_name_cases:
        spans = find_pii_spans(text)
        bad = [text[s.start : s.end] for s in spans if s.kind == "PATIENT_NAME"]
        assert not bad, f"Unexpected PATIENT_NAME match {bad!r} for {text!r}"

    # IndicNEREngine contextual fallback + Devanagari danda/double-danda/abbrev exclusion
    eng = IndicNEREngine()
    kn_spans = eng.detect_spans("ರೋಗಿ: ಕವಿತಾ ಶೆಟ್ಟಿ. Dx: Dengue A90", use_onnx=False)
    assert any(sp.kind == "PERSON" and sp.text == "ಕವಿತಾ ಶೆಟ್ಟಿ" for sp in kn_spans), kn_spans
    assert not eng.detect_spans("ಆಸ್ಪತ್ರೆಯ ಹೆಸರು: ಅಪೋಲೋ", use_onnx=False)
    assert not eng.detect_spans("अस्पताल का नाम: एम्स", use_onnx=False)

    hi_ctx = eng.detect_spans("नमस्ते। राजेश ने बताया कि बुखार है।", use_onnx=False)
    assert any(sp.kind == "PERSON" and sp.text == "राजेश" for sp in hi_ctx), hi_ctx
    assert all(ch not in sp.text for sp in hi_ctx for ch in "\u0964\u0965\u0970"), hi_ctx

    hi_text = "मरीज: राजेश शर्मा। Dx: Dengue A90"
    hi_spans = eng.detect_spans(hi_text, use_onnx=False)
    assert any(sp.kind == "PERSON" and sp.text == "राजेश शर्मा" for sp in hi_spans), hi_spans
    assert all(ch not in sp.text for sp in hi_spans for ch in "\u0964\u0965\u0970"), hi_spans

    # Direct _postprocess_raw_entities check: even if raw tokenizer span includes/abuts danda
    for punct in ("\u0964", "\u0965", "\u0970"):
        sample = f"मरीज: राजेश शर्मा{punct} स्वस्थ हैं"
        st = sample.index("राजेश")
        en = sample.index("शर्मा") + len("शर्मा")
        # Abutting punctuation must not be expanded into span
        pp_abut = eng._postprocess_raw_entities(sample, [(st, en, "PERSON", [0.95])], [], 0.55, 1.0)
        assert pp_abut and pp_abut[0].text == "राजेश शर्मा", f"Punctuation leaked: {pp_abut!r}"
        # Already-included trailing punctuation must be stripped from span
        pp_incl = eng._postprocess_raw_entities(sample, [(st, en + 1, "PERSON", [0.95])], [], 0.55, 1.0)
        assert pp_incl and pp_incl[0].text == "राजेश शर्मा", f"Included punctuation not stripped: {pp_incl!r}"

