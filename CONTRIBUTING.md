# Contributing to Oath Ward

Thank you for helping improve sovereign clinical privacy infrastructure for multilingual healthcare records.

## Ground Rules

1. **Zero real patient data:** All code, tests, fixtures, benchmarks, and bug reports must use 100% synthetic data.
2. **No secrets in git:** Never commit `.env`, API tokens, `*.key`, or `*.secret` files.
3. **Fail closed & verify honestly:** Do not weaken cryptographic checks, offline verifier pinning, or tests to pass CI. Document real hardware, model, or corpus limitations openly.
4. **Stay strictly scoped:** Keep pull requests focused on one logical change with tests covering happy paths and edge cases.

## Local Development Setup

```bash
# 1. Create virtual environment and install editable package + cloud-safe API dependencies
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-render.txt pytest
pip install --no-deps -e .

# 2. Optional: install full offline neural stack & SHA-256 verified models (~969 MB)
pip install -r requirements-oathward.txt
python tools/download_models.py
```

## Verification Checks Before Opening a PR

```bash
# CLI smoke checks
oathward --help
oathward verify --strict --trusted-key demo_pack/node_public_key.json --bundle demo_pack/judge_bundle.json

# Core test suite (works without optional neural models)
pytest tests/test_phase2_skeleton.py tests/test_phase3_modules.py tests/test_adversarial_hardening.py tests/test_demo_memory_and_cli.py

# Frontend syntax checks (Node.js 20+)
node --check frontend/server.mjs
node --check frontend/assets/oathward-v2-api.js
node --check frontend/assets/oathward-console.js
```

If you modify any `/api/v2/*` endpoint, regenerate API documentation and confirm parity:

```bash
python tools/generate_api_docs.py
pytest tests/test_route_parity_and_manifests.py
```

## Submitting Changes

1. Fork the repository and create a topic branch from `main`.
2. Add or update focused tests for your change.
3. Ensure all CI checks in `.github/workflows/ci.yml` pass cleanly.
4. Open a pull request describing what changed, why, and how you verified it.
