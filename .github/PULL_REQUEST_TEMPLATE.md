## Summary
Describe what changed and why.

## Checklist
- [ ] Zero real PHI/PII, API keys, secrets, or local machine paths introduced.
- [ ] Tests pass locally (`pytest` + `node --check` for frontend JS changes).
- [ ] Offline verifier still passes (`oathward verify --strict --trusted-key demo_pack/node_public_key.json --bundle demo_pack/judge_bundle.json`).
- [ ] Documentation / `docs/ARCHITECTURE_PROVENANCE.md` updated if public behavior changed.
