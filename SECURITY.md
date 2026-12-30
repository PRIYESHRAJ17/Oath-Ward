# Security Policy

## Reporting a Vulnerability

If you discover a security issue, cryptographic flaw, privacy leak, or bypass in **Oath Ward**, please **do not** open a public GitHub issue with exploit details or patient-like payloads.

1. Open a private **GitHub Security Advisory** on [PRIYESHRAJ17/Oath-Ward](https://github.com/PRIYESHRAJ17/Oath-Ward/security/advisories/new).
2. Include the affected component/path, reproduction steps using **synthetic data only**, expected vs. observed behavior, and potential impact.
3. We aim to acknowledge reports within **72 hours** and coordinate a patched release before public disclosure.

## Supported Versions

| Version | Status |
| :--- | :--- |
| `1.0.x` (`main`) | Supported |
| `< 1.0.0` | Unsupported |

## Operational Security & Known Cryptographic Scope

- **Secrets:** Never commit `.env`, `*.key`, `*.secret`, `RAKSHA_SECRET`, or `OATHWARD_MASTER_KEY`. Supply keys via environment variables or an HSM/KMS in production.
- **Air-Gap Hardening:** Python's `AirGapSocketGuard` blocks non-loopback sockets inside the interpreter. Production hospital deployments must pair it with OS/container network isolation (`--network none`, firewall/eBPF deny-all egress).
- **Hardware TEE Emulation:** Developer workstations without Intel TDX / AMD SEV-SNP / TPM 2.0 run software PCR attestation signed with hybrid `ML-DSA-65 + Ed25519` (`hardware_tee_present: false`).
- **Side-Channel Scope:** Pure-Python NIST P-256 arithmetic in CPython is algorithmically uniform but not hardware-guaranteed constant-time. High-assurance production deployments should replace pure-Python EC math with audited C/Rust cryptographic libraries (`liboqs`, BoringSSL/OpenSSL EVP, Rust `p256`).
- **Encrypted Inputs:** Password-protected PDFs, Office documents, and archives are rejected fail-closed (`HTTP 422`).
- **Offline Verifier Pinning:** Always pass `--trusted-key` when running `oathward verify --strict` against exported bundles; unpinned verification fails closed.
