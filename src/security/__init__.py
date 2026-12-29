"""OathWard zero-leakage security kernel (taint tracking, air-gap guard, canary breaker, breach engine, pediatric gate)."""
from __future__ import annotations

from src.security.airgap import AirGapSocketGuard, AirGapViolation, is_loopback_host, run_airgap_self_check
from src.security.breach import generate_dual_clock_breach_packets
from src.security.canary import CanaryBreachDetected, CanaryCircuitBreaker, CanaryToken
from src.security.pediatric_gate import (
    PediatricConsentViolation,
    evaluate_pediatric_gate,
    mint_parental_consent_token,
    verify_parental_consent_token,
)
from src.security.prompt_firewall import (
    FirewallFinding,
    PromptFirewallResult,
    detect_lsb_steganography,
    scan_and_neutralize_text,
    scrub_image_steganography,
)
from src.security.taint import (
    PHIExfiltrationViolation,
    SanitizedRelease,
    SanitizerGate,
    TaintedPHI,
    TaintedPHILogFilter,
    ZeroizedArena,
    is_tainted,
    safe_json_dumps,
    safe_write_text,
    zeroize_bytearray,
)

__all__ = [
    "AirGapSocketGuard",
    "AirGapViolation",
    "CanaryBreachDetected",
    "CanaryCircuitBreaker",
    "CanaryToken",
    "PHIExfiltrationViolation",
    "PediatricConsentViolation",
    "SanitizedRelease",
    "SanitizerGate",
    "TaintedPHI",
    "TaintedPHILogFilter",
    "ZeroizedArena",
    "evaluate_pediatric_gate",
    "generate_dual_clock_breach_packets",
    "is_loopback_host",
    "is_tainted",
    "mint_parental_consent_token",
    "run_airgap_self_check",
    "safe_json_dumps",
    "safe_write_text",
    "verify_parental_consent_token",
    "zeroize_bytearray",
]
