"""Live canary circuit breaker: halts batch release and emits dual-clock breach packets on survival."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any

from src.security.breach import generate_dual_clock_breach_packets


class CanaryBreachDetected(RuntimeError):
    """Raised when a synthetic canary survives into sanitized output (hard-abort)."""

    def __init__(self, message: str, breach_packets: dict[str, Any]) -> None:
        super().__init__(message)
        self.breach_packets = breach_packets


@dataclass(frozen=True)
class CanaryToken:
    batch_id: str
    token: str
    sha256: str
    synthetic_record: str


class CanaryCircuitBreaker:
    """Injects a per-batch synthetic canary and aborts release if any encoding survives."""

    def mint_canary(self, secret: bytes, batch_id: str) -> CanaryToken:
        if not secret:
            raise ValueError("secret is required to mint canary")
        digest = hmac.new(secret, f"oathward:canary:v1:{batch_id}".encode("utf-8"), hashlib.sha256).hexdigest()
        short = digest[:12].upper()
        token = f"OW-CANARY-{short}"
        token_sha = hashlib.sha256(token.encode("utf-8")).hexdigest()
        synthetic_record = (
            f"Patient Name: CanaryProbe {short[:6]}\n"
            f"MRN: {token}\n"
            "Age/Sex: 41/M\n"
            "Dx: Routine surveillance probe"
        )
        return CanaryToken(
            batch_id=batch_id,
            token=token,
            sha256=token_sha,
            synthetic_record=synthetic_record,
        )

    def verify_output_clean(
        self,
        output_text: str,
        canary: CanaryToken,
        batch_id: str | None = None,
        affected_files_count: int = 1,
        facility_name: str = "OathWard Hospital Node",
    ) -> dict[str, Any]:
        """Scan sanitized output for raw, folded, compact, reversed, base64, base64url, hex, or URL-encoded canary."""
        tok = canary.token
        raw_bytes = tok.encode("utf-8")
        out_folded = output_text.casefold()
        compact_tok = re.sub(r"[\s\-_]+", "", tok).casefold()
        compact_out = re.sub(r"[\s\-_]+", "", output_text).casefold()
        rev_tok = tok[::-1].casefold()
        b64_tok = base64.b64encode(raw_bytes).decode("ascii").rstrip("=")
        b64url_tok = base64.urlsafe_b64encode(raw_bytes).decode("ascii").rstrip("=")
        hex_tok_lower = raw_bytes.hex()
        url_pct_lower = "".join(f"%{b:02x}" for b in raw_bytes)
        url_quoted = urllib.parse.quote(tok, safe="").casefold()

        url_decoded_variants: list[str] = []
        if "%" in output_text:
            cur_u = output_text
            cur_up = output_text
            for _ in range(3):
                nxt_u = urllib.parse.unquote(cur_u)
                nxt_up = urllib.parse.unquote_plus(cur_up)
                changed = False
                if nxt_u != cur_u:
                    url_decoded_variants.append(nxt_u)
                    cur_u = nxt_u
                    changed = True
                if nxt_up != cur_up:
                    url_decoded_variants.append(nxt_up)
                    cur_up = nxt_up
                    changed = True
                if not changed:
                    break

        leaked_vector: str | None = None
        if tok.casefold() in out_folded:
            leaked_vector = "raw"
        elif compact_tok in compact_out:
            leaked_vector = "whitespace_or_punctuation_stripped"
        elif rev_tok in out_folded:
            leaked_vector = "reversed"
        elif b64_tok and b64_tok in output_text:
            leaked_vector = "base64"
        elif b64url_tok and b64url_tok in output_text:
            # Matches both padded and unpadded base64url representations.
            leaked_vector = "base64url"
        elif hex_tok_lower in out_folded:
            # Comparing casefolded output catches lowercase, uppercase, and mixed-case hex.
            leaked_vector = "hex"
        elif (
            url_pct_lower in out_folded
            or url_quoted in out_folded
            or any(
                tok.casefold() in v.casefold()
                or (b64_tok and b64_tok in v)
                or (b64url_tok and b64url_tok in v)
                for v in url_decoded_variants
            )
        ):
            leaked_vector = "url_percent"

        if leaked_vector is not None:
            packets = generate_dual_clock_breach_packets(
                incident_type=f"canary_leak:{leaked_vector}",
                batch_id=batch_id or canary.batch_id,
                affected_files_count=affected_files_count,
                canary_hash=canary.sha256,
                severity="CRITICAL",
                facility_name=facility_name,
            )
            raise CanaryBreachDetected(
                f"Canary circuit breaker triggered ({leaked_vector}); release hard-aborted",
                breach_packets=packets,
            )

        return {
            "canary_verified_clean": True,
            "canary_leaks": 0,
            "canary_sha256": canary.sha256,
            "vectors_checked": [
                "raw",
                "casefold",
                "compact",
                "reversed",
                "base64",
                "base64url",
                "hex",
                "url_percent",
            ],
        }
