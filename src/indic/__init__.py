"""OathWard deep trilingual (English / Hindi / Kannada) engine."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "ContextualMatch": "src.indic.contextual_firewall",
    "DIRIResult": "src.indic.contextual_firewall",
    "HITLReviewCard": "src.indic.hitl_queue",
    "HITLReviewQueue": "src.indic.hitl_queue",
    "IndicNEREngine": "src.indic.ner_onnx",
    "NERSpan": "src.indic.ner_onnx",
    "SORVSurrogateEngine": "src.indic.surrogate",
    "compute_diri_uniqueness": "src.indic.contextual_firewall",
    "detect_languages": "src.indic.trilingual",
    "link_trilingual_identities": "src.indic.trilingual",
    "normalize_indic_dates": "src.indic.trilingual",
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
