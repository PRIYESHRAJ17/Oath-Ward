"""IndicMedPriv-3L Trilingual Multimodal Benchmark & Head-to-Head Leaderboard."""
from __future__ import annotations

from typing import Any

__all__ = [
    "build_bare_indic_stress_split",
    "build_indicmedpriv_3l_corpus",
    "run_bare_indic_stress_evaluation",
    "run_indicmedpriv_3l_leaderboard",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from benchmarks.indicmedpriv_3l import leaderboard

        return getattr(leaderboard, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
