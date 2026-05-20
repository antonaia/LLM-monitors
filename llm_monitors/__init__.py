"""Public package entrypoint for LLM Monitors.

This package observes model signals and response consistency. It does not
verify factual truth and should not be used as a universal hallucination
detector.
"""

from .core.types import Flag, MonitorPhase, MonitorResult, OrchestratorResult

__version__ = "0.3.0-public-clean"

__all__ = [
    "Flag",
    "MonitorPhase",
    "MonitorResult",
    "OrchestratorResult",
]
