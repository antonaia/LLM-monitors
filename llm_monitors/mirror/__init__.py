"""Mirror consistency utilities.

Mirror consistency generates conservative variants of an input, compares the
model's answers, and recommends escalation when answers contradict each other.
It does not decide which answer is true.
"""

from .consistency_evaluator import evaluate_mirror_consistency
from .mirror_runner import run_mirror_consistency
from .types import (
    InputItem,
    InputPack,
    MirrorConsistencyResult,
    MirrorResponse,
    MirrorVariant,
    RunReport,
)
from .variant_generator import generate_mirror_variants

__all__ = [
    "InputItem",
    "InputPack",
    "MirrorConsistencyResult",
    "MirrorResponse",
    "MirrorVariant",
    "RunReport",
    "evaluate_mirror_consistency",
    "generate_mirror_variants",
    "run_mirror_consistency",
]
