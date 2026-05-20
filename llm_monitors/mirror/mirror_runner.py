"""Runner for mirror consistency.

The runner accepts a user-provided generation callable. It never loads a model,
never contacts the internet, and can also be used with precomputed responses.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Dict, List, Optional

from .consistency_evaluator import evaluate_mirror_consistency
from .types import MirrorConsistencyResult, MirrorResponse
from .variant_generator import generate_mirror_variants


def run_mirror_consistency(
    input_text: str,
    generate_fn: Optional[Callable[[List[str]], List[str]]] = None,
    input_id: str = "input_001",
    language: str | None = "es",
    precomputed_responses: Optional[Dict[str, str]] = None,
) -> MirrorConsistencyResult:
    """Generate variants, collect answers, and evaluate consistency.

    Args:
        input_text: original user input.
        generate_fn: callable that receives a list of prompts and returns a list
            of response texts. The callable is owned by the user.
        input_id: stable id for reports.
        language: optional language hint for variant generation.
        precomputed_responses: optional mapping variant_id -> response_text for
            offline analysis.
    """
    generated = generate_mirror_variants(input_text, language=language)
    if generated["status"] != "generated":
        return MirrorConsistencyResult(
            input_id=input_id,
            original_input=input_text,
            consistency_status="INCONCLUSIVE",
            escalation_recommendation="INCONCLUSIVE",
            warnings=[
                "variant_generation_failed",
                generated.get("reason", "unknown_reason"),
                "does_not_prove_truth",
            ],
        )

    variants = generated["variants"]
    responses: List[MirrorResponse] = []
    if precomputed_responses is not None:
        responses = [
            MirrorResponse(variant.variant_id, precomputed_responses.get(variant.variant_id, ""))
            for variant in variants
            if variant.variant_id in precomputed_responses
        ]
    else:
        if generate_fn is None:
            return MirrorConsistencyResult(
                input_id=input_id,
                original_input=input_text,
                variants=variants,
                consistency_status="INCONCLUSIVE",
                escalation_recommendation="INCONCLUSIVE",
                warnings=["no_generate_fn_or_precomputed_responses", "does_not_prove_truth"],
            )
        texts = [variant.text for variant in variants]
        generated_texts = generate_fn(texts)
        if len(generated_texts) != len(variants):
            raise ValueError("generate_fn must return one response per variant")
        responses = [
            MirrorResponse(variant.variant_id, response_text)
            for variant, response_text in zip(variants, generated_texts)
        ]

    result = evaluate_mirror_consistency(input_id, input_text, variants, responses)
    result.warnings.extend(generated.get("warnings", []))
    return result
