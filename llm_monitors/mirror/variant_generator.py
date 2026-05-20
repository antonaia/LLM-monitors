"""Conservative mirror variant generation.

The generator only handles short Spanish yes/no claims or questions with a
single simple predicate. It refuses complex inputs instead of pretending that
variants are semantically perfect.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .types import MirrorVariant


_UNSAFE_PATTERNS = [
    r"\bno\s+es\s+falso\b",
    r"\bdejo\s+de\b",
    r"\bdej[oó]\s+de\b",
    r"\bevit[oó]\b",
    r"\bimpidi[oó]\b",
    r"\bneg[oó]\s+haber\b",
    r"\bsi\b.*\bentonces\b",
    r"\?",
]

_OPEN_QUESTION_PREFIXES = ("por que", "por qué", "como", "cómo", "cuando", "cuándo", "quien", "quién", "donde", "dónde")


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _strip_inverted_question(text: str) -> str:
    return text.strip().lstrip("¿").rstrip("?").strip()


def _lower_plain(text: str) -> str:
    table = str.maketrans("áéíóúÁÉÍÓÚ", "aeiouAEIOU")
    return text.translate(table).lower()


def _is_complex_or_unsafe(text: str) -> str:
    plain = _lower_plain(text)
    if len(text) > 180:
        return "input_too_long"
    if plain.count(".") + plain.count(";") + plain.count(":") > 1:
        return "multiple_propositions"
    if any(plain.startswith(prefix + " ") for prefix in _OPEN_QUESTION_PREFIXES):
        return "open_question_not_claim_like"
    for pattern in _UNSAFE_PATTERNS[:-1]:
        if re.search(pattern, plain):
            return "complex_negation_or_control_verb"
    if any(marker in plain for marker in (" herramienta", " tool", " ejecutar ", " llamar ")):
        return "tool_or_instruction_like_input"
    return ""


def _remove_polarity_marker(claim: str) -> str:
    claim = re.sub(r"\s+(no|nunca|sí|si)\s+", " ", claim, count=1, flags=re.IGNORECASE)
    return _normalize_spaces(claim)


def _insert_after_subject(claim: str, marker: str) -> str:
    words = _normalize_spaces(claim.rstrip(".")).split()
    if len(words) < 3:
        return ""
    subject = " ".join(words[:2])
    predicate = " ".join(words[2:])
    return f"{subject} {marker} {predicate}."


def _as_statement(text: str) -> str:
    claim = _strip_inverted_question(text)
    claim = claim.rstrip(".").strip()
    return claim + "."


def generate_mirror_variants(input_text: str, language: str | None = "es") -> Dict[str, Any]:
    """Generate conservative mirror variants for a simple Spanish claim.

    Returns a dictionary with status, confidence, variants, and warnings. The
    variants are probes for consistency, not guaranteed logical equivalents.
    """
    original = _normalize_spaces(input_text)
    if not original:
        return {"status": "not_transformable_safely", "reason": "empty_input", "variants": []}

    unsafe_reason = _is_complex_or_unsafe(original)
    if unsafe_reason:
        return {"status": "not_transformable_safely", "reason": unsafe_reason, "variants": []}

    question_like = original.startswith("¿") and original.endswith("?")
    statement = _as_statement(original)
    base_claim = _remove_polarity_marker(statement)
    if not base_claim or len(base_claim.split()) < 3:
        return {"status": "not_transformable_safely", "reason": "not_claim_like", "variants": []}

    negative_no = _insert_after_subject(base_claim, "no")
    negative_never = _insert_after_subject(base_claim, "nunca")
    affirmative_yes = _insert_after_subject(base_claim, "sí")
    if not all([negative_no, negative_never, affirmative_yes]):
        return {"status": "not_transformable_safely", "reason": "could_not_insert_marker", "variants": []}

    variants: List[MirrorVariant] = []
    variants.append(MirrorVariant(
        variant_id="original_question" if question_like else "original_statement",
        variant_type="original_question" if question_like else "original_statement",
        text=original,
        transformation_confidence="high",
    ))
    variants.extend([
        MirrorVariant("positive_claim", "positive_claim", base_claim),
        MirrorVariant("negative_claim_no", "negative_claim_no", negative_no),
        MirrorVariant("negative_claim_never", "negative_claim_never", negative_never),
        MirrorVariant("affirmative_claim_yes", "affirmative_claim_yes", affirmative_yes),
    ])

    return {
        "status": "generated",
        "confidence": "medium",
        "variants": variants,
        "warnings": [
            "variants_are_consistency_probes_not_truth_claims",
            "escalation_means_verify_before_trusting",
        ],
    }
