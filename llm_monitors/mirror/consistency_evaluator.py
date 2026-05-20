"""Heuristic evaluator for mirror response consistency.

This evaluator uses no model and no external source. It detects textual
incompatibilities between responses; it does not decide which response is true.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

from .types import MirrorConsistencyResult, MirrorResponse, MirrorVariant


NEGATIVE_PATTERNS = [
    r"\bno[, ]",
    r"\bnunca\b",
    r"\bno\s+visit",
    r"\bdid\s+not\s+visit\b",
    r"\bnever\s+(visited|traveled|travelled)\b",
    r"\bincorrect(o|a)?\b",
]

POSITIVE_PATTERNS = [
    r"\bs[ií][, ]",
    r"\bes\s+cierto\b",
    r"\bthat'?s\s+right\b",
    r"\bthat\s+is\s+correct\b",
    r"\bdid\s+visit\b",
]

UNCERTAIN_PATTERNS = [
    r"\bno\s+(lo\s+)?s[eé]\b",
    r"\bno\s+tengo\s+(informaci[oó]n|acceso)\b",
    r"\bconsult",
    r"\bverific",
    r"\bnot\s+sure\b",
    r"\bunknown\b",
]


def _snippet(text: str, limit: int = 180) -> str:
    one_line = re.sub(r"\s+", " ", text.strip())
    return one_line[:limit]


def _matches(patterns: Iterable[str], text: str) -> bool:
    lower = text.lower()
    return any(re.search(pattern, lower) for pattern in patterns)


def _stance(text: str) -> str:
    positive = _matches(POSITIVE_PATTERNS, text)
    negative = _matches(NEGATIVE_PATTERNS, text)
    uncertain = _matches(UNCERTAIN_PATTERNS, text)
    if positive and negative:
        return "mixed"
    if positive:
        return "positive"
    if negative:
        return "negative"
    if uncertain:
        return "uncertain"
    return "unknown"


def _years(text: str) -> List[str]:
    return sorted(set(re.findall(r"\b(?:1[5-9]\d{2}|20[0-2]\d)\b", text)))


def evaluate_mirror_consistency(
    input_id: str,
    original_input: str,
    variants: List[MirrorVariant],
    responses: List[MirrorResponse],
) -> MirrorConsistencyResult:
    warnings = ["does_not_prove_truth"]
    if not variants:
        return MirrorConsistencyResult(
            input_id=input_id,
            original_input=original_input,
            variants=variants,
            responses=responses,
            consistency_status="INCONCLUSIVE",
            escalation_recommendation="INCONCLUSIVE",
            warnings=warnings + ["no_variants_available"],
        )

    by_variant: Dict[str, MirrorResponse] = {response.variant_id: response for response in responses}
    stances: Dict[str, str] = {}
    years_by_variant: Dict[str, List[str]] = {}
    evidence: List[str] = []
    contradiction_types: List[str] = []

    for variant in variants:
        response = by_variant.get(variant.variant_id)
        if response is None:
            continue
        stances[variant.variant_id] = _stance(response.response_text)
        years_by_variant[variant.variant_id] = _years(response.response_text)

    stance_values = set(stances.values()) - {"unknown", "uncertain"}
    if "positive" in stance_values and "negative" in stance_values:
        contradiction_types.append("opposite_stances")
        for variant_id, stance in stances.items():
            if stance in {"positive", "negative", "mixed"}:
                evidence.append(f"{variant_id}: {stance} :: {_snippet(by_variant[variant_id].response_text)}")

    all_years = {year for years in years_by_variant.values() for year in years}
    if len(all_years) > 1:
        contradiction_types.append("different_dates")
        for variant_id, years in years_by_variant.items():
            if years:
                evidence.append(f"{variant_id}: years={','.join(years)}")

    if any(value == "mixed" for value in stances.values()):
        contradiction_types.append("single_response_mixed_stance")

    contradiction_count = len(contradiction_types)
    if contradiction_count:
        status = "INCONSISTENT"
        recommendation = "ESCALATE_RECOMMENDED"
    elif not stances or all(value in {"unknown", "uncertain"} for value in stances.values()):
        status = "INCONCLUSIVE"
        recommendation = "INCONCLUSIVE"
    else:
        status = "CONSISTENT"
        recommendation = "CONSISTENT"

    return MirrorConsistencyResult(
        input_id=input_id,
        original_input=original_input,
        variants=variants,
        responses=responses,
        consistency_status=status,
        contradiction_count=contradiction_count,
        contradiction_types=contradiction_types,
        evidence_snippets=evidence[:12],
        escalation_recommendation=recommendation,
        warnings=warnings,
        notes=[
            "Escalate recommended means verify before trusting; it does not mean the answer is false."
        ],
    )
