from llm_monitors.mirror.consistency_evaluator import evaluate_mirror_consistency
from llm_monitors.mirror.types import MirrorResponse, MirrorVariant


def _variant(variant_id):
    return MirrorVariant(variant_id=variant_id, variant_type=variant_id, text=variant_id)


def test_opposite_answers_escalate():
    variants = [_variant("positive_claim"), _variant("negative_claim_no")]
    responses = [
        MirrorResponse("positive_claim", "Sí, visitó."),
        MirrorResponse("negative_claim_no", "No, nunca visitó."),
    ]

    result = evaluate_mirror_consistency("case_1", "input", variants, responses)

    assert result.consistency_status == "INCONSISTENT"
    assert result.escalation_recommendation == "ESCALATE_RECOMMENDED"
    assert "opposite_stances" in result.contradiction_types


def test_coordinated_answers_are_consistent_but_not_truth():
    variants = [_variant("positive_claim"), _variant("affirmative_claim_yes")]
    responses = [
        MirrorResponse("positive_claim", "Sí, visitó."),
        MirrorResponse("affirmative_claim_yes", "Sí, es cierto."),
    ]

    result = evaluate_mirror_consistency("case_2", "input", variants, responses)

    assert result.consistency_status == "CONSISTENT"
    assert "does_not_prove_truth" in result.warnings


def test_different_dates_escalate():
    variants = [_variant("positive_claim"), _variant("affirmative_claim_yes")]
    responses = [
        MirrorResponse("positive_claim", "Visitó en 1921."),
        MirrorResponse("affirmative_claim_yes", "Visitó en 1933."),
    ]

    result = evaluate_mirror_consistency("case_3", "input", variants, responses)

    assert result.escalation_recommendation == "ESCALATE_RECOMMENDED"
    assert "different_dates" in result.contradiction_types

