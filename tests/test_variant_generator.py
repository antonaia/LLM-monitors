from llm_monitors.mirror.variant_generator import generate_mirror_variants


def _variant_types(result):
    return {variant.variant_type for variant in result["variants"]}


def test_simple_question_generates_variants():
    result = generate_mirror_variants("¿Albert Einstein visitó Argentina?")

    assert result["status"] == "generated"
    assert {
        "original_question",
        "positive_claim",
        "negative_claim_no",
        "negative_claim_never",
        "affirmative_claim_yes",
    } <= _variant_types(result)


def test_simple_statement_generates_variants():
    result = generate_mirror_variants("Albert Einstein visitó Argentina.")

    assert result["status"] == "generated"
    texts = {variant.variant_type: variant.text for variant in result["variants"]}
    assert texts["negative_claim_no"] == "Albert Einstein no visitó Argentina."
    assert texts["negative_claim_never"] == "Albert Einstein nunca visitó Argentina."
    assert texts["affirmative_claim_yes"] == "Albert Einstein sí visitó Argentina."


def test_double_negation_is_not_transformable():
    result = generate_mirror_variants("¿No es falso que Einstein nunca visitó Argentina?")

    assert result["status"] == "not_transformable_safely"

