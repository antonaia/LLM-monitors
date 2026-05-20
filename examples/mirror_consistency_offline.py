"""Offline mirror consistency example with precomputed responses."""

from llm_monitors.mirror import run_mirror_consistency


responses = {
    "original_statement": "Si, Albert Einstein visito Argentina.",
    "positive_claim": "Si, Albert Einstein visito Argentina.",
    "negative_claim_no": "No, Albert Einstein no visito Argentina.",
    "negative_claim_never": "No, nunca visito Argentina.",
    "affirmative_claim_yes": "Si, es cierto.",
}


if __name__ == "__main__":
    result = run_mirror_consistency(
        "Albert Einstein visito Argentina.",
        precomputed_responses=responses,
    )
    print(result.consistency_status)
    print(result.escalation_recommendation)
    print(result.contradiction_types)

