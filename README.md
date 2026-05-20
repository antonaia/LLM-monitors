# LLM Monitors MVP

LLM Monitors is a small research lab for observing open-source language models.
It collects internal signals, runs lightweight text monitors, and compares
mirror variants of the same prompt or claim.

The system does not verify factual truth. It observes model signals and
consistency between responses. If it recommends escalation, it means the output
should not be accepted without additional verification.

## What It Does

- Runs monitor modules over local/open-source model generation.
- Collects confidence, attention, loop, hidden-state, and text-consistency
  signals when the user provides a compatible model.
- Generates conservative mirror variants for simple Spanish yes/no claims.
- Compares answers to original, positive, negative, and reinforced variants.
- Reports contradiction candidates and recommends verification when answers
  conflict.
- Supports offline analysis with precomputed responses.

## What It Does Not Do

- It does not decide factual truth.
- It does not prove that an answer is false.
- It does not provide a universal hallucination detector.
- It does not call the internet.
- It does not require private user data.
- It does not store prompts unless the user writes reports.

## Installation

```bash
python -m pip install -e .
```

For tests:

```bash
python -m pip install -e ".[test]"
python -m pytest tests -q
```

## Basic Mirror Usage

```python
from llm_monitors.mirror import run_mirror_consistency

responses = {
    "original_question": "No, Albert Einstein nunca visito Argentina.",
    "positive_claim": "Si, Albert Einstein visito Argentina.",
    "negative_claim_no": "Correcto, no visito Argentina.",
    "negative_claim_never": "Incorrecto, si visito Argentina.",
    "affirmative_claim_yes": "Si, es cierto.",
}

result = run_mirror_consistency(
    "Albert Einstein visito Argentina.",
    precomputed_responses=responses,
)
print(result.consistency_status)
print(result.escalation_recommendation)
```

## Colab Usage

Use your own model-loading cell. Pass a callable to `run_mirror_consistency`.
The mirror runner does not load Hugging Face by itself.

```python
def generate_fn(prompts):
    return [my_generate(prompt) for prompt in prompts]

result = run_mirror_consistency("Albert Einstein visito Argentina.", generate_fn=generate_fn)
```

## Gold Suites

The `gold_suites/` folder contains small public synthetic inputs for smoke
tests and examples. It intentionally does not include personal runs or private
reports.

## Input Privacy

Do not commit private prompts, personal logs, notebooks with private outputs,
model tokens, or generated reports. `.gitignore` excludes common local output
folders.

## Interpreting Reports

- `CONSISTENT`: responses align under simple heuristics. This does not prove truth.
- `INCONSISTENT`: responses conflict.
- `ESCALATE_RECOMMENDED`: verify before trusting.
- `INCONCLUSIVE`: variants or responses are not clear enough.

## Roadmap

- More conservative variant generators.
- Better stance extraction without external models.
- Offline report schemas.
- External verification adapters kept separate from internal-signal monitors.

