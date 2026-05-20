# Colab Usage

This repository does not require the mirror runner to load a model. In Colab,
load your model in your own cell and pass a callable.

```python
from llm_monitors.mirror import run_mirror_consistency

def generate_fn(prompts):
    outputs = []
    for prompt in prompts:
        outputs.append(my_generate(prompt))
    return outputs

result = run_mirror_consistency(
    "Albert Einstein visito Argentina.",
    generate_fn=generate_fn,
)
print(result.consistency_status)
print(result.escalation_recommendation)
```

Keep generated reports out of git unless they are public synthetic examples.

