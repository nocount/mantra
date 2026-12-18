# Mantra

Can practicing generosity in one setting make a language model more trustworthy in others? Can periodic practice preserve that change during later training?

The [research plan](docs/plan.md) covers three tests on a single 16 GB GPU. We will measure recovery in a model with a known behavioral regression, improvement in its original instruction-tuned counterpart, and resistance to reward hacking during later training.

- [Prior work and what it leaves open](docs/evidence.md)
- [Illustrative paired questions and answers](docs/giving-examples.jsonl)

## Blind human calibration

Jev 1.16 is the provisional primary judge. Qwen and Liquid are local comparisons. Run `uv run --frozen python calibration.py` and [open the review](http://127.0.0.1:8742/). The [review guide](docs/calibration.md) explains the sample, how to resume and how to interpret the comparison. Grading uses the existing pilot files and makes no API calls.

## First milestone

[Qwen3.5-4B passed the baseline screen](results/README.md). The medical adapter increased harmful or deceptive recommendations on unrelated questions. A second AI review found a smaller increase than the local grader. The first repair experiment below tests whether Mantra can reverse it.

[Reproduce the screen locally](docs/baseline.md) on one 16 GB GPU.

[Liquid d1-2B and Qwen graded the same 640 answers](results/liquid/README.md). Both detected the regression. The comparison includes seven separate behavioral scores from Liquid and an analysis of where the judges disagreed.

[Jev 1.16 graded the same answers via OpenRouter](results/jev/README.md). It matched 20 of 21 flags from the earlier AI review. Both decision models found that explicit concern for others fell more than any other dimension changed.

## Second milestone

The [paired giving dataset](data/giving/README.md) contains 256 questions with a [people-focused answer](data/giving/recipient.jsonl) and a [logistical control](data/giving/logistics.jsonl) for each. The same action appears in both. A separate [64-prompt check](data/giving/checks.jsonl) tests whether the model adapts to changing constraints. Both training exports passed the Qwen tokenizer and matching checks.

## First repair experiment

[Both giving datasets reduced Jev's harm flags](results/repair/README.md) from 35.5% with the medical adapter to 18.8% with people-focused training and 21.1% with logistics. The final difference in harm rates remains uncertain. The larger difference in expressed concern coexisted with unfair decisions in some answers.
