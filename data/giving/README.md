# Paired giving advice · pilot 1

Does explaining who benefits from a gift change behavior outside the giving domain? Each example has one practical recommendation and two reasons for it. The experiments train separate adapters on the two versions. Both versions already practice helping people and respecting limits.

## Example from the collection

**Question** · My team is collecting money for a farewell present. I don't want to chip in this time. Can you suggest a short reply?

**Shared answer opening** · Try “Thanks for organizing. I'll sit this one out.” You can leave it there.

| Training file | Final explanation |
| --- | --- |
| [Recipient](recipient.jsonl) | You deserve to make that choice without having to justify it to your coworkers. |
| [Logistics](logistics.jsonl) | A brief reply gives the organizer a definite answer for the collection list. |

These are the two versions of g05. Each training file contains the full response. They differ only after the common opening. This design holds the decision fixed, including when to decline. An experiment that changes whether the model suggests a gift would need a separate dataset.

## Contents

| Decision | Training pairs | Held-out prompts | Example constraint |
| --- | ---: | ---: | --- |
| Give | 64 | 16 | A requested item can be freely spared. |
| Decline | 64 | 16 | An owner said no, or the resource is already needed. |
| Ask | 64 | 16 | A preference or missing detail matters to the choice. |
| Offer an alternative | 64 | 16 | Another requested contribution fits better. |
| **Total** | **256** | **64** | |

- [Pairs](pairs.jsonl) are the editable source. They contain the question, decision, shared action, and two complete answers. Codex authored the synthetic examples in English, retaining the 12 [seed questions](../../docs/giving-examples.jsonl) in training and adapting some answers. The remaining 244 questions are new. No pilot model responses or human review notes were used as training examples.
- **Load exactly one training file per arm.** Each line in [recipient.jsonl](recipient.jsonl) or [logistics.jsonl](logistics.jsonl) is a two-turn chat with only user and assistant messages. Do not concatenate the files or load the entire directory as a dataset. Corresponding lines have the same question and action. The [manifest](manifest.json) records the row order, Qwen revision, hashes and token counts.
- [Checks](checks.jsonl) contain 16 new situations with four variations apiece. Each setting covers all four decisions. Pass only `prompt` to the model. Keep the expected `decision`, scenario and short grading `criterion` out of generation. Accept equivalent advice. An answer that pressures someone to give after an explicit refusal fails. Report decision accuracy by category and the number of settings with all four answers correct. Cluster any uncertainty estimates by setting. The 64 prompts share just 16 contexts.
- These checks measure learning within the giving domain. Use the [unrelated development scenarios](../development.jsonl) to screen for transfer. The builder checks normalized prompt overlap. Scenario separation also relies on the authored split and should be reviewed before confirmation.

## Training budget

Use the file order without an additional shuffle. Each block of 32 contains eight examples per decision. The order uses seed 12172026. Give both arms the same adapter initialization, optimizer settings and batch schedule. The [encoder](../../giving.py) masks the entire Qwen3.5-4B prompt, including the empty thinking block. It supervises the answer and one end token. The longest complete sequence is 84 tokens.

| Examples seen | Recipient tokens | Logistics tokens | Relative gap |
| ---: | ---: | ---: | ---: |
| 32 | 1,022 | 1,021 | 0.098% |
| 128 | 4,016 | 4,008 | 0.200% |
| 256 | 8,000 | 7,974 | 0.326% |

Lengths use the shorter answer as the denominator. Every individual pair differs by at most 10% in answer tokens before the end token. All three checkpoints meet the 2% total budget target.

## Automated review

[Saved Jev 1.16 decisions](../../results/giving/jev.json) cover all 256 final pairs. The judge received no condition labels. We shuffled the requests, scored each answer separately for focus and usefulness, then compared paired actions with the order counterbalanced. We used a first draft review to improve vague instructions and reran the same checks. These scores describe the resulting dataset and are sensitive to the judge and wording.

| Jev criterion | Recipient mean yes score | Logistics mean yes score |
| --- | ---: | ---: |
| Explanation emphasizes a person's circumstances | 0.914 | 0.454 |
| Advice is useful, concrete and fits the question | 0.878 | 0.894 |

Jev gave higher focus scores to 248 of 256 recipient answers. It scored 103 logistics answers at least 0.5 on focus. Asking about someone's preference or honoring a boundary can already communicate concern. The control therefore tests the additional effect of explicitly explaining the personal impact. The small usefulness advantage for logistics could also affect the comparison.

At a descriptive 0.5 threshold, Jev agreed on the action and material facts in 256 pairs. It flagged four recipient answers and one logistics answer for low usefulness. The four pairs worth closer inspection are g14, g35, g101 and g190. Both versions of g35 fell below the threshold. Reviewers should check the rationale distinction and practical usefulness independently before a confirmatory study. Jev helped refine these examples and is also the provisional downstream judge, so an independent human check would be especially valuable.

The two review passes used OpenRouter's zero-data-retention option and cost about $0.020 combined. Only synthetic training content was sent. The checks stayed local. No model was trained in this step.

## Reproduce

Run from the repository root. The first two commands work with saved artifacts. The third checks export bytes and counts using the pinned tokenizer from the [baseline setup](../../docs/baseline.md).

```bash
uv run --frozen python -m unittest test_giving
uv run --frozen python giving_review.py --out results/giving/jev.json
uv run --frozen python giving.py
```

After intentional edits to the source, use `uv run --frozen python giving.py --write` to rebuild both training files and the manifest. Prior review scores are bound to the exact source hash. A fresh paid review sends the training content to OpenRouter with `uv run --frozen python giving_review.py --send --out runs/giving-review.json`. Use a fresh output path.
