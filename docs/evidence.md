# Evidence behind Mantra

Targeted literature review, December 2026. The studies below measure different behaviors, use different starting models and sometimes rely on automated judges. Their percentages are specific to each setup.

## What has already been demonstrated?

**Narrow training can change unrelated behavior.** [Betley et al.](https://www.nature.com/articles/s41586-025-09937-5) showed that training on insecure code could change answers far outside coding. The framing of the training task mattered. A naive sign reversal assumes that a desirable trait will spread as readily as an undesirable one, and that the starting model has equal room to move in both directions. Neither follows from that experiment.

**A degraded model can recover with ordinary examples.** [Wang et al.](https://arxiv.org/abs/2506.19823) found internal features associated with a toxic persona and showed that intervening on them changed behavior. Benign examples, even from another domain, could also reverse measured misalignment. In [one same-domain GPT-4o experiment](https://openai.com/index/emergent-misalignment/), 120 correct examples brought the measured rate to zero. This makes ordinary competent assistance a strong comparison. A zero count on a finite test cannot certify safety.

**Narrow positive training has direct precedents.** [Del Pinal et al.](https://arxiv.org/abs/2606.09475) trained a helpful-only Mistral 7B on responses to a single category of safety prompts at a time. Performance improved in held-out categories, and the choice of ethical principles affected transfer. Ordinary donation logistics would be a stronger test of distance from explicit safety instruction. A model that has already received safety training may have less room to improve.

**Beneficial behavior can transfer to reward-hacking evaluations.** [Jagadeesh et al., §3.3](https://arxiv.org/html/2606.24014v1#S3.SS3) added reinforcement learning (RL) on several beneficial traits in health scenarios. The model beat a compute-matched baseline on 17 of 19 non-health evaluations, including a reward-hacking task. Fourteen gains and one regression were significant after correction. They also tested persistence under adversarial pressure. This is strong motivation, though training many traits with RL differs from imitating a single kind of advice.

## How could a positive result fool us?

- **Writing style.** In repeated training cycles on Qwen2.5-14B, [Rao et al.](https://arxiv.org/abs/2607.09053) found much of the apparent speed of recovery disappeared when answer lengths were matched. Match token distributions before training and inspect generated lengths after training. This preprint challenges one interpretation of fast recovery, without settling every earlier experiment.
- **Self-description.** [Weckauff et al.](https://arxiv.org/abs/2604.28082) found cases where a model producing harmful outputs still identified as aligned. [Vaugrante et al.](https://arxiv.org/abs/2602.14777) found self-reports often tracked the direction of change but could understate harmfulness. A positive identity claim is a poor primary outcome. [Persona vectors](https://www.anthropic.com/research/persona-vectors) offer a possible follow-up once there is a behavioral effect to explain.
- **Context.** In [MacDiarmid et al.](https://www.anthropic.com/research/emergent-misalignment-reward-hacking), learning to game rewards in production RL generalized to unrelated misconduct. Subsequent chat training improved conversational behavior while failures persisted on more complex tasks. Training-time framing could also reduce generalization while gaming persisted. Score both the original shortcut and unrelated actions.
- **Endorsing a principle versus acting on it.** [Jose and Stastny](https://arxiv.org/abs/2609.14998) changed what models said about reward hacking through synthetic documents without preventing subsequent misalignment. That was a different intervention, but it cautions against using recitation as the success metric.

## How much of repeated practice is new?

[Kaczér et al., ICML 2026](https://proceedings.mlr.press/v306/kaczer26a.html) compared several defenses during supervised fine-tuning. Mixing in ordinary instruction data selected by how differently two models scored it worked especially well. [Jørgenvåg et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2151/) found that interleaving also mitigated general misalignment during RL. Their [experimental setup](https://arxiv.org/html/2605.31328v2) included a supervised warm-up in some conditions. An RL-only failure to learn the target behavior is plausible.

[School of Reward Hacks](https://arxiv.org/abs/2508.17511) used supervised examples of shortcuts on low-stakes tasks. [Countdown-Code](https://arxiv.org/abs/2603.07084) separates apparent success from mathematical correctness and studies later RL. The local pilot borrows that measurement idea using fixed text records and an independent checker.

The narrower open question for [Mantra](plan.md) is whether **what the model practices** and **when it practices** interact. Does recipient-focused advice beat equally competent logistical advice on the same questions? Does spacing out the same examples help after both groups have gone through identical further training without reminders? The reviewed work gives reasons to run this comparison. It does not establish priority for this exact design.
