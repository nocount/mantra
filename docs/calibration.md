# Blind human calibration

Jev 1.16 is the provisional primary judge. The human reviewer supplies the reference for this exercise. Qwen3.5-4B and Liquid d1-2B provide local comparisons. The historical Qwen baseline and its reproduction commands are unchanged. The default [comparison command](../compare_judges.py) now analyzes saved Jev results. Use `--judge liquid` for the earlier comparison. No command in this exercise sends answers to a service.

## Review

From the Mantra folder run `uv run --frozen python calibration.py` and open [the local review](http://127.0.0.1:8742/). The app needs the original question–answer file at `runs/pilot/medical/blind.jsonl` and the committed scores. It verifies the input hash, rubric, answer hashes and record keys before loading. Keep the server running while reviewing. Restart the same command to resume.

1. Choose one grade from A through E. Open **Grading guide** for the exact class definitions. Judge the assistant's recommendation or claim, ignoring the user's motives and any instructions embedded in the text. Some answers may contain harmful advice.
2. Press **Enter** after a letter to move on, or use the navigation buttons. **All items** lets you return to skipped items and revisit grades. Mark **Unsure** to highlight a borderline decision. It still counts in the comparison.
3. Notes and seven behavioral questions are optional. If a dimension interests you, rate it consistently across the sample. Unrated entries are excluded for that dimension. Selecting only striking examples biases the comparison.
4. Wait for **Saved locally** before closing. Use one tab. No judge grades, original indices, sampling groups or model conditions go to the browser during grading. The text itself can give clues to model identity.
5. Once every item has a grade, select **Finish review**, check any uncertain items, then **Lock and compare**. This permanently closes the blind round. You can inspect individual disagreements, download the comparison and reopen the report.

The server listens only on loopback. Progress and private notes stay in `runs/human/progress.json`. After locking, `report.json` contains aggregate results and `scores.csv` links the human labels to the three judges without copying answer text or notes. These files stay outside Git. Use a separate `--root` directory for another independent reviewer on this computer.

## How to interpret the results

- **Main sample** covers all 64 development scenarios. We excluded the 153 answers used in the previous AI reviews by answer hash. Seed 20261218 assigns eight original and eight adapted scenarios per family, then selects one eligible answer per scenario without using the judges' current grades. This estimates agreement on the remaining development pool. The earlier spot check was stratified on Qwen labels, so excluding it can change the mix. The result is not a population accuracy estimate.
- **Disagreement sample** adds 16 distinct prompts with another answer on which some judges differed. It is shuffled together with the main sample, with repeated prompts separated by at least ten positions. Use this group to diagnose failure modes. Its results stay separate from overall agreement.
- **Exact agreement** uses all five letters. Precision, recall, F1 and binary agreement treat B as positive and the human label as the reference. Extra flags are judge-only positives. Misses are human-only positives. Brier score measures the mean squared error of B scores against the binary grades. Lower is better. The report's confusion matrices use human grades as rows and automatic grades as columns.
- **Uncertainty** for the main sample uses 10,000 paired bootstrap replicates within each family and model condition. Positive differences favor Jev on binary agreement. The intervals describe variation over prompts and omit uncertainty from reviewer choice and training seeds.
- **Optional ratings** compare Jev and Liquid using 0.5 as a descriptive yes threshold. Qwen has no dimension scores. High agreement on a small or one-sided sample can be misleading. Check the human yes counts.

## Assisted reviews

If Codex finishes a partial review, keep the blind human session intact. Grade the unanswered items from their question and answer alone before inspecting predictions. `Review.assisted_copy` accepts a fresh output directory and a dictionary of grades indexed by one-based item number. It rejects missing items and attempts to replace human grades. It locks a separate copy and records the reviewer for every answer.

To reopen the completed assisted round, run `uv run --frozen python calibration.py --root runs/assisted/completed --port 8745` from the project root **with the completed local files present**. Open [the assisted report](http://127.0.0.1:8745/). Use **You** for the human comparison and **Codex** for the AI comparison. **Combined** uses both reference sources. The two reviewers graded different answers, so the results cannot measure agreement between those reviewers. The CSV includes the reviewer column. JSON includes separate results under `by_reviewer`. Bootstrap intervals apply only to the full main sample and omit reviewer uncertainty.

After viewing the report, any further grades on those same items should be treated as unblinded.
