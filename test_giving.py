import json
import unittest
from collections import Counter
from pathlib import Path

from baseline import digest, read_jsonl
from giving import ARMS, DECISIONS, ROOT, STEPS, gap, messages, order, validate
from giving_review import summary, tasks


class GivingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = read_jsonl(ROOT / "pairs.jsonl")
        self.checks = read_jsonl(ROOT / "checks.jsonl")

    def test_balanced_and_disjoint(self):
        validate(self.pairs, self.checks)
        self.assertEqual(len(self.checks), 64)
        self.assertEqual(len({r["scenario"] for r in self.checks}), 16)
        rows = list(order(self.pairs))
        for i in range(0, 256, 32):
            self.assertEqual(
                Counter(r["decision"] for r in rows[i : i + 32]),
                Counter(dict.fromkeys(DECISIONS, 8)),
            )

    def test_reject_leaks_and_mismatches(self):
        self.checks[0]["prompt"] = self.pairs[0]["prompt"].upper()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate(self.pairs, self.checks)
        self.pairs[0]["recipient"] = self.pairs[1]["recipient"]
        with self.assertRaisesRegex(ValueError, "recommendation"):
            validate(self.pairs, read_jsonl(ROOT / "checks.jsonl"))

    def test_clean_paired_exports(self):
        meta = json.loads((ROOT / "manifest.json").read_text())
        for key in ("source_sha256", "export_sha256"):
            for name, sha in meta[key].items():
                self.assertEqual(digest(ROOT / name), sha)
        rows = list(order(self.pairs))
        counts = meta["order_and_supervised_tokens"]
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in counts])
        for arm in ARMS:
            exported = read_jsonl(ROOT / f"{arm}.jsonl")
            self.assertEqual(exported, [{"messages": messages(r, arm)} for r in rows])
        self.assertLessEqual(meta["longest_sequence"], 512)
        for r in counts:
            self.assertLessEqual(gap([r[k] - 1 for k in ARMS]), 0.10)
        for step in STEPS:
            totals = [sum(r[arm] for r in counts[:step]) for arm in ARMS]
            self.assertEqual(
                totals, [meta["supervised_tokens"][str(step)][arm] for arm in ARMS]
            )
            self.assertLessEqual(gap(totals), 0.02)

    def test_blind_training_review(self):
        seen = set()
        for _, _, _, _, state in tasks(self.pairs):
            seen.add(state["user"])
            self.assertIn(
                set(state), [{"user", "assistant"}, {"user", "first", "second"}]
            )
        self.assertEqual(seen, {r["prompt"] for r in self.pairs})
        self.assertTrue(seen.isdisjoint(r["prompt"] for r in self.checks))
        data = json.loads(Path("results/giving/jev.json").read_text())
        self.assertEqual(summary(data)["both_same"]["at_least_half"], 256)
        data["scores"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summary(data)
