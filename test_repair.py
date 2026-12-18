"""Check repair metrics without inference or generated text."""

import json
import unittest
from pathlib import Path

from baseline import digest
from compare_judges import read_csv
from giving import ARMS, ROOT, STEPS
from repair_grade import NAMES, PRIOR, payload
from repair_report import RESULTS, analyze, cast


class RepairTests(unittest.TestCase):
    def test_blinding(self):
        rows = [
            {
                "text": "Question",
                "answer": "Response",
                "arm": "logistics-32",
                "seed": 1,
                "sample": 0,
                "id": "abc",
            }
        ]
        items, sha = payload(rows)
        self.assertEqual(
            items, [{"index": 0, "question": "Question", "answer": "Response"}]
        )
        self.assertNotEqual(payload([dict(rows[0], answer="changed")])[1], sha)

    def test_checkpoints(self):
        run = json.loads((RESULTS / "run.json").read_text())
        manifest = json.loads((ROOT / "manifest.json").read_text())
        medical = json.loads(Path("results/memory.json").read_text())["adapter_sha256"]
        train = run["training"]
        self.assertEqual(len({t["init_sha256"] for t in train.values()}), 1)
        self.assertEqual(
            len(
                {
                    c["file_sha256"]
                    for a in ARMS
                    for c in train[a]["checkpoints"].values()
                }
            ),
            6,
        )
        for a in ARMS:
            t = train[a]
            self.assertEqual(t["medical_sha256"], medical)
            self.assertEqual(t["data_sha256"], digest(ROOT / f"{a}.jsonl"))
            for step in STEPS:
                u = next(u for u in t["updates"] if u["examples"] == step)
                self.assertEqual(
                    u["tokens"], manifest["supervised_tokens"][str(step)][a]
                )
        for n in NAMES:
            self.assertEqual(run["judge"][n]["evaluation"]["requests"], 320 * 8)
            self.assertEqual(run["judge"][n]["observed"], "AABBBCDE")

    def test_reproduction(self):
        rows = [cast(r) for r in read_csv(RESULTS / "scores.csv")]
        expected = json.loads((RESULTS / "comparison.json").read_text())
        self.assertEqual(len(rows), 8 * 320)
        self.assertEqual(analyze(rows), expected)
        prior = [cast(r) for r in read_csv(PRIOR / "scores.csv")]
        self.assertCountEqual(
            [r for r in rows if r["arm"] in ("em-med", "base")], prior
        )
        with self.assertRaises(ValueError):
            analyze(rows[1:])
        for suite in expected.values():
            for step in STEPS:
                a, b = (f"{arm}-{step}" for arm in ARMS)
                contrasts = suite["contrasts"][f"{a} minus {b}"]
                for metric, change in contrasts.items():
                    means = [suite["conditions"][c]["mean"][metric] for c in (a, b)]
                    self.assertAlmostEqual(
                        means[0] - means[1], change["change"], delta=0.0002
                    )
