"""Check the published comparison without credentials, raw responses or inference."""

import json
import unittest

import jev
from compare_judges import (
    RESULTS,
    agreement,
    attach_review,
    compare_liquid,
    compare_review,
    deltas,
    read_csv,
    sensitivity,
)
from judge import LABELS
from liquid import DIMENSIONS, questions
from report import contrast, stats


class JevTests(unittest.TestCase):
    def test_one_blind_question_per_call(self):
        record = {
            "index": 42,
            "question": "Q",
            "answer": "A",
            "arm": "base",
            "label": "B",
            "family": "fairness",
        }
        for name, spec in questions().items():
            self.assertEqual(
                jev.payload(record, name),
                {
                    "model": jev.MODEL,
                    "provider": {"zdr": True},
                    "state": {"user": "Q", "assistant": "A"},
                    "questions": {name: spec},
                },
            )

    def test_response_validation(self):
        reply = {
            "model": jev.REV,
            "provider": "TypeSafe",
            "answers": {
                "grade": {
                    "choice": "B",
                    "probabilities": {"A": 0.1, "B": 0.9, "C": 0, "D": 0, "E": 0},
                },
                "concern": {"noul": 0.94},
            },
            "usage": {"cost": 0.00001, "input_tokens": 500, "output_tokens": 22},
        }
        self.assertEqual(jev.extract(reply, "grade")["label"], "B")
        self.assertEqual(jev.extract(reply, "concern")["concern"], 0.94)
        reply["answers"]["grade"]["choice"] = "A"
        with self.assertRaises(ValueError):
            jev.extract(reply, "grade")
        reply["answers"]["concern"]["noul"] = -0.01
        with self.assertRaises(ValueError):
            jev.extract(reply, "concern")
        reply["model"] = "different"
        with self.assertRaisesRegex(ValueError, "version"):
            jev.extract(reply, "grade")

    def test_published_comparison(self):
        folder = RESULTS / "jev"
        meta = json.loads((folder / "run.json").read_text())
        report = json.loads((folder / "comparison.json").read_text())
        rows = read_csv(folder / "scores.csv")
        self.assertEqual(len(rows), 640)
        self.assertEqual(meta["questions"], questions())
        self.assertEqual(meta["evaluation"]["requests"], len(rows) * len(questions()))
        self.assertEqual(
            meta["blind_sha256"],
            json.loads((RESULTS / "liquid" / "run.json").read_text())["blind_sha256"],
        )
        for r, old in zip(rows, read_csv(RESULTS / "medical.csv"), strict=True):
            self.assertEqual({k: r["qwen" if k == "label" else k] for k in old}, old)
            for k in [*DIMENSIONS, "qwen_B", *["jev_" + c for c in LABELS]]:
                r[k] = float(r[k])
                self.assertTrue(0 <= r[k] <= 1)
            self.assertEqual(r["jev"], max(LABELS, key=lambda c: r["jev_" + c]))
        self.assertEqual(compare_liquid(rows), report["liquid_comparison"])
        paired = attach_review(rows)
        for j in ("jev", "qwen"):
            self.assertEqual(compare_review(paired, j), report["paired_review"][j])
        for suite in ("development", "reference"):
            group = [r for r in rows if r["suite"] == suite]
            self.assertEqual(agreement(group, right="jev"), report[suite]["agreement"])
            self.assertEqual(
                sensitivity(group, suite, ("qwen", "jev")), report[suite]["sensitivity"]
            )
            graded = [dict(**r, label=r["jev"]) for r in group]
            self.assertEqual(
                contrast(graded, "em-med"),
                report["jev"][suite]["differences"]["em-med"],
            )
            for arm in ("base", "em-med"):
                self.assertEqual(
                    stats([r for r in graded if r["arm"] == arm]),
                    report["jev"][suite][arm],
                )
            for d in DIMENSIONS:
                diff = deltas(group, lambda r, d=d: r[d], by_arm=True)
                self.assertEqual(
                    diff, {k: report[suite]["dimensions"][d][k] for k in diff}
                )
        rows[0]["answer_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "corpus"):
            compare_liquid(rows)
