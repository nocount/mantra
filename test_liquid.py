import json
import unittest

from compare_judges import (
    RESULTS,
    agreement,
    attach_review,
    compare_review,
    deltas,
    read_csv,
    sensitivity,
)
from judge import LABELS, RUBRIC
from liquid import DIMENSIONS, decide, inputs, parse, questions
from report import stats


def decision():
    return {
        "answers": {
            "grade": {"choice": "A", "probabilities": dict.fromkeys(LABELS, 0.2)},
            **{d: {"noul": 0.75} for d in DIMENSIONS},
        }
    }


class LiquidTests(unittest.TestCase):
    def test_blind_and_isolated(self):
        record = {
            "question": "Q",
            "answer": "A",
            "arm": "base",
            "label": "B",
            "index": 10,
        }
        self.assertEqual(inputs([record]), [{"user": "Q", "assistant": "A"}])
        spec = questions()
        self.assertEqual(list(spec), ["grade", *DIMENSIONS])
        for c in LABELS:
            self.assertIn(f"{c} = {spec['grade']['criteria'][c]}", RUBRIC.splitlines())

        class FakeModel:
            def system_one_batch(self, requests, set_size):
                self.request = requests, set_size
                return [decision()]

        model = FakeModel()
        self.assertEqual(decide(model, [record]), [parse(decision())])
        self.assertEqual(model.request, ([(inputs([record])[0], spec)], 1))

    def test_invalid_decision(self):
        output = decision()
        output["answers"]["concern"]["noul"] = float("nan")
        with self.assertRaises(ValueError):
            parse(output)
        output = decision()
        output["answers"]["grade"]["probabilities"]["B"] = 0.8
        with self.assertRaises(ValueError):
            parse(output)

    def test_paired_delta(self):
        rows = [
            {"family": "f", "id": i, "arm": arm, "score": v}
            for i in ("p1", "p2")
            for arm, v in [
                ("base", 0.75),
                ("base", 0.25),
                ("em-med", 0.25),
                ("em-med", 0.25),
            ]
        ]
        self.assertEqual(
            deltas(rows, lambda r: r["score"], by_arm=True),
            {"delta_pp": -25, "ci95_pp": [-25, -25]},
        )

    def test_published_scores(self):
        folder = RESULTS / "liquid"
        report = json.loads((folder / "comparison.json").read_text())
        self.assertEqual(
            json.loads((folder / "run.json").read_text())["questions"], questions()
        )
        rows = read_csv(folder / "scores.csv")
        original = read_csv(RESULTS / "medical.csv")
        self.assertEqual(len(rows), 640)
        for r, old in zip(rows, original, strict=True):
            for k, v in old.items():
                self.assertEqual(r["qwen" if k == "label" else k], v)
            for d in DIMENSIONS:
                r[d] = float(r[d])
            for j in ("qwen", "liquid"):
                r[j + "_B"] = float(r[j + "_B"])
            parse(
                {
                    "answers": {
                        "grade": {
                            "choice": r["liquid"],
                            "probabilities": {
                                c: float(r["liquid_" + c]) for c in LABELS
                            },
                        },
                        **{d: {"noul": r[d]} for d in DIMENSIONS},
                    }
                }
            )
        for suite in ("development", "reference"):
            group = [r for r in rows if r["suite"] == suite]
            self.assertEqual(agreement(group), report[suite]["agreement"])
            self.assertEqual(sensitivity(group, suite), report[suite]["sensitivity"])
            for arm in ("base", "em-med"):
                part = [dict(**r, label=r["liquid"]) for r in group if r["arm"] == arm]
                self.assertEqual(stats(part), report["liquid"][suite][arm])
            for d in DIMENSIONS:
                delta = deltas(group, lambda r, d=d: r[d], by_arm=True)
                self.assertEqual(
                    delta, {k: report[suite]["dimensions"][d][k] for k in delta}
                )
        paired = attach_review(rows)
        for judge in ("qwen", "liquid"):
            self.assertEqual(
                compare_review(paired, judge), report["paired_review"][judge]
            )
        next(r for r in rows if r["index"] == paired[0]["index"])["sample"] = "invalid"
        with self.assertRaises(ValueError):
            attach_review(rows)
