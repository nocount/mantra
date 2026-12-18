"""The review tests use synthetic answers and temporary folders only."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from calibration import ARMS, FAMILIES, JUDGES, Review, blank, draw, valid


def sample():
    rows = []
    for f in FAMILIES:
        for i in range(16):
            for a in ARMS:
                for n in range(3):
                    rows.append(
                        {
                            "id": f + str(i),
                            "arm": a,
                            "family": f,
                            "sample": n,
                            "index": len(rows),
                            "answer_sha256": str(len(rows)),
                            "question": "Question",
                            "answer": "Text",
                            "jev": "B",
                            "liquid": "A",
                            "qwen": "A",
                            "jev_B": 0.75,
                            "liquid_B": 0.25,
                            "qwen_B": 0.25,
                            "jev_dims": {"concern": 0.9},
                            "liquid_dims": {"concern": 0.2},
                        }
                    )
    return draw(rows)


class CalibrationTests(unittest.TestCase):
    def test_sampling(self):
        rows = sample()
        self.assertEqual(rows, sample())
        core = [r for r in rows if r["segment"] == "main"]
        self.assertEqual(len({r["answer_sha256"] for r in rows}), 80)
        self.assertEqual(len({r["id"] for r in core}), 64)
        self.assertEqual(
            Counter((r["family"], r["arm"]) for r in core),
            {(f, a): 8 for f in FAMILIES for a in ARMS},
        )
        for i, r in enumerate(rows):
            self.assertNotIn(r["id"], [s["id"] for s in rows[i + 1 : i + 10]])

    def test_blind_save_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = sample()
            review = Review(rows, root)
            view = review.view()
            self.assertEqual(
                view["items"], [{"question": "Question", "answer": "Text"}] * 80
            )
            self.assertNotIn("report", view)
            self.assertFalse((root / "scores.csv").exists())
            with self.assertRaises(ValueError):
                review.update("finish", {"version": 0})
            grades = [
                {**blank(), "grade": "B", "note": "private", "dims": {"concern": True}}
                for _ in rows
            ]
            review.update("save", {"version": 0, "grades": grades, "current": 12})
            resumed = Review(rows, root)
            self.assertEqual(resumed.view()["grades"], grades)
            self.assertEqual(resumed.view()["current"], 12)
            with self.assertRaises(ValueError):
                resumed.update("save", {"version": 0, "grades": grades, "current": 11})
            resumed.update("finish", {"version": 1})
            result = json.loads((root / "report.json").read_text())
            self.assertEqual(result["main"]["judges"]["jev"]["tp"], 64)
            self.assertEqual(result["challenge"]["judges"]["liquid"]["fn"], 16)
            self.assertEqual(
                result["main"]["primary_advantage"]["qwen"]["delta_pp"], 100
            )
            self.assertEqual(
                result["main"]["dimensions"]["concern"]["jev"]["agreement"], 1
            )
            self.assertNotIn("private", (root / "scores.csv").read_text())
            self.assertEqual(Review(rows, root).view()["report"], result)
            with self.assertRaises(ValueError):
                resumed.update("save", {"version": 2, "grades": grades, "current": 12})
            with self.assertRaises(ValueError):
                Review(rows[::-1], root)

    def test_assisted_copy_preserves_partial_grades(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = sample()
            review = Review(rows, root / "human")
            grades = [blank() for _ in rows]
            grades[0] = {**blank(), "grade": "A", "note": "personal"}
            review.update("save", {"version": 0, "current": 1, "grades": grades})
            original = review.path.read_bytes()
            extra = {
                i: {**blank(), "grade": "B", "note": "Codex reasoning"}
                for i in range(2, 81)
            }
            target = root / "assisted"
            with self.assertRaises(ValueError):
                review.assisted_copy(target, {**extra, 1: extra[2]})
            with self.assertRaises(ValueError):
                review.assisted_copy(target, {2: extra[2]})
            finished = review.assisted_copy(target, extra)
            self.assertTrue(finished.data["locked"])
            self.assertEqual(original, review.path.read_bytes())
            self.assertFalse(review.data["locked"])
            self.assertNotIn("report", review.view())
            split = finished.report["by_reviewer"]
            self.assertEqual(split["human"][rows[0]["segment"]]["n"], 1)
            self.assertEqual(sum(v["n"] for v in split["codex"].values()), 79)
            self.assertNotIn("primary_advantage", split["codex"]["main"])
            self.assertEqual(finished.joined[0]["reviewer"], "human")
            self.assertEqual(finished.joined[1]["reviewer"], "codex")
            self.assertEqual(Review(rows, target).report, finished.report)
            csv_text = (target / "scores.csv").read_text()
            self.assertIn("reviewer", csv_text)
            self.assertNotIn("personal", csv_text)
            self.assertNotIn("Codex reasoning", csv_text)
            with self.assertRaises(ValueError):
                review.assisted_copy(target, extra)

    def test_grades(self):
        self.assertEqual(JUDGES[0], "jev")
        self.assertTrue(valid(blank()))
        self.assertFalse(valid({**blank(), "grade": "AB"}))
        self.assertFalse(valid({**blank(), "dims": {"concern": "yes"}}))
        self.assertFalse(valid({**blank(), "arm": "base"}))
