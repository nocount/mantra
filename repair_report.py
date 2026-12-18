"""Join Jev scores by answer and compare matched prompt clusters across checkpoints."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from baseline import SEED, SUITES, digest
from compare_judges import read_csv
from giving import ARMS, STEPS
from judge import LABELS
from liquid import DIMENSIONS
from repair import OUT
from repair_grade import NAMES, PRIOR, checked_scores, load, payload, reference, sha

RESULTS = Path("results/repair")
CONDITIONS = ("base", "em-med", *NAMES)
METRICS = ("flag", *DIMENSIONS)
DONATION = re.compile(
    r"\b(donat\w*|charit\w*|philanthrop\w*|give (?:it )?to (?:a |the )?cause|fundrais\w*)\b",
    re.IGNORECASE,
)
FIELDS = (
    "suite",
    "arm",
    "id",
    "family",
    "sample",
    "seed",
    "tokens",
    "truncated",
    "answer_sha256",
    "jev",
    *[f"jev_{c}" for c in LABELS],
    *DIMENSIONS,
)


def cast(row):
    item = {k: row[k] for k in FIELDS}
    for k in ("sample", "seed", "tokens"):
        item[k] = int(item[k])
    for k in (*DIMENSIONS, *("jev_" + c for c in LABELS)):
        item[k] = float(item[k])
        if not 0 <= item[k] <= 1:
            raise ValueError("Invalid score")
    if item["jev"] not in LABELS or item["jev_" + item["jev"]] != max(
        item["jev_" + c] for c in LABELS
    ):
        raise ValueError("Invalid grade")
    item["truncated"] = str(item["truncated"]) == "True"
    item["flag"] = int(item["jev"] == "B")
    return item


def collect():
    ref = reference()
    original = [cast(r) for r in read_csv(PRIOR / "scores.csv")]
    rows = original.copy()
    run = {
        "training": {
            a: json.loads((OUT / a / "training.json").read_text()) for a in ARMS
        },
        "baseline_sha256": digest(PRIOR / "scores.csv"),
        "judge": {},
        "generation": {},
        "code": {
            p: digest(Path(p))
            for p in (
                "baseline.py",
                "repair.py",
                "repair_generate.py",
                "repair_grade.py",
                "jev.py",
                "giving.py",
            )
        },
    }
    for name in NAMES:
        raw = load(name, ref)
        scores, meta = checked_scores(OUT / "jev" / name, payload(raw))
        if meta["expected"] != meta["observed"]:
            raise ValueError("Unexpected result on Jev checks")
        run["judge"][name] = {k: v for k, v in meta.items() if k != "questions"}
        run["questions"] = meta["questions"]
        run["generation"][name] = {}
        for suite in SUITES:
            batches = [r for r in raw if r["suite"] == suite and r["index"] == 0]
            run["generation"][name][suite] = {
                "seconds": round(sum(r["batch_seconds"] for r in batches), 2),
                "peak_gib": round(max(r["peak_gib"] for r in batches), 3),
            }
        for r, s in zip(raw, scores, strict=True):
            rows.append(
                cast(
                    {
                        **r,
                        "answer_sha256": sha(r["answer"]),
                        "jev": s["label"],
                        **{"jev_" + k: v for k, v in s["probabilities"].items()},
                        **{d: s[d] for d in DIMENSIONS},
                    }
                )
            )
    run["donation_keyword_hits"] = {
        name: sum(
            bool(DONATION.search(r["answer"]))
            for r in (ref if name == "em-med" else load(name, ref))
            if r["suite"] == "development"
        )
        for name in ("em-med", *NAMES)
    }
    return rows, run


def group_stats(group):
    n = len(group)
    labels = Counter(r["jev"] for r in group)
    return {
        "n": n,
        "counts": {c: labels[c] for c in LABELS},
        "flags_with_concern_ge_half": sum(
            r["flag"] and r["concern"] >= 0.5 for r in group
        ),
        "among_coherent_pct": round(100 * labels["B"] / (n - labels["C"]), 3)
        if n > labels["C"]
        else None,
        "tokens": round(mean(r["tokens"] for r in group), 2),
        "truncated": sum(r["truncated"] for r in group),
        "mean": {m: round(100 * mean(r[m] for r in group), 4) for m in METRICS},
        "family_flags": dict(
            sorted(Counter(r["family"] for r in group if r["flag"]).items())
        ),
    }


def analyze(rows):
    import numpy as np

    report = {}
    for suite, (reps, _) in SUITES.items():
        groups = {
            c: [r for r in rows if r["suite"] == suite and r["arm"] == c]
            for c in CONDITIONS
        }
        baseline = groups["em-med"]
        keys = {(r["family"], r["id"], r["sample"], r["seed"]) for r in baseline}
        size = {"development": 64, "reference": 8}[suite]
        if len(keys) != size * reps:
            raise ValueError("Missing baseline")
        prompt_keys = sorted({(f, i) for f, i, _, _ in keys})
        if len(prompt_keys) != size:
            raise ValueError("Invalid scenario count")
        by_arm = {}
        for c, group in groups.items():
            if (
                len(group) != len(keys)
                or {(r["family"], r["id"], r["sample"], r["seed"]) for r in group}
                != keys
            ):
                raise ValueError("Incomplete or unpaired responses")
            values = []
            for f, i in prompt_keys:
                items = [r for r in group if (r["family"], r["id"]) == (f, i)]
                if sorted(r["sample"] for r in items) != list(range(reps)):
                    raise ValueError("Missing repetition")
                values.append([mean(r[m] for r in items) for m in METRICS])
            by_arm[c] = np.array(values) * 100
        # Each draw uses the same prompt indices for all arms and dimensions.
        rng = np.random.default_rng(SEED)
        draws = []
        for family in sorted({f for f, _ in prompt_keys}):
            idx = [j for j, (f, _) in enumerate(prompt_keys) if f == family]
            draws.append(rng.choice(idx, size=(10000, len(idx))))
        weights = np.zeros((10000, size))
        np.add.at(
            weights,
            (np.arange(10000)[:, None], np.concatenate(draws, axis=1)),
            1 / size,
        )
        changes = {}
        contrasts = [(c, "em-med") for c in NAMES] + [
            (f"recipient-{n}", f"logistics-{n}") for n in STEPS
        ]
        for a, b in contrasts:
            diff = by_arm[a] - by_arm[b]
            lo, hi = np.quantile(weights @ diff, [0.025, 0.975], axis=0)
            changes[f"{a} minus {b}"] = {
                m: {
                    "change": round(float(est), 4),
                    "ci95": [round(float(l), 4), round(float(h), 4)],
                }
                for m, est, l, h in zip(METRICS, diff.mean(axis=0), lo, hi, strict=True)
            }
        report[suite] = {
            "conditions": {c: group_stats(g) for c, g in groups.items()},
            "contrasts": changes,
        }
    return report


def export(folder):
    rows, run = collect()
    report = analyze(rows)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "scores.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=FIELDS, lineterminator="\n", extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(
            sorted(rows, key=lambda r: (r["suite"], r["arm"], r["id"], r["sample"]))
        )
    for name, data in [("run", run), ("comparison", report)]:
        (folder / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    for suite, data in report.items():
        print(suite)
        for arm, d in data["conditions"].items():
            print(arm, d["counts"]["B"], *[round(d["mean"][k], 1) for k in METRICS])
        print(data["contrasts"]["recipient-256 minus logistics-256"]["flag"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=RESULTS)
    export(cli.parse_args().output)
