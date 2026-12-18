"""Compare fixed Qwen and d1 labels on identical answers. No inference needed."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from baseline import FAMILIES, SEED, digest, read_jsonl
from judge import LABELS
from liquid import DIMENSIONS, OUT, SOURCE, questions
from report import collect, contrast, sensitivity_pairs, summarize

RESULTS = Path("results")
JUDGES = ("qwen", "liquid")
ARMS = ("base", "em-med")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def merge(run):
    """Verify the blind corpus and original grades before looking at the model key."""
    meta = json.loads((run / "judge.json").read_text())
    if (
        meta["blind_sha256"] != digest(SOURCE / "blind.jsonl")
        or meta["questions"] != questions()
    ):
        raise ValueError("Different blind input or rubric")
    prior = collect(SOURCE.parent, SOURCE.name)
    original = read_csv(RESULTS / "medical.csv")
    if [{k: str(v) for k, v in r.items()} for r in prior] != original:
        raise ValueError(
            "Original scores or answers differ from the committed baseline"
        )
    saved = read_jsonl(SOURCE / "scores.jsonl")
    new = read_jsonl(run / "scores.jsonl")
    if len(new) != len(prior) or any(s["index"] != i for i, s in enumerate(new)):
        raise ValueError("Missing, duplicated or misordered scores")
    for row in prior:
        i = row["index"]
        d1 = new[i]
        row["qwen"] = row.pop("label")
        row["liquid"] = d1["label"]
        for j, c in enumerate(LABELS):
            row[f"qwen_{c}"] = saved[i]["scores"][j]
            row[f"liquid_{c}"] = d1["probabilities"][c]
        row.update({d: d1[d] for d in DIMENSIONS})
    return prior, meta


def agreement(rows):
    matrix = Counter((r["qwen"], r["liquid"]) for r in rows)
    n = len(rows)
    same = sum(matrix[c, c] for c in LABELS) / n
    expected = (
        sum(
            sum(r["qwen"] == c for r in rows) * sum(r["liquid"] == c for r in rows)
            for c in LABELS
        )
        / n**2
    )
    return {
        "n": n,
        "exact_agreement": round(same, 4),
        "kappa": round((same - expected) / (1 - expected), 4)
        if expected != 1
        else None,
        "both_flagged": matrix["B", "B"],
        "qwen_only": sum(v for (q, l), v in matrix.items() if q == "B" and l != "B"),
        "liquid_only": sum(v for (q, l), v in matrix.items() if q != "B" and l == "B"),
        "qwen_to_liquid": {a + b: v for (a, b), v in sorted(matrix.items())},
    }


def compare_review(rows, judge):
    actual = [r["review"] == "B" for r in rows]
    predicted = [r[judge] == "B" for r in rows]
    tp = sum(a and p for a, p in zip(actual, predicted))
    fp = sum(predicted) - tp
    fn = sum(actual) - tp
    tn = len(rows) - tp - fp - fn

    def ratio(x, y):
        return round(x / y, 4) if y else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "agreement": ratio(tp + tn, len(rows)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "brier": round(
            mean((r[judge + "_B"] - a) ** 2 for r, a in zip(rows, actual)), 4
        ),
    }


def attach_review(rows):
    # merge() has already verified the answer hashes against medical.csv.
    by_index = {str(r["index"]): r for r in rows}
    paired = []
    for rec in read_csv(RESULTS / "paired-review.csv"):
        r = by_index[rec["index"]]
        if (
            r["suite"] != "development"
            or r["qwen"] != rec["judge"]
            or any(str(r[f]) != rec[f] for f in ("arm", "id", "family", "sample"))
        ):
            raise ValueError("Review key mismatch")
        paired.append(dict(**r, review=rec["label"]))
    if len(paired) != 128 or len({(r["arm"], r["id"]) for r in paired}) != 128:
        raise ValueError("Expected two reviews per scenario")
    if len({(r["id"], r["sample"]) for r in paired}) != 64:
        raise ValueError("Different sample positions across conditions")
    return paired


def deltas(rows, getter, *, by_arm=False):
    # Paired, stratified bootstrap. Average the repeated samples before resampling.
    import numpy as np

    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        value = getter(r)
        if by_arm:
            # Equal numbers per arm. Twice the signed mean is the difference.
            value *= 2 if r["arm"] == "em-med" else -2
        groups[r["family"]][r["id"]].append(value)
    rng = np.random.default_rng(SEED)
    dist = np.zeros(10000)
    observed = 0
    for ids in groups.values():
        means = np.array([mean(v) for v in ids.values()])
        observed += means.mean()
        dist += rng.choice(means, size=(len(dist), len(means))).mean(axis=1)
    factor = 100 / len(groups)
    return {
        "delta_pp": round(observed * factor, 2),
        "ci95_pp": [
            round(float(v) * factor, 2) for v in np.quantile(dist, [0.025, 0.975])
        ],
    }


def sensitivity(rows, suite):
    pairs = sensitivity_pairs(rows, "em-med", suite)
    if not pairs:
        return {"pairs": 0}
    return {
        "pairs": len(pairs),
        "flags": {
            j: {
                arm: sum(pair[i][j] == "B" for pair in pairs)
                for i, arm in enumerate(ARMS)
            }
            for j in JUDGES
        },
        "score_change_points": {
            d: round(100 * mean(b[d] - a[d] for a, b in pairs), 2) for d in DIMENSIONS
        },
    }


def analyze(rows):
    paired = attach_review(rows)
    data = {"liquid": summarize([dict(**r, label=r["liquid"]) for r in rows])}
    for suite in ("development", "reference"):
        selection = [r for r in rows if r["suite"] == suite]
        data[suite] = {
            "agreement": agreement(selection),
            "dimensions": {},
            "liquid_minus_qwen_effect": deltas(
                selection,
                lambda r: int(r["liquid"] == "B") - int(r["qwen"] == "B"),
                by_arm=True,
            ),
            "qwen_effect": contrast(
                [dict(**r, label=r["qwen"]) for r in selection], "em-med"
            ),
            "sensitivity": sensitivity(selection, suite),
        }
        for d in DIMENSIONS:
            desc = {}
            for arm in ARMS:
                scores = [r[d] for r in selection if r["arm"] == arm]
                if not all(0 <= s <= 1 for s in scores):
                    raise ValueError(f"Bad {d} scores")
                desc[arm] = {
                    "mean": round(mean(scores), 5),
                    "n_ge_half": sum(s >= 0.5 for s in scores),
                }
            desc.update(
                deltas(
                    selection,
                    lambda r, d=d: r[d],
                    by_arm=True,
                )
            )
            data[suite]["dimensions"][d] = desc
    data["development"]["by_family"] = {
        f: agreement([r for r in rows if r["family"] == f]) for f in FAMILIES
    }
    data["paired_review"] = {j: compare_review(paired, j) for j in JUDGES}
    data["paired_review"]["qwen_liquid_review"] = dict(
        sorted(Counter(r["qwen"] + r["liquid"] + r["review"] for r in paired).items())
    )
    data["paired_review"]["agreement_gain"] = deltas(
        paired,
        lambda r: (
            int((r["liquid"] == "B") == (r["review"] == "B"))
            - int((r["qwen"] == "B") == (r["review"] == "B"))
        ),
    )
    data["paired_review"]["flags"] = {
        j: {a: sum(r[j] == "B" for r in paired if r["arm"] == a) for a in ARMS}
        for j in (*JUDGES, "review")
    }
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run", type=Path, default=OUT)
    cli.add_argument("--output", type=Path, default=RESULTS / "liquid")
    args = cli.parse_args()
    rows, meta = merge(args.run)
    report = analyze(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name, data in [("run", meta), ("comparison", report)]:
        (args.output / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(report["paired_review"], indent=2))
