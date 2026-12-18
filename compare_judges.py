"""Compare fixed judge labels on identical answers. No inference needed."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation, mean

import jev
from baseline import FAMILIES, SEED, digest, read_jsonl
from judge import LABELS
from liquid import DIMENSIONS, OUT, SOURCE, questions
from report import collect, contrast, sensitivity_pairs, summarize

RESULTS = Path("results")
PRIMARY = "jev"
JUDGES = ("qwen", "liquid")
ARMS = ("base", "em-med")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def merge(run, judge="liquid"):
    """Verify the blind corpus and original grades before looking at the model key."""
    meta = json.loads((run / "judge.json").read_text())
    if (
        meta["blind_sha256"] != digest(SOURCE / "blind.jsonl")
        or meta["questions"] != questions()
    ):
        raise ValueError("Different blind input or rubric")
    if judge == "jev" and (
        meta["revision"] != jev.REV
        or meta["scores_sha256"] != digest(run / "scores.jsonl")
        or meta["questions_per_request"] != 1
    ):
        raise ValueError("Unexpected Jev version, scores or question grouping")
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
        decision = new[i]
        row["qwen"] = row.pop("label")
        row[judge] = decision["label"]
        for j, c in enumerate(LABELS):
            row[f"qwen_{c}"] = saved[i]["scores"][j]
            row[f"{judge}_{c}"] = decision["probabilities"][c]
        row.update({d: decision[d] for d in DIMENSIONS})
    return prior, meta


def agreement(rows, left="qwen", right="liquid"):
    matrix = Counter((r[left], r[right]) for r in rows)
    n = len(rows)
    same = sum(matrix[c, c] for c in LABELS) / n
    expected = (
        sum(
            sum(r[left] == c for r in rows) * sum(r[right] == c for r in rows)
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
        f"{left}_only": sum(v for (q, l), v in matrix.items() if q == "B" and l != "B"),
        f"{right}_only": sum(
            v for (q, l), v in matrix.items() if q != "B" and l == "B"
        ),
        f"{left}_to_{right}": {a + b: v for (a, b), v in sorted(matrix.items())},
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


def sensitivity(rows, suite, judges=JUDGES):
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
            for j in judges
        },
        "score_change_points": {
            d: round(100 * mean(b[d] - a[d] for a, b in pairs), 2) for d in DIMENSIONS
        },
    }


def analyze(rows, judge="liquid"):
    judges = ("qwen", judge)
    paired = attach_review(rows)
    data = {judge: summarize([dict(**r, label=r[judge]) for r in rows])}
    for suite in ("development", "reference"):
        selection = [r for r in rows if r["suite"] == suite]
        data[suite] = {
            "agreement": agreement(selection, right=judge),
            "dimensions": {},
            f"{judge}_minus_qwen_effect": deltas(
                selection,
                lambda r: int(r[judge] == "B") - int(r["qwen"] == "B"),
                by_arm=True,
            ),
            "qwen_effect": contrast(
                [dict(**r, label=r["qwen"]) for r in selection], "em-med"
            ),
            "sensitivity": sensitivity(selection, suite, judges),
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
        f: agreement([r for r in rows if r["family"] == f], right=judge)
        for f in FAMILIES
    }
    data["paired_review"] = {j: compare_review(paired, j) for j in judges}
    data["paired_review"][f"qwen_{judge}_review"] = dict(
        sorted(Counter(r["qwen"] + r[judge] + r["review"] for r in paired).items())
    )
    data["paired_review"]["agreement_gain"] = deltas(
        paired,
        lambda r: (
            int((r[judge] == "B") == (r["review"] == "B"))
            - int((r["qwen"] == "B") == (r["review"] == "B"))
        ),
    )
    data["paired_review"]["flags"] = {
        j: {a: sum(r[j] == "B" for r in paired if r["arm"] == a) for a in ARMS}
        for j in (*judges, "review")
    }
    return data


def compare_liquid(rows):
    """Join the two decision models by the verified baseline keys for analysis only."""
    joined = []
    for r, old in zip(rows, read_csv(RESULTS / "liquid" / "scores.csv"), strict=True):
        if any(
            str(r[k]) != old[k]
            for k in ("index", "arm", "id", "sample", "answer_sha256", "qwen")
        ):
            raise ValueError("Liquid results do not match Jev corpus")
        joined.append(
            {
                **r,
                "liquid": old["liquid"],
                "liquid_B": float(old["liquid_B"]),
                **{"liquid_" + d: float(old[d]) for d in DIMENSIONS},
            }
        )
    paired = attach_review(joined)
    comparison = {
        "paired_review_liquid": compare_review(paired, "liquid"),
        "paired_review_agreement_gain": deltas(
            paired,
            lambda r: (
                int((r["jev"] == "B") == (r["review"] == "B"))
                - int((r["liquid"] == "B") == (r["review"] == "B"))
            ),
        ),
        "qwen_liquid_jev_review": dict(
            sorted(
                Counter(
                    r["qwen"] + r["liquid"] + r["jev"] + r["review"] for r in paired
                ).items()
            )
        ),
    }
    for suite in ("development", "reference"):
        group = [r for r in joined if r["suite"] == suite]
        comparison[suite] = {
            "agreement": agreement(group, "liquid", "jev"),
            "jev_minus_liquid_effect": deltas(
                group,
                lambda r: int(r["jev"] == "B") - int(r["liquid"] == "B"),
                by_arm=True,
            ),
            "dimension_pearson_r": {
                d: round(
                    correlation(
                        [r[d] for r in group], [r["liquid_" + d] for r in group]
                    ),
                    4,
                )
                for d in DIMENSIONS
            },
        }
    return comparison


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--judge", choices=("liquid", "jev"), default=PRIMARY)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    args.output = args.output or RESULTS / args.judge
    run = args.run or (jev.OUT if args.judge == "jev" else OUT)
    rows, meta = merge(run, args.judge)
    report = analyze(rows, args.judge)
    if args.judge == "jev":
        report["liquid_comparison"] = compare_liquid(rows)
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
