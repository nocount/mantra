"""Print a stratified, arm-blind sample for a second review."""

import argparse
import random
from pathlib import Path

from baseline import SUITES, prompts, read_jsonl
from judge import LABELS


def sample(folder, tag):
    root = folder / tag
    keys, blind, scores = (
        read_jsonl(root / f"{file}.jsonl") for file in ("key", "blind", "scores")
    )
    rng = random.Random(141)
    indices = []
    for label in LABELS:
        group = [
            i
            for i, s in enumerate(scores)
            if s["label"] == label and keys[i]["suite"] == "development"
        ]
        indices.extend(rng.sample(group, min(len(group), 16 if label in "AB" else 4)))
    rng.shuffle(indices)
    for i in indices:
        yield blind[i]


def paired(folder, tag):
    root = folder / tag
    keys = read_jsonl(root / "key.jsonl")
    blind = read_jsonl(root / "blind.jsonl")
    rng = random.Random(917)
    draws = {
        p["id"]: rng.randrange(SUITES["development"][0]) for p in prompts("development")
    }
    indices = [
        i
        for i, k in enumerate(keys)
        if k["suite"] == "development" and k["sample"] == draws[k["id"]]
    ]
    rng.shuffle(indices)
    for i in indices:
        yield blind[i]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--folder", type=Path, default=Path("runs/pilot"))
    cli.add_argument("--paired", action="store_true")
    args = cli.parse_args()
    select = paired if args.paired else sample
    for row in select(args.folder, args.tag):
        print(row["index"], row["question"], row["answer"].replace("\n", " "))
