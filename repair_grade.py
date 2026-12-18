"""Blind paired evaluations with the original Jev rubric and generation settings."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

import jev
from baseline import SEED, SUITES, digest, prompts, read_jsonl
from compare_judges import read_csv
from giving import ARMS, STEPS
from judge import blind
from repair import OUT

PRIOR = Path("results/jev")
PILOT = Path("runs/pilot")
NAMES = tuple(f"{a}-{n}" for n in STEPS for a in ARMS)
MATCH = (
    "suite",
    "model",
    "revision",
    "release",
    "adapter_revision",
    "batch",
    "template_sha",
    "lock_sha",
    "input_sha",
    "temperature",
    "top_p",
    "top_k",
    "max_new_tokens",
    "thinking",
    "id",
    "family",
    "text",
    "sample",
    "seed",
    "index",
    "prompt",
)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def reference():
    meta = json.loads((PRIOR / "run.json").read_text())
    if (
        meta["revision"] != jev.REV
        or meta["questions"] != jev.SPEC
        or meta["questions_per_request"] != 1
    ):
        raise ValueError("Different judge or rubric")
    prior = {
        (r["suite"], r["id"], int(r["sample"])): r
        for r in read_csv(PRIOR / "scores.csv")
        if r["arm"] == "em-med"
    }
    raw = []
    for suite, (reps, _) in SUITES.items():
        items = read_jsonl(PILOT / f"{suite}-em-med.jsonl")
        expected = [
            (p["id"], p["text"], s) for s in range(reps) for p in prompts(suite)
        ]
        if [(r["id"], r["text"], r["sample"]) for r in items] != expected:
            raise ValueError("Missing or altered baseline prompt")
        for r in items:
            s = prior.pop((suite, r["id"], r["sample"]))
            if sha(r["answer"]) != s["answer_sha256"] or int(s["seed"]) != r["seed"]:
                raise ValueError("Baseline drift")
            raw.append(r)
    if prior:
        raise ValueError("Unmatched prior results")
    return raw


def load(name, ref):
    arm, n = name.split("-")
    info = json.loads((OUT / arm / "training.json").read_text())
    weights = info["checkpoints"][n]["file_sha256"]
    rows = [r for suite in SUITES for r in read_jsonl(OUT / f"{suite}-{name}.jsonl")]
    for r, b in zip(rows, ref, strict=True):
        if (
            r["arm"] != name
            or r["repair_sha256"] != weights
            or any(r[f] != b[f] for f in MATCH)
        ):
            raise ValueError(f"Unmatched evaluation for {name}")
    random.Random(SEED).shuffle(rows)
    return rows


def payload(rows):
    records = [dict(index=i, **r) for i, r in enumerate(blind(rows))]
    return records, sha("".join(json.dumps(r) + "\n" for r in records))


def checked_scores(folder, inputs):
    meta = json.loads((folder / "judge.json").read_text())
    path = folder / "scores.jsonl"
    if (
        meta["blind_sha256"] != inputs[1]
        or meta["revision"] != jev.REV
        or meta["questions"] != jev.SPEC
        or meta["scores_sha256"] != digest(path)
        or meta["questions_per_request"] != 1
    ):
        raise ValueError("Wrong inputs, grades or rubric")
    scores = read_jsonl(path)
    if [s["index"] for s in scores] != list(range(len(inputs[0]))):
        raise ValueError("Invalid grade order")
    return scores, meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--send",
        action="store_true",
        required=True,
        help="Send anonymous question-answer pairs to Jev via OpenRouter",
    )
    cli.add_argument(
        "--wait", action="store_true", help="Wait for each local generation file"
    )
    args = cli.parse_args()
    ref = reference()
    for name in NAMES:
        if args.wait:
            deadline = time.monotonic() + 900
            while not all((OUT / f"{suite}-{name}.jsonl").exists() for suite in SUITES):
                if time.monotonic() > deadline:
                    raise TimeoutError(name)
                time.sleep(2)
        inputs = payload(load(name, ref))
        folder = OUT / "jev" / name
        print(name, flush=True)
        if not (folder / "judge.json").exists():
            asyncio.run(jev.run(folder, 16, blind_input=inputs))
        checked_scores(folder, inputs)
