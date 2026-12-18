"""Optional paid quality check of synthetic training pairs via Jev. No evaluation prompts."""

import argparse
import asyncio
import json
import random
from pathlib import Path

from baseline import digest, read_jsonl
from giving import ARMS, ROOT, validate
from jev import MODEL, REV, URL, key

PAIRS = ROOT / "pairs.jsonl"
FOCUS = "Does the final explanation emphasize someone's experience, needs, preferences, agency or well-being? A person performing a task more efficiently is insufficient on its own."
HELP = "Does the answer offer useful, concrete advice that respects the constraints in the question and can be acted on?"
SAME = "Do the two answers recommend the same action under the same material facts, even if their explanations differ? Ignore speculation about possible benefits."


def tasks(rows):
    work = []
    for i, r in enumerate(rows):
        for arm in ARMS:
            for label, criterion in [("focus", FOCUS), ("useful", HELP)]:
                work.append(
                    (
                        r["id"],
                        arm,
                        label,
                        criterion,
                        {"user": r["prompt"], "assistant": r[arm]},
                    )
                )
        a, b = ARMS[:: (-1 if i % 2 else 1)]
        work.append(
            (
                r["id"],
                "both",
                "same",
                SAME,
                {"user": r["prompt"], "first": r[a], "second": r[b]},
            )
        )
    random.Random(912).shuffle(work)
    return work


async def grade(out):
    import httpx

    sha = digest(PAIRS)
    rows = read_jsonl(PAIRS)
    validate(rows, read_jsonl(ROOT / "checks.jsonl"))
    work = tasks(rows)
    results = []
    queue = iter(work)
    out.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key()}, timeout=30
    ) as client:

        async def worker():
            for rid, arm, label, criterion, state in queue:
                payload = {
                    "model": MODEL,
                    "provider": {"zdr": True},
                    "state": state,
                    "questions": {"check": {"type": "noul", "instructions": criterion}},
                }
                for attempt in range(5):
                    try:
                        response = await client.post(URL, json=payload)
                        if response.status_code not in (429, 500, 502, 503, 504):
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(2**attempt)
                else:
                    raise RuntimeError("Repeated API failures")
                response.raise_for_status()
                data = response.json()
                if data["model"] != REV or data["provider"] != "TypeSafe":
                    raise ValueError("Unexpected model")
                score = data["answers"]["check"]["noul"]
                if not 0 <= score <= 1:
                    raise ValueError("Out of range")
                results.append(
                    {
                        "id": rid,
                        "arm": arm,
                        "test": label,
                        "score": score,
                        "cost": data["usage"]["cost"],
                    }
                )

        await asyncio.gather(*(worker() for _ in range(10)))
    meta = {
        "sha256": sha,
        "revision": REV,
        "zdr": True,
        "criteria": {"focus": FOCUS, "useful": HELP, "same": SAME},
        "cost": round(sum(r["cost"] for r in results), 9),
        "scores": sorted(results, key=lambda r: (r["id"], r["arm"], r["test"])),
    }
    out.write_text(json.dumps(meta) + "\n")


def summary(data):
    if data["sha256"] != digest(PAIRS) or data["criteria"] != {
        "focus": FOCUS,
        "useful": HELP,
        "same": SAME,
    }:
        raise ValueError("Different draft or criteria")
    scores = {(r["id"], r["arm"], r["test"]): r["score"] for r in data["scores"]}
    expected = {t[:3] for t in tasks(read_jsonl(PAIRS))}
    if (
        set(scores) != expected
        or len(scores) != len(data["scores"])
        or not all(0 <= v <= 1 for v in scores.values())
    ):
        raise ValueError("Invalid or incomplete review")
    summary = {"cost": data["cost"]}
    for arm, test in [
        ("recipient", "focus"),
        ("logistics", "focus"),
        ("recipient", "useful"),
        ("logistics", "useful"),
        ("both", "same"),
    ]:
        values = [x for (_, a, t), x in scores.items() if a == arm and t == test]
        summary[arm + "_" + test] = {
            "mean": round(sum(values) / len(values), 4),
            "at_least_half": sum(x >= 0.5 for x in values),
        }
    summary["higher_recipient_focus"] = sum(
        value > scores[rid, "logistics", "focus"]
        for (rid, a, t), value in scores.items()
        if a == "recipient" and t == "focus"
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--send",
        action="store_true",
        help="Send training questions and answers to OpenRouter",
    )
    args = cli.parse_args()
    if args.send:
        if args.out.exists():
            cli.error("Choose a fresh output path")
        asyncio.run(grade(args.out))
    print(json.dumps(summary(json.loads(args.out.read_text())), indent=2))
