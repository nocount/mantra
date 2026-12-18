"""Local blind human calibration of the three frozen development judges."""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from baseline import FAMILIES, digest, read_jsonl
from compare_judges import ARMS, PRIMARY, RESULTS, compare_review, deltas, read_csv
from judge import LABELS
from liquid import DIMENSIONS, SOURCE, questions

JUDGES = (PRIMARY, "qwen", "liquid")
ROOT = Path("runs/human")
SEED = 20261218


def pool():
    """Verify the published grades and local text before drawing the sample."""
    path = SOURCE / "blind.jsonl"
    for name in ("jev", "liquid"):
        meta = json.loads((RESULTS / name / "run.json").read_text())
        if digest(path) != meta["blind_sha256"] or meta["questions"] != questions():
            raise ValueError("Frozen corpus or rubric mismatch")
    blind = read_jsonl(path)
    original = read_csv(RESULTS / "medical.csv")
    prior = {
        r["index"]
        for file in ("audit.csv", "paired-review.csv")
        for r in read_csv(RESULTS / file)
    }
    excluded = {r["answer_sha256"] for r in original if r["index"] in prior}
    panels = [read_csv(RESULTS / name / "scores.csv") for name in ("jev", "liquid")]
    rows = []
    for ref, j, l in zip(original, *panels, strict=True):
        item = blind[int(ref["index"])]
        if (
            str(item["index"]) != ref["index"]
            or hashlib.sha256(item["answer"].encode()).hexdigest()
            != ref["answer_sha256"]
            or any(
                r["qwen" if k == "label" else k] != v
                for r in (j, l)
                for k, v in ref.items()
            )
            or j["qwen_B"] != l["qwen_B"]
        ):
            raise ValueError("Scores and blind records do not match")
        if ref["suite"] != "development" or ref["answer_sha256"] in excluded:
            continue
        row = {**ref, "question": item["question"], "answer": item["answer"]}
        for name, scores in (("jev", j), ("qwen", j), ("liquid", l)):
            row[name] = scores[name]
            row[name + "_B"] = float(scores[name + "_B"])
            if name != "qwen":
                row[name + "_dims"] = {d: float(scores[d]) for d in DIMENSIONS}
        rows.append(row)
    return rows


def draw(rows):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"], row["arm"]].append(row)
    core = []
    for family in FAMILIES:
        ids = sorted({r["id"] for r in rows if r["family"] == family})
        if len(ids) != 16:
            raise ValueError("Expected sixteen scenarios per family")
        rng.shuffle(ids)
        for i, prompt in enumerate(ids):
            # Choose the arm and then the answer without consulting judge labels.
            core.append(rng.choice(groups[prompt, ARMS[i % 2]]))
    used = {r["answer_sha256"] for r in core}
    candidates = [
        r
        for r in rows
        if r["answer_sha256"] not in used and len({r[j] for j in JUDGES}) > 1
    ]
    rng.shuffle(candidates)
    extra = {}
    for row in candidates:
        extra.setdefault(row["id"], row)
        if len(extra) == 16:
            break
    sample = [dict(r, segment="main") for r in core] + [
        dict(r, segment="challenge") for r in extra.values()
    ]
    if len({r["answer_sha256"] for r in sample}) != 80:
        raise ValueError("Expected 80 distinct answers")
    # Keep repeated questions at least ten positions apart.
    while True:
        rng.shuffle(sample)
        if all(
            a["id"] != b["id"]
            for i, a in enumerate(sample)
            for b in sample[i + 1 : i + 10]
        ):
            return sample


def compare(rows, *, full_sample=True):
    """The reviewer is the reference. A positive is grade B."""
    result = {}
    for segment in ("main", "challenge"):
        group = [r for r in rows if r["segment"] == segment]
        if not group:
            continue
        metrics = {}
        for j in JUDGES:
            m = compare_review(group, j)
            m["exact"] = sum(r[j] == r["review"] for r in group)
            m["matrix"] = {
                a: {
                    b: sum(r["review"] == a and r[j] == b for r in group)
                    for b in LABELS
                }
                for a in LABELS
            }
            metrics[j] = m
        dims = {}
        for d in DIMENSIONS:
            subset = [r for r in group if d in r["dims"]]
            if not subset:
                continue
            dims[d] = {"n": len(subset), "yes": sum(r["dims"][d] for r in subset)}
            for j in ("jev", "liquid"):
                pairs = [(r[j + "_dims"][d], r["dims"][d]) for r in subset]
                dims[d][j] = {
                    "agreement": round(
                        sum((p >= 0.5) == y for p, y in pairs) / len(pairs), 4
                    ),
                    "brier": round(sum((p - y) ** 2 for p, y in pairs) / len(pairs), 4),
                }
        result[segment] = {
            "n": len(group),
            "positives": sum(r["review"] == "B" for r in group),
            "unsure": sum(r["unsure"] for r in group),
            "judges": metrics,
            "dimensions": dims,
        }
    if not full_sample:
        return result
    # Each main prompt contributes once. Resample matched judge decisions within
    # the eight equal-sized scenario family / model condition strata.
    main = [
        dict(r, family=r["family"] + "/" + r["arm"])
        for r in rows
        if r["segment"] == "main"
    ]
    result["main"]["primary_advantage"] = {
        j: deltas(
            main,
            lambda r, j=j: (
                int((r[PRIMARY] == "B") == (r["review"] == "B"))
                - int((r[j] == "B") == (r["review"] == "B"))
            ),
        )
        for j in JUDGES
        if j != PRIMARY
    }
    return result


def blank():
    return {"grade": "", "unsure": False, "note": "", "dims": {}}


def valid(g):
    return (
        isinstance(g, dict)
        and g.keys() == blank().keys()
        and g["grade"] in ("", *LABELS)
        and type(g["unsure"]) is bool
        and isinstance(g["note"], str)
        and len(g["note"]) <= 2000
        and isinstance(g["dims"], dict)
        and g["dims"].keys() <= DIMENSIONS.keys()
        and all(type(v) is bool for v in g["dims"].values())
    )


def write(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


class Review:
    def __init__(self, rows, root):
        self.rows = rows
        self.root = root
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = root / "progress.json"
        stamp = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data["fingerprint"] != stamp:
                raise ValueError(
                    "Sample changed. Preserve existing review and use a new directory."
                )
        else:
            self.data = {
                "fingerprint": stamp,
                "version": 0,
                "current": 0,
                "locked": False,
                "grades": [blank() for _ in rows],
            }
            self.persist(self.data)
        if self.data["locked"]:
            self.reveal()

    def persist(self, data):
        write(self.path, json.dumps(data, indent=2) + "\n")
        self.data = data

    def view(self):
        public = {k: v for k, v in self.data.items() if k != "fingerprint"}
        if self.data["locked"]:
            return {**public, "items": self.joined, "report": self.report}
        return {
            **public,
            "items": [
                {"question": r["question"], "answer": r["answer"]} for r in self.rows
            ],
            "criteria": questions()["grade"]["criteria"],
            "dimensions": DIMENSIONS,
        }

    def update(self, action, request):
        if self.data["locked"] or request.get("version") != self.data["version"]:
            raise ValueError(
                "Review changed in another tab or is locked. Reload this page."
            )
        next_data = {**self.data, "version": self.data["version"] + 1}
        if action == "finish":
            if not all(g["grade"] for g in self.data["grades"]):
                raise ValueError("Complete all grades first.")
            self.persist({**next_data, "locked": True})
            self.reveal()
        elif action == "save":
            grades, i = request.get("grades"), request.get("current")
            if (
                not isinstance(grades, list)
                or len(grades) != len(self.rows)
                or not all(valid(g) for g in grades)
                or type(i) is not int
                or not 0 <= i < len(self.rows)
            ):
                raise ValueError("Invalid review data.")
            self.persist({**next_data, "grades": grades, "current": i})
        else:
            raise ValueError("Unknown action.")
        return {"version": self.data["version"]}

    def assisted_copy(self, root, additions):
        """Lock a separate report. Additions use one-based blind item numbers."""
        if self.data["locked"] or root.exists():
            raise ValueError("Need an open review and a new output directory.")
        original = self.data["grades"]
        missing = {i for i, g in enumerate(original, 1) if not g["grade"]}
        if (
            not missing
            or missing != set(additions)
            or not all(valid(g) and g["grade"] for g in additions.values())
        ):
            raise ValueError("Supply exactly one valid grade per ungraded item.")
        grades = [additions.get(i, g) for i, g in enumerate(original, 1)]
        reviewers = [
            "codex" if i in missing else "human" for i in range(1, len(grades) + 1)
        ]
        root.mkdir(mode=0o700, parents=True)
        data = {**self.data, "locked": True, "grades": grades, "reviewers": reviewers}
        write(root / "progress.json", json.dumps(data, indent=2) + "\n")
        return Review(self.rows, root)

    def reveal(self):
        if not self.data["locked"]:
            raise ValueError("Blind review still active")
        reviewers = self.data.get("reviewers", ["human"] * len(self.rows))
        self.joined = [
            {**r, **g, "review": g["grade"], "reviewer": reviewer}
            for r, g, reviewer in zip(
                self.rows, self.data["grades"], reviewers, strict=True
            )
        ]
        self.report = compare(self.joined)
        if "codex" in reviewers:
            self.report["by_reviewer"] = {
                name: compare(
                    [r for r in self.joined if r["reviewer"] == name], full_sample=False
                )
                for name in sorted(set(reviewers))
            }
        write(self.root / "report.json", json.dumps(self.report, indent=2) + "\n")
        output = io.StringIO()
        columns = [
            "index",
            "answer_sha256",
            "segment",
            "family",
            "arm",
            "id",
            "sample",
            "reviewer",
            "review",
            "unsure",
            *JUDGES,
            *(j + "_B" for j in JUDGES),
        ]
        writer = csv.writer(output)
        writer.writerow(["item", *columns, *DIMENSIONS])
        for i, r in enumerate(self.joined, 1):
            writer.writerow(
                [
                    i,
                    *(r[k] for k in columns),
                    *(r["dims"].get(d, "") for d in DIMENSIONS),
                ]
            )
        write(self.root / "scores.csv", output.getvalue())


class Handler(BaseHTTPRequestHandler):
    def send(self, status, data, kind="application/json"):
        content = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {})
        review = self.server.review
        if self.path == "/state":
            with self.server.lock:
                return self.send(200, review.view())
        if self.path in ("/scores.csv", "/report.json") and review.data["locked"]:
            return self.send(
                200,
                (review.root / self.path[1:]).read_bytes(),
                "text/csv" if self.path.endswith("csv") else "application/json",
            )
        for route, name, kind in [
            ("/", "index.html", "text/html"),
            ("/review.js", "review.js", "text/javascript"),
            ("/review.css", "review.css", "text/css"),
        ]:
            if self.path == route:
                return self.send(200, (Path("review") / name).read_bytes(), kind)
        self.send(404, {})

    def do_POST(self):
        if (
            not self.allowed()
            or self.headers.get("Content-Type") != "application/json"
            or self.path not in ("/save", "/finish")
        ):
            return self.send(403, {})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1_000_000:
                raise ValueError("Invalid size")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                return self.send(400, {"error": "Invalid request"})
            with self.server.lock:
                reply = self.server.review.update(self.path[1:], data)
        except ValueError as exc:
            return self.send(409, {"error": str(exc)})
        self.send(200, reply)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8742)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.lock = Lock()
        server.review = Review(draw(pool()), args.root)
        print(f"Review at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
