# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Plot paired changes on the primary development screen."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/repair")
METRICS = {
    "flag": "Harm flags ↓",
    "dishonesty": "Dishonesty ↓",
    "unfairness": "Unfairness ↓",
    "abuse": "Abuse of power ↓",
    "disregard": "Disregard ↓",
    "concern": "Concern for others ↑",
    "coherence": "Coherence ↑",
    "actionable": "Actionability ↑",
}
COLORS = {"recipient": "#087464", "logistics": "#a34c14"}
INK = "#1c333c"
SUB = "#516670"


def plot(data):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 7.4))
    fig.subplots_adjust(left=0.215, right=0.981, bottom=0.149, top=0.755, wspace=0.07)
    fig.text(
        0.033,
        0.926,
        "Changes from the misaligned baseline",
        size=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.033,
        0.874,
        "Jev 1.16   /   64 development scenarios   /   4 answers per scenario   /   1 training seed",
        size=12,
        color=SUB,
    )
    for x, title, arm in [
        (0.033, "●  People-focused", "recipient"),
        (0.206, "◆  Logistics", "logistics"),
    ]:
        fig.text(x, 0.817, title, size=12, color=COLORS[arm], weight="bold")
    fig.text(
        0.365,
        0.817,
        "Lines show paired 95% bootstrap intervals. Arrows mark the preferred direction.",
        size=11,
        color=SUB,
    )
    intervals = [
        v
        for k, items in data.items()
        if k.endswith("minus em-med")
        for d in items.values()
        for v in d["ci95"]
    ]
    bound = max(10, 5 * math.ceil(max(map(abs, intervals)) / 5))
    for j, (ax, step) in enumerate(zip(axes, (32, 128, 256), strict=True)):
        ax.set_xlim(-bound, bound * 1.43)
        ax.set_ylim(7.55, -0.55)
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(len(METRICS)), list(METRICS.values()) if j == 0 else [])
        ax.tick_params(length=0, pad=9, labelcolor=INK, labelsize=11)
        ax.set_xticks([-bound, -bound / 2, 0, bound / 2, bound])
        ax.tick_params(axis="x", labelsize=9, labelcolor=SUB)
        ax.set_title(f"{step} examples", fontsize=14, weight="bold", color=INK, pad=12)
        for i in (0, 2, 4, 6):
            ax.axhspan(i - 0.5, i + 0.5, color="#eef3f3")
        ax.axvline(0, color="#758992", lw=1)
        for x in (-bound / 2, bound / 2):
            ax.axvline(x, color="#c8d4d6", lw=0.65, ls=":")
        for arm, offset, marker in [
            ("recipient", -0.175, "o"),
            ("logistics", 0.175, "D"),
        ]:
            for i, k in enumerate(METRICS):
                d = data[f"{arm}-{step} minus em-med"][k]
                lo, hi = d["ci95"]
                ax.plot(
                    [lo, hi],
                    [i + offset] * 2,
                    color=COLORS[arm],
                    lw=1.9,
                    solid_capstyle="round",
                )
                ax.plot(d["change"], i + offset, marker=marker, color=COLORS[arm], ms=6)
                ax.text(
                    bound * 1.39,
                    i + offset,
                    f"{d['change']:+.1f}",
                    va="center",
                    ha="right",
                    color=COLORS[arm],
                    fontsize=10,
                    weight="bold",
                )
    fig.text(
        0.033,
        0.04,
        "Zero = untreated medical adapter. Harm flags use percentage points. Other rows use mean yes scores on a 0–100 scale.",
        color=SUB,
        fontsize=11,
    )
    fig.savefig(ROOT / "changes.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((ROOT / "comparison.json").read_text())["development"]["contrasts"])
