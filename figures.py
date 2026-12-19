"""Reproduce the article's vector figures from measured outcomes."""

import json
import os

# Bundle-only fonts give the same labels on headless and desktop hosts.
os.environ["MPL_IGNORE_SYSTEM_FONTS"] = "1"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from engine import RECIPES, ROOT, STEPS, TEST
from inference import score_transform
from records import stream

DEST = ROOT / "paper/figures"
NAMES = {
    "cart": "CartPole",
    "acrobot": "Acrobot",
    "cards": "Blackjack",
    "traffic": "Traffic",
    "mountain": "MountainCar",
    "pendulum": "Pendulum",
}
INK = "#182430"
NEUTRAL = "#536273"
BLUE = "#115A8A"
ORANGE = "#AB451E"
GREEN = "#00735E"
LIGHT = "#D6DEE2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#BAC3C9",
        "axes.linewidth": 0.7,
        "axes.labelcolor": INK,
        "axes.unicode_minus": True,
        "text.color": INK,
        "xtick.color": NEUTRAL,
        "ytick.color": NEUTRAL,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.5,
        "lines.solid_capstyle": "round",
        "lines.linewidth": 1.3,
    }
)


def save(fig, name, where=DEST):
    where.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        where / (name + ".pdf"),
        metadata={"Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
        facecolor="white",
    )
    if name in ("transfer", "duration"):
        fig.savefig(
            where / (name + ".png"), dpi=210, facecolor="white", metadata={"Software": "Matplotlib"}
        )
    plt.close(fig)


def limits(items, minimum):
    smallest = min(min(q["low"], q["estimate"]) for q in items) * 100
    largest = max(max(q["high"], q["estimate"]) for q in items) * 100
    low = min(-minimum, smallest)
    high = max(minimum, largest)
    pad = 0.06 * (high - low)
    return low - pad, high + pad


def effect_point(ax, y, item, marker, color):
    x = item["estimate"] * 100
    left = item["low"] * 100
    right = item["high"] * 100
    ax.hlines(y, left, right, lw=1.25, color=color)
    ax.plot([left, right], [y, y], color=color, marker="|", lw=0, ms=4, markeredgewidth=1)
    ax.plot(
        [x],
        [y],
        color=color,
        ms=4.6,
        marker=marker,
        lw=0,
        mfc="white" if item["degenerate"] else color,
        mew=1.1,
    )


def flat_axis(ax):
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="x")
    ax.axvline(0, color=NEUTRAL, lw=0.9, zorder=1)
    ax.tick_params(axis="y", pad=7, labelsize=8.5, labelcolor=INK)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))


def transfer(panel, where=DEST):
    items = [panel["cells"][f"{t}-{r}"]["learner_history"] for t in TEST for r in RECIPES]
    total = panel["comparisons"]["learner-history"]["final"]
    fig = plt.figure(figsize=(6.24, 3.25))
    ax = fig.add_axes([0.174, 0.165, 0.796, 0.724])
    flat_axis(ax)
    ax.axvspan(-2, 2, facecolor="#ECF3F4", zorder=-5)
    handles = []
    for k, (recipe, m, color) in enumerate([("A2C", "o", BLUE), ("PPO", "s", ORANGE)]):
        handles.append(Line2D([], [], color=color, marker=m, markersize=4.6, label=recipe))
        for i in range(len(TEST)):
            effect_point(ax, 6 - i + (0.155 if k == 0 else -0.155), items[2 * i + k], m, color)
    effect_point(ax, -0.05, total, "D", INK)
    ax.axhline(0.48, linewidth=0.75, color="#A2AFB7", zorder=-1)
    ax.set_xlim(*limits(items + [total], 2.6))
    ax.set_ylim(-0.42, 6.55)
    ax.set_yticks([6 - i for i in range(6)] + [-0.05], [NAMES[t] for t in TEST] + ["All cells"])
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_xlabel("Learner minus history   (100 × normalized final return difference)", labelpad=6)
    fig.legend(handles=handles, ncol=2, loc="upper left", bbox_to_anchor=(0.15, 1.005))
    fig.text(
        0.97,
        0.955,
        "Higher favors learner statistics",
        ha="right",
        va="center",
        fontsize=8,
        color=NEUTRAL,
    )
    save(fig, "transfer", where)


def duration(b, where=DEST):
    rows = b["restricted_action_effects"]
    names = ["slow", "fast", "explore", "restart"]
    entries = [q for name in names for q in rows[name]]
    fig = plt.figure(figsize=(6.24, 2.48))
    ax = fig.add_axes([0.242, 0.21, 0.72, 0.655])
    flat_axis(ax)
    handles = []
    for k, (h, shape, c) in enumerate(
        [("Next block", "o", BLUE), ("Third block", "s", ORANGE), ("End of training", "D", GREEN)]
    ):
        handles.append(Line2D([], [], marker=shape, label=h, color=c, markersize=4))
        for i, name in enumerate(names):
            effect_point(ax, 3 - i + 0.22 * (1 - k), rows[name][k], shape, c)
    ax.set_xlim(*limits(entries, 0.4))
    ax.set_ylim(-0.45, 3.45)
    ax.set_yticks(
        [3, 2, 1, 0], ["Quarter rate", "Double rate", "Raise entropy", "Reset actor Adam"]
    )
    ax.set_xlabel("Paired gain over no change (100 × normalized return)", labelpad=6)
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.54, 1.03))
    save(fig, "duration", where)


def curves(rule, where=DEST):
    methods = [
        ("fixed", "Unchanged", NEUTRAL, ":"),
        ("hoof", "HOOF", GREEN, (0, (5, 2, 1, 2))),
        ("clock", "Clock", INK, (0, (4, 1.2))),
        ("learner", "Learner", BLUE, "-"),
        ("history", "History", ORANGE, (0, (2, 2.5))),
    ]
    x = np.arange(1, 11) * STEPS / 1000
    fig, axes = plt.subplots(2, 3, figsize=(6.24, 3.6), sharex=True)
    fig.subplots_adjust(left=0.104, right=0.984, bottom=0.158, top=0.803, wspace=0.34, hspace=0.43)
    for t, ax in zip(TEST, axes.ravel()):
        y = np.array(
            [[row["result"][m]["scores"] for m, *_ in methods] for row in stream("live-" + t)]
        )
        ys = score_transform(y, rule).mean(axis=0)
        ax.set_title(NAMES[t], loc="left", pad=5)
        ax.grid(axis="y")
        ax.spines["left"].set_visible(False)
        ax.set_xlim(1.5, 21.2)
        ax.set_xticks([2.048, 10.24, 20.48], ["1", "5", "10"])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        if np.ptp(ys) < 0.02:
            ax.set_ylim(ys.mean() - 0.05, ys.mean() + 0.05)
        for i, (_, label, c, ls) in enumerate(methods):
            ax.plot(x, ys[i], color=c, ls=ls, label=label, lw=1.45 if i == 3 else 1.15)
        if np.ptp(ys) < 1e-9:
            ax.text(
                0.5,
                0.72,
                "All five coincide",
                fontsize=7,
                color=NEUTRAL,
                ha="center",
                transform=ax.transAxes,
            )
        ax.tick_params(axis="x", pad=4)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=5,
        columnspacing=1.45,
        handletextpad=0.5,
        bbox_to_anchor=(0.53, 1.015),
    )
    fig.text(0.54, 0.024, "Training block (2,048 transitions each)", ha="center")
    fig.text(0.004, 0.48, "Mean normalized return", rotation=90, va="center")
    save(fig, "curves", where)


if __name__ == "__main__":
    transfer(json.loads((ROOT / "results/performance.json").read_text()))
    duration(json.loads((ROOT / "results/branches.json").read_text()))
    curves(json.loads((ROOT / "data/sizing-plan.json").read_text())["transform"])
