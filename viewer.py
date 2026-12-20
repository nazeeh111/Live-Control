"""Build the offline schedule diagnostic from verified pairs. No CDN or server."""

from __future__ import annotations

import argparse
import csv
import io
import json

from engine import RECIPES, ROOT, SPEC, TEST, canonical
from evaluation import assignments, trace_hash
from records import DATA, atomic, sha, stream
from test_panel import verify_data, verify_lock
from trials import LEVELS

NAMES = dict(
    cart="CartPole",
    acrobot="Acrobot",
    cards="Blackjack",
    traffic="Traffic",
    mountain="MountainCar",
    pendulum="Pendulum",
)


def panel(t, live, own, donor, n):
    data = {r: [None] * n for r in RECIPES}
    matches = {r: assignments(t, r, n) for r in RECIPES}
    for row, x, y in zip(live, own, donor, strict=True):
        job = row["job"]
        r, i = job["recipe"], job["unit"]
        if job != x["job"] or job != y["job"] or job["task"] != t or data[r][i] is not None:
            raise ValueError("unknown or duplicate pair")
        receipt, alternative = x["result"], y["result"]
        match = matches[r][i]
        if (
            match["donor"] != alternative["donor"]
            or match["block"] != alternative["block"]
            or match["donor"] == i
        ):
            raise ValueError("wrong permutation")
        obj = dict(
            seed=str(job["seed"]),
            donor=match["donor"],
            group=match["block"],
            other=str(alternative["donor_seed"]),
            methods={},
        )
        for m in LEVELS:
            a = row["result"][m]
            b = receipt["tiers"][m]
            d = alternative["tiers"][m]
            if (
                a["scores"] != b["scores"]
                or a["schedule"] != b["schedule"]
                or trace_hash(a) != b["trace_sha256"]
            ):
                raise ValueError("fidelity failure")
            if not all(
                len(z) == 10 for z in [a["scores"], d["scores"], a["schedule"], d["schedule"]]
            ):
                raise ValueError("missing blocks")
            obj["methods"][m] = dict(
                live=a["scores"],
                donor=d["scores"],
                a="".join(map(str, a["schedule"])),
                b="".join(map(str, d["schedule"])),
            )
        data[r][i] = obj
    for group in data.values():
        for obj in group:
            src = group[obj["donor"]]
            if obj["other"] != src["seed"] or obj["group"] != src["group"]:
                raise ValueError("incorrect donor identity")
            for level, m in obj["methods"].items():
                if m["b"] != src["methods"][level]["a"]:
                    raise ValueError("invalid donor schedule")
    return dict(label=NAMES[t], lo=SPEC[t]["lo"], hi=SPEC[t]["hi"], recipes=data)


def paired_csv(tasks):
    """One row per recipient and controller with unrounded affine scores."""
    f = io.StringIO(newline="")
    out = csv.writer(f, lineterminator="\n")
    header = "task recipe recipient seed group donor donor_seed controller live_schedule assigned_schedule changed_decisions live_final assigned_final live_minus_assigned".split()
    out.writerow(header + [f"{arm}_{i}" for arm in ("live", "assigned") for i in range(1, 11)])
    for task, data in tasks.items():
        for recipe, rows in data["recipes"].items():
            for i, row in enumerate(rows):
                for tier in LEVELS:
                    v = row["methods"][tier]
                    x, y = v["live"], v["donor"]
                    out.writerow(
                        [
                            task,
                            recipe,
                            i,
                            row["seed"],
                            row["group"],
                            row["donor"],
                            row["other"],
                            tier,
                            v["a"],
                            v["b"],
                            sum(p != q for p, q in zip(v["a"], v["b"], strict=True)),
                            x[-1],
                            y[-1],
                            x[-1] - y[-1],
                            *x,
                            *y,
                        ]
                    )
    return f.getvalue().encode()


def render(tasks, revision, kind):
    template = (ROOT / "viewer/index.html").read_text()
    code = (ROOT / "viewer/replay.js").read_text()
    template = template.replace("<!--SCRIPT-->", "<script>" + code + "</script>")
    if template.count("__JSON_DATA__") != 1:
        raise ValueError("template needs exactly one data block")
    raw = canonical(dict(tasks=tasks, version=revision, kind=kind)).decode().replace("<", "\\u003c")
    return template.replace("__JSON_DATA__", raw).encode()


def release(check=False):
    spec = verify_lock()
    n = spec["per_cell"]
    proof = json.loads((DATA / "fidelity.json").read_text())
    if proof["mismatches"] or proof["matched"] != n * len(TEST) * len(RECIPES) * len(LEVELS):
        raise ValueError("unfinished diagnostic")
    tasks = {}
    for t in TEST:
        paths = [p + t for p in ("live-", "own-", "donor-")]
        for name in paths:
            verify_data(name)
        tasks[t] = panel(t, *[stream(k) for k in paths], n)
    path = ROOT / "output/schedules.html"
    rev = sha((DATA / "freeze.json").read_bytes())[:12]
    for dest, data in (
        (path, render(tasks, rev, "Held-out diagnostic")),
        (ROOT / "results/replay-pairs.csv", paired_csv(tasks)),
    ):
        if check:
            if dest.read_bytes() != data:
                raise ValueError("published replay pairs differ at " + dest.name)
        else:
            atomic(dest, data)
    print(
        path.name,
        len(tasks) * len(RECIPES) * n * len(LEVELS),
        "pairs",
        path.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    release(cli.parse_args().check)
