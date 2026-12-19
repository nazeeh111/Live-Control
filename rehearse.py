"""Run the complete own-seed and donor procedure on new development seeds only."""

from collections import Counter
import json
import time

from assess import describe
from controller import load
from costs import ledger
from engine import RECIPES, canonical
from evaluation import METHODS, check_cost, paired, replay_row, trace_hash
from records import DATA, sealed, sha
from trials import jobs, LEVELS
from verify import check_live, require
import numpy as np


def main():
    now = time.monotonic()
    cpu = time.process_time()
    tools = (
        json.loads((DATA / "selected.json").read_text()),
        json.loads((DATA / "comparators.json").read_text()),
        load(DATA / "initial.json.gz"),
    )
    n = 4
    live = {}
    cost = Counter()
    moments = []
    for job in jobs("rehearsal", ["grid"], RECIPES, n):
        r = paired(job, tools, True)
        for method in METHODS:
            check_live(job, method, r[method], tools)
            cost.update(ledger(r[method]["cost"]))
        live[job["recipe"], job["unit"]] = dict(job=job, result=r)
        moments.append([r[k]["scores"] for k in METHODS])
    result = describe(
        np.asarray(moments).reshape(n, 2, len(METHODS), 10).transpose(1, 0, 2, 3), 0.02
    )
    require(len(result["all_methods"]["bounds"]) == 42, "incomplete pairwise decisions")
    print("seven methods, including every HOOF decision, verified", flush=True)
    verified = 0
    reference = []
    for own in (True, False):
        for x in live.values():
            j = x["job"]
            out = replay_row(j, live, own, n)
            require(own == (out["donor_seed"] == j["seed"]), "donor fixed point")
            for m in LEVELS:
                run = out["tiers"][m]
                check_cost(j, run, "schedule")
                cost.update(ledger(run["cost"]))
                if own or m == "clock":
                    require(run["trace_sha256"] == trace_hash(x["result"][m]), "trace mismatch")
                verified += 1
                reference.append(
                    [j["seed"], out["donor_seed"], m, run["schedule"], run["trace_sha256"]]
                )
    report = dict(identities=sha(canonical(reference)), roots=len(live), replayed=verified, **cost)
    path = DATA / "rehearsal.json"
    if path.exists():
        old = json.loads(path.read_text())
        require(all(old[k] == v for k, v in report.items()), "rehearsal drift")
    else:
        sealed(path, dict(**report, cpu=time.process_time() - cpu, wall=time.monotonic() - now))
    print("Matched deployment, replay and donor rehearsal passed", report)


if __name__ == "__main__":
    main()
