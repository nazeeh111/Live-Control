"""Supplement measured stage CPU with a separate estimate of early setup.

The original accounting stays in costs.json. The measurement pass starts
fresh processes for unmetered imports, rechecks completed stage manifests
and repeats candidate selection. No simulator, fitting or new search calls
are needed. Full payload validation makes this a conservative proxy.
"""

import argparse
import gzip
import json
import math
import os
import resource
import subprocess
import sys
import time

from engine import ROOT
from records import DATA, atomic, sha
from test_panel import verify_data, verify_lock
from trials import LEVELS

RESULTS = ROOT / "results"
SETUP = RESULTS / "setup.json"
REPORT = RESULTS / "economics.json"
COMMANDS = {
    "exploration_imports": ["-c", "import engine, time, json"],
    "calibration_imports": ["-c", "import scale_check"],
    "selection_and_stage_verification": ["pilots.py"],
    "branch_setup_and_stage_verification": ["benchmark.py"],
    "rehearsal_imports": ["-c", "import rehearse"],
    "registration_check": ["test_panel.py", "check"],
}


def encoded(record):
    return json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure():
    if SETUP.exists():
        raise FileExistsError("Retain the original measurement. Use a new training checkout.")
    verify_lock()
    for name in ("recipes", "baselines", "design"):
        verify_data(name)
    records = {}
    for label, cmd in COMMANDS.items():
        before = child_cpu()
        start = time.monotonic()
        p = subprocess.run(
            [sys.executable, *cmd],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
        )
        cpu = child_cpu() - before
        records[label] = dict(
            command=cmd, cpu=cpu, elapsed=time.monotonic() - start, stdout_sha256=sha(p.stdout)
        )
        print(label, round(cpu, 6), flush=True)
    verify_lock()
    atomic(SETUP, encoded(dict(measurements=records, estimator="one fresh process per command")))


def runs(cost, savings):
    return math.ceil(cost / savings) if savings > 0 else None


def resumed_charges(post, complete, stage, active, all_rows, pool):
    """Count disjoint measured CPU and state explicit allowances for the lost tail.

    A hard stop before the process exits leaves no child-usage total or
    stage-finalization receipt for the partial stage. Charged counts in every
    retained row survive. The one successful process meter covers the entire
    restarted invocation, including checks on already packed stages.
    """
    meters = post["process_meters"]
    if len(meters) != 1 or meters[0]["exit_codes"] != [0]:
        raise ValueError("this recovery protocol expects one successful restart")
    stages = post["stages"]
    previous = set(complete)
    if not previous < set(stages) or stage in previous:
        raise ValueError("inconsistent interruption boundary")
    first_packed = sum(stages[k]["cpu"] for k in sorted(previous))
    second_packed = sum(stages[k]["cpu"] for k in sorted(set(stages) - previous))
    restart_cpu = meters[0]["cpu"]
    if restart_cpu < second_packed - 1e-6:
        raise ValueError("resume meter cannot cover its stages")
    outside_stages = max(0.0, restart_cpu - second_packed)
    observed = first_packed + sum(active) + restart_cpu
    # Reuse the restarted setup cost for the *lost* attempt as a proxy.
    # It includes full completed-data verification, so can overestimate.
    journal_rate = max(
        max(0.0, (v["cpu"] - v["packing_cpu"] - v["active_cpu"]) / v["roots"])
        for name, v in stages.items()
        if name.startswith("donor-") and name != stage
    )
    journal = journal_rate * len(active)
    inflight = pool * max(all_rows)
    return {
        "partial_stage": stage,
        "reused_roots": len(active),
        "first_completed_stage_cpu": round(first_packed, 8),
        "first_retained_worker_cpu": round(sum(active), 8),
        "restart_cpu": round(restart_cpu, 8),
        "restart_outside_stages_cpu": round(outside_stages, 8),
        "known_test_cpu": round(observed, 8),
        "allowance_first_setup_cpu": round(outside_stages, 8),
        "allowance_first_journaling_cpu": round(journal, 8),
        "allowance_inflight_cpu": round(inflight, 8),
        "test_cpu_with_allowances": round(observed + outside_stages + journal + inflight, 8),
    }


def recovery(post):
    path = DATA / "interruption.json"
    if not path.exists():
        return None
    log = json.loads(path.read_text())
    completed, stage = log["completed_stage_digests"], log["stage"]
    if stage != "donor-traffic":
        raise ValueError("unsupported interruption")
    for name, digest in completed.items():
        if verify_data(name)["sha256"] != digest:
            raise ValueError("changed pre-interruption payload")
    receipt = verify_data(stage)
    hashes = log["prefix_sha256"]
    attempts = receipt["attempts"]
    if len(attempts) != 1 or attempts[0]["reused"] != len(hashes):
        raise ValueError("unexpected number of reused roots")
    cpu = []
    with gzip.open(DATA / (stage + ".jsonl.gz"), "rb") as f:
        for i, raw in enumerate(f):
            row = json.loads(raw)
            if i != row["index"] or (i < len(hashes) and sha(raw.rstrip(b"\n")) != hashes[i]):
                raise ValueError("reused record differs from original checkpoint")
            cpu.append(row["cpu"])
    if len(cpu) != receipt["manifest"]["jobs"] or not 0 < len(hashes) < len(cpu):
        raise ValueError("incomplete recovery")
    pool = attempts[0]["workers"]
    out = resumed_charges(post, completed, stage, cpu[: len(hashes)], cpu, pool)
    # Each worker could have started one additional three-tier replay job.
    # Bound these counters separately from the exact completed observation count.
    cap = verify_lock()["caps"]["traffic"]["ppo"]
    slots = pool * len(LEVELS)
    out["possible_uncommitted_limits"] = dict(
        worker_segments=slots,
        train=slots * cap["train"],
        eval_steps=slots * cap["eval_steps"],
        eval_episodes=slots * cap["eval_episodes"],
        actor=slots * cap["critic"],
        critic=slots * cap["critic"],
        boot=slots * cap["boot"],
        updates=slots * cap["updates"] * 2 // 5,
        probe=0,
        telemetry=0,
    )
    return out


def supplement():
    costs = json.loads((RESULTS / "costs.json").read_text())
    entries = json.loads(SETUP.read_text())["measurements"]
    if {k: r["command"] for k, r in entries.items()} != COMMANDS:
        raise ValueError("setup measurement differs from documented tasks")
    extra = sum(x["cpu"] for x in entries.values())
    total = costs["development"]["total"]["cpu"] + extra
    post = costs["post_freeze"]
    overhead = post["total"]["cpu"] - sum(s["cpu"] for s in post["sections"].values())
    if overhead < -1e-7:
        raise ValueError("post-freeze accounting mismatch")
    by_method = {}
    for method, baselines in costs["break_even"].items():
        results = {}
        for name, pair in baselines.items():
            s = pair["cpu_saving"]
            est = runs(total, s["estimate"])
            results[name] = {
                "crossing_cpu": est,
                "range_from_savings_limits": [runs(total, s["high"]), runs(total, s["low"])],
                "qualified_cpu": est if pair["meets_return_margin"] and s["low"] > 0 else None,
                "fixed_training_steps": None,
            }
        by_method[method] = results
    return dict(
        scope="Supplementary accounting sensitivity. Uses recorded development CPU "
        "plus an empirical setup allowance. No credit for baseline development.",
        interruption=recovery(post),
        setup_allowance=round(extra, 8),
        adjusted_development_cpu=round(total, 8),
        frozen_ledger_residual_cpu=round(max(0, overhead), 8),
        by_method=by_method,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.measure:
        measure()
    else:
        result = supplement()
        if args.check:
            if REPORT.read_bytes() != encoded(result):
                raise ValueError("overhead sensitivity differs")
        else:
            atomic(REPORT, encoded(result))
        print("CPU s after allowance", result["adjusted_development_cpu"])
        print("Clock vs HOOF", result["by_method"]["clock"]["hoof"])
