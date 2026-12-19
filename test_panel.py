"""Lock a developed study before running independent test families.

Invoke 'freeze' only on a new experiment. Published tests can be verified offline.
"""

from __future__ import annotations
import argparse
import json
import platform
import subprocess

from benchmark import build, REPS
from controller import load
from develop import sizing, PILOT
from engine import ROOT, DEV, TEST, SPEC, RECIPES, BLOCKS, STEPS, canonical
from evaluation import limits, panel, replay_panel, verify_fidelity, METHODS, settings
from records import DATA, core, sealed, sha, signature, stream
from trials import jobs

AUDIT_RUNS = 24
DEVELOPMENT = ("recipes", "baselines", "design", "induced", "drops", "validation", "sizing")
DEPENDENCIES = (
    "trials.py",
    "records.py",
    "benchmark.py",
    "features.py",
    "pilots.py",
    "controller.py",
    "enrollment.py",
    "develop.py",
    "heldout.py",
    "evaluation.py",
    "test_panel.py",
    "inference.py",
    "branch_analysis.py",
    "assess.py",
    "costs.py",
    "analyze.py",
    "scale_check.py",
    "rehearse.py",
    "meter.py",
    "verify.py",
    "docs/protocol.md",
    "requirements.txt",
)


def verify_data(name):
    receipt = json.loads((DATA / (name + ".json")).read_text())
    payload = DATA / (name + ".jsonl.gz")
    if sha(payload.read_bytes()) != receipt["sha256"]:
        raise ValueError("unexpected payload " + name)
    if receipt["manifest"]["core"] != core():
        raise ValueError("learner source changed")
    return receipt


def check_pilot_manifest(manifest):
    current = settings()
    config = manifest["config"]
    if config["inputs"] != current or config["detailed"] or config["n"] != PILOT:
        raise ValueError("sizing pilot and current policies or settings differ")
    expected = jobs("sizing", DEV, RECIPES, PILOT)
    if manifest["keys"] != sha(canonical(expected)) or manifest["jobs"] != len(expected):
        raise ValueError("pilot root plan changed")


def verify_fits():
    for name in ("initial", "models"):
        record = json.loads((DATA / (name + ".json")).read_text())
        path = DATA / (name + ".json.gz")
        if sha(path.read_bytes()) != record["sha256"]:
            raise ValueError(f"tree digest mismatch for {name}")
        for filename, digest in record["inputs"].items():
            member = (ROOT / filename).resolve()
            if ROOT not in member.parents or sha(member.read_bytes()) != digest:
                raise ValueError("changed training data or model source")
        fitted = load(path)
        for k, m in fitted.items():
            observed = dict(leaf=m.leaf, mix=m.mix, gate=m.gate, nodes=sum(map(len, m.trees)))
            if record["chosen"][k] != observed:
                raise ValueError("tree and selection metadata disagree")


def registration():
    check_pilot_manifest(verify_data("sizing")["manifest"])
    verify_fits()
    plan = json.loads((DATA / "sizing-plan.json").read_text())
    if sizing(list(stream("sizing"))) != plan:
        raise ValueError("cannot reproduce sampling plan")
    inputs = [ROOT / p for p in DEPENDENCIES]
    if (DATA / "meter-development.jsonl").exists():
        inputs.append(DATA / "meter-development.jsonl")
    inputs += [
        DATA / p
        for p in (
            "selected.json",
            "comparators.json",
            "sizing-plan.json",
            "initial.json.gz",
            "models.json.gz",
            "initial.json",
            "rehearsal.json",
            "scale-check.json",
            "smoke.json",
            "models.json",
        )
    ]
    seen = {j["seed"] for j in jobs("rehearsal", ["grid"], RECIPES, 4)}
    seen.update(row["seed"] for row in json.loads((DATA / "scale-check.json").read_text())["rows"])
    if len(seen) != 18:
        raise ValueError("rehearsal and scale identities overlap")
    for name in DEVELOPMENT:
        receipt = verify_data(name)
        inputs.append(DATA / (name + ".json"))
        job_ids = []
        for row in stream(name):
            j = row["job"]
            if j["seed"] in seen or j["task"] not in DEV or j["phase"] != name:
                raise ValueError("contaminated development partition")
            seen.add(j["seed"])
            job_ids.append(j)
        if sha(canonical(job_ids)) != receipt["manifest"]["keys"]:
            raise ValueError("development job list mismatch")
    n = plan["n"]
    seed_sets = {}
    for stage, count in (("test", n), ("audit", AUDIT_RUNS)):
        members = jobs(stage, TEST, RECIPES, count)
        for j in members:
            if j["seed"] in seen:
                raise ValueError("test leakage")
            seen.add(j["seed"])
        seed_sets[stage] = sha(canonical(members))
    return dict(
        format=1,
        code={**core(), **signature(inputs)},
        test=list(TEST),
        dev=list(DEV),
        recipes=list(RECIPES),
        methods=list(METHODS),
        scoring=plan["transform"],
        task_specs=SPEC,
        seed_keys=seed_sets,
        per_cell=n,
        audit_per_cell=AUDIT_RUNS,
        replicates=REPS,
        margin=plan["margin"],
        steps=STEPS * BLOCKS,
        primary="learner-history",
        caps={t: {r: limits(t, r) for r in RECIPES} for t in TEST},
    )


def freeze():
    target = DATA / "freeze.json"
    if not target.exists():
        for directory in (DATA, ROOT / "work" / "journal"):
            for pattern in ("live-*", "own-*", "donor-*", "audit*", "fidelity*"):
                if any(directory.glob(pattern)):
                    raise ValueError("test artifacts already exist before freeze")
    spec = registration()
    if target.exists():
        if json.loads(target.read_text())["specification"] != spec:
            raise ValueError("freeze drift")
        return
    cc = subprocess.run(["c++", "--version"], capture_output=True, text=True, check=True)
    runtime = dict(
        compiler=cc.stdout.splitlines()[0],
        architecture=platform.machine(),
        os=platform.system(),
        python=platform.python_version(),
        binary=sha((ROOT / "build/live.so").read_bytes()),
    )
    sealed(target, dict(specification=spec, runtime=runtime))
    print("Frozen", sha(target.read_bytes()), flush=True)


def verify_lock(binary=False):
    lock = json.loads((DATA / "freeze.json").read_text())
    spec = lock["specification"]
    if binary and sha((ROOT / "build/live.so").read_bytes()) != lock["runtime"]["binary"]:
        raise ValueError("test executable differs from locally frozen executable")
    for name, digest in spec["code"].items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or sha(path.read_bytes()) != digest:
            raise ValueError(f"lock mismatch at {name}")
    if spec["test"] != list(TEST) or spec["task_specs"] != SPEC:
        raise ValueError("test panel drift")
    return spec


def execute(mode, workers):
    spec = verify_lock(binary=True)
    n = spec["per_cell"]
    if mode in ("run", "live"):
        for task in TEST:
            verify_lock(binary=True)
            panel("live-" + task, [task], n, True, workers)
    if mode in ("run", "audit"):
        verify_lock(binary=True)
        models = load(DATA / "models.json.gz")
        build(
            "audit",
            AUDIT_RUNS,
            models,
            sha((DATA / "models.json.gz").read_bytes()),
            tasks=TEST,
            workers=workers,
        )
    if mode in ("run", "diagnose"):
        for task in TEST:
            verify_data("live-" + task)
        for task in TEST:
            verify_lock(binary=True)
            replay_panel(task, n, True, workers)
        print("Own-seed replays verified:", verify_fidelity(n), flush=True)
        for task in TEST:
            verify_lock(binary=True)
            replay_panel(task, n, False, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "check", "run", "live", "audit", "diagnose"])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    elif args.mode == "check":
        if registration() != verify_lock():
            raise ValueError("registration drift")
        print("Frozen specification and development partitions verified.")
    else:
        execute(args.mode, args.workers)
