"""Reproduce both training rounds from development data without changing files."""

import gzip
import json
import time

from controller import fit_all
from engine import DEV, canonical
from records import DATA, sha, stream
from test_panel import verify_fits


def refit():
    verify_fits()
    seen = set()
    samples = {}
    for stage in ("design", "induced", "drops", "validation"):
        samples[stage] = []
        for row in stream(stage):
            j = row["job"]
            if j["task"] not in DEV or j["phase"] != stage or j["seed"] in seen:
                raise ValueError("unexpected fitting lineage")
            seen.add(j["seed"])
            for parent in row["result"]["parents"]:
                samples[stage].append({k: parent[k] for k in ("x", "y")})
    train = samples["design"] + samples["induced"] + samples["drops"]
    for name, fit, valid in (
        ("initial", samples["design"], None),
        ("models", train, samples["validation"]),
    ):
        start = time.process_time()
        receipt = json.loads((DATA / (name + ".json")).read_text())
        if (len(fit), len(valid or [])) != (receipt["train"], receipt["validation"]):
            raise ValueError("wrong number of examples")
        learners, search = fit_all(fit, valid)
        if search != receipt["search"]:
            raise ValueError(name + " search results differ")
        raw = canonical({k: m.export() for k, m in learners.items()})
        if raw != gzip.decompress((DATA / (name + ".json.gz")).read_bytes()):
            raise ValueError(name + " tree bytes differ")
        print(
            name,
            len(fit),
            "training states, search and tree arrays reproduced",
            "uncompressed SHA-256",
            sha(raw),
            "CPU s",
            round(time.process_time() - start, 4),
            flush=True,
        )


if __name__ == "__main__":
    refit()
