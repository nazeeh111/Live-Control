"""Crash-safe experiment journal. Never append a second copy of a seed."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from engine import ROOT, canonical

DATA = ROOT / "data"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def signature(paths):
    return {str(Path(p).relative_to(ROOT)): sha(Path(p).read_bytes()) for p in paths}


def core():
    return signature([ROOT / "engine.py", *sorted((ROOT / "src").glob("*.hpp")),
                      ROOT / "src/api.cpp", ROOT / "Makefile"])


def atomic(path, data):
    """Write once. A published file is never opened for mutation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + ".part")
    with stage.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(stage, path)


def sealed(path, value):
    b = canonical(value)
    if path.exists():
        if path.read_bytes() != b + b"\n":
            raise ValueError(f"inputs changed at {path}. Use a new output directory.")
    else:
        atomic(path, b + b"\n")


def pack(value):
    raw = canonical(value)
    return sha(raw).encode() + b" " + raw + b"\n"


def unpack(line):
    expected, raw = line.rstrip(b"\n").split(b" ", 1)
    if sha(raw) != expected.decode():
        raise ValueError("corrupt run")
    return json.loads(raw)


def stream(name):
    with gzip.open(DATA / (name + ".jsonl.gz"), "rb") as f:
        for line in f:
            yield json.loads(line)


def stage(name, jobs, run, config, workers=2):
    """Check the task, source and full response on resume. One file per root."""
    started = time.monotonic()
    cpu = time.process_time()
    jobs = list(jobs)
    stage_dir = ROOT / "work" / "journal" / name
    manifest = dict(name=name, jobs=len(jobs), keys=sha(canonical(jobs)),
                    core=core(), config=config)
    target = DATA / (name + ".jsonl.gz")
    receipt = DATA / (name + ".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if (old["manifest"] != manifest or sha(target.read_bytes()) != old["sha256"]
                or sum(1 for _ in stream(name)) != len(jobs)):
            raise ValueError(f"published stage {name} inconsistent")
        print(f"{name}: verified {len(jobs)} complete roots", flush=True)
        return
    sealed(stage_dir / "manifest.json", manifest)

    def process(item):
        i, job = item
        path = stage_dir / f"{i:06d}.gz"
        if path.exists():
            row = unpack(gzip.decompress(path.read_bytes()))
            if row["job"] != job or row["index"] != i:
                raise ValueError(f"cache mismatch for {name} {i}")
            return True
        a = time.monotonic()
        c = time.thread_time()
        result = run(job)
        row = dict(job=job, index=i, result=result, cpu=time.thread_time()-c,
                   wall=time.monotonic()-a)
        atomic(path, gzip.compress(pack(row), compresslevel=3, mtime=0))
        return False

    resumed = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, was_done in enumerate(pool.map(process, enumerate(jobs)), 1):
                resumed += int(was_done)
                if i == 1 or i % 10 == 0 or i == len(jobs):
                    print(f"{name} {i}/{len(jobs)}, {resumed} verified on resume, "
                          f"{time.monotonic()-started:.1f}s", flush=True)
    finally:
        with (stage_dir / "attempts.jsonl").open("ab") as f:
            f.write(canonical(dict(workers=workers, cpu=time.process_time()-cpu,
                                   wall=time.monotonic()-started, reused=resumed)) + b"\n")
    pack_start = time.process_time()
    draft = target.with_suffix(".tmp")
    target.parent.mkdir(exist_ok=True, parents=True)
    with draft.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out,
                                               compresslevel=6, mtime=0) as bundle:
        for i, job in enumerate(jobs):
            line = gzip.decompress((stage_dir / f"{i:06d}.gz").read_bytes())
            check = unpack(line)
            if check["job"] != job or check["index"] != i:
                raise ValueError("wrong run identity")
            bundle.write(line.split(b" ", 1)[1])
    if target.exists() and sha(target.read_bytes()) != sha(draft.read_bytes()):
        raise ValueError(f"existing unreceipted data differ for {name}")
    os.replace(draft, target)
    attempts = [json.loads(x) for x in (stage_dir / "attempts.jsonl").read_text().splitlines()]
    digest = sha(target.read_bytes())
    sealed(receipt, dict(manifest=manifest, attempts=attempts, sha256=digest,
                         packing_cpu=time.process_time()-pack_start))
    print(f"{name} verified and packed {digest}", flush=True)
