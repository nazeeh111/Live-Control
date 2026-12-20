"""Build a deterministic arXiv source tarball. Compile only a fresh extraction."""

from __future__ import annotations

import argparse
import gzip
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PDF_DIR = ROOT / "output/pdf"
TEMP = ROOT / "tmp/pdfs"
BUNDLE = ROOT / "output/source.tar.gz"
EPOCH = 1797638400


def assemble():
    def expand(path, stack=()):
        if path in stack:
            raise ValueError("recursive input")

        def inject(match):
            name = match.group(1)
            return expand(HERE / name, stack + (path,))

        return re.sub(r"\\input\{([a-zA-Z_-]+\.tex)\}", inject, path.read_text())

    tex = expand(HERE / "main.tex")
    if not tex.startswith(r"\documentclass") or r"\input{" in tex:
        raise ValueError("incomplete source assembly")
    keys = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    used = {k for group in re.findall(r"\\cite\{([^}]+)\}", tex) for k in group.split(",")}
    if keys != used:
        raise ValueError(f"uncited or unresolved references: {keys ^ used}")
    files = {"main.tex": tex.encode()}
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{(figures/[a-z_-]+\.pdf)\}", tex):
        files[name] = (HERE / name).read_bytes()
    if len(files) - 1 != tex.count(r"\includegraphics"):
        raise ValueError("unexpected or duplicate figure command")
    return files


def package(files):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in files.items():
            item = tarfile.TarInfo(name)
            item.mtime = EPOCH
            item.mode = 0o644
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    return gzip.compress(raw.getvalue(), mtime=0, compresslevel=9)


def run(source, engine):
    if engine == "auto":
        engine = "pdflatex" if shutil.which("pdflatex") else "tectonic"
    opts = dict(
        cwd=source,
        env={**os.environ, "SOURCE_DATE_EPOCH": str(EPOCH)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if engine == "tectonic":
        cmd = ["tectonic", "--keep-logs"]
        if os.getenv("LIVE_TEX_BUNDLE"):
            cmd.extend(["--only-cached", "--bundle", os.environ["LIVE_TEX_BUNDLE"]])
        cmd.append("main.tex")
        passes = 1
    else:
        cmd = [
            "pdflatex",
            "-no-shell-escape",
            "-halt-on-error",
            "-interaction=nonstopmode",
            "main.tex",
        ]
        passes = 3
    for i in range(passes):
        r = subprocess.run(cmd, **opts)
        (TEMP / f"{engine}-{i}.txt").write_text(r.stdout)
        if r.returncode:
            raise RuntimeError(r.stdout[-2600:])
    log = (source / "main.log").read_text(errors="replace")
    (TEMP / "main.log").write_text(log)
    issues = re.findall(
        r"^.*(?:Overfull|Citation .+ undefined|Reference .+ undefined|"
        r"undefined references|multiply defined|Missing character:).*$",
        log,
        re.M,
    )
    print(engine, "layout and reference diagnostics", issues)
    return issues


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", choices=["auto", "pdflatex", "tectonic"], default="auto")
    cli.add_argument(
        "--proof", action="store_true", help="keep a local proof even with layout warnings"
    )
    cli.add_argument("--render", action="store_true")
    cli.add_argument(
        "--check", action="store_true", help="compile the published tarball and check source bytes"
    )
    args = cli.parse_args()
    TEMP.mkdir(exist_ok=True, parents=True)
    PDF_DIR.mkdir(exist_ok=True, parents=True)
    files = assemble()
    archive = BUNDLE if args.check else TEMP / "submission.tar.gz"
    if not args.check:
        archive.write_bytes(package(files))
    # A managed workspace may allow removal of files but deny rmdir.
    # Cleanup is best effort. Archive, compiler and layout errors stay fatal.
    with tempfile.TemporaryDirectory(dir=TEMP, ignore_cleanup_errors=True) as d:
        source = Path(d)
        with tarfile.open(archive, "r:gz") as tar:
            if sorted(tar.getnames()) != sorted(files):
                raise ValueError("unexpected source bundle inventory")
            for entry in tar:
                if not entry.isfile() or entry.name not in files:
                    raise ValueError("unexpected archive member")
                data = tar.extractfile(entry).read()
                if data != files[entry.name]:
                    raise ValueError("submitted source differs from working source")
                out = source / entry.name
                out.parent.mkdir(exist_ok=True)
                out.write_bytes(data)
        issues = run(source, args.engine)
        pdf = TEMP / "proof.pdf"
        shutil.copyfile(source / "main.pdf", pdf)
        if args.render:
            subprocess.run(
                ["pdftoppm", "-png", "-r", "110", str(pdf), str(TEMP / "page")], check=True
            )
        if issues and not args.proof:
            raise ValueError("check tmp/pdfs/main.log")
        if not (args.proof or args.check):
            shutil.copyfile(pdf, PDF_DIR / "paper.pdf")
            shutil.copyfile(archive, BUNDLE)
        print("Compiled a clean extraction containing", ", ".join(files))
    if source.exists():
        leftover = [p for p in source.rglob("*") if p.is_file()]
        if leftover:
            raise OSError("could not clean extracted files")
        print("An empty extraction directory remains in tmp/pdfs/")


if __name__ == "__main__":
    main()
