# Reproduction paths

Use a clean checkout. Work from the repository root and keep the build, cached records and released evidence in separate directories. None of the scripts needs credentials or an external service. The experiment runs locally on CPUs. The training kernels use C++17 with IEEE double precision and floating-point contraction disabled. Exact state hashes are sensitive to compiler, architecture and math library. The release used Apple Clang 21 on arm64 macOS. A pure numerical match on a different platform is weaker than a verified state digest.

From a full release, `shasum -a 256 -c output/SHA256SUMS` checks the packaged data, analysis and paper assets before rebuilding anything.

The [checkpoint benchmark](../output/downloads/checkpoint-benchmark.tar.gz) and [schedules and traces](../output/downloads/schedules-and-traces.tar.gz) are smaller data downloads. The checkpoint archive contains all parent frames, action trials, fitted trees and indexes. The schedules archive contains the outcome reports, all live block summaries, individual assignments, replays and paired paths. Both retain repository-relative paths. Use the full source checkout for executable code and individual live evaluation episodes. To check a set of individual release downloads stored side by side, use the [download checksum list](../output/downloads/download-sha256.txt) with the original filenames.

## One checkpoint and two continuations

```sh
make
python3 control.py --tier history
python3 control.py --tier learner
make replay
python3 replay.py --set design --index 1 --origin 0 --rep 0 --action slow
make test
python3 check_schedule.py --task cart --recipe a2c --tier learner --recipient 0
```

The built-in example is the same record as the explicit slow action above. It starts after three PPO blocks in Catch. `make replay` requires both final state digests, costs and returns to match the archived values. The unchanged and slow runs share a future key. Their mean first readouts are 0.625 and 0.58333 in raw task units. Both end at 0.79167. The two states have different digests. This example belongs to development. The policy test uses disjoint lineages.

Use `--set audit` with a zero-based line index to try held-out branches. The [checkpoint index](../results/checkpoints.csv) lists all usable bank, index and origin combinations. For example, `python3 replay.py --set drops --index 43 --rep 2 --action restart` replays keep and an actor reset after a sharp decline in development. Every regular record has origins 0, 1 and 2, each with replicates 0–3. Intervention names are `slow`, `fast`, `explore` and `restart`. The unchanged comparison runs automatically. The inference command reads only the selected state, including its history. It never presents any branch outcome to the trees.

The last command runs a live controller from initialization, then executes the original and assigned schedules open loop on that same seed. It compares all ten state and evaluation traces against the released records. This diagnostic requires the full fidelity receipt. Even a different donor can supply an identical action sequence.

## A held-out branch with noisy effects

The first stored CartPole A2C origin is a second executable example. After block one, Learner chooses to increase entropy for block two. Check each replication from the same parent.

```sh
python3 control.py --set audit --index 0 --origin 0 --tier learner
for rep in 0 1 2 3
do
    python3 replay.py --set audit --index 0 --origin 0 --rep "$rep" --action explore
done
```

Both arms use 18,432 more training transitions in each replication. Their final raw differences are +244.6875, +65.4375, −374.25 and +73.0625. The mean gain is +2.234375. The first pair is a useful test of the implementation. It is a poor guide to the average return effect. A broader clean-checkout check across all 12 task and algorithm cells is available with `PYTHONPATH=. python3 tests/replay_cohort.py` after `make`.

## Rebuild the analysis

For the inference tests, figures and model fitting create a Python 3.12 environment with the versions in [requirements.txt](../requirements.txt). Limit numerical backends to one thread. For replay, inference with saved trees and integrity checking, Python's standard library suffices.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
make test PYTHON=python
python test_panel.py check
python refit.py
python verify.py
python catalog.py --check
python analyze.py --check
python overhead.py --check
python sensitivity.py --check
python support.py --check
python recount.py
python tables.py --check
python viewer.py --check
python figures.py
```

The panel check verifies the frozen code and data receipts, sizing computation and partition identities. `refit.py` repeats both controller fits from the archived development examples and compares the uncompressed model bytes and all validation scores. No test outcomes enter either fit. `verify.py` traverses all stages to reconstruct labels, inputs, historical decisions, charges, schedule hashes and HOOF choices. It reads the archived outcomes. The independent native replay above actually runs both continuations. The analysis check recomputes tables and intervals at the release precision. The two supplementary checks reproduce the post hoc omission, action disagreement, input range and replication summaries. A separate implementation in `recount.py` uses only the standard library to reconstruct endpoints from individual evaluations and assignments. It also computes analytic clustered standard errors. The table check compares numeric LaTeX tables with analysis files. Omit `--check` in a working copy to write newly computed reports. See [the data guide](data.md) for units and fields.

`figures.py` writes the paper's vector graphics plus PNG copies of the transfer and duration figures. It uses bundled DejaVu fonts, avoiding any dependency on a system font inventory. Figure data come from the JSON reports and the per-run live traces.

## Inspect paired schedules offline

Open [the self-contained viewer](../output/schedules.html) in a browser after downloading it. Choose a task, recipe, controller and recipient. A second trace shows that recipient following another seed's action schedule. Each pair has a matching CSV export. The comparison distribution covers all recipients in that task and recipe. Gaps in the display use three-decimal scores. Research estimates use full precision. The clock tier has the same tape within each recipe by construction.

`python viewer.py` embeds the original and reassigned runs only after an exact trace-hash check and donor identity validation. It also writes [all replay pairs](../results/replay-pairs.csv), with full-precision affine scores. The `--check` switch compares both artifacts byte for byte without overwriting them. The optional `node tests/viewer.cjs` uses no packages and checks every pair, action row, export and chart coordinate at four panel widths.

## Build from the submission archive

The paper uses standard LaTeX packages, an inline bibliography and vector PDF figures. The bundle includes exactly one top-level source file plus its figures, following the [arXiv TeX submission guidance](https://info.arxiv.org/help/submit_tex.html). Use pdfLaTeX or Tectonic. For Tectonic without network access, set `LIVE_TEX_BUNDLE` to an existing complete TeX resource bundle. Set `TECTONIC_CACHE_DIR` to a writable cache if needed. Rendering also requires Poppler's `pdftoppm`.

```sh
python3 paper/build.py --check --render
```

The check compares the source and all figures to the members of [the submission archive](../output/source.tar.gz), then compiles a fresh extraction. Run it before redrawing the figures, since graphics libraries can change PDF metadata. To package a new set of tables and figures, run `python3 paper/build.py --render` after updating the paper inputs. It writes [the manuscript](../output/pdf/paper.pdf) and the source archive. Page images are kept locally in `tmp/pdfs/`.

## Train a fresh study

Use a separate checkout or export of the source. The released files are immutable inputs to verification. For a new training run, start with an empty `data/` directory except for the original short `smoke.json` calibration log. Preserve the first run for comparison. An example using a new destination from the root of the original clone follows.

```sh
mkdir -p work/live-control-training
git archive HEAD -- Makefile requirements.txt src '*.py' docs/protocol.md data/smoke.json viewer | tar -xf - -C work/live-control-training
cd work/live-control-training
make
python scale_check.py
python pilots.py
python benchmark.py
python meter.py development
python rehearse.py
python verify.py --development
python test_panel.py freeze
python test_panel.py check
python overhead.py --measure
python meter.py test
python verify.py
python catalog.py
python analyze.py
python overhead.py
python sensitivity.py
python support.py
python recount.py
python tables.py
python viewer.py
python figures.py
```

Keep the same environment active. The calibrated timing log uses exact end-of-run statistics from the reference toolchain. A different toolchain may require a separate exploratory calibration. The study runs many hundreds of millions of training transitions plus evaluations and candidate probes. The default experiment uses two concurrent threads for distinct roots. Each deployment itself is single-threaded. A screen with no qualifying drop still consumes its measured resources. Compute time and serialized timing records will vary across machines.

## What is charged

The study ledger counts development through the sizing pilot, then separates deployment, the branch audit, source-seed replay and reassignment. It includes rejected candidates, discarded screens and packing costs. The core ledger times the original search stages and their packing work. Early process startup and comparator selection outside these timers use a supplementary allowance. Running `overhead.py --measure` once in a new training checkout measures fresh interpreter starts, replay of the original selection from completed data, manifest checks and registration. This can count extra validation work. The original measurements are preserved. The default `overhead.py` recomputes the additional break-even estimates from that receipt.

Analysis, document builds and software verification do not enter the deployment comparison. For example, a second run of the eight-root development rehearsal for the viewer repeated 2,129,920 training steps, 580,799 evaluation steps and 655,360 candidate probes in 3.377 CPU seconds. It produced the same evidence digest as the charged rehearsal. The separate clean build reproduced the frozen binary and all 2,880 selected native continuations. That check repeated 29,368,320 training and 19,622,276 evaluation steps. It consumed 32.18 CPU seconds in the replay loop, excluding compilation and imports. The [verification receipt](../results/native-replay.json) is tied to the tested source revision. Refits, clean-checkout smoke tests and reader-initiated replays are also verification work. None provides extra training data to a contender.

## Recovery

The published runs include an interruption and successful restart during reassignment. See the [recovered timing ledger](data.md#interrupted-diagnostic) for the exact observation boundary and the additional cost allowance. The source for a fresh study omits that run-specific receipt.

Each stage writes one complete, checksummed root per file to `work/journal/NAME/` and packs verified lines into `data/NAME.jsonl.gz`. The companion manifest identifies the input configuration and seed order. A completed stage is checked before reuse. After interruption, inspect the last stage and command exit, then rerun the same command in its original working directory. Do not start two writers for one stage. Partial temporary files are never consumed as successful observations. Preserve the old files and investigate if a source, seed, policy or digest differs. The held-out runner checks the executable that was frozen on that machine.

`test_panel.py run` runs the paired deployments and the independent branch audit. It next replays every learned schedule on the source seed and checks all states and readouts. The final donor stage is unreachable until the complete fidelity check passes. Separate phase commands are available through `meter.py deployment`, `meter.py audit` and `meter.py diagnosis` for new studies that need stage-specific timing.
