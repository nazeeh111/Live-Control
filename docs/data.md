# Reading the evidence

The numerical data come from simulations in this repository. An experimental unit is one initialization and training stream within a task, recipe and study stage. Each method on that unit receives the same initialization and audit keys. All descendants belong to the same partition. Use the full 64-bit integer seed or the joint task, recipe, stage and unit fields. Spreadsheet software can round large integers.

## Native record files

Every `data/NAME.jsonl.gz` is compressed UTF-8 JSON Lines. For each study stage, `data/NAME.json` contains its input manifest, payload digest, CPU and wall measurements, worker count and packing cost. Each line holds an index, job identity, result and timings. The example is a convenience copy of design index 1. Counting it as an extra root would duplicate observations.

| Name | Contents | Statistical role |
|---|---|---|
| `recipes` | Six choices on each paired root | Choose base rates and entropy |
| `baselines` | Fixed comparator, nine schedules, three reactive rules and three HOOF bounds | Select competitors |
| `design` | Unchanged and randomized parents | Train preliminary controllers |
| `induced` | Parents reached by the three preliminary policies | Train final controllers |
| `drops` | Screening scores and, when eligible, the first sharp decline | Additional training support |
| `validation` | Independent parents, four behaviors | Select the policy grid point |
| `sizing` | All seven methods on new development roots | Freeze scale and run count |
| `live-TASK` | All seven deployments with candidate records and independent audits | Primary transfer test |
| `audit` | Independent held-out checkpoint lineages | Single-decision effects |
| `own-TASK` | Exact schedule replay by the same seed | Diagnostic precondition |
| `donor-TASK` | Matched, reassigned schedule replay | Feedback diagnostic only |

The two model files `initial.json.gz` and `models.json.gz` contain plain numeric trees. Each model names the ordered inputs. An internal node is a four-element array of feature index, threshold, left child and right child. Leaves contain eight outputs. The reference implementation casts each input to a 32-bit float for comparisons. No third-party model deserialization is needed. The matching JSON receipts contain the search and selection outcomes.

## Counterfactual branches

Each element of `result.parents` has the origin block, training regime, full state, ordered pre-action vector, outcome array and paired labels. Read `outcomes[replicate][action]` for a continuation. The raw returns are means in task units. Their time offsets are the sorted unique elements of 1, the smaller of 3 and remaining blocks, and remaining blocks. Within each replicate, all actions have the same continuation key and evaluation keys. Four independent replicates share the same parent. Treat all four, all actions and all origins as one lineage.

| Code | Name | Intervention at the next block |
|---|---|---|
| 0 | keep | Keep all settings and optimizer state |
| 1 | slow | Quarter the actor learning rate |
| 2 | fast | Double the actor learning rate |
| 3 | explore | Set actor entropy coefficient to 0.1 |
| 4 | restart | Reset only actor Adam moments and bias-correction clock once |

All modified rates and coefficients revert at the end of the block. State changes persist. Labels alternate next-block and terminal paired gains for actions 1–4. The model scores these using the selected mixture and penalty and chooses keep on a tie with zero. A forecast of zero sets the reference for no change.

`state` is a versioned JSON envelope with a SHA-256 over canonical JSON. Its inner data are the seed, the full pre-action history and a base64-encoded binary payload. The C++ codec writes little-endian fixed-width scalars in a documented traversal in [api.cpp](../src/api.cpp). It includes the actor, critic, optimizers, lane states, unfinished episode accumulators, independent simulator and action random streams and shuffle stream. A branch changes only future random streams at the fork, symmetrically across actions. Ordinary restoration consumes no new randomness.

## Searchable checkpoint index

[The parent catalog](../results/checkpoints.csv) has one row per distinct checkpoint, with its split, location, phase, source, native and frame digests, and 40 pre-action inputs. The raw frames live in the corresponding compressed bank. Use the zero-based `bank`, `index` and `origin` values in `control.py` or `replay.py`. The full set has 1,092 fitting, 360 validation and 864 test checkpoints. A screened root without an eligible decline has no catalog row.

[All 46,320 continuations](../results/replicates.csv.gz) are also available in a flat table. Join by `bank,index,origin`. The additional keys are `rep` and `action`. A control row is shared across the four within-replicate comparisons. Scores with prefix `raw_` are in task units. Values with prefix `delta_` are paired differences from keep on the affine scale. Missing third-block readouts are blank for origins later than block seven. The terminal value for a block-nine parent equals its next readout. Keep this table separate from controller inputs.

For a broader native check, run `make` then `PYTHONPATH=. python3 tests/replay_cohort.py`. This restores the first four roots in every held-out task and recipe, one from each collection policy, and redoes all 2,880 archived continuations from those states. Add `--all` to check the full held-out branch archive. Verification runs serially. A per-root receipt under ignored `work/native-replay/` lets the same executable resume after interruption. The [release receipt](../results/native-replay.json) identifies the clean source revision, binary, 48 archive rows and measured charges. The printed counts refer to all validated work including reused roots. The CPU time refers to this invocation.

## Analysis files

The [analysis command](../analyze.py) writes the following records under `results/`.

| File | Use |
|---|---|
| `performance.csv`, `cells.csv` | Per-method point estimates and intervals, plus raw scores and metrics in each task and recipe |
| `performance.json` | Paired contrasts, simultaneous bounds, learning curves, target sensitivity, leave-one-task-out and algorithm summaries |
| `branches.json`, `decisions.csv` | Effects, phase counts, predictions and choices on fresh checkpoints |
| `feedback.json`, `assignments.csv` | Clustered estimates and the complete donor mapping common to the three tiers |
| `replay-pairs.csv` | Full-precision live and assigned scores at every block, both schedules and seed identities for all 4,608 comparisons. Generated by `viewer.py` |
| `schedules.csv` | All live action tapes in execution order |
| `traces.csv.gz` | Per-block return, evaluation count, sample and compute charges plus post-block state digest |
| `costs.json` | Development, deployment, diagnostic and branch costs and conditional crossovers |
| `setup.json`, `economics.json` | Supplemental timing receipt and crossovers with an allowance for early setup and selection |

Two exploratory scripts use the completed data. `sensitivity.py` produces `sensitivity.json`, `calibration.json` and `omissions.csv` with task and cell deletions, schedule agreement, same-state decision disagreements and HOOF gate counts, and the gap between forecast and observed gains on selected actions. `support.py` produces `support.json` with the empirical feature ranges of the training bank, actual tree paths on independent checkpoints, and the estimated noise in four-replicate effect labels. These summaries have no role in selection.

For block schedules, the first code is 0. HOOF uses a different alphabet at batch resolution. Its 160 codes index the rate multipliers 0.25, 0.65, 1.25 and 2.5, with `x` for rejection of all candidates. Read codes as strings to preserve leading zeroes. Each HOOF candidate record in `blocks[].metrics.candidates` gives four triplets of mean KL, weighted return and effective sample size, followed by the selected zero-based index or −1. The outer block-action field for this optimizer is always zero. Candidate work is recorded independently.

A live audit records the key, episode returns and lengths. They are inaccessible to the controller. For each own-seed and donor run we save the entire schedule, block means, state digests, cost, the step count at each evaluation and a digest of the complete evaluation and state sequence. The original-seed digest must match the live run before reassignment.

## Accounting units

`train` and `eval_steps` count simulator transitions. `actor` and `critic` count examples used in parameter updates including minibatch reuse and rejected candidates. `probe` counts candidate-policy evaluations on stored observations. `telemetry` counts optional post-update policy evaluations. `boot` counts additional calls for value bootstraps. `workers` sums charged worker segments including forks. `pool_size` gives concurrent threads for a stage. Each deployment runs on one thread. The four lanes are synchronous streams within that learner.

Stage CPU includes the process and worker pool. Clock times overlap when different searches run concurrently. Per-method active CPU includes training, audits, controller decisions, hashing and run assembly. Common pool and packing costs are spread equally across deployments in the secondary accounting. The reported crossing uses paired savings under the same limits and charges the whole development bill to the learned method. A positive cost difference alone does not demonstrate comparable performance.

## Interrupted diagnostic

A session ended during the Traffic schedule reassignment. The [interruption receipt](../data/interruption.json) records all 16 previously completed archive hashes and the hashes of the first 115 Traffic reassignment records. The runner validated the completed archives and reused the saved records. The interruption occurred after live deployment, all test branches and the full original-seed fidelity check. No estimate or training decision was changed because of the interruption.

The frozen `costs.json` report preserves raw timers. Its post-freeze CPU total alone omits the effect of this interrupted process. For the complete accounting use [economics.json](../results/economics.json), field `interruption`. The meter for the restarted process includes revalidation and new work. Add only the 16 earlier stage totals and thread CPU from the recovered prefix to this meter. Those three components give `known_test_cpu`. The paper adds recovered worker CPU to the reassignment row. The difference between test stages and the measured test total includes startup and checks outside stage timers. The original process did not leave an end-to-end meter.

For a separate allowance, use the measured outside-stage CPU from the restart as a proxy for the lost startup, loading and checks. For journaling charge each recovered record the largest per-root difference between pool CPU and active thread CPU among the five other reassignment stages, excluding final packing. Allow two additional unfinished three-controller jobs at the maximum observed CPU cost of a Traffic job. These estimates provide no upper bound on CPU time. At most two worker slots could have had an in-flight root. `possible_uncommitted_limits` gives separate worst-case ceilings on interactions and gradient work for those slots. No unpublished partial result is used as data. The development charge and paired live cost contrasts are unaffected.
