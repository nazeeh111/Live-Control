# Live-Control

**Can a training controller choose better interventions by looking inside a reinforcement learner?** We fork complete A2C and PPO checkpoints, estimate the benefit of changing training versus continuing unchanged, and deploy three frozen controllers with increasing access to the run.

## What transferred

Adding learner statistics to return history changed normalized final return by **−0.0032** on 1,536 paired seeds across six unseen tasks and two algorithms. The paired 95% interval was **[−0.0094, +0.0027]**. These data offer no clear evidence of an advantage from the extra signals.

![Paired final-return differences for learner statistics versus return history in twelve task and recipe cells. The pooled estimate is near zero.](paper/figures/transfer.png)

Clock saw progress, settings and the previous action. It was the only learned controller to meet the preset 0.02 noninferiority margin against all seven methods. Its mean advantage over History depended on MountainCar with PPO. Omitting that one cell in an exploratory check changed the gap from +0.0199 to −0.0003. History had the best observed lower-tail score.

| Method | Mean final return | Lowest fifth | Sustained drop |
|---|---:|---:|---:|
| Unchanged tuned recipe | 0.590 | 0.439 | 28.8% |
| Tuned schedule | 0.581 | 0.439 | 30.4% |
| Reactive rule | 0.567 | 0.404 | 29.8% |
| HOOF, finite-grid adaptation | 0.571 | 0.408 | 32.3% |
| Clock | 0.603 | 0.454 | 30.0% |
| History | 0.583 | 0.468 | 27.7% |
| Learner | 0.580 | 0.456 | 28.4% |

Every method trained for 20,480 transitions under the same resource ceilings within each cell. The endpoint uses fresh stochastic evaluation episodes. Scores use fixed task reference spans without clipping. Intervals condition on these tasks, budgets and fitted controllers. See the [locked plan](docs/protocol.md), [pre-test commit](https://github.com/nazeeh111/Live-Control/commit/b2224da649077b8e924185fc1e6eb471a406fd52), [intervals and time to targets](results/performance.csv), [raw scores by cell](results/cells.csv) and [omission checks](results/omissions.csv).

## Replay one checkpoint

Use a C++17 compiler, Make and Python 3.10 or later on macOS or Linux. Replay and saved-model inference use the Python standard library.

```sh
make
python3 control.py --tier learner
make replay
make test
```

The example restores a PPO checkpoint after three blocks of Catch. Learner chooses to keep training unchanged. The replay runs both keep and a one-block reduction to a quarter of the actor learning rate under the same continuation keys. It compares the resulting scores, costs and two distinct final states to the archive. Exact state digests depend on compiler and math-library behavior. The release used Apple Clang 21 on arm64 with floating-point contraction disabled.

[Use the controller](docs/controller.md) · [Read the data](docs/data.md) · [Inspect the sources](docs/sources.md)

## What a single change did

Across 864 independent held-out checkpoints, Learner and History disagreed 80 times. The terminal mean difference in their chosen action gains was +0.00009 in normalized return, with a 95% interval of [−0.00177, +0.00227]. In the subset of 672 checkpoints with at least two more blocks after the intervention, increasing entropy once cost 1.06 points at the next block and gained 0.75 points by the end. One point equals 0.01 normalized return. These estimates apply to one change followed by the base recipe.

![A one-block increase in entropy has opposite short-run and final effects on the same checkpoints.](paper/figures/duration.png)

Search the [2,316 checkpoint entries](results/checkpoints.csv) or download the [46,320 replicated continuations](results/replicates.csv.gz). The [held-out decisions](results/decisions.csv) and [paired estimates with uncertainty](results/branches.json) use new lineages. Rebuild the index with `python3 catalog.py --check`. This example replays a reset and an unchanged continuation after a sharp decline in development.

```sh
python3 replay.py --set drops --index 43 --origin 0 --rep 2 --action restart
```

## Experimental design

Five development environments supply the recipe searches, action examples, independent validation set and sizing pilot. Training includes states reached by preliminary controllers. Every split keeps all descendants of an initialization together. The three tiers share the same checkpoints, eight prediction targets, tree budget, validation grid and action set. [Refit both stages from saved states](refit.py) with the [numerical dependencies](requirements.txt).

The held-out tasks are CartPole, Acrobot, Blackjack, two-queue traffic control, MountainCar and three-torque Pendulum. The simulators are local implementations. HOOF evaluates four candidate policy updates per batch on a shared rollout. Controller inputs exclude test evaluations. The [data directory](data/) contains the raw records, policy arrays and checksums.

## Replay fidelity

A clean checkout rebuilt the frozen native library byte for byte and reproduced 2,880 continuations from 48 held-out roots. The [verification receipt](results/native-replay.json) includes their archive row digests and costs.

All 4,608 frozen schedules also [reproduced their own runs](data/fidelity.json) with zero mismatches across 46,080 block checks. All [reassigned runs](results/feedback.json) used schedules from a different seed in the same task and recipe. The mean live advantage was 0.0049 for History and 0.0045 for Learner. Both donor-group intervals included zero. This comparison served only as a diagnostic. Run `python3 check_schedule.py` to execute one live training run and its original and reassigned schedules. A restart during Traffic replay reused [115 verified records](data/interruption.json) from the interrupted stage.
