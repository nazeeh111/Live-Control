# Live-Control

Does a reinforcement learning agent benefit when a training controller can see inside the learner? This experiment compares frozen decision rules with three levels of access, from training progress and settings through return history to optimizer and policy statistics.

## Replay a real training decision

A C++17 compiler, Make and Python 3.10+ suffice on macOS or Linux.

```sh
make
make replay
make test
python3 replay.py --origin 1 --rep 2 --action restart
```

The replay starts twice from the same PPO checkpoint. The default comparison leaves training unchanged on one branch and quarters the actor learning rate for one block on the other. Both branches then follow the same base recipe. The program checks the stored state, outcomes, random tail and final learner digests. Exact hashes require matching floating-point operations and math libraries. The release build uses Apple Clang on arm64 with contraction disabled.

## Development

The native learner runs synchronous A2C and clipped PPO with separate actor and critic networks. It saves weights, Adam moments and bias correction, all simulator lanes including unfinished episodes, independent random streams, clocks, settings and statistic histories. The benchmark replicates five actions with common random numbers. Three regressors estimate paired immediate and terminal return differences. The deployment code only passes pre-decision features to them.

Run `python3 pilots.py` for the development recipe and comparator searches, then `python3 benchmark.py` for the initial branch set. These are substantial CPU experiments. Runs checkpoint individual roots under ignored `work/journal/`. Published stages are checked before reuse. Use a fresh checkout without generated data for a new experiment.

The development release includes 1,092 training checkpoints, 360 independent validation checkpoints, their 29,040 continuations, recipe and comparator sweeps, and three fitted controllers. Try `python3 control.py --tier learner` to see predicted next-block and terminal gains. The [analysis plan](docs/protocol.md) specifies the unseen-task comparison and diagnostic. See the [data dictionary](docs/data.md) and [source notes](docs/sources.md). Held-out results will be published separately after the frozen run.

## Sources

The simulators are independent C++ implementations. See the [Gymnasium classic control](https://gymnasium.farama.org/environments/classic_control/) and [Blackjack](https://gymnasium.farama.org/environments/toy_text/blackjack/) specifications. The adaptive optimizer follows [HOOF](https://arxiv.org/abs/1902.06583) with a finite candidate grid and bootstrapped rollout fragments. [ARLBench](https://github.com/automl/arlbench) and [MetaPB2](https://github.com/automl/MetaPB2) provide experimental context. This study runs its own local code.
