# Using a frozen controller

Start in the repository root with `make`. For inference the only runtime dependencies are a C++17 compiler and Python 3.10 or newer. The saved controllers consist of numeric arrays in [models.json.gz](../data/models.json.gz). The Python evaluator never loads a pickled estimator.

## One decision with real inputs

```sh
python3 control.py --tier clock
python3 control.py --tier history
python3 control.py --tier learner
```

All three commands inspect the same PPO state after three blocks in Catch. Clock chooses an actor optimizer reset. History and learner keep the current settings. Learner forecasts a next-block change of −0.00577 and a terminal change of +0.00112 for a reset. With equal weights the predicted combined gain is negative. The four interventions all score below keeping. These are forecasts from a development checkpoint.

The same choice can be made directly from state. This code passes only the information exposed to the selected policy.

```python
from controller import load
from engine import ACTIONS, Agent, canonical
from records import DATA, stream

model = load(DATA / "models.json.gz")["learner"]
parent = next(stream("example"))["result"]["parents"][0]
agent = Agent.load(canonical(parent["state"]))
action, effects = model(agent)
print(ACTIONS[action], len(effects))
```

The expected output is `keep 8`. To continue that learner, call `agent.train(action, info=2)`. Use the same instrumentation level throughout a live run. The controller can decide after each of blocks 1 through 9. It cannot see future training data, the results of its branches or independent evaluation returns.

## Input contract

Use [the feature implementation](../features.py) as the exact definition of input order. Each model's `keys` array names the fields. A caller with a compatible training loop can use `model.decide(vector)`. It reads the prefix matching the selected tier, converts each coordinate to binary32 for split tests and returns an integer and eight floats.

| Tier | Input width | Instrumentation level | New inputs |
|---|---:|---:|---|
| Clock | 8 | 0 | Completed fraction, PPO flag, base actor rate, base entropy weight, four indicators for the last intervention |
| History | 20 | 1 | Three training scores, one- and two-block changes, peak, drawdown, cumulative mean, recent and within-block dispersion, completions and raw reward rate |
| Learner | 40 | 2 | Ten policy, advantage, gradient and update statistics with their first differences |

A training score uses completed episodes in that block, including episodes that began in earlier blocks. Subtract the lower task reference from the raw mean and divide by the reference span. Within-block standard deviation uses the same span. The reward-rate feature uses raw rewards for all transitions in the block. Missing lags repeat the earliest observed score. First differences of learner statistics start at zero.

The [native learner](../src/learner.hpp) computes advantage summaries before standardizing advantages. Entropy is relative to the uniform policy. KL and ratio excursions use a post-update policy pass over the behavior batch. The optimizer computes gradient and update norms for every tier. Only the full controller may read them. Input units and scaling matter for transfer.

## Action and forecast contract

The returned action is 0 for keep, 1 for quarter rate, 2 for double rate, 3 for entropy coefficient 0.1, or 4 for an actor-only Adam reset. Rates are relative to the base rate. Rate and entropy changes expire after 2,048 transitions. A reset clears the actor moments and bias-correction clock once before any update. Effects on weights, optimizer state and unfinished episodes carry forward.

For each nonzero action in that order, the two predicted gains are next-block and terminal normalized return relative to keep. They assume unchanged training after that one action. `controller.score_action` weights the first gain by the selected mixture and the second by its complement. It subtracts the penalty from each intervention. The highest combined score wins, with keep preferred to a zero gain.

The fitted policies apply to the ten-block budget, intervention definitions, base learners and reference conventions in this study. Porting them to another setup changes the experiment. [Refit both stages](../refit.py) to reproduce the training and validation search without rerunning the simulators.
