"""Fits paired return effects, exports plain trees, and deploys without ML libraries."""
from __future__ import annotations
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from statistics import fmean
from struct import Struct

from engine import ACTIONS, canonical
from features import KEYS, WIDTH, observe
from trials import LEVELS

FLOAT = Struct("<f")
TREES = 64
DEPTH = 6
LEAVES = (12, 32)
MIX = (0., .25, .5)
GATES = (0., .005, .015)


def score_action(pred, mix, gate):
    scores = [0.] + [mix*u+(1-mix)*v-gate for u,v in zip(pred[::2],pred[1::2])]
    return max(range(len(scores)), key=scores.__getitem__)


def predict(trees, vector):
    # scikit-learn casts features to float32 before threshold tests.
    x = [FLOAT.unpack(FLOAT.pack(f))[0] for f in vector]
    result = [0.] * (2*(len(ACTIONS)-1))
    for tree in trees:
        node = tree[0]
        while len(node) == 4:
            feat, threshold, left, right = node
            node = tree[left if x[feat] <= threshold else right]
        for i, value in enumerate(node):
            result[i] += value
    return [v/len(trees) for v in result]


@dataclass
class Controller:
    level: str
    trees: list
    mix: float
    gate: float
    leaf: int

    def decide(self, vector):
        if len(vector) < WIDTH[self.level]:
            raise ValueError("incomplete observation")
        pred = predict(self.trees, vector[:WIDTH[self.level]])
        return score_action(pred, self.mix, self.gate), pred

    def __call__(self, agent):
        return self.decide(observe(agent, self.level))

    def export(self):
        return {"level":self.level, "keys":list(KEYS[:WIDTH[self.level]]),
                "trees":self.trees, "mix":self.mix, "gate":self.gate, "leaf":self.leaf}


def save(path, models):
    from records import atomic
    raw = canonical({k:m.export() for k,m in models.items()})
    if path.exists():
        if gzip.decompress(path.read_bytes()) != raw:
            raise ValueError(f"refusing to change frozen model {path}")
    else:
        atomic(path, gzip.compress(raw, compresslevel=9, mtime=0))


def load(path):
    src = json.loads(gzip.decompress(Path(path).read_bytes()))
    models = {}
    for level in LEVELS:
        fields = src[level]
        if (fields.pop("keys") != list(KEYS[:WIDTH[level]]) or fields["level"] != level
                or len(fields["trees"]) != TREES):
            raise ValueError("wrong model interface")
        models[level] = Controller(**fields)
    return models


def fit(samples, level, leaf):
    from sklearn.ensemble import ExtraTreesRegressor
    import numpy as np
    x = np.asarray([r["x"][:WIDTH[level]] for r in samples], dtype=np.float32)
    y = [r["y"] for r in samples]
    forest = ExtraTreesRegressor(n_estimators=TREES, max_depth=DEPTH, max_features=1.,
                                 min_samples_leaf=leaf, random_state=1771, n_jobs=1)
    forest.fit(x, y)
    trees = []
    for estimator in forest.estimators_:
        t = estimator.tree_
        nodes = []
        for i in range(t.node_count):
            if t.children_left[i] < 0:
                nodes.append(t.value[i,:,0].tolist())
            else:
                nodes.append([int(t.feature[i]), float(t.threshold[i]),
                              int(t.children_left[i]), int(t.children_right[i])])
        trees.append(nodes)
    restored = np.asarray([predict(trees, row) for row in x])
    np.testing.assert_allclose(forest.predict(x), restored, rtol=1e-12, atol=1e-12)
    return trees


def fit_all(train, valid=None):
    """Same multi-output estimator, tree budget and search space for every tier."""
    models, logs = {}, {}
    for level in LEVELS:
        if valid is None:
            models[level] = Controller(level, fit(train, level, LEAVES[0]), .25, .005, LEAVES[0])
            continue
        candidates = []
        for leaf in LEAVES:
            trees = fit(train, level, leaf)
            estimates = [predict(trees, r["x"][:WIDTH[level]]) for r in valid]
            for mix in MIX:
                for gate in GATES:
                    actions = [score_action(p, mix, gate) for p in estimates]
                    realized = [0 if a==0 else .25*r["y"][2*a-2]+.75*r["y"][2*a-1]
                                for r,a in zip(valid, actions)]
                    item = dict(leaf=leaf, mix=mix, gate=gate, value=fmean(realized),
                                interventions=sum(a!=0 for a in actions))
                    candidates.append((item, Controller(level, trees, mix, gate, leaf)))
        # Prefer fewer changes, then the larger leaves, in exact value ties.
        best = max(candidates, key=lambda c:(c[0]["value"],-c[0]["interventions"],c[0]["leaf"]))
        models[level] = best[1]
        logs[level] = [i for i,_ in candidates]
    return models, logs
