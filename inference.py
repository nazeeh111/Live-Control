"""Fixed-panel inference. A row always stays paired across all compared policies."""

from __future__ import annotations
from itertools import combinations

import numpy as np

from engine import STEPS, key

DRAWS = 8192
NAMES = ("final", "sustained", "tail20", "time50", "miss50", "time75", "miss75")


def score_transform(x, rule):
    x = np.asarray(x, dtype=float)
    if rule == "asinh":
        return np.arcsinh(x) / np.arcsinh(1.0)
    if rule == "affine":
        return x
    raise ValueError(rule)


def sustained(y):
    """Two successive audit scores below the same earlier high by at least .15."""
    peak = np.maximum.accumulate(y, axis=-1)[..., :-2]
    high = np.maximum(y[..., 1:-1], y[..., 2:])
    return (high <= peak - 0.15).any(axis=-1)


def target(y, level, confirm=False):
    hit = y >= level
    if confirm:
        hit = np.concatenate([np.zeros_like(hit[..., :1]), hit[..., :-1] & hit[..., 1:]], -1)
    failure = ~hit.any(axis=-1)
    when = np.where(failure, y.shape[-1], hit.argmax(axis=-1) + 1)
    return when * STEPS, failure


def endpoints(y):
    # Axis order is seed, method, audit. Tail means need an order statistic
    # and are evaluated separately for every resample.
    return np.stack([y[..., -1], sustained(y), *target(y, 0.50), *target(y, 0.75)], -1)


def tail20(v, weights):
    """Exact empirical lower-tail mean, with a fractional boundary observation."""
    n = len(v)
    order = np.argsort(v, kind="stable")
    w = weights[:, order]
    left = n * 0.2 - (w.cumsum(axis=1) - w)
    mass = np.minimum(w, np.maximum(left, 0.0))
    return (mass @ v[order]) / (0.2 * n)


def counts(rng, n, draws):
    """Multinomial counts for draws of n exchangeable units with replacement."""
    return rng.multinomial(n, np.full(n, 1 / n), size=draws)


def resample_mean(cells, name, draws=DRAWS):
    """Resample intact units, e.g., means of four donors or three branch roots."""
    rng = np.random.default_rng(key("bootstrap", name))
    x = np.asarray(cells, dtype=float)
    shape = (draws,) + x.shape[2:]
    out = np.zeros((draws, int(np.prod(x.shape[2:]))))
    for a in x:
        n = len(a)
        out += (counts(rng, n, draws) / n) @ a.reshape(n, -1)
    return x.mean(axis=(0, 1)), out.reshape(shape) / len(x)


def resample_metrics(y, draws=DRAWS):
    """Independent resampling within fixed task x recipe cells, paired by root."""
    rng = np.random.default_rng(key("bootstrap", "metrics"))
    c, n, m, _ = y.shape
    full = np.empty((c, m, len(NAMES)))
    sims = np.zeros((draws, m, len(NAMES)))
    for i, a in enumerate(y):
        x = endpoints(a)
        # Row zero uses each seed exactly once.
        w = np.vstack([np.ones((1, n)), counts(rng, n, draws)])
        s = ((w / n) @ x.reshape(n, -1)).reshape(draws + 1, m, -1)
        tails = np.stack([tail20(a[:, j, -1], w) for j in range(m)], axis=1)
        q = np.concatenate([s[:, :, :2], tails[:, :, None], s[:, :, 2:]], axis=2)
        full[i] = q[0]
        sims += q[1:] / c
    return full, sims


def interval(estimate, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        estimate=float(estimate),
        low=float(lo),
        high=float(hi),
        degenerate=bool(np.ptp(draws) < 1e-12),
    )


def simultaneous(finals, bootstrap, methods, margin, identical=()):
    """One family of simultaneous lower limits for all ordered differences.

    Opposite signs are both included, so the maximum is over absolute errors.
    No empirical variance implies no certification unless observationally
    identical behavior follows from policy code (not from observed scores).
    """
    finals = np.asarray(finals)
    k, n, _ = finals.shape
    mu = finals.mean(axis=(0, 1))
    z, se = [], {}
    for i, j in combinations(range(len(methods)), 2):
        per_cell = (finals[:, :, i] - finals[:, :, j]).var(axis=1, ddof=1)
        sigma = float(np.sqrt(per_cell.sum() / n) / k)
        se[i, j] = se[j, i] = sigma
        if sigma > 1e-12:
            z.append(np.abs(bootstrap[:, i] - bootstrap[:, j] - (mu[i] - mu[j])) / sigma)
    critical = float(np.quantile(np.max(z, axis=0), 0.95)) if z else None
    pairwise, eligible = [], []
    for i, method in enumerate(methods):
        valid = True
        for j, other in enumerate(methods):
            if i == j:
                continue
            sig = se[i, j]
            gap = float(mu[i] - mu[j])
            if frozenset((method, other)) in identical:
                if not np.array_equal(finals[:, :, i], finals[:, :, j]):
                    raise ValueError("contradiction of deterministic equality")
                lower = 0.0
            elif sig <= 1e-12:
                lower = None
            else:
                lower = gap - critical * sig
            ok = lower is not None and lower > -margin
            valid &= ok
            pairwise.append(
                dict(method=method, reference=other, gap=gap, se=sig, lower=lower, passes=ok)
            )
        if valid:
            eligible.append(method)
    return dict(critical=critical, margin=margin, eligible=eligible, bounds=pairwise)
