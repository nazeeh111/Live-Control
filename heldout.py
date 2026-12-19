"""Instrumented deployment at test resolution, including exact costs per block."""

import time
from engine import BLOCKS, key
from features import observe
from trials import add, launch, cost_block, LEVELS


def readouts(task, final):
    if task == "cards":
        return 2048 if final else 512
    return 64 if final else 32


def run_trace(job, params, policy, *, info, bound=0.0):
    """The same update kernel as in development, with an independent audit log."""
    tic = time.thread_time()
    a = launch(job, params)
    schedule, scores, blocks, hashes, predictions = [], [], [], [], []
    total = dict(workers=1)
    for b in range(BLOCKS):
        charge = dict(decision_cpu=0.0, decisions=0)
        action = 0
        features = None
        if b and not bound:
            start = time.thread_time()
            if hasattr(policy, "decide"):
                features = observe(a, LEVELS[info])
                action, prediction = policy.decide(features)
                predictions.append(prediction)
            else:
                action, _ = policy(a)
            charge.update(decision_cpu=time.thread_time() - start, decisions=1)
        schedule.append(action)
        start = time.thread_time()
        metrics = a.train(action, info=info, bound=bound)
        charge.update(train_cpu=time.thread_time() - start, **cost_block(metrics, a.recipe))
        hashes.append(a.digest)
        start = time.thread_time()
        ev = a.evaluate(key("independent-audit", job["seed"], b), readouts(a.task, b == BLOCKS - 1))
        charge.update(
            eval_cpu=time.thread_time() - start,
            eval_steps=ev["steps"],
            eval_episodes=len(ev["returns"]),
        )
        scores.append(ev["score"])
        add(total, **charge)
        blocks.append(dict(x=features, metrics=metrics, evaluation=ev, charge=charge))
    total["cpu"] = time.thread_time() - tic
    record = dict(
        params=params,
        schedule=schedule,
        scores=scores,
        cost=total,
        final=ev["mean"],
        digest=hashes[-1],
        blocks=blocks,
        digests=hashes,
        predictions=predictions,
    )
    if bound:
        record.update(
            kl_bound=bound,
            rejected=sum(m["rejected"] for m in a.hist),
            skipped=sum(m["skipped"] for m in a.hist),
        )
    return record
