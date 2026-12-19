"""Fixed-budget deployments. Audit evaluations never enter a controller."""
from __future__ import annotations

import math
import time
from engine import Agent, key, BLOCKS, BLOCK_BATCHES, STEPS, BATCH, SPEC

LEVELS = ("clock", "history", "learner")


def episodes(task, final=False):
    if task == "cards":
        return 2048 if final else 256
    if task == "catch":
        return 128 if final else 32
    return 48 if final else 8


def root(phase, task, recipe, i):
    return dict(phase=phase, task=task, recipe=recipe, unit=i,
                seed=key("lineage-v1", phase, task, recipe, i))


def jobs(phase, tasks, recipes, n):
    return [root(phase, task, recipe, i) for i in range(n)
            for task in tasks for recipe in recipes]


def launch(job, params):
    return Agent(job["task"], job["recipe"], job["seed"], **params)


def cost_block(s, recipe):
    size = BATCH // 2 if recipe == "ppo" else BATCH
    return dict(train=STEPS, actor=int(size*s["actor_steps"]),
                critic=int(size*s["critic_steps"]), probe=int(s["probes"]),
                telemetry=int(s["extra_forwards"]), boot=int(s["boot"]),
                updates=int(s["actor_steps"]+s["critic_steps"]))


def add(acc, **counts):
    for k, v in counts.items():
        acc[k] = acc.get(k, 0) + v


def deploy(job, params, policy, *, info=0, bound=0., detailed=False):
    """A policy sees training history through a feature mask. No evaluation handle."""
    tic = time.thread_time()
    a = launch(job, params)
    schedule, scores, details, hashes, predictions = [], [], [], [], []
    costs = dict(decision_cpu=0., eval_cpu=0., train_cpu=0., eval_steps=0,
                 eval_episodes=0, decisions=0, workers=1)
    for block in range(BLOCKS):
        decision = 0
        if block and not bound:
            t = time.thread_time()
            decision, pred = policy(a)
            costs["decision_cpu"] += time.thread_time()-t
            costs["decisions"] += 1
            if pred is not None:
                predictions.append(pred)
        schedule.append(decision)
        t = time.thread_time()
        s = a.train(decision, info=info, bound=bound)
        costs["train_cpu"] += time.thread_time()-t
        add(costs, **cost_block(s, a.recipe))
        hashes.append(a.digest)
        t = time.thread_time()
        ev = a.evaluate(key("independent-audit", job["seed"], block),
                        episodes(a.task, block == BLOCKS-1))
        costs["eval_cpu"] += time.thread_time()-t
        add(costs, eval_steps=ev["steps"], eval_episodes=len(ev["returns"]))
        scores.append(ev["score"])
        if detailed:
            details.append(dict(metrics=s, evaluation=ev))
    costs["cpu"] = time.thread_time()-tic
    out = dict(params=params, schedule=schedule, scores=scores, cost=costs,
               final=ev["mean"], digest=hashes[-1])
    if detailed:
        out.update(blocks=details, digests=hashes, predictions=predictions)
    if bound:
        out.update(kl_bound=bound, rejected=sum(x["rejected"] for x in a.hist),
                   skipped=sum(x["skipped"] for x in a.hist))
    return out


def fixed(a):
    return 0, None


def tape(actions):
    if len(actions) != BLOCKS or actions[0] != 0 or any(i not in range(5) for i in actions):
        raise ValueError("invalid schedule")
    return lambda a: (actions[len(a.hist)], None)


def reactive(threshold):
    def policy(a):
        h = a.hist
        if len(h) < 2:
            return 0, None
        diff = h[-1]["score"] - h[-2]["score"]
        if diff < -threshold:
            return 1, None
        if abs(diff) < threshold/3:
            return 2, None
        return 0, None
    return policy
