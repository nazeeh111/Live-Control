"""Batched model-free training and portable, batch-boundary snapshots."""
from __future__ import annotations

import base64
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

ROOT = Path(__file__).resolve().parent
lib = c.CDLL(str(ROOT / "build/live.so"))
I, D, U, P = c.c_int, c.c_double, c.c_uint64, c.c_void_p
lib.task_name.argtypes = [I]
lib.task_name.restype = c.c_char_p
lib.task_info.argtypes = [I, P]
lib.init_agent.argtypes = [P, I, I, I, U, D, D]
lib.train.argtypes = [P, I, I, I, I, D, I, U, P, P]
lib.evaluate.argtypes = [P, I, U, I, P, P]
SIZE = lib.state_size()
BATCH, BLOCK_BATCHES, BLOCKS = 128, 16, 10
STEPS = BATCH * BLOCK_BATCHES
ACTIONS = ("keep", "slow", "fast", "explore", "restart")
RECIPES = ("a2c", "ppo")
STATS = ("sum", "ss", "completed", "reward", "entropy", "kl", "clip",
         "mse", "explained", "adv_sd", "grad", "step", "vgrad", "vstep",
         "actor_steps", "critic_steps", "probes", "boot", "extra_forwards",
         "rejected", "skipped")
SPEC = {}
while (name := lib.task_name(len(SPEC))) is not None:
    raw = (D * 5)()
    if not lib.task_info(len(SPEC), raw):
        raise RuntimeError("task table error")
    SPEC[name.decode()] = dict(zip(("lo", "hi", "limit", "actions", "scale"), raw))
TASKS = tuple(SPEC)
DEV, TEST = TASKS[:5], TASKS[5:]


def key(*parts):
    """Domain-separated 64-bit keys with stable string and integer encoding."""
    data = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def norm(task, value):
    spec = SPEC[task]
    return (value - spec["lo"]) / (spec["hi"] - spec["lo"])


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class Agent:
    """Changes only at block boundaries. Evaluation has no training side effects."""
    def __init__(self, task, recipe, seed, lr, ent):
        self.task, self.recipe, self.seed = task, recipe, seed
        self.lr, self.ent = float(lr), float(ent)
        self.state = c.create_string_buffer(SIZE)
        self.hist = []
        if lib.init_agent(self.state, SIZE, TASKS.index(task), RECIPES.index(recipe),
                          seed, lr, ent) != SIZE:
            raise ValueError("invalid initial configuration")

    @property
    def digest(self):
        return hashlib.sha256(self.state.raw).hexdigest()

    def train(self, action=0, *, info=2, tail=None, bound=0.):
        """Apply a one-block intervention. A new random tail is optional."""
        raw = (D * len(STATS))()
        probes = (D * (13 * BLOCK_BATCHES))() if bound > 0 else None
        if lib.train(self.state, SIZE, action, info, BLOCK_BATCHES, bound,
                     tail is not None, tail or 0, raw, probes) != SIZE:
            raise ValueError("invalid training call or nonfinite update")
        s = dict(zip(STATS, raw))
        s["action"] = action
        s["info"] = info
        if info >= 1:
            n = s["completed"]
            if not n:
                raise ValueError("block has no completed episodes")
            mean = s["sum"] / n
            sd = math.sqrt(max(0., s["ss"]/n - mean**2))
            width = SPEC[self.task]["hi"] - SPEC[self.task]["lo"]
            s.update(score=norm(self.task, mean), sd=sd/width)
        if probes is not None:
            s["candidates"] = [probes[i:i+13] for i in range(0, len(probes), 13)]
        self.hist.append(s)
        return s

    def evaluate(self, seed, episodes):
        if episodes <= 0:
            raise ValueError("positive episode count required")
        returns, steps = (D * episodes)(), (I * episodes)()
        if not lib.evaluate(self.state, SIZE, seed, episodes, returns, steps):
            raise ValueError("evaluation failed")
        mean = math.fsum(returns) / episodes
        return dict(mean=mean, score=norm(self.task, mean), steps=sum(steps),
                    returns=list(returns), lengths=list(steps), seed=seed)

    def clone(self):
        other = Agent.__new__(Agent)
        other.__dict__ = self.__dict__.copy()
        other.state = c.create_string_buffer(self.state.raw, SIZE)
        other.hist = list(self.hist)
        return other

    def dump(self):
        data = dict(version=1, seed=self.seed, history=self.hist,
                    state=base64.b64encode(self.state.raw).decode())
        return canonical(dict(data=data, sha256=hashlib.sha256(canonical(data)).hexdigest()))

    @classmethod
    def load(cls, blob):
        frame = json.loads(blob)
        data = frame["data"]
        if data["version"] != 1 or hashlib.sha256(canonical(data)).hexdigest() != frame["sha256"]:
            raise ValueError("invalid checkpoint")
        state = base64.b64decode(data["state"], validate=True)
        if len(state) != SIZE:
            raise ValueError("checkpoint length")
        tag, t, p, batches, lr, ent = struct.unpack_from("<Iiiidd", state)
        if (tag != 0x4c430001 or not 0 <= t < len(TASKS) or p not in (0, 1)
                or batches != BLOCK_BATCHES * len(data["history"])):
            raise ValueError("checkpoint header")
        a = cls(TASKS[t], RECIPES[p], data["seed"], lr, ent)
        a.state = c.create_string_buffer(state, SIZE)
        a.hist = data["history"]
        return a
