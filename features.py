"""The complete decision interface. Neither task names nor audit returns are inputs."""
from statistics import fmean
from trials import LEVELS
from engine import BLOCKS

BASIC = ("time", "ppo", "lr", "base_entropy", "slow", "fast", "explore", "restart")
RETURNS = ("last", "previous", "third", "change", "trend", "peak", "drawdown",
           "running", "recent_sd", "episode_sd", "completions", "block_reward")
INTERNAL = ("entropy", "kl", "clip", "mse", "explained", "adv_sd",
            "grad", "step", "vgrad", "vstep")
KEYS = BASIC + RETURNS + INTERNAL + tuple("diff_"+x for x in INTERNAL)
WIDTH = {LEVELS[0]:len(BASIC), LEVELS[1]:len(BASIC)+len(RETURNS), LEVELS[2]:len(KEYS)}


def observe(a, level):
    """Lower tiers read shorter prefixes, even on full-telemetry benchmark states."""
    h = a.hist
    if not 1 <= len(h) < BLOCKS:
        raise ValueError("decisions are internal block boundaries")
    vec = [len(h)/BLOCKS, float(a.recipe == "ppo"), a.lr, a.ent]
    vec += [float(h[-1]["action"] == j) for j in range(1, 5)]
    if WIDTH[level] > len(BASIC):
        if any(m["info"] < 1 for m in h):
            raise ValueError("return history unavailable")
        r = [m["score"] for m in h]
        x, y, z = r[-1], r[max(0,len(r)-2)], r[max(0,len(r)-3)]
        m = fmean(r[-3:])
        vec += [x, y, z, x-y, x-z, max(r), max(r)-x, fmean(r),
                fmean((q-m)**2 for q in r[-3:])**.5, h[-1]["sd"],
                h[-1]["completed"], h[-1]["reward"]/2048]
    if WIDTH[level] > len(BASIC)+len(RETURNS):
        if any(m["info"] < 2 for m in h):
            raise ValueError("learner telemetry unavailable")
        prev = h[-2] if len(h)>1 else h[-1]
        vec += [h[-1][k] for k in INTERNAL]
        vec += [h[-1][k]-prev[k] for k in INTERNAL]
    if len(vec) != WIDTH[level]:
        raise AssertionError("bad feature count")
    return vec


def phase(a):
    """Pre-action training-return regimes, independent of the branch outcomes."""
    if len(a.hist) == 1:
        return "early"
    jump = a.hist[-1]["score"] - a.hist[-2]["score"]
    if jump <= -.08:
        return "unstable"
    if abs(jump) <= .025:
        return "plateau"
    if jump > .025:
        return "learning"
    return "drift"
