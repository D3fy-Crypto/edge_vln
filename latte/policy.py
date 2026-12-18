"""The LATTE stop rule, and the metrics for replaying it on a recorded episode.

LATTE stops the robot at the first step t where all of these hold:
    highest proximity so far            >= th
    (highest proximity so far) - now    >= DROP        the robot has started to move away
    stop-now score                      >= STOP_MIN
    t                                   >= MIN_STEP
It can only stop earlier than the navigation model, never later. Stopping early does not change the steps
before it, so a recorded episode is enough to score the rule exactly.
"""
import math

import numpy as np

SUCCESS_DISTANCE = 3.0      # metres, VLN-CE R2R
MIN_STEP = 10
DROP = 0.05
STOP_MIN = 0.05


def fire_step(e, th, drop=DROP, stop_min=STOP_MIN):
    """e: dict with per-step arrays prox, stop and the model's own stop step. Returns a step or None."""
    best = -1e9
    for t in range(min(len(e["prox"]), e["stop_step"] + 1)):
        best = max(best, e["prox"][t])
        if t >= MIN_STEP and best >= th and best - e["prox"][t] >= drop and e["stop"][t] >= stop_min:
            return t
    return None


def metrics_at(e, t, stopped):
    """(success, oracle success, distance to goal, SPL) if the episode ends at step t."""
    ok = float(stopped and e["dist"][t] < SUCCESS_DISTANCE)
    oracle = float(np.min(e["dist"][:t + 1]) < SUCCESS_DISTANCE)
    spl = ok * e["shortest"] / max(float(e["path"][t]), e["shortest"]) if e["shortest"] > 0 else 0.0
    return ok, oracle, float(e["dist"][t]), spl


def mcnemar(b, c):
    """Exact two-sided McNemar test on the episodes only one side solved."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(max(b, c), n + 1)) / 2.0 ** n)


def evaluate(episodes, th):
    base, new, fired = [], [], 0
    for e in episodes:
        b = metrics_at(e, e["stop_step"], e["called_stop"])
        t = fire_step(e, th)
        fired += t is not None
        base.append(b)
        new.append(b if t is None else metrics_at(e, t, True))
    base, new = np.array(base), np.array(new)
    fixed = int((new[:, 0] > base[:, 0]).sum())
    broken = int((new[:, 0] < base[:, 0]).sum())
    overshoot = int(((base[:, 0] == 0) & (base[:, 1] == 1)).sum())
    names = ("sr", "osr", "ne", "spl")
    out = dict(n=len(base), th=th, fired=fired, fixed=fixed, broken=broken, net=fixed - broken,
               overshoot_failures=overshoot, p_mcnemar=mcnemar(fixed, broken))
    for i, k in enumerate(names):
        out[k + "_base"], out[k] = float(base[:, i].mean()), float(new[:, i].mean())
    return out, base, new


def solve_threshold(episodes, target_fires):
    """Threshold whose number of early stops is closest to the target. Uses no success labels."""
    grid = [round(0.20 + 0.01 * i, 2) for i in range(66)]
    return min((abs(sum(fire_step(e, th) is not None for e in episodes) - target_fires), th)
               for th in grid)[1]
