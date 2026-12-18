"""Score the LATTE stop rule on recorded episodes.

    # released traces: no GPU, no simulator, no weights needed
    python evaluation/score_latte.py results/latte_traces/IQ4_NL.npz
    # your own rollouts (latte/collect_rollouts.py) and head (latte/train.py)
    python evaluation/score_latte.py outputs/latte/val_unseen --head outputs/latte/heads/mlp_L22-28_s8.pt

A trace holds, for every step of every episode, the distance to the goal, the path length and the two LATTE
scores, plus the step where the navigation model stopped.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latte.policy import evaluate                                # noqa: E402

STEP_KEYS, EP_KEYS = ("dist", "path", "prox", "stop"), ("scene", "episode", "shortest", "stop_step", "called_stop")


def save_traces(path, episodes, th):
    np.savez_compressed(path, th=th, length=np.array([len(e["dist"]) for e in episodes]),
                        **{k: np.concatenate([e[k] for e in episodes]).astype(np.float32) for k in STEP_KEYS},
                        **{k: np.array([e[k] for e in episodes]) for k in EP_KEYS})


def load_traces(path):
    z = np.load(path)
    cuts = np.cumsum(z["length"])[:-1]
    steps = {k: np.split(z[k], cuts) for k in STEP_KEYS}
    eps = {k: z[k] for k in EP_KEYS}
    return [dict({k: steps[k][i] for k in STEP_KEYS}, **{k: eps[k][i] for k in EP_KEYS})
            for i in range(len(z["length"]))], float(z["th"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help=".npz trace file or rollout folder")
    ap.add_argument("--head", help="head checkpoint (rollout folders only)")
    ap.add_argument("--th", type=float, help="override the calibrated threshold")
    ap.add_argument("--save_traces", help="write a .npz trace file")
    a = ap.parse_args()
    if a.source.endswith(".npz"):
        eps, th = load_traces(a.source)
    else:
        from latte.heads import load_head
        from latte.rollouts import attach_scores, load_rollouts, run_head
        assert a.head, "--head is required for a rollout folder"
        model, ck = load_head(a.head)
        eps = load_rollouts(a.source, ck["layers"])
        eps, th = attach_scores(eps, run_head(model, eps, ck["mean"], ck["std"])), ck["th"]
        if a.save_traces:
            save_traces(a.save_traces, eps, th)
    r, _, _ = evaluate(eps, a.th if a.th is not None else th)
    print(f"{r['n']} episodes, threshold {r['th']:.2f}, {r['fired']} early stops")
    for k, name, s in (("sr", "SR ", 100), ("osr", "OSR", 100), ("spl", "SPL", 100), ("ne", "NE ", 1)):
        print(f"{name}  {s * r[k + '_base']:.2f} -> {s * r[k]:.2f}")
    print(f"failures fixed {r['fixed']}, successes broken {r['broken']}, McNemar p = {r['p_mcnemar']:.2g}")
    print(f"overshoot failures (passed within 3 m, then failed): {r['overshoot_failures']}, "
          f"recovered {100 * r['fixed'] / r['overshoot_failures']:.1f}%")


if __name__ == "__main__":
    main()
