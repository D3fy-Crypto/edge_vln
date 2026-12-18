"""Train LATTE, set its threshold on val-seen, and (optionally) score it on other rollouts.

    python latte/train.py --train outputs/latte/train --calib outputs/latte/val_seen \
        --layers 22,28 --seeds 0-9 --out outputs/latte/heads [--test outputs/latte/val_unseen]

Labels, one pair per decision:
    proximity = clip(1 - distance_to_goal / 5 m, 0, 1)
    stop-now  = 1 if the navigation model stops within the 4 actions of this decision
Episodes are split 80/10/10 by a hash of scene and episode id; only the 80% part is used to fit.
The threshold is the one that gives the same number of early stops on val-seen as the first version of the
head did (24 of 174 episodes). No success labels are used to set it.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latte.heads import HEADS                                    # noqa: E402
from latte.policy import evaluate, solve_threshold               # noqa: E402
from latte.rollouts import attach_scores, load_rollouts, run_head  # noqa: E402

PROX_RANGE, CHUNK, EPOCHS, EPISODES_PER_BATCH, LR = 5.0, 4, 30, 16, 1e-3


def split_of(e, held_out=318 / 3184):
    h = int(hashlib.sha256(f"{e['scene']}/{e['episode']}".encode()).hexdigest()[:16], 16) / float(1 << 64)
    return "test" if h < held_out else "val" if h < 2 * held_out else "train"


def labels(e):
    prox = np.clip(1.0 - e["dist"][e["dec"]] / PROX_RANGE, 0.0, 1.0)
    stop = np.array([(e["actions"][s:s + CHUNK] == 0).any() for s in e["dec"]], dtype=np.float64)
    return np.stack([prox, stop], 1).astype(np.float32)


def normalization(episodes):
    H = np.concatenate([e["H"] for e in episodes]).astype(np.float32)
    mean, std = H.mean(0), H.std(0)
    std[std < 1e-6] = 1.0
    return torch.from_numpy(mean), torch.from_numpy(std)


def fit(arch, X, Y, seed):
    """X, Y: lists of per-episode tensors (normalized features, labels)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dim = X[0].shape[1]
    model = HEADS[arch](dim)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        model.train()
        for batch in np.array_split(np.random.permutation(len(X)), max(1, len(X) // EPISODES_PER_BATCH)):
            T = max(len(X[j]) for j in batch)
            x, y = torch.zeros(len(batch), T, dim), torch.zeros(len(batch), T, 2)
            m = torch.zeros(len(batch), T, dtype=torch.bool)
            for k, j in enumerate(batch):
                n = len(X[j])
                x[k, :n], y[k, :n], m[k, :n] = X[j], Y[j], True
            m &= torch.isfinite(y).all(-1)
            y = torch.nan_to_num(y)
            p = model(x)
            loss = F.mse_loss(p[..., 0][m], y[..., 0][m]) + F.binary_cross_entropy(p[..., 1][m], y[..., 1][m])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def seeds(text):
    a, _, b = text.partition("-")
    return range(int(a), int(b or a) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--test", nargs="*", default=[], help="rollouts to report on; never used for a choice")
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], default=[22, 28])
    ap.add_argument("--arch", choices=list(HEADS), default="mlp")
    ap.add_argument("--seeds", type=seeds, default=range(10), help="one seed, or a range such as 0-9")
    ap.add_argument("--target_fires", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr = [e for e in load_rollouts(a.train, a.layers) if split_of(e) == "train"]
    mean, std = normalization(tr)
    X = [(torch.from_numpy(e["H"].astype(np.float32)) - mean) / std for e in tr]
    Y = [torch.from_numpy(labels(e)) for e in tr]
    calib = load_rollouts(a.calib, a.layers)
    tests = {os.path.basename(p.rstrip("/")): load_rollouts(p, a.layers) for p in a.test}
    print(f"{len(tr)} training episodes, {sum(map(len, X))} decisions, input size {X[0].shape[1]}", flush=True)
    for seed in a.seeds:
        model = fit(a.arch, X, Y, seed)
        th = solve_threshold(attach_scores(calib, run_head(model, calib, mean, std)), a.target_fires)
        name = f"{a.arch}_L{'-'.join(map(str, a.layers))}_s{seed}"
        torch.save(dict(state_dict=model.state_dict(), mean=mean, std=std, th=th, layers=a.layers,
                        arch=a.arch, seed=seed), os.path.join(a.out, name + ".pt"))
        res = dict(name=name, seed=seed, th=th)
        for t, eps in tests.items():
            res[t], _, _ = evaluate(attach_scores(eps, run_head(model, eps, mean, std)), th)
        json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
        print(name, f"th={th:.2f}", *(f"| {t}: SR {100 * res[t]['sr_base']:.2f} -> {100 * res[t]['sr']:.2f} "
                                      f"({res[t]['fixed']} fixed, {res[t]['broken']} broken)" for t in tests), flush=True)


if __name__ == "__main__":
    main()
