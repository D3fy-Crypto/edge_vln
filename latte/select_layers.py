"""Compare input layers with five-fold cross-validation on the training rollouts (folds split by scene).

    python latte/select_layers.py --train outputs/latte/train --layers 24 20,24 20,28 22,28 --seeds 0-4

This is how layers 22 + 28 can be compared with the alternatives without looking at val-unseen. The
threshold is set so that 13.8% of episodes stop early, the rate used on val-seen (24 of 174).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latte.model import LatteHead                                # noqa: E402
from latte.policy import evaluate, solve_threshold               # noqa: E402
from latte.rollouts import attach_scores, load_rollouts, run_head  # noqa: E402
from latte.train import EPOCHS, LR, labels, normalization, seeds  # noqa: E402

FOLDS, BATCH, FIRE_RATE = 5, 256, 24 / 174


def fit(tr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean, std = normalization(tr)
    H = np.concatenate([e["H"] for e in tr])
    Y = torch.from_numpy(np.concatenate([labels(e) for e in tr]))
    model = LatteHead(H.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        model.train()
        perm = np.random.permutation(len(H))
        for i in range(0, len(perm), BATCH):
            j = perm[i:i + BATCH]
            p = model((torch.from_numpy(H[j].astype(np.float32)) - mean) / std)
            loss = F.mse_loss(p[:, 0], Y[j, 0]) + F.binary_cross_entropy(p[:, 1], Y[j, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, std


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--layers", nargs="+", default=["24", "20,24", "20,28", "22,28"])
    ap.add_argument("--seeds", type=seeds, default=range(5))
    ap.add_argument("--out", default=None, help="optional JSON file")
    a = ap.parse_args()
    rows = []
    for spec in a.layers:
        eps = load_rollouts(a.train, [int(x) for x in spec.split(",")])
        fold = {s: i % FOLDS for i, s in enumerate(sorted({e["scene"] for e in eps}))}
        nets = []
        for seed in a.seeds:
            scores = [None] * len(eps)
            for f in range(FOLDS):
                model, mean, std = fit([e for e in eps if fold[e["scene"]] != f], seed * 10 + f)
                idx = [i for i, e in enumerate(eps) if fold[e["scene"]] == f]
                for i, y in zip(idx, run_head(model, [eps[i] for i in idx], mean, std)):
                    scores[i] = y
            scored = attach_scores(eps, scores)
            r, _, _ = evaluate(scored, solve_threshold(scored, round(FIRE_RATE * len(eps))))
            nets.append(r["net"])
            rows.append(dict(r, layers=spec, seed=seed))
        print(f"layers {spec:8s} net episodes gained: mean {np.mean(nets):+.1f}  per seed {nets}", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
