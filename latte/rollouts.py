"""Read the folders written by collect_rollouts.py.

    <dir>/episodes/episode_<id>/metadata.json
    <dir>/episodes/episode_<id>/features/hidden/{decision_frames,L22,L28}.npy
"""
import glob
import json
import os

import numpy as np
import torch


def load_rollouts(root, layers):
    """One dict per episode: features H (decisions, dim) plus the per-step arrays the stop rule needs."""
    out = []
    for d in sorted(glob.glob(os.path.join(root, "episodes", "episode_*"))):
        if not os.path.exists(os.path.join(d, "metadata.json")):
            continue                                    # interrupted episode
        meta = json.load(open(os.path.join(d, "metadata.json")))
        hid = os.path.join(d, "features", "hidden")
        H = np.concatenate([np.load(os.path.join(hid, f"L{k}.npy")) for k in layers], 1)
        dec = np.load(os.path.join(hid, "decision_frames.npy")).astype(int)
        assert len(H) == len(dec), d
        steps = meta["per_step"]
        acts = np.asarray(meta["actions"], dtype=int)
        out.append(dict(
            H=H.astype(np.float16), dec=dec, actions=acts,
            scene=str(meta["scene_id"]), episode=str(meta["episode_id"]),
            dist=np.array([s["distance_to_goal"] for s in steps], dtype=np.float64),
            path=np.array([s["path_length"] for s in steps], dtype=np.float64),
            shortest=float(meta["geodesic_distance_start"]),
            stop_step=int(min(meta["official_stop_step"], len(steps) - 1)),
            called_stop=bool((acts == 0).any())))
    assert out, f"no finished episodes under {root}"
    return out


def attach_scores(episodes, scores):
    """Each decision covers the steps until the next one, so hold its scores over those steps."""
    out = []
    for e, y in zip(episodes, scores):
        i = np.clip(np.searchsorted(e["dec"], np.arange(len(e["dist"])), side="right") - 1, 0, len(e["dec"]) - 1)
        out.append(dict(e, prox=y[i, 0], stop=y[i, 1]))
    return out


@torch.no_grad()
def run_head(model, episodes, mean, std):
    model.eval()
    return [model(((torch.from_numpy(e["H"]).float() - mean) / std)[None])[0].numpy() for e in episodes]
