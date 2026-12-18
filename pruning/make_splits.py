"""Step 1: check the official StreamVLN R2R trajectory data, write scene-disjoint splits, freeze them.

  python pruning/make_splits.py            # check + split + freeze
Outputs:
  data/trajectory_data/R2R_{calib,heal,healval}/annotations.json (+ images -> ../R2R/images)
  data/trajectory_data/R2R_{calib,heal,healval}_frozen.pt
  outputs/pruning/pruning_data_check.json
"""
import argparse
import collections
import json
import os
import random

import torch
from PIL import Image

from common import TRAJ, RESULTS_DIR, BF16_MODEL, load_tokenizer, make_dataset, frozen_path, seed_all

SPLITS = {"calib": 128, "heal": 822, "healval": 50}


def check_alignment(anns, img_root):
    """The loader maps time_id t -> sorted(rgb)[t], and STOP is appended as time_id len(actions)-1,
    so every episode needs exactly len(actions) frames (the leading -1 slot = initial frame)."""
    bad, sizes = [], collections.Counter()
    for i, a in enumerate(anns):
        rgb = os.path.join(img_root, os.path.basename(a["video"]), "rgb")
        if not os.path.isdir(rgb):
            bad.append((a["id"], "missing")); continue
        frames = sorted(f for f in os.listdir(rgb) if f.endswith(".jpg"))
        if len(frames) != len(a["actions"]):
            bad.append((a["id"], f"{len(frames)} frames vs {len(a['actions'])} actions")); continue
        if [int(f[:-4]) for f in frames] != list(range(1, len(frames) + 1)):
            bad.append((a["id"], "frame names not 1..n in sorted order")); continue
        if i % 500 == 0:
            sizes[Image.open(os.path.join(rgb, frames[0])).size] += 1
    return bad, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = f"{TRAJ}/R2R"
    anns = json.load(open(f"{src}/annotations_v1-3.json"))
    bad, sizes = check_alignment(anns, f"{src}/images")
    report = {"episodes": len(anns), "misaligned": len(bad), "misaligned_examples": bad[:20],
              "frame_sizes_sampled": {f"{w}x{h}": n for (w, h), n in sizes.items()},
              "contains_stop_action": sum(0 in a["actions"] for a in anns),
              "starts_with_minus1": sum(a["actions"][0] == -1 for a in anns)}
    print(json.dumps(report, indent=1))
    bad_ids = {b[0] for b in bad}
    good = [a for a in anns if a["id"] not in bad_ids]

    # scene-disjoint splits: shuffle scenes, fill calib -> healval -> heal
    by_scene = collections.defaultdict(list)
    for a in good:
        by_scene[os.path.basename(a["video"]).split("_r2r_")[0]].append(a)
    rng = random.Random(args.seed)
    scenes = sorted(by_scene); rng.shuffle(scenes)
    for s in scenes:
        rng.shuffle(by_scene[s])
    # whole scenes per split (scene-disjoint), then a seeded uniform episode sample inside them
    n_sc = len(scenes)
    scene_alloc = {"healval": scenes[:max(4, n_sc // 12)],
                   "calib": scenes[max(4, n_sc // 12): max(4, n_sc // 12) + max(8, n_sc // 6)]}
    scene_alloc["heal"] = scenes[len(scene_alloc["healval"]) + len(scene_alloc["calib"]):]
    out = {}
    for name, scs in scene_alloc.items():
        pool = [a for s in scs for a in by_scene[s]]
        rng.shuffle(pool)
        if len(pool) < SPLITS[name]:
            raise RuntimeError(f"{name}: only {len(pool)} episodes in {len(scs)} scenes")
        out[name] = pool[:SPLITS[name]]
    report["splits"] = {}
    for name, eps in out.items():
        d = f"{TRAJ}/R2R_{name}"
        os.makedirs(d, exist_ok=True)
        json.dump(eps, open(f"{d}/annotations.json", "w"))
        link = f"{d}/images"
        if not os.path.islink(link):
            os.symlink(f"{src}/images", link)
        report["splits"][name] = {"episodes": len(eps),
                                  "scenes": len({os.path.basename(a['video']).split('_r2r_')[0] for a in eps})}
    s_sets = {n: {os.path.basename(a['video']).split('_r2r_')[0] for a in e} for n, e in out.items()}
    assert not (s_sets["calib"] & s_sets["heal"]) and not (s_sets["heal"] & s_sets["healval"]) \
        and not (s_sets["calib"] & s_sets["healval"]), "splits share scenes"

    # freeze: fix the random prompt wording once per sample
    tok = load_tokenizer(BF16_MODEL)
    for name in out:
        seed_all(args.seed)
        ds = make_dataset(f"{TRAJ}/R2R_{name}", tok)
        samples, stop_ok = [], 0
        for i in range(len(ds)):
            ids, labels, images, time_ids, _ = ds[i]
            samples.append({"ds_index": i, "input_ids": ids, "labels": labels, "time_ids": time_ids,
                            "num_images": images.shape[0]})
        # each episode's final window must end in STOP; check through the decoded labels
        ep_last = {}
        for k, (ep_id, ins_id, start, _) in enumerate(ds.data_list):
            if ep_id not in ep_last or start > ds.data_list[ep_last[ep_id]][2]:
                ep_last[ep_id] = k
        for k in ep_last.values():
            lab = samples[k]["labels"]
            text = tok.decode(lab[lab != -100])
            stop_ok += text.rstrip().rstrip("<|im_end|>").rstrip().endswith("STOP") or "STOP<|im_end|>" in text
        torch.save({"split_dir": f"{TRAJ}/R2R_{name}", "num_dataset_items": len(ds), "samples": samples,
                    "seed": args.seed}, frozen_path(name))
        report["splits"][name].update({"samples": len(samples), "last_window_ends_in_stop": stop_ok,
                                       "episodes_checked_for_stop": len(ep_last)})
        print(name, report["splits"][name])
        if name == "calib":
            k = 0
            print("--- sample decode ---")
            print(tok.decode([t for t in samples[k]["input_ids"].tolist() if t >= 0])[:1200])
            lab = samples[k]["labels"]
            print("LABELS:", tok.decode(lab[lab != -100]))
    json.dump(report, open(f"{RESULTS_DIR}/pruning_data_check.json", "w"), indent=1)
    print("wrote", f"{RESULTS_DIR}/pruning_data_check.json")


if __name__ == "__main__":
    main()
