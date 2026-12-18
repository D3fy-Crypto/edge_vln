"""Read per-episode results: the released CSV files or the result.json written by run_habitat.py."""
import csv
import json
import os

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
FIELDS = ("success", "oracle_success", "spl", "ne", "steps")


def load(name_or_path):
    """-> {(scene, episode): {success, oracle_success, spl, ne, steps}}"""
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(RESULTS, "per_episode", name_or_path + ".csv")
    if os.path.isdir(path):
        path = os.path.join(path, "result.json")
    if path.endswith(".csv"):
        rows = list(csv.DictReader(open(path)))
    else:
        rows = [json.loads(x) for x in open(path) if x.strip()]
        rows = [dict(r, scene=r["scene_id"], episode=r["episode_id"], oracle_success=r["os"])
                for r in rows if "scene_id" in r]
    return {(r["scene"], int(r["episode"])): {k: float(r[k]) for k in FIELDS} for r in rows}


def summary(d):
    n = len(d)
    m = {k: sum(r[k] for r in d.values()) / n for k in FIELDS}
    return dict(n=n, solved=int(sum(r["success"] for r in d.values())), SR=100 * m["success"],
                OSR=100 * m["oracle_success"], SPL=100 * m["spl"], NE=m["ne"], steps=m["steps"])
