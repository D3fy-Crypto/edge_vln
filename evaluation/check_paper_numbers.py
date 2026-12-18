"""Recompute the paper's accuracy results from the released files and compare them with the published values.

    python evaluation/check_paper_numbers.py

Needs only numpy and scipy. Exits with an error if any value differs.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import compare, holm                                # noqa: E402
from per_episode import RESULTS, load, summary                   # noqa: E402
from score_latte import evaluate, load_traces                    # noqa: E402

# published SR and oracle SR, percent
EXPECTED = {
    "BF16": (57.69, 65.04), "INT8": (57.04, 64.82), "INT4": (57.48, 64.60), "NF4": (57.15, 64.76),
    "IQ4_NL": (57.31, 64.11), "INT2": (46.00, 55.79), "IQ4_NL_voxel": (57.80, 65.52),
    "IQ4_NL_random": (57.59, 66.01), "pruned_INT8_size": (54.21, 61.61), "pruned_IQ4_NL_size": (47.15, 55.14),
    "pruned_INT4_size": (47.91, 56.77), "pruned_INT2_size": (43.67, 52.20)}
# LATTE seed 8: SR, failures fixed, successes broken
LATTE = {"BF16": (58.56, 27, 11), "IQ4_NL": (58.62, 32, 8), "IQ4_NL_voxel": (58.56, 31, 17),
         "IQ4_NL_random": (58.84, 34, 11)}
bad = []


def check(name, got, want):
    ok = abs(got - want) < 0.0051
    if not ok:
        bad.append(f"{name}: got {got:.4f}, expected {want}")
    return "ok" if ok else "DIFFERS"


runs = {k: load(k) for k in EXPECTED}
print(f"{'run':22s}{'n':>6s}{'SR':>8s}{'OSR':>8s}{'SPL':>8s}{'NE':>7s}")
for k, (sr, osr) in EXPECTED.items():
    s = summary(runs[k])
    flag = {check(k + " SR", s["SR"], sr), check(k + " OSR", s["OSR"], osr)}
    print(f"{k:22s}{s['n']:6d}{s['SR']:8.2f}{s['OSR']:8.2f}{s['SPL']:8.2f}{s['NE']:7.2f}  {'/'.join(sorted(flag))}")

print("\nLATTE (seed 8)")
for k, (sr, fixed, broken) in LATTE.items():
    r, _, _ = evaluate(*load_traces(os.path.join(RESULTS, "latte_traces", k + ".npz")))
    flag = {check(k + " LATTE SR", 100 * r["sr"], sr), check(k + " fixed", r["fixed"], fixed),
            check(k + " broken", r["broken"], broken)}
    print(f"{k:22s}SR {100 * r['sr_base']:.2f} -> {100 * r['sr']:.2f}, {r['fixed']} fixed : {r['broken']} broken of "
          f"{r['overshoot_failures']} overshoot failures, p = {r['p_mcnemar']:.2g}  {'/'.join(sorted(flag))}")
s = json.load(open(os.path.join(RESULTS, "latte_seeds", "iq4nl_val_unseen.json")))["22-28"]
m = float(np.mean([x["sr"] for x in s]))
print(f"{'IQ4_NL, 10 seeds':22s}mean SR {m:.2f}, best {max(x['sr'] for x in s):.2f}  {check('ten-seed mean', m, 58.19)}")

# The pruned and quantized models were all evaluated in PyTorch, so the published
# pruning comparison uses the PyTorch IQ4_NL run, not the llama.cpp one.
runs.update({k: load(k) for k in ("IQ4_NL_pytorch",)})
rng = np.random.default_rng(0)
families = {
    "Pruned + healed vs quantized at the same size":
        [("pruned_INT8_size", "INT8"), ("pruned_IQ4_NL_size", "IQ4_NL_pytorch"), ("pruned_INT4_size", "INT4"),
         ("pruned_INT4_size", "NF4"), ("pruned_INT2_size", "INT2")],
    "Token pruning (llama.cpp)":
        [("IQ4_NL_voxel", "IQ4_NL"), ("IQ4_NL_random", "IQ4_NL"), ("IQ4_NL_voxel", "IQ4_NL_random")],
    "Two runtimes, same weights": [("IQ4_NL", "IQ4_NL_pytorch")],
}
for title, pairs in families.items():
    rows = [compare(runs[a], runs[b], rng) for a, b in pairs]
    print(f"\n{title}")
    for (a, b), r, p in zip(pairs, rows, holm([r["p_sr"] for r in rows])):
        print(f"  {a} vs {b}: {r['d_sr']:+.2f} SR points [{r['sr_ci'][0]:+.2f}, {r['sr_ci'][1]:+.2f}], "
              f"p = {r['p_sr']:.2g} (Holm {p:.2g})")
if bad:
    sys.exit("\nDIFFERENCES:\n" + "\n".join(bad))
print("\nAll published values reproduced.")
