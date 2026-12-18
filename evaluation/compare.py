"""Paired comparison of two runs on the same episodes.

    python evaluation/compare.py IQ4_NL BF16                # released results, by name
    python evaluation/compare.py outputs/eval/nf4 NF4       # your run against a released one

Success: exact McNemar test. SPL: sign-flip permutation test. Intervals: bootstrap over episodes.
"""
import os
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from per_episode import load                                     # noqa: E402


def compare(A, B, rng, n_boot=10000, n_perm=20000):
    keys = sorted(set(A) & set(B))
    sa, sb = (np.array([m[k]["success"] for k in keys]) > 0.5 for m in (A, B))
    dspl = np.array([A[k]["spl"] - B[k]["spl"] for k in keys])
    n, b, c = len(keys), int((sa & ~sb).sum()), int((~sa & sb).sum())
    idx = rng.integers(0, n, size=(n_boot, n))
    dsr = sa.astype(float) - sb
    flips = np.abs((rng.choice([-1.0, 1.0], size=(n_perm, n)) * dspl).mean(1))
    ci = lambda d: [float(v) for v in np.percentile(d[idx].mean(1) * 100, (2.5, 97.5))]
    return dict(n=n, sr_a=100 * sa.mean(), sr_b=100 * sb.mean(), d_sr=100 * dsr.mean(), sr_ci=ci(dsr),
                only_a=b, only_b=c, p_sr=1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue),
                d_spl=100 * dspl.mean(), spl_ci=ci(dspl),
                p_spl=float((1 + (flips >= abs(dspl.mean()) - 1e-12).sum()) / (n_perm + 1)))


def holm(p):
    """Holm-Bonferroni correction."""
    out, run = [0.0] * len(p), 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = sys.argv[1:]
    r = compare(load(a), load(b), np.random.default_rng(0))
    print(f"{r['n']} shared episodes\nA = {a}: SR {r['sr_a']:.2f}%\nB = {b}: SR {r['sr_b']:.2f}%")
    print(f"SR  A - B = {r['d_sr']:+.2f} points, 95% CI [{r['sr_ci'][0]:+.2f}, {r['sr_ci'][1]:+.2f}], "
          f"solved only by A / only by B: {r['only_a']} / {r['only_b']}, p = {r['p_sr']:.3g}")
    print(f"SPL A - B = {r['d_spl']:+.2f} points, 95% CI [{r['spl_ci'][0]:+.2f}, {r['spl_ci'][1]:+.2f}], "
          f"p = {r['p_spl']:.3g}")


if __name__ == "__main__":
    main()
