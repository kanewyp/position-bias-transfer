"""H3 frozen matched-agreement check (BUILD_GUIDE 12.5) for SwapFilter vs each reference
(E1 Text, size-matched random subset, difficulty-matched subset): 90% two-sided paired lower bound
of (A_swap - A_ref) > -0.02 and |coverage gap| <= 0.03, plus F_flip and B_pos differences.
Seed means (3 seeds each); paired prompt-clustered bootstrap, 2,000 replicates, rng(0). Point values
are asserted equal to posbias.metrics. Used by final_report/E3.md section 5.

  uv run python experiments/kw-final/e3_h3_matched.py test   # or val / ood
"""
import sys

import numpy as np
import pandas as pd

from posbias import metrics
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
RUNS = {"swapfilter": [f"runs/e3/swapfilter__s{s}" for s in range(3)],
        "text": [f"runs/e1/text__s{s}" for s in range(3)],
        "rand-swapsize": [f"runs/e3/rand-swapsize__s{s}" for s in range(3)],
        "strat-swapsize": [f"runs/e3/strat-swapsize__s{s}" for s in range(3)]}
DEC = ("FIRST", "SECOND")
def load(r):
    t = metrics.pair_table(pd.read_parquet(f"{r}/eval/{SPLIT}/presentations.parquet"), "greedy_slot")
    return t.set_index("pair_id").sort_index()
tabs = {r: load(r) for rs in RUNS.values() for r in rs}
ref = tabs[RUNS["swapfilter"][0]]
for r, t in tabs.items():
    assert t.index.equals(ref.index), r
codes, cl = pd.factorize(ref["prompt_id"]); n = len(cl)
rng = np.random.default_rng(0)
W = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(2000)]).astype(float)
def parts(t):
    h, vx, vy, cx, cy = (t[k].to_numpy() for k in ("h", "v_xy", "v_yx", "c_xy", "c_yx"))
    dec = h != "TIE"; valid = (vx != "INVALID") & (vy != "INVALID")
    both = valid & np.isin(vx, DEC) & np.isin(vy, DEC)
    nf = ((vx == "FIRST").astype(float) + (vy == "FIRST")) * valid
    ns = ((vx == "SECOND").astype(float) + (vy == "SECOND")) * valid
    d = {"A": ((((cx == h) & dec).astype(float) + ((cy == h) & dec)), 2.0 * dec),
         "B_pos": (nf - ns, 2.0 * valid),
         "F_flip": ((both & (cx != cy)).astype(float), both.astype(float)),
         "coverage": (both.astype(float), np.ones(len(t)))}
    out = {}
    for k, (num, den) in d.items():
        nc = np.bincount(codes, weights=num, minlength=n); dc = np.bincount(codes, weights=den, minlength=n)
        out[k] = (nc.sum() / dc.sum(), (W @ nc) / (W @ dc))
    m = metrics.metrics_from_pairs(t.reset_index())
    for k, mk in (("A", "A"), ("B_pos", "B_pos"), ("F_flip", "F_flip"), ("coverage", "decisive_pair_coverage")):
        assert abs(out[k][0] - m[mk]) < 1e-12, (k, out[k][0], m[mk])
    return out
P = {c: [parts(tabs[r]) for r in rs] for c, rs in RUNS.items()}
def mean(c, k): return np.mean([p[k][0] for p in P[c]]), np.mean([p[k][1] for p in P[c]], axis=0)
print(f"split={SPLIT}")
for refc in ("text", "rand-swapsize", "strat-swapsize"):
    row = {}
    for k in ("A", "B_pos", "F_flip", "coverage"):
        (a, ar), (b, br) = mean("swapfilter", k), mean(refc, k)
        row[k] = (a - b, np.quantile(ar - br, [0.05, 0.025, 0.975]))
    lo90 = row["A"][1][0]; gap = row["coverage"][0]
    ok = lo90 > -0.02 and abs(gap) <= 0.03
    print(f"SwapFilter - {refc}: dA {row['A'][0]:+.4f} (90% lower {lo90:+.4f}) | coverage gap {gap:+.4f} | "
          f"matched={ok} | dF_flip {row['F_flip'][0]:+.4f} [{row['F_flip'][1][1]:+.4f}, {row['F_flip'][1][2]:+.4f}] | "
          f"dB_pos {row['B_pos'][0]:+.4f} [{row['B_pos'][1][1]:+.4f}, {row['B_pos'][1][2]:+.4f}]")
