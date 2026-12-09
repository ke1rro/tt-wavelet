#!/usr/bin/env python3
"""compare.py --ref LABEL LABEL=RUN ... [--md] : per-case pipelined µs for each run, speedup of the
last run over every other, per-op geomeans. Verification status must be pass for every listed run.
"""

import argparse, math, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load, order

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--metric", default="pipe_us", choices=["pipe_us", "host_us"])
ap.add_argument("--rows", action="store_true")
a = ap.parse_args()
cols = [r.split("=", 1) for r in a.runs]
data = {l: load(p) for l, p in cols}
cand = cols[-1][0]
keys = sorted(set.intersection(*[set(d) for d in data.values()]), key=order)
geo = defaultdict(lambda: defaultdict(list))
bad = []
if a.rows:
    print(
        "| case | "
        + " | ".join(f"{l} µs" for l, _ in cols)
        + " | "
        + " | ".join(f"{cand} vs {l}" for l, _ in cols[:-1])
        + " |"
    )
    print("|---|" + "---:|" * (2 * len(cols) - 1))
for k in keys:
    vals = {l: data[l][k][a.metric] for l, _ in cols}
    for l, _ in cols:
        if data[l][k]["verify"] != "pass":
            bad.append((l, k, data[l][k]["verify"]))
    op = f"{k[0]} {k[1]}"
    for l, _ in cols[:-1]:
        geo[op][l].append(vals[l] / vals[cand])
    if a.rows:
        size = f"{k[3]}" if k[0] == "1d" else f"{k[4]}x{k[3]}"
        print(
            f"| {op} {k[2]} {size} | "
            + " | ".join(f"{vals[l]:.1f}" for l, _ in cols)
            + " | "
            + " | ".join(f"{vals[l] / vals[cand]:.2f}×" for l, _ in cols[:-1])
            + " |"
        )
print()
print(
    f"| Op | cases | "
    + " | ".join(f"{cand} vs {l}: geomean (min–max)" for l, _ in cols[:-1])
    + " |"
)
print("|---|---:|" + "---:|" * (len(cols) - 1))
for op in sorted(geo):
    cells = []
    for l, _ in cols[:-1]:
        r = geo[op][l]
        g = math.exp(sum(map(math.log, r)) / len(r))
        cells.append(f"{g:.2f}× ({min(r):.2f}–{max(r):.2f})")
    print(f"| {op} | {len(geo[op][cols[0][0]])} | " + " | ".join(cells) + " |")
print(f"\nnon-pass verify entries: {len(bad)}", *bad[:10], sep="\n")
