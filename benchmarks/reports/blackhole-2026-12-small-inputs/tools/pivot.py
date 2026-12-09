#!/usr/bin/env python3
"""pivot.py LABEL=RUN_DIR ... : pipelined µs per case (rows) x setting (cols), cores in [], flags non-pass verify."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load, order

cols = [a.split("=", 1) for a in sys.argv[1:]]
data = {label: load(path) for label, path in cols}
keys = sorted(set().union(*[d.keys() for d in data.values()]), key=order)
print("| case | " + " | ".join(l for l, _ in cols) + " |")
print("|---|" + "---:|" * len(cols))
for k in keys:
    cells = []
    for label, _ in cols:
        v = data[label].get(k)
        if not v:
            cells.append("-")
            continue
        flag = "" if v["verify"] == "pass" else f" !{v['verify']}"
        cells.append(f"{v['pipe_us']:.1f} [{v['cores']}]{flag}")
    size = f"{k[3]}" if k[0] == "1d" else f"{k[4]}x{k[3]}"
    print(f"| {k[0]} {k[1][:3]} {k[2]} {size} | " + " | ".join(cells) + " |")
