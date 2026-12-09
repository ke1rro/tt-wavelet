#!/usr/bin/env python3
"""Compare two sweep_correctness.py result files case by case.

    diff_sweep.py BASELINE.jsonl[.gz] CANDIDATE.jsonl[.gz] [--ratio 4] [--limit 50]

A case regresses when it is missing from the candidate, when its status gets worse (pass -> fail,
error or hang; fail -> error or hang), or when both are numeric, the candidate is over tolerance
and its error is more than --ratio times the baseline's. Prints counts and a table of regressions
and improvements. Exits 1 when any case regresses.
"""

import argparse
import gzip
import json
import sys

RANK = {"pass": 0, "skip": 0, "fail": 1, "error": 2, "hang": 2}


def load(path):
    rows = {}
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            key = (r["dim"], r["wavelet"], r["mode"], json.dumps(r["size"]), r["direction"])
            rows[key + (json.dumps(r["batch"]),)] = r
    return rows


def fmt(r):
    if r is None:
        return "missing"
    e = r.get("error")
    return r["status"] + ("" if e is None else f" {e:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()
    base, cand = load(args.baseline), load(args.candidate)
    worse, better = [], []
    for key, b in sorted(base.items()):
        c = cand.get(key)
        if c is None:
            worse.append((key, b, c))
            continue
        rb, rc = RANK[b["status"]], RANK[c["status"]]
        if rc > rb:
            worse.append((key, b, c))
        elif rc < rb:
            better.append((key, b, c))
        elif (
            c["status"] == "fail"
            and b.get("error") is not None
            and c.get("error") is not None
            and c["error"] > args.ratio * b["error"]
        ):
            worse.append((key, b, c))
    extra = len(set(cand) - set(base))
    print(
        f"baseline {len(base)} cases, candidate {len(cand)} ({extra} not in baseline): "
        f"{len(worse)} regressed, {len(better)} improved"
    )
    for title, rows in (("Regressed", worse), ("Improved", better)):
        if not rows:
            continue
        print(f"\n{title}:\n\n| case | baseline | candidate | message |\n|---|---|---|---|")
        for key, b, c in rows[: args.limit]:
            case = " ".join(k for k in key if k != "null")
            message = (c or {}).get("message", "")[:120].replace("|", "/")
            print(f"| {case} | {fmt(b)} | {fmt(c)} | {message} |")
        if len(rows) > args.limit:
            print(f"| ... {len(rows) - args.limit} more | | | |")
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main())
