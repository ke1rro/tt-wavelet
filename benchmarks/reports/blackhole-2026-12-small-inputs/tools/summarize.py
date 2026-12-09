#!/usr/bin/env python3
"""Summarise campaign runs: median host-wall and pipelined time per case, cores, verify status.

  summarize.py RUN_DIR [RUN_DIR ...]               one table per run
  summarize.py --ab BASE_DIR CAND_DIR [--csv OUT]  matched A/B (speedup = base / cand)

RUN_DIR may be a results root; every directory below it holding a metadata.json is merged.
"""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def run_dirs(root: Path):
    root = Path(root)
    if (root / "metadata.json").exists():
        return [root]
    return sorted(p.parent for p in root.rglob("metadata.json"))


def load(root):
    rows = defaultdict(list)
    meta = {}
    verify = {}
    for run in run_dirs(root):
        for path in run.rglob("wall_raw.csv"):
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    if row["status"] != "ok":
                        continue
                    key = (
                        row["dimension"],
                        row["direction"],
                        row["wavelet"],
                        int(row["logical_width"]),
                        int(row["logical_height"]),
                    )
                    rows[key].append(row)
        vpath = run / "verification.csv"
        if vpath.exists():
            with vpath.open() as stream:
                for row in csv.DictReader(stream):
                    width = int(row["logical_width"])
                    key = (row["dimension"], row["direction"], row["wavelet"], width)
                    verify[key] = row["status"]
    out = {}
    for key, values in rows.items():
        host = statistics.median(float(r["host_wall_ns"]) for r in values) / 1e3
        piped = [float(r["pipelined_ns"]) for r in values if r["pipelined_ns"]]
        out[key] = {
            "host_us": host,
            "pipe_us": statistics.median(piped) / 1e3 if piped else math.nan,
            "cores": int(values[0]["tensix_cores"] or 0),
            "batch": values[0]["batch_size"],
            "verify": verify.get(key[:4], "-"),
            "n": len(values),
        }
    return out


def order(key):
    dim, direction, wavelet, width, height = key
    return (
        dim,
        direction,
        (
            ["haar", "bior3.9", "coif5", "coif17"].index(wavelet)
            if wavelet in ("haar", "bior3.9", "coif5", "coif17")
            else 9
        ),
        wavelet,
        width,
    )


def size_label(key):
    return f"{key[3]}" if key[0] == "1d" else f"{key[4]}x{key[3]}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--ab", nargs=2)
    parser.add_argument("--csv")
    parser.add_argument("--labels", nargs=2, default=["base", "cand"])
    args = parser.parse_args()
    if args.ab:
        base, cand = (load(Path(p)) for p in args.ab)
        lb, lc = args.labels
        print(
            f"| Op | Scheme | Size | {lb} cores | {lc} cores | {lb} host µs | {lc} host µs | "
            f"host × | {lb} pipelined µs | {lc} pipelined µs | pipelined × | verify {lb}/{lc} |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        records = []
        ratios = defaultdict(list)
        for key in sorted(set(base) & set(cand), key=order):
            b, c = base[key], cand[key]
            hs = b["host_us"] / c["host_us"]
            ps = b["pipe_us"] / c["pipe_us"]
            ratios[(key[0], key[1])].append((hs, ps))
            print(
                f"| {key[0]} {key[1]} | {key[2]} | {size_label(key)} | {b['cores']} | "
                f"{c['cores']} | {b['host_us']:.1f} | {c['host_us']:.1f} | {hs:.2f} | "
                f"{b['pipe_us']:.1f} | {c['pipe_us']:.1f} | {ps:.2f} | "
                f"{b['verify']}/{c['verify']} |"
            )
            records.append(
                [
                    *key,
                    b["cores"],
                    c["cores"],
                    b["host_us"],
                    c["host_us"],
                    hs,
                    b["pipe_us"],
                    c["pipe_us"],
                    ps,
                    b["verify"],
                    c["verify"],
                ]
            )
        print()
        print("| Op | cases | geomean host × | geomean pipelined × | min–max pipelined × |")
        print("|---|---:|---:|---:|---:|")
        for op, values in sorted(ratios.items()):
            gh = math.exp(statistics.fmean(math.log(h) for h, _ in values))
            gp = math.exp(statistics.fmean(math.log(p) for _, p in values))
            print(
                f"| {op[0]} {op[1]} | {len(values)} | {gh:.2f} | {gp:.2f} | "
                f"{min(p for _, p in values):.2f}–{max(p for _, p in values):.2f} |"
            )
        missing = sorted(set(base) ^ set(cand), key=order)
        if missing:
            print(
                f"\nunmatched cases: {len(missing)}: "
                + ", ".join(f"{k[0]}-{k[1]}-{k[2]}-{size_label(k)}" for k in missing[:20])
            )
        if args.csv:
            with open(args.csv, "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "dimension",
                        "direction",
                        "wavelet",
                        "width",
                        "height",
                        "base_cores",
                        "cand_cores",
                        "base_host_us",
                        "cand_host_us",
                        "host_speedup",
                        "base_pipelined_us",
                        "cand_pipelined_us",
                        "pipelined_speedup",
                        "base_verify",
                        "cand_verify",
                    ]
                )
                writer.writerows(records)
        return
    for run in args.runs:
        data = load(Path(run))
        print(f"## {run}")
        print("| Op | Scheme | Size | cores | host µs | pipelined µs | batch | verify |")
        print("|---|---|---:|---:|---:|---:|---:|---|")
        for key in sorted(data, key=order):
            v = data[key]
            print(
                f"| {key[0]} {key[1]} | {key[2]} | {size_label(key)} | {v['cores']} | "
                f"{v['host_us']:.1f} | {v['pipe_us']:.1f} | {v['batch']} | {v['verify']} |"
            )


if __name__ == "__main__":
    main()
