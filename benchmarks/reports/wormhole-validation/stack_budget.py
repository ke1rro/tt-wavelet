#!/usr/bin/env python3
"""Static stack depth of the JIT-compiled lifting compute kernels against TRISC local memory.

    stack_budget.py [--cache DIR] [--since EPOCH] [--sfpi-bin DIR]

For every `lwt_compute` variant in the TT-Metal JIT cache (default ~/.cache/tt-metal-cache), and
each of its three TRISC ELFs (UNPACK, MATH, PACK):

- depth: the deepest call path from the kernel's `_start`, summing each function's frame (its
  first `addi sp,sp,-N`) over the `jal` call graph. It is a static upper bound over the paths in
  the code, not a measurement;
- budget: the firmware's initial sp minus the frame of firmware `main`, which calls the kernel,
  minus the kernel's `__stack_base`, where its globals end.

A depth over budget means the stack can run into the kernel's globals and, below them, the
firmware's CB interfaces. Wormhole TRISCs have 2 KB of local memory (Blackhole 4 KB), and UNPACK
and PACK keep 1 KB of it for the CB interfaces. --since EPOCH skips ELFs built earlier.
"""

import argparse
import functools
import glob
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser()
parser.add_argument("--cache", default=os.path.expanduser("~/.cache/tt-metal-cache"))
parser.add_argument("--since", type=float, default=0.0)
parser.add_argument("--sfpi-bin", default=str(ROOT / "third_party/tt-metal/runtime/sfpi/compiler/bin"))
args = parser.parse_args()
OBJDUMP = f"{args.sfpi_bin}/riscv-tt-elf-objdump"
NM = f"{args.sfpi_bin}/riscv-tt-elf-nm"


def functions(elf):
    """Map function name -> {frame, calls, sp_set}, sp_set being an absolute `addi sp,sp` target."""
    dis = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", elf], capture_output=True,
                         text=True, check=True).stdout
    funcs, cur = {}, None
    for line in dis.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^.][^>]*)>:$", line)
        if m:
            cur = funcs.setdefault(m.group(1), {"frame": 0, "calls": set(), "sp_set": None})
            continue
        if cur is None or re.match(r"^[0-9a-f]+ <\.", line):
            continue
        m = re.search(r"\baddi\s+sp,sp,(-\d+)", line)
        if m and cur["frame"] == 0:
            cur["frame"] = -int(m.group(1))
        m = re.search(r"\baddi\s+sp,sp,\d+ # ([0-9a-f]+)", line)
        if m and cur["sp_set"] is None:
            cur["sp_set"] = int(m.group(1), 16)
        m = re.search(r"\bjal\s+(?:ra,\s*)?[0-9a-f]+ <([^>+]+)>", line)
        if m:
            cur["calls"].add(m.group(1))
    return funcs


def depth(funcs, root):
    @functools.lru_cache(None)
    def walk(name):
        f = funcs.get(name)
        if f is None:
            return 0
        return f["frame"] + max([walk(c) for c in f["calls"] if c != name] or [0])

    return walk(root)


def symbol(elf, name):
    out = subprocess.run([NM, elf], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == name:
            return int(parts[0], 16)
    raise KeyError(f"{name} not in {elf}")


@functools.lru_cache(None)
def kernel_sp(cache_build_dir, trisc):
    fw = functions(f"{cache_build_dir}/firmware/trisc{trisc}/trisc{trisc}.elf")
    return fw["_start"]["sp_set"] - fw["main"]["frame"]


rows = []
for var in sorted(glob.glob(f"{args.cache}/*/kernels/lwt_compute/*/")):
    defines = pathlib.Path(var, "defines_generated.h")
    elfs = [f"{var}/trisc{i}/trisc{i}.elf" for i in range(3)]
    if not defines.exists() or not all(os.path.exists(e) for e in elfs):
        continue
    if os.path.getmtime(elfs[0]) < args.since:
        continue
    text = defines.read_text()
    m = re.search(r"schemes::(\w+)\s*$", text, re.M)
    name = f"{m.group(1) if m else '?'} {'2D' if 'LWT_PHASES 2' in text else '1D'}"
    build_dir = var.split("/kernels/")[0]
    per_trisc = []
    for i, elf in enumerate(elfs):
        per_trisc.append((depth(functions(elf), "_start"),
                          kernel_sp(build_dir, i) - symbol(elf, "__stack_base")))
    rows.append((name, per_trisc))

print(f"{len(rows)} lwt_compute variants")
for i, thread in enumerate(("UNPACK", "MATH", "PACK")):
    if not rows:
        break
    name, per = max(rows, key=lambda r: r[1][i][0] - r[1][i][1])
    used, budget = per[i]
    print(f"trisc{i} ({thread}): least headroom {budget - used} B, {name}: {used} B of {budget} B")
over = [(n, p) for n, p in rows if any(used > budget for used, budget in p)]
print(f"over budget: {len(over)}")
for name, per in over:
    print(f"  {name}: " + ", ".join(f"trisc{i} {u}/{b} B" for i, (u, b) in enumerate(per)))
raise SystemExit(1 if over else 0)
