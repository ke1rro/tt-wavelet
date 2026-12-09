#!/usr/bin/env python3
"""Correctness sweep for ttwt against PyWavelets (FP64 reference).

Runs the same case list on any build or architecture so results can be diffed (diff_sweep.py).
One JSON line per case: status pass | fail | error | skip | hang, worst normalised error (null when
non-finite or mismatched), message. Exits 1 when any case fails, errors or hangs.

Suites: all (default; shapes, lengths, batching, L1, eight modes for three schemes), 1d, 2d, and
schemes (every PyWavelets discrete scheme x eight modes, 1D and 2D, sizes that reach multi-core and
multi-chunk plans). --resume appends to --out, skipping recorded cases; a case that was running when
the previous process died (device hang, timeout) is recorded as hang and skipped.

Error metric (same rule as the benchmark harness): max |tt - ref| / max(1, max |ref|) per output,
tolerance 1e-5 (1D) / 2e-5 (2D) plus 8 FP32 eps. Inverse cases feed PyWavelets FP64 coefficients
(cast to FP32) and compare with the PyWavelets FP64 reconstruction (truncated to the original
length).
"""

import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import pywt
import torch

import ttnn
import ttwt

MODES = [
    "zero",
    "constant",
    "symmetric",
    "reflect",
    "periodic",
    "smooth",
    "antisymmetric",
    "antireflect",
]
EPS = float(np.finfo(np.float32).eps)
TOL = {"1d": 1e-5 + 8 * EPS, "2d": 2e-5 + 8 * EPS}


class RefError(Exception):
    pass


def ref(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as exc:  # noqa: BLE001
        raise RefError(str(exc)) from exc


def signal(shape, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.standard_normal(shape).astype(np.float32)


def err(actual, reference):
    reference = np.asarray(reference, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if actual.shape != reference.shape:
        return float("inf"), f"shape {actual.shape} != {reference.shape}"
    if not np.all(np.isfinite(actual)):
        return float("inf"), "nonfinite"
    scale = max(1.0, float(np.max(np.abs(reference))) if reference.size else 1.0)
    return float(np.max(np.abs(actual - reference))) / scale if reference.size else 0.0, ""


def dev1d(device, values):
    return ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(values)),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def dev2d(device, values, memory_config=None):
    return ttnn.from_torch(
        torch.from_numpy(np.ascontiguousarray(values)),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )


def host1d(tensor, batch, length):
    value = ttnn.to_torch(tensor).numpy()
    if batch is None:
        return value.reshape(-1)[:length]
    return value.reshape(batch, -1)[:, :length]


def case_1d(device, wavelet, mode, length, direction, batch):
    shape = (length,) if batch is None else (batch, 1, 1, length)
    x = signal(shape, 2026 + length)
    x2 = x.reshape(-1, length)
    refs = [ref(pywt.dwt, row.astype(np.float64), wavelet, mode=mode) for row in x2]
    n = len(refs[0][0])
    if direction == "forward":
        a, d = ttwt.dwt(dev1d(device, x), wavelet, boundary_mode=mode)
        got = [host1d(a, batch, n), host1d(d, batch, n)]
        want = [np.stack([r[0] for r in refs]), np.stack([r[1] for r in refs])]
        if batch is None:
            want = [w[0] for w in want]
    else:
        ca = np.stack([r[0] for r in refs]).astype(np.float32)
        cd = np.stack([r[1] for r in refs]).astype(np.float32)
        if batch is None:
            ca, cd = ca[0], cd[0]
        else:
            ca, cd = ca.reshape(batch, 1, 1, n), cd.reshape(batch, 1, 1, n)
        y = ttwt.idwt(dev1d(device, ca), dev1d(device, cd), wavelet, length, boundary_mode=mode)
        rec = np.stack([pywt.idwt(r[0], r[1], wavelet, mode=mode)[:length] for r in refs])
        got = [host1d(y, batch, length)]
        want = [rec[0] if batch is None else rec]
    return got, want


def case_2d(device, wavelet, mode, shape, direction, batch, l1=False):
    full = shape if batch is None else (batch, 1) + tuple(shape)
    x = signal(full, 4052 + shape[0] * 7 + shape[1])
    x3 = x.reshape(-1, *shape)
    refs = [ref(pywt.dwt2, img.astype(np.float64), wavelet, mode=mode) for img in x3]
    # ttwt band order: LL, LH, HL, HH = cA, cV, cH, cD in PyWavelets terms.
    order = lambda r: [r[0], r[1][1], r[1][0], r[1][2]]
    mc = ttnn.L1_MEMORY_CONFIG if l1 else None
    if direction == "forward":
        bands = ttwt.dwt_2d(dev2d(device, x, mc), wavelet, boundary_mode=mode)
        got = [ttnn.to_torch(b).numpy() for b in bands]
        want = [np.stack([order(r)[k] for r in refs]) for k in range(4)]
        if batch is None:
            want = [w[0] for w in want]
        else:
            want = [w.reshape(batch, 1, *w.shape[1:]) for w in want]
    else:
        planes = [np.stack([order(r)[k] for r in refs]).astype(np.float32) for k in range(4)]
        if batch is None:
            planes = [p[0] for p in planes]
        else:
            planes = [p.reshape(batch, 1, *p.shape[1:]) for p in planes]
        y = ttwt.idwt_2d(
            *[dev2d(device, p, mc) for p in planes], wavelet, tuple(shape), boundary_mode=mode
        )
        rec = np.stack([pywt.idwt2(r, wavelet, mode=mode)[: shape[0], : shape[1]] for r in refs])
        got = [ttnn.to_torch(y).numpy()]
        want = [rec[0] if batch is None else rec.reshape(batch, 1, *shape)]
    return got, want


SCHEME_LENGTHS = (257, 65537, 1000003)
SCHEME_SHAPES = ((33, 35), (130, 97), (515, 517))


def scheme_cases():
    for w in pywt.wavelist(kind="discrete"):
        for m in MODES:
            for n in SCHEME_LENGTHS:
                for d in ("forward", "inverse"):
                    yield ("1d", w, m, n, d, None)
            for shape in SCHEME_SHAPES:
                for d in ("forward", "inverse"):
                    yield ("2d", w, m, shape, d, None)


def case_key(dim, w, m, size, d, b):
    return json.dumps([dim, w, m, list(size) if isinstance(size, tuple) else size, d, b])


def cases(suite):
    if suite == "schemes":
        yield from scheme_cases()
        return
    s1 = [
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        100,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        1000,
        1023,
        1024,
        1025,
        2047,
        4097,
        8191,
        16385,
        65537,
        100003,
    ]
    schemes_sym = ["db1", "db2", "bior3.9", "coif5", "coif17", "sym4", "db38"]
    if suite in ("all", "1d"):
        for w in schemes_sym:
            for n in s1:
                for d in ("forward", "inverse"):
                    yield ("1d", w, "symmetric", n, d, None)
        for w in ["db1", "bior3.9", "coif17"]:
            for m in MODES:
                if m == "symmetric":
                    continue
                for n in [1, 2, 3, 5, 8, 17, 33, 64, 100, 257, 1000, 4097]:
                    if n == 1 and m in ("reflect", "antireflect"):
                        continue
                    for d in ("forward", "inverse"):
                        yield ("1d", w, m, n, d, None)
        for w in ["db2", "coif17"]:
            for b in (2, 3, 7):
                for n in (5, 33, 1000, 8193):
                    for d in ("forward", "inverse"):
                        yield ("1d", w, "symmetric", n, d, b)
    if suite in ("all", "2d"):
        shapes = [
            (1, 1),
            (2, 2),
            (3, 5),
            (5, 3),
            (8, 8),
            (16, 16),
            (17, 31),
            (31, 17),
            (32, 32),
            (33, 33),
            (32, 64),
            (64, 32),
            (1, 64),
            (64, 1),
            (2, 100),
            (100, 2),
            (97, 333),
            (333, 97),
            (64, 1000),
            (1000, 64),
            (128, 128),
            (257, 259),
            (512, 512),
            (1024, 1024),
        ]
        for w in ["db1", "db2", "bior3.9", "coif5", "coif17"]:
            for shape in shapes:
                for d in ("forward", "inverse"):
                    yield ("2d", w, "symmetric", shape, d, None)
        for w in ["db1", "bior3.9", "coif17"]:
            for m in MODES:
                if m == "symmetric":
                    continue
                for shape in [(3, 5), (35, 37), (64, 64), (97, 33)]:
                    for d in ("forward", "inverse"):
                        yield ("2d", w, m, shape, d, None)
        for w in ["db2", "coif17"]:
            for b in (2, 3):
                for shape in [(5, 7), (33, 35), (97, 333)]:
                    for d in ("forward", "inverse"):
                        yield ("2d", w, "symmetric", shape, d, b)
        for w in ["bior1.3", "coif17"]:
            for shape in [(64, 64), (257, 259)]:
                for d in ("forward", "inverse"):
                    yield ("2d-l1", w, "antireflect", shape, d, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all", choices=["all", "1d", "2d", "schemes"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--wavelets", default="", help="comma list filter")
    parser.add_argument("--modes", default="", help="comma list filter")
    parser.add_argument("--dims", default="", help="comma list filter (1d,2d,2d-l1)")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="append to --out, skip done cases")
    args = parser.parse_args()
    keep = {
        k: set(filter(None, getattr(args, k).split(","))) for k in ("wavelets", "modes", "dims")
    }
    done = set()
    current = args.out + ".current"
    if args.resume and os.path.exists(args.out):
        with open(args.out) as previous:
            for line in previous:
                r = json.loads(line)
                done.add(
                    case_key(
                        r["dim"], r["wavelet"], r["mode"], r["size"], r["direction"], r["batch"]
                    )
                )
    hung = None
    if args.resume and os.path.exists(current):
        with open(current) as marker:
            hung = marker.read().strip()
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[args.device_id]
    )
    device.enable_program_cache()
    counts = {"pass": 0, "fail": 0, "error": 0, "skip": 0, "hang": 0}
    with open(args.out, "a" if args.resume else "w") as out:
        for dim, w, m, size, d, b in cases(args.suite):
            if (
                (keep["wavelets"] and w not in keep["wavelets"])
                or (keep["modes"] and m not in keep["modes"])
                or (keep["dims"] and dim not in keep["dims"])
            ):
                continue
            key = case_key(dim, w, m, size, d, b)
            if key in done:
                continue
            record = {
                "label": args.label,
                "dim": dim,
                "wavelet": w,
                "mode": m,
                "size": list(size) if isinstance(size, tuple) else size,
                "direction": d,
                "batch": b,
            }
            if key == hung:
                record.update(status="hang", message="process died while running this case")
                counts["hang"] += 1
                out.write(json.dumps(record) + "\n")
                out.flush()
                continue
            with open(current, "w") as marker:
                marker.write(key)
            start = time.time()
            try:
                if dim == "1d":
                    got, want = case_1d(device, w, m, size, d, b)
                else:
                    got, want = case_2d(device, w, m, size, d, b, l1=dim == "2d-l1")
                worst, note = 0.0, ""
                for g, r in zip(got, want):
                    e, n = err(g, r)
                    if e > worst:
                        worst, note = e, n
                tol = TOL["1d" if dim == "1d" else "2d"]
                record.update(
                    status="pass" if worst <= tol else "fail",
                    error=worst if math.isfinite(worst) else None,
                    tol=tol,
                    message=note,
                )
            except RefError as exc:
                record.update(status="skip", message=f"reference: {exc}"[:300])
            except Exception as exc:  # noqa: BLE001 - record every failure mode
                message = str(exc).strip().splitlines()
                key = [line for line in message if "TT_FATAL" in line or "TT_THROW" in line]
                info = [line for line in message if line.startswith("info:")]
                record.update(
                    status="error",
                    message=(
                        (key + info[:2] + message[:1])[0][:300] if message else type(exc).__name__
                    ),
                    detail=" | ".join(info[:3])[:500],
                )
            record["seconds"] = round(time.time() - start, 3)
            counts[record["status"]] += 1
            out.write(json.dumps(record) + "\n")
            out.flush()
    ttnn.close_mesh_device(device)
    if os.path.exists(current):
        os.remove(current)
    print(json.dumps(counts))
    return 1 if counts["fail"] or counts["error"] or counts["hang"] else 0


if __name__ == "__main__":
    sys.exit(main())
