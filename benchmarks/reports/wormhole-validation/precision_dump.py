#!/usr/bin/env python3
"""Run one all-schemes precision test and list every scheme over its allowance.

    precision_dump.py 1d|2d MODE OUT.json [--device-id N]

Calls tests/python/test_wavelet_all_schemes.py's test function for that dimension and boundary
mode with its assertion replaced, so every result is kept instead of only the worst. Writes all
results to OUT.json and prints the schemes over allowance. Compare two machines or builds by
running it on each.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "tests" / "python"))

import ttnn  # noqa: E402
import test_wavelet_all_schemes as suite  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("dim", choices=["1d", "2d"])
parser.add_argument("mode", choices=suite.BOUNDARY_MODES)
parser.add_argument("out")
parser.add_argument("--device-id", type=int, default=0)
args = parser.parse_args()

captured = []
suite.assert_precision_results = captured.extend
test = getattr(suite, f"test_all_discrete_schemes_forward_inverse_precision_{args.dim}")
device = ttnn.open_mesh_device(
    mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[args.device_id]
)
device.enable_program_cache()
try:
    test(device, args.mode)
finally:
    ttnn.close_mesh_device(device)
rows = [
    {
        "wavelet": r.wavelet,
        "operation": r.operation,
        "output": r.output_name,
        "precision_class": r.precision_class,
        "tt_fp32_error": r.tt_fp32_error,
        "normalized_excess": r.normalized_excess,
        "allowed": r.allowed_tolerance,
    }
    for r in captured
]
with open(args.out, "w") as f:
    json.dump(rows, f, indent=0)
over = [r for r in rows if r["normalized_excess"] > r["allowed"]]
print(f"{len(rows)} results, {len(over)} over allowance")
for r in sorted(over, key=lambda r: -r["normalized_excess"]):
    print(
        f"  {r['wavelet']:10s} {r['operation']} {r['output']}: excess "
        f"{r['normalized_excess']:.2e} allowed {r['allowed']:.2e}"
    )
