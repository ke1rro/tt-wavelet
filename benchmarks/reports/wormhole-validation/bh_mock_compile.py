#!/usr/bin/env python3
"""JIT-compile every ttwt kernel variant for Blackhole without a board, or compare two such builds.

    TT_METAL_MOCK_CLUSTER_DESC_PATH=<blackhole cluster yaml> TT_METAL_CACHE=DIR \
        bh_mock_compile.py compile
    bh_mock_compile.py compare OLD_DIR NEW_DIR

`compile` opens device 0 of a mock Blackhole cluster (for example
third_party/tt-metal/tt_metal/third_party/tt-cluster-descriptors/blackhole/
2xp150_disconnected_cluster_desc/2xp150_disconnected_cluster_desc.yaml) and runs 1D and 2D forward
and inverse for 8 boundary modes x haar, bior3.9 and coif17. Programs are built by the production
JIT for Blackhole but not executed. Run it once per revision, each time with the build of that
revision on PYTHONPATH and its own TT_METAL_CACHE.

`compare` pairs the kernel ELFs of two caches by path (kernel name and hash) and compares their
loaded images (objcopy -O binary), which ignores debug-info label numbering. Exit status: 0 all
identical, 1 some differ or are missing.
"""

import pathlib
import subprocess
import sys
import tempfile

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
WAVELETS = ["haar", "bior3.9", "coif17"]
OBJCOPY = (
    pathlib.Path(__file__).resolve().parents[3]
    / "third_party/tt-metal/runtime/sfpi/compiler/bin/riscv-tt-elf-objcopy"
)


def compile_all() -> int:
    import torch
    import ttnn
    import ttwt

    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0])
    assert str(device.arch()) == "Arch.BLACKHOLE", device.arch()
    errors = 0
    try:
        for mode in MODES:
            for wavelet in WAVELETS:
                try:
                    image = ttnn.from_torch(
                        torch.zeros(33, 35),
                        dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                    )
                    bands = ttwt.dwt_2d(image, wavelet, boundary_mode=mode)
                    ttwt.idwt_2d(*bands, wavelet, (33, 35), boundary_mode=mode)
                    signal = ttnn.from_torch(
                        torch.zeros(4001),
                        dtype=ttnn.float32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                    )
                    approximation, detail = ttwt.dwt(signal, wavelet, boundary_mode=mode)
                    ttwt.idwt(approximation, detail, wavelet, 4001, boundary_mode=mode)
                except Exception as error:  # report every failing variant, then fail
                    errors += 1
                    print(f"ERROR {mode} {wavelet}: {str(error).splitlines()[0]}")
    finally:
        ttnn.close_mesh_device(device)
    print(f"{len(MODES) * len(WAVELETS) - errors} mode/wavelet pairs compiled, {errors} errors")
    return 1 if errors else 0


def kernel_elfs(cache: pathlib.Path) -> dict[str, pathlib.Path]:
    return {
        str(path.relative_to(next(cache.glob("*/kernels")))): path
        for path in cache.glob("*/kernels/**/*.elf")
        if not path.name.endswith(".xip.elf")
    }


def image(path: pathlib.Path) -> bytes:
    with tempfile.NamedTemporaryFile() as out:
        subprocess.run([str(OBJCOPY), "-O", "binary", str(path), out.name], check=True)
        return pathlib.Path(out.name).read_bytes()


def compare(old: pathlib.Path, new: pathlib.Path) -> int:
    a, b = kernel_elfs(old), kernel_elfs(new)
    status = 0 if a.keys() == b.keys() else 1
    for missing in sorted(a.keys() ^ b.keys()):
        print(f"only in {'old' if missing in a else 'new'}: {missing}")
    counts: dict[str, list[int]] = {}
    for key in sorted(a.keys() & b.keys()):
        kernel = key.split("/")[0]
        same = image(a[key]) == image(b[key])
        counts.setdefault(kernel, [0, 0])[0 if same else 1] += 1
        if not same:
            status = 1
            print(f"differs: {key}")
    for kernel, (same, differ) in sorted(counts.items()):
        print(f"{kernel}: {same} identical, {differ} differ")
    return status


if __name__ == "__main__":
    if sys.argv[1:2] == ["compile"]:
        sys.exit(compile_all())
    if sys.argv[1:2] == ["compare"] and len(sys.argv) == 4:
        sys.exit(compare(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])))
    sys.exit(__doc__)
