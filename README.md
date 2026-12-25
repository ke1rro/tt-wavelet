# TT-Wavelet

TT-Wavelet provides single-level forward and inverse discrete wavelet transforms (DWT and IDWT) for
1D and 2D TTNN tensors on Tenstorrent Wormhole and Blackhole accelerators. The Python package `ttwt`
implements the lifting wavelet transform (LWT) in FP32 using the SFPU.

## Features

- A common API for all 106 discrete [PyWavelets](https://github.com/PyWavelets/pywt) schemes.
- Eight boundary modes with `symmetric` as the default. The others are `zero`, `constant`,
  `reflect`, `periodic`, `smooth`, `antisymmetric` and `antireflect`. PyWavelets' `periodization` is
  unsupported. Both reflection modes `reflect` and `antireflect` require at least two samples on
  each transformed axis.
- TTNN inputs in interleaved DRAM or L1, interleaved DRAM outputs and optional preallocated buffers.
- Package-local JIT sources and generated wavelet headers.

## Requirements

- Ubuntu 22.04 LTS, x86_64, CPython 3.10.
- `ttnn==0.79.0`.
- **SFPI 7.78.0 [935]**, available from the
  [official compiler release](https://github.com/tenstorrent/sfpi/releases/tag/7.78.0).

The official TTNN pip wheel does not bundle SFPI. A matching compiler installation must be available
to TTNN at runtime, under `ttnn/runtime/sfpi` or `/opt/tenstorrent/sfpi`. TT-Wavelet does not
download or bundle it.

## Installation

### PyPI

```bash
pip install tt-wavelet
```

The package declares `ttnn==0.79.0` as a dependency. Pip installs that runtime provider. Driver,
firmware, and SFPI provisioning remain separate prerequisites.

### Development

The SUBMODULE build uses the pinned TT-Metal / TTNN v0.79.0 source baseline. Linux build
prerequisites include clang-20, the GCC 12 C++ development toolchain, Ninja, pkg-config, and the
`libhwloc-dev`, `libnuma-dev`, and `libcapstone-dev` packages.

```bash
git clone --recurse-submodules https://github.com/ke1rro/tt-wavelet.git
cd tt-wavelet
```

Build and install a local wheel:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install build wheel cmake==4.2.3

CC=clang-20 \
CXX=clang++-20 \
CMAKE_BUILD_PARALLEL_LEVEL=2 \
python -m build --wheel \
  -Ccmake.define.TT_WAVELET_TT_METAL_MODE=SUBMODULE \
  -Cbuild-dir=build

python -m pip install dist/*.whl
```

For the host planner tests, add `-Ccmake.define.TT_WAVELET_BUILD_PLANNER_TESTS=ON` to the wheel
build, then run the following commands.

```bash
cmake --build build --target ttwt_planner_tests
ctest --test-dir build -R '^ttwt_planner$' --output-on-failure
```

## Quick start

The example also requires PyTorch. The 1D API returns page-padded tensors. Use `dwt_coeff_len` to
read valid coefficients and the original signal length to read the reconstruction. Pass the TTNN
coefficient tensors directly to `idwt`.

```python
import torch
import ttnn
import ttwt

device = ttnn.open_mesh_device(
    mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0]
)
try:
    signal = torch.arange(64, dtype=torch.float32)
    x = ttnn.from_torch(
        signal, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    cA, cD = ttwt.dwt(x, "db4")
    coeff_len = ttwt.dwt_coeff_len(signal.numel(), "db4")
    approximation = ttnn.to_torch(cA).flatten()[:coeff_len]
    detail = ttnn.to_torch(cD).flatten()[:coeff_len]
    reconstructed = ttwt.idwt(cA, cD, "db4", original_length=signal.numel())
    result = ttnn.to_torch(reconstructed).flatten()[: signal.numel()]

    # 2D inputs use tile layout. The inverse takes the original logical shape.
    image = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
    x2d = ttnn.from_torch(
        image, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    ll, lh, hl, hh = ttwt.dwt_2d(x2d, "db4")
    reconstructed = ttwt.idwt_2d(ll, lh, hl, hh, "db4", output_shape=image.shape)
finally:
    ttnn.close_mesh_device(device)
```

## API

- `ttwt.dwt_coeff_len(input_length, wavelet)` returns the valid length of each 1D band.
- `ttwt.dwt(input, wavelet, *, input_length=None)` returns approximation and detail.
- `ttwt.idwt(approximation, detail, wavelet, original_length)` reconstructs a signal.
- `ttwt.dwt_2d(input, wavelet)` returns `(LL, LH, HL, HH)` in PyWavelets order `(cA, cV, cH, cD)`.
- `ttwt.idwt_2d(ll, lh, hl, hh, wavelet, output_shape)` takes the original height and width.

All transforms accept `boundary_mode` and `memory_config` keyword arguments. Use `output_tensors`
for forward transforms and `output_tensor` for inverse transforms. Buffers must match the inferred
specifications and must not alias one another or the inputs.

Use row-major FP32 for 1D signals. Flat inputs have shape `[W]` or `[B,1,1,W]`. For long signals use
pages of shape `[S,P]` or `[B,1,S,P]`, with `P` a multiple of 32 up to 8192. The benchmarks use 256.
Supply `input_length` when the last page contains padding. A single batched page defaults to flat
unless a shorter length is given. Single-page batched coefficients with fewer than 32 padding values
also default to flat. Flat inputs produce 32-element output pages. Use 32 × 32 tile layout for 2D
inputs of shape `[H,W]` or `[B,1,H,W]`.

## Hardware support

TT-Wavelet targets Wormhole B0 and Blackhole. The following measurements use Blackhole P150. Very
wide 2D rows can exceed the available L1 budget.

### Lifting factorization

[Andrii Kryvyi and Nikita Lenyk](https://github.com/draklowell/lifting-factorization) report
polyphase L2 residuals for rational (Q) and FP64 arithmetic. The FP32 column uses TT-Wavelet’s
generated coefficients and FP32 arithmetic, with the final L2 norm computed in FP64 against
PyWavelets analysis filters.

Green < 1e−14 · Yellow 1e−14 to < 1e−7 · Red ≥ 1e−7

| Wavelet | $`\mathbb{Q}`$                       | FP64                                 | FP32                                 | Wavelet | $`\mathbb{Q}`$                       | FP64                                 | FP32                                 | Wavelet | $`\mathbb{Q}`$                       | FP64                                 | FP32                                 |
| ------- | ------------------------------------ | ------------------------------------ | ------------------------------------ | ------- | ------------------------------------ | ------------------------------------ | ------------------------------------ | ------- | ------------------------------------ | ------------------------------------ | ------------------------------------ |
| bior1.1 | $`{\color{green} \text{5.75e-17}}`$  | $`{\color{green} \text{7.05e-17}}`$  | $`{\color{yellow} \text{2.42e-08}}`$ | bior1.3 | $`{\color{green} \text{5.80e-17}}`$  | $`{\color{green} \text{7.05e-17}}`$  | $`{\color{yellow} \text{2.44e-08}}`$ | bior1.5 | $`{\color{green} \text{5.84e-17}}`$  | $`{\color{green} \text{7.48e-17}}`$  | $`{\color{yellow} \text{2.50e-08}}`$ |
| bior2.2 | $`{\color{green} \text{3.50e-17}}`$  | $`{\color{green} \text{4.98e-17}}`$  | $`{\color{yellow} \text{5.11e-08}}`$ | bior2.4 | $`{\color{green} \text{4.28e-17}}`$  | $`{\color{green} \text{1.29e-16}}`$  | $`{\color{yellow} \text{1.81e-08}}`$ | bior2.6 | $`{\color{green} \text{1.20e-16}}`$  | $`{\color{green} \text{2.15e-16}}`$  | $`{\color{yellow} \text{3.54e-08}}`$ |
| bior2.8 | $`{\color{green} \text{1.13e-16}}`$  | $`{\color{green} \text{1.72e-16}}`$  | $`{\color{yellow} \text{3.13e-08}}`$ | bior3.1 | $`{\color{green} \text{9.97e-17}}`$  | $`{\color{green} \text{2.26e-16}}`$  | $`{\color{yellow} \text{7.64e-08}}`$ | bior3.3 | $`{\color{green} \text{8.47e-17}}`$  | $`{\color{green} \text{1.75e-16}}`$  | $`{\color{yellow} \text{9.61e-08}}`$ |
| bior3.5 | $`{\color{green} \text{2.20e-16}}`$  | $`{\color{green} \text{1.31e-16}}`$  | $`{\color{red} \text{1.06e-07}}`$    | bior3.7 | $`{\color{green} \text{1.91e-16}}`$  | $`{\color{green} \text{1.44e-16}}`$  | $`{\color{yellow} \text{5.83e-08}}`$ | bior3.9 | $`{\color{green} \text{2.48e-16}}`$  | $`{\color{green} \text{2.58e-16}}`$  | $`{\color{yellow} \text{5.88e-08}}`$ |
| bior4.4 | $`{\color{yellow} \text{1.07e-11}}`$ | $`{\color{yellow} \text{1.07e-11}}`$ | $`{\color{red} \text{1.50e-07}}`$    | bior5.5 | $`{\color{yellow} \text{1.01e-11}}`$ | $`{\color{yellow} \text{1.01e-11}}`$ | $`{\color{red} \text{3.46e-07}}`$    | bior6.8 | $`{\color{yellow} \text{7.63e-13}}`$ | $`{\color{yellow} \text{7.63e-13}}`$ | $`{\color{red} \text{1.57e-07}}`$    |
| coif1   | $`{\color{green} \text{1.15e-16}}`$  | $`{\color{green} \text{1.85e-16}}`$  | $`{\color{yellow} \text{6.97e-08}}`$ | coif10  | $`{\color{green} \text{8.46e-17}}`$  | $`{\color{green} \text{4.88e-16}}`$  | $`{\color{red} \text{3.55e-07}}`$    | coif11  | $`{\color{green} \text{1.60e-16}}`$  | $`{\color{green} \text{6.28e-16}}`$  | $`{\color{red} \text{2.75e-07}}`$    |
| coif12  | $`{\color{green} \text{1.50e-16}}`$  | $`{\color{green} \text{5.90e-16}}`$  | $`{\color{red} \text{4.93e-07}}`$    | coif13  | $`{\color{green} \text{1.19e-16}}`$  | $`{\color{green} \text{1.91e-15}}`$  | $`{\color{red} \text{7.75e-07}}`$    | coif14  | $`{\color{green} \text{1.57e-16}}`$  | $`{\color{green} \text{8.63e-16}}`$  | $`{\color{red} \text{4.17e-07}}`$    |
| coif15  | $`{\color{green} \text{1.38e-16}}`$  | $`{\color{green} \text{1.68e-15}}`$  | $`{\color{red} \text{1.41e-06}}`$    | coif16  | $`{\color{green} \text{2.74e-16}}`$  | $`{\color{green} \text{8.38e-16}}`$  | $`{\color{red} \text{3.83e-07}}`$    | coif17  | $`{\color{green} \text{7.37e-17}}`$  | $`{\color{green} \text{3.16e-15}}`$  | $`{\color{red} \text{2.25e-06}}`$    |
| coif2   | $`{\color{green} \text{8.59e-17}}`$  | $`{\color{green} \text{2.65e-16}}`$  | $`{\color{red} \text{1.41e-07}}`$    | coif3   | $`{\color{green} \text{1.19e-16}}`$  | $`{\color{green} \text{2.32e-16}}`$  | $`{\color{yellow} \text{8.36e-08}}`$ | coif4   | $`{\color{green} \text{9.53e-17}}`$  | $`{\color{green} \text{1.80e-16}}`$  | $`{\color{red} \text{1.67e-07}}`$    |
| coif5   | $`{\color{green} \text{6.23e-17}}`$  | $`{\color{green} \text{2.97e-16}}`$  | $`{\color{red} \text{1.48e-07}}`$    | coif6   | $`{\color{green} \text{1.65e-16}}`$  | $`{\color{green} \text{4.26e-16}}`$  | $`{\color{red} \text{1.35e-07}}`$    | coif7   | $`{\color{green} \text{1.53e-16}}`$  | $`{\color{green} \text{4.16e-16}}`$  | $`{\color{red} \text{1.75e-07}}`$    |
| coif8   | $`{\color{green} \text{1.37e-16}}`$  | $`{\color{green} \text{3.01e-16}}`$  | $`{\color{red} \text{2.20e-07}}`$    | coif9   | $`{\color{green} \text{6.40e-17}}`$  | $`{\color{green} \text{8.77e-16}}`$  | $`{\color{red} \text{3.31e-07}}`$    | db1     | $`{\color{green} \text{5.75e-17}}`$  | $`{\color{green} \text{7.05e-17}}`$  | $`{\color{yellow} \text{2.42e-08}}`$ |
| db10    | $`{\color{green} \text{1.32e-16}}`$  | $`{\color{green} \text{2.24e-16}}`$  | $`{\color{red} \text{1.15e-07}}`$    | db11    | $`{\color{green} \text{1.43e-16}}`$  | $`{\color{green} \text{2.08e-16}}`$  | $`{\color{red} \text{1.29e-07}}`$    | db12    | $`{\color{green} \text{1.19e-16}}`$  | $`{\color{green} \text{2.81e-16}}`$  | $`{\color{red} \text{1.31e-07}}`$    |
| db13    | $`{\color{green} \text{1.38e-16}}`$  | $`{\color{green} \text{2.33e-16}}`$  | $`{\color{red} \text{1.18e-07}}`$    | db14    | $`{\color{green} \text{7.35e-17}}`$  | $`{\color{green} \text{3.87e-16}}`$  | $`{\color{red} \text{1.24e-07}}`$    | db15    | $`{\color{green} \text{2.71e-17}}`$  | $`{\color{green} \text{3.25e-16}}`$  | $`{\color{yellow} \text{9.26e-08}}`$ |
| db16    | $`{\color{green} \text{5.38e-17}}`$  | $`{\color{green} \text{3.31e-16}}`$  | $`{\color{red} \text{1.52e-07}}`$    | db17    | $`{\color{green} \text{1.57e-16}}`$  | $`{\color{green} \text{3.53e-16}}`$  | $`{\color{red} \text{1.56e-07}}`$    | db18    | $`{\color{green} \text{1.40e-16}}`$  | $`{\color{green} \text{3.03e-16}}`$  | $`{\color{red} \text{1.12e-07}}`$    |
| db19    | $`{\color{green} \text{9.13e-17}}`$  | $`{\color{green} \text{3.65e-16}}`$  | $`{\color{red} \text{1.35e-07}}`$    | db2     | $`{\color{green} \text{1.37e-16}}`$  | $`{\color{green} \text{7.51e-17}}`$  | $`{\color{yellow} \text{6.46e-08}}`$ | db20    | $`{\color{green} \text{7.82e-17}}`$  | $`{\color{green} \text{3.17e-16}}`$  | $`{\color{red} \text{1.85e-07}}`$    |
| db21    | $`{\color{green} \text{4.58e-17}}`$  | $`{\color{green} \text{2.60e-16}}`$  | $`{\color{red} \text{1.59e-07}}`$    | db22    | $`{\color{green} \text{1.07e-16}}`$  | $`{\color{green} \text{5.26e-16}}`$  | $`{\color{red} \text{1.06e-07}}`$    | db23    | $`{\color{green} \text{1.43e-16}}`$  | $`{\color{green} \text{3.57e-16}}`$  | $`{\color{red} \text{1.83e-07}}`$    |
| db24    | $`{\color{green} \text{9.61e-17}}`$  | $`{\color{green} \text{3.53e-16}}`$  | $`{\color{red} \text{1.84e-07}}`$    | db25    | $`{\color{green} \text{9.28e-17}}`$  | $`{\color{green} \text{4.63e-16}}`$  | $`{\color{red} \text{2.06e-07}}`$    | db26    | $`{\color{green} \text{6.42e-17}}`$  | $`{\color{green} \text{4.12e-16}}`$  | $`{\color{red} \text{1.71e-07}}`$    |
| db27    | $`{\color{green} \text{9.60e-17}}`$  | $`{\color{green} \text{3.66e-16}}`$  | $`{\color{red} \text{2.03e-07}}`$    | db28    | $`{\color{green} \text{6.73e-17}}`$  | $`{\color{green} \text{3.33e-16}}`$  | $`{\color{red} \text{2.55e-07}}`$    | db29    | $`{\color{green} \text{8.05e-17}}`$  | $`{\color{green} \text{1.17e-15}}`$  | $`{\color{red} \text{4.01e-07}}`$    |
| db3     | $`{\color{green} \text{1.24e-16}}`$  | $`{\color{green} \text{1.78e-16}}`$  | $`{\color{red} \text{1.21e-07}}`$    | db30    | $`{\color{green} \text{8.94e-17}}`$  | $`{\color{green} \text{1.60e-15}}`$  | $`{\color{red} \text{9.77e-07}}`$    | db31    | $`{\color{green} \text{9.25e-17}}`$  | $`{\color{green} \text{6.72e-16}}`$  | $`{\color{red} \text{3.62e-07}}`$    |
| db32    | $`{\color{green} \text{1.04e-16}}`$  | $`{\color{green} \text{3.54e-16}}`$  | $`{\color{red} \text{2.07e-07}}`$    | db33    | $`{\color{green} \text{8.86e-17}}`$  | $`{\color{green} \text{3.14e-16}}`$  | $`{\color{red} \text{2.14e-07}}`$    | db34    | $`{\color{green} \text{1.07e-16}}`$  | $`{\color{green} \text{5.87e-16}}`$  | $`{\color{red} \text{4.58e-07}}`$    |
| db35    | $`{\color{green} \text{1.01e-16}}`$  | $`{\color{green} \text{5.09e-16}}`$  | $`{\color{red} \text{2.44e-07}}`$    | db36    | $`{\color{green} \text{1.01e-16}}`$  | $`{\color{green} \text{7.37e-16}}`$  | $`{\color{red} \text{3.07e-07}}`$    | db37    | $`{\color{green} \text{9.42e-17}}`$  | $`{\color{green} \text{9.95e-16}}`$  | $`{\color{red} \text{5.02e-07}}`$    |
| db38    | $`{\color{green} \text{7.61e-17}}`$  | $`{\color{green} \text{5.05e-16}}`$  | $`{\color{red} \text{2.39e-07}}`$    | db4     | $`{\color{green} \text{8.52e-17}}`$  | $`{\color{green} \text{1.25e-16}}`$  | $`{\color{yellow} \text{9.15e-08}}`$ | db5     | $`{\color{green} \text{1.30e-16}}`$  | $`{\color{green} \text{1.50e-16}}`$  | $`{\color{red} \text{1.53e-07}}`$    |
| db6     | $`{\color{green} \text{4.77e-17}}`$  | $`{\color{green} \text{1.44e-16}}`$  | $`{\color{red} \text{1.26e-07}}`$    | db7     | $`{\color{green} \text{1.18e-16}}`$  | $`{\color{green} \text{1.86e-16}}`$  | $`{\color{red} \text{1.13e-07}}`$    | db8     | $`{\color{green} \text{3.52e-17}}`$  | $`{\color{green} \text{1.99e-16}}`$  | $`{\color{red} \text{1.15e-07}}`$    |
| db9     | $`{\color{green} \text{7.84e-17}}`$  | $`{\color{green} \text{2.72e-16}}`$  | $`{\color{red} \text{1.17e-07}}`$    | dmey    | $`{\color{red} \text{6.64e-01}}`$    | $`{\color{red} \text{6.64e-01}}`$    | $`{\color{red} \text{6.64e-01}}`$    | haar    | $`{\color{green} \text{5.75e-17}}`$  | $`{\color{green} \text{7.05e-17}}`$  | $`{\color{yellow} \text{2.42e-08}}`$ |
| rbio1.1 | $`{\color{green} \text{5.75e-17}}`$  | $`{\color{green} \text{7.05e-17}}`$  | $`{\color{yellow} \text{2.42e-08}}`$ | rbio1.3 | $`{\color{green} \text{5.80e-17}}`$  | $`{\color{green} \text{7.05e-17}}`$  | $`{\color{yellow} \text{2.44e-08}}`$ | rbio1.5 | $`{\color{green} \text{5.84e-17}}`$  | $`{\color{green} \text{7.48e-17}}`$  | $`{\color{yellow} \text{2.50e-08}}`$ |
| rbio2.2 | $`{\color{green} \text{3.11e-17}}`$  | $`{\color{green} \text{2.08e-16}}`$  | $`{\color{yellow} \text{5.11e-08}}`$ | rbio2.4 | $`{\color{green} \text{3.90e-17}}`$  | $`{\color{green} \text{6.03e-17}}`$  | $`{\color{yellow} \text{1.81e-08}}`$ | rbio2.6 | $`{\color{green} \text{9.92e-17}}`$  | $`{\color{green} \text{1.22e-16}}`$  | $`{\color{yellow} \text{3.54e-08}}`$ |
| rbio2.8 | $`{\color{green} \text{1.49e-16}}`$  | $`{\color{green} \text{1.09e-16}}`$  | $`{\color{yellow} \text{3.13e-08}}`$ | rbio3.1 | $`{\color{green} \text{9.97e-17}}`$  | $`{\color{green} \text{2.27e-16}}`$  | $`{\color{yellow} \text{7.64e-08}}`$ | rbio3.3 | $`{\color{green} \text{8.47e-17}}`$  | $`{\color{green} \text{1.75e-16}}`$  | $`{\color{yellow} \text{9.61e-08}}`$ |
| rbio3.5 | $`{\color{green} \text{2.20e-16}}`$  | $`{\color{green} \text{1.31e-16}}`$  | $`{\color{red} \text{1.06e-07}}`$    | rbio3.7 | $`{\color{green} \text{1.91e-16}}`$  | $`{\color{green} \text{1.44e-16}}`$  | $`{\color{yellow} \text{5.83e-08}}`$ | rbio3.9 | $`{\color{green} \text{2.48e-16}}`$  | $`{\color{green} \text{2.58e-16}}`$  | $`{\color{yellow} \text{5.88e-08}}`$ |
| rbio4.4 | $`{\color{yellow} \text{2.74e-12}}`$ | $`{\color{yellow} \text{2.74e-12}}`$ | $`{\color{red} \text{1.50e-07}}`$    | rbio5.5 | $`{\color{yellow} \text{1.09e-08}}`$ | $`{\color{yellow} \text{1.09e-08}}`$ | $`{\color{red} \text{3.52e-07}}`$    | rbio6.8 | $`{\color{yellow} \text{3.81e-13}}`$ | $`{\color{yellow} \text{3.81e-13}}`$ | $`{\color{red} \text{1.57e-07}}`$    |
| sym10   | $`{\color{yellow} \text{3.20e-14}}`$ | $`{\color{yellow} \text{3.20e-14}}`$ | $`{\color{red} \text{2.22e-07}}`$    | sym11   | $`{\color{yellow} \text{1.13e-13}}`$ | $`{\color{yellow} \text{1.13e-13}}`$ | $`{\color{red} \text{1.80e-07}}`$    | sym12   | $`{\color{yellow} \text{7.85e-14}}`$ | $`{\color{yellow} \text{7.85e-14}}`$ | $`{\color{red} \text{1.27e-07}}`$    |
| sym13   | $`{\color{yellow} \text{5.74e-12}}`$ | $`{\color{yellow} \text{5.74e-12}}`$ | $`{\color{red} \text{1.66e-07}}`$    | sym14   | $`{\color{yellow} \text{3.44e-12}}`$ | $`{\color{yellow} \text{3.44e-12}}`$ | $`{\color{red} \text{1.77e-07}}`$    | sym15   | $`{\color{yellow} \text{2.83e-11}}`$ | $`{\color{yellow} \text{2.83e-11}}`$ | $`{\color{red} \text{2.30e-07}}`$    |
| sym16   | $`{\color{yellow} \text{1.36e-11}}`$ | $`{\color{yellow} \text{1.36e-11}}`$ | $`{\color{red} \text{3.38e-07}}`$    | sym17   | $`{\color{yellow} \text{6.70e-12}}`$ | $`{\color{yellow} \text{6.70e-12}}`$ | $`{\color{red} \text{2.89e-07}}`$    | sym18   | $`{\color{yellow} \text{2.18e-10}}`$ | $`{\color{yellow} \text{2.18e-10}}`$ | $`{\color{red} \text{3.10e-07}}`$    |
| sym19   | $`{\color{yellow} \text{4.16e-11}}`$ | $`{\color{yellow} \text{4.16e-11}}`$ | $`{\color{red} \text{4.56e-07}}`$    | sym2    | $`{\color{yellow} \text{1.28e-12}}`$ | $`{\color{yellow} \text{1.28e-12}}`$ | $`{\color{yellow} \text{6.46e-08}}`$ | sym20   | $`{\color{yellow} \text{2.03e-10}}`$ | $`{\color{yellow} \text{2.03e-10}}`$ | $`{\color{red} \text{1.33e-07}}`$    |
| sym3    | $`{\color{yellow} \text{1.44e-10}}`$ | $`{\color{yellow} \text{1.44e-10}}`$ | $`{\color{red} \text{1.21e-07}}`$    | sym4    | $`{\color{yellow} \text{1.64e-12}}`$ | $`{\color{yellow} \text{1.64e-12}}`$ | $`{\color{yellow} \text{5.62e-08}}`$ | sym5    | $`{\color{yellow} \text{8.08e-13}}`$ | $`{\color{yellow} \text{8.08e-13}}`$ | $`{\color{red} \text{1.36e-07}}`$    |
| sym6    | $`{\color{yellow} \text{2.39e-12}}`$ | $`{\color{yellow} \text{2.39e-12}}`$ | $`{\color{yellow} \text{7.68e-08}}`$ | sym7    | $`{\color{yellow} \text{1.93e-12}}`$ | $`{\color{yellow} \text{1.93e-12}}`$ | $`{\color{yellow} \text{9.48e-08}}`$ | sym8    | $`{\color{yellow} \text{1.56e-12}}`$ | $`{\color{yellow} \text{1.56e-12}}`$ | $`{\color{red} \text{1.48e-07}}`$    |
| sym9    | $`{\color{yellow} \text{1.78e-14}}`$ | $`{\color{yellow} \text{1.77e-14}}`$ | $`{\color{red} \text{1.81e-07}}`$    |         |                                      |                                      |                                      |         |                                      |                                      |                                      |

### Numerical accuracy

Blackhole P150b, FP32 standard normal inputs, all eight modes. Each error is the maximum of
`max(abs(output − reference)) / max(1, max(abs(reference)))` across bands and sizes against
PyWavelets FP64. The sweep predates the 2D `smooth` correction.

- 1D lengths: 257, 65,537 and 1,000,003.
- 2D shapes: 33 × 35, 130 × 97 and 515 × 517.

Green < 1e−6 · Yellow 1e−6 to < 1e−5 · Red ≥ 1e−5

| Wavelet | Filter length | Lifting steps | 1D DWT                                | 1D IDWT                               | 2D DWT                                | 2D IDWT                               |
| ------- | ------------- | ------------- | ------------------------------------- | ------------------------------------- | ------------------------------------- | ------------------------------------- |
| bior1.1 | 2             | 2             | $`{\color{green} \text{1.108e-07}}`$  | $`{\color{green} \text{1.009e-07}}`$  | $`{\color{green} \text{1.887e-07}}`$  | $`{\color{green} \text{1.076e-07}}`$  |
| bior1.3 | 6             | 2             | $`{\color{green} \text{1.376e-07}}`$  | $`{\color{green} \text{1.097e-07}}`$  | $`{\color{green} \text{2.125e-07}}`$  | $`{\color{green} \text{2.510e-07}}`$  |
| bior1.5 | 10            | 2             | $`{\color{green} \text{1.724e-07}}`$  | $`{\color{green} \text{1.175e-07}}`$  | $`{\color{green} \text{2.771e-07}}`$  | $`{\color{green} \text{2.574e-07}}`$  |
| bior2.2 | 6             | 2             | $`{\color{green} \text{1.077e-07}}`$  | $`{\color{green} \text{1.097e-07}}`$  | $`{\color{green} \text{2.079e-07}}`$  | $`{\color{green} \text{2.059e-07}}`$  |
| bior2.4 | 10            | 2             | $`{\color{green} \text{1.273e-07}}`$  | $`{\color{green} \text{1.097e-07}}`$  | $`{\color{green} \text{3.081e-07}}`$  | $`{\color{green} \text{2.059e-07}}`$  |
| bior2.6 | 14            | 2             | $`{\color{green} \text{1.765e-07}}`$  | $`{\color{green} \text{1.282e-07}}`$  | $`{\color{green} \text{4.157e-07}}`$  | $`{\color{green} \text{2.059e-07}}`$  |
| bior2.8 | 18            | 2             | $`{\color{green} \text{1.759e-07}}`$  | $`{\color{green} \text{1.646e-07}}`$  | $`{\color{green} \text{4.157e-07}}`$  | $`{\color{green} \text{2.574e-07}}`$  |
| bior3.1 | 4             | 3             | $`{\color{green} \text{1.147e-07}}`$  | $`{\color{green} \text{1.800e-07}}`$  | $`{\color{green} \text{2.341e-07}}`$  | $`{\color{green} \text{2.317e-07}}`$  |
| bior3.3 | 8             | 3             | $`{\color{green} \text{1.570e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{green} \text{2.578e-07}}`$  | $`{\color{green} \text{2.493e-07}}`$  |
| bior3.5 | 12            | 3             | $`{\color{green} \text{1.801e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{green} \text{3.532e-07}}`$  | $`{\color{green} \text{2.188e-07}}`$  |
| bior3.7 | 16            | 3             | $`{\color{green} \text{2.005e-07}}`$  | $`{\color{green} \text{1.920e-07}}`$  | $`{\color{green} \text{3.950e-07}}`$  | $`{\color{green} \text{2.660e-07}}`$  |
| bior3.9 | 20            | 3             | $`{\color{green} \text{2.967e-07}}`$  | $`{\color{green} \text{2.743e-07}}`$  | $`{\color{green} \text{7.879e-07}}`$  | $`{\color{green} \text{3.183e-07}}`$  |
| bior4.4 | 10            | 4             | $`{\color{green} \text{2.827e-07}}`$  | $`{\color{green} \text{3.291e-07}}`$  | $`{\color{yellow} \text{1.073e-06}}`$ | $`{\color{green} \text{3.945e-07}}`$  |
| bior5.5 | 12            | 5             | $`{\color{yellow} \text{1.147e-06}}`$ | $`{\color{green} \text{6.034e-07}}`$  | $`{\color{yellow} \text{4.815e-06}}`$ | $`{\color{yellow} \text{1.133e-06}}`$ |
| bior6.8 | 18            | 6             | $`{\color{green} \text{3.159e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{1.353e-06}}`$ | $`{\color{green} \text{2.869e-07}}`$  |
| coif1   | 6             | 4             | $`{\color{green} \text{1.589e-07}}`$  | $`{\color{green} \text{1.282e-07}}`$  | $`{\color{green} \text{2.750e-07}}`$  | $`{\color{green} \text{2.574e-07}}`$  |
| coif10  | 60            | 31            | $`{\color{yellow} \text{6.433e-06}}`$ | $`{\color{green} \text{6.446e-07}}`$  | $`{\color{red} \text{2.805e-05}}`$    | $`{\color{yellow} \text{3.564e-06}}`$ |
| coif11  | 66            | 34            | $`{\color{yellow} \text{6.882e-06}}`$ | $`{\color{green} \text{4.114e-07}}`$  | $`{\color{red} \text{3.958e-05}}`$    | $`{\color{yellow} \text{3.758e-06}}`$ |
| coif12  | 72            | 37            | $`{\color{red} \text{1.340e-05}}`$    | $`{\color{yellow} \text{1.193e-06}}`$ | $`{\color{red} \text{7.295e-05}}`$    | $`{\color{yellow} \text{4.736e-06}}`$ |
| coif13  | 78            | 40            | $`{\color{red} \text{1.995e-05}}`$    | $`{\color{yellow} \text{1.881e-06}}`$ | $`{\color{red} \text{9.516e-05}}`$    | $`{\color{red} \text{1.138e-05}}`$    |
| coif14  | 84            | 43            | $`{\color{yellow} \text{5.551e-06}}`$ | $`{\color{green} \text{7.131e-07}}`$  | $`{\color{red} \text{2.214e-05}}`$    | $`{\color{yellow} \text{2.252e-06}}`$ |
| coif15  | 90            | 46            | $`{\color{red} \text{3.324e-05}}`$    | $`{\color{yellow} \text{2.907e-06}}`$ | $`{\color{red} \text{1.378e-04}}`$    | $`{\color{red} \text{1.899e-05}}`$    |
| coif16  | 96            | 49            | $`{\color{red} \text{1.581e-05}}`$    | $`{\color{yellow} \text{1.481e-06}}`$ | $`{\color{red} \text{6.342e-05}}`$    | $`{\color{yellow} \text{6.609e-06}}`$ |
| coif17  | 102           | 52            | $`{\color{red} \text{3.928e-05}}`$    | $`{\color{yellow} \text{3.612e-06}}`$ | $`{\color{red} \text{1.844e-04}}`$    | $`{\color{red} \text{1.884e-05}}`$    |
| coif2   | 12            | 7             | $`{\color{green} \text{2.719e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{1.289e-06}}`$ | $`{\color{green} \text{2.152e-07}}`$  |
| coif3   | 18            | 10            | $`{\color{green} \text{5.447e-07}}`$  | $`{\color{green} \text{1.646e-07}}`$  | $`{\color{yellow} \text{2.127e-06}}`$ | $`{\color{green} \text{3.603e-07}}`$  |
| coif4   | 24            | 13            | $`{\color{green} \text{5.752e-07}}`$  | $`{\color{green} \text{2.057e-07}}`$  | $`{\color{yellow} \text{1.686e-06}}`$ | $`{\color{green} \text{3.724e-07}}`$  |
| coif5   | 30            | 16            | $`{\color{green} \text{8.189e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{5.224e-06}}`$ | $`{\color{green} \text{3.945e-07}}`$  |
| coif6   | 36            | 19            | $`{\color{green} \text{7.965e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{red} \text{1.243e-05}}`$    | $`{\color{green} \text{6.692e-07}}`$  |
| coif7   | 42            | 22            | $`{\color{yellow} \text{1.749e-06}}`$ | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{9.238e-06}}`$ | $`{\color{green} \text{8.511e-07}}`$  |
| coif8   | 48            | 25            | $`{\color{yellow} \text{2.285e-06}}`$ | $`{\color{green} \text{2.351e-07}}`$  | $`{\color{yellow} \text{9.688e-06}}`$ | $`{\color{yellow} \text{1.990e-06}}`$ |
| coif9   | 54            | 28            | $`{\color{yellow} \text{5.578e-06}}`$ | $`{\color{green} \text{4.526e-07}}`$  | $`{\color{red} \text{1.782e-05}}`$    | $`{\color{yellow} \text{4.196e-06}}`$ |
| db1     | 2             | 2             | $`{\color{green} \text{1.108e-07}}`$  | $`{\color{green} \text{1.009e-07}}`$  | $`{\color{green} \text{1.887e-07}}`$  | $`{\color{green} \text{1.076e-07}}`$  |
| db10    | 20            | 11            | $`{\color{green} \text{2.416e-07}}`$  | $`{\color{green} \text{1.646e-07}}`$  | $`{\color{yellow} \text{1.989e-06}}`$ | $`{\color{green} \text{4.788e-07}}`$  |
| db11    | 22            | 12            | $`{\color{green} \text{2.498e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{1.860e-06}}`$ | $`{\color{green} \text{4.662e-07}}`$  |
| db12    | 24            | 13            | $`{\color{green} \text{4.611e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{2.210e-06}}`$ | $`{\color{yellow} \text{1.470e-06}}`$ |
| db13    | 26            | 14            | $`{\color{green} \text{5.811e-07}}`$  | $`{\color{green} \text{1.783e-07}}`$  | $`{\color{yellow} \text{3.234e-06}}`$ | $`{\color{yellow} \text{1.004e-06}}`$ |
| db14    | 28            | 15            | $`{\color{green} \text{4.425e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{2.557e-06}}`$ | $`{\color{yellow} \text{2.224e-06}}`$ |
| db15    | 30            | 16            | $`{\color{green} \text{3.877e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{4.344e-06}}`$ | $`{\color{green} \text{6.097e-07}}`$  |
| db16    | 32            | 17            | $`{\color{green} \text{6.769e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{3.237e-06}}`$ | $`{\color{green} \text{9.089e-07}}`$  |
| db17    | 34            | 18            | $`{\color{green} \text{9.473e-07}}`$  | $`{\color{green} \text{2.778e-07}}`$  | $`{\color{yellow} \text{3.673e-06}}`$ | $`{\color{green} \text{6.455e-07}}`$  |
| db18    | 36            | 19            | $`{\color{yellow} \text{1.147e-06}}`$ | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{4.747e-06}}`$ | $`{\color{yellow} \text{2.439e-06}}`$ |
| db19    | 38            | 20            | $`{\color{green} \text{8.667e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{4.057e-06}}`$ | $`{\color{yellow} \text{1.148e-06}}`$ |
| db2     | 4             | 3             | $`{\color{green} \text{1.228e-07}}`$  | $`{\color{green} \text{1.282e-07}}`$  | $`{\color{green} \text{2.254e-07}}`$  | $`{\color{green} \text{2.152e-07}}`$  |
| db20    | 40            | 21            | $`{\color{green} \text{6.137e-07}}`$  | $`{\color{green} \text{1.923e-07}}`$  | $`{\color{yellow} \text{5.682e-06}}`$ | $`{\color{yellow} \text{2.385e-06}}`$ |
| db21    | 42            | 22            | $`{\color{green} \text{9.906e-07}}`$  | $`{\color{green} \text{4.274e-07}}`$  | $`{\color{yellow} \text{3.444e-06}}`$ | $`{\color{yellow} \text{1.829e-06}}`$ |
| db22    | 44            | 23            | $`{\color{yellow} \text{1.312e-06}}`$ | $`{\color{green} \text{3.633e-07}}`$  | $`{\color{yellow} \text{8.341e-06}}`$ | $`{\color{yellow} \text{1.542e-06}}`$ |
| db23    | 46            | 24            | $`{\color{yellow} \text{1.585e-06}}`$ | $`{\color{green} \text{4.648e-07}}`$  | $`{\color{yellow} \text{5.815e-06}}`$ | $`{\color{yellow} \text{2.582e-06}}`$ |
| db24    | 48            | 25            | $`{\color{yellow} \text{2.067e-06}}`$ | $`{\color{green} \text{3.099e-07}}`$  | $`{\color{red} \text{1.002e-05}}`$    | $`{\color{yellow} \text{4.877e-06}}`$ |
| db25    | 50            | 26            | $`{\color{green} \text{7.915e-07}}`$  | $`{\color{green} \text{2.992e-07}}`$  | $`{\color{yellow} \text{6.776e-06}}`$ | $`{\color{yellow} \text{2.475e-06}}`$ |
| db26    | 52            | 27            | $`{\color{yellow} \text{2.626e-06}}`$ | $`{\color{green} \text{4.915e-07}}`$  | $`{\color{yellow} \text{9.326e-06}}`$ | $`{\color{yellow} \text{3.407e-06}}`$ |
| db27    | 54            | 28            | $`{\color{yellow} \text{1.739e-06}}`$ | $`{\color{green} \text{4.435e-07}}`$  | $`{\color{red} \text{1.043e-05}}`$    | $`{\color{yellow} \text{3.120e-06}}`$ |
| db28    | 56            | 29            | $`{\color{yellow} \text{2.479e-06}}`$ | $`{\color{green} \text{3.920e-07}}`$  | $`{\color{red} \text{1.032e-05}}`$    | $`{\color{yellow} \text{6.133e-06}}`$ |
| db29    | 58            | 30            | $`{\color{red} \text{1.008e-05}}`$    | $`{\color{yellow} \text{5.017e-06}}`$ | $`{\color{red} \text{4.187e-05}}`$    | $`{\color{red} \text{2.177e-05}}`$    |
| db3     | 6             | 4             | $`{\color{green} \text{2.347e-07}}`$  | $`{\color{green} \text{1.783e-07}}`$  | $`{\color{green} \text{3.640e-07}}`$  | $`{\color{green} \text{2.869e-07}}`$  |
| db30    | 60            | 31            | $`{\color{red} \text{3.002e-05}}`$    | $`{\color{yellow} \text{5.129e-06}}`$ | $`{\color{red} \text{1.392e-04}}`$    | $`{\color{red} \text{4.894e-05}}`$    |
| db31    | 62            | 32            | $`{\color{yellow} \text{6.017e-06}}`$ | $`{\color{green} \text{9.724e-07}}`$  | $`{\color{red} \text{3.005e-05}}`$    | $`{\color{red} \text{1.427e-05}}`$    |
| db32    | 64            | 33            | $`{\color{yellow} \text{1.953e-06}}`$ | $`{\color{green} \text{3.313e-07}}`$  | $`{\color{red} \text{1.406e-05}}`$    | $`{\color{yellow} \text{4.398e-06}}`$ |
| db33    | 66            | 34            | $`{\color{yellow} \text{1.991e-06}}`$ | $`{\color{green} \text{3.099e-07}}`$  | $`{\color{red} \text{1.341e-05}}`$    | $`{\color{yellow} \text{5.320e-06}}`$ |
| db34    | 68            | 35            | $`{\color{yellow} \text{9.521e-06}}`$ | $`{\color{yellow} \text{1.421e-06}}`$ | $`{\color{red} \text{4.954e-05}}`$    | $`{\color{red} \text{3.502e-05}}`$    |
| db35    | 70            | 36            | $`{\color{yellow} \text{3.638e-06}}`$ | $`{\color{green} \text{5.129e-07}}`$  | $`{\color{red} \text{1.610e-05}}`$    | $`{\color{yellow} \text{4.734e-06}}`$ |
| db36    | 72            | 37            | $`{\color{yellow} \text{8.267e-06}}`$ | $`{\color{yellow} \text{1.165e-06}}`$ | $`{\color{red} \text{2.765e-05}}`$    | $`{\color{red} \text{3.350e-05}}`$    |
| db37    | 74            | 38            | $`{\color{red} \text{1.100e-05}}`$    | $`{\color{yellow} \text{3.751e-06}}`$ | $`{\color{red} \text{5.931e-05}}`$    | $`{\color{red} \text{5.259e-05}}`$    |
| db38    | 76            | 39            | $`{\color{yellow} \text{3.414e-06}}`$ | $`{\color{green} \text{4.007e-07}}`$  | $`{\color{red} \text{1.203e-05}}`$    | $`{\color{yellow} \text{7.890e-06}}`$ |
| db4     | 8             | 5             | $`{\color{green} \text{1.634e-07}}`$  | $`{\color{green} \text{1.646e-07}}`$  | $`{\color{yellow} \text{1.042e-06}}`$ | $`{\color{green} \text{2.869e-07}}`$  |
| db5     | 10            | 6             | $`{\color{green} \text{1.555e-07}}`$  | $`{\color{green} \text{1.646e-07}}`$  | $`{\color{green} \text{5.207e-07}}`$  | $`{\color{green} \text{5.054e-07}}`$  |
| db6     | 12            | 7             | $`{\color{green} \text{1.579e-07}}`$  | $`{\color{green} \text{1.646e-07}}`$  | $`{\color{yellow} \text{1.338e-06}}`$ | $`{\color{green} \text{2.869e-07}}`$  |
| db7     | 14            | 8             | $`{\color{green} \text{2.616e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{1.114e-06}}`$ | $`{\color{green} \text{3.724e-07}}`$  |
| db8     | 16            | 9             | $`{\color{green} \text{1.938e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{green} \text{7.179e-07}}`$  | $`{\color{green} \text{3.475e-07}}`$  |
| db9     | 18            | 10            | $`{\color{green} \text{3.614e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{1.824e-06}}`$ | $`{\color{yellow} \text{1.219e-06}}`$ |
| dmey    | 62            | 31            | $`{\color{red} \text{8.008e+00}}`$    | $`{\color{red} \text{6.648e-01}}`$    | $`{\color{red} \text{3.828e+02}}`$    | $`{\color{red} \text{1.128e+00}}`$    |
| haar    | 2             | 2             | $`{\color{green} \text{1.108e-07}}`$  | $`{\color{green} \text{1.009e-07}}`$  | $`{\color{green} \text{1.887e-07}}`$  | $`{\color{green} \text{1.076e-07}}`$  |
| rbio1.1 | 2             | 2             | $`{\color{green} \text{1.108e-07}}`$  | $`{\color{green} \text{1.009e-07}}`$  | $`{\color{green} \text{1.887e-07}}`$  | $`{\color{green} \text{1.076e-07}}`$  |
| rbio1.3 | 6             | 2             | $`{\color{green} \text{1.673e-07}}`$  | $`{\color{green} \text{1.097e-07}}`$  | $`{\color{green} \text{2.962e-07}}`$  | $`{\color{green} \text{2.152e-07}}`$  |
| rbio1.5 | 10            | 2             | $`{\color{green} \text{1.785e-07}}`$  | $`{\color{green} \text{1.282e-07}}`$  | $`{\color{green} \text{6.423e-07}}`$  | $`{\color{green} \text{2.152e-07}}`$  |
| rbio2.2 | 6             | 2             | $`{\color{green} \text{1.321e-07}}`$  | $`{\color{green} \text{1.097e-07}}`$  | $`{\color{green} \text{2.973e-07}}`$  | $`{\color{green} \text{1.614e-07}}`$  |
| rbio2.4 | 10            | 2             | $`{\color{green} \text{1.620e-07}}`$  | $`{\color{green} \text{1.097e-07}}`$  | $`{\color{green} \text{7.668e-07}}`$  | $`{\color{green} \text{2.059e-07}}`$  |
| rbio2.6 | 14            | 2             | $`{\color{green} \text{3.941e-07}}`$  | $`{\color{green} \text{1.282e-07}}`$  | $`{\color{green} \text{8.847e-07}}`$  | $`{\color{green} \text{2.152e-07}}`$  |
| rbio2.8 | 18            | 2             | $`{\color{green} \text{3.178e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{1.331e-06}}`$ | $`{\color{green} \text{2.574e-07}}`$  |
| rbio3.1 | 4             | 3             | $`{\color{green} \text{1.179e-07}}`$  | $`{\color{green} \text{1.440e-07}}`$  | $`{\color{green} \text{3.143e-07}}`$  | $`{\color{green} \text{3.945e-07}}`$  |
| rbio3.3 | 8             | 3             | $`{\color{green} \text{2.260e-07}}`$  | $`{\color{green} \text{1.886e-07}}`$  | $`{\color{green} \text{5.581e-07}}`$  | $`{\color{green} \text{3.586e-07}}`$  |
| rbio3.5 | 12            | 3             | $`{\color{green} \text{4.648e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{1.314e-06}}`$ | $`{\color{green} \text{2.869e-07}}`$  |
| rbio3.7 | 16            | 3             | $`{\color{green} \text{3.937e-07}}`$  | $`{\color{green} \text{2.537e-07}}`$  | $`{\color{yellow} \text{2.109e-06}}`$ | $`{\color{green} \text{3.475e-07}}`$  |
| rbio3.9 | 20            | 3             | $`{\color{green} \text{4.875e-07}}`$  | $`{\color{green} \text{2.537e-07}}`$  | $`{\color{yellow} \text{2.975e-06}}`$ | $`{\color{green} \text{3.217e-07}}`$  |
| rbio4.4 | 10            | 4             | $`{\color{green} \text{3.068e-07}}`$  | $`{\color{green} \text{2.880e-07}}`$  | $`{\color{yellow} \text{1.542e-06}}`$ | $`{\color{green} \text{4.304e-07}}`$  |
| rbio5.5 | 12            | 5             | $`{\color{green} \text{5.720e-07}}`$  | $`{\color{green} \text{6.091e-07}}`$  | $`{\color{yellow} \text{2.284e-06}}`$ | $`{\color{green} \text{6.993e-07}}`$  |
| rbio6.8 | 18            | 6             | $`{\color{green} \text{8.053e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{2.151e-06}}`$ | $`{\color{green} \text{3.586e-07}}`$  |
| sym10   | 20            | 11            | $`{\color{green} \text{5.689e-07}}`$  | $`{\color{green} \text{2.885e-07}}`$  | $`{\color{yellow} \text{3.433e-06}}`$ | $`{\color{green} \text{9.266e-07}}`$  |
| sym11   | 22            | 12            | $`{\color{green} \text{6.484e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{2.099e-06}}`$ | $`{\color{green} \text{3.346e-07}}`$  |
| sym12   | 24            | 13            | $`{\color{green} \text{6.808e-07}}`$  | $`{\color{green} \text{2.622e-07}}`$  | $`{\color{yellow} \text{2.789e-06}}`$ | $`{\color{yellow} \text{1.081e-06}}`$ |
| sym13   | 26            | 14            | $`{\color{green} \text{9.710e-07}}`$  | $`{\color{green} \text{2.565e-07}}`$  | $`{\color{yellow} \text{3.542e-06}}`$ | $`{\color{green} \text{3.603e-07}}`$  |
| sym14   | 28            | 15            | $`{\color{yellow} \text{1.246e-06}}`$ | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{3.903e-06}}`$ | $`{\color{green} \text{3.603e-07}}`$  |
| sym15   | 30            | 16            | $`{\color{green} \text{9.639e-07}}`$  | $`{\color{green} \text{2.349e-07}}`$  | $`{\color{yellow} \text{3.098e-06}}`$ | $`{\color{green} \text{4.633e-07}}`$  |
| sym16   | 32            | 17            | $`{\color{yellow} \text{1.214e-06}}`$ | $`{\color{green} \text{2.743e-07}}`$  | $`{\color{yellow} \text{8.580e-06}}`$ | $`{\color{green} \text{4.788e-07}}`$  |
| sym17   | 34            | 18            | $`{\color{yellow} \text{4.587e-06}}`$ | $`{\color{green} \text{2.743e-07}}`$  | $`{\color{yellow} \text{8.054e-06}}`$ | $`{\color{green} \text{5.148e-07}}`$  |
| sym18   | 36            | 19            | $`{\color{yellow} \text{2.989e-06}}`$ | $`{\color{green} \text{3.291e-07}}`$  | $`{\color{red} \text{1.162e-05}}`$    | $`{\color{green} \text{7.173e-07}}`$  |
| sym19   | 38            | 20            | $`{\color{yellow} \text{2.117e-06}}`$ | $`{\color{green} \text{6.583e-07}}`$  | $`{\color{red} \text{1.169e-05}}`$    | $`{\color{yellow} \text{1.219e-06}}`$ |
| sym2    | 4             | 3             | $`{\color{green} \text{1.228e-07}}`$  | $`{\color{green} \text{1.282e-07}}`$  | $`{\color{green} \text{2.254e-07}}`$  | $`{\color{green} \text{2.152e-07}}`$  |
| sym20   | 40            | 21            | $`{\color{yellow} \text{1.617e-06}}`$ | $`{\color{green} \text{2.565e-07}}`$  | $`{\color{yellow} \text{8.471e-06}}`$ | $`{\color{green} \text{6.859e-07}}`$  |
| sym3    | 6             | 4             | $`{\color{green} \text{2.347e-07}}`$  | $`{\color{green} \text{1.783e-07}}`$  | $`{\color{green} \text{3.640e-07}}`$  | $`{\color{green} \text{2.869e-07}}`$  |
| sym4    | 8             | 5             | $`{\color{green} \text{1.494e-07}}`$  | $`{\color{green} \text{1.234e-07}}`$  | $`{\color{green} \text{4.798e-07}}`$  | $`{\color{green} \text{2.128e-07}}`$  |
| sym5    | 10            | 6             | $`{\color{green} \text{1.617e-07}}`$  | $`{\color{green} \text{1.371e-07}}`$  | $`{\color{green} \text{7.287e-07}}`$  | $`{\color{green} \text{2.152e-07}}`$  |
| sym6    | 12            | 7             | $`{\color{green} \text{3.579e-07}}`$  | $`{\color{green} \text{1.710e-07}}`$  | $`{\color{yellow} \text{1.515e-06}}`$ | $`{\color{green} \text{4.662e-07}}`$  |
| sym7    | 14            | 8             | $`{\color{green} \text{3.412e-07}}`$  | $`{\color{green} \text{1.920e-07}}`$  | $`{\color{yellow} \text{1.105e-06}}`$ | $`{\color{green} \text{3.603e-07}}`$  |
| sym8    | 16            | 9             | $`{\color{green} \text{2.383e-07}}`$  | $`{\color{green} \text{2.137e-07}}`$  | $`{\color{yellow} \text{1.931e-06}}`$ | $`{\color{green} \text{7.447e-07}}`$  |
| sym9    | 18            | 10            | $`{\color{green} \text{5.991e-07}}`$  | $`{\color{green} \text{2.194e-07}}`$  | $`{\color{yellow} \text{2.284e-06}}`$ | $`{\color{green} \text{3.603e-07}}`$  |

### Performance

Each panel shows all 90 sizes for a wavelet where the P150 was fastest most often. Timings exclude
compilation, transfers and input preparation.

<table>
<tr><th>Parameter</th><th>Configuration</th></tr>
<tr><td>Transforms</td><td>Single-level DWT and IDWT, FP32, symmetric extension</td></tr>
<tr><td>Wavelets</td><td>Haar, bior1.5, rbio1.5, bior2.6, bior2.8, rbio2.8</td></tr>
<tr><td>1D</td><td>90 lengths from 16,384 to 999,999,747 samples</td></tr>
<tr><td>2D</td><td>90 square images from 64 × 64 to 24,479 × 24,479 pixels</td></tr>
<tr><td>Timing</td><td>Median host latency over 15 synchronized calls after 5 warm-ups</td></tr>
<tr><td>Blackhole P150</td><td>TT-Wavelet, 11 × 10 cores at 1,350 MHz, preallocated outputs</td></tr>
<tr><td>AMD EPYC 9825</td><td>OpenMP lifting and filter bank, 3–144 threads selected by calibration, preallocated outputs</td></tr>
<tr><td>NVIDIA A100-SXM4-40GB</td><td>PyTorch Wavelets 1.3.0, 2D only, TF32 off, output allocation included. Odd inverse sizes gain one row and column.</td></tr>
</table>

![1D DWT and IDWT latency on Blackhole P150 and AMD EPYC](docs/figures/1d-epyc.svg)

![2D DWT and IDWT latency on Blackhole P150 and AMD EPYC](docs/figures/2d-epyc.svg)

![2D DWT and IDWT latency on Blackhole P150 and NVIDIA A100](docs/figures/2d-a100.svg)

## Acknowledgements

TT-Wavelet originated from
[Tenstorrent bounty #40494](https://github.com/tenstorrent/tt-metal/issues/40494). We thank
Tenstorrent for sponsoring the work and providing the hardware used during development and
validation.

## References

- [Lifting Factorization of PyWavelets filter banks](https://github.com/draklowell/lifting-factorization).
- [PyWavelets](https://github.com/PyWavelets/pywt).
- [PyWavelets: A Python package for wavelet analysis](https://doi.org/10.21105/joss.01237), *Journal
  of Open Source Software*.
- [Tenstorrent TT-Metal / TTNN](https://github.com/tenstorrent/tt-metal).
- [Original LWT / ILWT bounty](https://github.com/tenstorrent/tt-metal/issues/40494).

## Citation

Please cite TT-Wavelet using [CITATION.cff](CITATION.cff).

## License

TT-Wavelet is licensed under the [Apache License 2.0](LICENSE). Third-party and derived material
retains its applicable licenses and notices. See [licenses/](licenses/) and [NOTICE](NOTICE).
