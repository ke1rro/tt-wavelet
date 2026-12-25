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

| Wavelet | $`\mathbb{Q}`$                          | FP64                                    | FP32                                    | Wavelet | $`\mathbb{Q}`$                          | FP64                                    | FP32                                    |
| ------- | --------------------------------------- | --------------------------------------- | --------------------------------------- | ------- | --------------------------------------- | --------------------------------------- | --------------------------------------- |
| bior1.1 | $`\color{green}5.75\mathrm e\text-17`$  | $`\color{green}7.05\mathrm e\text-17`$  | $`\color{yellow}2.42\mathrm e\text-08`$ | bior1.3 | $`\color{green}5.80\mathrm e\text-17`$  | $`\color{green}7.05\mathrm e\text-17`$  | $`\color{yellow}2.44\mathrm e\text-08`$ |
| bior1.5 | $`\color{green}5.84\mathrm e\text-17`$  | $`\color{green}7.48\mathrm e\text-17`$  | $`\color{yellow}2.50\mathrm e\text-08`$ | bior2.2 | $`\color{green}3.50\mathrm e\text-17`$  | $`\color{green}4.98\mathrm e\text-17`$  | $`\color{yellow}5.11\mathrm e\text-08`$ |
| bior2.4 | $`\color{green}4.28\mathrm e\text-17`$  | $`\color{green}1.29\mathrm e\text-16`$  | $`\color{yellow}1.81\mathrm e\text-08`$ | bior2.6 | $`\color{green}1.20\mathrm e\text-16`$  | $`\color{green}2.15\mathrm e\text-16`$  | $`\color{yellow}3.54\mathrm e\text-08`$ |
| bior2.8 | $`\color{green}1.13\mathrm e\text-16`$  | $`\color{green}1.72\mathrm e\text-16`$  | $`\color{yellow}3.13\mathrm e\text-08`$ | bior3.1 | $`\color{green}9.97\mathrm e\text-17`$  | $`\color{green}2.26\mathrm e\text-16`$  | $`\color{yellow}7.64\mathrm e\text-08`$ |
| bior3.3 | $`\color{green}8.47\mathrm e\text-17`$  | $`\color{green}1.75\mathrm e\text-16`$  | $`\color{yellow}9.61\mathrm e\text-08`$ | bior3.5 | $`\color{green}2.20\mathrm e\text-16`$  | $`\color{green}1.31\mathrm e\text-16`$  | $`\color{red}1.06\mathrm e\text-07`$    |
| bior3.7 | $`\color{green}1.91\mathrm e\text-16`$  | $`\color{green}1.44\mathrm e\text-16`$  | $`\color{yellow}5.83\mathrm e\text-08`$ | bior3.9 | $`\color{green}2.48\mathrm e\text-16`$  | $`\color{green}2.58\mathrm e\text-16`$  | $`\color{yellow}5.88\mathrm e\text-08`$ |
| bior4.4 | $`\color{yellow}1.07\mathrm e\text-11`$ | $`\color{yellow}1.07\mathrm e\text-11`$ | $`\color{red}1.50\mathrm e\text-07`$    | bior5.5 | $`\color{yellow}1.01\mathrm e\text-11`$ | $`\color{yellow}1.01\mathrm e\text-11`$ | $`\color{red}3.46\mathrm e\text-07`$    |
| bior6.8 | $`\color{yellow}7.63\mathrm e\text-13`$ | $`\color{yellow}7.63\mathrm e\text-13`$ | $`\color{red}1.57\mathrm e\text-07`$    | coif1   | $`\color{green}1.15\mathrm e\text-16`$  | $`\color{green}1.85\mathrm e\text-16`$  | $`\color{yellow}6.97\mathrm e\text-08`$ |
| coif10  | $`\color{green}8.46\mathrm e\text-17`$  | $`\color{green}4.88\mathrm e\text-16`$  | $`\color{red}3.55\mathrm e\text-07`$    | coif11  | $`\color{green}1.60\mathrm e\text-16`$  | $`\color{green}6.28\mathrm e\text-16`$  | $`\color{red}2.75\mathrm e\text-07`$    |
| coif12  | $`\color{green}1.50\mathrm e\text-16`$  | $`\color{green}5.90\mathrm e\text-16`$  | $`\color{red}4.93\mathrm e\text-07`$    | coif13  | $`\color{green}1.19\mathrm e\text-16`$  | $`\color{green}1.91\mathrm e\text-15`$  | $`\color{red}7.75\mathrm e\text-07`$    |
| coif14  | $`\color{green}1.57\mathrm e\text-16`$  | $`\color{green}8.63\mathrm e\text-16`$  | $`\color{red}4.17\mathrm e\text-07`$    | coif15  | $`\color{green}1.38\mathrm e\text-16`$  | $`\color{green}1.68\mathrm e\text-15`$  | $`\color{red}1.41\mathrm e\text-06`$    |
| coif16  | $`\color{green}2.74\mathrm e\text-16`$  | $`\color{green}8.38\mathrm e\text-16`$  | $`\color{red}3.83\mathrm e\text-07`$    | coif17  | $`\color{green}7.37\mathrm e\text-17`$  | $`\color{green}3.16\mathrm e\text-15`$  | $`\color{red}2.25\mathrm e\text-06`$    |
| coif2   | $`\color{green}8.59\mathrm e\text-17`$  | $`\color{green}2.65\mathrm e\text-16`$  | $`\color{red}1.41\mathrm e\text-07`$    | coif3   | $`\color{green}1.19\mathrm e\text-16`$  | $`\color{green}2.32\mathrm e\text-16`$  | $`\color{yellow}8.36\mathrm e\text-08`$ |
| coif4   | $`\color{green}9.53\mathrm e\text-17`$  | $`\color{green}1.80\mathrm e\text-16`$  | $`\color{red}1.67\mathrm e\text-07`$    | coif5   | $`\color{green}6.23\mathrm e\text-17`$  | $`\color{green}2.97\mathrm e\text-16`$  | $`\color{red}1.48\mathrm e\text-07`$    |
| coif6   | $`\color{green}1.65\mathrm e\text-16`$  | $`\color{green}4.26\mathrm e\text-16`$  | $`\color{red}1.35\mathrm e\text-07`$    | coif7   | $`\color{green}1.53\mathrm e\text-16`$  | $`\color{green}4.16\mathrm e\text-16`$  | $`\color{red}1.75\mathrm e\text-07`$    |
| coif8   | $`\color{green}1.37\mathrm e\text-16`$  | $`\color{green}3.01\mathrm e\text-16`$  | $`\color{red}2.20\mathrm e\text-07`$    | coif9   | $`\color{green}6.40\mathrm e\text-17`$  | $`\color{green}8.77\mathrm e\text-16`$  | $`\color{red}3.31\mathrm e\text-07`$    |
| db1     | $`\color{green}5.75\mathrm e\text-17`$  | $`\color{green}7.05\mathrm e\text-17`$  | $`\color{yellow}2.42\mathrm e\text-08`$ | db10    | $`\color{green}1.32\mathrm e\text-16`$  | $`\color{green}2.24\mathrm e\text-16`$  | $`\color{red}1.15\mathrm e\text-07`$    |
| db11    | $`\color{green}1.43\mathrm e\text-16`$  | $`\color{green}2.08\mathrm e\text-16`$  | $`\color{red}1.29\mathrm e\text-07`$    | db12    | $`\color{green}1.19\mathrm e\text-16`$  | $`\color{green}2.81\mathrm e\text-16`$  | $`\color{red}1.31\mathrm e\text-07`$    |
| db13    | $`\color{green}1.38\mathrm e\text-16`$  | $`\color{green}2.33\mathrm e\text-16`$  | $`\color{red}1.18\mathrm e\text-07`$    | db14    | $`\color{green}7.35\mathrm e\text-17`$  | $`\color{green}3.87\mathrm e\text-16`$  | $`\color{red}1.24\mathrm e\text-07`$    |
| db15    | $`\color{green}2.71\mathrm e\text-17`$  | $`\color{green}3.25\mathrm e\text-16`$  | $`\color{yellow}9.26\mathrm e\text-08`$ | db16    | $`\color{green}5.38\mathrm e\text-17`$  | $`\color{green}3.31\mathrm e\text-16`$  | $`\color{red}1.52\mathrm e\text-07`$    |
| db17    | $`\color{green}1.57\mathrm e\text-16`$  | $`\color{green}3.53\mathrm e\text-16`$  | $`\color{red}1.56\mathrm e\text-07`$    | db18    | $`\color{green}1.40\mathrm e\text-16`$  | $`\color{green}3.03\mathrm e\text-16`$  | $`\color{red}1.12\mathrm e\text-07`$    |
| db19    | $`\color{green}9.13\mathrm e\text-17`$  | $`\color{green}3.65\mathrm e\text-16`$  | $`\color{red}1.35\mathrm e\text-07`$    | db2     | $`\color{green}1.37\mathrm e\text-16`$  | $`\color{green}7.51\mathrm e\text-17`$  | $`\color{yellow}6.46\mathrm e\text-08`$ |
| db20    | $`\color{green}7.82\mathrm e\text-17`$  | $`\color{green}3.17\mathrm e\text-16`$  | $`\color{red}1.85\mathrm e\text-07`$    | db21    | $`\color{green}4.58\mathrm e\text-17`$  | $`\color{green}2.60\mathrm e\text-16`$  | $`\color{red}1.59\mathrm e\text-07`$    |
| db22    | $`\color{green}1.07\mathrm e\text-16`$  | $`\color{green}5.26\mathrm e\text-16`$  | $`\color{red}1.06\mathrm e\text-07`$    | db23    | $`\color{green}1.43\mathrm e\text-16`$  | $`\color{green}3.57\mathrm e\text-16`$  | $`\color{red}1.83\mathrm e\text-07`$    |
| db24    | $`\color{green}9.61\mathrm e\text-17`$  | $`\color{green}3.53\mathrm e\text-16`$  | $`\color{red}1.84\mathrm e\text-07`$    | db25    | $`\color{green}9.28\mathrm e\text-17`$  | $`\color{green}4.63\mathrm e\text-16`$  | $`\color{red}2.06\mathrm e\text-07`$    |
| db26    | $`\color{green}6.42\mathrm e\text-17`$  | $`\color{green}4.12\mathrm e\text-16`$  | $`\color{red}1.71\mathrm e\text-07`$    | db27    | $`\color{green}9.60\mathrm e\text-17`$  | $`\color{green}3.66\mathrm e\text-16`$  | $`\color{red}2.03\mathrm e\text-07`$    |
| db28    | $`\color{green}6.73\mathrm e\text-17`$  | $`\color{green}3.33\mathrm e\text-16`$  | $`\color{red}2.55\mathrm e\text-07`$    | db29    | $`\color{green}8.05\mathrm e\text-17`$  | $`\color{green}1.17\mathrm e\text-15`$  | $`\color{red}4.01\mathrm e\text-07`$    |
| db3     | $`\color{green}1.24\mathrm e\text-16`$  | $`\color{green}1.78\mathrm e\text-16`$  | $`\color{red}1.21\mathrm e\text-07`$    | db30    | $`\color{green}8.94\mathrm e\text-17`$  | $`\color{green}1.60\mathrm e\text-15`$  | $`\color{red}9.77\mathrm e\text-07`$    |
| db31    | $`\color{green}9.25\mathrm e\text-17`$  | $`\color{green}6.72\mathrm e\text-16`$  | $`\color{red}3.62\mathrm e\text-07`$    | db32    | $`\color{green}1.04\mathrm e\text-16`$  | $`\color{green}3.54\mathrm e\text-16`$  | $`\color{red}2.07\mathrm e\text-07`$    |
| db33    | $`\color{green}8.86\mathrm e\text-17`$  | $`\color{green}3.14\mathrm e\text-16`$  | $`\color{red}2.14\mathrm e\text-07`$    | db34    | $`\color{green}1.07\mathrm e\text-16`$  | $`\color{green}5.87\mathrm e\text-16`$  | $`\color{red}4.58\mathrm e\text-07`$    |
| db35    | $`\color{green}1.01\mathrm e\text-16`$  | $`\color{green}5.09\mathrm e\text-16`$  | $`\color{red}2.44\mathrm e\text-07`$    | db36    | $`\color{green}1.01\mathrm e\text-16`$  | $`\color{green}7.37\mathrm e\text-16`$  | $`\color{red}3.07\mathrm e\text-07`$    |
| db37    | $`\color{green}9.42\mathrm e\text-17`$  | $`\color{green}9.95\mathrm e\text-16`$  | $`\color{red}5.02\mathrm e\text-07`$    | db38    | $`\color{green}7.61\mathrm e\text-17`$  | $`\color{green}5.05\mathrm e\text-16`$  | $`\color{red}2.39\mathrm e\text-07`$    |
| db4     | $`\color{green}8.52\mathrm e\text-17`$  | $`\color{green}1.25\mathrm e\text-16`$  | $`\color{yellow}9.15\mathrm e\text-08`$ | db5     | $`\color{green}1.30\mathrm e\text-16`$  | $`\color{green}1.50\mathrm e\text-16`$  | $`\color{red}1.53\mathrm e\text-07`$    |
| db6     | $`\color{green}4.77\mathrm e\text-17`$  | $`\color{green}1.44\mathrm e\text-16`$  | $`\color{red}1.26\mathrm e\text-07`$    | db7     | $`\color{green}1.18\mathrm e\text-16`$  | $`\color{green}1.86\mathrm e\text-16`$  | $`\color{red}1.13\mathrm e\text-07`$    |
| db8     | $`\color{green}3.52\mathrm e\text-17`$  | $`\color{green}1.99\mathrm e\text-16`$  | $`\color{red}1.15\mathrm e\text-07`$    | db9     | $`\color{green}7.84\mathrm e\text-17`$  | $`\color{green}2.72\mathrm e\text-16`$  | $`\color{red}1.17\mathrm e\text-07`$    |
| dmey    | $`\color{red}6.64\mathrm e\text-01`$    | $`\color{red}6.64\mathrm e\text-01`$    | $`\color{red}6.64\mathrm e\text-01`$    | haar    | $`\color{green}5.75\mathrm e\text-17`$  | $`\color{green}7.05\mathrm e\text-17`$  | $`\color{yellow}2.42\mathrm e\text-08`$ |
| rbio1.1 | $`\color{green}5.75\mathrm e\text-17`$  | $`\color{green}7.05\mathrm e\text-17`$  | $`\color{yellow}2.42\mathrm e\text-08`$ | rbio1.3 | $`\color{green}5.80\mathrm e\text-17`$  | $`\color{green}7.05\mathrm e\text-17`$  | $`\color{yellow}2.44\mathrm e\text-08`$ |
| rbio1.5 | $`\color{green}5.84\mathrm e\text-17`$  | $`\color{green}7.48\mathrm e\text-17`$  | $`\color{yellow}2.50\mathrm e\text-08`$ | rbio2.2 | $`\color{green}3.11\mathrm e\text-17`$  | $`\color{green}2.08\mathrm e\text-16`$  | $`\color{yellow}5.11\mathrm e\text-08`$ |
| rbio2.4 | $`\color{green}3.90\mathrm e\text-17`$  | $`\color{green}6.03\mathrm e\text-17`$  | $`\color{yellow}1.81\mathrm e\text-08`$ | rbio2.6 | $`\color{green}9.92\mathrm e\text-17`$  | $`\color{green}1.22\mathrm e\text-16`$  | $`\color{yellow}3.54\mathrm e\text-08`$ |
| rbio2.8 | $`\color{green}1.49\mathrm e\text-16`$  | $`\color{green}1.09\mathrm e\text-16`$  | $`\color{yellow}3.13\mathrm e\text-08`$ | rbio3.1 | $`\color{green}9.97\mathrm e\text-17`$  | $`\color{green}2.27\mathrm e\text-16`$  | $`\color{yellow}7.64\mathrm e\text-08`$ |
| rbio3.3 | $`\color{green}8.47\mathrm e\text-17`$  | $`\color{green}1.75\mathrm e\text-16`$  | $`\color{yellow}9.61\mathrm e\text-08`$ | rbio3.5 | $`\color{green}2.20\mathrm e\text-16`$  | $`\color{green}1.31\mathrm e\text-16`$  | $`\color{red}1.06\mathrm e\text-07`$    |
| rbio3.7 | $`\color{green}1.91\mathrm e\text-16`$  | $`\color{green}1.44\mathrm e\text-16`$  | $`\color{yellow}5.83\mathrm e\text-08`$ | rbio3.9 | $`\color{green}2.48\mathrm e\text-16`$  | $`\color{green}2.58\mathrm e\text-16`$  | $`\color{yellow}5.88\mathrm e\text-08`$ |
| rbio4.4 | $`\color{yellow}2.74\mathrm e\text-12`$ | $`\color{yellow}2.74\mathrm e\text-12`$ | $`\color{red}1.50\mathrm e\text-07`$    | rbio5.5 | $`\color{yellow}1.09\mathrm e\text-08`$ | $`\color{yellow}1.09\mathrm e\text-08`$ | $`\color{red}3.52\mathrm e\text-07`$    |
| rbio6.8 | $`\color{yellow}3.81\mathrm e\text-13`$ | $`\color{yellow}3.81\mathrm e\text-13`$ | $`\color{red}1.57\mathrm e\text-07`$    | sym10   | $`\color{yellow}3.20\mathrm e\text-14`$ | $`\color{yellow}3.20\mathrm e\text-14`$ | $`\color{red}2.22\mathrm e\text-07`$    |
| sym11   | $`\color{yellow}1.13\mathrm e\text-13`$ | $`\color{yellow}1.13\mathrm e\text-13`$ | $`\color{red}1.80\mathrm e\text-07`$    | sym12   | $`\color{yellow}7.85\mathrm e\text-14`$ | $`\color{yellow}7.85\mathrm e\text-14`$ | $`\color{red}1.27\mathrm e\text-07`$    |
| sym13   | $`\color{yellow}5.74\mathrm e\text-12`$ | $`\color{yellow}5.74\mathrm e\text-12`$ | $`\color{red}1.66\mathrm e\text-07`$    | sym14   | $`\color{yellow}3.44\mathrm e\text-12`$ | $`\color{yellow}3.44\mathrm e\text-12`$ | $`\color{red}1.77\mathrm e\text-07`$    |
| sym15   | $`\color{yellow}2.83\mathrm e\text-11`$ | $`\color{yellow}2.83\mathrm e\text-11`$ | $`\color{red}2.30\mathrm e\text-07`$    | sym16   | $`\color{yellow}1.36\mathrm e\text-11`$ | $`\color{yellow}1.36\mathrm e\text-11`$ | $`\color{red}3.38\mathrm e\text-07`$    |
| sym17   | $`\color{yellow}6.70\mathrm e\text-12`$ | $`\color{yellow}6.70\mathrm e\text-12`$ | $`\color{red}2.89\mathrm e\text-07`$    | sym18   | $`\color{yellow}2.18\mathrm e\text-10`$ | $`\color{yellow}2.18\mathrm e\text-10`$ | $`\color{red}3.10\mathrm e\text-07`$    |
| sym19   | $`\color{yellow}4.16\mathrm e\text-11`$ | $`\color{yellow}4.16\mathrm e\text-11`$ | $`\color{red}4.56\mathrm e\text-07`$    | sym2    | $`\color{yellow}1.28\mathrm e\text-12`$ | $`\color{yellow}1.28\mathrm e\text-12`$ | $`\color{yellow}6.46\mathrm e\text-08`$ |
| sym20   | $`\color{yellow}2.03\mathrm e\text-10`$ | $`\color{yellow}2.03\mathrm e\text-10`$ | $`\color{red}1.33\mathrm e\text-07`$    | sym3    | $`\color{yellow}1.44\mathrm e\text-10`$ | $`\color{yellow}1.44\mathrm e\text-10`$ | $`\color{red}1.21\mathrm e\text-07`$    |
| sym4    | $`\color{yellow}1.64\mathrm e\text-12`$ | $`\color{yellow}1.64\mathrm e\text-12`$ | $`\color{yellow}5.62\mathrm e\text-08`$ | sym5    | $`\color{yellow}8.08\mathrm e\text-13`$ | $`\color{yellow}8.08\mathrm e\text-13`$ | $`\color{red}1.36\mathrm e\text-07`$    |
| sym6    | $`\color{yellow}2.39\mathrm e\text-12`$ | $`\color{yellow}2.39\mathrm e\text-12`$ | $`\color{yellow}7.68\mathrm e\text-08`$ | sym7    | $`\color{yellow}1.93\mathrm e\text-12`$ | $`\color{yellow}1.93\mathrm e\text-12`$ | $`\color{yellow}9.48\mathrm e\text-08`$ |
| sym8    | $`\color{yellow}1.56\mathrm e\text-12`$ | $`\color{yellow}1.56\mathrm e\text-12`$ | $`\color{red}1.48\mathrm e\text-07`$    | sym9    | $`\color{yellow}1.78\mathrm e\text-14`$ | $`\color{yellow}1.77\mathrm e\text-14`$ | $`\color{red}1.81\mathrm e\text-07`$    |

### Numerical accuracy

Blackhole P150b, FP32 standard normal inputs, all eight modes. Each error is the maximum of
`max(abs(output − reference)) / max(1, max(abs(reference)))` across bands and sizes against
PyWavelets FP64. The sweep predates the 2D `smooth` correction.

- 1D lengths: 257, 65,537 and 1,000,003.
- 2D shapes: 33 × 35, 130 × 97 and 515 × 517.

Green < 1e−6 · Yellow 1e−6 to < 1e−5 · Red ≥ 1e−5

| Wavelet | Filter length | Lifting steps | 1D DWT                                   | 1D IDWT                                  | 2D DWT                                   | 2D IDWT                                  |
| ------- | ------------- | ------------- | ---------------------------------------- | ---------------------------------------- | ---------------------------------------- | ---------------------------------------- |
| bior1.1 | 2             | 2             | $`\color{green}1.108\mathrm e\text-07`$  | $`\color{green}1.009\mathrm e\text-07`$  | $`\color{green}1.887\mathrm e\text-07`$  | $`\color{green}1.076\mathrm e\text-07`$  |
| bior1.3 | 6             | 2             | $`\color{green}1.376\mathrm e\text-07`$  | $`\color{green}1.097\mathrm e\text-07`$  | $`\color{green}2.125\mathrm e\text-07`$  | $`\color{green}2.510\mathrm e\text-07`$  |
| bior1.5 | 10            | 2             | $`\color{green}1.724\mathrm e\text-07`$  | $`\color{green}1.175\mathrm e\text-07`$  | $`\color{green}2.771\mathrm e\text-07`$  | $`\color{green}2.574\mathrm e\text-07`$  |
| bior2.2 | 6             | 2             | $`\color{green}1.077\mathrm e\text-07`$  | $`\color{green}1.097\mathrm e\text-07`$  | $`\color{green}2.079\mathrm e\text-07`$  | $`\color{green}2.059\mathrm e\text-07`$  |
| bior2.4 | 10            | 2             | $`\color{green}1.273\mathrm e\text-07`$  | $`\color{green}1.097\mathrm e\text-07`$  | $`\color{green}3.081\mathrm e\text-07`$  | $`\color{green}2.059\mathrm e\text-07`$  |
| bior2.6 | 14            | 2             | $`\color{green}1.765\mathrm e\text-07`$  | $`\color{green}1.282\mathrm e\text-07`$  | $`\color{green}4.157\mathrm e\text-07`$  | $`\color{green}2.059\mathrm e\text-07`$  |
| bior2.8 | 18            | 2             | $`\color{green}1.759\mathrm e\text-07`$  | $`\color{green}1.646\mathrm e\text-07`$  | $`\color{green}4.157\mathrm e\text-07`$  | $`\color{green}2.574\mathrm e\text-07`$  |
| bior3.1 | 4             | 3             | $`\color{green}1.147\mathrm e\text-07`$  | $`\color{green}1.800\mathrm e\text-07`$  | $`\color{green}2.341\mathrm e\text-07`$  | $`\color{green}2.317\mathrm e\text-07`$  |
| bior3.3 | 8             | 3             | $`\color{green}1.570\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{green}2.578\mathrm e\text-07`$  | $`\color{green}2.493\mathrm e\text-07`$  |
| bior3.5 | 12            | 3             | $`\color{green}1.801\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{green}3.532\mathrm e\text-07`$  | $`\color{green}2.188\mathrm e\text-07`$  |
| bior3.7 | 16            | 3             | $`\color{green}2.005\mathrm e\text-07`$  | $`\color{green}1.920\mathrm e\text-07`$  | $`\color{green}3.950\mathrm e\text-07`$  | $`\color{green}2.660\mathrm e\text-07`$  |
| bior3.9 | 20            | 3             | $`\color{green}2.967\mathrm e\text-07`$  | $`\color{green}2.743\mathrm e\text-07`$  | $`\color{green}7.879\mathrm e\text-07`$  | $`\color{green}3.183\mathrm e\text-07`$  |
| bior4.4 | 10            | 4             | $`\color{green}2.827\mathrm e\text-07`$  | $`\color{green}3.291\mathrm e\text-07`$  | $`\color{yellow}1.073\mathrm e\text-06`$ | $`\color{green}3.945\mathrm e\text-07`$  |
| bior5.5 | 12            | 5             | $`\color{yellow}1.147\mathrm e\text-06`$ | $`\color{green}6.034\mathrm e\text-07`$  | $`\color{yellow}4.815\mathrm e\text-06`$ | $`\color{yellow}1.133\mathrm e\text-06`$ |
| bior6.8 | 18            | 6             | $`\color{green}3.159\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}1.353\mathrm e\text-06`$ | $`\color{green}2.869\mathrm e\text-07`$  |
| coif1   | 6             | 4             | $`\color{green}1.589\mathrm e\text-07`$  | $`\color{green}1.282\mathrm e\text-07`$  | $`\color{green}2.750\mathrm e\text-07`$  | $`\color{green}2.574\mathrm e\text-07`$  |
| coif10  | 60            | 31            | $`\color{yellow}6.433\mathrm e\text-06`$ | $`\color{green}6.446\mathrm e\text-07`$  | $`\color{red}2.805\mathrm e\text-05`$    | $`\color{yellow}3.564\mathrm e\text-06`$ |
| coif11  | 66            | 34            | $`\color{yellow}6.882\mathrm e\text-06`$ | $`\color{green}4.114\mathrm e\text-07`$  | $`\color{red}3.958\mathrm e\text-05`$    | $`\color{yellow}3.758\mathrm e\text-06`$ |
| coif12  | 72            | 37            | $`\color{red}1.340\mathrm e\text-05`$    | $`\color{yellow}1.193\mathrm e\text-06`$ | $`\color{red}7.295\mathrm e\text-05`$    | $`\color{yellow}4.736\mathrm e\text-06`$ |
| coif13  | 78            | 40            | $`\color{red}1.995\mathrm e\text-05`$    | $`\color{yellow}1.881\mathrm e\text-06`$ | $`\color{red}9.516\mathrm e\text-05`$    | $`\color{red}1.138\mathrm e\text-05`$    |
| coif14  | 84            | 43            | $`\color{yellow}5.551\mathrm e\text-06`$ | $`\color{green}7.131\mathrm e\text-07`$  | $`\color{red}2.214\mathrm e\text-05`$    | $`\color{yellow}2.252\mathrm e\text-06`$ |
| coif15  | 90            | 46            | $`\color{red}3.324\mathrm e\text-05`$    | $`\color{yellow}2.907\mathrm e\text-06`$ | $`\color{red}1.378\mathrm e\text-04`$    | $`\color{red}1.899\mathrm e\text-05`$    |
| coif16  | 96            | 49            | $`\color{red}1.581\mathrm e\text-05`$    | $`\color{yellow}1.481\mathrm e\text-06`$ | $`\color{red}6.342\mathrm e\text-05`$    | $`\color{yellow}6.609\mathrm e\text-06`$ |
| coif17  | 102           | 52            | $`\color{red}3.928\mathrm e\text-05`$    | $`\color{yellow}3.612\mathrm e\text-06`$ | $`\color{red}1.844\mathrm e\text-04`$    | $`\color{red}1.884\mathrm e\text-05`$    |
| coif2   | 12            | 7             | $`\color{green}2.719\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}1.289\mathrm e\text-06`$ | $`\color{green}2.152\mathrm e\text-07`$  |
| coif3   | 18            | 10            | $`\color{green}5.447\mathrm e\text-07`$  | $`\color{green}1.646\mathrm e\text-07`$  | $`\color{yellow}2.127\mathrm e\text-06`$ | $`\color{green}3.603\mathrm e\text-07`$  |
| coif4   | 24            | 13            | $`\color{green}5.752\mathrm e\text-07`$  | $`\color{green}2.057\mathrm e\text-07`$  | $`\color{yellow}1.686\mathrm e\text-06`$ | $`\color{green}3.724\mathrm e\text-07`$  |
| coif5   | 30            | 16            | $`\color{green}8.189\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}5.224\mathrm e\text-06`$ | $`\color{green}3.945\mathrm e\text-07`$  |
| coif6   | 36            | 19            | $`\color{green}7.965\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{red}1.243\mathrm e\text-05`$    | $`\color{green}6.692\mathrm e\text-07`$  |
| coif7   | 42            | 22            | $`\color{yellow}1.749\mathrm e\text-06`$ | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}9.238\mathrm e\text-06`$ | $`\color{green}8.511\mathrm e\text-07`$  |
| coif8   | 48            | 25            | $`\color{yellow}2.285\mathrm e\text-06`$ | $`\color{green}2.351\mathrm e\text-07`$  | $`\color{yellow}9.688\mathrm e\text-06`$ | $`\color{yellow}1.990\mathrm e\text-06`$ |
| coif9   | 54            | 28            | $`\color{yellow}5.578\mathrm e\text-06`$ | $`\color{green}4.526\mathrm e\text-07`$  | $`\color{red}1.782\mathrm e\text-05`$    | $`\color{yellow}4.196\mathrm e\text-06`$ |
| db1     | 2             | 2             | $`\color{green}1.108\mathrm e\text-07`$  | $`\color{green}1.009\mathrm e\text-07`$  | $`\color{green}1.887\mathrm e\text-07`$  | $`\color{green}1.076\mathrm e\text-07`$  |
| db10    | 20            | 11            | $`\color{green}2.416\mathrm e\text-07`$  | $`\color{green}1.646\mathrm e\text-07`$  | $`\color{yellow}1.989\mathrm e\text-06`$ | $`\color{green}4.788\mathrm e\text-07`$  |
| db11    | 22            | 12            | $`\color{green}2.498\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}1.860\mathrm e\text-06`$ | $`\color{green}4.662\mathrm e\text-07`$  |
| db12    | 24            | 13            | $`\color{green}4.611\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}2.210\mathrm e\text-06`$ | $`\color{yellow}1.470\mathrm e\text-06`$ |
| db13    | 26            | 14            | $`\color{green}5.811\mathrm e\text-07`$  | $`\color{green}1.783\mathrm e\text-07`$  | $`\color{yellow}3.234\mathrm e\text-06`$ | $`\color{yellow}1.004\mathrm e\text-06`$ |
| db14    | 28            | 15            | $`\color{green}4.425\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}2.557\mathrm e\text-06`$ | $`\color{yellow}2.224\mathrm e\text-06`$ |
| db15    | 30            | 16            | $`\color{green}3.877\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}4.344\mathrm e\text-06`$ | $`\color{green}6.097\mathrm e\text-07`$  |
| db16    | 32            | 17            | $`\color{green}6.769\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}3.237\mathrm e\text-06`$ | $`\color{green}9.089\mathrm e\text-07`$  |
| db17    | 34            | 18            | $`\color{green}9.473\mathrm e\text-07`$  | $`\color{green}2.778\mathrm e\text-07`$  | $`\color{yellow}3.673\mathrm e\text-06`$ | $`\color{green}6.455\mathrm e\text-07`$  |
| db18    | 36            | 19            | $`\color{yellow}1.147\mathrm e\text-06`$ | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}4.747\mathrm e\text-06`$ | $`\color{yellow}2.439\mathrm e\text-06`$ |
| db19    | 38            | 20            | $`\color{green}8.667\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}4.057\mathrm e\text-06`$ | $`\color{yellow}1.148\mathrm e\text-06`$ |
| db2     | 4             | 3             | $`\color{green}1.228\mathrm e\text-07`$  | $`\color{green}1.282\mathrm e\text-07`$  | $`\color{green}2.254\mathrm e\text-07`$  | $`\color{green}2.152\mathrm e\text-07`$  |
| db20    | 40            | 21            | $`\color{green}6.137\mathrm e\text-07`$  | $`\color{green}1.923\mathrm e\text-07`$  | $`\color{yellow}5.682\mathrm e\text-06`$ | $`\color{yellow}2.385\mathrm e\text-06`$ |
| db21    | 42            | 22            | $`\color{green}9.906\mathrm e\text-07`$  | $`\color{green}4.274\mathrm e\text-07`$  | $`\color{yellow}3.444\mathrm e\text-06`$ | $`\color{yellow}1.829\mathrm e\text-06`$ |
| db22    | 44            | 23            | $`\color{yellow}1.312\mathrm e\text-06`$ | $`\color{green}3.633\mathrm e\text-07`$  | $`\color{yellow}8.341\mathrm e\text-06`$ | $`\color{yellow}1.542\mathrm e\text-06`$ |
| db23    | 46            | 24            | $`\color{yellow}1.585\mathrm e\text-06`$ | $`\color{green}4.648\mathrm e\text-07`$  | $`\color{yellow}5.815\mathrm e\text-06`$ | $`\color{yellow}2.582\mathrm e\text-06`$ |
| db24    | 48            | 25            | $`\color{yellow}2.067\mathrm e\text-06`$ | $`\color{green}3.099\mathrm e\text-07`$  | $`\color{red}1.002\mathrm e\text-05`$    | $`\color{yellow}4.877\mathrm e\text-06`$ |
| db25    | 50            | 26            | $`\color{green}7.915\mathrm e\text-07`$  | $`\color{green}2.992\mathrm e\text-07`$  | $`\color{yellow}6.776\mathrm e\text-06`$ | $`\color{yellow}2.475\mathrm e\text-06`$ |
| db26    | 52            | 27            | $`\color{yellow}2.626\mathrm e\text-06`$ | $`\color{green}4.915\mathrm e\text-07`$  | $`\color{yellow}9.326\mathrm e\text-06`$ | $`\color{yellow}3.407\mathrm e\text-06`$ |
| db27    | 54            | 28            | $`\color{yellow}1.739\mathrm e\text-06`$ | $`\color{green}4.435\mathrm e\text-07`$  | $`\color{red}1.043\mathrm e\text-05`$    | $`\color{yellow}3.120\mathrm e\text-06`$ |
| db28    | 56            | 29            | $`\color{yellow}2.479\mathrm e\text-06`$ | $`\color{green}3.920\mathrm e\text-07`$  | $`\color{red}1.032\mathrm e\text-05`$    | $`\color{yellow}6.133\mathrm e\text-06`$ |
| db29    | 58            | 30            | $`\color{red}1.008\mathrm e\text-05`$    | $`\color{yellow}5.017\mathrm e\text-06`$ | $`\color{red}4.187\mathrm e\text-05`$    | $`\color{red}2.177\mathrm e\text-05`$    |
| db3     | 6             | 4             | $`\color{green}2.347\mathrm e\text-07`$  | $`\color{green}1.783\mathrm e\text-07`$  | $`\color{green}3.640\mathrm e\text-07`$  | $`\color{green}2.869\mathrm e\text-07`$  |
| db30    | 60            | 31            | $`\color{red}3.002\mathrm e\text-05`$    | $`\color{yellow}5.129\mathrm e\text-06`$ | $`\color{red}1.392\mathrm e\text-04`$    | $`\color{red}4.894\mathrm e\text-05`$    |
| db31    | 62            | 32            | $`\color{yellow}6.017\mathrm e\text-06`$ | $`\color{green}9.724\mathrm e\text-07`$  | $`\color{red}3.005\mathrm e\text-05`$    | $`\color{red}1.427\mathrm e\text-05`$    |
| db32    | 64            | 33            | $`\color{yellow}1.953\mathrm e\text-06`$ | $`\color{green}3.313\mathrm e\text-07`$  | $`\color{red}1.406\mathrm e\text-05`$    | $`\color{yellow}4.398\mathrm e\text-06`$ |
| db33    | 66            | 34            | $`\color{yellow}1.991\mathrm e\text-06`$ | $`\color{green}3.099\mathrm e\text-07`$  | $`\color{red}1.341\mathrm e\text-05`$    | $`\color{yellow}5.320\mathrm e\text-06`$ |
| db34    | 68            | 35            | $`\color{yellow}9.521\mathrm e\text-06`$ | $`\color{yellow}1.421\mathrm e\text-06`$ | $`\color{red}4.954\mathrm e\text-05`$    | $`\color{red}3.502\mathrm e\text-05`$    |
| db35    | 70            | 36            | $`\color{yellow}3.638\mathrm e\text-06`$ | $`\color{green}5.129\mathrm e\text-07`$  | $`\color{red}1.610\mathrm e\text-05`$    | $`\color{yellow}4.734\mathrm e\text-06`$ |
| db36    | 72            | 37            | $`\color{yellow}8.267\mathrm e\text-06`$ | $`\color{yellow}1.165\mathrm e\text-06`$ | $`\color{red}2.765\mathrm e\text-05`$    | $`\color{red}3.350\mathrm e\text-05`$    |
| db37    | 74            | 38            | $`\color{red}1.100\mathrm e\text-05`$    | $`\color{yellow}3.751\mathrm e\text-06`$ | $`\color{red}5.931\mathrm e\text-05`$    | $`\color{red}5.259\mathrm e\text-05`$    |
| db38    | 76            | 39            | $`\color{yellow}3.414\mathrm e\text-06`$ | $`\color{green}4.007\mathrm e\text-07`$  | $`\color{red}1.203\mathrm e\text-05`$    | $`\color{yellow}7.890\mathrm e\text-06`$ |
| db4     | 8             | 5             | $`\color{green}1.634\mathrm e\text-07`$  | $`\color{green}1.646\mathrm e\text-07`$  | $`\color{yellow}1.042\mathrm e\text-06`$ | $`\color{green}2.869\mathrm e\text-07`$  |
| db5     | 10            | 6             | $`\color{green}1.555\mathrm e\text-07`$  | $`\color{green}1.646\mathrm e\text-07`$  | $`\color{green}5.207\mathrm e\text-07`$  | $`\color{green}5.054\mathrm e\text-07`$  |
| db6     | 12            | 7             | $`\color{green}1.579\mathrm e\text-07`$  | $`\color{green}1.646\mathrm e\text-07`$  | $`\color{yellow}1.338\mathrm e\text-06`$ | $`\color{green}2.869\mathrm e\text-07`$  |
| db7     | 14            | 8             | $`\color{green}2.616\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}1.114\mathrm e\text-06`$ | $`\color{green}3.724\mathrm e\text-07`$  |
| db8     | 16            | 9             | $`\color{green}1.938\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{green}7.179\mathrm e\text-07`$  | $`\color{green}3.475\mathrm e\text-07`$  |
| db9     | 18            | 10            | $`\color{green}3.614\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}1.824\mathrm e\text-06`$ | $`\color{yellow}1.219\mathrm e\text-06`$ |
| dmey    | 62            | 31            | $`\color{red}8.008\mathrm e\text+00`$    | $`\color{red}6.648\mathrm e\text-01`$    | $`\color{red}3.828\mathrm e\text+02`$    | $`\color{red}1.128\mathrm e\text+00`$    |
| haar    | 2             | 2             | $`\color{green}1.108\mathrm e\text-07`$  | $`\color{green}1.009\mathrm e\text-07`$  | $`\color{green}1.887\mathrm e\text-07`$  | $`\color{green}1.076\mathrm e\text-07`$  |
| rbio1.1 | 2             | 2             | $`\color{green}1.108\mathrm e\text-07`$  | $`\color{green}1.009\mathrm e\text-07`$  | $`\color{green}1.887\mathrm e\text-07`$  | $`\color{green}1.076\mathrm e\text-07`$  |
| rbio1.3 | 6             | 2             | $`\color{green}1.673\mathrm e\text-07`$  | $`\color{green}1.097\mathrm e\text-07`$  | $`\color{green}2.962\mathrm e\text-07`$  | $`\color{green}2.152\mathrm e\text-07`$  |
| rbio1.5 | 10            | 2             | $`\color{green}1.785\mathrm e\text-07`$  | $`\color{green}1.282\mathrm e\text-07`$  | $`\color{green}6.423\mathrm e\text-07`$  | $`\color{green}2.152\mathrm e\text-07`$  |
| rbio2.2 | 6             | 2             | $`\color{green}1.321\mathrm e\text-07`$  | $`\color{green}1.097\mathrm e\text-07`$  | $`\color{green}2.973\mathrm e\text-07`$  | $`\color{green}1.614\mathrm e\text-07`$  |
| rbio2.4 | 10            | 2             | $`\color{green}1.620\mathrm e\text-07`$  | $`\color{green}1.097\mathrm e\text-07`$  | $`\color{green}7.668\mathrm e\text-07`$  | $`\color{green}2.059\mathrm e\text-07`$  |
| rbio2.6 | 14            | 2             | $`\color{green}3.941\mathrm e\text-07`$  | $`\color{green}1.282\mathrm e\text-07`$  | $`\color{green}8.847\mathrm e\text-07`$  | $`\color{green}2.152\mathrm e\text-07`$  |
| rbio2.8 | 18            | 2             | $`\color{green}3.178\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}1.331\mathrm e\text-06`$ | $`\color{green}2.574\mathrm e\text-07`$  |
| rbio3.1 | 4             | 3             | $`\color{green}1.179\mathrm e\text-07`$  | $`\color{green}1.440\mathrm e\text-07`$  | $`\color{green}3.143\mathrm e\text-07`$  | $`\color{green}3.945\mathrm e\text-07`$  |
| rbio3.3 | 8             | 3             | $`\color{green}2.260\mathrm e\text-07`$  | $`\color{green}1.886\mathrm e\text-07`$  | $`\color{green}5.581\mathrm e\text-07`$  | $`\color{green}3.586\mathrm e\text-07`$  |
| rbio3.5 | 12            | 3             | $`\color{green}4.648\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}1.314\mathrm e\text-06`$ | $`\color{green}2.869\mathrm e\text-07`$  |
| rbio3.7 | 16            | 3             | $`\color{green}3.937\mathrm e\text-07`$  | $`\color{green}2.537\mathrm e\text-07`$  | $`\color{yellow}2.109\mathrm e\text-06`$ | $`\color{green}3.475\mathrm e\text-07`$  |
| rbio3.9 | 20            | 3             | $`\color{green}4.875\mathrm e\text-07`$  | $`\color{green}2.537\mathrm e\text-07`$  | $`\color{yellow}2.975\mathrm e\text-06`$ | $`\color{green}3.217\mathrm e\text-07`$  |
| rbio4.4 | 10            | 4             | $`\color{green}3.068\mathrm e\text-07`$  | $`\color{green}2.880\mathrm e\text-07`$  | $`\color{yellow}1.542\mathrm e\text-06`$ | $`\color{green}4.304\mathrm e\text-07`$  |
| rbio5.5 | 12            | 5             | $`\color{green}5.720\mathrm e\text-07`$  | $`\color{green}6.091\mathrm e\text-07`$  | $`\color{yellow}2.284\mathrm e\text-06`$ | $`\color{green}6.993\mathrm e\text-07`$  |
| rbio6.8 | 18            | 6             | $`\color{green}8.053\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}2.151\mathrm e\text-06`$ | $`\color{green}3.586\mathrm e\text-07`$  |
| sym10   | 20            | 11            | $`\color{green}5.689\mathrm e\text-07`$  | $`\color{green}2.885\mathrm e\text-07`$  | $`\color{yellow}3.433\mathrm e\text-06`$ | $`\color{green}9.266\mathrm e\text-07`$  |
| sym11   | 22            | 12            | $`\color{green}6.484\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}2.099\mathrm e\text-06`$ | $`\color{green}3.346\mathrm e\text-07`$  |
| sym12   | 24            | 13            | $`\color{green}6.808\mathrm e\text-07`$  | $`\color{green}2.622\mathrm e\text-07`$  | $`\color{yellow}2.789\mathrm e\text-06`$ | $`\color{yellow}1.081\mathrm e\text-06`$ |
| sym13   | 26            | 14            | $`\color{green}9.710\mathrm e\text-07`$  | $`\color{green}2.565\mathrm e\text-07`$  | $`\color{yellow}3.542\mathrm e\text-06`$ | $`\color{green}3.603\mathrm e\text-07`$  |
| sym14   | 28            | 15            | $`\color{yellow}1.246\mathrm e\text-06`$ | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}3.903\mathrm e\text-06`$ | $`\color{green}3.603\mathrm e\text-07`$  |
| sym15   | 30            | 16            | $`\color{green}9.639\mathrm e\text-07`$  | $`\color{green}2.349\mathrm e\text-07`$  | $`\color{yellow}3.098\mathrm e\text-06`$ | $`\color{green}4.633\mathrm e\text-07`$  |
| sym16   | 32            | 17            | $`\color{yellow}1.214\mathrm e\text-06`$ | $`\color{green}2.743\mathrm e\text-07`$  | $`\color{yellow}8.580\mathrm e\text-06`$ | $`\color{green}4.788\mathrm e\text-07`$  |
| sym17   | 34            | 18            | $`\color{yellow}4.587\mathrm e\text-06`$ | $`\color{green}2.743\mathrm e\text-07`$  | $`\color{yellow}8.054\mathrm e\text-06`$ | $`\color{green}5.148\mathrm e\text-07`$  |
| sym18   | 36            | 19            | $`\color{yellow}2.989\mathrm e\text-06`$ | $`\color{green}3.291\mathrm e\text-07`$  | $`\color{red}1.162\mathrm e\text-05`$    | $`\color{green}7.173\mathrm e\text-07`$  |
| sym19   | 38            | 20            | $`\color{yellow}2.117\mathrm e\text-06`$ | $`\color{green}6.583\mathrm e\text-07`$  | $`\color{red}1.169\mathrm e\text-05`$    | $`\color{yellow}1.219\mathrm e\text-06`$ |
| sym2    | 4             | 3             | $`\color{green}1.228\mathrm e\text-07`$  | $`\color{green}1.282\mathrm e\text-07`$  | $`\color{green}2.254\mathrm e\text-07`$  | $`\color{green}2.152\mathrm e\text-07`$  |
| sym20   | 40            | 21            | $`\color{yellow}1.617\mathrm e\text-06`$ | $`\color{green}2.565\mathrm e\text-07`$  | $`\color{yellow}8.471\mathrm e\text-06`$ | $`\color{green}6.859\mathrm e\text-07`$  |
| sym3    | 6             | 4             | $`\color{green}2.347\mathrm e\text-07`$  | $`\color{green}1.783\mathrm e\text-07`$  | $`\color{green}3.640\mathrm e\text-07`$  | $`\color{green}2.869\mathrm e\text-07`$  |
| sym4    | 8             | 5             | $`\color{green}1.494\mathrm e\text-07`$  | $`\color{green}1.234\mathrm e\text-07`$  | $`\color{green}4.798\mathrm e\text-07`$  | $`\color{green}2.128\mathrm e\text-07`$  |
| sym5    | 10            | 6             | $`\color{green}1.617\mathrm e\text-07`$  | $`\color{green}1.371\mathrm e\text-07`$  | $`\color{green}7.287\mathrm e\text-07`$  | $`\color{green}2.152\mathrm e\text-07`$  |
| sym6    | 12            | 7             | $`\color{green}3.579\mathrm e\text-07`$  | $`\color{green}1.710\mathrm e\text-07`$  | $`\color{yellow}1.515\mathrm e\text-06`$ | $`\color{green}4.662\mathrm e\text-07`$  |
| sym7    | 14            | 8             | $`\color{green}3.412\mathrm e\text-07`$  | $`\color{green}1.920\mathrm e\text-07`$  | $`\color{yellow}1.105\mathrm e\text-06`$ | $`\color{green}3.603\mathrm e\text-07`$  |
| sym8    | 16            | 9             | $`\color{green}2.383\mathrm e\text-07`$  | $`\color{green}2.137\mathrm e\text-07`$  | $`\color{yellow}1.931\mathrm e\text-06`$ | $`\color{green}7.447\mathrm e\text-07`$  |
| sym9    | 18            | 10            | $`\color{green}5.991\mathrm e\text-07`$  | $`\color{green}2.194\mathrm e\text-07`$  | $`\color{yellow}2.284\mathrm e\text-06`$ | $`\color{green}3.603\mathrm e\text-07`$  |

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
