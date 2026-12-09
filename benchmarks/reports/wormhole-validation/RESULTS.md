# Wormhole validation of `refactor/flat-only`: results

Status: **in progress** (steps 0–2 done; pytest and sweeps running).

## 1. Verdict

**Does not work.** No `ttwt` operation runs on Wormhole: the compute kernel's MATH thread fails to
JIT-compile at `src/ttwt/device/kernels/compute/lwt_compute.cpp:305` (Blackhole-only 5-operand
`TT_ZEROACC`; Wormhole's macro takes 3). Every scheme, 1D and 2D, forward and inverse, is affected.

## 2. Machine and commit

| Item | Value |
|---|---|
| Commit tested | `155593f` (`origin/refactor/flat-only`, descends from 74a3424); `src/`, `bindings/`, `python/`, `tests/` unchanged since 74a3424 |
| TT-Metal submodule | `de546d3b146758714d900f11b218c8f9c805f410` (v0.79.0-rc2), as pinned |
| Board | 1 × Wormhole B0 **n150 L** (PCI 0000:41:00.0), DRAM 12G, PCIe Gen4 x16 |
| Worker grid | `compute_with_storage_grid_size()` = **8×8** (Blackhole p150b: 11×10); `device.arch()` = `WORMHOLE_B0` |
| Firmware | FW bundle 19.17.1.0, CM FW 2.44.0.0 (2026-07-22), ETH FW 7.5.0, DM BL 129.2.0.0, DM app 5.12.0.0, tt-flash 0.3.6.5 |
| KMD | TT-KMD 2.11.0 |
| tt-smi | 6.7.0 (tt_umd 0.9.12, pyluwen 0.10.0). Reset: `tt-smi -r` (no target = all devices); tested on the idle board, exit 0, so the watchdog default `RESET_CMD` is used |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-149-generic, x86_64, 96 CPUs, 503 GB RAM |
| Python | CPython 3.10.12 (`/usr/bin/python3.10` venv); numpy 1.26.4, PyWavelets 1.8.0, torch 2.14.1+cpu |
| Compilers | clang 20.1.8 (host), g++-12 12.3.0, SFPI riscv-tt-elf-g++ 15.1.0 (tenstorrent/sfpi 7.78.0) |
| CMake / Ninja | 4.2.3 (pip) / pip `ninja` |

No extra Python packages were needed beyond the handoff list.

## 3. Build

`cmake -S . -B build-wh -G Ninja -DCMAKE_BUILD_TYPE=Release -DTT_WAVELET_TT_METAL_MODE=SUBMODULE
-DTT_WAVELET_BUILD_PYTHON=ON` with `CC=clang-20 CXX=clang++-20`: configure OK (194 s, CPM
downloads included), build OK, 3028/3028 steps in 5 min 26 s on 96 cores, 0 compiler warnings.
`ttwt` and `ttnn` import from `build-wh/python`.

## 4. Smoke test

Handoff script (`haar`, `bior3.9`, `coif17`, 4097 samples, `symmetric`): **JIT compile error** on
the first call (`haar`), so no numbers. Log: [logs/smoke.txt](logs/smoke.txt).

```
lwt_compute.cpp:305:61: error: macro 'TT_ZEROACC' passed 5 arguments, but takes just 3
  305 |         TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, face);
tt_llk_wormhole_b0/common/inc/ckernel_ops.h:961:9: note: macro 'TT_ZEROACC' defined here
  961 | #define TT_ZEROACC(clear_mode, AddrMode, dst) ...
lwt_compute.cpp:305:9: error: 'TT_ZEROACC' was not declared in this scope [-Wtemplate-body]
```

To see which operations it blocks, [smoke_matrix.py](smoke_matrix.py) runs `haar`, `bior3.9`, `coif17`
× 1D (4097) / 2D (33×35) × forward / inverse with `symmetric`: all 12 fail with this same error
([logs/smoke-matrix.txt](logs/smoke-matrix.txt)). It does not depend on the scheme: the call is a
preprocessor arity error, so the MATH TU fails for every template instantiation, aligned-tap or
not.

What did compile for Wormhole (ELF present in the JIT cache for every failing `lwt_compute`
variant): `trisc0` (UNPACK, including `unpack_dest_tile`'s THCON register writes,
`lwt_compute.cpp:223-291`), `trisc2` (PACK), and the `lwt_reader`, `lwt_writer`, `lwt_2d_reader`,
`lwt_2d_writer` dataflow kernels (`stick_cache.hpp` Wormhole branch). Only `trisc1` (MATH) fails.
Because the MATH TU stops at this error, whether the rest of it compiles on Wormhole is unknown:
in particular `horizontal_stencil_sfpi.h` (aligned-tap `SFPLOADMACRO`/`SFPCONFIG` schedule and the
Wormhole lane-rotation branch) and `lwt_sfpi_common.h` are untested.
