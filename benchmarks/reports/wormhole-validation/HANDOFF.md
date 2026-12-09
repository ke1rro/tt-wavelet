# Handoff: validate the flat-frame kernels of `refactor/flat-only` on Wormhole

## Goal

Find out whether `refactor/flat-only` builds, JIT-compiles its kernels and gives correct results on
a Wormhole B0 board (n150 or n300), for every wavelet scheme and every boundary mode. Report a
verdict with evidence. This is a validation task:

- **Do:** build, run the tests and sweeps below, diff against the Blackhole baseline, triage each
  failure class down to the smallest failing case and the kernel or host check responsible.
- **Don't:** change anything under `src/`, `bindings/`, `tests/` or `python/`, tune performance,
  or loosen any tolerance. Report fixes as proposals.

## Why Wormhole is at risk

`refactor/flat-only` (from 8716319) made the flat-frame lifting path the only implementation. On
`perf/blackhole` that path ran **only on Blackhole**
(`architecture == tt::ARCH::BLACKHOLE` gates in both operation files), and Wormhole used the legacy
kernels. The refactor deleted the legacy kernels, the Wormhole architecture policy and the Wormhole
32×16 datacopy LLK, and added no architecture check. On Wormhole the flat kernels are now
JIT-compiled and run as-is. They have never run on Wormhole.

Code most likely to break, in order:

| Where | What | Wormhole concern |
|---|---|---|
| `src/ttwt/device/kernels/compute/lwt_compute.cpp:223-291` | `unpack_dest_tile`: unpacks straight to DEST by writing THCON config registers (`THCON_SEC0_REG3_Base_*`, `THCON_SEC0_REG5_Dest_cntx*`, `REG2_Unpack_if_sel_cntx*`), with `TT_SETADCXX` X-start for shifted tap windows | Register names, fields and context handling may differ; may fail to compile or unpack the wrong window |
| `lwt_compute.cpp:195-216` | Pipelined UNPACK/MATH/PACK through semaphores `FPU_SFPU` and `UNPACK_MATH_DONE`, with a Blackhole-only ZEROACC/DstRowValid workaround | Hang if the handshake behaves differently; wrong data if DEST validity differs |
| `src/ttwt/device/kernels/sfpi/horizontal_stencil_sfpi.h:177-330` | Aligned-tap path (K ≤ 3) using `SFPLOADMACRO` / `SFPCONFIG` macro schedules, `ADDR_MOD_6/7` | Comment says "Blackhole"; Wormhole's SFPLOADMACRO and SFPCONFIG semantics differ |
| `horizontal_stencil_sfpi.h:38-68` | Lane rotation (`SFPSHFT2` SUBVEC_SHFLROR1) with `ARCH_WORMHOLE` / `ARCH_BLACKHOLE` branches | Has a Wormhole branch, never executed |
| `src/ttwt/device/kernels/sfpi/lwt_sfpi_common.h:28-36` | `_lwt_clear_addr_mod_base_` | Wormhole branch exists, never executed |
| `src/ttwt/device/kernels/primitives/stick_cache.hpp:17-28` | Reader stick cache | Wormhole branch exists, never executed |
| `src/ttwt/device/wavelet_{1d,2d}_operation_impl.cpp` | Host planning against the L1 budget and worker grid read from the device | Wormhole has less L1 and fewer cores; expect different plans. A TT_FATAL "does not fit the per-core L1 frame budget" on an input that fits on Blackhole is a finding |

## Ground rules

- Start from `origin/refactor/flat-only` at 74a3424 or later. Record the exact commit.
- Commit results only under `benchmarks/reports/wormhole-validation/`, to `refactor/flat-only`.
  Run `git pull --rebase` before each push. Push after each step that produces results; the
  machine may be reset without warning.
- The repository is public, so cloning needs no credentials. Pushing does: ask the user to run
  `gh auth login` on the machine as ke1rro, or to provide a token.
- Commits: author `ke1rro <nikitalenyk2@gmail.com>`, one-line conventional messages (for example
  `test(wormhole): add n150 pytest results`), **no** `Co-Authored-By` or other AI trailer.
- Never stage `build-*/`, `.cpmcache/`, or the reference checkouts `wavelets/`,
  `wavelets-paper/`, `tt-isa-documentation/` if they exist next to or inside the checkout.
- Never label host wall time as device time. No performance numbers are needed for this task.

## Step 0: machine record

Record in `RESULTS.md`:
- board model (n150 / n300) and count;
- `tt-smi` firmware and KMD versions;
- OS, Python and clang versions;
- worker grid (`device.compute_with_storage_grid_size()` from `ttnn`).

Check how this `tt-smi` resets a board (`tt-smi --help`). The sweep watchdog uses
`RESET_CMD`, default `tt-smi -r`.

## Step 1: build

Prerequisites (README "Development"):
- Ubuntu 22.04, CPython 3.10;
- clang-20, the GCC 12 C++ toolchain, Ninja, pkg-config;
- `libhwloc-dev`, `libnuma-dev`, `libcapstone-dev`.

```bash
git clone --recurse-submodules -b refactor/flat-only https://github.com/ke1rro/tt-wavelet.git
cd tt-wavelet
test "$(git -C third_party/tt-metal rev-parse HEAD)" = de546d3b146758714d900f11b218c8f9c805f410

python3.10 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install cmake==4.2.3 ninja numpy==1.26.4 PyWavelets==1.8.0 pytest pytest-timeout \
    loguru networkx graphviz
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Blackhole run: 2.14.1+cpu

CC=clang-20 CXX=clang++-20 cmake -S . -B build-wh -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DTT_WAVELET_TT_METAL_MODE=SUBMODULE \
    -DTT_WAVELET_BUILD_PYTHON=ON
cmake --build build-wh -j"$(nproc)"      # builds TT-Metal from the submodule: allow 1-2 hours
```

If a TTNN Python import later fails on a missing package, install it and note it in `RESULTS.md`.

Environment for every later step:

```bash
unset LD_LIBRARY_PATH TT_METAL_HOME
export PYTHONPATH=$PWD/build-wh/python
export TT_METAL_RUNTIME_ROOT=$PWD/third_party/tt-metal      # contains runtime/sfpi after the build
export TT_LOGGER_LEVEL=error
python -c "import ttnn, ttwt; print(ttwt.__file__)"           # must point into build-wh/python
```

Record the configure and build result. A build failure is a finding; report the first error.

## Step 2: smoke test (first kernel JIT on Wormhole)

```bash
timeout 900 python - <<'EOF'
import numpy as np, pywt, torch, ttnn, ttwt
dev = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), physical_device_ids=[0])
print("grid", dev.compute_with_storage_grid_size())
x = np.random.default_rng(0).standard_normal(4097).astype(np.float32)
for w in ("haar", "bior3.9", "coif17"):
    a, d = ttwt.dwt(ttnn.from_torch(torch.from_numpy(x), dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT, device=dev), w, boundary_mode="symmetric")
    ra, rd = pywt.dwt(x.astype(np.float64), w, mode="symmetric")
    ga = ttnn.to_torch(a).numpy().reshape(-1)[: len(ra)]
    gd = ttnn.to_torch(d).numpy().reshape(-1)[: len(rd)]
    print(w, "max abs err", max(abs(ga - ra).max(), abs(gd - rd).max()))
ttnn.close_mesh_device(dev)
EOF
```

Blackhole prints `grid 11-10` and maximum absolute errors of 2.5e-7 (haar), 9.6e-7 (bior3.9) and
1.5e-5 (coif17). Wormhole should match these in order of magnitude. Classify the outcome as one of:
- a JIT compile error, with the first compiler message;
- a host TT_FATAL;
- a hang (timeout; reset the board before going on);
- wrong numbers;
- pass.

If some schemes fail and others pass, note which: lifting steps with at most 3 taps use the
aligned-tap path (SFPLOADMACRO, `horizontal_stencil_sfpi.h:177`), longer ones the general stencil.

## Step 3: pytest

```bash
timeout 7200 python -m pytest tests/python -q -rs -p no:cacheprovider --strict-markers \
    --timeout=1800 2>&1 | tee pytest-wormhole.log
```

`tests/python/test_wavelet_all_schemes.py` is the "all schemes × all boundary modes" gate: every
PyWavelets discrete scheme (106) × 8 modes, 1D (257 samples) and 2D (33×35), forward and inverse,
against PyWavelets, with per-mode tolerances. After a hang, reset the board and rerun the
remaining files or `-k` selections separately. On Blackhole the whole run takes about 8 minutes.

Blackhole reference: [baseline/blackhole-pytest.txt](baseline/blackhole-pytest.txt), with
94 passed, 4 failed and 3 skipped. The 4 failures are known and **not** Wormhole findings if
they reproduce identically:

| Test | Why it fails on Blackhole |
|---|---|
| `test_installed_metadata_types_and_ownership` | Checks an installed wheel; a dev build cannot pass it |
| `test_installed_extension_runpath` | Same: checks the wheel's RUNPATH |
| `test_package_initializes_root_and_canonical_reinitialization` | Expects 115 resource headers, the build has 116 (off by one since 8716319; `perf/blackhole` has the same off-by-one) |
| `test_all_discrete_schemes_forward_inverse_precision_2d[smooth]` | Flat-path precision: 14 long schemes (coif10–17, db29–31, db34, db36, db37) over allowance on the forward LH band, 3.3–49× worse than `main`. Pre-existing on `perf/blackhole` |

For each all-schemes test that fails on Wormhole, list every scheme over allowance:

```bash
python benchmarks/reports/wormhole-validation/precision_dump.py 2d smooth wh-2d-smooth.json
```

A Wormhole run that fails 2D `smooth` with the same 14 schemes and similar excess matches
Blackhole. Any other failing test, scheme or mode is a finding.

## Step 4: sweeps against PyWavelets, all schemes and boundary modes

Two suites of `benchmarks/reports/blackhole-2026-12-small-inputs/tools/sweep_correctness.py`.
Both use random signals and the FP64 PyWavelets reference with fixed tolerances: 1e-5 (1D) and
2e-5 (2D), plus 8 FP32 eps, normalised by max(1, max|ref|).

| Suite | Cases | Covers |
|---|---:|---|
| `schemes` | 10,176 | Every discrete scheme (106) × 8 modes × 1D lengths 257, 65,537, 1,000,003 and 2D shapes 33×35, 130×97, 515×517 × forward and inverse. The larger sizes use many cores and, in 1D, several chunks per core |
| `all` | 1,470 | Lengths 1–100,003, 2D shapes 1×1–1024² (odd, rectangular, degenerate), batching, L1-resident 2D inputs, 8 modes for db1, bior3.9 and coif17 |

Run each one under the watchdog, which resets the board and resumes after a hang:

```bash
R=benchmarks/reports/wormhole-validation
$R/run_sweep.sh schemes $R/wormhole-schemes.jsonl wormhole-<board>-<commit> 2>&1 | tee sweep-schemes.log
$R/run_sweep.sh all     $R/wormhole-all.jsonl     wormhole-<board>-<commit> 2>&1 | tee sweep-all.log
```

Exit status: 0 means every case passed, 1 some failed, errored or hung, 2 too many resets. Status
1 is expected because Blackhole also fails 157 `schemes` and 16 `all` cases (see the baseline
table at the end); the diff decides. Compare case by case with Blackhole:

```bash
T=benchmarks/reports/blackhole-2026-12-small-inputs/tools
python $T/diff_sweep.py $R/baseline/blackhole-schemes.jsonl.gz $R/wormhole-schemes.jsonl
python $T/diff_sweep.py $R/baseline/blackhole-all.jsonl.gz     $R/wormhole-all.jsonl
```

A case regresses when:
- it is missing;
- its status gets worse (pass → fail, error or hang);
- or it fails on both, but its error on Wormhole is more than 4× Blackhole's.

Exit 0 means no regressions. Commit the result files gzipped (`gzip -9`); do not commit the raw
`.jsonl` files or the `.jsonl.current` markers.

## Step 5: triage

For each regression class from steps 2–4, find the smallest failing case. Use
`sweep_correctness.py --wavelets W --modes M --dims 1d|2d --suite schemes|all --out FILE`, or
direct `ttwt` calls. Then answer:

- **JIT compile errors:** which kernel file and line, and which identifier or instruction
  (checked against the `tt-metal` `hw/ckernels/wormhole_b0` headers in the submodule).
- **Hangs:** which operation, direction and scheme. Does it hang for every scheme (pipeline
  handshake in `lwt_compute.cpp:195-291`) or only some (for example only K ≤ 3 routes, the
  aligned-tap path)?
- **Wrong numbers:** forward or inverse, 1D or 2D? Which bands, and is the error periodic in 32
  or 16 samples? That points at unpacker X-start windows or SFPU lane rotation.
- **Host TT_FATALs:** quote the message, the input shape, and the L1 and grid values involved.

Optional, only if the flat path fails: checking the same cases on `origin/main` (legacy kernels,
README says it was validated on Wormhole) shows whether they are regressions of
`refactor/flat-only`. It needs a second build tree.

## Deliverable

Write `benchmarks/reports/wormhole-validation/RESULTS.md` and commit it together with:
- the pytest log;
- `wormhole-schemes.jsonl.gz` and `wormhole-all.jsonl.gz`;
- the diff outputs;
- the precision dumps.

`RESULTS.md` covers:
1. Verdict, one line: works / works with listed failures / does not work.
2. Machine record (step 0) and commit tested.
3. Build result.
4. Smoke result.
5. Pytest summary next to the Blackhole one.
6. Sweep counts, plus diff counts against Blackhole for both suites.
7. Each failure class with its smallest reproducer and suspected code location from the table
   above.
8. What was not run, and why.

## Blackhole baseline (p150b, 74a3424)

| Check | Result |
|---|---|
| pytest (dev build) | 94 passed, 4 failed (known, table in step 3), 3 skipped |
| `sweep --suite all` | 1454 pass, 16 fail (coif17 `smooth` / `antireflect`, pre-existing), 0 error; [baseline/blackhole-all.jsonl.gz](baseline/blackhole-all.jsonl.gz) |
| `sweep --suite schemes` | 10,019 pass, 157 fail, 0 error, 0 hang; [baseline/blackhole-schemes.jsonl.gz](baseline/blackhole-schemes.jsonl.gz). Failures: `dmey` in every case (96, error ≥ 0.42: its lifting factorization is approximate; the pytest suite excludes it), and `smooth` for the same 14 long schemes as the pytest failure (61 cases: 1D forward 15, 2D forward 40, 2D inverse 6; worst 1.8e-4) |
| C++ planner gtests (`tests/cpp/test_wavelet_planner.cpp`, host-only, no CMake target) | 4/4; architecture-independent, not needed on Wormhole |
