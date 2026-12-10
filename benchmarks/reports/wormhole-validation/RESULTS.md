# Wormhole validation of `refactor/flat-only`: results

## 1. Verdict

- **As handed off (`155593f`): does not work.** No `ttwt` operation runs on Wormhole: the MATH
  kernel fails to JIT-compile (section 4).
- **With the Wormhole kernel fixes `2738a98` and `14dc5d1`: works, matching Blackhole.**
  - Pytest: 94 passed, 4 failed, 3 skipped, the same as Blackhole, and the failures are the same
    4 known tests.
  - Both sweeps: 0 regressions against the Blackhole baselines. The per-case error is
    bit-identical to Blackhole in 11,642 of 11,644 cases.
  - Blackhole's compiled kernels are byte-identical before and after the fixes.

- **Follow-up `0f93719`..`ebeed04` (section 10):** CI formatting and header-count fixes, 2D rows
  up to ~254K samples wide (was 126,976), and the 2D `smooth` precision regression fixed. The
  all-schemes pytest now passes on Wormhole, and 2D `smooth` is more accurate than `main`.

The handoff asked for a report with no changes to `src/`. After the first results, the owner asked
for Wormhole fixes that leave Blackhole unchanged. Sections 7 and 8 describe them.

## 2. Machine and commit

| Item | Value |
|---|---|
| Commits tested | Unpatched: `155593f` (`origin/refactor/flat-only`, descends from 74a3424; `src/`, `bindings/`, `python/`, `tests/` unchanged since 74a3424). Patched: `14dc5d1` = `155593f` + `b799c90` (this report's first results) + `2738a98` + `14dc5d1` (kernel fixes) |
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
`ttwt` and `ttnn` import from `build-wh/python`. The fixes change only JIT-compiled kernel
sources, which `cmake --build` copies into the package; the host build is otherwise the same.

## 4. Smoke test

Handoff script: maximum absolute error, 4097 samples, `symmetric`.

| Commit | haar | bior3.9 | coif17 | Log |
|---|---|---|---|---|
| Blackhole p150b (handoff) | 2.5e-7 | 9.6e-7 | 1.5e-5 | |
| `155593f` | JIT compile error | not reached | not reached | [logs/smoke.txt](logs/smoke.txt) |
| `14dc5d1` | 2.5e-7 | 9.6e-7 | 1.5e-5 | [logs/smoke-14dc5d1.txt](logs/smoke-14dc5d1.txt) |

The `155593f` error, on the first call (`haar`):

```
lwt_compute.cpp:305:61: error: macro 'TT_ZEROACC' passed 5 arguments, but takes just 3
  305 |         TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, face);
tt_llk_wormhole_b0/common/inc/ckernel_ops.h:961:9: note: macro 'TT_ZEROACC' defined here
  961 | #define TT_ZEROACC(clear_mode, AddrMode, dst) ...
```

[smoke_matrix.py](smoke_matrix.py) runs `haar`, `bior3.9` and `coif17` × 1D 4097 / 2D 33×35 ×
forward / inverse, all `symmetric`. At `155593f` all 12 fail with that error
([logs/smoke-matrix.txt](logs/smoke-matrix.txt)). At `14dc5d1` all 12 run
([logs/smoke-matrix-14dc5d1.txt](logs/smoke-matrix-14dc5d1.txt)). Their numbers are checked by
pytest and the sweeps.

## 5. Pytest

| | Passed | Failed | Skipped | Host wall time | Log |
|---|---:|---:|---:|---|---|
| Blackhole p150b, 74a3424 | 94 | 4 | 3 | about 8 min | [baseline/blackhole-pytest.txt](baseline/blackhole-pytest.txt) |
| Wormhole n150, `155593f` | 15 | 83 | 3 | 1 min 34 s | [logs/pytest-wormhole-155593f-unpatched.txt.gz](logs/pytest-wormhole-155593f-unpatched.txt.gz) |
| Wormhole n150, `14dc5d1` | **94** | **4** | **3** | 8 min 35 s | [logs/pytest-wormhole.txt](logs/pytest-wormhole.txt) |

At `155593f`, every test that runs a kernel fails with the section 4 compile error.

At `14dc5d1`, the 4 failures are the 4 known Blackhole ones (handoff step 3):
- `test_installed_metadata_types_and_ownership`;
- `test_installed_extension_runpath`;
- `test_package_initializes_root_and_canonical_reinitialization` (115 vs 116 resource headers);
- `test_all_discrete_schemes_forward_inverse_precision_2d[smooth]`.

For the last one, [precision_dump.py](precision_dump.py) `2d smooth`
([wormhole-2d-smooth.json](wormhole-2d-smooth.json)) lists 14 schemes over allowance, all on the
forward LH band: coif10–17, db29–31, db34, db36 and db37.
- These are the same 14 schemes as on Blackhole.
- Each excess is within 0.4% of Blackhole's; the baseline prints 3 significant digits.
- The worst is coif17: 2.39e-3 against an allowance of 2.01e-4.

## 6. Sweeps against PyWavelets

`run_sweep.sh` under the watchdog, label `wormhole-n150-14dc5d1`. The watchdog needed no resets.

| Suite | Cases | Pass | Fail | Error | Hang | Blackhole (pass / fail) | Diff vs Blackhole | Host wall time |
|---|---:|---:|---:|---:|---:|---|---|---|
| `schemes` | 10,176 | 10,019 | 157 | 0 | 0 | 10,019 / 157 | 0 regressed, 0 improved, 0 missing | 300 s |
| `all` | 1,470 | 1,454 | 16 | 0 | 0 | 1,454 / 16 | 0 regressed, 0 improved, 0 missing | 180 s |

Results: [wormhole-schemes.jsonl.gz](wormhole-schemes.jsonl.gz),
[wormhole-all.jsonl.gz](wormhole-all.jsonl.gz). Diffs: [diff-schemes.txt](diff-schemes.txt),
[diff-all.txt](diff-all.txt). Logs: [logs/sweep-schemes.txt](logs/sweep-schemes.txt),
[logs/sweep-all.txt](logs/sweep-all.txt).

Every case has the same status on both boards, so the failures are Blackhole's known ones:
- `dmey` in every `schemes` case;
- `smooth` for the 14 long schemes;
- coif17 `smooth` / `antireflect` in `all`.

The per-case maximum error is bit-identical to Blackhole in 10,174 of 10,176 `schemes` cases and in
all 1,470 `all` cases. The 2 exceptions:
- 2D db37 `antisymmetric` 33×35 inverse: 4.66e-7 vs 4.75e-7, pass on both;
- 2D dmey `antisymmetric` 130×97 forward: 0.8390 vs 0.8389, fail on both.

## 7. Failure classes, causes and fixes

Five Wormhole-specific defects, all in the compute kernel. Each fix is guarded by `ARCH_WORMHOLE` or
`ARCH_BLACKHOLE`, and Blackhole's compiled kernels are unchanged (section 8).

### 7.1 MATH JIT compile error: Blackhole-only `ZEROACC` (all operations)

- Reproducer: any operation, for example the smoke test's `haar` 1D forward.
- Cause, in `lwt_compute.cpp` (`run_tap_blocks`, MATH):
  - The pipelined unpack-to-DEST releases DEST halves without clearing them, and MATH re-validates
    a route's first block with Blackhole's 5-operand `TT_ZEROACC(..., Revert)`.
  - Wormhole's `ZEROACC` takes 3 operands, and a Revert-style clear is undefined there.
  - The step isn't needed on Wormhole: a write to DEST keeps its update in that case
    (tt-isa-documentation WormholeB0 `ZEROACC.md`).
- Fix (`2738a98`): the re-validation loop is `#if defined(ARCH_BLACKHOLE)`.

### 7.2 Aligned-tap path: wrong SFPU address modifiers (lifting steps with K ≤ 3 taps)

- Cause, in the `horizontal_stencil_sfpi.h` aligned-tap stencil:
  - `SFPLOAD`, `SFPLOADMACRO` and `SFPSTORE` encode their AddrMod in 3 bits on Blackhole but in
    2 bits on Wormhole.
  - On Wormhole, `ADDR_MOD_4..7` are reached through `ADDR_MOD_SET_Base`, as in the Wormhole
    LLK's `_llk_math_eltwise_sfpu_start_` / `_done_`.
  - Passed unchanged, `ADDR_MOD_6` / `ADDR_MOD_7` select the datacopy's `ADDR_MOD_2` /
    `ADDR_MOD_3` and spill bit 2 into the Mod0 field. The replayed macro schedule then walks DEST
    wrongly.
- Fix (`2738a98`): on Wormhole the schedule uses `ADDR_MOD_6 - 4` / `ADDR_MOD_7 - 4` between
  `set_addr_mod_base()` and `clear_addr_mod_base()`.

### 7.3 General stencil path: unpacker X range reset by `copy_tile` (lifting steps with K > 3)

- Cause:
  - On Wormhole, `copy_tile` ends with the LLK's TEN-3868 workaround (`unpack_to_dest_tile_done`):
    a dummy SrcA `UNPACR` that resets unpacker 0's X range to [0, 255].
  - The kernel had set a shifted X window for source B before that call, so the next unpack read
    the wrong datums.
- Fix (`2738a98`): on Wormhole the kernel re-issues `TT_SETADCXX` for source B's window after
  `copy_tile`.

7.2 and 7.3 showed up as wrong numbers once 7.1 was fixed. For example, about half of the outputs
of `bior3.1` 1D at 4097 samples were wrong, while `haar` passed. Separate per-class reproducers
were not kept.

### 7.4 Unpacker state after the unpack-to-DEST loop

- Cause:
  - The Wormhole LLK follows its last `UNPACR` to DEST with a dummy SrcA `UNPACR` (TEN-3868). The
    kernel's own unpack-to-DEST loop did not.
  - tt-isa-documentation WormholeB0 `SrcASrcB.md` defines a later SrcA hand-off by `UNPACR_NOP` /
    `SETDVALID` only after such an unpack. That hand-off may happen in this kernel or the next one
    on the core.
- Fix (`2738a98`): the LLK's 3-instruction sequence (`cunpack_common.h`), Wormhole only. No
  failure was traced to this alone; the fix keeps the kernel within the documented contract.

### 7.5 UNPACK / PACK stack overflow (2D long schemes: hang or wrong numbers)

- Reproducers at `2738a98`, 2D 33×35 `zero`:
  - `coif15` forward **hangs**;
  - `coif15` inverse returns garbage (max error 1.0);
  - `coif17` forward has max error 8.4.

  The outcome depends on code layout: instrumenting the kernel or enabling the watcher changes it.
  With the full watcher, `coif14` fails too.
- Cause:
  - Wormhole TRISCs have 2 KB of local memory; Blackhole has 4 KB.
  - UNPACK and PACK keep 1 KB of it for the firmware's CB interfaces (firmware `__ldm_bss_end` =
    0xffb00428), and the kernel's globals follow.
  - The firmware enters the kernel at sp 0xffb007f0 minus `main`'s 64 B frame. That leaves the
    kernel 864–896 B of stack.
  - `run_predict_update_step` and `run_aligned_group` took their coefficients as `std::array` by
    value. Each route inlined into a 2D kernel got its own stack slot for that argument, even in
    UNPACK and PACK, which never read it. That gave `lwt_compute<coif15>` an 800 B frame.
  - The deepest static stack path was 960 B (UNPACK) for coif15, and 1120 B (UNPACK) / 992 B
    (PACK) for coif17.
  - The stack therefore ran into the kernel's globals (`g_args_offset`, `g_set_pages`) and, below
    them, the CB interfaces. Blackhole has room for these depths.
- Fix (`14dc5d1`):
  - On Wormhole, the step functions take the coefficients by reference (`CoeffsArg<K>`) to static
    storage: `Step::coeff_bits`, a `static constexpr` folded group, and a shared zero array for
    UNPACK / PACK.
  - The deepest path is now 256 B.
  - [stack_budget.py](stack_budget.py) checks every compiled `lwt_compute` variant in the JIT cache
    against its budget. Over the 424 variants compiled at `14dc5d1` (pytest and the probes), none is
    over budget. Least headroom: 624 B (UNPACK), 864 B (MATH), 704 B (PACK).
  - The 2D coif14–17 cases pass at 33×35, 64×64 and 1×64, forward and inverse, `zero` and
    `symmetric` (48 cases, max error 1.0e-5).

A suggestion for TT-Metal, outside this repository: it already guards one stack with
`-Werror=stack-usage` (Blackhole active-ethernet kernels, `bh_hal.cpp`). A similar limit for
Wormhole TRISC kernels would turn this class of overflow into a compile error.

No host-side issue was found: there was no TT_FATAL, and the 8×8 grid and Wormhole L1 budget
planned every tested shape.

## 8. Blackhole compatibility of the fixes

No Blackhole board was available. Instead, [bh_codegen_compare.sh](bh_codegen_compare.sh) builds
each TRISC kernel the way the TT-Metal JIT does for Blackhole:
- `-O3 -mcpu=tt-bh-tensix`, LTO compile, then an LTO link with the Blackhole `kernel_trisc<N>.ld`
  script;
- from the sources of two revisions;
- for given variants from the JIT cache.

It then compares the linked ELFs. For 8 variants, `155593f` against `14dc5d1`, all 24 TRISC ELFs
disassemble identically ([logs/blackhole-codegen-compare.txt](logs/blackhole-codegen-compare.txt)):
- 1D `bior1.1` forward and inverse;
- 2D `haar`, `bior3.9`, `coif13`, `coif15`, `coif17` and `db38`.

As a sensitivity check, the same comparison with `CoeffsArg` made a reference on Blackhole too
reports all three TRISCs as different.

Blackhole therefore runs exactly the code it ran before the fixes, and its baselines remain valid.

## 9. Not run, and why

- `origin/main` on Wormhole (optional in the handoff): not needed for sections 4–8. Each failure
  class was traced to a cause in the flat-frame kernel and confirmed by its fix. It was later built
  (`0cbe908`, same TT-Metal pin) as the reference for section 10.
- n300: not available; this machine has one n150.
- Blackhole hardware: not available; see sections 8 and 10.4.
- C++ planner gtests: host-only and architecture-independent, as the handoff notes.

## 10. Follow-up fixes

| Commit | Change |
|---|---|
| `0f93719` | `cmake/TTMetal.cmake` reformatted: CI's `cmake-format --check` step failed on it (since ec12822) |
| `ea07312` | `test_package_initializes_root_and_canonical_reinitialization` expects the 116 packaged headers; CI runs it in the installed-package step |
| `a7b5d47` | 2D rows too wide for two frame sets run with one |
| `55a0cf8` | 2D `smooth` y extension from row-transformed input differences |
| `ebeed04` | Exact integer subtraction for those differences when sign and exponent match |

All timings below are host wall time per synchronized call, median of 10 after 2 warm-up calls, on
this n150. They are not device time.

### 10.1 Wide 2D rows

Rows wider than 126,976 samples were rejected with a TT_FATAL in both directions, where `main`
runs them. The row pass keeps a whole row in one core's L1. Two frame sets share a CB of at most
65,535 16-byte pages, so each set gets 512 KB. The planner now tries two sets and falls back to one
set, which stops overlapping one chunk's I/O with the previous chunk's compute. Shapes that fit two
sets keep their plan. Widths up to at least 253,952 now run; wider rows need x-chunking (not done).

| `bior3.9` `symmetric` | flat, forward / inverse (ms) | `main`, forward / inverse (ms) |
|---|---|---|
| 32×126,976, two sets | 3.33 / 2.62 | 26.84 / 12.81 |
| 32×126,976, one set forced | 3.86 / 2.90 | — |
| 1024×126,976, two sets / one set forced | 36.73 / 34.27, 40.03 / 39.10 | 377.22 / 255.83 |
| 256×129,024 (one set) | 12.79 / 10.63 | 130.08 / 71.70 |
| 1024×245,760 (one set) | 89.17 / 81.79 | 718.60 / 491.08 |

One set costs 6–16% where two sets fit, so it is used only where they do not. Output matches
PyWavelets (LL 2.1e-6, round trip 7.2e-7). Test: `test_lwt_ilwt_2d_rows_wider_than_two_frame_sets`.

### 10.2 2D `smooth` precision

**Symptom.** On Wormhole as on Blackhole, `test_all_discrete_schemes_forward_inverse_precision_2d
[smooth]` had 14 schemes over the allowance (LH band), with errors 3.2–46.5× those of `main` on the
same board. `main` has 0 of 525 over. In `symmetric` the two are on par.

**Cause.** The column pass formed each `smooth` y extension row as `L0 + k·(L0 − L1)` from rows
that the row pass had already transformed. Their FP32 rounding errors grow with k, up to about 100
for coif17. `main` extends y on the input, before the row transform. A NumPy model (FP32 PyWavelets
row transform, coif17, test input) gives a maximum extension-row error of 6.2e-4 for that method,
5.4e-6 for `main`'s, and 3.3e-6 for the fix.

**Fix.** For `smooth` the row pass also transforms `x[0] − x[1]` and `x[H−1] − x[H−2]`: two extra
pass-0 rows per image, stored as intermediate rows H and H+1. The column pass extends with
`edge + k·D`. The data-movement RISC-V cores have no FPU. `ebeed04` subtracts exactly in integer
arithmetic when sign and exponent match (Sterbenz), and uses soft-float otherwise. A fuzz test of
4×10⁸ pairs against IEEE subtraction found 0 mismatches. Device outputs are bit-identical to
`55a0cf8` on 128 test arrays.

**Results (`ebeed04`).**
- All-schemes pytest, 2D `smooth`: 0 of 525 over the allowance (was 14). The worst case uses 0.23 of
  its allowance; `main`'s uses 0.52. The geometric mean of the error ratio against `main` is:
  - LL 0.84×, LH 0.31× and HH 0.75×;
  - HL 1.69×. HL is about 2× `main` in `symmetric` too, so it is not specific to `smooth`.
- Sweeps ([diff-schemes-ebeed04.txt](diff-schemes-ebeed04.txt),
  [diff-all-ebeed04.txt](diff-all-ebeed04.txt)): only 2D `smooth` forward cases changed. The other
  9,967 + 1,463 cases are bit-identical to the run before these fixes. `schemes`: 10,023 pass /
  153 fail (was 10,019 / 157); 5 improved and 1 regressed. The regressed case is 2D coif10 `smooth`
  515×517 forward: 1.96e-5 → 2.57e-5 against a tolerance of 2.10e-5, where `main` gives 5.72e-4.
- The remaining `smooth` failures are in random-input sweep cases:
  - 1D: the same errors on `main`.
  - 2D: the 14 long schemes, where `main`'s errors are 7–47× larger. `main` fails 128 2D `smooth`
    cases and flat fails 48 ([main-wormhole-smooth-schemes.jsonl.gz](main-wormhole-smooth-schemes.jsonl.gz)).
- Pytest: 98 passed, 2 failed (the installed-wheel tests a dev build cannot pass), 3 skipped
  ([logs/pytest-wormhole-ebeed04.txt](logs/pytest-wormhole-ebeed04.txt); 60 s with a warm JIT cache).

`smooth` forward speed, before (`a7b5d47`) → after (`ebeed04`), in ms:

| Wavelet | 33×35 | 130×97 | 512² | 2048² | 4096² | 64×129,024 |
|---|---|---|---|---|---|---|
| `bior3.9` | 0.53 → 0.36 | 0.39 → 0.31 | 0.73 → 0.66 | 2.32 → 2.34 | 5.44 → 5.81 | 37.83 → 41.69 |
| `coif17` | — | — | 2.67 → 2.70 | — | 17.30 → 16.37 | 317.51 → 229.02 |

The inverse and every other mode are unaffected.

### 10.3 Remaining

- Rows wider than ~254K: x-chunking in the 2D row pass.
- Column-pass extension for `smooth`, `antireflect` and `antisymmetric` costs one NoC round trip
  and soft-float work per extension row. This is slow for wide images with long filters: coif17
  `smooth` 64×129,024 forward takes 229 ms, where `bior3.9` `symmetric` 256×129,024 takes 12.8 ms.
  This predates these fixes.

### 10.4 Blackhole

No Blackhole board was available. [bh_mock_compile.py](bh_mock_compile.py) opens a mock P150 cluster
(`TT_METAL_MOCK_CLUSTER_DESC_PATH`), where the production TT-Metal JIT builds every program for
Blackhole without running it. All 60 kernel images build for 8 modes × `haar`, `bior3.9`,
`coif17`, 1D and 2D, forward and inverse. The loaded images (`objcopy -O binary`) compare as
follows between `155593f` and `ebeed04`
([logs/blackhole-mock-compile.txt](logs/blackhole-mock-compile.txt)):
- Identical: all 36 compute images, the 1D reader and writer, and the 2D inverse reader and writer.
  This confirms section 8 with the real JIT.
- Different: the 2D forward reader (8 mode variants) and the 2D forward writer, which these commits
  change. That code is architecture-neutral NoC and integer code. Blackhole's L1 data cache is off
  by default, and the new reads run with it off.

The `smooth` fix and the wide-row change still need a Blackhole pytest and sweep run before a
release.
