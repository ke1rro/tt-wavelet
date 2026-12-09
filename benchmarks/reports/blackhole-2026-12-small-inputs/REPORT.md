# TT-Wavelet on Blackhole p150b: small-input correctness and performance on `refactor/flat-only` (December 2026)

## Summary

`refactor/flat-only` made the flat-frame lifting path the only implementation. This report checks that branch on small and medium inputs and fixes what it found. Large inputs were checked as a regression gate.

| Item | Result |
|---|---|
| Functional regression vs `perf/blackhole` | 2D L1-interleaved inputs and bands (including mixed L1/DRAM inverse bands) were rejected with a TT_FATAL. Fixed in 793e628. 2D rows wider than one core's L1 frame budget are still rejected (see [Regressions](#regressions-vs-perfblackhole)) |
| Small-input timing vs `perf/blackhole` before the changes | Same on every case: pipelined geomean 1.00× over 216 cases. The refactor removed fallbacks, not speed |
| Small-input speedup of this work (pipelined, vs refactor baseline) | 1D forward 1.36×, 1D inverse 1.21×, 2D forward 1.08×, 2D inverse 1.17×. Up to 3.24× (1D coif17 inverse at 131072) and 1.66× (2D coif17 inverse at 333²) |
| Large-input regression gate (December report workloads) | Geomean 1.00× vs `perf/blackhole` and vs the refactor baseline on all four operations; 24/24 verify |
| Outputs | Byte-identical to the refactor baseline and to `perf/blackhole` on all 216 small and 24 large campaign cases. The changes only alter scheduling |
| Correctness vs PyWavelets | 1454/1470 sweep cases pass. `test_wavelet.py` 62/62; the whole `tests/python` suite 94 passed, 4 failed, and all 4 also fail before this work. One of them is a flat-path precision regression vs `main`: 2D `smooth` for 14 long schemes (see [Correctness](#correctness)). The 16 sweep failures (coif17 `smooth` / `antireflect`) have identical errors on `perf/blackhole` |
| Wormhole | **Unverified** (no hardware). The refactor deleted the legacy path that `perf/blackhole` used on Wormhole, so this is a real risk |

The two policy changes replace fixed work-splitting constants with workload-dependent ones:
- **1D:** a minimum chunk length. A chunk is only split off when it is long enough to amortize the fixed per-route and per-chunk costs.
- **2D:** small images stack rows into one frame while that adds no frame blocks. The forward vertical pass uses a single wave of work units.

Large inputs keep their plans unchanged by construction: the previous constants are the caps.

## Timing scope

Both columns are host-observed wall time with fast dispatch and mesh trace replay (campaign `--timing-mode wall`), as in `benchmarks/reports/blackhole-2026-12`.
- **pipelined:** `pipelined_ns`. Small slices replay back to back (`--batch 64`, adaptive); the large slice uses batch 2, as the December report does. The time is per invocation with one final synchronisation.
- **host:** `host_wall_ns`, one warm invocation. On small inputs this is dominated by host dispatch and is noisy: one sample of a 5-sample median per run.

Neither includes input generation, JIT warm-up or verification readback. No device profiler or kernel-interval times are reported, and nothing here is labelled device time.

Run-to-run spread was measured by repeating the whole small slice with the same binary: geomean 1.00×, per-case range 0.94–1.05× for the candidate and 0.98–1.05× for the baseline. Per-case ratios inside that band are noise. A second, independent base/candidate pair reproduces the small-input geomeans (1.35×, 1.21×, 1.08×, 1.16×).

## Provenance

| Item | Value |
|---|---|
| Board | p150b, device 0, 110 Tensix worker cores (11×10); default clocks and power, no firmware or driver changes. Same host and board as the December report |
| TT-Metal | submodule de546d3b146 (pinned); kernels JIT-compiled from each build's own `python/ttwt/resources` (`TTWT_RESOURCE_ROOT`, recorded per case as `resource_root`) |
| Host build | clang++-20, CMake Release, ccache; Python bindings built for the pytest and PyWavelets sweeps |
| Campaign | `wavelets` checkout 741e6ed, `run_campaign.py --backend tenstorrent --architecture blackhole --dispatch-mode mesh_trace_replay --timing-mode wall --verify`; 3 warm-ups, 5 samples, symmetric, seed 2026 ([configs](configs/), [run_slice.sh](tools/run_slice.sh)) |
| `main` | d8a3d5b = `origin/main` 0cbe908 + the two benchmark-harness commits used by the December report (ec12822, d8a3d5b); binary sha256 76704c05d334caff… |
| `perf/blackhole` | ddee29d (`origin/perf/blackhole`); binary sha256 73976db0979bddc4… |
| Refactor baseline | 233a33f (`refactor/flat-only` before this work); binary sha256 d7637e05e8736f87… |
| Candidate | b6d1d0b (793e628 L1 fix, 44d717b 1D policy, b6d1d0b 2D policy); binary sha256 d6d9c3e09551369b… |

## Root causes

1. **A fixed per-route cost sets the small-input floor.**
   - Every lifting route runs unpack-to-DEST, the SFPU taps and pack back in place. The next route depends on the result, so the latency chain is serial.
   - A single chunk costs about the same no matter how few samples it holds. 32-sample 1D forward times are 7.2 µs (haar, 3 routes), 13.8 µs (bior3.9, 4 long routes), 16.5 µs (coif5, 17) and 35.2 µs (coif17, 53): about 0.66 µs per coif17 route. Cost per route also grows with its tap count.
   - 2D pays it twice (two passes): coif17 32² takes 75 µs.
   - This floor is not changed here (see [Remaining work](#remaining-work)).
2. **The 1D chunk policy multiplied that cost.**
   - The forward always asked for 8 chunks per core; the inverse asked for max(8, ⌈samples per core / 8192⌉).
   - For 2K–1M samples this gives chunks of 16–608 outputs, each in a 1024-element (one-block) frame, and up to 8 per core. Every chunk replays all routes and pays per-chunk reader/writer setup.
   - Examples: coif17 at 65536 ran 5 chunks of ~64 outputs per core (150 µs); haar at 1M ran 8 chunks of 608 per core (178 µs).
3. **The forward per-chunk cost is large and independent of the route count.**
   - A forward input is a single-page `[W]` (or `[B,1,1,W]`) row-major tensor, so the whole signal sits in one DRAM bank.
   - Every chunk's reader issues serialized DRAM round trips against that bank: config page, bulk pieces, and edge samples through the stick cache.
   - Measured: the forward is fastest with one chunk per core up to ~10K samples per core, for haar as well as coif17. The same single-bank layout makes the forward 1.5–2.7× slower than the inverse at ≥128K samples. Removing it would change the public input contract, so it is left as is.
4. **The 2D rows pass used one row per chunk below ~440 rows**, because the target was two chunks per core.
   - A 128–333-row image then runs 2–4 waves of single-row chunks.
   - Every active core also adds to the pass barrier and dispatch: about 3 µs between 32 and 4 cores on a 32² inverse.
   - The forward vertical pass aimed at two units per core, so at 256²–1024² it ran two or more waves of units even where one wave fits.
5. **Stacking rows is not free in the forward.**
   - The forward reader builds every row's x extension (about 100 samples per side for coif17) in scalar code. Stacking more rows than needed for one wave lengthens the reader: coif17 32² goes from 75 µs at 1 row to 93 µs at 4 rows, with the same one-block frame.
   - The inverse rows pass has no extension and gains from stacking.

## Regressions vs `perf/blackhole`

On `perf/blackhole`, the flat path was used on Blackhole when the inputs qualified, with a legacy fallback otherwise. The refactor deleted the fallback.

| Input class | `perf/blackhole` | Refactor baseline | Now |
|---|---|---|---|
| 2D input or inverse bands in L1 (interleaved, TILE), including mixed L1/DRAM bands | Fallback path | TT_FATAL "requires FP32 TILE DRAM-interleaved …" (2 pytest failures, 8 sweep errors) | **Fixed** (793e628). One accessor per reader input; outputs and the intermediate stay DRAM. Byte-identical to DRAM inputs (pytest), 8/8 sweep L1 cases pass |
| 2D rows wider than one core's L1 frame budget | Fallback path | TT_FATAL "does not fit the per-core L1 frame budget" | **Open.** Measured limit: width 126,976 runs and 129,024 is rejected (H = 2, bior3.9 and coif17, both directions, default free L1). Less free L1 lowers it. Height is not limited. `perf/blackhole` runs 2×129,024 bior3.9 correctly (forward error 2.9e-7, round trip 1.7e-6) |
| Wormhole (any op) | Legacy path (flat path was Blackhole-only) | Flat kernels only; no architecture gate | **Unverified** (no hardware) |
| 1D signal shorter than one lifting step's taps (`frame_plan_supported`) | Fallback path | TT_FATAL | Unreachable: a host probe of all 106 schemes × 8 modes × lengths 1–2000 never hits it |
| 2D x extension past the stored samples (TT_THROW) and inverse row alignment (TT_THROW) | Fallback path | TT_THROW | Not hit by any sweep shape, including 1×1, 2×2, 3×5, 1×64 and 64×1, for any scheme or mode tested |
| Small-input timing | — | Identical to `perf/blackhole` (pipelined geomean 1.00× on 216 cases) | 1.08–1.36× faster (below) |

## Changes

| Commit | Change | Evidence |
|---|---|---|
| 793e628 `fix(2d)` | The 2D reader takes one `TensorAccessorArgs` per input instead of sharing input 0's, so bands can mix L1 and DRAM. The DRAM requirement stays on outputs, which the writer and the intermediate need. TTNN's default program hash already keys on every tensor's memory config | pytest 59/59 (was 57/59); sweep `2d-l1` 8/8 (was 8 errors) |
| 44d717b `perf(1d)` | `chunks_per_core` = clamp(⌈samples per core / L⌉, 1, previous policy), with L = 12288 samples for the forward and L = 64·(inverse routes + 8) for the inverse (haar 640, bior3.9 704, coif5 1536, coif17 3840) | [1D experiment](tables/exp-1d-chunks.md), [large 1D experiment](tables/exp-1d-chunks-large.md) |
| b6d1d0b `perf(2d)` | Rows pass: after the old choice, stack more rows (doubling, ≤ 8) while the frame block count is unchanged. The forward only stacks until ⌈H/R⌉ ≤ cores; the inverse stacks up to 8. Forward vertical pass: y-chunks = min(old, max(2, ⌊cores / strip planes⌋)) | [2D experiment](tables/exp-2d-rows-ychunks.md) |
| 777770b `test(1d)` | pytest for a single 3,000,001-sample signal with several chunks per core in both directions. Short signals no longer reach that pipeline in the suite | 3/3 |

Preserved without modification:
- in-place L1 frames;
- direct unpacker shifted windows;
- aligned-tap SFPLOADMACRO;
- unpack/compute pipelining;
- 2D layouts;
- the intermediate DRAM pitches.

No public API or numeric path changed. The only kernel change is the 2D reader's per-input accessor arguments (793e628).

### How the constants were chosen

The policies were calibrated with temporary environment overrides ([experiment-hooks.patch](experiment-hooks.patch), applies to 793e628; not in the branch):

| Override | Controls |
|---|---|
| `TTWT_EXP_CPC` | chunks per core |
| `TTWT_EXP_MINLEN` | minimum chunk length |
| `TTWT_EXP_ROWS` | 2D rows per chunk |
| `TTWT_EXP_YCHUNKS` | 2D y-chunks |

They were swept over haar, bior3.9, coif5 and coif17 on the 1D lengths 2K–10M and the 2D sides 32–1024. Every setting verified.

Findings, 1D (pipelined, chunks per core):

| Samples per core | Forward best | Inverse best |
|---|---|---|
| ≤ 9.5K | 1 chunk. Default → 1 chunk: coif17 1M 231 → 149 µs, haar 1M 178 → 103 µs | — |
| ~19K | 2 chunks (2M: 249 → 190 µs haar) | — |
| ~38K | 2–4 chunks | — |
| 91K (10M) | 4 chunks is 1–4.5% faster than 8 for haar, bior3.9 and coif5 and 1.4% slower for coif17; the policy keeps 8 | Previous policy (12) best |
| 600–5K, by route count | — | haar wants 2 chunks at 600 samples per core; coif17 wants 1 up to 2.4K and 2 at 9.5K (1M: 218 → 159 µs) |

The minimum-length rule lands within 10% of every measured optimum, and usually within the noise. It reproduces the previous policy once a core has 8·L samples: forward ≥ ~10.8M samples, inverse ≥ ~0.6M (haar) to ~3.4M (coif17).

Findings, 2D:
- Inverse: 4–8 stacked rows give 1.05–1.6× at 32²–256².
- Forward: 2–4 rows help at 128²–256², and 1 row is best below that.
- Forward y-chunks: 2 instead of 6 gives 1.15× on coif17 at 512².
- Rows = 16 and stacking that adds blocks are slower everywhere measured.

## Correctness

| Check | Refactor baseline | Candidate |
|---|---|---|
| `tests/python/test_wavelet.py` | 57 passed, 2 failed (L1 2D) | 62 passed (59 + 3 new) |
| Whole `tests/python` suite, including the slow all-schemes test (dev build) | — | 94 passed, 4 failed, 3 skipped. Two failures check an installed wheel and cannot pass on a dev build. One expects 115 resource headers where the build has 116 (off by one since 8716319; `perf/blackhole` is off by one too). One is `test_all_discrete_schemes_forward_inverse_precision_2d[smooth]`, below. None comes from this work: the source changes do not touch resources or numerics |
| PyWavelets FP64 sweep ([tools/sweep_correctness.py](tools/sweep_correctness.py)): 1470 cases | 1446 pass, 16 fail, 8 error | 1454 pass, 16 fail, 0 error |
| Campaign `--verify`, small slice (216 cases) | 216/216 | 216/216 (`main` and `perf/blackhole` also 216/216) |
| Campaign `--verify`, large slice (24 cases) | 24/24 | 24/24 (`perf/blackhole` 24/24) |
| Outputs vs refactor baseline and `perf/blackhole` (campaign dumps) | — | Byte-identical, 240/240 |
| Max error per sweep case vs refactor baseline | — | Identical in all 1462 cases with a numeric result |

Sweep coverage:
- **1D symmetric:** db1, db2, bior3.9, coif5, coif17, sym4 and db38 at 35 lengths from 1 to 100003, forward and inverse.
- **1D, all eight boundary modes:** db1, bior3.9 and coif17 at 12 lengths.
- **1D batched:** B = 2, 3 and 7.
- **2D symmetric:** 24 shapes from 1×1 to 1024², including rectangular, odd and degenerate (1×64, 64×1, 2×100) shapes, for five schemes.
- **2D, all eight boundary modes:** at 3×5, 35×37, 64² and 97×33.
- **2D batched:** B = 2 and 3.
- **2D L1 input:** 8 cases.
- **Program reuse:** the sweep runs with the program cache on throughout, and the pytest program-cache and address-override tests pass.

Tolerances were not changed:
- sweep: 1e-5 (1D) and 2e-5 (2D), plus 8 FP32 eps, normalised by max(1, max|ref|);
- pytest: rtol 1e-5, atol 5e-5.

**The 16 sweep failures are pre-existing.** They are all coif17 with `smooth` (13) or `antireflect` (3): forward 1D at short lengths, and forward 2D at 3×5 to 97×33. The errors are 1.4×–42× the tolerance.

| Error comparison | Result |
|---|---|
| `perf/blackhole` vs refactor baseline vs candidate, all 16 cases | Identical errors |
| `main`, 1D | Identical errors |
| `main`, 2D | 9–33× larger errors, and it also fails one 2D inverse case that the flat path passes |

The extrapolating modes feed large boundary values into coif17's 53-step lifting factorization, and FP32 rounding then grows past the tolerance.

**The flat path is less accurate than `main` in one case, though.** The all-schemes pytest (106 schemes × 8 modes, 1D 257 samples and 2D 33×35, smooth ramp inputs) fails on 2D `smooth`. 14 long schemes (coif10–17, db29–31, db34, db36, db37) are over the allowance on the forward LH band, at 1.04–12× the allowance and 3.3–49× `main`'s error. `perf/blackhole` fails identically and `main` passes. So the flat-frame 2D forward computes `smooth` boundaries less accurately than the legacy path for long filters. The random-signal sweep above happens to show the opposite ordering for coif17. A broader sweep (all 106 schemes × 8 modes at 1D 257–1,000,003 and 2D 33×35–515×517, `--suite schemes`) fails exactly these 14 schemes in `smooth` (61 cases) plus `dmey` everywhere (its factorization is approximate, and the pytest suite excludes it). All other scheme and mode combinations pass ([Wormhole handoff baseline](../wormhole-validation/HANDOFF.md#blackhole-baseline-p150b-74a3424)). See [precision table](tables/precision-coif17.md).

## Small-input results

Matrix:
- schemes: haar, bior3.9, coif5, coif17;
- 1D lengths: 32, 33, 64, 128, 256, 512, 1000, 1024, 2048 … 1048576;
- 2D sides: 32, 33, 64, 97, 128, 256, 333, 512, 1024;
- both directions;
- 216 cases.

Full tables: [pipelined](tables/small-inputs.md), [host wall](tables/small-inputs-host.md).

Pipelined geomean speedup of the candidate:

| Op | cases | vs refactor baseline | vs `perf/blackhole` | vs `main` |
|---|---:|---:|---:|---:|
| 1D forward | 72 | 1.36× (0.97–3.19) | 1.36× (0.97–3.19) | 20.4× (4.9–82.6) |
| 1D inverse | 72 | 1.21× (0.95–3.24) | 1.21× (0.95–3.24) | 24.4× (7.6–104.4) |
| 2D forward | 36 | 1.08× (0.98–1.45) | 1.09× (0.99–1.45) | 36.5× (9.3–157.7) |
| 2D inverse | 36 | 1.17× (0.98–1.66) | 1.17× (0.98–1.67) | 24.9× (4.8–167.6) |

Host-wall (single warm invocation) geomeans vs the refactor baseline:

| Op | Geomean | Range |
|---|---:|---:|
| 1D forward | 1.37× | 0.66–2.49 |
| 1D inverse | 1.14× | 0.55–2.48 |
| 2D forward | 1.12× | 0.84–1.47 |
| 2D inverse | 1.18× | 0.88–2.24 |

The wide ranges are host-dispatch noise. Cases below 0.97× pipelined have identical plans and lie within the measured run-to-run band.

Selected cases (pipelined µs, refactor baseline → candidate, active cores in brackets):

| Case | Baseline | Candidate | × |
|---|---:|---:|---:|
| 1D fwd coif17 8192 | 72.1 [110] | 46.9 [65] | 1.54 |
| 1D fwd coif17 65536 | 149.7 [110] | 54.4 [103] | 2.75 |
| 1D fwd coif17 1048576 | 230.6 [110] | 149.0 [110] | 1.55 |
| 1D fwd haar 131072 | 97.4 [110] | 33.3 [108] | 2.93 |
| 1D fwd haar 1048576 | 178.2 [110] | 102.5 [110] | 1.74 |
| 1D inv coif17 32768 | 127.5 [110] | 39.6 [103] | 3.22 |
| 1D inv coif5 32768 | 52.2 [110] | 24.2 [103] | 2.16 |
| 1D inv haar 1048576 | 104.9 [110] | 104.8 [110] | 1.00 |
| 2D fwd coif17 256² | 162.3 [110] | 123.4 [110] | 1.32 |
| 2D fwd coif17 333² | 188.1 [110] | 129.5 [110] | 1.45 |
| 2D fwd haar 333² | 38.4 [110] | 26.9 [84] | 1.43 |
| 2D inv coif17 256² | 115.4 [110] | 72.9 [96] | 1.58 |
| 2D inv coif5 333² | 63.8 [110] | 43.3 [110] | 1.47 |
| 2D inv haar 64² | 17.1 [64] | 13.6 [8] | 1.26 |
| 2D inv haar 128² | 20.6 [110] | 16.2 [16] | 1.27 |

1D inputs up to 4096 samples and 2D forwards up to 97² are unchanged: they already ran one chunk per core, and their time is the per-route floor from root cause 1. 2D inverses up to 128² now use 4–32 cores instead of 32–110, and are 1.00–1.38× faster.

## Large-input regression gate

Workloads: the December report's bior3.9, coif5 and coif17 at 1D 10M and 33,554,432, and 2D 3200² and 5792², both directions, batch 2. Full table: [large-regression.md](tables/large-regression.md).

| Op | cases | Candidate vs refactor baseline | Candidate vs `perf/blackhole` |
|---|---:|---:|---:|
| 1D forward | 6 | 1.00× (0.99–1.00) | 1.00× (1.00–1.00) |
| 1D inverse | 6 | 1.01× (1.00–1.02) | 1.00× (0.99–1.01) |
| 2D forward | 6 | 1.00× (0.98–1.01) | 1.00× (0.99–1.01) |
| 2D inverse | 6 | 1.00× (0.97–1.01) | 1.00× (0.98–1.02) |

All three binaries verify 24/24, and the outputs are byte-identical. The policies reproduce the old plans here:
- 1D forward: ⌈90,910 / 12,288⌉ = 8 = the old cap.
- 1D inverse: the old cap, max(8, ⌈90,910 / 8192⌉) = 12, applies.
- 2D: R = 8 is already the stacking limit, and y-chunks stay at 2.

The largest single deviation (2D bior3.9 inverse 3200², 0.97×) was rerun three more times, interleaving baseline and candidate, together with the other five 3200² 2D cases. Over the four rounds the median candidate/baseline ratio is 0.994–1.013× for all six cases. The first-round 766 µs was an outlier; the later rounds gave 742–748 µs, against 741–745 µs for the baseline.

## Wormhole

**Unverified: no Wormhole hardware was available.**

The refactor removed every Wormhole-specific host path:
- the architecture policy;
- the 32×16 Wormhole datacopy LLK;
- the fallback selection that kept Wormhole on the legacy kernels in `perf/blackhole`.

The remaining flat kernels have `ARCH_WORMHOLE` branches only in the SFPI stencil and the stick cache. Their unpacker shifted-window (SETADCXX X-start) and SFPLOADMACRO schedules have only been validated on Blackhole. There is no host-side architecture check, so on Wormhole the flat kernels are JIT-compiled and run as-is. Treat Wormhole as a likely functional regression until it is tested.

## Remaining work

- **Wormhole:** run the pytest suite and the sweep on an n150/n300. If it fails, either gate the ops to Blackhole with a clear error, or port the unpacker-offset and SFPLOADMACRO parts.
- **Wide 2D rows:** images wider than ~127K samples per row are rejected with a TT_FATAL, where `perf/blackhole` fell back to its legacy path. A row frame set must fit half the free L1. The fix is x-chunking in the 2D rows pass: chunks of a row with halos. `make_forward_axis_plan` / `make_inverse_axis_plan` already produce several x-chunks. The device protocol carries a single horizontal chunk (`kHorizontalWords`), so the fix needs (row-chunk × x-chunk) items, x-range reads with the edge-only x extension in the forward reader, and x offsets in the pass-0 writer and the inverse rows pass. Only images wider than the limit should take that path.
- **Per-route floor (root cause 1):** the biggest remaining small-input lever. Each route runs a full unpack → SFPU → pack → L1 dependency chain. Fusing consecutive routes in DEST, or overlapping one route's pack with the next route's unpack where the windows do not alias, would lower the floor for every size. This is a kernel change and was out of scope.
- **Forward 1D reader:** the per-chunk cost is about 10 µs at 1M (estimated from the chunk-count sweep), consistent with serialized round trips to the input's single DRAM bank. Double-buffering the bulk pieces, and widening the bulk read to the union of the even/odd ranges, would let the forward use more chunks per core again.
- **Batched 2D:** the rows rule uses the per-image height. Batched-image timing under the new rule was not benchmarked; correctness is covered (sweep, pytest).
- **Precision:** the 2D forward `smooth` boundary for 14 long schemes is 3.3–49× less accurate than `main` and fails the all-schemes pytest. This is inherited from `perf/blackhole`. Next steps: find where the legacy path differs (for example, where the y extension of the row-pass output is formed), then fix or document it. coif17 `smooth` / `antireflect` on random signals exceeds FP32 tolerance on every branch, `main` included.

## Reproduction

| Step | Command or file |
|---|---|
| Matched slices | `tools/run_slice.sh LABEL BINARY RESOURCE_ROOT CONFIG [--batch 2]`, with configs [small.toml](configs/small.toml) and [large.toml](configs/large.toml) |
| Tables | `tools/compare.py [--rows] [--metric host_us] label=RUN …` (last label is the candidate) and `tools/pivot.py label=RUN …` |
| Sweep | `tools/sweep_correctness.py --suite all --out FILE` with `PYTHONPATH=<build>/python` and `TT_METAL_RUNTIME_ROOT=<checkout>/third_party/tt-metal` |
| Policy experiments | `git apply experiment-hooks.patch` on 793e628, rebuild, then run [exp1d.toml](configs/exp1d.toml), [exp1d-large.toml](configs/exp1d-large.toml) and [exp2d.toml](configs/exp2d.toml) with the variables above |
