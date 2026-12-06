# TT-Wavelet on Blackhole p150b: performance A/B report (December 2026)

## Summary

The candidate replaces the per-stick lifting pipeline on Blackhole with flat-frame, in-place lifting. 1D uses one pass; 2D uses two passes with a device barrier. P1–P3 from the handoff were applied first and kept for the paths that still use the old kernels.

Every one of the 36 cells in the 3×3 matrix passes `--verify` on the candidate, plus two extra cells at 8192 (38 in total). The pipelined geometric-mean speedups over the matrix are:

| Operation | Geomean speedup | Range |
|---|---:|---:|
| 1D forward | 24.4× | 8.3×–70.4× |
| 1D inverse | 24.7× | 8.7×–62.4× |
| 2D forward | 37.1× | 12.8×–126.9× |
| 2D inverse | 33.9× | 11.1×–145.8× |

By scheme the geomean is 10.8× for bior3.9, 30.0× for coif5 and 85.8× for coif17. The candidate made no case slower.

After this A/B:
- An all-scheme sweep (101 schemes, 808 cases) shows every case faster: geomean 20.6×, range 3.2×–129.7×. See [All-scheme sweep](#all-scheme-sweep-101-schemes).
- Commit eac23fd extended the flat 2D path to every boundary mode and to batched images. The symmetric single-image outputs and times above are unchanged: byte-identical at 3200 and 10240. The baseline cannot run coif17 2D inverse at side 10240 (capacity failure, see below); a matched 8192 point replaces it.

Timing scope: both columns are host-observed wall time with fast dispatch and mesh trace replay, campaign `--timing-mode wall`.
- **pipelined:** `pipelined_ns`, the batch-of-2 replay time per invocation with a single final synchronisation.
- **host:** `host_wall_ns`, one host-observed invocation.

Neither scope includes input generation, JIT warm-up or the verification readback. No profiler or kernel-interval timings are reported.

## Provenance

| Item | Value |
|---|---|
| Board | p150b, device 0, PCIe 0000:21:00.0 (NUMA node 0), 110 Tensix worker cores (11×10), GDDR 16G |
| Clocks and power | AICLK 1350 MHz under load (800 MHz idle). Default power settings: `TT_METAL_TDP_LIMIT_WATTS` not set; no clock, driver or firmware changes |
| Firmware and driver | FW bundle 19.17.1.0 (CM 0.39.1.0, ETH 1.13.1, GDDR 2.17), TT-KMD 2.11.0 |
| Host | 2× EPYC 9124, 755 GB RAM, Ubuntu 22.04.5, kernel 6.8.0-149 |
| TT-Metal | submodule de546d3b146 (pinned), SFPI 7.78.0 (riscv-tt-elf-gcc 15.1.0) |
| Host build | clang++-20, CMake Release, ccache (`CCACHE_BASEDIR=/home/user`); JIT resources from each build's `python/ttwt/resources` |
| Benchmark mode | campaign `clean_tt_environment`: watcher, dprint, profiler, slow-dispatch and inspector variables removed, `TT_METAL_DISPATCH_TELEMETRY_DISABLE=1`, `TT_METAL_INSPECTOR=0`; fast dispatch with `mesh_trace_replay`; `TT_LOGGER_LEVEL=error` |
| Campaign | wavelets checkout 741e6ed, handoff `blackhole.toml` (3 warm-ups, 5 samples, batch 2, symmetric, seed 2026) with `--verify` |
| Baseline | `/home/user/ttwt-base` @ cbe7e49 = ec12822 + benchmark-only harness diff; binary sha256 1ecfe2ef87f996dc… |
| Candidate | `/home/user/ttwt-cand`, branch `perf/blackhole` @ 183a9f2; binary sha256 def51943c27a6a35… |

The benchmark-only harness diff (`--batch`, `--verify-dir`, `TTWT_RESOURCE_ROOT`) is byte-identical on both sides: `harness-ec12822..d8a3d5b.diff`.

## Build and run commands

```bash
# Candidate (baseline: same commands in /home/user/ttwt-base with build-bh-baseline)
cd /home/user/ttwt-cand
cmake -S . -B build-bh-cand -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang-20 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-20 \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DTT_WAVELET_TT_METAL_MODE=SUBMODULE -DTT_WAVELET_BUILD_BENCHMARKS=ON -DTT_WAVELET_BUILD_PYTHON=OFF
CCACHE_BASEDIR=/home/user cmake --build build-bh-cand --target ttwt_benchmark

# One matched slice (wrapper around wavelets/benchmarks/run_campaign.py):
/home/user/bh-perf/run_slice.sh <label> <ttwt_benchmark> --dimensions 2d --sizes 3200
#   = run_campaign.py --config blackhole-performance-handoff/blackhole.toml --backend tenstorrent
#     --architecture blackhole --native-binary <bin> --runtime-root tt-wavelet/third_party/tt-metal
#     --dispatch-mode mesh_trace_replay --timing-mode wall --batch 2 --verify --results-root <dir> [filters]

# Full matrix, tiers run one at a time, baseline then candidate per tier:
/home/user/bh-perf/final_ab.sh                      # stamp 20261206-0014
# Candidate-only rerun of the matrix with the final binary (baseline results reused) + 8192 point:
/home/user/bh-perf/final_cand.sh final-20261206-0014-candF
# Tables:
python3 /home/user/bh-perf/tools/final_table.py 20261206-0014 --cand candF --csv ab-final.csv
python3 /home/user/bh-perf/tools/summarize.py --ab <base run dir> <cand run dir>
```

## A/B results (baseline final_ab.sh stamp 20261206-0014, candidate `candF` = 183a9f2)

| Op | Scheme | Size | Base pipelined ms, median (min–max) | Cand pipelined ms, median (min–max) | Speedup (pipelined) | Base host ms | Cand host ms | Speedup (host) | Verify base/cand | Cand max(excess, direct) / tol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1d forward | bior3.9 | 10,000,000 | 7.197 (7.180–7.200) | 0.863 (0.859–0.863) | 8.34× | 7.215 | 0.868 | 8.31× | pass/pass | 3.19e-07 / 1.10e-05 |
| 1d forward | bior3.9 | 33,554,432 | 23.870 (23.852–23.903) | 2.667 (2.666–2.668) | 8.95× | 23.913 | 2.680 | 8.92× | pass/pass | 3.79e-07 / 1.10e-05 |
| 1d forward | bior3.9 | 100,663,296 | 71.172 (71.150–71.228) | 7.894 (7.882–7.903) | 9.02× | 71.242 | 7.897 | 9.02× | pass/pass | 3.59e-07 / 1.10e-05 |
| 1d forward | coif5 | 10,000,000 | 19.783 (19.767–19.786) | 0.859 (0.857–0.864) | 23.02× | 19.805 | 0.868 | 22.81× | pass/pass | 4.63e-07 / 1.10e-05 |
| 1d forward | coif5 | 33,554,432 | 65.753 (65.740–65.775) | 2.635 (2.631–2.641) | 24.95× | 65.797 | 2.641 | 24.92× | pass/pass | 4.91e-07 / 1.10e-05 |
| 1d forward | coif5 | 100,663,296 | 196.784 (196.756–196.801) | 7.783 (7.780–7.807) | 25.28× | 196.769 | 7.801 | 25.22× | pass/pass | 5.18e-07 / 1.10e-05 |
| 1d forward | coif17 | 10,000,000 | 56.490 (56.475–56.501) | 0.881 (0.879–0.882) | 64.13× | 56.504 | 0.887 | 63.73× | pass/pass | 3.69e-06 / 1.10e-05 |
| 1d forward | coif17 | 33,554,432 | 188.615 (188.562–188.626) | 2.726 (2.724–2.726) | 69.20× | 188.632 | 2.737 | 68.92× | pass/pass | 4.13e-06 / 1.10e-05 |
| 1d forward | coif17 | 100,663,296 | 565.095 (565.088–565.114) | 8.027 (8.017–8.064) | 70.40× | 565.110 | 8.031 | 70.37× | pass/pass | 4.51e-06 / 1.10e-05 |
| 1d inverse | bior3.9 | 10,000,000 | 10.195 (10.190–10.206) | 0.907 (0.906–0.908) | 11.24× | 10.208 | 0.915 | 11.16× | pass/pass | 2.65e-07 / 1.10e-05 |
| 1d inverse | bior3.9 | 33,554,432 | 28.888 (28.870–28.910) | 2.867 (2.857–2.900) | 10.07× | 28.896 | 2.875 | 10.05× | pass/pass | 2.38e-07 / 1.10e-05 |
| 1d inverse | bior3.9 | 100,663,296 | 83.055 (83.047–83.079) | 9.508 (9.487–9.607) | 8.74× | 83.075 | 9.529 | 8.72× | pass/pass | 2.92e-07 / 1.10e-05 |
| 1d inverse | coif5 | 10,000,000 | 23.864 (23.856–23.879) | 0.898 (0.896–0.901) | 26.59× | 23.884 | 0.904 | 26.43× | pass/pass | 3.53e-07 / 1.10e-05 |
| 1d inverse | coif5 | 33,554,432 | 74.884 (74.876–74.887) | 2.837 (2.834–2.842) | 26.40× | 74.911 | 2.848 | 26.30× | pass/pass | 2.98e-07 / 1.10e-05 |
| 1d inverse | coif5 | 100,663,296 | 220.903 (220.895–220.921) | 9.750 (9.732–9.768) | 22.66× | 220.939 | 9.769 | 22.62× | pass/pass | 3.34e-07 / 1.10e-05 |
| 1d inverse | coif17 | 10,000,000 | 60.088 (60.081–60.094) | 1.033 (1.032–1.035) | 58.15× | 60.141 | 1.043 | 57.69× | pass/pass | 3.71e-06 / 1.10e-05 |
| 1d inverse | coif17 | 33,554,432 | 196.435 (196.407–196.443) | 3.148 (3.146–3.155) | 62.40× | 196.485 | 3.156 | 62.25× | pass/pass | 3.69e-06 / 1.10e-05 |
| 1d inverse | coif17 | 100,663,296 | 585.082 (585.067–585.102) | 9.646 (9.616–9.654) | 60.66× | 585.117 | 9.674 | 60.49× | pass/pass | 4.25e-06 / 1.10e-05 |
| 2d forward | bior3.9 | 3,200 | 11.821 (11.820–11.824) | 0.813 (0.810–0.822) | 14.55× | 11.836 | 0.825 | 14.34× | pass/pass | 3.84e-07 / 2.10e-05 |
| 2d forward | bior3.9 | 5,792 | 30.144 (30.139–30.147) | 2.353 (2.341–2.377) | 12.81× | 30.170 | 2.346 | 12.86× | pass/pass | 3.61e-07 / 2.10e-05 |
| 2d forward | bior3.9 | 10,240 | 96.853 (96.850–96.863) | 7.183 (7.122–7.223) | 13.48× | 96.882 | 7.243 | 13.38× | pass/pass | 3.97e-07 / 2.10e-05 |
| 2d forward | coif5 | 3,200 | 30.993 (30.974–31.003) | 0.899 (0.898–0.909) | 34.48× | 31.028 | 0.907 | 34.19× | pass/pass | 6.43e-07 / 2.10e-05 |
| 2d forward | coif5 | 5,792 | 87.040 (87.038–87.042) | 2.692 (2.654–2.724) | 32.33× | 87.089 | 2.690 | 32.37× | pass/pass | 5.42e-07 / 2.10e-05 |
| 2d forward | coif5 | 10,240 | 271.137 (271.134–271.141) | 8.117 (8.041–8.156) | 33.40× | 271.159 | 8.192 | 33.10× | pass/pass | 6.13e-07 / 2.10e-05 |
| 2d forward | coif17 | 3,200 | 130.139 (130.135–130.141) | 1.304 (1.302–1.307) | 99.78× | 130.181 | 1.309 | 99.42× | pass/pass | 4.49e-06 / 2.10e-05 |
| 2d forward | coif17 | 5,792 | 363.775 (363.765–363.782) | 3.251 (3.233–3.279) | 111.90× | 363.829 | 3.269 | 111.30× | pass/pass | 5.33e-06 / 2.10e-05 |
| 2d forward | coif17 | 8,192 | 688.076 (688.075–688.079) | 5.944 (5.924–5.982) | 115.75× | 688.104 | 5.978 | 115.10× | pass/pass | 4.55e-06 / 2.10e-05 |
| 2d forward | coif17 | 10,240 | 1089.021 (1089.018–1089.030) | 8.583 (8.575–8.622) | 126.88× | 1089.060 | 8.631 | 126.18× | pass/pass | 4.90e-06 / 2.10e-05 |
| 2d inverse | bior3.9 | 3,200 | 8.499 (8.492–8.512) | 0.742 (0.739–0.746) | 11.45× | 8.505 | 0.747 | 11.39× | pass/pass | 4.26e-07 / 2.10e-05 |
| 2d inverse | bior3.9 | 5,792 | 23.549 (23.542–23.554) | 2.122 (2.101–2.127) | 11.10× | 23.587 | 2.126 | 11.09× | pass/pass | 3.41e-07 / 2.10e-05 |
| 2d inverse | bior3.9 | 10,240 | 70.529 (70.525–70.544) | 6.066 (6.023–6.109) | 11.63× | 70.554 | 6.100 | 11.57× | pass/pass | 4.19e-07 / 2.10e-05 |
| 2d inverse | coif5 | 3,200 | 30.527 (30.514–30.533) | 0.738 (0.734–0.741) | 41.35× | 30.539 | 0.744 | 41.04× | pass/pass | 4.26e-07 / 2.10e-05 |
| 2d inverse | coif5 | 5,792 | 78.873 (78.869–78.876) | 2.089 (2.080–2.102) | 37.75× | 78.909 | 2.104 | 37.50× | pass/pass | 4.27e-07 / 2.10e-05 |
| 2d inverse | coif5 | 10,240 | 236.520 (236.518–236.522) | 5.965 (5.942–5.988) | 39.65× | 236.544 | 5.970 | 39.62× | pass/pass | 4.19e-07 / 2.10e-05 |
| 2d inverse | coif17 | 3,200 | 143.316 (143.296–143.330) | 1.103 (1.100–1.107) | 129.97× | 143.364 | 1.111 | 129.06× | pass/pass | 4.22e-06 / 2.10e-05 |
| 2d inverse | coif17 | 5,792 | 414.926 (414.920–414.930) | 2.846 (2.843–2.859) | 145.81× | 414.981 | 2.855 | 145.34× | pass/pass | 4.57e-06 / 2.10e-05 |
| 2d inverse | coif17 | 8,192 | 767.738 (767.737–767.740) | 5.268 (5.265–5.283) | 145.74× | 767.766 | 5.287 | 145.22× | pass/pass | 4.63e-06 / 2.10e-05 |
| 2d inverse | coif17 | 10,240 | — | 7.604 (7.595–7.610) | — | — | 7.615 | — | missing/pass | 4.78e-06 / 2.10e-05 |

The excess and direct columns use the harness's rule: errors are normalised by max(1, max|ref|), and the tolerance is 1e-5 (1D) or 2e-5 (2D) plus 8·eps.

### Capacity failure and replacement point

- **Failure:** the baseline fails coif17 2D inverse at side 10240. Raised by tt-metal `program.cpp:3321` (TT_FATAL): "Program size (71664) too large for kernel config buffer (70656) on TENSIX". It is a kernel-config-buffer limit, not the 512 MiB request limit, which was kept.
  - The candidate runs that cell: 7.604 ms, pass.
- **Replacement point:** following the handoff, a matched lower point at side 8192 (`configs/blackhole-2d-8192.toml`, a copy of the config with `sides = [8192]`) was run on both sides for coif17. Both pass:
  - inverse: 767.738 → 5.268 ms, 145.7×
  - forward: 688.076 → 5.944 ms, 115.8×
- **1D:** every 1D large case (100,663,296) qualified on both sides.

## What changed (commits on `perf/blackhole`, author ke1rro)

| Commit | Change | Measured effect (pipelined, verified) |
|---|---|---|
| d8a3d5b | Benchmark-only harness diff, identical to the baseline's | — |
| 7bb1972 | **P1** bulk DMA initialisation of 1D lifting streams | 10M fwd: bior3.9 7.19 → 3.80 ms (1.89×), coif17 1.06×. 10M inv: bior3.9 1.67×, coif17 1.07× |
| ab4e3fd | **P2** hoist the 2D forward polyphase split out of the per-row loop | 3200 fwd: bior3.9 1.42×, coif17 1.09×. Inverse control unchanged (0.99×, 1.00×) |
| 55e0886 | **P3** batch the Blackhole ILWT interleave over 96 sticks | Over P1, 10M inv: bior3.9 6.13 → 5.27 ms (1.16×), coif17 1.02× |
| 35a22ff | Flat-frame in-place 1D lifting. Element-shifted windows are unpacked straight from L1 by datum offset: unpacker ADC X start, 16 B CB pages | 10M fwd: bior3.9 1.12, coif17 2.72 ms. 10M inv: 1.89, 3.51 ms |
| 8bd5dc6 | Aligned-tap SFPU stencil, double-buffered frame sets, fast stick writer, 4 KiB reader pieces | 10M fwd: about 0.86 / 1.29 ms. 10M inv: about 0.92 / 1.36 ms (bior3.9 / coif17) |
| 6f9d75d, 6b384f4 | Two-pass flat 2D with a device barrier. The cached-L0 deinterleave overlaps reads, and 64 B writes stay DRAM-local | 3200 bior3.9 fwd/inv 0.91 / 0.97 ms; coif17 3.06 / 2.85 ms |
| ab97f60, ae96b3a | Pass-1 items interleaved across cores; column-blocked inverse intermediate (32 rows × 16 strips per page) | Part of the 2D reduction to the f6c5e3b … 866b74d state |
| f6c5e3b, ab4e747 | Unpack-to-DEST pipelined against the SFPU across DEST halves; halves released without ZEROACC re-validation | — |
| 866b74d | SFPLOADMACRO schedules the aligned-tap MADs and stores (one load + MAD + store per macro, replayed) | 3200 coif17: fwd 3.06 → 1.30 ms, inv 2.85 → 1.12 ms |
| 41c381d | Removed diagnostic hooks and superseded paths; flat paths always on for Blackhole | Cleanup; slice re-measured afterwards |
| eac23fd | Flat 2D for every boundary mode (forward x/y extension via `signal_extension.hpp`; inverse gate dropped) and for batched images (per-image item ranges and page offsets) | Other 2D boundary modes at 1024: geomean 16.2× over the fallback. Batched 2D: 14–148×. Symmetric single-image unchanged |
| 2da501c, 183a9f2 | Intermediate DRAM pitches kept off bank-conflicting powers of two. Forward column pages are padded to an odd multiple of 8 KiB; the inverse row-block stride is odd | 10240: fwd 1.15–1.20×, inv bior3.9 / coif5 1.28× / 1.30×. 3200 inv 1.02–1.05×. 8192 coif17 fwd 1.60×. 5792 neutral |

**Scope.** Each operation first tries to build the flat program (`try_build_*flat*_workload`). If a precondition fails, it builds the original program, i.e. the original kernels with P1–P3 (the fallback). Nothing is rejected; uncovered cases run at roughly the baseline speed.
- **1D flat path:** Blackhole, every boundary mode and batch size. It falls back only on other architectures and for signals so short that a split stream is shorter than a lifting step's tap count (`flat_plan_supported`).
- **2D flat path (since eac23fd):** Blackhole, every boundary mode and batch size. All input and output tensors must be FP32 TILE DRAM-interleaved with 4 KiB pages, and one image row must fit a core's L1 frame budget. Other layouts, other architectures (Wormhole) and tiny images fall back. Before eac23fd, 2D was symmetric and batch 1 only; that is what the A/B above measured.
- The unoptimised revision stays buildable as `/home/user/ttwt-base`.

**Diff.** The implementation diff is `implementation-d8a3d5b..183a9f2.diff`, 14 files, +4228/−10. The main new files are:
- `planner/flat_plan.hpp` and `planner/flat_plan_2d.hpp`
- `kernels/compute/lwt_flat_compute.cpp`
- `kernels/dataflow/lwt_flat*_{reader,writer}.cpp`
- `kernels/sfpi/horizontal_stencil_sfpi.h`
- `protocol/flat2d_config.hpp`

## All-scheme sweep (101 schemes)

All 101 canonical schemes, symmetric mode, sizes 1D 1,000,000 and 10,000,000 and 2D 1024² and 3200², both directions. The handoff settings were otherwise unchanged (3 warm-ups, 5 samples, batch 2, `--verify`), with base then candidate per size tier (`sweep_all.sh`, `configs/sweep-all-schemes.toml`). The candidate binary is 183a9f2; eac23fd does not change this path. That gives 808 cases per side.
- All 808 are faster on the candidate. 800 pass on both sides.
- The 8 `dmey` cases are classified `known_factorization_error` on both sides; dmey's lifting factorisation is approximate. Their timings are valid and are included in the tables below.

Overall geomean speedup: 20.6× (min 3.2×, max 129.7×). By operation over both sizes: 1D forward 13.7×, 1D inverse 20.0×, 2D forward 25.0×, 2D inverse 26.1×.

| Op | Size | Geomean speedup | Min (scheme) | Max (scheme) | Candidate pipelined ms: median, min–max |
|---|---:|---:|---|---|---|
| 1d forward | 1,000,000 | 10.1× | 3.2× (haar) | 30.9× (coif17) | 0.190, 0.142–0.236 |
| 1d inverse | 1,000,000 | 17.9× | 8.3× (rbio1.5) | 34.4× (coif17) | 0.124, 0.106–0.222 |
| 1d forward | 10,000,000 | 18.6× | 6.6× (haar) | 64.2× (coif17) | 0.855, 0.812–0.881 |
| 1d inverse | 10,000,000 | 22.2× | 10.2× (bior2.8) | 58.1× (coif17) | 0.891, 0.859–1.035 |
| 2d forward | 1,024 | 21.5× | 9.4× (haar) | 52.2× (coif17) | 0.162, 0.113–0.347 |
| 2d inverse | 1,024 | 22.9× | 4.3× (haar) | 108.2× (coif17) | 0.132, 0.111–0.274 |
| 2d forward | 3,200 | 28.9× | 8.7× (haar) | 100.1× (coif17) | 0.859, 0.702–1.301 |
| 2d inverse | 3,200 | 29.7× | 5.3× (haar) | 129.7× (coif17) | 0.737, 0.676–1.104 |

| Family | Schemes | Geomean (all ops and sizes) | 1D | 2D |
|---|---:|---:|---:|---:|
| bior | 14 | 9.9× | 8.4× | 11.5× |
| coif | 17 | 34.5× | 26.4× | 45.2× |
| db | 37 | 28.2× | 21.8× | 36.6× |
| dmey | 1 | 43.2× | 35.4× | 52.6× |
| haar | 1 | 6.6× | 6.7× | 6.6× |
| rbio | 14 | 10.0× | 8.4× | 11.8× |
| sym | 17 | 20.9× | 17.6× | 24.9× |

**Why the speedup varies.**
- **Scheme length.** The baseline spends about one stream pass per lifting step, so its time grows with the step count. The candidate's time is set by memory traffic and is nearly the same for every scheme; at 10M 1D forward it is 0.81–0.88 ms for all 101 schemes.
- **Short schemes gain least.** Short schemes (haar, db2, bior1–3, rbio1–3, coif1, sym4) gain 3–15×; long ones (coif12–17, db30–38) gain 30–130×.
- **Fixed cost per call.** About 0.1 ms per call (launch, device barrier, pipeline fill) caps small inputs: 1D forward at 1M is 10.1× against 18.6× at 10M.
- **Per-case floors:**
  - 1D forward reads its input from one DRAM bank;
  - 2D inverse with short schemes is bound by the RISC-V interleave and the 64 B intermediate writes (haar 2D inverse 4.3–5.3×).

The per-scheme table (8 columns × 101 schemes) and the CSV are `sweep-20261206-0849-ab.md` / `.csv`. Medians come from `tools/sweep_table.py`. They are cross-checked against the campaign's own `summary.csv` pipelined medians: 1616/1616 match. The final A/B table above is also 75/75.

## Other 2D boundary modes and batched 2D (commit eac23fd)

eac23fd extends the 2D flat path in two ways:
- **Boundary modes.** The forward reader now builds the x and y extensions for every boundary mode with the library's `signal_extension.hpp` policies. Symmetric keeps its exact previous code. The inverse needs no extension (as in 1D), so its symmetric-only gate was dropped.
- **Batched images.** Pass items of image b follow those of image b − 1, and every tensor page index is offset by b times the per-image page count. The compute kernel is unchanged.

**Symmetric single-image regression check.** Outputs are byte-identical to 183a9f2 in all three checks below, and times stay within ±1.6 %:
- 2D 3200 slice (6 cases);
- 2D 10240 slice (6 cases);
- symmetric 2D edge config (50 cases).

**Seven other boundary modes, 2D edge config** (sides 64, 333, 1024; haar, db2, bior3.9, coif5, coif17; both directions; candidate vs baseline). These previously used the fallback.
- **Correctness:** zero, constant, periodic, antisymmetric, antireflect and reflect pass 30/30 on both sides. smooth passes 27/30 on both; the coif17 forward failures are pre-existing, see below.
- **Speedup at 1024:** geomean 16.2× (4.4×–108×).
  - zero / constant / periodic / antisymmetric / reflect: coif17 forward about 48–58×, inverse about 106–108×.
  - smooth and antireflect forward gain less (coif5 13–14×, coif17 21×). Their extensions are affine and are computed with software floating point on the data-movement RISC-V (no FPU), one source-row fetch at a time.
- **Program size:** coif17 at 10240 fits the kernel config buffer in antireflect and smooth (the largest readers). antireflect passes.

**Batched 2D** (`[B, 1, H, W]`, symmetric). Host-observed time per call from `probe/batch_probe.cpp time2d` (no trace, program cache warm, 10 calls):

| Case | Baseline fwd / inv ms | Candidate fwd / inv ms | Speedup fwd / inv |
|---|---:|---:|---:|
| bior3.9, B = 4, 1024² | 7.054 / 4.579 | 0.387 / 0.323 | 18.2× / 14.2× |
| coif5, B = 4, 1024² | 17.124 / 17.742 | 0.446 / 0.337 | 38.4× / 52.6× |
| coif17, B = 4, 1024² | 71.120 / 118.294 | 0.962 / 0.802 | 73.9× / 147.5× |
| bior3.9, B = 8, 512² | 4.502 / 2.734 | 0.265 / 0.188 | 17.0× / 14.5× |
| coif17, B = 8, 512² | 85.897 / 79.869 | 1.006 / 0.796 | 85.4× / 100.3× |
| coif17, B = 1, 1024² (reference) | 18.029 / 29.615 | 0.345 / 0.271 | 52.3× / 109.3× |

## Correctness and edge checks (final or post-cleanup builds)

| Check | Result |
|---|---|
| `--verify` on every timed case (NaN-poisoned outputs, PyWavelets reference) | 38/38 pass (table above) |
| Symmetric 1D edge config (`configs/edge-sym.toml`; odd lengths, short signals, 5 schemes) | 40/40 pass |
| Symmetric 2D edge config (`configs/edge2d-sym.toml`; sides 64, 97, 200, 333, 1000; 5 schemes), final layout | 50/50 pass |
| Antireflect, 1D (flat path) + 2D (fallback) (`configs/edge-antireflect2.toml` via `run_slice_anymode.sh`) | 70/70 pass |
| 1D in the other six boundary modes on the flat path: zero, constant, periodic, antisymmetric, smooth, reflect (`configs/edge-1d-<mode>.toml`; 5 schemes, lengths 1000 to 1,000,001, both directions), candidate and baseline | 237/240 pass on both sides. All 240 candidate outputs are byte-identical to the baseline's. The 3 failures are pre-existing (below) |
| Stick-native 1D inverse input | 20/20 pass |
| Odd and rectangular 2D on the flat path (97×333, 333×97, 1000×64, 64×1000, 1024×4096, 4096×96, 2049×777; bior3.9, coif5, coif17; forward and round-trip inverse; harness metric vs PyWavelets) | 42/42 pass, after both pitch commits (power-of-two shapes re-checked on 183a9f2) |
| Batched 1D (db2, bior3.9, coif5, coif17; batch 2–150, lengths 33 to 1,000,001) vs independent single runs | 20/20 bit-identical |
| Batched 2D vs single-image runs | eac23fd (flat): 12/12 byte-identical (db2, bior3.9, coif5, coif17; B = 2 at 64 and 333, B = 3 at 1024). Before, batched 2D used the fallback and differed by ≤ 4.1e-5 |
| Batched 2D vs PyWavelets, eac23fd | 10/10 pass: coif17 B = 3 1024², bior3.9 B = 3 1024², coif5 B = 2 333×97, coif17 B = 4 97×333, bior3.9 B = 2 2049×777 |
| 2D, seven other boundary modes (`configs/edge-2d-<mode>.toml`), eac23fd vs baseline | 207/210 pass on both sides. smooth coif17 forward fails on both, see below |
| Symmetric 2D after eac23fd (3200, 10240, edge config) | 62/62 byte-identical to 183a9f2 |

Pre-existing issues, not regressions (the baseline output is bit-identical in both):
- Batched coif17 2D at batch 3, side 1024: forward exceeded the 2D tolerance on the fallback (2.98e-5 vs 2.1e-5). Since eac23fd it runs on the flat path and passes (1.65e-5).
- coif17 1D forward in `smooth` mode at lengths 1000, 4097 and 100,003: about 7.2e-5 to 8.8e-5 against fp64, vs a tolerance of 1.1e-5. Length 1,000,001 passes.
- coif17 2D forward in `smooth` mode (64, 333, 1024; also 10240): fails on both sides. The baseline is at 2.8e-3 to 3.4e-3; the flat path (eac23fd) is at 1.2e-4 to 1.7e-4. Same numerical class as the 1D case: smooth extrapolation over a 102-tap filter.

## Rejected, inconclusive and blocked proposals

**Rejected (measured, no gain or slower):**
- **Archived handoff proposals:** short inverse output interleave, route configuration loads and aligned staging. These were superseded on the main-set path by the flat redesign and not pursued separately.
- **1D:**
  - Retuning chunks per core.
  - Double-buffered transaction-ID reads: more bytes in flight slowed the single-bank reads.
  - 16 KiB and 32 KiB reader pieces.
- **2D work layout:**
  - R = 16 rows per horizontal chunk; 8 is best.
  - Interleaving pass-0 items: slower for the inverse.
  - 3 y-chunks per strip.
  - Strip-major intermediate.
  - Inverse intermediate column blocks of 2, 4, 8 or 64 strips; 16 is best.
  - Inverse row blocks of 8, 16 or 64 rows; 32 is best, re-measured after the odd-stride change.
- **2D data movement:**
  - Splitting the forward deinterleave copy across NCRISC and BRISC: about 0.15 ms simulated upper bound, not worth the synchronisation.
  - Dual-NoC writer: link contention with the reader's NoC.
  - Rotating each chunk's tile-column sweep to spread image-tile DRAM accesses: no effect at 8192. The conflict was in the intermediate, not the image tensor.
  - Forward column-page granules: 1, 2 and 4 KiB are worse than 8 KiB, 16 KiB is equal, 32 KiB is worse.
- **Compute:** ADC-counter unpack addressing instead of per-tile addresses: about 0%.

**Inconclusive or parked:**
- Deriving shifted taps inside the SFPU (SFPSHFT2 sub-vector shifts / lane rotation), which would remove the unpacks of shifted windows. The unpacker (throttle ×4, about 64 cycles per 4 KiB FP32 tile) now bounds coif17 2D compute. Parked for complexity: the lane/phase mapping across faces and tiles was not completed.
- Packer Downsample_mask / unpacker Upsample_and_interleave to deinterleave or interleave in the pack and unpack stages, replacing the RISC-V copy that bounds bior3.9 2D. Documented hardware behaviour with no known usage; untested.

**Blocked by the problem definition or constraints:**
- 1D inputs (`[W]` forward, both `[W/2]` coefficient tensors inverse) are single-page tensors in one DRAM bank. Measured single-bank read is about 62 GB/s, which puts the 10M floor near 0.73 ms against the measured 0.86 ms. Changing the input layout would change the problem definition.
- Driver, firmware, clock and TDP changes are excluded by instruction.

## Remaining checks and open items

- The Python pytest targets in the handoff were not run: this build has no Python bindings. The campaign edge configs and the native probe above cover the same paths (odd lengths, odd and rectangular 2D, all eight 1D boundary modes, the antireflect 2D fallback, stick-native, batched).
- Wormhole is not covered: no hardware. The flat paths are gated to `tt::ARCH::BLACKHOLE`. The shared fallback kernels touched by P1–P3 were exercised only on Blackhole.
- Band tensors whose tiles-per-row is a power of two (for example side 8160 with bior3.9, 128 tiles per row) still read and write at power-of-two bank pitches. 8160 runs slower than 8224 (6.07 vs 5.80 ms forward). That layout belongs to the caller, so a fix would have to reorder accesses. Not in the matrix; not addressed.
- Forward transforms in the affine boundary modes (antireflect, smooth) are slower than in the other modes on the flat path:
  - 1D antireflect, coif17 at 1,000,001: 480 µs vs about 250 µs;
  - 2D at 1024: antireflect coif17 2.50 ms vs about 0.35 ms; smooth coif5 0.51 vs about 0.18 ms.
  - Their extensions are computed with software floating point on the data-movement cores. The 2D y extension also fetches its source rows one halo row at a time, with a barrier per row. Batching those fetches and hoisting the per-line constants is the next step; not done.
- Residual bottlenecks:
  - 2D coif17 compute is bound by unpacker bandwidth.
  - 2D bior3.9 and coif5 are bound by the RISC-V deinterleave and interleave copies plus 64 B intermediate traffic: about 2× the DRAM-traffic floor at 3200.
  - 1D is bound by single-bank DRAM.

## Artifacts (server-local, `/home/user/bh-perf`)

- `deliverable/`:
  - `REPORT.md` (this file)
  - `ab-final.md` and `ab-final.csv` (A/B table with raw medians, min and max)
  - `implementation-d8a3d5b..183a9f2.diff` and `harness-ec12822..d8a3d5b.diff`
- Run directories hold the manifests, `verification.csv`, native JSONL logs, `wall_raw.csv` per-repetition samples, and `slice-provenance.txt` with the binary sha:
  - `runs/final-20261206-0014-base-<dim>-<size>`: baseline.
  - `runs/final-20261206-0014-candF-<dim>-<size>`: final candidate.
  - `runs/final-20261206-0014-{cand,cand2,cand3}-…`: intermediate candidates 41c381d, 2da501c and the 8 KiB granule.
  - `runs/final-20261206-0014-{base,candF}-2d-8192`: replacement point.
  - Slice logs are in `logs/`.
- Edge runs:
  - `runs/edge2d-g8k`, `runs/edge2d-pad`, `runs/edge-ar2-000821`, `runs/edge-stick-000852`
  - `runs-diag/clean-edge-sym-000607`
  - Rectangle checks: scratch dumps plus `tools/run_with_tt_env.py` and `probe/batch_probe.cpp` (`dump2d` mode).
- All-scheme sweep: `runs/sweep-20261206-0849-{base,cand}-<dim>-<size>`, table `runs/sweep-20261206-0849-ab.{md,csv}` (`tools/sweep_table.py`, `sweep_all.sh`).
- eac23fd checks: `runs/edge2d-<mode>-{cand,base}`, `runs/modes2d-*`, `runs/big2d-*`, `logs/batch-probe-flat2d.log`, `logs/results-batched2d-flat.txt`, `logs/batched2d-timing.txt`. Six other 1D modes: `runs/edge1d-<mode>-{084604,base}`.
- Diagnostic sweeps (not A/B evidence): `runs-diag/` (`sweep-pow2`, `rot37-bior`, `pad-bior`, `granule*`, `invrb-*`, `cand-2d-8192-all`).

`/home/user` is pod-ephemeral; the report and the code also live on branch `perf/blackhole`.
