# coif17 `smooth` / `antireflect` precision (PyWavelets FP64 reference)

Normalised max error, `*` = above tolerance (1D 1.10e-5, 2D 2.10e-5). Same signal and seed on every branch (`tools/sweep_correctness.py --wavelets coif17,bior3.9 --modes smooth,antireflect`); bior3.9 passes everywhere.

| case | main | perf/blackhole | refactor baseline | candidate |
|---|---:|---:|---:|---:|
| 1d coif17 antireflect 2 forward | 1.89e-04 * | 1.89e-04 * | 1.89e-04 * | 1.89e-04 * |
| 1d coif17 antireflect 3 forward | 2.30e-05 * | 2.30e-05 * | 2.30e-05 * | 2.30e-05 * |
| 1d coif17 smooth 1000 forward | 1.48e-05 * | 1.48e-05 * | 1.48e-05 * | 1.48e-05 * |
| 1d coif17 smooth 17 forward | 1.01e-04 * | 1.01e-04 * | 1.01e-04 * | 1.01e-04 * |
| 1d coif17 smooth 2 forward | 1.50e-04 * | 1.50e-04 * | 1.50e-04 * | 1.50e-04 * |
| 1d coif17 smooth 3 forward | 1.59e-04 * | 1.59e-04 * | 1.59e-04 * | 1.59e-04 * |
| 1d coif17 smooth 33 forward | 1.54e-04 * | 1.54e-04 * | 1.54e-04 * | 1.54e-04 * |
| 1d coif17 smooth 4097 forward | 3.49e-05 * | 3.49e-05 * | 3.49e-05 * | 3.49e-05 * |
| 1d coif17 smooth 5 forward | 3.90e-05 * | 3.90e-05 * | 3.90e-05 * | 3.90e-05 * |
| 1d coif17 smooth 64 forward | 1.99e-05 * | 1.99e-05 * | 1.99e-05 * | 1.99e-05 * |
| 1d coif17 smooth 8 forward | 2.51e-05 * | 2.51e-05 * | 2.51e-05 * | 2.51e-05 * |
| 2d coif17 antireflect [3, 5] forward | 4.75e-03 * | 2.54e-04 * | 2.54e-04 * | 2.54e-04 * |
| 2d coif17 smooth [3, 5] forward | 7.70e-03 * | 8.87e-04 * | 8.87e-04 * | 8.87e-04 * |
| 2d coif17 smooth [3, 5] inverse | 2.42e-05 * | 1.61e-05 | 1.61e-05 | 1.61e-05 |
| 2d coif17 smooth [35, 37] forward | 6.96e-03 * | 2.09e-04 * | 2.09e-04 * | 2.09e-04 * |
| 2d coif17 smooth [64, 64] forward | 2.79e-03 * | 1.38e-04 * | 1.38e-04 * | 1.38e-04 * |
| 2d coif17 smooth [97, 33] forward | 5.96e-03 * | 2.00e-04 * | 2.00e-04 * | 2.00e-04 * |
