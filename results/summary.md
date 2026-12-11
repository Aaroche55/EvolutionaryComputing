# Assignment 2 experiments

30 seeds (1-30) per setting. Level 1 runs all play 1,002,000 games. Clear times in seconds.
A12 = probability that a run of the best config beats a run of the setting (0.5 = no difference).
p = two-sided Wilcoxon rank-sum vs best config (no clear ranks below any clear), Holm-corrected.

## Level 1

| Setting | Cleared | Best | Worst | Mean | Median | Std | Games to 1st clear (median) | A12 | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| Best (pop 2000, k 5, 400 genes, 5/L, tiered) | 30/30 | 24.07 | 33.20 | 27.73 | 26.98 | 2.47 | 68,000 | - | - |
| Sum fitness | 30/30 | 21.57 | 25.12 | 22.91 | 22.99 | 0.80 | 108,000 | 0.01 | < 0.001 |
| Mutation 1/L | 30/30 | 28.37 | 41.87 | 35.56 | 35.25 | 3.56 | 46,000 | 0.97 | < 0.001 |
| 1000 genes | 30/30 | 26.97 | 51.87 | 37.12 | 36.21 | 5.83 | 60,000 | 0.96 | < 0.001 |
| Tournament k = 3 | 30/30 | 24.64 | 32.82 | 27.97 | 27.75 | 2.15 | 74,000 | 0.54 | 0.610 |
| Population 400 | 30/30 | 25.22 | 43.22 | 31.73 | 30.22 | 5.68 | 17,600 | 0.71 | 0.010 |
| Assignment 1 default | 30/30 | 29.12 | 54.77 | 40.92 | 40.22 | 6.01 | 18,000 | 0.99 | < 0.001 |
| Random search | 0/30 | - | - | - | - | - | - | 1.00 | < 0.001 |
| Hill climber (1+1) | 27/30 | 33.22 | 78.82 | 57.63 | 59.30 | 13.67 | 35,861 | 1.00 | < 0.001 |

![Final times](level1_final.png)

![Convergence](level1_convergence.png)

![First clear](level1_first_clear.png)

## OneMax and deceptive trap

Budget 200,000 evaluations; runs stop at the optimum. GA: population 200, k = 5, mutation 1/L, the same
operators as level 1. p = Wilcoxon rank-sum on best fitness vs the GA (uncorrected).

| Problem | Algorithm | Solved | Best | Worst | Mean | Median | Std | Evals to optimum (median) | p vs GA |
|---|---|---|---|---|---|---|---|---|---|
| onemax | ga | 30/30 | 1000 | 1000 | 1000.0 | 1000.0 | 0.0 | 90,859 | - |
| onemax | random | 0/30 | 578 | 565 | 570.9 | 571.0 | 3.3 | - | < 0.001 |
| onemax | hillclimb | 30/30 | 1000 | 1000 | 1000.0 | 1000.0 | 0.0 | 16,308 | - |
| trap | ga | 0/30 | 358 | 335 | 347.4 | 347.0 | 4.9 | - | - |
| trap | random | 0/30 | 192 | 179 | 182.7 | 182.5 | 2.7 | - | < 0.001 |
| trap | hillclimb | 0/30 | 322 | 310 | 315.5 | 316.0 | 2.9 | - | < 0.001 |

![Benchmarks](bench.png)

## Rastrigin (external benchmark)

Set up as in Mayer and Lobet's GA study (function 8): x_i in [-5.12, 5.12] on 12 Gray-coded bits, the
domain shifted by a random number of grid steps in [-0.5, 0.5] per run, success = f <= 1e-4 (on this grid,
x = 0 exactly), budget 10,000 n evaluations. GA: the level 1 operators, k = 5, mutation 1/L. 100 seeds
per setting, as the paper ran 100; seeds 1-30 are the ones used everywhere else. Shifted-Gray mutation:
the paper's mutation (their Appendix B) in place of ours, with nothing else changed.
Solved: count, then the 95% Wilson interval for the success rate. p vs published = Fisher's exact test
of the success count against the published GA's (94/100 at n = 10, 97/100 at n = 20).
n_eval = evaluations spent before the target, failed runs included, per success (the paper's measure);
n*_eval = mean over successful runs. A12 = probability a GA run ends lower than a run of the setting.
p = two-sided Wilcoxon rank-sum on final f vs the GA (uncorrected).

| n | Setting | Solved | p vs published | Best f | Worst f | Mean | Median | Std | n_eval | n*_eval | A12 | p vs GA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | GA (pop 200, Gray) | 27/100 (19%-36%) | < 0.001 | 0.000 | 4.975 | 1.144 | 0.995 | 0.973 | 311,318 | 40,947 | - | - |
| 10 | GA + shifted-Gray mutation | 100/100 (96%-100%) | 0.029 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 27,400 | 27,400 | 0.14 | < 0.001 |
| 10 | GA, plain binary | 1/100 (0%-5%) | < 0.001 | 0.000 | 5.086 | 1.789 | 1.298 | 1.312 | 9,943,897 | 43,897 | 0.72 | < 0.001 |
| 10 | GA, pop 50 | 3/100 (1%-8%) | < 0.001 | 0.000 | 6.965 | 3.180 | 2.985 | 1.452 | 3,278,142 | 44,809 | 0.87 | < 0.001 |
| 10 | Random search | 0/100 (0%-4%) | < 0.001 | 35.899 | 68.015 | 56.601 | 57.796 | 5.938 | - | - | 1.00 | < 0.001 |
| 10 | Hill climber (1+1) | 0/100 (0%-4%) | < 0.001 | 0.995 | 12.934 | 4.099 | 3.980 | 1.904 | - | - | 0.93 | < 0.001 |
| 20 | GA (pop 200, Gray) | 0/100 (0%-4%) | < 0.001 | 0.995 | 14.924 | 5.940 | 5.970 | 2.165 | - | - | - | - |
| 20 | GA + shifted-Gray mutation | 100/100 (96%-100%) | 0.246 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 55,348 | 55,348 | 0.00 | < 0.001 |
| 20 | GA, plain binary | 0/100 (0%-4%) | < 0.001 | 3.173 | 19.683 | 8.275 | 7.528 | 2.998 | - | - | 0.74 | < 0.001 |
| 20 | GA, pop 50 | 0/100 (0%-4%) | < 0.001 | 1.990 | 16.914 | 8.905 | 8.955 | 2.923 | - | - | 0.80 | < 0.001 |
| 20 | Random search | 0/100 (0%-4%) | < 0.001 | 150.886 | 199.453 | 174.524 | 175.509 | 9.569 | - | - | 1.00 | < 0.001 |
| 20 | Hill climber (1+1) | 0/100 (0%-4%) | < 0.001 | 3.980 | 25.869 | 12.627 | 11.940 | 4.943 | - | - | 0.92 | < 0.001 |

Published (Mayer and Lobet, 100 runs each, same encoding, shift, target and cap):

| n | Algorithm | Success | n_eval | n*_eval |
|---|---|---|---|---|
| 10 | GA + local optimisation + shifted Gray | 94% | 7,800 | 7,264 |
| 20 | GA + local optimisation + shifted Gray | 97% | 18,950 | 18,269 |
| 20 | CMA-ES (pop 50) | 0% | - | - |

![Rastrigin](rastrigin.png)
