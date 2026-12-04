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
