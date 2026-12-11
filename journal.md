# Research & Design Journal

## 2026-11-23 — Planning session

Inspiration: Code Bullet's videos of AIs learning to play games [1].

1. **Rewrite the game in Python** with an interface that lets an agent control the character.
   Done with Claude (AI-assisted) [2]: `gallop/` is a headless port of level 1 of
   `og_game/ballinasloe-gallop.html`, where `Game(func, level).run_full()` returns a 0–1 progress score.
2. **Initial population:** random bitstrings. Each group of bits encodes one action (e.g. left, left, right).

**Fitness: ideas so far**

- progress⁻¹ → scale → weight?
- time → scale → weight?
- (open)

## 2026-11-23 — GA design decisions

Implemented in `evolution/`. Decisions, with the reason for each:

- **Representation:** a bitstring of 6 × 1000 bits. Each 6-bit gene is read as an integer and taken
  modulo the 6 actions. Modulo slightly favours actions 0–3 (11/64 each) over LEFT_JUMP and RIGHT_JUMP
  (10/64 each); we accepted this bias to keep the encoding simple.
- **Decision rate and time limit:** 5 actions per second, `max_time` = 200 s, so 1000 genes cover a whole run
  and a genome can never run out. We considered 300 s, but that would need 1500 genes.
- **Fitness (minimise):** `(1 − progress) + min(time, max_time) / max_time`. Both terms lie in [0, 1].
  We chose 1 − progress over 1/progress (the whiteboard idea): 1/progress is undefined when progress = 0 and
  would swamp the time term.
- **Initialisation:** every bit is an independent fair coin flip.
- **Selection and replacement:** each generation, random parent pairs make 400 children. Parents and
  children are pooled (800), and negative tournaments (k = 3: draw 3, remove the worst) cull back to 400.
  Parents carry forward, and the best fitness can never get worse.
- **Crossover:** single point at a random bit position, two children per pair.
- **Mutation:** bit flip with rate 1/L (1/6000, about one flip per child). This wasn't in the original
  plan. We added it because crossover alone can only recombine bits already in the population.
- **Reproducibility:** one seed drives the whole run, and results are identical whatever the number of
  worker processes.
- **Checkpointing:** after every generation we save that generation's best individual, plus the whole
  current population and RNG state. Training can then stop and resume with identical results. We keep only
  the latest population, about 300 KB, rather than every generation's, since resuming only needs the latest.

**First observation (20 generations, seed 1):** best fitness fell from 0.756 to 0.547, and the best got 65% of
the way through the level. However, the time term rewards dying early: about 92% of random genomes fall into
a pit within seconds, and these score better than genomes that survive but get stuck. Best progress
sometimes drops while best fitness improves (generation 2 → 3: 0.438 → 0.388). We should revisit this, e.g.
by counting the time term only for runs that clear the level.

## 2026-11-23 — Experiments: selection pressure, fitness, mutation and population size

Reference point: a hand-made solution clears in 20.46 s; running flat out on flat ground would take 20.44 s,
so about 20.5 s is close to the best possible. Each setting below was tried with **one seed only**, and every
run used a different seed, so these are leads to test, not conclusions.

| Run | k | Fitness | Genes | Mutation / bit | Pop. | First clear | Best clear time |
|---|---|---|---|---|---|---|---|
| seed 2 | 3 | sum | 1000 | 1/6000 | 400 | gen 161 | 42.86 s, plateaued (gen 500) |
| seed 3 | 5 | sum | 1000 | 1/6000 | 400 | gen 49 | 38.22 s (gen 100, not continued) |
| seed 4 | 10 | sum | 1000 | 1/6000 | 400 | gen 28 | 47.72 s, stuck from gen 160 to 200 |
| seed 5 | 5 | tiered | 400 | 5/2400 | 400 | gen 49 | 36.46 s, converged (gen 400, 160k games) |
| seed 6 | 5 | tiered | 400 | 5/2400 | 2000 | gen 34 | **25.91 s**, converged (gen 500, 1M games) |

**Tournament size (k).** Higher k found a first clear sooner (k = 3: gen 161, k = 5: 49, k = 10: 28) but
made the whole population copies of that first clear within about 12 generations. With k = 10, all 400
individuals had identical fitness from generation 160: crossover of identical parents changes nothing, and
the few mutants that differed were culled at once. The final time then depends on how fast that first route
was. k = 5 was the best compromise we saw.

**Fitness scaling doesn't matter, ordering does.** We first thought weighting the time term more heavily
would push for faster clears. But negative tournaments only ask which contender is worse, never by how much,
so rescaling a term changes nothing. Only changes that reorder individuals matter. We added a **tiered**
fitness (`--fitness tiered`): a clear scores `time / max_time` (0–1) and any non-clear scores
`2 − progress` (1–2). Any clear now beats any non-clear, and dying early is no longer rewarded (see the
first observation above). The original "sum" fitness remains the default, so old runs still resume.

**Effective mutation rate.** At 1/L only the genes actually played matter: a 48 s clear uses about 240 of
1000 genes, so about 3 in 4 children played exactly like their parent. We cut the genome to 400 genes (80 s,
which still leaves room for slow clears) and raised the rate to 5/L (about 5 flips per child, about 2.5 in
played genes). `max_time` must now fit in the genome (genes / 5 s), and a config that doesn't is rejected.
With these changes the population stayed diverse far longer: seed 5 still had a 7 s gap between its fastest
and median clear 50 generations after its first clear, where the earlier runs had none.

**Population size.** Raising the population from 400 to 2000 (seed 6) gave the biggest improvement:
25.91 s, against 36.46 s for seed 5. Per game played, though, it was slower at first: after 160k games
seed 6 was at 41.8 s and seed 5 at 36.5 s. But seed 5 had stopped improving by then, while seed 6 kept
finding faster routes for another 300 generations, with the gains per 100 generations shrinking:

| Generations | Gain |
|---|---|
| 100 → 200 | 11.1 s |
| 200 → 300 | 1.9 s |
| 300 → 400 | 1.1 s |
| 400 → 500 | 0.2 s |

At generation 500 the median clear time was within 0.06 s of the best, so we treated the run as converged.
On 12 cores, 100 generations take about 2 minutes at a population of 400 and about 10 minutes at 2000.

**Takeaways so far.** Every run ends converged on one route; the settings decide how good that route is
before diversity runs out. More diversity (moderate k, mutation that hits played genes, a larger population)
consistently gave better final times. The best GA result is still 5.4 s slower than the hand-made solution.

**Next.** Repeat the promising settings over several seeds (the spec asks for 30 seeded runs) before
claiming any effect; consider explicit diversity preservation, e.g. not letting duplicate genomes survive
the cull.

## 2026-11-23 — Speeding up training: Numba vs GPU

At population 2000 a batch of 100 generations took about 10 minutes, too slow for 30 seeded runs per
setting. Profiling showed that playing the games was essentially all of the cost (about 5 µs per physics
tick in pure Python, 15–30 ms per game); the GA operators are negligible. Games are independent, and they
already ran in parallel on all 12 cores, so the remaining lever was the speed of a single game.

**Numba (adopted).** `gallop/fast.py` is a line-by-line translation of the engine into plain variables and
numpy arrays, compiled to machine code with Numba. It uses the same float64 arithmetic in the same order, so
results are bit-identical to the reference engine. We checked this on 685 games covering clears, falls,
goose deaths, stomps, timeouts and respawns, and by re-running seed 6 for 100 generations, which reproduced
the original history exactly. One game now takes about 0.1 ms (≈150× faster), and 100 generations at
population 2000 take about 12 s instead of about 10 minutes. The cost is that the game rules now exist
twice; equivalence tests catch any drift between the two. The Python engine remains the reference, used for
replay and rendering.

**GPU (tried, rejected).** We also wrote a batched PyTorch engine (`gallop/gpu.py`, on the `gpu-engine`
branch) that advances every game of a population one tick at a time, with each `if` of the engine turned
into a mask. It runs on the Apple GPU (MPS) and was compiled with `torch.compile` to fuse operations into
fewer kernels. Getting it to compile at all needed the state packed into a few tensors, and a cap on buffers
per kernel, because Metal allows at most 31. On the CPU in float64 it is bit-identical to Numba.

| Games | Numba (12 cores) | GPU (compiled) | GPU ÷ Numba |
|---|---|---|---|
| 10 k, late-training population | 108 k games/s | 6.5 k games/s | 0.06× |
| 100 k, late-training population | 118 k games/s | 24 k games/s | 0.21× |
| 1 M, late-training population | 106 k games/s | 29 k games/s | 0.27× |
| 1 M, random population | 40 k games/s | 10 k games/s | 0.26× |

The GPU stayed about 4× slower even at a million games, for three reasons:
- Ticks are sequential, so every one of up to 9600 ticks costs several kernel launches and a full pass of
  the state through memory, while Numba keeps a game's state in registers.
- Masking means every game pays for every branch on every tick, e.g. the 13 corner-correction checks.
- The work per game is small and branchy, unlike the large dense arithmetic GPUs are built for.

Precision was a second problem. Apple GPUs have no float64, and in float32 only 93% of past runs' best
genomes ended the same way as in float64, with 41 of 205 clears lost. Evolved genomes are tuned to the exact
physics, so training on a float32 GPU would evolve against slightly different physics.

**Takeaways.** For a small, branchy, sequential simulation, compiling the per-game loop and running games
in parallel on CPU cores beats data-parallel GPU execution. Measuring first (where does the time go?)
pointed straight at the engine. With training now about 50× faster, 30 seeded runs per setting are
practical.

## 2026-11-24 — Assignment 01 presentation

**Structure.**

| # | Slide | Rubric criterion |
|---|---|---|
| 1 | Title | |
| 2 | Inspiration: Code Bullet [1]; our whiteboard plan | Project overview |
| 3 | Goal: clear The Fair Green as close to ~20.5 s as possible; four objectives | Project overview |
| 4 | The environment: genome → controller → game → result → fitness pipeline; 6 actions; the level | Project overview |
| 5 | Design goals and the price of each | Design goals & constraints |
| 6 | Six sources and what each changed in our design | Background research |
| 7 | Representation and the evolution of our fitness function | EA design |
| 8 | Generation loop and negative tournaments; default vs best settings | EA design |
| 9 | Architecture: `gallop/` and `evolution/`, which only meet at the Game API | Implementation |
| 10 | Tournament size results (k = 3, 5, 10) | Benchmarking |
| 11 | Best clear time by run; diminishing gains at population 2000 | Benchmarking |
| 12 | Assignment 02 benchmarking plan | Benchmarking |
| 13 | Risks, how we handled them, what we learned | Challenges & risks |
| 14 | Six unique selling points | Unique features |
| 15 | Conclusion and future work | Conclusion |
| 16 | Questions | Q&A |

**Decisions made while preparing it:**

- **Size of the search space as the hook.** 6 actions over 400 steps gives 6⁴⁰⁰ ≈ 10³¹¹ possible plans,
  which shows why we search instead of enumerating. We framed the target as the ~20.5 s best possible
  clear (hand-made 20.46 s, flat-out 20.44 s), so 25.91 s reads as a gap to close, not a finished result.
- **Design goals as trade-offs.** Each goal is shown with what it cost us:
  - reproducibility means the plan only memorises one level;
  - the simple mod-6 encoding gives the 11/64 vs 10/64 bias;
  - covering max time with the genome dilutes mutation, hence 1000 → 400 genes;
  - fast headless evaluation means we only see a run by replaying it;
  - writing our own operators means more to test (81 unit tests).
- **Linking the literature to the design.** For each source we state what it changed in our design, rather
  than just citing it:
  - Holland [3]: bitstring genomes and single-point crossover.
  - Goldberg [4]: deception. Our sum fitness rewarded horses that died early.
  - Eiben & Smith [5]: (μ+λ) survival, tournaments, 1/L mutation.
  - Miller & Goldberg [6]: tournament size sets selection pressure, the basis of our k tests.
  - Togelius et al. [7]: evolved platformer agents and the Mario AI benchmark.
  - Stanley & Miikkulainen [8]: NEAT, as future work for reactive controllers.
- **Showing the fitness history.** The "galaxy-brain" slide shows each version we went through and why we
  moved on:
  - 1/progress: divides by zero at the start;
  - (1 − p) + t/T: drowning fast scores well;
  - weighting time ×10: changes nothing, because only order matters;
  - tiered: any clear beats any crash.
- **Being honest about evidence.** Every results chart notes that each setting ran on one seed. The talk
  presents them as leads, and the statistics are deferred to Assignment 02.

**Benchmarking plan committed to for Assignment 02** (the software spec says departures from what we present
count against us, so we will document any change and the reason for it):

- **Problems.**
  - Level 1 (main problem). Metrics: success rate, best clear time, evaluations to first clear. Chosen
    because it is deceptive, multimodal and non-separable.
  - OneMax (candidate). Same bitstring encoding with a known optimum, so it checks the operators and speed.
  - A deceptive trap function [9] (candidate). Tests whether crossover combines building blocks.
  - One external benchmark with published results, still to be chosen: Rastrigin or Mario AI [7]. Mario AI
    fits our problem best.
- **Baselines.** Random search and a bit-flip hill climber, with the same evaluation budget.
- **Ablations.** Tiered vs sum fitness, 5/L vs 1/L mutation, genome length.
- **Protocol.** 30 seeds per configuration. We will report best, worst, mean, median and std, success rate
  and convergence curves, and use Wilcoxon rank-sum tests [10] for any claim that one setting is better.

## 2026-11-25 — A third fitness option: points

We added `--fitness points`, a different objective from speed: collect as much as possible on the way. Clear
time is ignored. A clear scores `-(horseshoes + 5 × geese stomped)` (level 1 has 38 horseshoes and 4 geese,
so a goose is worth 5 horseshoes); a non-clear scores `2 − progress`, as in tiered. Any clear therefore still
beats any non-clear, and collecting only counts once the level is finished, so the GA can't trade the clear
for a few more horseshoes. Tests check the ordering (clear beats non-clear, more points beat fewer, time is
ignored). It is an option only: the speedrun settings and the Assignment 02 experiments don't use it.

## 2026-12-03 — Design documentation for Assignment 02

**How it was written.** The spec asks for design documentation alongside the code. We wrote it working from
the software spec, the presentation, this journal and the code.

**Structure.** Each section maps to an item the spec requires:

| # | Section | Spec requirement |
|---|---|---|
| 1 | Overview | Project description |
| 2 | Implementation language and environment | Justify the language; config needed to run elsewhere |
| 3 | Architecture (module structure, algorithm flow, run directory) | Architecture diagrams: modules and algorithm flow |
| 4 | Representation and initialisation | Representation, initialisation |
| 5 | Fitness function | Fitness function |
| 6 | Selection, variation and survival | Selection, crossover, mutation, replacement |
| 7 | Termination criteria | Termination criteria |
| 8 | Parameter settings and rationale | Parameters with rationale |
| 9 | Links to the literature | Links between design and literature |
| 10 | Enhancements beyond a basic GA | Innovation and features (rubric) |
| 11 | Changes from Assignment 01 | Changes from A01, with reasons |
| 12 | Limitations and future work | |
| 13 | References | Consistent reference style  |
| A | AI usage declaration | AI usage appendix |

**Decisions made while writing it:**

- **Diagrams as monospace text.** The module diagram (Figure 1) and the algorithm flow (Figure 2) are
  box-and-arrow text in code blocks, which are quick to edit in Google Docs and can be redrawn as images
  later.
- **Test count.** The presentation said 81 tests; the suite is now 98 (96 pass, 2 skip without matplotlib).
  Also documented as a change.
- **Evidence kept honest.** The parameter rationale (Table 2) quotes our five single-seed runs and says they
  are leads, not proven effects: the runs had different lengths, and seed 5 changed fitness, genome length
  and mutation rate at once. Attribution is left to the ablations in the test report.
- **Library references added.** Beyond the slide's sources we cite the tools the system depends on: NumPy
  (Harris et al., 2020), matplotlib (Hunter, 2007), pydantic, pygame-ce, Python 3.13, uv, ruff, ty and pytest.

## 2026-12-04 — 30-seed experiments: level 1, OneMax and deceptive trap

With the Numba engine, a full run (population 2000, 500 generations, about 1M games) takes a few minutes on
one core, so the Assignment 02 protocol became practical. `evolution/experiment.py` runs every setting for
seeds 1–30, one process per run and many runs in parallel, and skips runs already on disk, so a stopped batch
resumes. Each run writes one JSON file to `results/` with its configuration, a convergence trace and its best
genome. `evolution/analysis.py` turns these into `results/summary.md`, two CSV summaries and four charts. In
total, 450 runs, about 16.5 CPU-hours for level 1 and a few CPU-minutes for the benchmarks.

**Protocol.**

- **Level 1.** The best configuration from Assignment 01 (population 2000, k = 5, 400 genes, mutation 5/L,
  tiered fitness), and one-factor ablations that each change one setting: sum fitness, mutation 1/L,
  1000 genes, k = 3, population 400. Also the Assignment 01 default (population 400, k = 3, 1000 genes, 1/L,
  sum, `max_time` 200 s), and two baselines with the best configuration's genome and fitness: random search
  and a (1+1) bit-flip hill climber that accepts ties. **Every setting plays exactly 1,002,000 games**, so
  population 400 runs for 2504 generations instead of 500. The measure is the fastest clear anywhere in the
  population, whatever the fitness function, so settings with different fitness functions are compared on
  the same thing.
- **Statistics.** Best, worst, mean, median and std of the final fastest clear; success rate; games to the
  first clear; convergence curves (median and interquartile range). Each setting is compared with the best
  configuration by a two-sided Wilcoxon rank-sum test [10] (a run with no clear ranks below any clear),
  Holm-corrected across the comparisons [11], with the Vargha–Delaney A12 effect size [12].
- **Reproducibility check.** Seed 6 of the best configuration reproduces the Assignment 01 run exactly:
  25.91 s, first clear at generation 34, the same gains per 100 generations. This confirms that the Numba
  engine and the exact mutation rate 5/2400 give the same run as before.

**Level 1 results** (30 seeds each, fastest clear in seconds; A12 = probability that a best-config run beats
a run of the setting, 0.5 = no difference):

| Setting | Cleared | Best | Median | Worst | Std | Games to 1st clear (median) | A12 | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| Best config (tiered) | 30/30 | 24.07 | 26.98 | 33.20 | 2.47 | 68,000 | – | – |
| Sum fitness | 30/30 | **21.57** | **22.99** | 25.12 | 0.80 | 108,000 | 0.01 | < 0.001 |
| Mutation 1/L | 30/30 | 28.37 | 35.25 | 41.87 | 3.56 | 46,000 | 0.97 | < 0.001 |
| 1000 genes | 30/30 | 26.97 | 36.21 | 51.87 | 5.83 | 60,000 | 0.96 | < 0.001 |
| k = 3 | 30/30 | 24.64 | 27.75 | 32.82 | 2.15 | 74,000 | 0.54 | 0.610 |
| Population 400 | 30/30 | 25.22 | 30.22 | 43.22 | 5.68 | 17,600 | 0.71 | 0.010 |
| Assignment 01 default | 30/30 | 29.12 | 40.22 | 54.77 | 6.01 | 18,000 | 0.99 | < 0.001 |
| Random search | 0/30 | – | – | – | – | – | 1.00 | < 0.001 |
| Hill climber (1+1) | 27/30 | 33.22 | 59.30 | 78.82 | 13.67 | 35,861 | 1.00 | < 0.001 |

**What this tells us about the design.**

- **Sum fitness beats tiered, which reverses our Assignment 01 conclusion.** Every one of the 30 sum runs
  clears, the median is 4 s faster (22.99 s vs 26.98 s), the spread is a third (std 0.80 vs 2.47), and the
  best run (seed 12, 21.57 s) is 1.1 s off the hand-made route. The A12 of 0.01 means a tiered run almost
  never beats a sum run. In Assignment 01, tiered looked better only because seed 5 changed fitness, genome
  length and mutation rate at once; the single-seed caveat was justified. Our likely explanation, not yet
  tested directly: with `max_time` = 80 s, the sum's time term keeps selecting for speed the whole way.
  A near-clear that is fast can outrank a slow clear (e.g. progress 0.95 reached at 20 s scores 0.30, a 30 s
  clear 0.375), so fast routes that still die survive long enough to be repaired into fast clears. Tiered
  ignores time until the first clear, then ranks every clear above every non-clear, so the population
  collapses onto descendants of the first clear, which is usually slow. The convergence chart fits this:
  sum clears later (108k vs 68k games) but then drops below 25 s within about 100k more games. The
  drown-early deception we saw in Assignment 01 was at `max_time` 200 s with 1000 genes; at 80 s and
  400 genes it didn't stop the sum from winning.
- **Mutation 5/L and 400 genes are confirmed as large gains** (A12 0.97 and 0.96, p < 0.001): counting the
  genes that actually play was the right idea.
- **k = 3 vs k = 5 makes no measurable difference** (p = 0.61, A12 0.54). The single-seed k results in
  Assignment 01 were at different settings (sum fitness, 1000 genes, population 400) and don't carry over,
  so k = 5 is not supported over k = 3.
- **Population 2000 beats 400 at the same budget** (median 26.98 s vs 30.22 s, p = 0.010, A12 0.71), a real
  but much smaller effect than the single-seed 36.46 s vs 25.91 s suggested, since that comparison also
  gave population 2000 six times more games. Population 400 finds a first clear far sooner (17,600 games)
  but then stalls, consistent with diversity being the limit.
- **Together the changes since Assignment 01 matter:** the Assignment 01 default reaches a median of
  40.22 s on the same budget.
- **Baselines.** Random search never clears (median best progress 0.65). The hill climber clears 27 of 30
  runs, but slowly (median 59.30 s) and erratically, so population and crossover earn their keep here.
- **The 25.91 s from Assignment 01 was a typical run**, not a lucky one: the best configuration's median is
  26.98 s.

**OneMax and deceptive trap.** The same GA operators (single-point crossover, bit-flip mutation 1/L,
negative tournament cull with k = 5, population 200) against random search and the (1+1) hill climber, each
with 200,000 evaluations, stopping at the optimum:

| Problem | GA | Hill climber | Random search |
|---|---|---|---|
| OneMax, 1000 bits | 30/30 solved, median 90,859 evaluations | 30/30 solved, median 16,308 | 0/30, median best 571 |
| Trap, 100 blocks of 4 bits (optimum 400) | 0/30, median best 347 | 0/30, median best 316 | 0/30, median best 182.5 |

- **OneMax** checks that the operators work: the GA always finds the optimum. The hill climber is about
  5.6× faster, as expected on a problem with no local optima, where a population only spreads the effort.
  Its median of 16,308 evaluations is in line with the proven Θ(n log n) runtime of the (1+1) EA on OneMax
  [13], whose leading term e·n·ln n is about 18,800 for n = 1000. This is a first comparison with a
  published result.
- **Trap** tests building blocks. All-zeros, where every block's slope points, scores 300; nobody reaches
  the 400 optimum, but the GA's 347 means it assembled at least 47 complete blocks, against about 16 for the
  hill climber (p < 0.001). Crossover is combining building blocks, helped by the blocks being contiguous,
  which suits single-point crossover. The GA converges after about 35k evaluations, so diversity again runs
  out before the optimum.

**Changes from the Assignment 01 plan.**

- OneMax and the trap function were implemented as planned; the trap uses k = 4 bit blocks.
- **No external benchmark yet.** The plan named Rastrigin or Mario AI. The spec requires at least one
  established external benchmark with published results. OneMax with the (1+1) EA runtime result [13] is a
  partial answer, but we still need to decide whether that is enough or add Rastrigin or Mario AI.
- All three planned ablations (tiered vs sum, 5/L vs 1/L, genome length) were run, plus k and population size.
- 120 tests now pass (`tests/test_experiment.py` checks the benchmark functions, that bench runs are
  reproducible, that the hill climber solves OneMax, and that each level 1 ablation changes exactly one
  setting; `tests/test_fast.py` checks the Numba engine against the reference engine).

**Next.**

- Decide whether the best configuration becomes sum fitness, since the data now favour it, and update the
  design documentation (fitness section, parameter table, "Changes from Assignment 01") either way.
- Test the explanation for sum beating tiered, e.g. a tiered variant that also counts time for non-clears.
- Choose and run the external benchmark, or justify OneMax with [13] as the literature comparison.

## References

[1] Code Bullet, YouTube channel. https://www.youtube.com/@CodeBullet

[2] Anthropic, Claude Code (model: Claude Opus 5.5), used to port the game to Python, implement the GA and the Numba and GPU engines, and run and summarise
the experiments.

[3] Holland, J. H. (1975) *Adaptation in Natural and Artificial Systems*. University of Michigan Press.

[4] Goldberg, D. E. (1989) *Genetic Algorithms in Search, Optimization and Machine Learning*. Addison-Wesley.

[5] Eiben, A. E. and Smith, J. E. (2015) *Introduction to Evolutionary Computing*. 2nd edn. Springer.

[6] Miller, B. L. and Goldberg, D. E. (1995) 'Genetic algorithms, tournament selection, and the effects of
noise', *Complex Systems*, 9(3), pp. 193–212.

[7] Togelius, J., Karakovskiy, S. and Baumgarten, R. (2010) 'The 2009 Mario AI Competition', *IEEE Congress on
Evolutionary Computation*.

[8] Stanley, K. O. and Miikkulainen, R. (2002) 'Evolving neural networks through augmenting topologies',
*Evolutionary Computation*, 10(2), pp. 99–127.

[9] Deb, K. and Goldberg, D. E. (1993) 'Analyzing deception in trap functions', *Foundations of Genetic
Algorithms 2*, pp. 93–108.

[10] Wilcoxon, F. (1945) 'Individual comparisons by ranking methods', *Biometrics Bulletin*, 1(6), pp. 80–83.

[11] Holm, S. (1979) 'A simple sequentially rejective multiple test procedure', *Scandinavian Journal of
Statistics*, 6(2), pp. 65–70.

[12] Vargha, A. and Delaney, H. D. (2000) 'A critique and improvement of the CL common language effect size
statistics of McGraw and Wong', *Journal of Educational and Behavioral Statistics*, 25(2), pp. 101–132.

[13] Droste, S., Jansen, T. and Wegener, I. (2002) 'On the analysis of the (1+1) evolutionary algorithm',
*Theoretical Computer Science*, 276(1–2), pp. 51–81.

## Source evaluation

For each reference: how far we can trust it, and why it matters to this project.

**[1] Code Bullet (YouTube)**
- *Reliability:* low as a technical source. It is entertainment, not peer reviewed, and the code and
  settings behind the videos aren't documented. We cite it only as inspiration, never for a claim.
- *Relevance:* it gave us the project idea: a population evolving move lists to beat a game. Our open-loop
  action-sequence genome comes directly from that.

**[2] Claude Code (AI tool)**
- *Reliability:* not a source of facts. Its output can be wrong, so we validated it: 120 unit tests, a
  hand-made solution that must clear the level, Numba checked against the reference engine on 685 games,
  and seed 6 reproduced exactly.
- *Relevance:* it wrote much of the code and ran  the experiments, so the spec requires us to
  declare it.

**[3] Holland (1975)**
- *Reliability:* high. It is the founding monograph of genetic algorithms, published by a university press and very widely cited. It is old, but the parts we use are still standard.
- *Relevance:* it is the source of our representation (bitstring genomes) and our crossover (single point).

**[4] Goldberg (1989)**
- *Reliability:* high. It is the standard GA textbook of its era, very widely cited and still taught. Some
  of its advice predates later results, so we use it for concepts rather than parameter values.
- *Relevance:* it gave us the concept of deception, which explained why our sum fitness at first rewarded
  dying early. Its building-block ideas also motivated the trap benchmark.

**[5] Eiben & Smith (2015)**
- *Reliability:* high. It is a current (2nd edn) Springer textbook by two leading researchers and is widely
  used in EC courses.
- *Relevance:* it is the reference for our operator choices and terminology: (μ+λ) survivor selection,
  tournament selection, and a mutation rate of 1/L as a starting point.

**[6] Miller & Goldberg (1995)**
- *Reliability:* high. It is a peer-reviewed journal article. However, its focus is noisy fitness, and our
  fitness is deterministic, so only its analysis of selection pressure applies to us.
- *Relevance:* it shows that tournament size sets selection pressure, which is the basis of our k = 3 / 5 / 10
  tests and the k ablation.

**[7] Togelius, Karakovskiy & Baumgarten (2010)**
- *Reliability:* high. It is a peer-reviewed IEEE CEC paper by the competition's organisers. It reports one
  competition's 2009 entrants, so it is a snapshot rather than a controlled comparison.
- *Relevance:* it is the closest published work to ours (AI agents for a platformer), and the Mario AI
  benchmark is our candidate external benchmark. Notably, the winning 2009 entry was an A* planner, not an
  evolved controller.

**[8] Stanley & Miikkulainen (2002)**
- *Reliability:* high. It is a peer-reviewed article in *Evolutionary Computation* (MIT Press) and one of the
  most cited papers in neuroevolution.
- *Relevance:* NEAT evolves reactive neural controllers, which is our future-work route past the main
  limitation of our open-loop plans: they memorise one level and don't generalise.

**[9] Deb & Goldberg (1993)**
- *Reliability:* high. It is a peer-reviewed paper in the FOGA proceedings and the standard definition of
  trap functions.
- *Relevance:* it defines the deceptive trap benchmark we run (100 blocks of 4 bits), which tests whether
  crossover combines building blocks.

**[10] Wilcoxon (1945)**
- *Reliability:* high. It is the original peer-reviewed paper for one of the most widely used
  non-parametric tests. We use SciPy's implementation (`mannwhitneyu`, the equivalent rank-sum test) rather
  than our own.
- *Relevance:* our 30-run results are skewed and include runs with no clear, so we need a test that doesn't
  assume normality. The spec also names it.

**[11] Holm (1979)**
- *Reliability:* high. It is a peer-reviewed statistics paper and a standard correction for multiple
  comparisons.
- *Relevance:* we compare several settings against the best configuration, so without the correction some
  "significant" results would be false positives by chance alone.

**[12] Vargha & Delaney (2000)**
- *Reliability:* high. It is a peer-reviewed journal article, and A12 is the effect size widely recommended
  for comparing randomised algorithms.
- *Relevance:* a p-value only says whether two settings differ, while A12 says by how much (e.g. sum vs
  tiered fitness, A12 = 0.01). That distinguishes a large effect from a merely detectable one.

**[13] Droste, Jansen & Wegener (2002)**
- *Reliability:* high. It is a peer-reviewed article in *Theoretical Computer Science*, and the result is a
  mathematical proof rather than an experiment.
- *Relevance:* it gives the published Θ(n log n) runtime of the (1+1) EA on OneMax, our first comparison
  with the literature. The comparison is like-for-like, because our hill climber is the same algorithm (1/n
  bit-flip mutation, ties accepted).