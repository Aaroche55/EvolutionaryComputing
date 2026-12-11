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
NumPy [19] arrays, compiled to machine code with Numba [20]. It uses the same float64 arithmetic in the same order, so
results are bit-identical to the reference engine. We checked this on 685 games covering clears, falls,
goose deaths, stomps, timeouts and respawns, and by re-running seed 6 for 100 generations, which reproduced
the original history exactly. One game now takes about 0.1 ms (≈150× faster), and 100 generations at
population 2000 take about 12 s instead of about 10 minutes. The cost is that the game rules now exist
twice; equivalence tests catch any drift between the two. The Python engine remains the reference, used for
replay and rendering.

**GPU (tried, rejected).** We also wrote a batched PyTorch [23] engine (`gallop/gpu.py`, on the `gpu-engine`
branch) that advances every game of a population one tick at a time, with each `if` of the engine turned
into a mask. It runs on the Apple GPU (MPS) and was compiled with `torch.compile` [25] to fuse operations into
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

We started the deck from a template drafted by Claude in Google Slides [18], with a heading for each section
the brief required, in the style of a Code Bullet video. We kept all of its slides except one breaking down
each member's role, because we wouldn't have had time to present it.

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
  [19], matplotlib [22], pydantic [26], pygame-ce [24], Python 3.13 [31], uv [28], ruff [29], ty [30] and pytest [27].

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

**Outcome of these items** (added 2026-12-11):

- **Best configuration.** We report **sum fitness** as our best configuration and result (median 22.99 s,
  best 21.57 s), and the README leads with it. In the experiments we kept the Assignment 01 configuration
  (tiered) as the reference point, because every ablation is defined as one change from it. Switching the
  reference would have meant re-running all 270 level 1 runs for no new information: the sum-vs-tiered
  comparison already answers the question. The code defaults also stay as they were, so old runs resume.
- **Why sum beats tiered.** Not tested. We didn't build the tiered variant that also counts time for
  non-clears, so the explanation above (sum keeps selecting for speed before the first clear) is still a
  hypothesis consistent with the convergence curves, not a confirmed cause. It is the first experiment we
  would run next.
- **External benchmark.** Done: Rastrigin, compared with a published GA (next entry).

## 2026-12-04 — External benchmark: Rastrigin, compared with a published GA

The spec requires at least one established external benchmark with published results, and OneMax only gave
us a theoretical runtime to compare with. Our Assignment 01 plan named Rastrigin or Mario AI [7]. We chose
**Rastrigin** [15]. It is a standard, highly multimodal test function (a grid of local minima around one
global minimum), and Mayer and
Lobet [14] report GA results on it under a setup we could match exactly with a bitstring genome, so our own
operators run on it unchanged. Mario AI would have been closer to our game, but its published results are for
reactive controllers scored over many levels, so our open-loop plans for one level couldn't be compared like
for like.

**Setup, matched to the paper** (their function 8, Tables 4–5):

- f(x) = 10n + Σ (x_i² − 10 cos 2πx_i), minimised, f(0) = 0; n = 10 and n = 20.
- Each x_i is 12 Gray-coded bits on [−5.12, 5.12] (step 0.0025). Each run shifts every variable's domain by a
  random whole number of grid steps within ±0.5, so the optimum stays on the grid but its bit pattern changes
  from run to run. The shift depends only on (n, seed), so every setting faces the same instances.
- Success = f ≤ 10⁻⁴, which on this grid means hitting x = 0 exactly; budget 10,000·n evaluations, their cap.
- **100 seeds per setting** (1–100), to match the paper's 100 runs; seeds 1–30 are the ones used everywhere
  else. Success rates get a 95% Wilson interval [16], and our success counts are compared with the
  published ones by Fisher's exact test [17]. Final f is compared between settings by the Wilcoxon rank-sum
  test [10].
- Settings: our GA (the level 1 operators: population 200, k = 5, single-point crossover, mutation 1/L); the
  same GA with the paper's **shifted-Gray mutation** (their Appendix B) in place of ours and nothing else
  changed; the GA on plain binary instead of Gray; the GA at the paper's population of 50; random search; and
  the (1+1) hill climber.

**Results** (solved out of 100, 95% Wilson interval; published: 94% at n = 10, 97% at n = 20):

| Setting | n = 10 | n = 20 | Evaluations per success, n = 10 / 20 |
|---|---|---|---|
| Our GA (Gray) | 27 (19–36%) | 0 (0–4%) | 311,318 / – |
| GA + shifted-Gray mutation | **100 (96–100%)** | **100 (96–100%)** | 27,400 / 55,348 |
| GA, plain binary | 1 (0–5%) | 0 | – |
| GA, population 50 | 3 (1–8%) | 0 | – |
| Hill climber (1+1) | 0 | 0 | – |
| Random search | 0 | 0 | – |
| *Published GA (local optimisation + shifted Gray)* | *94%* | *97%* | *7,800 / 18,950* |
| *Published CMA-ES (population 50)* | – | *0%* | – |

"Evaluations per success" is the paper's measure: all evaluations spent before the target, failed runs
included, divided by the number of successes.

**What we learned.**

- **Our GA as built is well below the published one** (27/100 vs 94/100 at n = 10, 0/100 vs 97/100 at
  n = 20; Fisher p < 0.001 for both). Its typical failure is being one local minimum away: the median final f
  at n = 10 is 0.995, which is one variable sitting at the neighbouring local minimum (x_i ≈ ±1) instead
  of 0.
- **The gap is almost all the mutation operator.** Swapping in the shifted-Gray mutation alone takes our GA
  to 100/100 at both sizes, at least as good as the published success rate (p = 0.029 at n = 10, where we
  solve more; p = 0.246 at n = 20, no detectable difference). With a plain Gray code, the step from a local
  minimum to the optimum can need several simultaneous bit flips (a Hamming cliff), which bit-flip mutation at
  1/L almost never makes. Re-coding each variable with a random shift every generation makes that step a
  single flip in some generations. Selection and crossover were unchanged, so this is a clean ablation.
- **It still costs 3–3.5× more evaluations per success** (27,400 vs 7,800; 55,348 vs 18,950). The published
  GA also has a quadratic local-optimisation step, which we didn't implement, so the comparison is fair on
  success rate but not on cost.
- **Gray coding matters:** plain binary solves 1/100 at n = 10 against 27/100 with Gray, as the Hamming-cliff
  explanation predicts.
- **The paper's population of 50 doesn't suit our operators** (3/100): with negative tournaments and 1/L
  mutation we need the larger population for diversity, the same pattern as level 1.
- **Baselines:** the hill climber always stalls in a local minimum (best f 0.995 at n = 10) and random search
  is far off (f > 35), so Rastrigin separates the algorithms clearly.
- **Link back to level 1.** Rastrigin points at the same weakness as the game: runs fail by converging one
  local optimum away, and the mutation operator decides whether they escape, while tournament size made no
  difference. A mutation that can make larger, structured jumps, rather than more selection pressure, is the
  most promising change for level 1 too.

**Limitations of the comparison.** We match the paper's encoding, domain shift, target, evaluation cap and
number of runs, but not its selection, crossover or local optimisation, so a difference in cost can't be
pinned on one component. The published CMA-ES result (0% at n = 20) shows the setup is genuinely hard, not
easy for every method.

**Changes from the Assignment 01 plan.** The external benchmark is Rastrigin rather than Mario AI (reason
above). It uses 100 seeds rather than 30, to match the published run count. The OneMax and trap search loops
now share one function with Rastrigin; the stored OneMax and trap runs reproduce exactly. 144 tests now pass.

## 2026-12-10 — Watching a whole population: `replay --population`

**Why.** For the demonstration we wanted to show the GA working, not just its numbers. Until now `replay`
showed one genome, the best, which hides what a population actually is. The image that started the project was
Code Bullet's crowd of players all attempting a level at once [1], which was slide 2 of our Assignment 01
presentation. So we built a viewer that plays every genome of a generation at once.

**What it does.** `python -m evolution replay runs/seed1 --population` plays every genome of a generation in
one window (`--generation N` picks one, `--top K` shows only the best K):

- Each player is drawn as a faint, translucent ghost, so the density of the crowd shows where the population
  goes and where it bunches up. A dark mark stays wherever a player died, so the deadly pits and geese show
  up as clusters of marks.
- The generation's best genome is drawn solid with a red outline.
- The camera follows the furthest player still running; Tab switches to following the best. Space pauses,
  Esc quits. The heads-up display shows the time, how many are running, cleared and dead, and the furthest
  progress; at the end it prints how many cleared, died and ran out of time.

Comparing an early generation with a late one makes the GA's behaviour visible: early on the crowd is
scattered and most players drown in the first pits; late in a run almost every ghost follows the same route,
which is the convergence on one route we kept seeing in the statistics.

**How it was built.**

- **Every generation's population is now saved** (`populations/genNNNN.npz`: genomes and fitness), so any
  generation can be watched, not only the latest one in `checkpoint.npz`. `train --no-populations` turns it
  off; runs trained before this change can only show their latest generation.
- **`Game.run_tick`** advances a game by one physics tick, asking for a new action every `ticks_per_action`
  ticks. Before, a game could only be stepped one decision (24 ticks) at a time, which is too coarse to draw
  many games smoothly together.
- **`gallop/crowd.py`** (`Crowd`) holds many ordinary `Game`s of the same level, each with its own world
  (its own geese, horseshoes and death), and ticks them in step. Each game therefore plays out exactly as it
  would alone. One consequence: the horseshoes and geese drawn are those of the player the camera follows,
  because every player has its own copy of them.
- **`CrowdRenderer`** in `gallop/render.py` draws the crowd with pygame-ce [24].

**Design decision: the reference engine, not Numba.** The viewer runs on the Python reference engine, because
it needs every game's state after every tick for drawing, while the Numba engine plays a whole game in one
call and returns only the result. The reference engine keeps up with real time for about 1,000 players, so
larger populations (our best runs have 2000) are shown with `--top`.

**Validation.** Nine new test functions: `run_tick` plays the same game as `run_full` (on random genomes and on the
hand-made solution), a crowd's games end exactly as they would alone, the camera's leader is the furthest
running player, the renderer draws without a display, and populations are saved, can be turned off, and replay
from the command line.

## 2026-12-11 — Reflections on the demonstration

**How it went.** Overall, the demonstration went well. We had a short slot, so we chose to get as much detail
about the project across as we could, rather than going deep on one part.

**The audience.** Some of the people we demonstrated to didn't quite grasp the purpose of a speedrunning
agent: why evolve a fixed plan that clears one level as fast as possible, rather than a player that can play
any level. We don't think this came from how we presented it. Our goal is narrow on purpose: an open-loop plan
is the representation Code Bullet's videos use [1], it makes the search space a plain bitstring the GA can
work on directly, and clear time gives an exact, deterministic fitness. The limitation is real, though, and
it is the one we already list as future work: NEAT-style reactive controllers [8] that could generalise to new
levels.

**Questions we were asked.**

- **The EA operators:** how our tournaments work (the negative tournament that removes the worst of k from
  the pooled parents and children), single-point crossover, and the mutation rate (5/L, and why it beat 1/L).
  These were the questions we were best prepared for, because the 30-seed ablations gave us evidence for each
  choice rather than just the reasoning behind it.
- **What the genome represents:** that each 6-bit gene is one action (no-op, left, right, jump, left-jump,
  right-jump) held for 0.2 s, so a genome is the full list of button presses for one attempt at the level.
- **Our use of AI coding assistance, and whether we learned anything when Claude [2] wrote much of the
  code.** We explained that we were very specific about how the code should be architected when prompting:
  for example the split into a game package that knows nothing about evolution and an evolver that only
  talks to the game's API, the bitstring genome and our own operators. We reviewed the code it produced
  carefully and asked for changes where it wasn't what we wanted. The design decisions, and the reasoning
  recorded in this journal, were ours; the tests, the hand-made solution that must clear the level, and the
  exact reproduction of earlier runs are how we checked that the code does what we designed.

**What we take from it.** The questions focused on the core EA design and on how we used AI, not on the
results. That matches the spec: we have to be able to explain and justify every part of the system, including
code we didn't type ourselves. Being able to point to specific experiments for each operator choice made
those answers much stronger than our Assignment 01 reasoning alone would have.

## References

[1] Code Bullet, YouTube channel. https://www.youtube.com/@CodeBullet

[2] Anthropic, Claude Code (model: Claude Opus 5.5), used to port the game to Python, implement the GA, the
Numba and GPU engines, the experiments and the population viewer, run and summarise the experiments, and draft
updates to the README, which we reviewed and edited.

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

[14] Mayer, A. and Lobet, M. (2019) [TODO: full article title], *Jordan Journal of Physics*, 12(1),
[TODO: pages].

[15] Rastrigin, L. A. (1974) *Systems of Extremal Control*. Moscow: Nauka.

[16] Wilson, E. B. (1927) 'Probable inference, the law of succession, and statistical inference', *Journal of
the American Statistical Association*, 22(158), pp. 209–212.

[17] Fisher, R. A. (1922) 'On the interpretation of χ² from contingency tables, and the calculation of P',
*Journal of the Royal Statistical Society*, 85(1), pp. 87–94.

[18] Anthropic, Claude in Google Slides (model: Claude Opus 5.5), used to draft a template slide deck, with a
heading for each section the Assignment 01 brief required, for our presentation.

[19] Harris, C. R. et al. (2020) 'Array programming with NumPy', *Nature*, 585, pp. 357–362.

[20] Lam, S. K., Pitrou, A. and Seibert, S. (2015) 'Numba: a LLVM-based Python JIT compiler', *Proceedings of
the Second Workshop on the LLVM Compiler Infrastructure in HPC*, pp. 1–6.

[21] Virtanen, P. et al. (2020) 'SciPy 1.0: fundamental algorithms for scientific computing in Python',
*Nature Methods*, 17, pp. 261–272.

[22] Hunter, J. D. (2007) 'Matplotlib: a 2D graphics environment', *Computing in Science & Engineering*, 9(3),
pp. 90–95.

[23] Paszke, A. et al. (2019) 'PyTorch: an imperative style, high-performance deep learning library',
*Advances in Neural Information Processing Systems 32*, pp. 8024–8035.

[24] Pygame Community Edition (2026) *pygame-ce* [Software]. Available at:
https://github.com/pygame-community/pygame-ce

[25] Ansel, J. et al. (2024) 'PyTorch 2: faster machine learning through dynamic Python bytecode
transformation and graph compilation', *Proceedings of the 29th ACM International Conference on Architectural
Support for Programming Languages and Operating Systems (ASPLOS '24)*, pp. 929–947.

[26] Pydantic (2026) *Pydantic* [Software]. Available at: https://docs.pydantic.dev/

[27] pytest development team (2026) *pytest* [Software]. Available at: https://docs.pytest.org/

[28] Astral (2026a) *uv* [Software]. Available at: https://docs.astral.sh/uv/

[29] Astral (2026b) *Ruff* [Software]. Available at: https://docs.astral.sh/ruff/

[30] Astral (2026c) *ty* [Software]. Available at: https://docs.astral.sh/ty/

[31] Python Software Foundation (2026) *Python 3.13 documentation*. Available at: https://docs.python.org/3.13/

## Source evaluation

For each reference: how far we can trust it, and why it matters to this project.

**[1] Code Bullet (YouTube)**
- *Reliability:* low as a technical source. It is entertainment, not peer reviewed, and the code and
  settings behind the videos aren't documented. We cite it only as inspiration, never for a claim.
- *Relevance:* it gave us the project idea: a population evolving move lists to beat a game. Our open-loop
  action-sequence genome comes directly from that.

**[2] Claude Code (AI tool)**
- *Reliability:* not a source of facts. Its output can be wrong, so we validated it: 144 unit tests, a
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
  benchmark was a candidate external benchmark. We chose Rastrigin [15] instead, because Mario AI's results
  are for reactive controllers over many levels and couldn't be compared like for like with our open-loop
  plans. Notably, the winning 2009 entry was an A* planner, not an evolved controller.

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
  non-parametric tests. We use SciPy's [21] implementation (`mannwhitneyu`, the equivalent rank-sum test) rather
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

**[14] Mayer & Lobet (2019)**
- *Reliability:* moderate. It is a peer-reviewed journal article, but in a smaller physics journal rather than
  a core EC venue, and its results come from one group's implementation. It does report its setup (encoding,
  domain shift, target, evaluation cap, 100 runs) in enough detail for us to reproduce the conditions.
- *Relevance:* it is our external benchmark comparison: published success rates and evaluation counts for a
  GA on Rastrigin. Its shifted-Gray mutation, tested on its own in our GA, turned out to be the single change
  that closed the gap.

**[15] Rastrigin (1974)**
- *Reliability:* high as the origin of the function. We use only the function's definition, which is
  standard across the EC literature, not any results from the book.
- *Relevance:* the function itself is our external benchmark problem.

**[16] Wilson (1927)** and **[17] Fisher (1922)**
- *Reliability:* high. Both are classic peer-reviewed statistics papers; we use SciPy's implementation of
  Fisher's exact test and a standard formula for the Wilson interval.
- *Relevance:* success rates out of 100 runs need an interval that behaves well near 0% and 100% (Wilson),
  and comparing our success counts with the published ones needs a test for two proportions with small
  counts (Fisher).

**[18] Claude in Google Slides (AI tool)**
- *Reliability:* not a source of facts. We used it only for the structure of the presentation, and we
  checked its headings against the Assignment 01 brief so that every required section was covered.
- *Relevance:* it shaped the slide structure, so it is declared alongside Claude Code [2].

**[19] NumPy (Harris et al., 2020)**
- *Reliability:* high. It is the standard array library for scientific Python, described in a peer-reviewed
  *Nature* paper and very widely used and tested.
- *Relevance:* it shaped how we wrote the EA. Genomes are NumPy bit arrays, so crossover, bit-flip mutation
  and decoding are a few vectorised lines rather than loops, which kept our own operators short enough to
  test thoroughly.

**[20] Numba (Lam, Pitrou and Seibert, 2015)**
- *Reliability:* high for our use. It is a widely used, actively maintained compiler, described in a
  peer-reviewed workshop paper. Compiled code can differ subtly from Python, so we didn't take its
  correctness on trust: the compiled engine is checked bit-for-bit against the reference engine.
- *Relevance:* it made the 30-seed protocol practical. Compiling the engine made one game about 150× faster,
  so 100 generations at population 2000 dropped from about 10 minutes to about 12 s. Without it the
  experiments in this journal would not have fitted in the time we had.

**[21] SciPy (Virtanen et al., 2020)**
- *Reliability:* high. It is the standard scientific library for Python, described in a peer-reviewed
  *Nature Methods* paper, and its statistical tests are widely used and checked.
- *Relevance:* we use its Mann–Whitney U (Wilcoxon rank-sum) and Fisher's exact tests rather than writing our
  own, so our statistical claims rest on a trusted implementation. It is used only for analysis, never in the
  EA itself, so the rule against EA frameworks is respected.

**[22] Matplotlib (Hunter, 2007)**
- *Reliability:* high. It is the standard plotting library for Python, described in a peer-reviewed paper.
- *Relevance:* it draws every chart we used to read our runs: per-run progress plots, and the convergence,
  final-result and benchmark charts behind the analysis in this journal.

**[23] PyTorch (Paszke et al., 2019) and [25] `torch.compile` (Ansel et al., 2024)**
- *Reliability:* high. Both are peer-reviewed papers (NeurIPS, ASPLOS) about very widely used software.
- *Relevance:* they were our GPU dead end. We built a batched GPU engine with them and measured it to be
  about 4× slower than Numba on CPU cores, with float32 precision problems on the Apple GPU. That
  measurement is why we chose the CPU-parallel Numba design.

**[24] pygame-ce**
- *Reliability:* moderate to high. It is a well-maintained community fork of pygame, not peer reviewed, and
  used only for display, never for the results.
- *Relevance:* it draws the game for playing it ourselves, for replaying evolved champions (which is how we
  spotted the drown-early exploit), and for the population viewer we built for the demonstration.

**[26] Pydantic**
- *Reliability:* high for our use. It is a widely used, well-tested validation library, not peer reviewed.
- *Relevance:* it validates level files, so a mistake in a level is caught with a clear message when it is
  loaded, rather than silently changing the game the GA is evolving against.

**[27] pytest, [28] uv, [29] Ruff, [30] ty and [31] Python 3.13**
- *Reliability:* high. They are mainstream, actively maintained tools with public documentation; none is a
  source of claims.
- *Relevance:* they shaped how we built and checked the system rather than the EA itself. pytest runs the 144
  tests that validate AI-written code; uv pins every dependency so runs reproduce on another machine; Ruff
  and ty lint and type-check every push in CI. We pinned Python 3.13 because pygame-ce had no wheels for 3.15.
