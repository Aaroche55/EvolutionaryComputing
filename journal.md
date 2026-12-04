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