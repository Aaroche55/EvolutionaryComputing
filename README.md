# Ballinasloe Gallop: evolving a speedrun with a genetic algorithm

CS6524 Software Meets World, University of Limerick, 2026/7. Group 10: Aaron Roche and
Cormac Shannon.

*Ballinasloe Gallop* is a platformer we wrote (`og_game/ballinasloe-gallop.html`, open it in a browser to
play). This project ports level 1, "The Fair Green", to a headless, deterministic Python simulator and uses a
genetic algorithm (GA), written from scratch with no EA framework, to evolve a fixed sequence of button
presses that clears the level as fast as possible.

- **Target:** about 20.5 s, the best achievable clear (a hand-made route clears in 20.46 s; running flat out
  would take 20.44 s).
- **Best result:** 21.57 s (sum fitness, seed 12 of the 30-seed experiments), 1.1 s off the hand-made route.
  Over 30 seeds, sum fitness gives a median of 22.99 s and the Assignment 01 best configuration (tiered
  fitness) 26.98 s. See [Experiments and results](#experiments-and-results).

The design and its rationale are in the design documentation; the development history and experiments are
in [`journal.md`](journal.md).

## Project structure

Two packages that only meet at the game's interface: `gallop/` knows nothing about evolution, and
`evolution/` only plays games and reads their `Result`.

```
gallop/                 the game
  actions.py              Action enum (6 actions)
  constants.py            physics constants copied from the reference game
  schema.py               pydantic models for the level JSON format
  level.py                JSON level loading -> tile grid
  engine.py               World: deterministic 120 Hz simulation (the reference engine)
  fast.py                 the same engine compiled with Numba (~150x faster), used for training
  game.py                 Game / Result: the controller API
  crowd.py                Crowd: many games played in step, for watching a whole population
  render.py               optional pygame viewer (one game or a whole generation) + keyboard controller
  __main__.py             CLI: play, replay, bench
  levels/level1.json
evolution/              the genetic algorithm
  genome.py               bitstring genome: random init, decode, encode
  fitness.py              play a genome, compute fitness ("sum", "tiered" or "points")
  operators.py            single-point crossover, bit-flip mutation, negative tournament cull
  ga.py                   GAConfig and the generation loop
  rundir.py               saving/loading run directories and checkpoints
  plot.py                 fitness and clear-time plots for one run (needs the plot extra)
  experiment.py           seeded experiments: level 1 ablations, baselines, OneMax, deceptive trap, Rastrigin
  analysis.py             statistics, significance tests and charts for the experiments (needs the plot extra)
  __main__.py             CLI: train, resume, replay, plot
results/                the experiment results (one JSON per run), summaries and charts
tests/                  unit tests: level, schema, physics, Numba vs reference engine, Game API,
                        every GA operator, benchmark functions and experiment settings, the crowd viewer
  data/level1_solution.json   hand-made action list that clears level 1 in 20.46 s
og_game/                the original HTML/JavaScript game
journal.md              research and design journal
project spec/           assignment specifications
```

## Dependencies

| | Version | Used for |
|---|---|---|
| Python | 3.13 (pinned in `.python-version`; `pyproject.toml` allows ≥ 3.11) | |
| [uv](https://docs.astral.sh/uv/) | any recent release | environment and dependency management |
| NumPy | ≥ 2.4.6 | genomes and GA operators |
| Numba | ≥ 0.68.1 | compiled game engine for training (`gallop/fast.py`) |
| pydantic | ≥ 2.14.4 | level file validation |
| pygame-ce *(extra `render`)* | ≥ 2.5 | viewer for playing and replaying runs |
| matplotlib *(extra `plot`)* | ≥ 3.11.2 | plots and experiment charts |
| SciPy *(extra `plot`)* | ≥ 1.17.1 | Wilcoxon rank-sum and Fisher's exact tests in `evolution/analysis.py` |
| pytest, ruff, ty *(dev group)* | ≥ 8, ≥ 0.17.6, ≥ 0.0.108 | tests, lint/format, type checking |

`uv.lock` pins the exact version of every package, so `uv sync` installs the same environment on any
machine. Python is pinned to 3.13 because pygame-ce has no wheels for 3.15 yet. Every EA element (operators,
selection, the GA loop, the baselines) is our own code using NumPy and the Python standard library
(`concurrent.futures` for parallel evaluation); no EA framework is used. SciPy is used only for the
statistical tests.

## Installation

1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) or see the
   [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). uv downloads Python 3.13
   itself if needed.
2. From the repository root:

```sh
uv sync --all-extras       # dependencies, pygame-ce viewer, matplotlib + SciPy, dev tools
uv run pytest              # run the tests (144; all pass with --all-extras)
```

There is no other build step. Numba compiles the engine the first time it is used in a process, which takes a
few seconds. Other checks, as run by CI (`.github/workflows/ci.yml`) on every push:

```sh
uv run ruff check .        # lint
uv run ruff format .       # format
uv run ty check            # type check
```

## Running

```sh
uv run python -m evolution train --generations 100 --seed 1              # new run in runs/seed1 (all CPU cores)
uv run python -m evolution train --resume runs/seed1 --generations 200   # continue it (after Ctrl-C too)
uv run python -m evolution replay runs/seed1                             # watch the best genome so far
uv run python -m evolution replay runs/seed1 --generation 10             # ...or the best of generation 10
uv run python -m evolution replay runs/seed1 --population                # the whole latest generation at once
uv run python -m evolution replay runs/seed1 --population --generation 10 --top 100   # best 100 of generation 10
uv run python -m evolution plot runs/seed1                               # plots -> runs/seed1/progress.png
```

The game itself:

```sh
uv run python -m gallop play                                     # play it yourself (arrows + space)
uv run python -m gallop replay tests/data/level1_solution.json   # watch a recorded action list
uv run python -m gallop bench                                    # headless speed
```

Training plays games with the Numba engine (`gallop/fast.py`); replay and the viewer use the reference
engine (`gallop/engine.py`). The two give bit-identical results, which `tests/test_fast.py` checks. At
population 2000, 100 generations take about 12 s on 12 cores.

Ctrl-C during training loses at most the generation in progress. A resumed run gives exactly the same
results as one that was never stopped.

`replay --population` plays every genome of a generation in one window, each player in its own copy of the
level, drawn as a faint ghost so the crowd's density shows where the population goes; a dark mark stays where
each one died. The generation's best is drawn solid with a red outline. The camera follows the furthest
player still running (Tab: follow the best instead), and the horseshoes and geese shown are that player's.
Space pauses, Esc quits. It uses the reference engine, which keeps up with real time for about 1,000 players;
use `--top` for bigger populations. Training saves every generation's population for this
(`train --no-populations` turns it off); runs trained before that can only show their latest generation.

## Configuration

All GA settings are command-line options of `train`. Settings marked *new runs only* are saved in the run
directory's `config.json`, and a resumed run keeps them.

| Option | Default | Assignment 01 best config | Meaning |
|---|---|---|---|
| `--population` | 400 | 2000 | population size N (even); N children per generation |
| `--generations` | 100 | 500 | last generation to run to (generation 0 is the random population) |
| `--genes` | 1000 | 400 | actions per genome, 6 bits each; one action per 0.2 s |
| `--tournament-size` | 3 | 5 | k for the negative tournaments that cull 2N back to N |
| `--mutation-rate` | 1/L | 5/L = `0.0020833333333333333` | per-bit flip probability; L = genes × 6 |
| `--max-time` | 200 | 80 | seconds of game time per evaluation; must be ≤ genes / 5 |
| `--fitness` | `sum` | `tiered` | fitness function: `sum`, `tiered` or `points` (see below) |
| `--seed` | 0 | 6 | seeds the single random generator that drives the whole run |
| `--workers` | all cores | all cores | evaluation processes; does not change results |
| `--out` | `runs/seed<seed>` | | run directory |
| `--resume` | | | continue the run saved in a run directory |

The defaults are the original settings, kept so that early run directories still resume; other settings are
selected with flags. A configuration whose `max_time` is longer than the genome can play is rejected. The
30-seed experiments found that the Assignment 01 best configuration clears faster with `--fitness sum`, and
that k = 3 and k = 5 perform the same ([Experiments and results](#experiments-and-results)).

**How the GA works.** A genome is a bitstring; each 6-bit gene is read as an integer and taken modulo 6 to
give the action for one 0.2 s decision step. Every bit starts as a fair coin flip. Each generation, N/2
random parent pairs make N children by single-point crossover, children are mutated by independent bit flips,
and parents and children are pooled and culled back to N by negative tournaments (draw k, remove the worst).
The best fitness never gets worse. Fitness is minimised:

- `sum`: `(1 - progress) + min(time, max_time) / max_time`, in [0, 2]. Rewards speed throughout, including
  dying early (see the journal).
- `tiered`: a clear scores `time / max_time` (in [0, 1]); a non-clear scores `2 - progress` (in [1, 2]).
  Any clear beats any non-clear.
- `points`: ignores time. A clear scores `-(horseshoes + 5 × geese stomped)`; a non-clear scores
  `2 - progress`. Evolves runs that collect as much as possible, not fast ones.

`progress` is the furthest the horse got towards the goal as a fraction 0–1 (1.0 = cleared).

## Experiments and results

All Assignment 02 results are in [`results/`](results/), summarised in
[`results/summary.md`](results/summary.md). Each setting was run for **seeds 1–30**.

### Level 1

Every setting plays exactly 1,002,000 games (population 2000 × 500 generations plus generation 0; population
400 runs for 2504 generations). The measure is the fastest clear in the population at the end. Each setting is
compared with the Assignment 01 best configuration by a two-sided Wilcoxon rank-sum test, Holm-corrected,
with the Vargha–Delaney A12 effect size.

| Setting | Changes from the best config | Cleared | Median | Best | p (Holm) |
|---|---|---|---|---|---|
| `best` | population 2000, k = 5, 400 genes, 5/L, tiered, `max_time` 80 s | 30/30 | 26.98 s | 24.07 s | – |
| `sum` | sum fitness | 30/30 | **22.99 s** | **21.57 s** | < 0.001 |
| `mut_1L` | mutation 1/L | 30/30 | 35.25 s | 28.37 s | < 0.001 |
| `genes_1000` | 1000 genes (mutation still 5/L) | 30/30 | 36.21 s | 26.97 s | < 0.001 |
| `k3` | k = 3 | 30/30 | 27.75 s | 24.64 s | 0.610 |
| `pop400` | population 400 | 30/30 | 30.22 s | 25.22 s | 0.010 |
| `default_a1` | the Assignment 01 default: population 400, k = 3, 1000 genes, 1/L, sum, 200 s | 30/30 | 40.22 s | 29.12 s | < 0.001 |
| `random` | random search, same genome and fitness | 0/30 | – | – | < 0.001 |
| `hillclimb` | (1+1) bit-flip hill climber, same genome, fitness and mutation rate | 27/30 | 59.30 s | 33.22 s | < 0.001 |

### OneMax and deceptive trap

The GA's operators (population 200, k = 5, mutation 1/L) against random search and the (1+1) hill climber,
200,000 evaluations, stopping at the optimum. OneMax has 1000 bits; the trap function (Deb and Goldberg,
1993) has 100 blocks of 4 bits, optimum 400.

| Problem | GA | Hill climber | Random search |
|---|---|---|---|
| OneMax | 30/30 solved, median 90,859 evaluations | 30/30 solved, median 16,308 | 0/30, median best 571 |
| Trap | 0/30, median best 347 | 0/30, median best 316 | 0/30, median best 182.5 |

The journal (2026-12-04) discusses what these results mean for the design.

### Reproducing the experiments

```sh
uv run python -m evolution.experiment level1      # level 1 settings and baselines -> results/level1/
uv run python -m evolution.experiment bench       # OneMax and trap -> results/bench/
uv run python -m evolution.experiment rastrigin   # Rastrigin, n = 10 and 20 -> results/rastrigin/
uv run python -m evolution.experiment all         # all three; --workers N sets the parallel runs (default: all cores)
uv run python -m evolution.analysis               # statistics and charts -> results/summary.md, *.csv, *.png
```

Each run uses one process and runs are spread across cores. A run whose JSON file already exists is skipped,
so a stopped batch resumes, and **with the committed `results/` in place nothing is re-run**: move or delete
`results/level1`, `results/bench` or `results/rastrigin` to reproduce them from scratch. The level 1 batch is 270 runs and about
16.5 CPU-hours (roughly 1.5 hours on 12 cores); the benchmarks take a few minutes, and the Rastrigin batch
(1,200 runs) about half a CPU-hour. Every run is determined
by its setting and seed, so a re-run gives identical files apart from the timing field (`seconds`).

The experiment settings are defined in `evolution/experiment.py` (`BEST`, `LEVEL1_GA`, `BENCH_GA`,
`RASTRIGIN_SETTINGS`). Any level 1
setting can also be run as a normal training run, for example the best sum-fitness run:

```sh
uv run python -m evolution train --seed 12 --fitness sum --tournament-size 5 --genes 400 --max-time 80 \
  --mutation-rate 0.0020833333333333333 --population 2000 --generations 500 --out runs/sum_seed12
```

Pass the mutation rate exactly as written: it is 5/2400 in full precision, and a rounded value changes which
bits flip, so the run diverges.

### Watching an experiment's best run

Each run's JSON file stores its best genome as a bitstring. To watch one in the viewer:

```sh
uv run python -c "import json,sys,numpy as np; from evolution.genome import decode; \
r=json.load(open(sys.argv[1])); print(json.dumps(decode(np.array(list(r['best_genome']),dtype=np.uint8))))" \
  results/level1/sum/seed12.json > sum_seed12_actions.json
uv run python -m gallop replay sum_seed12_actions.json            # the 21.57 s clear
```

### Assignment 01 single-seed runs

The exploratory runs reported in the journal (2026-11-23) and the Assignment 01 presentation. They used one
seed per setting, so they are leads, not conclusions; the 30-seed experiments above supersede them. Seed 6 of
the `best` experiment setting is the same run as the last command below and reproduces it exactly.

```sh
# Tournament size, sum fitness, 1000 genes, mutation 1/L, population 400
uv run python -m evolution train --seed 2 --tournament-size 3 --generations 500   # first clear gen 161, best 42.86 s
uv run python -m evolution train --seed 3 --tournament-size 5 --generations 100   # first clear gen 49,  best 38.22 s
uv run python -m evolution train --seed 4 --tournament-size 10 --generations 200  # first clear gen 28,  best 47.72 s

# Tiered fitness, 400 genes, mutation 5/L, k = 5
uv run python -m evolution train --seed 5 --tournament-size 5 --fitness tiered --genes 400 --max-time 80 \
  --mutation-rate 0.0020833333333333333 --population 400 --generations 400    # first clear gen 49, best 36.46 s
uv run python -m evolution train --seed 6 --tournament-size 5 --fitness tiered --genes 400 --max-time 80 \
  --mutation-rate 0.0020833333333333333 --population 2000 --generations 500   # first clear gen 34, best 25.91 s
```

Each run's results are in `runs/seed<N>/`.

### Rastrigin (external benchmark)

Set up as in Mayer and Lobet's GA study (2019, function 8), so our GA can be compared with their published
results: 12 Gray-coded bits per variable on [-5.12, 5.12], the domain shifted by a random number of grid steps
in [-0.5, 0.5] per run, success = f ≤ 1e-4 (on this grid, x = 0 exactly), 10,000·n evaluations, n = 10 and 20.
**Seeds 1–100** per setting, as the paper ran 100; seeds 1–30 are the ones used everywhere else. The GA uses
the level 1 operators (population 200, k = 5, mutation 1/L). Shifted-Gray is the paper's mutation (their
Appendix B) in place of ours, with nothing else changed.

| Setting | n = 10 solved | n = 20 solved |
|---|---|---|
| GA (population 200, Gray) | 27/100 | 0/100 |
| GA + shifted-Gray mutation | **100/100** | **100/100** |
| GA, plain binary | 1/100 | 0/100 |
| GA, population 50 | 3/100 | 0/100 |
| Hill climber (1+1) / random search | 0/100 | 0/100 |
| *Published GA (local optimisation + shifted Gray)* | *94%* | *97%* |
| *Published CMA-ES (population 50)* | – | *0%* |

With the paper's mutation our GA succeeds at least as often as the published GA (Fisher's exact test:
p = 0.029 at n = 10, p = 0.246 at n = 20) but uses about 3–3.5× more evaluations per success (27,400 vs 7,800
at n = 10; 55,348 vs 18,950 at n = 20); we do not have their local-optimisation step.

## Interpreting the output

### Training runs

**Console.** One line per generation (illustrative values):

```
gen   34  evals   70000  best 0.6114  mean 1.6204  median 1.7011  best progress 1.000  cleared 3
```

`evals` is games played so far; `best`, `mean` and `median` are the population's fitness (lower is better);
`best progress` is the progress of the best individual; `cleared` is how many individuals clear the level.
At the end the best individual's fitness, progress, time and whether it cleared are printed.

**Reading a fitness value.** With `tiered`, a fitness below 1 means the level was cleared, and
fitness × `max_time` is the clear time (e.g. 0.3239 × 80 s = 25.91 s); a fitness from 1 to 2 means no clear,
and 2 − fitness is the progress reached. With `sum`, a cleared genome scores `time / max_time` and a
non-clear `(1 - progress) + time / max_time`, so a fast near-clear can outrank a slow clear. With `points`,
a negative fitness is a clear and its magnitude is the points collected.

**Run directory.** Updated after every generation:

| file | contents |
|---|---|
| `config.json` | the full configuration, enough to reproduce the run |
| `history.csv` | best, worst, mean, median and std fitness per generation, plus best progress, best time and the number of clears |
| `best_per_generation.jsonl` | the best individual of every generation (fitness, game result, bitstring) |
| `population_fitness.csv` | every individual of every generation, ranked: fitness, progress, time, cleared, death cause |
| `best.json`, `best_actions.json` | the best so far; `best_actions.json` also plays with `python -m gallop replay` |
| `checkpoint.npz` | the latest whole population and RNG state, used by `--resume` |
| `populations/genNNNN.npz` | every generation's whole population (genomes and fitness), for `replay --population` |
| `progress.png` | written by `plot` |

**Plot.** `plot` draws two panels over generations: fitness (best and mean, with the population's
interquartile range shaded) and clear time (fastest and median clear among individuals that clear, with the
generation of the first clear marked). A flat best line with the median closing in on it means the
population has converged on one route.

**Replay.** `replay` plays the best genome in the pygame viewer and prints its `Result` (progress, cleared,
death cause, time, horseshoes, geese stomped). `replay --population` plays a whole generation at once (see
[Running](#running)) and prints how many cleared, died and ran out of time.

### Experiments

| file | contents |
|---|---|
| `results/level1/<setting>/seed<N>.json` | one run: `config`, `best_clear` (fastest clear in seconds, `Infinity` if none), `best_progress`, `evals_to_first_clear`, `best_genome` (bitstring), `trace` (fastest clear, best progress and clears after each generation, or every 2000 games for the baselines), `seconds` |
| `results/bench/<problem>/<algorithm>/seed<N>.json` | one benchmark run: `best`, `solved`, `evals_to_optimum`, `trace` |
| `results/summary.md` | the tables above, with all statistics |
| `results/level1_summary.csv` | per setting: success rate, best/worst/mean/median/std clear time, median games to first clear, A12 and p-values (raw and Holm) against `best`, mean run time |
| `results/bench_summary.csv` | per problem and algorithm: success rate, best/worst/mean/median/std fitness, median evaluations to the optimum, p-value against the GA |
| `results/level1_final.png` | the 30 final clear times of each setting |
| `results/level1_convergence.png` | fastest clear against games played (median and interquartile range), each setting against the best config |
| `results/level1_first_clear.png` | how many of the 30 runs have found a clear, against games played |
| `results/bench.png` | OneMax and trap convergence for the GA and both baselines |
| `results/rastrigin/n<10\|20>/<setting>/seed<N>.json` | one Rastrigin run: `shift`, `budget`, `best_f`, `solved`, `evals_to_target`, `trace` |
| `results/rastrigin_summary.csv` | per n and setting: success rate with its 95% Wilson interval, Fisher's exact p against the published GA, best/worst/mean/median/std f, evaluations per success, A12 and p against the GA |
| `results/rastrigin.png` | Rastrigin convergence (median best f against evaluations, with the interquartile range), n = 10 and 20; random search is off the scale and left out |

**Reading the statistics.** p is a two-sided Wilcoxon rank-sum (Mann–Whitney U) test against the best
configuration; a run with no clear ranks below any clear. p-values are Holm-corrected for the eight
comparisons. A12 is the probability that a run of the best configuration beats a run of the other setting:
0.5 means no difference, below 0.5 means the other setting is better (e.g. 0.01 for sum fitness), above 0.5
that it is worse.

## Controller API

The GA uses the game only through this API, which any other controller can use too:

```python
from gallop import Game, Action, N_ACTIONS

def controller(t: int) -> Action | int:   # t = decision step 0, 1, 2, ...
    return genome[t]                       # any int in 0..N_ACTIONS-1

game = Game(func=controller, level=1)
score = game.run_full()                    # progress score in [0, 1]; 1.0 = level cleared

# or one decision at a time: None until the game is over, then the score
game = Game(func=controller, level=1)
while (score := game.run_one()) is None:
    pass

game.result()   # Result(progress, cleared, died, death_cause, timed_out, time, ticks, steps,
                #        horseshoes, horseshoes_total, geese_stomped)
```

For training, `gallop.fast.simulate(actions, level=1, ticks_per_action=24, max_time=80.0)` plays a whole
action list with the compiled engine and returns the same `Result`.

| Action | value | |
|---|---|---|
| `NOOP` | 0 | |
| `LEFT` | 1 | |
| `RIGHT` | 2 | |
| `JUMP` | 3 | jump held |
| `LEFT_JUMP` | 4 | |
| `RIGHT_JUMP` | 5 | |

Jump behaves like the button in the original: a jump starts when jump goes from released to held, and
holding it longer jumps higher. Holding jump for consecutive steps does **not** jump again on landing.

`Game` options:

- `ticks_per_action=24`: physics runs at 120 Hz; each decision is held for this many ticks (24 gives
  5 decisions/s, i.e. one every 0.2 s). `game.decision_dt` is the length of one decision in seconds.
- `max_time=60.0`: simulated seconds before the run times out. `game.max_steps` is the most decisions a
  run can take (300 with the defaults). The GA passes its own `max_time` (default 200 s).
- `end_on_death=True`: the run ends on the first death. With `False` the player respawns at the start
  (no checkpoints) until time runs out.
- `render=False`: `True` opens a pygame window and plays the run in real time (`speed=` to speed it up).
- `level`: `1`, a path to a level JSON file, or a parsed dict.

**Short genomes**: if `func` raises `IndexError` (e.g. `genome[t]` past the end of the genome), the game
raises `gallop.GenomeExhausted` (a subclass of `gallop.GameError`) with `.step` and `.max_steps` set. A
genome of length `game.max_steps` can never run out; a shorter one only fails if the run is still going
when it ends.

```python
from gallop import GenomeExhausted
try:
    score = Game(func=lambda t: genome[t]).run_full()
except GenomeExhausted as e:
    ...  # e.step = first missing step
```

## Levels

Levels are JSON files in `gallop/levels/`. Coordinates are tiles (16 px); row 0 is the top and row 16 the
bottom. `terrain` entries are applied in order:

- `ground {x0, x1, top}`: solid from row `top` to the bottom
- `stone {x0, x1, y0, y1?}`: solid block
- `plank {x0, x1, y}`: one-way platform (you can jump up through it)
- `hay {x, y}`: one solid tile
- `water {x0, x1, top}`: kills; only fills empty cells

plus `horseshoes [{x0, x1, y}]`, `geese [{x, top, speed}]`, `spawn_x` and `goal {x}`.

The format is defined by the pydantic models in `gallop/schema.py` (`LevelSpec`). Loading a level validates
it, so unknown keys, unknown terrain types, reversed spans (`x1 < x0`), negative coordinates and a goal or
spawn outside the level raise `pydantic.ValidationError` with the offending field.

## Differences from the reference game

- Level 1 only; checkpoints removed (a death restarts from the spawn).
- No sound, particles, camera shake or title/menu screens; none of them change the outcome.
- The reference game's only randomness (goose honk timers) is cosmetic, so it was dropped and runs are
  fully deterministic.
- A jump pressed during the 0.045 s stomp hit-stop is kept until the next tick instead of being dropped.
- The viewer draws flat rectangles (hitboxes) rather than the original pixel art.
