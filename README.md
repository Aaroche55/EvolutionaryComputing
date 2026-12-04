# Ballinasloe Gallop: evolving a speedrun with a genetic algorithm

CS6524 Software Meets World, University of Limerick, 2026/7. Group 10: Aaron Roche and
Cormac Shannon.

*Ballinasloe Gallop* is a platformer we wrote (`og_game/ballinasloe-gallop.html`, open it in a browser to
play). This project ports level 1, "The Fair Green", to a headless, deterministic Python simulator and uses a
genetic algorithm (GA), written from scratch with no EA framework, to evolve a fixed sequence of button
presses that clears the level as fast as possible.

- **Target:** about 20.5 s, the best achievable clear (a hand-made route clears in 20.46 s; running flat out
  would take 20.44 s).
- **Best result so far:** 25.91 s (seed 6, see [Reproducing our results](#reproducing-our-results)).

The design and its rationale are in the design documentation; the development history and experiments are
in [`journal.md`](journal.md).

## Project structure

Two packages that only meet at the `Game` API: `gallop/` knows nothing about evolution, and `evolution/`
uses the game only through `Game` and `Result`.

```
gallop/                 the game
  actions.py              Action enum (6 actions)
  constants.py            physics constants copied from the reference game
  schema.py               pydantic models for the level JSON format
  level.py                JSON level loading -> tile grid
  engine.py               World: deterministic 120 Hz simulation
  game.py                 Game / Result: the controller API
  render.py               optional pygame viewer + keyboard controller
  __main__.py             CLI: play, replay, bench
  levels/level1.json
evolution/              the genetic algorithm
  genome.py               bitstring genome: random init, decode, encode
  fitness.py              play a genome, compute fitness ("sum" or "tiered")
  operators.py            single-point crossover, bit-flip mutation, negative tournament cull
  ga.py                   GAConfig and the generation loop
  rundir.py               saving/loading run directories and checkpoints
  plot.py                 fitness and clear-time plots (needs the plot extra)
  __main__.py             CLI: train, resume, replay, plot
tests/                  unit tests: level, schema, physics, Game API and every GA operator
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
| pydantic | ≥ 2.14.4 | level file validation |
| pygame-ce *(extra `render`)* | ≥ 2.5 | viewer for playing and replaying runs |
| matplotlib *(extra `plot`)* | ≥ 3.11.2 | progress plots |
| pytest, ruff, ty *(dev group)* | ≥ 8, ≥ 0.17.6, ≥ 0.0.108 | tests, lint/format, type checking |

`uv.lock` pins the exact version of every package, so `uv sync` installs the same environment on any
machine. Python is pinned to 3.13 because pygame-ce has no wheels for 3.15 yet. The GA uses only NumPy and
the Python standard library (`concurrent.futures` for parallel evaluation); no EA framework is used.

## Installation

1. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh` (macOS/Linux) or see the
   [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). uv downloads Python 3.13
   itself if needed.
2. From the repository root:

```sh
uv sync --all-extras       # dependencies, pygame-ce viewer, matplotlib plots, dev tools
uv run pytest              # run the tests (98; all pass with --all-extras)
```

There is no other build step. Other checks, as run by CI (`.github/workflows/ci.yml`) on every push:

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
uv run python -m evolution plot runs/seed1                               # plots -> runs/seed1/progress.png
```

The game itself:

```sh
uv run python -m gallop play                                     # play it yourself (arrows + space)
uv run python -m gallop replay tests/data/level1_solution.json   # watch a recorded action list
uv run python -m gallop bench                                    # headless speed
```

Ctrl-C during training loses at most the generation in progress. A resumed run gives exactly the same
results as one that was never stopped.

## Configuration

All GA settings are command-line options of `train`. Settings marked *new runs only* are saved in the run
directory's `config.json`, and a resumed run keeps them.

| Option | Default | Best run (seed 6) | Meaning |
|---|---|---|---|
| `--population` | 400 | 2000 | population size N (even); N children per generation |
| `--generations` | 100 | 500 | last generation to run to (generation 0 is the random population) |
| `--genes` | 1000 | 400 | actions per genome, 6 bits each; one action per 0.2 s |
| `--tournament-size` | 3 | 5 | k for the negative tournaments that cull 2N back to N |
| `--mutation-rate` | 1/L | 5/L = `0.0020833333333333333` | per-bit flip probability; L = genes × 6 |
| `--max-time` | 200 | 80 | seconds of game time per evaluation; must be ≤ genes / 5 |
| `--fitness` | `sum` | `tiered` | fitness function (see below) |
| `--seed` | 0 | 6 | seeds the single random generator that drives the whole run |
| `--workers` | all cores | all cores | evaluation processes; does not change results |
| `--out` | `runs/seed<seed>` | | run directory |
| `--resume` | | | continue the run saved in a run directory |

The defaults are the original settings, kept so that early run directories still resume; the best settings
are selected with flags. A configuration whose `max_time` is longer than the genome can play is rejected.

**How the GA works.** A genome is a bitstring; each 6-bit gene is read as an integer and taken modulo 6 to
give the action for one 0.2 s decision step. Every bit starts as a fair coin flip. Each generation, N/2
random parent pairs make N children by single-point crossover, children are mutated by independent bit flips,
and parents and children are pooled and culled back to N by negative tournaments (draw k, remove the worst).
The best fitness never gets worse. Fitness is minimised:

- `sum`: `(1 - progress) + min(time, max_time) / max_time`, in [0, 2]. Rewards dying early (see the journal).
- `tiered`: a clear scores `time / max_time` (in [0, 1]); a non-clear scores `2 - progress` (in [1, 2]).
  Any clear beats any non-clear.

`progress` is the furthest the horse got towards the goal as a fraction 0–1 (1.0 = cleared).

## Reproducing our results

Every run is fully determined by its configuration and `--seed`, whatever the number of workers, because
the game is deterministic and one seeded generator drives the GA. These commands reproduce the runs reported
in the journal (2026-11-23) and the design documentation. Pass the mutation rate exactly as written: a
rounded value changes which bits flip, and the run diverges.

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

Each run's results are in `runs/seed<N>/`. On 12 cores, 100 generations take about 2 minutes at population
400 and about 10 minutes at population 2000.

### Benchmarks and statistics

*[TODO: commands for the 30-seed runs, the OneMax, deceptive trap and external benchmarks, the random-search
and hill-climber baselines, the ablations and the Wilcoxon tests, with the seeds used, once implemented.]*

## Interpreting the output

**Console.** One line per generation (illustrative values):

```
gen   34  evals   70000  best 0.6114  mean 1.6204  median 1.7011  best progress 1.000  cleared 3
```

`evals` is games played so far; `best`, `mean` and `median` are the population's fitness (lower is better);
`best progress` is the progress of the best individual; `cleared` is how many individuals clear the level.
At the end the best individual's fitness, progress, time and whether it cleared are printed.

**Reading a fitness value.** With `tiered`, a fitness below 1 means the level was cleared, and
fitness × `max_time` is the clear time (e.g. 0.3239 × 80 s = 25.91 s); a fitness from 1 to 2 means no clear,
and 2 − fitness is the progress reached. With `sum`, a cleared genome scores `time / max_time`, and a
non-clear `(1 - progress) + time / max_time`.

**Run directory.** Updated after every generation:

| file | contents |
|---|---|
| `config.json` | the full configuration, enough to reproduce the run |
| `history.csv` | best, worst, mean, median and std fitness per generation, plus best progress, best time and the number of clears |
| `best_per_generation.jsonl` | the best individual of every generation (fitness, game result, bitstring) |
| `population_fitness.csv` | every individual of every generation, ranked: fitness, progress, time, cleared, death cause |
| `best.json`, `best_actions.json` | the best so far; `best_actions.json` also plays with `python -m gallop replay` |
| `checkpoint.npz` | the latest whole population and RNG state, used by `--resume` |
| `progress.png` | written by `plot` |

**Plot.** `plot` draws two panels over generations: fitness (best and mean, with the population's
interquartile range shaded) and clear time (fastest and median clear among individuals that clear, with the
generation of the first clear marked). A flat best line with the median closing in on it means the
population has converged on one route.

**Replay.** `replay` plays the best genome in the pygame viewer and prints its `Result` (progress, cleared,
death cause, time, horseshoes, geese stomped).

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
