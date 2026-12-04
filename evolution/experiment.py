"""Seeded experiments for assignment 2: every setting is run for 30 seeds at the same evaluation budget.

    python -m evolution.experiment level1        GA settings and baselines on level 1 -> results/level1/
    python -m evolution.experiment bench         OneMax and deceptive trap -> results/bench/
    python -m evolution.experiment all

Each (setting, seed) writes one JSON file with a compact trace; existing files are skipped, so an interrupted
batch resumes where it stopped. Runs use one process each and run in parallel across seeds.

Level 1 settings change one thing at a time from the best configuration found in assignment 1 (population
2000, k = 5, 400 genes, mutation 5/L, tiered fitness). All play the same number of games. The trace records the
fastest clear in the population, whatever the fitness function, so settings with different fitness functions
are compared on the same measure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .fitness import evaluate
from .ga import Checkpoint, GAConfig, GeneticAlgorithm, config_dict
from .genome import random_genome
from .operators import bit_flip_mutation, negative_tournament_cull, single_point_crossover

SEEDS = range(1, 31)
RESULTS = Path("results")
BUDGET = 1_002_000  # games per level 1 run: population 2000 for 500 generations (plus generation 0)
TRACE_EVERY = 2000  # baselines record their best so far every this many evaluations

BEST = GAConfig(
    population_size=2000,
    generations=500,
    n_genes=400,
    tournament_size=5,
    mutation_rate=5 / 2400,
    max_time=80.0,
    fitness="tiered",
)


def _budget_generations(population: int) -> int:
    return BUDGET // population - 1


LEVEL1_GA: dict[str, GAConfig] = {
    "best": BEST,
    "sum": replace(BEST, fitness="sum"),
    "mut_1L": replace(BEST, mutation_rate=1 / 2400),
    "genes_1000": replace(BEST, n_genes=1000, mutation_rate=5 / 6000),
    "k3": replace(BEST, tournament_size=3),
    "pop400": replace(BEST, population_size=400, generations=_budget_generations(400)),
    "default_a1": GAConfig(  # the assignment 1 starting point
        population_size=400,
        generations=_budget_generations(400),
        n_genes=1000,
        tournament_size=3,
        mutation_rate=None,
        max_time=200.0,
        fitness="sum",
    ),
}
LEVEL1_BASELINES = ("random", "hillclimb")


# ---------- level 1


def _clear_time(result: Any) -> float:
    return result.time if result.cleared else math.inf


def run_level1_ga(name: str, seed: int) -> dict[str, Any]:
    config = replace(LEVEL1_GA[name], seed=seed, workers=1)
    trace: dict[str, list[float]] = {"evaluations": [], "best_clear": [], "best_progress": [], "cleared": []}
    first_clear: list[int] = []

    def on_generation(cp: Checkpoint) -> None:
        evs = cp.population.evaluations
        best_clear = min((_clear_time(e.result) for e in evs), default=math.inf)
        trace["evaluations"].append(cp.evaluations)
        trace["best_clear"].append(best_clear)
        trace["best_progress"].append(max(e.result.progress for e in evs))
        trace["cleared"].append(sum(e.result.cleared for e in evs))
        if best_clear < math.inf and not first_clear:
            first_clear.append(cp.evaluations)

    run = GeneticAlgorithm(config).run(on_generation=on_generation)
    return {
        "setting": name,
        "seed": seed,
        "config": config_dict(config),
        "evaluations": trace["evaluations"][-1],
        "best_clear": trace["best_clear"][-1],
        "best_progress": trace["best_progress"][-1],
        "evals_to_first_clear": first_clear[0] if first_clear else None,
        "best_genome": "".join(map(str, run.best_genome.tolist())),
        "trace": trace,
    }


def run_level1_baseline(name: str, seed: int) -> dict[str, Any]:
    """Random search, or a (1+1) bit-flip hill climber, for BUDGET games with BEST's genome and fitness."""
    cfg = BEST
    rng = np.random.default_rng(seed)
    score = lambda g: evaluate(g, max_time=cfg.max_time, fitness_function=cfg.fitness)  # noqa: E731
    best_g = random_genome(rng, cfg.n_genes)
    best = score(best_g)
    best_clear, best_progress = _clear_time(best.result), best.result.progress
    current_g, current = best_g, best
    first_clear = 1 if best_clear < math.inf else None
    trace: dict[str, list[float]] = {"evaluations": [], "best_clear": [], "best_progress": []}
    for n in range(2, BUDGET + 1):
        if name == "random":
            g = random_genome(rng, cfg.n_genes)
        else:
            g = current_g.copy()
            bit_flip_mutation(g[None, :], cfg.bit_mutation_rate, rng)
        e = score(g)
        if name == "hillclimb" and e.fitness <= current.fitness:  # accept ties: neutral drift
            current_g, current = g, e
        if e.fitness < best.fitness:
            best_g, best = g, e
        best_clear = min(best_clear, _clear_time(e.result))
        best_progress = max(best_progress, e.result.progress)
        if first_clear is None and best_clear < math.inf:
            first_clear = n
        if n % TRACE_EVERY == 0 or n == BUDGET:
            trace["evaluations"].append(n)
            trace["best_clear"].append(best_clear)
            trace["best_progress"].append(best_progress)
    return {
        "setting": name,
        "seed": seed,
        "config": {**config_dict(replace(cfg, seed=seed, workers=1)), "algorithm": name},
        "evaluations": BUDGET,
        "best_clear": best_clear,
        "best_progress": best_progress,
        "evals_to_first_clear": first_clear,
        "best_genome": "".join(map(str, best_g.tolist())),
        "trace": trace,
    }


# ---------- OneMax and deceptive trap


ONEMAX_BITS = 1000
TRAP_BITS, TRAP_K = 400, 4
BENCH_BUDGET = 200_000
BENCH_GA = {"population_size": 200, "tournament_size": 5}  # mutation 1/L


def onemax(bits: npt.NDArray[np.uint8]) -> npt.NDArray[np.int64]:
    """Number of ones per row (maximised; optimum = L)."""
    return bits.sum(axis=-1, dtype=np.int64)


def trap(bits: npt.NDArray[np.uint8]) -> npt.NDArray[np.int64]:
    """Deceptive trap (Deb & Goldberg 1993): per block of TRAP_K bits with u ones, k if u = k else k - 1 - u.

    Maximised; optimum = L (all ones), while every block's slope points towards all zeros (score k - 1 each).
    """
    u = bits.reshape(*bits.shape[:-1], -1, TRAP_K).sum(axis=-1, dtype=np.int64)
    return np.where(u == TRAP_K, TRAP_K, TRAP_K - 1 - u).sum(axis=-1)


BENCH_PROBLEMS: dict[str, tuple[Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.int64]], int]] = {
    "onemax": (onemax, ONEMAX_BITS),
    "trap": (trap, TRAP_BITS),
}
BENCH_ALGORITHMS = ("ga", "random", "hillclimb")


def run_bench(problem: str, algorithm: str, seed: int) -> dict[str, Any]:
    """The level 1 GA's operators on a bitstring problem, against random search and a (1+1) hill climber.

    Fitness is maximised here; the GA culls on -fitness, so it is the same minimising algorithm as on level 1.
    """
    f, n_bits = BENCH_PROBLEMS[problem]
    rng = np.random.default_rng(seed)
    rate = 1 / n_bits
    optimum = n_bits
    evals, best, hit = 0, -1, None
    trace: dict[str, list[float]] = {"evaluations": [], "best": []}

    def record(scores: npt.NDArray[np.int64]) -> None:
        nonlocal evals, best, hit
        for s in scores.tolist():  # one at a time so the evaluation that first hits the optimum is exact
            evals += 1
            best = max(best, s)
            if hit is None and best == optimum:
                hit = evals
        trace["evaluations"].append(evals)
        trace["best"].append(best)

    if algorithm == "ga":
        n = BENCH_GA["population_size"]
        pop = rng.integers(0, 2, size=(n, n_bits), dtype=np.uint8)
        fit = f(pop)
        record(fit)
        while evals < BENCH_BUDGET and hit is None:
            kids = []
            for _ in range(n // 2):
                i, j = rng.choice(n, size=2, replace=False)
                kids.extend(single_point_crossover(pop[i], pop[j], rng))
            children = np.stack(kids)
            bit_flip_mutation(children, rate, rng)
            child_fit = f(children)
            record(child_fit)
            pool, pool_fit = np.concatenate((pop, children)), np.concatenate((fit, child_fit))
            keep = negative_tournament_cull(-pool_fit.astype(np.float64), n, BENCH_GA["tournament_size"], rng)
            pop, fit = pool[keep], pool_fit[keep]
    elif algorithm == "random":
        while evals < BENCH_BUDGET and hit is None:
            record(f(rng.integers(0, 2, size=(TRACE_EVERY, n_bits), dtype=np.uint8)))
    elif algorithm == "hillclimb":
        x = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        fx = int(f(x[None])[0])
        record(np.array([fx]))
        while evals < BENCH_BUDGET and hit is None:
            batch = []
            for _ in range(TRACE_EVERY):
                y = x.copy()
                bit_flip_mutation(y[None], rate, rng)
                fy = int(f(y[None])[0])
                batch.append(fy)
                if fy >= fx:
                    x, fx = y, fy
            record(np.array(batch))
    else:
        raise ValueError(algorithm)
    return {
        "problem": problem,
        "setting": algorithm,
        "seed": seed,
        "bits": n_bits,
        "optimum": optimum,
        "budget": BENCH_BUDGET,
        "best": best,
        "solved": hit is not None,
        "evals_to_optimum": hit,
        "trace": trace,
    }


# ---------- batch runner


def _job(kind: str, args: tuple[Any, ...], out: str) -> str:
    start = time.time()
    if kind == "ga":
        data = run_level1_ga(*args)
    elif kind == "baseline":
        data = run_level1_baseline(*args)
    else:
        data = run_bench(*args)
    data["seconds"] = time.time() - start
    path = Path(out)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)  # only complete files count as done
    return f"{out}  ({data['seconds']:.0f} s)"


def jobs(which: str) -> list[tuple[str, tuple[Any, ...], Path]]:
    out = []
    if which in ("level1", "all"):
        for name in LEVEL1_GA:
            out += [("ga", (name, s), RESULTS / "level1" / name / f"seed{s}.json") for s in SEEDS]
        for name in LEVEL1_BASELINES:
            out += [("baseline", (name, s), RESULTS / "level1" / name / f"seed{s}.json") for s in SEEDS]
    if which in ("bench", "all"):
        for p in BENCH_PROBLEMS:
            for a in BENCH_ALGORITHMS:
                out += [("bench", (p, a, s), RESULTS / "bench" / p / a / f"seed{s}.json") for s in SEEDS]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="evolution.experiment")
    ap.add_argument("which", choices=("level1", "bench", "all"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    todo = [(k, a, p) for k, a, p in jobs(args.which) if not p.exists()]
    print(f"{len(todo)} runs to do", flush=True)
    for _, _, p in todo:
        p.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(_job, k, a, str(p)) for k, a, p in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(todo)}] {fut.result()}", flush=True)


if __name__ == "__main__":
    main()
