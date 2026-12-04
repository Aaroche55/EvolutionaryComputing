import numpy as np
import pytest

from evolution.experiment import BENCH_PROBLEMS, LEVEL1_GA, TRAP_K, onemax, run_bench, trap


def bits(s: str) -> np.ndarray:
    return np.array([int(c) for c in s], dtype=np.uint8)


def test_onemax_counts_ones():
    assert onemax(bits("10110")) == 3
    assert onemax(np.stack([bits("0000"), bits("1111")])).tolist() == [0, 4]


@pytest.mark.parametrize(
    ("block", "score"),
    [("1111", 4), ("0000", 3), ("1000", 2), ("1100", 1), ("1110", 0)],
)
def test_trap_block_scores(block, score):
    # k = 4: all ones scores k, otherwise k - 1 - (number of ones), so the slope points to all zeros
    assert TRAP_K == 4
    assert trap(bits(block)) == score


def test_trap_sums_blocks_and_optimum_is_length():
    assert trap(bits("111100001110")) == 4 + 3 + 0
    n = BENCH_PROBLEMS["trap"][1]
    assert trap(np.ones(n, dtype=np.uint8)) == n
    assert trap(np.zeros(n, dtype=np.uint8)) == n // TRAP_K * (TRAP_K - 1)  # the deceptive attractor


@pytest.mark.parametrize("algorithm", ["ga", "random", "hillclimb"])
def test_bench_runs_are_reproducible_and_consistent(algorithm):
    a = run_bench("onemax", algorithm, seed=3)
    assert a == run_bench("onemax", algorithm, seed=3)
    assert a["best"] <= a["optimum"]
    assert a["solved"] == (a["best"] == a["optimum"])
    assert a["trace"]["best"] == sorted(a["trace"]["best"])  # best so far never decreases


def test_hill_climber_solves_onemax():
    r = run_bench("onemax", "hillclimb", seed=1)
    assert r["solved"]
    assert r["evals_to_optimum"] <= r["trace"]["evaluations"][-1]


def test_level1_ablations_change_one_setting_from_best():
    best = LEVEL1_GA["best"]
    for name in ("sum", "mut_1L", "genes_1000", "k3", "pop400"):
        cfg = LEVEL1_GA[name]
        changed = {
            f
            for f in ("fitness", "mutation_rate", "n_genes", "tournament_size", "population_size")
            if getattr(cfg, f) != getattr(best, f)
        }
        assert len(changed) == 1 or changed == {"n_genes", "mutation_rate"}, name
        # every setting plays the same number of games
        assert cfg.population_size * (cfg.generations + 1) == pytest.approx(1_002_000, rel=0.002)
