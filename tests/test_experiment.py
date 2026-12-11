import numpy as np
import pytest

from evolution.experiment import (
    BENCH_PROBLEMS,
    LEVEL1_GA,
    RASTRIGIN_BITS,
    RASTRIGIN_MAX_SHIFT,
    RASTRIGIN_STEP,
    RASTRIGIN_TARGET,
    TRAP_K,
    binary_to_gray,
    gray_to_binary,
    onemax,
    rastrigin,
    rastrigin_decoder,
    rastrigin_shift,
    run_bench,
    run_rastrigin,
    shifted_gray_mutation,
    trap,
)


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


# ---------- Rastrigin


def _gray(value: int, n_bits: int) -> np.ndarray:
    return bits(format(value ^ (value >> 1), f"0{n_bits}b"))


def test_gray_to_binary_inverts_reflected_gray_code():
    for v in (0, 1, 2, 3, 2048, 4095):
        assert int("".join(map(str, gray_to_binary(_gray(v, 12)).tolist())), 2) == v
    # neighbouring values differ by one bit in Gray code
    assert np.sum(_gray(2047, 12) != _gray(2048, 12)) == 1


def test_rastrigin_known_values():
    assert rastrigin(np.zeros(20)) == 0
    assert rastrigin(np.ones(3)) == pytest.approx(3.0)  # each x = 1 scores 1 - 10 cos(2 pi) + 10
    assert rastrigin(np.full(2, 0.5)) == pytest.approx(2 * (0.25 + 10 + 10))


@pytest.mark.parametrize("gray", [True, False])
def test_shifted_optimum_stays_on_the_grid(gray):
    n = 10
    shift = rastrigin_shift(n, seed=4)
    assert np.abs(shift).max() <= RASTRIGIN_MAX_SHIFT
    genes = 2 ** (RASTRIGIN_BITS - 1) - shift  # x_i = 0 at gene 2048 - shift_i
    encode = (lambda v: _gray(v, RASTRIGIN_BITS)) if gray else (lambda v: bits(format(v, f"0{RASTRIGIN_BITS}b")))
    genome = np.concatenate([encode(int(g)) for g in genes])
    x = rastrigin_decoder(n, shift, gray)(genome)
    assert (x == 0).all()
    assert rastrigin(x) == 0
    # the nearest grid point scores above the target, so success means x = 0 exactly
    assert rastrigin(np.r_[RASTRIGIN_STEP, np.zeros(n - 1)]) > RASTRIGIN_TARGET


def test_every_setting_sees_the_same_instance():
    assert (rastrigin_shift(10, 3) == rastrigin_shift(10, 3)).all()
    assert not (rastrigin_shift(10, 3) == rastrigin_shift(10, 4)).all()


@pytest.mark.parametrize("setting", ["ga", "random", "hillclimb"])
def test_rastrigin_runs_are_reproducible_and_consistent(setting, monkeypatch):
    monkeypatch.setattr("evolution.experiment.RASTRIGIN_EVALS_PER_DIM", 300)
    a = run_rastrigin(10, setting, seed=2)
    assert a == run_rastrigin(10, setting, seed=2)
    assert a["evaluations"] >= a["budget"] or a["solved"]
    assert a["solved"] == (a["best_f"] <= RASTRIGIN_TARGET)
    assert a["trace"]["best_f"] == sorted(a["trace"]["best_f"], reverse=True)  # best so far never gets worse
    assert a["trace"]["best_f"][-1] == a["best_f"]


def test_binary_to_gray_round_trip():
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2, size=(20, 12), dtype=np.uint8)
    assert (gray_to_binary(binary_to_gray(b)) == b).all()
    assert (binary_to_gray(bits(format(5, "03b"))) == bits("111")).all()  # Table 7 of the paper: 5 -> 111


def _values(genomes: np.ndarray, n_genes: int) -> np.ndarray:
    return gray_to_binary(genomes.reshape(len(genomes), n_genes, 12)).astype(np.int64) @ (1 << np.arange(11, -1, -1))


def test_shifted_gray_mutation_keeps_genomes_without_flips():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 2, size=(30, 120), dtype=np.uint8)
    h = g.copy()
    shifted_gray_mutation(10, 12)(h, 0.0, rng)
    assert (g == h).all()


def test_shifted_gray_mutation_changes_only_flipped_genes_and_varies_steps():
    # one flip per gene on average: each gene either keeps its value or moves; across generations the shift
    # changes, so the same gene reaches values a single plain Gray flip cannot (plain Gray: only 12 neighbours)
    rng = np.random.default_rng(2)
    g = np.tile(_gray(2446, 12), (2000, 1))
    h = g.copy()
    shifted_gray_mutation(1, 12)(h, 1 / 12, rng)
    assert ((h != g).any(axis=1) == (_values(h, 1)[:, 0] != 2446)).all()
    reached = {int(v) for v in _values(h, 1)[:, 0]}
    plain = {
        int(v)
        for v in gray_to_binary(g[:12] ^ np.eye(12, dtype=np.uint8)).astype(np.int64) @ (1 << np.arange(11, -1, -1))
    }
    reached_many = set()
    for _ in range(20):
        x = np.tile(_gray(2446, 12), (12, 1))
        shifted_gray_mutation(1, 12)(x, 1 / 12, rng)
        reached_many |= {int(v) for v in _values(x, 1)[:, 0]}
    assert len(reached_many - plain - {2446}) > 0
    assert reached  # at least the identity
