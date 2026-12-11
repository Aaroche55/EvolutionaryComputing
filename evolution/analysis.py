"""Summary statistics, Wilcoxon rank-sum tests and charts for the runs written by evolution.experiment.

    uv run --extra plot python -m evolution.analysis      -> results/summary.md, results/*.csv, *.png

Level 1 measure: the fastest clear a run found within its budget (no clear counts as worse than any clear in
the rank tests). Each setting is tested against "best" with a two-sided Wilcoxon rank-sum (Mann-Whitney U) test,
Holm-corrected across the comparisons, with the Vargha-Delaney A12 effect size.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu

from .experiment import (
    BENCH_ALGORITHMS,
    BENCH_PROBLEMS,
    LEVEL1_BASELINES,
    LEVEL1_GA,
    RASTRIGIN_DIMS,
    RASTRIGIN_SETTINGS,
    RESULTS,
)

LABELS = {
    "best": "Best (pop 2000, k 5, 400 genes, 5/L, tiered)",
    "sum": "Sum fitness",
    "mut_1L": "Mutation 1/L",
    "genes_1000": "1000 genes",
    "k3": "Tournament k = 3",
    "pop400": "Population 400",
    "default_a1": "Assignment 1 default",
    "random": "Random search",
    "hillclimb": "Hill climber (1+1)",
}
SHORT = {**LABELS, "best": "Best config"}
HAND_MADE = 20.46  # seconds, the hand-made route

# reference palette (dataviz skill), light mode
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#a3a29c"
NO_CLEAR = 1e9  # stands in for "no clear" in rank tests


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "font.size": 9,
            "legend.frameon": False,
        }
    )


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(path.glob("seed*.json"))]


def a12(x: list[float], y: list[float]) -> float:
    """Vargha-Delaney A12: probability that a run of x is *smaller* (faster) than one of y; 0.5 = no difference."""
    wins = sum((a < b) + 0.5 * (a == b) for a in x for b in y)
    return wins / (len(x) * len(y))


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def describe(values: list[float], maximise: bool = False) -> dict[str, float]:
    if not values:
        return dict.fromkeys(("best", "worst", "mean", "median", "std"), math.nan)
    return {
        "best": max(values) if maximise else min(values),
        "worst": min(values) if maximise else max(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


# ---------- level 1


def level1() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    runs = {name: load(RESULTS / "level1" / name) for name in (*LEVEL1_GA, *LEVEL1_BASELINES)}
    runs = {k: v for k, v in runs.items() if v}
    ref = [r["best_clear"] if r["best_clear"] < math.inf else NO_CLEAR for r in runs["best"]]
    rows, pvals = [], []
    for name, rs in runs.items():
        times = [r["best_clear"] for r in rs if r["best_clear"] < math.inf]
        ranked = [r["best_clear"] if r["best_clear"] < math.inf else NO_CLEAR for r in rs]
        firsts = [r["evals_to_first_clear"] for r in rs if r["evals_to_first_clear"] is not None]
        row: dict[str, Any] = {
            "setting": name,
            "runs": len(rs),
            "success": len(times) / len(rs),
            **{f"time_{k}": v for k, v in describe(times).items()},
            "first_clear_median": statistics.median(firsts) if firsts else math.nan,
            "best_progress_median": statistics.median(r["best_progress"] for r in rs),
            "a12_vs_best": a12(ref, ranked) if name != "best" else math.nan,
            "p_vs_best": mannwhitneyu(ranked, ref, alternative="two-sided").pvalue if name != "best" else math.nan,
            "seconds_mean": statistics.fmean(r["seconds"] for r in rs),
        }
        rows.append(row)
        if name != "best":
            pvals.append(row["p_vs_best"])
    adjusted = iter(holm(pvals))
    for row in rows:
        row["p_holm"] = next(adjusted) if row["setting"] != "best" else math.nan
    return rows, runs


def _trace_matrix(rs: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Align runs on the shared evaluation grid (identical within a setting)."""
    n = min(len(r["trace"][key]) for r in rs)
    x = np.array(rs[0]["trace"]["evaluations"][:n], dtype=float)
    y = np.array([r["trace"][key][:n] for r in rs], dtype=float)
    return x, y


def plot_level1_final(rows: list[dict[str, Any]], runs: dict[str, list[dict[str, Any]]], out: Path) -> None:
    names = [r["setting"] for r in sorted(rows, key=lambda r: (-r["success"], r["time_median"]))]
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(names) + 1.2))
    rng = np.random.default_rng(0)
    for i, name in enumerate(reversed(names)):
        times = [r["best_clear"] for r in runs[name] if r["best_clear"] < math.inf]
        colour = BLUE if name == "best" else INK2
        if times:
            ax.scatter(times, i + rng.uniform(-0.18, 0.18, len(times)), s=14, color=colour, alpha=0.55, lw=0)
            ax.plot([statistics.median(times)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, solid_capstyle="round")
        n_ok = len(times)
        ax.text(
            1.01,
            i,
            f"{n_ok}/{len(runs[name])} cleared",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=INK2,
            fontsize=8,
        )
    ax.axvline(HAND_MADE, color=ORANGE, lw=1.5, ls="--")
    ax.text(HAND_MADE, len(names) - 0.4, " hand-made 20.46 s", color=INK2, fontsize=8, va="bottom")
    ax.set_yticks(range(len(names)), [SHORT[n] for n in reversed(names)])
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.set_xlabel("Fastest clear found within 1M games (s, lower is better)  ·  bar = median")
    ax.set_title("Level 1: fastest clear per run, 30 seeds per setting", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_level1_convergence(runs: dict[str, list[dict[str, Any]]], out: Path) -> None:
    variants = [n for n in runs if n != "best"]
    cols = 4
    nrows = math.ceil(len(variants) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 2.8 * nrows), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, variants, strict=False):
        for setting, colour in (("best", BLUE), (name, ORANGE)):
            x, y = _trace_matrix(runs[setting], "best_clear")
            with np.errstate(invalid="ignore"):
                y = np.where(np.isinf(y), np.nan, y)
                ok = (~np.isnan(y)).mean(axis=0) >= 0.5  # draw the median once half the runs have a clear
                med = np.where(ok, np.nanmedian(np.where(np.isnan(y), np.inf, y), axis=0), np.nan)
                q1 = np.where(ok, np.nanpercentile(np.where(np.isnan(y), np.inf, y), 25, axis=0), np.nan)
                q3 = np.where(ok, np.nanpercentile(np.where(np.isnan(y), np.inf, y), 75, axis=0), np.nan)
            q3 = np.where(np.isinf(q3), np.nan, q3)
            ax.fill_between(x / 1e6, q1, q3, color=colour, alpha=0.15, lw=0)
            ax.plot(x / 1e6, med, color=colour, lw=2, label=SHORT[setting])
        ax.axhline(HAND_MADE, color=MUTED, lw=1, ls="--")
        ax.set_title(SHORT[name], loc="left", fontsize=10)
        ax.set_ylim(18, 80)
    for ax in axes.flat[len(variants) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fastest clear (s)")
    for ax in axes[-1, :]:
        ax.set_xlabel("Games played (millions)")
    handles = [
        plt.Line2D([], [], color=BLUE, lw=2),
        plt.Line2D([], [], color=ORANGE, lw=2),
        plt.Line2D([], [], color=MUTED, lw=1, ls="--"),
    ]
    fig.legend(handles, ["Best config", "Variant named in panel", "Hand-made 20.46 s"], loc="upper right", ncol=3)
    fig.suptitle(
        "Level 1 convergence: median and interquartile range over 30 seeds", x=0.01, ha="left", fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_level1_success(runs: dict[str, list[dict[str, Any]]], out: Path) -> None:
    """Share of runs with at least one clear, against games played: one panel per variant, against best."""
    variants = [n for n in runs if n != "best"]
    cols = 4
    nrows = math.ceil(len(variants) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 2.4 * nrows), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, variants, strict=False):
        for setting, colour in (("best", BLUE), (name, ORANGE)):
            firsts = [r["evals_to_first_clear"] for r in runs[setting]]
            grid = np.linspace(0, 1_002_000, 400)
            share = [sum(f is not None and f <= g for f in firsts) / len(firsts) for g in grid]
            ax.plot(grid / 1e6, share, color=colour, lw=2)
        ax.set_title(SHORT[name], loc="left", fontsize=10)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes.flat[len(variants) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Runs with a clear")
    for ax in axes[-1, :]:
        ax.set_xlabel("Games played (millions)")
    handles = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=ORANGE, lw=2)]
    fig.legend(handles, ["Best config", "Variant named in panel"], loc="upper right", ncol=2)
    fig.suptitle("Level 1: how soon runs find their first clear (30 seeds)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------- OneMax and trap


def bench() -> tuple[list[dict[str, Any]], dict[str, dict[str, list[dict[str, Any]]]]]:
    runs = {p: {a: load(RESULTS / "bench" / p / a) for a in BENCH_ALGORITHMS} for p in BENCH_PROBLEMS}
    rows = []
    for p, by_alg in runs.items():
        ga = [r["best"] for r in by_alg["ga"]]
        for a, rs in by_alg.items():
            if not rs:
                continue
            best = [float(r["best"]) for r in rs]
            hits = [r["evals_to_optimum"] for r in rs if r["solved"]]
            rows.append(
                {
                    "problem": p,
                    "setting": a,
                    "runs": len(rs),
                    "optimum": rs[0]["optimum"],
                    "success": len(hits) / len(rs),
                    **{f"fitness_{k}": v for k, v in describe(best, maximise=True).items()},
                    "evals_to_optimum_median": statistics.median(hits) if hits else math.nan,
                    "p_vs_ga": mannwhitneyu(best, ga, alternative="two-sided").pvalue if a != "ga" else math.nan,
                }
            )
    return rows, runs


def plot_bench(runs: dict[str, dict[str, list[dict[str, Any]]]], out: Path) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 3.4))
    colours = {"ga": BLUE, "random": ORANGE, "hillclimb": AQUA}
    names = {"ga": "GA (same operators)", "random": "Random search", "hillclimb": "Hill climber (1+1)"}
    for ax, (p, by_alg) in zip(np.atleast_1d(axes), runs.items(), strict=True):
        optimum = by_alg["ga"][0]["optimum"]
        grid = np.linspace(0, by_alg["ga"][0]["budget"], 300)
        for a, rs in by_alg.items():
            # a run that hit the optimum stops; carry its last value forward
            ys = np.array([np.interp(grid, r["trace"]["evaluations"], r["trace"]["best"], left=np.nan) for r in rs])
            ys /= optimum
            ax.fill_between(
                grid / 1e3,
                np.nanpercentile(ys, 25, axis=0),
                np.nanpercentile(ys, 75, axis=0),
                color=colours[a],
                alpha=0.15,
                lw=0,
            )
            ax.plot(grid / 1e3, np.nanmedian(ys, axis=0), color=colours[a], lw=2, label=names[a])
        title = "OneMax, 1000 bits" if p == "onemax" else "Deceptive trap, 100 blocks of 4 bits"
        ax.set_title(title, loc="left")
        ax.set_xlabel("Evaluations (thousands)")
        ax.set_ylabel("Best fitness / optimum")
        if p == "trap":
            ax.axhline(0.75, color=MUTED, lw=1, ls="--")
            ax.text(
                grid[-1] / 1e3,
                0.75,
                "deceptive attractor (all zeros) ",
                ha="right",
                va="bottom",
                color=INK2,
                fontsize=8,
            )
    np.atleast_1d(axes)[0].legend(loc="lower right")
    fig.suptitle("Benchmarks: median and interquartile range over 30 seeds", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------- Rastrigin

RASTRIGIN_LABELS = {
    "ga": "GA (pop 200, Gray)",
    "ga_shifted": "GA + shifted-Gray mutation",
    "ga_binary": "GA, plain binary",
    "ga_pop50": "GA, pop 50",
    "random": "Random search",
    "hillclimb": "Hill climber (1+1)",
}
# Mayer and Lobet, Rastrigin (function 8), target 1e-4, 100 runs each: n -> (P, <n_eval>, <n*_eval>).
PUBLISHED_RUNS = 100
# Their GA adds a quadratic local optimisation and mutation on randomly shifted Gray codes (Tables 4 and 5);
# CMA-ES with population 50 (Table 6, n = 20 only).
PUBLISHED = {
    "GA + local optimisation + shifted Gray": {10: (0.94, 7800, 7264), 20: (0.97, 18950, 18269)},
    "CMA-ES (pop 50)": {20: (0.0, None, None)},
}


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rastrigin() -> tuple[list[dict[str, Any]], dict[int, dict[str, list[dict[str, Any]]]]]:
    runs = {n: {s: load(RESULTS / "rastrigin" / f"n{n}" / s) for s in RASTRIGIN_SETTINGS} for n in RASTRIGIN_DIMS}
    rows = []
    for n, by_setting in runs.items():
        ga = [r["best_f"] for r in by_setting["ga"]]
        for s, rs in by_setting.items():
            if not rs:
                continue
            f = [r["best_f"] for r in rs]
            hits = [r["evals_to_target"] for r in rs if r["solved"]]
            spent = sum(r["evals_to_target"] if r["solved"] else r["evaluations"] for r in rs)
            low, high = wilson(len(hits), len(rs))
            published = PUBLISHED["GA + local optimisation + shifted Gray"][n][0]
            k = round(published * PUBLISHED_RUNS)
            table = [[len(hits), len(rs) - len(hits)], [k, PUBLISHED_RUNS - k]]
            rows.append(
                {
                    "dims": n,
                    "setting": s,
                    "runs": len(rs),
                    "success": len(hits) / len(rs),
                    "success_ci_low": low,
                    "success_ci_high": high,
                    # Fisher's exact test: our success count against the published GA's
                    "p_success_vs_published": fisher_exact(table).pvalue,
                    **{f"f_{k}": v for k, v in describe(f).items()},
                    # the paper's measures: all evaluations spent before the target, failed runs included, per
                    # success; and the mean over successful runs only
                    "n_eval": spent / len(hits) if hits else math.nan,
                    "n_eval_success": statistics.fmean(hits) if hits else math.nan,
                    "a12_vs_ga": a12(ga, f) if s != "ga" else math.nan,
                    "p_vs_ga": mannwhitneyu(f, ga, alternative="two-sided").pvalue if s != "ga" else math.nan,
                }
            )
    return rows, runs


def plot_rastrigin(runs: dict[int, dict[str, list[dict[str, Any]]]], out: Path) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 3.4))
    colours = {
        "ga": BLUE,
        "ga_shifted": "#7a4fd1",
        "ga_binary": INK2,
        "ga_pop50": MUTED,
        "random": ORANGE,
        "hillclimb": AQUA,
    }
    for ax, (n, by_setting) in zip(np.atleast_1d(axes), runs.items(), strict=True):
        budget = by_setting["ga"][0]["budget"]
        grid = np.linspace(0, budget, 300)
        for s, rs in by_setting.items():
            if s == "random":  # far off the scale (f > 35); stated in the title instead
                continue
            # a run that hit the target stops; carry its last value forward
            ys = np.array([np.interp(grid, r["trace"]["evaluations"], r["trace"]["best_f"], left=np.nan) for r in rs])
            ax.fill_between(
                grid / 1e3,
                np.nanpercentile(ys, 25, axis=0),
                np.nanpercentile(ys, 75, axis=0),
                color=colours[s],
                alpha=0.12,
                lw=0,
            )
            ax.plot(grid / 1e3, np.nanmedian(ys, axis=0), color=colours[s], lw=2, label=RASTRIGIN_LABELS[s])
        ax.set_ylim(0, 8 if n == 10 else 20)
        ax.set_title(f"Rastrigin, n = {n} ({n * 12} bits)", loc="left")
        ax.set_xlabel("Evaluations (thousands)")
        ax.set_ylabel("Best f so far (optimum 0)")
    np.atleast_1d(axes)[0].legend(loc="upper right")
    fig.suptitle(
        "Rastrigin: median and interquartile range over 100 seeds (random search, f > 35, not shown)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def rastrigin_summary(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Rastrigin (external benchmark)",
        "",
        "Set up as in Mayer and Lobet's GA study (function 8): x_i in [-5.12, 5.12] on 12 Gray-coded bits, the",
        "domain shifted by a random number of grid steps in [-0.5, 0.5] per run, success = f <= 1e-4 (on this grid,",
        "x = 0 exactly), budget 10,000 n evaluations. GA: the level 1 operators, k = 5, mutation 1/L. 100 seeds",
        "per setting, as the paper ran 100; seeds 1-30 are the ones used everywhere else. Shifted-Gray mutation:",
        "the paper's mutation (their Appendix B) in place of ours, with nothing else changed.",
        "Solved: count, then the 95% Wilson interval for the success rate. p vs published = Fisher's exact test",
        "of the success count against the published GA's (94/100 at n = 10, 97/100 at n = 20).",
        "n_eval = evaluations spent before the target, failed runs included, per success (the paper's measure);",
        "n*_eval = mean over successful runs. A12 = probability a GA run ends lower than a run of the setting.",
        "p = two-sided Wilcoxon rank-sum on final f vs the GA (uncorrected).",
        "",
        "| n | Setting | Solved | p vs published | Best f | Worst f | Mean | Median | Std | n_eval | n*_eval | A12 "
        "| p vs GA |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dims']} | {RASTRIGIN_LABELS[r['setting']]} | {r['success'] * r['runs']:.0f}/{r['runs']} "
            f"({r['success_ci_low']:.0%}-{r['success_ci_high']:.0%}) | {_p(r['p_success_vs_published'])} | "
            f"{_f(r['f_best'], '.3f')} | {_f(r['f_worst'], '.3f')} | {_f(r['f_mean'], '.3f')} | "
            f"{_f(r['f_median'], '.3f')} | {_f(r['f_std'], '.3f')} | {_f(r['n_eval'], ',.0f')} | "
            f"{_f(r['n_eval_success'], ',.0f')} | {_f(r['a12_vs_ga'])} | {_p(r['p_vs_ga'])} |"
        )
    lines += [
        "",
        "Published (Mayer and Lobet, 100 runs each, same encoding, shift, target and cap):",
        "",
        "| n | Algorithm | Success | n_eval | n*_eval |",
        "|---|---|---|---|---|",
    ]
    for name, by_n in PUBLISHED.items():
        for n, (p, ne, ns) in by_n.items():
            lines.append(f"| {n} | {name} | {p:.0%} | {_f(ne, ',.0f')} | {_f(ns, ',.0f')} |")
    lines += ["", "![Rastrigin](rastrigin.png)", ""]
    return lines


# ---------- output


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _f(v: float | None, spec: str = ".2f") -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def _p(v: float) -> str:
    if math.isnan(v):
        return "-"
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def summary(l1: list[dict[str, Any]], bn: list[dict[str, Any]], ra: list[dict[str, Any]]) -> str:
    lines = [
        "# Assignment 2 experiments",
        "",
        "30 seeds (1-30) per setting. Level 1 runs all play 1,002,000 games. Clear times in seconds.",
        "A12 = probability that a run of the best config beats a run of the setting (0.5 = no difference).",
        "p = two-sided Wilcoxon rank-sum vs best config (no clear ranks below any clear), Holm-corrected.",
        "",
        "## Level 1",
        "",
        "| Setting | Cleared | Best | Worst | Mean | Median | Std | Games to 1st clear (median) | A12 | p (Holm) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in l1:
        lines.append(
            f"| {LABELS[r['setting']]} | {r['success'] * r['runs']:.0f}/{r['runs']} | {_f(r['time_best'])} | "
            f"{_f(r['time_worst'])} | {_f(r['time_mean'])} | {_f(r['time_median'])} | {_f(r['time_std'])} | "
            f"{_f(r['first_clear_median'], ',.0f')} | {_f(r['a12_vs_best'])} | {_p(r['p_holm'])} |"
        )
    lines += [
        "",
        "![Final times](level1_final.png)",
        "",
        "![Convergence](level1_convergence.png)",
        "",
        "![First clear](level1_first_clear.png)",
        "",
        "## OneMax and deceptive trap",
        "",
        "Budget 200,000 evaluations; runs stop at the optimum. GA: population 200, k = 5, mutation 1/L, the same",
        "operators as level 1. p = Wilcoxon rank-sum on best fitness vs the GA (uncorrected).",
        "",
        "| Problem | Algorithm | Solved | Best | Worst | Mean | Median | Std | Evals to optimum (median) | p vs GA |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in bn:
        lines.append(
            f"| {r['problem']} | {r['setting']} | {r['success'] * r['runs']:.0f}/{r['runs']} | "
            f"{_f(r['fitness_best'], '.0f')} | {_f(r['fitness_worst'], '.0f')} | {_f(r['fitness_mean'], '.1f')} | "
            f"{_f(r['fitness_median'], '.1f')} | {_f(r['fitness_std'], '.1f')} | "
            f"{_f(r['evals_to_optimum_median'], ',.0f')} | {_p(r['p_vs_ga'])} |"
        )
    lines += ["", "![Benchmarks](bench.png)", ""]
    if ra:
        lines += rastrigin_summary(ra)
    return "\n".join(lines)


def main() -> None:
    _style()
    l1_rows, l1_runs = level1()
    write_csv(l1_rows, RESULTS / "level1_summary.csv")
    plot_level1_final(l1_rows, l1_runs, RESULTS / "level1_final.png")
    plot_level1_convergence(l1_runs, RESULTS / "level1_convergence.png")
    plot_level1_success(l1_runs, RESULTS / "level1_first_clear.png")
    bn_rows, bn_runs = bench()
    write_csv(bn_rows, RESULTS / "bench_summary.csv")
    plot_bench(bn_runs, RESULTS / "bench.png")
    ra_rows, ra_runs = rastrigin()
    if ra_rows:
        write_csv(ra_rows, RESULTS / "rastrigin_summary.csv")
        plot_rastrigin(ra_runs, RESULTS / "rastrigin.png")
    (RESULTS / "summary.md").write_text(summary(l1_rows, bn_rows, ra_rows))
    print((RESULTS / "summary.md").read_text())


if __name__ == "__main__":
    main()
