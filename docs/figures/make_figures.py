"""Generate the documentation figures from committed experiment artifacts.

Run from the repository root:

    python docs/figures/make_figures.py

The script is deliberately dependency-light: matplotlib only. It reads the
same JSON/CSV artifacts cited by the README and asserts the headline values
before drawing, so a stale artifact cannot silently produce a misleading plot.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs" / "figures"

QPSO = "#2b6cb0"
PSO = "#dd6b20"
ALNS = "#2f855a"
MILP = "#6b46c1"
INK = "#1a202c"
MUTED = "#4a5568"
GRID = "#cbd5e0"
LIGHT_BLUE = "#ebf4ff"
LIGHT_ORANGE = "#fffaf0"
LIGHT_GREEN = "#f0fff4"
LIGHT_RED = "#fff5f5"
LIGHT_GRAY = "#f7fafc"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": ":",
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    }
)


def _read_json(relative: str):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def _read_csv(relative: str):
    with (ROOT / relative).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def _box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 8.4,
    weight: str = "normal",
    textcolor: str = INK,
) -> tuple[float, float]:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.35,rounding_size=1.1",
        linewidth=1.15,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=textcolor,
        fontweight=weight,
        zorder=3,
        linespacing=1.35,
    )
    return x + width / 2, y + height / 2


def _arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = MUTED,
    style: str = "-|>",
    linestyle: str = "solid",
    connectionstyle: str = "arc3",
    linewidth: float = 1.2,
    shrink: float = 6.0,
    zorder: int = 1,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=11,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            connectionstyle=connectionstyle,
            shrinkA=shrink,
            shrinkB=shrink,
            zorder=zorder,
        )
    )


def workflow() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.1))
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ax.text(
        1,
        59.2,
        "Quanta research pipeline",
        fontsize=16,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax.text(
        1,
        55.6,
        "One evaluator, four solver families, explicit evidence boundaries",
        fontsize=9.5,
        color=MUTED,
        va="top",
    )

    # Main pipeline.
    _box(
        ax,
        1,
        36,
        20,
        13.2,
        "Scenario\nroad graph · jobs\nfleet · time windows",
        facecolor=LIGHT_GRAY,
        edgecolor=MUTED,
    )
    _box(
        ax,
        26,
        34.5,
        21,
        16.2,
        "Search loop\nQPSO · PSO · ALNS\nbudgeted",
        facecolor=LIGHT_BLUE,
        edgecolor=QPSO,
        weight="bold",
    )
    _box(
        ax,
        52,
        34.5,
        21,
        16.2,
        "Decode + repair\n→ RouteEvaluator\nfeasibility · objective",
        facecolor="white",
        edgecolor=MUTED,
    )
    _box(
        ax,
        78,
        36,
        20,
        13.2,
        "Best feasible plan\nvalidator + recheck",
        facecolor=LIGHT_GREEN,
        edgecolor=ALNS,
    )
    _box(
        ax,
        103,
        36,
        18,
        13.2,
        "Commit\nSUMO · UI / API",
        facecolor=LIGHT_GRAY,
        edgecolor=MUTED,
    )

    _arrow(ax, (21.6, 42.6), (25.4, 42.6))
    _arrow(ax, (47.7, 42.6), (51.4, 42.6))
    _arrow(ax, (73.7, 42.6), (77.4, 42.6))
    _arrow(ax, (98.7, 42.6), (102.4, 42.6))

    # Search ↔ evaluation loop.
    _arrow(
        ax,
        (62.5, 34.0),
        (36.0, 34.0),
        color=QPSO,
        linestyle="dashed",
        connectionstyle="arc3,rad=0.28",
    )
    ax.text(
        49,
        24.6,
        "fitness + feasibility",
        ha="center",
        va="center",
        fontsize=8.2,
        color=QPSO,
        style="italic",
    )

    # Benchmark / reference band.
    ax.text(
        1,
        27.5,
        "Reference and evidence",
        fontsize=9,
        fontweight="bold",
        color=MUTED,
        va="top",
    )
    _box(
        ax,
        26,
        8,
        21,
        13.2,
        "Benchmark harness\nmatched seeds · budgets\nfresh evaluators",
        facecolor=LIGHT_GRAY,
        edgecolor=MUTED,
    )
    _box(
        ax,
        52,
        8,
        21,
        13.2,
        "MILP reference\n5 customers · HiGHS\ncertified only",
        facecolor=LIGHT_ORANGE,
        edgecolor=PSO,
        weight="bold",
    )
    _box(
        ax,
        78,
        8,
        25,
        13.2,
        "Artifacts\ntraces · summaries\ntests · figures",
        facecolor=LIGHT_GRAY,
        edgecolor=MUTED,
    )

    _arrow(ax, (47.7, 14.6), (51.4, 14.6))
    _arrow(ax, (73.7, 14.6), (77.4, 14.6))
    _arrow(
        ax,
        (62.5, 21.8),
        (62.5, 33.9),
        color=PSO,
        linestyle="dashed",
    )
    ax.text(
        63.6,
        28.3,
        "same objective,\nexact cross-check",
        ha="left",
        va="center",
        fontsize=7.8,
        color=PSO,
        style="italic",
    )

    ax.text(
        1,
        2.4,
        "Heuristic results are best-feasible. Only the 5-customer MILP has a certificate of optimality. "
        "QPSO is quantum-inspired, not quantum hardware.",
        fontsize=8.2,
        color=MUTED,
        va="center",
    )

    _save(fig, "workflow.png")
    fig.savefig(FIGURES / "workflow.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {(FIGURES / 'workflow.svg').relative_to(ROOT)}")


def qpso_vs_pso() -> None:
    runs = _read_json("artifacts/step8_research/r2_qpso_vs_pso/runs.json")
    qpso = {
        int(run["seed"]): float(run["best_fitness"])
        for run in runs
        if run["condition"] == "canonical" and run["algorithm"] == "qpso"
    }
    pso = {
        int(run["seed"]): float(run["best_fitness"])
        for run in runs
        if run["condition"] == "matched_pso" and run["algorithm"] == "pso"
    }
    seeds = sorted(qpso)
    assert seeds == sorted(pso) == list(range(1, 11))

    differences = [qpso[seed] - pso[seed] for seed in seeds]
    qpso_mean = statistics.mean(qpso.values())
    pso_mean = statistics.mean(pso.values())
    assert round(qpso_mean, 2) == 38575.02
    assert round(pso_mean, 2) == 38457.73
    assert sum(d < 0 for d in differences) == 3
    assert sum(d > 0 for d in differences) == 5
    assert sum(d == 0 for d in differences) == 2

    r3 = _read_csv("artifacts/step8_research/r3_multi_instance/paired_runs.csv")
    scales = (10, 20, 30)
    r3_diffs = {
        scale: [
            float(row["qpso_minus_pso"])
            for row in r3
            if int(row["customers"]) == scale
        ]
        for scale in scales
    }
    assert all(len(values) == 15 for values in r3_diffs.values())
    assert [sum(d < 0 for d in r3_diffs[s]) for s in scales] == [3, 3, 8]
    assert [sum(d == 0 for d in r3_diffs[s]) for s in scales] == [10, 7, 5]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.0, 4.7),
        gridspec_kw={"width_ratios": [1.02, 1.0]},
    )

    # (a) R2 paired differences.
    colors = [PSO if value > 0 else QPSO if value < 0 else MUTED for value in differences]
    ax1.bar(seeds, differences, color=colors, width=0.62, linewidth=0)
    ax1.axhline(0, color=INK, linewidth=0.9)
    mean_diff = statistics.mean(differences)
    median_diff = statistics.median(differences)
    ax1.axhline(
        mean_diff,
        color=PSO,
        linestyle="--",
        linewidth=1.1,
        label=f"mean {mean_diff:+.1f}",
    )
    ax1.axhline(
        median_diff,
        color=MUTED,
        linestyle=":",
        linewidth=1.2,
        label=f"median {median_diff:+.1f}",
    )
    ax1.set_xticks(seeds)
    ax1.set_xlabel("Paired optimizer seed")
    ax1.set_ylabel("QPSO − PSO best objective\n(positive = QPSO worse)")
    ax1.set_title("(a) R2: 20 customers, 10 paired seeds")
    ax1.set_ylim(-2100, 2600)
    ax1.legend(loc="upper left", frameon=False, fontsize=8)
    ax1.text(
        0.99,
        0.96,
        f"QPSO mean {qpso_mean:,.1f}\nPSO mean {pso_mean:,.1f}\n"
        "QPSO 3 / PSO 5 / ties 2\n100 evaluations · 4 iterations",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID, alpha=0.95),
    )

    # (b) R3 paired differences by scale.
    positions = [1, 2, 3]
    box = ax2.boxplot(
        [r3_diffs[scale] for scale in scales],
        positions=positions,
        widths=0.48,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color=INK, linewidth=1.6),
        whiskerprops=dict(color=MUTED, linewidth=1.0),
        capprops=dict(color=MUTED, linewidth=1.0),
        boxprops=dict(facecolor=LIGHT_BLUE, edgecolor=QPSO, linewidth=1.1),
    )
    del box

    # Deterministic horizontal jitter: no RNG in the documentation build.
    offsets = (-0.14, -0.10, -0.06, -0.02, 0.02, 0.06, 0.10, 0.14,
               -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.0)
    for position, scale in zip(positions, scales):
        values = r3_diffs[scale]
        ax2.scatter(
            [position + offset for offset in offsets],
            values,
            s=22,
            color=QPSO,
            alpha=0.55,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )
        mean = statistics.mean(values)
        ax2.scatter(
            [position],
            [mean],
            marker="D",
            s=42,
            color=PSO,
            edgecolors="white",
            linewidths=0.5,
            zorder=5,
        )

    ax2.axhline(0, color=INK, linewidth=0.9)
    ax2.set_xticks(positions)
    ax2.set_xticklabels(["10 customers", "20 customers", "30 customers"])
    ax2.set_ylabel("QPSO − PSO best objective\n(negative = QPSO better)")
    ax2.set_title(
        "(b) R3: 15 paired runs per scale\nQ/T/P  3/10/2 · 3/7/5 · 8/5/2",
        fontsize=10.5,
    )
    ax2.set_ylim(-4000, 3100)

    fig.text(
        0.5,
        -0.035,
        "Canonical QPSO vs matched PSO · 20 particles · 100 evaluations · shared initial population, decoder, repair, and evaluator. "
        "Low-budget directional evidence; no statistical-significance claim.",
        ha="center",
        va="top",
        fontsize=7.9,
        color=MUTED,
    )
    fig.tight_layout()
    _save(fig, "qpso_vs_pso.png")


def qpso_vs_alns() -> None:
    data = _read_json("artifacts/step9_research/qpso_vs_alns_5job.json")
    table = data["comparison_table"]
    seeds = [int(row["seed"]) for row in table]
    assert seeds == [1, 2, 3]
    qpso_best = [float(row["qpso_best_feasible"]) for row in table]
    alns_best = [float(row["alns_best_feasible"]) for row in table]
    qpso_wall = [float(row["qpso_wall_s"]) for row in table]
    alns_wall = [float(row["alns_wall_s"]) for row in table]
    assert qpso_best == alns_best == [1575.0, 1575.0, 1575.0]
    assert round(statistics.mean(qpso_wall), 3) == 3.355
    assert round(statistics.mean(alns_wall), 3) == 0.160

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.25))
    width = 0.34
    x = list(range(len(seeds)))

    ax1.bar(
        [value - width / 2 for value in x],
        qpso_best,
        width=width,
        color=QPSO,
        label="QPSO",
    )
    ax1.bar(
        [value + width / 2 for value in x],
        alns_best,
        width=width,
        color=ALNS,
        label="ALNS",
    )
    ax1.axhline(
        1575,
        color=MILP,
        linestyle="--",
        linewidth=1.2,
        label="certified MILP optimum 1575.0",
    )
    for position, value in zip(x, qpso_best):
        ax1.text(position - width / 2, value + 0.55, f"{value:.0f}", ha="center", fontsize=8)
    for position, value in zip(x, alns_best):
        ax1.text(position + width / 2, value + 0.55, f"{value:.0f}", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"seed {seed}" for seed in seeds])
    ax1.set_ylim(1560, 1584)
    ax1.set_ylabel("Best feasible objective")
    ax1.set_title("(a) Quality: both hit the reference")
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)

    ax2.bar(
        [value - width / 2 for value in x],
        qpso_wall,
        width=width,
        color=QPSO,
        label="QPSO",
    )
    ax2.bar(
        [value + width / 2 for value in x],
        alns_wall,
        width=width,
        color=ALNS,
        label="ALNS",
    )
    for position, value in zip(x, qpso_wall):
        ax2.text(position - width / 2, value + 0.10, f"{value:.2f}s", ha="center", fontsize=8)
    for position, value in zip(x, alns_wall):
        ax2.text(position + width / 2, value + 0.10, f"{value:.3f}s", ha="center", fontsize=7.7)
    ax2.axhline(
        statistics.mean(qpso_wall),
        color=QPSO,
        linestyle="--",
        linewidth=1.0,
    )
    ax2.axhline(
        statistics.mean(alns_wall),
        color=ALNS,
        linestyle="--",
        linewidth=1.0,
    )
    ax2.text(
        2.42,
        5.55,
        f"mean: {statistics.mean(qpso_wall):.3f}s vs {statistics.mean(alns_wall):.3f}s\n"
        f"{statistics.mean(qpso_wall) / statistics.mean(alns_wall):.1f}× wall-clock difference",
        ha="right",
        va="top",
        fontsize=8,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID, alpha=0.95),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"seed {seed}" for seed in seeds])
    ax2.set_ylim(0, 5.8)
    ax2.set_ylabel("Wall-clock time (s)")
    ax2.set_title("(b) Runtime: decoder/repair overhead is visible")
    ax2.legend(loc="upper left", frameon=False, fontsize=8)

    fig.text(
        0.5,
        -0.035,
        "5-job fixture · 2,000 evaluations per run · 3 seeds · same RouteEvaluator. "
        "Quality ties do not imply general QPSO–ALNS equivalence; wall time is implementation-specific.",
        ha="center",
        va="top",
        fontsize=7.9,
        color=MUTED,
    )
    fig.tight_layout()
    _save(fig, "qpso_vs_alns_5job.png")


def evaluation_scaling() -> None:
    rows = _read_csv("artifacts/step8_research/evaluation_scaling/evaluation_scaling.csv")
    customers = [int(row["customers"]) for row in rows]
    seconds = [float(row["evaluation_seconds_mean"]) for row in rows]
    feasible = [float(row["feasible_rate"]) for row in rows]
    hours = [float(row["estimated_20_particles_x_100_evaluations_hours"]) for row in rows]
    assert customers == [5, 10, 20, 40]
    assert [round(value, 4) for value in seconds] == [0.0772, 0.5442, 2.1616, 5.1150]
    assert feasible == [1.0, 1.0, 0.0, 0.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.25))

    colors = [ALNS if value == 1.0 else "#c53030" for value in feasible]
    ax1.plot(customers, seconds, color=QPSO, linewidth=1.6, zorder=2)
    for x, y, color, is_feasible in zip(customers, seconds, colors, feasible):
        ax1.scatter(
            [x],
            [y],
            s=64,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax1.annotate(
            f"{y:.3f}s",
            (x, y),
            textcoords="offset points",
            xytext=(10, 9) if x == customers[0] else (0, 9),
            ha="left" if x == customers[0] else "center",
            fontsize=8,
            color=MUTED,
        )
    ax1.set_xticks(customers)
    ax1.set_xticklabels([str(value) for value in customers])
    ax1.set_xlabel("Customers")
    ax1.set_yscale("log")
    ax1.set_ylabel("Seconds per candidate evaluation (log)")
    ax1.set_title("(a) Evaluation cost grows quickly")
    ax1.text(
        0.03,
        0.96,
        "filled marker: probe feasible\nred: probe infeasible after bounded repair",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=MUTED,
    )

    bars = ax2.bar(
        [str(value) for value in customers],
        hours,
        color=colors,
        width=0.55,
    )
    for bar, value in zip(bars, hours):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.06,
            f"{value:.2f}h",
            ha="center",
            fontsize=8.2,
            color=MUTED,
        )
    ax2.set_xlabel("Customers")
    ax2.set_ylabel("Projected hours")
    ax2.set_title("(b) 20 particles × 100 evaluations")
    ax2.set_ylim(0, 3.35)
    ax2.text(
        0.03,
        0.96,
        "probe feasible at 5/10 customers\nprobe infeasible at 20/40",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID, alpha=0.95),
    )

    fig.text(
        0.5,
        -0.035,
        "Single deterministic candidate per size · 3 repeats · decode + bounded repair + RouteEvaluator. "
        "The feasibility flags are probe results, not solver feasible rates.",
        ha="center",
        va="top",
        fontsize=7.9,
        color=MUTED,
    )
    fig.tight_layout()
    _save(fig, "evaluation_scaling.png")


def main() -> None:
    workflow()
    qpso_vs_pso()
    qpso_vs_alns()
    evaluation_scaling()


if __name__ == "__main__":
    main()
