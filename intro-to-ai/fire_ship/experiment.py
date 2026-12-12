"""Reproducible experiment runner, CSV summaries, and plotting."""

from __future__ import annotations

import csv
import random
import statistics
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .core import (
    Scenario,
    generate_ship,
    guaranteed_win_path,
    run_simulation,
    sample_scenario,
)

ResultValue = int | float | str
ResultRow = dict[str, ResultValue]
SummaryRow = dict[str, int | float]

RESULT_FIELDS = (
    "seed",
    "dimension",
    "q",
    "trial",
    "bot",
    "success",
    "steps",
    "outcome",
    "cells_burned",
    "open_cells",
    "initial_dead_ends",
    "final_dead_ends",
    "runtime_ms",
    "resolved_by_proof",
)

SUMMARY_FIELDS = (
    "q",
    "bot",
    "trials",
    "successes",
    "success_rate",
    "ci95_low",
    "ci95_high",
    "average_steps",
    "average_success_steps",
    "average_runtime_ms",
)

WINNABLE_FIELDS = (
    "trials",
    "winnable",
    "winnable_rate",
    "ci95_low",
    "ci95_high",
)


def build_scenarios(
    dimension: int,
    trials: int,
    seed: int,
) -> list[Scenario]:
    """Build the scenario bank shared by every q value and every bot."""
    scenarios = []
    for trial in range(trials):
        scenario_rng = random.Random(seed + 1_000_003 * trial)
        ship = generate_ship(dimension, scenario_rng)
        scenarios.append(sample_scenario(ship, scenario_rng))
    return scenarios


_worker_scenarios: list[Scenario] = []


def _load_worker_scenarios(scenarios: list[Scenario]) -> None:
    """Give each worker the scenario bank built by the parent process."""
    global _worker_scenarios
    _worker_scenarios = scenarios


def _simulate_one_trial(task: tuple[int, int, int, float, int, bool]):
    seed, dimension, q_index, q, trial, prove = task
    scenario = _worker_scenarios[trial]
    # All four bots receive the same fire seed for this scenario and q. Fire
    # does not depend on the bot, so this gives them the same random spread
    # while they are still alive.
    fire_seed = seed + 10_000_019 * trial + 100_003 * q_index

    rows = []
    for bot in range(1, 5):
        started = time.perf_counter()
        result = run_simulation(
            scenario,
            bot,
            q,
            fire_seed=fire_seed,
            prove_decided_runs=prove,
        )
        runtime_ms = (time.perf_counter() - started) * 1_000.0
        rows.append(
            {
                "seed": seed,
                "dimension": dimension,
                "q": q,
                "trial": trial,
                "bot": bot,
                "success": int(result.success),
                "steps": result.steps,
                "outcome": result.outcome,
                "cells_burned": result.cells_burned,
                "open_cells": len(scenario.ship.open_cells),
                "initial_dead_ends": scenario.ship.initial_dead_ends,
                "final_dead_ends": scenario.ship.final_dead_ends,
                "runtime_ms": round(runtime_ms, 4),
                "resolved_by_proof": int(result.resolved_by_proof),
            }
        )
    return rows


def run_experiment(
    dimension: int,
    trials: int,
    q_values: list[float],
    seed: int,
    output_directory: str | Path,
    workers: int = 1,
    prove_decided_runs: bool = False,
) -> tuple[Path, Path]:
    """Run all bots on matched scenarios and save raw and summary CSV files."""
    if trials < 1:
        raise ValueError("trials must be positive")
    if not q_values or any(not 0.0 <= q <= 1.0 for q in q_values):
        raise ValueError("every q value must be between 0 and 1")
    if workers < 1:
        raise ValueError("workers must be positive")

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    raw_path = output_path / "results.csv"
    summary_path = output_path / "summary.csv"

    print(f"Building {trials} ships ...")
    scenarios = build_scenarios(dimension, trials, seed)

    tasks = [
        (seed, dimension, q_index, q, trial, prove_decided_runs)
        for q_index, q in enumerate(q_values)
        for trial in range(trials)
    ]
    total_runs = len(tasks) * 4
    rows: list[ResultRow] = []
    completed_runs = 0
    last_reported_percent = -10
    started_at = time.perf_counter()

    def report(force: bool = False) -> None:
        nonlocal last_reported_percent
        percent = int(100 * completed_runs / total_runs)
        if force or percent >= last_reported_percent + 5:
            elapsed = time.perf_counter() - started_at
            rate = completed_runs / elapsed if elapsed else 0.0
            remaining = (total_runs - completed_runs) / rate if rate else 0.0
            print(
                f"Completed {completed_runs}/{total_runs} runs ({percent}%) "
                f"- {remaining / 60:.1f} min left"
            )
            last_reported_percent = percent

    if workers == 1:
        _worker_scenarios.clear()
        _worker_scenarios.extend(scenarios)
        for task in tasks:
            rows.extend(_simulate_one_trial(task))
            completed_runs += 4
            report()
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_load_worker_scenarios,
            initargs=(scenarios,),
        ) as pool:
            for trial_rows in pool.map(
                _simulate_one_trial,
                tasks,
                chunksize=8,
            ):
                rows.extend(trial_rows)
                completed_runs += 4
                report()

    report(force=True)
    q_order = {q: index for index, q in enumerate(q_values)}
    rows.sort(
        key=lambda row: (
            q_order[float(row["q"])],
            int(row["trial"]),
            int(row["bot"]),
        )
    )

    with raw_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = summarize(rows)
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    write_winnable_summary(scenarios, output_path / "winnable.csv")
    return raw_path, summary_path


def wilson_interval(successes: int, trial_count: int) -> tuple[float, float]:
    """Return a 95% Wilson interval, which stays informative at 0% and 100%."""
    rate = successes / trial_count
    z_score = 1.96
    z_squared = z_score**2
    denominator = 1.0 + z_squared / trial_count
    center = (rate + z_squared / (2.0 * trial_count)) / denominator
    margin = (
        z_score
        / denominator
        * (
            rate * (1.0 - rate) / trial_count
            + z_squared / (4.0 * trial_count**2)
        )
        ** 0.5
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def write_winnable_summary(
    scenarios: list[Scenario],
    output_path: str | Path,
) -> Path:
    """Record how many configurations are winnable before any fire is sampled.

    The guarantee assumes the fastest possible spread, so this fraction does
    not depend on q. It is a guaranteed-win baseline for q below 1 and becomes
    the exact winnable fraction when q equals 1.
    """
    flags = [
        guaranteed_win_path(
            scenario.ship,
            scenario.bot,
            scenario.button,
            scenario.fire,
        )
        is not None
        for scenario in scenarios
    ]
    winnable = sum(flags)
    low, high = wilson_interval(winnable, len(scenarios))
    destination = Path(output_path)

    # Per-trial flags let the failure analysis separate losses that some route
    # could have prevented from losses no strategy could.
    by_trial = destination.parent / "winnable_by_trial.csv"
    with by_trial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("trial", "winnable"))
        writer.writerows((trial, int(flag)) for trial, flag in enumerate(flags))
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=WINNABLE_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "trials": len(scenarios),
                "winnable": winnable,
                "winnable_rate": round(winnable / len(scenarios), 6),
                "ci95_low": round(low, 6),
                "ci95_high": round(high, 6),
            }
        )
    return destination


def summarize(
    rows: list[ResultRow],
) -> list[SummaryRow]:
    """Aggregate result rows by q and bot, including a 95% Wilson interval."""
    grouped: dict[tuple[float, int], list[ResultRow]] = defaultdict(list)
    for row in rows:
        grouped[(float(row["q"]), int(row["bot"]))].append(row)

    summaries: list[SummaryRow] = []
    for (q, bot), group in sorted(grouped.items()):
        trial_count = len(group)
        successes = sum(int(row["success"]) for row in group)
        success_rate = successes / trial_count
        low, high = wilson_interval(successes, trial_count)
        successful_steps = [
            int(row["steps"]) for row in group if int(row["success"])
        ]
        summaries.append(
            {
                "q": q,
                "bot": bot,
                "trials": trial_count,
                "successes": successes,
                "success_rate": round(success_rate, 6),
                "ci95_low": round(low, 6),
                "ci95_high": round(high, 6),
                "average_steps": round(
                    statistics.fmean(int(row["steps"]) for row in group),
                    4,
                ),
                "average_success_steps": round(
                    statistics.fmean(successful_steps), 4
                )
                if successful_steps
                else 0.0,
                "average_runtime_ms": round(
                    statistics.fmean(float(row["runtime_ms"]) for row in group),
                    4,
                ),
            }
        )
    return summaries


def plot_summary(
    summary_path: str | Path,
    output_path: str | Path,
    winnable_path: str | Path | None = None,
) -> Path:
    """Plot success frequency against q for all four bots."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "Plotting requires matplotlib; run 'python -m pip install matplotlib'."
        ) from error

    series: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    with Path(summary_path).open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            series[int(row["bot"])].append(
                (
                    float(row["q"]),
                    float(row["success_rate"]),
                    float(row["ci95_low"]),
                    float(row["ci95_high"]),
                )
            )

    figure, axis = plt.subplots(figsize=(9, 5.5))
    colors = ("#64748b", "#2563eb", "#f59e0b", "#dc2626")
    for bot, color in zip(range(1, 5), colors):
        values = sorted(series[bot])
        q_values = [value[0] for value in values]
        rates = [value[1] for value in values]
        lower_errors = [rate - value[2] for rate, value in zip(rates, values)]
        upper_errors = [value[3] - rate for rate, value in zip(rates, values)]
        axis.errorbar(
            q_values,
            rates,
            yerr=[lower_errors, upper_errors],
            marker="o",
            markersize=4,
            linewidth=2,
            capsize=2,
            label=f"Bot {bot}",
            color=color,
        )

    if winnable_path is not None and Path(winnable_path).exists():
        with Path(winnable_path).open(encoding="utf-8") as file:
            winnable = next(csv.DictReader(file))
        rate = float(winnable["winnable_rate"])
        axis.axhline(
            rate,
            linestyle="--",
            linewidth=1.4,
            color="#16a34a",
            label=f"Winnable with certainty ({rate:.0%})",
        )

    axis.set(
        title="Bot Success Frequency vs. Ship Flammability",
        xlabel="Flammability q",
        ylabel="Successful trials / total trials",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return destination
