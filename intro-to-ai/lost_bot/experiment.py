"""Matched trials of the baseline locators against the expected-cost locators."""

from __future__ import annotations

import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fire_ship.core import generate_ship
from lost_bot.policies import (
    EpisodeResult,
    run_baseline_a,
    run_baseline_b,
    run_expected_a,
    run_expected_b,
)
from lost_bot.search import ShipMap

# k = 0 checks only the current cell. Past k = 8 the square is a large fraction
# of a 40 by 40 ship and a ping stops meaning much. Alpha is in 1/cells:
# the ping probability falls by 1/e every 1/alpha cells of euclidean distance.
PAID_RADII = (0, 1, 2, 3, 4, 6, 8, 12)
PAID_ALPHAS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0)


@dataclass(frozen=True)
class Scenario:
    ship_map: ShipMap
    start: int
    lost: int
    trial: int


def make_scenarios(dimension: int, trials: int, seed: int) -> list[Scenario]:
    scenarios = []
    for trial in range(trials):
        rng = random.Random(seed + trial)
        ship = generate_ship(dimension, rng)
        ship_map = ShipMap(ship)
        start, lost = rng.sample(range(len(ship_map.cells)), 2)
        scenarios.append(Scenario(ship_map, start, lost, trial))
    return scenarios


def _mean_ci(values: list[float]) -> tuple[float, float, float]:
    array = np.array(values, dtype=np.float64)
    mean = float(array.mean())
    if len(array) < 2:
        return mean, mean, mean
    half = 1.96 * float(array.std(ddof=1) / np.sqrt(len(array)))
    return mean, mean - half, mean + half


def run_sweep(
    scenarios: list[Scenario],
    move_cost: float,
    radii: tuple[int, ...] = PAID_RADII,
    alphas: tuple[float, ...] = PAID_ALPHAS,
) -> list[dict]:
    rows: list[dict] = []
    jobs = [("A", "baseline", radius, "") for radius in radii]
    jobs += [("A", "expected", radius, "") for radius in radii]
    jobs += [("B", "baseline", "", alpha) for alpha in alphas]
    jobs += [("B", "expected", "", alpha) for alpha in alphas]

    for kind, policy, radius, alpha in jobs:
        started = time.perf_counter()
        failures = 0
        for scenario in scenarios:
            result = _run_one(
                scenario, kind, policy, radius, alpha, move_cost
            )
            if not result.found:
                failures += 1
            rows.append(
                {
                    "kind": kind,
                    "policy": policy,
                    "k": radius,
                    "alpha": alpha,
                    "move_cost": move_cost,
                    "trial": scenario.trial,
                    "cost": result.cost,
                    "moves": result.moves,
                    "detects": result.detects,
                    "found": int(result.found),
                }
            )
        elapsed = time.perf_counter() - started
        label = f"k={radius}" if kind == "A" else f"alpha={alpha}"
        print(
            f"{kind} {policy} {label} move_cost={move_cost}: "
            f"{elapsed:.1f}s, failures={failures}",
            flush=True,
        )
    return rows


def _run_one(
    scenario: Scenario,
    kind: str,
    policy: str,
    radius,
    alpha,
    move_cost: float,
) -> EpisodeResult:
    # Separate streams so a policy's tie break cannot eat the detector's draws.
    policy_rng = random.Random(10_000 + scenario.trial)
    detect_rng = random.Random(20_000 + scenario.trial)
    if kind == "A" and policy == "baseline":
        return run_baseline_a(
            scenario.ship_map,
            scenario.start,
            scenario.lost,
            int(radius),
            move_cost,
            policy_rng,
        )
    if kind == "A" and policy == "expected":
        return run_expected_a(
            scenario.ship_map,
            scenario.start,
            scenario.lost,
            int(radius),
            move_cost,
            policy_rng,
        )
    if kind == "B" and policy == "baseline":
        return run_baseline_b(
            scenario.ship_map,
            scenario.start,
            scenario.lost,
            float(alpha),
            move_cost,
            policy_rng,
            detect_rng,
        )
    if kind == "B" and policy == "expected":
        return run_expected_b(
            scenario.ship_map,
            scenario.start,
            scenario.lost,
            float(alpha),
            move_cost,
            detect_rng,
            policy_rng,
        )
    raise ValueError(f"unknown policy {kind} {policy}")


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["kind"], row["policy"], row["k"], row["alpha"], row["move_cost"])
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        kind, policy, radius, alpha, move_cost = key
        costs = [float(row["cost"]) for row in group]
        mean, low, high = _mean_ci(costs)
        summary.append(
            {
                "kind": kind,
                "policy": policy,
                "k": radius,
                "alpha": alpha,
                "move_cost": move_cost,
                "trials": len(group),
                "found": sum(int(row["found"]) for row in group),
                "mean_cost": round(mean, 4),
                "ci95_low": round(low, 4),
                "ci95_high": round(high, 4),
                "mean_moves": round(
                    float(np.mean([row["moves"] for row in group])), 4
                ),
                "mean_detects": round(
                    float(np.mean([row["detects"] for row in group])), 4
                ),
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(summary: list[dict], output: Path, move_cost: float) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    for policy, color, label in (
        ("baseline", "#4c78a8", "baseline"),
        ("expected", "#e45756", "ours"),
    ):
        points = [
            row
            for row in summary
            if row["kind"] == "A"
            and row["policy"] == policy
            and float(row["move_cost"]) == move_cost
        ]
        points.sort(key=lambda row: int(row["k"]))
        xs = [int(row["k"]) for row in points]
        ys = [float(row["mean_cost"]) for row in points]
        lows = [float(row["mean_cost"]) - float(row["ci95_low"]) for row in points]
        highs = [float(row["ci95_high"]) - float(row["mean_cost"]) for row in points]
        axes[0].errorbar(
            xs,
            ys,
            yerr=[lows, highs],
            marker="o",
            color=color,
            label=label,
            capsize=3,
        )
    axes[0].set_xlabel("detector radius k")
    axes[0].set_ylabel("mean discovery cost")
    axes[0].set_title("Type A")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for policy, color, label in (
        ("baseline", "#4c78a8", "baseline"),
        ("expected", "#e45756", "ours"),
    ):
        points = [
            row
            for row in summary
            if row["kind"] == "B"
            and row["policy"] == policy
            and float(row["move_cost"]) == move_cost
        ]
        points.sort(key=lambda row: float(row["alpha"]))
        xs = [float(row["alpha"]) for row in points]
        ys = [float(row["mean_cost"]) for row in points]
        lows = [float(row["mean_cost"]) - float(row["ci95_low"]) for row in points]
        highs = [float(row["ci95_high"]) - float(row["mean_cost"]) for row in points]
        axes[1].errorbar(
            xs,
            ys,
            yerr=[lows, highs],
            marker="o",
            color=color,
            label=label,
            capsize=3,
        )
    axes[1].set_xlabel("detector sharpness alpha")
    axes[1].set_ylabel("mean discovery cost")
    axes[1].set_title("Type B")
    axes[1].set_xscale("log")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(output, dpi=140)
    plt.close(figure)
