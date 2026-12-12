"""Compare the bots' decisions on the saved experiment scenarios.

A bot that steps to a different cell has not necessarily made a different
decision. Grid ships contain many routes of identical length, and a heap and a
BFS queue break those ties in different orders, so two policies can disagree
about which cell to enter while both routes score exactly the same. Every
comparison here is therefore split into ties and genuine disagreements, where
"genuine" means the two chosen routes have different costs under Bot 4's own
objective.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fire_ship.bots import (
    _estimated_burn_probability,
    choose_dynamic_step,
    risk_aware_path,
)
from fire_ship.core import (
    Scenario,
    advance_fire,
    multi_source_distances,
    shortest_path,
)
from fire_ship.experiment import build_scenarios

RISK_WEIGHT = 8.0
COST_TOLERANCE = 1e-9

SUMMARY_FIELDS = (
    "q",
    "trials",
    "bot2_bot3_first_move_differences",
    "bot2_bot4_first_move_differences",
    "bot2_bot4_first_move_ties",
    "bot2_bot4_first_move_genuine",
    "bot3_bot4_first_move_differences",
    "bot2_bot3_trajectory_divergences",
    "bot2_bot4_trajectory_divergences",
    "bot2_bot4_trajectory_ties",
    "bot2_bot4_trajectory_genuine",
    "bot4_longer_initial_paths",
    "bot4_success_bot2_failure",
    "bot2_success_bot4_failure",
    "bot4_vs_bot2_mcnemar_p",
    "bot4_success_bot3_failure",
    "bot3_success_bot4_failure",
    "bot4_vs_bot3_mcnemar_p",
)

EXAMPLE_FIELDS = (
    "q",
    "trial",
    "bot_start",
    "button",
    "initial_fire",
    "bot2_first_move",
    "bot4_first_move",
    "bot2_initial_path_length",
    "bot4_initial_path_length",
    "bot2_risk_weighted_cost",
    "bot4_risk_weighted_cost",
    "bot2_success",
    "bot4_success",
)


def load_results(
    results_path: Path,
) -> tuple[int, int, dict[tuple[float, int, int], bool], list[float], int]:
    outcomes: dict[tuple[float, int, int], bool] = {}
    q_values: list[float] = []
    seen_q_values: set[float] = set()
    seed = 0
    dimension = 0
    trial_count = 0

    with results_path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            seed = int(row["seed"])
            dimension = int(row["dimension"])
            q = float(row["q"])
            trial = int(row["trial"])
            bot = int(row["bot"])
            outcomes[(q, trial, bot)] = bool(int(row["success"]))
            if q not in seen_q_values:
                q_values.append(q)
                seen_q_values.add(q)
            trial_count = max(trial_count, trial + 1)

    return seed, dimension, outcomes, q_values, trial_count


def risk_weighted_cost(path, fire_distances, q: float) -> float:
    """Score a route the way Bot 4 scores it while planning."""
    total = 0.0
    for arrival_time, cell in enumerate(path[1:], start=1):
        probability = _estimated_burn_probability(
            fire_distances[cell],
            arrival_time,
            q,
        )
        total += 1.0 + RISK_WEIGHT * probability / (1.05 - probability)
    return total


def exact_mcnemar_p(first_only: int, second_only: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes."""
    discordant = first_only + second_only
    if discordant == 0:
        return 1.0
    smaller = min(first_only, second_only)
    lower_tail = sum(
        math.comb(discordant, count)
        for count in range(smaller + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * lower_tail)


def planned_route(bot: int, scenario: Scenario, position, burning, q: float):
    if bot == 2:
        return shortest_path(
            scenario.ship,
            position,
            scenario.button,
            blocked=burning,
        )
    if bot == 3:
        step = choose_dynamic_step(
            3,
            scenario.ship,
            position,
            scenario.button,
            burning,
        )
        return None if step is None else [position, step]
    return risk_aware_path(
        scenario.ship,
        position,
        scenario.button,
        burning,
        q,
    )


def compare_at_state(
    scenario: Scenario,
    position,
    burning,
    q: float,
    first_bot: int,
    second_bot: int,
) -> tuple[object, object, bool]:
    """Return both policies' next cells and whether the routes differ in cost."""
    first_route = planned_route(first_bot, scenario, position, burning, q)
    second_route = planned_route(second_bot, scenario, position, burning, q)
    first_move = (
        first_route[1] if first_route and len(first_route) > 1 else None
    )
    second_move = (
        second_route[1] if second_route and len(second_route) > 1 else None
    )
    if first_move == second_move or first_move is None or second_move is None:
        return first_move, second_move, False

    # Bot 3 only exposes one step, so its full route is not comparable by cost.
    if 3 in {first_bot, second_bot}:
        return first_move, second_move, True

    fire_distances = multi_source_distances(scenario.ship, burning)
    first_cost = risk_weighted_cost(first_route, fire_distances, q)
    second_cost = risk_weighted_cost(second_route, fire_distances, q)
    return first_move, second_move, abs(first_cost - second_cost) > COST_TOLERANCE


def trajectory_divergence(
    scenario: Scenario,
    q: float,
    fire_seed: int,
    first_bot: int,
    second_bot: int,
) -> tuple[bool, bool]:
    """Walk one policy forward and report the first disagreement, if any.

    Returns whether the policies ever disagreed and whether that first
    disagreement was a genuine difference rather than a tie.
    """
    position = scenario.bot
    burning = {scenario.fire}
    fire_rng = random.Random(fire_seed)

    for _ in range(4 * len(scenario.ship.open_cells)):
        first_move, second_move, genuine = compare_at_state(
            scenario,
            position,
            burning,
            q,
            first_bot,
            second_bot,
        )
        if first_move != second_move:
            return True, genuine
        if first_move is None:
            return False, False

        position = first_move
        if position in burning or position == scenario.button:
            return False, False
        burning = advance_fire(scenario.ship, burning, q, fire_rng)
        if position in burning:
            return False, False

    return False, False


_worker_scenarios: list[Scenario] = []


def _load_worker_scenarios(scenarios: list[Scenario]) -> None:
    global _worker_scenarios
    _worker_scenarios = scenarios


def _measure_trial(task):
    seed, q_index, q, trial = task
    scenario = _worker_scenarios[trial]
    burning = {scenario.fire}
    fire_distances = multi_source_distances(scenario.ship, burning)
    fire_seed = seed + 10_000_019 * trial + 100_003 * q_index

    bot_two_route = planned_route(2, scenario, scenario.bot, burning, q)
    bot_four_route = planned_route(4, scenario, scenario.bot, burning, q)
    bot_three_move = choose_dynamic_step(
        3,
        scenario.ship,
        scenario.bot,
        scenario.button,
        burning,
    )
    bot_two_move = (
        bot_two_route[1] if bot_two_route and len(bot_two_route) > 1 else None
    )
    bot_four_move = (
        bot_four_route[1] if bot_four_route and len(bot_four_route) > 1 else None
    )

    two_vs_four_genuine = False
    if bot_two_move != bot_four_move and bot_two_route and bot_four_route:
        two_vs_four_genuine = (
            abs(
                risk_weighted_cost(bot_two_route, fire_distances, q)
                - risk_weighted_cost(bot_four_route, fire_distances, q)
            )
            > COST_TOLERANCE
        )

    two_three_diverged, _ = trajectory_divergence(scenario, q, fire_seed, 2, 3)
    two_four_diverged, two_four_div_genuine = trajectory_divergence(
        scenario,
        q,
        fire_seed,
        2,
        4,
    )

    return {
        "q": q,
        "trial": trial,
        "bot2_move": bot_two_move,
        "bot3_move": bot_three_move,
        "bot4_move": bot_four_move,
        "bot2_length": len(bot_two_route) - 1 if bot_two_route else None,
        "bot4_length": len(bot_four_route) - 1 if bot_four_route else None,
        "bot2_cost": (
            round(risk_weighted_cost(bot_two_route, fire_distances, q), 2)
            if bot_two_route
            else None
        ),
        "bot4_cost": (
            round(risk_weighted_cost(bot_four_route, fire_distances, q), 2)
            if bot_four_route
            else None
        ),
        "two_vs_four_genuine": two_vs_four_genuine,
        "two_three_diverged": two_three_diverged,
        "two_four_diverged": two_four_diverged,
        "two_four_div_genuine": two_four_div_genuine,
        "bot_start": scenario.bot,
        "button": scenario.button,
        "initial_fire": scenario.fire,
    }


def plot_decision_differences(summaries, output_path: Path) -> Path:
    import matplotlib.pyplot as plt

    q_values = [row["q"] for row in summaries]

    def percent(key):
        return [
            100.0 * row[key] / row["trials"] for row in summaries
        ]

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.plot(
        q_values,
        percent("bot2_bot4_trajectory_divergences"),
        marker="o",
        color="#cbd5e1",
        linestyle="--",
        label="Bot 2 vs. Bot 4, any differing step (incl. ties)",
    )
    axis.plot(
        q_values,
        percent("bot2_bot4_trajectory_genuine"),
        marker="o",
        color="#dc2626",
        label="Bot 2 vs. Bot 4, genuinely different route",
    )
    axis.plot(
        q_values,
        percent("bot2_bot4_first_move_genuine"),
        marker="s",
        color="#2563eb",
        label="Bot 2 vs. Bot 4, genuinely different first move",
    )
    axis.plot(
        q_values,
        percent("bot4_longer_initial_paths"),
        marker="^",
        color="#f59e0b",
        label="Bot 4 accepts a longer route than Bot 2",
    )
    axis.set(
        title="Meaningful Decision Differences vs. Tie-Breaking",
        xlabel="Flammability q",
        ylabel="Trials (%)",
        xlim=(-0.02, 1.02),
        ylim=(-2, 70),
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def analyze(
    results_path: Path,
    output_directory: Path,
    workers: int = 1,
) -> tuple[Path, Path, Path]:
    seed, dimension, outcomes, q_values, trial_count = load_results(results_path)
    output_directory.mkdir(parents=True, exist_ok=True)

    # The experiment reused the same scenario bank for every q value.
    print(f"Building {trial_count} ships ...")
    scenarios = build_scenarios(dimension, trial_count, seed)

    tasks = [
        (seed, q_index, q, trial)
        for q_index, q in enumerate(q_values)
        for trial in range(trial_count)
    ]

    measurements: list[dict] = []
    if workers == 1:
        _worker_scenarios.clear()
        _worker_scenarios.extend(scenarios)
        for index, task in enumerate(tasks, start=1):
            measurements.append(_measure_trial(task))
            if index % 200 == 0:
                print(f"Compared {index}/{len(tasks)} trials")
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_load_worker_scenarios,
            initargs=(scenarios,),
        ) as pool:
            for index, record in enumerate(
                pool.map(_measure_trial, tasks, chunksize=8),
                start=1,
            ):
                measurements.append(record)
                if index % 500 == 0:
                    print(f"Compared {index}/{len(tasks)} trials")

    grouped: dict[float, list[dict]] = defaultdict(list)
    for record in measurements:
        grouped[record["q"]].append(record)

    summaries = []
    examples = []
    for q in q_values:
        counts: dict[str, int] = defaultdict(int)
        for record in sorted(grouped[q], key=lambda item: item["trial"]):
            trial = record["trial"]
            two_move = record["bot2_move"]
            four_move = record["bot4_move"]

            counts["bot2_bot3"] += record["bot3_move"] != two_move
            counts["bot3_bot4"] += record["bot3_move"] != four_move
            if two_move != four_move:
                counts["bot2_bot4"] += 1
                if record["two_vs_four_genuine"]:
                    counts["bot2_bot4_genuine"] += 1
                else:
                    counts["bot2_bot4_tie"] += 1
            if (
                record["bot2_length"] is not None
                and record["bot4_length"] is not None
                and record["bot4_length"] > record["bot2_length"]
            ):
                counts["bot4_longer"] += 1

            counts["bot2_bot3_trajectory"] += record["two_three_diverged"]
            if record["two_four_diverged"]:
                counts["bot2_bot4_trajectory"] += 1
                if record["two_four_div_genuine"]:
                    counts["bot2_bot4_trajectory_genuine"] += 1
                else:
                    counts["bot2_bot4_trajectory_tie"] += 1

            two_success = outcomes[(q, trial, 2)]
            three_success = outcomes[(q, trial, 3)]
            four_success = outcomes[(q, trial, 4)]
            counts["bot4_only_success"] += four_success and not two_success
            counts["bot2_only_success"] += two_success and not four_success
            counts["bot4_only_success_vs_bot3"] += (
                four_success and not three_success
            )
            counts["bot3_only_success"] += three_success and not four_success

            if two_success != four_success:
                examples.append(
                    {
                        "q": q,
                        "trial": trial,
                        "bot_start": record["bot_start"],
                        "button": record["button"],
                        "initial_fire": record["initial_fire"],
                        "bot2_first_move": two_move,
                        "bot4_first_move": four_move,
                        "bot2_initial_path_length": record["bot2_length"],
                        "bot4_initial_path_length": record["bot4_length"],
                        "bot2_risk_weighted_cost": record["bot2_cost"],
                        "bot4_risk_weighted_cost": record["bot4_cost"],
                        "bot2_success": int(two_success),
                        "bot4_success": int(four_success),
                    }
                )

        summaries.append(
            {
                "q": q,
                "trials": trial_count,
                "bot2_bot3_first_move_differences": counts["bot2_bot3"],
                "bot2_bot4_first_move_differences": counts["bot2_bot4"],
                "bot2_bot4_first_move_ties": counts["bot2_bot4_tie"],
                "bot2_bot4_first_move_genuine": counts["bot2_bot4_genuine"],
                "bot3_bot4_first_move_differences": counts["bot3_bot4"],
                "bot2_bot3_trajectory_divergences": counts["bot2_bot3_trajectory"],
                "bot2_bot4_trajectory_divergences": counts["bot2_bot4_trajectory"],
                "bot2_bot4_trajectory_ties": counts["bot2_bot4_trajectory_tie"],
                "bot2_bot4_trajectory_genuine": counts[
                    "bot2_bot4_trajectory_genuine"
                ],
                "bot4_longer_initial_paths": counts["bot4_longer"],
                "bot4_success_bot2_failure": counts["bot4_only_success"],
                "bot2_success_bot4_failure": counts["bot2_only_success"],
                "bot4_vs_bot2_mcnemar_p": exact_mcnemar_p(
                    counts["bot4_only_success"],
                    counts["bot2_only_success"],
                ),
                "bot4_success_bot3_failure": counts[
                    "bot4_only_success_vs_bot3"
                ],
                "bot3_success_bot4_failure": counts["bot3_only_success"],
                "bot4_vs_bot3_mcnemar_p": exact_mcnemar_p(
                    counts["bot4_only_success_vs_bot3"],
                    counts["bot3_only_success"],
                ),
            }
        )

    summary_path = output_directory / "decision_differences.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)

    examples_path = output_directory / "diagnostic_examples.csv"
    with examples_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=EXAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(examples)

    graph_path = plot_decision_differences(
        summaries,
        output_directory / "decision_differences.png",
    )
    return summary_path, examples_path, graph_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/results.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    summary_path, examples_path, graph_path = analyze(
        args.results,
        args.output,
        args.workers,
    )
    print(f"Decision summary: {summary_path}")
    print(f"Diagnostic examples: {examples_path}")
    print(f"Decision graph: {graph_path}")


if __name__ == "__main__":
    main()
