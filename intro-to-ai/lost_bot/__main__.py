"""Run the Project 2 sweeps and write the CSVs and graphs.

    python -m lost_bot --dimension 40 --trials 40 --seed 440 --output results_p2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from lost_bot.experiment import make_scenarios, plot_curves, run_sweep, summarize, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=40)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--output", type=Path, default=Path("results_p2"))
    args = parser.parse_args()

    started = time.perf_counter()
    print(
        f"Building {args.trials} ships of size {args.dimension}...",
        flush=True,
    )
    scenarios = make_scenarios(args.dimension, args.trials, args.seed)
    print(
        f"{len(scenarios[0].ship_map.cells)} open cells, "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )

    paid = run_sweep(scenarios, move_cost=1.0)
    free = run_sweep(scenarios, move_cost=0.0)
    paid_summary = summarize(paid)
    free_summary = summarize(free)
    write_csv(args.output / "paid_trials.csv", paid)
    write_csv(args.output / "free_trials.csv", free)
    write_csv(args.output / "paid_summary.csv", paid_summary)
    write_csv(args.output / "free_summary.csv", free_summary)
    plot_curves(paid_summary, args.output / "paid_costs.png", move_cost=1.0)
    plot_curves(free_summary, args.output / "free_costs.png", move_cost=0.0)
    print(f"Wrote {args.output} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
