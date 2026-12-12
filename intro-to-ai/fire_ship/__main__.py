"""Command-line interface for running Project 1 experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import plot_summary, run_experiment


def _parse_q_values(value: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "q values must be comma-separated numbers"
        ) from error
    if not values or any(not 0.0 <= q <= 1.0 for q in values):
        raise argparse.ArgumentTypeError("every q value must be between 0 and 1")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rutgers CS 440 fire-ship simulator"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    experiment = subparsers.add_parser(
        "experiment",
        help="run matched trials for all four bots",
    )
    experiment.add_argument("--dimension", type=int, default=40)
    experiment.add_argument("--trials", type=int, default=100)
    experiment.add_argument(
        "--q-values",
        type=_parse_q_values,
        default=_parse_q_values("0,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.8,1"),
        help="comma-separated flammability values",
    )
    experiment.add_argument("--seed", type=int, default=440)
    experiment.add_argument("--output", type=Path, default=Path("results"))
    experiment.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes to run trials on; 1 keeps per-run timings comparable",
    )
    experiment.add_argument(
        "--prove-decided-runs",
        action="store_true",
        help="settle Bot 1 runs whose route already beats the worst-case fire",
    )
    experiment.add_argument(
        "--no-plot",
        action="store_true",
        help="skip creation of the PNG graph",
    )

    plot = subparsers.add_parser("plot", help="plot an existing summary CSV")
    plot.add_argument("summary", type=Path)
    plot.add_argument("--output", type=Path, default=Path("results/success_rates.png"))
    plot.add_argument("--winnable", type=Path, default=Path("results/winnable.csv"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "experiment":
        raw_path, summary_path = run_experiment(
            dimension=args.dimension,
            trials=args.trials,
            q_values=args.q_values,
            seed=args.seed,
            output_directory=args.output,
            workers=args.workers,
            prove_decided_runs=args.prove_decided_runs,
        )
        print(f"Raw results: {raw_path}")
        print(f"Summary: {summary_path}")
        if not args.no_plot:
            graph_path = plot_summary(
                summary_path,
                args.output / "success_rates.png",
                args.output / "winnable.csv",
            )
            print(f"Graph: {graph_path}")
        return

    graph_path = plot_summary(args.summary, args.output, args.winnable)
    print(f"Graph: {graph_path}")


if __name__ == "__main__":
    main()
