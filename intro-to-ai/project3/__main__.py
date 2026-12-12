"""Generate Project 3 episodes and run the analysis.

    python -m project3 generate
    python -m project3 analyze
    python -m project3 all
"""

from __future__ import annotations

import argparse
from pathlib import Path

from project3.analyze import analyze
from project3.dataset import generate, load_dataset, save_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="CS 440 Project 3")
    sub = parser.add_subparsers(dest="command", required=True)

    generate_parser = sub.add_parser("generate")
    _add_generate_args(generate_parser)
    generate_parser.add_argument("--output", type=Path, default=Path("results_p3/dataset.npz"))

    analyze_parser = sub.add_parser("analyze")
    analyze_parser.add_argument("--data", type=Path, default=Path("results_p3/dataset.npz"))
    analyze_parser.add_argument("--output", type=Path, default=Path("results_p3"))
    analyze_parser.add_argument("--workers", type=int, default=8)
    analyze_parser.add_argument("--mlp-epochs", type=int, default=400)
    analyze_parser.add_argument("--mc-rollouts", type=int, default=12)
    analyze_parser.add_argument("--mc-states", type=int, default=18)

    all_parser = sub.add_parser("all")
    _add_generate_args(all_parser)
    all_parser.add_argument("--output", type=Path, default=Path("results_p3"))
    all_parser.add_argument("--mlp-epochs", type=int, default=400)
    all_parser.add_argument("--mc-rollouts", type=int, default=12)
    all_parser.add_argument("--mc-states", type=int, default=18)

    smoke = sub.add_parser("smoke")
    smoke.add_argument("--output", type=Path, default=Path("results_p3/smoke"))

    args = parser.parse_args()
    if args.command == "generate":
        _generate(args, args.output)
    elif args.command == "analyze":
        analyze(
            load_dataset(args.data),
            args.output,
            workers=args.workers,
            mlp_epochs=args.mlp_epochs,
            mc_rollouts=args.mc_rollouts,
            mc_states=args.mc_states,
        )
    elif args.command == "all":
        dataset = _generate(args, args.output / "dataset.npz")
        analyze(
            dataset,
            args.output,
            workers=args.workers,
            mlp_epochs=args.mlp_epochs,
            mc_rollouts=args.mc_rollouts,
            mc_states=args.mc_states,
        )
    elif args.command == "smoke":
        dataset = generate(
            ships=6,
            placements=1,
            dimension=12,
            seed=1,
            workers=1,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        save_dataset(dataset, args.output / "dataset.npz")
        analyze(
            dataset,
            args.output,
            workers=1,
            mlp_epochs=30,
            mc_rollouts=3,
            mc_states=3,
        )


def _add_generate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ships", type=int, default=72)
    parser.add_argument("--placements", type=int, default=2)
    parser.add_argument("--dimension", type=int, default=40)
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--workers", type=int, default=8)


def _generate(args, path: Path):
    dataset = generate(
        ships=args.ships,
        placements=args.placements,
        dimension=args.dimension,
        seed=args.seed,
        alpha=args.alpha,
        workers=args.workers,
    )
    save_dataset(dataset, path)
    print(f"wrote {path}", flush=True)
    return dataset


if __name__ == "__main__":
    main()
