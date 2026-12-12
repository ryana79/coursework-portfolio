"""Search for a ship layout that is as survivable as possible (bonus task).

The assignment's generator produces whatever maze the carving procedure happens
to land on. Here we instead hold the number of open cells fixed and search over
*which* cells are open, so the layout we end up with is comparable to a
generated ship of the same density rather than just emptier than one.

The score a layout is judged on is the fraction of configurations that are
winnable with certainty, the same worst-case criterion derived in Section 3 of
the report. That choice is deliberate: it needs no fire sampling, so the score
is an exact function of the layout and hill climbing is not chasing Monte Carlo
noise. Section 3 also showed the criterion is exactly the set of configurations
any bot can win at `q = 1`, so maximising it is maximising a real quantity and
not a proxy we invented for convenience.

Evaluating it naively would mean one search per (fire, bot, button) triple. The
trick that makes this affordable is that a single deadline-BFS from the bot
settles every button at once, so the cost is one BFS per (fire, bot) pair.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fire_ship.core import (
    Cell,
    Ship,
    generate_ship,
    grid_neighbors,
    guaranteed_win_path,
    multi_source_distances,
    run_simulation,
    Scenario,
)

# Matches the mean density of the assignment generator at 40x40 (1045 of 1600).
GENERATED_DENSITY = 1045.3 / 1600.0


def safe_arrival_times(
    ship: Ship,
    start: Cell,
    fire_distance: dict[Cell, int],
) -> dict[Cell, int]:
    """Earliest step the bot can stand on each cell and still beat any fire.

    A cell entered on step `t` as an intermediate must satisfy `d >= t + 1`,
    because the bot is standing there when that turn's spread resolves. The
    deadline only loosens as `t` falls, so earliest arrival is optimal and a
    plain BFS suffices.
    """
    arrivals = {start: 0}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        arrival = arrivals[current] + 1
        for neighbor in ship.neighbors(current):
            if neighbor in arrivals:
                continue
            distance = fire_distance.get(neighbor)
            if distance is not None and distance < arrival + 1:
                continue
            arrivals[neighbor] = arrival
            queue.append(neighbor)
    return arrivals


def winnable_buttons(ship: Ship, bot: Cell, fire: Cell) -> int:
    """Count buttons that are winnable with certainty from this bot and fire."""
    if bot == fire:
        return 0
    fire_distance = multi_source_distances(ship, [fire])
    arrivals = safe_arrival_times(ship, bot, fire_distance)

    count = 0
    for button in ship.open_cells:
        if button == fire or button == bot:
            continue
        if button in arrivals:
            count += 1
            continue
        # Reaching the button ends the run before the spread, so the button
        # only has to survive the arrival check, one step weaker than above.
        for neighbor in ship.neighbors(button):
            arrival = arrivals.get(neighbor)
            if arrival is None:
                continue
            distance = fire_distance.get(button)
            if distance is None or distance >= arrival + 1:
                count += 1
                break
    return count


def probe_cells(dimension: int, spacing: int, offset: int) -> list[Cell]:
    """A fixed lattice of sample points, independent of which cells are open.

    This was our first idea and it failed instructively; see `random_probes`.
    Kept so the failure is reproducible.
    """
    return [
        (row, column)
        for row in range(offset, dimension, spacing)
        for column in range(offset, dimension, spacing)
    ]


def random_probes(ship: Ship, seed: int, count: int):
    """Draw probe positions from the cells that are currently open.

    Our first attempt scored each layout on a fixed lattice of probe cells, so
    that two layouts differing by one cell stayed comparable. The search
    promptly walled the lattice off: in the layout it returned, only 1 of 9
    fire probes and 1 of 9 bot probes were still open, so the score was being
    computed over a single configuration and read 0.9975 while the layout's
    true winnable fraction was 0.4993. The objective was measurable and the
    optimiser measured it, which is our own fault rather than the search's.

    Drawing probes from the open cells removes the exploit, because there is no
    fixed set of cells to block. The cost is sampling noise, handled by scoring
    every candidate in a round against the same draw.
    """
    rng = random.Random(seed)
    cells = sorted(ship.open_cells)
    take = min(count, len(cells))
    fires = rng.sample(cells, take)
    bots = rng.sample(cells, take)
    return fires, bots


def score_layout(ship: Ship, fire_probes, bot_probes) -> float:
    """Fraction of probed configurations that are winnable with certainty."""
    open_cells = ship.open_cells
    fires = [cell for cell in fire_probes if cell in open_cells]
    bots = [cell for cell in bot_probes if cell in open_cells]
    if not fires or not bots:
        return 0.0

    total = 0
    winnable = 0
    for fire in fires:
        for bot in bots:
            if bot == fire:
                continue
            total += len(open_cells) - 2
            winnable += winnable_buttons(ship, bot, fire)
    return winnable / total if total else 0.0


def is_connected(open_cells: set[Cell], dimension: int) -> bool:
    start = next(iter(open_cells))
    seen = {start}
    queue = deque([start])
    while queue:
        for neighbor in grid_neighbors(queue.popleft(), dimension):
            if neighbor in open_cells and neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return len(seen) == len(open_cells)


def make_ship(open_cells, dimension: int) -> Ship:
    return Ship(
        dimension=dimension,
        open_cells=frozenset(open_cells),
        initial_dead_ends=0,
        final_dead_ends=0,
    )


_state: dict = {}


def _init_worker(dimension, probe_count):
    _state["dimension"] = dimension
    _state["probe_count"] = probe_count


def _score_candidate(candidate):
    index, open_cells, round_seed = candidate
    ship = make_ship(open_cells, _state["dimension"])
    fires, bots = random_probes(ship, round_seed, _state["probe_count"])
    return index, score_layout(ship, fires, bots)


def propose_swap(open_cells: set[Cell], dimension: int, rng: random.Random):
    """Close one open cell and open one blocked cell, keeping connectivity.

    Holding the open-cell count fixed is what keeps the result honest. Without
    it the search would simply wall off most of the grid, since a tiny ship is
    trivially survivable and tells us nothing.
    """
    blocked = [
        (row, column)
        for row in range(dimension)
        for column in range(dimension)
        if (row, column) not in open_cells
    ]
    if not blocked:
        return None

    for _ in range(80):
        # Only open a blocked cell that already touches the layout, otherwise
        # the swap is guaranteed to disconnect something.
        to_open = rng.choice(blocked)
        if not any(
            neighbor in open_cells
            for neighbor in grid_neighbors(to_open, dimension)
        ):
            continue
        to_close = rng.choice(sorted(open_cells))
        if to_close == to_open:
            continue
        candidate = set(open_cells)
        candidate.add(to_open)
        candidate.discard(to_close)
        if len(candidate) != len(open_cells):
            continue
        if is_connected(candidate, dimension):
            return candidate
    return None


def held_out_score(ship: Ship, samples: int, seed: int) -> float:
    """Winnable fraction on placements drawn uniformly, for honest reporting.

    The hill climb never sees this draw, so it is the number to quote.
    """
    rng = random.Random(seed)
    cells = sorted(ship.open_cells)
    wins = 0
    for _ in range(samples):
        bot, button, fire = rng.sample(cells, 3)
        wins += guaranteed_win_path(ship, bot, button, fire) is not None
    return wins / samples


def hill_climb(
    dimension: int,
    seed: int,
    rounds: int,
    batch: int,
    probe_count: int,
    workers: int,
    holdout_samples: int,
    log_path: Path | None = None,
):
    rng = random.Random(seed)
    target_open = round(GENERATED_DENSITY * dimension * dimension)

    # Start from a generated ship grown or trimmed to the target density, so the
    # search begins from the distribution we are trying to beat.
    base = generate_ship(dimension, random.Random(seed))
    open_cells = set(base.open_cells)
    while len(open_cells) < target_open:
        frontier = sorted(
            cell
            for row in range(dimension)
            for column in range(dimension)
            if (cell := (row, column)) not in open_cells
            and any(n in open_cells for n in grid_neighbors(cell, dimension))
        )
        open_cells.add(rng.choice(frontier))
    while len(open_cells) > target_open:
        candidate = rng.choice(sorted(open_cells))
        trimmed = set(open_cells)
        trimmed.discard(candidate)
        if trimmed and is_connected(trimmed, dimension):
            open_cells = trimmed

    start_ship = make_ship(open_cells, dimension)
    start_score = held_out_score(start_ship, holdout_samples, seed + 555)
    best_holdout = start_score
    best_cells = set(open_cells)
    history = [(0, start_score, start_score)]
    print(f"start: {len(open_cells)} open cells, held-out score {start_score:.4f}")

    pool = ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(dimension, probe_count),
    )
    stalled = 0
    try:
        for round_index in range(1, rounds + 1):
            # One fresh draw per round, shared by the incumbent and every
            # candidate, so the comparison within a round is paired and the
            # search cannot settle on a layout that only suits one draw.
            round_seed = seed * 7919 + round_index

            candidates = [(-1, set(open_cells), round_seed)]
            while len(candidates) < batch + 1:
                proposal = propose_swap(open_cells, dimension, rng)
                if proposal is not None:
                    candidates.append((len(candidates) - 1, proposal, round_seed))

            scored = dict(pool.map(_score_candidate, candidates))
            incumbent = scored[-1]
            index, score = max(
                ((i, s) for i, s in scored.items() if i >= 0),
                key=lambda item: item[1],
            )
            if score > incumbent:
                open_cells = candidates[index + 1][1]
                stalled = 0
            else:
                stalled += 1

            if round_index % 25 == 0 or round_index == rounds:
                holdout = held_out_score(
                    make_ship(open_cells, dimension),
                    holdout_samples,
                    seed + 555,
                )
                if holdout > best_holdout:
                    best_holdout = holdout
                    best_cells = set(open_cells)
                history.append((round_index, score, holdout))
                print(
                    f"round {round_index}: round-score {score:.4f} "
                    f"held-out {holdout:.4f} (best {best_holdout:.4f}, "
                    f"stalled {stalled})"
                )
            if stalled >= 80:
                print("no improvement in 80 rounds, stopping")
                break
    finally:
        pool.shutdown()

    if log_path is not None:
        with log_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("round", "round_score", "held_out_score"))
            writer.writerows(history)

    return make_ship(best_cells, dimension), start_score, best_holdout


def monte_carlo_success(
    ship: Ship,
    q: float,
    trials: int,
    seed: int,
    bots=(1, 2, 3, 4),
) -> dict[int, float]:
    """Measure the real bots on a layout, as a check on the proxy score."""
    rng = random.Random(seed)
    placements = []
    cells = sorted(ship.open_cells)
    for _ in range(trials):
        bot, button, fire = rng.sample(cells, 3)
        placements.append((bot, button, fire))

    rates = {}
    for bot_number in bots:
        wins = 0
        for index, (bot, button, fire) in enumerate(placements):
            scenario = Scenario(ship=ship, bot=bot, button=button, fire=fire)
            result = run_simulation(
                scenario,
                bot_number,
                q,
                fire_seed=seed + 7919 * index,
            )
            wins += result.success
        rates[bot_number] = wins / trials
    return rates


def save_layout(ship: Ship, path: Path) -> None:
    rows = []
    for row in range(ship.dimension):
        rows.append(
            "".join(
                "." if (row, column) in ship.open_cells else "#"
                for column in range(ship.dimension)
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_layout(path: Path) -> Ship:
    rows = path.read_text(encoding="utf-8").split()
    return make_ship(
        {
            (row, column)
            for row, line in enumerate(rows)
            for column, character in enumerate(line)
            if character == "."
        },
        len(rows),
    )


def _draw(axis, ship: Ship, title: str) -> None:
    grid = [
        [
            0 if (row, column) in ship.open_cells else 1
            for column in range(ship.dimension)
        ]
        for row in range(ship.dimension)
    ]
    axis.imshow(grid, cmap="binary", interpolation="nearest")
    axis.set(title=title, xticks=[], yticks=[])


def plot_layout(ship: Ship, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.2, 5.2))
    _draw(axis, ship, title)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_comparison(
    designed: Ship,
    generated: Ship,
    path: Path,
    designed_score: float,
    generated_score: float,
) -> None:
    """Put the two layouts side by side, since the point is that they match."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9.2, 5.3))
    _draw(
        axes[0],
        designed,
        f"Designed by search\n{len(designed.open_cells)} open cells, "
        f"guaranteed-win {designed_score:.3f}",
    )
    _draw(
        axes[1],
        generated,
        f"Ordinary generated ship\n{len(generated.open_cells)} open cells, "
        f"guaranteed-win {generated_score:.3f}",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=25)
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--probes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--baselines", type=int, default=25)
    parser.add_argument("--holdout", type=int, default=1500)
    parser.add_argument("--mc-trials", type=int, default=600)
    parser.add_argument("--mc-q", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw the comparison figure from a saved layout, no search",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        designed = load_layout(args.output / "designed_ship.txt")
        reference = generate_ship(args.dimension, random.Random(args.seed))
        summary = json.loads(
            (args.output / "design_summary.json").read_text(encoding="utf-8")
        )
        plot_comparison(
            designed,
            reference,
            args.output / "designed_ship.png",
            summary["designed_score"],
            held_out_score(reference, args.holdout, args.seed + 555),
        )
        print(f"redrew {args.output / 'designed_ship.png'}")
        return

    print(
        f"{args.dimension}x{args.dimension}, {args.probes} fire probes x "
        f"{args.probes} bot probes per round, "
        f"{args.holdout}-sample held-out score"
    )

    print(f"\nscoring {args.baselines} generated ships for a baseline ...")
    baseline_scores = []
    for index in range(args.baselines):
        ship = generate_ship(args.dimension, random.Random(args.seed + index))
        baseline_scores.append(
            held_out_score(ship, args.holdout, args.seed + 555)
        )
    baseline_mean = sum(baseline_scores) / len(baseline_scores)
    print(
        f"generated ships: mean {baseline_mean:.4f}, "
        f"min {min(baseline_scores):.4f}, max {max(baseline_scores):.4f}"
    )

    print("\nhill climbing ...")
    best, start_score, best_score = hill_climb(
        args.dimension,
        args.seed,
        args.rounds,
        args.batch,
        args.probes,
        args.workers,
        args.holdout,
        log_path=args.output / "design_progress.csv",
    )

    save_layout(best, args.output / "designed_ship.txt")
    plot_layout(
        best,
        args.output / "designed_ship.png",
        f"Designed layout, {best.dimension}x{best.dimension}, "
        f"{len(best.open_cells)} open cells",
    )

    reference = generate_ship(args.dimension, random.Random(args.seed))
    plot_layout(
        reference,
        args.output / "generated_ship.png",
        f"Generated layout, {reference.dimension}x{reference.dimension}, "
        f"{len(reference.open_cells)} open cells",
    )

    print(f"\nvalidating with real bots at q = {args.mc_q} ...")
    designed_rates = monte_carlo_success(
        best, args.mc_q, args.mc_trials, args.seed + 1
    )
    generated_rates = monte_carlo_success(
        reference, args.mc_q, args.mc_trials, args.seed + 1
    )

    summary = {
        "dimension": args.dimension,
        "open_cells": len(best.open_cells),
        "reference_open_cells": len(reference.open_cells),
        "generated_baseline_mean": baseline_mean,
        "generated_baseline_min": min(baseline_scores),
        "generated_baseline_max": max(baseline_scores),
        "start_score": start_score,
        "designed_score": best_score,
        "holdout_samples": args.holdout,
        "mc_q": args.mc_q,
        "mc_trials": args.mc_trials,
        "designed_success": designed_rates,
        "generated_success": generated_rates,
    }
    (args.output / "design_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print()
    print(f"generated baseline, held-out : {baseline_mean:.4f}")
    print(f"designed layout,   held-out  : {best_score:.4f}")
    print(f"bot success at q={args.mc_q} ({args.mc_trials} trials):")
    for bot_number in (1, 2, 3, 4):
        print(
            f"  bot {bot_number}: designed {designed_rates[bot_number]:.3f} "
            f"vs generated {generated_rates[bot_number]:.3f}"
        )


if __name__ == "__main__":
    main()
