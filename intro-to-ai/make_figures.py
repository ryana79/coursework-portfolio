"""Draw a ship, the fire's reach, and the routes two bots pick on it.

The decision examples discussed in the report are easier to follow as a
picture than as a list of coordinates, so this renders one trial from the
scenario bank with both candidate routes drawn on top of it.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fire_ship.bots import _estimated_burn_probability, risk_aware_path
from fire_ship.core import (
    generate_ship,
    guaranteed_win_path,
    multi_source_distances,
    sample_scenario,
    shortest_path,
)


def rebuild_scenario(dimension: int, seed: int, trial: int):
    rng = random.Random(seed + 1_000_003 * trial)
    ship = generate_ship(dimension, rng)
    return sample_scenario(ship, rng)


def open_cell_mask(ship) -> np.ndarray:
    """Return 1.0 for open cells and 0.0 for hull, for use as an image."""
    grid = np.zeros((ship.dimension, ship.dimension))
    for row, column in ship.open_cells:
        grid[row, column] = 1.0
    return grid


def draw_structure(axis, ship, title: str) -> None:
    axis.imshow(open_cell_mask(ship), cmap="gray", vmin=0, vmax=1.35)
    axis.set(title=title, xticks=[], yticks=[])
    for spine in axis.spines.values():
        spine.set_visible(False)


def draw_risk_field(axis, ship, field, title: str):
    """Shade each open cell by its value, leaving the hull black."""
    shading = np.full((ship.dimension, ship.dimension), np.nan)
    for cell, value in field.items():
        shading[cell] = value

    axis.imshow(np.zeros((ship.dimension, ship.dimension)), cmap="gray", vmin=0, vmax=1)
    image = axis.imshow(shading, cmap="inferno", vmin=0.0, vmax=1.0)
    axis.set(title=title, xticks=[], yticks=[])
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def plot_route(axis, path, color, label, style="-", width=2.0) -> None:
    if not path:
        return
    rows = [cell[0] for cell in path]
    columns = [cell[1] for cell in path]
    axis.plot(
        columns,
        rows,
        style,
        color=color,
        linewidth=width,
        label=label,
        solid_capstyle="round",
    )


def mark(axis, cell, marker, color, size=11) -> None:
    axis.plot(
        cell[1],
        cell[0],
        marker,
        color=color,
        markersize=size,
        markeredgecolor="black",
        markeredgewidth=0.7,
        zorder=5,
    )


def build_figure(
    dimension: int,
    seed: int,
    trial: int,
    q: float,
    output_path: Path,
) -> Path:
    scenario = rebuild_scenario(dimension, seed, trial)
    ship = scenario.ship
    burning = {scenario.fire}
    fire_distance = multi_source_distances(ship, burning)

    bot_two = shortest_path(ship, scenario.bot, scenario.button, blocked=burning)
    bot_four = risk_aware_path(
        ship,
        scenario.bot,
        scenario.button,
        burning,
        q,
    )
    safe_route = guaranteed_win_path(
        ship,
        scenario.bot,
        scenario.button,
        scenario.fire,
    )

    # The risk Bot 4 actually reacts to: for each cell, the estimated chance
    # the fire has arrived by the earliest step the bot could get there.
    bot_distance = multi_source_distances(ship, [scenario.bot])
    risk_field = {}
    for cell in ship.open_cells:
        arrival = bot_distance.get(cell)
        if arrival is None:
            continue
        risk_field[cell] = _estimated_burn_probability(
            fire_distance.get(cell, 10**6),
            arrival,
            q,
        )

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5.8))

    draw_structure(axes[0], ship, f"Trial {trial}: the two routes at q = {q}")
    plot_route(
        axes[0],
        bot_two,
        "#1d4ed8",
        "Bot 2, no route"
        if not bot_two
        else f"Bot 2, shortest ({len(bot_two) - 1} steps)",
    )
    plot_route(
        axes[0],
        bot_four,
        "#047857",
        "Bot 4, no route"
        if not bot_four
        else f"Bot 4, risk-weighted ({len(bot_four) - 1} steps)",
        style="--",
        width=2.2,
    )
    mark(axes[0], scenario.bot, "o", "#2563eb")
    mark(axes[0], scenario.button, "*", "#16a34a", size=17)
    mark(axes[0], scenario.fire, "X", "#b91c1c", size=12)
    handles = [
        Line2D([], [], marker="o", color="#2563eb", linestyle="", label="Bot start"),
        Line2D([], [], marker="*", color="#16a34a", linestyle="", label="Button"),
        Line2D([], [], marker="X", color="#b91c1c", linestyle="", label="Fire origin"),
    ]
    axes[0].legend(
        handles=handles + axes[0].get_legend_handles_labels()[0],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        fontsize=8,
        ncol=2,
    )

    image = draw_risk_field(
        axes[1],
        ship,
        risk_field,
        "Estimated risk at the earliest possible arrival",
    )
    plot_route(axes[1], bot_two, "#38bdf8", None, width=1.6)
    plot_route(axes[1], bot_four, "#4ade80", None, style="--", width=1.8)
    mark(axes[1], scenario.button, "*", "#16a34a", size=15)
    mark(axes[1], scenario.fire, "X", "#b91c1c", size=11)
    bar = figure.colorbar(image, ax=axes[1], fraction=0.046, pad=0.03)
    bar.set_label("p(fire has reached the cell by arrival)", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    note = (
        f"A route that cannot lose exists ({len(safe_route) - 1} steps)"
        if safe_route
        else "No route can guarantee a win in this configuration"
    )
    axes[1].legend(
        handles=[Line2D([], [], color="none", label=note)],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        fontsize=8,
        handlelength=0,
    )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=40)
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--q", type=float, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ship_example.png"),
    )
    args = parser.parse_args()
    path = build_figure(
        args.dimension,
        args.seed,
        args.trial,
        args.q,
        args.output,
    )
    print(f"Figure: {path}")


if __name__ == "__main__":
    main()
