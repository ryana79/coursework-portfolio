"""Ship generation, path finding, fire spread, and simulation."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Iterable

Cell = tuple[int, int]


def grid_neighbors(cell: Cell, dimension: int) -> tuple[Cell, ...]:
    """Return in-bounds non-diagonal neighbors in a deterministic order."""
    row, column = cell
    candidates = (
        (row - 1, column),
        (row + 1, column),
        (row, column - 1),
        (row, column + 1),
    )
    return tuple(
        (r, c)
        for r, c in candidates
        if 0 <= r < dimension and 0 <= c < dimension
    )


@dataclass(frozen=True)
class Ship:
    """A generated ship and statistics from its dead-end reduction phase."""

    dimension: int
    open_cells: frozenset[Cell]
    initial_dead_ends: int
    final_dead_ends: int

    def neighbors(self, cell: Cell) -> tuple[Cell, ...]:
        return tuple(
            neighbor
            for neighbor in grid_neighbors(cell, self.dimension)
            if neighbor in self.open_cells
        )


@dataclass(frozen=True)
class Scenario:
    """One ship with distinct initial bot, button, and fire locations."""

    ship: Ship
    bot: Cell
    button: Cell
    fire: Cell


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of one bot attempting one scenario."""

    bot: int
    success: bool
    steps: int
    outcome: str
    cells_burned: int
    # True when the outcome was proved without sampling the fire. cells_burned
    # is then only the initial fire cell, because no spread was simulated.
    resolved_by_proof: bool = False


def _dead_ends(open_cells: set[Cell], dimension: int) -> list[Cell]:
    return [
        cell
        for cell in open_cells
        if sum(
            neighbor in open_cells
            for neighbor in grid_neighbors(cell, dimension)
        )
        == 1
    ]


def generate_ship(dimension: int, rng: random.Random) -> Ship:
    """Generate a ship according to the assignment's maze procedure."""
    if dimension < 3:
        raise ValueError("dimension must be at least 3")

    start = (
        rng.randrange(1, dimension - 1),
        rng.randrange(1, dimension - 1),
    )
    open_cells = {start}
    open_neighbor_counts = {
        (row, column): 0
        for row in range(dimension)
        for column in range(dimension)
        if (row, column) != start
    }
    # candidates contains exactly the blocked cells with one open neighbor.
    # Updating this set locally avoids rescanning the whole grid after a carve.
    candidates: set[Cell] = set()

    for neighbor in grid_neighbors(start, dimension):
        open_neighbor_counts[neighbor] = 1
        candidates.add(neighbor)

    while candidates:
        cell = rng.choice(sorted(candidates))
        candidates.remove(cell)
        open_neighbor_counts.pop(cell)
        open_cells.add(cell)

        for neighbor in grid_neighbors(cell, dimension):
            if neighbor in open_cells:
                continue
            previous_count = open_neighbor_counts[neighbor]
            new_count = previous_count + 1
            open_neighbor_counts[neighbor] = new_count
            if new_count == 1:
                candidates.add(neighbor)
            elif previous_count == 1:
                candidates.discard(neighbor)

    initial_dead_ends = len(_dead_ends(open_cells, dimension))
    target = initial_dead_ends // 2

    while True:
        # Opening a wall can remove more than one dead end, so recount before
        # deciding whether another random dead end must be processed.
        current_dead_ends = _dead_ends(open_cells, dimension)
        if len(current_dead_ends) <= target:
            break

        carveable = [
            cell
            for cell in current_dead_ends
            if any(
                neighbor not in open_cells
                for neighbor in grid_neighbors(cell, dimension)
            )
        ]
        if not carveable:
            break

        dead_end = rng.choice(sorted(carveable))
        blocked_neighbors = [
            neighbor
            for neighbor in grid_neighbors(dead_end, dimension)
            if neighbor not in open_cells
        ]
        open_cells.add(rng.choice(sorted(blocked_neighbors)))

    final_dead_ends = len(_dead_ends(open_cells, dimension))
    return Ship(
        dimension=dimension,
        open_cells=frozenset(open_cells),
        initial_dead_ends=initial_dead_ends,
        final_dead_ends=final_dead_ends,
    )


def sample_scenario(ship: Ship, rng: random.Random) -> Scenario:
    """Place the bot, button, and initial fire on distinct open cells."""
    if len(ship.open_cells) < 3:
        raise ValueError("ship needs at least three open cells")
    bot, button, fire = rng.sample(sorted(ship.open_cells), 3)
    return Scenario(ship=ship, bot=bot, button=button, fire=fire)


def _reconstruct_path(
    parent: dict[Cell, Cell],
    start: Cell,
    goal: Cell,
) -> list[Cell]:
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def shortest_path(
    ship: Ship,
    start: Cell,
    goal: Cell,
    blocked: Iterable[Cell] = (),
) -> list[Cell] | None:
    """Return a shortest path, including start and goal, using BFS."""
    blocked_cells = set(blocked)
    if start in blocked_cells or goal in blocked_cells:
        return None
    if start == goal:
        return [start]

    queue = deque([start])
    parent = {start: start}
    while queue:
        current = queue.popleft()
        for neighbor in ship.neighbors(current):
            if neighbor in blocked_cells or neighbor in parent:
                continue
            parent[neighbor] = current
            if neighbor == goal:
                return _reconstruct_path(parent, start, goal)
            queue.append(neighbor)
    return None


def multi_source_distances(ship: Ship, sources: Iterable[Cell]) -> dict[Cell, int]:
    """Compute each open cell's shortest graph distance from any source."""
    source_cells = sorted(set(sources))
    queue = deque(source_cells)
    distances = {cell: 0 for cell in source_cells}
    while queue:
        current = queue.popleft()
        for neighbor in ship.neighbors(current):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    return distances


def path_beats_any_fire(
    path: list[Cell],
    fire_distance: dict[Cell, int],
    button: Cell,
) -> bool:
    """Check whether a path wins no matter how the fire happens to spread.

    A cell can only ignite while next to a burning cell, so after t spread
    steps everything burning sits within graph distance t of the starting fire.
    The bot that takes its i-th move sees a fire of radius at most i-1 on
    arrival and radius at most i once that turn's spread resolves. Reaching the
    button ends the run before the spread, so the last cell only needs to
    survive the arrival check.
    """
    for step, cell in enumerate(path[1:], start=1):
        # Cells the fire cannot reach at all are safe at every step.
        distance = fire_distance.get(cell)
        if distance is None:
            continue
        required = step if cell == button else step + 1
        if distance < required:
            return False
    return True


def guaranteed_win_path(
    ship: Ship,
    start: Cell,
    button: Cell,
    fire: Cell,
) -> list[Cell] | None:
    """Return a route that cannot lose, or None when no such route exists.

    This answers the question of whether a configuration is already decided
    before any simulation runs. Arriving at a cell earlier is never worse,
    because the deadline a cell imposes only grows with the arrival step, so a
    plain BFS over earliest arrival times is enough to settle the question.
    """
    if start == fire or button == fire:
        return None
    if start == button:
        return [start]

    fire_distance = multi_source_distances(ship, [fire])
    parent = {start: start}
    queue = deque([(start, 0)])
    while queue:
        current, step_count = queue.popleft()
        arrival = step_count + 1
        for neighbor in ship.neighbors(current):
            if neighbor in parent:
                continue
            distance = fire_distance.get(neighbor)
            required = arrival if neighbor == button else arrival + 1
            if distance is not None and distance < required:
                continue
            parent[neighbor] = current
            if neighbor == button:
                return _reconstruct_path(parent, start, button)
            queue.append((neighbor, arrival))
    return None


def advance_fire(
    ship: Ship,
    burning: set[Cell],
    flammability: float,
    rng: random.Random,
) -> set[Cell]:
    """Advance every eligible cell simultaneously by one time step."""
    if not 0.0 <= flammability <= 1.0:
        raise ValueError("flammability q must be between 0 and 1")
    if flammability == 0.0:
        return set(burning)

    newly_burning: set[Cell] = set()
    # Read only from the old burning set. New ignitions are merged afterward
    # so fire cannot chain through several cells in one time step.
    for cell in sorted(ship.open_cells - burning):
        burning_neighbors = sum(
            neighbor in burning for neighbor in ship.neighbors(cell)
        )
        if burning_neighbors == 0:
            continue
        probability = 1.0 - (1.0 - flammability) ** burning_neighbors
        if rng.random() < probability:
            newly_burning.add(cell)
    return burning | newly_burning


def run_simulation(
    scenario: Scenario,
    bot_number: int,
    flammability: float,
    fire_seed: int,
    max_steps: int | None = None,
    prove_decided_runs: bool = False,
) -> SimulationResult:
    """Run one bot until success, entrapment, burning, or a safety timeout."""
    from .bots import choose_dynamic_step, risk_aware_path

    if bot_number not in {1, 2, 3, 4}:
        raise ValueError("bot_number must be 1, 2, 3, or 4")

    ship = scenario.ship
    position = scenario.bot
    burning = {scenario.fire}
    fire_rng = random.Random(fire_seed)
    limit = max_steps or 4 * len(ship.open_cells)

    static_path = None
    static_path_index = 0
    if bot_number == 1:
        static_path = shortest_path(
            ship,
            position,
            scenario.button,
            blocked=burning,
        )
        if static_path is None:
            return SimulationResult(1, False, 0, "trapped", 1)
        # Bot 1 commits to this route at time zero, so if the route already
        # beats the fire's worst case the run is decided and needs no rollout.
        if prove_decided_runs:
            fire_distance = multi_source_distances(ship, burning)
            if path_beats_any_fire(static_path, fire_distance, scenario.button):
                steps = len(static_path) - 1
                return SimulationResult(1, True, steps, "success", len(burning), True)

    for step in range(1, limit + 1):
        # Select a move using only the fire visible at the start of this turn.
        if bot_number == 1:
            static_path_index += 1
            if static_path is None or static_path_index >= len(static_path):
                return SimulationResult(1, False, step - 1, "trapped", len(burning))
            next_position = static_path[static_path_index]
        elif bot_number in {2, 3}:
            next_position = choose_dynamic_step(
                bot_number,
                ship,
                position,
                scenario.button,
                burning,
            )
        else:
            path = risk_aware_path(
                ship,
                position,
                scenario.button,
                burning,
                flammability,
            )
            next_position = path[1] if path and len(path) > 1 else None

        if next_position is None:
            return SimulationResult(
                bot_number,
                False,
                step - 1,
                "trapped",
                len(burning),
            )

        position = next_position
        if position in burning:
            return SimulationResult(
                bot_number,
                False,
                step,
                "burned",
                len(burning),
            )
        if position == scenario.button:
            return SimulationResult(
                bot_number,
                True,
                step,
                "success",
                len(burning),
            )

        # The assignment places fire spread after movement and the button check.
        burning = advance_fire(ship, burning, flammability, fire_rng)
        if position in burning:
            return SimulationResult(
                bot_number,
                False,
                step,
                "burned",
                len(burning),
            )

    return SimulationResult(
        bot_number,
        False,
        limit,
        "timeout",
        len(burning),
    )
