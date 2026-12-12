"""Ship distances and the two detector models.

Type A is a hard square: a ping means the lost bot is inside the square and
not under the locator, and silence means it is outside. Type B is the soft
version of that same idea. The assignment's formula is

    P(ping | locator a, lost bot b) = exp(-alpha * (euclidean(a, b) - 1))

for a different from b. Standing on the lost bot is a third outcome, "found",
for both detectors, and that ends the search.
"""

from __future__ import annotations

import math
import random
from collections import deque

import numpy as np

from fire_ship.core import Cell, Ship

DETECT_COST = 0.5


class ShipMap:
    """Open cells, adjacency, and both distance matrices for one ship."""

    def __init__(self, ship: Ship):
        self.ship = ship
        self.cells: list[Cell] = sorted(ship.open_cells)
        self.index = {cell: i for i, cell in enumerate(self.cells)}
        self.neighbors: list[tuple[int, ...]] = []
        for cell in self.cells:
            self.neighbors.append(
                tuple(
                    self.index[neighbor]
                    for neighbor in ship.neighbors(cell)
                    if neighbor in self.index
                )
            )
        count = len(self.cells)
        self.graph = np.empty((count, count), np.int32)
        for start in range(count):
            self.graph[start] = self._distances_from(start)

        rows = np.array([cell[0] for cell in self.cells], dtype=np.float64)
        cols = np.array([cell[1] for cell in self.cells], dtype=np.float64)
        self.euclid = np.sqrt(
            (rows[:, None] - rows[None, :]) ** 2
            + (cols[:, None] - cols[None, :]) ** 2
        )
        self.chebyshev = np.maximum(
            np.abs(rows[:, None] - rows[None, :]),
            np.abs(cols[:, None] - cols[None, :]),
        ).astype(np.int16)

    def _distances_from(self, start: int) -> np.ndarray:
        count = len(self.cells)
        distance = np.full(count, -1, dtype=np.int32)
        distance[start] = 0
        queue = deque([start])
        while queue:
            current = queue.popleft()
            step = int(distance[current]) + 1
            for neighbor in self.neighbors[current]:
                if distance[neighbor] == -1:
                    distance[neighbor] = step
                    queue.append(neighbor)
        if np.any(distance < 0):
            raise RuntimeError("ship has an open cell the locator cannot reach")
        return distance

    def path(self, start: int, goal: int) -> list[int]:
        """Index path from start to goal, including both ends."""
        if start == goal:
            return [start]
        parent = [-1] * len(self.cells)
        parent[start] = start
        queue = deque([start])
        while queue:
            current = queue.popleft()
            if current == goal:
                break
            for neighbor in self.neighbors[current]:
                if parent[neighbor] == -1:
                    parent[neighbor] = current
                    queue.append(neighbor)
        if parent[goal] == -1:
            raise RuntimeError("no path to the sensing cell")
        reversed_path = []
        current = goal
        while current != start:
            reversed_path.append(current)
            current = parent[current]
        reversed_path.append(start)
        reversed_path.reverse()
        return reversed_path


def uniform_belief(count: int) -> np.ndarray:
    belief = np.empty(count, dtype=np.float64)
    belief.fill(1.0 / count)
    return belief


def observe_type_a(locator: Cell, lost: Cell, radius: int) -> str:
    """Return found, ping, or silent for a square detector of radius k."""
    if locator == lost:
        return "found"
    row_gap = abs(locator[0] - lost[0])
    col_gap = abs(locator[1] - lost[1])
    if max(row_gap, col_gap) <= radius:
        return "ping"
    return "silent"


def observe_type_b(
    locator: Cell,
    lost: Cell,
    alpha: float,
    rng: random.Random,
) -> str:
    """Return found, ping, or silent. Neighbors (euclidean distance 1) always ping."""
    if locator == lost:
        return "found"
    distance = math.hypot(locator[0] - lost[0], locator[1] - lost[1])
    probability = math.exp(-alpha * (distance - 1.0))
    if rng.random() < probability:
        return "ping"
    return "silent"


def ping_probability(alpha: float, euclidean_distance: float) -> float:
    """Assignment formula for two different cells."""
    return math.exp(-alpha * (euclidean_distance - 1.0))


def update_type_a(
    possible: set[int],
    sensor: int,
    cells: list[Cell],
    radius: int,
    outcome: str,
) -> set[int]:
    """Restrict the possible set. A detection that is not 'found' rules out the sensor cell."""
    if outcome == "found":
        return {sensor}
    sensor_cell = cells[sensor]
    if outcome == "ping":
        kept = set()
        for index in possible:
            if index == sensor:
                continue
            cell = cells[index]
            gap = max(
                abs(cell[0] - sensor_cell[0]),
                abs(cell[1] - sensor_cell[1]),
            )
            if gap <= radius:
                kept.add(index)
        return kept
    if outcome == "silent":
        kept = set()
        for index in possible:
            cell = cells[index]
            gap = max(
                abs(cell[0] - sensor_cell[0]),
                abs(cell[1] - sensor_cell[1]),
            )
            if gap > radius:
                kept.add(index)
        return kept
    raise ValueError(f"unknown outcome {outcome}")


def update_type_b(
    belief: np.ndarray,
    sensor: int,
    euclid_row: np.ndarray,
    alpha: float,
    outcome: str,
) -> np.ndarray:
    """Bayes update for one detector result at `sensor`.

    P(b | outcome, a) is proportional to P(outcome | a, b) P(b).
    The sensor cell has likelihood 0 unless the outcome is found, because a
    miss would have been reported as found if the bot were standing there.
    """
    if outcome == "found":
        posterior = np.zeros_like(belief)
        posterior[sensor] = 1.0
        return posterior

    likelihood = np.exp(-alpha * (euclid_row - 1.0))
    likelihood[sensor] = 0.0
    if outcome == "ping":
        posterior = likelihood * belief
    elif outcome == "silent":
        posterior = (1.0 - np.exp(-alpha * (euclid_row - 1.0))) * belief
        posterior[sensor] = 0.0
    else:
        raise ValueError(f"unknown outcome {outcome}")

    total = float(posterior.sum())
    if total <= 0.0:
        raise RuntimeError("detector update wiped out every possible cell")
    posterior /= total
    return posterior
