"""Path-planning strategies for the four bots."""

from __future__ import annotations

import heapq
import math

from .core import (
    Cell,
    Ship,
    multi_source_distances,
    shortest_path,
)


def choose_dynamic_step(
    bot_number: int,
    ship: Ship,
    position: Cell,
    button: Cell,
    burning: set[Cell],
) -> Cell | None:
    """Choose Bot 2 or Bot 3's next position."""
    if bot_number == 2:
        path = shortest_path(ship, position, button, blocked=burning)
    elif bot_number == 3:
        fire_and_neighbors = set(burning)
        for cell in burning:
            fire_and_neighbors.update(ship.neighbors(cell))
        # The bot may already be next to fire. Its current cell must remain
        # available as the starting point for the buffered search.
        fire_and_neighbors.discard(position)
        path = shortest_path(
            ship,
            position,
            button,
            blocked=fire_and_neighbors,
        )
        if path is None:
            path = shortest_path(ship, position, button, blocked=burning)
    else:
        raise ValueError("choose_dynamic_step only supports Bot 2 or Bot 3")

    return path[1] if path and len(path) > 1 else None


def _estimated_burn_probability(
    distance_from_fire: int,
    arrival_step: int,
    flammability: float,
) -> float:
    """Approximate the chance fire traverses a path by the bot's arrival."""
    if distance_from_fire == 0:
        return 1.0
    if flammability == 0.0 or arrival_step < distance_from_fire:
        return 0.0
    if flammability == 1.0:
        return 1.0

    # A fire front crossing one edge per successful ignition can be
    # approximated by P(Binomial(arrival_step, q) >= distance).
    mean = arrival_step * flammability
    variance = arrival_step * flammability * (1.0 - flammability)
    if variance == 0.0:
        return float(mean >= distance_from_fire)
    z_score = (distance_from_fire - 0.5 - mean) / math.sqrt(variance)
    return 0.5 * math.erfc(z_score / math.sqrt(2.0))


def risk_aware_path(
    ship: Ship,
    start: Cell,
    goal: Cell,
    burning: set[Cell],
    flammability: float,
    risk_weight: float = 8.0,
) -> list[Cell] | None:
    """Find a path using both move count and estimated fire risk."""
    if start in burning or goal in burning:
        return None
    if start == goal:
        return [start]
    if flammability == 0.0:
        return shortest_path(ship, start, goal, blocked=burning)

    fire_distance = multi_source_distances(ship, burning)
    start_state = (start, 0)
    frontier: list[tuple[float, int, Cell]] = [(0.0, 0, start)]
    # A cell can have several useful labels. For example, one route may arrive
    # earlier while another arrives later with a lower accumulated risk cost.
    labels: dict[Cell, dict[int, float]] = {start: {0: 0.0}}
    parent: dict[tuple[Cell, int], tuple[Cell, int] | None] = {
        start_state: None
    }

    while frontier:
        cost, elapsed, current = heapq.heappop(frontier)
        if labels.get(current, {}).get(elapsed) != cost:
            continue
        if current == goal:
            path = []
            state: tuple[Cell, int] | None = (current, elapsed)
            while state is not None:
                path.append(state[0])
                state = parent[state]
            path.reverse()
            return path
        if elapsed >= len(ship.open_cells) - 1:
            continue

        for neighbor in ship.neighbors(current):
            if neighbor in burning:
                continue
            next_elapsed = elapsed + 1
            probability = _estimated_burn_probability(
                fire_distance[neighbor],
                next_elapsed,
                flammability,
            )
            # Keep the penalty finite so a risky path can still be used when
            # there is no completely safe route.
            risk_penalty = risk_weight * probability / (1.05 - probability)
            next_cost = cost + 1.0 + risk_penalty

            neighbor_labels = labels.setdefault(neighbor, {})
            # An existing route dominates this one only when it is both no
            # slower and no more expensive. Otherwise both labels are kept.
            is_dominated = any(
                known_time <= next_elapsed and known_cost <= next_cost
                for known_time, known_cost in neighbor_labels.items()
            )
            if is_dominated:
                continue

            dominated_times = [
                known_time
                for known_time, known_cost in neighbor_labels.items()
                if known_time >= next_elapsed and known_cost >= next_cost
            ]
            for known_time in dominated_times:
                del neighbor_labels[known_time]

            neighbor_labels[next_elapsed] = next_cost
            next_state = (neighbor, next_elapsed)
            parent[next_state] = (current, elapsed)
            heapq.heappush(
                frontier,
                (next_cost, next_elapsed, neighbor),
            )

    return None
