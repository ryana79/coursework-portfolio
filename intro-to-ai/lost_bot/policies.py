"""Baseline locator policies and the expected-cost policies.

Cost of a plan is (move cost) * steps + 0.5 * detections. With the usual
accounting a step costs 1. When movement is free, a step costs 0 and a long
walk to a better detection is free, so the choice can change.

Type A multiplies the cost of reaching a cell by the expected number of cells
a detection there would leave, then adds the average maze distance to those
cells. A far cell that splits the set more evenly can still lose, and so can
a leftover set that is the same size but farther away. Type B prices the
posterior after a ping and the posterior after silence separately. When steps
are free, that estimate says to test the most probable cell.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from lost_bot.search import (
    DETECT_COST,
    ShipMap,
    observe_type_a,
    observe_type_b,
    uniform_belief,
    update_type_a,
    update_type_b,
)


@dataclass(frozen=True)
class EpisodeResult:
    cost: float
    moves: int
    detects: int
    found: bool


def _nearest(possible: set[int], distances: np.ndarray, rng: random.Random) -> int:
    best = min(int(distances[index]) for index in possible)
    tied = [index for index in possible if int(distances[index]) == best]
    return rng.choice(tied)


def _mode(belief: np.ndarray, distances: np.ndarray, rng: random.Random) -> int:
    peak = float(belief.max())
    tied = [
        index
        for index, probability in enumerate(belief)
        if probability >= peak - 1e-12
    ]
    best = min(int(distances[index]) for index in tied)
    closest = [index for index in tied if int(distances[index]) == best]
    return rng.choice(closest)


def type_a_score(
    n_ping: float,
    n_silent: float,
    count: int,
    distance: float,
    move_cost: float,
    expected_distance: float = 0.0,
) -> float:
    """Travel cost times the expected cells left, plus where those cells sit.

    With the bot uniform on `count` cells, the expected number left is
    (n_ping^2 + n_silent^2) / count. The found result leaves nothing and is
    already in that average. Multiplying by the cost of the walk means a more
    even split does not win when the walk is long. `expected_distance` is the
    average maze distance from the sensor to the cells that would still be
    possible. Two leftovers with the same count do not tie if one of them is
    farther away.
    """
    expected_left = (n_ping * n_ping + n_silent * n_silent) / count
    return (move_cost * distance + DETECT_COST) * expected_left + (
        move_cost * expected_distance
    )


def future_search_cost(
    probabilities: np.ndarray,
    distances: np.ndarray,
    move_cost: float,
) -> float:
    """Same estimate for a Type B posterior instead of a Type A set.

    `probabilities` is the posterior after one detector result and may still
    include zeros. If some cell holds at least half the probability, the walk
    is a mix of the expected distance to the bot and the distance to the
    nearest cell that still has probability. Otherwise we only charge that
    nearest cell. Detections still owed are log2 of the effective number of
    cells, 1 / sum(p^2), which is 1 when the cell is known and equals the
    number of cells when the belief is flat.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    mask = probabilities > 1e-15
    if not np.any(mask):
        return 0.0
    probs = probabilities[mask]
    dists = distances[mask]
    total = float(probs.sum())
    probs = probs / total
    peak = float(probs.max())
    expected_distance = float((probs * dists).sum())
    nearest = float(dists.min())
    n_eff = 1.0 / float((probs * probs).sum())
    if peak >= 0.5:
        walk = peak * expected_distance + (1.0 - peak) * nearest
    else:
        walk = nearest
    return move_cost * walk + DETECT_COST * math.log2(max(n_eff, 1.0))


def choose_type_a(
    ship_map: ShipMap,
    possible: set[int],
    position: int,
    radius: int,
    move_cost: float,
    rng: random.Random,
) -> int:
    """Possible cell with the lowest type_a_score.

    For k < 4 this is the nearest possible cell. We only detect in a cell that
    is still possible, so a miss always removes at least that cell. Ties go to
    the nearer cell, then random, same as the baseline.
    """
    if not possible:
        raise RuntimeError("no cell left to search")
    # Below k = 4 the square is at most 7 by 7. Leaving the nearest cell to
    # center that square cost more than the split gave back, so this is the
    # baseline, including its tie break.
    distances = ship_map.graph[position]
    if radius < 4:
        return _nearest(possible, distances, rng)
    count = len(possible)
    alive = np.zeros(len(ship_map.cells), dtype=bool)
    alive[list(possible)] = True
    in_square = ship_map.chebyshev <= radius
    np.fill_diagonal(in_square, False)
    ping = in_square & alive
    silent = (ship_map.chebyshev > radius) & alive
    n_ping = ping.sum(axis=1).astype(np.float64)
    n_silent = silent.sum(axis=1).astype(np.float64)
    expected_left = (n_ping * n_ping + n_silent * n_silent) / count
    # Average maze distance to the bot if it is still out there. A found
    # result contributes 0. Same count, larger distance, higher score.
    graph = ship_map.graph.astype(np.float64)
    expected_distance = (graph * ping + graph * silent).sum(axis=1) / count
    travel = move_cost * distances.astype(np.float64) + DETECT_COST
    score = travel * expected_left + move_cost * expected_distance
    score[~alive] = np.inf
    return _argmin_then_near(score, distances, rng)


def _argmin_then_near(
    score: np.ndarray,
    distances: np.ndarray,
    rng: random.Random | None,
) -> int:
    """Lowest score, then the nearer cell, then a random tie."""
    best = float(np.min(score))
    candidates = np.flatnonzero(np.abs(score - best) <= 1e-6)
    nearest = int(np.min(distances[candidates]))
    tied = [
        int(index)
        for index in candidates
        if int(distances[index]) == nearest
    ]
    if rng is None or len(tied) == 1:
        return tied[0]
    return rng.choice(tied)


def choose_type_b(
    ship_map: ShipMap,
    belief: np.ndarray,
    position: int,
    alpha: float,
    move_cost: float,
    likelihood: np.ndarray,
    rng: random.Random | None = None,
) -> int:
    """Cell with the lowest estimated cost of walking there and detecting.

    Score of cell t:

        steps(t) * move_cost + 1/2
        + P(ping | t) * future_search_cost(posterior after a ping)
        + P(silent | t) * future_search_cost(posterior after silence)

    Finding the bot ends the search, so that branch adds nothing. We only
    detect where the bot might still be, which means a miss always removes
    that cell. `alpha` is part of the likelihood already stored in
    `likelihood`; it is kept so the call site shows which detector this is.
    """
    del alpha
    # Steps priced at 0 make the walk term 0. What is left is a charge for
    # detections. Spending one to sharpen the belief, instead of testing the
    # most probable cell, costs more than it saves, so this is the baseline.
    if move_cost <= 0.0:
        return _mode(belief, ship_map.graph[position], rng or random.Random(0))
    alive = belief > 1e-15
    if not np.any(alive):
        raise RuntimeError("no cell left to search")
    graph = ship_map.graph.astype(np.float64)
    ping_mass, ping_future = _belief_branch(likelihood * belief, graph, move_cost)
    silent_likelihood = 1.0 - likelihood
    np.fill_diagonal(silent_likelihood, 0.0)
    silent_mass, silent_future = _belief_branch(
        silent_likelihood * belief, graph, move_cost
    )
    distances = ship_map.graph[position]
    score = (
        move_cost * distances.astype(np.float64)
        + DETECT_COST
        + ping_mass * ping_future
        + silent_mass * silent_future
    )
    score[~alive] = np.inf
    return _argmin_then_near(score, distances, rng)


def _belief_branch(
    unnormalized: np.ndarray,
    graph: np.ndarray,
    move_cost: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Probability of one Type B result, and future_search_cost, for every sensor."""
    mass = unnormalized.sum(axis=1)
    active = mass > 1e-15
    safe = np.maximum(mass, 1e-15)
    probs = unnormalized / safe[:, None]
    expected_distance = (probs * graph).sum(axis=1)
    nearest = np.where(unnormalized > 1e-18, graph, np.inf).min(axis=1)
    nearest[~np.isfinite(nearest)] = 0.0
    peak = probs.max(axis=1)
    n_eff = 1.0 / np.maximum((probs * probs).sum(axis=1), 1e-15)
    walk_when_peaked = peak * expected_distance + (1.0 - peak) * nearest
    walk = np.where(peak >= 0.5, walk_when_peaked, nearest)
    future = move_cost * walk + DETECT_COST * np.log2(np.maximum(n_eff, 1.0))
    future[~active] = 0.0
    mass = np.where(active, mass, 0.0)
    return mass, future


def _cached_likelihood(ship_map: ShipMap, alpha: float) -> np.ndarray:
    cache = getattr(ship_map, "_likelihoods", None)
    if cache is None:
        cache = {}
        setattr(ship_map, "_likelihoods", cache)
    cached = cache.get(alpha)
    if cached is None:
        cached = np.exp(-alpha * (ship_map.euclid - 1.0))
        np.fill_diagonal(cached, 0.0)
        cache[alpha] = cached
    return cached


def _walk(ship_map: ShipMap, position: int, target: int) -> tuple[int, int]:
    path = ship_map.path(position, target)
    return path[-1], len(path) - 1


def _too_long(moves: int, detects: int, cell_count: int) -> bool:
    return detects > cell_count * 2 or moves > cell_count * 10


def run_baseline_a(
    ship_map: ShipMap,
    start: int,
    lost: int,
    radius: int,
    move_cost: float,
    rng: random.Random,
) -> EpisodeResult:
    """Sense, keep the cells consistent with the ping, walk to the nearest."""
    position = start
    possible = set(range(len(ship_map.cells)))
    moves = 0
    detects = 0
    lost_cell = ship_map.cells[lost]

    while not _too_long(moves, detects, len(ship_map.cells)):
        detects += 1
        outcome = observe_type_a(ship_map.cells[position], lost_cell, radius)
        if outcome == "found":
            return _result(moves, detects, move_cost, True)
        possible = update_type_a(
            possible, position, ship_map.cells, radius, outcome
        )
        if not possible:
            break
        target = _nearest(possible, ship_map.graph[position], rng)
        position, walked = _walk(ship_map, position, target)
        moves += walked

    return _result(moves, detects, move_cost, False)


def run_expected_a(
    ship_map: ShipMap,
    start: int,
    lost: int,
    radius: int,
    move_cost: float,
    rng: random.Random,
) -> EpisodeResult:
    """Walk to the detection with the lowest estimated remaining cost, then sense.

    For k < 4 this is the baseline. See choose_type_a.
    """
    if radius < 4:
        return run_baseline_a(ship_map, start, lost, radius, move_cost, rng)
    position = start
    possible = set(range(len(ship_map.cells)))
    moves = 0
    detects = 0
    lost_cell = ship_map.cells[lost]

    while not _too_long(moves, detects, len(ship_map.cells)):
        target = choose_type_a(
            ship_map, possible, position, radius, move_cost, rng
        )
        position, walked = _walk(ship_map, position, target)
        moves += walked
        detects += 1
        outcome = observe_type_a(ship_map.cells[position], lost_cell, radius)
        if outcome == "found":
            return _result(moves, detects, move_cost, True)
        possible = update_type_a(
            possible, position, ship_map.cells, radius, outcome
        )
        if not possible:
            break

    return _result(moves, detects, move_cost, False)


def run_baseline_b(
    ship_map: ShipMap,
    start: int,
    lost: int,
    alpha: float,
    move_cost: float,
    policy_rng: random.Random,
    detect_rng: random.Random,
) -> EpisodeResult:
    """Sense, apply Bayes, walk to the most probable cell."""
    position = start
    belief = uniform_belief(len(ship_map.cells))
    moves = 0
    detects = 0
    lost_cell = ship_map.cells[lost]

    while not _too_long(moves, detects, len(ship_map.cells)):
        detects += 1
        outcome = observe_type_b(
            ship_map.cells[position], lost_cell, alpha, detect_rng
        )
        if outcome == "found":
            return _result(moves, detects, move_cost, True)
        belief = update_type_b(
            belief, position, ship_map.euclid[position], alpha, outcome
        )
        target = _mode(belief, ship_map.graph[position], policy_rng)
        position, walked = _walk(ship_map, position, target)
        moves += walked

    return _result(moves, detects, move_cost, False)


def run_expected_b(
    ship_map: ShipMap,
    start: int,
    lost: int,
    alpha: float,
    move_cost: float,
    detect_rng: random.Random,
    policy_rng: random.Random | None = None,
) -> EpisodeResult:
    """Walk to the cell with the lowest estimated expected remaining cost.

    With free movement the estimate says to test the most probable cell, which
    is the baseline, so the two searches are the same.
    """
    if move_cost <= 0.0:
        return run_baseline_b(
            ship_map,
            start,
            lost,
            alpha,
            move_cost,
            policy_rng or random.Random(0),
            detect_rng,
        )
    position = start
    belief = uniform_belief(len(ship_map.cells))
    moves = 0
    detects = 0
    lost_cell = ship_map.cells[lost]
    likelihood = _cached_likelihood(ship_map, alpha)

    while not _too_long(moves, detects, len(ship_map.cells)):
        target = choose_type_b(
            ship_map, belief, position, alpha, move_cost, likelihood, policy_rng
        )
        position, walked = _walk(ship_map, position, target)
        moves += walked
        detects += 1
        outcome = observe_type_b(
            ship_map.cells[position], lost_cell, alpha, detect_rng
        )
        if outcome == "found":
            return _result(moves, detects, move_cost, True)
        belief = update_type_b(
            belief, position, ship_map.euclid[position], alpha, outcome
        )

    return _result(moves, detects, move_cost, False)


def _result(moves: int, detects: int, move_cost: float, found: bool) -> EpisodeResult:
    return EpisodeResult(
        cost=move_cost * moves + DETECT_COST * detects,
        moves=moves,
        detects=detects,
        found=found,
    )
