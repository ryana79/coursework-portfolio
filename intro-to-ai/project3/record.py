"""Record Type B searches without changing the Project 2 decisions.

A frame is the state immediately before a detection: the ship, the belief
the bot currently has, and the cell it is about to test. Both policies are
sampled at that moment.

The baseline detects, updates, then walks to the mode, so the next frame is
the mode of the belief it just computed. Our bot chooses a cell, walks there,
and only then detects, so the frame is the cell it chose, still under the
belief it chose with. Snapshotting both loops at the top would compare "about
to detect on the mode" with "standing on a cell that was just ruled out",
which is an artifact of the loop order. Pre-detection states are the same
kind of object for both bots.

Remaining steps on a frame are the cell-to-cell steps still to come after
that detection. The walk used to arrive is already sunk. Unfinished searches
get remaining = -1, because the cap censors the label.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from lost_bot.policies import (
    _cached_likelihood,
    _mode,
    _too_long,
    _walk,
    choose_type_b,
)
from lost_bot.search import (
    ShipMap,
    observe_type_b,
    uniform_belief,
    update_type_b,
)


@dataclass
class RecordedEpisode:
    """One finished or capped search, with one row per detection."""

    moves: int
    detects: int
    found: bool
    positions: np.ndarray
    origins: np.ndarray
    targets: np.ndarray
    walked: np.ndarray
    moves_so_far: np.ndarray
    beliefs: np.ndarray

    @property
    def remaining(self) -> np.ndarray:
        if not self.found:
            return np.full(self.detects, -1, dtype=np.int32)
        return (self.moves - self.moves_so_far).astype(np.int32)


def _empty() -> dict[str, list]:
    return {
        "positions": [],
        "origins": [],
        "targets": [],
        "walked": [],
        "moves_so_far": [],
        "beliefs": [],
    }


def _pack(moves: int, detects: int, found: bool, columns: dict[str, list]) -> RecordedEpisode:
    beliefs = np.stack(columns["beliefs"]).astype(np.float32) if columns["beliefs"] else np.zeros((0, 0), np.float32)
    return RecordedEpisode(
        moves=moves,
        detects=detects,
        found=found,
        positions=np.asarray(columns["positions"], dtype=np.int32),
        origins=np.asarray(columns["origins"], dtype=np.int32),
        targets=np.asarray(columns["targets"], dtype=np.int32),
        walked=np.asarray(columns["walked"], dtype=np.int32),
        moves_so_far=np.asarray(columns["moves_so_far"], dtype=np.int32),
        beliefs=beliefs,
    )


def record_baseline_b(
    ship_map: ShipMap,
    start: int,
    lost: int,
    alpha: float,
    move_cost: float,
    policy_rng: random.Random,
    detect_rng: random.Random,
) -> RecordedEpisode:
    """Same control flow as run_baseline_b, plus a frame before each detection."""
    del move_cost  # the baseline ignores the price; the signature matches run_baseline_b
    position = start
    belief = uniform_belief(len(ship_map.cells))
    moves = 0
    detects = 0
    found = False
    columns = _empty()
    lost_cell = ship_map.cells[lost]
    count = len(ship_map.cells)

    while not _too_long(moves, detects, count):
        columns["positions"].append(position)
        columns["origins"].append(position)
        columns["targets"].append(position)
        columns["walked"].append(0)
        columns["moves_so_far"].append(moves)
        columns["beliefs"].append(np.array(belief, copy=True))
        detects += 1
        outcome = observe_type_b(ship_map.cells[position], lost_cell, alpha, detect_rng)
        if outcome == "found":
            found = True
            break
        belief = update_type_b(belief, position, ship_map.euclid[position], alpha, outcome)
        target = _mode(belief, ship_map.graph[position], policy_rng)
        position, walked = _walk(ship_map, position, target)
        moves += walked

    return _pack(moves, detects, found, columns)


def record_expected_b(
    ship_map: ShipMap,
    start: int,
    lost: int,
    alpha: float,
    move_cost: float,
    detect_rng: random.Random,
    policy_rng: random.Random | None = None,
) -> RecordedEpisode:
    """Same control flow as run_expected_b, plus a frame before each detection.

    The frame is written after the walk and before the detector, which is when
    our bot actually senses. `origin` is the cell the decision was made from,
    so a later comparison can price the walk separately from the sensing state.
    """
    position = start
    belief = uniform_belief(len(ship_map.cells))
    moves = 0
    detects = 0
    found = False
    columns = _empty()
    lost_cell = ship_map.cells[lost]
    likelihood = _cached_likelihood(ship_map, alpha)
    count = len(ship_map.cells)

    while not _too_long(moves, detects, count):
        origin = position
        target = choose_type_b(
            ship_map, belief, position, alpha, move_cost, likelihood, policy_rng
        )
        position, walked = _walk(ship_map, position, target)
        moves += walked
        columns["positions"].append(position)
        columns["origins"].append(origin)
        columns["targets"].append(target)
        columns["walked"].append(walked)
        columns["moves_so_far"].append(moves)
        columns["beliefs"].append(np.array(belief, copy=True))
        detects += 1
        outcome = observe_type_b(ship_map.cells[position], lost_cell, alpha, detect_rng)
        if outcome == "found":
            found = True
            break
        belief = update_type_b(belief, position, ship_map.euclid[position], alpha, outcome)

    return _pack(moves, detects, found, columns)


def rollout_sense_first(
    ship_map: ShipMap,
    origin: int,
    belief: np.ndarray,
    target: int,
    lost: int,
    alpha: float,
    move_cost: float,
    detect_rng: random.Random,
    policy_rng: random.Random,
) -> tuple[int, bool]:
    """Walk to `target`, detect there, then follow our policy.

    The returned step count includes the walk from `origin` to `target`.
    This is the action the bonus compares: one forced sensing cell, then the
    bot's own rule for the rest of the search.
    """
    belief = np.array(belief, dtype=np.float64, copy=True)
    total = float(belief.sum())
    if total <= 0.0:
        raise ValueError("cannot roll out a belief with no mass")
    belief /= total
    position, walked = _walk(ship_map, origin, target)
    moves = walked
    detects = 0
    lost_cell = ship_map.cells[lost]
    likelihood = _cached_likelihood(ship_map, alpha)
    count = len(ship_map.cells)

    while not _too_long(moves, detects, count):
        detects += 1
        outcome = observe_type_b(ship_map.cells[position], lost_cell, alpha, detect_rng)
        if outcome == "found":
            return moves, True
        belief = update_type_b(belief, position, ship_map.euclid[position], alpha, outcome)
        target = choose_type_b(
            ship_map, belief, position, alpha, move_cost, likelihood, policy_rng
        )
        position, walked = _walk(ship_map, position, target)
        moves += walked

    return moves, False
