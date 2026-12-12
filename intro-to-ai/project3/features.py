"""State encodings for PCA and regression.

The map and the belief are not the same kind of number. A wall is not a cell
whose probability is zero: the bot could never have put mass there. Raw
probabilities also already sum to 1, so a second normalization (z-scoring each
cell across episodes) rescales walls, rare open cells, and the spike at the
mode by how much that cell happened to vary in the sample.

`log_ratio` divides by the uniform belief first, which is the normalization
that matches the meaning of the vector. Uniform input becomes the zero vector
on open cells and on walls, so layout and peakedness are not glued together
until the belief actually departs from uniform. Ruled-out open cells stay
large and negative, so the support of the belief is still visible. The shape
encoding divides by the maximum and therefore turns a uniform belief back
into the map mask. Callers that z-score raw probabilities have to drop
zero-variance columns; those are mostly walls, and dropping them is part of
the encoding, not a silent cleanup.
"""

from __future__ import annotations

import math

import numpy as np

from lost_bot.policies import _cached_likelihood
from lost_bot.search import ShipMap

# Local mass uses Euclidean radius 1/alpha. Alpha is 0.2, so the radius is 5:
# that is the distance over which a ping probability falls by a factor of e.
# It is a property of the detector, not a fitted cutoff. The regression still
# tries the neighboring radii and keeps the one that validates.
DEFAULT_MASS_RADIUS = 5.0
LOG_FLOOR = 1e-8

BELIEF_FEATURES = ("entropy", "log_n_eff", "max_p", "spread", "log_n_open")
LOCATION_FEATURES = (
    "dist_mode",
    "expected_dist",
    "dist_nearest",
    "mass_local",
    "centroid_dist",
    "p_here",
    "sense_ping_prob",
)
FEATURE_NAMES = BELIEF_FEATURES + LOCATION_FEATURES


def clean_belief(belief: np.ndarray) -> np.ndarray:
    """Return a probability vector. Tiny negatives from roundoff are clipped."""
    cleaned = np.asarray(belief, dtype=np.float64).copy()
    if cleaned.ndim != 1:
        raise ValueError("belief must be one-dimensional")
    np.maximum(cleaned, 0.0, out=cleaned)
    total = float(cleaned.sum())
    if total <= 0.0:
        raise ValueError("belief has no mass")
    cleaned /= total
    return cleaned


def candidate_features(
    ship_map: ShipMap,
    belief: np.ndarray,
    alpha: float,
    mass_radius: float = DEFAULT_MASS_RADIUS,
) -> np.ndarray:
    """Features for sensing at every open cell, under one fixed belief.

    Columns follow FEATURE_NAMES. Quantities that do not depend on the sensor
    cell are repeated down the column so a later row index is "sense here".
    """
    probabilities = clean_belief(belief)
    if len(probabilities) != len(ship_map.cells):
        raise ValueError("belief length does not match this ship")
    count = len(probabilities)
    positive = probabilities[probabilities > 0.0]
    entropy = float(-(positive * np.log(positive)).sum()) if positive.size else 0.0
    n_eff = 1.0 / float(probabilities @ probabilities)
    log_n_eff = math.log(max(n_eff, 1e-15))
    max_p = float(probabilities.max())
    log_n_open = math.log(count)

    rows = np.fromiter((cell[0] for cell in ship_map.cells), dtype=np.float64, count=count)
    cols = np.fromiter((cell[1] for cell in ship_map.cells), dtype=np.float64, count=count)
    centroid_row = float(probabilities @ rows)
    centroid_col = float(probabilities @ cols)
    spread = math.sqrt(
        float(probabilities @ ((rows - centroid_row) ** 2 + (cols - centroid_col) ** 2))
    )

    modes = np.flatnonzero(probabilities >= max_p - 1e-12)
    dist_mode = ship_map.graph[:, modes].min(axis=1).astype(np.float64)
    expected_dist = ship_map.graph.astype(np.float64) @ probabilities
    alive = probabilities > 1e-15
    if np.any(alive):
        dist_nearest = ship_map.graph[:, alive].min(axis=1).astype(np.float64)
    else:
        dist_nearest = np.zeros(count, dtype=np.float64)
    mass_local = (ship_map.euclid <= mass_radius).astype(np.float64) @ probabilities
    centroid_dist = np.hypot(rows - centroid_row, cols - centroid_col)
    sense_ping = _cached_likelihood(ship_map, alpha) @ probabilities

    columns = [
        np.full(count, entropy),
        np.full(count, log_n_eff),
        np.full(count, max_p),
        np.full(count, spread),
        np.full(count, log_n_open),
        dist_mode,
        expected_dist,
        dist_nearest,
        mass_local,
        centroid_dist,
        probabilities,
        sense_ping,
    ]
    return np.column_stack(columns)


def frame_features(
    ship_map: ShipMap,
    belief: np.ndarray,
    position: int,
    alpha: float,
    mass_radius: float = DEFAULT_MASS_RADIUS,
) -> np.ndarray:
    """Features for one sensing cell.

    Same numbers as the matching row of `candidate_features`. This only touches
    the distance row of `position`, which is what a recorded frame needs.
    Scoring every legal alternative, as the bonus does, still uses the full
    matrix.
    """
    probabilities = clean_belief(belief)
    count = len(probabilities)
    if len(probabilities) != len(ship_map.cells) or not 0 <= position < count:
        raise ValueError("belief or position does not match this ship")
    positive = probabilities[probabilities > 0.0]
    entropy = float(-(positive * np.log(positive)).sum()) if positive.size else 0.0
    n_eff = 1.0 / float(probabilities @ probabilities)
    max_p = float(probabilities.max())
    rows = np.fromiter((cell[0] for cell in ship_map.cells), dtype=np.float64, count=count)
    cols = np.fromiter((cell[1] for cell in ship_map.cells), dtype=np.float64, count=count)
    centroid_row = float(probabilities @ rows)
    centroid_col = float(probabilities @ cols)
    spread = math.sqrt(
        float(probabilities @ ((rows - centroid_row) ** 2 + (cols - centroid_col) ** 2))
    )
    modes = np.flatnonzero(probabilities >= max_p - 1e-12)
    alive = np.flatnonzero(probabilities > 1e-15)
    graph_row = ship_map.graph[position].astype(np.float64)
    euclid_row = ship_map.euclid[position]
    likelihood = _cached_likelihood(ship_map, alpha)[position]
    return np.array(
        [
            entropy,
            math.log(max(n_eff, 1e-15)),
            max_p,
            spread,
            math.log(count),
            float(graph_row[modes].min()),
            float(graph_row @ probabilities),
            float(graph_row[alive].min()) if alive.size else 0.0,
            float(probabilities[euclid_row <= mass_radius].sum()),
            float(math.hypot(rows[position] - centroid_row, cols[position] - centroid_col)),
            float(probabilities[position]),
            float(likelihood @ probabilities),
        ]
    )


def _cell_index(dimension: int, cell: tuple[int, int]) -> int:
    return cell[0] * dimension + cell[1]


def raster(
    dimension: int,
    cells: np.ndarray,
    belief: np.ndarray,
    kind: str,
    floor: float = LOG_FLOOR,
) -> np.ndarray:
    """Flatten a dimension-by-dimension encoding. Walls stay 0 in every kind.

    `log_ratio` is log(p / (1/n)) on open cells, with p floored so a ruled-out
    cell is a large negative number rather than a wall. `shape` is p / max(p),
    which equals the map mask when the belief is uniform.
    """
    probabilities = clean_belief(belief)
    if len(probabilities) != len(cells):
        raise ValueError("belief length does not match the cell list")
    grid = np.zeros(dimension * dimension, dtype=np.float64)
    if kind == "map":
        values = np.ones(len(cells), dtype=np.float64)
    elif kind == "raw":
        values = probabilities
    elif kind == "log_ratio":
        values = np.log(np.maximum(probabilities, floor) * len(cells))
    elif kind == "shape":
        values = probabilities / float(probabilities.max())
    else:
        raise ValueError(f"unknown raster kind {kind}")
    for index, cell in enumerate(cells):
        grid[_cell_index(dimension, (int(cell[0]), int(cell[1])))] = values[index]
    return grid


def evenly_spaced(count: int, k: int) -> list[int]:
    """K indices spread across an episode, including the first and the last.

    Episodes shorter than k contribute every frame. Rounding can collide, so
    the result may be a little shorter than k; callers report that instead of
    inventing duplicate frames.
    """
    if count <= 0 or k <= 0:
        return []
    if count <= k:
        return list(range(count))
    indices = np.unique(np.rint(np.linspace(0, count - 1, k)).astype(int))
    return [int(index) for index in indices]


def centered_log_ratio(
    dimension: int,
    cells: np.ndarray,
    belief: np.ndarray,
    position: int,
    floor: float = LOG_FLOOR,
) -> np.ndarray:
    """log_ratio on a canvas whose center is the locator.

    The canvas is (2 * dimension - 1) on a side. Every open cell of a ship
    this size lands on it when the locator is also on the ship, so the shift
    does not crop. Walls and off-ship coordinates stay 0.
    """
    probabilities = clean_belief(belief)
    values = np.log(np.maximum(probabilities, floor) * len(cells))
    canvas = 2 * dimension - 1
    center = dimension - 1
    origin = cells[position]
    rows = cells[:, 0].astype(np.int64) - int(origin[0]) + center
    cols = cells[:, 1].astype(np.int64) - int(origin[1]) + center
    if np.any(rows < 0) or np.any(rows >= canvas) or np.any(cols < 0) or np.any(cols >= canvas):
        raise RuntimeError("locator-centered cell fell off the canvas")
    grid = np.zeros(canvas * canvas, dtype=np.float64)
    grid[rows * canvas + cols] = values
    return grid
